# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""VTCM arena of the dragonfly fused MoE FFN kernel (`ffn_mega.mojo`).

One allocation, integer offsets, with the regions whose lifetimes never
intersect overlaid. Every tile dimension is a runtime `Int`, so one compiled
kernel body serves any `(hidden, moe_dim)`.

`FFNArena` is the layout arithmetic on its own, with no device state, so the
host-side selector and the device-side kernel size the arena from the same
code. `FFNVtcm` is `FFNArena` plus the VTCM base address and the typed
accessors; constructing it is only legal inside a kernel body.

Region order, by lifetime:

```text
[0, 2 KiB)   offset-0 pad
TAB          expert table staged from DDR: starts at +0, ids at +1 KiB
Act          activation output, MC x NCg crouton. Written one NC1-wide
             column slice per n1 pass, read whole by every stage-3 call.
A_cr         prologue's croutonized A, K1 consecutive MC x KC1 croutons.
             Dead once the last n1 pass ends.
P1           per-pass stage-1 scratch: Bgu_raw, Bgu_cr, Cc_gu, Cc_cr.
```

Two overlays, each over a run that is provably dead:

- `A_rm`, the prologue's row-major staging ring, sits at `P1`: the stage-1
  scratch is not live until the prologue has finished building `A_cr`.
- Stage 3 (`Bd_raw`, `Bd_cr`, `Cout`, `RM`) sits at `A_cr`, which it and the
  stage-1 scratch after it are both dead by then. `Act` is deliberately
  placed before `A_cr` so stage 3 cannot reach it.
"""

from std.math import ceildiv

from qaic_max.qshim import qshim_get_base_vtcm_addr

from ..mxfp4 import MXFP4_NUM_BYTES_PER_CHUNK
from ..mxfp6 import MXFP6_NUM_BYTES_PER_CHUNK
from ..mxfp8 import MXFP8_NUM_BYTES_PER_CHUNK
from ..utils import DRAGONFLY_VTCM_BYTES

comptime FFN_OFFSET0_PAD: Int = 2048

# Target-derived VTCM budget (`DRAGONFLY_VTCM_BYTES`, `qaic/utils.mojo`): 8 MiB on
# aic100, 16 MiB on aic200, less 256 KiB of allocator slack, plus the
# mandatory offset-0 dummy block.
comptime FFN_VTCM_BUDGET: Int = DRAGONFLY_VTCM_BYTES - 256 * 1024 + FFN_OFFSET0_PAD

# Expert-table staging region: `expert_start_indices` (uint32, E + 1) at the
# region base, `expert_ids` (int32, E) at `FFN_TAB_IDS_OFF`. The ids offset
# is the starts' own byte length, so the cap formula `FFN_TAB_IDS_OFF // 4
# - 1` admits E = 512 (qwen4_exp's routed count): starts need 4 * (E + 1) =
# 2052 bytes, ids 4 * E = 2048, and the region holds both with headroom.
comptime FFN_TAB_BYTES: Int = 8192
comptime FFN_TAB_IDS_OFF: Int = 2052
comptime FFN_MAX_EXPERT_SLOTS: Int = FFN_TAB_IDS_OFF // 4 - 1

# `ffn_mega_kernel` holds its DMA handles in fixed-size `Array`s, which need a
# genuinely comptime bound; the runtime ring depths below are clamped to these.
# An unclamped depth overflowing those arrays is a real launch failure.
comptime FFN_MAX_BD_SLOTS: Int = 16
comptime FFN_MAX_A_STAGES: Int = 4

# Rows of A the prologue stages per DMA. Wide enough to keep the
# descriptor efficient, small enough that the staging ring stays a
# rounding error against the crouton bulk it fills.
comptime FFN_PROLOGUE_ROWS: Int = 128

comptime _HMX_ALIGNMENT: Int = 2048


@inline(.always)
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


comptime ffn_chunk_bytes[mxfp4: Bool, mxfp8: Bool]: Int = (
    Int(MXFP4_NUM_BYTES_PER_CHUNK) if mxfp4 else (
        Int(MXFP8_NUM_BYTES_PER_CHUNK) if mxfp8 else Int(
            MXFP6_NUM_BYTES_PER_CHUNK
        )
    )
)
"""Chunk stride of the MX fixed grid the B operand reads: the MXFP4 or MXFP8
chunk under the matching flag, else the MXFP6 one (the three share the 32-row
by 128-K geometry)."""


@inline(.always)
def ffn_mx_chunk_bytes(mxfp4: Bool, mxfp8: Bool) -> Int:
    """Bytes of one 32-row by 128-K chunk of the MX fixed grid: the MXFP4
    chunk with `mxfp4`, the MXFP8 chunk with `mxfp8`, else the MXFP6 one. The
    chunk geometry is the same in all three; only the byte width differs."""
    if mxfp4:
        return Int(MXFP4_NUM_BYTES_PER_CHUNK)
    if mxfp8:
        return Int(MXFP8_NUM_BYTES_PER_CHUNK)
    return Int(MXFP6_NUM_BYTES_PER_CHUNK)


@inline(.always)
def _mx_tile_bytes(n: Int, k: Int, chunk_bytes: Int) -> Int:
    """Compressed bytes for an `n x k` weight tile on the packed-crouton grid
    of `chunk_bytes`-byte chunks, rounded to the HMX alignment every other
    region here already uses."""
    return _round_up(
        ceildiv(k, 128) * (n // 32) * chunk_bytes,
        _HMX_ALIGNMENT,
    )


@fieldwise_init
struct FFNTileShape(Copyable, ImplicitlyCopyable, Movable):
    """One tile point, from `ffn_select_tile`. `nc1` is the per-leg gate/up
    width (`nc1 == ncgu // 2` is one pass); `mxfp6` marks every MX grid, with at
    most one of `mxfp4`/`mxfp8` naming the width."""

    var mc: Int
    var kc1: Int
    var nc1: Int
    var nc2: Int
    var ncg: Int
    var ncgu: Int
    var arb: Int
    var a_stages: Int
    var bd_slots: Int
    var hmx_strips: Int
    var mxfp6: Bool
    var mxfp4: Bool
    var mxfp8: Bool

    @inline(.always)
    def leg(self) -> Int:
        """Per-leg real gate/up width, padded to the crouton tile."""
        return self.ncgu // 2

    @inline(.always)
    def gu(self) -> Int:
        """Combined gate+up width one n1 pass computes."""
        return 2 * self.nc1

    @inline(.always)
    def k_tiles(self, hidden: Int) -> Int:
        return ceildiv(_round_up(hidden, 32), self.kc1)

    @inline(.always)
    def n1_passes(self) -> Int:
        """Passes needed to cover `ncg`, not just the real legs: the
        activation's `[leg, ncg)` columns are pad that still needs writing."""
        return ceildiv(self.ncg, self.nc1)

    @inline(.always)
    def n2_tiles(self, hidden: Int) -> Int:
        return ceildiv(_round_up(hidden, 32), self.nc2)

    @inline(.always)
    def needs_k_fold(self, hidden: Int) -> Bool:
        """Stage-1 partials exist only when the contraction is split."""
        return self.k_tiles(hidden) > 1


struct FFNArena(Copyable, ImplicitlyCopyable, Movable):
    """Byte offsets and sizes for one `(FFNTileShape, hidden)` pair.

    Pure arithmetic: safe to build host-side, which is what lets the selector
    test a candidate against the same layout the kernel will use.
    """

    var k1: Int
    var a_cr_tile_b: Int
    var act_b: Int
    var bgu_raw_slot_b: Int
    var bgu_cr_slot_b: Int
    var cc_gu_b: Int
    var cc_cr_slot_b: Int
    var bd_raw_slot_b: Int
    var bd_cr_slot_b: Int
    var cout_slot_b: Int
    var rm_b: Int
    var a_rm_slot_b: Int

    var off_tab: Int
    var off_act: Int
    var off_a_cr: Int
    var off_bgu_raw: Int
    var off_bgu_cr: Int
    var off_cc_gu: Int
    var off_cc_cr: Int
    var off_bd_raw: Int
    var off_bd_cr: Int
    var off_cout: Int
    var off_rm: Int
    var off_a_rm: Int
    var peak: Int

    def __init__(out self, shape: FFNTileShape, hidden: Int):
        var gu = shape.gu()
        self.k1 = shape.k_tiles(hidden)

        self.a_cr_tile_b = shape.mc * shape.kc1 * 2
        self.act_b = shape.mc * shape.ncg * 2
        self.bgu_cr_slot_b = shape.kc1 * gu * 2
        self.bd_cr_slot_b = shape.ncg * shape.nc2 * 2
        if shape.mxfp6:
            var chunk_b = ffn_mx_chunk_bytes(shape.mxfp4, shape.mxfp8)
            self.bgu_raw_slot_b = _mx_tile_bytes(gu, shape.kc1, chunk_b)
            self.bd_raw_slot_b = _mx_tile_bytes(shape.nc2, shape.ncg, chunk_b)
        else:
            self.bgu_raw_slot_b = self.bgu_cr_slot_b
            self.bd_raw_slot_b = self.bd_cr_slot_b
        self.cc_gu_b = shape.mc * gu * 2
        # Only a split contraction produces partials to fold, and the fold is
        # whole-tile, so the landing pad is either absent or a second Cc_gu.
        self.cc_cr_slot_b = self.cc_gu_b if shape.needs_k_fold(hidden) else 0
        self.cout_slot_b = shape.mc * shape.nc2 * 2
        self.rm_b = self.cout_slot_b
        self.a_rm_slot_b = shape.arb * shape.kc1 * 2

        self.off_tab = FFN_OFFSET0_PAD
        self.off_act = self.off_tab + FFN_TAB_BYTES
        self.off_a_cr = self.off_act + self.act_b
        self.off_bgu_raw = self.off_a_cr + self.k1 * self.a_cr_tile_b
        self.off_bgu_cr = self.off_bgu_raw + 2 * self.bgu_raw_slot_b
        self.off_cc_gu = self.off_bgu_cr + 2 * self.bgu_cr_slot_b
        self.off_cc_cr = self.off_cc_gu + self.cc_gu_b
        var end_p1 = self.off_cc_cr + self.cc_cr_slot_b

        # The prologue's staging ring and the whole of stage 3 each overlay a
        # run that is dead for their duration -- see the module docstring.
        self.off_a_rm = self.off_bgu_raw
        var end_prologue = self.off_a_rm + shape.a_stages * self.a_rm_slot_b

        self.off_bd_raw = self.off_a_cr
        self.off_bd_cr = self.off_bd_raw + shape.bd_slots * self.bd_raw_slot_b
        self.off_cout = self.off_bd_cr + shape.bd_slots * self.bd_cr_slot_b
        self.off_rm = self.off_cout + 2 * self.cout_slot_b
        var end_p3 = self.off_rm + self.rm_b

        self.peak = max(max(end_p1, end_prologue), end_p3)

    @inline(.always)
    def fits(self) -> Bool:
        return self.peak <= FFN_VTCM_BUDGET


struct FFNVtcm(Copyable, ImplicitlyCopyable, Movable):
    """`FFNArena` bound to the VTCM base address. Device-only: `__init__`
    reads `qshim_get_base_vtcm_addr()`."""

    @__allow_legacy_any_origin_fields
    var _base: Pointer[UInt8, MutUnsafeAnyOrigin]
    var a: FFNArena

    def __init__(out self, shape: FFNTileShape, hidden: Int):
        self.a = FFNArena(shape, hidden)
        debug_assert(
            shape.mc % 32 == 0 and shape.nc2 % 32 == 0,
            "FFNVtcm: mc and nc2 must be multiples of 32 (HMX tile)",
        )
        debug_assert(
            shape.kc1 % 64 == 0 and shape.ncg % 64 == 0,
            "FFNVtcm: kc1 and ncg must be multiples of 64 (converter width)",
        )
        debug_assert(
            shape.nc1 % 32 == 0 and shape.ncgu % 32 == 0,
            "FFNVtcm: nc1 and ncgu must be multiples of 32 (crouton tile)",
        )
        debug_assert(
            not shape.mxfp6 or shape.kc1 % 128 == 0,
            (
                "FFNVtcm: kc1 must be a multiple of 128 under mxfp6 so every"
                " k-tile starts on a chunk boundary"
            ),
        )
        debug_assert(
            shape.mc % shape.hmx_strips == 0
            and (shape.mc // shape.hmx_strips) % 32 == 0,
            "FFNVtcm: mc must split into 32-row-aligned HMX strips",
        )
        debug_assert(
            shape.bd_slots >= 1 and shape.bd_slots <= FFN_MAX_BD_SLOTS,
            "FFNVtcm: bd_slots outside the fixed handle-array bound",
        )
        debug_assert(
            shape.a_stages >= 1 and shape.a_stages <= FFN_MAX_A_STAGES,
            "FFNVtcm: a_stages outside the fixed handle-array bound",
        )
        debug_assert(
            self.a.fits(),
            "FFNVtcm: arena overflows the VTCM budget at this tile point",
        )
        self._base = qshim_get_base_vtcm_addr()

    @inline(.always)
    def tab_starts(self) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_tab)

    @inline(.always)
    def tab_ids(self) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_tab).unsafe_offset(
            FFN_TAB_IDS_OFF
        )

    @inline(.always)
    def act(self) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_act)

    @inline(.always)
    def a_cr(self, k: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_a_cr).unsafe_offset(
            k * self.a.a_cr_tile_b
        )

    @inline(.always)
    def a_rm(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_a_rm).unsafe_offset(
            s * self.a.a_rm_slot_b
        )

    @inline(.always)
    def bgu_raw(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_bgu_raw).unsafe_offset(
            s * self.a.bgu_raw_slot_b
        )

    @inline(.always)
    def bgu_cr(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_bgu_cr).unsafe_offset(
            s * self.a.bgu_cr_slot_b
        )

    @inline(.always)
    def cc_gu(self) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_cc_gu)

    @inline(.always)
    def cc_cr(self) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_cc_cr)

    @inline(.always)
    def bd_raw(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_bd_raw).unsafe_offset(
            s * self.a.bd_raw_slot_b
        )

    @inline(.always)
    def bd_cr(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_bd_cr).unsafe_offset(
            s * self.a.bd_cr_slot_b
        )

    @inline(.always)
    def cout(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_cout).unsafe_offset(
            s * self.a.cout_slot_b
        )

    @inline(.always)
    def rm(self) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return self._base.unsafe_offset(self.a.off_rm)

    @inline(.always)
    def off_phase_b(self) -> Int:
        """Arena offset the fused combine's phase B may overlay: everything
        from `A_cr` on is dead once the expert-sorted matmul retires."""
        return self.a.off_a_cr
