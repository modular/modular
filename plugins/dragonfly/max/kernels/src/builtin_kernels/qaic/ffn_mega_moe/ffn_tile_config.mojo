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
"""Tile selection for the dragonfly fused MoE FFN kernel.

Every candidate is measured against `FFNArena`, the same layout arithmetic
`ffn_mega_kernel` builds its arena from, so a tile point that passes here
cannot overflow on device. The search is plain integer arithmetic, so a
device entry point runs `ffn_find_tile` and picks the same point the host
does.

The search is a descent over `kc1` then `mc`, taking the first that fits,
and for each a minimum-cost choice of `nc1`:

1. `kc1` as large as possible. Once it covers the padded contraction one HMX
   call spans the whole of stage 1, so no partial sums exist and the fold,
   its strip ring and its barriers all drop out. It may exceed `k_pad`: the
   k-loop's own clamp and zero-fill tile the remainder.
2. `mc` as large as possible, which is what amortizes the per-expert weight
   read over more rows.
3. `nc1` minimizing the padded width stage 1 issues to cover `ncg`. The
   largest `nc1` that fits is not the cheapest when it divides `ncg`
   raggedly, since the final pass then computes a tile it mostly discards.

`nc2`, `arb` and the two ring depths are then taken as large as the space the
first three leave, since none of them competes with a live region.
"""

from std.math import ceildiv

from .ffn_vtcm import (
    FFN_MAX_BD_SLOTS,
    FFN_PROLOGUE_ROWS,
    FFNArena,
    FFNTileShape,
)

# Below this the k-loop and n1-loop trip counts stop paying for their own
# barrier traffic, so the descent gives up rather than emit a degenerate tile.
comptime FFN_MIN_MC: Int = 32
comptime FFN_MIN_NC2: Int = 128

comptime FFN_MAX_HMX_STRIPS: Int = 4


@inline(.always)
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


@inline(.always)
def _round_down(x: Int, m: Int) -> Int:
    return x // m * m


def _hmx_strips(mc: Int, wants_fold: Bool) -> Int:
    """Strips exist to overlap the fold with HMX; without a fold one strip is
    both sufficient and cheaper. Otherwise the largest legal count."""
    if not wants_fold:
        return 1
    var s = min(FFN_MAX_HMX_STRIPS, mc // 32)
    while s > 1:
        if mc % s == 0 and (mc // s) % 32 == 0:
            return s
        s -= 1
    return 1


def _fill_tail(mut shape: FFNTileShape, hidden: Int):
    """Fits `nc2`, `arb` and the ring depths into whatever the chosen
    `(kc1, mc, nc1)` left over. Each only ever shrinks the slack."""
    var k_pad = _round_up(hidden, 32)

    shape.nc2 = FFN_MIN_NC2
    shape.bd_slots = 2
    shape.arb = 32
    shape.a_stages = 2
    var base = FFNArena(shape, hidden).peak

    # Largest `nc2` of minimal stage-3 width, not merely the largest that
    # fits: a ragged `nc2` buys its extra width with a whole extra pass.
    # Descending with a strict improvement keeps the largest among equals.
    var best_nc2 = 0
    var best_w = 0
    var nc2 = _round_down(k_pad, 32)
    while nc2 >= FFN_MIN_NC2:
        shape.nc2 = nc2
        if FFNArena(shape, hidden).peak <= base:
            var w = ceildiv(k_pad, nc2) * nc2
            if best_nc2 == 0 or w < best_w:
                best_nc2 = nc2
                best_w = w
        nc2 -= 32
    shape.nc2 = max(best_nc2, FFN_MIN_NC2)

    var slots = FFN_MAX_BD_SLOTS
    while slots > 2:
        shape.bd_slots = slots
        if FFNArena(shape, hidden).peak <= base:
            break
        slots -= 1
    shape.bd_slots = max(slots, 2)

    var arb = _round_down(min(FFN_PROLOGUE_ROWS, shape.mc), 32)
    while arb > 32:
        shape.arb = arb
        if FFNArena(shape, hidden).peak <= base:
            break
        arb -= 32
    shape.arb = max(arb, 32)
    # Two stages is all the prologue's DMA needs to stay ahead of conversion.
    shape.a_stages = 2
    if not FFNArena(shape, hidden).fits():
        shape.a_stages = 1


def _n1_width(nc1: Int, ncg: Int) -> Int:
    """Padded gate/up width stage 1 issues to cover `ncg`. A ragged `nc1`
    pays for a whole extra pass whose tile is mostly discarded, so this is
    what the choice of `nc1` minimizes."""
    return ceildiv(ncg, nc1) * 2 * nc1


def _candidate(
    mc: Int,
    kc1: Int,
    nc1: Int,
    ncg: Int,
    ncgu: Int,
    mxfp6: Bool,
    mxfp4: Bool,
    mxfp8: Bool,
    hidden: Int,
) -> FFNTileShape:
    var shape = FFNTileShape(
        mc=mc,
        kc1=kc1,
        nc1=nc1,
        nc2=FFN_MIN_NC2,
        ncg=ncg,
        ncgu=ncgu,
        arb=32,
        a_stages=2,
        bd_slots=2,
        hmx_strips=1,
        mxfp6=mxfp6,
        mxfp4=mxfp4,
        mxfp8=mxfp8,
    )
    shape.hmx_strips = _hmx_strips(mc, shape.needs_k_fold(hidden))
    return shape


def ffn_find_tile(
    hidden: Int,
    moe_dim: Int,
    m_rows: Int,
    mxfp6: Bool,
    mc_cap: Int = 1024,
    mxfp4: Bool = False,
    mxfp8: Bool = False,
) -> Optional[FFNTileShape]:
    """Largest tile point that fits the arena, or `None` when no legal point
    exists; `mxfp4`/`mxfp8` (with `mxfp6`) size the raw weight slots."""
    if hidden < 1 or moe_dim < 1 or m_rows < 1:
        return None

    var k_pad = _round_up(hidden, 32)
    var ncg = _round_up(moe_dim, 64)
    var leg = _round_up(moe_dim, 32)
    var ncgu = 2 * leg
    var kc1_align = 128 if mxfp6 else 64
    var mc_hi = _round_down(min(_round_up(m_rows, 32), mc_cap), 32)
    if mc_hi < FFN_MIN_MC:
        mc_hi = FFN_MIN_MC
    # MXFP6 caps `kc1` at the largest alignment step that divides the
    # padded contraction EXACTLY, one step below the whole contraction:
    # the single k-tile point (kc1 == k_pad) and a ragged k-tail split
    # both fault the device (measured: hidden 2560 at kc1 2560 and hidden
    # 2816 at kc1 2688, a 21-chunk fiber with a 128-wide tail), while
    # exact splits are correct to identical error (kc1 1280 and 640 at
    # hidden 2560, 1408 at hidden 2816 -- the point every pre-existing
    # MXFP6 case runs). Keep MXFP6 on the exact-split fold path until the
    # other arms are root-caused on device.
    var kc1_hi = _round_down(k_pad, kc1_align)
    if mxfp6:
        while kc1_hi >= kc1_align and (k_pad % kc1_hi != 0 or kc1_hi == k_pad):
            kc1_hi -= kc1_align

    var kc1 = min(_round_up(k_pad, kc1_align), kc1_hi)
    while kc1 >= kc1_align:
        var mc = mc_hi
        while mc >= FFN_MIN_MC:
            # Descending, so a strict improvement keeps the largest `nc1`
            # among equals and therefore the fewest passes.
            #
            # `nc1` must divide `leg`: each n1 pass's tile holds one gate
            # and one up slice side by side (`_ffn_activation_gu_crouton`
            # reads the up leg at tile column `nc1`, and `_ffn_issue_bgu`
            # stages the same layout), which only lines up with the
            # per-leg-padded concat when every pass tile aligns to the leg
            # boundary. A non-dividing `nc1` (leg 96, nc1 64) reads gate
            # blocks as up and faults the device.
            var best_nc1 = 0
            var best_w = 0
            var nc1 = _round_down(leg, 32)
            while nc1 >= 32:
                if leg % nc1 != 0:
                    nc1 -= 32
                    continue
                var shape = _candidate(
                    mc, kc1, nc1, ncg, ncgu, mxfp6, mxfp4, mxfp8, hidden
                )
                if FFNArena(shape, hidden).fits():
                    var w = _n1_width(nc1, ncg)
                    if best_nc1 == 0 or w < best_w:
                        best_nc1 = nc1
                        best_w = w
                nc1 -= 32
            if best_nc1 != 0:
                var shape = _candidate(
                    mc, kc1, best_nc1, ncg, ncgu, mxfp6, mxfp4, mxfp8, hidden
                )
                _fill_tail(shape, hidden)
                return shape
            mc -= 32
        kc1 = _round_down(kc1 - kc1_align, kc1_align)
    return None


def ffn_select_tile(
    hidden: Int,
    moe_dim: Int,
    m_rows: Int,
    mxfp6: Bool,
    mc_cap: Int = 1024,
    mxfp4: Bool = False,
    mxfp8: Bool = False,
) raises -> FFNTileShape:
    """`ffn_find_tile`'s point. Raises when no legal point exists."""
    if hidden < 1 or moe_dim < 1 or m_rows < 1:
        raise Error(
            "ffn_select_tile: hidden, moe_dim and m_rows must be positive"
        )
    if case .some(shape) = ffn_find_tile(
        hidden, moe_dim, m_rows, mxfp6, mc_cap, mxfp4, mxfp8
    ):
        return shape
    raise Error(
        "ffn_select_tile: no tile point fits the VTCM budget at hidden ",
        hidden,
        ", moe_dim ",
        moe_dim,
    )
