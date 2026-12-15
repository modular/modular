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
from std.sys.info import size_of
from qaic_std.vtcm import VTCMAllocator
from qaic_std.hmx import (
    HMXMatmulDims,
    QAicHMXDims,
    hmx_crouton_dims_from_flat,
    hmx_flat_dims_yd,
    HMX_ALIGNMENT,
)

from ..utils import DRAGONFLY_VTCM_BYTES

# A DMA staging uses 32-row chunks matching one HMX_M slice.
comptime _A_CHUNK_ROWS: Int = 32


struct HmxTileDescriptors:
    """Shared HMX flat/crouton dimension descriptors for a matmul tile.

    Identical across all three DragonflyMatmulUniversal backends: derived purely from
    the (mc, kc, nc) tile shape, independent of VTCM allocation order. Each
    backend `__init__` builds one of these and copies the descriptors into its
    own fields.
    """

    var ac_chunk_flat: QAicHMXDims
    var ac_chunk_cr: QAicHMXDims
    var dims: HMXMatmulDims

    def __init__(out self, mc: Int, kc: Int, nc: Int):
        var chunk_flat = hmx_flat_dims_yd(_A_CHUNK_ROWS, kc)
        self.ac_chunk_flat = chunk_flat
        self.ac_chunk_cr = hmx_crouton_dims_from_flat(chunk_flat)
        self.dims = HMXMatmulDims(mc, nc, kc)


# The target's VTCM, of which a 256 KiB slack absorbs allocator alignment
# padding. Shared by `generic_batch_size` (max tile-batch) and `generic_max_mc`
# (max MC at fixed KC/NC) so the budget lives in one place.
comptime GENERIC_VTCM_TOTAL: Int = DRAGONFLY_VTCM_BYTES
comptime GENERIC_VTCM_SLACK: Int = 256 * 1024

# `MatmulGenericVtcm` leaves the VTCM base to the HMX bias init.
comptime _HMX_BIAS_RESERVE: Int = HMX_ALIGNMENT


@inline(.always)
def generic_batch_size(mc: Int, kc: Int, nc: Int) -> Int:
    """Largest tile-batch that fits `MatmulGenericVtcm`'s VTCM budget.

    Dragonfly QAIC (AIC100 / hexagonv68). The generic-batch k-loop reorders to
    (k-outer, tile-inner): for each k it croutonizes A ONCE and sweeps a BATCH of
    output tiles (all sharing this NSP's current m-row), accumulating each tile
    into its OWN persistent crouton-domain partial sum. That needs `batch_size`
    simultaneous C accumulators, so `batch_size` is bounded by VTCM. The
    fixed-plus-per-tile footprint (bytes, fp16 = ×2) is

        A: Ac_raw + Ac_crouton        = 2·mc·kc·2 = 4·mc·kc   (no ring: A is
           croutonized once per k-slice then read-only for the tile sweep)
        B: Bc_raw0..3 + Bc_crouton    = 5·kc·nc·2 = 10·kc·nc  (depth-4 ring)
        Cc_crouton (shared landing pad) = mc·nc·2 = 2·mc·nc
        batch_size · Cc_out slot        = batch_size · mc·nc·2

    plus the HMX_ALIGNMENT base reserve R, so batch_size ≤ (budget − R −
    4·mc·kc − 10·kc·nc − 2·mc·nc) / (2·mc·nc). Every buffer size is a
    multiple of HMX_ALIGNMENT (mc/kc/nc are all HMX-tile multiples), so
    allocation adds no padding and this accounting is exact.

    The caller clamps the result to the actual n-tile count (a batch never spans
    more than one m-row's worth of tiles) and to ≥ 1.
    """
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    var fixed = _HMX_BIAS_RESERVE + 4 * mc * kc + 10 * kc * nc + 2 * mc * nc
    var per_tile = 2 * mc * nc
    var bs = (budget - fixed) // per_tile
    if bs < 1:
        bs = 1
    return bs


@inline(.always)
def generic_max_mc(kc: Int, nc: Int, mc_cap: Int) -> Int:
    """Largest MC (multiple of HMX_M=32, <= `mc_cap`) whose `MatmulGenericVtcm`
    footprint fits the VTCM budget with at least batch_size=1.

    Dragonfly QAIC (AIC100 / hexagonv68). For callers that MUST fix KC/NC (e.g. an
    externally-prepacked crouton grid whose tile geometry cannot be renegotiated)
    the only free tiling knob left is MC. `generic_batch_size` clamps to >= 1 and
    so cannot report overflow; this inverts the same budget for the bs=1
    footprint (`R + 4·MC·KC + 10·KC·NC + 4·MC·NC <= budget`, R the base
    reserve) to find the largest admissible MC:

        MC <= (budget - R - 10·KC·NC) / (4·KC + 4·NC)

    A large fixed KC (e.g. gate/up's single-K-tile KC=2816) makes the depth-4 B
    ring (`10·KC·NC`) dominate the budget, forcing a small MC — one scheduler
    row-tile then becomes several serial internal m-sub-tiles, which the generic
    backend already supports (`num_m_tiles = ceildiv(M_pad, MC)`). Returns a
    multiple of 32, >= 32 (the smallest HMX tile) even if that overflows — the
    caller should treat < 32-feasible as a hard error. Single source of truth
    for the budget is the `GENERIC_VTCM_*` module constants shared with
    `generic_batch_size`.
    """
    comptime HMX_M: Int = 32
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    var mc = (min(mc_cap, budget) // HMX_M) * HMX_M
    if mc < HMX_M:
        mc = HMX_M
    while mc > HMX_M:
        var fixed = _HMX_BIAS_RESERVE + 4 * mc * kc + 10 * kc * nc + 2 * mc * nc
        var per_tile = 2 * mc * nc
        if fixed + per_tile <= budget:
            break
        mc -= HMX_M
    return mc


# MATMUL_GENERIC_KIND auto-prepack dispatch threshold: run the in-kernel
# cross-NSP B-crouton prepack variant (b_auto_prepack=True kernel) instead of the
# fresh per-tile croutonize (both flags False) once num_m_tiles >= this. The
# prepack croutonizes each unique (k, n) B tile ONCE and shares it across NSPs;
# that one-time cost only pays off when enough m-rows amortize it. Measured
# crossover (Gemma4-31B weight shapes, fp16, b_transposed, 16 NSPs, per-iter
# sync): num_m_tiles=2 is a clear loss, =8 is break-even and mixed by shape,
# and =16 and =32 are clear wins on all 6 shapes. 16 is the smallest tile count
# where every measured shape wins, so it is the conservative no-regression
# threshold. Both variants
# consume RAW B (the prepack reads B_dev in-kernel), so this is a pure
# internal-strategy choice — it does NOT require packed_b input and does NOT
# touch the mo.matmul `not packed_b` assert. Shared by both matmul dispatchers
# (host adapter.mojo and device device_adapter.mojo) so their generic auto-prepack
# gate — and the b_scratch sizing that must cover it — stay in lockstep.
comptime GENERIC_BPACKED_MIN_M_TILES: Int = 16

# Wide-N override for the auto-prepack gate. The `num_m_tiles >= 16` crossover
# above was measured across the moderate-N Gemma4 weight shapes; it does NOT hold
# for very wide N. The fresh path re-croutonizes the WHOLE B panel once per
# m-tile, and that per-m-tile croutonize cost scales with the panel width
# (num_n_tiles * num_k * KC * NC ~ K*N). For a very wide panel the redundant
# croutonize dominates so heavily that it must be eliminated with far fewer
# m-tiles to amortize the one-time prepack: e.g. Gemma4 MLP_gate_up (N=43008,
# num_n_tiles=168) at M=2048 has only num_m_tiles=4, below the 16 gate, yet the
# fresh path croutonizes the 462 MB B panel 4x and runs slower than its own
# M=8192 prepack point. So also take the
# prepack when the panel is at least this many n-tiles wide and there are >= 2
# m-tiles to amortize it. 128 n-tiles (N >= ~32768) selects MLP_gate_up while
# leaving the moderate-N shapes (QKV num_n=64, QK num_n=72, o/down num_n=21) on
# the fresh path, where the 16-tile crossover already governs them.
comptime GENERIC_BPACKED_WIDE_N_TILES: Int = 128


@inline(.always)
def generic_use_prepack(num_m_tiles: Int, num_n_tiles: Int) -> Bool:
    """Whether MATMUL_GENERIC_KIND should take the cross-NSP B-crouton prepack
    variant (`b_auto_prepack=True`) over the fresh per-tile croutonize.

    Single source of truth for the gate so all three call sites stay in lockstep:
    the host dispatcher (`adapter.mojo`), the device dispatcher's decision
    (`device_adapter.matmul_impl`), and its `b_scratch` sizing
    (`matmul_scratch_sizes`) — a decision/sizing mismatch would prepack into an
    undersized grid (an out-of-bounds write on the shared, poison-prone device).

    Fires when either enough m-rows amortize the one-time prepack
    (`num_m_tiles >= GENERIC_BPACKED_MIN_M_TILES`) or the B panel is wide enough
    that the per-m-tile redundant croutonize dominates even at a low m-tile count
    (`num_n_tiles >= GENERIC_BPACKED_WIDE_N_TILES` with `>= 2` m-tiles to amortize).
    See the two threshold constants for the measured crossovers.
    """
    return num_m_tiles >= GENERIC_BPACKED_MIN_M_TILES or (
        num_m_tiles >= 2 and num_n_tiles >= GENERIC_BPACKED_WIDE_N_TILES
    )


@inline(.always)
def generic_b_scratch_elems(
    kc: Int, nc: Int, num_n_tiles: Int, num_k_tiles: Int, num_cores: Int
) -> Int:
    """Element count (fp16) of the shared DDR B-crouton grid for the b_packed
    MATMUL_GENERIC_KIND cross-NSP prepack.

    Dragonfly QAIC. One `KC×NC` crouton slot per (k, n) tile — a SINGLE shared
    tile-major grid (tiles ordered (k, n_idx), stride num_n_tiles), NOT one grid
    per NSP. `_prepack_b_into_scratch` croutonizes B into it ONCE (all NSPs
    round-robin over disjoint (k, n) tiles, a cross-NSP barrier fences the
    writes), then every NSP reads its needed (k, n) tiles back from the grid
    instead of re-croutonizing B per (m-row, NSP). The device-side slot address
    is `(k·num_n_tiles + n_idx)·kc·nc` elems — the exact offset `_dma_b`'s
    b_packed=True consumer computes. `num_cores` is retained in the signature
    (call-site parity) but does not scale the size (the grid is NSP-independent).
    """
    return num_k_tiles * num_n_tiles * kc * nc


struct MatmulGenericVtcm:
    """Per-NSP VTCM layout for the generic (MATMUL_GENERIC_KIND) batch k-loop.

    Dragonfly QAIC (AIC100 / hexagonv68) — SM-agnostic HMX/HVX/DMA thread model.

    Every NSP owns a disjoint block of output tiles (no cross-NSP multicast, no
    shared operand). The k-loop is reordered to (k-outer, tile-inner): a BATCH of
    output tiles that all share this NSP's current m-row is processed together,
    so for each k-slice A is DMA-loaded + croutonized EXACTLY ONCE and reused by
    every tile in the batch (A depends only on (m, k), and every batch tile
    shares the m-row). This eliminates the per-tile A re-croutonization that
    dominated the old per-tile loop when many n-tiles land on one NSP.

    Buffer layout (all HMX_ALIGNMENT-aligned, via `VTCMAllocator`):
      (reserved)   HMX_ALIGNMENT (the HMX bias init writes at the VTCM base)
      Ac_raw       MC × KC × 2   (A DMA staging; the next k-slice's A lands here
                                 while HMX runs)
      Ac_crouton   MC × KC × 2   (A crouton, the matmul LHS operand; written once
                                 per k-slice, then READ-ONLY for the whole tile
                                 sweep — no ring/ping-pong needed)
      Bc_raw0..3   KC × NC × 2   each (B DMA staging, DEPTH-4 ring: tile j of
                                 the batch's (k, tile) sequence uses lane j % 4)
      Bc_crouton   KC × NC × 2   (B crouton, coupled single, per-tile)
      Cc_crouton   MC × NC × 2   (shared HMX matmul landing pad; reused post-loop
                                 as each tile's crouton→row-major unpack dest)
      Cc_out       batch_size × MC × NC × 2  (one persistent crouton-domain
                                 accumulator per tile in the batch — `cc_out(i)`)

    Total VTCM footprint: HMX_ALIGNMENT + 4·MC·KC + 10·KC·NC +
    (batch_size + 1)·2·MC·NC bytes, kept within the VTCM budget by
    `generic_batch_size` (which solves for the largest feasible batch_size
    given MC/KC/NC).

    B ring depth-4: the 1-ahead prefetch of tile j + 1 lands in a lane last
    read by tile j - 3, never in a lane a concurrent croutonize reads.

    Base reserve: the HMX bias init writes 256 bytes at the VTCM base before
    every matmul, so no buffer that is in flight across an HMX call, and no
    LHS crouton operand (the HMX matmul reads garbage from one at offset 0),
    may sit there.
    """

    @__allow_legacy_any_origin_fields
    var Ac_raw: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Ac_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw0: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw1: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw2: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw3: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Cc_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Cc_out: Pointer[UInt8, MutUnsafeAnyOrigin]

    # Byte stride between consecutive Cc_out accumulator slots (= MC·NC·2).
    var cc_stride: Int

    var ac_chunk_flat: QAicHMXDims
    var ac_chunk_cr: QAicHMXDims
    var dims: HMXMatmulDims

    def __init__(out self, mc: Int, kc: Int, nc: Int, batch_size: Int):
        var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
        var ac_bytes = mc * kc * 2
        var bc_bytes = kc * nc * 2
        var cc_bytes = mc * nc * 2
        _ = vtcm.alloc(_HMX_BIAS_RESERVE)
        self.Ac_raw = vtcm.alloc(ac_bytes)
        self.Ac_crouton = vtcm.alloc(ac_bytes)
        self.Bc_raw0 = vtcm.alloc(bc_bytes)
        self.Bc_raw1 = vtcm.alloc(bc_bytes)
        self.Bc_raw2 = vtcm.alloc(bc_bytes)
        self.Bc_raw3 = vtcm.alloc(bc_bytes)
        self.Bc_crouton = vtcm.alloc(bc_bytes)
        self.Cc_crouton = vtcm.alloc(cc_bytes)
        # One Cc_out accumulator per batch tile, contiguous (each slot is
        # HMX_ALIGNMENT-sized so the block stays per-slot aligned).
        var bs = batch_size
        if bs < 1:
            bs = 1
        self.Cc_out = vtcm.alloc(cc_bytes * bs)
        self.cc_stride = mc * nc * 2
        var desc = HmxTileDescriptors(mc, kc, nc)
        self.ac_chunk_flat = desc.ac_chunk_flat
        self.ac_chunk_cr = desc.ac_chunk_cr
        self.dims = desc.dims

    @inline(.always)
    def cc_out(self, i: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        """Pointer to batch tile `i`'s persistent crouton-domain accumulator."""
        return self.Cc_out.unsafe_offset(i * self.cc_stride)
