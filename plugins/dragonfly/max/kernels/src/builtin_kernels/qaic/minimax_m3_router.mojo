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
"""MiniMax-M3.1's router phases: the gate GEMV, the sigmoid, the bias and
the top-k.

M3.1 routes with a sigmoid gate plus an expert score correction bias
(`SigmoidTopKRouter`, `max/python/max/nn/legacy/moe/sigmoid_router.py`). Per
token:

```text
logits  = router_in @ gate_w^T            [rows, 6144] x [6144, 128]
scores  = sigmoid(logits)
biased  = scores + e_score_correction_bias
picks   = top 4 of biased, descending; a tie goes to the lower expert index
weights = scores[picks] / sum(scores[picks]) * routed_scaling_factor   (2.0)
```

The graph runs that as five dispatches -- a GEMV with a sigmoid epilogue, an
fp16 `mo.top_k`, a `reduce.add`, two gathers -- in fp16 throughout. These
phases run it inside one launch with less rounding: the gate weight and the
hidden state are fp16, as dragonfly's GEMV and HMX matmul require, the correction
bias is the checkpoint's f32 and is added unrounded, and everything past the
multiply-accumulate is f32, so the only rounding left is the two fp16 gate
operands'.

Two phases, which a caller separates by `global_barrier` exactly as
`gemma4_moe_route.mojo` separates its own, whose GEMV and top-k they reuse
(`minimax_m3_router_moe.mojo`'s decode launch and the MoE segment megakernel,
`m31_moe_segment.mojo`, are the callers):

1. The router GEMV, the `E` output columns dealt across cores and threads with
   every core staging all `rows` router inputs, fp16 operands through
   `fmac_sf_hf` and an f32 `reduce_add`, the logits stored f32 (that fused
   kernel stores its `scores` as fp16; these phases need the f32).
2. The rest of the router, rows across cores and threads: `sigmoid` in f32 on
   `exp_approx_fp32` (a logit past the exponential's range scoring exactly 0,
   as the reference's own f32 sigmoid underflows to there), the bias added in
   f32, the top 4 of the 128 biased scores, and the weights from the unbiased
   f32 scores (no `biased - bias` reconstruction).

A row's logits are produced by every core but consumed by one, and VTCM is
private to an NSP, so they meet in the `[rows, num_experts]` f32 DDR scratch
the caller owns as an opaque output: 4 KB against the 1.6 MB the gate weight
streams.

Every rank routes over all 128 experts and holds a slice of every expert
(tensor-parallel experts), so a pick's group is its own index.

Rows: the in-kernel GEMV is sized for `ROUTE_GEMV_MAX_ROWS` (8) rows, the
band `mo.matmul` routes small M through (`_GEMV_BATCH_M_MAX`). Prefill rows
take the HMX matmul for the gate instead, which writes fp16 logits, and
`minimax_m3_router_prefill_kernel` runs phase 2 over them.
"""


from std.math import align_up, ceildiv, min
from std.memory import bitcast
from std.sys import simd_width_of
from std.utils.numerics import min_finite

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.sync import sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator

from .matmul.adapter import _GEMV_BATCH_M_MAX
from .softmax.exp import exp_approx_fp32
from .softmax.reduce import reduce_add
from .topk import _core_row_range, _topk_row
from .utils import fmac_sf_hf
from qaic_max.dma import DMAOps

comptime ROUTE_GEMV_MAX_ROWS: Int = _GEMV_BATCH_M_MAX
"""The rows the in-kernel router GEMV serves, bound to the fp16 batched-GEMV
band `mo.matmul` routes small M through, as `gemma4_moe_route.mojo` binds its
own."""

comptime NUM_EXPERTS: Int = 128
"""M3.1's routed expert count, the gate's output width."""

comptime TOP_K: Int = 4
"""The experts each token selects."""

comptime ROUTED_SCALING_FACTOR: Float32 = 2.0
"""The scale the renormalized routing weights carry."""

# The GEMV's K step, in fp16 lanes per HVX vector, and -- from the target --
# the fp32 width every phase past the GEMV runs at.
comptime _KV: Int = 64
comptime _VF: Int = simd_width_of[
    DType.float32, target=default_qaic_accelerator()
]()

# HVX compute threads per NSP: 4 on ai100, 8 on ai200. The HMX thread and
# the DMA thread take no part in either phase, so their ids never appear here.
comptime _NUM_COMPUTE_THREADS: Int = num_hvx_threads()

# Per-thread VTCM regions in the routing phase: the logits row, the unbiased
# scores, the biased copy the top-k consumes, the f32 bias, and the top-k's
# values and indices.
comptime _ROW_REGIONS: Int = 6

# The prefill routing phase adds one: the fp16 logits row before widening.
comptime _ROW_REGIONS_PREFILL: Int = 7

# Logits below this are clamped before the exponential (`_router_row`), whose
# exponent-field shift would otherwise wrap into a negative magnitude -- and so
# into a score of 1 -- past a logit of about -89.1. The clamp keeps the
# approximation's argument inside the range it is written for; the score a
# floored logit carries comes from the flush behind the sigmoid, which weighs it
# as the reference does (see `_router_row`). In the sliver between -88.72 and
# -88 the reference still has a subnormal score while this kernel weighs it 0,
# so a row whose every pick lands there is the one row the two can disagree on;
# no real gate produces one.
comptime _LOGIT_FLOOR: Float32 = -88.0


# ===----------------------------------------------------------------------=== #
# Phase 1: the router GEMV, its logits left f32.
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def _router_gemv_rows(
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    a_vtcm: Pointer[Float16, MutUnsafeAnyOrigin],
    w_vtcm: Pointer[Float16, MutUnsafeAnyOrigin],
    num_rows: Int,
    a_row_elems: Int,
    K: Int,
    E: Int,
    n0: Int,
    n_count: Int,
):
    """`logits[m, n0 + j] = a[m] . w[j]` for every staged row `m` and this
    thread's `n_count` gate rows: the fp16 GEMV's own multiply-accumulate and
    reduction (`fmac_sf_hf` + `reduce_add`, as `gemv_impl` spells them), so
    each logit equals the unfused GEMV's accumulator to the bit. That kernel
    stores the accumulator rounded to fp16; this one stores it whole, because
    the sigmoid and the bias add behind it are f32."""
    var k_vecs = K // _KV
    for j in range(n_count):
        var w_row = w_vtcm.unsafe_offset(j * K)
        for m in range(num_rows):
            var a_row = a_vtcm.unsafe_offset(m * a_row_elems)
            var acc = SIMD[.float32, _KV](0)
            for k_vec in range(k_vecs):
                var k_off = k_vec * _KV
                acc = fmac_sf_hf[.float16, _KV](
                    acc,
                    a_row.unsafe_load[width=_KV](k_off),
                    w_row.unsafe_load[width=_KV](k_off),
                )
            logits.unsafe_offset(m * E + n0 + j)[] = reduce_add(acc)[0]


@inline(.never)
def _router_phase_gemv[
    num_cores: Int, E: Int
](
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_w: Pointer[Float16, MutUnsafeAnyOrigin],
    num_rows: Int,
    K: Int,
):
    """Every core stages all `num_rows` router inputs -- the gate reads every
    row -- and each HVX thread then owns a contiguous slice of the `E` gate
    rows, as `gemv_impl` deals them. The logits go straight to the scratch
    DDR: the routing phase runs on another core, and VTCM is private to an
    NSP. HVX threads only, `sync_hvx_threads` between the staging and the
    arithmetic."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    # The GEMV steps K one fp16 vector at a time.
    debug_assert(K % _KV == 0, "the router GEMV's K must be a 64 multiple")

    var vtcm = VTCMAllocator()
    var a_row_bytes = align_up(K * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(num_rows * a_row_bytes)
    # `ceildiv`, as the reference deals the columns: the last core's slice is
    # clamped at E below, so an expert count that does not divide over the
    # grid loses nothing.
    var rows_per_nsp = ceildiv(E, effective_num_cores)
    var rows_per_thread = ceildiv(rows_per_nsp, _NUM_COMPUTE_THREADS)
    # One weight slice per thread, in one allocation: the threads of a core
    # share the bump region, so each thread's slice is its own.
    var w_bytes = align_up(rows_per_thread * K * 2, HVX_VECTOR_SIZE)
    var w_all = vtcm.alloc(_NUM_COMPUTE_THREADS * w_bytes)
    var my_w = w_all.unsafe_offset(thread_id * w_bytes)

    if thread_id == 0:
        var ha = DMAOps.submit_2d_unsafe(
            0,
            router_in.unsafe_bitcast[UInt8](),
            a_vtcm,
            UInt32(num_rows),
            UInt32(K * 2),
            UInt32(a_row_bytes),
            UInt32(K * 2),
            True,
            0,
        )
        _ = DMAOps.wait(ha)
    sync_hvx_threads(UInt32(thread_id))

    var nsp_start = core_id * rows_per_nsp
    var nsp_end = min(nsp_start + rows_per_nsp, E)
    var t_start = nsp_start + thread_id * rows_per_thread
    var t_end = min(t_start + rows_per_thread, nsp_end)
    var n_count = t_end - t_start
    if n_count <= 0:
        return
    # The slice is `rows_per_thread * K * 2` bytes, which at K's 6144 and a grid
    # narrower than the target's runs past what a single DMA descriptor's 16-bit
    # size field carries (8 rows, about 98 KB): `num_cores` is a parameter, so
    # the transfer goes through the chunked copy helper rather than one
    # `submit_linear`. The served route uses the default width, where the slice
    # is a single chunk and the helper submits the descriptor this call used to;
    # a caller that passes a smaller grid gets its whole slice rather than a
    # truncated one -- a path the default grid never takes. One wait covers
    # either case, since the helper makes the last chunk of a split copy its
    # ordering point.
    var hw = DMAOps.submit_linear_copy(
        UInt32(thread_id),
        gate_w.unsafe_offset(t_start * K).unsafe_bitcast[UInt8](),
        n_count * K * 2,
        my_w,
        0,
    )
    _ = DMAOps.wait(hw)
    _router_gemv_rows(
        logits,
        a_vtcm.unsafe_bitcast[Float16](),
        my_w.unsafe_bitcast[Float16](),
        num_rows,
        a_row_bytes // 2,
        K,
        E,
        t_start,
        n_count,
    )


# ===----------------------------------------------------------------------=== #
# Phase 2: sigmoid, bias, top-k and weights, per row.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _router_row[
    E: Int, TOP_K: Int, scaling: Float32
](
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    scores: Pointer[Float32, MutUnsafeAnyOrigin],
    scan: Pointer[Float32, MutUnsafeAnyOrigin],
    vals: Pointer[Float32, MutUnsafeAnyOrigin],
    idx: Pointer[Int32, MutUnsafeAnyOrigin],
    picks_row: Pointer[Int32, MutUnsafeAnyOrigin],
    groups_row: Pointer[Int32, MutUnsafeAnyOrigin],
    weights_row: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """One token's `E` logits through the sigmoid, the bias, the top-k and
    the weights, writing its `TOP_K` picks, groups and weights.

    `scores` keeps the unbiased f32 scores -- what the weights divide by, so
    no `biased - bias` reconstruction rounds them again -- and `scan` the
    biased copy the top-k consumes, which `_topk_row` overwrites as it takes
    each pick.

    Three kinds of lane can never be selected, and all three are moved to
    `min_finite[float32]` in `scan`: a lane whose logit is NaN (the GPU
    reference's NaN, which fails every comparison, and `exp_approx_fp32`
    cannot carry through -- its own range clamp is a NaN-swallowing `max`),
    and a biased score that is NaN or -inf (an f32 -inf bias). A NaN would
    otherwise poison the scan's max; a -inf left in place would let its
    `-inf` overwrite of a taken entry read as the same entry again. The lowest
    finite f32 is below every real score here -- scores are in [0, 1] plus the
    bias -- so such a lane is picked only when the row holds fewer than
    `TOP_K` selectable experts at all.

    A lane dead through its logit also scores 0, where the reference's NaN
    would poison the renormalization; a lane dead through its bias keeps the
    unbiased score the reference gives it, since only the selection reads the
    bias.
    """
    comptime assert E % _VF == 0, "num_experts must be a multiple of the f32"
    comptime E_VECS = E // _VF

    var one = SIMD[.float32, _VF](1.0)
    var zero = SIMD[.float32, _VF](0.0)
    var logit_floor = SIMD[.float32, _VF](_LOGIT_FLOOR)
    var dead_vec = SIMD[.float32, _VF](min_finite[.float32]())
    var sign_bit = SIMD[.uint32, _VF](0x7FFFFFFF)
    var inf_bits = SIMD[.uint32, _VF](0x7F800000)
    var neg_inf_bits = SIMD[.uint32, _VF](0xFF800000)

    for v in range(E_VECS):
        var off = v * _VF
        var x = logits.unsafe_load[width=_VF](off)
        var x_bits = bitcast[.uint32, _VF](x)
        var nan = (x_bits & sign_bit).gt(inf_bits)
        # Clamp from below before the exp. `exp_approx_fp32` rebuilds its
        # exponent by shifting the rounded power into the f32 exponent field,
        # so an argument past the top of that field shifts into the sign bit --
        # by logit -89.1 -- and comes back as a negative magnitude, which the
        # reciprocal below turns into a score of 1; this keeps the argument `-x`
        # at or below 88, inside the range the approximation is written for. A
        # `select`, not `min`, so that a NaN logit survives to be marked dead
        # below.
        var floored = x.lt(logit_floor)
        var xc = floored.select(logit_floor, x)
        # HVX has no fp32 divide, so this is a scalar libcall per lane. The
        # in-tree Newton reciprocal (`rcp_approx_fp32`, `softmax/exp.mojo`)
        # costs ~8 vector ops instead; the scores here are renormalized and
        # compared rather than accumulated, so its last bits cannot move a
        # pick.
        # TODO(HWB-777): take it if a row profile shows this, rather than the
        # top-k, dominating the routing phase.
        var s = one / (one + exp_approx_fp32(-xc))
        # Flush the score to 0 on exactly the lanes the clamp touched. Every
        # floored logit scores the same subnormal, 6.05e-39, where the
        # reference's f32 sigmoid has underflowed to exactly 0 (`exp(-x)`
        # overflows f32 below -88.72), so without this a row whose picks are all
        # floored would renormalize four subnormals into about 0.5 each instead
        # of the reference's 0, and two distinct sub-floor logits would differ
        # by a subnormal rather than tie. With it the row's total is 0 and its
        # weights are the reference's, and the two logits tie through their
        # biases, as the reference's own all-zero scores do. A NaN logit is
        # zeroed by the same select, through the `nan` term rather than the
        # `floored` one.
        s = (nan | floored).select(zero, s)
        scores.unsafe_store[width=_VF](off, s)
        var b = s + bias.unsafe_load[width=_VF](off)
        var b_bits = bitcast[.uint32, _VF](b)
        var dead = (
            nan | (b_bits & sign_bit).gt(inf_bits) | b_bits.eq(neg_inf_bits)
        )
        scan.unsafe_store[width=_VF](off, dead.select(dead_vec, b))

    _topk_row[.float32, _VF](scan, vals, idx, E, TOP_K)

    var total: Float32 = 0
    for k in range(TOP_K):
        total += scores.unsafe_offset(Int(idx.unsafe_offset(k)[]))[]
    for k in range(TOP_K):
        var pick = Int(idx.unsafe_offset(k)[])
        picks_row.unsafe_offset(k)[] = Int32(pick)
        groups_row.unsafe_offset(k)[] = Int32(pick)
        # The graph's own order: divide by the picks' sum, then scale, in f32;
        # a selection that sums to zero weighs zero rather than 0 / 0.
        var w = Float16(0)
        if total > Float32(0):
            w = Float16((scores.unsafe_offset(pick)[] / total) * scaling)
        weights_row.unsafe_offset(k)[] = w


@inline(.never)
def _router_phase_route[
    num_cores: Int, E: Int, TOP_K: Int, scaling: Float32
](
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    groups: Pointer[Int32, MutUnsafeAnyOrigin],
    weights: Pointer[Float16, MutUnsafeAnyOrigin],
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    num_rows: Int,
):
    """Rows across cores and threads, each row whole on one thread. Every
    thread stages its own copy of the `[E]` f32 bias, which keeps the row loop
    free of barriers along with the rows themselves. HVX threads only."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    # The live NSP count, not the requested one: the runtime clamps a launch to
    # the device's NSPs and `npu_num_cores` reports what survived, so a
    # partition taken from `num_cores` would hand rows to a core that never ran
    # and leave them unwritten, with no error. `matmul/adapter.mojo` spells out
    # the same rule for its own row split.
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var rows_this_core, start_row = _core_row_range(
        core_id, num_rows, effective_num_cores
    )
    # A thread whose row slice is empty stages nothing: its VTCM regions are
    # its own, and the rows stride by the core's thread count.
    if rows_this_core <= thread_id:
        return

    var vtcm = VTCMAllocator()
    var row_bytes = align_up(E * 4, HVX_VECTOR_SIZE)
    var scratch = vtcm.alloc(_NUM_COMPUTE_THREADS * _ROW_REGIONS * row_bytes)
    var mine = scratch.unsafe_offset(thread_id * _ROW_REGIONS * row_bytes)
    var logits_v = mine.unsafe_bitcast[Float32]()
    var scores_v = mine.unsafe_offset(row_bytes).unsafe_bitcast[Float32]()
    var scan_v = mine.unsafe_offset(2 * row_bytes).unsafe_bitcast[Float32]()
    var bias_v = mine.unsafe_offset(3 * row_bytes).unsafe_bitcast[Float32]()
    var vals_v = mine.unsafe_offset(4 * row_bytes).unsafe_bitcast[Float32]()
    var idx_v = mine.unsafe_offset(5 * row_bytes).unsafe_bitcast[Int32]()

    # The bias is an f32 operand, so the staging copy is the bias itself: the
    # add reads it as the checkpoint wrote it.
    var hb = DMAOps.submit_linear(
        UInt32(thread_id),
        bias.unsafe_bitcast[UInt8](),
        UInt32(E * 4),
        bias_v.unsafe_bitcast[UInt8](),
        True,
        0,
    )
    _ = DMAOps.wait(hb)

    for local_row in range(thread_id, rows_this_core, _NUM_COMPUTE_THREADS):
        var row = start_row + local_row
        var hl = DMAOps.submit_linear(
            UInt32(thread_id),
            logits.unsafe_offset(row * E).unsafe_bitcast[UInt8](),
            UInt32(E * 4),
            logits_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(hl)
        _router_row[E, TOP_K, scaling](
            logits_v,
            bias_v,
            scores_v,
            scan_v,
            vals_v,
            idx_v,
            picks.unsafe_offset(row * TOP_K),
            groups.unsafe_offset(row * TOP_K),
            weights.unsafe_offset(row * TOP_K),
        )


# ===----------------------------------------------------------------------=== #
# The prefill routing launch: the same leaf over the HMX matmul's fp16 logits.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _router_phase_route_prefill[
    num_cores: Int, E: Int, TOP_K: Int, scaling: Float32
](
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    groups: Pointer[Int32, MutUnsafeAnyOrigin],
    weights: Pointer[Float16, MutUnsafeAnyOrigin],
    logits_h: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    num_rows: Int,
):
    """`_router_phase_route` over fp16 logits: the same row split and the same
    leaf, but each row arrives as the HMX matmul's fp16 `[E]` row and is
    widened to f32 in this thread's VTCM before `_router_row` reads it. The
    fp16 rounding is the unfused graph's own, since that matmul is the kernel
    its gate projection lowers through. HVX threads only."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var core_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var rows_this_core, start_row = _core_row_range(
        core_id, num_rows, effective_num_cores
    )
    if rows_this_core <= thread_id:
        return

    var vtcm = VTCMAllocator()
    var row_bytes = align_up(E * 4, HVX_VECTOR_SIZE)
    var scratch = vtcm.alloc(
        _NUM_COMPUTE_THREADS * _ROW_REGIONS_PREFILL * row_bytes
    )
    var mine = scratch.unsafe_offset(
        thread_id * _ROW_REGIONS_PREFILL * row_bytes
    )
    var logits_h_v = mine.unsafe_bitcast[Float16]()
    var logits_v = mine.unsafe_offset(row_bytes).unsafe_bitcast[Float32]()
    var scores_v = mine.unsafe_offset(2 * row_bytes).unsafe_bitcast[Float32]()
    var scan_v = mine.unsafe_offset(3 * row_bytes).unsafe_bitcast[Float32]()
    var bias_v = mine.unsafe_offset(4 * row_bytes).unsafe_bitcast[Float32]()
    var vals_v = mine.unsafe_offset(5 * row_bytes).unsafe_bitcast[Float32]()
    var idx_v = mine.unsafe_offset(6 * row_bytes).unsafe_bitcast[Int32]()

    var hb = DMAOps.submit_linear(
        UInt32(thread_id),
        bias.unsafe_bitcast[UInt8](),
        UInt32(E * 4),
        bias_v.unsafe_bitcast[UInt8](),
        True,
        0,
    )
    _ = DMAOps.wait(hb)

    for local_row in range(thread_id, rows_this_core, _NUM_COMPUTE_THREADS):
        var row = start_row + local_row
        var hl = DMAOps.submit_linear(
            UInt32(thread_id),
            logits_h.unsafe_offset(row * E).unsafe_bitcast[UInt8](),
            UInt32(E * 2),
            logits_h_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(hl)
        # Widen the fp16 row to the f32 the leaf reads, one f32 vector at a
        # time: the load is half an HVX vector, the store a whole one.
        for off in range(0, E, _VF):
            logits_v.unsafe_store[width=_VF](
                off,
                logits_h_v.unsafe_load[width=_VF](off).cast[DType.float32](),
            )
        _router_row[E, TOP_K, scaling](
            logits_v,
            bias_v,
            scores_v,
            scan_v,
            vals_v,
            idx_v,
            picks.unsafe_offset(row * TOP_K),
            groups.unsafe_offset(row * TOP_K),
            weights.unsafe_offset(row * TOP_K),
        )


@inline(.never)
def minimax_m3_router_prefill_kernel[
    num_cores: Int, E: Int, TOP_K: Int, scaling: Float32
](
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    groups: Pointer[Int32, MutUnsafeAnyOrigin],
    weights: Pointer[Float16, MutUnsafeAnyOrigin],
    logits_h: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    num_rows: Int,
):
    """The prefill routing launch, enqueued after the HMX matmul that writes
    `logits_h`; consecutive enqueues on one context run in order."""
    _router_phase_route_prefill[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        scaling=scaling,
    ](picks, groups, weights, logits_h, bias, num_rows)
