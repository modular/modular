# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Provides a GPU argmax of logits plus a bias over the inner-most dimension."""


from std.bit import next_power_of_two
from max.gpu import (
    WARP_SIZE,
    block_dim,
    block_idx,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.sync import barrier
import max.gpu.primitives.warp as warp
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    pdl_launch_config,
)
from std.math import abs, align_down, ceildiv, exp, iota, log
from std.math.uutils import ufloordiv
from std.sys import align_of, size_of
from std.utils.numerics import inf, isfinite, neg_inf

from max.gpu.host import DeviceContext
from max.runtime.tracing import Trace, TraceLevel, trace_arg
from layout import (
    Coord,
    Idx,
    TensorLayout,
    TensorEngine,
    TileTensor,
    row_major,
)
from nn.topk import TopK_2, _block_reduce_topk, _topk_dead_val


# Elements each thread pulls per loop trip, as a multiple of the vector width.
# The (value, index) update is loop-carried, so without a widened trip a warp
# keeps only one load in flight and the scan runs at HBM-latency rate rather
# than at bandwidth. Four 128-bit loads per trip is enough to saturate a
# streaming CTA while staying well inside the 64-register budget at 1024
# threads.
comptime _ARGMAX_UNROLL = 4

# Row bytes per scan block. One block saturates at the per-SM load rate, so
# long rows have to be split across blocks to reach device bandwidth; the
# split costs one extra (tiny) combine launch, which is why short rows are
# left on a single block.
comptime _ARGMAX_BYTES_PER_BLOCK = 32 * 1024

# Cap on slices per row so the combine stays one block of at most 1024
# threads and the scratch stays negligible.
comptime _ARGMAX_MAX_SPLITS = 64


@inline(.always)
def _argmax_vec_update[
    dtype: DType, simd_width: Int
](
    mut best_vals: SIMD[dtype, simd_width],
    mut best_idxs: SIMD[.int32, simd_width],
    vals: SIMD[dtype, simd_width],
    base: Int,
):
    """Folds one loaded vector into the per-lane running (max, index).

    The comparison is strict so that, scanning indices in increasing order,
    the lowest index wins a tie. NaN never compares greater and is therefore
    ignored, matching `TopK_2.insert`.
    """
    comptime lane_offsets = iota[.int32, simd_width]()
    var better = vals.gt(best_vals)
    best_vals = better.select(vals, best_vals)
    best_idxs = better.select(lane_offsets + Int32(base), best_idxs)


@inline(.always)
def _argmax_scan[
    dtype: DType,
    simd_width: Int,
    unroll: Int,
    alignment: Int,
](
    row: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    num_elements: Int,
    tid: Int,
    block_size: Int,
    mut best_vals: SIMD[dtype, simd_width],
    mut best_idxs: SIMD[.int32, simd_width],
):
    """Streams one row once, accumulating a per-lane (max, index)."""
    var lane_stride = block_size * simd_width
    var trip = lane_stride * unroll
    var num_trips = num_elements // trip
    var vec_end = align_down(num_elements, simd_width)

    for t in range(num_trips):
        var offset = t * trip + tid * simd_width
        var staged = Array[SIMD[dtype, simd_width], unroll](
            fill=SIMD[dtype, simd_width](_topk_dead_val[dtype, True]())
        )
        comptime for u in range(unroll):
            staged[u] = row.unsafe_load[width=simd_width, alignment=alignment](
                offset + u * lane_stride
            )
        comptime for u in range(unroll):
            _argmax_vec_update[dtype](
                best_vals, best_idxs, staged[u], offset + u * lane_stride
            )

    var i = num_trips * trip + tid * simd_width
    while i + simd_width <= vec_end:
        _argmax_vec_update[dtype](
            best_vals,
            best_idxs,
            row.unsafe_load[width=simd_width, alignment=alignment](i),
            i,
        )
        i += lane_stride


@inline(.always)
def _argmax_collapse_lanes[
    dtype: DType, simd_width: Int
](
    best_vals: SIMD[dtype, simd_width],
    best_idxs: SIMD[.int32, simd_width],
) -> TopK_2[dtype, True]:
    """Collapses per-lane running (max, index) pairs into one.

    Lanes hold indices from different trips, so the tie-break has to compare
    indices explicitly rather than rely on lane order.
    """
    var partial = TopK_2[dtype, True]()
    comptime for lane in range(simd_width):
        var val = best_vals[lane]
        var idx = Int(best_idxs[lane])
        if val > partial.u or (val == partial.u and idx < partial.p):
            partial.u = val
            partial.p = idx
    return partial


@inline(.always)
def _argmax_block_partial[
    dtype: DType, simd_width: Int, unroll: Int
](
    row: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    begin: Int,
    count: Int,
    aligned: Bool,
    tid: Int,
    block_size: Int,
) -> TopK_2[dtype, True]:
    """Reduces `row[begin : begin + count]` to one (max, global index)."""
    var best_vals = SIMD[dtype, simd_width](_topk_dead_val[dtype, True]())
    var best_idxs = SIMD[.int32, simd_width](0)
    var chunk = row.unsafe_offset(begin)

    if aligned:
        _argmax_scan[
            dtype,
            simd_width,
            unroll,
            align_of[SIMD[dtype, simd_width]](),
        ](chunk, count, tid, block_size, best_vals, best_idxs)
    else:
        _argmax_scan[dtype, simd_width, unroll, align_of[Scalar[dtype]]()](
            chunk, count, tid, block_size, best_vals, best_idxs
        )

    var partial = _argmax_collapse_lanes[dtype](best_vals, best_idxs)

    # Ragged tail: fewer than `simd_width` elements, all at higher indices
    # than anything scanned above, so a strict insert keeps first-index.
    var vec_end = align_down(count, simd_width)
    if tid < count - vec_end:
        partial.insert(chunk.unsafe_offset(vec_end + tid)[], vec_end + tid)

    partial.p += begin
    return partial


@inline(.always)
def _argmax_block_sum(val: Float32) -> Float32:
    """Sums `val` across the block at a runtime block size; `block.sum`
    needs a comptime one. The total is valid on warp 0 only.
    """
    comptime num_warps = 1024 // WARP_SIZE
    var warp_sum = warp.sum(val)
    @__address_space(.shared)
    var sums_storage = Array[Float32, num_warps](uninitialized=True)
    var sums = sums_storage.unsafe_ptr()
    if lane_id() == 0:
        sums.unsafe_offset(warp_id())[] = warp_sum
    barrier()
    var total = Float32(0)
    if thread_idx.x < ufloordiv(block_dim.x, WARP_SIZE):
        total = sums.unsafe_offset(thread_idx.x)[]
    # Callers run this twice back-to-back; a fast warp's next write must
    # not land while warp 0 still reads this call's slots.
    barrier()
    return warp.sum(total)


@inline(.always)
def _block_broadcast_thread0(val: Float32) -> Float32:
    """Broadcasts thread 0's `val` to every thread; `block.max` needs a
    comptime block size. A trailing barrier keeps the slot readable.
    """
    @__address_space(.shared)
    var slot = Array[Float32, 1](uninitialized=True)
    var slot_ptr = slot.unsafe_ptr()
    if thread_idx.x == 0:
        slot_ptr[] = val
    barrier()
    var result = slot_ptr[]
    barrier()
    return result


@__name(t"argmax_combine_{dtype}_{out_idx_type}")
def _argmax_combine_kernel[
    dtype: DType,
    out_idx_type: DType,
    OutIdxLayoutType: TensorLayout,
    OutIdxEngine: TensorEngine,
    ScoresLayoutType: TensorLayout,
    ScoresEngine: TensorEngine,
    with_score: Bool,
](
    out_idxs: TileTensor[
        mut=True,
        out_idx_type,
        OutIdxLayoutType,
        MutAnyOrigin,
        Engine=OutIdxEngine,
    ],
    part_vals: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    part_idxs: ImmPointer[Int32, ImmAnyOrigin],
    part_sums: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    out_scores: TileTensor[
        mut=True, .float32, ScoresLayoutType, MutAnyOrigin, Engine=ScoresEngine
    ],
    num_splits_arg: Int32,
):
    """Reduces one row's per-slice winners to the final index.

    With `with_score`, also rescales each slice's excluded-mass statistics
    to the row's winning max and writes `-log(sum_exp + ties - 1)`, the
    score `top_token_logit` gives for a float32 sum with a finite max. A
    row whose max is `+inf`, or with no finite element, scores `+inf`;
    `top_token_logit` skips `+inf` elements, so that rule is this
    kernel's own.

    Parameters:
        dtype: Element type of the values.
        out_idx_type: Output index dtype.
        OutIdxLayoutType: Layout of the output indices.
        OutIdxEngine: Engine of the output indices.
        ScoresLayoutType: Layout of the output scores.
        ScoresEngine: Engine of the output scores.
        with_score: Also write the per-row score.

    Args:
        out_idxs: One index per row.
        part_vals: Per-slice winning values from the scan kernel.
        part_idxs: Per-slice winning indices from the scan kernel.
        part_sums: With `with_score`, per-slice `(exp-sum, tie count)`
            pairs from the scan kernel; unused otherwise.
        out_scores: With `with_score`, one score per row: `top_token_logit`
            of the float32 sum when its max is finite, and `+inf` (this
            kernel's rule) when the sum holds `+inf` or has no finite
            element; unused otherwise.
        num_splits_arg: Slices per row.
    """
    var num_splits = Int(num_splits_arg)
    var row_id = block_idx.x
    var tid = thread_idx.x
    var base = row_id * num_splits

    with PDL():
        # Slices are scanned in increasing index order and carry global
        # indices, so a strict insert plus the block reduce's lowest-index
        # tie-break reproduces a single-pass first-index scan.
        var partial = TopK_2[dtype, True]()
        for i in range(tid, num_splits, block_dim.x):
            partial.insert(
                part_vals.unsafe_offset(base + i)[],
                Int(part_idxs.unsafe_offset(base + i)[]),
            )

        var total = _block_reduce_topk[ascending=True](partial)

        comptime if with_score:
            comptime assert (
                dtype.is_floating_point()
            ), "the score combine runs in the values' dtype"
            # The topk reduce leaves its result on lane 0 only, so
            # broadcast the row max before joining the slices to it.
            var row_max = _block_broadcast_thread0(Float32(total.u))
            # Flash join to the row max: a lost slice folds its ties
            # into its exp-sum, rescaled by exp(slice_max - row_max).
            var sum_exp = Scalar[dtype](0)
            var ties = Scalar[dtype](0)
            for i in range(tid, num_splits, block_dim.x):
                var slice_max = part_vals.unsafe_offset(base + i)[]
                var slice_sum = part_sums.unsafe_offset(2 * (base + i))[]
                var slice_ties = part_sums.unsafe_offset(2 * (base + i) + 1)[]
                if slice_max > neg_inf[dtype]():
                    if slice_max == Scalar[dtype](row_max):
                        sum_exp += slice_sum
                        ties += slice_ties
                    else:
                        sum_exp += (slice_sum + slice_ties) * exp(
                            slice_max - Scalar[dtype](row_max)
                        )
            var block_sum = _argmax_block_sum(Float32(sum_exp))
            var block_ties = _argmax_block_sum(Float32(ties))
            if tid == 0:
                var mass = block_sum + (block_ties - 1)
                var score = inf[.float32]()
                # A +inf row max makes the argmax certain, and the gathered
                # statistics are not scaled to it, so they must not be used.
                if block_ties > 0 and row_max < inf[.float32]():
                    score = -log(mass)
                out_scores.reshape(row_major(out_scores.num_elements())).store(
                    Coord(row_id), score
                )

        if tid == 0:
            out_idxs.reshape(row_major(out_idxs.num_elements())).store(
                Coord(row_id), Int(total.p).cast[out_idx_type]()
            )


# ===-----------------------------------------------------------------------===#
# argmax of logits + bias
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _argmax_score_update[
    simd_width: Int, //
](
    vals: SIMD[.float32, simd_width],
    best_vals: SIMD[.float32, simd_width],
    mut sum_exp: SIMD[.float32, simd_width],
    mut ties: SIMD[.float32, simd_width],
):
    """Folds one vector into the per-lane excluded-mass statistics.

    `best_vals` must already hold the running maxima, so `vals` above the
    old max rescales `sum_exp` to the new one, folding the old tie count
    in like the top-token monoid's flash update. NaN and `-inf` lanes
    contribute nothing. A `+inf` lane enters no statistic: it raises
    `best_vals` in `_argmax_vec_update`, leaving `sum_exp` scaled to the
    previous finite max, which is why the combine scores a `+inf` row as
    `+inf`. `_top_token_accumulate` is not reused because `nn/` must not
    depend on `graph_compiler/builtin_kernels`.
    """
    comptime zero = SIMD[.float32, simd_width](0)
    comptime one = SIMD[.float32, simd_width](1)
    var real = isfinite(vals)
    var raised = real & vals.gt(best_vals)
    var tied = real & vals.eq(best_vals)
    var below = real & vals.lt(best_vals)
    # Both exp terms are exp(-|vals - best|): the below lanes' add and
    # the raised lanes' rescale, so one exp serves the whole vector.
    var term = exp(-abs(vals - best_vals))
    var rescaled = (sum_exp + ties) * term
    var added = below.select(term, zero)
    sum_exp = raised.select(rescaled, sum_exp + added)
    ties = raised.select(one, ties + tied.select(one, zero))


@inline(.always)
def _argmax_biased_scan[
    dtype: DType,
    bias_dtype: DType,
    simd_width: Int,
    unroll: Int,
    alignment: Int,
    bias_alignment: Int,
    logits_layout: TensorLayout,
    logits_engine: TensorEngine,
    bias_layout: TensorLayout,
    bias_engine: TensorEngine,
    with_score: Bool,
](
    logits: TileTensor[
        dtype, logits_layout, ImmAnyOrigin, Engine=logits_engine
    ],
    bias: TileTensor[bias_dtype, bias_layout, ImmAnyOrigin, Engine=bias_engine],
    row_id: Int,
    position: Int,
    col_begin: Int,
    num_elements: Int,
    tid: Int,
    block_size: Int,
    mut best_vals: SIMD[.float32, simd_width],
    mut best_idxs: SIMD[.int32, simd_width],
    mut sum_exp: SIMD[.float32, simd_width],
    mut ties: SIMD[.float32, simd_width],
):
    """Like `_argmax_scan`, over `logits + bias` added in float32.

    Reads `logits[row_id, position, col_begin:]` and `bias[row_id, col_begin:]`.
    With `with_score`, also keeps each lane's flash exp-sum of the elements
    strictly below its running max (`sum_exp`, scaled to the max while it
    is finite) and its count of elements equal to it (`ties`), the
    statistics the excluded mass `sum_exp + ties - 1` needs. For a finite
    row max they give `top_token_logit` of the float32 sum; the combine
    scores a row whose sum holds `+inf` as `+inf` by its own rule.
    """
    var lane_stride = block_size * simd_width
    var trip = lane_stride * unroll
    var num_trips = num_elements // trip
    var vec_end = align_down(num_elements, simd_width)

    for t in range(num_trips):
        var offset = t * trip + tid * simd_width
        var staged = Array[SIMD[dtype, simd_width], unroll](
            fill=SIMD[dtype, simd_width](0)
        )
        var staged_bias = Array[SIMD[bias_dtype, simd_width], unroll](
            fill=SIMD[bias_dtype, simd_width](0)
        )
        comptime for u in range(unroll):
            staged[u] = logits.load[
                width=simd_width, alignment=alignment, invariant=False
            ]((row_id, position, col_begin + offset + u * lane_stride))
            staged_bias[u] = bias.load[
                width=simd_width, alignment=bias_alignment, invariant=False
            ]((row_id, col_begin + offset + u * lane_stride))
        comptime for u in range(unroll):
            var vals = (
                staged[u].cast[.float32]() + staged_bias[u].cast[.float32]()
            )
            comptime if with_score:
                # Before the vec update, so `best_vals` still holds the
                # running max the flash statistics are scaled to.
                _argmax_score_update(vals, best_vals, sum_exp, ties)
            _argmax_vec_update[.float32](
                best_vals, best_idxs, vals, offset + u * lane_stride
            )

    var i = num_trips * trip + tid * simd_width
    while i + simd_width <= vec_end:
        var vals = (
            logits.load[width=simd_width, alignment=alignment, invariant=False](
                (row_id, position, col_begin + i)
            ).cast[.float32]()
            + bias.load[
                width=simd_width, alignment=bias_alignment, invariant=False
            ]((row_id, col_begin + i)).cast[.float32]()
        )
        comptime if with_score:
            _argmax_score_update(vals, best_vals, sum_exp, ties)
        _argmax_vec_update[.float32](best_vals, best_idxs, vals, i)
        i += lane_stride


@__name(t"argmax_biased_scan_{dtype}_{bias_dtype}")
def _argmax_biased_scan_kernel[
    dtype: DType,
    bias_dtype: DType,
    simd_width: Int,
    unroll: Int,
    logits_layout: TensorLayout,
    logits_engine: TensorEngine,
    bias_layout: TensorLayout,
    bias_engine: TensorEngine,
    with_score: Bool,
](
    logits: TileTensor[
        dtype, logits_layout, ImmAnyOrigin, Engine=logits_engine
    ],
    bias: TileTensor[bias_dtype, bias_layout, ImmAnyOrigin, Engine=bias_engine],
    part_vals: MutPointer[Float32, MutAnyOrigin],
    part_idxs: MutPointer[Int32, MutAnyOrigin],
    part_sums: MutPointer[Float32, MutAnyOrigin],
    num_elements_arg: Int32,
    position_arg: Int32,
    split_len_arg: Int32,
    num_splits_arg: Int32,
    aligned_arg: Int32,
):
    """Streams one slice of one row of `logits + bias` and emits its winner.

    Row `r` reads `logits[r, position_arg, :]`, so the caller can pick one
    position out of a `[rows, positions, n]` tensor without a copy.

    Parameters:
        dtype: Element type of the logits.
        bias_dtype: Element type of the bias.
        simd_width: Elements per vector load.
        unroll: Vector loads issued back to back per loop trip.
        logits_layout: Layout of the logits.
        logits_engine: Engine of the logits.
        bias_layout: Layout of the bias.
        bias_engine: Engine of the bias.
        with_score: Also emit the slice's excluded-mass statistics.

    Args:
        logits: `[rows, positions, n]` logits.
        bias: `[rows, n]` bias.
        part_vals: Per-slice winning float32 values, `rows * num_splits`.
        part_idxs: Per-slice winning indices, row-relative.
        part_sums: With `with_score`, per-slice `(exp-sum below the
            slice max, count of elements equal to it)`, scaled to that
            max; unused otherwise.
        num_elements_arg: Length of each row.
        position_arg: Position of `logits` to read.
        split_len_arg: Elements per slice, a multiple of `simd_width`.
        num_splits_arg: Slices per row.
        aligned_arg: Non-zero when vector loads may assume vector alignment
            on both inputs.
    """
    var num_elements = Int(num_elements_arg)
    var row_id = block_idx.x
    var split = block_idx.y
    var tid = thread_idx.x

    var begin = min(split * Int(split_len_arg), num_elements)
    var count = min(Int(split_len_arg), num_elements - begin)

    var best_vals = SIMD[.float32, simd_width](_topk_dead_val[.float32, True]())
    var best_idxs = SIMD[.int32, simd_width](0)
    var sum_exp = SIMD[.float32, simd_width](0)
    var ties = SIMD[.float32, simd_width](0)
    with PDL():
        if aligned_arg != 0:
            _argmax_biased_scan[
                dtype,
                bias_dtype,
                simd_width,
                unroll,
                align_of[SIMD[dtype, simd_width]](),
                align_of[SIMD[bias_dtype, simd_width]](),
                logits_layout,
                logits_engine,
                bias_layout,
                bias_engine,
                with_score,
            ](
                logits,
                bias,
                row_id,
                Int(position_arg),
                begin,
                count,
                tid,
                block_dim.x,
                best_vals,
                best_idxs,
                sum_exp,
                ties,
            )
        else:
            _argmax_biased_scan[
                dtype,
                bias_dtype,
                simd_width,
                unroll,
                align_of[Scalar[dtype]](),
                align_of[Scalar[bias_dtype]](),
                logits_layout,
                logits_engine,
                bias_layout,
                bias_engine,
                with_score,
            ](
                logits,
                bias,
                row_id,
                Int(position_arg),
                begin,
                count,
                tid,
                block_dim.x,
                best_vals,
                best_idxs,
                sum_exp,
                ties,
            )

        var partial = _argmax_collapse_lanes[.float32](best_vals, best_idxs)
        # The thread's scalar excluded-mass statistics: its lanes' sums
        # rescaled to their own maxima, plus the ragged tail below.
        var tail_sum = Float32(0)
        var tail_ties = Float32(0)
        # Ragged tail, as in `_argmax_block_partial`.
        var vec_end = align_down(count, simd_width)
        if tid < count - vec_end:
            var tail_val = (
                rebind[Scalar[dtype]](
                    logits.load[invariant=False](
                        (row_id, Int(position_arg), begin + vec_end + tid)
                    )
                ).cast[.float32]()
                + rebind[Scalar[bias_dtype]](
                    bias.load[invariant=False]((row_id, begin + vec_end + tid))
                ).cast[.float32]()
            )
            comptime if with_score:
                # Fold the tail against the thread's collapsed max with
                # the same flash update, before the insert raises it.
                var thread_max = partial.u
                if isfinite(tail_val) and tail_val > thread_max:
                    tail_sum = (tail_sum + tail_ties) * exp(
                        thread_max - tail_val
                    )
                    tail_ties = 1
                elif isfinite(tail_val) and tail_val == thread_max:
                    tail_ties += 1
                elif isfinite(tail_val):
                    tail_sum += exp(tail_val - thread_max)
            partial.insert(tail_val, vec_end + tid)
        partial.p += begin

        var total = _block_reduce_topk[ascending=True](partial)
        comptime if with_score:
            # The topk reduce leaves its result on lane 0 only, so
            # broadcast the block max before joining the lanes to it.
            var block_max = _block_broadcast_thread0(total.u)
            # Flash join to the block max: a lost lane folds its ties
            # into its exp-sum, rescaled by exp(lane_max - block_max).
            var lane_max = best_vals
            var live = lane_max.gt(
                SIMD[.float32, simd_width](neg_inf[.float32]())
            )
            var tied = lane_max.eq(SIMD[.float32, simd_width](block_max))
            var rescale = live.select(
                exp(lane_max - block_max), SIMD[.float32, simd_width](0)
            )
            var lane_sum = tied.select(
                sum_exp, (sum_exp + ties) * rescale
            ).reduce_add()
            var lane_ties = tied.select(
                ties, SIMD[.float32, simd_width](0)
            ).reduce_add()
            var tail_scale = Float32(0)
            if partial.u > neg_inf[.float32]():
                tail_scale = exp(partial.u - block_max)
            if partial.u == block_max:
                lane_sum += tail_sum
                lane_ties += tail_ties
            else:
                lane_sum += (tail_sum + tail_ties) * tail_scale
            var block_sum = _argmax_block_sum(lane_sum)
            var block_ties = _argmax_block_sum(lane_ties)
            if tid == 0:
                var slot = row_id * Int(num_splits_arg) + split
                part_sums.unsafe_offset(2 * slot)[] = block_sum
                part_sums.unsafe_offset(2 * slot + 1)[] = block_ties
        if tid == 0:
            var slot = row_id * Int(num_splits_arg) + split
            part_vals.unsafe_offset(slot)[] = total.u
            part_idxs.unsafe_offset(slot)[] = Int32(total.p)


def argmax_with_bias_gpu[
    dtype: DType,
    bias_dtype: DType,
    output_type: DType,
    with_score: Bool = False,
](
    ctx: DeviceContext,
    logits: TileTensor[dtype, ...],
    bias: TileTensor[bias_dtype, ...],
    position: Int,
    output: TileTensor[mut=True, output_type, ...],
    scores: TileTensor[mut=True, .float32, ...] = TileTensor(
        MutPointer[Scalar[.float32], MutAnyOrigin].unsafe_dangling(),
        row_major(Idx[0]),
    ),
) raises:
    """Takes the argmax of one position's logits plus a per-row bias.

    For each row `r`, writes the index of the largest
    `float32(logits[r, position, i]) + float32(bias[r, i])`. Both inputs
    are upcast to float32 in registers and added there, which is exact for
    16-bit inputs, so the result is the same as materializing the float32 sum
    and taking its argmax: the lowest index wins a tie, NaN never wins,
    and a row with nothing above -inf reports 0. No input is copied or
    relaid out: the kernel reads `logits[:, position, :]` in place.

    With `with_score`, also writes `-log(excluded_mass)` over the float32
    sum, where the excluded mass is the exp-sum of the elements strictly
    below the row max plus the count of its ties minus one: the score
    `top_token_logit` gives when the row max is finite. A row whose sum
    holds `+inf` or has no finite element scores `+inf`, a rule of this
    kernel's own, since `top_token_logit` skips `+inf` elements. Each split
    keeps its own partial statistics and the combine rescales them by the
    winning max, so a finite score matches a float32 host reference within
    rounding.
    With `with_score` off the launch is the same code as without the
    option.

    Parameters:
        dtype: Element type of the logits.
        bias_dtype: Element type of the bias.
        output_type: Element type of the output indices.
        with_score: Also write the per-row score.

    Args:
        ctx: Device context for launching the kernels.
        logits: `[rows, positions, n]` logits, contiguous.
        bias: `[rows, n]` bias, contiguous.
        position: Which position of `logits` to read, in `[0, positions)`.
        output: `[rows]` output indices.
        scores: With `with_score`, `[rows]` output scores; unused
            otherwise.
    """
    comptime assert logits.rank == 3, "logits must be rank 3"
    comptime assert bias.rank == 2, "bias must be rank 2"
    comptime assert output.rank == 1, "output must be rank 1"
    comptime if with_score:
        comptime assert scores.rank == 1, "scores must be rank 1"

    var shape = logits.layout.shape_coord()
    var bias_shape = bias.layout.shape_coord()
    var num_rows = Int(shape[0])
    var positions = Int(shape[1])
    var num_elements = Int(shape[2])

    def trace_information() {imm} -> String:
        return String(";").join(
            Span(
                [
                    trace_arg("logits", shape, dtype),
                    trace_arg("bias", bias_shape, bias_dtype),
                    String(t"position={position}"),
                ]
            )
        )

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "argmax_with_bias_gpu",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        if position < 0 or position >= positions:
            raise Error(
                "argmax_with_bias_gpu: position ",
                position,
                " is outside [0, ",
                positions,
                ")",
            )
        if Int(bias_shape[0]) != num_rows or Int(bias_shape[1]) != num_elements:
            raise Error("argmax_with_bias_gpu: bias must be [rows, n]")
        if Int(output.layout.shape_coord()[0]) != num_rows:
            raise Error("argmax_with_bias_gpu: output must be [rows]")
        comptime if with_score:
            if Int(scores.layout.shape_coord()[0]) != num_rows:
                raise Error("argmax_with_bias_gpu: scores must be [rows]")
        if num_rows == 0 or num_elements == 0:
            return
        if num_elements > Int(Int32.max):
            raise Error(
                "argmax_with_bias_gpu: inner dimension exceeds the int32 index"
                " range"
            )

        # Eight 16-bit elements per load; the float32 sum stays in registers.
        comptime simd_width = 8

        # Split rows by bytes read, counting both inputs.
        var row_bytes = num_elements * (
            size_of[Scalar[dtype]]() + size_of[Scalar[bias_dtype]]()
        )
        var num_splits = min(
            ceildiv(row_bytes, _ARGMAX_BYTES_PER_BLOCK),
            max(Int(ctx.default_device_info.sm_count) // num_rows, 1),
        )
        num_splits = min(max(num_splits, 1), _ARGMAX_MAX_SPLITS)
        var split_len = (
            ceildiv(ceildiv(num_elements, num_splits), simd_width) * simd_width
        )

        var logits_ptr = logits.unsafe_ptr().unsafe_offset(
            position * num_elements
        )
        var aligned = (
            num_elements % simd_width == 0
            and logits_ptr.is_aligned_to[.of[SIMD[dtype, simd_width]]()]()
            and bias.unsafe_ptr().is_aligned_to[
                .of[SIMD[bias_dtype, simd_width]]()
            ]()
        )

        comptime warp_size = ctx.default_device_info.warp_size
        var block_size = min(
            next_power_of_two(ceildiv(split_len, simd_width)), 1024
        )
        block_size = max(block_size, warp_size)
        # Scans with both vocabularies static fully unroll the loop and keep
        # every SIMD accumulator in registers, using 70--77 registers per
        # thread on B200, exceeding the 64-register budget at 1024 threads.
        # Use 512 threads for these specializations; keep other specializations
        # on their existing launch sizes. The score accumulators add two more
        # SIMD registers per lane, so every with_score scan takes the cap.
        comptime if (
            ctx.target.is_nvidia_gpu()
            and (
                with_score
                or (
                    logits.LayoutType._shape_types[2].is_static_value
                    and bias.LayoutType._shape_types[1].is_static_value
                )
            )
        ):
            block_size = min(block_size, 512)
        var combine_block_size = max(next_power_of_two(num_splits), warp_size)
        comptime if ctx.target.is_apple_gpu():
            block_size = warp_size
            combine_block_size = warp_size

        var part_vals = ctx.enqueue_create_buffer[.float32](
            num_rows * num_splits
        )
        var part_idxs = ctx.enqueue_create_buffer[.int32](num_rows * num_splits)

        comptime scan_kernel = _argmax_biased_scan_kernel[
            dtype,
            bias_dtype,
            simd_width,
            _ARGMAX_UNROLL,
            type_of(logits).LayoutType,
            type_of(logits).Engine,
            type_of(bias).LayoutType,
            type_of(bias).Engine,
            with_score,
        ]
        comptime combine_kernel = _argmax_combine_kernel[
            .float32,
            output_type,
            output.LayoutType,
            type_of(output).Engine,
            type_of(scores).LayoutType,
            type_of(scores).Engine,
            with_score,
        ]

        comptime if with_score:
            # Each split's (exp-sum, tie count) pair, scaled to its max.
            var part_sums = ctx.enqueue_create_buffer[.float32](
                2 * num_rows * num_splits
            )
            ctx.enqueue_function[scan_kernel](
                logits.as_unsafe_any_origin(),
                bias.as_unsafe_any_origin(),
                part_vals,
                part_idxs,
                part_sums,
                Int32(num_elements),
                Int32(position),
                Int32(split_len),
                Int32(num_splits),
                Int32(1) if aligned else Int32(0),
                execution_config=pdl_launch_config(
                    grid_dim=(num_rows, num_splits),
                    block_dim=block_size,
                    pdl_level=PDLLevel.ON,
                ),
            )
            ctx.enqueue_function[combine_kernel](
                output,
                part_vals,
                part_idxs,
                part_sums,
                scores,
                Int32(num_splits),
                execution_config=pdl_launch_config(
                    grid_dim=num_rows,
                    block_dim=combine_block_size,
                    pdl_level=PDLLevel.ON,
                ),
            )
            _ = part_sums^
        else:
            ctx.enqueue_function[scan_kernel](
                logits.as_unsafe_any_origin(),
                bias.as_unsafe_any_origin(),
                part_vals,
                part_idxs,
                MutPointer[Scalar[.float32], MutAnyOrigin].unsafe_dangling(),
                Int32(num_elements),
                Int32(position),
                Int32(split_len),
                Int32(num_splits),
                Int32(1) if aligned else Int32(0),
                execution_config=pdl_launch_config(
                    grid_dim=(num_rows, num_splits),
                    block_dim=block_size,
                    pdl_level=PDLLevel.ON,
                ),
            )
            ctx.enqueue_function[combine_kernel](
                output,
                part_vals,
                part_idxs,
                ImmPointer[Scalar[.float32], ImmAnyOrigin].unsafe_dangling(),
                scores,
                Int32(num_splits),
                execution_config=pdl_launch_config(
                    grid_dim=num_rows,
                    block_dim=combine_block_size,
                    pdl_level=PDLLevel.ON,
                ),
            )

        _ = part_vals^
        _ = part_idxs^
