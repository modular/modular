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
"""Implements a float-integer packed top-K kernel that jointly tracks values and indices in a single register."""

from std.bit import log2_floor
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_dim,
    block_idx,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.sync import barrier
from max.gpu.primitives import block
from max.gpu.primitives import warp
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
    wait_on_dependent_grids,
)
from max.gpu.host import DeviceContext
from max.gpu.memory import external_memory
from std.sys.info import (
    is_amd_gpu,
    is_apple_gpu,
)
from layout import (
    ComptimeInt,
    Coord,
    Idx,
    DefaultEngine,
    TensorLayout,
    TensorEngine,
    TileTensor,
    row_major,
)
from layout.layout import Layout
from std.math import align_up, ceildiv, gcd, exp, isfinite
from std.math.uutils import ufloordiv
from std.memory import bitcast, unsafe_stack_allocation
from std.atomic import Atomic, Ordering
from std.random import Random
from std.sys import align_of, simd_width_of, size_of
from max.runtime.tracing import Trace, TraceLevel, trace_arg
from std.utils.static_tuple import StaticTuple
from ..argmaxmin_gpu import _argmax_block_partial
from ..topk import _block_reduce_topk
from .coop_row import (
    COOP_SLOT_FLOATS,
    CoopRow,
    coop_group_size,
    coop_row_words,
)


@inline(.always)
def device_sampling_from_prob[
    vec_size: Int,
    block_size: Int,
    dtype: DType,
    deterministic: Bool = True,
](
    i: Int,
    d: Int,
    low: Float32,
    u: Float32,
    prob_vec: SIMD[.float32, vec_size],
    aggregate: Float32,
    sampled_id_sram: MutPointer[Int, _, address_space=.shared],
) -> Tuple[Float32, Int]:
    """Device-level sampling from probability distribution with atomic operations.

    Parameters:
        vec_size: Number of elements each thread loads per vectorized
            access.
        block_size: Number of threads per block.
        dtype: Element type of the probability distribution.
        deterministic: If True, use deterministic sampling (defaults to
            True).

    Args:
        i: Chunk iteration index used to compute element offsets within
            the row.
        d: Total number of elements in the row (vocabulary size).
        low: Lower-bound threshold; only probabilities greater than this
            value participate in sampling.
        u: Target cumulative probability to locate, scaled by the
            remaining mass `q`.
        prob_vec: Vector of probabilities for the current chunk.
        aggregate: Running sum of filtered probabilities from previously
            processed chunks.
        sampled_id_sram: Shared-memory slot holding the sampled index,
            updated via atomic minimum.

    Returns:
        Tuple of (new_aggregate, thread_local_max_valid_idx).
        The caller is responsible for reducing max_valid_idx across the block
        after all chunks are processed.
    """

    var tx = thread_idx.x

    # Step 1: Filter probabilities based on predicate (prob > low).
    var prob_gt_threshold = SIMD[.float32, vec_size]()
    var valid = SIMD[.bool, vec_size]()

    comptime for j in range(vec_size):
        var idx = (i * block_size + tx) * vec_size + j
        var passes_pred = prob_vec[j] > low
        prob_gt_threshold[j] = prob_vec[j] if passes_pred else 0.0
        valid[j] = passes_pred and (idx < d)

    # Step 2: Block reduce to get sum of filtered probabilities.
    var thread_sum = prob_gt_threshold.reduce_add()

    var aggregate_local = block.sum[
        block_size=block_size,
        broadcast=True,
    ](thread_sum)

    # Step 3: Check if we found the sampled index in this chunk.
    if aggregate + aggregate_local > u:
        # Step 4: Thread-local prefix sum.
        # Intra-SIMD prefix sum using shift operations.
        var local_inclusive_cdf = prob_gt_threshold  # Start with the values

        comptime for i in range(log2_floor(vec_size)):
            # Shift right by 2^i positions (filling with zeros)
            # and add to accumulate prefix sums.
            local_inclusive_cdf += local_inclusive_cdf.shift_right[2**i]()

        # Step 5: Block-level exclusive scan.
        var thread_total = local_inclusive_cdf[vec_size - 1]
        var prefix_from_prev_threads = block.prefix_sum[
            dtype=.float32,
            block_size=block_size,
            exclusive=True,
        ](thread_total)

        # Step 6: Compute global inclusive CDF.
        var global_inclusive_cdf = (
            local_inclusive_cdf + prefix_from_prev_threads
        )

        # Step 7: Find first index where cumulative > u using atomic min.
        comptime for j in range(vec_size):
            var idx = (i * block_size + tx) * vec_size + j
            if (global_inclusive_cdf[j] + aggregate > u) and valid[j]:
                # Atomic min to ensure we get the smallest index across all threads.
                Atomic.min(sampled_id_sram.unsafe_bitcast[Int32](), Int32(idx))
                break

        barrier()

    # Step 8: Compute thread-local max valid index (deferred to caller).
    var max_valid_idx = -1

    comptime for j in range(vec_size):
        var idx = (i * block_size + tx) * vec_size + j
        if valid[j]:
            max_valid_idx = idx

    return Tuple[Float32, Int](aggregate + aggregate_local, max_valid_idx)


@fieldwise_init
struct ValueCount[T: DType](Defaultable, TrivialRegisterPassable):
    """A struct that holds a value and a count, used for block reductions.

    This is useful for computing both the sum of values and the count
    of elements that satisfy a condition in a single reduction pass.

    Parameters:
        T: The DType of the value field.
    """

    var value: Scalar[Self.T] = 0
    var count: Int32 = 0

    def __add__(self, other: Self) -> Self:
        # Add two ValueCount instances (element-wise).
        return {self.value + other.value, self.count + other.count}

    def __iadd__(mut self, other: Self):
        # In-place addition of another ValueCount.
        self.value += other.value
        self.count += other.count


@inline(.always)
def _warp_reduce_value_count[T: DType](val: ValueCount[T]) -> ValueCount[T]:
    """Warp-level reduction for ValueCount using shuffle operations.

    Reduces both value and count fields across all lanes in a warp.

    Parameters:
        T: DType of the value field.

    Args:
        val: The ValueCount from this thread's lane.

    Returns:
        ValueCount with both fields reduced across the warp (only valid in lane 0).
    """
    var result = val

    comptime limit = log2_floor(WARP_SIZE)

    # Reduce across warp lanes using shuffle_down.
    comptime for i in reversed(range(limit)):
        comptime offset = 1 << i
        result.value += warp.shuffle_down(result.value, UInt32(offset))
        result.count += warp.shuffle_down(result.count, UInt32(offset))
    return result


@inline(.always)
def _block_reduce_value_count[
    T: DType,
    broadcast: Bool = False,
](val: ValueCount[T]) -> ValueCount[T]:
    """Block-level reduction for ValueCount struct.

    Reduces both value and count fields across all threads in a block.

    Parameters:
        T: DType of the value field.
        broadcast: If True, all threads get the reduced result.
                   If False, only thread 0 has the correct result.

    Args:
        val: The ValueCount from this thread.

    Returns:
        ValueCount with both fields reduced across the entire block.
        If broadcast=True, all threads get the same result.
        If broadcast=False, only thread 0 has the valid result.
    """
    comptime MAX_BLOCK_SIZE = 1024
    comptime assert (
        MAX_BLOCK_SIZE % WARP_SIZE == 0
    ), "block size must be a multiple of the warp size"

    comptime value_width = simd_width_of[Scalar[T]]()
    comptime count_width = simd_width_of[DType.int32]()

    @__address_space(.shared)
    var value_sram_storage = Array[
        Scalar[T], (MAX_BLOCK_SIZE // WARP_SIZE) * value_width
    ](uninitialized=True)
    var value_sram = value_sram_storage.unsafe_ptr()
    @__address_space(.shared)
    var count_sram_storage = Array[
        Int32, (MAX_BLOCK_SIZE // WARP_SIZE) * count_width
    ](uninitialized=True)
    var count_sram = count_sram_storage.unsafe_ptr()

    var warp = warp_id()
    comptime num_warps_needed = MAX_BLOCK_SIZE // WARP_SIZE

    var warp_accum = _warp_reduce_value_count(val)

    # Store warp-level results in shared memory (only lane 0 of each warp).
    if lane_id() == 0 and warp < num_warps_needed:
        value_sram.unsafe_offset(warp * value_width)[] = warp_accum.value
        count_sram.unsafe_offset(warp * count_width)[] = warp_accum.count
    barrier()

    # Each warp has reduced its own ValueCount in smem (value_sram and count_sram).
    # Below we perform block-level reduction (across all warps) to get final result.
    # Only the first N threads from warp 0 will have valid results in the corresponding
    # smem slots above and participate in the final warp-level reduction (e.g. if
    # block_size = 1024 and WARP_SIZE = 32, then only the first 32 threads from warp 0
    # will have valid results).
    var block_accum: ValueCount[T]
    var thread_in_final_warp = thread_idx.x < ufloordiv(block_dim.x, WARP_SIZE)

    if thread_in_final_warp:
        block_accum = {
            value = value_sram.unsafe_offset(lane_id() * value_width)[],
            count = count_sram.unsafe_offset(lane_id() * count_width)[],
        }
    else:
        # Initialize unused threads with zeros (identity for sum).
        block_accum = {value = Scalar[T](0), count = 0}

    # Perform final warp-level reduction.
    var result = _warp_reduce_value_count(block_accum)

    comptime if broadcast:
        if thread_idx.x == 0:
            value_sram[] = result.value
            count_sram[] = result.count

        barrier()

        result = {
            value = value_sram[],
            count = count_sram[],
        }

    # Without this, a warp that starts the caller's next reduction can
    # overwrite the slots while a lagging warp still reads this one's.
    barrier()

    return result


@__name(t"apply_min_p_mask_{dtype}_{block_size}")
def apply_min_p_mask_kernel[
    dtype: DType,
    block_size: Int,
](
    probs: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    min_p_arr: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    d: Int32,
):
    """Zero out probabilities below the per-row min_p threshold.

    Each block processes one batch row. Threads cooperatively find the
    row-wise max probability via a block reduction, compute the threshold
    as ``min_p * max_prob``, and then zero any element below it.

    Parameters:
        dtype: Element type of the `probs` buffer.
        block_size: Number of threads per block.

    Args:
        probs: Probability buffer [batch_size * _d], modified in-place.
        min_p_arr: Per-row min_p values [batch_size].
        d: Vocabulary size (row length).
    """
    var _d = Int(d)
    var tx = thread_idx.x
    var bx = block_idx.x
    var row_start = bx * _d

    var min_p_val = min_p_arr.unsafe_offset(bx)[]
    if min_p_val == 0.0:
        return

    # Pass 1: find thread-local max.
    var thread_max = Float32(-1e30)
    for i in range(tx, _d, block_size):
        thread_max = max(
            thread_max, Float32(probs.unsafe_offset(row_start + i)[])
        )

    # Block-level max reduction (broadcast result to all threads).
    var row_max = block.max[block_size=block_size, broadcast=True](thread_max)
    var threshold = min_p_val * row_max

    # Pass 2: zero out below threshold.
    for i in range(tx, _d, block_size):
        if Float32(probs.unsafe_offset(row_start + i)[]) < threshold:
            probs.unsafe_offset(row_start + i)[] = Scalar[dtype](0)


@inline(.always)
def _coop_max(x: SIMD, y: type_of(x)) -> type_of(x):
    return max(x, y)


@inline(.always)
def _coop_sum(x: SIMD, y: type_of(x)) -> type_of(x):
    return x + y


@inline(.always)
def _coop_first_argmax(x: SIMD, y: type_of(x)) -> type_of(x):
    """Combines (maximum, index) pairs held in lanes 0 and 1.

    Ranks fold in token order, so the strict comparison keeps the lowest index
    among tied maxima.
    """
    return y if y[0] > x[0] else x


@inline(.always)
def _block_reduce_cutoff_stats[
    block_size: Int, broadcast: Bool = True
](
    count0: Int32,
    count1: Int32,
    mass0: Float32,
    mass1: Float32,
    min_gt_low: Float32,
    max_le_high: Float32,
) -> Tuple[Int32, Int32, Float32, Float32, Float32, Float32]:
    """Fused block reduction for the cutoff search: 4 sums + min + max.

    Performs all six reductions in a single 2-barrier pass by casting the
    Int32 counts to Float32 (exact for counts up to 2^23).
    """

    @inline(.always)
    def _reduce_fn[
        dtype: DType, width: SIMDLength, reduction_idx: Int
    ](v: SIMD[dtype, width]) -> Scalar[dtype]:
        comptime if reduction_idx < 4:
            return warp.sum(v)
        elif reduction_idx == 4:
            return warp.min(v)
        else:
            return warp.max(v)

    var results = block._block_reduce[
        block_size,
        broadcast=broadcast,
    ](
        StaticTuple[Float32, 6](
            Float32(count0),
            Float32(count1),
            mass0,
            mass1,
            min_gt_low,
            max_le_high,
        ),
        initial_vals=StaticTuple[Float32, 6](
            0, 0, 0, 0, Float32.max_finite, Float32.min_finite
        ),
        warp_reduce_fn=_reduce_fn,
    )
    return (
        Int32(results[0]),
        Int32(results[1]),
        results[2],
        results[3],
        results[4],
        results[5],
    )


@inline(.always)
def _inverse_cdf_draw[
    vec_size: Int,
    block_size: Int,
    dtype: DType,
    deterministic: Bool,
    LoadVecFn: def(Int) -> SIMD[.float32, vec_size],
](
    d: Int,
    low: Float32,
    u: Float32,
    load_vec: LoadVecFn,
    sampled_id_sram: MutPointer[Int, _, address_space=.shared],
    last_valid_id_sram: MutPointer[Int, _, address_space=.shared],
) -> Int:
    """Draws the first index whose CDF over the weights above `low` passes `u`.

    The walk runs in index order, so a uniform maps to the same quantile of
    any row it draws from. When rounding puts `u` past the summed mass, the
    draw falls back to the last index above `low` that any walk has seen
    since the caller reset `last_valid_id_sram`.

    Returns:
        The drawn index, or -1 when no weight is above `low`.
    """
    var tx = thread_idx.x
    if tx == 0:
        sampled_id_sram[] = d
    barrier()

    var aggregate = Float32(0)
    var thread_max_valid = -1
    for i in range(ceildiv(d, block_size * vec_size)):
        var probs_vec = SIMD[.float32, vec_size](0)
        if (i * block_size + tx) * vec_size < d:
            probs_vec = load_vec((i * block_size + tx) * vec_size)
        var result = device_sampling_from_prob[
            vec_size, block_size, dtype, deterministic
        ](i, d, low, u, probs_vec, aggregate, sampled_id_sram)
        aggregate = result[0]
        thread_max_valid = max(thread_max_valid, result[1])
        if aggregate > u:
            break

    var block_max_valid = block.max[block_size=block_size, broadcast=False](
        Int32(thread_max_valid)
    )
    if tx == 0 and block_max_valid != -1:
        last_valid_id_sram[] = Int(block_max_valid)
    barrier()

    var sampled_id = sampled_id_sram[]
    if sampled_id == d:
        sampled_id = last_valid_id_sram[]
    return sampled_id


@inline(.always)
def _inverse_cdf_draw_coop[
    vec_size: Int,
    block_size: Int,
    dtype: DType,
    deterministic: Bool,
    coop_size: Int,
    LoadVecFn: def(Int) -> SIMD[.float32, vec_size],
    LoadOneFn: def(Int) -> Float32,
](
    d: Int,
    low: Float32,
    u: Float32,
    mut coop: CoopRow[coop_size],
    coop_ws: MutPointer[Int32, MutAnyOrigin],
    coop_table: MutPointer[Float32, _, address_space=.shared],
    vec_begin: Int,
    vec_end: Int,
    load_vec: LoadVecFn,
    load_one: LoadOneFn,
    sampled_id_sram: MutPointer[Int, _, address_space=.shared],
) -> Tuple[Int, Float32]:
    """Draws as `_inverse_cdf_draw` does from a row split across blocks.

    Each block scans a contiguous slice. Group-wide values keep every block
    on the same branch and barrier sequence.

    Returns:
        The drawn index and its weight, or `(-1, 0)` when no weight in the
        row is above `low`.
    """
    var tx = thread_idx.x

    # Float32 represents every vocabulary index exactly.
    var thread_sum = Float32(0)
    var thread_last = Float32(-1)
    for g in range(vec_begin + tx, vec_end, block_size):
        var v = load_vec(g * vec_size)
        comptime for j in range(vec_size):
            if v[j] > low:
                thread_sum += v[j]
                thread_last = Float32(g * vec_size + j)
    var slice_mass = block.sum[block_size=block_size, broadcast=True](
        thread_sum
    )
    var slice_last = block.max[block_size=block_size, broadcast=True](
        thread_last
    )
    var slice_last_val = Float32(0)
    if slice_last >= 0:
        slice_last_val = load_one(Int(slice_last))

    coop.gather[4](
        coop_ws,
        coop_table,
        SIMD[.float32, 4](slice_mass, slice_last, slice_last_val, 0),
    )

    # Rank order matches token order, so these are row-wide CDF prefixes.
    var prefix = Float32(0)
    var owner = -1
    var owner_base = Float32(0)
    var global_last = Float32(-1)
    var global_last_val = Float32(0)
    comptime for r in range(coop_size):
        var r_sum = coop_table.unsafe_offset(r * 4)[]
        var r_last = coop_table.unsafe_offset(r * 4 + 1)[]
        if owner < 0 and u < prefix + r_sum:
            owner = r
            owner_base = prefix
        prefix += r_sum
        if r_last > global_last:
            global_last = r_last
            global_last_val = coop_table.unsafe_offset(r * 4 + 2)[]

    if tx == 0:
        sampled_id_sram[] = d
    barrier()
    var found = SIMD[.float32, 2](-1, 0)
    if coop.rank == owner:
        var aggregate = owner_base
        var slice_vecs = vec_end - vec_begin
        for i in range(ceildiv(slice_vecs, block_size)):
            var probs_vec = SIMD[.float32, vec_size](0)
            var g = i * block_size + tx
            if g < slice_vecs:
                probs_vec = load_vec((vec_begin + g) * vec_size)
            var result = device_sampling_from_prob[
                vec_size, block_size, dtype, deterministic
            ](i, d, low, u, probs_vec, aggregate, sampled_id_sram)
            aggregate = result[0]
            if aggregate > u:
                break
        barrier()
        var sid = sampled_id_sram[]
        if sid < d:
            var gid = sid + vec_begin * vec_size
            found[0] = Float32(gid)
            found[1] = load_one(gid)

    var comb = coop.combine[2, _coop_max](coop_ws, coop_table, found)
    if comb[0] >= 0:
        return Tuple[Int, Float32](Int(comb[0]), comb[1])
    if global_last >= 0:
        # Rounding can put `u` beyond the summed mass.
        return Tuple[Int, Float32](Int(global_last), global_last_val)
    return Tuple[Int, Float32](-1, 0)


@inline(.always)
def _sampling_rejection_loop_coop[
    vec_size: Int,
    block_size: Int,
    dtype: DType,
    deterministic: Bool,
    coop_size: Int,
    LoadVecFn: def(Int) -> SIMD[.float32, vec_size],
    LoadOneFn: def(Int) -> Float32,
](
    d: Int,
    k: Int,
    p_eff: Float32,
    z: Float32,
    mut generator: Random,
    mut coop: CoopRow[coop_size],
    coop_ws: MutPointer[Int32, MutAnyOrigin],
    coop_table: MutPointer[Float32, _, address_space=.shared],
    vec_begin: Int,
    vec_end: Int,
    load_vec: LoadVecFn,
    load_one: LoadOneFn,
) -> Tuple[Int, Float32, Float32, Float32]:
    """Draws one token from a row split across blocks.

    Each block scans a contiguous slice. Group-wide values keep every block
    on the same branch and barrier sequence.
    """
    var tx = thread_idx.x
    @__address_space(.shared)
    var sampled_id_sram_storage = Array[Int, 1](uninitialized=True)
    var sampled_id_sram = sampled_id_sram_storage.unsafe_ptr()

    var sampled_id = 0
    var low = Float32(0)
    var high = Float32(1)
    var q = z
    var accepted_e = Float32(-1)

    while low < high:
        var u = generator.step_uniform()[0] * q
        var drawn = _inverse_cdf_draw_coop[
            vec_size, block_size, dtype, deterministic, coop_size
        ](
            d,
            low,
            u,
            coop,
            coop_ws,
            coop_table,
            vec_begin,
            vec_end,
            load_vec,
            load_one,
            sampled_id_sram,
        )
        if drawn[0] < 0:
            # Non-finite logits can leave the row without a valid token.
            sampled_id = 0
            break
        sampled_id = drawn[0]
        var pivot_0 = drawn[1]

        var pivot_1 = (pivot_0 + high) / 2.0

        var thread_count_0: Int32 = 0
        var thread_count_1: Int32 = 0
        var thread_mass_0 = Float32(0)
        var thread_mass_1 = Float32(0)
        for g in range(vec_begin + tx, vec_end, block_size):
            var v = load_vec(g * vec_size)
            comptime for j in range(vec_size):
                if v[j] > pivot_0:
                    thread_count_0 += 1
                    thread_mass_0 += v[j]
                if v[j] > pivot_1:
                    thread_count_1 += 1
                    thread_mass_1 += v[j]
        var stats = _block_reduce_cutoff_stats[block_size](
            thread_count_0,
            thread_count_1,
            thread_mass_0,
            thread_mass_1,
            Float32.max_finite,
            Float32.min_finite,
        )
        var combined = coop.combine[4, _coop_sum](
            coop_ws,
            coop_table,
            SIMD[.float32, 4](
                Float32(stats[0]),
                Float32(stats[1]),
                stats[2],
                stats[3],
            ),
        )
        var count_0 = Int32(combined[0])
        var count_1 = Int32(combined[1])
        var mass_0 = combined[2]
        var mass_1 = combined[3]

        # A zero top-p budget must still accept the argmax.
        if count_0 < Int32(k) and mass_0 <= p_eff:
            accepted_e = pivot_0
            break
        if count_1 < Int32(k) and mass_1 <= p_eff:
            low = pivot_0
            high = pivot_1
            q = mass_0
        else:
            low = pivot_1
            q = mass_1

    return Tuple[Int, Float32, Float32, Float32](sampled_id, low, accepted_e, q)


@inline(.always)
def _coop_sum_u64(x: SIMD, y: type_of(x)) -> type_of(x):
    """Adds the lane pairs of `x` and `y` as `UInt64` values.

    Fixed-point masses cross blocks inside the float publish slots bit for
    bit, so the group total is an integer sum that no block order can change.
    """
    comptime width = type_of(x).length
    return bitcast[type_of(x).dtype, width](
        bitcast[DType.uint64, width // 2](x)
        + bitcast[DType.uint64, width // 2](y)
    )


@inline(.always)
def _fixed_mass32[
    width: SIMDLength, //
](e: SIMD[.float32, width]) -> SIMD[.uint32, width]:
    """Returns each weight as a fixed-point mass: `e * 2^32`, truncated.

    Sums of these masses are exact integers in any order, so the draw does not
    depend on how a row is split across threads or blocks. NaN and negative
    weights carry no mass.
    """
    # `max` and `min` return the non-NaN operand, so NaN and negative weights
    # land on 0. The cap, the largest float below 2^32, keeps a weight of 1
    # inside `UInt32`.
    var scaled = min(
        max(e * _MASS_SCALE, SIMD[.float32, width](0)),
        SIMD[.float32, width](4294967040.0),
    )
    return scaled.cast[.uint32]()


@inline(.always)
def _fixed_mass[
    width: SIMDLength, //
](e: SIMD[.float32, width]) -> SIMD[.uint64, width]:
    """Returns `_fixed_mass32` widened for summing."""
    return _fixed_mass32(e).cast[.uint64]()


@inline(.always)
def _fixed_budget(p: Float32, z: UInt64) -> UInt64:
    """Returns the top-p budget `p * z` in fixed-point mass.

    A budget of `p >= 1` is unbounded, as in `_topp_budget`.
    """
    if p >= 1.0:
        return UInt64.max
    if p > 0.0:
        return UInt64(Float64(p) * Float64(z))
    return 0


@inline(.always)
def _draw_target(u: Float32, q: UInt64) -> UInt64:
    """Scales the uniform `u` to the remaining mass `q`."""
    return UInt64(Float64(u) * Float64(q))


@inline(.always)
def _block_reduce_masses[
    block_size: Int
](a: UInt64, b: UInt64, c: UInt64, d: UInt64) -> SIMD[.uint64, 4]:
    """Sums four `UInt64` counters over the block in one fused reduction."""

    @inline(.always)
    def _reduce_fn[
        dtype: DType, width: SIMDLength, reduction_idx: Int
    ](v: SIMD[dtype, width]) -> Scalar[dtype]:
        return warp.sum(v)

    var r = block._block_reduce[block_size, broadcast=True](
        StaticTuple[UInt64, 4](a, b, c, d),
        initial_vals=StaticTuple[UInt64, 4](0, 0, 0, 0),
        warp_reduce_fn=_reduce_fn,
    )
    return SIMD[.uint64, 4](r[0], r[1], r[2], r[3])


@inline(.always)
def _cdf_scan_chunk[
    vec_size: Int,
    block_size: Int,
](
    i: Int,
    d: Int,
    low: Float32,
    u: UInt64,
    prob_vec: SIMD[.float32, vec_size],
    aggregate: UInt64,
    sampled_id_sram: MutPointer[Int, _, address_space=.shared],
) -> Tuple[UInt64, Int]:
    """Scans one block-wide chunk of the weights above `low` for the draw `u`.

    Works in fixed-point mass, so the running total and the index it crosses
    `u` at are the same for every split of the row.

    Returns:
        The running total after this chunk and the thread-local last index
        above `low`. The caller reduces the latter across the block.
    """
    var tx = thread_idx.x
    var valid = prob_vec.gt(low)
    var mass = valid.select(_fixed_mass32(prob_vec), 0).cast[.uint64]()

    var chunk_mass = block.sum[block_size=block_size, broadcast=True](
        mass.reduce_add()
    )

    if aggregate + chunk_mass > u:
        var local_inclusive = mass
        comptime for s in range(log2_floor(vec_size)):
            local_inclusive += local_inclusive.shift_right[2**s]()
        var prefix = block.prefix_sum[block_size=block_size, exclusive=True](
            local_inclusive[vec_size - 1]
        )
        var inclusive = local_inclusive + prefix
        comptime for j in range(vec_size):
            var idx = (i * block_size + tx) * vec_size + j
            if (inclusive[j] + aggregate > u) and valid[j]:
                Atomic.min(sampled_id_sram.unsafe_bitcast[Int32](), Int32(idx))
                break
        barrier()

    var max_valid_idx = -1
    comptime for j in range(vec_size):
        if valid[j]:
            max_valid_idx = (i * block_size + tx) * vec_size + j
    return Tuple[UInt64, Int](aggregate + chunk_mass, max_valid_idx)


@inline(.always)
def _inverse_cdf_draw_exact[
    vec_size: Int,
    block_size: Int,
    LoadVecFn: def(Int) -> SIMD[.float32, vec_size],
](
    d: Int,
    low: Float32,
    u: UInt64,
    load_vec: LoadVecFn,
    sampled_id_sram: MutPointer[Int, _, address_space=.shared],
    last_valid_id_sram: MutPointer[Int, _, address_space=.shared],
) -> Int:
    """Draws the first index whose CDF over the weights above `low` passes `u`.

    The CDF is a sum of fixed-point masses, so `u` lands on the same index
    however the row is split. The walk runs in index order, so a uniform maps
    to the same quantile of any row it draws from. When `u` is past the summed
    mass, the draw falls back to the last index above `low` that any walk has
    seen since the caller reset `last_valid_id_sram`.

    Returns:
        The drawn index, or -1 when no weight is above `low`.
    """
    var tx = thread_idx.x
    if tx == 0:
        sampled_id_sram[] = d
    barrier()

    var aggregate = UInt64(0)
    var thread_max_valid = -1
    for i in range(ceildiv(d, block_size * vec_size)):
        var probs_vec = SIMD[.float32, vec_size](0)
        if (i * block_size + tx) * vec_size < d:
            probs_vec = load_vec((i * block_size + tx) * vec_size)
        var result = _cdf_scan_chunk[vec_size, block_size](
            i, d, low, u, probs_vec, aggregate, sampled_id_sram
        )
        aggregate = result[0]
        thread_max_valid = max(thread_max_valid, result[1])
        if aggregate > u:
            break

    var block_max_valid = block.max[block_size=block_size, broadcast=False](
        Int32(thread_max_valid)
    )
    if tx == 0 and block_max_valid != -1:
        last_valid_id_sram[] = Int(block_max_valid)
    barrier()

    var sampled_id = sampled_id_sram[]
    if sampled_id == d:
        sampled_id = last_valid_id_sram[]
    return sampled_id


@inline(.always)
def _inverse_cdf_draw_coop_exact[
    vec_size: Int,
    block_size: Int,
    coop_size: Int,
    LoadVecFn: def(Int) -> SIMD[.float32, vec_size],
    LoadOneFn: def(Int) -> Float32,
](
    d: Int,
    low: Float32,
    u: UInt64,
    mut coop: CoopRow[coop_size],
    coop_ws: MutPointer[Int32, MutAnyOrigin],
    coop_table: MutPointer[Float32, _, address_space=.shared],
    vec_begin: Int,
    vec_end: Int,
    load_vec: LoadVecFn,
    load_one: LoadOneFn,
    sampled_id_sram: MutPointer[Int, _, address_space=.shared],
) -> Tuple[Int, Float32]:
    """Draws as `_inverse_cdf_draw_exact` does from a row split across blocks.

    Each block scans a contiguous slice. Group-wide values keep every block
    on the same branch and barrier sequence.

    Returns:
        The drawn index and its weight, or `(-1, 0)` when no weight in the
        row is above `low`.
    """
    var tx = thread_idx.x

    var thread_sum = UInt64(0)
    # Float32 represents every vocabulary index exactly.
    var thread_last_idx = Int32(-1)
    for g in range(vec_begin + tx, vec_end, block_size):
        var v = load_vec(g * vec_size)
        var above = v.gt(low)
        thread_sum += (
            above.select(_fixed_mass32(v), 0).cast[.uint64]().reduce_add()
        )
        comptime for j in range(vec_size):
            if above[j]:
                thread_last_idx = Int32(g * vec_size + j)
    var thread_last = Float32(thread_last_idx)
    var slice_mass = block.sum[block_size=block_size, broadcast=True](
        thread_sum
    )
    var slice_last = block.max[block_size=block_size, broadcast=True](
        thread_last
    )
    var slice_last_val = Float32(0)
    if slice_last >= 0:
        slice_last_val = load_one(Int(slice_last))

    var mass_lanes = bitcast[.float32, 2](SIMD[.uint64, 1](slice_mass))
    coop.gather[4](
        coop_ws,
        coop_table,
        SIMD[.float32, 4](
            mass_lanes[0], mass_lanes[1], slice_last, slice_last_val
        ),
    )

    # Rank order matches token order, so these are row-wide CDF prefixes.
    var prefix = UInt64(0)
    var owner = -1
    var owner_base = UInt64(0)
    var global_last = Float32(-1)
    var global_last_val = Float32(0)
    comptime for r in range(coop_size):
        var r_sum = bitcast[.uint64, 1](
            SIMD[.float32, 2](
                coop_table.unsafe_offset(r * 4)[],
                coop_table.unsafe_offset(r * 4 + 1)[],
            )
        )[0]
        var r_last = coop_table.unsafe_offset(r * 4 + 2)[]
        var next_prefix = prefix + r_sum
        if owner < 0 and u < next_prefix:
            owner = r
            owner_base = prefix
        prefix = next_prefix
        if r_last > global_last:
            global_last = r_last
            global_last_val = coop_table.unsafe_offset(r * 4 + 3)[]

    if tx == 0:
        sampled_id_sram[] = d
    barrier()
    var found = SIMD[.float32, 2](-1, 0)
    if coop.rank == owner:
        var aggregate = owner_base
        var slice_vecs = vec_end - vec_begin
        for i in range(ceildiv(slice_vecs, block_size)):
            var probs_vec = SIMD[.float32, vec_size](0)
            var g = i * block_size + tx
            if g < slice_vecs:
                probs_vec = load_vec((vec_begin + g) * vec_size)
            var result = _cdf_scan_chunk[vec_size, block_size](
                i, d, low, u, probs_vec, aggregate, sampled_id_sram
            )
            aggregate = result[0]
            if aggregate > u:
                break
        barrier()
        var sid = sampled_id_sram[]
        if sid < d:
            var gid = sid + vec_begin * vec_size
            found[0] = Float32(gid)
            found[1] = load_one(gid)

    var comb = coop.combine[2, _coop_max](coop_ws, coop_table, found)
    if comb[0] >= 0:
        return Tuple[Int, Float32](Int(comb[0]), comb[1])
    if global_last >= 0:
        # Rounding can put `u` beyond the summed mass.
        return Tuple[Int, Float32](Int(global_last), global_last_val)
    return Tuple[Int, Float32](-1, 0)


@inline(.always)
def _sampling_rejection_loop_coop_exact[
    vec_size: Int,
    block_size: Int,
    coop_size: Int,
    LoadVecFn: def(Int) -> SIMD[.float32, vec_size],
    LoadOneFn: def(Int) -> Float32,
](
    d: Int,
    k: Int,
    budget: UInt64,
    z: UInt64,
    mut generator: Random,
    mut coop: CoopRow[coop_size],
    coop_ws: MutPointer[Int32, MutAnyOrigin],
    coop_table: MutPointer[Float32, _, address_space=.shared],
    vec_begin: Int,
    vec_end: Int,
    load_vec: LoadVecFn,
    load_one: LoadOneFn,
) -> Int:
    """Draws one token from a row split across blocks.

    Each block scans a contiguous slice. Group-wide values keep every block
    on the same branch and barrier sequence. Masses are fixed-point integers,
    so the accept tests and the draw agree with the single-block loop.
    """
    var tx = thread_idx.x
    @__address_space(.shared)
    var sampled_id_sram_storage = Array[Int, 1](uninitialized=True)
    var sampled_id_sram = sampled_id_sram_storage.unsafe_ptr()

    var sampled_id = 0
    var low = Float32(0)
    var high = Float32(1)
    var q = z

    while low < high:
        var u = _draw_target(generator.step_uniform()[0], q)
        var drawn = _inverse_cdf_draw_coop_exact[
            vec_size, block_size, coop_size
        ](
            d,
            low,
            u,
            coop,
            coop_ws,
            coop_table,
            vec_begin,
            vec_end,
            load_vec,
            load_one,
            sampled_id_sram,
        )
        if drawn[0] < 0:
            # Non-finite logits can leave the row without a valid token.
            sampled_id = 0
            break
        sampled_id = drawn[0]
        var pivot_0 = drawn[1]

        var pivot_1 = (pivot_0 + high) / 2.0

        var thread_count_0 = UInt64(0)
        var thread_count_1 = UInt64(0)
        var thread_mass_0 = UInt64(0)
        var thread_mass_1 = UInt64(0)
        for g in range(vec_begin + tx, vec_end, block_size):
            var v = load_vec(g * vec_size)
            var gt_pivot_0 = v.gt(pivot_0)
            var gt_pivot_1 = v.gt(pivot_1)
            var m = _fixed_mass32(v)
            thread_count_0 += gt_pivot_0.cast[.uint64]().reduce_add()
            thread_count_1 += gt_pivot_1.cast[.uint64]().reduce_add()
            thread_mass_0 += (
                gt_pivot_0.select(m, 0).cast[.uint64]().reduce_add()
            )
            thread_mass_1 += (
                gt_pivot_1.select(m, 0).cast[.uint64]().reduce_add()
            )
        var stats = _block_reduce_masses[block_size](
            thread_count_0, thread_count_1, thread_mass_0, thread_mass_1
        )
        var combined = bitcast[.uint64, 4](
            coop.combine[8, _coop_sum_u64](
                coop_ws,
                coop_table,
                bitcast[.float32, 8](stats),
            )
        )
        var count_0 = combined[0]
        var count_1 = combined[1]
        var mass_0 = combined[2]
        var mass_1 = combined[3]

        # A zero top-p budget must still accept the argmax.
        if count_0 < UInt64(k) and mass_0 <= budget:
            break
        if count_1 < UInt64(k) and mass_1 <= budget:
            low = pivot_0
            high = pivot_1
            q = mass_0
        else:
            low = pivot_1
            q = mass_1

    return sampled_id


def _budget_to_fixed(p_eff: Float32) -> UInt64:
    """Converts a float top-p budget to fixed-point mass."""
    var scaled = p_eff * _CUTOFF_FIXED_SCALE
    return UInt64(scaled) if scaled < _CUTOFF_FIXED_LIMIT else UInt64.max


def _topp_budget(p: Float32, z: Float32) -> Float32:
    """Makes the top-p budget unbounded when ``p >= 1``.

    Independent reductions can disagree by a few ulps, so using ``z`` as the
    limit can reject a valid pivot.
    """
    return Float32.max if p >= 1.0 else p * z


comptime _CUTOFF_RADIX_BITS = 11
comptime _CUTOFF_RADIX_BINS = 1 << _CUTOFF_RADIX_BITS
comptime _CUTOFF_COARSE_BINS = 64
comptime _CUTOFF_FINE_BINS = _CUTOFF_RADIX_BINS // _CUTOFF_COARSE_BINS
comptime _CUTOFF_SLOT_LEN = _CUTOFF_COARSE_BINS + 1
comptime _CUTOFF_SLOT_WORDS = 2 * _CUTOFF_SLOT_LEN
comptime _CUTOFF_FIXED_SCALE = Float32(1 << 40)
comptime _MASS_SCALE = Float32(1 << 32)
comptime _CUTOFF_FIXED_LIMIT = Float32(1 << 62)
comptime _CUTOFF_SCRATCH_WORDS = 2 * (
    _CUTOFF_RADIX_BINS + 1 + _CUTOFF_SLOT_LEN
) + 4


@inline(.always)
def _cutoff_scratch() -> (
    MutPointer[UInt64, MutUnsafeUntrackedOrigin, address_space=.shared]
):
    """Allocates the shared-memory histograms of `_topk_topp_cutoff_search`.

    Every call site gets its own static buffer, so a kernel allocates this
    once and passes it to each of its searches; per-search histograms add up
    past NVIDIA's 48 KiB static shared-memory limit.
    """
    return unsafe_stack_allocation[
        _CUTOFF_SCRATCH_WORDS, UInt64, alignment=16, address_space=.shared
    ]()


def cutoff_hist_words(batch_size: Int, group_size: Int) -> Int:
    """Returns the cross-block cutoff histogram workspace size in words.

    Args:
        batch_size: Number of rows in the launch.
        group_size: Blocks cooperating on each row.

    Returns:
        The number of `UInt64` words to allocate. Every block writes its whole
        slot before reading its peers', so the workspace needs no
        initialization.
    """
    return batch_size * 2 * group_size * _CUTOFF_SLOT_WORDS


@inline(.always)
def _cutoff_exchange[
    n: Int, block_size: Int, coop_size: Int, track_count: Bool
](
    mut coop: CoopRow[coop_size],
    coop_ws: MutPointer[Int32, MutAnyOrigin],
    hist_ws: MutPointer[UInt64, MutAnyOrigin],
    row: Int,
    mut parity: Int,
    mass: MutPointer[UInt64, _, address_space=.shared],
    count: MutPointer[UInt64, _, address_space=.shared],
):
    """Replaces this block's `n` masses and counts with the group totals.

    Integer sums make every block hold identical totals.
    """
    var tx = Int(thread_idx.x)
    var round_ws = hist_ws.unsafe_offset(
        (row * 2 + parity) * coop_size * _CUTOFF_SLOT_WORDS
    )
    parity ^= 1
    var mine = round_ws.unsafe_offset(coop.rank * _CUTOFF_SLOT_WORDS)
    for i in range(tx, n, block_size):
        mine.unsafe_store(i, mass.unsafe_load(i))
        comptime if track_count:
            mine.unsafe_store(_CUTOFF_SLOT_LEN + i, count.unsafe_load(i))
    coop.sync(coop_ws)
    for i in range(tx, n, block_size):
        var sum_m = UInt64(0)
        var sum_c = UInt64(0)
        comptime for r in range(coop_size):
            sum_m += round_ws.unsafe_load(r * _CUTOFF_SLOT_WORDS + i)
            comptime if track_count:
                sum_c += round_ws.unsafe_load(
                    r * _CUTOFF_SLOT_WORDS + _CUTOFF_SLOT_LEN + i
                )
        mass.unsafe_store(i, sum_m)
        comptime if track_count:
            count.unsafe_store(i, sum_c)
    barrier()


@inline(.always)
def _cutoff_pick[
    n: Int, block_size: Int, track_count: Bool
](
    mass: MutPointer[UInt64, _, address_space=.shared],
    count: MutPointer[UInt64, _, address_space=.shared],
    pick: MutPointer[UInt64, _, address_space=.shared],
    above_m: UInt64,
    above_c: UInt64,
    p_fixed: UInt64,
    k_count: UInt64,
) -> Int:
    """Finds the highest of `n` ascending bins where the constraint first fails.

    A bin fails when the mass at or above it exceeds the budget, or the count
    at or above it reaches `k`. Writes the mass and count strictly above the
    chosen bin to `pick[0]` and `pick[1]` and its own mass to `pick[2]`.

    Returns:
        The bin, or -1 when no bin fails.
    """
    comptime assert n <= block_size, "one bin per thread"
    var tx = Int(thread_idx.x)
    var bin_m = mass.unsafe_load(tx) if tx < n else UInt64(0)
    var bin_c = UInt64(0)
    comptime if track_count:
        bin_c = count.unsafe_load(tx) if tx < n else UInt64(0)
    var below_m = block.prefix_sum[block_size=block_size, exclusive=True](bin_m)
    var total_m = block.sum[block_size=block_size, broadcast=True](bin_m)
    var below_c = UInt64(0)
    var total_c = UInt64(0)
    comptime if track_count:
        below_c = block.prefix_sum[block_size=block_size, exclusive=True](bin_c)
        total_c = block.sum[block_size=block_size, broadcast=True](bin_c)
    var fails = above_m + total_m - below_m > p_fixed
    comptime if track_count:
        fails = fails or above_c + total_c - below_c >= k_count
    var mine = Int32(tx) if tx < n and fails else Int32(-1)
    var chosen = Int(block.max[block_size=block_size, broadcast=True](mine))
    if tx == chosen:
        pick.unsafe_store(0, total_m - below_m - bin_m)
        pick.unsafe_store(1, total_c - below_c - bin_c)
        pick.unsafe_store(2, bin_m)
    barrier()
    return chosen


@inline(.always)
def _topk_topp_cutoff_search[
    vec_size: Int,
    block_size: Int,
    LoadFn: def(Int) -> SIMD[.float32, vec_size],
    track_count: Bool = True,
    coop_size: Int = 1,
](
    d: Int,
    k: Int32,
    p_fixed: UInt64,
    low_init: Float32,
    high_init: Float32,
    mass_above_low_init: Float32,
    mut coop: CoopRow[coop_size],
    coop_ws: Optional[MutPointer[Int32, MutAnyOrigin]],
    hist_ws: Optional[MutPointer[UInt64, MutAnyOrigin]],
    row: Int,
    vec_begin: Int,
    vec_end: Int,
    load_dist: LoadFn,
    scratch: MutPointer[
        UInt64, MutUnsafeUntrackedOrigin, address_space=.shared
    ],
) -> Tuple[Float32, Float32]:
    """Finds the exact constraint-set cutoff and kept mass for joint top-k/top-p.

    A token with value ``t`` (in the working distribution domain served by
    ``load_dist``) survives the joint constraint iff ``count(> t) < k`` and
    ``mass(> t) <= p_fixed`` — the same predicate
    ``TopKTopPSamplingFromProbKernel`` accepts samples with. That predicate is
    monotone in ``t``, so the surviving set is ``{v : v >= v_min}`` for the
    smallest surviving value ``v_min``, with all ties at the boundary kept.

    Radix selection over the float bits of the values in ``(low, high]``:
    non-negative floats order like their bit patterns, so each round builds a
    2048-bin histogram of mass (and count) over the top bits of the remaining
    key range and narrows to the bin where the mass or count at and above it
    first violates the constraint. A 32-bit key needs at most three rounds.
    Each round picks among 64 coarse bins, then among the 32 fine bins inside
    the chosen one, so a cooperating group exchanges a few hundred bytes per
    block rather than the whole histogram. Mass is accumulated in fixed
    point, so every block and every run sees identical sums and takes
    identical branches.

    Callers must guarantee the bracket invariants at entry: the predicate
    fails at ``low_init`` (some constraint violated), holds at ``high_init``,
    and ``mass_above_low_init == mass(> low_init)``. Rows where nothing fails
    (constraints disabled, or fewer than ``k`` positive-mass tokens) must be
    short-circuited by the caller instead of searched.

    With ``coop_size`` above one, blocks scan contiguous slices and exchange
    their coarse and fine bins through ``hist_ws``. ``scratch`` holds the
    block's histograms (see `_cutoff_scratch`).

    Returns:
        ``(cutoff, kept_mass)`` where ``kept_mass == mass(> cutoff)``. If the
        sums cannot place the boundary inside the bracket, returns
        ``(low_init, mass_above_low_init)``, which keeps a superset of the
        constraint set but stays self-consistent.
    """
    comptime assert (
        _CUTOFF_COARSE_BINS <= block_size
    ), "the cutoff search needs a thread per coarse bin"
    var tx = Int(thread_idx.x)
    var hist_m = scratch
    var hist_c = hist_m.unsafe_offset(_CUTOFF_RADIX_BINS + 1)
    var coarse_m = hist_c.unsafe_offset(_CUTOFF_RADIX_BINS + 1)
    var coarse_c = coarse_m.unsafe_offset(_CUTOFF_SLOT_LEN)
    var pick = coarse_c.unsafe_offset(_CUTOFF_SLOT_LEN)

    var lo_bits = bitcast[.uint32](max(low_init, Float32(0)))
    var hi_bits = bitcast[.uint32](high_init)
    if hi_bits <= lo_bits + 1:
        return Tuple[Float32, Float32](low_init, mass_above_low_init)
    var base = lo_bits + 1
    var span = hi_bits - lo_bits

    var k_count = UInt64(max(k, Int32(0)))
    var above_m = UInt64(0)
    var above_c = UInt64(0)
    var kept = UInt64(0)
    var first = True
    var parity = 0

    while span > 1:
        var shift = UInt32(
            max(0, log2_floor(Int(span - 1)) + 1 - _CUTOFF_RADIX_BITS)
        )
        for b in range(tx, _CUTOFF_RADIX_BINS + 1, block_size):
            hist_m.unsafe_store(b, UInt64(0))
            comptime if track_count:
                hist_c.unsafe_store(b, UInt64(0))
        barrier()

        var thread_above_m = UInt64(0)
        var thread_above_c = UInt64(0)
        for g in range(vec_begin + tx, vec_end, block_size):
            var v = load_dist(g * vec_size)
            var bits = bitcast[.uint32](v)
            comptime for j in range(vec_size):
                var offset = bits[j] - base
                if offset < span:
                    var bin = Int(offset >> shift)
                    _ = Atomic[UInt64].fetch_add[ordering=.relaxed](
                        hist_m.unsafe_offset(bin),
                        UInt64(v[j] * _CUTOFF_FIXED_SCALE),
                    )
                    comptime if track_count:
                        _ = Atomic[UInt64].fetch_add[ordering=.relaxed](
                            hist_c.unsafe_offset(bin), UInt64(1)
                        )
                elif first and v[j] > high_init:
                    thread_above_m += UInt64(v[j] * _CUTOFF_FIXED_SCALE)
                    thread_above_c += 1
        if first:
            if thread_above_m > 0:
                _ = Atomic[UInt64].fetch_add[ordering=.relaxed](
                    hist_m.unsafe_offset(_CUTOFF_RADIX_BINS), thread_above_m
                )
            comptime if track_count:
                if thread_above_c > 0:
                    _ = Atomic[UInt64].fetch_add[ordering=.relaxed](
                        hist_c.unsafe_offset(_CUTOFF_RADIX_BINS),
                        thread_above_c,
                    )
        barrier()

        for c in range(tx, _CUTOFF_SLOT_LEN, block_size):
            var sum_m = UInt64(0)
            var sum_c = UInt64(0)
            if c == _CUTOFF_COARSE_BINS:
                sum_m = hist_m.unsafe_load(_CUTOFF_RADIX_BINS)
                comptime if track_count:
                    sum_c = hist_c.unsafe_load(_CUTOFF_RADIX_BINS)
            else:
                comptime for f in range(_CUTOFF_FINE_BINS):
                    sum_m += hist_m.unsafe_load(c * _CUTOFF_FINE_BINS + f)
                    comptime if track_count:
                        sum_c += hist_c.unsafe_load(c * _CUTOFF_FINE_BINS + f)
            coarse_m.unsafe_store(c, sum_m)
            comptime if track_count:
                coarse_c.unsafe_store(c, sum_c)
        barrier()
        comptime if coop_size > 1:
            _cutoff_exchange[
                _CUTOFF_SLOT_LEN, block_size, coop_size, track_count
            ](
                coop,
                coop_ws.unsafe_value(),
                hist_ws.unsafe_value(),
                row,
                parity,
                coarse_m,
                coarse_c,
            )

        if first:
            above_m = coarse_m.unsafe_load(_CUTOFF_COARSE_BINS)
            comptime if track_count:
                above_c = coarse_c.unsafe_load(_CUTOFF_COARSE_BINS)
            first = False

        var coarse = _cutoff_pick[_CUTOFF_COARSE_BINS, block_size, track_count](
            coarse_m, coarse_c, pick, above_m, above_c, p_fixed, k_count
        )
        if coarse < 0:
            return Tuple[Float32, Float32](low_init, mass_above_low_init)
        above_m += pick.unsafe_load(0)
        above_c += pick.unsafe_load(1)
        barrier()

        var fine_m = hist_m.unsafe_offset(coarse * _CUTOFF_FINE_BINS)
        var fine_c = hist_c.unsafe_offset(
            coarse * _CUTOFF_FINE_BINS if track_count else 0
        )
        comptime if coop_size > 1:
            _cutoff_exchange[
                _CUTOFF_FINE_BINS, block_size, coop_size, track_count
            ](
                coop,
                coop_ws.unsafe_value(),
                hist_ws.unsafe_value(),
                row,
                parity,
                fine_m,
                fine_c,
            )
        var fine = _cutoff_pick[_CUTOFF_FINE_BINS, block_size, track_count](
            fine_m, fine_c, pick, above_m, above_c, p_fixed, k_count
        )
        if fine < 0:
            return Tuple[Float32, Float32](low_init, mass_above_low_init)
        above_m += pick.unsafe_load(0)
        above_c += pick.unsafe_load(1)
        kept = above_m + pick.unsafe_load(2)
        barrier()

        var bin_start = UInt32(coarse * _CUTOFF_FINE_BINS + fine) << shift
        base += bin_start
        span = min(UInt32(1) << shift, span - bin_start)

    return Tuple[Float32, Float32](
        bitcast[.float32](base - 1), Float32(kept) / _CUTOFF_FIXED_SCALE
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_size))
)
@__name(
    t"topk_topp_sampling_from_prob_{dtype}_{out_idx_type}_{deterministic}_{from_logits}_{emit_dist}_{dist_dtype}_{coop_size}",
)
def TopKTopPSamplingFromProbKernel[
    ProbsLayoutType: TensorLayout,
    probs_origin: ImmOrigin,
    OutputLayoutType: TensorLayout,
    output_origin: MutOrigin,
    block_size: Int,
    vec_size: Int,
    dtype: DType,
    out_idx_type: DType,
    deterministic: Bool,
    from_logits: Bool = False,
    emit_dist: Bool = False,
    dist_dtype: DType = .float32,
    coop_size: Int = 1,
    ProbsEngine: TensorEngine = DefaultEngine[element_width=1],
    OutputEngine: TensorEngine = DefaultEngine[element_width=1],
](
    probs: TileTensor[dtype, ProbsLayoutType, probs_origin, Engine=ProbsEngine],
    output: TileTensor[
        out_idx_type, OutputLayoutType, output_origin, Engine=OutputEngine
    ],
    out_dist: Optional[MutPointer[Scalar[dist_dtype], MutAnyOrigin]],
    dist_rows: Optional[ImmPointer[Int64, ImmUnsafeUntrackedOrigin]],
    dist_stride: Int32,
    indices: Optional[ImmPointer[Scalar[out_idx_type], ImmAnyOrigin]],
    top_k_arr: Optional[ImmPointer[Scalar[out_idx_type], ImmAnyOrigin]],
    top_k_val: Int32,
    top_p_arr: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    top_p_val: Float32,
    d: Int32,
    rng_seed: Optional[ImmPointer[UInt64, ImmAnyOrigin]],
    rng_offset: UInt64,
    temperature: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    min_p: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    coop_ws: Optional[MutPointer[Int32, MutAnyOrigin]],
    hist_ws: Optional[MutPointer[UInt64, MutAnyOrigin]],
):
    """Kernel for joint top-k + top-p sampling from probability distribution.

    A token is accepted only when both the count of tokens above the pivot is
    less than k AND the cumulative probability of those tokens is less than p.

    When top_p_val = 1.0 and top_p_arr is null, this degrades to top-k-only
    with zero overhead since sum < 1.0 is always true.

    When `from_logits` is True, `probs` contains raw logits and softmax with
    per-row temperature scaling is fused into the kernel: every load is
    transformed to `exp((logit - row_max) / temp)`, the unnormalized softmax
    value with the row maximum shifted to exactly 1.0. The pivot search over
    [0, 1] is unchanged; the total unnormalized mass `z` replaces the
    normalized distribution's implicit total of 1.0 in the initial CDF budget
    and scales the top-p threshold. The optional min-p mask is applied inline
    (in this domain the max "probability" is 1.0, so the mask threshold is
    simply `min_p`), matching `apply_min_p_mask_kernel` semantics in the
    normalized domain.

    When `emit_dist` is set, the kernel also writes the masked renormalized
    distribution it drew from to `out_dist`. Speculative decoding builds its
    rejection residual from that distribution, and reads the sampled token's
    own probability back out of it. Requires `from_logits`, and a non-Apple
    GPU because the cutoff search uses block collectives. That distribution
    needs the exact top-k/top-p cutoff anyway, so this mode skips the
    rejection search: it finds the cutoff over the whole bracket, then draws
    with one inverse-CDF walk over the kept tokens in index order. The walk
    takes the row's first uniform, the one the rejection search's first
    draw takes, so for a given seed both modes start from the same quantile
    of the row. A row without a finite kept mass reports no distribution
    (all zeros) and token 0.

    Parameters:
        ProbsLayoutType: Memory layout of the input `probs` tile.
        probs_origin: Origin tag for the immutable input `probs` tile.
        OutputLayoutType: Memory layout of the output `output` tile.
        output_origin: Origin tag for the mutable output `output` tile.
        block_size: Number of threads per block.
        vec_size: Number of elements each thread loads per vectorized
            access.
        dtype: Element type of the `probs` tensor.
        out_idx_type: Index type used for the sampled output indices.
        deterministic: If True, use deterministic sampling.
        from_logits: If True, `probs` holds raw logits and softmax with
            per-row temperature scaling and min-p masking is fused into the
            kernel (defaults to False).
        emit_dist: If True, also write the masked distribution to
            `out_dist` (defaults to False).
        dist_dtype: Element type of `out_dist`.
        coop_size: Blocks sharing each row; 1 keeps the whole row in one
            block and compiles the cross-block traffic away.
        ProbsEngine: Engine of the input `probs` tile.
        OutputEngine: Engine of the output `output` tile.

    Args:
        probs: Input probability distribution [batch_size, _d].
        output: Output sampled indices [batch_size].
        out_dist: Output masked distribution [batch_size, _d]; required when
            `emit_dist` is set.
        dist_rows: Optional [batch_size] rows of `out_dist` each row writes
            its distribution to, in place of its own row: a row of a pool
            that holds more rows than the batch.
        dist_stride: The elements between rows of `out_dist`: `_d`, or a
            pool row's width, which can exceed `_d`.
        indices: Optional row indices for batch indexing [batch_size].
        top_k_arr: Optional per-row top_k values [batch_size].
        top_k_val: Default top_k value if top_k_arr is null.
        top_p_arr: Optional per-row top_p values [batch_size].
        top_p_val: Default top_p value if top_p_arr is null.
        d: Vocabulary size.
        rng_seed: Optional per-row seed array [batch_size], indexed by
            row_idx. If null, defaults to 0.
        rng_offset: Random offset for Random number generator.
        temperature: Optional per-row temperature [batch_size]. Only used
            when `from_logits` is True; defaults to 1.0 per row.
        min_p: Optional per-row min-p thresholds [batch_size]. Only used
            when `from_logits` is True.
        coop_ws: Zeroed cross-block workspace; required when `coop_size`
            exceeds one, ignored otherwise.
        hist_ws: Cross-block cutoff histogram workspace of
            `cutoff_hist_words(batch_size, coop_size)` words; required when
            `emit_dist` is set and `coop_size` exceeds one, ignored otherwise.
    """
    comptime assert (
        not emit_dist or from_logits
    ), "out_dist requires from_logits"
    comptime assert (
        not emit_dist or not is_apple_gpu()
    ), "out_dist is not supported on Apple GPUs"
    # AMD benefits from replacing repeated exponentiation with an FP32
    # workspace; the final pass overwrites the cached weights in place.
    comptime cache_dist = (
        is_amd_gpu() and from_logits and emit_dist and dist_dtype == .float32
    )

    var _top_k_val = Int(top_k_val)
    var _d = Int(d)
    comptime assert output.flat_rank == 1

    comptime assert (
        coop_size == 1 or from_logits
    ), "the cooperative split needs the fused softmax"
    var n_vec = _d // vec_size
    var bx, rank = divmod(block_idx.x, coop_size)
    var tx = thread_idx.x

    # Contiguous slices make block-rank order match token order.
    var slice_vec = ceildiv(n_vec, coop_size)
    var vec_begin = min(rank * slice_vec, n_vec)
    var vec_end = min(vec_begin + slice_vec, n_vec)

    var coop = CoopRow[coop_size](bx, rank)
    var coop_table = unsafe_stack_allocation[
        coop_size * COOP_SLOT_FLOATS,
        Float32,
        alignment=16,
        address_space=.shared,
    ]()

    var row_idx = bx
    if case .some(indices) = indices:
        row_idx = Int(indices.unsafe_load(bx))

    var seed_val = UInt64(0)

    with PDL():
        # An earlier kernel may write the row table, so it is read here.
        var dist_start = bx * Int(dist_stride)
        if case .some(dist_rows) = dist_rows:
            dist_start = Int(dist_rows.unsafe_load(bx)) * Int(dist_stride)

        if case .some(rng_seed) = rng_seed:
            seed_val = rng_seed.unsafe_offset(row_idx)[]

        # The per-row seed is the only thing that separates rows: it carries
        # a per-request key, so mixing an index in here would tie the draw to
        # the batch slot instead of to the request.
        var generator = Random(seed=seed_val, offset=rng_offset)

        var k = _top_k_val
        if case .some(top_k_arr) = top_k_arr:
            k = Int(top_k_arr.unsafe_load(row_idx))
        if k == -1:
            k = _top_k_val
        if k <= 0 or k > _d:
            k = _d

        var p = top_p_val
        if case .some(top_p_arr) = top_p_arr:
            p = top_p_arr.unsafe_offset(row_idx)[]

        var probs_ptr = probs.unsafe_ptr().unsafe_offset(row_idx * _d)
        var probs_row = TileTensor(probs_ptr, row_major(Idx[1], _d))

        # A greedy row is one argmax pass, which one block already does without
        # any group traffic, so a split row drops back to a single block for it:
        # the rest of the group returns and rank 0 scans the whole row below.
        # `k` is read on the device and every block of a group reads the same
        # row, so the whole group takes this exit together and a captured graph
        # keeps deciding per row.
        comptime if coop_size > 1 and not emit_dist:
            if k == 1 and rank != 0:
                return

        comptime if is_apple_gpu() and coop_size == 1:
            # A k=1 draw returns a row maximum whatever the temperature, top-p
            # or min-p, so greedy rows skip the Apple search below, which runs
            # on one thread. Ties take the lowest index (`numpy.argmax`); the
            # search would draw one of them with the row's seed. NaN never
            # wins, even at index 0, and a row with nothing above -inf reports
            # 0. `k` is uniform per block, so the collectives stay legal.
            if k == 1:
                var best = Float32.min
                var best_id = Int32.max
                for i in range(vec_begin + Int(tx), vec_end, block_size):
                    var v = probs_row.load[width=vec_size](
                        (Idx[0], i * vec_size)
                    ).cast[.float32]()
                    comptime for j in range(vec_size):
                        if v[j] > best:
                            best = v[j]
                            best_id = Int32(i * vec_size + j)
                var row_best = block.max[block_size=block_size, broadcast=True](
                    best
                )
                var first_id = block.min[
                    block_size=block_size, broadcast=False
                ](best_id if best == row_best else Int32.max)
                if tx == 0:
                    output[bx] = Scalar[out_idx_type](
                        0 if first_id == Int32.max else Int(first_id)
                    )
                return

        comptime if not is_apple_gpu() and not emit_dist:
            # A k=1 draw is the row's first argmax whatever the temperature,
            # top-p or min-p: the k == 1 block after the search overwrites
            # whatever the search drew. Take that argmax up front and skip the
            # softmax passes and the search, which would only be thrown away.
            # `k` is uniform per group (every block of a group reads the same
            # row), so the collectives stay legal, and the branch is decided on
            # the device, so a captured graph keeps serving each row by its own
            # `k`. Rows with k > 1 run the code below unchanged. `emit_dist`
            # still needs the distribution.
            if k == 1:
                comptime vec_bytes = align_of[SIMD[dtype, vec_size]]()
                # A split row only reaches this point when its row is greedy,
                # and then every peer has already returned, so the surviving
                # block scans the whole row rather than a slice and needs no
                # combine: the group costs a greedy row nothing but its empty
                # blocks.
                var scan_begin = vec_begin
                var scan_end = vec_end
                comptime if coop_size > 1:
                    scan_begin = 0
                    scan_end = n_vec
                var best = _block_reduce_topk[ascending=True](
                    _argmax_block_partial[dtype, vec_size, 4](
                        probs_ptr.as_unsafe_any_origin(),
                        scan_begin * vec_size,
                        (scan_end - scan_begin) * vec_size,
                        _d % vec_size == 0
                        and Int(probs.unsafe_ptr()) % vec_bytes == 0,
                        Int(tx),
                        block_size,
                    )
                )
                if tx == 0:
                    output[bx] = Scalar[out_idx_type](best.p)
                return

        # From-logits mode: resolve per-row temperature / min-p and compute
        # the row max and total unnormalized softmax mass z in two uniform
        # passes. z defaults to 1.0 in from-prob mode so the CDF budget and
        # top-p scaling below are domain-independent.
        var inv_temp = Float32(1.0)
        var row_max = Float32(0.0)
        var min_p_thresh = Float32(0.0)
        var z = Float32(1.0)
        # Mass of the min-p-masked working distribution -- what `load_dist`
        # actually serves. Only the emitted distribution normalizes by it;
        # the sampling budget stays `z`.
        var masked_z = Float32(1.0)
        # Exact mode sums fixed-point masses (`_fixed_mass`), whose integer
        # sums are the same for every split of a row across threads and
        # blocks. Apple has no 64-bit block reductions and keeps the float
        # path.
        comptime exact = deterministic and not is_apple_gpu()
        var z_fx = UInt64(_MASS_SCALE)
        var masked_z_fx = z_fx
        var row_has_nan = False

        comptime if from_logits:
            var temp_val = Float32(1.0)
            if case .some(temperature) = temperature:
                temp_val = temperature.unsafe_offset(row_idx)[]
            # Clamp to prevent division by zero on greedy (T=0) rows.
            inv_temp = 1.0 / max(temp_val, Float32(1e-6))
            if case .some(min_p) = min_p:
                min_p_thresh = min_p.unsafe_offset(row_idx)[]

            # Every block needs the same row maximum because later control
            # flow contains group barriers.
            var thread_max = Float32.min
            for i in range(vec_begin + Int(tx), vec_end, block_size):
                var v = probs_row.load[width=vec_size](
                    (Idx[0], i * vec_size)
                ).cast[.float32]()
                thread_max = max(thread_max, v.reduce_max())
            row_max = block.max[block_size=block_size, broadcast=True](
                thread_max
            )
            comptime if coop_size > 1:
                row_max = coop.combine[1, _coop_max](
                    coop_ws.unsafe_value(),
                    coop_table,
                    SIMD[.float32, 1](row_max),
                )[0]

            # Pass 2: block sum of exp((logit - row_max) / temp). The full
            # (unmasked) mass is used, matching the separate-softmax path
            # where probabilities are normalized before min-p masking.
            comptime if exact:
                var thread_sum_fx = UInt64(0)
                var thread_masked_sum_fx = UInt64(0)
                var thread_nan = UInt64(0)
                for i in range(vec_begin + Int(tx), vec_end, block_size):
                    var v = probs_row.load[width=vec_size](
                        (Idx[0], i * vec_size)
                    ).cast[.float32]()
                    var e = exp((v - row_max) * inv_temp)
                    comptime if cache_dist:
                        var dist_row = TileTensor(
                            out_dist.unsafe_value().unsafe_offset(dist_start),
                            row_major(Idx[1], _d),
                        )
                        dist_row.store(
                            (Idx[0], i * vec_size), e.cast[dist_dtype]()
                        )
                    thread_sum_fx += _fixed_mass(e).reduce_add()
                    comptime if emit_dist:
                        thread_nan += e.ne(e).cast[.uint64]().reduce_add()
                        if min_p_thresh > 0:
                            comptime for j in range(vec_size):
                                if e[j] < min_p_thresh:
                                    e[j] = 0
                            thread_masked_sum_fx += _fixed_mass(e).reduce_add()
                # `min_p_thresh` is block-uniform, so every thread takes the
                # same branch and the collective stays legal. Without a mask
                # the masked total is `z_fx`.
                var stats = _block_reduce_masses[block_size](
                    thread_sum_fx,
                    thread_masked_sum_fx if min_p_thresh > 0 else thread_sum_fx,
                    thread_nan,
                    0,
                )
                comptime if coop_size > 1:
                    stats = bitcast[.uint64, 4](
                        coop.combine[8, _coop_sum_u64](
                            coop_ws.unsafe_value(),
                            coop_table,
                            bitcast[.float32, 8](stats),
                        )
                    )
                z_fx = stats[0]
                masked_z_fx = stats[1]
                row_has_nan = stats[2] > 0
                z = Float32(z_fx) / _MASS_SCALE
                masked_z = Float32(masked_z_fx) / _MASS_SCALE
            else:
                var thread_sum = Float32(0.0)
                var thread_masked_sum = Float32(0.0)
                for i in range(vec_begin + Int(tx), vec_end, block_size):
                    var v = probs_row.load[width=vec_size](
                        (Idx[0], i * vec_size)
                    ).cast[.float32]()
                    var e = exp((v - row_max) * inv_temp)
                    comptime if cache_dist:
                        # Each thread rereads its own slice. Block reductions
                        # order the only cross-thread scalar read.
                        var dist_row = TileTensor(
                            out_dist.unsafe_value().unsafe_offset(dist_start),
                            row_major(Idx[1], _d),
                        )
                        dist_row.store(
                            (Idx[0], i * vec_size), e.cast[dist_dtype]()
                        )
                    thread_sum += e.reduce_add()
                    comptime if emit_dist:
                        if min_p_thresh > 0:
                            comptime for j in range(vec_size):
                                if e[j] < min_p_thresh:
                                    e[j] = 0
                            thread_masked_sum += e.reduce_add()
                z = block.sum[block_size=block_size, broadcast=True](thread_sum)
                comptime if emit_dist:
                    # `min_p_thresh` is block-uniform (one row per block), so
                    # every thread takes the same branch and the collective
                    # stays legal. Without a mask the masked total is `z`.
                    if min_p_thresh > 0:
                        masked_z = block.sum[
                            block_size=block_size, broadcast=True
                        ](thread_masked_sum)
                    else:
                        masked_z = z
                comptime if coop_size > 1:
                    comptime if emit_dist:
                        var totals = coop.combine[2, _coop_sum](
                            coop_ws.unsafe_value(),
                            coop_table,
                            SIMD[.float32, 2](z, masked_z),
                        )
                        z = totals[0]
                        masked_z = totals[1]
                    else:
                        z = coop.combine[1, _coop_sum](
                            coop_ws.unsafe_value(),
                            coop_table,
                            SIMD[.float32, 1](z),
                        )[0]

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def load_dist[width: Int](offset: Int) {imm} -> SIMD[.float32, width]:
            # Load `width` elements of the sampling distribution at `offset`.
            # In from-logits mode this is the unnormalized softmax value with
            # the min-p mask applied inline.
            comptime if from_logits:
                var e: SIMD[.float32, width]
                comptime if cache_dist:
                    var dist_row = TileTensor(
                        out_dist.unsafe_value().unsafe_offset(dist_start),
                        row_major(Idx[1], _d),
                    )
                    e = dist_row.load[width=width]((Idx[0], offset)).cast[
                        .float32
                    ]()
                else:
                    var v = probs_row.load[width=width]((Idx[0], offset)).cast[
                        .float32
                    ]()
                    e = exp((v - row_max) * inv_temp)
                # Same predicate as apply_min_p_mask_kernel (`< threshold`
                # zeroes; NaN compares false and is preserved).
                if min_p_thresh > 0:
                    comptime for j in range(width):
                        if e[j] < min_p_thresh:
                            e[j] = 0
                return e
            else:
                return probs_row.load[width=width]((Idx[0], offset)).cast[
                    .float32
                ]()

        # Top-p budget in the working domain (z == 1.0 in from-prob mode).
        var p_eff = _topp_budget(p, z)
        var p_fx = _fixed_budget(p, z_fx)

        # The final sampled index, produced by whichever search path runs.
        var sampled_id = 0

        comptime if is_apple_gpu():
            # Single-thread-driven ternary search (Apple/Metal only) for the
            # joint top-k + top-p accept predicate. The ENTIRE
            # search runs sequentially on tx==0 with no in-loop block
            # collectives, so there is nothing to desynchronize the warps; a
            # FIXED-BOUND `for` loop keeps the trip count uniform and the other
            # threads merely hit the per-iteration barrier.
            comptime MAX_ITERS = 64

            @__address_space(.shared)
            var done_sram_storage = Array[Int32, 1](uninitialized=True)
            var done_sram = done_sram_storage.unsafe_ptr()
            @__address_space(.shared)
            var out_id_sram_storage = Array[Int, 1](uninitialized=True)
            var out_id_sram = out_id_sram_storage.unsafe_ptr()

            # Initialize control once, uniformly.
            if tx == 0:
                done_sram[] = 0
                out_id_sram[] = 0
            barrier()

            # Entire search on tx==0 (sequential scans, no block collectives);
            # all threads advance the RNG in lockstep and hit the per-iteration
            # barrier.
            var low: Float32 = 0.0
            var high: Float32 = 1.0
            var q: Float32 = z

            for _it in range(MAX_ITERS):
                var done = done_sram[] != 0
                var u = generator.step_uniform()[0] * q

                if tx == 0 and not done:
                    # Sequential CDF sample over the row (prob > low).
                    var cum: Float32 = 0.0
                    var search_id = _d
                    var last_valid_id = 0
                    for j in range(_d):
                        var pv = Float32(load_dist[1](j))
                        if pv > low:
                            last_valid_id = j
                            cum += pv
                            if cum > u and search_id == _d:
                                search_id = j
                    if search_id == _d:
                        search_id = last_valid_id

                    var pivot_0 = Float32(load_dist[1](search_id))
                    var pivot_1 = (pivot_0 + high) / 2.0

                    # Sequential counts + prob mass for both pivots.
                    var count_0: Int = 0
                    var value_0: Float32 = 0.0
                    var count_1: Int = 0
                    var value_1: Float32 = 0.0
                    for j in range(_d):
                        var pv = Float32(load_dist[1](j))
                        if pv > pivot_0:
                            count_0 += 1
                            value_0 += pv
                        if pv > pivot_1:
                            count_1 += 1
                            value_1 += pv

                    if count_0 < k and value_0 <= p_eff:
                        # Case 1: pivot_0 accepted - count below k AND mass
                        # below p. Use <= so that p=0 correctly accepts the
                        # argmax.
                        out_id_sram[] = search_id
                        done_sram[] = 1
                    elif count_1 < k and value_1 <= p_eff:
                        # Case 2: pivot_0 rejected, pivot_1 accepted.
                        low = pivot_0
                        high = pivot_1
                        q = value_0
                    else:
                        # Case 3: both pivots rejected.
                        low = pivot_1
                        q = value_1

                    # Bracket collapse: emit the current candidate as a fallback.
                    if low >= high:
                        out_id_sram[] = search_id
                        done_sram[] = 1
                barrier()

            sampled_id = out_id_sram[]
        else:
            comptime if emit_dist:
                # A row whose total mass is not finite has no distribution to
                # report. The row max ignores a NaN logit (see
                # `test_topk_nan_contract`), so a lone NaN leaves one weight
                # NaN and the rest usable, and normalizing by `z` would emit
                # NaN -- the one value callers cannot read as "no
                # distribution". `z` is the whole row's, so every block of a
                # cooperative row skips the search together.
                var has_dist: Bool = isfinite(z)
                comptime if exact:
                    has_dist = z_fx > 0 and not row_has_nan
                var cutoff = Float32(0)
                var kept_mass = z
                var kept_fx = z_fx
                # The cutoff histogram counts in 2^-40 units, the exact draw
                # in 2^-32.
                var p_hist = _budget_to_fixed(p_eff)
                comptime if exact:
                    p_hist = (
                        UInt64.max if p_fx > (UInt64.max >> 8) else p_fx << 8
                    )
                var cutoff_scratch = _cutoff_scratch()

                @inline(.always)
                def load_dist_vec(
                    offset: Int,
                ) {imm} -> SIMD[.float32, vec_size]:
                    return load_dist[vec_size](offset)

                @inline(.always)
                def load_dist_one(offset: Int) {imm} -> Float32:
                    return load_dist[1](offset)[0]

                if has_dist and not (k == _d and p >= 1.0 and not min_p):
                    var refined: Tuple[Float32, Float32]
                    if k == _d:
                        refined = _topk_topp_cutoff_search[
                            vec_size,
                            block_size,
                            track_count=False,
                            coop_size=coop_size,
                        ](
                            _d,
                            Int32(k),
                            p_hist,
                            0.0,
                            1.0,
                            masked_z,
                            coop,
                            coop_ws,
                            hist_ws,
                            bx,
                            vec_begin,
                            vec_end,
                            load_dist_vec,
                            cutoff_scratch,
                        )
                    else:
                        refined = _topk_topp_cutoff_search[
                            vec_size, block_size, coop_size=coop_size
                        ](
                            _d,
                            Int32(k),
                            p_hist,
                            0.0,
                            1.0,
                            masked_z,
                            coop,
                            coop_ws,
                            hist_ws,
                            bx,
                            vec_begin,
                            vec_end,
                            load_dist_vec,
                            cutoff_scratch,
                        )
                    cutoff = refined[0]
                    kept_mass = refined[1]
                    comptime if exact:
                        kept_fx = UInt64(kept_mass * _MASS_SCALE)

                var live = has_dist and kept_mass > 0 and isfinite(kept_mass)
                var dist_row = TileTensor(
                    out_dist.unsafe_value().unsafe_offset(dist_start),
                    row_major(Idx[1], _d),
                )
                @__address_space(.shared)
                var sampled_id_sram_storage = Array[Int, 1](uninitialized=True)
                var sampled_id_sram = sampled_id_sram_storage.unsafe_ptr()
                @__address_space(.shared)
                var last_valid_id_sram_storage = Array[Int, 1](
                    uninitialized=True
                )
                var last_valid_id_sram = last_valid_id_sram_storage.unsafe_ptr()
                sampled_id = 0
                if live:
                    comptime if exact:
                        var u_fx = _draw_target(
                            generator.step_uniform()[0], kept_fx
                        )
                        comptime if coop_size > 1:
                            var drawn = _inverse_cdf_draw_coop_exact[
                                vec_size, block_size, coop_size
                            ](
                                _d,
                                cutoff,
                                u_fx,
                                coop,
                                coop_ws.unsafe_value(),
                                coop_table,
                                vec_begin,
                                vec_end,
                                load_dist_vec,
                                load_dist_one,
                                sampled_id_sram,
                            )
                            sampled_id = drawn[0]
                        else:
                            if tx == 0:
                                last_valid_id_sram[] = -1
                            barrier()
                            sampled_id = _inverse_cdf_draw_exact[
                                vec_size, block_size
                            ](
                                _d,
                                cutoff,
                                u_fx,
                                load_dist_vec,
                                sampled_id_sram,
                                last_valid_id_sram,
                            )
                    else:
                        var u = generator.step_uniform()[0] * kept_mass
                        comptime if coop_size > 1:
                            var drawn = _inverse_cdf_draw_coop[
                                vec_size,
                                block_size,
                                dtype,
                                deterministic,
                                coop_size,
                            ](
                                _d,
                                cutoff,
                                u,
                                coop,
                                coop_ws.unsafe_value(),
                                coop_table,
                                vec_begin,
                                vec_end,
                                load_dist_vec,
                                load_dist_one,
                                sampled_id_sram,
                            )
                            sampled_id = drawn[0]
                        else:
                            if tx == 0:
                                last_valid_id_sram[] = -1
                            barrier()
                            sampled_id = _inverse_cdf_draw[
                                vec_size, block_size, dtype, deterministic
                            ](
                                _d,
                                cutoff,
                                u,
                                load_dist_vec,
                                sampled_id_sram,
                                last_valid_id_sram,
                            )
                    sampled_id = max(sampled_id, 0)
                for i in range(vec_begin + Int(tx), vec_end, block_size):
                    var e = load_dist[vec_size](i * vec_size)
                    var keep = e.gt(cutoff) & SIMD[DType.bool, vec_size](
                        fill=live
                    )
                    dist_row.store(
                        (Idx[0], i * vec_size),
                        keep.select(
                            e / kept_mass, SIMD[.float32, vec_size](0)
                        ).cast[dist_dtype](),
                    )
            else:
                comptime if coop_size > 1:

                    @inline(.always)
                    def load_slice(
                        offset: Int,
                    ) {imm} -> SIMD[.float32, vec_size]:
                        return load_dist[vec_size](offset)

                    @inline(.always)
                    def load_scalar(offset: Int) {imm} -> Float32:
                        return load_dist[1](offset)[0]

                    comptime if exact:
                        sampled_id = _sampling_rejection_loop_coop_exact[
                            vec_size, block_size, coop_size
                        ](
                            _d,
                            k,
                            p_fx,
                            z_fx,
                            generator,
                            coop,
                            coop_ws.unsafe_value(),
                            coop_table,
                            vec_begin,
                            vec_end,
                            load_slice,
                            load_scalar,
                        )
                    else:
                        var drawn = _sampling_rejection_loop_coop[
                            vec_size,
                            block_size,
                            dtype,
                            deterministic,
                            coop_size,
                        ](
                            _d,
                            k,
                            p_eff,
                            z,
                            generator,
                            coop,
                            coop_ws.unsafe_value(),
                            coop_table,
                            vec_begin,
                            vec_end,
                            load_slice,
                            load_scalar,
                        )
                        sampled_id = drawn[0]
                else:
                    @__address_space(.shared)
                    var sampled_id_sram_storage = Array[Int, 1](
                        uninitialized=True
                    )
                    var sampled_id_sram = sampled_id_sram_storage.unsafe_ptr()
                    @__address_space(.shared)
                    var last_valid_id_sram_storage = Array[Int, 1](
                        uninitialized=True
                    )
                    var last_valid_id_sram = (
                        last_valid_id_sram_storage.unsafe_ptr()
                    )

                    var probs_vec: SIMD[.float32, vec_size]
                    var q: Float32 = z
                    var low: Float32 = 0.0
                    var high: Float32 = 1.0

                    @inline(.always)
                    def load_row(
                        offset: Int,
                    ) {imm} -> SIMD[.float32, vec_size]:
                        return load_dist[vec_size](offset)

                    # A row without a candidate must not read stale shared memory.
                    if tx == 0:
                        last_valid_id_sram[] = -1
                    barrier()

                    comptime if exact:
                        var q_fx = z_fx
                        while low < high:
                            var u_fx = _draw_target(
                                generator.step_uniform()[0], q_fx
                            )
                            sampled_id = _inverse_cdf_draw_exact[
                                vec_size, block_size
                            ](
                                _d,
                                low,
                                u_fx,
                                load_row,
                                sampled_id_sram,
                                last_valid_id_sram,
                            )

                            if sampled_id < 0:
                                # Non-finite logits can leave the row without a
                                # valid token.
                                sampled_id = 0
                                break

                            var pivot_0 = Float32(load_dist[1](sampled_id))
                            var pivot_1 = (pivot_0 + high) / 2.0

                            var thread_vc_0_total = ValueCount[.uint64](0, 0)
                            var thread_vc_1_total = ValueCount[.uint64](0, 0)

                            for i in range(ceildiv(_d, block_size * vec_size)):
                                probs_vec = 0
                                if (i * block_size + tx) * vec_size < _d:
                                    probs_vec = load_dist[vec_size](
                                        (i * block_size + tx) * vec_size
                                    )
                                var gt_pivot_0 = probs_vec.gt(pivot_0)
                                var gt_pivot_1 = probs_vec.gt(pivot_1)
                                var probs_mass = _fixed_mass32(probs_vec)
                                var mass_0 = gt_pivot_0.select(
                                    probs_mass, 0
                                ).cast[.uint64]()
                                var count_0 = gt_pivot_0.select(
                                    SIMD[.int32, vec_size](1), 0
                                )
                                var mass_1 = gt_pivot_1.select(
                                    probs_mass, 0
                                ).cast[.uint64]()
                                var count_1 = gt_pivot_1.select(
                                    SIMD[.int32, vec_size](1), 0
                                )
                                thread_vc_0_total += ValueCount[.uint64](
                                    mass_0.reduce_add(), count_0.reduce_add()
                                )
                                thread_vc_1_total += ValueCount[.uint64](
                                    mass_1.reduce_add(), count_1.reduce_add()
                                )

                            # Small top-k values usually accept the first
                            # pivot, so defer the second reduction.
                            var aggregate_gt_pivot_0 = (
                                _block_reduce_value_count[
                                    .uint64, broadcast=True
                                ](thread_vc_0_total)
                            )

                            if (
                                aggregate_gt_pivot_0.count < Int32(k)
                                and aggregate_gt_pivot_0.value <= p_fx
                            ):
                                # A zero top-p budget must still accept the
                                # argmax.
                                break

                            var aggregate_gt_pivot_1 = (
                                _block_reduce_value_count[
                                    .uint64, broadcast=True
                                ](thread_vc_1_total)
                            )

                            if (
                                aggregate_gt_pivot_1.count < Int32(k)
                                and aggregate_gt_pivot_1.value <= p_fx
                            ):
                                low = pivot_0
                                high = pivot_1
                                q_fx = aggregate_gt_pivot_0.value
                            else:
                                low = pivot_1
                                q_fx = aggregate_gt_pivot_1.value
                    else:
                        while low < high:
                            var u = generator.step_uniform()[0] * q
                            sampled_id = _inverse_cdf_draw[
                                vec_size, block_size, dtype, deterministic
                            ](
                                _d,
                                low,
                                u,
                                load_row,
                                sampled_id_sram,
                                last_valid_id_sram,
                            )

                            if sampled_id < 0:
                                # Non-finite logits can leave the row without a valid token.
                                sampled_id = 0
                                break

                            var pivot_0 = Float32(load_dist[1](sampled_id))
                            var pivot_1 = (pivot_0 + high) / 2.0

                            var thread_vc_0_total = ValueCount[.float32](0.0, 0)
                            var thread_vc_1_total = ValueCount[.float32](0.0, 0)

                            for i in range(ceildiv(_d, block_size * vec_size)):
                                probs_vec = 0
                                if (i * block_size + tx) * vec_size < _d:
                                    probs_vec = load_dist[vec_size](
                                        (i * block_size + tx) * vec_size
                                    )
                                var probs_gt_pivot_0_values = SIMD[
                                    .float32, vec_size
                                ]()
                                var probs_gt_pivot_0_counts = SIMD[
                                    .int32, vec_size
                                ]()
                                var probs_gt_pivot_1_values = SIMD[
                                    .float32, vec_size
                                ]()
                                var probs_gt_pivot_1_counts = SIMD[
                                    .int32, vec_size
                                ]()

                                comptime for j in range(vec_size):
                                    var idx = (
                                        i * block_size + tx
                                    ) * vec_size + j
                                    var is_valid = idx < _d

                                    var gt_pivot_0 = probs_vec[j] > pivot_0
                                    probs_gt_pivot_0_values[j] = probs_vec[
                                        j
                                    ] if gt_pivot_0 else 0.0
                                    probs_gt_pivot_0_counts[j] = Int32(1) if (
                                        gt_pivot_0 and is_valid
                                    ) else Int32(0)

                                    var gt_pivot_1 = probs_vec[j] > pivot_1
                                    probs_gt_pivot_1_values[j] = probs_vec[
                                        j
                                    ] if gt_pivot_1 else 0.0
                                    probs_gt_pivot_1_counts[j] = Int32(1) if (
                                        gt_pivot_1 and is_valid
                                    ) else Int32(0)

                                thread_vc_0_total += ValueCount[.float32](
                                    probs_gt_pivot_0_values.reduce_add(),
                                    probs_gt_pivot_0_counts.reduce_add(),
                                )
                                thread_vc_1_total += ValueCount[.float32](
                                    probs_gt_pivot_1_values.reduce_add(),
                                    probs_gt_pivot_1_counts.reduce_add(),
                                )

                            # Small top-k values usually accept the first pivot, so
                            # defer the second reduction.
                            var aggregate_gt_pivot_0 = (
                                _block_reduce_value_count[
                                    .float32, broadcast=True
                                ](thread_vc_0_total)
                            )

                            if (
                                aggregate_gt_pivot_0.count < Int32(k)
                                and aggregate_gt_pivot_0.value <= p_eff
                            ):
                                # A zero top-p budget must still accept the argmax.
                                break

                            var aggregate_gt_pivot_1 = (
                                _block_reduce_value_count[
                                    .float32, broadcast=True
                                ](thread_vc_1_total)
                            )

                            if (
                                aggregate_gt_pivot_1.count < Int32(k)
                                and aggregate_gt_pivot_1.value <= p_eff
                            ):
                                low = pivot_0
                                high = pivot_1
                                q = aggregate_gt_pivot_0.value
                            else:
                                low = pivot_1
                                q = aggregate_gt_pivot_1.value

                barrier()

        # Temperature 0 arrives as top_k=1. Every token tied at the row
        # maximum passes the accept test, so the seed would pick among exact
        # ties; greedy decoding is argmax with the lowest index, the rule of
        # `_argmax_block_partial`, which this reuses.
        if k == 1:
            comptime if is_apple_gpu():
                if tx == 0:
                    var best = probs_row[Idx[0], 0]
                    sampled_id = 0
                    for j in range(1, _d):
                        var v = probs_row[Idx[0], j]
                        if v > best:
                            best = v
                            sampled_id = j
            else:
                var best = _block_reduce_topk[ascending=True](
                    _argmax_block_partial[dtype, vec_size, 1](
                        probs_ptr.as_unsafe_any_origin(),
                        vec_begin * vec_size,
                        (vec_end - vec_begin) * vec_size,
                        False,
                        Int(tx),
                        block_size,
                    )
                )
                sampled_id = best.p
                comptime if coop_size > 1:
                    # The blocks combine their own NaN-free maxima: `row_max`
                    # is NaN on an all-NaN row, which no `best.u` matches.
                    # Float32 holds every vocabulary index exactly.
                    sampled_id = Int(
                        coop.combine[2, _coop_first_argmax](
                            coop_ws.unsafe_value(),
                            coop_table,
                            SIMD[.float32, 2](
                                best.u.cast[.float32](), Float32(best.p)
                            ),
                        )[1]
                    )

        if tx == 0 and rank == 0:
            output[bx] = Scalar[out_idx_type](sampled_id)


def topk_topp_sampling_from_prob[
    dtype: DType,
    out_idx_type: DType,
    block_size: Int = 1024,
    from_logits: Bool = False,
    emit_dist: Bool = False,
    dist_dtype: DType = .float32,
    DistLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64, Int64].Ts,
        stride_types=Coord[Int64, ComptimeInt[1]].Ts,
    ],
    TopKArrLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    IndicesLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    TopPArrLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    SeedLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    TemperatureLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    MinPLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    TopKArrEngine: TensorEngine = DefaultEngine[element_width=1],
    IndicesEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPArrEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    MinPEngine: TensorEngine = DefaultEngine[element_width=1],
    # Defaulted because `out_dist` is optional: when it is None there is no
    # tile argument for the engine to be inferred from.
    OutDistEngine: TensorEngine = DefaultEngine[element_width=1],
    DistRowsLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    DistRowsEngine: TensorEngine = DefaultEngine[element_width=1],
    dist_rows_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
](
    ctx: DeviceContext,
    probs: TileTensor[mut=False, dtype, ...],
    output: TileTensor[mut=True, out_idx_type, ...],
    top_k_val: Int,
    top_p_val: Float32 = 1.0,
    deterministic: Bool = True,
    rng_seed: Optional[
        TileTensor[.uint64, SeedLayoutType, ImmAnyOrigin, Engine=SeedEngine]
    ] = None,
    rng_offset: UInt64 = 0,
    indices: Optional[
        TileTensor[
            out_idx_type,
            IndicesLayoutType,
            ImmAnyOrigin,
            Engine=IndicesEngine,
        ]
    ] = None,
    top_k_arr: Optional[
        TileTensor[
            out_idx_type,
            TopKArrLayoutType,
            ImmAnyOrigin,
            Engine=TopKArrEngine,
        ]
    ] = None,
    top_p_arr: Optional[
        TileTensor[
            .float32,
            TopPArrLayoutType,
            ImmAnyOrigin,
            Engine=TopPArrEngine,
        ]
    ] = None,
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
    min_p: Optional[
        TileTensor[.float32, MinPLayoutType, ImmAnyOrigin, Engine=MinPEngine]
    ] = None,
    out_dist: Optional[
        TileTensor[
            dist_dtype, DistLayoutType, MutAnyOrigin, Engine=OutDistEngine
        ]
    ] = None,
    dist_rows: Optional[
        TileTensor[
            .int64, DistRowsLayoutType, dist_rows_origin, Engine=DistRowsEngine
        ]
    ] = {},
    num_coop_blocks: Int = 0,
) raises:
    """Joint top-k + top-p sampling from probability distribution.

    Performs stochastic sampling considering only tokens that satisfy both the
    top-k count constraint AND the top-p nucleus constraint. When top_p_val is
    1.0 (default) this behaves identically to top-k sampling alone.

    When `emit_dist` is set, the masked renormalized distribution is written
    to `out_dist` as well; see the kernel docstring.

    When `from_logits` is True, `probs` contains raw logits: softmax with
    per-row temperature scaling and the optional min-p mask are fused into
    the sampling kernel, avoiding the [batch_size, d] probability round-trip
    through global memory and the separate softmax / mask kernel launches.

    Parameters:
        dtype: Element type of the `probs` tensor.
        out_idx_type: Index type used for the sampled output indices.
        block_size: Number of threads per block (defaults to 1024).
        from_logits: If True, `probs` holds raw logits and softmax with
            per-row temperature scaling and min-p masking is fused into
            the kernel (defaults to False).
        emit_dist: If True, also write the masked renormalized distribution
            to `out_dist` (defaults to False).
        dist_dtype: Element type of `out_dist`.
        DistLayoutType: Memory layout of the optional `out_dist` tensor.
        TopKArrLayoutType: Memory layout of the optional `top_k_arr` tensor.
        IndicesLayoutType: Memory layout of the optional `indices` tensor.
        TopPArrLayoutType: Memory layout of the optional `top_p_arr` tensor.
        SeedLayoutType: Memory layout of the optional `rng_seed` tensor.
        TemperatureLayoutType: Memory layout of the optional `temperature`
            tensor.
        MinPLayoutType: Memory layout of the optional `min_p` tensor.
        TopKArrEngine: Engine of the optional `top_k_arr` tensor.
        IndicesEngine: Engine of the optional `indices` tensor.
        TopPArrEngine: Engine of the optional `top_p_arr` tensor.
        SeedEngine: Engine of the optional `rng_seed` tensor.
        TemperatureEngine: Engine of the optional `temperature`
            tensor.
        MinPEngine: Engine of the optional `min_p` tensor.
        OutDistEngine: Engine of the optional `out_dist` tensor.
        DistRowsLayoutType: Memory layout of the optional `dist_rows` tensor.
        DistRowsEngine: Engine of the optional `dist_rows` tensor.
        dist_rows_origin: Origin of the optional `dist_rows` tensor.

    Args:
        ctx: Device context for kernel execution.
        probs: Input probability distribution [batch_size, d], or raw logits
            when `from_logits` is True.
        output: Output sampled indices [batch_size].
        top_k_val: Default top-k value (number of top tokens to consider).
        top_p_val: Default top-p value (nucleus probability threshold).
        deterministic: If True (the default), returns the same token for a
            row however many blocks share it, at extra sampling cost.
        rng_seed: Optional per-row seed tensor [batch_size], indexed by the
            request's logical row (see `indices`). If None, defaults to 0.
        rng_offset: Random offset for Random number generator.
        indices: Optional row indices for batch indexing [batch_size].
        top_k_arr: Optional per-row top-k values [batch_size].
        top_p_arr: Optional per-row top-p values [batch_size].
        temperature: Optional per-row temperature values [batch_size]. Only
            used when `from_logits` is True; defaults to 1.0 per row.
        min_p: Optional per-row min-p thresholds [batch_size]. Only used
            when `from_logits` is True.
        out_dist: Output masked distribution [batch_size, d]. Required when
            `emit_dist` is set.
        dist_rows: Optional [batch_size] rows of `out_dist` that each row
            writes its distribution to: rows of a pool that holds more rows
            than the batch, at least `d` wide. Without it, row `i` writes
            row `i`. A row reads back what it writes to find its token, so
            rows that share an entry must be ones whose token and
            distribution the caller ignores, such as padding rows. Only used
            with `emit_dist`.
        num_coop_blocks: Blocks per row to split the fused softmax and the
            search across, for tests and profiles that want a group size other
            than the one the device picks. Only used with `from_logits`;
            values above what the device can keep resident fall back to the
            largest group that fits. Zero derives the group from the device.

    Raises:
        Error: If tensor ranks or shapes are invalid.
    """

    comptime assert probs.rank == 2, "probs rank must be 2"
    comptime assert output.rank == 1, "output rank must be 1"

    var shape = probs.layout.shape_coord()
    var batch_size = Int(shape[0])
    var d = Int(shape[1])

    def trace_information() {imm} -> String:
        return String(";").join(
            Span(
                [
                    trace_arg("probs", shape, dtype),
                    String(t"top_k_val={top_k_val}"),
                    String(t"top_p_val={top_p_val}"),
                ]
            )
        )

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "topk_topp_sampling_from_prob",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        var out_shape = output.layout.shape_coord()
        if Int(out_shape[0]) != batch_size:
            raise Error("output batch size must match probs batch size")

        # Use up to 8 elements per vector to minimize the number of chunks
        # (and therefore the number of block-level reductions in inner loops).
        # GPU vector loads handle wider-than-native SIMD efficiently, and the
        # per-element idx < d guard handles non-aligned tails correctly.
        var vec_size = gcd(8, d)

        var indices_ptr: Optional[
            ImmPointer[Scalar[out_idx_type], ImmAnyOrigin]
        ] = None
        if case .some(indices) = indices:
            indices_ptr = indices.unsafe_ptr()

        var top_k_ptr: Optional[
            ImmPointer[Scalar[out_idx_type], ImmAnyOrigin]
        ] = None
        if case .some(top_k_arr) = top_k_arr:
            top_k_ptr = top_k_arr.unsafe_ptr()

        var top_p_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
        if case .some(top_p_arr) = top_p_arr:
            top_p_ptr = top_p_arr.unsafe_ptr()

        var seed_ptr: Optional[ImmPointer[UInt64, ImmAnyOrigin]] = None
        if case .some(rng_seed) = rng_seed:
            seed_ptr = rng_seed.unsafe_ptr()

        var temperature_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
        if case .some(temperature) = temperature:
            temperature_ptr = temperature.unsafe_ptr()

        var min_p_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
        if case .some(min_p) = min_p:
            min_p_ptr = min_p.unsafe_ptr()

        var dist_ptr: Optional[
            MutPointer[Scalar[dist_dtype], MutAnyOrigin]
        ] = None
        var dist_rows_ptr: Optional[
            ImmPointer[Int64, ImmUnsafeUntrackedOrigin]
        ] = None
        var dist_stride = d

        comptime if emit_dist:
            guard case .some(dist) = out_dist else:
                raise Error("out_dist is required when emit_dist is set")
            var dist_shape = dist.layout.shape_coord()
            # A pool's rows can be wider than the probs: the tail stays as
            # the pool's owner left it.
            if Int(dist_shape[1]) != d and (
                not dist_rows or Int(dist_shape[1]) < d
            ):
                raise Error("out_dist rows must match the probs width")
            if case .some(rows) = dist_rows:
                if Int(rows.layout.shape_coord()[0]) != batch_size:
                    raise Error("dist_rows must hold one row per probs row")
                dist_rows_ptr = rows.unsafe_ptr().unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ]()
            else:
                if Int(dist_shape[0]) != batch_size:
                    raise Error("out_dist shape must match probs shape")
            dist_ptr = dist.unsafe_ptr()
            dist_stride = Int(dist_shape[1])
            # The vector stores start each row at `row * dist_stride`.
            vec_size = gcd(vec_size, dist_stride)

        # A speculative-decoding step that skips its drafter samples zero
        # draft rows, and a zero grid is rejected by `enqueue_function`.
        if batch_size == 0:
            return

        # Apple keeps its single-block path; every other target splits the row
        # across a resident group sized from the device.
        comptime coop_capable = from_logits and not ctx.target.is_apple_gpu()
        # A launch whose k is the scalar one draws each row's argmax, which one
        # block does in a single pass: a group would only add its barrier and
        # its zeroed counters to that pass. A per-row k vector can still hold a
        # row with k > 1, so the vector case keeps the split and the kernel's
        # own greedy exit handles the rows that ask for it.
        var greedy_launch = top_k_val == 1
        if case .some(_) = top_k_arr:
            greedy_launch = False
        var coop = 1
        comptime if coop_capable:
            if not greedy_launch:
                coop = coop_group_size(
                    ctx, batch_size, block_size, d // vec_size, num_coop_blocks
                )
        var coop_buf = ctx.enqueue_create_buffer[.int32](
            coop_row_words(batch_size, coop) if coop > 1 else 1
        )
        var coop_ptr: Optional[MutPointer[Int32, MutAnyOrigin]] = None
        if coop > 1:
            # Barrier counters must start at zero.
            ctx.enqueue_memset(coop_buf, 0)
            coop_ptr = coop_buf.unsafe_ptr().as_unsafe_any_origin()
        var hist_buf = ctx.enqueue_create_buffer[.uint64](
            cutoff_hist_words(batch_size, coop) if coop > 1 else 1
        )
        var hist_ptr: Optional[MutPointer[UInt64, MutAnyOrigin]] = None
        if coop > 1:
            hist_ptr = hist_buf.unsafe_ptr().as_unsafe_any_origin()

        @__allow_legacy_any_origin_fields
        def launch_kernel[
            vec_size: Int, deterministic: Bool, coop_size: Int
        ]() raises {imm}:
            comptime kernel = TopKTopPSamplingFromProbKernel[
                probs.LayoutType,
                ImmOrigin(probs.origin),
                output.LayoutType,
                output.origin,
                block_size,
                vec_size,
                dtype,
                out_idx_type,
                deterministic,
                from_logits,
                emit_dist,
                dist_dtype,
                coop_size,
                ProbsEngine=probs.Engine,
                OutputEngine=output.Engine,
            ]
            ctx.enqueue_function[kernel](
                probs.as_imm(),
                output,
                dist_ptr,
                dist_rows_ptr,
                Int32(dist_stride),
                indices_ptr,
                top_k_ptr,
                Int32(top_k_val),
                top_p_ptr,
                top_p_val,
                Int32(d),
                seed_ptr,
                rng_offset,
                temperature_ptr,
                min_p_ptr,
                coop_ptr,
                hist_ptr,
                execution_config=pdl_launch_config(
                    grid_dim=batch_size * coop_size,
                    block_dim=block_size,
                    pdl_level=PDLLevel.ON,
                ),
            )

        # `vec_size = gcd(8, d)`, so 8 is the widest case.
        def dispatch_vec_size[deterministic: Bool]() raises {imm}:
            comptime for param_vec_size in [8, 4, 2, 1]:
                if vec_size == param_vec_size:
                    comptime if coop_capable:
                        comptime for param_coop in [2, 4, 8, 16]:
                            if coop == param_coop:
                                return launch_kernel[
                                    param_vec_size, deterministic, param_coop
                                ]()
                    return launch_kernel[param_vec_size, deterministic, 1]()

        if deterministic:
            dispatch_vec_size[True]()
        else:
            dispatch_vec_size[False]()
        _ = coop_buf^
        _ = hist_buf^


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_size))
)
@__name(t"topk_topp_masked_probs_{dtype}_{coop_size}")
def TopKTopPMaskedProbsKernel[
    block_size: Int,
    vec_size: Int,
    dtype: DType,
    LogitsLayoutType: TensorLayout,
    logits_origin: ImmOrigin,
    ProbsLayoutType: TensorLayout,
    coop_size: Int = 1,
    *,
    LogitsEngine: TensorEngine,
    ProbsEngine: TensorEngine,
](
    logits: TileTensor[
        dtype, LogitsLayoutType, logits_origin, Engine=LogitsEngine
    ],
    probs: TileTensor[
        .float32, ProbsLayoutType, MutAnyOrigin, Engine=ProbsEngine
    ],
    top_k_arr: Optional[ImmPointer[Int64, ImmAnyOrigin]],
    top_k_val: Int32,
    top_p_arr: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    top_p_val: Float32,
    temperature: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    d: Int32,
    coop_ws: Optional[MutPointer[Int32, MutAnyOrigin]],
    hist_ws: Optional[MutPointer[UInt64, MutAnyOrigin]],
):
    """Writes each row's top-k/top-p masked softmax.

    A row whose total mass is not finite (a NaN logit the row max ignores, so
    only that weight goes NaN) has no distribution to report and comes out
    all-zero -- the same row shape the `emit_dist` sampler zeroes for the
    draft side.

    A row with k == 1 gets a one-hot at its first maximum (lowest index, NaN
    never wins), whatever its temperature, top-p or mass, rather than
    splitting the mass across tied maxima; that is the token `ops.argmax`
    and a k == 1 draw pick. So a k == 1 row without a finite mass still names
    a token instead of coming out all-zero: column 0 of an all `-inf` row,
    the column of a `+inf`, the finite maximum beside a lone NaN.

    With `coop_size` above one, `coop_size` blocks share a row: each owns a
    contiguous slice and combines whole-row statistics through `coop_ws`. The
    launch must keep every block in a group resident.

    Parameters:
        block_size: Number of threads per block.
        vec_size: Number of elements each thread loads per access.
        dtype: Element type of `logits`.
        LogitsLayoutType: Memory layout of the `logits` tile.
        logits_origin: Origin tag for the immutable `logits` tile.
        ProbsLayoutType: Memory layout of the `probs` tile.
        coop_size: Blocks sharing each row; 1 keeps the whole row in one
            block and compiles the cross-block traffic away.
        LogitsEngine: Storage engine backing the `logits` tile.
        ProbsEngine: Storage engine backing the `probs` tile.

    Args:
        logits: Input logits [batch_size, d].
        probs: Output masked renormalized distribution [batch_size, d].
        top_k_arr: Optional per-row top-k [batch_size].
        top_k_val: Default top-k if `top_k_arr` is null.
        top_p_arr: Optional per-row top-p [batch_size].
        top_p_val: Default top-p if `top_p_arr` is null.
        temperature: Optional per-row temperature [batch_size].
        d: Vocabulary size.
        coop_ws: Zeroed cross-block workspace; required when `coop_size`
            exceeds one, ignored otherwise.
        hist_ws: Cross-block cutoff histogram workspace of
            `cutoff_hist_words(batch_size, coop_size)` words; required when
            `coop_size` exceeds one, ignored otherwise.
    """
    comptime assert (
        not is_apple_gpu()
    ), "TopKTopPMaskedProbsKernel is not supported on Apple GPUs"
    var _d = Int(d)
    var n_vec = _d // vec_size
    var bx, rank = divmod(block_idx.x, coop_size)
    var tx = thread_idx.x

    # Contiguous slices make block-rank order match token order.
    var slice_vec = ceildiv(n_vec, coop_size)
    var vec_begin = min(rank * slice_vec, n_vec)
    var vec_end = min(vec_begin + slice_vec, n_vec)

    # The single-block specialization never dereferences `coop_ws`.
    var coop = CoopRow[coop_size](bx, rank)
    var coop_table = unsafe_stack_allocation[
        coop_size * COOP_SLOT_FLOATS,
        Float32,
        alignment=16,
        address_space=.shared,
    ]()

    wait_on_dependent_grids()
    launch_dependent_grids()

    var k = Int(top_k_val)
    if case .some(top_k_arr) = top_k_arr:
        k = Int(top_k_arr.unsafe_load(bx))
    if k <= 0 or k > _d:
        k = _d

    var p = top_p_val
    if case .some(top_p_arr) = top_p_arr:
        p = top_p_arr.unsafe_offset(bx)[]
    p = p.clamp(Float32(0.0), Float32(1.0))

    var temp_val = Float32(1.0)
    if case .some(temperature) = temperature:
        temp_val = temperature.unsafe_offset(bx)[]
    # Clamp so a greedy (T=0) row cannot divide by zero.
    var inv_temp = 1.0 / max(temp_val, Float32(1e-6))

    var logits_row = logits[bx : bx + 1, :]

    if k == 1:
        var best = _block_reduce_topk[ascending=True](
            _argmax_block_partial[dtype, vec_size, 1](
                logits_row.unsafe_ptr().as_unsafe_any_origin(),
                vec_begin * vec_size,
                (vec_end - vec_begin) * vec_size,
                False,
                Int(tx),
                block_size,
            )
        )
        var first: Int
        comptime if coop_size > 1:
            first = Int(
                coop.combine[2, _coop_first_argmax](
                    coop_ws.unsafe_value(),
                    coop_table,
                    SIMD[.float32, 2](best.u.cast[.float32](), Float32(best.p)),
                )[1]
            )
        else:
            if tx == 0:
                coop_table.unsafe_store(0, Float32(best.p))
            barrier()
            first = Int(coop_table.unsafe_load(0))
        var top1_row = probs[bx : bx + 1, :]
        for i in range(vec_begin + Int(tx), vec_end, block_size):
            var one_hot = SIMD[.float32, vec_size](0)
            comptime for j in range(vec_size):
                if i * vec_size + j == first:
                    one_hot[j] = 1.0
            top1_row.store((Idx[0], i * vec_size), one_hot)
        return

    # Every block needs the same row maximum because the search contains
    # group barriers.
    var thread_max = Float32.min
    for i in range(vec_begin + Int(tx), vec_end, block_size):
        var v = logits_row.load[width=vec_size]((Idx[0], i * vec_size)).cast[
            .float32
        ]()
        thread_max = max(thread_max, v.reduce_max())
    var m = block.max[block_size=block_size, broadcast=True](thread_max)
    comptime if coop_size > 1:
        m = coop.combine[1, _coop_max](
            coop_ws.unsafe_value(), coop_table, SIMD[.float32, 1](m)
        )[0]

    @inline(.always)
    def compute_e(offset: Int) {imm} -> SIMD[.float32, vec_size]:
        var v = logits_row.load[width=vec_size]((Idx[0], offset)).cast[
            .float32
        ]()
        return exp((v - m) * inv_temp)

    var probs_row = probs[bx : bx + 1, :]

    # Total mass, plus how many tokens carry any. At most k positive tokens
    # need no top-k search: cutoff zero already keeps the full positive set.
    var thread_sum = Float32(0)
    var thread_pos: Int32 = 0
    for i in range(vec_begin + Int(tx), vec_end, block_size):
        var e = compute_e(i * vec_size)
        # Repeated exponentiation costs more than the wider cache traffic on
        # AMD; each thread reuses its own output slice until the final write.
        comptime if is_amd_gpu():
            probs_row.store((Idx[0], i * vec_size), e)
        thread_sum += e.reduce_add()
        if k < _d:
            comptime for j in range(vec_size):
                if e[j] > 0:
                    thread_pos += 1

    var z: Float32
    var positive_count = Int32(0)
    if k < _d:
        var total = _block_reduce_value_count[.float32, broadcast=True](
            ValueCount[.float32](thread_sum, thread_pos)
        )
        z = total.value
        positive_count = total.count
    else:
        z = block.sum[block_size=block_size, broadcast=True](thread_sum)
    comptime if coop_size > 1:
        # `k` is identical across the group, so this conditional is collective.
        var totals = coop.combine[2, _coop_sum](
            coop_ws.unsafe_value(),
            coop_table,
            SIMD[.float32, 2](z, Float32(positive_count)),
        )
        z = totals[0]
        positive_count = Int32(totals[1])
    var p_eff = _topp_budget(p, z)

    # A row whose total mass is not finite has no distribution to report:
    # `e / NaN` is NaN wherever the predicate holds, and the verifier reads
    # these slots as the target's probabilities. Zero the row outright and
    # skip the search, whose bracket walk has no meaning on a NaN mass.
    var has_dist = isfinite(z)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def load_e(offset: Int) {imm} -> SIMD[.float32, vec_size]:
        comptime if is_amd_gpu():
            return probs_row.load[width=vec_size]((Idx[0], offset))
        else:
            return compute_e(offset)

    var cut = Float32(0)
    var mass_s = z
    var cutoff_scratch = _cutoff_scratch()
    if has_dist and (positive_count > Int32(k) or z > p_eff):
        var refined: Tuple[Float32, Float32]
        if k == _d:
            refined = _topk_topp_cutoff_search[
                vec_size,
                block_size,
                track_count=False,
                coop_size=coop_size,
            ](
                _d,
                Int32(k),
                _budget_to_fixed(p_eff),
                0.0,
                1.0,
                z,
                coop,
                coop_ws,
                hist_ws,
                bx,
                vec_begin,
                vec_end,
                load_e,
                cutoff_scratch,
            )
        else:
            refined = _topk_topp_cutoff_search[
                vec_size, block_size, coop_size=coop_size
            ](
                _d,
                Int32(k),
                _budget_to_fixed(p_eff),
                0.0,
                1.0,
                z,
                coop,
                coop_ws,
                hist_ws,
                bx,
                vec_begin,
                vec_end,
                load_e,
                cutoff_scratch,
            )
        cut = refined[0]
        mass_s = refined[1]

    for i in range(vec_begin + Int(tx), vec_end, block_size):
        var e = load_e(i * vec_size)
        var masked = (e.gt(cut)).select(e / mass_s, SIMD[.float32, vec_size](0))
        if not has_dist:
            masked = SIMD[.float32, vec_size](0)
        probs_row.store((Idx[0], i * vec_size), masked)


def topk_topp_masked_probs[
    dtype: DType,
    block_size: Int = 1024,
    TopKArrLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    TopPArrLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    TemperatureLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64].Ts,
        stride_types=Coord[ComptimeInt[1]].Ts,
    ],
    ProbsLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64, Int64].Ts,
        stride_types=Coord[Int64, ComptimeInt[1]].Ts,
    ],
    TopKArrEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPArrEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    *,
    ProbsEngine: TensorEngine,
](
    ctx: DeviceContext,
    logits: TileTensor[mut=False, dtype, ...],
    probs: TileTensor[
        .float32, ProbsLayoutType, MutAnyOrigin, Engine=ProbsEngine
    ],
    top_k_val: Int,
    top_p_val: Float32 = 1.0,
    top_k_arr: Optional[
        TileTensor[
            .int64, TopKArrLayoutType, ImmAnyOrigin, Engine=TopKArrEngine
        ]
    ] = None,
    top_p_arr: Optional[
        TileTensor[
            .float32, TopPArrLayoutType, ImmAnyOrigin, Engine=TopPArrEngine
        ]
    ] = None,
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
) raises:
    """Computes per-row top-k/top-p masked softmax.

    See `TopKTopPMaskedProbsKernel` for what the output means.

    Parameters:
        dtype: Element type of `logits`.
        block_size: Threads per block.
        TopKArrLayoutType: Memory layout of `top_k_arr`.
        TopPArrLayoutType: Memory layout of `top_p_arr`.
        TemperatureLayoutType: Memory layout of `temperature`.
        ProbsLayoutType: Memory layout of `probs`.
        TopKArrEngine: Engine policy of `top_k_arr`.
        TopPArrEngine: Engine policy of `top_p_arr`.
        TemperatureEngine: Engine policy of `temperature`.
        ProbsEngine: Engine policy of `probs`.

    Args:
        ctx: Device context.
        logits: Input logits [batch_size, d].
        probs: Output masked renormalized distribution [batch_size, d].
        top_k_val: Default top-k; `<= 0` or `> d` keeps every token.
        top_p_val: Default top-p threshold.
        top_k_arr: Optional per-row top-k [batch_size].
        top_p_arr: Optional per-row top-p [batch_size].
        temperature: Optional per-row temperature [batch_size]; 0 is clamped.

    Raises:
        Error: If the tensor shapes disagree.
    """
    comptime assert logits.rank == 2, "logits rank must be 2"

    var shape = logits.layout.shape_coord()
    var batch_size = Int(shape[0])
    var d = Int(shape[1])

    def trace_information() {imm} -> String:
        return String(";").join(
            Span(
                [
                    trace_arg("logits", shape, dtype),
                    String(t"top_k={top_k_val}"),
                ]
            )
        )

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "topk_topp_masked_probs",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        var probs_shape = probs.layout.shape_coord()
        if Int(probs_shape[0]) != batch_size or Int(probs_shape[1]) != d:
            raise Error("probs shape must match the logits shape")

        # Speculative decoding runs this with zero rows on every step that has
        # no drafts to verify, and a grid of 0 is not a legal launch.
        if batch_size == 0:
            return

        var vec_size = gcd(8, d)

        var top_k_ptr: Optional[ImmPointer[Int64, ImmAnyOrigin]] = None
        if case .some(top_k_arr) = top_k_arr:
            top_k_ptr = top_k_arr.unsafe_ptr()

        var top_p_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
        if case .some(top_p_arr) = top_p_arr:
            top_p_ptr = top_p_arr.unsafe_ptr()

        var temperature_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
        if case .some(temperature) = temperature:
            temperature_ptr = temperature.unsafe_ptr()

        # Apple keeps its single-block path; every other target picks a
        # resident group for the row.
        comptime coop_capable = not ctx.target.is_apple_gpu()
        var coop = 1
        comptime if coop_capable:
            coop = coop_group_size(ctx, batch_size, block_size, d // vec_size)
        var coop_buf = ctx.enqueue_create_buffer[.int32](
            coop_row_words(batch_size, coop) if coop > 1 else 1
        )
        var coop_ptr: Optional[MutPointer[Int32, MutAnyOrigin]] = None
        if coop > 1:
            # Barrier counters must start at zero.
            ctx.enqueue_memset(coop_buf, 0)
            coop_ptr = coop_buf.unsafe_ptr().as_unsafe_any_origin()
        var hist_buf = ctx.enqueue_create_buffer[.uint64](
            cutoff_hist_words(batch_size, coop) if coop > 1 else 1
        )
        var hist_ptr: Optional[MutPointer[UInt64, MutAnyOrigin]] = None
        if coop > 1:
            hist_ptr = hist_buf.unsafe_ptr().as_unsafe_any_origin()

        @__allow_legacy_any_origin_fields
        def launch_kernel[vec_size: Int, coop_size: Int]() raises {imm}:
            comptime kernel = TopKTopPMaskedProbsKernel[
                block_size,
                vec_size,
                dtype,
                logits.LayoutType,
                ImmOrigin(logits.origin),
                probs.LayoutType,
                coop_size,
                LogitsEngine=logits.Engine,
                ProbsEngine=probs.Engine,
            ]
            ctx.enqueue_function[kernel](
                logits.as_imm(),
                probs,
                top_k_ptr,
                Int32(top_k_val),
                top_p_ptr,
                top_p_val,
                temperature_ptr,
                Int32(d),
                coop_ptr,
                hist_ptr,
                execution_config=pdl_launch_config(
                    grid_dim=batch_size * coop_size,
                    block_dim=block_size,
                    pdl_level=PDLLevel.ON,
                ),
            )

        # `vec_size = gcd(8, d)`, so 8 is the widest case.
        comptime for param_vec_size in [8, 4, 2, 1]:
            if vec_size == param_vec_size:
                comptime if coop_capable:
                    comptime for param_coop in [2, 4, 8, 16]:
                        if coop == param_coop:
                            launch_kernel[param_vec_size, param_coop]()
                            _ = coop_buf^
                            _ = hist_buf^
                            return
                launch_kernel[param_vec_size, 1]()
                _ = coop_buf^
                _ = hist_buf^
                return
