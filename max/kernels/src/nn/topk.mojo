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
"""Provides top-K selection kernels using warp- and block-level reductions for CPU and GPU."""

from std.atomic import Atomic, Ordering, fence
from std.math import align_up, ceildiv, exp, iota
from std.math.uutils import ufloordiv, udivmod
from std.memory import alloc, dealloc
from std.memory.alloc import Layout as AllocLayout
from std.sys import align_of, simd_width_of, size_of
from std.collections import OptionalReg

import max.gpu.primitives.warp as warp
from max.algorithm.functional import parallelize_over_rows
from max.algorithm.reduction import _get_nd_indices_from_flat_index
from std.bit import log2_floor
from max.gpu import (
    WARP_SIZE,
    thread_idx,
    block_dim,
    block_idx,
    lane_id,
    warp_id,
)
from max.gpu.sync import barrier
from max.gpu.primitives.grid_controls import (
    PDL,
    pdl_launch_attributes,
    pdl_launch_config,
)
from max.gpu.host import DeviceAttribute, DeviceContext, FuncAttribute
from max.gpu.host.info import is_cpu
from max.gpu.memory import external_memory
from std.sys.info import is_apple_gpu
from std.random import Random
from layout import (
    ComptimeInt,
    Coord,
    DefaultEngine,
    RowMajorLayout,
    TensorLayout,
    TensorEngine,
    TileTensor,
    row_major,
)
from layout.coord import CoordLike, DynamicCoord
from layout.layout import Layout
from std.math import log2
from std.memory import unsafe_stack_allocation
from nn.gather_scatter import normalize_neg_index
from nn.reshape import reshape
from nn.sampling import topk_topp_sampling_from_prob
from nn.sampling.spec_glue import rejection_residual
from max.runtime.tracing import Trace, TraceLevel, trace_arg

from std.utils.numerics import get_accum_type, max_or_inf, min_or_neg_inf
from max.gpu.primitives.grid_controls import PDLLevel

from .normalization import (
    _APPLE_STATIC_SHMEM_MAX_COUNT,
    _APPLE_STATIC_SHMEM_MAX_BYTES,
)


# `_APPLE_STATIC_SHMEM_MAX_COUNT` fills the whole 32K of Apple's static
# threadgroup memory; using it for the main buffer leaves no room for the small
# auxiliary allocations (the per-warp `s_sum`/counters) the compiler sums into
# the same kernel -- which pushed `fused_token_sampling` to 32800 B, 32 over
# Metal's 32768 limit. Reserve headroom so main buffer + auxiliaries stay under
# 32K. The main buffers here are vastly over-allocated (sized to the 32K bound
# but indexed only up to `block_size`), so shrinking them is free.
comptime _APPLE_STATIC_SHMEM_RESERVE_BYTES = 2 * 1024
comptime _APPLE_STATIC_SHMEM_USABLE_COUNT[T: AnyType] = (
    _APPLE_STATIC_SHMEM_MAX_BYTES - _APPLE_STATIC_SHMEM_RESERVE_BYTES
) // size_of[T]()

# Headroom the two-stage top-k keeps below the device's shared-memory limit.
# `topk_gpu` sizes stage 2 against the budget below, and `_topk_gpu` passes
# that same budget as the stage-2 launch's `MAX_DYNAMIC_SHARED_SIZE_BYTES`
# ceiling, so one compiled variant costs one CUDA function-cache key however
# `max_k` and `num_blocks_per_input` vary. It covers the kernel's static
# shared memory, which CUDA counts against the same limit.
comptime _TOPK_STAGE2_SMEM_HEADROOM_BYTES = 8192

# The most stage-1 partitions `topk_gpu` gives one input; stage 2 reduces
# their candidates in one block.
comptime _TOPK_MAX_BLOCKS_PER_INPUT = 8


@inline(.always)
def _topk_stage2_sort_len(num_candidates: Int) -> Int:
    """`num_candidates` rounded up to a power of two, and at least one.

    Stage 2 orders its candidates with a bitonic network, which needs its input
    length to be a power of two. The extra slots are padded with the dead
    sentinel and never reach the output.
    """
    var length = 1
    while length < num_candidates:
        length <<= 1
    return length


@inline(.always)
def _topk_stage2_apple_static_bytes[dtype: DType]() -> Int:
    """Bytes stage 2's Apple static shared-memory allocation covers.

    On Apple the kernel carves its candidate values, candidate slots and sample
    cache out of one `unsafe_stack_allocation` sized at compile time from
    `_APPLE_STATIC_SHMEM_USABLE_COUNT[TopK_2[dtype]]` *values*, so this -- not
    the SM's shared memory -- is the ceiling its request has to fit. The count
    is a value count, not a byte count: it happens to be 7680 bytes for
    `float32`, because `TopK_2[float32]` is 16 bytes and `Scalar[float32]` is 4.
    """
    return (
        _APPLE_STATIC_SHMEM_USABLE_COUNT[TopK_2[dtype]]
        * size_of[Scalar[dtype]]()
    )


@inline(.always)
def _topk_stage2_smem_budget[dtype: DType](ctx: DeviceContext) raises -> Int:
    """The most dynamic shared memory stage 2 may request on `ctx`'s device.

    On NVIDIA, 8 KiB under the per-block opt-in limit
    (`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`), the figure `cuFuncSetAttribute`
    enforces. It is not a fixed offset from the SM's capacity: 48 KiB on
    `sm_52` to `sm_61` whatever the SM holds, the whole SM on `sm_70` and
    `sm_75`, and 1 KiB under it from `sm_80` on.

    On Apple, the static allocation itself (`_topk_stage2_apple_static_bytes`),
    which is much smaller than the SM's shared memory and is the figure the
    kernel's `unsafe_stack_allocation` actually provides. Sizing the budget
    against the SM there would let `topk_gpu`'s partition count, and a direct
    `_topk_gpu` caller, write past that allocation.

    Other targets pass no ceiling and keep 8 KiB under the SM figure.
    """
    comptime if ctx.target.is_nvidia_gpu():
        return (
            ctx.device().get_attribute(
                DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
            )
            - _TOPK_STAGE2_SMEM_HEADROOM_BYTES
        )
    comptime if ctx.target.is_apple_gpu():
        return _topk_stage2_apple_static_bytes[dtype]()
    return (
        Int(ctx.default_device_info.shared_memory_per_multiprocessor)
        - _TOPK_STAGE2_SMEM_HEADROOM_BYTES
    )


@inline(.always)
def _topk_stage2_smem_bytes[
    dtype: DType
](max_k: Int, num_blocks_per_input: Int) -> Int:
    """Dynamic shared memory stage 2 requests to reduce its candidates.

    A value and an `Int` index for each of the `num_blocks_per_input * max_k`
    candidates, padded to a power of two because stage 2 sorts them with a
    bitonic network and then rounded up to whole warps, plus a value and two
    indices per sample-cache slot, rounded up to `WARP_SIZE` bytes.
    """
    comptime warp_size = DeviceContext[].default_device_info.warp_size
    var num_elem_reduced = align_up(
        _topk_stage2_sort_len(num_blocks_per_input * max_k), warp_size
    )
    var candidate_bytes = num_elem_reduced * (
        size_of[Scalar[dtype]]() + size_of[DType.int]()
    )
    var sample_cache_bytes = max_k * (
        size_of[Scalar[dtype]]() + 2 * size_of[DType.int]()
    )
    return align_up(candidate_bytes + sample_cache_bytes, warp_size)


@inline(.always)
def _dynamic_shape_of[
    dtype: DType, //
](input: TileTensor[mut=False, dtype, ...]) -> DynamicCoord[.int, input.rank]:
    """The all-dynamic `Coord` shape of `input`."""
    var shape = DynamicCoord[.int, input.rank]()
    comptime for i in range(input.rank):
        shape.replace_dynamic[i](Int(input.dim[i]()))
    return shape


@inline(.always)
def _dynamic_shape_of[
    dtype: DType, //
](
    input: TileTensor[mut=False, dtype, ...], axis: Int, value: Int
) -> DynamicCoord[.int, input.rank]:
    """The shape of `input` with `value` substituted at the runtime `axis`."""
    var shape = DynamicCoord[.int, input.rank]()
    comptime for i in range(input.rank):
        var dim_value = Int(input.dim[i]())
        if i == axis:
            dim_value = value
        shape.replace_dynamic[i](dim_value)
    return shape


@inline(.always)
def _with_dim_at_axis[
    element_types: TypeList[Trait=CoordLike, ...], //
](shape: Coord[*element_types], axis: Int, value: Int) -> DynamicCoord[
    .int, Coord[*element_types].rank
]:
    """`shape` with `value` substituted at the runtime `axis`."""
    comptime rank = Coord[*element_types].rank
    var result = DynamicCoord[.int, rank]()
    comptime for i in range(rank):
        var dim_value = Int(shape[i])
        if i == axis:
            dim_value = value
        result.replace_dynamic[i](dim_value)
    return result


@inline(.always)
def top_k_shape_impl[
    dtype: DType
](
    input: TileTensor[mut=False, dtype, ...], max_k: Int, axis: Int
) raises -> DynamicCoord[.int, input.rank]:
    """
    Compute the output shape of a top/bottom k operation.

    Parameters:
        dtype: Data type of the input buffer.

    Args:
        input: The input tensor.
        max_k: The maximum K value.
        axis: The axis value in a tensor.

    Returns:
        The output shape.
    """

    # Normalize a negative axis up front, matching what `top_k()` itself does;
    # `TileTensor.dim()` has no negative-index case and would abort otherwise.
    var normalized_axis = normalize_neg_index(axis, input.rank)

    # Clamp max_k
    var axis_dim = Int(input.dim(normalized_axis))
    var bound_max_k = axis_dim if max_k == -1 else max_k

    if bound_max_k < 0 or bound_max_k > axis_dim:
        raise Error("[top/bottom-k] k must be within [0, input_shape[axis]]")

    return _dynamic_shape_of(input, normalized_axis, bound_max_k)


@inline(.always)
def _adjust_top_p[
    T: DType,
    address_space: AddressSpace = .generic,
](
    top_p: Scalar[T],
    values: Pointer[Scalar[T], _, address_space=address_space],
    k: Int,
    total_sum: Scalar[T],
) -> Scalar[T]:
    # Align the given top_p to the cumulative probability of the tokens.
    # For example, if after top_k we have three tokens with probabilities
    # [0.7, 0.2, 0.1] and top_p = 0.8, then we should sample from the first
    # two tokens with probabilities [0.7, 0.2], so we set _top_p = 0.9.
    var _top_p = Scalar[T](1)
    if top_p < 1:
        var cum_prob = Scalar[T](0)
        for ki in range(k):
            cum_prob += values.unsafe_offset(ki)[]
            if cum_prob >= top_p * total_sum:
                break
        _top_p = cum_prob / total_sum
    return _top_p


def top_k[
    dtype: DType,
    out_idx_type: DType,
    //,
    KEngine: TensorEngine,
    largest: Bool = True,
](
    input: TileTensor[mut=False, dtype, ...],
    max_k: Int,
    axis: Int,
    out_vals: TileTensor[mut=True, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    sorted: Bool,
    ctx: DeviceContext,
    k: Optional[
        TileTensor[.int64, RowMajorLayout[Int64], ImmAnyOrigin, Engine=KEngine],
    ] = None,
) raises:
    """
    Implementation of the Top K algorithm. Returns the top or bottom K elements
    and their index along a specified axis.

    Parameters:
        dtype: Data type of the input buffer.
        out_idx_type: The data dtype of the output indices (default == .int64).
        KEngine: Engine policy of the `k` tensor.
        largest: Whether to find the maximum (top k) or minimum value (bottom k).

    Args:
        input: The input tensor.
        max_k: The largest number of top elements.
        axis: The axis along which to operate.
        out_vals: Output values.
        out_idxs: Output indices.
        sorted: Indicates if the top/bottom K elements are in (stable) sorted order.
        ctx: The device call context.
        k: Per batch element k value.
    """
    comptime assert (
        input.rank == out_vals.rank
    ), "input.rank must match out_vals.rank"
    comptime assert (
        input.rank == out_idxs.rank
    ), "input.rank must match out_idx.rank"

    var input_shape = input.layout.shape_coord()

    def trace_information() {imm} -> String:
        return String(";").join(
            Span(
                [
                    trace_arg("input", input_shape, dtype),
                    String(t"max_k={max_k}"),
                    String(t"axis={axis}"),
                    String(t"largest={largest}"),
                ]
            )
        )

    with Trace[TraceLevel.OP, target=ctx.target.device_kind_label()](
        "top_k",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        var normalized_axis = normalize_neg_index(Int64(axis), input.rank)

        # Clamp max_k
        var bound_max_k = 255 if max_k == -1 else max_k

        comptime if ctx.target.is_cpu():
            comptime assert (
                out_idx_type == .int64
            ), "out_idx_type must be int64 for cpu"

            comptime grain_size = 1000
            _top_k_cpu[largest=largest, KEngine=KEngine](
                input,
                bound_max_k,
                Int(normalized_axis),
                out_vals,
                out_idxs,
                grain_size,
                sorted=sorted,
                ctx=Optional(ctx.assert_cpu_target()),
                k=k,
            )
        else:
            if normalized_axis != Int(input.rank - 1):
                raise Error("axis other than -1 not supported on GPU")
            if not sorted:
                print(
                    "Warning: Unsorted top-k is not supported on GPU. Falling"
                    " back to sorted top-k."
                )
            topk_gpu[sampling=False, largest=largest, KEngine=KEngine](
                ctx,
                bound_max_k,
                input,
                out_vals,
                out_idxs,
                k=k,
            )


def _top_k_cpu[
    dtype: DType,
    out_idx_type: DType,
    largest: Bool,
    KLayoutType: TensorLayout = RowMajorLayout[Int64],
    KEngine: TensorEngine = DefaultEngine[element_width=1],
](
    input: TileTensor[mut=False, dtype, ...],
    max_k: Int,
    axis: Int,
    out_vals: TileTensor[mut=True, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    parallelism_grain_size: Int,  # impl detail, exposed for testing
    sorted: Bool,
    ctx: Optional[DeviceContext.CPU] = None,
    k: Optional[
        TileTensor[.int64, KLayoutType, ImmAnyOrigin, Engine=KEngine]
    ] = None,
):
    comptime assert (
        input.rank == out_vals.rank
    ), "input.rank must match out_vals.rank"
    comptime assert (
        input.rank == out_idxs.rank
    ), "input.rank must match out_idx.rank"
    comptime assert k.T.flat_rank == 1
    var shape = input.layout.shape_coord()
    var axis_dim = Int(input.dim(axis))

    @__allow_legacy_any_origin_fields
    def process_rows(start_row: Int, end_row: Int) {imm}:
        # Allocate the index list without initializing its elements.
        var idxs = List[Int64](unsafe_uninit_length=axis_dim)

        for row_idx in range(start_row, end_row):
            var indices = _get_nd_indices_from_flat_index(row_idx, shape, axis)
            iota(idxs)

            var batch_idx = Int(indices[0]) if axis != 0 else 0
            var k_val = max_k
            if case .some(k) = k:
                var k_raw = Int(k[batch_idx])
                k_val = max_k if k_raw == -1 else k_raw

            # Clamp k to the size of the axis to avoid out-of-bounds access
            if k_val > axis_dim:
                k_val = axis_dim

            comptime if largest:

                @inline(.always)
                def _val_greater_than(
                    lhs: Int64, rhs: Int64
                ) {imm indices, imm input, imm axis} -> Bool:
                    var lhs_val = input[
                        _with_dim_at_axis(indices, axis, Int(lhs))
                    ]
                    var rhs_val = input[
                        _with_dim_at_axis(indices, axis, Int(rhs))
                    ]
                    return lhs_val > rhs_val

                if sorted:
                    sort(idxs, _val_greater_than)
                else:
                    _ = partition(idxs, k_val, _val_greater_than)
            else:

                @inline(.always)
                def _val_less_than(
                    lhs: Int64, rhs: Int64
                ) {imm indices, imm input, imm axis} -> Bool:
                    var lhs_val = input[
                        _with_dim_at_axis(indices, axis, Int(lhs))
                    ]
                    var rhs_val = input[
                        _with_dim_at_axis(indices, axis, Int(rhs))
                    ]
                    return lhs_val < rhs_val

                if sorted:
                    sort(idxs, _val_less_than)
                else:
                    _ = partition(idxs, k_val, _val_less_than)

            if sorted:
                # for duplicate vals, the smaller index needs to appear first
                # _quicksort is not stable, so do another pass to enforce this
                # could use a stable sorting algorithm but the complexity is O(n*log(n)*log(n))
                # this is also what tensorflow and PT do:
                # https://github.com/tensorflow/tensorflow/blob/v2.10.0/tensorflow/core/kernels/topk_op.cc#L171-L172
                var i = 0
                while i < axis_dim - 1:
                    var curr = input[
                        _with_dim_at_axis(indices, axis, Int(idxs[i]))
                    ]
                    var num_equal = 1
                    for j in range(i + 1, axis_dim):
                        var next = input[
                            _with_dim_at_axis(indices, axis, Int(idxs[j]))
                        ]
                        if curr != next:
                            break
                        num_equal += 1
                    if num_equal > 1:
                        var idxs_ptr = idxs.unsafe_ptr()
                        var ptr = idxs_ptr.unsafe_offset(i)
                        sort(Span(unsafe_ptr=ptr, length=num_equal))
                    i += num_equal

            for i in range(k_val):
                var val = input.load[width=1](
                    _with_dim_at_axis(indices, axis, Int(idxs[i]))
                )
                var out_coord = _with_dim_at_axis(indices, axis, i)
                out_vals.store(out_coord, val)
                out_idxs[out_coord] = rebind[Scalar[out_idx_type]](idxs[i])

            # A row asking for fewer than the output width gets the padding
            # the GPU kernels write, not whatever the buffer held.
            var out_k = Int(out_idxs.dim(axis))
            for i in range(k_val, out_k):
                var out_coord = _with_dim_at_axis(indices, axis, i)
                out_vals[out_coord] = _topk_dead_val[dtype, largest]()
                out_idxs[out_coord] = Scalar[out_idx_type](-1)

    parallelize_over_rows(
        process_rows,
        shape,
        axis,
        parallelism_grain_size,
        ctx,
    )


@inline(.always)
def fused_token_sampling_cpu[
    dtype: DType,
    out_idx_type: DType,
    KLayoutType: TensorLayout = RowMajorLayout[Int64],
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    TopPLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    KEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
](
    max_k: Int,
    input: TileTensor[mut=False, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    k: Optional[
        TileTensor[
            .int64,
            KLayoutType,
            ImmAnyOrigin,
            Engine=KEngine,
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
    top_p: Optional[
        TileTensor[
            .float32,
            TopPLayoutType,
            ImmAnyOrigin,
            Engine=TopPEngine,
        ]
    ] = None,
    seed: Optional[
        TileTensor[
            .uint64,
            SeedLayoutType,
            ImmAnyOrigin,
            Engine=SeedEngine,
        ]
    ] = None,
) raises:
    """
    Generalized implementation of the Top K algorithm with sampling.
    Returns the sampled index from the innermost dimension of the input
    tensor for each row/subvolume.

    Parameters:
        dtype: Data type of the input buffer.
        out_idx_type: Data type of the output indices.
        KLayoutType: Layout type of the k buffer.
        TemperatureLayoutType: Layout type of the temperature buffer.
        TopPLayoutType: Layout type of the top_p buffer.
        SeedLayoutType: Layout type of the seed buffer.
        KEngine: Engine policy of the k buffer.
        TemperatureEngine: Engine policy of the temperature buffer.
        TopPEngine: Engine policy of the top_p buffer.
        SeedEngine: Engine policy of the seed buffer.

    Args:
        max_k: Largest `k` across the batch, or -1 if any row has no top-k
            limit. Rows whose `k` is -1 then sample from the top 255
            elements, and explicit rows keep their own `k`.
        input: TileTensor[dtype] (Any shape)- The input tensor.
        out_idxs: TileTensor[out_idx_type] (shape of [input_shape[:-1]] + [1]) - The output indices.
        k: Optional device buffer of top elements to keep for each batch element.
        temperature: The temperature based scaling.
        top_p: Only use the tokens whose cumulative probability exceeds this threshold.
        seed: The seed to use for the random number generator.
    """
    comptime assert (
        input.rank == out_idxs.rank
    ), "input.rank must match out_idx.rank"
    comptime assert out_idx_type == .int64, "out_idx_type must be int64"

    var input_shape = input.layout.shape_coord()

    def trace_information() {imm} -> String:
        return String(";").join(
            Span(
                [
                    trace_arg("input", input_shape, dtype),
                    String(t"max_k={max_k}"),
                ]
            )
        )

    with Trace[TraceLevel.OP, target=StaticString("cpu")](
        "fused_token_sampling",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
    ):
        var bound_max_k = 255 if max_k == -1 else max_k

        # A `max_k` of -1 means some row has no top-k limit, not that all do.
        # `_top_k_sampling` resolves a row's -1 to the output width, which an
        # explicit k above the cap widens, so resolve those rows to the cap.
        var resolved_k = List[Int64]()
        if max_k == -1:
            if case .some(k_in) = k:
                var cap = bound_max_k
                for i in range(k_in.num_elements()):
                    var k_raw = Int(k_in[i])
                    var row_k = cap if k_raw == -1 else k_raw
                    resolved_k.append(Int64(row_k))
                    bound_max_k = max(bound_max_k, row_k)

        # materialize the out_vals which is of shape [input[:-1]] + [k]
        var out_vals_shape = _dynamic_shape_of(
            input, input.rank - 1, bound_max_k
        )
        var out_vals_alloc = alloc(
            AllocLayout[Scalar[dtype]](length=out_vals_shape.product())
        ).into_managed()
        var out_vals_ptr = out_vals_alloc.unsafe_ptr()
        var out_vals = TileTensor(
            out_vals_ptr,
            row_major(out_vals_shape),
        )

        if resolved_k:
            _top_k_sampling(
                bound_max_k,
                input,
                out_vals,
                out_idxs.bitcast[.int64](),
                Optional(
                    TileTensor(resolved_k, row_major(Int64(len(resolved_k))))
                    .as_unsafe_any_origin()
                    .as_imm()
                ),
                temperature,
                top_p,
                seed,
            )
        else:
            _top_k_sampling(
                bound_max_k,
                input,
                out_vals,
                out_idxs.bitcast[.int64](),
                k,
                temperature,
                top_p,
                seed,
            )

        _ = resolved_k^
        dealloc(out_vals_alloc^)


def _top_k_sampling[
    dtype: DType,
    KLayoutType: TensorLayout = RowMajorLayout[Int64],
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    TopPLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    KEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
](
    max_k: Int,
    input: TileTensor[mut=False, dtype, ...],
    out_vals: TileTensor[mut=True, dtype, ...],
    out_idxs: TileTensor[mut=True, .int64, ...],
    k: Optional[
        TileTensor[
            .int64,
            KLayoutType,
            ImmAnyOrigin,
            Engine=KEngine,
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
    top_p: Optional[
        TileTensor[
            .float32,
            TopPLayoutType,
            ImmAnyOrigin,
            Engine=TopPEngine,
        ]
    ] = None,
    seed: Optional[
        TileTensor[
            .uint64,
            SeedLayoutType,
            ImmAnyOrigin,
            Engine=SeedEngine,
        ]
    ] = None,
) raises:
    """
    Generalized implementation of the Top K algorithm with sampling.
    Returns the sampled index from the innermost dimension of the input
    tensor for each row/subvolume.

    Parameters:
        dtype: Data type of the input buffer.
        KLayoutType: Layout type of the k buffer.
        TemperatureLayoutType: Layout type of the temperature buffer.
        TopPLayoutType: Layout type of the top_p buffer.
        SeedLayoutType: Layout type of the seed buffer.
        KEngine: Engine policy of the k buffer.
        TemperatureEngine: Engine policy of the temperature buffer.
        TopPEngine: Engine policy of the top_p buffer.
        SeedEngine: Engine policy of the seed buffer.

    Args:
        max_k: Largest number of top elements.
        input: TileTensor[dtype] (Any shape)- The input tensor.
        out_vals: TileTensor[dtype] (shape of [input[:-1]] + [k]) - The output values.
        out_idxs: TileTensor[.int64] (shape of [input[:-1]] + [1]) - The output indices.
        k: Optional buffer of top elements to keep for each batch element.
        temperature: The temperature based scaling.
        top_p: Only use the tokens whose cumulative probability exceeds this threshold.
        seed: The seed to use for the random number generator.
    """
    comptime assert dtype.is_floating_point(), "dtype must be floating point"
    comptime assert (
        input.rank == out_vals.rank
    ), "input.rank must match out_vals.rank"
    comptime assert (
        input.rank == out_idxs.rank
    ), "input.rank must match out_idx.rank"
    comptime assert temperature.T.flat_rank == 1
    comptime assert k.T.flat_rank == 1
    comptime assert top_p.T.flat_rank == 1
    comptime assert seed.T.flat_rank == 1

    # Now reshape for sampling
    var orig_in_shape = input.layout.shape_coord()
    var last_dim = Int(orig_in_shape[input.rank - 1])

    comptime internal_rank = 2
    var internal_bs: Int
    var internal_in_shape: DynamicCoord[.int, internal_rank]

    comptime if input.rank == 1:
        internal_bs = 1
        internal_in_shape = DynamicCoord[.int, internal_rank](
            1, input.num_elements()
        )
    elif input.rank == internal_rank:
        internal_bs = Int(orig_in_shape[0])
        internal_in_shape = DynamicCoord[.int, internal_rank](
            Int(orig_in_shape[0]), Int(orig_in_shape[1])
        )
    elif input.rank > internal_rank:
        internal_bs = Int(
            Float64(Int(orig_in_shape.product())) / Float64(last_dim)
        )
        internal_in_shape = DynamicCoord[.int, internal_rank](
            internal_bs, last_dim
        )
    else:
        raise Error("Unsupported input rank. Must be >= 1.")

    var internal_out_shape = DynamicCoord[.int, internal_rank](
        internal_bs, max_k
    )
    var internal_out_idxs_shape = DynamicCoord[.int, internal_rank](
        internal_bs, 1
    )

    var reshaped_out_idxs = reshape(out_idxs, internal_out_idxs_shape)
    var reshaped_out_vals = reshape(out_vals, internal_out_shape)

    var out_idxs_tmp_alloc = alloc(
        AllocLayout[Int64](length=out_vals.num_elements())
    )
    var out_idxs_tmp_ptr = out_idxs_tmp_alloc.unsafe_ptr()
    var out_idxs_tmp = TileTensor(
        out_idxs_tmp_ptr,
        row_major(internal_out_shape),  # topk returns K as last dim
    )
    var reshaped_input = reshape(input, internal_in_shape)
    _top_k_cpu[dtype=dtype, largest=True](
        reshaped_input,
        max_k,
        axis=internal_rank - 1,  # Always operate on the last axis
        out_vals=reshaped_out_vals,
        out_idxs=out_idxs_tmp,
        sorted=True,
        parallelism_grain_size=1,
        k=k,
    )

    # Sample from the top K elements
    for batch in range(internal_bs):
        var temperature_val = Float32(1.0)
        if case .some(temperature) = temperature:
            temperature_val = temperature[batch][0]

        var k_val = max_k
        if case .some(k) = k:
            var k_raw = Int(k[batch])
            k_val = max_k if k_raw == -1 else k_raw

        # Clamp k_val to the number of valid top-k entries available in internal_out_vals
        var avail_k = Int(reshaped_out_vals.dim[1]())
        if k_val > avail_k:
            k_val = avail_k

        # Calculate softmax normalization, at float32 or wider so a narrow
        # logit dtype doesn't round the probabilities.
        comptime accum_type = get_accum_type[dtype]()
        comptime assert accum_type.is_floating_point()
        var max_val = reshaped_out_vals[batch, 0][0].cast[accum_type]()
        var sum_exp = Scalar[accum_type](0)
        var exp_vals = alloc(AllocLayout[Scalar[accum_type]](length=k_val))
        var exp_vals_ptr = exp_vals.unsafe_ptr()
        var temp_val = temperature_val.cast[accum_type]()
        for i in range(k_val):
            var val = reshaped_out_vals[batch, i][0].cast[accum_type]()
            var exp_val = exp((val - max_val) / max(temp_val, 1e-6))
            exp_vals_ptr.unsafe_offset(i)[] = exp_val
            sum_exp += exp_val

        # Handle top_p parameter - extract scalar value from buffer
        var top_p_val = Scalar[accum_type](1.0)
        if case .some(top_p) = top_p:
            top_p_val = top_p[batch][0].cast[accum_type]()
        var _top_p = _adjust_top_p[accum_type](
            top_p_val, exp_vals_ptr, k_val, sum_exp
        )

        # Handle seed parameter - extract scalar value from buffer
        var seed_val = UInt64(0)
        if case .some(seed) = seed:
            seed_val = seed[batch][0]

        # Use the same RNG as the GPU sampling implementation
        var rng_state = Random(seed=seed_val)
        var rng = rng_state.step_uniform()

        # Sample using the normalized probabilities
        var r = sum_exp * _top_p * rng[0].cast[accum_type]()
        for i in range(k_val):
            r -= exp_vals_ptr.unsafe_offset(i)[]
            if r <= 0 or i == k_val - 1:
                # Store the sampled index and value
                reshaped_out_idxs[batch, 0] = out_idxs_tmp[batch, i]
                break
        dealloc(exp_vals^)

        # Fill remaining positions with sentinel values for unused elements
        for remaining_k in range(k_val, max_k):
            if remaining_k < Int(reshaped_out_vals.dim[1]()):
                reshaped_out_vals[batch, remaining_k] = _topk_dead_val[
                    dtype, True
                ]()
            # Note: out_idxs for sampling only has 1 element in last dim, so no need to fill indices
    dealloc(out_idxs_tmp_alloc^)


@inline(.nodebug)
def _topk_dead_val[T: DType, largest: Bool = True]() -> Scalar[T]:
    comptime if largest:
        return min_or_neg_inf[T]()
    else:
        return max_or_inf[T]()


# Define the TopK_2 structure to keep track of the top element per thread
@fieldwise_init
struct TopK_2[T: DType, largest: Bool = True](
    Defaultable, TrivialRegisterPassable
):
    """Tracks the single best (value, index) pair per thread during top-K reductions.

    Parameters:
        T: Data type of the tracked values.
        largest: Whether the best value is the maximum (top k) or minimum (bottom k).

    Fields:
        p: Flattened index of the tracked element.
        u: Value of the tracked element.
    """

    var p: Int  # flattened index of the element
    var u: Scalar[Self.T]  # value of the element

    def __init__(out self):
        """Initializes the tracker with a dead value and a zero index."""
        self.p = 0  # 0 to solve OOB
        self.u = _topk_dead_val[Self.T, Self.largest]()

    def insert(mut self, elem: Scalar[Self.T], elem_id: Int):
        """Replaces the tracked element when the candidate beats the current best.
        """
        comptime if Self.largest:
            if elem > self.u:
                self.u = elem
                self.p = elem_id
        else:
            if elem < self.u:
                self.u = elem
                self.p = elem_id


struct TopKHeap[T: DType, largest: Bool, M: Int]:
    """Fixed-capacity register heap for per-thread top-M tracking.

    Stores up to M (value, index) pairs in registers. During the scan
    phase, a cached threshold provides O(1) rejection of non-competitive
    elements. All internal loops are compile-time unrolled to keep data
    in registers on GPU. Indices are stored as Int32 to reduce register
    pressure for large block sizes.
    """

    var vals: Array[Scalar[Self.T], Self.M]
    var idxs: Array[Int32, Self.M]
    var threshold: Scalar[Self.T]

    @inline(.always)
    def __init__(out self):
        self.vals = Array[Scalar[Self.T], Self.M](
            fill=_topk_dead_val[Self.T, Self.largest]()
        )
        self.idxs = Array[Int32, Self.M](fill=Int32(-1))
        self.threshold = _topk_dead_val[Self.T, Self.largest]()

    @inline(.always)
    def insert(mut self, val: Scalar[Self.T], idx: Int):
        """Insert an element, evicting the worst if full."""
        # Fast reject against threshold. When the heap has empty slots
        # the threshold equals dead_val, so the check naturally fails
        # for all real values and we fall through to the empty-slot path.
        # Phrased as the negation of a strict compare so a NaN candidate is
        # rejected here too, matching `TopK_2.insert`. Accepting one makes it
        # the threshold, and `vals[i] == threshold` is false for NaN, so every
        # later candidate finds no slot to evict and is dropped.
        comptime if Self.largest:
            if not (val > self.threshold):
                return
        else:
            if not (val < self.threshold):
                return

        var idx32 = Int32(idx)

        # Try to place in an empty slot.
        var inserted = False
        comptime for i in range(Self.M):
            if not inserted and self.idxs[i] == -1:
                self.vals[i] = val
                self.idxs[i] = idx32
                inserted = True

        if not inserted:
            # All slots full — replace the first element at threshold.
            comptime for i in range(Self.M):
                if not inserted and self.vals[i] == self.threshold:
                    self.vals[i] = val
                    self.idxs[i] = idx32
                    inserted = True
        self._update_threshold()

    @inline(.always)
    def _update_threshold(mut self):
        """Recompute eviction threshold (worst value in the heap)."""
        self.threshold = self.vals[0]
        comptime for i in range(1, Self.M):
            comptime if Self.largest:
                if self.vals[i] < self.threshold:
                    self.threshold = self.vals[i]
            else:
                if self.vals[i] > self.threshold:
                    self.threshold = self.vals[i]

    @inline(.always)
    def best(self) -> TopK_2[Self.T, Self.largest]:
        """Return the best element, ties broken by smallest index.

        Returns a dead TopK_2 (p=-1) when every slot has been retired.
        """
        var best_u = self.vals[0]
        var best_p = self.idxs[0]
        comptime for i in range(1, Self.M):
            comptime if Self.largest:
                if self.vals[i] > best_u or (
                    self.vals[i] == best_u and self.idxs[i] < best_p
                ):
                    best_u = self.vals[i]
                    best_p = self.idxs[i]
            else:
                if self.vals[i] < best_u or (
                    self.vals[i] == best_u and self.idxs[i] < best_p
                ):
                    best_u = self.vals[i]
                    best_p = self.idxs[i]
        # A retired slot keeps its index, so `best_p` alone no longer says
        # whether anything is left: the value does.
        if best_u == _topk_dead_val[Self.T, Self.largest]():
            return TopK_2[Self.T, Self.largest](
                p=-1, u=_topk_dead_val[Self.T, Self.largest]()
            )
        return TopK_2[Self.T, Self.largest](p=Int(best_p), u=best_u)

    @inline(.always)
    def remove(mut self, idx: Int):
        """Retires element `idx`, keeping the index behind as a record.

        The slot's index is left in place so that `retired` can still name the
        elements this thread has already emitted -- the replacement for writing
        the dead value over them in the row.
        """
        var idx32 = Int32(idx)
        comptime for i in range(Self.M):
            if self.idxs[i] == idx32:
                self.vals[i] = _topk_dead_val[Self.T, Self.largest]()

    @inline(.always)
    def retired(self, idx: Int) -> Bool:
        """Whether this thread has already emitted element `idx` from the heap.

        A slot that was never filled holds index -1 and one that still holds a
        live element is not retired, so a retired slot is exactly one that has
        this index and the dead value.
        """
        var idx32 = Int32(idx)
        var dead = _topk_dead_val[Self.T, Self.largest]()
        comptime for i in range(Self.M):
            if self.idxs[i] == idx32 and self.vals[i] == dead:
                return True
        return False


# Function to perform warp-level reduction to find the maximum TopK_2
@inline(.always)
def _warp_reduce_topk[
    T: DType,
    largest: Bool,
    num_lanes: Int = WARP_SIZE,
    broadcast: Bool = False,
](val: TopK_2[T, largest]) -> TopK_2[T, largest]:
    """
    Performs warp-level reduction to find the maximum TopK_2 element.
    Uses shuffle down operations to efficiently compute the warp-wide
    maximum of TopK_2 values across all threads in a warp.

    Parameters:
        T: DType - Data type of the values being compared.
        largest: Bool - Whether to find the maximum or minimum value.
        num_lanes: Int - Number of lanes that participate in the reduction.
        broadcast: Bool - Whether to broadcast the result to all lanes.

    Arguments:
        val: TopK_2[T, largest] - TopK_2 value from each thread to be reduced.

    Returns:
        TopK_2[T, largest] - Maximum TopK_2 value across the warp.
    """
    comptime assert (
        num_lanes.is_power_of_two()
    ), "num_lanes must be a power of two"

    var res = val

    # Shuffle function for TopK_2 structure
    def shuffle_topk2(v: TopK_2[T, largest], offset: Int) -> TopK_2[T, largest]:
        comptime fn_type = def[dtype: DType, simd_width: SIMDLength](
            val: SIMD[dtype, simd_width], offset: UInt32
        ) thin -> SIMD[dtype, simd_width]
        comptime xor_fn: fn_type = warp.shuffle_xor
        comptime down_fn: fn_type = warp.shuffle_down

        comptime shuffle_fn = xor_fn if broadcast else down_fn

        return TopK_2[T, largest](
            u=shuffle_fn(v.u, UInt32(offset)),  # u is the value
            p=Int(shuffle_fn(Int32(v.p), UInt32(offset))),  # p is the index
        )

    def reduce_fn(
        a: TopK_2[T, largest], b: TopK_2[T, largest]
    ) -> TopK_2[T, largest]:
        comptime if largest:
            if a.u > b.u:
                return a
            elif a.u < b.u:
                return b
            return a if a.p < b.p else b
        else:
            if a.u < b.u:
                return a
            elif a.u > b.u:
                return b
            return a if a.p < b.p else b

    # Reimplement `warp_reduce` for TopK_2 reduce and shuffle function
    comptime limit = log2_floor(num_lanes)

    comptime for i in reversed(range(limit)):
        comptime mask = 1 << i
        res = reduce_fn(res, shuffle_topk2(res, mask))

    return res


# Function to perform block-level reduction to find the maximum TopK_2
@inline(.always)
def _block_reduce_topk[
    T: DType,
    //,
    ascending: Bool,
    MAX_BLOCK_SIZE: Int = WARP_SIZE if is_apple_gpu() else 1024,
](val: TopK_2[T, ascending]) -> TopK_2[T, ascending]:
    """
    Performs a block-level reduction to find the maximum TopK_2 element.

    This function takes a TopK_2 value from each thread in a block and performs
    a reduction to find the maximum across all threads. It uses shared memory
    and warp-level reductions to efficiently compute the block-wide maximum.

    Parameters:
        T: DType - The data dtype of the values being compared.
        ascending: Bool - Whether to find the maximum or minimum value.
        MAX_BLOCK_SIZE: Int - The maximum number of threads in a block.

    Arguments:
        val: TopK_2[T, ascending] - The TopK_2 value from each thread to be reduced.

    Returns:
        TopK_2[T, ascending] - The maximum TopK_2 value across all threads in the block.

    Note:
    This function assumes that BLOCK_SIZE is a multiple of WARP_SIZE.
    It uses shared memory to store intermediate results and performs
    a final warp-level reduction to compute the block-wide maximum.
    """
    comptime assert (
        MAX_BLOCK_SIZE % WARP_SIZE == 0
    ), "block size must be a multiple of the warp size"

    # Calculate sizes for shared memory allocation
    comptime p_width = simd_width_of[DType.int]()
    comptime u_width = simd_width_of[Scalar[T]]()

    # Allocate shared memory for indices and values
    @__address_space(.shared)
    var p_sram_storage = Array[Int, (MAX_BLOCK_SIZE // WARP_SIZE) * p_width](
        uninitialized=True
    )
    var p_sram = p_sram_storage.unsafe_ptr()
    @__address_space(.shared)
    var u_sram_storage = Array[
        Scalar[T], (MAX_BLOCK_SIZE // WARP_SIZE) * u_width
    ](uninitialized=True)
    var u_sram = u_sram_storage.unsafe_ptr()

    # Calculate warp id and thread information
    var warp = warp_id()
    comptime num_warps_needed = MAX_BLOCK_SIZE // WARP_SIZE

    # Each warp reduces its own TopK_2 value
    var warp_accum: TopK_2[T, ascending] = _warp_reduce_topk[T, ascending](val)

    # Store warp-level results in shared memory
    if lane_id() == 0 and warp < num_warps_needed:
        # Note: Potential bank conflict for sub 4 byte data elements
        p_sram.unsafe_offset(warp * p_width)[] = Int(warp_accum.p)
        u_sram.unsafe_offset(warp * u_width)[] = warp_accum.u
    barrier()

    # Load warp results into final warp for block-level reduction
    var block_accum = TopK_2[T, ascending]()
    var thread_in_final_warp = thread_idx.x < ufloordiv(block_dim.x, WARP_SIZE)
    if thread_in_final_warp:
        var p_idx = p_sram.unsafe_offset(
            lane_id() * p_width
        )[]  # loaded value is a scalar
        block_accum = TopK_2[T, ascending](
            p=Int(p_idx),  # Convert back to int
            u=u_sram.unsafe_offset(lane_id() * u_width)[],
        )
    else:
        # Initialize unused threads with dummy values
        block_accum.p = 0
        block_accum.u = _topk_dead_val[T, ascending]()

    # Perform final warp-level reduction for block result
    return _warp_reduce_topk[T, ascending](block_accum)


# Elements a stage-1 thread keeps in its register heap. Past this the block
# extracts its remaining candidates by re-scanning the row per element, and
# `_topk_gpu` gives the private copy of the row to that path.
comptime _TOPK_HEAP_SIZE = 8


@inline(.always)
def _topk_scan_start[T: DType, largest: Bool = True]() -> Scalar[T]:
    """The value no element in a row can beat, so nothing is retired yet."""
    comptime if largest:
        return max_or_inf[T]()
    else:
        return min_or_neg_inf[T]()


@inline(.always)
def _topk_scan_heap[
    T: DType,
    largest: Bool,
    M: Int,
](
    row: ImmPointer[Scalar[T], ImmAnyOrigin],
    start: Int,
    stop: Int,
    step: Int,
    mut heap: TopKHeap[T, largest, M],
):
    """Fills `heap` with the thread's slice of `row`, in index order.

    The thread's slice is `start, start + step, ...`; `stop` is the first index
    past the block's part of the row.
    """
    for i in range(start, stop, step):
        heap.insert(row.unsafe_offset(i)[], i)


@inline(.always)
def _topk_scan_take[
    T: DType,
    largest: Bool,
    M: Int,
](
    mut best: TopK_2[T, largest],
    mut eq_seen: Int,
    val: Scalar[T],
    idx: Int,
    thr: Scalar[T],
    eq_done: Int,
    mut heap: TopKHeap[T, largest, M],
):
    """Offers one element to a scan for the thread's best unselected element.

    `thr` is the value this thread emitted last and `eq_done` how many of its
    elements at that value it has emitted since. Emissions never improve on
    `thr`, so every element better than it is gone. An element equal to `thr`
    may have gone already: from the heap, in which case `heap` still names it,
    or from an earlier scan, and scans emit the lowest unclaimed indices first,
    so the first `eq_done` elements equal to `thr` that the heap does not name,
    in index order, are the ones emitted.
    """
    comptime if largest:
        if val > thr:
            return
    else:
        if val < thr:
            return
    if val == thr:
        if heap.retired(idx):
            return
        eq_seen += 1
        if eq_seen <= eq_done:
            return
    best.insert(val, idx)


@inline(.always)
def _topk_scan_best[
    T: DType,
    largest: Bool,
    M: Int,
](
    row: ImmPointer[Scalar[T], ImmAnyOrigin],
    start: Int,
    stop: Int,
    step: Int,
    thr: Scalar[T],
    eq_done: Int,
    mut heap: TopKHeap[T, largest, M],
) -> TopK_2[T, largest]:
    """The thread's best element it has not emitted yet, ties to lowest index.
    """
    var best = TopK_2[T, largest]()
    var eq_seen = 0
    for i in range(start, stop, step):
        _topk_scan_take[T, largest, M](
            best, eq_seen, row.unsafe_offset(i)[], i, thr, eq_done, heap
        )
    return best


@__name(t"topk_stage1_inplace_{T}_{out_idx_type}_{largest}")
def _topk_stage1_inplace[
    T: DType,
    out_idx_type: DType,
    largest: Bool = True,
](
    K: Optional[ImmPointer[Int64, ImmAnyOrigin]],
    max_k: Int32,
    num_elements: Int32,
    num_blocks_per_input: Int32,
    in_buffer: ImmPointer[Scalar[T], ImmAnyOrigin],
    local_topk_vals: MutPointer[
        Scalar[T], MutAnyOrigin
    ],  # Output buffer of size num_blocks_per_input * max_k
    local_topk_idxs: MutPointer[
        Scalar[out_idx_type], MutAnyOrigin
    ],  # Output buffer of size num_blocks_per_input * max_k
):
    """
    Computes the Top-K elements within each block.

    This kernel function is the first stage of a two-stage Top-K algorithm.
    Each thread block processes a portion of the input data and finds its local top-K elements.
    The local top-K results are stored in global memory for further processing in stage 2.

    The row is only read. Retiring a selected element is a per-thread value
    threshold plus a count of how many elements at that value the thread has
    already emitted, rather than the dead-value write to a private copy of the
    row the two-stage path used to allocate and copy, which cost
    `2 * batch * num_elements` bytes of traffic per call.

    Parameters:
        T: Data type of the elements.
        out_idx_type: DType - The data dtype of the output indices.
        largest: Bool - Whether to find the maximum or minimum value.

    Args:
        K: Number of top elements to select per block. Varies for each batch element.
        max_k: Largest number of top elements to keep for each batch element.
        num_elements: Size of last dimension of input buffer (vocab size).
        num_blocks_per_input: Number of blocks used to process the input data.
        in_buffer: Input buffer of `num_elements` per batch element. Read only.
        local_topk_vals: Output buffer to store the local top-K values.
        local_topk_idxs: Output buffer to store the indices of local top-K elements.

    Note:
        The output buffers (local_topk_vals and local_topk_idxs) should be of size num_blocks_per_input * max_k.
    """
    var _max_k = Int(max_k)
    var _num_elements = Int(num_elements)
    var _num_blocks_per_input = Int(num_blocks_per_input)

    var tid = thread_idx.x
    var bid = block_idx.x
    var block_size = block_dim.x

    var batch_id, block_lane = udivmod(bid, _num_blocks_per_input)

    var block_offset = block_lane * block_size
    var block_end = _num_elements
    var stride = block_size * _num_blocks_per_input
    comptime if is_apple_gpu():
        # Stage 2 breaks ties between equal values by candidate slot, which is
        # block-major, so ties come out smallest index first only when each
        # block owns one ascending range of the row. The strided partition
        # holds that up to `block_size * num_blocks_per_input` elements, and
        # Apple's one-simdgroup blocks (see `topk_gpu`) pass that bound at row
        # lengths `_topk_warp` also serves, so give each block a contiguous
        # range there.
        var block_len = align_up(
            ceildiv(_num_elements, _num_blocks_per_input), block_size
        )
        block_offset = block_lane * block_len
        block_end = min(block_offset + block_len, _num_elements)
        stride = block_size

    var row = in_buffer.unsafe_offset(batch_id * _num_elements)

    # Hoist per-block output base pointers out of the k loop.
    var out_vals = local_topk_vals.unsafe_offset(bid * _max_k)
    var out_idxs = local_topk_idxs.unsafe_offset(bid * _max_k)

    # Shared memory to broadcast the winner index so the owning thread can
    # retire it (better L1 locality than thread 0).
    @__address_space(.shared)
    var winner_sram_storage = Array[Int, 1](uninitialized=True)
    var winner_sram = winner_sram_storage.unsafe_ptr()

    comptime HEAP_SIZE = _TOPK_HEAP_SIZE

    # Thread `t` owns the row indices `block_offset + t, + stride, ...`. That
    # mapping is not a free parameter: it decides which thread holds which tied
    # index, and a heap that has filled every slot evicts its *first* slot at
    # the threshold, so a thread holding both a tied value and a better one can
    # lose its lowest tied index before the block emits it. Widening a thread's
    # slice to a vector regroups exactly that and reorders tied output -- see
    # `check_tie_after_eviction` in `test_topk_stage1_selection.mojo`.
    var scan_start = tid + block_offset
    var scan_step = stride

    var dead_val = _topk_dead_val[T, largest]()

    # What this thread has already emitted: the value of its last emission, and
    # how many of its elements at that value it has emitted since it started
    # re-scanning. Elements it emitted from the heap before that are named by
    # the heap itself (see `TopKHeap.retired`). Until it emits, the threshold
    # is the best value a row can hold, so nothing is retired.
    var thr = _topk_scan_start[T, largest]()
    var eq_done = 0

    var heap = TopKHeap[T, largest, HEAP_SIZE]()

    with PDL():
        # `K` is a per-row tensor an earlier kernel may write, so it is read
        # past the PDL wait.
        var k_batch = _max_k
        if case .some(K) = K:
            var k_raw = Int(K.unsafe_offset(batch_id)[])
            k_batch = _max_k if k_raw == -1 else k_raw
        k_batch = min(k_batch, _num_elements)
        # Phase 1: single scan to build the per-thread register heap.
        _topk_scan_heap[T, largest, HEAP_SIZE](
            row, scan_start, block_end, scan_step, heap
        )

        # Phase 2: Extract winners from heaps without re-scanning.
        # Threads whose heap is exhausted fall back to re-scanning the row so
        # that non-top-M elements are still discoverable.
        var heap_iters = min(k_batch, HEAP_SIZE)
        for k in range(heap_iters):
            # Use heap if it has valid entries, else fall back to re-scan.
            var partial = heap.best()
            var from_heap = partial.p >= 0
            if not from_heap:
                partial = _topk_scan_best[T, largest, HEAP_SIZE](
                    row, scan_start, block_end, scan_step, thr, eq_done, heap
                )

            var total = _block_reduce_topk[ascending=largest](partial)

            if tid == 0:
                out_vals.unsafe_offset(k)[] = total.u
                out_idxs.unsafe_offset(k)[] = Int(total.p).cast[out_idx_type]()
                winner_sram[] = total.p
            barrier()

            var winner_p = winner_sram[]
            if partial.p == winner_p and partial.u != dead_val:
                if from_heap:
                    # The heap keeps the index, so a re-scan can tell this
                    # element apart from one it has yet to find.
                    heap.remove(winner_p)
                    if partial.u != thr:
                        thr = partial.u
                        eq_done = 0
                else:
                    if partial.u == thr:
                        eq_done += 1
                    else:
                        thr = partial.u
                        eq_done = 1

        # Phase 3: Fallback to re-scanning the row for the remaining k.
        for k in range(heap_iters, k_batch):
            var partial = _topk_scan_best[T, largest, HEAP_SIZE](
                row, scan_start, block_end, scan_step, thr, eq_done, heap
            )

            var total = _block_reduce_topk[ascending=largest](partial)

            if tid == 0:
                out_vals.unsafe_offset(k)[] = total.u
                out_idxs.unsafe_offset(k)[] = Int(total.p).cast[out_idx_type]()
                winner_sram[] = total.p
            barrier()

            var winner_p = winner_sram[]
            if partial.p == winner_p and partial.u != dead_val:
                if partial.u == thr:
                    eq_done += 1
                else:
                    thr = partial.u
                    eq_done = 1

        # Parallel sentinel fill using all threads.
        for remaining_k in range(k_batch + tid, _max_k, block_size):
            out_vals.unsafe_offset(remaining_k)[] = dead_val
            out_idxs.unsafe_offset(remaining_k)[] = Scalar[out_idx_type](-1)


@__name(t"topk_stage1_{T}_{out_idx_type}_{largest}")
def _topk_stage1[
    T: DType,
    out_idx_type: DType,
    largest: Bool = True,
](
    K: Optional[ImmPointer[Int64, ImmAnyOrigin]],
    max_k: Int32,
    num_elements: Int32,
    num_blocks_per_input: Int32,
    in_buffer_tmp: MutPointer[Scalar[T], MutAnyOrigin],
    local_topk_vals: MutPointer[
        Scalar[T], MutAnyOrigin
    ],  # Output buffer of size num_blocks_per_input * max_k
    local_topk_idxs: MutPointer[
        Scalar[out_idx_type], MutAnyOrigin
    ],  # Output buffer of size num_blocks_per_input * max_k
):
    """
    Computes the Top-K elements within each block.

    This kernel function is the first stage of a two-stage Top-K algorithm.
    Each thread block processes a portion of the input data and finds its local top-K elements.
    The local top-K results are stored in global memory for further processing in stage 2.

    The input data must be pre-copied into in_buffer_tmp before launching this kernel
    (via device-to-device DMA copy), allowing the copy engine to operate in parallel.

    Parameters:
        T: Data type of the elements.
        out_idx_type: DType - The data dtype of the output indices.
        largest: Bool - Whether to find the maximum or minimum value.

    Args:
        K: Number of top elements to select per block. Varies for each batch element.
        max_k: Largest number of top elements to keep for each batch element.
        num_elements: Size of last dimension of input buffer (vocab size).
        num_blocks_per_input: Number of blocks used to process the input data.
        in_buffer_tmp: Pre-copied input buffer to read and modify during top-K.
        local_topk_vals: Output buffer to store the local top-K values.
        local_topk_idxs: Output buffer to store the indices of local top-K elements.

    Note:
        The output buffers (local_topk_vals and local_topk_idxs) should be of size num_blocks_per_input * max_k.
    """
    var _max_k = Int(max_k)
    var _num_elements = Int(num_elements)
    var _num_blocks_per_input = Int(num_blocks_per_input)

    var tid = thread_idx.x
    var bid = block_idx.x
    var block_size = block_dim.x

    var batch_id, block_lane = udivmod(bid, _num_blocks_per_input)

    var block_offset = block_lane * block_size
    var block_end = _num_elements
    var stride = block_size * _num_blocks_per_input
    comptime if is_apple_gpu():
        # Stage 2 breaks ties between equal values by candidate slot, which is
        # block-major, so ties come out smallest index first only when each
        # block owns one ascending range of the row. The strided partition
        # holds that up to `block_size * num_blocks_per_input` elements, and
        # Apple's one-simdgroup blocks (see `topk_gpu`) pass that bound at row
        # lengths `_topk_warp` also serves, so give each block a contiguous
        # range there.
        var block_len = align_up(
            ceildiv(_num_elements, _num_blocks_per_input), block_size
        )
        block_offset = block_lane * block_len
        block_end = min(block_offset + block_len, _num_elements)
        stride = block_size

    var _in_buffer_tmp = in_buffer_tmp.unsafe_offset(batch_id * _num_elements)

    # Hoist per-block output base pointers out of the k loop.
    var out_vals = local_topk_vals.unsafe_offset(bid * _max_k)
    var out_idxs = local_topk_idxs.unsafe_offset(bid * _max_k)

    # Shared memory to broadcast the winner index so the owning thread
    # can write the dead value (better L1 locality than thread 0).
    @__address_space(.shared)
    var winner_sram_storage = Array[Int, 1](uninitialized=True)
    var winner_sram = winner_sram_storage.unsafe_ptr()

    comptime HEAP_SIZE = _TOPK_HEAP_SIZE

    var heap = TopKHeap[T, largest, HEAP_SIZE]()

    with PDL():
        # `K` is a per-row tensor an earlier kernel may write, so it is read
        # past the PDL wait.
        var k_batch = _max_k
        if case .some(K) = K:
            var k_raw = Int(K.unsafe_offset(batch_id)[])
            k_batch = _max_k if k_raw == -1 else k_raw
        k_batch = min(k_batch, _num_elements)
        # Phase 1: Single scan to build per-thread register heap.
        for i in range(tid + block_offset, block_end, stride):
            heap.insert(_in_buffer_tmp.unsafe_offset(i)[], i)

        # Phase 2: Extract winners from heaps without re-scanning.
        # Threads whose heap is exhausted fall back to a global-memory
        # re-scan so that non-top-M elements are still discoverable.
        var heap_iters = min(k_batch, HEAP_SIZE)
        for k in range(heap_iters):
            # Use heap if it has valid entries, else fall back to re-scan.
            var partial = heap.best()
            if partial.p < 0:
                partial = TopK_2[T, largest]()
                for i in range(tid + block_offset, block_end, stride):
                    partial.insert(_in_buffer_tmp.unsafe_offset(i)[], i)

            var total = _block_reduce_topk[ascending=largest](partial)

            if tid == 0:
                out_vals.unsafe_offset(k)[] = total.u
                out_idxs.unsafe_offset(k)[] = Int(total.p).cast[out_idx_type]()
                winner_sram[] = total.p
            barrier()

            var winner_p = winner_sram[]
            if (
                partial.p == winner_p
                and partial.u != _topk_dead_val[T, largest]()
            ):
                heap.remove(winner_p)
                _in_buffer_tmp.unsafe_offset(winner_p)[] = _topk_dead_val[
                    T, largest
                ]()

        # Phase 3: Fallback to global-memory re-scan for remaining k.
        for k in range(heap_iters, k_batch):
            var partial = TopK_2[T, largest]()

            for i in range(tid + block_offset, block_end, stride):
                var val = _in_buffer_tmp.unsafe_offset(i)[]
                partial.insert(val, i)

            var total = _block_reduce_topk[ascending=largest](partial)

            if tid == 0:
                out_vals.unsafe_offset(k)[] = total.u
                out_idxs.unsafe_offset(k)[] = Int(total.p).cast[out_idx_type]()
                winner_sram[] = total.p
            barrier()

            var winner_p = winner_sram[]
            if (
                partial.p == winner_p
                and partial.u != _topk_dead_val[T, largest]()
            ):
                _in_buffer_tmp.unsafe_offset(winner_p)[] = _topk_dead_val[
                    T, largest
                ]()

        # Parallel sentinel fill using all threads.
        for remaining_k in range(k_batch + tid, _max_k, block_size):
            out_vals.unsafe_offset(remaining_k)[] = _topk_dead_val[T, largest]()
            out_idxs.unsafe_offset(remaining_k)[] = Scalar[out_idx_type](-1)


@inline(.always)
def _topk_stage2_before[
    T: DType, largest: Bool
](val_a: Scalar[T], slot_a: Int, val_b: Scalar[T], slot_b: Int) -> Bool:
    """Whether candidate `(val_a, slot_a)` is emitted before `(val_b, slot_b)`.

    Descending by value, and ascending by slot among equal values, which is the
    order stage 2 produced when it selected its picks one at a time: each pick
    was the block-wide maximum under `_warp_reduce_topk`'s `reduce_fn`, whose
    tie rule is the smaller index, and the selected slot was then overwritten
    with the dead sentinel. `largest=False` flips the value comparison, as the
    minimum is then the better candidate.

    Slots are distinct, so this is a total order whenever the values compare,
    which the caller guarantees by replacing NaN with the dead sentinel before
    sorting.
    """
    comptime if largest:
        if val_a > val_b:
            return True
        if val_b > val_a:
            return False
    else:
        if val_a < val_b:
            return True
        if val_b < val_a:
            return False
    return slot_a < slot_b


@inline(.always)
def _topk_stage2_sort_candidates[
    T: DType,
    largest: Bool,
    v_origin: MutOrigin,
    s_origin: MutOrigin,
](
    vals: MutPointer[Scalar[T], v_origin, address_space=.shared],
    slots: MutPointer[Int, s_origin, address_space=.shared],
    n: Int,
    tid: Int,
    num_threads: Int,
):
    """Sorts the candidates of one row into emission order, in shared memory.

    `vals[0:n]` holds a candidate value per slot and stays put; `slots[0:n]`
    starts as `0..n` and comes back holding those slots in
    `_topk_stage2_before` order, so `slots[0]` is the first pick. `n` must be a
    power of two.

    Batcher's bitonic network: `log2(n)` merge passes, `log2(n) + 1` substages
    each on average, one barrier per substage and one compare-exchange per
    element pair. Sorting all candidates once replaces the `max_k` block-wide
    reductions stage 2 used to run, one per pick, which for `max_k` candidates
    per stage-1 block is `max_k * num_blocks_per_input` elements rescanned
    `max_k` times.
    """
    # `merge` is the length of the bitonic sequences the current pass merges and
    # `stride` the element distance of the current substage.
    var merge = 2
    var merge_log2 = 1
    while merge <= n:
        var stride = merge >> 1
        var stride_log2 = merge_log2 - 1
        while stride > 0:
            for pair in range(tid, n >> 1, num_threads):
                # Enumerate the pairs of this substage: the element `i` with
                # `i & stride == 0` that `pair` names, and its partner
                # `i | stride`.
                var i = ((pair >> stride_log2) << (stride_log2 + 1)) | (
                    pair & (stride - 1)
                )
                var j = i | stride
                var slot_i = slots.unsafe_offset(i)[]
                var slot_j = slots.unsafe_offset(j)[]
                # The first half of each `merge`-sized sequence sorts one way
                # and the second half the other, so that the sequence is
                # bitonic going into the next pass.
                var swap: Bool
                if (i & merge) == 0:
                    swap = _topk_stage2_before[T, largest](
                        vals.unsafe_offset(slot_j)[],
                        slot_j,
                        vals.unsafe_offset(slot_i)[],
                        slot_i,
                    )
                else:
                    swap = _topk_stage2_before[T, largest](
                        vals.unsafe_offset(slot_i)[],
                        slot_i,
                        vals.unsafe_offset(slot_j)[],
                        slot_j,
                    )
                if swap:
                    slots.unsafe_offset(i)[] = slot_j
                    slots.unsafe_offset(j)[] = slot_i
            barrier()
            stride >>= 1
            stride_log2 -= 1
        merge <<= 1
        merge_log2 += 1


@__name(t"topk_stage2_{T}_{out_idx_type}_{sampling}_{largest}")
def _topk_stage2[
    T: DType,
    out_idx_type: DType,
    sampling: Bool = True,
    largest: Bool = True,
](
    K: Optional[ImmPointer[Int64, ImmAnyOrigin]],
    max_k: Int32,
    num_blocks_per_input: Int32,
    local_topk_vals: ImmPointer[
        Scalar[T], ImmAnyOrigin
    ],  # Input array of size n_batch * num_blocks_per_input * K
    local_topk_idxs: ImmPointer[
        Scalar[out_idx_type], ImmAnyOrigin
    ],  # Input array of size n_batch * num_blocks_per_input * K
    global_topk_vals: MutPointer[
        Scalar[T], MutAnyOrigin
    ],  # sampling ? undefined : output array of size K
    global_topk_idxs: MutPointer[
        Scalar[out_idx_type], MutAnyOrigin
    ],  # sampling ? sampled token : Output array of size K
    temperature: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    top_p: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    min_p: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    seed: Optional[ImmPointer[UInt64, ImmAnyOrigin]],
    valid: Optional[MutPointer[Int8, MutAnyOrigin]] = None,
):
    """
    Computes the global Top-K elements from the local Top-K results produced by stage 1.

    This kernel is designed to be executed with a single block, performing the final
    reduction step to obtain the global Top-K elements.

    Parameters:
        T: Data type of the elements.
        out_idx_type: DType - The data dtype of the output indices.
        sampling: Bool - Whether to sample a token from the top-K distribution.
        largest: Bool - Whether to find the maximum or minimum value.

    Args:
        K: Number of top elements to select per batch element.
        max_k: Largest number of top elements to keep for each batch element.
        num_blocks_per_input: Number of blocks used in stage 1.
        local_topk_vals: Pointer to local Top-K values from stage 1 (size: batch_size * num_blocks_per_input * K).
        local_topk_idxs: Pointer to local Top-K indices from stage 1 (size: batch_size * num_blocks_per_input * K).
        global_topk_vals: Pointer to store the final global Top-K values (size: batch_size * K).
        global_topk_idxs: Pointer to store the final global Top-K indices (size: batch_size * (1 if sampling else K)).
        temperature: The temperature based scaling.
        top_p: Only use the tokens whose cumulative probability exceeds this threshold.
        min_p: Per-row min-p threshold. Tokens with probability below
            ``min_p * max_prob`` are excluded from sampling.
        seed: The seed to use for the random number generator.
        valid: Optional per-row validity flags (1 = valid, 0 = invalid).
            The sampling kernel writes 0 for rows where no finite logit
            was found (e.g. all-NaN rows); rows default to 1 via memset.

    The function orders the candidates stage 1 produced in shared memory with a
    bitonic sort, then emits the first `k` of them.
    """
    var _max_k = Int(max_k)
    var _num_blocks_per_input = Int(num_blocks_per_input)
    # compute the total number of elements reduced from stage 1
    var num_elem_reduced = _num_blocks_per_input * _max_k

    var tid = thread_idx.x
    var batch_id = block_idx.x
    # assert (block_idx.x == 0)
    # assert (grid_dim.x == 1)
    var batch_i_topk_vals = global_topk_vals.unsafe_offset(batch_id * _max_k)
    var batch_i_topk_idxs = global_topk_idxs.unsafe_offset(
        batch_id * (1 if sampling else _max_k)
    )
    var _local_topk_vals = local_topk_vals.unsafe_offset(
        batch_id * num_elem_reduced
    )
    var _local_topk_idxs = local_topk_idxs.unsafe_offset(
        batch_id * num_elem_reduced
    )

    # Allocate shared memory for values and indices. The candidate array is
    # padded to a power of two: the sort below is a bitonic network.
    var num_e_rounded = align_up(
        _topk_stage2_sort_len(num_elem_reduced), WARP_SIZE
    )
    var vals_smem_size = num_e_rounded
    var vals_sram = unsafe_stack_allocation[
        _APPLE_STATIC_SHMEM_USABLE_COUNT[TopK_2[T]],
        Scalar[T],
        address_space=.shared,
    ]() if comptime (is_apple_gpu()) else external_memory[
        Scalar[T],
        address_space=.shared,
        alignment=align_of[Scalar[T]](),
    ]()

    var idxs_sram = vals_sram.unsafe_offset(vals_smem_size).unsafe_bitcast[
        Int
    ]()

    # SAFETY: Only dereferenced inside `comptime if sampling` blocks;
    # overwritten with real pointers before use when sampling is enabled.
    var s_val2 = type_of(vals_sram).unsafe_dangling()
    var s_id = type_of(idxs_sram).unsafe_dangling()

    var k_batch = _max_k

    with PDL():
        # Handle the case where stage 1 is executed with a single block
        if case .some(K) = K:
            var k_raw = Int(K.unsafe_offset(batch_id)[])
            k_batch = _max_k if k_raw == -1 else k_raw

        # Clamp k_batch to not exceed the reduced elements per batch and _max_k
        if k_batch > num_elem_reduced:
            k_batch = num_elem_reduced

        if _num_blocks_per_input == 1 and not sampling:
            # Strided because `max_k` can exceed the block, which on Apple is
            # a single simdgroup.
            for i in range(tid, _max_k, block_dim.x):
                if i < k_batch:
                    batch_i_topk_vals.unsafe_offset(
                        i
                    )[] = _local_topk_vals.unsafe_offset(i)[]
                    batch_i_topk_idxs.unsafe_offset(
                        i
                    )[] = _local_topk_idxs.unsafe_offset(i)[]
                else:
                    batch_i_topk_vals.unsafe_offset(i)[] = _topk_dead_val[
                        T, largest
                    ]()
                    batch_i_topk_idxs.unsafe_offset(i)[] = Scalar[out_idx_type](
                        -1
                    )
            return

        comptime if sampling:
            comptime assert (
                T.is_floating_point()
            ), "T must be floating point for sampling"
            # Storing the top-K logits in shmem for sampling
            s_id = idxs_sram.unsafe_offset(vals_smem_size).unsafe_bitcast[Int]()
            # The 2* below is for warp align safety
            s_val2 = s_id.unsafe_offset(2 * k_batch).unsafe_bitcast[Scalar[T]]()

        @__address_space(.shared)
        var s_sum_storage = Array[Scalar[T], 1](uninitialized=True)
        var s_sum = s_sum_storage.unsafe_ptr()
        s_sum[] = Scalar[T](0)
        var max_logit = Scalar[T](0)

        # Cache local top-K results from stage 1 into shared memory. A slot
        # that must never be picked -- stage-1 padding, or a NaN, which
        # `TopK_2.insert`'s strict compare also refuses -- holds the dead
        # sentinel instead, so it sorts behind every real pick. The tail slots
        # up to `num_e_rounded` pad the network.
        var dead_val = _topk_dead_val[T, largest]()
        for i in range(tid, num_e_rounded, block_dim.x):
            var val = dead_val
            if i < num_elem_reduced:
                val = _local_topk_vals.unsafe_offset(i)[]
                comptime if largest:
                    if not (val > dead_val):
                        val = dead_val
                else:
                    if not (val < dead_val):
                        val = dead_val
            vals_sram.unsafe_offset(i)[] = val
            idxs_sram.unsafe_offset(i)[] = i
        barrier()

        # Order the whole candidate set once, then emit it. `idxs_sram` holds
        # the emission order on return.
        _topk_stage2_sort_candidates[T, largest](
            vals_sram,
            idxs_sram,
            _topk_stage2_sort_len(num_elem_reduced),
            tid,
            block_dim.x,
        )

        var num_out = min(k_batch, _max_k)
        comptime if not sampling:
            # Emit the ordered candidates. Positions past `num_out` asked for
            # fewer picks than `max_k`; a caller reads all of them and tells
            # that padding apart by the sentinel.
            #
            # An exhausted row (fewer candidates than picks, which stage-1
            # padding and all-NaN rows produce) emits the sentinel for the
            # slots past its last real candidate. Their indices are the stage-1
            # leftovers those slots hold, like the selection this replaced,
            # rather than `-1`: a caller may use the index as a token id, which
            # `test_topk_nan_contract` pins.
            for k in range(tid, _max_k, block_dim.x):
                var slot = 0
                var val = dead_val
                if k < num_out:
                    slot = idxs_sram.unsafe_offset(k)[]
                    val = vals_sram.unsafe_offset(slot)[]
                # A position is a real pick while `k` has picks left and the
                # candidate ordered into it beat the sentinel. The position
                # where the row runs out of candidates keeps that slot's stage-1
                # leftover index; everything after it is padding with index -1.
                # The exhausted position cannot be `-1`: a caller may use
                # `out_idxs[0]` as a token id (see `test_topk_nan_contract`).
                var exhausted = k < num_out and val == dead_val
                var first_exhausted = exhausted and (
                    k == 0
                    or vals_sram.unsafe_offset(
                        idxs_sram.unsafe_offset(k - 1)[]
                    )[]
                    != dead_val
                )
                if (k < num_out and not exhausted) or first_exhausted:
                    batch_i_topk_vals.unsafe_offset(k)[] = val
                    batch_i_topk_idxs.unsafe_offset(
                        k
                    )[] = _local_topk_idxs.unsafe_offset(slot)[]
                else:
                    batch_i_topk_vals.unsafe_offset(k)[] = dead_val
                    batch_i_topk_idxs.unsafe_offset(k)[] = Scalar[out_idx_type](
                        -1
                    )
        else:
            comptime assert (
                T.is_floating_point()
            ), "T must be floating point for sampling"
            if tid == 0:
                # Serial: the softmax the sampler walks is a prefix sum, and
                # `s_sum` accumulates it in emission order. A dead pick
                # contributes `exp(-inf) == 0`, so an exhausted row leaves the
                # walk with only its real picks selectable.
                for k in range(num_out):
                    var slot = idxs_sram.unsafe_offset(k)[]
                    var val = vals_sram.unsafe_offset(slot)[]
                    if k == 0:
                        max_logit = val
                    batch_i_topk_vals.unsafe_offset(k)[] = val
                    s_id.unsafe_offset(k)[] = slot
                    var temp_val = Float32(1.0)
                    if case .some(temperature) = temperature:
                        temp_val = temperature.unsafe_offset(batch_id)[]
                    var exp_val = exp(
                        (val - max_logit) / max(temp_val.cast[T](), 1e-6)
                    )
                    s_val2.unsafe_offset(k)[] = exp_val
                    s_sum[] += exp_val
                for remaining_k in range(num_out, _max_k):
                    batch_i_topk_vals.unsafe_offset(remaining_k)[] = dead_val
                if k_batch <= 0 and _max_k > 0:
                    # Skip-token sentinel: use 0, not -1. This index is the
                    # sampled token returned downstream and is used as an
                    # array index (gather_nd / embedding lookup), where a
                    # negative index would read out of bounds.
                    batch_i_topk_idxs[] = Scalar[out_idx_type](0)

        # do sampling
        comptime if sampling:
            if tid == 0:
                # Apply min_p mask: zero out probs below min_p * max_prob.
                # Since s_val2[0] = exp(0/temp) = 1.0 is the max, the
                # threshold in this unnormalized softmax domain is simply
                # min_p_val.
                if case .some(min_p) = min_p:
                    var min_p_val = Scalar[T](
                        min_p.unsafe_offset(batch_id)[].cast[T]()
                    )
                    if min_p_val > 0:
                        for ki in range(k_batch):
                            if s_val2.unsafe_offset(ki)[] < min_p_val:
                                s_sum[] -= s_val2.unsafe_offset(ki)[]
                                s_val2.unsafe_offset(ki)[] = Scalar[T](0)

                var top_p_val = Scalar[T](1.0)
                if case .some(top_p) = top_p:
                    top_p_val = top_p.unsafe_offset(batch_id)[].cast[T]()
                var _top_p = _adjust_top_p[T](
                    top_p_val, s_val2, k_batch, s_sum[]
                )

                # Use the largest logit's id as the offset for the random number
                # generator, so that we don't use the same random number for every
                # token in the sequence.
                var seed_val = UInt64(0)
                if case .some(seed) = seed:
                    seed_val = seed.unsafe_offset(batch_id)[]
                var rng_state = Random(seed=seed_val)
                var rng = rng_state.step_uniform()
                var softmax_norm = s_sum[]
                var r = softmax_norm * _top_p * rng[0].cast[T]()
                for ki in range(k_batch):
                    var exp_logit = s_val2.unsafe_offset(ki)[]

                    r -= exp_logit
                    if r <= 0.0 or ki == k_batch - 1:
                        # uncomment below to return prob of largest logit
                        # batch_i_topk_vals[0] = exp_logit / softmax_norm
                        var idx: Int = s_id.unsafe_offset(ki)[]
                        var token_id = _local_topk_idxs.unsafe_offset(idx)[]
                        batch_i_topk_idxs[] = token_id

                        # post-validation
                        if case .some(valid) = valid:
                            if max_logit == _topk_dead_val[T, largest]():
                                valid.unsafe_offset(batch_id)[] = 0
                        break


# Longest row `_topk_warp` will take. The bound is two constraints at once:
# it sizes the kernel's static shared-memory staging buffer, and it is the
# point below which the two-stage path's block partition is still contiguous
# (`ceildiv(N, 256) <= 8`, i.e. the `min(..., 8)` clamp on
# `num_blocks_per_input` has not yet bound). Past that point the two-stage
# path's tie order stops being "smallest index wins", so staying under it is
# what makes the two paths bit-identical on ties rather than merely equivalent
# in value.
comptime _TOPK_WARP_MAX_N = 2048

# Largest k `_topk_warp` will take. It extracts one element per pass, so cost
# is linear in k; past a few dozen the two-stage path's wider grid wins, and
# the MLA indexer's k=2048 request must not land here at all.
comptime _TOPK_WARP_MAX_K = 64


@__name(t"topk_warp_{T}_{out_idx_type}_{largest}")
def _topk_warp[
    T: DType,
    out_idx_type: DType,
    largest: Bool = True,
](
    K: Optional[ImmPointer[Int64, ImmAnyOrigin]],
    max_k: Int32,
    num_elements: Int32,
    in_buffer: ImmPointer[Scalar[T], ImmAnyOrigin],
    out_vals: MutPointer[Scalar[T], MutAnyOrigin],
    out_idxs: MutPointer[Scalar[out_idx_type], MutAnyOrigin],
):
    """Selects the top-K of a short row with a single warp, in one launch.

    Replaces the two-stage `_topk_stage1` + `_topk_stage2` pair for rows short
    enough to stage in shared memory. The two-stage path pays `2 * k`
    *block*-wide reductions (two warp reductions each), `5 * k` barriers and,
    in stage 2, a dependent global load per extracted element, all inside a
    single block; at an MoE router's shape that dependent chain, not the
    arithmetic, is the whole cost. Here the row lives in shared memory owned by
    one warp, so each pass is one *warp* reduction with no barrier and no
    global round trip, and the second launch disappears.

    The row is partitioned by lane: lane `l` owns elements `l, l + WARP_SIZE,
    ...` and no other lane ever reads or writes them, so killing an extracted
    element needs no cross-lane synchronization.

    Parameters:
        T: Data type of the elements.
        out_idx_type: The data dtype of the output indices.
        largest: Whether to find the maximum value (top k) or the minimum
            (bottom k).

    Args:
        K: Optional per-row number of top elements to select.
        max_k: Largest number of top elements to keep for each row.
        num_elements: Size of the last dimension of the input, at most
            `_TOPK_WARP_MAX_N`.
        in_buffer: Input buffer, `[grid_dim.x, num_elements]`. Not modified.
        out_vals: Output values, `[grid_dim.x, max_k]`.
        out_idxs: Output indices, `[grid_dim.x, max_k]`.
    """
    var _max_k = Int(max_k)
    var _num_elements = Int(num_elements)
    var lane = thread_idx.x
    var batch_id = block_idx.x

    var row = in_buffer.unsafe_offset(batch_id * _num_elements)
    var row_vals = out_vals.unsafe_offset(batch_id * _max_k)
    var row_idxs = out_idxs.unsafe_offset(batch_id * _max_k)

    # Static, so no `shared_mem_bytes` launch argument and no dynamic
    # allocation: Apple's static threadgroup budget is the tightest at 32 KB
    # and this is 8 KB at fp32. Nothing here bounds `num_elements` against it
    # -- the dispatch in `topk_gpu` does, and is the only caller. A
    # `debug_assert` was tried and reverted: its failure path costs the kernel
    # a private (scratch) segment in assertion builds, which is worse than the
    # check is worth for a private kernel with one call site.
    @__address_space(.shared)
    var scratch_storage = Array[Scalar[T], _TOPK_WARP_MAX_N](uninitialized=True)
    var scratch = scratch_storage.unsafe_ptr()

    var dead_val = _topk_dead_val[T, largest]()

    with PDL():
        # `K` is a per-row tensor an earlier kernel may write, so it is read
        # past the PDL wait.
        var k_batch = _max_k
        if case .some(K) = K:
            var k_raw = Int(K.unsafe_offset(batch_id)[])
            k_batch = _max_k if k_raw == -1 else k_raw
        k_batch = min(k_batch, _num_elements)
        for i in range(lane, _num_elements, WARP_SIZE):
            scratch.unsafe_offset(i)[] = row.unsafe_offset(i)[]
        barrier()

        var num_written = 0
        while num_written < k_batch:
            var partial = TopK_2[T, largest]()
            for i in range(lane, _num_elements, WARP_SIZE):
                partial.insert(scratch.unsafe_offset(i)[], i)

            # `broadcast` so every lane learns the winner: the owning lane can
            # then retire it itself, and the loop exit stays warp-uniform.
            var total = _warp_reduce_topk[T, largest, broadcast=True](partial)

            # No finite candidate left (a row of NaN, or fewer than `k_batch`
            # values that beat the dead value). Everything from here is
            # sentinel, which the tail below writes.
            if total.u == dead_val:
                break

            if lane == 0:
                row_vals.unsafe_offset(num_written)[] = total.u
                row_idxs.unsafe_offset(num_written)[] = Int(total.p).cast[
                    out_idx_type
                ]()
            if lane == total.p % WARP_SIZE:
                scratch.unsafe_offset(total.p)[] = dead_val
            num_written += 1

        for j in range(num_written + lane, _max_k, WARP_SIZE):
            row_vals.unsafe_offset(j)[] = dead_val
            row_idxs.unsafe_offset(j)[] = Scalar[out_idx_type](-1)


def _topk_gpu[
    dtype: DType,
    out_idx_type: DType,
    //,
    sampling: Bool = True,
    largest: Bool = True,
    KLayoutType: TensorLayout = RowMajorLayout[Int64],
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    TopPLayoutType: TensorLayout = RowMajorLayout[Int64],
    MinPLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    KEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPEngine: TensorEngine = DefaultEngine[element_width=1],
    MinPEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
](
    ctx: DeviceContext,
    max_k: Int,
    input_buf: TileTensor[mut=False, dtype, ...],
    device_local_topk_vals: TileTensor[dtype, ...],
    device_local_topk_idxs: TileTensor[out_idx_type, ...],
    out_vals: TileTensor[mut=True, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    k: Optional[
        TileTensor[.int64, KLayoutType, ImmAnyOrigin, Engine=KEngine]
    ] = None,
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
    block_size: Int = 256,
    num_blocks_per_input: Optional[Int] = None,
    top_p: Optional[
        TileTensor[.float32, TopPLayoutType, ImmAnyOrigin, Engine=TopPEngine]
    ] = None,
    min_p: Optional[
        TileTensor[.float32, MinPLayoutType, ImmAnyOrigin, Engine=MinPEngine]
    ] = None,
    seed: Optional[
        TileTensor[.uint64, SeedLayoutType, ImmAnyOrigin, Engine=SeedEngine]
    ] = None,
    valid: Optional[MutPointer[Int8, MutAnyOrigin]] = None,
) raises:
    """Computes the Top-K elements from the input tensor using a GPU-accelerated two-stage algorithm.

    This function implements a two-stage Top-K algorithm:
    1. Stage 1 (_topk_stage1): Divides the input into blocks and computes local Top-K for each block.
    2. Stage 2 (_topk_stage2): Merges the local Top-K results to obtain the global Top-K.

    Parameters:
        dtype: DType - The data dtype of the input tensor.
        out_idx_type: DType - The data dtype of the output indices (default == .int).
        sampling: Bool - Whether to return token samples from topK dist (default is True).
        largest: Bool - Whether to find the maximum or minimum value.
        KLayoutType: Layout type of the k buffer.
        TemperatureLayoutType: Layout type of the temperature buffer.
        TopPLayoutType: Layout type of the top_p buffer.
        MinPLayoutType: Layout type of the min_p buffer.
        SeedLayoutType: Layout type of the seed buffer.
        KEngine: Engine of the k buffer.
        TemperatureEngine: Engine of the temperature buffer.
        TopPEngine: Engine of the top_p buffer.
        MinPEngine: Engine of the min_p buffer.
        SeedEngine: Engine of the seed buffer.

    Args:
        ctx: DeviceContext
            The context for GPU execution.
        max_k: Int
            Largest number of top elements to keep for each batch element.
        input_buf: TileTensor[dtype, [batch_size, N]]
            Input tensor as a device TileTensor.
        device_local_topk_vals: TileTensor[dtype, [batch_size, num_blocks_per_input * max(K)]]
            Temporary buffer for locally reduced top-K values from stage 1.
        device_local_topk_idxs: TileTensor[.int, [batch_size, num_blocks_per_input * max(K)]]
            Temporary buffer for locally reduced top-K indices from stage 1.
        out_vals: TileTensor[dtype, [batch_size, max(K)]]
            Output buffer on device for the K largest values.
        out_idxs: TileTensor[.int, [batch_size, 1 if sampling else max(K)]]
            Output buffer on device for the indices of the K largest values, or sampled token indices.
        k: Optional TileTensor[.int64]
            Device buffer of top elements to keep for each batch element.
        temperature: The temperature based scaling for each batch element.
        block_size: Int
            The number of threads per block (default is 256 from TRT and empirical testing).
        num_blocks_per_input: Optional[Int]
            Number of blocks per input (default computed from input size and block size).
            This is the equivalent of "BLOCKS_PER_BEAM" in TRT-LLM kernel allowing for much larger
            batch sizes through packing several elements per thread in the first stage.
        top_p: Only use the tokens whose cumulative probability exceeds this threshold.
        min_p: Per-row min-p threshold. Tokens with probability below
            ``min_p * max_prob`` are excluded from sampling.
        seed: The seed to use for the random number generator.
        valid: Optional per-row validity flags (1 = valid, 0 = invalid).
            The sampling kernel writes 0 for rows where no finite logit
            was found (e.g. all-NaN rows); rows default to 1 via memset.

    The implementation uses shared memory and warp-level primitives for efficient GPU execution.
    It's modeled from the following similar algos in [InternLM]
    (https://github.com/InternLM/lmdeploy/blob/main/src/turbomind/kernels/sampling_topk_kernels.cu)
    and [TRT-LLM]
    (https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/samplingTopKKernels.cu).

    """
    comptime assert input_buf.rank == 2, "rank must be 2"
    comptime assert not (
        sampling and not largest
    ), "sampling not supported for largest=False"
    comptime assert (
        input_buf.rank == out_vals.rank
    ), "input.rank must match out_vals.rank"
    comptime assert (
        input_buf.rank == out_idxs.rank
    ), "input.rank must match out_idx.rank"

    # Use largest number of threads per block
    var batch_size = Int(input_buf.dim[0]()) if input_buf.rank == 2 else 1
    var N = Int(input_buf.dim[1]())

    # Do not launch gpu kernels with grid_dim = 0
    if batch_size == 0:
        return

    comptime warp_size = ctx.default_device_info.warp_size
    # On Apple GPUs, clamp block_size to a single warp so the shared-memory
    # top-k kernels stay within Apple's static shared-memory budget, then
    # recompute blocks.
    var effective_block_size = block_size
    comptime if ctx.target.is_apple_gpu():
        effective_block_size = warp_size

    # Define the number of blocks per grid
    var num_blocks_per_input_: Int = num_blocks_per_input.or_else(
        ceildiv(N, effective_block_size)
    )
    # Calculate largest num bytes of shmem for each stage
    if effective_block_size % warp_size != 0:
        # TODO: Need to pad in this case
        raise Error("block_size must be a multiple of WARP_SIZE")

    # Define grid and block dimensions for stage 1
    var grid_dim_stage1 = num_blocks_per_input_ * batch_size
    var block_dim_stage1 = effective_block_size

    # Handle optional k parameter
    var k_ptr: Optional[ImmPointer[Int64, ImmAnyOrigin]] = None
    if case .some(k) = k:
        k_ptr = rebind[ImmPointer[Int64, ImmAnyOrigin]](k.unsafe_ptr())

    # Enqueue the first kernel (stage 1). Past the register heap, stage 1
    # extracts its k by re-scanning the row per element, and the per-thread
    # bookkeeping that lets it read the row in place costs more there than the
    # copy it saves: it needs registers the re-scan loop wants for occupancy,
    # which is what that path is bound by (see the audit in the PR). So the
    # copy survives exactly where the heap cannot cover k, and the read-only
    # kernel takes every k the heap can, which is where the copy was pure
    # overhead.
    if max_k > _TOPK_HEAP_SIZE:
        var input_buf_tmp = ctx.enqueue_create_buffer[dtype](batch_size * N)
        # Use DMA copy engine instead of kernel-based copy
        ctx.enqueue_copy(input_buf_tmp, input_buf.to_device_buffer(ctx))
        comptime kernel_1 = _topk_stage1[dtype, out_idx_type, largest]
        ctx.enqueue_function[kernel_1](
            k_ptr,
            Int32(max_k),
            Int32(N),
            Int32(num_blocks_per_input_),
            input_buf_tmp,
            device_local_topk_vals.to_device_buffer(ctx),
            device_local_topk_idxs.to_device_buffer(ctx),
            execution_config=pdl_launch_config(
                grid_dim=grid_dim_stage1,
                block_dim=block_dim_stage1,
                pdl_level=PDLLevel.ON,
            ),
        )
        _ = input_buf_tmp^
    else:
        comptime kernel_1 = _topk_stage1_inplace[dtype, out_idx_type, largest]
        ctx.enqueue_function[kernel_1](
            k_ptr,
            Int32(max_k),
            Int32(N),
            Int32(num_blocks_per_input_),
            input_buf.to_device_buffer(ctx),
            device_local_topk_vals.to_device_buffer(ctx),
            device_local_topk_idxs.to_device_buffer(ctx),
            execution_config=pdl_launch_config(
                grid_dim=grid_dim_stage1,
                block_dim=block_dim_stage1,
                pdl_level=PDLLevel.ON,
            ),
        )

    var shared_mem_bytes_2 = _topk_stage2_smem_bytes[dtype](
        max_k, num_blocks_per_input_
    )
    comptime if ctx.target.is_apple_gpu():
        # `shared_mem_bytes_2` is what the kernel indexes, and on Apple it all
        # comes out of one static allocation of
        # `_topk_stage2_apple_static_bytes` bytes. `topk_gpu` shrinks the
        # partition count until the request fits; a caller that pins it, or
        # calls this function directly, gets an error instead of an overrun.
        comptime apple_capacity = _topk_stage2_apple_static_bytes[dtype]()
        if shared_mem_bytes_2 > apple_capacity:
            raise Error(
                t"shared memory of {shared_mem_bytes_2} exceeds static"
                t" allocation capacity of {apple_capacity} for the second"
                t" stage top-k kernel, consider reducing the block_size or"
                t" num_blocks_per_input"
            )

    # Define grid and block dimensions for stage 2
    var grid_dim_stage2 = (
        batch_size  # Single block since num_elements_stage2 is small
    )
    var block_dim_stage2 = block_size

    # Handle optional temperature parameter
    var temp_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
    if case .some(temperature) = temperature:
        temp_ptr = rebind[ImmPointer[Float32, ImmAnyOrigin]](
            temperature.unsafe_ptr()
        )

    # Handle optional top_p parameter
    var top_p_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
    if case .some(top_p) = top_p:
        top_p_ptr = rebind[ImmPointer[Float32, ImmAnyOrigin]](
            top_p.unsafe_ptr()
        )

    # Handle optional min_p parameter
    var min_p_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
    if case .some(min_p) = min_p:
        min_p_ptr = rebind[ImmPointer[Float32, ImmAnyOrigin]](
            min_p.unsafe_ptr()
        )

    # Handle optional seed parameter
    var seed_ptr: Optional[ImmPointer[UInt64, ImmAnyOrigin]] = None
    if case .some(seed) = seed:
        seed_ptr = seed.unsafe_ptr()

    # The stage-2 launch's function ceiling (`MAX_DYNAMIC_SHARED_SIZE_BYTES`)
    # is the device budget `topk_gpu` sizes the request against, not the
    # request itself. The ceiling is part of the CUDA function-cache key and
    # the request is not, so a ceiling that tracks `max_k` and
    # `num_blocks_per_input` loads one compiled variant once per distinct
    # request, while the budget is one value per device and costs one key
    # per variant. The allocation stays exact: that is what sets occupancy.
    # `topk_gpu` keeps every request within the budget; a direct caller of
    # this function may not, and `max` then keeps today's exact ceiling for
    # it. Only CUDA keys on the attribute, so other targets are left as they
    # were.
    var stage2_func_attribute = OptionalReg[FuncAttribute]()
    comptime if ctx.target.is_nvidia_gpu():
        stage2_func_attribute = FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(
                max(_topk_stage2_smem_budget[dtype](ctx), shared_mem_bytes_2)
            )
        )

    # Enqueue the second kernel (stage 2)
    comptime kernel_2 = _topk_stage2[dtype, out_idx_type, sampling, largest]
    ctx.enqueue_function[kernel_2](
        k_ptr,
        Int32(max_k),
        Int32(num_blocks_per_input_),
        device_local_topk_vals.to_device_buffer(ctx),
        device_local_topk_idxs.to_device_buffer(ctx),
        out_vals.to_device_buffer(ctx),
        out_idxs.to_device_buffer(ctx),
        temp_ptr,
        top_p_ptr,
        min_p_ptr,
        seed_ptr,
        valid,
        grid_dim=grid_dim_stage2,
        block_dim=block_dim_stage2,
        shared_mem_bytes=shared_mem_bytes_2,
        func_attribute=stage2_func_attribute,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )


@inline(.always)
def topk_gpu[
    dtype: DType,
    out_idx_type: DType,
    //,
    sampling: Bool = True,
    largest: Bool = True,
    KLayoutType: TensorLayout = RowMajorLayout[Int64],
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    TopPLayoutType: TensorLayout = RowMajorLayout[Int64],
    MinPLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    KEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPEngine: TensorEngine = DefaultEngine[element_width=1],
    MinPEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
](
    ctx: DeviceContext,
    max_k: Int,
    input: TileTensor[mut=False, dtype, ...],
    out_vals: TileTensor[mut=True, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    block_size: Optional[Int] = None,
    num_blocks_per_input: Optional[Int] = None,
    k: Optional[
        TileTensor[.int64, KLayoutType, ImmAnyOrigin, Engine=KEngine]
    ] = None,
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
    top_p: Optional[
        TileTensor[.float32, TopPLayoutType, ImmAnyOrigin, Engine=TopPEngine]
    ] = None,
    min_p: Optional[
        TileTensor[.float32, MinPLayoutType, ImmAnyOrigin, Engine=MinPEngine]
    ] = None,
    seed: Optional[
        TileTensor[.uint64, SeedLayoutType, ImmAnyOrigin, Engine=SeedEngine]
    ] = None,
    valid: Optional[MutPointer[Int8, MutAnyOrigin]] = None,
) raises:
    """
    Generalized implementation of the Top K algorithm with/without sampling.
    Returns the sampled index from the innermost dimension of the input
    tensor for each row/subvolume or the top K values and indices across the tensor.

    Parameters:
        dtype: DType - The data dtype of the input tensor.
        out_idx_type: DType - The data dtype of the output indices (default == .int).
        sampling: Bool - Whether to return token samples from topK dist (default is True).
        largest: Bool - Whether to find the maximum or minimum value.
        KLayoutType: Layout type of the k buffer.
        TemperatureLayoutType: Layout type of the temperature buffer.
        TopPLayoutType: Layout type of the top_p buffer.
        MinPLayoutType: Layout type of the min_p buffer.
        SeedLayoutType: Layout type of the seed buffer.
        KEngine: Engine of the k buffer.
        TemperatureEngine: Engine of the temperature buffer.
        TopPEngine: Engine of the top_p buffer.
        MinPEngine: Engine of the min_p buffer.
        SeedEngine: Engine of the seed buffer.

    Args:
        ctx: DeviceContext
            The context for GPU execution.
        max_k: Int
            Largest number of top elements to keep for each batch element.
        input: TileTensor[dtype]
            Input tensor as a device TileTensor.
        out_vals: TileTensor[dtype]
            Output buffer on device for the K largest values.
        out_idxs: TileTensor[.int]
            Output buffer on device for the indices of the K largest values, or sampled token indices.
            Last dimension is 1 if sampling is True, otherwise K.
        block_size: Int
            The number of threads per block (default is 256 from TRT and empirical testing).
        num_blocks_per_input: Optional[Int]
            Number of blocks per input (default computed from input size and block size).
            This is the equivalent of "BLOCKS_PER_BEAM" in TRT-LLM kernel allowing for much larger
            batch sizes through packing several elements per thread in the first stage.
        k: Optional TileTensor[.int64]
            Device buffer of top elements to keep for each batch element.
        temperature: The temperature based scaling.
        top_p: Only use the tokens whose cumulative probability exceeds this threshold.
        min_p: Per-row min-p threshold. Tokens with probability below
            ``min_p * max_prob`` are excluded from sampling.
        seed: The seed to use for the random number generator.
        valid: Optional per-row validity flags (1 = valid, 0 = invalid).
            The sampling kernel writes 0 for rows where no finite logit
            was found (e.g. all-NaN rows); rows default to 1 via memset.
    """
    comptime assert input.rank > 0, "Input rank must be positive"
    var orig_in_shape = input.layout.shape_coord()

    def trace_information() {imm} -> String:
        return String(";").join(
            Span(
                [
                    trace_arg("input", orig_in_shape, dtype),
                    String(t"max_k={max_k}"),
                    String(t"sampling={sampling}"),
                    String(t"largest={largest}"),
                ]
            )
        )

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "topk_gpu",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        var N = Int(orig_in_shape[input.rank - 1])
        var last_idx_dim = 1 if sampling else max_k

        # Clamp max_k
        var bound_max_k = 255 if max_k == -1 else max_k

        # heuristic to set block size
        var block_size_: Int
        if input.num_elements() <= 1024 * 64 * 3:
            block_size_ = 256
        elif input.num_elements() <= 32000 * 256:
            block_size_ = 512
        else:
            block_size_ = 1024
        block_size_ = block_size.or_else(block_size_)

        comptime warp_size = ctx.default_device_info.warp_size
        # On Apple GPUs, clamp block_size to a single warp so the shared-memory
        # top-k kernels stay within Apple's static shared-memory budget.
        comptime if ctx.target.is_apple_gpu():
            block_size_ = min(block_size_, warp_size)

        # This section handles different input ranks by reshaping to a 2D tensor
        var internal_bs: Int  # Internal batch size
        comptime internal_rank = 2  # We always reshape to 2D for internal processing
        var internal_input: TileTensor[
            dtype,
            Layout[
                shape_types=DynamicCoord[.int64, 2].Ts,
                stride_types=DynamicCoord[.int64, 2].Ts,
            ],
            input.origin,
            address_space=input.address_space,
            Engine=input.Engine,
        ]
        var internal_out_idxs: TileTensor[
            out_idx_type,
            Layout[
                shape_types=DynamicCoord[.int64, 2].Ts,
                stride_types=DynamicCoord[.int64, 2].Ts,
            ],
            out_idxs.origin,
            address_space=out_idxs.address_space,
            Engine=out_idxs.Engine,
        ]
        var internal_out_vals: TileTensor[
            dtype,
            Layout[
                shape_types=DynamicCoord[.int64, 2].Ts,
                stride_types=DynamicCoord[.int64, 2].Ts,
            ],
            out_vals.origin,
            address_space=out_vals.address_space,
            Engine=out_vals.Engine,
        ]

        comptime if input.rank == 1:
            # Handle 1D input: treat it as a single batch with one element
            internal_bs = 1
            var internal_in_shape = DynamicCoord[.int, internal_rank](
                1, input.num_elements()
            )
            var internal_out_vals_shape = DynamicCoord[.int, internal_rank](
                1, bound_max_k
            )
            var internal_out_idxs_shape = DynamicCoord[.int, internal_rank](
                1, last_idx_dim
            )
            # Reshape 1D inputs to 2D
            internal_input = reshape(input, internal_in_shape)
            internal_out_idxs = reshape(out_idxs, internal_out_idxs_shape)
            internal_out_vals = reshape(out_vals, internal_out_vals_shape)
        elif input.rank == internal_rank:
            # Input is already 2D, no reshaping needed
            internal_bs = Int(orig_in_shape[0])
            internal_input = rebind[type_of(internal_input)](
                input.make_dynamic[.int64]()
            )
            internal_out_idxs = rebind[type_of(internal_out_idxs)](
                out_idxs.make_dynamic[.int64]()
            )
            internal_out_vals = rebind[type_of(internal_out_vals)](
                out_vals.make_dynamic[.int64]()
            )
        else:  # rank > 2
            # Handle higher dimensional inputs by flattening all but the last dimension
            var _last_dim = Int(orig_in_shape[input.rank - 1])
            internal_bs = Int(
                Float64(Int(orig_in_shape.product())) / Float64(_last_dim)
            )

            var internal_in_shape = DynamicCoord[.int, internal_rank](
                internal_bs, _last_dim
            )
            var internal_out_idxs_shape = DynamicCoord[.int, internal_rank](
                internal_bs, last_idx_dim
            )
            var internal_out_vals_shape = DynamicCoord[.int, internal_rank](
                internal_bs, bound_max_k
            )

            # Reshape higher dimensional inputs to 2D
            internal_input = reshape(input, internal_in_shape)
            internal_out_idxs = reshape(out_idxs, internal_out_idxs_shape)
            internal_out_vals = reshape(out_vals, internal_out_vals_shape)

        # Short rows with a small k go to the single-warp, single-launch
        # kernel. An explicit `num_blocks_per_input` is a caller pinning the
        # two-stage partition (the NaN-contract test does exactly that), so
        # honor it rather than routing around it.
        comptime if not sampling:
            if (
                N <= _TOPK_WARP_MAX_N
                and bound_max_k <= _TOPK_WARP_MAX_K
                and not num_blocks_per_input
                and internal_bs > 0
            ):
                var warp_k_ptr: Optional[ImmPointer[Int64, ImmAnyOrigin]] = None
                if case .some(k) = k:
                    warp_k_ptr = rebind[ImmPointer[Int64, ImmAnyOrigin]](
                        k.unsafe_ptr()
                    )

                comptime warp_kernel = _topk_warp[dtype, out_idx_type, largest]
                ctx.enqueue_function[warp_kernel](
                    warp_k_ptr,
                    Int32(bound_max_k),
                    Int32(N),
                    internal_input.to_device_buffer(ctx),
                    internal_out_vals.to_device_buffer(ctx),
                    internal_out_idxs.to_device_buffer(ctx),
                    execution_config=pdl_launch_config(
                        grid_dim=internal_bs,
                        block_dim=warp_size,
                        pdl_level=PDLLevel.ON,
                    ),
                )
                return

        # Calculate the number of blocks per input
        var num_blocks_per_input_ = num_blocks_per_input.or_else(
            min(ceildiv(N, block_size_), _TOPK_MAX_BLOCKS_PER_INPUT)
        )

        # Stage 2 reduces `num_blocks_per_input * max_k` candidates in one
        # block's dynamic shared memory, so shrink the partition count until
        # the launch's own request formula fits the budget `_topk_gpu` passes
        # as the stage-2 ceiling. This must precede the cache sizing below,
        # which the partition count also sets.
        var _topk_smem_budget = _topk_stage2_smem_budget[dtype](ctx)
        while (
            num_blocks_per_input_ > 1
            and _topk_stage2_smem_bytes[dtype](
                bound_max_k, num_blocks_per_input_
            )
            > _topk_smem_budget
        ):
            num_blocks_per_input_ -= 1

        # Define shape for the kernel's internal cache buffers
        var internal_cache_shape = DynamicCoord[.int, 2](
            internal_bs, num_blocks_per_input_ * bound_max_k
        )

        # Create temporary buffer for local top-K values
        var internal_vals_buf = ctx.enqueue_create_buffer[dtype](
            internal_cache_shape.product()
        )
        var device_local_topk_vals = TileTensor(
            internal_vals_buf,
            row_major(internal_cache_shape),
        )

        # Create temporary buffer for local top-K indices
        var internal_idxs_buf = ctx.enqueue_create_buffer[out_idx_type](
            internal_cache_shape.product()
        )
        var device_local_topk_idxs = TileTensor(
            internal_idxs_buf,
            row_major(internal_cache_shape),
        )

        _topk_gpu[
            dtype=dtype,
            out_idx_type=out_idx_type,
            sampling=sampling,
            largest=largest,
        ](
            ctx,
            bound_max_k,
            internal_input,
            device_local_topk_vals,
            device_local_topk_idxs,
            internal_out_vals,
            internal_out_idxs,
            k=k,
            temperature=temperature,
            block_size=block_size_,
            num_blocks_per_input=num_blocks_per_input_,
            top_p=top_p,
            min_p=min_p,
            seed=seed,
            valid=valid,
        )

        # Clean up buffers
        _ = internal_vals_buf^
        _ = internal_idxs_buf^


def _topk_topp_sampling_fi[
    dtype: DType,
    out_idx_type: DType,
    KLayoutType: TensorLayout = RowMajorLayout[Int64],
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    TopPLayoutType: TensorLayout = RowMajorLayout[Int64],
    MinPLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    KEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPEngine: TensorEngine = DefaultEngine[element_width=1],
    MinPEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
](
    ctx: DeviceContext,
    max_k: Int,
    min_top_p: Float32,
    input: TileTensor[mut=False, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    k: Optional[
        TileTensor[out_idx_type, KLayoutType, ImmAnyOrigin, Engine=KEngine]
    ] = None,
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
    top_p: Optional[
        TileTensor[.float32, TopPLayoutType, ImmAnyOrigin, Engine=TopPEngine]
    ] = None,
    min_p: Optional[
        TileTensor[.float32, MinPLayoutType, ImmAnyOrigin, Engine=MinPEngine]
    ] = None,
    rng_seed: Optional[
        TileTensor[.uint64, SeedLayoutType, ImmAnyOrigin, Engine=SeedEngine]
    ] = None,
    deterministic: Bool = True,
) raises:
    """Top-K + top-P + min-P sampling.

    Performs top-k+top-p rejection sampling via the dual-pivot algorithm.
    Softmax with per-row temperature scaling and the optional min-p mask are
    fused into the sampling kernel (`from_logits=True`), so no intermediate
    [batch_size, d] probability buffer is materialized. `deterministic` is
    the sampler's own flag; see `topk_topp_sampling_from_prob`.
    """
    # Reshape out_idxs from [batch, 1] (rank 2) to [batch] (rank 1).
    var out_1d = out_idxs.reshape(row_major(Int(out_idxs.dim(0))))
    topk_topp_sampling_from_prob[dtype, out_idx_type, from_logits=True](
        ctx,
        input,
        out_1d,
        max_k,
        top_p_val=min_top_p,
        deterministic=deterministic,
        top_k_arr=k,
        top_p_arr=top_p,
        rng_seed=rng_seed,
        temperature=temperature,
        min_p=min_p,
    )


@inline(.always)
def fused_token_sampling_gpu[
    dtype: DType,
    out_idx_type: DType,
    //,
    KLayoutType: TensorLayout = RowMajorLayout[Int64],
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    TopPLayoutType: TensorLayout = RowMajorLayout[Int64],
    MinPLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    KEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    TopPEngine: TensorEngine = DefaultEngine[element_width=1],
    MinPEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
](
    ctx: DeviceContext,
    max_k: Int,
    min_top_p: Float32,
    input: TileTensor[mut=False, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    block_size: Optional[Int] = None,
    num_blocks_per_input: Optional[Int] = None,
    k: Optional[
        TileTensor[.int64, KLayoutType, ImmAnyOrigin, Engine=KEngine]
    ] = None,
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
    top_p: Optional[
        TileTensor[.float32, TopPLayoutType, ImmAnyOrigin, Engine=TopPEngine]
    ] = None,
    min_p: Optional[
        TileTensor[.float32, MinPLayoutType, ImmAnyOrigin, Engine=MinPEngine]
    ] = None,
    seed: Optional[
        TileTensor[.uint64, SeedLayoutType, ImmAnyOrigin, Engine=SeedEngine]
    ] = None,
    deterministic: Bool = True,
) raises:
    """
    Top K algorithm with fused sampling.
    Returns the sampled indices from the Top-K of the innermost
    dimension of the input tensor for each row/subvolume. `deterministic`
    is the sampler's own flag; see `topk_topp_sampling_from_prob`.
    """

    var input_shape = input.layout.shape_coord()

    def trace_information() {imm} -> String:
        return String(";").join(
            Span(
                [
                    trace_arg("input", input_shape, dtype),
                    String(t"max_k={max_k}"),
                    String(t"min_top_p={min_top_p}"),
                ]
            )
        )

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "fused_token_sampling_gpu",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        comptime assert (
            input.rank == out_idxs.rank
        ), "input.rank must match out_idx.rank"

        comptime assert input.flat_rank == 2

        var vocab_size = Int(input.dim[1]())
        var adjusted_max_k = vocab_size if max_k == -1 else max_k

        # One kernel for every sampling configuration. Picking a narrower
        # specialization here would bake the choice into a captured device
        # graph: this branch runs once at capture time, and replay reissues
        # whatever it selected, so a later request's top_k/top_p would be
        # silently ignored.
        _topk_topp_sampling_fi[dtype, out_idx_type](
            ctx,
            adjusted_max_k,
            min_top_p,
            input,
            out_idxs,
            k=rebind[
                Optional[
                    TileTensor[
                        out_idx_type,
                        KLayoutType,
                        ImmAnyOrigin,
                        Engine=KEngine,
                    ]
                ]
            ](k),
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            rng_seed=seed,
            deterministic=deterministic,
        )


# ===-----------------------------------------------------------------------===#
# Sampling Kernel with the Gumbel-max trick
# ===-----------------------------------------------------------------------===#


@__name(t"apply_gumbel_noise_{dtype}")
def apply_gumbel_noise_kernel[
    dtype: DType,
    OutputLayoutType: TensorLayout,
    InputLayoutType: TensorLayout,
    num_sms: Int,
    num_threads: Int,
    OutputEngine: TensorEngine,
    InputEngine: TensorEngine,
](
    output: TileTensor[
        mut=True, dtype, OutputLayoutType, MutAnyOrigin, Engine=OutputEngine
    ],
    input: TileTensor[dtype, InputLayoutType, ImmAnyOrigin, Engine=InputEngine],
    temperature: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    seed: Optional[ImmPointer[UInt64, ImmAnyOrigin]],
):
    """Adds Gumbel(0,1) noise to logits for sampling via the Gumbel-max trick.

    Parameters:
        dtype: Data type of the input and output logit buffers.
        OutputLayoutType: Layout of the output tensor.
        InputLayoutType: Layout of the input tensor.
        num_sms: Number of streaming multiprocessors to launch with.
        num_threads: Number of threads per block.
        OutputEngine: Engine policy of the `output` tensor.
        InputEngine: Engine policy of the `input` tensor.

    Args:
        output: Output tensor of noised logits.
        input: Input tensor of logits.
        temperature: Optional per-token temperature scaling.
        seed: Optional per-token random seed.
    """
    comptime EPS = Float32(1e-20)
    comptime LOG2 = Float32(0.6931471806)
    comptime MIN_TEMP = Float32(1e-6)

    comptime simd_width = simd_width_of[dtype]()
    var N = Int(input.dim(1))
    comptime num_blocks_per_token = 8
    comptime group_size = num_blocks_per_token * num_threads
    comptime num_groups = num_sms // num_blocks_per_token

    var tid = thread_idx.x
    var sm_id = block_idx.x
    var group_id, sm_id_rem = divmod(sm_id, num_blocks_per_token)
    var tid_in_group = tid + sm_id_rem * num_threads

    var num_tokens = input.dim[0]()

    comptime assert (
        simd_width % 4 == 0
    ), "SIMD width must be divisible by 4 to match RNG output size."

    # split workload across blocks
    if sm_id >= num_groups * num_blocks_per_token:
        return

    with PDL():
        for tok_idx in range(group_id, Int(num_tokens), num_groups):
            var temp_val = Float32(1.0)
            if case .some(temperature) = temperature:
                temp_val = temperature.unsafe_offset(tok_idx)[]
                temp_val = max(temp_val, MIN_TEMP)

            var seed_val = UInt64(0)
            if case .some(seed) = seed:
                seed_val = seed.unsafe_offset(tok_idx)[]

            comptime align = align_of[SIMD[dtype, simd_width]]()

            for i in range(tid_in_group, N // simd_width, group_size):
                var rng_state = Random(
                    seed=seed_val * UInt64(N) + UInt64(i),
                )
                var input_val: SIMD[dtype, simd_width]
                if N % simd_width == 0:
                    input_val = input.load[
                        width=simd_width, alignment=align, invariant=False
                    ]((tok_idx, i * simd_width))
                else:
                    input_val = input.load[
                        width=simd_width,
                        alignment=align_of[dtype](),
                        invariant=False,
                    ]((tok_idx, i * simd_width))
                var noised_logits = input_val.cast[.float32]() / temp_val

                comptime for loop_i in range(simd_width // 4):
                    var rnd_val = rng_state.step_uniform()
                    rnd_val = -LOG2 * log2(-log2(rnd_val + EPS) + EPS)

                    comptime for vec_i in range(4):
                        noised_logits[4 * loop_i + vec_i] += rnd_val[vec_i]

                if N % simd_width == 0:
                    output.store[alignment=align](
                        (tok_idx, i * simd_width), noised_logits.cast[dtype]()
                    )
                else:
                    output.store[alignment=align_of[dtype]()](
                        (tok_idx, i * simd_width), noised_logits.cast[dtype]()
                    )

            # If N is not divisible by simd_width, handle remaining elements
            if N % simd_width != 0:
                var N_res = N % simd_width
                var rng_state = Random(
                    seed=seed_val * UInt64(N)
                    + UInt64(N - N_res)
                    + UInt64(tid_in_group),
                )
                if tid_in_group < N_res:
                    var input_val = input.load[invariant=False](
                        (tok_idx, (N - N_res) + tid_in_group)
                    ).cast[.float32]()
                    var noised_logit = input_val / temp_val
                    var rnd_val = rng_state.step_uniform()[0]
                    rnd_val = -LOG2 * log2(-log2(rnd_val + EPS) + EPS)
                    noised_logit += rnd_val
                    output.store(
                        (tok_idx, (N - N_res) + tid_in_group),
                        noised_logit.cast[dtype](),
                    )


# ===-----------------------------------------------------------------------===#
# Fused Gumbel-noise + argmax (single kernel, no intermediate HBM buffer)
# ===-----------------------------------------------------------------------===#
#
# Target families: NVIDIA (SM90/SM100) and AMD CDNA. One block per batch row,
# grid-strides over the vocab dimension, generates Gumbel(0,1) noise inline in
# registers (identical RNG/indexing to `apply_gumbel_noise_kernel`), feeds each
# noised logit into a per-thread `TopK_2` running max, then a block-level argmax
# reduction (`_block_reduce_topk`) writes the winning token to `out_idxs`.
#
# This fuses `apply_gumbel_noise_kernel` + the stage-1/2 argmax of
# `topk_gpu[..., max_k=1]` into a single launch, saving one full
# `[batch, vocab]` HBM round-trip (the noised-logits temp buffer the two-kernel
# path writes then reads back).
#
# Bit-identity contract: for vocab element `j` of token `b`, the noise added
# here is the SAME value the two-kernel path adds. Bit-identity holds because
# the noise for element `j` depends only on `(seed_val, N, j)` via the exact
# same SIMD-chunked RNG sequence (`Random(seed=seed_val*N + chunk_idx)` then
# `step_uniform()` per 4-lane group), independent of grid layout. The argmax
# winner is therefore identical (argmax is permutation-invariant; ties resolve
# to the lowest index in both paths via `TopK_2.insert`'s strict `>` and the
# block reduce keeping the first maximum).

comptime _GUMBEL_PARTIAL_BYTES = 16


@__name(
    t"gumbel_argmax_fused_{dtype}_{out_idx_type}_{from_probs}_{multi_block}"
    t"_{subtract}"
)
def _gumbel_argmax_fused_kernel[
    dtype: DType,
    out_idx_type: DType,
    InputLayoutType: TensorLayout,
    OutIdxLayoutType: TensorLayout,
    from_probs: Bool = False,
    multi_block: Bool = False,
    subtract: Bool = False,
    InputEngine: TensorEngine = DefaultEngine[element_width=1],
    OutIdxEngine: TensorEngine = DefaultEngine[element_width=1],
](
    input: TileTensor[dtype, InputLayoutType, ImmAnyOrigin, Engine=InputEngine],
    out_idxs: TileTensor[
        mut=True,
        out_idx_type,
        OutIdxLayoutType,
        MutAnyOrigin,
        Engine=OutIdxEngine,
    ],
    temperature: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    seed: Optional[ImmPointer[UInt64, ImmAnyOrigin]],
    blocks_per_row: Int32 = Int32(1),
    partials: Optional[MutPointer[UInt8, MutAnyOrigin]] = None,
    counters: Optional[MutPointer[Int32, MutAnyOrigin]] = None,
    sub: Optional[ImmPointer[Scalar[dtype], ImmAnyOrigin]] = None,
    fallback: Optional[ImmPointer[Scalar[DType.int64], ImmAnyOrigin]] = None,
    sub_rows: Optional[ImmPointer[Int64, ImmUnsafeUntrackedOrigin]] = None,
):
    """Fused Gumbel-noise + argmax.

    Each thread grid-strides over the vocab dimension, applies Gumbel(0,1)
    noise to its logits using the same RNG sequence as
    `apply_gumbel_noise_kernel` (bit-identical), tracks a per-thread argmax in a
    `TopK_2`, and the block reduces to the global argmax which is written to
    `out_idxs[batch_id]`.

    With `from_probs` the input rows are unnormalized probabilities instead of
    logits: each value enters the race as `ln(p) + g`, so the winner is a
    categorical draw proportional to `p`. A zero probability maps to `-inf`
    and cannot win while the row has any positive mass. Row normalization does
    not matter, because a per-row constant shifts every `ln(p)` equally.
    `temperature` is ignored in this mode.

    With `subtract` the row enters the race as `ln(max(p - q, 0)) + g` instead
    of `ln(p) + g`, where `q` is the same-shaped proposal row passed as `sub`.
    Speculative decoding recovers a rejected draft token from the residual
    `max(p - q, 0)`, and forming that residual in registers is what keeps it
    off HBM: the alternative materializes two extra `[rows, vocab]` tensors
    (the proposal mass and the residual) and reads the residual back here.
    Rows whose `fallback` entry is non-negative carry no proposal
    distribution, and subtract a one-hot at that token instead of `sub` --
    exactly the token the target rejected. `subtract` requires `from_probs`
    off and a float32 input.

    Parameters:
        dtype: Element type of the input logits.
        out_idx_type: Output index dtype.
        InputLayoutType: Layout of the `[batch, vocab]` input.
        OutIdxLayoutType: Layout of the `[batch, 1]` output indices.
        from_probs: Treat the input as unnormalized probabilities.
        multi_block: Split each input row across multiple blocks.
        subtract: Read the input as `p` and race `ln(max(p - q, 0))`.
        InputEngine: Engine of the `[batch, vocab]` input.
        OutIdxEngine: Engine of the `[batch, 1]` output indices.

    Args:
        input: Input logits `[batch, vocab]`.
        out_idxs: Output sampled indices `[batch, 1]`.
        temperature: Optional per-row temperature scaling `[batch]`.
        seed: Optional per-row random seeds `[batch]`.
        blocks_per_row: Number of blocks assigned to each row.
        partials: Cross-block partial score and index storage.
        counters: Zero-initialized per-row arrival counters.
        sub: Proposal rows `q` `[batch, vocab]`, row-major and contiguous;
            read in place and never written.
        fallback: Optional per-row drafted token ids `[batch]`; a row whose
            entry is non-negative subtracts a one-hot at that token instead
            of `sub`. Ignored unless `subtract` is set.
        sub_rows: Optional row of `sub` per row `[batch]`, for a `sub` that
            is a pool with more rows than the batch; a negative entry
            subtracts nothing. Ignored unless `subtract` is set.
    """
    # `_block_reduce_topk` caps its shared storage at WARP_SIZE on Apple while
    # this kernel launches `max_thread_block_size` threads, so the reduction
    # would not cover the block. The logits path predates that mismatch; the
    # from-probs path is new surface and refuses to build on it.
    comptime assert (
        not (from_probs or subtract) or not is_apple_gpu()
    ), "from_probs and subtract are not supported on Apple GPUs"
    comptime assert not subtract or (
        not from_probs and dtype == DType.float32
    ), "subtract requires float32 rows and replaces the from_probs transform"
    comptime assert not multi_block or (
        (from_probs or subtract) and dtype == DType.float32
    ), "multi-block Gumbel requires FP32 from-probs"

    comptime EPS = Float32(1e-20)
    comptime LOG2 = Float32(0.6931471806)
    comptime MIN_TEMP = Float32(1e-6)

    comptime simd_width = simd_width_of[dtype]()
    comptime assert (
        simd_width % 4 == 0
    ), "SIMD width must be divisible by 4 to match RNG output size."

    var N = Int(input.dim(1))
    var tid = thread_idx.x
    var block_size = block_dim.x
    var blocks_per_row_int = Int(blocks_per_row)
    var batch_id = block_idx.x
    var block_in_row = 0
    comptime if multi_block:
        batch_id = block_idx.x // blocks_per_row_int
        block_in_row = block_idx.x % blocks_per_row_int

    comptime align = align_of[SIMD[dtype, simd_width]]()

    var chunk_begin = 0
    var chunk_end = N // simd_width
    comptime if multi_block:
        var chunks_per_block = ceildiv(chunk_end, blocks_per_row_int)
        chunk_begin = block_in_row * chunks_per_block
        chunk_end = min(chunk_begin + chunks_per_block, chunk_end)

    # Per-thread running argmax over the (noised) logits.
    var partial = TopK_2[dtype, True]()

    # Without `sub_rows`, the proposal row of the residual is laid out exactly
    # like `input`: both are `[batch, vocab]` row-major, so this row's base is
    # `batch_id * N`. `sub_rows` names the row in its place.
    # A non-negative `fallback` entry marks a row with no proposal
    # distribution, which subtracts a one-hot at that token instead.
    # Only the pointer arithmetic happens here; the row is read below.
    var sub_row: Optional[ImmPointer[Scalar[dtype], ImmAnyOrigin]] = None
    comptime if subtract:
        if case .some(sub_ptr) = sub:
            sub_row = sub_ptr.unsafe_offset(batch_id * N)
    var fallback_id = -1

    with PDL():
        # `temperature`, `seed` and `fallback` are per-row tensors an earlier
        # kernel may write, so they are read past this region's entry: `with
        # PDL()` waits for the predecessor grids on entry, and a load before it
        # would race the producer on a PDL launch.
        var temp_val = Float32(1.0)
        if case .some(temperature) = temperature:
            temp_val = max(temperature.unsafe_offset(batch_id)[], MIN_TEMP)
        var seed_val = UInt64(0)
        if case .some(seed) = seed:
            seed_val = seed.unsafe_offset(batch_id)[]
        comptime if subtract:
            if case .some(fallback_ptr) = fallback:
                fallback_id = Int(fallback_ptr.unsafe_offset(batch_id)[])
            # A row table points the row at its proposal's row of a pool that
            # holds more rows than the batch; a negative entry has none, and
            # the row subtracts nothing.
            if case .some(rows) = sub_rows:
                sub_row = None
                var row = Int(rows.unsafe_offset(batch_id)[])
                if row >= 0:
                    if case .some(sub_ptr) = sub:
                        sub_row = sub_ptr.unsafe_offset(row * N)

        # Main region: process vocab in `simd_width`-sized chunks. The RNG is
        # seeded per chunk index `i` exactly as `apply_gumbel_noise_kernel`, so
        # the noise added to each element is bit-identical.
        for i in range(chunk_begin + tid, chunk_end, block_size):
            var rng_state = Random(
                seed=seed_val * UInt64(N) + UInt64(i),
            )
            var input_val: SIMD[dtype, simd_width]
            if N % simd_width == 0:
                input_val = input.load[
                    width=simd_width, alignment=align, invariant=False
                ]((batch_id, i * simd_width))
            else:
                input_val = input.load[
                    width=simd_width,
                    alignment=align_of[dtype](),
                    invariant=False,
                ]((batch_id, i * simd_width))
            var noised_logits: SIMD[.float32, simd_width]
            comptime if subtract:
                # `max(p - q, 0)` in registers: the exact value the
                # materialized residual tensor would hold, never written.
                var proposal = SIMD[.float32, simd_width](0)
                if fallback_id < 0:
                    if case .some(q_ptr) = sub_row:
                        if N % simd_width == 0:
                            proposal = q_ptr.unsafe_load[
                                width=simd_width, alignment=align
                            ](i * simd_width).cast[.float32]()
                        else:
                            proposal = q_ptr.unsafe_load[
                                width=simd_width, alignment=align_of[dtype]()
                            ](i * simd_width).cast[.float32]()
                noised_logits = LOG2 * log2(
                    rejection_residual[simd_width](
                        input_val.cast[.float32](),
                        proposal,
                        i * simd_width,
                        fallback_id,
                    )
                )
            else:
                comptime if from_probs:
                    noised_logits = LOG2 * log2(input_val.cast[.float32]())
                else:
                    noised_logits = input_val.cast[.float32]() / temp_val

            comptime for loop_i in range(simd_width // 4):
                var rnd_val = rng_state.step_uniform()
                rnd_val = -LOG2 * log2(-log2(rnd_val + EPS) + EPS)

                comptime for vec_i in range(4):
                    noised_logits[4 * loop_i + vec_i] += rnd_val[vec_i]

            # Feed each noised element into the per-thread argmax.
            comptime for lane in range(simd_width):
                partial.insert(
                    noised_logits[lane].cast[dtype](),
                    i * simd_width + lane,
                )

        # Tail region: elements not covered by a full `simd_width` chunk. Uses
        # the same per-thread seed as `apply_gumbel_noise_kernel`.
        if N % simd_width != 0 and block_in_row == blocks_per_row_int - 1:
            var N_res = N % simd_width
            var rng_state = Random(
                seed=seed_val * UInt64(N) + UInt64(N - N_res) + UInt64(tid),
            )
            if tid < N_res:
                var input_val = rebind[Float32](
                    input.load[invariant=False](
                        (batch_id, (N - N_res) + tid)
                    ).cast[.float32]()
                )
                var noised_logit: Float32
                comptime if subtract:
                    var token = N - N_res + tid
                    var proposal = Float32(0)
                    if fallback_id < 0:
                        if case .some(q_ptr) = sub_row:
                            # SAFETY: tid is within the final N_res tokens of this row.
                            proposal = q_ptr.unsafe_offset(token)[].cast[
                                .float32
                            ]()
                    noised_logit = LOG2 * log2(
                        rejection_residual[1](
                            input_val, proposal, token, fallback_id
                        )
                    )
                else:
                    comptime if from_probs:
                        noised_logit = LOG2 * log2(input_val)
                    else:
                        noised_logit = input_val / temp_val
                var rnd_val = rng_state.step_uniform()[0]
                rnd_val = -LOG2 * log2(-log2(rnd_val + EPS) + EPS)
                noised_logit += rnd_val
                partial.insert(
                    noised_logit.cast[dtype](),
                    (N - N_res) + tid,
                )

        # Block-level argmax reduction over per-thread winners.
        var total = _block_reduce_topk[ascending=True](partial)
        var out_idxs_flat = out_idxs.reshape(row_major(out_idxs.num_elements()))

        comptime if multi_block:
            @__address_space(.shared)
            var is_last_storage = Array[Bool, 1](uninitialized=True)
            var is_last = is_last_storage.unsafe_ptr()
            if tid == 0:
                var slot = batch_id * blocks_per_row_int + block_in_row
                var slot_ptr = partials.unsafe_value().unsafe_offset(
                    slot * _GUMBEL_PARTIAL_BYTES
                )
                slot_ptr.unsafe_bitcast[Float32]()[] = total.u.cast[.float32]()
                (slot_ptr.unsafe_offset(8)).unsafe_bitcast[Int64]()[] = Int64(
                    total.p
                )
                var previous = Atomic[Int32].fetch_add[ordering=.release](
                    counters.unsafe_value().unsafe_offset(batch_id), Int32(1)
                )
                is_last[] = Int(previous) + 1 == blocks_per_row_int
            barrier()

            if tid == 0 and is_last[]:
                # This acquire pairs with the release increments that publish
                # each partial.
                fence[Ordering.acquire]()
                var row_base = batch_id * blocks_per_row_int
                var first = partials.unsafe_value().unsafe_offset(
                    row_base * _GUMBEL_PARTIAL_BYTES
                )
                var best_value = first.unsafe_bitcast[Float32]()[]
                var best_index = first.unsafe_offset(8).unsafe_bitcast[
                    Int64
                ]()[]
                for block in range(1, blocks_per_row_int):
                    var slot_ptr = partials.unsafe_value().unsafe_offset(
                        (row_base + block) * _GUMBEL_PARTIAL_BYTES
                    )
                    var value = slot_ptr.unsafe_bitcast[Float32]()[]
                    var index = slot_ptr.unsafe_offset(8).unsafe_bitcast[
                        Int64
                    ]()[]
                    if value > best_value or (
                        value == best_value and index < best_index
                    ):
                        best_value = value
                        best_index = index
                out_idxs_flat.store(
                    (batch_id,), best_index.cast[out_idx_type]()
                )
        else:
            if tid == 0:
                out_idxs_flat.store(
                    (batch_id,), Int(total.p).cast[out_idx_type]()
                )


@inline(.always)
def gumbel_sampling_fused_gpu[
    dtype: DType,
    out_idx_type: DType,
    //,
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    from_probs: Bool = False,
    subtract: Bool = False,
    # `sub` and `fallback` are optional operands, so their layouts cannot come
    # from a tile argument the way `input`'s does.
    SubLayoutType: TensorLayout = Layout[
        shape_types=Coord[Int64, Int64].Ts,
        stride_types=Coord[Int64, ComptimeInt[1]].Ts,
    ],
    SubEngine: TensorEngine = DefaultEngine[element_width=1],
    FallbackLayoutType: TensorLayout = RowMajorLayout[Int64],
    FallbackEngine: TensorEngine = DefaultEngine[element_width=1],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
    SubRowsLayoutType: TensorLayout = RowMajorLayout[Int64],
    SubRowsEngine: TensorEngine = DefaultEngine[element_width=1],
    sub_rows_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
](
    ctx: DeviceContext,
    input: TileTensor[mut=False, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
    seed: Optional[
        TileTensor[.uint64, SeedLayoutType, ImmAnyOrigin, Engine=SeedEngine]
    ] = None,
    sub: Optional[
        TileTensor[dtype, SubLayoutType, ImmUnsafeAnyOrigin, Engine=SubEngine]
    ] = None,
    fallback: Optional[
        TileTensor[
            .int64,
            FallbackLayoutType,
            ImmUnsafeAnyOrigin,
            Engine=FallbackEngine,
        ]
    ] = None,
    sub_rows: Optional[
        TileTensor[
            .int64, SubRowsLayoutType, sub_rows_origin, Engine=SubRowsEngine
        ]
    ] = {},
) raises:
    """
    Fused Gumbel sampling: applies Gumbel(0,1) noise and selects the argmax in a
    single GPU kernel launch (no intermediate noised-logits HBM buffer).

    Mathematically equivalent to `gumbel_sampling_gpu` and produces bit-identical
    results for the same seed, but saves one full `[batch, vocab]` HBM
    round-trip by fusing noise generation and argmax.

    With `from_probs` the input rows are unnormalized probabilities and the
    draw is proportional to them; see `_gumbel_argmax_fused_kernel`.

    With `subtract` the draw is over `max(input - sub, 0)`, the rejection
    sampler's residual, formed in registers instead of in HBM; see
    `_gumbel_argmax_fused_kernel`.

    Args:
        ctx: Device context for GPU operations.
        input: Input logits tensor [batch, vocab_size].
        out_idxs: Output tensor for sampled indices [batch, 1].
        temperature: Optional per-token temperature scaling [batch].
        seed: Optional per-token random seeds [batch] for reproducibility.
        sub: Proposal rows `q` [batch, vocab_size]; required with
            `subtract`, which also requires `q` to be contiguous.
        fallback: Optional drafted token ids [batch]; a non-negative entry
            makes that row subtract a one-hot at the token instead of `sub`.
        sub_rows: Optional [batch] rows of `sub` each row subtracts, in place
            of its own: rows of a pool `[rows, vocab_size]` that holds more
            rows than the batch. A negative entry subtracts nothing.
    """
    # Mirrors the kernel's guard so a host caller fails at its own call site.
    comptime assert (
        not (from_probs or subtract) or not is_apple_gpu()
    ), "from_probs and subtract are not supported on Apple GPUs"

    var input_shape = input.layout.shape_coord()

    def trace_information() {imm} -> String:
        return trace_arg("input", input_shape, dtype)

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "gumbel_sampling_fused_gpu",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        var batch_size = Int(input.dim(0))
        # Speculative decoding can ask for zero rows, and a grid of 0 is not
        # a legal launch.
        if batch_size == 0:
            return

        comptime hw_info = ctx.default_device_info
        comptime block_size = hw_info.max_thread_block_size

        var temperature_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
        if case .some(temperature) = temperature:
            temperature_ptr = temperature.unsafe_ptr()
        var seed_ptr: Optional[ImmPointer[UInt64, ImmAnyOrigin]] = None
        if case .some(seed) = seed:
            seed_ptr = seed.unsafe_ptr()

        # The kernel reads the proposal row at a `vocab` stride, so `sub` must
        # be one contiguous [batch, vocab] block. The graph op only ever hands
        # over a freshly written contiguous tensor, and checking here keeps a
        # strided caller from silently reading the wrong row.
        var sub_ptr: Optional[ImmPointer[Scalar[dtype], ImmAnyOrigin]] = None
        var fallback_ptr: Optional[
            ImmPointer[Scalar[DType.int64], ImmAnyOrigin]
        ] = None
        var sub_rows_ptr: Optional[
            ImmPointer[Int64, ImmUnsafeUntrackedOrigin]
        ] = None
        comptime if subtract:
            guard case .some(sub) = sub else:
                raise Error("sub is required when subtract is set")
            if case .some(rows) = sub_rows:
                if Int(rows.num_elements()) != batch_size:
                    raise Error("sub_rows must carry one entry per row")
                if Int(sub.dim(1)) != Int(input.dim(1)):
                    raise Error("sub rows must match the input width")
                sub_rows_ptr = rows.unsafe_ptr().unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ]()
            else:
                if Int(sub.num_elements()) < batch_size * Int(input.dim(1)):
                    raise Error(
                        "sub must be a contiguous [batch, vocab] tensor"
                    )
            sub_ptr = (
                sub.unsafe_ptr().as_imm().unsafe_origin_cast[ImmAnyOrigin]()
            )
            if case .some(fb) = fallback:
                if Int(fb.num_elements()) != batch_size:
                    raise Error("fallback must carry one entry per row")
                fallback_ptr = (
                    fb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmAnyOrigin]()
                )

        comptime split_capable = (
            (from_probs or subtract) and dtype == DType.float32
        )
        # On B200 the split's extra launch and serial merge only pay off from
        # about this width; narrower rows are faster in one block.
        comptime min_split_vocab = 32768 if ctx.target.is_amd_gpu() else 131072
        comptime if split_capable:
            var vocab = Int(input.dim(1))
            var blocks_per_row = hw_info.sm_count // batch_size
            if vocab >= min_split_vocab and blocks_per_row > 1:
                var partials_buf = ctx.enqueue_create_buffer[.uint8](
                    batch_size * blocks_per_row * _GUMBEL_PARTIAL_BYTES
                )
                var counters_buf = ctx.enqueue_create_buffer[.int32](batch_size)
                ctx.enqueue_memset(counters_buf, Int32(0))
                var partials_ptr = Optional[MutPointer[UInt8, MutAnyOrigin]](
                    partials_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                )
                var counters_ptr = Optional[MutPointer[Int32, MutAnyOrigin]](
                    counters_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                )
                comptime split_kernel = _gumbel_argmax_fused_kernel[
                    dtype,
                    out_idx_type,
                    input.LayoutType,
                    out_idxs.LayoutType,
                    from_probs=from_probs,
                    multi_block=True,
                    subtract=subtract,
                    InputEngine=input.Engine,
                    OutIdxEngine=out_idxs.Engine,
                ]
                ctx.enqueue_function[split_kernel](
                    input.as_imm(),
                    out_idxs,
                    temperature_ptr,
                    seed_ptr,
                    Int32(blocks_per_row),
                    partials_ptr,
                    counters_ptr,
                    sub_ptr,
                    fallback_ptr,
                    sub_rows_ptr,
                    execution_config=pdl_launch_config(
                        grid_dim=batch_size * blocks_per_row,
                        block_dim=block_size,
                        pdl_level=PDLLevel.ON,
                    ),
                )
                _ = partials_buf^
                _ = counters_buf^
                return

        comptime kernel = _gumbel_argmax_fused_kernel[
            dtype,
            out_idx_type,
            input.LayoutType,
            out_idxs.LayoutType,
            from_probs=from_probs,
            multi_block=False,
            subtract=subtract,
            InputEngine=input.Engine,
            OutIdxEngine=out_idxs.Engine,
        ]
        ctx.enqueue_function[kernel](
            input.as_imm(),
            out_idxs,
            temperature_ptr,
            seed_ptr,
            Int32(1),
            Optional[MutPointer[UInt8, MutAnyOrigin]](None),
            Optional[MutPointer[Int32, MutAnyOrigin]](None),
            sub_ptr,
            fallback_ptr,
            sub_rows_ptr,
            execution_config=pdl_launch_config(
                grid_dim=batch_size,
                block_dim=block_size,
                pdl_level=PDLLevel.ON,
            ),
        )


@inline(.always)
def gumbel_sampling_gpu[
    dtype: DType,
    out_idx_type: DType,
    //,
    TemperatureLayoutType: TensorLayout = RowMajorLayout[Int64],
    SeedLayoutType: TensorLayout = RowMajorLayout[Int64],
    TemperatureEngine: TensorEngine = DefaultEngine[element_width=1],
    SeedEngine: TensorEngine = DefaultEngine[element_width=1],
](
    ctx: DeviceContext,
    input: TileTensor[mut=False, dtype, ...],
    out_idxs: TileTensor[mut=True, out_idx_type, ...],
    temperature: Optional[
        TileTensor[
            .float32,
            TemperatureLayoutType,
            ImmAnyOrigin,
            Engine=TemperatureEngine,
        ]
    ] = None,
    seed: Optional[
        TileTensor[.uint64, SeedLayoutType, ImmAnyOrigin, Engine=SeedEngine]
    ] = None,
) raises:
    """
    Gumbel sampling using the Gumbel-max trick for categorical distributions.

    Applies Gumbel(0,1) noise to input logits, then selects the argmax.
    This is mathematically equivalent to sampling from softmax(logits/temperature)
    but avoids expensive softmax computation.

    Args:
        ctx: Device context for GPU operations.
        input: Input logits tensor [batch, vocab_size].
        out_idxs: Output tensor for sampled indices [batch, 1].
        temperature: Optional per-token temperature scaling [batch].
        seed: Optional per-token random seeds [batch] for reproducibility.
    """

    var input_shape = input.layout.shape_coord()

    def trace_information() {imm} -> String:
        return trace_arg("input", input_shape, dtype)

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "gumbel_sampling_gpu",
        Trace[TraceLevel.OP]._get_detail_str(trace_information),
        task_id=Int(ctx.device().id),
    ):
        # create a buffer to hold the Gumbel noise applied input
        var noised_input_buf = ctx.enqueue_create_buffer[dtype](
            input.num_elements()
        )
        var noised_input = TileTensor(noised_input_buf, input.layout)

        comptime hw_info = ctx.default_device_info
        comptime gumbel_kernel = apply_gumbel_noise_kernel[
            dtype,
            noised_input.LayoutType,
            input.LayoutType,
            hw_info.sm_count,
            hw_info.max_thread_block_size,
            noised_input.Engine,
            input.Engine,
        ]

        var temperature_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]] = None
        if case .some(temperature) = temperature:
            temperature_ptr = temperature.unsafe_ptr()
        var seed_ptr: Optional[ImmPointer[UInt64, ImmAnyOrigin]] = None
        if case .some(seed) = seed:
            seed_ptr = seed.unsafe_ptr()

        ctx.enqueue_function[gumbel_kernel](
            noised_input,
            input.as_imm(),
            temperature_ptr,
            seed_ptr,
            execution_config=pdl_launch_config(
                grid_dim=hw_info.sm_count,
                block_dim=hw_info.max_thread_block_size,
                pdl_level=PDLLevel.ON,
            ),
        )

        # Extract argmax after Gumbel noise application.
        var out_vals_shape = _dynamic_shape_of(input, input.rank - 1, 1)
        var out_vals_buf = ctx.enqueue_create_buffer[dtype](
            out_vals_shape.product()
        )
        var out_vals = TileTensor(
            out_vals_buf,
            row_major(out_vals_shape),
        )

        topk_gpu[sampling=False](
            ctx,
            1,
            noised_input,
            out_vals,
            out_idxs,
        )

        _ = noised_input_buf^
        _ = out_vals_buf^
