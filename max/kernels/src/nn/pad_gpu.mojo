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
"""Implements GPU-specific tensor padding kernels with constant, reflect, and repeat (edge-fill) strategies."""

from std.algorithm.functional import vectorize
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    pdl_launch_config,
)
from layout import (
    Coord,
    TensorEngine,
    TensorLayout,
    TileTensor,
)
from layout.coord import DynamicCoord
from layout.layout import Layout
from std.math import align_down, ceildiv
from std.sys.info import align_of
from std.collections import Array
from std.utils import StaticTuple
from nn.pad import _pad_reflect_repeat_src_index


def _fill_strides[
    rank: Int,
](shape: Coord, mut strides: Array[Int, rank]):
    """
    Fill `strides`, which will be an array of strides indexed by axis, assuming
    `shape` describes a contiguous buffer.

    Note that `shape` is only used for querying its dimensions.
    """
    comptime assert rank > 0
    strides[rank - 1] = 1

    comptime for idx in range(rank - 1):
        comptime axis = rank - idx - 2
        var next_axis_stride = strides[axis + 1]
        var next_axis_dim = Int(shape[axis + 1])
        var curr_axis_stride = next_axis_stride * next_axis_dim
        strides[axis] = curr_axis_stride


@inline(.always)
def _vectorized_copy_row[
    dtype: DType,
    simd_width: Int,
](
    input_ptr: ImmPointer[Scalar[dtype], _],
    output_ptr: MutPointer[Scalar[dtype], _],
    row_length: Int,
    threads_per_row: Int,
):
    """Cooperatively copy a row with coalesced, vectorize-unrolled strided
    access and aligned loads/stores.

    Each thread handles every `threads_per_row`-th SIMD block so that threads
    in the same warp touch adjacent blocks each iteration, preserving GPU
    memory coalescing.  `vectorize` drives the per-thread block loop, giving
    automatic remainder handling and instruction-level-parallelism via
    unrolling.  When both pointers satisfy the SIMD alignment requirement,
    aligned loads/stores are emitted for more efficient memory transactions.
    """
    var tid = thread_idx.x % threads_per_row

    var scaled = align_down(row_length, simd_width)
    var stride = threads_per_row * simd_width
    var my_start = tid * simd_width

    # Number of SIMD blocks this thread is responsible for.
    var num_blocks = (
        ceildiv(scaled - my_start, stride) if my_start < scaled else 0
    )

    comptime alignment = align_of[SIMD[dtype, simd_width]]()
    var src_aligned = input_ptr.is_aligned_to[.of_bytes[alignment]()]()
    var dst_aligned = output_ptr.is_aligned_to[.of_bytes[alignment]()]()

    if src_aligned and dst_aligned:

        def _copy_aligned[n: Int](blk: Int) {input_ptr, output_ptr, mut}:
            for j in range(n):
                var off = my_start + (blk + j) * stride
                output_ptr.unsafe_store[width=simd_width, alignment=alignment](
                    off,
                    input_ptr.unsafe_load[
                        width=simd_width, alignment=alignment
                    ](off),
                )

        vectorize[simd_width](num_blocks, _copy_aligned)
    else:

        def _copy[n: Int](blk: Int) {input_ptr, output_ptr, mut}:
            for j in range(n):
                var off = my_start + (blk + j) * stride
                output_ptr.unsafe_store(
                    off, input_ptr.unsafe_load[width=simd_width](off)
                )

        vectorize[simd_width](num_blocks, _copy)

    # Scalar remainder for tail elements.
    for i in range(scaled + tid, row_length, threads_per_row):
        output_ptr.unsafe_offset(i)[] = input_ptr.unsafe_offset(i)[]


@__name(t"padded_copy_{dtype}_w{simd_width}")
def padded_copy_kernel[
    InputLayoutType: TensorLayout,
    input_origin: ImmOrigin,
    OutputLayoutType: TensorLayout,
    output_origin: MutOrigin,
    dtype: DType,
    simd_width: Int,
    InputEngine: TensorEngine,
    OutputEngine: TensorEngine,
](
    input_tensor: TileTensor[
        dtype, InputLayoutType, input_origin, Engine=InputEngine
    ],
    output_tensor: TileTensor[
        dtype, OutputLayoutType, output_origin, Engine=OutputEngine
    ],
    rows_per_sm: Int32,
    total_rows: Int32,
    row_length: Int32,
):
    var _rows_per_sm = Int(rows_per_sm)
    var _total_rows = Int(total_rows)
    var _row_length = Int(row_length)
    var start_row = block_idx.x * _rows_per_sm
    var threads_per_row = block_dim.x

    var rows_per_iter = block_dim.y
    var end_row = min(start_row + _rows_per_sm, _total_rows)

    start_row += thread_idx.y

    with PDL():
        for row in range(start_row, end_row, rows_per_iter):
            var coord = input_tensor.layout.idx2crd(row * _row_length)
            var output_offset = Int(output_tensor.layout(coord))
            var input_offset = row * _row_length

            var output_ptr = output_tensor.unsafe_ptr().unsafe_offset(
                output_offset
            )
            var input_ptr = input_tensor.unsafe_ptr().unsafe_offset(
                input_offset
            )

            _vectorized_copy_row[dtype, simd_width](
                input_ptr,
                output_ptr,
                _row_length,
                threads_per_row,
            )


def _pad_constant_impl[
    dtype: DType,
    simd_width: Int = 4,
    max_threads: Int = 256,
    threads_per_row: Int = 16,
](
    input_tensor: TileTensor[mut=False, dtype, address_space=.generic, ...],
    output_tensor: TileTensor[mut=True, dtype, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    # Zero-element input (e.g. a ``(B, C, 0, 0)`` tensor padded out to
    # ``(B, C, 1, 1)`` in a diffusion VAE encoder for the text-to-image
    # placeholder): nothing to copy.  The caller -- ``pad_constant`` --
    # has already filled the output buffer with the constant value via
    # ``enqueue_fill`` before reaching this function, which is exactly
    # the correct output (every position is "padded" because there's no
    # input region to copy from).  Without this guard the kernel would
    # divide by zero computing ``total_rows = num_elements // row_length``
    # and launch with ``grid_dim=(0)`` which is undefined.
    if input_tensor.num_elements() == 0:
        return

    var row_length = Int(input_tensor.dim(input_tensor.rank - 1))
    var total_rows = input_tensor.num_elements() // row_length

    comptime assert threads_per_row > 0 and max_threads % threads_per_row == 0

    var sm_count = ctx.device().multiprocessor_count()

    var linear_block_count: Int

    var rows_per_block: Int

    if sm_count > total_rows:
        linear_block_count = total_rows
        rows_per_block = 1
    else:
        linear_block_count = sm_count
        rows_per_block = ceildiv(total_rows, sm_count)

    comptime block_rows = max_threads // threads_per_row
    comptime kernel = padded_copy_kernel[
        input_origin=ImmOrigin(input_tensor.origin),
        InputLayoutType=input_tensor.LayoutType,
        output_origin=output_tensor.origin,
        OutputLayoutType=output_tensor.LayoutType,
        dtype=dtype,
        simd_width=simd_width,
        InputEngine=type_of(input_tensor.as_imm()).Engine,
        OutputEngine=output_tensor.Engine,
    ]

    ctx.enqueue_function[kernel](
        input_tensor.as_imm(),
        output_tensor,
        Int32(rows_per_block),
        Int32(total_rows),
        Int32(row_length),
        execution_config=pdl_launch_config(
            grid_dim=(linear_block_count),
            block_dim=(threads_per_row, block_rows),
            pdl_level=PDLLevel.ON,
        ),
    )


def pad_constant[
    dtype: DType, padding_type: DType
](
    output: MutPointer[Scalar[dtype], _],
    output_shape: Coord,
    input: ImmPointer[Scalar[dtype], _],
    input_shape: Coord,
    paddings: ImmPointer[Scalar[padding_type], _],
    constant: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    """
    Fill `output` with values from `input`, and edges padded with `constant`
    based on `paddings`.

    Args:
        output: The output buffer.
        output_shape: The output shape.
        input: The input buffer.
        input_shape: The input shape.
        paddings: Ordered (before, after) padding sizes for each axis.
        constant: The constant to pad output with.
        ctx: Device context for participating GPU.

    Example:
        ```mojo
        var input_shape = (X, Y, Z)
        var paddings = [x0, x1, y0, y1, z0, z1]

        out[x, y, z] =
          input[x - x0, y - y0, z - z0] if x ∈ [x0, x0 + X] &&
                                           y ∈ [y0, y0 + Y] &&
                                           z ∈ [z0, z0 + Z]
          else constant
        ```
    """

    var input_strides = Array[Int, input_shape.rank]()
    _fill_strides[input_shape.rank](input_shape, input_strides)

    var input_tensor = TileTensor(
        input,
        Layout(input_shape, Coord(input_strides)),
    )
    pad_constant[dtype, padding_type](
        output, output_shape, input_tensor, paddings, constant, ctx
    )


def pad_constant[
    dtype: DType, padding_type: DType
](
    output: MutPointer[Scalar[dtype], _],
    output_shape: Coord,
    input: TileTensor[mut=False, dtype, address_space=.generic, ...],
    paddings: ImmPointer[Scalar[padding_type], _],
    constant: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    """
    Fill `output` with values from `input`, and edges padded with `constant`
    based on `paddings`.

    Args:
        output: The output buffer.
        output_shape: The output shape.
        input: The input tensor, copied with its own layout.
        paddings: Ordered (before, after) padding sizes for each axis.
        constant: The constant to pad output with.
        ctx: Device context for participating GPU.
    """

    comptime rank = output_shape.rank
    var input_shape = input.layout.shape_coord()
    comptime assert (
        input_shape.rank == rank
    ), "input and output shapes must have the same rank"
    var output_strides = Array[Int, rank]()

    var output_size: Int = 1

    comptime for i in range(rank):
        output_size *= Int(output_shape[i])

    var output_buffer = DeviceBuffer[dtype](
        ctx, output, output_size, owning=False
    )
    output_buffer.enqueue_fill(constant)

    _fill_strides[rank](output_shape, output_strides)

    var pre_pad_offset = 0

    for i in range(rank):
        pre_pad_offset += (
            Int(paddings.unsafe_offset(2 * i)[]) * output_strides[i]
        )

    var adjusted_output_ptr = output.unsafe_offset(pre_pad_offset)

    var output_tensor = TileTensor(
        adjusted_output_ptr,
        Layout(input_shape, Coord(output_strides)),
    )

    _pad_constant_impl[dtype](
        input,
        output_tensor,
        ctx,
    )


def get_padding_output_shape(
    input_shape: Coord,
    paddings: TileTensor[mut=False, .int, ...],
) -> DynamicCoord[.int, input_shape.rank]:
    """Computes the output shape produced by padding `input_shape` with the
    before/after amounts given in `paddings`.

    `paddings` is a flat one-dimensional tensor of length `2 * rank` ordered
    as `(before_axis0, after_axis0, before_axis1, after_axis1, ...)`, and the
    returned shape has each axis `i` set to `before[i] + input_shape[i] +
    after[i]`.

    Args:
        input_shape: Shape of the tensor before padding.
        paddings: Flat `(before, after)` padding sizes for each axis.

    Returns:
        The padded output shape with the same rank as `input_shape`.
    """
    comptime rank = input_shape.rank
    comptime assert (
        paddings.flat_rank == 1 and paddings.static_shape[0] == 2 * rank
    )
    var output_shape = DynamicCoord[.int, rank]()
    comptime for i in range(rank):
        var before = paddings[2 * i]
        var after = paddings[2 * i + 1]
        output_shape.replace_dynamic[i](
            Int(before) + Int(input_shape[i]) + Int(after)
        )
    return output_shape


comptime _pad_src_index = _pad_reflect_repeat_src_index


@__name(t"padded_{mode}_{dtype}")
def padded_index_mode_kernel[
    mode: StaticString,
    InputLayoutType: TensorLayout,
    input_origin: ImmOrigin,
    OutputLayoutType: TensorLayout,
    output_origin: MutOrigin,
    dtype: DType,
    rank: Int,
    InputEngine: TensorEngine,
    OutputEngine: TensorEngine,
](
    input_tensor: TileTensor[
        dtype, InputLayoutType, input_origin, Engine=InputEngine
    ],
    output_tensor: TileTensor[
        dtype, OutputLayoutType, output_origin, Engine=OutputEngine
    ],
    pre_pads: StaticTuple[Int32, rank],
    rows_per_sm: Int32,
    total_rows: Int32,
    row_length: Int32,
):
    """GPU kernel shared by the reflect and edge (repeat) pad modes.

    Rows of the output are split across SMs and the last axis across
    threads. Axes `0..rank-2` of the source coordinate are computed once
    per row via the shared `_pad_src_index` mapping; the last axis is
    mapped per element.
    """
    var _rows_per_sm = Int(rows_per_sm)
    var _total_rows = Int(total_rows)
    var _row_length = Int(row_length)
    var start_row = block_idx.x * _rows_per_sm
    var threads_per_row = block_dim.x

    var rows_per_iter = block_dim.y
    var end_row = min(start_row + _rows_per_sm, _total_rows)

    start_row += thread_idx.y

    with PDL():
        for row in range(start_row, end_row, rows_per_iter):
            # `idx2crd` yields an all-dynamic coordinate, so the last axis can be
            # rewritten in place per element below.
            var out_coord = output_tensor.layout.idx2crd(row * _row_length)

            # Compute the source coordinate for axes 0..rank-2 via the shared
            # index map. The last axis is handled per-element below.
            var src_idx = DynamicCoord[.int, rank]()
            comptime for axis in range(output_tensor.rank - 1):
                var in_len = Int(input_tensor.dim[axis]())
                src_idx.replace_dynamic[axis](
                    _pad_src_index[mode](
                        Int(out_coord[axis]), in_len, Int(pre_pads[axis])
                    )
                )

            var in_last = Int(input_tensor.dim[output_tensor.rank - 1]())
            var pre_last = Int(pre_pads[output_tensor.rank - 1])

            var tid = thread_idx.x % threads_per_row
            for j in range(tid, _row_length, threads_per_row):
                src_idx.replace_dynamic[rank - 1](
                    _pad_src_index[mode](j, in_last, pre_last)
                )
                out_coord.replace_dynamic[rank - 1](Int64(j))
                output_tensor.store(
                    out_coord,
                    input_tensor.load[invariant=False](src_idx),
                )


def _pad_index_mode_impl[
    mode: StaticString,
    dtype: DType,
    //,
    padding_type: DType,
    max_threads: Int = 256,
    threads_per_row: Int = 16,
](
    output: MutPointer[Scalar[dtype], _],
    output_shape: Coord,
    input: ImmPointer[Scalar[dtype], _],
    input_shape: Coord,
    paddings: ImmPointer[Scalar[padding_type], _],
    ctx: DeviceContext,
) raises:
    """Launch `padded_index_mode_kernel` for the given pad `mode`.

    Host-side setup (row-major strides, per-axis pre-pads, tensor views) and
    the launch geometry (rows split across SMs, `threads_per_row` lanes
    handling the last axis) are shared by every mode.
    """
    comptime rank = output_shape.rank
    comptime assert (
        input_shape.rank == rank
    ), "input and output shapes must have the same rank"
    var input_strides = Array[Int, input_shape.rank]()
    var output_strides = Array[Int, output_shape.rank]()

    _fill_strides[input_shape.rank](input_shape, input_strides)
    _fill_strides[output_shape.rank](output_shape, output_strides)

    var pre_pads = StaticTuple[Int32, rank](fill=0)
    for axis in range(rank):
        pre_pads[axis] = Int32(paddings.unsafe_offset(2 * axis)[])

    var input_tensor = TileTensor(
        input,
        Layout(input_shape, Coord(input_strides)),
    )
    var output_tensor = TileTensor(
        output,
        Layout(output_shape, Coord(output_strides)),
    )

    # Zero-element input: nothing to reflect or repeat. The output is left
    # as-is, which matches the CPU implementation (which also has no defined
    # behavior for an empty input).
    if input_tensor.num_elements() == 0:
        return

    var row_length = Int(output_tensor.dim(output_tensor.rank - 1))
    var total_rows = output_tensor.num_elements() // row_length

    comptime assert threads_per_row > 0 and max_threads % threads_per_row == 0

    var sm_count = ctx.device().multiprocessor_count()

    var linear_block_count: Int
    var rows_per_block: Int

    if sm_count > total_rows:
        linear_block_count = total_rows
        rows_per_block = 1
    else:
        linear_block_count = sm_count
        rows_per_block = ceildiv(total_rows, sm_count)

    comptime block_rows = max_threads // threads_per_row
    comptime kernel = padded_index_mode_kernel[
        mode=mode,
        input_origin=ImmOrigin(input_tensor.origin),
        InputLayoutType=input_tensor.LayoutType,
        output_origin=output_tensor.origin,
        OutputLayoutType=output_tensor.LayoutType,
        dtype=dtype,
        rank=rank,
        InputEngine=type_of(input_tensor.as_imm()).Engine,
        OutputEngine=output_tensor.Engine,
    ]

    ctx.enqueue_function[kernel](
        input_tensor.as_imm(),
        output_tensor,
        pre_pads,
        Int32(rows_per_block),
        Int32(total_rows),
        Int32(row_length),
        execution_config=pdl_launch_config(
            grid_dim=(linear_block_count),
            block_dim=(threads_per_row, block_rows),
            pdl_level=PDLLevel.ON,
        ),
    )


def pad_reflect[
    dtype: DType, padding_type: DType
](
    output: MutPointer[Scalar[dtype], _],
    output_shape: Coord,
    input: ImmPointer[Scalar[dtype], _],
    input_shape: Coord,
    paddings: ImmPointer[Scalar[padding_type], _],
    ctx: DeviceContext,
) raises:
    """
    Fill `output` with values from `input`, and edges padded with reflected
    values from the unpadded region.

    Args:
        output: The output buffer.
        output_shape: The output shape.
        input: The input buffer.
        input_shape: The input shape.
        paddings: Ordered (before, after) padding sizes for each axis.
        ctx: Device context for participating GPU.

    Example:
        ```mojo
        var input_shape = (X, Y, Z)
        var paddings = [x0, x1, y0, y1, z0, z1]

        out[x, y, z] =
          input[reflect(x - x0), reflect(y - y0), reflect(z - z0)]
        ```
    """
    _pad_index_mode_impl[
        mode="reflect", dtype=dtype, padding_type=padding_type
    ](
        output,
        output_shape,
        input,
        input_shape,
        paddings,
        ctx,
    )


def pad_repeat[
    dtype: DType, padding_type: DType
](
    output: MutPointer[Scalar[dtype], _],
    output_shape: Coord,
    input: ImmPointer[Scalar[dtype], _],
    input_shape: Coord,
    paddings: ImmPointer[Scalar[padding_type], _],
    ctx: DeviceContext,
) raises:
    """
    Fill `output` with values from `input`, and edges padded with the
    boundary values from the unpadded region.

    Args:
        output: The output buffer.
        output_shape: The output shape.
        input: The input buffer.
        input_shape: The input shape.
        paddings: Ordered (before, after) padding sizes for each axis.
        ctx: Device context for participating GPU.

    Example:
        ```mojo
        var input_shape = (X, Y, Z)
        var paddings = [x0, x1, y0, y1, z0, z1]

        out[x, y, z] =
          input[clamp(x - x0), clamp(y - y0), clamp(z - z0)]
        ```
    """
    _pad_index_mode_impl[mode="repeat", dtype=dtype, padding_type=padding_type](
        output,
        output_shape,
        input,
        input_shape,
        paddings,
        ctx,
    )
