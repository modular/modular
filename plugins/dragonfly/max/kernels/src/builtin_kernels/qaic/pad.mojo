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
"""Dragonfly `mo.pad.constant` registration.

A constant pad is data movement plus a fill. With `row_axis` the innermost
padded axis, the input is a sequence of rows that are dense in both tensors:

    inner = product of dims after row_axis (the same in input and output)
    row   = in_dim[row_axis] * inner elements

Rows that differ only in the axes from `block_axis` to `row_axis - 1` are
evenly spaced in the output, because those axes are not padded after
`block_axis` itself. Each such group is one strided 2D DMA copy. `block_axis`
is the innermost padded axis before `row_axis`, so the copy needs
`product(in_dim[:block_axis])` transfers.

The padding of axis `a` is, for every input index before `a`, one dense run
before the input slab and one after it. Those runs are written with scalar
stores.
"""

import extensibility
from std.collections import Array
from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import size_of
from extensibility import Input, Output, Tensor, TileTensorable
from layout import Coord

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
)

from ._device import DRAGONFLY
from .utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps

# Kernel arguments have a fixed size, so the per-axis values travel in arrays
# of this length.
comptime DRAGONFLY_MAX_PAD_RANK: Int = 8

comptime _DMA_THREAD: UInt32 = UInt32(dma_thread_id())


@inline(.always)
def _fill[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], _],
    count: Int,
    constant: Scalar[dtype],
    core: Int,
    num_cores: Int,
    split: Bool,
):
    """Writes `constant` to `count` elements, or to this core's share."""
    var first = 0
    var end = count
    if split:
        var per_core = ceildiv(count, num_cores)
        first = min(core * per_core, count)
        end = min(first + per_core, count)
    for i in range(first, end):
        dst.unsafe_offset(i)[] = constant


def pad_constant_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    dst: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    src: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    constant: Scalar[dtype],
    in_dims: Array[UInt32, DRAGONFLY_MAX_PAD_RANK],
    out_strides: Array[UInt32, DRAGONFLY_MAX_PAD_RANK],
    before: Array[UInt32, DRAGONFLY_MAX_PAD_RANK],
    after: Array[UInt32, DRAGONFLY_MAX_PAD_RANK],
    row_axis: Int,
    block_axis: Int,
    copy_blocks: Int,
):
    var thread_id = UInt32(npu_thread_idx())
    if thread_id != _DMA_THREAD:
        return
    var core = Int(npu_core_idx())
    comptime esize = size_of[dtype]()

    # Cores write disjoint parts of the output, so no barrier is needed.
    var handle: UInt32 = 0
    var submitted = False
    var row_elems = Int(in_dims[row_axis]) * Int(out_strides[row_axis])
    if copy_blocks > 0 and row_elems > 0:
        var height = 1
        var base = 0
        for axis in range(block_axis, row_axis + 1):
            if axis < row_axis:
                height *= Int(in_dims[axis])
            base += Int(before[axis]) * Int(out_strides[axis])
        var dst_stride = row_elems
        if row_axis > 0:
            dst_stride = Int(out_strides[row_axis - 1])

        # Share the blocks between the cores when there are enough of them,
        # and the rows of each block otherwise.
        var first_block = 0
        var end_block = copy_blocks
        var first_row = 0
        var end_row = height
        if copy_blocks >= num_cores:
            var per_core = ceildiv(copy_blocks, num_cores)
            first_block = min(core * per_core, copy_blocks)
            end_block = min(first_block + per_core, copy_blocks)
        else:
            var per_core = ceildiv(height, num_cores)
            first_row = min(core * per_core, height)
            end_row = min(first_row + per_core, height)

        var rows = end_row - first_row
        if rows > 0:
            var src_b = src.unsafe_bitcast[UInt8]()
            var dst_b = dst.unsafe_bitcast[UInt8]()
            for block in range(first_block, end_block):
                var dst_off = base + first_row * dst_stride
                var rem = block
                for i in range(block_axis):
                    var axis = block_axis - 1 - i
                    var dim = Int(in_dims[axis])
                    dst_off += (rem % dim + Int(before[axis])) * Int(
                        out_strides[axis]
                    )
                    rem //= dim
                var src_off = (block * height + first_row) * row_elems
                handle = DMAOps.submit_2d_region(
                    thread_id,
                    src_b.unsafe_offset(src_off * esize),
                    dst_b.unsafe_offset(dst_off * esize),
                    UInt32(rows),
                    UInt32(row_elems * esize),
                    UInt32(dst_stride * esize),
                    UInt32(row_elems * esize),
                    block + 1 == end_block,
                    end_block - first_block > 1,
                    0,
                )
                submitted = True

    # `runs` is the number of input indices before `axis`.
    var runs = 1
    for axis in range(row_axis + 1):
        var stride = Int(out_strides[axis])
        var before_elems = Int(before[axis]) * stride
        var after_elems = Int(after[axis]) * stride
        if before_elems + after_elems > 0:
            var after_off = before_elems + Int(in_dims[axis]) * stride
            var split = runs < num_cores
            var first_run = 0
            var end_run = runs
            if not split:
                var per_core = ceildiv(runs, num_cores)
                first_run = min(core * per_core, runs)
                end_run = min(first_run + per_core, runs)
            for run in range(first_run, end_run):
                var off = 0
                var rem = run
                for i in range(axis):
                    var outer = axis - 1 - i
                    var dim = Int(in_dims[outer])
                    off += (rem % dim + Int(before[outer])) * Int(
                        out_strides[outer]
                    )
                    rem //= dim
                _fill(
                    dst.unsafe_offset(off),
                    before_elems,
                    constant,
                    core,
                    num_cores,
                    split,
                )
                _fill(
                    dst.unsafe_offset(off + after_off),
                    after_elems,
                    constant,
                    core,
                    num_cores,
                    split,
                )
        runs *= Int(in_dims[axis])

    if submitted:
        _ = DMAOps.wait(handle)


def pad_constant[
    dtype: DType,
    rank: Int,
    //,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    dst: MutPointer[Scalar[dtype], _],
    src: ImmPointer[Scalar[dtype], _],
    in_shape: Array[Int, rank],
    before: Array[Int, rank],
    after: Array[Int, rank],
    constant: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    """Pads a dense tensor with `constant` on a Dragonfly device.

    Args:
        dst: The output, dense, with shape `before + in_shape + after`.
        src: The input, dense, with shape `in_shape`.
        in_shape: The input shape.
        before: The elements to add before each axis.
        after: The elements to add after each axis.
        constant: The fill value.
        ctx: The device context.

    Raises:
        If a padding is negative or the output is too large for the kernel's
        32-bit offsets.
    """
    comptime assert rank >= 1, "mo.pad.constant on Dragonfly: rank must be >= 1"
    comptime assert (
        rank <= DRAGONFLY_MAX_PAD_RANK
    ), "mo.pad.constant on Dragonfly: rank is too large"

    var in_dims = Array[UInt32, DRAGONFLY_MAX_PAD_RANK](fill=UInt32(1))
    var out_strides = Array[UInt32, DRAGONFLY_MAX_PAD_RANK](fill=UInt32(1))
    var before_u = Array[UInt32, DRAGONFLY_MAX_PAD_RANK](fill=UInt32(0))
    var after_u = Array[UInt32, DRAGONFLY_MAX_PAD_RANK](fill=UInt32(0))

    var in_elems = 1
    var out_elems = 1
    var row_axis = 0
    for i in range(rank):
        var axis = rank - 1 - i
        if before[axis] < 0 or after[axis] < 0 or in_shape[axis] < 0:
            raise Error(
                "mo.pad.constant on Dragonfly: paddings must be nonnegative"
            )
        in_dims[axis] = UInt32(in_shape[axis])
        out_strides[axis] = UInt32(out_elems)
        before_u[axis] = UInt32(before[axis])
        after_u[axis] = UInt32(after[axis])
        in_elems *= in_shape[axis]
        out_elems *= before[axis] + in_shape[axis] + after[axis]
        if row_axis == 0 and before[axis] + after[axis] > 0:
            row_axis = axis
        if out_elems * size_of[dtype]() > Int(UInt32.max) // 2:
            raise Error("mo.pad.constant on Dragonfly: output is too large")
    if out_elems == 0:
        return

    var block_axis = 0
    for axis in range(row_axis):
        if before[axis] + after[axis] > 0:
            block_axis = axis
    var copy_blocks = 0
    if in_elems > 0:
        copy_blocks = 1
        for axis in range(block_axis):
            copy_blocks *= in_shape[axis]

    # An empty input has no mapped buffer, and every pointer argument must be
    # mapped even when the kernel reads nothing from it.
    var mapped_src = src.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    if in_elems == 0:
        mapped_src = dst.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()

    comptime func = pad_constant_kernel[dtype=dtype, num_cores=num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        dst.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        mapped_src,
        constant,
        in_dims,
        out_strides,
        before_u,
        after_u,
        row_axis,
        block_axis,
        copy_blocks,
    )


@extensibility.register("mo.pad.constant", DRAGONFLY)
struct PadConstant:
    """Registers `mo.pad.constant` for Dragonfly."""

    @staticmethod
    def execute[
        dtype: DType,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        padding: Some[Input & Tensor],
        constant: Scalar[dtype],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(padding), TileTensorable)
        comptime rank = type_of(output).rank
        comptime assert type_of(output).dtype == dtype
        comptime assert type_of(input).dtype == dtype
        comptime assert type_of(input).rank == rank
        comptime assert type_of(padding).rank == 1
        comptime assert type_of(padding).dtype.is_integral()

        if Int(padding.shape()[0].value()) != 2 * rank:
            raise Error(
                "mo.pad.constant on Dragonfly: expected two paddings for each"
                " axis"
            )

        var padding_tile = padding.to_tile_tensor()
        var in_shape = Array[Int, rank](fill=0)
        var before = Array[Int, rank](fill=0)
        var after = Array[Int, rank](fill=0)
        comptime for axis in range(rank):
            in_shape[axis] = Int(input.shape()[axis].value())
            before[axis] = Int(padding_tile.load[width=1](Coord(2 * axis)))
            after[axis] = Int(padding_tile.load[width=1](Coord(2 * axis + 1)))
            if (
                Int(output.shape()[axis].value())
                != before[axis] + in_shape[axis] + after[axis]
            ):
                raise Error(
                    "mo.pad.constant on Dragonfly: output shape does not match"
                    " the paddings"
                )

        pad_constant(
            output.to_tile_tensor[dtype]().unsafe_ptr(),
            input.to_tile_tensor[dtype]().unsafe_ptr(),
            in_shape,
            before,
            after,
            constant,
            ctx,
        )
