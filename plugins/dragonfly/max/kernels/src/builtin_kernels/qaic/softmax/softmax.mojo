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

from qaic_max import NPUExecutionConfiguration

from qaic_std.qshim import (
    QShimThreadSyncStruct,
    qshim_sync_threads,
    qshim_create_thread_sync_point,
    qshim_get_thread_id,
    QShimUdmaDescCommonAttrs,
    qshim_linear_udma_submit,
    qshim_udma_wait,
)
from qaic_std.vtcm import VTCMAllocator

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_std.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    hvx_mask,
    num_hvx_threads,
    dma_thread_id,
)

from layout import TileTensor, TensorLayout

from max.gpu.host import DeviceContext, DeviceBuffer

from .._device import DRAGONFLY
from .only_softmax import (
    OnlineSoftmax,
    Softmax3Pass,
    get_unroll_factor,
    min_or_neg_inf,
    reduce_add,
    reduce_max,
)
from qaic_max.sync import sync_threads
from ..utils import DoubleBufferState, DRAGONFLY_NUM_CORES
from qaic_std.dma import DMAOps
from std.math import align_up
from std.sys import size_of, simd_width_of

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

comptime NUM_NSPS: UInt32 = UInt32(DRAGONFLY_NUM_CORES)
comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


@inline(.always)
def _softmax[
    dtype: DType, unroll: Int = get_unroll_factor[dtype]()
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rows: Int,
    col_size: Int,
    thread_id: UInt32,
):
    comptime nelts = simd_width_of[dtype, target=default_qaic_accelerator()]()

    var chunk = (col_size + Int(NUM_COMPUTE_THREADS) - 1) // Int(
        NUM_COMPUTE_THREADS
    )
    var start = Int(thread_id) * chunk
    var end = start + chunk

    if end > col_size:
        end = col_size

    var chunk_size = end - start
    var has_work = chunk_size > 0

    # One Softmax3Pass instance per thread;
    var sm = Softmax3Pass[dtype, unroll, partial=True](
        chunk_size if has_work else 1
    )

    # Sync only across the HVX compute threads; DMA thread excluded.
    var local_sync = qshim_create_thread_sync_point[Int32(hvx_mask())]()

    var max_scratch = scratch
    var sum_scratch = scratch.unsafe_offset(Int(NUM_COMPUTE_THREADS) * nelts)

    for i in range(rows):
        var row_in = input.unsafe_offset(i * col_size).unsafe_offset(start)
        var row_out = output.unsafe_offset(i * col_size).unsafe_offset(start)

        # Pass 1: per-thread partial max
        var partial_max = SIMD[dtype, nelts](min_or_neg_inf[dtype]())
        if has_work:
            partial_max = sm.pass1(row_in)

        max_scratch.unsafe_store[width=nelts](
            Int(thread_id) * nelts, partial_max
        )
        _ = qshim_sync_threads(UInt32(thread_id), local_sync)

        var combined_max = max_scratch.unsafe_load[width=nelts](0)
        comptime for t in range(1, Int(NUM_COMPUTE_THREADS)):
            combined_max = max(
                combined_max,
                max_scratch.unsafe_load[width=nelts](t * nelts),
            )
        var global_max_vec = SIMD[dtype, nelts](reduce_max(combined_max))

        # Pass 2: per thread exp + partial sum (writes exp to output)
        var partial_sum = SIMD[dtype, nelts](0)
        if has_work:
            partial_sum = sm.pass2(row_out, row_in, global_max_vec)

        sum_scratch.unsafe_store[width=nelts](
            Int(thread_id) * nelts, partial_sum
        )
        _ = qshim_sync_threads(UInt32(thread_id), local_sync)

        var combined_sum = sum_scratch.unsafe_load[width=nelts](0)
        comptime for t in range(1, Int(NUM_COMPUTE_THREADS)):
            combined_sum += sum_scratch.unsafe_load[width=nelts](t * nelts)
        var global_sum = reduce_add(combined_sum)[0]

        # Pass 3: per thread normalize
        # Skip when sum == 0 (whole row was -inf)
        if has_work and global_sum != Scalar[dtype](0):
            sm.pass3(row_out, global_sum)


@inline(.always)
def _softmax[
    dtype: DType, unroll: Int = get_unroll_factor[dtype]()
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    thread_id: UInt32,
):
    comptime SoftmaxKernel = Softmax3Pass[dtype, unroll]

    var thread_remainder = num_rows % Int(NUM_COMPUTE_THREADS)
    var rows_per_thread = num_rows // Int(NUM_COMPUTE_THREADS)

    var start_row: Int
    var end_row: Int

    if Int(thread_id) < thread_remainder:
        start_row = Int(thread_id) * (rows_per_thread + 1)
        end_row = start_row + rows_per_thread + 1
    else:
        start_row = (
            thread_remainder * (rows_per_thread + 1)
            + (Int(thread_id) - thread_remainder) * rows_per_thread
        )
        end_row = start_row + rows_per_thread

    var kernel = SoftmaxKernel(length)

    for i in range(start_row, end_row):
        kernel(
            output.unsafe_offset(i * length), (input.unsafe_offset(i * length))
        )


@inline(.always)
def compute_softmax[
    dtype: DType, unroll: Int = get_unroll_factor[dtype]()
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rows: Int,
    col_size: Int,
    thread_id: UInt32,
):
    if rows > Int(NUM_COMPUTE_THREADS):
        return _softmax[dtype, unroll](output, input, rows, col_size, thread_id)

    return _softmax[dtype, unroll](
        output, input, scratch, rows, col_size, thread_id
    )


def softmax_impl[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    # NSP row partitioning remainder spread one per core across first cores.
    var remainder = num_rows % num_cores
    var rows_per_core = num_rows // num_cores

    var rows_this_core: Int
    var start_row: Int

    if core_id < remainder:
        rows_this_core = rows_per_core + 1
        start_row = core_id * (rows_per_core + 1)
    else:
        rows_this_core = rows_per_core
        start_row = (
            remainder * (rows_per_core + 1)
            + (core_id - remainder) * rows_per_core
        )

    if rows_this_core <= 0:
        return

    var input_ddr = input_device_ddr.unsafe_offset(start_row * length)
    var output_ddr = output_device_ddr.unsafe_offset(start_row * length)

    # VTCM layout: [ scratch | out0 | in0 | out1 | in1 ]
    comptime nelts = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime scratch_elems = 2 * Int(NUM_COMPUTE_THREADS) * nelts

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var row_bytes = UInt32(length) * UInt32(elem_size)

    # Scratch sits at the front of VTCM; tile buffers follow.
    var scratch_ptr = vtcm.alloc(scratch_elems)
    var tile_region_bytes = UInt32(vtcm.remaining())

    assert (
        row_bytes <= tile_region_bytes // 4
    ), "row too wide for available VTCM"

    var max_rows_per_tile = max(1, Int(tile_region_bytes / (4 * row_bytes)))
    if max_rows_per_tile > rows_this_core:
        max_rows_per_tile = rows_this_core

    var tile_bytes = UInt32(max_rows_per_tile) * row_bytes
    var tile_elems = max_rows_per_tile * length

    var num_tiles = (
        rows_this_core + max_rows_per_tile - 1
    ) // max_rows_per_tile
    var last_tile_rows = rows_this_core - max_rows_per_tile * (num_tiles - 1)
    var last_tile_bytes = UInt32(last_tile_rows) * row_bytes

    var tiles_base = vtcm.alloc(4 * tile_elems)

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var in_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = tiles_base
    in_buf[0] = out_buf[0].unsafe_offset(tile_elems)
    out_buf[1] = in_buf[0].unsafe_offset(tile_elems)
    in_buf[1] = out_buf[1].unsafe_offset(tile_elems)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)

    # Stage 1: prefetch first tile.
    if thread_id == DMA_THREAD:
        var first_bytes = tile_bytes
        if num_tiles == 1:
            first_bytes = last_tile_bytes

        src_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            input_ddr.unsafe_bitcast[UInt8](),
            first_bytes,
            in_buf[buf.curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )

    # Stage 2: pipeline over non tail tiles.
    # prefetch tile+1  →  barrier  →  compute tile  →  barrier  →  writeback tile  →  toggle
    for tile in range(num_tiles - 1):
        if thread_id == DMA_THREAD:
            var prefetch_bytes = tile_bytes
            if tile == num_tiles - 2:
                prefetch_bytes = last_tile_bytes

            src_dma_handle[buf.next] = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    (tile + 1) * Int(tile_bytes)
                ),
                prefetch_bytes,
                in_buf[buf.next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = DMAOps.wait(src_dma_handle[buf.curr])

        sync_threads(thread_id)

        if thread_id < UInt32(NUM_COMPUTE_THREADS):
            compute_softmax[dtype](
                out_buf[buf.curr],
                in_buf[buf.curr],
                scratch_ptr,
                max_rows_per_tile,
                length,
                thread_id,
            )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[buf.curr].unsafe_bitcast[UInt8](),
                tile_bytes,
                output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    tile * Int(tile_bytes)
                ),
                True,
                0,
            )

            if tile != 0:
                _ = DMAOps.wait(dst_dma_handle[buf.prev])

        buf.toggle()

    # Stage 3: tail tile.
    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])

    sync_threads(thread_id)

    if thread_id < UInt32(NUM_COMPUTE_THREADS):
        compute_softmax[dtype](
            out_buf[buf.curr],
            in_buf[buf.curr],
            scratch_ptr,
            last_tile_rows,
            length,
            thread_id,
        )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[buf.curr].unsafe_bitcast[UInt8](),
            last_tile_bytes,
            output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                (num_tiles - 1) * Int(tile_bytes)
            ),
            True,
            1,
        )

        if num_tiles > 1:
            _ = DMAOps.wait(dst_dma_handle[buf.prev])

        _ = DMAOps.wait(dst_dma_handle[buf.curr])


def softmax_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
):
    softmax_impl[dtype=dtype, num_cores](
        input_device_ddr,
        output_device_ddr,
        num_rows,
        length,
    )


def softmax[
    dtype: DType,
    //,
    num_cores: Int,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    ctx: DeviceContext,
) raises:
    comptime func = softmax_kernel[dtype=dtype, num_cores]

    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input,
        output,
        num_rows,
        length,
    )


def softmax[
    dtype: DType,
    input_layout: TensorLayout,
    output_layout: TensorLayout,
    //,
    num_cores: Int,
](
    output: TileTensor[dtype, output_layout, origin=MutUnsafeAnyOrigin],
    input: TileTensor[dtype, input_layout, origin=MutUnsafeAnyOrigin],
    ctx: DeviceContext,
) raises:
    assert Int(output.dim[0]()) == Int(input.dim[0]())
    assert Int(output.dim[1]()) == Int(input.dim[1]())

    comptime func = softmax_kernel[dtype=dtype, num_cores]

    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input.as_unsafe_any_origin().unsafe_ptr(),
        output.as_unsafe_any_origin().unsafe_ptr(),
        Int(input.dim[0]()),
        Int(input.dim[1]()),
    )


# `SoftmaxOp` in `declarative.mojo` registers `mo.composite.reduce.softmax`.
# To roll back, restore
# `@extensibility.register("mo.composite.reduce.softmax", DRAGONFLY)` here and
# remove `SoftmaxOp`'s.
struct Softmax:
    """Real last-axis HVX softmax for the MoE router.

    Wires `mo.composite.reduce.softmax` onto the existing row-tiled HVX
    `softmax` host entry (arg order: input, output, num_rows, length, ctx). The input is a
    plain (materialized) input, matching `mo.composite.reduce.rms_norm`, so its
    projected pointer addresses the real DDR input buffer. A fused
    (prologue) input, whose data is produced on the fly by a fusion lambda
    rather than materialized, is not staged into DDR here, so declaring it
    without `Fused` forces the graph compiler to materialize the input.
    """

    @staticmethod
    def execute[
        axis: Int,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(input).rank == type_of(output).rank
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "mo.composite.reduce.softmax: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            axis == type_of(output).rank - 1
        ), "mo.composite.reduce.softmax on QAIC: last-axis only"

        var length = Int(output.shape()[type_of(output).rank - 1].value())
        var num_rows = Int(output.shape().product()) // length
        softmax[num_cores=DRAGONFLY_NUM_CORES](
            input.to_tile_tensor[type_of(output).dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
            num_rows,
            length,
            ctx,
        )
