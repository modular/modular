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
#
# Single-axis reductions (`mo.reduce.{add,max,min,mul}`) for dragonfly.
#
# Each op reduces the last axis of an `(num_rows, length)` view (the leading
# dims flattened to `num_rows`) to one scalar per row, mirroring the row-tiled
# double-buffered DMA pipeline used by `softmax`/`bias_add`. `add`/`mul`
# accumulate in float32 and down-cast; `max`/`min` accumulate in the native
# dtype. Any other axis takes `axis_reduce`, which reduces a
# `(num_outer, axis_len, inner)` view down its middle axis with the same
# accumulation convention.

from qaic_max import NPUExecutionConfiguration

from qaic_max.vtcm import VTCMAllocator
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
    num_hvx_threads,
)

from std.collections import Array
from max.gpu.host import DeviceContext
from std.math import ceildiv, max, min
from std.sys import size_of, simd_width_of, masked_load, masked_store, align_of
from std.utils import StaticTuple

from ._device import DRAGONFLY
from .declarative import LaunchConfig, _num_cores
from .utils import DoubleBufferState, DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps
from qaic_max.sync import sync_threads
from .softmax.exp import pred
from .softmax.reduce import bin_op, reduce, reduce_tuple
from .softmax.only_softmax import get_unroll_factor

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import CoordLike, TileTensor


comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


# ===-----------------------------------------------------------------------===#
# Per-row reduction.
# ===-----------------------------------------------------------------------===#


@align(128)
struct RowReduce[
    dtype: DType,
    acc_dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
]:
    """Reduces one contiguous row to a single `acc_dtype` scalar.

    Mirrors the unrolled-accumulator + masked-tail loop in
    `RMSNorm2Pass.pass1` / `Softmax3Pass`, but the binary op is supplied per
    call so the five reductions share one body. The accumulator and the
    horizontal reduce both run in `acc_dtype` (float32 for sum/mean/prod, the
    native dtype for max/min).
    """

    comptime width = simd_width_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime unrolled_size = Self.width * Self.unroll

    var hw_width_elems: Int
    var unrolled_elems: Int
    var has_tail: Bool
    var tail_elems: Int

    @inline(.always)
    def __init__(out self, length: Int):
        self.hw_width_elems = (length // Self.width) * Self.width
        self.unrolled_elems = (
            length // Self.unrolled_size
        ) * Self.unrolled_size
        self.tail_elems = length - self.hw_width_elems
        self.has_tail = self.tail_elems > 0

    # `hexagon_hvx` is load-bearing: inlining this per-row reduce into the tile
    # loop hangs the dragonfly JIT (same constraint as `RMSNorm2Pass.pass1`).
    @__llvm_metadata(`llvm.hexagon_hvx`)
    def reduce_row[
        op: bin_op
    ](
        self,
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        identity: Scalar[Self.dtype],
    ) -> Scalar[Self.acc_dtype]:
        comptime AccVec = SIMD[Self.acc_dtype, Self.width]

        var unrolled_acc: StaticTuple[AccVec, Self.unroll] = {
            fill = AccVec(identity.cast[Self.acc_dtype]())
        }

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var vec = input.unsafe_load[Self.width](
                    i + k * Self.width
                ).cast[Self.acc_dtype]()
                unrolled_acc[k] = op(unrolled_acc.get[k](), vec)

        var running = reduce_tuple[op](unrolled_acc)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            running = op(
                running, input.unsafe_load[Self.width](i).cast[Self.acc_dtype]()
            )

        # Tail: invalid lanes load the op identity so they don't perturb the
        # result (0 for add, 1 for mul, dtype min/max for max/min). The mask
        # is built here, not by the caller: when the graph compiler launches
        # this body, a mask built by the caller arrives all false and the tail
        # is dropped.
        if self.has_tail:
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(self.hw_width_elems),
                mask=pred[Self.width](self.tail_elems),
                passthrough=SIMD[Self.dtype, Self.width](identity),
            ).cast[
                Self.acc_dtype
            ]()
            running = op(running, vec)

        return reduce[op](running)[0]


# ===-----------------------------------------------------------------------===#
# Per-tile compute (rows split across the 4 compute threads).
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _reduce_tile[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    do_mean: Bool,
    unroll: Int = get_unroll_factor[dtype](),
](
    out_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    in_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    identity: Scalar[dtype],
    thread_id: UInt32,
):
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return

    var rows_per_thread = ceildiv(num_rows, Int(NUM_COMPUTE_THREADS))
    var start_row = Int(thread_id) * rows_per_thread
    if start_row >= num_rows:
        return

    var end_row = start_row + rows_per_thread
    if end_row > num_rows:
        end_row = num_rows

    var kernel = RowReduce[dtype, acc_dtype, unroll=unroll](length)

    for r in range(start_row, end_row):
        var acc = kernel.reduce_row[op=op](
            in_vtcm.unsafe_offset(r * length), identity
        )
        comptime if do_mean:
            acc = acc / Scalar[acc_dtype](length)
        out_vtcm.unsafe_store(r, acc.cast[dtype]())


# ===-----------------------------------------------------------------------===#
# Multi-NSP double-buffered driver.
# VTCM layout (four equal HVX-aligned regions): [ out0 | in0 | out1 | in1 ].
# Output regions only hold `rows` scalars but are kept row-sized so the layout
# matches `bias_add`/`softmax`; the slack is negligible here.
# ===-----------------------------------------------------------------------===#


def reduce_impl[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    num_cores: Int,
    do_mean: Bool,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    identity: Scalar[dtype],
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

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
    # One scalar per row, so the output offset is in rows, not row*length.
    var output_ddr = output_device_ddr.unsafe_offset(start_row)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var row_bytes = length * elem_size

    assert row_bytes <= vtcm.size, "reduce row too wide for VTCM"

    var tile_stride = (vtcm.remaining() // 4 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    assert tile_stride >= length, "reduce row too wide for VTCM"

    var max_rows_per_tile = tile_stride // length
    if max_rows_per_tile > rows_this_core:
        max_rows_per_tile = rows_this_core

    var in_tile_bytes = max_rows_per_tile * row_bytes
    var out_tile_bytes = max_rows_per_tile * elem_size

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var in_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = vtcm.alloc(4 * tile_stride)
    in_buf[0] = out_buf[0].unsafe_offset(tile_stride)
    out_buf[1] = in_buf[0].unsafe_offset(tile_stride)
    in_buf[1] = out_buf[1].unsafe_offset(tile_stride)

    var num_tiles = ceildiv(rows_this_core, max_rows_per_tile)
    var last_tile_rows = rows_this_core - max_rows_per_tile * (num_tiles - 1)
    var last_in_bytes = UInt32(last_tile_rows * row_bytes)
    var last_out_bytes = UInt32(last_tile_rows * elem_size)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)

    # Stage 1: prefetch the first input tile.
    if thread_id == DMA_THREAD:
        var first_bytes = UInt32(in_tile_bytes)
        if num_tiles == 1:
            first_bytes = last_in_bytes

        src_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            input_ddr.unsafe_bitcast[UInt8](),
            first_bytes,
            in_buf[buf.curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )

    # Stage 2: pipeline over non-tail tiles.
    #   prefetch tile+1 → barrier → reduce tile → barrier → writeback tile
    for tile in range(num_tiles - 1):
        if thread_id == DMA_THREAD:
            var prefetch_bytes = UInt32(in_tile_bytes)
            if tile == num_tiles - 2:
                prefetch_bytes = last_in_bytes

            src_dma_handle[buf.next] = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    (tile + 1) * in_tile_bytes
                ),
                prefetch_bytes,
                in_buf[buf.next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = DMAOps.wait(src_dma_handle[buf.curr])

        sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            _reduce_tile[op=op, acc_dtype=acc_dtype, do_mean=do_mean](
                out_buf[buf.curr],
                in_buf[buf.curr],
                max_rows_per_tile,
                length,
                identity,
                thread_id,
            )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[buf.curr].unsafe_bitcast[UInt8](),
                UInt32(out_tile_bytes),
                output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    tile * out_tile_bytes
                ),
                True,
                0,
            )

            if tile != 0:
                _ = DMAOps.wait(dst_dma_handle[buf.prev])

        buf.toggle()

    # Stage 3: tail tile (or the only tile when num_tiles == 1).
    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])

    sync_threads(thread_id)

    if thread_id != DMA_THREAD:
        _reduce_tile[op=op, acc_dtype=acc_dtype, do_mean=do_mean](
            out_buf[buf.curr],
            in_buf[buf.curr],
            last_tile_rows,
            length,
            identity,
            thread_id,
        )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[buf.curr].unsafe_bitcast[UInt8](),
            last_out_bytes,
            output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                (num_tiles - 1) * out_tile_bytes
            ),
            True,
            1,
        )

        if num_tiles > 1:
            _ = DMAOps.wait(dst_dma_handle[buf.prev])

        _ = DMAOps.wait(dst_dma_handle[buf.curr])


# ===-----------------------------------------------------------------------===#
# JIT entry + host wrapper.
# ===-----------------------------------------------------------------------===#


def reduce_kernel[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    num_cores: Int,
    do_mean: Bool,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    identity: Scalar[dtype],
):
    reduce_impl[
        op=op, acc_dtype=acc_dtype, num_cores=num_cores, do_mean=do_mean
    ](input_device_ddr, output_device_ddr, num_rows, length, identity)


def row_reduce[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    num_cores: Int,
    do_mean: Bool,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    identity: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    comptime func = reduce_kernel[
        dtype=dtype,
        op=op,
        acc_dtype=acc_dtype,
        num_cores=num_cores,
        do_mean=do_mean,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input,
        output,
        num_rows,
        length,
        identity,
    )


# ===-----------------------------------------------------------------------===#
# Non-last-axis reduction.
#
# The input is viewed as `(num_outer, axis_len, inner)` and reduced over the
# middle axis to `(num_outer, inner)`: each output element combines
# `axis_len` inputs `inner` apart, so the compute runs down columns of HVX
# vectors instead of along a row. `add`/`mul` accumulate in float32 and
# down-cast and `max`/`min` stay in the native dtype, as on the row path.
#
# Work is split into units of `chunk_cols` columns of one outer slice
# (`axis_len` rows strided `inner` apart in DDR, one 2-D DMA). When a whole
# `axis_len * inner` slice fits a tile, `chunk_cols == inner` and a tile packs
# consecutive slices; otherwise the slice is cut into column chunks, one per
# tile. The tile pipeline and VTCM layout are `reduce_impl`'s.
# ===-----------------------------------------------------------------------===#


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _reduce_axis_tile[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    do_mean: Bool,
](
    out_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    in_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_outer: Int,
    axis_len: Int,
    num_cols: Int,
    identity: Scalar[dtype],
    thread_id: UInt32,
):
    """Reduces a `(num_outer, axis_len, num_cols)` VTCM tile over its middle
    axis into `(num_outer, num_cols)`, one HVX column vector per step, the
    column vectors split across the compute threads.

    `@inline(.never)` + `hexagon_hvx` keep the compute behind a call boundary,
    like `RowReduce.reduce_row`: inlined SIMD compute in the runtime tile loop
    hangs the dragonfly JIT.
    """
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime AccVec = SIMD[acc_dtype, width]

    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return

    var vecs_per_row = ceildiv(num_cols, width)
    var num_vecs = num_outer * vecs_per_row
    var vecs_per_thread = ceildiv(num_vecs, NUM_COMPUTE_THREADS)
    var start = Int(thread_id) * vecs_per_thread
    var end = min(start + vecs_per_thread, num_vecs)

    for v in range(start, end):
        var outer = v // vecs_per_row
        var col = (v - outer * vecs_per_row) * width
        var src = in_vtcm.unsafe_offset(outer * axis_len * num_cols + col)
        var dst = out_vtcm.unsafe_offset(outer * num_cols + col)
        var acc = AccVec(identity.cast[acc_dtype]())
        var valid = num_cols - col

        if valid >= width:
            for r in range(axis_len):
                acc = op(
                    acc,
                    src.unsafe_offset(r * num_cols)
                    .unsafe_load[width]()
                    .cast[acc_dtype](),
                )
            comptime if do_mean:
                acc = acc / AccVec(Scalar[acc_dtype](axis_len))
            dst.unsafe_store[width](0, acc.cast[dtype]())
        else:
            # Ragged last column: invalid lanes load the op identity and are
            # not stored, so they never touch the next row's outputs.
            var mask = pred[width](valid)
            for r in range(axis_len):
                var vec = masked_load[
                    dtype=dtype,
                    size=width,
                    alignment=align_of[dtype](),
                ](
                    addr=src.unsafe_offset(r * num_cols),
                    mask=mask,
                    passthrough=SIMD[dtype, width](identity),
                )
                acc = op(acc, vec.cast[acc_dtype]())
            comptime if do_mean:
                acc = acc / AccVec(Scalar[acc_dtype](axis_len))
            masked_store[size=width, alignment=align_of[dtype]()](
                value=acc.cast[dtype](), addr=dst, mask=mask
            )


@inline(.always)
def _axis_tile_load[
    dtype: DType
](
    thread_id: UInt32,
    input_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    in_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    first_unit: Int,
    tile_units: Int,
    chunks_per_outer: Int,
    chunk_cols: Int,
    axis_len: Int,
    inner: Int,
) -> UInt32:
    """Submits the DMA of the tile starting at unit `first_unit`: `tile_units *
    axis_len` rows of its columns, `inner` apart in DDR, packed in VTCM."""
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    var outer = first_unit // chunks_per_outer
    var col = (first_unit - outer * chunks_per_outer) * chunk_cols
    var num_cols = min(chunk_cols, inner - col)
    return DMAOps.submit_2d(
        thread_id,
        input_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
            (outer * axis_len * inner + col) * elem_size
        ),
        in_vtcm.unsafe_bitcast[UInt8](),
        UInt32(tile_units * axis_len),
        UInt32(num_cols * elem_size),
        UInt32(num_cols * elem_size),
        UInt32(inner * elem_size),
        0,
    )


@inline(.always)
def _axis_tile_store[
    dtype: DType
](
    thread_id: UInt32,
    out_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    first_unit: Int,
    tile_units: Int,
    chunks_per_outer: Int,
    chunk_cols: Int,
    inner: Int,
    order: UInt32,
) -> UInt32:
    """Submits the write-back of the tile starting at unit `first_unit`:
    `tile_units` output rows of its columns, `inner` apart in DDR."""
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    var outer = first_unit // chunks_per_outer
    var col = (first_unit - outer * chunks_per_outer) * chunk_cols
    var num_cols = min(chunk_cols, inner - col)
    return DMAOps.submit_2d(
        thread_id,
        out_vtcm.unsafe_bitcast[UInt8](),
        output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
            (outer * inner + col) * elem_size
        ),
        UInt32(tile_units),
        UInt32(num_cols * elem_size),
        UInt32(inner * elem_size),
        UInt32(num_cols * elem_size),
        order,
    )


@inline(.always)
def _axis_tile_num_cols(
    first_unit: Int, chunks_per_outer: Int, chunk_cols: Int, inner: Int
) -> Int:
    var outer = first_unit // chunks_per_outer
    var col = (first_unit - outer * chunks_per_outer) * chunk_cols
    return min(chunk_cols, inner - col)


def axis_reduce_impl[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    num_cores: Int,
    do_mean: Bool,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_outer: Int,
    axis_len: Int,
    inner: Int,
    identity: Scalar[dtype],
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var vtcm = VTCMAllocator[Scalar[dtype]]()
    var tile_stride = (vtcm.remaining() // 4 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    var chunk_cols: Int
    var max_units_per_tile: Int
    if axis_len * inner <= tile_stride:
        chunk_cols = inner
        max_units_per_tile = tile_stride // (axis_len * inner)
    else:
        chunk_cols = (tile_stride // axis_len) // width * width
        max_units_per_tile = 1

    assert chunk_cols > 0, "reduce axis too long for VTCM"

    var chunks_per_outer = ceildiv(inner, chunk_cols)
    var num_units = num_outer * chunks_per_outer

    var remainder = num_units % num_cores
    var units_per_core = num_units // num_cores

    var units_this_core: Int
    var start_unit: Int

    if core_id < remainder:
        units_this_core = units_per_core + 1
        start_unit = core_id * (units_per_core + 1)
    else:
        units_this_core = units_per_core
        start_unit = (
            remainder * (units_per_core + 1)
            + (core_id - remainder) * units_per_core
        )

    if units_this_core <= 0:
        return

    if max_units_per_tile > units_this_core:
        max_units_per_tile = units_this_core

    var num_tiles = ceildiv(units_this_core, max_units_per_tile)
    var last_tile_units = units_this_core - max_units_per_tile * (num_tiles - 1)

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var in_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = vtcm.alloc(4 * tile_stride)
    in_buf[0] = out_buf[0].unsafe_offset(tile_stride)
    out_buf[1] = in_buf[0].unsafe_offset(tile_stride)
    in_buf[1] = out_buf[1].unsafe_offset(tile_stride)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)

    # Stage 1: prefetch the first input tile.
    if thread_id == DMA_THREAD:
        var first_units = max_units_per_tile
        if num_tiles == 1:
            first_units = last_tile_units
        src_dma_handle[buf.curr] = _axis_tile_load(
            thread_id,
            input_device_ddr,
            in_buf[buf.curr],
            start_unit,
            first_units,
            chunks_per_outer,
            chunk_cols,
            axis_len,
            inner,
        )

    # Stage 2: pipeline over non-tail tiles, as in `reduce_impl`.
    for tile in range(num_tiles - 1):
        var tile_unit = start_unit + tile * max_units_per_tile

        if thread_id == DMA_THREAD:
            var prefetch_units = max_units_per_tile
            if tile == num_tiles - 2:
                prefetch_units = last_tile_units
            src_dma_handle[buf.next] = _axis_tile_load(
                thread_id,
                input_device_ddr,
                in_buf[buf.next],
                tile_unit + max_units_per_tile,
                prefetch_units,
                chunks_per_outer,
                chunk_cols,
                axis_len,
                inner,
            )

            _ = DMAOps.wait(src_dma_handle[buf.curr])

        sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            _reduce_axis_tile[op=op, acc_dtype=acc_dtype, do_mean=do_mean](
                out_buf[buf.curr],
                in_buf[buf.curr],
                max_units_per_tile,
                axis_len,
                _axis_tile_num_cols(
                    tile_unit, chunks_per_outer, chunk_cols, inner
                ),
                identity,
                thread_id,
            )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[buf.curr] = _axis_tile_store(
                thread_id,
                out_buf[buf.curr],
                output_device_ddr,
                tile_unit,
                max_units_per_tile,
                chunks_per_outer,
                chunk_cols,
                inner,
                0,
            )

            if tile != 0:
                _ = DMAOps.wait(dst_dma_handle[buf.prev])

        buf.toggle()

    # Stage 3: tail tile (or the only tile when num_tiles == 1).
    var last_unit = start_unit + (num_tiles - 1) * max_units_per_tile

    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])

    sync_threads(thread_id)

    if thread_id != DMA_THREAD:
        _reduce_axis_tile[op=op, acc_dtype=acc_dtype, do_mean=do_mean](
            out_buf[buf.curr],
            in_buf[buf.curr],
            last_tile_units,
            axis_len,
            _axis_tile_num_cols(last_unit, chunks_per_outer, chunk_cols, inner),
            identity,
            thread_id,
        )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma_handle[buf.curr] = _axis_tile_store(
            thread_id,
            out_buf[buf.curr],
            output_device_ddr,
            last_unit,
            last_tile_units,
            chunks_per_outer,
            chunk_cols,
            inner,
            1,
        )

        if num_tiles > 1:
            _ = DMAOps.wait(dst_dma_handle[buf.prev])

        _ = DMAOps.wait(dst_dma_handle[buf.curr])


def _check_axis_reduce(axis_len: Int) raises:
    """Raises unless `axis_reduce_impl` can reduce an axis of `axis_len`.

    Raises:
        If the axis is empty or too long for VTCM.
    """
    if axis_len == 0:
        raise Error("qaic reduce: reduction over an empty axis is unsupported")
    # One HVX vector of every reduced row must fit a tile, a quarter of VTCM;
    # half of that is required here as headroom for the runtime VTCM size.
    if axis_len * HVX_VECTOR_SIZE > DRAGONFLY_VTCM_BYTES // 8:
        raise Error("qaic reduce: reduced axis too long for VTCM")


def axis_reduce[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    num_cores: Int,
    do_mean: Bool,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_outer: Int,
    axis_len: Int,
    inner: Int,
    identity: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    """Reduces the middle axis of a `(num_outer, axis_len, inner)` input into
    a `(num_outer, inner)` output."""
    if num_outer == 0 or inner == 0:
        return
    _check_axis_reduce(axis_len)

    comptime func = axis_reduce_impl[
        dtype=dtype,
        op=op,
        acc_dtype=acc_dtype,
        num_cores=num_cores,
        do_mean=do_mean,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input,
        output,
        num_outer,
        axis_len,
        inner,
        identity,
    )


# ===-----------------------------------------------------------------------===#
# `mo.reduce.{add,max,min,mul}` registrations.
#
# Only the kernels are registered here; the shape functions are the builtins'.
# These ops carry no `axis`, so the reduced axis is read from the static shapes.
# `mo.reduce.add` is declarative, so a MoE router's sum can join a graph blob.
# Max, min and mul launch from the host until a model needs them in a blob;
# their `execute` parameter lists mirror the builtins'.
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _row_reduce_dispatch[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
    do_mean: Bool,
    axis: Int,
](
    output: TileTensor[mut=True, dtype, address_space=.generic, ...],
    input: TileTensor[dtype, address_space=.generic, ...],
    identity: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    comptime rank = input.rank
    comptime norm_axis = axis + rank if axis < 0 else axis
    comptime assert 0 <= norm_axis < rank, "reduce axis out of range"

    comptime if norm_axis == rank - 1:
        var length = Int(input.dim[rank - 1]())
        var num_rows = 1
        for i in range(rank - 1):
            num_rows *= Int(input.dim(i))

        row_reduce[
            op=op,
            acc_dtype=acc_dtype,
            num_cores=DRAGONFLY_NUM_CORES,
            do_mean=do_mean,
        ](
            input.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True](),
            output.as_unsafe_any_origin().unsafe_ptr(),
            num_rows,
            length,
            identity,
            ctx,
        )
    else:
        var num_outer = 1
        for i in range(norm_axis):
            num_outer *= Int(input.dim(i))
        var inner = 1
        for i in range(norm_axis + 1, rank):
            inner *= Int(input.dim(i))

        axis_reduce[
            op=op,
            acc_dtype=acc_dtype,
            num_cores=DRAGONFLY_NUM_CORES,
            do_mean=do_mean,
        ](
            input.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True](),
            output.as_unsafe_any_origin().unsafe_ptr(),
            num_outer,
            Int(input.dim[norm_axis]()),
            inner,
            identity,
            ctx,
        )


def _static_reduced_axis[
    in_types: TypeList[Trait=CoordLike, ...],
    out_types: TypeList[Trait=CoordLike, ...],
]() -> Int:
    """Returns the axis a reduction without an `axis` collapses.

    The graph compiler's rule (`MO::getReductionAxis`): exactly one dimension
    differs between input and result, and the result's is 1. Here only the
    static shapes are known, so the axis is the one whose result is 1 while
    its input is not a static 1 (it may be dynamic). When there is none, the
    reduction is over a size-1 axis and the last such axis is returned; more
    than one candidate returns -1.

    Parameters:
        in_types: Element types of the input shape.
        out_types: Element types of the output shape.

    Returns:
        The inferred reduction axis, or -1 when it is ambiguous.
    """
    comptime assert (
        in_types.length == out_types.length
    ), "input and output shapes must have the same rank"

    var axis = -1
    var size1_axis = -1
    comptime for d in range(in_types.length):
        comptime in_dim = in_types[d].static_value
        comptime out_dim = out_types[d].static_value
        if out_dim != 1:
            continue
        if in_dim == 1:
            size1_axis = d
        elif axis == -1:
            axis = d
        else:
            return -1
    return axis if axis != -1 else size1_axis


@inline(.always)
def _inferred_axis_reduce_dispatch[
    dtype: DType,
    //,
    op: bin_op,
    acc_dtype: DType,
](
    output: TileTensor[mut=True, dtype, address_space=.generic, ...],
    input: TileTensor[dtype, address_space=.generic, ...],
    identity: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    """Reduces the one axis that becomes 1. These ops carry no `axis`, so it
    is read from the static shapes."""
    comptime axis = _static_reduced_axis[
        input.LayoutType._shape_types,
        output.LayoutType._shape_types,
    ]()
    comptime if axis < 0:
        raise Error(
            "qaic reduce: cannot infer the reduced axis from the static shapes"
        )
    else:
        _row_reduce_dispatch[
            op=op, acc_dtype=acc_dtype, do_mean=False, axis=axis
        ](output, input, identity, ctx)


@inline(.always)
def _reduce_view[axis: Int](input: Some[Tensor]) -> Tuple[Int, Int, Int]:
    """Returns `input`'s shape as `(num_outer, axis_len, inner)` around `axis`.
    """
    var shape = input.shape()
    var num_outer = 1
    comptime for i in range(axis):
        num_outer *= Int(shape[i].value())
    var inner = 1
    comptime for i in range(axis + 1, type_of(input).rank):
        inner *= Int(shape[i].value())
    return (num_outer, Int(shape[axis].value()), inner)


@extensibility.register("mo.reduce.add", DRAGONFLY)
struct ReduceAddOp:
    """Sums along the one axis that becomes 1, in float32: `mo.reduce.add`."""

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor]
    ) raises -> LaunchConfig:
        """Returns the launch of the sum.

        A last-axis sum runs one core per row, up to every core. Any other axis
        runs every core, since how its work splits depends on the VTCM size.

        Raises:
            If the reduced axis can't be inferred from the static shapes, or a
            non-last axis is empty or too long for VTCM.
        """
        comptime axis = _static_reduced_axis[
            type_of(input)._shape_types, type_of(output)._shape_types
        ]()
        comptime if axis < 0:
            raise Error(
                "qaic reduce: cannot infer the reduced axis from the static"
                + " shapes"
            )
        else:
            var num_outer, axis_len, inner = _reduce_view[axis](input)
            comptime if axis == type_of(input).rank - 1:
                return LaunchConfig(num_cores=_num_cores(num_outer))
            else:
                if num_outer > 0 and inner > 0:
                    _check_axis_reduce(axis_len)
                return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
    ):
        comptime In = type_of(input)
        comptime Out = type_of(output)
        comptime dtype = Out.dtype
        comptime assert In.rank == Out.rank, "reduce: rank mismatch"
        comptime assert In.dtype == dtype, "reduce: dtype mismatch"
        comptime axis = _static_reduced_axis[
            In._shape_types, Out._shape_types
        ]()
        # An ambiguous axis raises in `execute_configuration`, before any launch.
        comptime if axis >= 0:
            var num_outer, axis_len, inner = _reduce_view[axis](input)
            comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
            # The output is mutable already; `rebind` only names its concrete
            # pointer type.
            # TODO(HWB-505): Drop the mutable cast of `input` and the unsafe
            # origins once the reduce bodies take untracked-origin pointers,
            # immutable for their input.
            var input_ptr = rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            )
            var output_ptr = rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            )
            comptime if axis == In.rank - 1:
                # Splitting the rows over every core leaves cores past
                # `num_outer` idle, so the body runs only on the cores
                # `execute_configuration` asks for.
                reduce_impl[
                    op=SIMD.__add__,
                    acc_dtype=DType.float32,
                    num_cores=DRAGONFLY_NUM_CORES,
                    do_mean=False,
                ](input_ptr, output_ptr, num_outer, axis_len, Scalar[dtype](0))
            else:
                if num_outer == 0 or inner == 0:
                    return
                axis_reduce_impl[
                    op=SIMD.__add__,
                    acc_dtype=DType.float32,
                    num_cores=DRAGONFLY_NUM_CORES,
                    do_mean=False,
                ](
                    input_ptr,
                    output_ptr,
                    num_outer,
                    axis_len,
                    inner,
                    Scalar[dtype](0),
                )


@extensibility.register("mo.reduce.max", DRAGONFLY)
struct QaicReduceMax:
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        _inferred_axis_reduce_dispatch[op=max, acc_dtype=dtype](
            output.to_tile_tensor(),
            input.to_tile_tensor[dtype](),
            Scalar[dtype].min,
            ctx,
        )


@extensibility.register("mo.reduce.min", DRAGONFLY)
struct QaicReduceMin:
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        _inferred_axis_reduce_dispatch[op=min, acc_dtype=dtype](
            output.to_tile_tensor(),
            input.to_tile_tensor[dtype](),
            Scalar[dtype].max,
            ctx,
        )


@extensibility.register("mo.reduce.mul", DRAGONFLY)
struct QaicReduceMul:
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        _inferred_axis_reduce_dispatch[
            op=SIMD.__mul__, acc_dtype=DType.float32
        ](
            output.to_tile_tensor(),
            input.to_tile_tensor[dtype](),
            Scalar[dtype](1),
            ctx,
        )
