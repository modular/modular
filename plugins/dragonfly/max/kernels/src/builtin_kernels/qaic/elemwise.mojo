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
    qshim_get_thread_id,
    QShimUdmaDescCommonAttrs,
    qshim_linear_udma_submit,
    qshim_udma_wait,
)
from qaic_std.vtcm import VTCMAllocator

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_std.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
    num_hvx_threads,
)

from layout import TileTensor, TensorLayout

from max.gpu.host import DeviceContext, DeviceBuffer

from std.collections import Array
from std.math import ceildiv, sqrt, tanh, iota
from std.sys import size_of, simd_width_of, masked_load, masked_store, align_of
from std.memory import bitcast

import extensibility
from extensibility import ElementwiseUnaryOp

from qaic_max.sync import sync_threads
from ._device import DRAGONFLY
from .utils import DoubleBufferState
from qaic_std.dma import DMAOps
from .softmax.exp import pred
from .softmax.only_softmax import get_unroll_factor


# ===-----------------------------------------------------------------------===#
# Constants.
# ===-----------------------------------------------------------------------===#


comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()
comptime GELU_SQRT_2_OVER_PI = 0.7978845608028654
comptime GELU_COEFF = 0.044715


# ===-----------------------------------------------------------------------===#
# Activation / op closures.
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def gelu_op[
    dtype: DType,
    //,
    simd_width: SIMDLength,
](x: SIMD[dtype, simd_width]) -> type_of(x):
    comptime assert (
        dtype.is_floating_point()
    ), "can only be applied on floating point"
    return (
        (SIMD[dtype, simd_width](0.5))
        * x
        * (
            SIMD[dtype, simd_width](1.0)
            + tanh(
                SIMD[dtype, simd_width](GELU_SQRT_2_OVER_PI)
                * (x + (SIMD[dtype, simd_width](GELU_COEFF)) * (x * x * x))
            )
        )
    )


# An elementwise registration, not `execute`, so it stays fusible with its
# neighbors. Full-vector fp16 calls compute in fp16, where the built-in widens to
# fp32. Everything else keeps the fp32 math: bf16 rounds `tanh` to ±1 too early,
# and `gelu_op` in fp16 is only validated at full vector width, not on a
# driver's per-element tail.
@extensibility.register("mo.gelu_tanh", DRAGONFLY)
struct QaicGeluTanh(ElementwiseUnaryOp):
    @staticmethod
    def elementwise[
        dtype: DType,
        width: SIMDLength,
    ](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
        comptime if dtype == .float16 and width == simd_width_of[
            dtype, target=default_qaic_accelerator()
        ]():
            return gelu_op(x)
        return gelu_op(x.cast[.float32]()).cast[dtype]()


# `@inline(.never)`: see the binary overload below — inlining this SIMD-unrolled
# compute into a multi-tile driver's runtime `for tile` loop hangs the Dragonfly JIT.
@inline(.never)
def elemwise[
    dtype: DType,
    //,
    func: def[width: SIMDLength](x: SIMD[dtype, width]) thin -> type_of(x),
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
):
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime unrolled_size = width * unroll

    var local_thread_id = Int(qshim_get_thread_id())
    if local_thread_id >= Int(NUM_COMPUTE_THREADS):
        return

    var elems_per_thread = ceildiv(length, Int(NUM_COMPUTE_THREADS))
    var start = local_thread_id * elems_per_thread
    if start >= length:
        return

    var end = start + elems_per_thread
    if end > length:
        end = length

    var output_thread = output.unsafe_offset(start)
    var input_thread = input.unsafe_offset(start)
    var thread_length = end - start

    var hw_width_elems = (thread_length // width) * width
    var unrolled_elems = (thread_length // unrolled_size) * unrolled_size
    var tail_elems = thread_length - hw_width_elems
    var has_tail = tail_elems > 0
    var mask = pred[width](tail_elems)

    for i in range(0, unrolled_elems, unrolled_size):
        comptime for k in range(unroll):
            var vec = input_thread.unsafe_load[width](i + k * width)
            vec = func[width](vec)
            output_thread.unsafe_store[width](i + k * width, vec)

    for i in range(unrolled_elems, hw_width_elems, width):
        var vec = input_thread.unsafe_load[width](i)
        vec = func[width](vec)
        output_thread.unsafe_store[width](i, vec)

    if has_tail:
        var vec = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(input_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        vec = func[width](vec)
        masked_store[size=width, alignment=align_of[dtype]()](
            value=vec,
            addr=(output_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
        )


# `@inline(.never)` is load-bearing: inlining this SIMD-unrolled compute into the
# multi-tile driver's runtime `for tile` loop miscompiles on the Dragonfly JIT and
# hangs the device once the loop body actually executes (`num_tiles >= 2`). The
# single-tile path only worked because its loop never ran. Keeping the per-tile
# compute behind a call boundary (mirrors rms_norm's `hexagon_hvx` pass1/pass2)
# keeps the driver loop small enough to lower correctly.
@inline(.never)
def elemwise[
    dtype: DType,
    //,
    func: def[width: SIMDLength](
        a: SIMD[dtype, width], b: SIMD[dtype, width]
    ) thin -> type_of(a),
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
):
    """Apply a binary elementwise function to one VTCM tile (compute threads).
    """
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime unrolled_size = width * unroll

    var local_thread_id = Int(qshim_get_thread_id())
    if local_thread_id >= Int(NUM_COMPUTE_THREADS):
        return

    var elems_per_thread = ceildiv(length, Int(NUM_COMPUTE_THREADS))
    var start = local_thread_id * elems_per_thread
    if start >= length:
        return

    var end = start + elems_per_thread
    if end > length:
        end = length

    var output_thread = output.unsafe_offset(start)
    var a_thread = a.unsafe_offset(start)
    var b_thread = b.unsafe_offset(start)
    var thread_length = end - start

    var hw_width_elems = (thread_length // width) * width
    var unrolled_elems = (thread_length // unrolled_size) * unrolled_size
    var tail_elems = thread_length - hw_width_elems
    var has_tail = tail_elems > 0
    var mask = pred[width](tail_elems)

    for i in range(0, unrolled_elems, unrolled_size):
        comptime for k in range(unroll):
            var av = a_thread.unsafe_load[width](i + k * width)
            var bv = b_thread.unsafe_load[width](i + k * width)
            output_thread.unsafe_store[width](
                i + k * width, func[width](av, bv)
            )

    for i in range(unrolled_elems, hw_width_elems, width):
        var av = a_thread.unsafe_load[width](i)
        var bv = b_thread.unsafe_load[width](i)
        output_thread.unsafe_store[width](i, func[width](av, bv))

    if has_tail:
        var av = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(a_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        var bv = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(b_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        masked_store[size=width, alignment=align_of[dtype]()](
            value=func[width](av, bv),
            addr=(output_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
        )


# `@inline(.never)`: see the binary overload above — inlining this SIMD-unrolled
# compute into a multi-tile driver's runtime `for tile` loop hangs the Dragonfly JIT.
@inline(.never)
def elemwise[
    dtype: DType,
    func: def[w: SIMDLength](vec: SIMD[dtype, w]) -> type_of(vec),
    //,
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
    closure: func,
):
    """Closure-based unary elementwise tile helper."""
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime unrolled_size = width * unroll

    var local_thread_id = Int(qshim_get_thread_id())
    if local_thread_id >= Int(NUM_COMPUTE_THREADS):
        return

    var elems_per_thread = ceildiv(length, Int(NUM_COMPUTE_THREADS))
    var start = local_thread_id * elems_per_thread
    if start >= length:
        return

    var end = start + elems_per_thread
    if end > length:
        end = length

    var output_thread = output.unsafe_offset(start)
    var input_thread = input.unsafe_offset(start)
    var thread_length = end - start

    var hw_width_elems = (thread_length // width) * width
    var unrolled_elems = (thread_length // unrolled_size) * unrolled_size
    var tail_elems = thread_length - hw_width_elems
    var has_tail = tail_elems > 0
    var mask = pred[width](tail_elems)

    for i in range(0, unrolled_elems, unrolled_size):
        comptime for k in range(unroll):
            var vec = input_thread.unsafe_load[width](i + k * width)
            vec = closure[width](vec)
            output_thread.unsafe_store[width](i + k * width, vec)

    for i in range(unrolled_elems, hw_width_elems, width):
        var vec = input_thread.unsafe_load[width](i)
        vec = closure[width](vec)
        output_thread.unsafe_store[width](i, vec)

    if has_tail:
        var vec = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(input_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        vec = closure[width](vec)
        masked_store[size=width, alignment=align_of[dtype]()](
            value=vec,
            addr=(output_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
        )


# `@inline(.never)`: see the binary overload above — inlining this SIMD-unrolled
# compute into a multi-tile driver's runtime `for tile` loop hangs the Dragonfly JIT.
@inline(.never)
def elemwise[
    dtype: DType,
    func: def[width: SIMDLength](
        a: SIMD[dtype, width], b: SIMD[dtype, width]
    ) -> type_of(a),
    //,
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
    closure: func,
):
    """Closure-based binary elementwise tile helper."""
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime unrolled_size = width * unroll

    var local_thread_id = Int(qshim_get_thread_id())
    if local_thread_id >= Int(NUM_COMPUTE_THREADS):
        return

    var elems_per_thread = ceildiv(length, Int(NUM_COMPUTE_THREADS))
    var start = local_thread_id * elems_per_thread
    if start >= length:
        return

    var end = start + elems_per_thread
    if end > length:
        end = length

    var output_thread = output.unsafe_offset(start)
    var a_thread = a.unsafe_offset(start)
    var b_thread = b.unsafe_offset(start)
    var thread_length = end - start

    var hw_width_elems = (thread_length // width) * width
    var unrolled_elems = (thread_length // unrolled_size) * unrolled_size
    var tail_elems = thread_length - hw_width_elems
    var has_tail = tail_elems > 0
    var mask = pred[width](tail_elems)

    for i in range(0, unrolled_elems, unrolled_size):
        comptime for k in range(unroll):
            var av = a_thread.unsafe_load[width](i + k * width)
            var bv = b_thread.unsafe_load[width](i + k * width)
            output_thread.unsafe_store[width](
                i + k * width, closure[width](av, bv)
            )

    for i in range(unrolled_elems, hw_width_elems, width):
        var av = a_thread.unsafe_load[width](i)
        var bv = b_thread.unsafe_load[width](i)
        output_thread.unsafe_store[width](i, closure[width](av, bv))

    if has_tail:
        var av = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(a_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        var bv = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(b_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        masked_store[size=width, alignment=align_of[dtype]()](
            value=closure[width](av, bv),
            addr=(output_thread.unsafe_offset(hw_width_elems)),
            mask=mask,
        )


# ===-----------------------------------------------------------------------===#
# Multi NSP double-buffered drivers.
# Two VTCM layouts:
#   - Unary  : [ out0 | in0 | out1 | in1 ]                         (4 regions)
#   - Binary : [ out0 | a0 | b0 | out1 | a1 | b1 ]                 (6 regions)
# ===-----------------------------------------------------------------------===#


def elemwise_multi_nsp_impl[
    dtype: DType,
    //,
    func: def[width: SIMDLength](x: SIMD[dtype, width]) thin -> type_of(x),
    num_cores: Int,
](
    out_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var elems_per_core = ceildiv(size, num_cores)
    var start_elem = core_id * elems_per_core
    var elems_this_core = elems_per_core

    if start_elem >= size:
        return
    if start_elem + elems_this_core > size:
        elems_this_core = size - start_elem

    var input_ddr = input_device_ddr.unsafe_offset(start_elem)
    var out_ddr = out_device_ddr.unsafe_offset(start_elem)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var tile_stride = (vtcm.remaining() // 4 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    var max_elems_per_tile = tile_stride
    assert max_elems_per_tile > 0, "elementwise tile does not fit in VTCM"

    if max_elems_per_tile > elems_this_core:
        max_elems_per_tile = elems_this_core

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var input_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = vtcm.alloc(4 * tile_stride)
    input_buf[0] = out_buf[0].unsafe_offset(tile_stride)
    out_buf[1] = input_buf[0].unsafe_offset(tile_stride)
    input_buf[1] = out_buf[1].unsafe_offset(tile_stride)

    var src_dma_handle: Array[UInt32, 2] = [0, 0]
    var dst_dma_handle: Array[UInt32, 2] = [0, 0]

    var prev = 1
    var curr = 0
    var next = 1

    var num_tiles = ceildiv(elems_this_core, max_elems_per_tile)

    # Prime tile 0.
    if thread_id == DMA_THREAD:
        var first_tile_elems = max_elems_per_tile
        if first_tile_elems > elems_this_core:
            first_tile_elems = elems_this_core

        var first_tile_bytes = first_tile_elems * elem_size

        src_dma_handle[curr] = DMAOps.submit_linear(
            thread_id,
            input_ddr.unsafe_bitcast[UInt8](),
            UInt32(first_tile_bytes),
            input_buf[curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )

    for tile in range(num_tiles - 1):
        var curr_tile_elem = tile * max_elems_per_tile
        var curr_tile_elems = max_elems_per_tile
        var curr_tile_bytes = curr_tile_elems * elem_size

        var next_tile_elem = (tile + 1) * max_elems_per_tile
        var next_tile_elems = max_elems_per_tile
        if next_tile_elem + next_tile_elems > elems_this_core:
            next_tile_elems = elems_this_core - next_tile_elem
        var next_tile_bytes = next_tile_elems * elem_size

        if thread_id == DMA_THREAD:
            src_dma_handle[next] = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_offset(next_tile_elem).unsafe_bitcast[UInt8](),
                UInt32(next_tile_bytes),
                input_buf[next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = qshim_udma_wait(src_dma_handle[curr])

        sync_threads(thread_id)

        elemwise[func](
            out_buf[curr],
            input_buf[curr],
            curr_tile_elems,
        )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[curr].unsafe_bitcast[UInt8](),
                UInt32(curr_tile_bytes),
                out_ddr.unsafe_offset(curr_tile_elem).unsafe_bitcast[UInt8](),
                True,
                0,
            )

            if tile != 0:
                _ = qshim_udma_wait(dst_dma_handle[prev])

        prev = curr
        curr = next
        next = prev

    var last_tile = num_tiles - 1
    var last_tile_elem = last_tile * max_elems_per_tile
    var last_tile_elems = elems_this_core - last_tile_elem
    var last_tile_bytes = last_tile_elems * elem_size

    if thread_id == DMA_THREAD:
        _ = qshim_udma_wait(src_dma_handle[curr])

    sync_threads(thread_id)

    elemwise[func](
        out_buf[curr],
        input_buf[curr],
        last_tile_elems,
    )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma_handle[curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[curr].unsafe_bitcast[UInt8](),
            UInt32(last_tile_bytes),
            out_ddr.unsafe_offset(last_tile_elem).unsafe_bitcast[UInt8](),
            True,
            1,
        )

        if num_tiles > 1:
            _ = qshim_udma_wait(dst_dma_handle[prev])

        _ = qshim_udma_wait(dst_dma_handle[curr])
    return


def elemwise_multi_nsp_impl[
    dtype: DType,
    func: def[w: SIMDLength](vec: SIMD[dtype, w]) -> type_of(vec),
    //,
    num_cores: Int,
](
    out_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
    closure: func,
):
    """Closure variant of the unary multi-NSP driver."""
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var elems_per_core = ceildiv(size, num_cores)
    var start_elem = core_id * elems_per_core
    var elems_this_core = elems_per_core

    if start_elem >= size:
        return
    if start_elem + elems_this_core > size:
        elems_this_core = size - start_elem

    var input_ddr = input_device_ddr.unsafe_offset(start_elem)
    var out_ddr = out_device_ddr.unsafe_offset(start_elem)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var tile_stride = (vtcm.remaining() // 4 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    var max_elems_per_tile = tile_stride
    assert max_elems_per_tile > 0, "elementwise tile does not fit in VTCM"

    if max_elems_per_tile > elems_this_core:
        max_elems_per_tile = elems_this_core

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var input_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = vtcm.alloc(4 * tile_stride)
    input_buf[0] = out_buf[0].unsafe_offset(tile_stride)
    out_buf[1] = input_buf[0].unsafe_offset(tile_stride)
    input_buf[1] = out_buf[1].unsafe_offset(tile_stride)

    var src_dma_handle: Array[UInt32, 2] = [0, 0]
    var dst_dma_handle: Array[UInt32, 2] = [0, 0]

    var prev = 1
    var curr = 0
    var next = 1

    var num_tiles = ceildiv(elems_this_core, max_elems_per_tile)

    if thread_id == DMA_THREAD:
        var first_tile_elems = max_elems_per_tile
        if first_tile_elems > elems_this_core:
            first_tile_elems = elems_this_core

        var first_tile_bytes = first_tile_elems * elem_size

        src_dma_handle[curr] = DMAOps.submit_linear(
            thread_id,
            input_ddr.unsafe_bitcast[UInt8](),
            UInt32(first_tile_bytes),
            input_buf[curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )

    for tile in range(num_tiles - 1):
        var curr_tile_elem = tile * max_elems_per_tile
        var curr_tile_elems = max_elems_per_tile
        var curr_tile_bytes = curr_tile_elems * elem_size

        var next_tile_elem = (tile + 1) * max_elems_per_tile
        var next_tile_elems = max_elems_per_tile
        if next_tile_elem + next_tile_elems > elems_this_core:
            next_tile_elems = elems_this_core - next_tile_elem
        var next_tile_bytes = next_tile_elems * elem_size

        if thread_id == DMA_THREAD:
            src_dma_handle[next] = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_offset(next_tile_elem).unsafe_bitcast[UInt8](),
                UInt32(next_tile_bytes),
                input_buf[next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = qshim_udma_wait(src_dma_handle[curr])

        sync_threads(thread_id)

        elemwise(
            out_buf[curr],
            input_buf[curr],
            curr_tile_elems,
            closure,
        )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[curr].unsafe_bitcast[UInt8](),
                UInt32(curr_tile_bytes),
                out_ddr.unsafe_offset(curr_tile_elem).unsafe_bitcast[UInt8](),
                True,
                0,
            )

            if tile != 0:
                _ = qshim_udma_wait(dst_dma_handle[prev])

        prev = curr
        curr = next
        next = prev

    var last_tile = num_tiles - 1
    var last_tile_elem = last_tile * max_elems_per_tile
    var last_tile_elems = elems_this_core - last_tile_elem
    var last_tile_bytes = last_tile_elems * elem_size

    if thread_id == DMA_THREAD:
        _ = qshim_udma_wait(src_dma_handle[curr])

    sync_threads(thread_id)

    elemwise(
        out_buf[curr],
        input_buf[curr],
        last_tile_elems,
        closure,
    )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma_handle[curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[curr].unsafe_bitcast[UInt8](),
            UInt32(last_tile_bytes),
            out_ddr.unsafe_offset(last_tile_elem).unsafe_bitcast[UInt8](),
            True,
            1,
        )

        if num_tiles > 1:
            _ = qshim_udma_wait(dst_dma_handle[prev])

        _ = qshim_udma_wait(dst_dma_handle[curr])
    return


def elemwise_multi_nsp_impl[
    dtype: DType,
    //,
    func: def[width: SIMDLength](
        a: SIMD[dtype, width], b: SIMD[dtype, width]
    ) thin -> type_of(a),
    num_cores: Int,
](
    out_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
):
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var elems_per_core = ceildiv(size, num_cores)
    var start_elem = core_id * elems_per_core
    var elems_this_core = elems_per_core

    if start_elem >= size:
        return
    if start_elem + elems_this_core > size:
        elems_this_core = size - start_elem

    var a_ddr = a_device_ddr.unsafe_offset(start_elem)
    var b_ddr = b_device_ddr.unsafe_offset(start_elem)
    var out_ddr = out_device_ddr.unsafe_offset(start_elem)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var tile_stride = (vtcm.remaining() // 6 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    var max_elems_per_tile = tile_stride
    assert max_elems_per_tile > 0, "binary_elemwise tile does not fit in VTCM"

    if max_elems_per_tile > elems_this_core:
        max_elems_per_tile = elems_this_core

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var a_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var b_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = vtcm.alloc(6 * tile_stride)
    a_buf[0] = out_buf[0].unsafe_offset(tile_stride)
    b_buf[0] = a_buf[0].unsafe_offset(tile_stride)
    out_buf[1] = b_buf[0].unsafe_offset(tile_stride)
    a_buf[1] = out_buf[1].unsafe_offset(tile_stride)
    b_buf[1] = a_buf[1].unsafe_offset(tile_stride)

    var src_a_dma = Array[UInt32, 2](fill=0)
    var src_b_dma = Array[UInt32, 2](fill=0)
    var dst_dma = Array[UInt32, 2](fill=0)

    var prev = 1
    var curr = 0
    var next = 1

    var num_tiles = ceildiv(elems_this_core, max_elems_per_tile)

    if thread_id == DMA_THREAD:
        var first_tile_elems = max_elems_per_tile
        if first_tile_elems > elems_this_core:
            first_tile_elems = elems_this_core

        var first_tile_bytes = UInt32(first_tile_elems * elem_size)

        src_a_dma[curr] = DMAOps.submit_linear(
            thread_id,
            a_ddr.unsafe_bitcast[UInt8](),
            first_tile_bytes,
            a_buf[curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )
        src_b_dma[curr] = DMAOps.submit_linear(
            thread_id,
            b_ddr.unsafe_bitcast[UInt8](),
            first_tile_bytes,
            b_buf[curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )

    for tile in range(num_tiles - 1):
        var curr_tile_elem = tile * max_elems_per_tile
        var curr_tile_elems = max_elems_per_tile
        var curr_tile_bytes = UInt32(curr_tile_elems * elem_size)

        var next_tile_elem = (tile + 1) * max_elems_per_tile
        var next_tile_elems = max_elems_per_tile
        if next_tile_elem + next_tile_elems > elems_this_core:
            next_tile_elems = elems_this_core - next_tile_elem
        var next_tile_bytes = UInt32(next_tile_elems * elem_size)

        if thread_id == DMA_THREAD:
            src_a_dma[next] = DMAOps.submit_linear(
                thread_id,
                a_ddr.unsafe_offset(next_tile_elem).unsafe_bitcast[UInt8](),
                next_tile_bytes,
                a_buf[next].unsafe_bitcast[UInt8](),
                True,
                0,
            )
            src_b_dma[next] = DMAOps.submit_linear(
                thread_id,
                b_ddr.unsafe_offset(next_tile_elem).unsafe_bitcast[UInt8](),
                next_tile_bytes,
                b_buf[next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = qshim_udma_wait(src_a_dma[curr])
            _ = qshim_udma_wait(src_b_dma[curr])

        sync_threads(thread_id)

        elemwise[func](
            out_buf[curr],
            a_buf[curr],
            b_buf[curr],
            curr_tile_elems,
        )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma[curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[curr].unsafe_bitcast[UInt8](),
                curr_tile_bytes,
                out_ddr.unsafe_offset(curr_tile_elem).unsafe_bitcast[UInt8](),
                True,
                0,
            )

            if tile != 0:
                _ = qshim_udma_wait(dst_dma[prev])

        prev = curr
        curr = next
        next = prev

    var last_tile = num_tiles - 1
    var last_tile_elem = last_tile * max_elems_per_tile
    var last_tile_elems = elems_this_core - last_tile_elem
    var last_tile_bytes = UInt32(last_tile_elems * elem_size)

    if thread_id == DMA_THREAD:
        _ = qshim_udma_wait(src_a_dma[curr])
        _ = qshim_udma_wait(src_b_dma[curr])

    sync_threads(thread_id)

    elemwise[func](
        out_buf[curr],
        a_buf[curr],
        b_buf[curr],
        last_tile_elems,
    )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma[curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[curr].unsafe_bitcast[UInt8](),
            last_tile_bytes,
            out_ddr.unsafe_offset(last_tile_elem).unsafe_bitcast[UInt8](),
            True,
            1,
        )

        if num_tiles > 1:
            _ = qshim_udma_wait(dst_dma[prev])

        _ = qshim_udma_wait(dst_dma[curr])


def elemwise_multi_nsp_impl[
    dtype: DType,
    func: def[width: SIMDLength](
        a: SIMD[dtype, width], b: SIMD[dtype, width]
    ) -> type_of(a),
    //,
    num_cores: Int,
](
    out_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
    closure: func,
):
    """Closure variant of the binary multi-NSP driver."""
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var elems_per_core = ceildiv(size, num_cores)
    var start_elem = core_id * elems_per_core
    var elems_this_core = elems_per_core

    if start_elem >= size:
        return
    if start_elem + elems_this_core > size:
        elems_this_core = size - start_elem

    var a_ddr = a_device_ddr.unsafe_offset(start_elem)
    var b_ddr = b_device_ddr.unsafe_offset(start_elem)
    var out_ddr = out_device_ddr.unsafe_offset(start_elem)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var tile_stride = (vtcm.remaining() // 6 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    var max_elems_per_tile = tile_stride
    assert max_elems_per_tile > 0, "binary_elemwise tile does not fit in VTCM"

    if max_elems_per_tile > elems_this_core:
        max_elems_per_tile = elems_this_core

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var a_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var b_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = vtcm.alloc(6 * tile_stride)
    a_buf[0] = out_buf[0].unsafe_offset(tile_stride)
    b_buf[0] = a_buf[0].unsafe_offset(tile_stride)
    out_buf[1] = b_buf[0].unsafe_offset(tile_stride)
    a_buf[1] = out_buf[1].unsafe_offset(tile_stride)
    b_buf[1] = a_buf[1].unsafe_offset(tile_stride)

    var src_a_dma = Array[UInt32, 2](fill=0)
    var src_b_dma = Array[UInt32, 2](fill=0)
    var dst_dma = Array[UInt32, 2](fill=0)

    var prev = 1
    var curr = 0
    var next = 1

    var num_tiles = ceildiv(elems_this_core, max_elems_per_tile)

    if thread_id == DMA_THREAD:
        var first_tile_elems = max_elems_per_tile
        if first_tile_elems > elems_this_core:
            first_tile_elems = elems_this_core

        var first_tile_bytes = UInt32(first_tile_elems * elem_size)

        src_a_dma[curr] = DMAOps.submit_linear(
            thread_id,
            a_ddr.unsafe_bitcast[UInt8](),
            first_tile_bytes,
            a_buf[curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )
        src_b_dma[curr] = DMAOps.submit_linear(
            thread_id,
            b_ddr.unsafe_bitcast[UInt8](),
            first_tile_bytes,
            b_buf[curr].unsafe_bitcast[UInt8](),
            True,
            0,
        )

    for tile in range(num_tiles - 1):
        var curr_tile_elem = tile * max_elems_per_tile
        var curr_tile_elems = max_elems_per_tile
        var curr_tile_bytes = UInt32(curr_tile_elems * elem_size)

        var next_tile_elem = (tile + 1) * max_elems_per_tile
        var next_tile_elems = max_elems_per_tile
        if next_tile_elem + next_tile_elems > elems_this_core:
            next_tile_elems = elems_this_core - next_tile_elem
        var next_tile_bytes = UInt32(next_tile_elems * elem_size)

        if thread_id == DMA_THREAD:
            src_a_dma[next] = DMAOps.submit_linear(
                thread_id,
                a_ddr.unsafe_offset(next_tile_elem).unsafe_bitcast[UInt8](),
                next_tile_bytes,
                a_buf[next].unsafe_bitcast[UInt8](),
                True,
                0,
            )
            src_b_dma[next] = DMAOps.submit_linear(
                thread_id,
                b_ddr.unsafe_offset(next_tile_elem).unsafe_bitcast[UInt8](),
                next_tile_bytes,
                b_buf[next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = qshim_udma_wait(src_a_dma[curr])
            _ = qshim_udma_wait(src_b_dma[curr])

        sync_threads(thread_id)

        elemwise(
            out_buf[curr],
            a_buf[curr],
            b_buf[curr],
            curr_tile_elems,
            closure,
        )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma[curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[curr].unsafe_bitcast[UInt8](),
                curr_tile_bytes,
                out_ddr.unsafe_offset(curr_tile_elem).unsafe_bitcast[UInt8](),
                True,
                0,
            )

            if tile != 0:
                _ = qshim_udma_wait(dst_dma[prev])

        prev = curr
        curr = next
        next = prev

    var last_tile = num_tiles - 1
    var last_tile_elem = last_tile * max_elems_per_tile
    var last_tile_elems = elems_this_core - last_tile_elem
    var last_tile_bytes = UInt32(last_tile_elems * elem_size)

    if thread_id == DMA_THREAD:
        _ = qshim_udma_wait(src_a_dma[curr])
        _ = qshim_udma_wait(src_b_dma[curr])

    sync_threads(thread_id)

    elemwise(
        out_buf[curr],
        a_buf[curr],
        b_buf[curr],
        last_tile_elems,
        closure,
    )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        dst_dma[curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[curr].unsafe_bitcast[UInt8](),
            last_tile_bytes,
            out_ddr.unsafe_offset(last_tile_elem).unsafe_bitcast[UInt8](),
            True,
            1,
        )

        if num_tiles > 1:
            _ = qshim_udma_wait(dst_dma[prev])

        _ = qshim_udma_wait(dst_dma[curr])


# ===-----------------------------------------------------------------------===#
# Host wrappers — gelu / scale / add / elemwise_func.
# ===-----------------------------------------------------------------------===#


def gelu_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
):
    elemwise_multi_nsp_impl[dtype=dtype, gelu_op[dtype=dtype, _], num_cores](
        output, input, size
    )


def gelu[
    dtype: DType,
    //,
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
    ctx: DeviceContext,
) raises:
    comptime func = gelu_kernel[dtype=dtype, num_cores]

    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        input,
        size,
    )


# ===-----------------------------------------------------------------------===#
# Fused gate/up activation — `prod = act(gate, up, gelu_scale)`, by default
# `gelu(gate) * (up * gelu_scale)`.
#
# Collapses the MLP `split -> gelu -> *(up*scale)` chain into one pointwise op.
# `_gelu_gate_up_prod_row` is the shared per-row kernel used by BOTH the folded
# decode gemv (`gemv_impl[fold_gelu_gate_up=True]`, one row in VTCM) and the
# general-M kernel below (chunks of rows in VTCM). fp16 throughout. NOT
# bit-identical to the graph's fused `gelu_tanh` activation lowering: this
# hand-written fp16 gelu rounds ~1e-3 differently (correlation 1.0 with fp32).
# Target: QAIC / Dragonfly NPU (16 NSP, 4 HVX + 1 HMX/DMA thread/core).
# ===-----------------------------------------------------------------------===#


# The fused MoE's `ffn_act_type` and `ffn_gelu_tanh` are aliases of the next two
# definitions. They are here because that module imports this one.
comptime gate_up_act_type = def[w: SIMDLength](
    SIMD[.float16, w], SIMD[.float16, w], SIMD[.float16, w]
) thin -> SIMD[.float16, w]
"""Gated activation `(gate, up, scale) -> out`; thin so it can ride as a
comptime parameter."""


@inline(.always)
def gelu_tanh_gate_up[
    w: SIMDLength
](
    gate: SIMD[.float16, w], up: SIMD[.float16, w], scale: SIMD[.float16, w]
) -> SIMD[.float16, w]:
    """Computes `gelu_tanh(gate) * (up * scale)`. The fused MoE's default
    activation is this function, so its operation order must not change."""
    return gelu_op(gate) * (up * scale)


# `hexagon_hvx` is load-bearing (mirrors `elemwise`):
# inlining this SIMD-unrolled compute into a caller's runtime driver loop (the
# gemv K-loop or the prefill row loop) hangs the Dragonfly JIT.
@__llvm_metadata(`llvm.hexagon_hvx`)
def _gelu_gate_up_prod_row[
    dtype: DType,
    //,
    gelu_scale: Float64,
    act: gate_up_act_type = gelu_tanh_gate_up,
](
    prod: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
):
    """`prod[k] = act(gate_up[k], gate_up[K+k], gelu_scale)` for one row: by
    default `gelu(gate_up[k]) * (gate_up[K+k] * gelu_scale)`.

    `gate_up` is one row laid out `[gate(0:K) | up(K:2K)]`; `prod` is `[K]`. Pure
    pointwise — no reduction, no cross-thread dependency — so a caller needs no
    sync of its own. The default reuses `gelu_op` and multiplies in fp16 in the
    same order as the `gelu(gate) * (up * scale)` chain: bit-exact vs a device
    reference using the same `gelu_op`, but NOT bit-identical to the compiler's
    `gelu_tanh` lowering (~1e-3 fp16). Works on VTCM or DDR pointers.

    Constraints:
        `K` must be a multiple of the HVX vector width, and `dtype` must be
        `float16`, the type of every gated activation.
    """
    comptime assert dtype == .float16, "the gated activations are fp16"
    comptime SIMD_W = simd_width_of[dtype, target=default_qaic_accelerator()]()
    var prod_f16 = prod.unsafe_bitcast[Float16]()
    var gate_up_f16 = gate_up.unsafe_bitcast[Float16]()
    var scale_v = SIMD[.float16, SIMD_W](Float16(gelu_scale))
    for kv in range(K // SIMD_W):
        var off = kv * SIMD_W
        var g = gate_up_f16.unsafe_load[width=SIMD_W](off)
        var u = gate_up_f16.unsafe_load[width=SIMD_W](K + off)
        prod_f16.unsafe_store[width=SIMD_W](off, act(g, u, scale_v))


# The most vectors of `prod` one chunk holds. A chunk's `gate`, `up` and `prod`
# each fit one linear DMA descriptor (16 KiB of fp16), and two chunks per
# compute thread use 384 KiB of a core's VTCM.
comptime _GELU_GATE_UP_CHUNK_VECTORS = 128


def gelu_gate_up_prod_num_cores[
    dtype: DType, num_cores: Int
](M: Int, K: Int) -> Int:
    """Returns how many cores `gelu_gate_up_prod_impl[num_cores=num_cores]`
    gives work to, at least one."""
    var num_vectors = M * ceildiv(K, HVX_VECTOR_SIZE // size_of[dtype]())
    if num_vectors == 0:
        return 1
    return ceildiv(num_vectors, ceildiv(num_vectors, num_cores))


@always_inline
def _gelu_gate_up_chunk_vectors(pos: Int, end: Int, row_vectors: Int) -> Int:
    """Returns the length of the chunk at flat vector `pos`: it stops at `end`,
    at the end of its row, or at the chunk limit."""
    return min(
        min(end - pos, row_vectors - pos % row_vectors),
        _GELU_GATE_UP_CHUNK_VECTORS,
    )


@always_inline
def _gelu_gate_up_chunk_elements(
    pos: Int, length: Int, K: Int, vector_width: Int
) -> Tuple[Int, Int, Int]:
    """Returns the row of the chunk of `length` vectors at flat vector `pos`,
    its first element in that row, and how many elements it holds. The last
    vector of a row is partial when `K` is not a whole number of vectors, so
    a chunk that ends such a row holds fewer elements than its vectors do."""
    var row, col_vector = divmod(pos, ceildiv(K, vector_width))
    var col = col_vector * vector_width
    return (row, col, min(length * vector_width, K - col))


@always_inline
def _load_gelu_gate_up_chunk[
    dtype: DType
](
    dma_thread: UInt32,
    gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    row_stride: Int,
    first_column: Int,
    pos: Int,
    length: Int,
    buffer: Pointer[UInt8, MutUnsafeAnyOrigin],
) -> UInt32:
    """Starts the DMA of the `gate` and `up` slices of the chunk at flat vector
    `pos` into `buffer`, and returns its handle. `up` starts `length` vectors
    after `gate`, also when the chunk's last vector is partial."""
    comptime VECTOR_WIDTH = HVX_VECTOR_SIZE // size_of[dtype]()
    var row, col, count = _gelu_gate_up_chunk_elements(
        pos, length, K, VECTOR_WIDTH
    )
    return DMAOps.submit_2d(
        dma_thread,
        gate_up.unsafe_offset(
            row * row_stride + first_column + col
        ).unsafe_bitcast[UInt8](),
        buffer,
        2,
        UInt32(count * size_of[dtype]()),
        UInt32(length * HVX_VECTOR_SIZE),
        UInt32(K * size_of[dtype]()),
        0,
    )


def gelu_gate_up_prod_impl[
    dtype: DType,
    //,
    num_cores: Int,
    gelu_scale: Float64,
    act: gate_up_act_type = gelu_tanh_gate_up,
](
    prod: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    row_stride: Int,
    first_column: Int,
):
    """General-M `prod[m, k] = act(gate_up[m, c+k], gate_up[m, c+K+k], scale)`
    with `c = first_column`: by default
    `gelu(gate_up[m, c+k]) * (gate_up[m, c+K+k] * scale)`. Row `m` of `gate_up`
    starts `m * row_stride` elements in, so `gate` and `up` can be columns of
    a wider tensor.

    Splits the HVX vectors of `prod`, in row-major order, into
    contiguous ranges: one per core, then one per HVX thread of the core, so
    that every HVX thread has work even when `M` is 1. A thread walks its range
    in chunks that stay within one row. For each chunk it DMAs the row's `gate`
    and `up` slices into VTCM side by side, runs `_gelu_gate_up_prod_row` on
    them, and DMAs `prod` back, loading the next chunk while it computes this
    one. When the rows divide evenly among the threads, as at prefill sizes,
    each thread's range is whole rows.

    A row whose length is not a whole number of vectors ends in a partial
    vector. A thread copies only that vector's elements in and out, and
    computes the whole vector in VTCM.

    Threads share no data, so the kernel has no barrier. Each thread moves its
    own data on its own DMA queue, and the HMX/DMA threads have no work.
    """
    comptime DTYPE_SIZE = size_of[dtype]()
    comptime VECTOR_WIDTH = HVX_VECTOR_SIZE // DTYPE_SIZE
    comptime CHUNK_BYTES = _GELU_GATE_UP_CHUNK_VECTORS * HVX_VECTOR_SIZE
    # A buffer holds a chunk's `[gate | up]` and then its `prod`.
    comptime BUFFER_BYTES = 3 * CHUNK_BYTES

    var thread_id = Int(npu_thread_idx())
    if thread_id >= Int(NUM_COMPUTE_THREADS):
        return

    var row_vectors = ceildiv(K, VECTOR_WIDTH)
    var num_vectors = M * row_vectors
    var core_vectors = ceildiv(num_vectors, num_cores)
    var core_start = Int(npu_core_idx()) * core_vectors
    var core_end = min(core_start + core_vectors, num_vectors)
    var thread_vectors = ceildiv(
        core_end - core_start, Int(NUM_COMPUTE_THREADS)
    )
    var start = core_start + thread_id * thread_vectors
    var end = min(start + thread_vectors, core_end)
    if start >= end:
        return

    var vtcm = VTCMAllocator()
    var ring = vtcm.alloc(Int(NUM_COMPUTE_THREADS) * 2 * BUFFER_BYTES)
    var buffers: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2] = [
        ring.unsafe_offset(thread_id * 2 * BUFFER_BYTES),
        ring.unsafe_offset((thread_id * 2 + 1) * BUFFER_BYTES),
    ]
    var dma_thread = UInt32(thread_id)

    var pos = start
    var length = _gelu_gate_up_chunk_vectors(pos, end, row_vectors)
    var load_handle = _load_gelu_gate_up_chunk(
        dma_thread,
        gate_up,
        K,
        row_stride,
        first_column,
        pos,
        length,
        buffers[0],
    )
    var store_handles: Array[UInt32, 2] = [0, 0]
    var has_store: Array[Bool, 2] = [False, False]
    var curr = 0
    while pos < end:
        var next = 1 - curr
        var next_pos = pos + length
        var next_length = 0
        var next_load_handle: UInt32 = 0
        if next_pos < end:
            if has_store[next]:
                _ = DMAOps.wait(store_handles[next])
                has_store[next] = False
            next_length = _gelu_gate_up_chunk_vectors(
                next_pos, end, row_vectors
            )
            next_load_handle = _load_gelu_gate_up_chunk(
                dma_thread,
                gate_up,
                K,
                row_stride,
                first_column,
                next_pos,
                next_length,
                buffers[next],
            )

        _ = DMAOps.wait(load_handle)
        var chunk_prod = buffers[curr].unsafe_offset(2 * CHUNK_BYTES)
        _gelu_gate_up_prod_row[gelu_scale=gelu_scale, act=act](
            chunk_prod.unsafe_bitcast[Scalar[dtype]](),
            buffers[curr].unsafe_bitcast[Scalar[dtype]](),
            length * VECTOR_WIDTH,
        )
        var row, col, count = _gelu_gate_up_chunk_elements(
            pos, length, K, VECTOR_WIDTH
        )
        store_handles[curr] = DMAOps.submit_linear(
            dma_thread,
            chunk_prod,
            UInt32(count * DTYPE_SIZE),
            prod.unsafe_offset(row * K + col).unsafe_bitcast[UInt8](),
            True,
            0,
        )
        has_store[curr] = True

        load_handle = next_load_handle
        pos = next_pos
        length = next_length
        curr = next

    for b in range(2):
        if has_store[b]:
            _ = DMAOps.wait(store_handles[b])


@inline(.never)
def gelu_gate_up_prod_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    gelu_scale: Float64,
    act: gate_up_act_type = gelu_tanh_gate_up,
](
    prod: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
):
    gelu_gate_up_prod_impl[num_cores, gelu_scale=gelu_scale, act=act](
        prod, gate_up, M, K, 2 * K, 0
    )


@inline(.never)
def gate_up_prod_strided_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    gelu_scale: Float64,
    act: gate_up_act_type,
](
    prod: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    row_stride: Int,
    first_column: Int,
):
    """`gelu_gate_up_prod_kernel` on `gate` and `up` columns that start at
    `first_column` of rows `row_stride` elements apart."""
    gelu_gate_up_prod_impl[num_cores, gelu_scale=gelu_scale, act=act](
        prod, gate_up, M, K, row_stride, first_column
    )


def gelu_gate_up_prod[
    dtype: DType,
    //,
    num_cores: Int,
    gelu_scale: Float64,
    act: gate_up_act_type = gelu_tanh_gate_up,
](
    prod: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    ctx: DeviceContext,
) raises:
    """Materialize `prod = act(gate, up, gelu_scale)`, by default
    `gelu(gate) * (up * gelu_scale)`, from `gate_up` `[M, 2*K]` into `prod`
    `[M, K]` in one device submit."""
    comptime func = gelu_gate_up_prod_kernel[
        dtype=dtype, num_cores=num_cores, gelu_scale=gelu_scale, act=act
    ]

    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        prod,
        gate_up,
        M,
        K,
    )


def elemwise_kernel[
    dtype: DType,
    //,
    func: def[width: SIMDLength](vec: SIMD[dtype, width]) thin -> type_of(vec),
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
):
    elemwise_multi_nsp_impl[dtype=dtype, func, num_cores](output, input, size)


def elemwise_kernel[
    dtype: DType,
    //,
    func: def[width: SIMDLength](
        a: SIMD[dtype, width], b: SIMD[dtype, width]
    ) thin -> SIMD[dtype, width],
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
):
    elemwise_multi_nsp_impl[dtype=dtype, func, num_cores](
        output, a_device_ddr, b_device_ddr, size
    )


def elemwise_func[
    dtype: DType,
    //,
    func: def[_dtype: DType, //, width: SIMDLength](
        vec: SIMD[dtype, width]
    ) thin -> type_of(vec),
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
    ctx: DeviceContext,
) raises:
    comptime kernel = elemwise_kernel[
        dtype=dtype, func[_dtype=dtype, _], num_cores
    ]

    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        input,
        size,
    )


def scale_op[
    dtype: DType,
    //,
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
    scale_val: Scalar[dtype],
):
    """Closure-bound scale: `out[i] = scale_val * in[i]`."""

    def _scale_op[
        _width: SIMDLength
    ](x: SIMD[dtype, _width]) {var scale_val} -> type_of(x):
        return x * SIMD[dtype, _width](scale_val)

    elemwise_multi_nsp_impl[dtype=dtype, num_cores](
        output, input, size, _scale_op
    )


def scale[
    dtype: DType,
    //,
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
    scale_val: Scalar[dtype],
    ctx: DeviceContext,
) raises:
    """Element-wise scale: `out[i] = scale_val * in[i]`."""
    comptime func = scale_op[dtype=dtype, num_cores]

    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        input,
        size,
        scale_val,
    )


def add[
    dtype: DType,
    //,
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    size: Int,
    ctx: DeviceContext,
) raises:
    """Elementwise add (residual): `output[i] = a[i] + b[i]`."""
    comptime func = elemwise_kernel[
        dtype=dtype, SIMD[dtype, _].__add__, num_cores
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        a,
        b,
        size,
    )


# ===-----------------------------------------------------------------------===#
# TileTensor wrappers.
# ===-----------------------------------------------------------------------===#


def scale[
    dtype: DType,
    input_layout: TensorLayout,
    output_layout: TensorLayout,
    //,
    num_cores: Int,
](
    ctx: DeviceContext,
    output: TileTensor[dtype, output_layout, origin=MutUnsafeAnyOrigin],
    input: TileTensor[dtype, input_layout, origin=MutUnsafeAnyOrigin],
    scale_val: Scalar[dtype],
) raises:
    """TileTensor wrapper for `scale`. Derives element count from the layout."""
    var size = output.num_elements()
    assert size == input.num_elements(), "scale shape mismatch"

    comptime func = scale_op[dtype=dtype, num_cores]

    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output.as_unsafe_any_origin().unsafe_ptr(),
        input.as_unsafe_any_origin().unsafe_ptr(),
        size,
        scale_val,
    )


def elemwise_func[
    dtype: DType,
    input_layout: TensorLayout,
    output_layout: TensorLayout,
    //,
    func: def[_dtype: DType, //, width: SIMDLength](
        vec: SIMD[dtype, width]
    ) thin -> type_of(vec),
    num_cores: Int,
](
    ctx: DeviceContext,
    output: TileTensor[dtype, output_layout, origin=MutUnsafeAnyOrigin],
    input: TileTensor[dtype, input_layout, origin=MutUnsafeAnyOrigin],
) raises:
    """TileTensor wrapper for `elemwise_func`."""
    var size = output.num_elements()
    assert size == input.num_elements(), "shape mismatch"

    comptime kernel = elemwise_kernel[
        dtype=dtype, func[_dtype=dtype, _], num_cores
    ]

    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output.as_unsafe_any_origin().unsafe_ptr(),
        input.as_unsafe_any_origin().unsafe_ptr(),
        size,
    )


# ===-----------------------------------------------------------------------===#
# bias_add — `out[r, c] = a[r, c] + bias[c]`.
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _bias_add_row[
    dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
):
    comptime width = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime unrolled_size = width * unroll

    var hw_width_elems = (length // width) * width
    var unrolled_elems = (length // unrolled_size) * unrolled_size
    var tail_elems = length - hw_width_elems
    var has_tail = tail_elems > 0
    var mask = pred[width](tail_elems)

    for i in range(0, unrolled_elems, unrolled_size):
        comptime for k in range(unroll):
            var av = a.unsafe_load[width](i + k * width)
            var bv = bias.unsafe_load[width](i + k * width)
            output.unsafe_store[width](i + k * width, av + bv)

    for i in range(unrolled_elems, hw_width_elems, width):
        var av = a.unsafe_load[width](i)
        var bv = bias.unsafe_load[width](i)
        output.unsafe_store[width](i, av + bv)

    if has_tail:
        var av = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(a.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        var bv = masked_load[
            dtype=dtype,
            size=width,
            alignment=align_of[dtype](),
        ](
            addr=(bias.unsafe_offset(hw_width_elems)),
            mask=mask,
            passthrough=SIMD[dtype, width](0),
        )
        masked_store[size=width, alignment=align_of[dtype]()](
            value=av + bv,
            addr=(output.unsafe_offset(hw_width_elems)),
            mask=mask,
        )


@inline(.always)
def _bias_add_tile[
    dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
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

    for r in range(start_row, end_row):
        _bias_add_row[dtype, unroll](
            output.unsafe_offset(r * length),
            a.unsafe_offset(r * length),
            bias,
            length,
        )


@inline(.always)
def bias_add_impl[
    dtype: DType,
    //,
    num_cores: Int,
](
    a_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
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

    var input_ddr = a_device_ddr.unsafe_offset(start_row * length)
    var output_ddr = output_device_ddr.unsafe_offset(start_row * length)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var row_bytes = length * elem_size

    assert row_bytes <= vtcm.size, "length too large for VTCM"

    # VTCM layout: [ bias | out0 | in0 | out1 | in1 ]
    var bias_vtcm = vtcm.alloc(length)

    var tile_stride = (vtcm.remaining() // 4 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    assert tile_stride >= length, "row too wide for VTCM after bias"

    var max_rows_per_tile = tile_stride // length
    if max_rows_per_tile > rows_this_core:
        max_rows_per_tile = rows_this_core

    var tile_elems = max_rows_per_tile * length
    var tile_bytes = tile_elems * elem_size
    var tile_base = vtcm.alloc(tile_elems)

    var out_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var in_buf = Array[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )

    out_buf[0] = tile_base
    in_buf[0] = out_buf[0].unsafe_offset(tile_stride)
    out_buf[1] = in_buf[0].unsafe_offset(tile_stride)
    in_buf[1] = out_buf[1].unsafe_offset(tile_stride)

    if thread_id == DMA_THREAD:
        var bh = DMAOps.submit_linear(
            thread_id,
            bias_device_ddr.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            bias_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(bh)

    sync_threads(thread_id)

    var num_tiles = ceildiv(rows_this_core, max_rows_per_tile)
    var last_tile_rows = rows_this_core - max_rows_per_tile * (num_tiles - 1)
    var last_tile_bytes = UInt32(last_tile_rows * row_bytes)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)

    if thread_id == DMA_THREAD:
        var first_bytes = UInt32(tile_bytes)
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

    for tile in range(num_tiles - 1):
        if thread_id == DMA_THREAD:
            var prefetch_bytes = UInt32(tile_bytes)
            if tile == num_tiles - 2:
                prefetch_bytes = last_tile_bytes

            src_dma_handle[buf.next] = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    (tile + 1) * tile_bytes
                ),
                prefetch_bytes,
                in_buf[buf.next].unsafe_bitcast[UInt8](),
                True,
                0,
            )

            _ = DMAOps.wait(src_dma_handle[buf.curr])

        sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            _bias_add_tile[dtype](
                out_buf[buf.curr],
                in_buf[buf.curr],
                bias_vtcm,
                max_rows_per_tile,
                length,
                thread_id,
            )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            dst_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[buf.curr].unsafe_bitcast[UInt8](),
                UInt32(tile_bytes),
                output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    tile * tile_bytes
                ),
                True,
                0,
            )

            if tile != 0:
                _ = DMAOps.wait(dst_dma_handle[buf.prev])

        buf.toggle()

    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])

    sync_threads(thread_id)

    if thread_id != DMA_THREAD:
        _bias_add_tile[dtype](
            out_buf[buf.curr],
            in_buf[buf.curr],
            bias_vtcm,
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
                (num_tiles - 1) * tile_bytes
            ),
            True,
            1,
        )

        if num_tiles > 1:
            _ = DMAOps.wait(dst_dma_handle[buf.prev])

        _ = DMAOps.wait(dst_dma_handle[buf.curr])


def bias_add_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    a_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
):
    bias_add_impl[dtype=dtype, num_cores](
        a_device_ddr,
        output_device_ddr,
        bias_device_ddr,
        num_rows,
        length,
    )


def bias_add[
    dtype: DType,
    //,
    num_cores: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    ctx: DeviceContext,
) raises:
    comptime func = bias_add_kernel[dtype=dtype, num_cores]

    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        a,
        output,
        bias,
        num_rows,
        length,
    )
