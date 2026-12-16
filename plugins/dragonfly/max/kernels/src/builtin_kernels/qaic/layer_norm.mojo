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

from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import NPUExecutionConfiguration

from qaic_std.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
    num_hvx_threads,
)
from qaic_std.vtcm import VTCMAllocator

from layout import TileTensor, TensorLayout
from max.gpu.host import DeviceContext, DeviceBuffer

from ._device import DRAGONFLY
from .utils import DoubleBufferState, DRAGONFLY_NUM_CORES
from qaic_std.dma import DMAOps
from qaic_max.sync import sync_threads
from .softmax.exp import pred
from .softmax.reduce import reduce_add, reduce_tuple
from .softmax.only_softmax import get_unroll_factor

from std.collections import Array
from std.math import ceildiv, sqrt
from std.sys import size_of, simd_width_of, masked_load, masked_store, align_of
from std.utils import StaticTuple
from std.utils.numerics import max_finite

comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


@align(128)
struct LayerNorm3Pass[
    dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
]:
    """Three-pass layer normalization for a single row.

    Pass 1: mean   = sum(x) / N            — float32 accumulator
    Pass 2: var    = sum((x-mean)^2) / N   — float32 accumulator
    Pass 3: out[i] = (x[i]-mean) / sqrt(var+eps) * gamma[i] + beta[i]
    """

    comptime width = simd_width_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime unrolled_size = Self.width * Self.unroll

    var hw_width_elems: Int
    var unrolled_elems: Int
    var has_tail: Bool
    var tail_elems: Int
    var mask: SIMD[.bool, Self.width]
    var length: Int
    var epsilon: Float32

    @inline(.always)
    def __init__(out self, length: Int, epsilon: Float32):
        self.length = length
        self.epsilon = epsilon
        self.hw_width_elems = (length // Self.width) * Self.width
        self.unrolled_elems = (
            length // Self.unrolled_size
        ) * Self.unrolled_size
        self.tail_elems = length - self.hw_width_elems
        self.has_tail = self.tail_elems > 0
        self.mask = pred[Self.width](self.tail_elems)

    # ===-----------------------------------------------------------------------===
    # Pass 1: mean = sum(x) / N    (float32 accumulator)
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def pass1(
        self, input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]
    ) -> SIMD[Self.dtype, Self.width]:
        var unrolled_acc: StaticTuple[
            SIMD[.float32, Self.width], Self.unroll
        ] = {fill = SIMD[.float32, Self.width](0)}

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                unrolled_acc[k] += input.unsafe_load[Self.width](
                    i + k * Self.width
                ).cast[.float32]()

        var running_acc = reduce_tuple[SIMD.__add__](unrolled_acc)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            running_acc += input.unsafe_load[Self.width](i).cast[.float32]()

        # Tail: passthrough=0 so invalid lanes contribute 0 to the sum.
        if self.has_tail:
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            running_acc += vec.cast[.float32]()

        var mean_f32 = reduce_add(running_acc)[0] / Float32(self.length)
        return SIMD[Self.dtype, Self.width](mean_f32.cast[Self.dtype]())

    # ===-----------------------------------------------------------------------===
    # Pass 2: var = sum((x - mean)^2) / N    (float32 accumulator)
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def pass2(
        self,
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        mean: SIMD[Self.dtype, Self.width],
    ) -> Float32:
        var mean_f32 = mean.cast[.float32]()
        var unrolled_acc: StaticTuple[
            SIMD[.float32, Self.width], Self.unroll
        ] = {fill = SIMD[.float32, Self.width](0)}

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var vec = (
                    input.unsafe_load[Self.width](i + k * Self.width).cast[
                        DType.float32
                    ]()
                    - mean_f32
                )
                unrolled_acc[k] += vec * vec

        var running_acc = reduce_tuple[SIMD.__add__](unrolled_acc)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var vec = (
                input.unsafe_load[Self.width](i).cast[.float32]() - mean_f32
            )
            running_acc += vec * vec

        if self.has_tail:
            var vec_dtype = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=mean,
            )
            var diff = vec_dtype.cast[.float32]() - mean_f32
            running_acc += diff * diff

        # Left in float32: rounded to fp16, a variance near the subnormal range
        # loses enough precision to swamp a small epsilon.
        return reduce_add(running_acc)[0] / Float32(self.length)

    # ===-----------------------------------------------------------------------===
    # Pass 3: out[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i]
    # ===-----------------------------------------------------------------------===

    # Normalizing before the gamma multiply keeps fp16 finite for a gamma
    # above 1 on a large row: `gamma * (x - mean)` can pass 65504 before
    # `inv_std` brings it down.
    @inline(.always)
    def pass3(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        beta: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        mean: SIMD[Self.dtype, Self.width],
        inv_std: SIMD[Self.dtype, Self.width],
    ):
        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var x = input.unsafe_load[Self.width](i + k * Self.width)
                var g = gamma.unsafe_load[Self.width](i + k * Self.width)
                var b = beta.unsafe_load[Self.width](i + k * Self.width)
                output.unsafe_store[Self.width](
                    i + k * Self.width, (x - mean) * inv_std * g + b
                )

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var x = input.unsafe_load[Self.width](i)
            var g = gamma.unsafe_load[Self.width](i)
            var b = beta.unsafe_load[Self.width](i)
            output.unsafe_store[Self.width](i, (x - mean) * inv_std * g + b)

        if self.has_tail:
            var x = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var g = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=gamma.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var b = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=beta.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            masked_store[size=Self.width, alignment=align_of[Self.dtype]()](
                value=(x - mean) * inv_std * g + b,
                addr=output.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
            )

    # ===-----------------------------------------------------------------------===
    # Gated pass 1: r[i] = residual[i] + gate[i] * update[i]; mean = sum(r) / N
    # ===-----------------------------------------------------------------------===

    @staticmethod
    @inline(.always)
    def _gated[
        clamp: Bool
    ](
        residual: SIMD[Self.dtype, Self.width],
        gate: SIMD[Self.dtype, Self.width],
        update: SIMD[Self.dtype, Self.width],
    ) -> SIMD[Self.dtype, Self.width]:
        var r = residual + gate * update
        comptime if clamp:
            var limit = SIMD[Self.dtype, Self.width](max_finite[Self.dtype]())
            r = r.clamp(-limit, limit)
        return r

    @inline(.always)
    def gated_residual_pass1[
        clamp: Bool
    ](
        self,
        residual_out: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        residual_in: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        update: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gate: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
    ) -> SIMD[Self.dtype, Self.width]:
        """Writes `residual_in + gate * update` to `residual_out`, clamped to
        the dtype's finite range if `clamp`, and returns its mean."""
        var unrolled_acc: StaticTuple[
            SIMD[.float32, Self.width], Self.unroll
        ] = {fill = SIMD[.float32, Self.width](0)}

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var j = i + k * Self.width
                var r = Self._gated[clamp](
                    residual_in.unsafe_load[Self.width](j),
                    gate.unsafe_load[Self.width](j),
                    update.unsafe_load[Self.width](j),
                )
                residual_out.unsafe_store[Self.width](j, r)
                unrolled_acc[k] += r.cast[.float32]()

        var running_acc = reduce_tuple[SIMD.__add__](unrolled_acc)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var r = Self._gated[clamp](
                residual_in.unsafe_load[Self.width](i),
                gate.unsafe_load[Self.width](i),
                update.unsafe_load[Self.width](i),
            )
            residual_out.unsafe_store[Self.width](i, r)
            running_acc += r.cast[.float32]()

        # Tail: zero passthroughs give r = 0 in the invalid lanes, which adds
        # nothing to the sum.
        if self.has_tail:
            var h = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=residual_in.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var g = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=gate.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var u = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=update.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var r = Self._gated[clamp](h, g, u)
            masked_store[size=Self.width, alignment=align_of[Self.dtype]()](
                value=r,
                addr=residual_out.unsafe_offset(self.hw_width_elems),
                mask=self.mask,
            )
            running_acc += r.cast[.float32]()

        var mean_f32 = reduce_add(running_acc)[0] / Float32(self.length)
        return SIMD[Self.dtype, Self.width](mean_f32.cast[Self.dtype]())

    @inline(.always)
    def normalize(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        beta: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        mean: SIMD[Self.dtype, Self.width],
    ):
        """Runs passes 2 and 3 on a row whose mean is known."""
        var variance = self.pass2(input, mean)

        # Past `Self.dtype`'s maximum, `inv_std` would round to inf, and a
        # constant row's `(x - mean) * inv_std` would be `0 * inf`. In fp16 only
        # an epsilon below about 2.3e-10 gets there.
        var inv_std_f32 = min(
            Float32(1) / sqrt(variance + self.epsilon),
            max_finite[Self.dtype]().cast[.float32](),
        )
        var inv_std = SIMD[Self.dtype, Self.width](inv_std_f32)

        self.pass3(output, input, gamma, beta, mean, inv_std)

    @inline(.always)
    def __call__(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        beta: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
    ):
        self.normalize(output, input, gamma, beta, self.pass1(input))


@inline(.always)
def _thread_rows(num_rows: Int, thread_id: UInt32) -> Tuple[Int, Int]:
    """Returns the `[start, end)` rows of a tile that a compute thread owns:
    empty for the DMA thread and for threads past the last row."""
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return (0, 0)
    var rows_per_thread = ceildiv(num_rows, Int(NUM_COMPUTE_THREADS))
    var start_row = min(Int(thread_id) * rows_per_thread, num_rows)
    return (start_row, min(start_row + rows_per_thread, num_rows))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _layer_norm[
    dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    thread_id: UInt32,
):
    var start_row, end_row = _thread_rows(num_rows, thread_id)
    var kernel = LayerNorm3Pass[dtype, unroll](length, epsilon)
    for i in range(start_row, end_row):
        kernel(
            output.unsafe_offset(i * length),
            input.unsafe_offset(i * length),
            gamma,
            beta,
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _layer_norm_gated_residual[
    dtype: DType,
    clamp: Bool,
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    update: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    thread_id: UInt32,
):
    var start_row, end_row = _thread_rows(num_rows, thread_id)
    var kernel = LayerNorm3Pass[dtype, unroll](length, epsilon)
    for i in range(start_row, end_row):
        var row = i * length
        var mean = kernel.gated_residual_pass1[clamp](
            residual_out.unsafe_offset(row),
            residual_in.unsafe_offset(row),
            update.unsafe_offset(row),
            gate,
        )
        kernel.normalize(
            output.unsafe_offset(row),
            residual_out.unsafe_offset(row),
            gamma,
            beta,
            mean,
        )


@inline(.always)
def _normalize_tile[
    dtype: DType,
    //,
    gated: Bool,
    clamp: Bool,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    update: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    thread_id: UInt32,
):
    """Normalizes this compute thread's rows of a VTCM tile, after the gated
    residual add if `gated`. Without `gated`, `residual_out`, `update` and
    `gate` are not read or written."""
    comptime if gated:
        _layer_norm_gated_residual[dtype, clamp](
            output,
            residual_out,
            input,
            update,
            gate,
            gamma,
            beta,
            num_rows,
            length,
            epsilon,
            thread_id,
        )
    else:
        _layer_norm[dtype](
            output, input, gamma, beta, num_rows, length, epsilon, thread_id
        )


@inline(.always)
def _layer_norm_pipeline[
    dtype: DType,
    //,
    num_cores: Int,
    gated: Bool,
    clamp: Bool,
](
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    update_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
):
    """Streams this core's rows through VTCM in double-buffered tiles and
    normalizes them.

    With `gated`, `input` is the residual, and each row is first replaced by
    `input + gate * update` (clamped if `clamp`), which is also written to
    `residual_out`. Without it, `residual_out`, `update` and `gate` are not
    read or written.
    """
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    comptime Ptr = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    # Each buffer holds the output and input regions, then, gated, the update
    # and residual output regions.
    comptime regions_per_buffer = 4 if gated else 2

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
    var output_ddr = output_device_ddr.unsafe_offset(start_row * length)
    var update_ddr = update_device_ddr.unsafe_offset(start_row * length)
    var residual_out_ddr = residual_out_device_ddr.unsafe_offset(
        start_row * length
    )

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var row_bytes = length * elem_size

    assert row_bytes <= vtcm.size, "hidden_size too large for VTCM"

    # VTCM layout: [ gamma | beta | gate (gated) | buffer 0 | buffer 1 ]
    var gamma_vtcm = vtcm.alloc(length)
    var beta_vtcm = vtcm.alloc(length)
    var gate_vtcm = gamma_vtcm
    comptime if gated:
        gate_vtcm = vtcm.alloc(length)

    # Remaining VTCM is divided into HVX-aligned tile regions.
    var tile_stride = (
        vtcm.remaining() // (2 * regions_per_buffer) // HVX_VECTOR_SIZE
    ) * (HVX_VECTOR_SIZE // elem_size)

    assert (
        tile_stride >= length
    ), "row too wide for available VTCM after gamma/beta"

    var max_rows_per_tile = tile_stride // length
    if max_rows_per_tile > rows_this_core:
        max_rows_per_tile = rows_this_core

    # Actual data per full tile (may be less than the region stride).
    var tile_elems = max_rows_per_tile * length
    var tile_bytes = tile_elems * elem_size
    var tile_base = vtcm.alloc(tile_elems)

    var out_buf = Array[Ptr, 2](uninitialized=True)
    var in_buf = Array[Ptr, 2](uninitialized=True)
    var update_buf = Array[Ptr, 2](uninitialized=True)
    var residual_buf = Array[Ptr, 2](uninitialized=True)
    for b in range(2):
        var base = tile_base.unsafe_offset(b * regions_per_buffer * tile_stride)
        out_buf[b] = base
        in_buf[b] = base.unsafe_offset(tile_stride)
        update_buf[b] = in_buf[b]
        residual_buf[b] = out_buf[b]
        comptime if gated:
            update_buf[b] = base.unsafe_offset(2 * tile_stride)
            residual_buf[b] = base.unsafe_offset(3 * tile_stride)

    # -----------------------------------------------------------------------
    # Load gamma, beta and the gate from DDR into VTCM once (DMA thread
    # only). All threads synchronize afterward so compute threads see them.
    # -----------------------------------------------------------------------
    if thread_id == DMA_THREAD:
        var gh = DMAOps.submit_linear(
            thread_id,
            gamma_device_ddr.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            gamma_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(gh)

        var bh = DMAOps.submit_linear(
            thread_id,
            beta_device_ddr.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            beta_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(bh)

        comptime if gated:
            var th = DMAOps.submit_linear(
                thread_id,
                gate_device_ddr.unsafe_bitcast[UInt8](),
                UInt32(row_bytes),
                gate_vtcm.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            _ = DMAOps.wait(th)

    sync_threads(thread_id)

    var num_tiles = ceildiv(rows_this_core, max_rows_per_tile)
    var last_tile_rows = rows_this_core - max_rows_per_tile * (num_tiles - 1)
    var last_tile_bytes = UInt32(last_tile_rows * row_bytes)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var update_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)
    var residual_dma_handle = Array[UInt32, 2](fill=0)

    # -----------------------------------------------------------------------
    # Stage 1: prime pipeline — prefetch tile 0.
    # -----------------------------------------------------------------------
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
        comptime if gated:
            update_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                update_ddr.unsafe_bitcast[UInt8](),
                first_bytes,
                update_buf[buf.curr].unsafe_bitcast[UInt8](),
                True,
                0,
            )

    # -----------------------------------------------------------------------
    # Stage 2: pipeline over non-tail tiles.
    #   prefetch tile+1 → barrier → compute tile → barrier → writeback tile
    # -----------------------------------------------------------------------
    for tile in range(num_tiles - 1):
        if thread_id == DMA_THREAD:
            var prefetch_bytes = UInt32(tile_bytes)
            if tile == num_tiles - 2:
                prefetch_bytes = last_tile_bytes
            var next_offset = (tile + 1) * tile_bytes

            src_dma_handle[buf.next] = DMAOps.submit_linear(
                thread_id,
                input_ddr.unsafe_bitcast[UInt8]().unsafe_offset(next_offset),
                prefetch_bytes,
                in_buf[buf.next].unsafe_bitcast[UInt8](),
                True,
                0,
            )
            comptime if gated:
                update_dma_handle[buf.next] = DMAOps.submit_linear(
                    thread_id,
                    update_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                        next_offset
                    ),
                    prefetch_bytes,
                    update_buf[buf.next].unsafe_bitcast[UInt8](),
                    True,
                    0,
                )

            _ = DMAOps.wait(src_dma_handle[buf.curr])
            comptime if gated:
                _ = DMAOps.wait(update_dma_handle[buf.curr])

        sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            _normalize_tile[gated, clamp](
                out_buf[buf.curr],
                residual_buf[buf.curr],
                in_buf[buf.curr],
                update_buf[buf.curr],
                gate_vtcm,
                gamma_vtcm,
                beta_vtcm,
                max_rows_per_tile,
                length,
                epsilon,
                thread_id,
            )

        sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            var tile_offset = tile * tile_bytes
            dst_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                out_buf[buf.curr].unsafe_bitcast[UInt8](),
                UInt32(tile_bytes),
                output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(tile_offset),
                True,
                0,
            )
            comptime if gated:
                residual_dma_handle[buf.curr] = DMAOps.submit_linear(
                    thread_id,
                    residual_buf[buf.curr].unsafe_bitcast[UInt8](),
                    UInt32(tile_bytes),
                    residual_out_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                        tile_offset
                    ),
                    True,
                    0,
                )

            if tile != 0:
                _ = DMAOps.wait(dst_dma_handle[buf.prev])
                comptime if gated:
                    _ = DMAOps.wait(residual_dma_handle[buf.prev])

        buf.toggle()

    # -----------------------------------------------------------------------
    # Stage 3: tail tile (or only tile when num_tiles == 1).
    # -----------------------------------------------------------------------
    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])
        comptime if gated:
            _ = DMAOps.wait(update_dma_handle[buf.curr])

    sync_threads(thread_id)

    if thread_id != DMA_THREAD:
        _normalize_tile[gated, clamp](
            out_buf[buf.curr],
            residual_buf[buf.curr],
            in_buf[buf.curr],
            update_buf[buf.curr],
            gate_vtcm,
            gamma_vtcm,
            beta_vtcm,
            last_tile_rows,
            length,
            epsilon,
            thread_id,
        )

    sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        var last_offset = (num_tiles - 1) * tile_bytes
        # order=1: ordering barrier ensures prior writebacks complete first.
        dst_dma_handle[buf.curr] = DMAOps.submit_linear(
            thread_id,
            out_buf[buf.curr].unsafe_bitcast[UInt8](),
            last_tile_bytes,
            output_ddr.unsafe_bitcast[UInt8]().unsafe_offset(last_offset),
            True,
            1,
        )
        comptime if gated:
            residual_dma_handle[buf.curr] = DMAOps.submit_linear(
                thread_id,
                residual_buf[buf.curr].unsafe_bitcast[UInt8](),
                last_tile_bytes,
                residual_out_ddr.unsafe_bitcast[UInt8]().unsafe_offset(
                    last_offset
                ),
                True,
                1,
            )

        if num_tiles > 1:
            _ = DMAOps.wait(dst_dma_handle[buf.prev])
            comptime if gated:
                _ = DMAOps.wait(residual_dma_handle[buf.prev])

        _ = DMAOps.wait(dst_dma_handle[buf.curr])
        comptime if gated:
            _ = DMAOps.wait(residual_dma_handle[buf.curr])


@inline(.always)
def layer_norm_impl[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
):
    # Without `gated`, the pipeline reads only input, gamma and beta and
    # writes only output, so those fill the unused slots.
    _layer_norm_pipeline[num_cores=num_cores, gated=False, clamp=False](
        output_device_ddr,
        output_device_ddr,
        input_device_ddr,
        input_device_ddr,
        gamma_device_ddr,
        gamma_device_ddr,
        beta_device_ddr,
        num_rows,
        length,
        epsilon,
    )


@inline(.always)
def layer_norm_gated_residual_impl[
    dtype: DType,
    //,
    num_cores: Int,
    clamp: Bool,
](
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    update_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
):
    """Computes `residual_out = residual_in + gate * update`, clamped to the
    dtype's finite range if `clamp`, and `output = layer_norm(residual_out) *
    gamma + beta` along the last axis.

    Each row tile crosses DDR once in each direction: the separate gated add
    would write the residual and the LayerNorm read it back.
    """
    _layer_norm_pipeline[num_cores=num_cores, gated=True, clamp=clamp](
        output_device_ddr,
        residual_out_device_ddr,
        residual_in_device_ddr,
        update_device_ddr,
        gate_device_ddr,
        gamma_device_ddr,
        beta_device_ddr,
        num_rows,
        length,
        epsilon,
    )


# ===--------------------------------------------------------------------------===
# Thin JIT-entry wrapper dispatched via compile_function / enqueue_function.
# ===--------------------------------------------------------------------------===


def layer_norm_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
):
    layer_norm_impl[dtype=dtype, num_cores](
        input_device_ddr,
        output_device_ddr,
        gamma_device_ddr,
        beta_device_ddr,
        num_rows,
        length,
        epsilon,
    )


def layer_norm_gated_residual_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    clamp: Bool,
](
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    update_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
):
    layer_norm_gated_residual_impl[num_cores=num_cores, clamp=clamp](
        output_device_ddr,
        residual_out_device_ddr,
        residual_in_device_ddr,
        update_device_ddr,
        gate_device_ddr,
        gamma_device_ddr,
        beta_device_ddr,
        num_rows,
        length,
        epsilon,
    )


# ===--------------------------------------------------------------------------===
# Host-facing wrappers.
# ===--------------------------------------------------------------------------===


def layer_norm[
    dtype: DType,
    //,
    num_cores: Int,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    comptime func = layer_norm_kernel[dtype=dtype, num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input,
        output,
        gamma,
        beta,
        num_rows,
        length,
        epsilon,
    )


def layer_norm[
    dtype: DType,
    input_layout: TensorLayout,
    output_layout: TensorLayout,
    gamma_layout: TensorLayout,
    beta_layout: TensorLayout,
    //,
    num_cores: Int,
](
    output: TileTensor[dtype, output_layout, origin=MutUnsafeAnyOrigin],
    input: TileTensor[dtype, input_layout, origin=MutUnsafeAnyOrigin],
    gamma: TileTensor[dtype, gamma_layout, origin=MutUnsafeAnyOrigin],
    beta: TileTensor[dtype, beta_layout, origin=MutUnsafeAnyOrigin],
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    comptime func = layer_norm_kernel[dtype=dtype, num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input.as_unsafe_any_origin().unsafe_ptr(),
        output.as_unsafe_any_origin().unsafe_ptr(),
        gamma.as_unsafe_any_origin().unsafe_ptr(),
        beta.as_unsafe_any_origin().unsafe_ptr(),
        Int(input.dim[0]()),
        Int(input.dim[1]()),
        epsilon,
    )


def layer_norm_gated_residual[
    dtype: DType,
    //,
    num_cores: Int,
    clamp: Bool,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    update: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    beta: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    comptime func = layer_norm_gated_residual_kernel[
        dtype=dtype, num_cores, clamp
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        residual_out,
        residual_in,
        update,
        gate,
        gamma,
        beta,
        num_rows,
        length,
        epsilon,
    )


# ===-----------------------------------------------------------------------===#
# `mo.composite.reduce.layer_norm` registration
# ===-----------------------------------------------------------------------===#

import extensibility
from max.gpu.host import DeviceContext
from extensibility import Input, Output, Tensor, TileTensorable


# `LayerNormOp` in `declarative.mojo` registers `mo.composite.reduce.layer_norm`. To roll
# back, restore `@extensibility.register("mo.composite.reduce.layer_norm", DRAGONFLY)` here
# and remove `LayerNormOp`'s.
struct LayerNorm:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        beta: Some[Input & Tensor],
        epsilon: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(beta), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(input).rank == rank
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(beta).rank == 1
        if output.shape() != input.shape():
            raise Error("Input and output buffers are not same shape")

        var length = Int(input.shape()[rank - 1].value())
        if (
            Int(gamma.shape()[0].value()) != length
            or Int(beta.shape()[0].value()) != length
        ):
            raise Error("gamma and beta must have the input's last dimension")
        var num_rows = 1
        comptime for i in range(rank - 1):
            num_rows *= Int(input.shape()[i].value())

        layer_norm[num_cores=DRAGONFLY_NUM_CORES](
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
            gamma.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            beta.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_rows,
            length,
            epsilon,
            ctx,
        )
