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

from qaic_max.vtcm import VTCMAllocator
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
    num_hvx_threads,
)

from layout import TileTensor, TensorLayout
from max.gpu.host import DeviceContext
from std.math import ceildiv, sqrt
from std.sys import align_of, masked_load, masked_store, simd_width_of, size_of
from std.utils import StaticTuple

from qaic_max.sync import sync_threads
from ._device import DRAGONFLY
from .topk import _core_row_range
from .utils import DoubleBufferState, DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps, DMAPointer
from .softmax.exp import pred
from .softmax.reduce import reduce_add, reduce_tuple
from .softmax.only_softmax import get_unroll_factor

comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()


@align(128)
struct RMSNorm2Pass[
    dtype: DType,
    multiply_before_cast: Bool = True,
    unroll: Int = get_unroll_factor[dtype](),
]:
    """Two-pass rms layer normalization for a single row.

    Pass 1: inv_rms = 1 / sqrt((sum(x^2) / N) + eps)   — float32 accumulator
    Pass 2: out[i]  = (gamma[i] + weight_offset) * x[i] * inv_rms

    The `weight_offset` is added to the weight before scaling, matching the
    `mo.composite.reduce.rms_norm` contract (Gemma-style RMSNorm passes `1.0`). The
    `multiply_before_cast` parameter selects where the down-cast to `dtype`
    happens relative to the weight multiply (see `_apply`); it mirrors the
    canonical kernel in `max/kernels/src/nn/normalization.mojo`.
    """

    comptime width = simd_width_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime unrolled_size = Self.width * Self.unroll

    var hw_width_elems: Int
    var unrolled_elems: Int
    var has_tail: Bool
    var tail_elems: Int
    var length: Int
    var eps: Float32
    var weight_offset: Scalar[dtype=Self.dtype]

    @inline(.always)
    def __init__(
        out self,
        length: Int,
        eps: Float32 = 1e-6,
        weight_offset: Scalar[dtype=Self.dtype] = 0.0,
    ):
        self.length = length
        self.eps = eps
        self.weight_offset = weight_offset
        self.hw_width_elems = (length // Self.width) * Self.width
        self.unrolled_elems = (
            length // Self.unrolled_size
        ) * Self.unrolled_size
        self.tail_elems = length - self.hw_width_elems
        self.has_tail = self.tail_elems > 0
        # No HVX work here: the compiler can hoist the constructor above a
        # caller's thread guard, onto the DMA thread, which has no HVX. The
        # tail mask is built in the tail branches instead.

    # ===-----------------------------------------------------------------------===
    # Pass 1: inv_rms = 1 / sqrt((sum(x^2) / N) + eps) (float32 accumulator)
    # ===-----------------------------------------------------------------------===

    # `hexagon_hvx` is load bearing in this case, inline pass1 and pass2 leads to
    # hangs.
    @__llvm_metadata(`llvm.hexagon_hvx`)
    def pass1(
        self, input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]
    ) -> Float32:
        var unrolled_acc: StaticTuple[
            SIMD[.float32, Self.width], Self.unroll
        ] = {fill = SIMD[.float32, Self.width](0)}

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var vec = input.unsafe_load[Self.width](
                    i + k * Self.width
                ).cast[DType.float32]()
                unrolled_acc[k] += vec * vec

        var running_acc = reduce_tuple[SIMD.__add__](unrolled_acc)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var vec = input.unsafe_load[Self.width](i).cast[.float32]()
            running_acc += vec * vec

        # Tail: passthrough=0 so invalid lanes contribute 0 to the sum.
        if self.has_tail:
            var mask = pred[Self.width](self.tail_elems)
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(self.hw_width_elems),
                mask=mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var vec_f32 = vec.cast[.float32]()
            running_acc += vec_f32 * vec_f32

        var ms_f32 = reduce_add(running_acc)[0] / Float32(self.length)
        return Float32(1) / sqrt(ms_f32 + self.eps)

    # ===-----------------------------------------------------------------------===
    # Apply the (offset) weight and inverse-RMS scale to one SIMD vector.
    #
    # `multiply_before_cast=True`  (Gemma-style): keep `x * inv_rms * gamma`
    #     in float32 and down-cast once at the end.
    # `multiply_before_cast=False` (Llama-style): down-cast the normalized
    #     value to `dtype` first, then multiply by the weight in `dtype`.
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def _apply(
        self,
        x: SIMD[Self.dtype, Self.width],
        g: SIMD[Self.dtype, Self.width],
        inv_rms: Float32,
    ) -> SIMD[Self.dtype, Self.width]:
        comptime if Self.multiply_before_cast:
            var gamma_accum = (
                g.cast[.float32]() + self.weight_offset.cast[.float32]()
            )
            return (x.cast[.float32]() * inv_rms * gamma_accum).cast[
                Self.dtype
            ]()
        else:
            var normed = (x.cast[.float32]() * inv_rms).cast[Self.dtype]()
            return normed * (g + self.weight_offset.cast[Self.dtype]())

    # ===-----------------------------------------------------------------------===
    # Pass 2, with an optional elementwise epilogue folded in:
    #
    #   out[i] = (_apply(x[i], gamma[i], inv_rms) [+ addend[i]]) [* scalar]
    #
    # The bracketed terms are comptime-selected, so plain `pass2` below is this
    # body with both erased. Folding them here is what makes a row-local caller
    # cheap: the scale pass already touches every element of
    # the row, so an add or a broadcast multiply rides along for the cost of
    # the arithmetic instead of a whole separate grid-wide step with its own DMA
    # in and out.
    #
    # The rounding is deliberately NOT fused: `_apply` rounds to `dtype` before
    # the add, and the add rounds before the multiply, exactly as the separate
    # elementwise steps used to do. That is
    # what keeps a row-local caller bit-identical to the chain it replaces.
    # ===-----------------------------------------------------------------------===

    @__llvm_metadata(`llvm.hexagon_hvx`)
    def pass2_epilogue[
        add: Bool, scale: Bool
    ](
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        inv_rms: Float32,
        addend: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        scalar: Scalar[dtype=Self.dtype] = 0.0,
    ):
        var svec = SIMD[Self.dtype, Self.width](scalar)

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var off = i + k * Self.width
                var v = self._apply(
                    input.unsafe_load[Self.width](off),
                    gamma.unsafe_load[Self.width](off),
                    inv_rms,
                )
                comptime if add:
                    v = v + addend.unsafe_load[Self.width](off)
                comptime if scale:
                    v = v * svec
                output.unsafe_store[Self.width](off, v)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var v = self._apply(
                input.unsafe_load[Self.width](i),
                gamma.unsafe_load[Self.width](i),
                inv_rms,
            )
            comptime if add:
                v = v + addend.unsafe_load[Self.width](i)
            comptime if scale:
                v = v * svec
            output.unsafe_store[Self.width](i, v)

        if self.has_tail:
            var mask = pred[Self.width](self.tail_elems)
            var x = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(self.hw_width_elems),
                mask=mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var g = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=gamma.unsafe_offset(self.hw_width_elems),
                mask=mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var v = self._apply(x, g, inv_rms)
            comptime if add:
                v = v + masked_load[
                    dtype=Self.dtype,
                    size=Self.width,
                    alignment=align_of[Self.dtype](),
                ](
                    addr=addend.unsafe_offset(self.hw_width_elems),
                    mask=mask,
                    passthrough=SIMD[Self.dtype, Self.width](0),
                )
            comptime if scale:
                v = v * svec
            masked_store[size=Self.width, alignment=align_of[Self.dtype]()](
                value=v,
                addr=output.unsafe_offset(self.hw_width_elems),
                mask=mask,
            )

    @inline(.never)
    def add(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        addend: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
    ):
        """`out[i] = x[i] + addend[i]`, rounded to `dtype` like `mo.add`."""
        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var off = i + k * Self.width
                output.unsafe_store[Self.width](
                    off,
                    input.unsafe_load[Self.width](off)
                    + addend.unsafe_load[Self.width](off),
                )

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            output.unsafe_store[Self.width](
                i,
                input.unsafe_load[Self.width](i)
                + addend.unsafe_load[Self.width](i),
            )

        if self.has_tail:
            var mask = pred[Self.width](self.tail_elems)
            var x = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=input.unsafe_offset(self.hw_width_elems),
                mask=mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var a = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=addend.unsafe_offset(self.hw_width_elems),
                mask=mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            masked_store[size=Self.width, alignment=align_of[Self.dtype]()](
                value=x + a,
                addr=output.unsafe_offset(self.hw_width_elems),
                mask=mask,
            )

    @inline(.always)
    def pass2(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        inv_rms: Float32,
    ):
        """`out[i] = (gamma[i] + weight_offset) * x[i] * inv_rms`, no epilogue.

        `output` stands in for the unread `addend`: with `add` false nothing
        loads it, and passing an already-live pointer keeps callers from having
        to invent a placeholder.
        """
        self.pass2_epilogue[add=False, scale=False](
            output, input, gamma, inv_rms, output
        )

    @inline(.always)
    def __call__(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        gamma: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
    ):
        var inv_rms = self.pass1(input)

        self.pass2(output, input, gamma, inv_rms)


@inline(.always)
def _rms_norm[
    dtype: DType,
    //,
    multiply_before_cast: Bool = True,
    unroll: Int = get_unroll_factor[dtype](),
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    thread_id: UInt32,
    eps: Float32 = 1e-6,
    weight_offset: Scalar[dtype=dtype] = Float16(0),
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

    var kernel = RMSNorm2Pass[
        dtype, multiply_before_cast=multiply_before_cast, unroll=unroll
    ](length, eps, weight_offset)
    for i in range(start_row, end_row):
        kernel(
            output.unsafe_offset(i * length),
            input.unsafe_offset(i * length),
            gamma,
        )


@inline(.always)
def rms_norm_impl[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: DMAPointer[Scalar[dtype], _],
    gamma_device_ddr: DMAPointer[Scalar[dtype], _],
    num_rows: Int,
    length: Int,
    eps: Float32,
    weight_offset: Scalar[dtype=dtype],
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
    var output_ddr = output_device_ddr.unsafe_offset(start_row * length)

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    var row_bytes = length * elem_size

    assert row_bytes <= vtcm.size, "hidden_size too large for VTCM"

    # VTCM layout: [ gamma | out0 | in0 | out1 | in1 ]
    var gamma_vtcm = vtcm.alloc(length)

    # Remaining VTCM is divided into 4 HVX-aligned tile regions.
    var tile_stride = (vtcm.remaining() // 4 // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    assert tile_stride >= length, "row too wide for available VTCM after gamma"

    var max_rows_per_tile = tile_stride // length
    if max_rows_per_tile > rows_this_core:
        max_rows_per_tile = rows_this_core

    # Actual data per full tile (may be less than the region stride).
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

    # -----------------------------------------------------------------------
    # Load gamma from DDR into VTCM once (DMA thread only).
    # All threads synchronize afterward so compute threads see the values.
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

    _ = sync_threads(thread_id)

    var num_tiles = ceildiv(rows_this_core, max_rows_per_tile)
    var last_tile_rows = rows_this_core - max_rows_per_tile * (num_tiles - 1)
    var last_tile_bytes = UInt32(last_tile_rows * row_bytes)

    var buf = DoubleBufferState()
    var src_dma_handle = Array[UInt32, 2](fill=0)
    var dst_dma_handle = Array[UInt32, 2](fill=0)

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

    # -----------------------------------------------------------------------
    # Stage 2: pipeline over non-tail tiles.
    #   prefetch tile+1 → barrier → compute tile → barrier → writeback tile
    # -----------------------------------------------------------------------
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

        _ = sync_threads(thread_id)

        if thread_id != DMA_THREAD:
            _rms_norm[multiply_before_cast=multiply_before_cast](
                out_buf[buf.curr],
                in_buf[buf.curr],
                gamma_vtcm,
                max_rows_per_tile,
                length,
                thread_id,
                eps,
                weight_offset,
            )

        _ = sync_threads(thread_id)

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

    # -----------------------------------------------------------------------
    # Stage 3: tail tile (or only tile when num_tiles == 1).
    # -----------------------------------------------------------------------
    if thread_id == DMA_THREAD:
        _ = DMAOps.wait(src_dma_handle[buf.curr])

    _ = sync_threads(thread_id)

    if thread_id != DMA_THREAD:
        _rms_norm[multiply_before_cast=multiply_before_cast](
            out_buf[buf.curr],
            in_buf[buf.curr],
            gamma_vtcm,
            last_tile_rows,
            length,
            thread_id,
            eps,
            weight_offset,
        )

    _ = sync_threads(thread_id)

    if thread_id == DMA_THREAD:
        # order=1: ordering barrier ensures prior writebacks complete first.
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


# ===--------------------------------------------------------------------------===
# Thin JIT-entry wrapper dispatched via compile_function / enqueue_function.
# ===--------------------------------------------------------------------------===


def rms_norm_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
](
    input_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_device_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    eps: Float32,
    weight_offset: Scalar[dtype=dtype],
):
    rms_norm_impl[
        dtype=dtype,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
    ](
        input_device_ddr,
        output_device_ddr,
        gamma_device_ddr,
        num_rows,
        length,
        eps,
        weight_offset,
    )


# ===--------------------------------------------------------------------------===
# Host-facing wrappers.
# ===--------------------------------------------------------------------------===


def rms_norm[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    eps: Float32,
    weight_offset: Scalar[dtype=dtype],
    ctx: DeviceContext,
) raises:
    comptime func = rms_norm_kernel[
        dtype=dtype,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input,
        output,
        gamma,
        num_rows,
        length,
        eps,
        weight_offset,
    )


def rms_norm[
    dtype: DType,
    input_layout: TensorLayout,
    output_layout: TensorLayout,
    gamma_layout: TensorLayout,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
](
    output: TileTensor[dtype, output_layout, origin=MutUnsafeAnyOrigin],
    input: TileTensor[dtype, input_layout, origin=MutUnsafeAnyOrigin],
    gamma: TileTensor[dtype, gamma_layout, origin=MutUnsafeAnyOrigin],
    eps: Float32,
    weight_offset: Scalar[dtype=dtype],
    ctx: DeviceContext,
) raises:
    comptime func = rms_norm_kernel[
        dtype=dtype,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        input.as_unsafe_any_origin().unsafe_ptr(),
        output.as_unsafe_any_origin().unsafe_ptr(),
        gamma.as_unsafe_any_origin().unsafe_ptr(),
        Int(input.dim[0]()),
        Int(input.dim[1]()),
        eps,
        weight_offset,
    )


# ===--------------------------------------------------------------------------===
# Fused RMSNorm + residual add + RMSNorm (`norm.rms_norm_fused_residual_add`).
#
#     residual_output = rms_norm(input, gamma1, eps1, wo1) + residual_input
#     output          = rms_norm(residual_output, gamma2, eps2, wo2)
#
# A SINGLE device launch, and a single row-local pass. The intermediate
# (`residual_output`) is a real op output and doubles as the scratch between the
# two norms, so no extra buffer is allocated.
#
# ===--------------------------------------------------------------------------===


# ===--------------------------------------------------------------------------===
# Row-local collapse of the residual-add / residual-scale-norm chains.
#
# `rms_norm_fused_residual_add_kernel` and `rms_norm_fused_residual_scale_norm_kernel`
# both compute values that depend on nothing but their own row: norm1 and the
# epilogue that follows it (the residual add, and for the scale-norm kernel the
# broadcast multiply) share norm1's row partition, and norm2 reads only what
# that epilogue just wrote. A kernel that partitions rows by ONE rule for the
# whole chain never has a core read another core's output, so none of the
# chain's barriers are load-bearing once every row stays on the core that
# started it -- they exist only because the unfused chain's separate steps
# partition by rows (the norms) and by flat element (the add/scale) instead.
#
# `_rms_norm_row_local_impl` stages both gammas (and the layer scalar, only
# when `has_scale`) once, then walks its own rows through norm1 -> epilogue ->
# norm2 per tile, entirely in VTCM: no barrier, one DMA in and one DMA out per
# tile, two `sync_threads`. `has_scale` selects, at compile time, whether the
# epilogue between the two norms folds in the broadcast scale -- the only
# difference between the two chains -- via `RMSNorm2Pass.pass2_epilogue`, so
# one body serves both kernels.
#
# Single-buffered, deliberately: DMA and ALU do not overlap on this device, so
# the double buffering `rms_norm_impl` carries cannot hide a transfer behind
# compute here, and a second buffer set would only halve the tile.
#
# ===--------------------------------------------------------------------------===


@inline(.always)
def _rms_norm_epilogue_rows[
    dtype: DType,
    //,
    has_scale: Bool,
    multiply_before_cast: Bool = True,
    unroll: Int = get_unroll_factor[dtype](),
    has_norm1: Bool = True,
](
    out_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ro_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    in_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ri_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma1_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma2_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scale: Scalar[dtype=dtype],
    rows: Int,
    length: Int,
    thread_id: UInt32,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset1: Scalar[dtype=dtype],
    weight_offset2: Scalar[dtype=dtype],
):
    """Runs the row-local chain over this thread's share of one VTCM tile.

    Threads diverge by returning out of this inlined frame -- the way
    `_rms_norm` does -- rather than by branching around a `@inline(.never)` call;
    a callee entered by only some of a core's compute threads wedges the
    device.
    """
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return

    var rows_per_thread = ceildiv(rows, Int(NUM_COMPUTE_THREADS))
    var start_row = Int(thread_id) * rows_per_thread
    if start_row >= rows:
        return

    var end_row = start_row + rows_per_thread
    if end_row > rows:
        end_row = rows

    comptime Norm = RMSNorm2Pass[
        dtype, multiply_before_cast=multiply_before_cast, unroll=unroll
    ]
    var k1 = Norm(length, epsilon1, weight_offset1)
    var k2 = Norm(length, epsilon2, weight_offset2)

    for i in range(start_row, end_row):
        var off = i * length
        var in_row = in_vtcm.unsafe_offset(off)
        var ri_row = ri_vtcm.unsafe_offset(off)
        var ro_row = ro_vtcm.unsafe_offset(off)
        var out_row = out_vtcm.unsafe_offset(off)

        comptime if has_norm1:
            var inv1 = k1.pass1(in_row)
            k1.pass2_epilogue[add=True, scale=has_scale](
                ro_row, in_row, gamma1_vtcm, inv1, ri_row, scale
            )
        else:
            k1.add(ro_row, in_row, ri_row)

        var inv2 = k2.pass1(ro_row)
        k2.pass2(out_row, ro_row, gamma2_vtcm, inv2)


@inline(.never)
def _rms_norm_row_local_impl[
    dtype: DType,
    //,
    has_scale: Bool,
    num_cores: Int,
    multiply_before_cast: Bool = True,
    tile_rows_cap: Int = 0,
    has_norm1: Bool = True,
    vtcm_tail_reserve_bytes: Int = 0,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma1: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma2: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset1: Scalar[dtype=dtype],
    weight_offset2: Scalar[dtype=dtype],
):
    """One row-local pass for the whole chain (see the header comment above).

    `layer_scalar` is staged and read only when `has_scale`; the 3-step
    caller (`rms_norm_fused_residual_add_kernel`) has no such input at all, so
    it passes an arbitrary same-type pointer that this never stages or reads.

    With `has_norm1` false, norm1 is skipped and the epilogue is the plain
    residual add, so `gamma1`, `epsilon1` and `weight_offset1` go unread.
    """
    comptime assert not (
        has_scale and not has_norm1
    ), "rms_norm row-local: has_scale requires has_norm1"
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var rows_this_core, start_row = _core_row_range(
        core_id, num_rows, num_cores
    )
    if rows_this_core <= 0:
        return

    var row_bytes = length * elem_size

    var vtcm = VTCMAllocator[Scalar[dtype]]()

    assert (
        row_bytes <= vtcm.size
    ), "rms_norm row-local: hidden_size too large for VTCM"

    # VTCM: [ gamma1 | gamma2 | scalar | out | ro | in | ri ]. The scalar slot
    # is always reserved so the address arithmetic is identical either way;
    # `has_scale` only gates the DMA and the read.
    comptime NUM_TILE_REGIONS = 4

    var g1_vtcm = vtcm.alloc(length)
    var g2_vtcm = vtcm.alloc(length)
    var scalar_vtcm = vtcm.alloc(1)

    comptime assert (
        vtcm_tail_reserve_bytes >= 0
    ), "rms_norm row-local: the VTCM tail reserve cannot be negative"
    var available = vtcm.remaining() - vtcm_tail_reserve_bytes
    assert available >= 0, "rms_norm row-local: VTCM tail reserve is too large"
    var region_stride = (available // NUM_TILE_REGIONS // HVX_VECTOR_SIZE) * (
        HVX_VECTOR_SIZE // elem_size
    )

    assert region_stride >= length, "rms_norm row-local: row too wide for VTCM"

    var rows_per_tile = region_stride // length
    comptime if tile_rows_cap != 0:
        # Test seam. VTCM holds hundreds of rows at any production hidden
        # size, so the tile loop below only runs more than once past a row
        # count no test can afford to allocate. Capping the tile makes the
        # multi-tile, ragged-last-tile path reachable at a realistic row
        # count.
        if rows_per_tile > tile_rows_cap:
            rows_per_tile = tile_rows_cap
    if rows_per_tile > rows_this_core:
        rows_per_tile = rows_this_core

    var out_vtcm = vtcm.alloc(NUM_TILE_REGIONS * region_stride)
    var ro_vtcm = out_vtcm.unsafe_offset(region_stride)
    var in_vtcm = out_vtcm.unsafe_offset(2 * region_stride)
    var ri_vtcm = out_vtcm.unsafe_offset(3 * region_stride)

    if thread_id == DMA_THREAD:
        var h1 = DMAOps.submit_linear(
            thread_id,
            gamma1.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g1_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h2 = DMAOps.submit_linear(
            thread_id,
            gamma2.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g2_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h1)
        _ = DMAOps.wait(h2)
        comptime if has_scale:
            var hs = DMAOps.submit_linear(
                thread_id,
                layer_scalar.unsafe_bitcast[UInt8](),
                UInt32(elem_size),
                scalar_vtcm.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            _ = DMAOps.wait(hs)

    _ = sync_threads(thread_id)

    var scale: Scalar[dtype=dtype] = 0.0
    comptime if has_scale:
        scale = scalar_vtcm.unsafe_offset(0)[]

    var num_tiles = ceildiv(rows_this_core, rows_per_tile)
    for tile in range(num_tiles):
        var tile_start = start_row + tile * rows_per_tile
        var tile_rows = rows_per_tile
        if tile_start + tile_rows > start_row + rows_this_core:
            tile_rows = start_row + rows_this_core - tile_start
        var tile_bytes = UInt32(tile_rows * row_bytes)
        var ddr_off = tile_start * length

        if thread_id == DMA_THREAD:
            var hin = DMAOps.submit_linear(
                thread_id,
                input.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                tile_bytes,
                in_vtcm.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            var hri = DMAOps.submit_linear(
                thread_id,
                residual_input.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                tile_bytes,
                ri_vtcm.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            _ = DMAOps.wait(hin)
            _ = DMAOps.wait(hri)

        _ = sync_threads(thread_id)

        _rms_norm_epilogue_rows[
            has_scale=has_scale,
            multiply_before_cast=multiply_before_cast,
            has_norm1=has_norm1,
        ](
            out_vtcm,
            ro_vtcm,
            in_vtcm,
            ri_vtcm,
            g1_vtcm,
            g2_vtcm,
            scale,
            tile_rows,
            length,
            thread_id,
            epsilon1,
            epsilon2,
            weight_offset1,
            weight_offset2,
        )

        _ = sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            var hout = DMAOps.submit_linear(
                thread_id,
                out_vtcm.unsafe_bitcast[UInt8](),
                tile_bytes,
                output.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                True,
                1,
            )
            var hro = DMAOps.submit_linear(
                thread_id,
                ro_vtcm.unsafe_bitcast[UInt8](),
                tile_bytes,
                residual_output.unsafe_offset(ddr_off).unsafe_bitcast[UInt8](),
                True,
                1,
            )
            _ = DMAOps.wait(hout)
            _ = DMAOps.wait(hro)


@inline(.never)
def rms_norm_fused_residual_add_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
    tile_rows_cap: Int = 0,
    vtcm_tail_reserve_bytes: Int = 0,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma1: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma2: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset1: Scalar[dtype=dtype],
    weight_offset2: Scalar[dtype=dtype],
):
    _rms_norm_row_local_impl[
        has_scale=False,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
        tile_rows_cap=tile_rows_cap,
        vtcm_tail_reserve_bytes=vtcm_tail_reserve_bytes,
    ](
        output,
        residual_output,
        input,
        residual_input,
        gamma1,
        gamma2,
        gamma1,  # unused placeholder: has_scale=False never stages/reads it
        num_rows,
        length,
        epsilon1,
        epsilon2,
        weight_offset1,
        weight_offset2,
    )


def rms_norm_fused_residual_add[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
    tile_rows_cap: Int = 0,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma1: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma2: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset1: Scalar[dtype=dtype],
    weight_offset2: Scalar[dtype=dtype],
    ctx: DeviceContext,
) raises:
    comptime func = rms_norm_fused_residual_add_kernel[
        dtype=dtype,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
        tile_rows_cap=tile_rows_cap,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        residual_output,
        input,
        residual_input,
        gamma1,
        gamma2,
        num_rows,
        length,
        epsilon1,
        epsilon2,
        weight_offset1,
        weight_offset2,
    )


# ===--------------------------------------------------------------------------===
# Residual add + RMSNorm: the tail of
# `mo.composite.distributed.allreduce_add_rms_norm_quant_fp8`.
#
#     residual_output = input + residual_input
#     output          = rms_norm(residual_output, gamma, eps, wo)
#
# The row-local chain above with norm1 dropped. `input` may alias
# `residual_output`: each core reads a tile into VTCM before it writes that
# tile back, and no core touches another core's rows.
# ===--------------------------------------------------------------------------===


@inline(.never)
def residual_add_rms_norm_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    weight_offset: Scalar[dtype=dtype],
):
    _rms_norm_row_local_impl[
        has_scale=False,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
        has_norm1=False,
    ](
        output,
        residual_output,
        input,
        residual_input,
        gamma,  # unused placeholder: has_norm1=False never reads gamma1
        gamma,
        gamma,  # unused placeholder: has_scale=False never stages/reads it
        num_rows,
        length,
        epsilon,
        epsilon,
        weight_offset,
        weight_offset,
    )


def residual_add_rms_norm[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    weight_offset: Scalar[dtype=dtype],
    ctx: DeviceContext,
) raises:
    comptime func = residual_add_rms_norm_kernel[
        dtype=dtype,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        residual_output,
        input,
        residual_input,
        gamma,
        num_rows,
        length,
        epsilon,
        weight_offset,
    )


# ===--------------------------------------------------------------------------===
# Fused RMSNorm + residual add + scalar-multiply + RMSNorm
# (`norm.rms_norm_fused_residual_scale_norm`).
#
#   residual_output = layer_scalar * (rms_norm(input, gamma1) + residual_input)
#   output          = rms_norm(residual_output, gamma2)
#
# Same shape as `rms_norm_fused_residual_add`, with ONE extra step (Step 2b: the
# broadcast scalar multiply) inserted between the residual add and norm2. This
# collapses a Gemma4 layer boundary's `post_ffn_norm -> +residual ->
# *layer_scalar -> next input_layernorm` (3 device submits today) into ONE. The
# multiply happens BEFORE norm2 and is NOT dropped via RMS scale-invariance
# (`rms(c*x) != rms(x)` at finite eps): `residual_output` is a real op output
# carried forward as the next layer's residual stream.
# Target: QAIC / Dragonfly NPU. fp16.
# ===--------------------------------------------------------------------------===


@inline(.never)
def rms_norm_fused_residual_scale_norm_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
    tile_rows_cap: Int = 0,
    vtcm_tail_reserve_bytes: Int = 0,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma1: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma2: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset1: Scalar[dtype=dtype],
    weight_offset2: Scalar[dtype=dtype],
):
    _rms_norm_row_local_impl[
        has_scale=True,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
        tile_rows_cap=tile_rows_cap,
        vtcm_tail_reserve_bytes=vtcm_tail_reserve_bytes,
    ](
        output,
        residual_output,
        input,
        residual_input,
        gamma1,
        gamma2,
        layer_scalar,
        num_rows,
        length,
        epsilon1,
        epsilon2,
        weight_offset1,
        weight_offset2,
    )


def rms_norm_fused_residual_scale_norm[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
    tile_rows_cap: Int = 0,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma1: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma2: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset1: Scalar[dtype=dtype],
    weight_offset2: Scalar[dtype=dtype],
    ctx: DeviceContext,
) raises:
    comptime func = rms_norm_fused_residual_scale_norm_kernel[
        dtype=dtype,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
        tile_rows_cap=tile_rows_cap,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        residual_output,
        input,
        residual_input,
        gamma1,
        gamma2,
        layer_scalar,
        num_rows,
        length,
        epsilon1,
        epsilon2,
        weight_offset1,
        weight_offset2,
    )


# ===-----------------------------------------------------------------------===#
# `mo.composite.reduce.rms_norm` registration
# ===-----------------------------------------------------------------------===#
#
# Honors the full op contract: `epsilon`, `weight_offset` and
# `multiply_before_cast` are forwarded from the op attributes as compile-time
# parameters. See the canonical kernel in
# `max/kernels/src/nn/normalization.mojo` for the reference semantics.

import extensibility
from max.gpu.host import DeviceContext
from extensibility import Input, Output, Tensor, TileTensorable


# `RmsNormOp` in `declarative.mojo` registers `mo.composite.reduce.rms_norm`. To
# roll back, restore
# `@extensibility.register("mo.composite.reduce.rms_norm", DRAGONFLY)` here and
# remove `RmsNormOp`'s.
struct RMSNorm:
    @staticmethod
    def execute[
        epsilon: Float32,
        weight_offset: Float32,
        multiply_before_cast: Bool = True,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(input).rank == rank
        comptime assert type_of(gamma).rank == 1
        if output.shape() != input.shape():
            raise Error("Input and output buffers are not same shape")

        var length = Int(input.shape()[rank - 1].value())
        var input_tile = input.to_tile_tensor[dtype]()
        var num_rows = 1
        for i in range(rank - 1):
            num_rows *= Int(input_tile.dim(i))

        rms_norm[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output.to_tile_tensor[dtype]().as_unsafe_any_origin().unsafe_ptr(),
            gamma.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_rows,
            length,
            epsilon,
            weight_offset.cast[dtype](),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# `norm.rms_norm_fused_residual_add`, launched by hand
# ===-----------------------------------------------------------------------===#
#
# Two outputs:
#   residual_output = rms_norm(input, gamma1, eps1, wo1) + residual_input
#   output          = rms_norm(residual_output, gamma2, eps2, wo2)


# `RmsNormFusedResidualAddOp` in `declarative.mojo` registers
# `norm.rms_norm_fused_residual_add`. To roll back, restore
# `@extensibility.register("norm.rms_norm_fused_residual_add", DRAGONFLY)` here and
# remove `RmsNormFusedResidualAddOp`'s.
struct ReduceRMSNormFusedResidualAdd:
    @staticmethod
    def execute[
        epsilon1: Float32,
        epsilon2: Float32,
        weight_offset1: Float32,
        weight_offset2: Float32,
        multiply_before_cast: Bool = True,
    ](
        output: Some[Output & Tensor],
        residual_output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        residual_input: Some[Input & Tensor],
        gamma1: Some[Input & Tensor],
        gamma2: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(residual_output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(residual_input), TileTensorable)
        comptime assert conforms_to(type_of(gamma1), TileTensorable)
        comptime assert conforms_to(type_of(gamma2), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(residual_output).rank == rank
        comptime assert type_of(input).rank == rank
        comptime assert type_of(residual_input).rank == rank
        comptime assert type_of(gamma1).rank == 1
        comptime assert type_of(gamma2).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "rms_norm_fused_residual_add: unsupported target ",
                ctx.target.device_kind_label(),
            )

        if output.shape() != input.shape():
            raise Error("Input and output buffers are not same shape")
        if input.shape() != residual_input.shape():
            raise Error("Input and residual input buffers are not same shape")
        if residual_output.shape() != input.shape():
            raise Error("Residual output and input buffers are not same shape")

        var length = Int(input.shape()[rank - 1].value())
        var input_tile = input.to_tile_tensor[dtype]()
        var num_rows = 1
        for i in range(rank - 1):
            num_rows *= Int(input_tile.dim(i))

        rms_norm_fused_residual_add[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            output.to_tile_tensor[dtype]().as_unsafe_any_origin().unsafe_ptr(),
            residual_output.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            residual_input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma1.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma2.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_rows,
            length,
            epsilon1,
            epsilon2,
            weight_offset1.cast[dtype](),
            weight_offset2.cast[dtype](),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# `mo.composite.rms_norm_residual_add` registration
# ===-----------------------------------------------------------------------===#
#
# Produced by the graph-compiler fusion of `rms_norm(input + residual_input)`
# (`RMSNormResidualAddPattern`). Two outputs:
#   residual_output = input + residual_input
#   output          = rms_norm(residual_output, gamma, eps, wo)
#
# As above, the builtin shape function in `reductions.mojo` serves this op and
# the arg order mirrors that builtin's `execute`. The fusion fires on every
# device, so the registration is scoped to Dragonfly: elsewhere, such as on the CPU,
# the builtin kernel still runs.


@extensibility.register("mo.composite.rms_norm_residual_add", DRAGONFLY)
struct ReduceRMSNormResidualAdd:
    @staticmethod
    def execute[
        epsilon: Float32,
        weight_offset: Float32,
        multiply_before_cast: Bool = True,
    ](
        output: Some[Output & Tensor],
        residual_output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        residual_input: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(residual_output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(residual_input), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(residual_output).rank == rank
        comptime assert type_of(input).rank == rank
        comptime assert type_of(residual_input).rank == rank
        comptime assert type_of(gamma).rank == 1

        if output.shape() != input.shape():
            raise Error("Input and output buffers are not same shape")
        if input.shape() != residual_input.shape():
            raise Error("Input and residual input buffers are not same shape")
        if residual_output.shape() != input.shape():
            raise Error("Residual output and input buffers are not same shape")

        var length = Int(input.shape()[rank - 1].value())
        var input_tile = input.to_tile_tensor[dtype]()
        var num_rows = 1
        for i in range(rank - 1):
            num_rows *= Int(input_tile.dim(i))

        residual_add_rms_norm[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            output.to_tile_tensor[dtype]().as_unsafe_any_origin().unsafe_ptr(),
            residual_output.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            residual_input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_rows,
            length,
            epsilon,
            weight_offset.cast[dtype](),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# `norm.rms_norm_fused_residual_scale_norm` registration
# ===-----------------------------------------------------------------------===#
#
# Hand-emitted (via `ops.custom`) at each Gemma4 layer boundary; not a
# graph-compiler fusion, so shapes come from the caller's explicit `out_types`
# (no builtin shape function needed). Two outputs:
#   residual_output = layer_scalar * (rms_norm(input, gamma1) + residual_input)
#   output          = rms_norm(residual_output, gamma2)
# `layer_scalar` is a learned shape-[1] weight. epsilon/weight_offset ride as
# compile-time Float32 parameters, mirroring every other RMS norm op.


# `RmsNormFusedResidualScaleNormOp` in `declarative.mojo` registers
# `norm.rms_norm_fused_residual_scale_norm`. To roll back, restore
# `@extensibility.register("norm.rms_norm_fused_residual_scale_norm", DRAGONFLY)`
# here and remove `RmsNormFusedResidualScaleNormOp`'s.
struct ReduceRMSNormFusedResidualScaleNorm:
    @staticmethod
    def execute[
        epsilon1: Float32,
        epsilon2: Float32,
        weight_offset1: Float32,
        weight_offset2: Float32,
        multiply_before_cast: Bool = True,
    ](
        output: Some[Output & Tensor],
        residual_output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        residual_input: Some[Input & Tensor],
        gamma1: Some[Input & Tensor],
        gamma2: Some[Input & Tensor],
        layer_scalar: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(residual_output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(residual_input), TileTensorable)
        comptime assert conforms_to(type_of(gamma1), TileTensorable)
        comptime assert conforms_to(type_of(gamma2), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(residual_output).rank == rank
        comptime assert type_of(input).rank == rank
        comptime assert type_of(residual_input).rank == rank
        comptime assert type_of(gamma1).rank == 1
        comptime assert type_of(gamma2).rank == 1
        comptime assert type_of(layer_scalar).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "rms_norm_fused_residual_scale_norm: unsupported target ",
                ctx.target.device_kind_label(),
            )

        if output.shape() != input.shape():
            raise Error("Input and output buffers are not same shape")
        if input.shape() != residual_input.shape():
            raise Error("Input and residual input buffers are not same shape")
        if residual_output.shape() != input.shape():
            raise Error("Residual output and input buffers are not same shape")
        if Int(layer_scalar.shape()[0].value()) != 1:
            raise Error("layer_scalar must be a shape-[1] broadcast scalar")

        var length = Int(input.shape()[rank - 1].value())
        var input_tile = input.to_tile_tensor[dtype]()
        var num_rows = 1
        for i in range(rank - 1):
            num_rows *= Int(input_tile.dim(i))

        rms_norm_fused_residual_scale_norm[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            output.to_tile_tensor[dtype]().as_unsafe_any_origin().unsafe_ptr(),
            residual_output.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            residual_input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma1.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma2.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            layer_scalar.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_rows,
            length,
            epsilon1,
            epsilon2,
            weight_offset1.cast[dtype](),
            weight_offset2.cast[dtype](),
            ctx,
        )
