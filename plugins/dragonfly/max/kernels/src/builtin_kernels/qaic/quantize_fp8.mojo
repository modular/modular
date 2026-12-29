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
"""`mo.composite.quantize_dynamic_scaled_fp8`: fp16 rows to E4M3 codes.

Target: AI100 (aic100).
Each row of 128 values gets one E8M0 scale, a power of two:

```text
scale = the smallest power of two >= max(absmax(row) / 448, 1e-10)
code  = e4m3(x / scale), rounded to nearest even
```

For finite inputs, the codes and the scales have the bits of the GPU kernel
(`linalg/fp8_quantization.mojo`).
Everything after the load is integer arithmetic on the float bits,
so no result depends on how HVX rounds a float operation.

A NaN is left out of the row's absmax and takes the code of 448.
A row with an infinity takes the NaN scale and the code of 448 throughout.

Each core takes whole groups of 128 rows.
Per tile, the DMA thread loads the rows into VTCM,
the compute threads quantize their share,
and the DMA thread stores the codes and the scales.

Known limits: only fp16 rows of 128 with one E8M0 scale each.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.math import align_up, ceildiv, max, min
from std.memory import bitcast

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration
from qaic_max.dma import DMAOps
from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .glm53.common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from .ssmax import f16_bits_to_f32
from .tile.crouton_packing import crouton_unpack4
from .utils import DRAGONFLY_NUM_CORES

comptime _ROW: Int = 128
"""Values of one row, which share one scale."""
comptime _GROUP_ROWS: Int = HVX_VECTOR_SIZE
"""Rows a core takes at a time: their scales fill one HVX vector,
so no two cores write the same 128 bytes of the scales."""
comptime _TILE_ROWS: Int = 8 * _GROUP_ROWS
comptime _SCALE_ALIGN: Int = 16
"""The graph pads the scales to a multiple of 16 for the GPU matmul,
which reads them in units of 16 bytes."""

comptime _F32_INF: UInt32 = 0x7F800000
comptime _F32_448: UInt32 = 0x43E00000
comptime _E4M3_MAX: UInt32 = 0x7E
"""The code of 448, the largest finite value."""

comptime _E8M0_MIN: UInt32 = 94
"""2^-33, the smallest power of two >= the GPU kernel's floor of 1e-10.
Only a row of zeros, or of zeros and NaNs, gets it."""
comptime _E8M0_ONE: UInt32 = 127
comptime _E8M0_NAN: UInt32 = 0xFF


# ===----------------------------------------------------------------------=== #
# E4M3 encoder
# ===----------------------------------------------------------------------=== #


@inline(.always)
def e4m3_codes(x: SIMD[DType.float32, 32]) -> SIMD[DType.int32, 32]:
    """E4M3 codes, 0 to 255 and one per lane, of values already scaled:
    rounded to nearest even, subnormals kept, saturating at 448.

    The sign is kept, so a negative zero is 0x80, as on the GPU.
    An infinity or a NaN saturates too, with its sign.
    """
    comptime U = SIMD[DType.uint32, 32]
    var bits = bitcast[DType.uint32, 32](x)
    var sign = (bits >> 24) & 0x80
    var exp = (bits >> 23) & 0xFF
    var full = (bits & 0x7FFFFF) | 0x800000
    # From 2^-6 (fp32 exponent 121) up, the code keeps 4 significant bits.
    # Below it the step stays 2^-9, so each binade drops one bit more.
    # A shift of 26 already rounds any significand to zero.
    var low = min(exp, U(121))
    var shift = min(U(141) - low, U(26))
    var kept = full >> shift
    var rounded = (full + ((U(1) << (shift - 1)) - 1) + (kept & 1)) >> shift
    # A normal significand is 8 to 16, so its leading one, or a carry,
    # adds the last step of the exponent field.
    var code = min(((exp - low) << 3) + rounded, U(_E4M3_MAX))
    return bitcast[DType.int32, 32](sign | code)


@inline(.always)
def pack_codes(
    a: SIMD[DType.int32, 32],
    b: SIMD[DType.int32, 32],
    c: SIMD[DType.int32, 32],
    d: SIMD[DType.int32, 32],
) -> SIMD[DType.uint8, 128]:
    """The low byte of each lane, in the order a, b, c, d."""
    return crouton_unpack4(
        bitcast[DType.uint8, 128](a),
        bitcast[DType.uint8, 128](b),
        bitcast[DType.uint8, 128](c),
        bitcast[DType.uint8, 128](d),
    )[0]


# ===----------------------------------------------------------------------=== #
# Row quantize
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _e8m0_scale(absmax: UInt32) -> UInt32:
    """The E8M0 byte of `absmax / 448` rounded up to a power of two,
    from the fp32 bits of `absmax`, the widened value of an fp16.

    448 is 1.75 * 2^8, so the byte is the exponent less 8,
    and one more when the mantissa is above that of 1.75.
    """
    if absmax == _F32_INF:
        return _E8M0_NAN
    return max((absmax + 0x1FFFFF) >> 23, _E8M0_MIN + 8) - 8


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _quantize_rows(
    x: ImmPointer[Float16, _],
    codes: MutPointer[UInt8, _],
    scales: MutPointer[UInt8, _],
    first: Int,
    last: Int,
):
    """Quantizes rows `[first, last)` of a tile in VTCM, on an HVX thread."""
    comptime LANES = _ROW // 2
    comptime U = SIMD[DType.uint32, LANES]
    for r in range(first, last):
        var row = x.unsafe_offset(r * _ROW)
        var lo = bitcast[DType.uint32, LANES](
            f16_bits_to_f32(
                bitcast[DType.uint16, LANES](
                    row.unsafe_load[width=LANES, alignment=HVX_VECTOR_SIZE]()
                )
            )
        )
        var hi = bitcast[DType.uint32, LANES](
            f16_bits_to_f32(
                bitcast[DType.uint16, LANES](
                    row.unsafe_load[width=LANES, alignment=HVX_VECTOR_SIZE](
                        LANES
                    )
                )
            )
        )
        var lo_abs = lo & 0x7FFFFFFF
        var hi_abs = hi & 0x7FFFFFFF
        var lo_nan = lo_abs.gt(U(_F32_INF))
        var hi_nan = hi_abs.gt(U(_F32_INF))
        var tops = max(lo_nan.select(U(0), lo_abs), hi_nan.select(U(0), hi_abs))
        var top = max(tops.slice[32, offset=0](), tops.slice[32, offset=32]())
        var scale = _e8m0_scale(top.reduce_max())
        scales.unsafe_store(r, UInt8(scale))
        var dst = codes.unsafe_offset(r * _ROW)
        if scale == _E8M0_NAN:
            dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
                SIMD[DType.uint8, _ROW](UInt8(_E4M3_MAX))
            )
            continue
        # The division by the scale moves the exponent field,
        # and a zero has no exponent to move.
        var step = U((_E8M0_ONE - scale) << 23)
        lo = (lo & 0x80000000) | lo_abs.eq(0).select(U(0), lo_abs + step)
        hi = (hi & 0x80000000) | hi_abs.eq(0).select(U(0), hi_abs + step)
        var lo_x = bitcast[DType.float32, LANES](lo_nan.select(U(_F32_448), lo))
        var hi_x = bitcast[DType.float32, LANES](hi_nan.select(U(_F32_448), hi))
        dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
            pack_codes(
                e4m3_codes(lo_x.slice[32, offset=0]()),
                e4m3_codes(lo_x.slice[32, offset=32]()),
                e4m3_codes(hi_x.slice[32, offset=0]()),
                e4m3_codes(hi_x.slice[32, offset=32]()),
            )
        )


def _quantize_fp8_rows_kernel(
    x: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    codes: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    scales: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    rows: Int,
    scale_slots: Int,
):
    """Quantizes this core's run of the rows, as the module docstring says.
    Every thread of the core runs every barrier."""
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    var groups = split_range(
        npu_core_idx(), ceildiv(rows, _GROUP_ROWS), npu_num_cores()
    )
    var end = min(groups[1] * _GROUP_ROWS, rows)

    var vtcm = VTCMAllocator()
    var x_v = vtcm.alloc[Float16](_TILE_ROWS * _ROW)
    var codes_v = vtcm.alloc[UInt8](_TILE_ROWS * _ROW)
    var scales_v = vtcm.alloc[UInt8](_TILE_ROWS)

    for r0 in range(groups[0] * _GROUP_ROWS, end, _TILE_ROWS):
        var n = min(_TILE_ROWS, end - r0)
        # A tile is a multiple of 16 rows, so the padding is in the last one.
        var slots = scale_slots - r0 if r0 + n == rows else n
        # SAFETY: Rows `[r0, r0 + n)` lie in the range of this core,
        # and `n <= _TILE_ROWS`, so the VTCM tiles hold them.
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    x.unsafe_offset(r0 * _ROW).unsafe_bitcast[UInt8](),
                    n * _ROW * 2,
                    x_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)

        if is_compute:
            var mine = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            _quantize_rows(x_v, codes_v, scales_v, mine[0], mine[1])
            if tid == 0:
                for s in range(n, slots):
                    scales_v.unsafe_store(s, UInt8(_E8M0_ONE))
        sync_threads(tid)

        if tid == DMA_THREAD:
            var codes_done = DMAOps.submit_linear_copy(
                tid, codes_v, n * _ROW, codes.unsafe_offset(r0 * _ROW), 0
            )
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid, scales_v, slots, scales.unsafe_offset(r0), 0
                )
            )
            _ = DMAOps.wait(codes_done)
        sync_threads(tid)


def quantize_fp8_rows(
    ctx: DeviceContext,
    x: ImmPointer[Float16, _],
    codes: MutPointer[UInt8, _],
    scales: MutPointer[UInt8, _],
    rows: Int,
    scale_slots: Int,
) raises:
    """Launches the quantize of `x [rows, 128]`
    to `codes [rows, 128]` and `scales [scale_slots]`, E8M0 bytes.

    `scale_slots` is `rows`, or `rows` padded to a multiple of 16.
    The padding is filled with a scale of 1.
    """
    if scale_slots < rows or scale_slots > align_up(rows, _SCALE_ALIGN):
        raise Error(
            "quantize_fp8_rows: ",
            rows,
            (
                " rows need one scale each, padded to a multiple of 16 at most,"
                " but there are "
            ),
            scale_slots,
            " scales",
        )
    if rows == 0:
        return
    var compiled = ctx.compile_function[_quantize_fp8_rows_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=min(DRAGONFLY_NUM_CORES, ceildiv(rows, _GROUP_ROWS))
        ),
        compiled,
        x.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        codes.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        scales.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        rows,
        scale_slots,
    )


@extensibility.register("mo.composite.quantize_dynamic_scaled_fp8", DRAGONFLY)
struct QuantizeDynamicScaledFp8:
    """The stock `mo.composite.quantize_dynamic_scaled_fp8` op
    for fp16 rows of 128 with one power-of-two scale each.

    Outputs `output [M, 128]` in `float8_e4m3fn`
    and `scales [1, M]` in `float8_e8m0fnu`,
    with `M` padded to a multiple of 16 when the graph asks for it.
    `input` has no `Fused`, so the graph compiler materializes it:
    the DMA needs the rows in memory.
    `scale_ub` has no effect, as on the GPU,
    where only the scales that aren't powers of two are capped.
    """

    @staticmethod
    def execute[
        group_size_or_per_token: Int,
        amax_floor: Float32 = 0,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        scale_ub: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime name = "mo.composite.quantize_dynamic_scaled_fp8"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert (
            type_of(input).dtype == .float16
        ), "quantize_dynamic_scaled_fp8 on QAIC: only fp16 input is compiled"
        comptime assert type_of(output).dtype == .float8_e4m3fn, (
            "quantize_dynamic_scaled_fp8 on QAIC: only float8_e4m3fn codes are"
            " compiled"
        )
        comptime assert type_of(scales).dtype == .float8_e8m0fnu, (
            "quantize_dynamic_scaled_fp8 on QAIC: only float8_e8m0fnu scales"
            " are compiled"
        )
        comptime assert type_of(input)._shape_types[1].static_value == _ROW, (
            "quantize_dynamic_scaled_fp8 on QAIC: rows must have a static"
            " width of 128"
        )
        comptime assert (
            group_size_or_per_token == _ROW or group_size_or_per_token == -1
        ), "quantize_dynamic_scaled_fp8 on QAIC: only one scale per row"
        comptime assert (
            amax_floor == 0
        ), "quantize_dynamic_scaled_fp8 on QAIC: amax_floor is not supported"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var rows = Int(input.shape()[0].value())
        if (
            Int(output.shape()[0].value()) != rows
            or Int(output.shape()[1].value()) != _ROW
        ):
            raise Error(name, ": output must match input")
        if Int(scales.shape()[0].value()) != 1:
            raise Error(name, ": scales must be [1, M]")
        quantize_fp8_rows(
            ctx,
            input.to_tile_tensor[.float16]().unsafe_ptr(),
            output.to_tile_tensor[.float8_e4m3fn]()
            .unsafe_ptr()
            .unsafe_bitcast[UInt8](),
            scales.to_tile_tensor[.float8_e8m0fnu]()
            .unsafe_ptr()
            .unsafe_bitcast[UInt8](),
            rows,
            Int(scales.shape()[1].value()),
        )
