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
"""MXFP4 dequantization kernel for H100 (SM90).

Converts packed MXFP4 weights (uint8, 2 FP4 values per byte) with E8M0 block
scales into float8_e4m3fn or bfloat16.

Scales are in 2D layout [N, K/SF_VECTOR_SIZE] where each scale covers
SF_VECTOR_SIZE (32) consecutive elements.
"""

from std.math import ceildiv
from std.memory import bitcast
from max.gpu import block_idx, thread_idx, grid_dim, block_dim
from max.gpu.host import (
    DeviceContext,
    GridBlockLaunchConfig,
    default_accelerator,
)
from max.gpu.host.info import default_accelerator
from max.gpu.primitives.grid_controls import PDL, PDLLevel, pdl_launch_config
from std.utils import StaticTuple
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA
from layout import TensorEngine, TileTensor
from layout.coord import Coord
from layout.layout import TensorLayout
from .fp4_utils import cast_uint_to_fp4e2m1, MXFP4_SF_VECTOR_SIZE
from max.algorithm.functional import elementwise
from std.sys.info import simd_width_of


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(512))
)
@__name(t"dequant_mxfp4_to_fp8_{out_dtype}_{scales_dtype}_{in_dtype}")
def _dequant_mxfp4_to_fp8_kernel[
    out_dtype: DType,
    scales_dtype: DType,
    in_dtype: DType,
    output_layout: TensorLayout,
    scales_layout: TensorLayout,
    input_layout: TensorLayout,
    output_engine: TensorEngine,
    scales_engine: TensorEngine,
    input_engine: TensorEngine,
    *,
    SF_VECTOR_SIZE: Int = 32,
    ELEMENTS_PER_THREAD: Int = 8,
](
    output: TileTensor[
        out_dtype, output_layout, MutAnyOrigin, Engine=output_engine
    ],
    input: TileTensor[
        in_dtype, input_layout, MutAnyOrigin, Engine=input_engine
    ],
    scales: TileTensor[
        scales_dtype, scales_layout, MutAnyOrigin, Engine=scales_engine
    ],
    num_rows: Int32,
    num_cols: Int32,
):
    """Kernel that dequantizes MXFP4 packed uint8 to out_dtype (FP8 or BF16).

    Scales are 2D [num_rows, num_cols // SF_VECTOR_SIZE], one scale per block
    of SF_VECTOR_SIZE elements.
    """
    var _num_rows = Int(num_rows)
    var _num_cols = Int(num_cols)
    comptime assert output.flat_rank >= 2
    comptime assert input.flat_rank >= 2
    comptime assert scales.flat_rank >= 2
    comptime BYTES_PER_THREAD = ELEMENTS_PER_THREAD // 2

    with PDL():
        for global_row_idx in range(block_idx.x, _num_rows, grid_dim.x):
            for col_thread_idx in range(
                thread_idx.x,
                ceildiv(_num_cols, ELEMENTS_PER_THREAD),
                block_dim.x,
            ):
                var global_col_idx = col_thread_idx * ELEMENTS_PER_THREAD

                if global_col_idx >= _num_cols:
                    continue

                # Load packed uint8 bytes
                var packed_byte_col = global_col_idx // 2
                var packed_bytes = input.load[BYTES_PER_THREAD](
                    (global_row_idx, packed_byte_col)
                )

                # Unpack to float32 via E2M1 lookup table.
                # NOTE: We use a software LUT (cast_uint_to_fp4e2m1) rather
                # than the SM100+ PTX instruction (cast_f4e2m1x2_to_fp16x2)
                # because this kernel targets SM90 (H100).
                var fp32_values = cast_uint_to_fp4e2m1[
                    out_dtype=DType.float32, out_width=ELEMENTS_PER_THREAD
                ](packed_bytes)

                # Load the E8M0 scale from 2D layout
                var scale_col = global_col_idx // SF_VECTOR_SIZE
                var scale_e8m0 = rebind[Scalar[scales_dtype]](
                    scales.load((global_row_idx, scale_col))
                )

                # Convert E8M0 to float32 using stdlib SIMD cast.
                # On SM100+ this uses PTX cvt.rn.bf16x2.ue8m0x2; on SM90
                # it falls back to the bitcast approach with correct
                # special-case handling for 0x00 and 0xFF.
                var scale_f32 = scale_e8m0.cast[.float32]()

                # Apply scale and cast to output dtype
                var scaled_values = fp32_values * scale_f32
                var out_values = scaled_values.cast[out_dtype]()

                # Store output
                output.store(
                    (global_row_idx, global_col_idx),
                    out_values,
                )


@inline(.always)
def dequant_mxfp4[
    *, SF_VECTOR_SIZE: Int = 32
](
    ctx: DeviceContext,
    output: TileTensor,
    input: TileTensor,
    scales: TileTensor,
    num_rows: Int,
    num_cols: Int,
    pdl_level: PDLLevel = PDLLevel(),
) raises:
    """Dequantize MXFP4 packed weights to FP8 or BF16.

    Parameters:
        SF_VECTOR_SIZE: Number of consecutive elements each E8M0 block scale covers (defaults to 32).

    Args:
        ctx: Device context for kernel launch.
        output: Output tensor [num_rows, num_cols] of float8_e4m3fn or bfloat16.
        input: Input tensor [num_rows, num_cols // 2] of uint8 (packed FP4).
        scales: Scale tensor [num_rows, num_cols // SF_VECTOR_SIZE] of float8_e8m0fnu.
        num_rows: Number of rows (N dimension for weights).
        num_cols: Number of columns (K dimension, unpacked).
        pdl_level: PDL optimization level for kernel launch.
    """
    comptime out_dtype = output.dtype
    comptime in_dtype = input.dtype
    comptime scales_dtype = scales.dtype

    comptime assert out_dtype in (
        DType.float8_e4m3fn,
        DType.bfloat16,
    ), "output must be float8_e4m3fn or bfloat16"
    comptime assert (
        scales_dtype == .float8_e8m0fnu
    ), "scales must be float8_e8m0fnu"
    comptime assert in_dtype == .uint8, "input must be uint8 (packed FP4)"
    comptime assert (
        SF_VECTOR_SIZE == MXFP4_SF_VECTOR_SIZE
    ), "SF_VECTOR_SIZE must be 32 for MXFP4"
    comptime ELEMENTS_PER_THREAD = 8
    comptime assert (
        SF_VECTOR_SIZE % ELEMENTS_PER_THREAD == 0
    ), "SF_VECTOR_SIZE must be a multiple of ELEMENTS_PER_THREAD"

    if num_rows == 0 or num_cols == 0:
        return

    debug_assert(
        num_cols % ELEMENTS_PER_THREAD == 0,
        "num_cols must be a multiple of ELEMENTS_PER_THREAD (8)",
    )
    comptime num_max_threads = 512
    comptime _gpu = default_accelerator().gpu_info()
    comptime num_SMs = _gpu.sm_count

    var num_col_threads = ceildiv(num_cols, ELEMENTS_PER_THREAD)

    var block_dim_val = (min(num_col_threads, num_max_threads), 1, 1)
    var num_blocks_per_SM = max(
        1, _gpu.threads_per_multiprocessor // block_dim_val[0]
    )
    var grid_dim_val = (
        min(num_rows, num_SMs * num_blocks_per_SM),
        1,
        1,
    )

    # Rebind immutable origins to MutAnyOrigin for the GPU kernel.
    var input_tt = rebind[
        TileTensor[
            in_dtype,
            type_of(input).LayoutType,
            MutAnyOrigin,
            Engine=type_of(input).Engine,
        ]
    ](input)
    var scales_tt = rebind[
        TileTensor[
            scales_dtype,
            type_of(scales).LayoutType,
            MutAnyOrigin,
            Engine=type_of(scales).Engine,
        ]
    ](scales)

    comptime kernel = _dequant_mxfp4_to_fp8_kernel[
        out_dtype,
        scales_dtype,
        in_dtype,
        type_of(output).LayoutType,
        type_of(scales_tt).LayoutType,
        type_of(input_tt).LayoutType,
        type_of(output).Engine,
        type_of(scales_tt).Engine,
        type_of(input_tt).Engine,
        SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        ELEMENTS_PER_THREAD=ELEMENTS_PER_THREAD,
    ]

    ctx.enqueue_function[kernel](
        output,
        input_tt,
        scales_tt,
        Int32(num_rows),
        Int32(num_cols),
        execution_config=pdl_launch_config(
            grid_dim=grid_dim_val,
            block_dim=block_dim_val,
            pdl_level=pdl_level,
        ),
    )


def _cast_bf16_to_fp8(
    ctx: DeviceContext,
    output: TileTensor,
    input: TileTensor,
    num_rows: Int,
    num_cols: Int,
) raises:
    """Cast BF16 tensor to FP8 using elementwise kernel."""
    var out_tt = output.as_unsafe_any_origin()
    var in_tt = input.as_unsafe_any_origin()
    comptime assert out_tt.flat_rank == 2, "output must be rank 2"
    comptime assert in_tt.flat_rank == 2, "input must be rank 2"
    comptime assert out_tt.mut, "output must be mutable"

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def cast_fn[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == 2, "cast_fn only supports rank-2 tensors"
        out_tt.store(
            idx,
            in_tt.load[width=width](idx).cast[out_tt.dtype](),
        )

    elementwise[
        simd_width_of[input.dtype](),
        _trace_description="mxfp4_dequant_cast",
    ](cast_fn, (num_rows, num_cols), ctx)


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256))
)
@__name(t"cast_bf16_to_fp8_unit_scales")
def _cast_bf16_to_fp8_unit_scales_kernel[
    output_layout: TensorLayout,
    scales_layout: TensorLayout,
    input_layout: TensorLayout,
    output_engine: TensorEngine,
    scales_engine: TensorEngine,
    input_engine: TensorEngine,
    *,
    ELEMENTS_PER_THREAD: Int = 32,
](
    output: TileTensor[
        .float8_e4m3fn, output_layout, MutAnyOrigin, Engine=output_engine
    ],
    scales: TileTensor[
        .float8_e8m0fnu, scales_layout, MutAnyOrigin, Engine=scales_engine
    ],
    input: TileTensor[
        .bfloat16, input_layout, MutAnyOrigin, Engine=input_engine
    ],
    num_rows: Int32,
    num_cols: Int32,
):
    """Casts BF16 to FP8 and writes the unit E8M0 scale of every block.

    Same conversion as `_cast_bf16_to_fp8`, in one pass that also emits the
    `[num_rows, num_cols // 32]` block scales a block-scaled MMA consumes.
    The cast is unscaled, so every block scale is E8M0 `2^0` (bit pattern
    127) and the MMA reproduces the cast values exactly. Writing the scales
    here rather than in a second kernel keeps the per-block cost at one byte
    of stores.

    One thread covers one whole `ELEMENTS_PER_THREAD`-element block, so it is
    the sole writer of that block's scale, and copies it in chunks of the
    target's wider vector (a whole number of both the BF16 load and the FP8
    store vectors). Chunking narrower measured ~8% slower at M=64, where the
    kernel is bandwidth-bound and the load is the bottleneck.
    """
    comptime UNIT_E8M0 = bitcast[.float8_e8m0fnu](UInt8(127))
    comptime bf16_width = simd_width_of[
        DType.bfloat16, target=default_accelerator()
    ]()
    comptime fp8_width = simd_width_of[
        DType.float8_e4m3fn, target=default_accelerator()
    ]()
    comptime CHUNK = max(bf16_width, fp8_width)
    comptime assert (
        CHUNK % bf16_width == 0 and CHUNK % fp8_width == 0
    ), "a chunk must be a whole number of both operand vectors"
    comptime assert (
        ELEMENTS_PER_THREAD % CHUNK == 0
    ), "an MX block must be a whole number of chunks"
    var _num_rows = Int(num_rows)
    var blocks_per_row = Int(num_cols) // ELEMENTS_PER_THREAD
    var col_threads = grid_dim.x * block_dim.x

    for row in range(block_idx.y, _num_rows, grid_dim.y):
        for block in range(
            block_idx.x * block_dim.x + thread_idx.x,
            blocks_per_row,
            col_threads,
        ):
            var col = block * ELEMENTS_PER_THREAD
            comptime for i in range(ELEMENTS_PER_THREAD // CHUNK):
                var off = col + i * CHUNK
                output.store(
                    (row, off),
                    input.load[CHUNK]((row, off)).cast[DType.float8_e4m3fn](),
                )
            scales.store((row, block), UNIT_E8M0)


def _cast_bf16_to_fp8_unit_scales(
    ctx: DeviceContext,
    output: TileTensor,
    scales: TileTensor,
    input: TileTensor,
    num_rows: Int,
    num_cols: Int,
) raises:
    """Cast BF16 to FP8 and fill the matching unit E8M0 block scales.

    Combines `_cast_bf16_to_fp8` with filling `scales` with E8M0 `2^0`, i.e.
    the "no scaling" scale, so a block-scaled MMA can consume FP8 activations
    with the same values the plain cast produces.

    Args:
        ctx: Device context for kernel launch.
        output: FP8 destination [num_rows, num_cols].
        scales: E8M0 destination [num_rows, num_cols // 32].
        input: BF16 source [num_rows, num_cols].
        num_rows: Number of rows in all three tensors.
        num_cols: Number of columns of `output`/`input`; a multiple of 32.
    """
    var out_tt = output.as_unsafe_any_origin()
    var scales_tt = scales.as_unsafe_any_origin()
    var in_tt = input.as_unsafe_any_origin()
    comptime assert out_tt.flat_rank == 2, "output must be rank 2"
    comptime assert scales_tt.flat_rank == 2, "scales must be rank 2"
    comptime assert in_tt.flat_rank == 2, "input must be rank 2"
    comptime assert out_tt.mut, "output must be mutable"
    comptime assert scales_tt.mut, "scales must be mutable"
    comptime assert (
        out_tt.dtype == .float8_e4m3fn
    ), "output must be float8_e4m3fn"
    comptime assert (
        scales_tt.dtype == .float8_e8m0fnu
    ), "scales must be float8_e8m0fnu"
    comptime assert in_tt.dtype == .bfloat16, "input must be bfloat16"

    comptime MX_BLOCK = 32
    comptime ELEMENTS_PER_THREAD = MX_BLOCK
    comptime block_dim_x = 256
    debug_assert(
        num_cols % MX_BLOCK == 0,
        "num_cols must be a multiple of the 32-element MX block",
    )

    if num_rows == 0 or num_cols == 0:
        return

    comptime kernel = _cast_bf16_to_fp8_unit_scales_kernel[
        type_of(out_tt).LayoutType,
        type_of(scales_tt).LayoutType,
        type_of(in_tt).LayoutType,
        type_of(out_tt).Engine,
        type_of(scales_tt).Engine,
        type_of(in_tt).Engine,
        ELEMENTS_PER_THREAD=ELEMENTS_PER_THREAD,
    ]

    var blocks_per_row = num_cols // MX_BLOCK
    # grid.y carries rows; cap it at the hardware limit and let the kernel's
    # strided row loop cover the rest.
    comptime MAX_GRID_Y = 65535
    var grid_y = min(num_rows, MAX_GRID_Y)
    var threads_per_row = min(blocks_per_row, block_dim_x)
    ctx.enqueue_function[kernel](
        out_tt,
        scales_tt,
        in_tt,
        Int32(num_rows),
        Int32(num_cols),
        execution_config=GridBlockLaunchConfig(
            grid_dim=(ceildiv(blocks_per_row, threads_per_row), grid_y, 1),
            block_dim=(threads_per_row, 1, 1),
        ),
    )
