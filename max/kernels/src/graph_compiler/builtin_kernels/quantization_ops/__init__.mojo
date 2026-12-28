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


# ===-----------------------------------------------------------------------===#
# General imports
# ===-----------------------------------------------------------------------===#

"""Registers quantization and dequantization graph ops backed by the `quantization` and `linalg` kernels."""

from std.math import align_up
from std.sys import align_of
from std.sys.info import size_of
import extensibility
from max.algorithm import elementwise

# ===-----------------------------------------------------------------------===#
# Kernel imports
# ===-----------------------------------------------------------------------===#

from max.gpu.host import DeviceContext
from layout.tile_tensor import row_major
from max.gpu.host.info import is_cpu, is_gpu
from internal_utils.fp8_utils import fp8_quantize
from layout import (
    Coord,
    TileTensor,
    UNKNOWN_VALUE,
    coord_to_index_list,
    row_major,
)
from nn.activations import relu
from nn.normalization import rms_norm_quantize_dynamic_scaled_fp8
from builtin_kernels.rowwise_normalization import (
    layer_norm_quantize_dynamic_scaled_fp8,
    rms_norm_quantize_dynamic_scaled_fp8_dual,
)
from std.utils.coord import ComptimeInt, DynamicCoord
from linalg.fp8_quantization import (
    quantize_dynamic_scaled_fp8,
    quantize_dynamic_scaled_fp8_grouped_mx,
    quantize_tensor_dynamic_scaled_fp8,
)
from linalg.block_scaled_quantization import (
    moe_gather_quantize_mx_amd,
    moe_cast_window_bf16,
    moe_sort_gather_quantize_fused_compilable,
    moe_sort_gather_quantize_fused_supported,
    moe_sort_gather_quantize_mx_amd,
    moe_source_scatter_quantize_mx_amd,
    moe_source_scatter_quantize_supported,
    quantize_dynamic_block_scaled,
    quantize_block_scaled_with_amax,
    grouped_quantize_dynamic_scaled_fp4_async,
    grouped_quantize_dynamic_scaled_fp4_from_sources,
    grouped_quantize_nvfp4_row_amax,
    block_scales_interleave,
    quantize_dynamic_block_scaled_mxfp4,
    rms_norm_quantize_mxfp8_q_kv,
    rope_quantize_dynamic_block_scaled,
    swiglu_quantize_dynamic_block_scaled,
)
from nn.rms_norm_quantize_mxfp8 import (
    rms_norm_quantize_mxfp8,
    rms_norm_quantize_mxfp8_dual,
)
from linalg.swiglu_activation import get_swiglu_activation
from linalg.matmul.gpu.amd import (
    Shuffler,
    block_scaled_grouped_matmul_amd,
)
from linalg.mx_dequant import dequant_mx
from linalg.mxfp4_dequant import dequant_mxfp4
from linalg.nvfp4_dequant import dequant_nvfp4
from linalg.fp6_utils import FP6Format
from linalg.fp4_utils import MXFP8_SF_VECTOR_SIZE
from linalg.fp6_quantization import quantize_mxfp6_amd
from linalg.mxfp6_dequant import dequant_mxfp6
from nn.bicubic import resize_bicubic
from nn.moe import moe_create_indices
from nn.kv_cache import generic_get_paged_cache
from nn.kv_cache_ragged import unfused_qkv_matmul_ragged_paged_gguf_quantized
from nn.resize import (
    CoordinateTransformationMode,
    RoundMode,
    resize_cubic,
    resize_linear,
    resize_linear_gpu,
    resize_nearest_neighbor,
)
from quantization import (
    Q4sym,
    block_Q4_K,
    block_Q6_K,
    block_QK_K,
    q4_k_dequantize_impl,
    q6_k_dequantize_impl,
)
from quantization.qmatmul import matmul_qint4, matmul_qint4_pack_b
from quantization.qmatmul_gpu import (
    gpu_qint4_repack_GPTQ,
    matmul_gpu_qint4,
)
from quantization.qmatmul_k import (
    matmul_Q4_K,
    matmul_Q4_K_pack_b,
    matmul_Q6_K,
    matmul_Q6_K_pack_b,
)
from extensibility import (
    Fused,
    get_kernel_simd_width,
    Input,
    Loadable,
    LoadAccess,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
    unsafe_fused_view,
    UnsafeFusedView,
)
from std.logger import Logger

comptime logger = Logger()


# ===-----------------------------------------------------------------------===#


@extensibility.register("quantization.rms_norm_quantize_dynamic_scaled_float8")
struct RMSNormQuantizeDynamicScaledFloat8:
    """Registers the `quantization.rms_norm_quantize_dynamic_scaled_float8` graph op:
    `mo.composite.reduce.rms_norm` fused with a group-scaled (blockwise-FP8)
    `mo.composite.quantize_dynamic_scaled_fp8`. Same outputs and scale layout as the
    unfused pair; `group_size_or_per_token` must be a proper divisor of the
    row (per-token scales stay on the rms_norm + quantize composite).
    """

    @staticmethod
    def execute[
        input_type: DType,
        //,
        group_size_or_per_token: Int,
        multiply_before_cast: Bool,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        gamma: Some[Input & Tensor],
        epsilon: Float32,
        weight_offset: Scalar[dtype=input_type],
        scale_ub: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(input).dtype == input_type
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(gamma).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime num_cols = type_of(input)._shape_types[1].static_value
        comptime assert (
            num_cols != UNKNOWN_VALUE
        ), "rms_norm_quantize_dynamic_scaled_float8 needs a static row width"

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](row: Int, col: Int) {var input_view} -> SIMD[input_type, width]:
            return rebind[SIMD[input_type, width]](
                input_view.load[width=width, element_alignment=alignment](
                    Coord(row, col)
                )
            )

        rms_norm_quantize_dynamic_scaled_fp8[
            group_size=group_size_or_per_token,
            num_cols=num_cols,
            multiply_before_cast=multiply_before_cast,
        ](
            input_fn,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            gamma.to_tile_tensor[input_type](),
            epsilon.cast[input_type](),
            weight_offset,
            scale_ub,
            ctx,
            Int(input.shape()[0].value()),
        )


@extensibility.register("mo.layer_norm_quantize_dynamic_scaled_float8")
struct LayerNormQuantizeDynamicScaledFloat8:
    """Registers the `mo.layer_norm_quantize_dynamic_scaled_float8` graph op:
    a biased `layer_norm` (float32 statistics, rounded to the input dtype)
    fused with a group-scaled (blockwise-FP8)
    `mo.quantize_dynamic_scaled_float8`. Same outputs and scale layout as the
    unfused pair; `group_size_or_per_token` must be a proper divisor of the
    row, and the row width must be static.
    """

    @staticmethod
    def execute[
        group_size_or_per_token: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        gamma: Some[Input & Tensor],
        beta: Some[Input & Tensor],
        epsilon: Float32,
        scale_ub: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(beta), TileTensorable)
        comptime output_dtype = type_of(output).dtype
        comptime scales_dtype = type_of(scales).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(beta).rank == 1
        # The checkpoint keeps both weights in the block's dtype; the fused
        # op casts them up in its load, as `keep_dtype=False` does.
        comptime gamma_dtype = type_of(gamma).dtype
        comptime beta_dtype = type_of(beta).dtype

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime num_cols = type_of(input)._shape_types[1].static_value
        comptime assert (
            num_cols != UNKNOWN_VALUE
        ), "layer_norm_quantize_dynamic_scaled_float8 needs a static row width"

        # The layer norm runs in float32 whatever the row's dtype, as
        # `keep_dtype=False` does: `max.nn.norm.layer_norm` casts the input and
        # both weights up, normalizes, and rounds the result back. Only the
        # rounding back is visible to the quantize, so the cast up happens in
        # this load and costs no launch.
        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](coords: Coord) {var input_view} -> SIMD[DType.float32, width]:
            return rebind[SIMD[type_of(input_view).dtype, width]](
                input_view.load[width=width, element_alignment=alignment](
                    coords
                )
            ).cast[DType.float32]()

        var out_t = output.to_tile_tensor()
        var scales_t = scales.to_tile_tensor()

        @inline(.always)
        def fp8_fn[
            width: SIMDLength, alignment: Int
        ](coords: Coord, val: SIMD[output_dtype, width]) {var out_t}:
            out_t.store[alignment=alignment](coords, val)

        @inline(.always)
        def scale_fn(coords: Coord, val: Scalar[scales_dtype]) {var scales_t}:
            scales_t.store[width=1, alignment=1](coords, val)

        layer_norm_quantize_dynamic_scaled_fp8[
            DType.float32,
            type_of(input_view).dtype,
            gamma_dtype,
            beta_dtype,
            output_dtype,
            scales_dtype,
            2,
            group_size=group_size_or_per_token,
            num_cols=num_cols,
        ](
            input_fn,
            fp8_fn,
            scale_fn,
            input.shape().flatten(),
            ComptimeInt[num_cols](),
            gamma.to_tile_tensor[gamma_dtype](),
            beta.to_tile_tensor[beta_dtype](),
            epsilon,
            scale_ub,
            ctx,
        )


@extensibility.register("mo.rms_norm_quantize_dynamic_scaled_float8.dual")
struct RMSNormQuantizeDynamicScaledFloat8Dual:
    """Registers the `mo.rms_norm_quantize_dynamic_scaled_float8.dual` graph
    op: `mo.reduce.rms_norm` fused with a group-scaled (blockwise-FP8)
    `mo.quantize_dynamic_scaled_float8`, keeping the normalized row as a
    third output for the norm's other readers. Same outputs and scale layout
    as the unfused pair; `group_size_or_per_token` must be a proper divisor of
    the row.
    """

    @staticmethod
    def execute[
        group_size_or_per_token: Int,
        multiply_before_cast: Bool,
        weight_offset: Float32,
    ](
        normed: Some[Output & Tensor],
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        gamma: Some[Input & Tensor],
        epsilon: Float32,
        scale_ub: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime gamma_dtype = type_of(gamma).dtype
        comptime output_dtype = type_of(output).dtype
        comptime scales_dtype = type_of(scales).dtype

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)
        comptime input_type = type_of(input_view).dtype
        comptime assert type_of(input).dtype == input_type
        comptime assert type_of(normed).dtype == input_type

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime num_cols = type_of(input)._shape_types[1].static_value
        comptime assert num_cols != UNKNOWN_VALUE, (
            "rms_norm_quantize_dynamic_scaled_float8.dual needs a static row"
            " width"
        )

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](coords: Coord) {var input_view} -> SIMD[input_type, width]:
            return rebind[SIMD[type_of(input_view).dtype, width]](
                input_view.load[width=width, element_alignment=alignment](
                    coords
                )
            ).cast[input_type]()

        var normed_t = normed.to_tile_tensor()
        var out_t = output.to_tile_tensor()
        var scales_t = scales.to_tile_tensor()

        @inline(.always)
        def normed_fn[
            width: SIMDLength, alignment: Int
        ](coords: Coord, val: SIMD[input_type, width]) {var normed_t}:
            normed_t.store[alignment=alignment](
                coords, rebind[SIMD[type_of(normed_t).dtype, width]](val)
            )

        @inline(.always)
        def fp8_fn[
            width: SIMDLength, alignment: Int
        ](coords: Coord, val: SIMD[output_dtype, width]) {var out_t}:
            out_t.store[alignment=alignment](coords, val)

        @inline(.always)
        def scale_fn(coords: Coord, val: Scalar[scales_dtype]) {var scales_t}:
            scales_t.store[width=1, alignment=1](coords, val)

        rms_norm_quantize_dynamic_scaled_fp8_dual[
            input_type,
            input_type,
            gamma_dtype,
            output_dtype,
            scales_dtype,
            2,
            group_size=group_size_or_per_token,
            num_cols=num_cols,
            weight_offset=weight_offset,
            multiply_before_cast=multiply_before_cast,
        ](
            input_fn,
            normed_fn,
            fp8_fn,
            scale_fn,
            input.shape().flatten(),
            ComptimeInt[num_cols](),
            gamma.to_tile_tensor[gamma_dtype](),
            # Float32, as `rms_norm` takes it: rounding it to the input dtype
            # moves the rsqrt argument on every row.
            epsilon,
            scale_ub,
            ctx,
        )


@extensibility.register("mo.resize.nearest")
struct ResizeNearest:
    """Registers the `mo.resize.nearest` graph op with the graph compiler."""

    @staticmethod
    def execute[
        coordinate_transform_mode: Int,
        round_mode: Int,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        size: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        comptime assert type_of(size).rank == 1
        resize_nearest_neighbor[
            CoordinateTransformationMode(coordinate_transform_mode),
            RoundMode(round_mode),
        ](
            input.to_tile_tensor[dtype](),
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register_shape_function("mo.resize.nearest")
def resize_nearest_shape(
    input: Some[Tensor], size: Some[TileTensorable]
) -> DynamicCoord[.int, type_of(input).rank]:
    """Computes the output shape for the `mo.resize.nearest` graph op."""
    comptime assert type_of(size).rank == 1, "size must be rank 1"
    var size_tt = size.to_tile_tensor()
    var shape = DynamicCoord[.int, type_of(input).rank]()
    comptime for i in range(type_of(input).rank):
        shape.replace_dynamic[i](Scalar[DType.int](Int(size_tt[i])))

    return shape


@extensibility.register("mo.resize.linear")
struct ResizeLinear:
    """Registers the `mo.resize.linear` graph op with the graph compiler."""

    @staticmethod
    def execute[
        coordinate_transform_mode: Int,
        antialias: Bool,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        size: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        comptime assert type_of(size).rank == 1
        comptime if ctx.target.is_cpu():
            resize_linear[
                CoordinateTransformationMode(coordinate_transform_mode),
                antialias,
            ](
                input.to_tile_tensor[dtype](),
                output.to_tile_tensor(),
            )
        else:
            resize_linear_gpu[
                CoordinateTransformationMode(coordinate_transform_mode),
                antialias,
            ](
                input.to_tile_tensor[dtype](),
                output.to_tile_tensor(),
                ctx,
            )


@extensibility.register_shape_function("mo.resize.linear")
def resize_linear_shape(
    input: Some[Tensor], size: Some[TileTensorable]
) -> DynamicCoord[.int, type_of(input).rank]:
    """Computes the output shape for the `mo.resize.linear` graph op."""
    comptime assert type_of(size).rank == 1, "size must be rank 1"
    var size_tt = size.to_tile_tensor()
    var shape = DynamicCoord[.int, type_of(input).rank]()
    comptime for i in range(type_of(input).rank):
        shape.replace_dynamic[i](Scalar[DType.int](Int(size_tt[i])))

    return shape


@extensibility.register("mo.resize.bicubic")
struct ResizeBicubic:
    """Registers the `mo.resize.bicubic` graph op with the graph compiler."""

    @staticmethod
    def execute[
        antialias: Bool,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        size: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        comptime assert type_of(size).rank == 1
        # Every path resizes the input's N * C planes into the output's, and
        # a runtime size can name other counts than the input's.
        var in_shape = coord_to_index_list(
            input.to_tile_tensor[dtype]().layout.shape_coord()
        )
        var out_shape = coord_to_index_list(
            output.to_tile_tensor[dtype]().layout.shape_coord()
        )
        if in_shape[0] != out_shape[0] or in_shape[1] != out_shape[1]:
            raise Error(
                "mo.resize.bicubic resizes height and width only; its size"
                " must keep the input's batch and channel counts"
            )
        # Every output pixel reads input pixels, so a non-empty output of an
        # empty input would be read out of bounds or left unwritten.
        if (
            in_shape.flattened_length() == 0
            and out_shape.flattened_length() != 0
        ):
            raise Error(
                "mo.resize.bicubic cannot resize an empty input to a"
                " non-empty output"
            )
        comptime if not antialias:
            resize_bicubic[dtype=dtype](
                output.to_tile_tensor(),
                input.to_tile_tensor[dtype](),
                ctx,
            )
        elif not ctx.target.is_cpu():
            raise Error("an antialiased mo.resize.bicubic runs on the CPU")
        elif dtype != DType.float32 and dtype != DType.uint8:
            raise Error(
                "an antialiased mo.resize.bicubic takes float32 or uint8, not ",
                dtype,
            )
        else:
            comptime assert (
                type_of(input).rank == 4
            ), "an antialiased bicubic resize takes an NCHW tensor"
            # NCHW resizes as [N * C, H, W] planes, which resize_cubic takes
            # as [N * C, H, W, 1], and gives the same bits as an NHWC layout
            # of the same pixels.
            var in_tt = input.to_tile_tensor[dtype]()
            var out_tt = output.to_tile_tensor[dtype]()
            var in_planes = _as_planes(in_tt)
            var out_planes = _as_planes(out_tt)
            resize_cubic(
                in_tt.reshape(
                    row_major((in_planes[0], in_planes[1], in_planes[2], 1))
                ),
                out_tt.reshape(
                    row_major((out_planes[0], out_planes[1], out_planes[2], 1))
                ),
            )


def _as_planes[
    dtype: DType, //
](tensor: TileTensor[dtype, ...]) -> DynamicCoord[.int, 3]:
    """Returns the shape of an NCHW tensor viewed as [N * C, H, W]."""
    var shape = tensor.layout.shape_coord()
    return DynamicCoord[.int, 3](
        Int(shape[0]) * Int(shape[1]), Int(shape[2]), Int(shape[3])
    )


@extensibility.register_shape_function("mo.resize.bicubic")
def resize_bicubic_shape(
    input: Some[Tensor], size: Some[TileTensorable]
) -> DynamicCoord[.int, type_of(input).rank]:
    """Computes the output shape for the `mo.resize.bicubic` graph op."""
    comptime assert type_of(size).rank == 1, "size must be rank 1"
    var size_tt = size.to_tile_tensor()
    var shape = DynamicCoord[.int, type_of(input).rank]()
    comptime for i in range(type_of(input).rank):
        shape.replace_dynamic[i](Scalar[DType.int](Int(size_tt[i])))

    return shape


@extensibility.register("ggml_q4_0_dequantize")
struct GGMLQ40Dequantize:
    """Registers the `ggml_q4_0_dequantize` graph op with the graph compiler."""

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](output: Some[Output & Tensor], input: Some[Input & Tensor],) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        var input_tt = input.to_tile_tensor[.uint8]()
        var output_tt = output.to_tile_tensor[.float32]()
        # A trait argument's shape() is already a Coord.
        Q4sym[group_size=32].dequantize_and_write_to_tensor(
            input_tt,
            output_tt,
            output_tt.layout.shape_coord(),
        )


@extensibility.register_shape_function("ggml_q4_0_dequantize")
def ggml_q4_0_dequantize_shape(input: Some[Tensor]) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `ggml_q4_0_dequantize` graph op."""
    comptime assert type_of(input).dtype == .uint8, "input must be uint8"
    comptime assert type_of(input).rank == 2, "input must be rank 2"
    comptime block_nbytes = size_of[Q4sym[group_size=32]]()
    comptime quants_per_block = 32
    var shape = input.shape()
    var dim0 = Int(shape[0])
    var num_block_per_batch = (Int(shape.product()) // dim0) // block_nbytes
    return (dim0, quants_per_block * num_block_per_batch)


@extensibility.register("vroom_q4_0_matmul")
struct VroomQ40Matmul:
    """Registers the `vroom_q4_0_matmul` graph op with the graph compiler."""

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert ctx.target.is_cpu(), "only valid on CPUs"
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        matmul_qint4[32](
            a.to_tile_tensor[.float32](),
            b.to_tile_tensor[.uint8](),
            c.to_tile_tensor[.float32](),
            Optional(ctx.assert_cpu_target()),
        )


@extensibility.register_shape_function("vroom_q4_0_matmul")
def vroom_q4_0_matmul_shape(
    a: Some[Tensor], b: Some[Tensor]
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `vroom_q4_0_matmul` graph op."""
    comptime assert type_of(a).dtype == .float32, "a must be float32"
    comptime assert type_of(a).rank == 2, "a must be rank 2"
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    return DynamicCoord[.int, 2](
        Int(a.shape()[0]),
        Int(b.shape()[0]),
    )


@extensibility.register("vroom_q4_0_repack_weights")
struct VroomQ40RepackWeights:
    """Registers the `vroom_q4_0_repack_weights` graph op with the graph compiler.
    """

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](b_packed: Some[Output & Tensor], b: Some[Input & Tensor],) raises:
        comptime assert conforms_to(type_of(b_packed), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(b_packed).rank == 2
        comptime assert type_of(b).rank == 2
        matmul_qint4_pack_b[32](
            b.to_tile_tensor[.uint8](),
            b_packed.to_tile_tensor[.uint8](),
        )


@extensibility.register_shape_function("vroom_q4_0_repack_weights")
def vroom_q4_0_repack_weights_shape(
    b: Some[Tensor],
) -> type_of(b.shape()):
    """Computes the output shape for the `vroom_q4_0_repack_weights` graph op.
    """
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    return b.shape()


@extensibility.register("ggml_q4_k_dequantize")
struct GGMLQ4KDequantize:
    """Registers the `ggml_q4_k_dequantize` graph op with the graph compiler."""

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](output: Some[Output & Tensor], input: Some[Input & Tensor],) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        q4_k_dequantize_impl(
            input.to_tile_tensor[.uint8](),
            output.to_tile_tensor[.float32](),
        )


@extensibility.register_shape_function("ggml_q4_k_dequantize")
def ggml_q4_k_dequantize_shape(input: Some[Tensor]) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `ggml_q4_k_dequantize` graph op."""
    comptime assert type_of(input).dtype == .uint8, "input must be uint8"
    comptime assert type_of(input).rank == 2, "input must be rank 2"
    comptime block_nbytes = size_of[block_Q4_K]()
    comptime elements_per_block = block_QK_K.quantized_k

    var shape = input.shape()
    var dim0 = Int(shape[0])
    var num_block_per_batch = (Int(shape.product()) // dim0) // block_nbytes

    return (
        dim0,
        elements_per_block * num_block_per_batch,
    )


@extensibility.register("vroom_q4_k_matmul")
struct VroomQ4KMatmul:
    """Registers the `vroom_q4_k_matmul` graph op with the graph compiler."""

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert ctx.target.is_cpu(), "only valid on CPUs"
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        matmul_Q4_K(
            a.to_tile_tensor[.float32](),
            b.to_tile_tensor[.uint8](),
            c.to_tile_tensor[.float32](),
            Optional(ctx.assert_cpu_target()),
        )


@extensibility.register_shape_function("vroom_q4_k_matmul")
def vroom_q4_k_matmul_shape(
    a: Some[Tensor], b: Some[Tensor]
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `vroom_q4_k_matmul` graph op."""
    comptime assert type_of(a).dtype == .float32, "a must be float32"
    comptime assert type_of(a).rank == 2, "a must be rank 2"
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    return DynamicCoord[.int, 2](
        Int(a.shape()[0]),
        Int(b.shape()[0]),
    )


@extensibility.register("vroom_q4_k_repack_weights")
struct VroomQ4KRepackWeights:
    """Registers the `vroom_q4_k_repack_weights` graph op with the graph compiler.
    """

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](b_packed: Some[Output & Tensor], b: Some[Input & Tensor],) raises:
        comptime assert conforms_to(type_of(b_packed), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(b_packed).rank == 2
        comptime assert type_of(b).rank == 2
        matmul_Q4_K_pack_b(
            b.to_tile_tensor[.uint8](),
            b_packed.to_tile_tensor[.uint8](),
        )


@extensibility.register_shape_function("vroom_q4_k_repack_weights")
def vroom_q4_k_repack_weights_shape(
    b: Some[Tensor],
) -> type_of(b.shape()):
    """Computes the output shape for the `vroom_q4_k_repack_weights` graph op.
    """
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    return b.shape()


@extensibility.register("ggml_q6_k_dequantize")
struct GGMLQ6KDequantize:
    """Registers the `ggml_q6_k_dequantize` graph op with the graph compiler."""

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](output: Some[Output & Tensor], input: Some[Input & Tensor],) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        var input_tt = input.to_tile_tensor[.uint8]()
        var output_tt = output.to_tile_tensor[.float32]()
        # A trait argument's shape() is already a Coord.
        q6_k_dequantize_impl(
            input_tt,
            output_tt,
            output_tt.layout.shape_coord(),
        )


@extensibility.register_shape_function("ggml_q6_k_dequantize")
def ggml_q6_k_dequantize_shape(input: Some[Tensor]) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `ggml_q6_k_dequantize` graph op."""
    comptime assert type_of(input).dtype == .uint8, "input must be uint8"
    comptime assert type_of(input).rank == 2, "input must be rank 2"
    comptime block_nbytes = size_of[block_Q6_K]()
    comptime elements_per_block = block_QK_K.quantized_k

    var shape = input.shape()
    var dim0 = Int(shape[0])
    var num_block_per_batch = (Int(shape.product()) // dim0) // block_nbytes

    return (
        dim0,
        elements_per_block * num_block_per_batch,
    )


@extensibility.register("vroom_q6_k_matmul")
struct VroomQ6KMatmul:
    """Registers the `vroom_q6_k_matmul` graph op with the graph compiler."""

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert ctx.target.is_cpu(), "only valid on CPUs"
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        matmul_Q6_K(
            a.to_tile_tensor[.float32](),
            b.to_tile_tensor[.uint8](),
            c.to_tile_tensor[.float32](),
            Optional(ctx.assert_cpu_target()),
        )


@extensibility.register_shape_function("vroom_q6_k_matmul")
def vroom_q6_k_matmul_shape(
    a: Some[Tensor], b: Some[Tensor]
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `vroom_q6_k_matmul` graph op."""
    comptime assert type_of(a).dtype == .float32, "a must be float32"
    comptime assert type_of(a).rank == 2, "a must be rank 2"
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    return DynamicCoord[.int, 2](
        Int(a.shape()[0]),
        Int(b.shape()[0]),
    )


@extensibility.register("vroom_q6_k_repack_weights")
struct VroomQ6KRepackWeights:
    """Registers the `vroom_q6_k_repack_weights` graph op with the graph compiler.
    """

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](b_packed: Some[Output & Tensor], b: Some[Input & Tensor],) raises:
        comptime assert conforms_to(type_of(b_packed), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(b_packed).rank == 2
        comptime assert type_of(b).rank == 2
        matmul_Q6_K_pack_b(
            b.to_tile_tensor[.uint8](),
            b_packed.to_tile_tensor[.uint8](),
        )


@extensibility.register_shape_function("vroom_q6_k_repack_weights")
def vroom_q6_k_repack_weights_shape(
    b: Some[Tensor],
) -> type_of(b.shape()):
    """Computes the output shape for the `vroom_q6_k_repack_weights` graph op.
    """
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    return b.shape()


@extensibility.register("qmatmul_b4_g128")
struct QMatmulGPU_b4_g128:
    """Registers the `qmatmul_b4_g128` graph op with the graph compiler."""

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2

        matmul_gpu_qint4[128](
            c.to_tile_tensor[.bfloat16](),
            a.to_tile_tensor[.bfloat16](),
            b.to_tile_tensor[.uint8](),
            ctx,
        )


@extensibility.register_shape_function("qmatmul_b4_g128")
def qmatmul_b4_g128_shape(
    a: Some[Tensor], b: Some[Tensor]
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `qmatmul_b4_g128` graph op."""
    comptime assert type_of(a).rank == 2, "a must be rank 2"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    return DynamicCoord[.int, 2](
        Int(a.shape()[0]),
        Int(b.shape()[0]),
    )


@extensibility.register("GPTQ_gpu_repack_b4_g128")
struct QMatmulGPURepackGPTQ_b4_g128:
    """Registers the `GPTQ_gpu_repack_b4_g128` graph op with the graph compiler.
    """

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](
        b_packed: Some[Output & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(b_packed), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime assert type_of(b_packed).rank == 2
        comptime assert type_of(b).rank == 2

        gpu_qint4_repack_GPTQ[128](
            b.to_tile_tensor[.uint8](),
            b_packed.to_tile_tensor[.uint8](),
            ctx=ctx,
        )


@extensibility.register_shape_function("GPTQ_gpu_repack_b4_g128")
def GPTQ_gpu_repack_b4_g128_shape(b: Some[Tensor]) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `GPTQ_gpu_repack_b4_g128` graph op."""
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    var shape = b.shape()
    return DynamicCoord[.int, 2](Int(shape[1]), Int(shape[0]))


@extensibility.register("GPTQ_gpu_repack_b4_g128_desc_act")
struct QMatmulGPURepackGPTQ_b4_g128_desc_act:
    """Registers the `GPTQ_gpu_repack_b4_g128_desc_act` graph op with the graph compiler.
    """

    @staticmethod
    @inline(.always)
    def execute[
        _trace_name: StaticString,
    ](
        b_packed: Some[Output & Tensor],
        b: Some[Input & Tensor],
        perm_idx: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(b_packed), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(perm_idx), TileTensorable)
        comptime assert type_of(b_packed).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(perm_idx).rank == 1
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        var permutation = perm_idx.to_tile_tensor[.int32, mut=False]()
        # The helper takes the permutation as a pointer-backed tile, so rebuild
        # one over the argument's data; a non-pointer storage policy aborts
        # here at run time.
        gpu_qint4_repack_GPTQ[128](
            b.to_tile_tensor[.uint8](),
            b_packed.to_tile_tensor[.uint8](),
            rebind[
                TileTensor[.int32, type_of(row_major(Int(0))), ImmAnyOrigin]
            ](permutation.reshape(row_major(Int(permutation.dim[0]())))),
            ctx=ctx,
        )


@extensibility.register_shape_function("GPTQ_gpu_repack_b4_g128_desc_act")
def GPTQ_gpu_repack_b4_g128_desc_act_shape(
    b: Some[Tensor], perm_idx: Some[Tensor]
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `GPTQ_gpu_repack_b4_g128_desc_act` graph op.
    """
    comptime assert type_of(b).dtype == .uint8, "b must be uint8"
    comptime assert type_of(b).rank == 2, "b must be rank 2"
    comptime assert type_of(perm_idx).dtype == .int32, "perm_idx must be int32"
    comptime assert type_of(perm_idx).rank == 1, "perm_idx must be rank 1"
    var shape = b.shape()
    return DynamicCoord[.int, 2](Int(shape[1]), Int(shape[0]))


@extensibility.register("quantization.quantize.dynamic.block.scaled")
struct Struct_quantize_dynamic_block_scaled:
    """Registers the `quantization.quantize.dynamic.block.scaled` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert context.target.is_gpu(), (
            "quantize dynamic block scaled only support GPUs with native"
            " block scaled support"
        )

        quantize_dynamic_block_scaled[SF_VECTOR_SIZE=SF_VECTOR_SIZE,](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            input.to_tile_tensor(),
            tensor_sf,
            context,
        )


@extensibility.register("quantization.quantize.block.scaled.with.amax")
struct Struct_quantize_block_scaled_with_amax:
    """Registers the `quantization.quantize.block.scaled.with.amax` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        block_amax: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises:
        """Quantizes to NVFP4 with each block's scale taken from `block_amax`.

        Parameters:
            SF_VECTOR_SIZE: Elements per block scale.

        Args:
            output: The packed FP4 input of shape `[M, N // 2]`.
            scales: The block scales in the 5D TCGEN interleaved layout.
            input: The input of shape `[M, N]`.
            block_amax: `[M, N // SF_VECTOR_SIZE]` amax of each block.
            tensor_sf: The tensor-wise scale factor.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(block_amax), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 5
        comptime assert type_of(input).rank == 2
        comptime assert type_of(block_amax).rank == 2
        comptime assert context.target.is_gpu(), (
            "block-scaled quantization with given amax only supports GPUs"
            " with native block scaled support"
        )
        quantize_block_scaled_with_amax[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            input.to_tile_tensor(),
            block_amax.to_tile_tensor[DType.float32](),
            tensor_sf,
            context,
        )


@extensibility.register("mo.moe.gather.quantize.dynamic.block.scaled")
struct Struct_moe_gather_quantize_dynamic_block_scaled:
    """Registers the `mo.moe.gather.quantize.dynamic.block.scaled` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
        TOPK: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        token_expert_order: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        """Gathers and quantizes MoE-sorted rows to MXFP8 in one launch.

        Sorted row `p` reads source token row
        ``token_expert_order[p] // TOPK`` from the bf16 ``input`` and
        quantizes it as ``mo.quantize.dynamic.block.scaled`` does on AMD
        CDNA4, producing byte-identical payload and scale rows.

        Args:
            output: `[P, K]` float8_e4m3fn, one row per sorted slot.
            scales: `[P, K // SF_VECTOR_SIZE]` float8_e8m0fnu block scales,
                row-major.
            input: `[M, K]` bfloat16 activations, one row per token.
            token_expert_order: `moe_create_indices`'s `[P]` uint32 order,
                with ``P == M * TOPK``.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "the fused MoE gather+quantize only supports GPUs"
        comptime assert (
            SF_VECTOR_SIZE == MXFP8_SF_VECTOR_SIZE
        ), "the fused MoE gather+quantize is MXFP8-only (SF_VECTOR_SIZE 32)"
        comptime assert TOPK >= 1, "TOPK must be positive"

        moe_gather_quantize_mx_amd(
            context,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            input.to_tile_tensor(),
            token_expert_order.to_tile_tensor[.uint32](),
            TOPK,
        )


@extensibility.register("mo.moe.sort.gather.quantize.dynamic.block.scaled")
struct Struct_moe_sort_gather_quantize_dynamic_block_scaled:
    """Registers the `mo.moe.sort.gather.quantize.dynamic.block.scaled` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
        TOPK: Int,
        NUM_EXPERTS: Int,
        NUM_COLS: Int,
        CAST_COLS: Int,
    ](
        token_expert_order: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        window: Some[Output & Tensor],
        input: Some[Input & Tensor],
        topk_ids: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        """Sorts, gathers and quantizes the MoE routing glue to MXFP8.

        Produces the full `mo.moe.create.indices` contract plus the fused
        gather+quantize's two outputs in one graph node. The serving graph
        builds once over a dynamic token count, so the slot count is only
        known here, at execution: small launches take the one-launch
        sort+gather+quantize kernel, and the rest run
        ``moe_create_indices`` followed by the source-major scatter+quantize
        -- one CTA per source row, quantizing each token row once and
        fanning it out through ``restore_token_order`` -- falling back to
        the sorted-row ``moe_gather_quantize_mx_amd`` only on rows too wide
        for the source-major CTA. The same execution-time split
        ``mo.mla.graph.prefill.decode.paged`` makes.

        Args:
            token_expert_order: `[P]` uint32, the expert-sorted slot order.
            expert_start_indices: `[NUM_EXPERTS + 1]` uint32 CSR starts.
            restore_token_order: `[P]` uint32, `token_expert_order`'s
                inverse.
            expert_ids: `[NUM_EXPERTS]` int32 expert ids, `0..E-1`.
            expert_usage_stats: `[2]` uint32 usage stats.
            output: `[P, K]` float8_e4m3fn, one row per sorted slot.
            scales: `[P, K // SF_VECTOR_SIZE]` float8_e8m0fnu block scales,
                row-major.
            window: `[M, CAST_COLS]` bfloat16, the rest of the producer row
                that follows the `NUM_COLS` quantized columns, rounded on
                the way past. The one-launch arm writes it for free; the
                fallback arms launch `moe_cast_window_bf16`. `CAST_COLS` of
                0 makes it the empty `[M, 0]` tensor and skips both.
            input: `[M, K]` bfloat16 activations -- or the `float32` they
                were cast from, which rounds through bfloat16 inside the
                kernel -- one row per token.
            topk_ids: `[P]` int32 flat expert ids, one per (token, pick)
                pair, with ``P == M * TOPK``.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(type_of(window), TileTensorable)
        comptime assert conforms_to(type_of(topk_ids), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(window).rank == 2
        comptime assert type_of(window).dtype == .bfloat16
        comptime assert type_of(topk_ids).rank == 1
        comptime assert type_of(input).rank == 2
        comptime assert (
            context.target.is_gpu()
        ), "the fused MoE sort+gather+quantize only supports GPUs"
        comptime assert SF_VECTOR_SIZE == MXFP8_SF_VECTOR_SIZE, (
            "the fused MoE sort+gather+quantize is MXFP8-only"
            " (SF_VECTOR_SIZE 32)"
        )
        comptime assert TOPK >= 1, "TOPK must be positive"
        comptime assert NUM_EXPERTS >= 1, "NUM_EXPERTS must be positive"
        comptime assert (
            NUM_COLS % MXFP8_SF_VECTOR_SIZE == 0
        ), "NUM_COLS must be a multiple of the 32-element MX block"

        var output_tt = output.to_tile_tensor()
        var scales_tt = scales.to_tile_tensor()
        var input_tt = input.to_tile_tensor()
        var order_tt = token_expert_order.to_tile_tensor[.uint32]()
        var restore_tt = restore_token_order.to_tile_tensor[.uint32]()
        var start_tt = expert_start_indices.to_tile_tensor[.uint32]()
        var ids_tt = expert_ids.to_tile_tensor[.int32]()
        var stats_tt = expert_usage_stats.to_tile_tensor[.uint32]()
        var window_tt = window.to_tile_tensor[.bfloat16]()
        var num_rows_in = Int(input_tt.dim(0))
        # The window is one row per source token, `CAST_COLS` wide, and the
        # producer row has to hold the quantized columns and the window.
        comptime if CAST_COLS > 0:
            if (
                Int(window_tt.dim(0)) != num_rows_in
                or Int(window_tt.dim(1)) != CAST_COLS
                or Int(input_tt.dim(1)) < NUM_COLS + CAST_COLS
            ):
                raise Error(
                    "moe.sort.gather.quantize.dynamic.block.scaled: the"
                    " window must be [rows, CAST_COLS] and the input row must"
                    " hold NUM_COLS + CAST_COLS columns"
                )
            # The one-launch arm rewraps the window's pointer as a row-major
            # tile, so a strided window would be written at the wrong
            # addresses; that launcher carries only the pointer, so the
            # strides are checked here.
            if not (
                Int(window_tt.layout.stride[1]().value()) == 1
                and Int(window_tt.layout.stride[0]().value()) == CAST_COLS
            ):
                raise Error(
                    "moe.sort.gather.quantize.dynamic.block.scaled: the"
                    " window must be row-major contiguous"
                )
        # `CAST_COLS == 0` leaves the window empty: it is never read, and a
        # zero-width tensor's pointer is not touched.
        var window_p: Optional[
            MutPointer[Scalar[.bfloat16], MutAnyOrigin]
        ] = None
        comptime if CAST_COLS > 0:
            window_p = window_tt.as_unsafe_any_origin().unsafe_ptr()
        var topk_ids_tt = topk_ids.to_tile_tensor[.int32]()
        var num_slots = Int(topk_ids_tt.dim(0))
        # The fused and source-scatter kernels are instantiated behind
        # runtime checks, so their comptime shape limits must gate the
        # branches at compile time: a shape a kernel cannot build for
        # takes the fallback arm instead of failing the op's build.
        var fused_served = False
        comptime if moe_sort_gather_quantize_fused_compilable[
            NUM_EXPERTS, NUM_COLS
        ]():
            if moe_sort_gather_quantize_fused_supported(
                num_slots, NUM_EXPERTS, NUM_COLS
            ):
                moe_sort_gather_quantize_mx_amd[
                    num_experts=NUM_EXPERTS,
                    num_cols=NUM_COLS,
                    cast_cols=CAST_COLS,
                ](
                    context,
                    output_tt,
                    scales_tt,
                    input_tt,
                    order_tt,
                    start_tt,
                    restore_tt,
                    ids_tt,
                    stats_tt,
                    topk_ids_tt,
                    TOPK,
                    window=window_p,
                )
                fused_served = True
        if not fused_served:
            # The large-P arm: quantize each unique token row once and fan
            # the bytes out through `restore_token_order` -- one bf16 read
            # per token instead of one per sorted row -- and round the
            # trailing window in the same CTA, saving the separate cast
            # launch the sorted-row arm still needs. Rows too wide for the
            # source-major CTA keep the sorted-row kernel.
            # 1024 is the device's max block size: the source-scatter
            # kernel's one-CTA-per-source-row launch cannot stride columns.
            comptime source_arm = (
                NUM_COLS // 8 <= 1024
                and moe_source_scatter_quantize_supported(NUM_COLS)
            )
            comptime if CAST_COLS > 0:
                comptime if not source_arm:
                    moe_cast_window_bf16[
                        in_dtype=type_of(input).dtype,
                        num_cols=NUM_COLS,
                        cast_cols=CAST_COLS,
                    ](context, window_tt, input_tt)
            moe_create_indices[input_type=DType.int32](
                order_tt,
                start_tt,
                restore_tt,
                ids_tt,
                stats_tt,
                topk_ids_tt,
                context,
            )
            comptime if source_arm:
                moe_source_scatter_quantize_mx_amd[
                    num_cols=NUM_COLS, cast_cols=CAST_COLS
                ](
                    context,
                    output_tt,
                    scales_tt,
                    input_tt,
                    restore_token_order.to_tile_tensor[.uint32, mut=False](),
                    TOPK,
                    window=window_p,
                )
            else:
                moe_gather_quantize_mx_amd(
                    context,
                    output_tt,
                    scales_tt,
                    input_tt,
                    token_expert_order.to_tile_tensor[.uint32, mut=False](),
                    TOPK,
                )


@extensibility.register("quantization.swiglu.quantize.dynamic.block.scaled")
struct Struct_swiglu_quantize_dynamic_block_scaled:
    """Registers the `quantization.swiglu.quantize.dynamic.block.scaled` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
        activation: StaticString,
        swiglu_alpha: Float32,
        swiglu_limit: Float32,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        gate_up: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises:
        """Quantizes `activation(gate, up)` of a `[gate | up]` input to a block-scaled format.

        Parameters:
            SF_VECTOR_SIZE: Elements per block scale.
            activation: Activation name, bound from the op's same-named
                attribute; the activation is built at compile time.
            swiglu_alpha: The activation's alpha constant.
            swiglu_limit: The activation's clamp limit.

        Args:
            output: The quantized activation of shape `[M, N]` (or `N // 2`
                packed FP4).
            scales: The block scales in the 5D TCGEN interleaved layout on
                SM100/SM120, or rank-2 row-major on AMD CDNA4.
            gate_up: The input of shape `[M, 2 * N]`, `gate` then `up`.
            tensor_sf: The tensor-wise scale factor.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime scales_type = type_of(scales).dtype
        comptime in_dtype = type_of(gate_up).dtype
        comptime assert type_of(output).rank == 2
        comptime assert (
            type_of(scales).rank == 2 or type_of(scales).rank == 5
        ), "scales must be rank 2 (AMD) or rank 5 (SM100/SM120)"
        comptime assert type_of(gate_up).rank == 2
        comptime assert context.target.is_gpu(), (
            "gated block-scaled quantization only supports GPUs with native"
            " block scaled support"
        )
        comptime act = get_swiglu_activation[
            activation, swiglu_alpha, swiglu_limit
        ]
        swiglu_quantize_dynamic_block_scaled[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE, activation=act
        ](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            gate_up.to_tile_tensor(),
            tensor_sf,
            context,
        )


@extensibility.register("quantization.rope.quantize.dynamic.block.scaled")
struct Struct_rope_quantize_dynamic_block_scaled:
    """Registers the `quantization.rope.quantize.dynamic.block.scaled` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
        head_dim: Int,
        inverse: Bool,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises:
        """Rotates each head's trailing columns by RoPE, then quantizes to a block-scaled format.

        Parameters:
            SF_VECTOR_SIZE: Elements per block scale.
            head_dim: Columns per head.
            inverse: Whether to rotate by the conjugate of each frequency.

        Args:
            output: The quantized input of shape `[M, N]` (or `N // 2`
                packed FP4).
            scales: The block scales in the 5D TCGEN interleaved layout.
            input: The input of shape `[M, N]`, a whole number of heads a
                row.
            freqs: `[M, rope_dim]` interleaved `(cos, sin)` pairs.
            tensor_sf: The tensor-wise scale factor.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime scales_type = type_of(scales).dtype
        comptime in_dtype = type_of(input).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 5
        comptime assert type_of(input).rank == 2
        comptime assert type_of(freqs).rank == 2
        comptime assert context.target.is_gpu(), (
            "RoPE block-scaled quantization only supports GPUs with native"
            " block scaled support"
        )
        rope_quantize_dynamic_block_scaled[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE, head_dim=head_dim, inverse=inverse
        ](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            input.to_tile_tensor(),
            freqs.to_tile_tensor[DType.float32](),
            tensor_sf,
            context,
        )


@extensibility.register("quantization.rms_norm.quantize.mxfp8.q_kv")
struct Struct_rms_norm_quantize_mxfp8_q_kv:
    """Registers the `quantization.rms_norm.quantize.mxfp8.q_kv` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        kv_output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        kv_gamma: Some[Input & Tensor],
        epsilon: Float32,
        context: DeviceContext,
    ) raises:
        """RMS-normalizes the q and kv parts of each row, quantizing q to MXFP8.

        Args:
            output: The quantized q of shape `[M, q_cols]`.
            scales: The block scales of q in the 5D TCGEN interleaved layout.
            kv_output: The normalized kv of shape `[M, kv_cols]`.
            input: The input of shape `[M, q_cols + kv_cols]`, q then kv.
            q_gamma: The q weight.
            kv_gamma: The kv weight.
            epsilon: The RMS norm epsilon.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(kv_output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_gamma), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 5
        comptime assert type_of(kv_output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(kv_gamma).rank == 1
        comptime assert context.target.is_gpu(), (
            "RMS norm MXFP8 quantization only supports GPUs with native"
            " block scaled support"
        )
        rms_norm_quantize_mxfp8_q_kv(
            output.to_tile_tensor[DType.float8_e4m3fn](),
            scales.to_tile_tensor[DType.float8_e8m0fnu](),
            kv_output.to_tile_tensor[DType.bfloat16](),
            input.to_tile_tensor[DType.bfloat16](),
            q_gamma.to_tile_tensor[DType.bfloat16](),
            kv_gamma.to_tile_tensor[DType.bfloat16](),
            epsilon,
            context,
        )


@extensibility.register("quantization.rms_norm.quantize.mxfp8")
struct Struct_rms_norm_quantize_mxfp8:
    """Registers the `quantization.rms_norm.quantize.mxfp8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        epsilon: Float32,
        context: DeviceContext,
    ) raises:
        """RMS-normalizes each row and quantizes it to MXFP8 with block scales.

        Args:
            output: The quantized rows of shape `[M, cols]`.
            scales: The block scales in the 5D TCGEN interleaved layout.
            input: The input of shape `[M, cols]`.
            gamma: The RMS norm weight of shape `[cols]`.
            epsilon: The RMS norm epsilon.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 5
        comptime assert type_of(input).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime assert context.target.is_gpu(), (
            "RMS norm MXFP8 quantization only supports GPUs with native"
            " block scaled support"
        )
        rms_norm_quantize_mxfp8(
            output.to_tile_tensor[DType.float8_e4m3fn](),
            scales.to_tile_tensor[DType.float8_e8m0fnu](),
            input.to_tile_tensor[DType.bfloat16](),
            gamma.to_tile_tensor[DType.bfloat16](),
            epsilon,
            context,
        )


@extensibility.register("quantization.rms_norm.quantize.mxfp8.dual")
struct Struct_rms_norm_quantize_mxfp8_dual:
    """Registers the `quantization.rms_norm.quantize.mxfp8.dual` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output0: Some[Output & Tensor],
        scales0: Some[Output & Tensor],
        output1: Some[Output & Tensor],
        scales1: Some[Output & Tensor],
        input0: Some[Input & Tensor],
        input1: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        epsilon: Float32,
        context: DeviceContext,
    ) raises:
        """RMS-normalizes and MXFP8-quantizes two inputs sharing one weight.

        Args:
            output0: The quantized first input, `[M, cols]`.
            scales0: Its block scales in the 5D TCGEN interleaved layout.
            output1: The quantized second input, `[M, cols]`.
            scales1: Its block scales, laid out as `scales0`.
            input0: The first input of shape `[M, cols]`.
            input1: The second input of shape `[M, cols]`.
            gamma: The RMS norm weight both inputs share, `[cols]`.
            epsilon: The RMS norm epsilon.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output0), TileTensorable)
        comptime assert conforms_to(type_of(scales0), TileTensorable)
        comptime assert conforms_to(type_of(output1), TileTensorable)
        comptime assert conforms_to(type_of(scales1), TileTensorable)
        comptime assert conforms_to(type_of(input0), TileTensorable)
        comptime assert conforms_to(type_of(input1), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(output0).rank == 2
        comptime assert type_of(scales0).rank == 5
        comptime assert type_of(output1).rank == 2
        comptime assert type_of(scales1).rank == 5
        comptime assert type_of(input0).rank == 2
        comptime assert type_of(input1).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime assert context.target.is_gpu(), (
            "RMS norm MXFP8 quantization only supports GPUs with native"
            " block scaled support"
        )
        rms_norm_quantize_mxfp8_dual(
            output0.to_tile_tensor[DType.float8_e4m3fn](),
            scales0.to_tile_tensor[DType.float8_e8m0fnu](),
            input0.to_tile_tensor[DType.bfloat16](),
            output1.to_tile_tensor[DType.float8_e4m3fn](),
            scales1.to_tile_tensor[DType.float8_e8m0fnu](),
            input1.to_tile_tensor[DType.bfloat16](),
            gamma.to_tile_tensor[DType.bfloat16](),
            epsilon,
            context,
        )


@extensibility.register("quantization.grouped.quantize.dynamic.block.scaled")
struct Struct_grouped_quantize_dynamic_block_scaled:
    """Registers the `quantization.grouped.quantize.dynamic.block.scaled` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        scales_offsets: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        sf_tensor: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(scales_offsets), TileTensorable)
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(sf_tensor), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(scales_offsets).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(sf_tensor).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped quantize dynamic block scaled only supports GPUs"

        grouped_quantize_dynamic_scaled_fp4_async(
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            input.to_tile_tensor(),
            row_offsets.to_tile_tensor[.uint32](),
            scales_offsets.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            sf_tensor.to_tile_tensor[.float32](),
            context,
        )


@extensibility.register(
    "quantization.grouped.quantize.dynamic.block.scaled.with_row_indices"
)
struct Struct_grouped_quantize_dynamic_block_scaled_with_row_indices:
    """Registers the `quantization.grouped.quantize.dynamic.block.scaled.with_row_indices` graph op with the graph compiler.

    Row-gather variant of `quantization.grouped.quantize.dynamic.block.scaled`: output
    row `i` quantizes input row `row_indices[i] // row_index_divisor`, which
    fuses the MoE expert permutation gather into the quantize loads. MoE
    passes the routing slot order straight from `moe.create.indices` with
    the top-k as the divisor, so no kernel runs between the two to map slots
    to tokens. A separate op carries the extra operand because graph ops have
    no optional inputs, and the fusion lives in the kernel because prologue
    fusion absorbs only elementwise and view producers, not gathers. Fold it
    back into the base op once the graph compiler fuses gathers generically.
    """

    @inline(.always)
    @staticmethod
    def execute[
        row_index_divisor: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        scales_offsets: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        sf_tensor: Some[Input & Tensor],
        row_indices: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(scales_offsets), TileTensorable)
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(sf_tensor), TileTensorable)
        comptime assert conforms_to(type_of(row_indices), TileTensorable)
        comptime row_indices_dtype = type_of(row_indices).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(scales_offsets).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(sf_tensor).rank == 1
        comptime assert type_of(row_indices).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped quantize dynamic block scaled only supports GPUs"

        grouped_quantize_dynamic_scaled_fp4_async[
            row_indices_dtype=row_indices_dtype,
            row_index_divisor=row_index_divisor,
        ](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            input.to_tile_tensor(),
            row_offsets.to_tile_tensor[.uint32](),
            scales_offsets.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            sf_tensor.to_tile_tensor[.float32](),
            context,
            row_indices.to_tile_tensor().as_unsafe_any_origin().as_imm(),
        )


@extensibility.register(
    "quantization.grouped.quantize.dynamic.block.scaled.from_sources"
)
struct Struct_grouped_quantize_dynamic_block_scaled_from_sources:
    """Registers the `quantization.grouped.quantize.dynamic.block.scaled.from_sources` graph op with the graph compiler.

    Source-row variant of
    `quantization.grouped.quantize.dynamic.block.scaled.with_row_indices` for
    an MoE fan-out: input row `t` goes to the output rows
    `restore[t * top_k + k]`, the sorted positions `moe.create.indices`
    gives the token's slots. It reads and quantizes each input row once
    where the row-indices variant does so once per slot, and its outputs
    are that variant's, byte for byte, given the matching slot order.
    """

    @inline(.always)
    @staticmethod
    def execute[
        top_k: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        scales_offsets: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        sf_tensor: Some[Input & Tensor],
        restore: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(scales_offsets), TileTensorable)
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(sf_tensor), TileTensorable)
        comptime assert conforms_to(type_of(restore), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(scales_offsets).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(sf_tensor).rank == 1
        comptime assert type_of(restore).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped quantize dynamic block scaled only supports GPUs"

        grouped_quantize_dynamic_scaled_fp4_from_sources[top_k=top_k](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            input.to_tile_tensor(),
            row_offsets.to_tile_tensor[.uint32](),
            scales_offsets.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            sf_tensor.to_tile_tensor[.float32](),
            restore.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("quantization.grouped.quantize.nvfp4.row_scaled")
struct Struct_grouped_quantize_nvfp4_row_scaled:
    """Registers the `quantization.grouped.quantize.nvfp4.row_scaled` graph op with the graph compiler.

    Quantizes grouped BF16 rows to NVFP4 with a global scale per row, taken
    from the row's amax inside the kernel, and returns the scales for the
    grouped matmul's `a_row_scales`. The result is bit-identical to the
    chain of a row amax, two BF16 roundings and
    `quantization.grouped.quantize.dynamic.block.scaled` with a tensor-wise scale of 1.
    `apply_relu2` quantizes `relu(x) * relu(x)` in place of `x`, with
    `relu` from `nn.activations`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        apply_relu2: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        row_scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        scales_offsets: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(row_scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(scales_offsets), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(row_scales).rank == 1
        comptime assert type_of(input).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(scales_offsets).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped quantize nvfp4 row scaled only supports GPUs"

        @inline(.always)
        def input_fn[
            dtype: DType, width: SIMDLength
        ](v: SIMD[dtype, width]) -> SIMD[dtype, width]:
            comptime if apply_relu2 != 0:
                var r = relu(v)
                return r * r
            else:
                return v

        grouped_quantize_nvfp4_row_amax[input_fn=input_fn](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            row_scales.to_tile_tensor[.bfloat16](),
            input.to_tile_tensor(),
            row_offsets.to_tile_tensor[.uint32](),
            scales_offsets.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register(
    "quantization.grouped.quantize.nvfp4.row_scaled.with_row_indices"
)
struct Struct_grouped_quantize_nvfp4_row_scaled_with_row_indices:
    """Registers the `quantization.grouped.quantize.nvfp4.row_scaled.with_row_indices` graph op with the graph compiler.

    The row-gather variant of `quantization.grouped.quantize.nvfp4.row_scaled`: output
    row `i` quantizes input row `row_indices[i] // row_index_divisor`, with
    that row's own scale. A separate op carries the extra operand because
    graph ops have no optional inputs.
    """

    @inline(.always)
    @staticmethod
    def execute[
        apply_relu2: Int,
        row_index_divisor: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        row_scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        scales_offsets: Some[Input & Tensor],
        row_indices: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(row_scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(scales_offsets), TileTensorable)
        comptime assert conforms_to(type_of(row_indices), TileTensorable)
        comptime row_indices_dtype = type_of(row_indices).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(row_scales).rank == 1
        comptime assert type_of(input).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(scales_offsets).rank == 1
        comptime assert type_of(row_indices).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped quantize nvfp4 row scaled only supports GPUs"

        @inline(.always)
        def input_fn[
            dtype: DType, width: SIMDLength
        ](v: SIMD[dtype, width]) -> SIMD[dtype, width]:
            comptime if apply_relu2 != 0:
                var r = relu(v)
                return r * r
            else:
                return v

        grouped_quantize_nvfp4_row_amax[
            input_fn=input_fn,
            row_indices_dtype=row_indices_dtype,
            row_index_divisor=row_index_divisor,
        ](
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            row_scales.to_tile_tensor[.bfloat16](),
            input.to_tile_tensor(),
            row_offsets.to_tile_tensor[.uint32](),
            scales_offsets.to_tile_tensor[.uint32](),
            context,
            row_indices.to_tile_tensor().as_unsafe_any_origin().as_imm(),
        )


@extensibility.register("quantization.quantize.dynamic.block.scaled.mxfp4")
struct Struct_quantize_dynamic_block_scaled_mxfp4:
    """Registers the `quantization.quantize.dynamic.block.scaled.mxfp4` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert context.target.is_gpu(), (
            "quantize dynamic block scaled only support GPUs with native"
            " block scaled support"
        )

        quantize_dynamic_block_scaled_mxfp4(
            output.to_tile_tensor[.uint8](),
            scales.to_tile_tensor[.float8_e8m0fnu](),
            input.to_tile_tensor(),
            context,
        )


@extensibility.register("quantization.dequant.mxfp4")
struct Struct_dequant_mxfp4:
    """Registers the `quantization.dequant.mxfp4` graph op with the graph compiler.

    Rank-2 scales with bfloat16 or float8_e4m3fn output on a GPU take the
    original H100-oriented kernel. Float32 output and the rank-5 SM100
    interleaved scale layout (`[ceildiv(N, 128), ceildiv(K, 128), 32, 4, 4]`)
    use the shared `dequant_mx` kernel, which only produces bfloat16 or
    float32. GPU only.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime out_type = type_of(output).dtype
        comptime in_type = type_of(input).dtype
        comptime scales_type = type_of(scales).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime scales_rank = type_of(scales).rank
        comptime assert (
            context.target.is_gpu()
        ), "MXFP4 dequant only supports GPUs"
        comptime assert (
            in_type == .uint8
        ), "MXFP4 dequant input must be uint8 (packed FP4)"
        comptime assert (
            scales_type == .float8_e8m0fnu
        ), "MXFP4 dequant scales must be float8_e8m0fnu"
        comptime assert scales_rank in (
            2,
            5,
        ), "MXFP4 dequant scales must be rank 2 or rank 5 (SM100 interleaved)"

        var in_tt = input.to_tile_tensor()
        var scales_tt = scales.to_tile_tensor()
        var out_tt = output.to_tile_tensor()

        var num_rows = Int(in_tt.dim[0]())
        # num_cols is the unpacked column count (2x packed)
        var num_cols = Int(in_tt.dim[1]()) * 2

        comptime if scales_rank == 2 and out_type in (
            DType.bfloat16,
            DType.float8_e4m3fn,
        ):
            dequant_mxfp4(
                context,
                out_tt,
                in_tt,
                scales_tt,
                num_rows=num_rows,
                num_cols=num_cols,
            )
        else:
            comptime assert out_type in (
                DType.bfloat16,
                DType.float32,
            ), (
                "MXFP4 dequant output must be bfloat16 or float32 with rank-5"
                " scales; float8_e4m3fn needs rank-2 scales"
            )
            dequant_mx(
                context,
                out_tt,
                in_tt,
                scales_tt,
                num_rows=num_rows,
                num_cols=num_cols,
            )


@extensibility.register("quantization.dequant.mxfp8")
struct Struct_dequant_mxfp8:
    """Registers the `quantization.dequant.mxfp8` graph op with the graph compiler.

    Dequantizes MXFP8 weights (`float8_e4m3fn`, `[N, K]`) with
    `float8_e8m0fnu` block-32 scales to bfloat16 or float32. `scales` is either
    the rank-2 `[N, K // 32]` checkpoint layout or the rank-5 SM100
    interleaved layout `[ceildiv(N, 128), ceildiv(K, 128), 32, 4, 4]`.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime out_type = type_of(output).dtype
        comptime in_type = type_of(input).dtype
        comptime scales_type = type_of(scales).dtype
        comptime scales_rank = type_of(scales).rank
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert out_type in (
            DType.bfloat16,
            DType.float32,
        ), "MXFP8 dequant output must be bfloat16 or float32"
        comptime assert (
            in_type == .float8_e4m3fn
        ), "MXFP8 dequant input must be float8_e4m3fn"
        comptime assert (
            scales_type == .float8_e8m0fnu
        ), "MXFP8 dequant scales must be float8_e8m0fnu"
        comptime assert scales_rank in (
            2,
            5,
        ), "MXFP8 dequant scales must be rank 2 or rank 5 (SM100 interleaved)"

        var in_tt = input.to_tile_tensor()
        var scales_tt = scales.to_tile_tensor()
        var out_tt = output.to_tile_tensor()

        dequant_mx(
            context,
            out_tt,
            in_tt,
            scales_tt,
            num_rows=Int(in_tt.dim[0]()),
            num_cols=Int(in_tt.dim[1]()),
        )


@extensibility.register("quantization.dequant.nvfp4")
struct Struct_dequant_nvfp4:
    """Registers the `quantization.dequant.nvfp4` graph op with the graph compiler.

    Dequantizes packed NVFP4 weights to bfloat16 or float32. `scales` is either
    the rank-2 `[N, K // 16]` checkpoint layout or the rank-5 SM100 interleaved
    layout, and `tensor_sf` is the tensor-wide decode scale (`weight_scale_2`).
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime out_type = type_of(output).dtype
        comptime in_type = type_of(input).dtype
        comptime scales_type = type_of(scales).dtype
        comptime scales_rank = type_of(scales).rank
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert out_type in (
            DType.bfloat16,
            DType.float32,
        ), "NVFP4 dequant output must be bfloat16 or float32"
        comptime assert (
            in_type == .uint8
        ), "NVFP4 dequant input must be uint8 (packed FP4)"
        comptime assert (
            scales_type == .float8_e4m3fn
        ), "NVFP4 dequant scales must be float8_e4m3fn"
        comptime assert scales_rank in (
            2,
            5,
        ), "NVFP4 dequant scales must be rank 2 or rank 5 (SM100 interleaved)"

        var in_tt = input.to_tile_tensor()
        var scales_tt = scales.to_tile_tensor()
        var out_tt = output.to_tile_tensor()

        var num_rows = Int(in_tt.dim[0]())
        # num_cols is the unpacked column count (2x packed)
        var num_cols = Int(in_tt.dim[1]()) * 2

        dequant_nvfp4(
            context,
            out_tt,
            in_tt,
            scales_tt,
            tensor_sf,
            num_rows=num_rows,
            num_cols=num_cols,
        )


@extensibility.register("quantization.quantize.dynamic.block.scaled.mxfp6")
struct Struct_quantize_dynamic_block_scaled_mxfp6:
    """Registers the `quantization.quantize.dynamic.block.scaled.mxfp6` graph op.
    """

    @inline(.always)
    @staticmethod
    def execute[
        FP6_FORMAT: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert (
            context.target.is_gpu()
        ), "MXFP6 quantization requires a GPU with native block-scaled support"
        comptime assert FP6_FORMAT in (
            0,
            1,
        ), "FP6_FORMAT must be 0 (E2M3) or 1 (E3M2)"

        comptime fp6_format = (
            FP6Format.E2M3 if FP6_FORMAT == 0 else FP6Format.E3M2
        )
        quantize_mxfp6_amd[fp6_format](
            context,
            output.to_tile_tensor[.uint8](),
            scales.to_tile_tensor[.float8_e8m0fnu](),
            input.to_tile_tensor(),
        )


@extensibility.register("quantization.dequant.mxfp6")
struct Struct_dequant_mxfp6:
    """Registers the `quantization.dequant.mxfp6` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        FP6_FORMAT: Int,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime out_type = type_of(output).dtype
        comptime in_type = type_of(input).dtype
        comptime scales_type = type_of(scales).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert (
            context.target.is_gpu()
        ), "MXFP6 dequant only supports GPUs"
        comptime assert out_type in (
            DType.bfloat16,
            DType.float8_e4m3fn,
        ), "MXFP6 dequant output must be bfloat16 or float8_e4m3fn"
        comptime assert (
            in_type == .uint8
        ), "MXFP6 dequant input must be uint8 (packed FP6)"
        comptime assert (
            scales_type == .float8_e8m0fnu
        ), "MXFP6 dequant scales must be float8_e8m0fnu"
        comptime assert FP6_FORMAT in (
            0,
            1,
        ), "FP6_FORMAT must be 0 (E2M3) or 1 (E3M2)"

        var in_tt = input.to_tile_tensor()
        var scales_tt = scales.to_tile_tensor()
        var out_tt = output.to_tile_tensor()

        var num_rows = Int(in_tt.dim[0]())
        var num_cols = (Int(in_tt.dim[1]()) * 8) // 6

        comptime fp6_format = (
            FP6Format.E2M3 if FP6_FORMAT == 0 else FP6Format.E3M2
        )
        dequant_mxfp6[fp6_format](
            context,
            out_tt,
            in_tt,
            scales_tt,
            num_rows=num_rows,
            num_cols=num_cols,
        )


@extensibility.register("quantization.interleave.block.scales")
struct Struct_interleave_block_scales:
    """Registers the `quantization.interleave.block.scales` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
    ](
        output_scales: Some[Output & Tensor],
        input_scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output_scales), TileTensorable)
        comptime assert conforms_to(type_of(input_scales), TileTensorable)
        comptime scales_type = type_of(output_scales).dtype
        comptime assert type_of(output_scales).rank == 5
        comptime assert type_of(input_scales).rank == 2
        comptime assert context.target.is_gpu(), (
            "quantize dynamic block scaled only support GPUs with native"
            " block scaled support"
        )

        block_scales_interleave[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
            output_scales.to_tile_tensor(),
            input_scales.to_tile_tensor[scales_type](),
            context,
        )


@extensibility.register("quantization.block.scaled.preshuffle.b.5d")
struct Struct_block_scaled_preshuffle_b_5d:
    """Run the AMD CDNA4 MXFP4 B 5D preshuffle as a custom op.

    Used to pre-bake weights into `Shuffler[E].b_5d_grouped_layout` (the
    layout the `block_scaled_grouped_matmul_amd_preb` reader expects) without
    paying the >1 h CPU-side numpy shuffle on every model load.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert context.target.is_gpu(), (
            "quantization.block.scaled.preshuffle.b.5d is GPU-only (AMD CDNA4"
            " consumer)"
        )

        comptime assert type_of(output).rank == 3
        comptime assert type_of(input).rank == 3
        var raw_tt = input.to_tile_tensor[.uint8]()
        var dst_tt = output.to_tile_tensor[.uint8]()
        comptime E = type_of(raw_tt).static_shape[0]
        comptime N = type_of(raw_tt).static_shape[1]
        comptime K_BYTES = type_of(raw_tt).static_shape[2]
        Shuffler[E].preshuffle_b_5d[N=N, K_BYTES=K_BYTES](
            raw_tt, dst_tt, context
        )


@extensibility.register(
    "quantization.block.scaled.preshuffle.scale.4d_per_expert"
)
struct Struct_block_scaled_preshuffle_scale_4d_per_expert:
    """Per-step A-scale preshuffle for the AMD CDNA4 preb grouped matmul.

    Takes row-major E8M0 A-scales `[total_tokens, K_SCALES]` and writes
    cell-packed scales into per-expert fixed-stride slots of size
    `max_padded_M = align_up(max_num_tokens_per_expert, 32)`. The
    `block_scaled_grouped_matmul_amd_preb` kernel reads slot `e * max_padded_M`
    for expert slot `e`. Inactive slots and pad rows are left untouched
    by this kernel; the matmul's per-expert tight V# bound guards
    out-of-range reads.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        max_num_tokens_per_expert: UInt32,
        num_active_experts: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert context.target.is_gpu(), (
            "quantization.block.scaled.preshuffle.scale.4d_per_expert is"
            " GPU-only"
        )

        # E8M0 bytes feed the launcher as raw uint8 (the cell-packing is
        # byte-level). Bitcast the tiles so dtype metadata matches the
        # launcher's `DType.uint8` TileTensor sig.
        var raw_tt = (
            input.to_tile_tensor[.float8_e8m0fnu]().as_imm().bitcast[.uint8]()
        )
        var dst_tt = output.to_tile_tensor[.float8_e8m0fnu]().bitcast[.uint8]()
        var a_off_tt = expert_start_indices.to_tile_tensor[.uint32]()
        comptime K_SCALES = type_of(raw_tt).static_shape[1]
        var slot_rows = align_up(Int(max_num_tokens_per_expert), 32)
        if Int(num_active_experts) * slot_rows > Int(dst_tt.dim[0]()):
            raise Error(
                t"A-scale preshuffle needs {num_active_experts} slots of"
                t" {slot_rows} rows, but its output holds"
                t" {Int(dst_tt.dim[0]())} rows"
            )
        # Persistent grid: one CTA per WG slot, grid-strides real tiles.
        # `cu_count * 2` matches the matmul's persistent dispatch (see
        # `PreShuffledBGroupedGEMM.total_wg`).
        comptime total_wg = context.default_device_info.sm_count * 2
        Shuffler[1].preshuffle_grouped_scale_4d_gpu[K_SCALES=K_SCALES](
            raw_tt,
            dst_tt,
            a_off_tt,
            Int(num_active_experts),
            Int(max_num_tokens_per_expert),
            total_wg,
            context,
        )


@extensibility.register(
    "kv_cache.unfused_qkv_matmul.ragged.paged.gguf_quantized"
)
struct Struct_unfused_qkv_matmul_ragged_paged_gguf_quantized:
    """Registers the `kv_cache.unfused_qkv_matmul.ragged.paged.gguf_quantized` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        quantization_encoding_q: StaticString,
        quantization_encoding_k: StaticString,
        quantization_encoding_v: StaticString,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        q_weight: Some[Input & Tensor],
        k_weight: Some[Input & Tensor],
        v_weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(q_weight), TileTensorable)
        comptime assert conforms_to(type_of(k_weight), TileTensorable)
        comptime assert conforms_to(type_of(v_weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(q_weight).rank == 2
        comptime assert type_of(k_weight).rank == 2
        comptime assert type_of(v_weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == DType.float32
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        unfused_qkv_matmul_ragged_paged_gguf_quantized[
            quantization_encoding_q,
            quantization_encoding_k,
            quantization_encoding_v,
        ](
            hidden_state.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            q_weight.to_tile_tensor[.uint8](),
            k_weight.to_tile_tensor[.uint8](),
            v_weight.to_tile_tensor[.uint8](),
            kv_collection,
            layer_idx,
            output.to_tile_tensor[.float32](),
            ctx,
        )


@extensibility.register("quantization.quantize_static_scaled_float8")
struct QuantizeStaticScaledFloat8[*, scale_is_inverted: Bool]:
    """Registers the `quantization.quantize_static_scaled_float8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        scale_type: DType,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        scale: Scalar[scale_type],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime input_type = type_of(input).dtype
        comptime output_type = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime assert output_type in (
            DType.float8_e4m3fn,
            DType.float8_e4m3fnuz,
        ), "output dtype should be float8_e4m3fn or float8_e4m3fnuz"

        # A single-use elementwise producer feeding this quantize (MLP relu2,
        # the gated-group-norm final cast, residual casts) fuses INTO this
        # load lambda, saving one kernel launch + one full-width HBM
        # materialization per FP8 Linear activation. Math is bit-identical to
        # the standalone `quantize_static_scaled_fp8` path: cast to f32, then
        # `fp8_quantize(v, 1.0/scale)`. The original kernel ignored the
        # `scale_is_inverted` param and always used `1.0/scale`; preserved here.
        var inversed_scale = 1.0 / scale.cast[.float32]()

        # Project the host proxy to its access-enabled view so the body can
        # load on the GPU lane; the dense output is stored through its tile.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)
        var output_tile = output.to_tile_tensor()

        @inline(.always)
        def quant_fn[
            width: Int, element_alignment: Int = 1
        ](idx: Coord) {var input_view, var inversed_scale, var output_tile}:
            var v = rebind[SIMD[input_type, width]](
                input_view.load[
                    width=width, element_alignment=element_alignment
                ](idx)
            ).cast[.float32]()
            output_tile.store[
                width=width,
                alignment=min(
                    type_of(output).alignment,
                    element_alignment * align_of[output_type](),
                ),
            ](idx, fp8_quantize[output_type, use_clamp=True](v, inversed_scale))

        elementwise[
            simd_width=get_kernel_simd_width[output_type, ctx.target](),
            _trace_description="scaled_fp8_quant",
        ](quant_fn, output.shape().flatten(), ctx)


@extensibility.register("quantization.quantize_tensor_dynamic_scaled_float8")
struct QuantizeTensorDynamicScaledFloat8:
    """Registers the `quantization.quantize_tensor_dynamic_scaled_float8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        group_size_or_per_token: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        scale_ub: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime input_type = type_of(input).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](row: Int, col: Int) {var input_view} -> SIMD[input_type, width]:
            return rebind[SIMD[input_type, width]](
                input_view.load[width=width, element_alignment=alignment](
                    Coord(row, col)
                )
            )

        quantize_tensor_dynamic_scaled_fp8[
            in_dtype=input_type,
            group_size_or_per_token=group_size_or_per_token,
            num_cols=type_of(input)._shape_types[1].static_value,
        ](
            input_fn,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            scale_ub,
            ctx,
            num_rows=Int(input.shape()[0].value()),
        )


@extensibility.register(
    "quantization.quantize_dynamic_scaled_float8.grouped_mx"
)
struct QuantizeDynamicScaledFloat8GroupedMx:
    """Registers the `quantization.quantize_dynamic_scaled_float8.grouped_mx` graph op.

    1x128 e8m0 fp8 quantization of group-sorted rows that writes the scales
    straight into the grouped block-scaled GEMM's 5D MX scale tiles.
    """

    @inline(.always)
    @staticmethod
    def execute[
        amax_floor: Float32 = 0,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        group_starts: Some[Input & Tensor],
        scale_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(group_starts), TileTensorable)
        comptime assert conforms_to(type_of(scale_offsets), TileTensorable)
        comptime input_type = type_of(input).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 5
        comptime assert type_of(input).rank == 2
        comptime assert type_of(group_starts).rank == 1
        comptime assert type_of(scale_offsets).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](row: Int, col: Int) {var input_view} -> SIMD[input_type, width]:
            return rebind[SIMD[input_type, width]](
                input_view.load[width=width, element_alignment=alignment](
                    Coord(row, col)
                )
            )

        quantize_dynamic_scaled_fp8_grouped_mx[
            num_cols=type_of(input)._shape_types[1].static_value,
        ](
            input_fn,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            group_starts.to_tile_tensor[.uint32]().as_imm(),
            scale_offsets.to_tile_tensor[.uint32]().as_imm(),
            ctx,
            num_rows=Int(input.shape()[0].value()),
            amax_floor=amax_floor,
        )


@extensibility.register(
    "quantization.quantize_dynamic_scaled_float8.grouped_mx_gather"
)
struct QuantizeDynamicScaledFloat8GroupedMxGather:
    """Registers the `quantization.quantize_dynamic_scaled_float8.grouped_mx_gather` graph op.

    `quantization.quantize_dynamic_scaled_float8.grouped_mx` of `input`
    gathered by `row_index` (row `m` quantizes `input[row_index[m]]`),
    without materializing the gathered rows.
    """

    @inline(.always)
    @staticmethod
    def execute[
        amax_floor: Float32 = 0,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        row_index: Some[Input & Tensor],
        group_starts: Some[Input & Tensor],
        scale_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(row_index), TileTensorable)
        comptime assert conforms_to(type_of(group_starts), TileTensorable)
        comptime assert conforms_to(type_of(scale_offsets), TileTensorable)
        comptime input_type = type_of(input).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 5
        comptime assert type_of(input).rank == 2
        comptime assert type_of(row_index).rank == 1
        comptime assert type_of(group_starts).rank == 1
        comptime assert type_of(scale_offsets).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)
        var rows = row_index.to_tile_tensor[.int32]()

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](row: Int, col: Int) {var input_view, var rows} -> SIMD[
            input_type, width
        ]:
            var src_row = Int(rows.load[width=1](Coord(row)))
            return rebind[SIMD[input_type, width]](
                input_view.load[width=width, element_alignment=alignment](
                    Coord(src_row, col)
                )
            )

        quantize_dynamic_scaled_fp8_grouped_mx[
            num_cols=type_of(input)._shape_types[1].static_value,
        ](
            input_fn,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            group_starts.to_tile_tensor[.uint32]().as_imm(),
            scale_offsets.to_tile_tensor[.uint32]().as_imm(),
            ctx,
            num_rows=Int(row_index.shape()[0].value()),
            amax_floor=amax_floor,
        )


@extensibility.register("mo.composite.quantize_dynamic_scaled_fp8")
struct QuantizeDynamicScaledFloat8:
    """Registers the `mo.composite.quantize_dynamic_scaled_fp8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        group_size_or_per_token: Int,
        amax_floor: Float32 = 0,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        scale_ub: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime input_type = type_of(input).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        # The `0` default leaves the dynamic-scale floor unset.

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](row: Int, col: Int) {var input_view} -> SIMD[input_type, width]:
            return rebind[SIMD[input_type, width]](
                input_view.load[width=width, element_alignment=alignment](
                    Coord(row, col)
                )
            )

        quantize_dynamic_scaled_fp8[
            in_dtype=input_type,
            group_size_or_per_token=group_size_or_per_token,
            num_cols=type_of(input)._shape_types[1].static_value,
        ](
            input_fn,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            scale_ub,
            ctx,
            num_rows=Int(input.shape()[0].value()),
            amax_floor=amax_floor,
        )


@extensibility.register(
    "quantization.quantize_dynamic_scaled_float8.row_bounded"
)
struct QuantizeDynamicScaledFloat8RowBounded:
    """Registers the `quantization.quantize_dynamic_scaled_float8.row_bounded` graph op.

    Same numerics as `mo.composite.quantize_dynamic_scaled_fp8`, but the rows it
    touches stop at a count the GPU publishes rather than at the height of the
    input tensor. The EP MoE down projection needs this: its activation buffer
    is sized for the worst-case dispatch, the dispatch kernel writes the live
    row count into `row_offsets`, and the host never learns that count.

    A custom op rather than an operand on the composite, whose RMS-norm and
    all-reduce fusion patterns read only its input and `scale_ub`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        group_size_or_per_token: Int,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        scale_ub: Float32,
        row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime input_type = type_of(input).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(row_offsets).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](row: Int, col: Int) {var input_view} -> SIMD[input_type, width]:
            return rebind[SIMD[input_type, width]](
                input_view.load[width=width, element_alignment=alignment](
                    Coord(row, col)
                )
            )

        # `row_offsets` is the grouped-matmul prefix sum, so its last entry is
        # the total row count across all groups.
        var offsets = row_offsets.to_tile_tensor[.uint32]().as_imm()
        var row_limit = offsets.unsafe_ptr().unsafe_offset(
            Int(row_offsets.shape()[0].value()) - 1
        )

        quantize_dynamic_scaled_fp8[
            in_dtype=input_type,
            group_size_or_per_token=group_size_or_per_token,
            num_cols=type_of(input)._shape_types[1].static_value,
            row_bounded=True,
        ](
            input_fn,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            scale_ub,
            ctx,
            num_rows=Int(input.shape()[0].value()),
            row_limit=Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]](
                row_limit
            ),
        )


@extensibility.register(
    "quantization.quantize_dynamic_scaled_float8.pow2_scales"
)
struct QuantizeDynamicScaledFloat8Pow2Scales:
    """Registers the `quantization.quantize_dynamic_scaled_float8.pow2_scales` graph op.

    Same numerics as `mo.composite.quantize_dynamic_scaled_fp8` with
    `float8_e8m0fnu` scales, but the power-of-two scales are written widened
    to float32, the layout a blockwise fp8 matmul reads. This saves the
    separate cast kernel after each quantize.

    A custom op rather than an attribute on the composite, as with
    `row_bounded`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        group_size_or_per_token: Int,
        amax_floor: Float32 = 0,
    ](
        output: Some[Output & Tensor],
        scales: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        scale_ub: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime input_type = type_of(input).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(scales).rank == 2
        comptime assert type_of(input).rank == 2

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](row: Int, col: Int) {var input_view} -> SIMD[input_type, width]:
            return rebind[SIMD[input_type, width]](
                input_view.load[width=width, element_alignment=alignment](
                    Coord(row, col)
                )
            )

        quantize_dynamic_scaled_fp8[
            in_dtype=input_type,
            group_size_or_per_token=group_size_or_per_token,
            num_cols=type_of(input)._shape_types[1].static_value,
            pow2_scales=True,
        ](
            input_fn,
            output.to_tile_tensor(),
            scales.to_tile_tensor(),
            scale_ub,
            ctx,
            num_rows=Int(input.shape()[0].value()),
            amax_floor=amax_floor,
        )
