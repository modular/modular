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
"""Dragonfly registration for fused FP16 Conv2D and residual addition."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu.host import DeviceContext

from .._device import DRAGONFLY
from .conv_residual_adapter import conv2d_residual_add_fp16
from .conv_tiling import MAX_FILTER_AREA_PER_K_TILE


@extensibility.register("conv2d_residual_add", DRAGONFLY)
struct Conv2dResidualAdd:
    """Registers fused Conv2D, residual add, and optional bias for Dragonfly."""

    @staticmethod
    def execute[
        stride_h: Int,
        stride_w: Int,
        pad_top: Int,
        pad_bottom: Int,
        pad_left: Int,
        pad_right: Int,
        has_bias: Bool,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        filter: Some[Input & Tensor],
        source: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(filter), TileTensorable)
        comptime assert conforms_to(type_of(source), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 4
        comptime assert type_of(input).dtype == DType.float16
        comptime assert type_of(input).rank == 4
        comptime assert type_of(filter).dtype == DType.float16
        comptime assert type_of(filter).rank == 4
        comptime assert type_of(source).dtype == DType.float16
        comptime assert type_of(source).rank == 4
        comptime assert type_of(bias).dtype == DType.float16
        comptime assert type_of(bias).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "conv2d_residual_add on QAIC: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime if stride_h <= 0 or stride_w <= 0:
            raise Error("conv2d_residual_add on QAIC: strides must be positive")
        comptime if (
            pad_top < 0 or pad_bottom < 0 or pad_left < 0 or pad_right < 0
        ):
            raise Error(
                "conv2d_residual_add on QAIC: paddings must be nonnegative"
            )

        var batch = Int(input.shape()[0].value())
        var input_height = Int(input.shape()[1].value())
        var input_width = Int(input.shape()[2].value())
        var input_channels = Int(input.shape()[3].value())
        var output_batch = Int(output.shape()[0].value())
        var output_height = Int(output.shape()[1].value())
        var output_width = Int(output.shape()[2].value())
        var output_channels = Int(output.shape()[3].value())
        var filter_output_channels = Int(filter.shape()[0].value())
        var filter_channels = Int(filter.shape()[1].value())
        var filter_height = Int(filter.shape()[2].value())
        var filter_width = Int(filter.shape()[3].value())

        if (
            batch <= 0
            or input_height <= 0
            or input_width <= 0
            or input_channels <= 0
            or output_height <= 0
            or output_width <= 0
            or output_channels <= 0
            or filter_height <= 0
            or filter_width <= 0
        ):
            raise Error(
                "conv2d_residual_add on QAIC: all dimensions must be positive"
            )
        if output_batch != batch:
            raise Error(
                "conv2d_residual_add on QAIC: input and output batch must match"
            )
        if filter_channels != input_channels:
            raise Error(
                "conv2d_residual_add on QAIC: FCRS C must match NHWC input C"
            )
        if filter_output_channels != output_channels:
            raise Error(
                "conv2d_residual_add on QAIC: FCRS F must match NHWC output C"
            )
        if filter_height * filter_width > MAX_FILTER_AREA_PER_K_TILE:
            raise Error(
                (
                    "conv2d_residual_add on QAIC: filter spatial area must not"
                    " exceed "
                ),
                MAX_FILTER_AREA_PER_K_TILE,
            )
        if source.shape() != output.shape():
            raise Error(
                "conv2d_residual_add on QAIC: residual and output shapes must"
                " match"
            )
        comptime if has_bias:
            if Int(bias.shape()[0].value()) != output_channels:
                raise Error(
                    "conv2d_residual_add on QAIC: bias length must match output"
                    " channels"
                )

        var padded_height = input_height + pad_top + pad_bottom
        var padded_width = input_width + pad_left + pad_right
        if padded_height < filter_height or padded_width < filter_width:
            raise Error(
                "conv2d_residual_add on QAIC: filter does not fit padded input"
            )
        var expected_output_height = (
            padded_height - filter_height
        ) // stride_h + 1
        var expected_output_width = (
            padded_width - filter_width
        ) // stride_w + 1
        if (
            output_height != expected_output_height
            or output_width != expected_output_width
        ):
            raise Error(
                "conv2d_residual_add on QAIC: output shape does not match"
                " geometry"
            )

        conv2d_residual_add_fp16[has_bias](
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            input.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            filter.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            source.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            bias.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            input_height,
            input_width,
            input_channels,
            filter_height,
            filter_width,
            filter_channels,
            output_height,
            output_width,
            output_channels,
            stride_h,
            stride_w,
            pad_top,
            pad_left,
            ctx,
        )
