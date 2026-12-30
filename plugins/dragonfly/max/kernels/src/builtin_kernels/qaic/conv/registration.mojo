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
"""Dragonfly FP16 NHWC/FCRS Conv2D registration."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import Coord
from max.gpu.host import DeviceContext

from .._device import DRAGONFLY
from .conv_tiling import MAX_FILTER_AREA_PER_K_TILE
from .device_adapter import conv2d_fp16


@extensibility.register("mo.conv", DRAGONFLY)
struct Conv:
    """Registers the supported `mo.conv` subset for Dragonfly."""

    @staticmethod
    def execute[
        input_layout: StaticString,
        filter_layout: StaticString,
        has_epilogue_fusion: Bool,
        static_strides: Coord,
        static_dilations: Coord,
        static_padding: Coord,
        _trace_name: StaticString,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        filter: Some[Input & Tensor],
        strides: Some[Input & Tensor],
        dilation: Some[Input & Tensor],
        paddings: Some[Input & Tensor],
        num_groups: Scalar,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(filter), TileTensorable)
        comptime assert conforms_to(type_of(strides), TileTensorable)
        comptime assert conforms_to(type_of(dilation), TileTensorable)
        comptime assert conforms_to(type_of(paddings), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 4
        comptime assert type_of(input).dtype == DType.float16
        comptime assert type_of(input).rank == 4
        comptime assert type_of(filter).dtype == DType.float16
        comptime assert type_of(filter).rank == 4
        comptime assert type_of(strides).rank == 1
        comptime assert type_of(dilation).rank == 1
        comptime assert type_of(paddings).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "mo.conv on QAIC: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            not has_epilogue_fusion
        ), "mo.conv on QAIC: epilogue fusion is not supported"
        comptime assert (
            input_layout == "NHWC"
        ), "mo.conv on QAIC: only NHWC input/output is supported"
        comptime assert (
            filter_layout == "FCRS"
        ), "mo.conv on QAIC: only physical FCRS filters are supported"
        comptime assert (
            type_of(strides).dtype.is_integral()
            and type_of(dilation).dtype.is_integral()
            and type_of(paddings).dtype.is_integral()
        ), "mo.conv on QAIC: stride, dilation, and padding must be integral"

        if Int(strides.shape()[0].value()) != 2:
            raise Error("mo.conv on QAIC: Conv2D requires two strides")
        if Int(dilation.shape()[0].value()) != 2:
            raise Error("mo.conv on QAIC: Conv2D requires two dilations")
        if Int(paddings.shape()[0].value()) != 4:
            raise Error("mo.conv on QAIC: Conv2D requires four paddings")

        var groups = Int(num_groups)
        if groups <= 0:
            raise Error("mo.conv on QAIC: num_groups must be positive")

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
                "mo.conv on QAIC: all Conv2D dimensions must be positive"
            )
        if output_batch != batch:
            raise Error("mo.conv on QAIC: input and output batch must match")
        if input_channels % groups != 0:
            raise Error(
                "mo.conv on QAIC: input channels must be divisible by"
                " num_groups"
            )
        if output_channels % groups != 0:
            raise Error(
                "mo.conv on QAIC: output channels must be divisible by"
                " num_groups"
            )
        if filter_channels != input_channels // groups:
            raise Error(
                "mo.conv on QAIC: FCRS C must equal input channels per group"
            )
        if filter_output_channels != output_channels:
            raise Error("mo.conv on QAIC: FCRS F must match NHWC output C")
        if filter_height * filter_width > MAX_FILTER_AREA_PER_K_TILE:
            raise Error(
                "mo.conv on QAIC: filter spatial area must not exceed ",
                MAX_FILTER_AREA_PER_K_TILE,
            )

        var strides_tile = strides.to_tile_tensor()
        var dilation_tile = dilation.to_tile_tensor()
        var paddings_tile = paddings.to_tile_tensor()
        var stride_height = Int(strides_tile.load[width=1](Coord(0)))
        var stride_width = Int(strides_tile.load[width=1](Coord(1)))
        var dilation_height = Int(dilation_tile.load[width=1](Coord(0)))
        var dilation_width = Int(dilation_tile.load[width=1](Coord(1)))
        var padding_top = Int(paddings_tile.load[width=1](Coord(0)))
        var padding_bottom = Int(paddings_tile.load[width=1](Coord(1)))
        var padding_left = Int(paddings_tile.load[width=1](Coord(2)))
        var padding_right = Int(paddings_tile.load[width=1](Coord(3)))

        if stride_height <= 0 or stride_width <= 0:
            raise Error("mo.conv on QAIC: strides must be positive")
        if dilation_height <= 0 or dilation_width <= 0:
            raise Error("mo.conv on QAIC: dilations must be positive")
        if (
            padding_top < 0
            or padding_bottom < 0
            or padding_left < 0
            or padding_right < 0
        ):
            raise Error("mo.conv on QAIC: paddings must be nonnegative")

        var effective_filter_height = (filter_height - 1) * dilation_height + 1
        var effective_filter_width = (filter_width - 1) * dilation_width + 1
        var padded_height = input_height + padding_top + padding_bottom
        var padded_width = input_width + padding_left + padding_right
        if (
            padded_height < effective_filter_height
            or padded_width < effective_filter_width
        ):
            raise Error("mo.conv on QAIC: filter does not fit the padded input")

        var expected_output_height = (
            padded_height - effective_filter_height
        ) // stride_height + 1
        var expected_output_width = (
            padded_width - effective_filter_width
        ) // stride_width + 1
        if (
            output_height != expected_output_height
            or output_width != expected_output_width
        ):
            raise Error("mo.conv on QAIC: output shape does not match geometry")

        conv2d_fp16(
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
            groups,
            stride_height,
            stride_width,
            dilation_height,
            dilation_width,
            padding_top,
            padding_left,
            ctx,
        )
