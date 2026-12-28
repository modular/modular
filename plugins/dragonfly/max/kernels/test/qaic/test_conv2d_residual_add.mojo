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

from std.math import abs, ceildiv, nan
from std.random import random_float64, seed
from std.testing import TestSuite, assert_equal

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.conv.conv_residual_adapter import (
    conv2d_residual_add_fp16,
)
from builtin_kernels.qaic.conv.conv_problem import Conv2DProblemShape
from builtin_kernels.qaic.conv.conv_tiling import select_conv2d_tiles
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


def _random_float16() -> Float16:
    return random_float64(min=-0.25, max=0.25).cast[.float32]().cast[.float16]()


def _run_conv2d_residual_add_case[
    batch: Int,
    input_height: Int,
    input_width: Int,
    input_channels: Int,
    filter_height: Int,
    filter_width: Int,
    output_height: Int,
    output_width: Int,
    output_channels: Int,
    stride_height: Int,
    stride_width: Int,
    padding_top: Int,
    padding_left: Int,
    has_bias: Bool,
    sparse_input: Bool,
    seed_value: Int,
]() raises:
    comptime if sparse_input:
        comptime assert input_channels >= 2

    comptime input_elements = (
        batch * input_height * input_width * input_channels
    )
    comptime filter_area = filter_height * filter_width
    comptime filter_elements = (output_channels * input_channels * filter_area)
    comptime output_elements = (
        batch * output_height * output_width * output_channels
    )
    comptime guard_elements = 64

    seed(seed_value)
    var input_host = List(length=input_elements, fill=Float16(0))
    var filter_host = List(length=filter_elements, fill=Float16(0))
    var residual_host = List(length=output_elements, fill=Float16(0))
    var bias_host = List(length=output_channels, fill=Float16(0))
    var output_host = List(
        length=output_elements + guard_elements, fill=nan[.float16]()
    )
    var expected = List(length=output_elements, fill=Float16(0))

    comptime if sparse_input:
        for position in range(batch * input_height * input_width):
            var channel0 = position % input_channels
            var channel1 = (channel0 + input_channels // 2) % input_channels
            var input_base = position * input_channels
            input_host[input_base + channel0] = _random_float16()
            input_host[input_base + channel1] = _random_float16()
    else:
        for i in range(input_elements):
            input_host[i] = _random_float16()

    for i in range(filter_elements):
        filter_host[i] = _random_float16()
    for channel in range(output_channels):
        bias_host[channel] = _random_float16()
    for i in range(output_elements):
        residual_host[i] = _random_float16()

    for batch_index in range(batch):
        for output_row in range(output_height):
            for output_col in range(output_width):
                for output_channel in range(output_channels):
                    var accumulator = Float32(0.0)
                    for filter_row in range(filter_height):
                        var input_row = (
                            output_row * stride_height
                            - padding_top
                            + filter_row
                        )
                        if input_row < 0 or input_row >= input_height:
                            continue
                        for filter_col in range(filter_width):
                            var input_col = (
                                output_col * stride_width
                                - padding_left
                                + filter_col
                            )
                            if input_col < 0 or input_col >= input_width:
                                continue
                            var position = (
                                batch_index * input_height + input_row
                            ) * input_width + input_col
                            var input_base = position * input_channels
                            var filter_base = (
                                output_channel * input_channels * filter_area
                                + filter_row * filter_width
                                + filter_col
                            )
                            comptime if sparse_input:
                                var channel0 = position % input_channels
                                var channel1 = (
                                    channel0 + input_channels // 2
                                ) % input_channels
                                accumulator += Float32(
                                    input_host[input_base + channel0]
                                ) * Float32(
                                    filter_host[
                                        filter_base + channel0 * filter_area
                                    ]
                                )
                                accumulator += Float32(
                                    input_host[input_base + channel1]
                                ) * Float32(
                                    filter_host[
                                        filter_base + channel1 * filter_area
                                    ]
                                )
                            else:
                                for input_channel in range(input_channels):
                                    accumulator += Float32(
                                        input_host[input_base + input_channel]
                                    ) * Float32(
                                        filter_host[
                                            filter_base
                                            + input_channel * filter_area
                                        ]
                                    )
                    var output_index = (
                        (batch_index * output_height + output_row)
                        * output_width
                        + output_col
                    ) * output_channels + output_channel
                    var fused = Float16(accumulator)
                    fused += residual_host[output_index]
                    comptime if has_bias:
                        fused += bias_host[output_channel]
                    expected[output_index] = fused

    var guard_value = Float16(123.0)
    for i in range(guard_elements):
        output_host[output_elements + i] = guard_value

    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[.float16](input_elements)
        var filter_dev = ctx.enqueue_create_buffer[.float16](filter_elements)
        var residual_dev = ctx.enqueue_create_buffer[.float16](output_elements)
        var bias_dev = ctx.enqueue_create_buffer[.float16](output_channels)
        var output_dev = ctx.enqueue_create_buffer[.float16](
            output_elements + guard_elements
        )
        ctx.enqueue_copy(input_dev, input_host)
        ctx.enqueue_copy(filter_dev, filter_host)
        ctx.enqueue_copy(residual_dev, residual_host)
        ctx.enqueue_copy(bias_dev, bias_host)
        ctx.enqueue_copy(output_dev, output_host)

        conv2d_residual_add_fp16[has_bias](
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            input_dev.unsafe_ptr().as_unsafe_any_origin(),
            filter_dev.unsafe_ptr().as_unsafe_any_origin(),
            residual_dev.unsafe_ptr().as_unsafe_any_origin(),
            bias_dev.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            input_height,
            input_width,
            input_channels,
            filter_height,
            filter_width,
            input_channels,
            output_height,
            output_width,
            output_channels,
            stride_height,
            stride_width,
            padding_top,
            padding_left,
            ctx,
        )
        ctx.enqueue_copy(output_host, output_dev)
        ctx.synchronize()

    var mismatches = 0
    for i in range(output_elements):
        var actual = Float32(output_host[i])
        var reference = Float32(expected[i])
        var tolerance = 0.01 + 0.01 * abs(reference)
        if actual != actual or abs(actual - reference) > tolerance:
            mismatches += 1

    var guard_corruptions = 0
    for i in range(guard_elements):
        if output_host[output_elements + i] != guard_value:
            guard_corruptions += 1

    assert_equal(mismatches, 0)
    assert_equal(guard_corruptions, 0)
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = input_host^
    _ = filter_host^
    _ = residual_host^
    _ = bias_host^


def test_conv2d_residual_add_fp16_1x1_channel_tail() raises:
    _run_conv2d_residual_add_case[
        1, 2, 2, 32, 1, 1, 2, 2, 5, 1, 1, 0, 0, True, False, 2001
    ]()


def test_conv2d_residual_add_fp16_3x3_multi_nsp() raises:
    _run_conv2d_residual_add_case[
        1, 16, 16, 64, 3, 3, 16, 16, 128, 1, 1, 1, 1, True, True, 2002
    ]()


def test_conv2d_residual_add_fp16_3x3_multi_k() raises:
    _run_conv2d_residual_add_case[
        1, 8, 8, 512, 3, 3, 8, 8, 512, 1, 1, 1, 1, True, True, 2003
    ]()


def test_conv2d_residual_add_fp16_no_bias_stride_padding() raises:
    _run_conv2d_residual_add_case[
        1, 9, 10, 32, 3, 3, 5, 5, 37, 2, 2, 1, 1, False, False, 2004
    ]()


def test_conv2d_residual_add_fp16_batch_multi_m_nsp() raises:
    var problem = Conv2DProblemShape(
        batch=2,
        input_height=24,
        input_width=24,
        input_channels=32,
        filter_height=3,
        filter_width=3,
        filter_channels=32,
        output_height=24,
        output_width=24,
        output_channels=96,
        num_groups=1,
    )
    var config = select_conv2d_tiles(problem, DRAGONFLY_NUM_CORES)
    var num_m_tiles = ceildiv(problem.gemm_m(), config.MC)
    var num_n_tiles = ceildiv(problem.gemm_n(), config.NC)
    assert_equal(num_m_tiles, 3)
    assert_equal(num_n_tiles, 2)
    assert_equal(num_m_tiles * num_n_tiles, 6)
    _run_conv2d_residual_add_case[
        2, 24, 24, 32, 3, 3, 24, 24, 96, 1, 1, 1, 1, True, False, 2005
    ]()


def test_conv2d_residual_add_fp16_3x3_dense_multi_k() raises:
    var problem = Conv2DProblemShape(
        batch=1,
        input_height=4,
        input_width=4,
        input_channels=256,
        filter_height=3,
        filter_width=3,
        filter_channels=256,
        output_height=4,
        output_width=4,
        output_channels=96,
        num_groups=1,
    )
    var config = select_conv2d_tiles(problem, DRAGONFLY_NUM_CORES)
    assert_equal(ceildiv(problem.gemm_k(), config.KC), 2)
    _run_conv2d_residual_add_case[
        1, 4, 4, 256, 3, 3, 4, 4, 96, 1, 1, 1, 1, True, False, 2006
    ]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
