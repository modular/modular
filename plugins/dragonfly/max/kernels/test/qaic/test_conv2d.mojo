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

from std.math import abs, nan
from std.random import random_float64, seed
from std.testing import TestSuite, assert_equal, assert_true

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.conv.conv_dma import _can_stage_input_slab
from builtin_kernels.qaic.conv.conv_indices import Conv2DIndexMapper
from builtin_kernels.qaic.conv.conv_problem import Conv2DProblemShape
from builtin_kernels.qaic.conv.conv_tiling import select_conv2d_tiles
from builtin_kernels.qaic.conv.device_adapter import conv2d_fp16
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


def _random_float16() -> Float16:
    return random_float64(min=-0.25, max=0.25).cast[.float32]().cast[.float16]()


def _assert_slab_tiles(
    mapper: Conv2DIndexMapper,
    expect_mid_row_slab: Bool,
    expect_batch_crossing: Bool,
) raises:
    """Asserts which M tiles the kernel's own tiling gives for `mapper`.

    The tile boundaries come from the matmul tiling heuristic, so a case that
    targets the mid-row slab or a batch-crossing tile checks here that it still
    reaches that path. The kernel launches on all cores, so its NSP count is
    `DRAGONFLY_NUM_CORES`.
    """
    var config = select_conv2d_tiles(mapper.problem, DRAGONFLY_NUM_CORES)
    var filter_area = mapper.problem.filter_height * mapper.problem.filter_width
    var channel_count = min(
        config.KC // filter_area, mapper.problem.filter_channels
    )
    var width = mapper.problem.output_width
    var spatial = mapper.problem.output_height * width
    var gemm_m = mapper.problem.gemm_m()
    var mid_row_slabs = 0
    var batch_crossings = 0
    for m_start in range(0, gemm_m, config.MC):
        var m_last = min(m_start + config.MC, gemm_m) - 1
        if m_start // spatial != m_last // spatial:
            batch_crossings += 1
            continue
        var use_slab, _, _ = _can_stage_input_slab(
            mapper, m_start, config.MC, config.KC, config.NC, channel_count
        )
        if use_slab and (m_start % width != 0 or m_last % width != width - 1):
            mid_row_slabs += 1
    if expect_mid_row_slab:
        assert_true(mid_row_slabs > 0, "no slab tile starts or ends mid-row")
    if expect_batch_crossing:
        assert_true(batch_crossings > 0, "no M tile crosses a batch boundary")


def _run_conv2d_case[
    batch: Int,
    input_height: Int,
    input_width: Int,
    input_channels: Int,
    filter_height: Int,
    filter_width: Int,
    output_height: Int,
    output_width: Int,
    output_channels: Int,
    num_groups: Int,
    stride_height: Int,
    stride_width: Int,
    dilation_height: Int,
    dilation_width: Int,
    padding_top: Int,
    padding_left: Int,
    seed_value: Int,
    sparse_input: Bool,
    guard_elements: Int,
    expect_mid_row_slab: Bool = False,
    expect_batch_crossing: Bool = False,
]() raises:
    comptime assert input_channels % num_groups == 0
    comptime assert output_channels % num_groups == 0
    comptime if sparse_input:
        comptime assert num_groups == 1
        comptime assert input_channels >= 2

    comptime channels_per_group = input_channels // num_groups
    comptime if expect_mid_row_slab or expect_batch_crossing:
        _assert_slab_tiles(
            Conv2DIndexMapper(
                problem=Conv2DProblemShape(
                    batch=batch,
                    input_height=input_height,
                    input_width=input_width,
                    input_channels=input_channels,
                    filter_height=filter_height,
                    filter_width=filter_width,
                    filter_channels=channels_per_group,
                    output_height=output_height,
                    output_width=output_width,
                    output_channels=output_channels,
                    num_groups=num_groups,
                ),
                stride_height=stride_height,
                stride_width=stride_width,
                dilation_height=dilation_height,
                dilation_width=dilation_width,
                padding_top=padding_top,
                padding_left=padding_left,
            ),
            expect_mid_row_slab,
            expect_batch_crossing,
        )
    comptime output_channels_per_group = output_channels // num_groups
    comptime input_elements = (
        batch * input_height * input_width * input_channels
    )
    comptime filter_elements = (
        output_channels * channels_per_group * filter_height * filter_width
    )
    comptime output_elements = (
        batch * output_height * output_width * output_channels
    )
    comptime guarded_output_elements = output_elements + guard_elements

    seed(seed_value)
    var input_host = List(length=input_elements, fill=Float16(0))
    var filter_host = List(length=filter_elements, fill=Float16(0))
    var output_host = List(length=guarded_output_elements, fill=nan[.float16]())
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

    var guard_value = Float16(123.0)
    for i in range(guard_elements):
        output_host[output_elements + i] = guard_value

    for batch_index in range(batch):
        for output_row in range(output_height):
            for output_col in range(output_width):
                for output_channel in range(output_channels):
                    var accumulator = Float32(0.0)
                    var group = output_channel // output_channels_per_group
                    var input_channel_start = group * channels_per_group
                    for filter_row in range(filter_height):
                        var input_row = (
                            output_row * stride_height
                            - padding_top
                            + filter_row * dilation_height
                        )
                        if input_row < 0 or input_row >= input_height:
                            continue
                        for filter_col in range(filter_width):
                            var input_col = (
                                output_col * stride_width
                                - padding_left
                                + filter_col * dilation_width
                            )
                            if input_col < 0 or input_col >= input_width:
                                continue
                            var position = (
                                batch_index * input_height + input_row
                            ) * input_width + input_col
                            var input_base = position * input_channels
                            var filter_base = (
                                output_channel
                                * channels_per_group
                                * filter_height
                                * filter_width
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
                                        filter_base
                                        + channel0
                                        * filter_height
                                        * filter_width
                                    ]
                                )
                                accumulator += Float32(
                                    input_host[input_base + channel1]
                                ) * Float32(
                                    filter_host[
                                        filter_base
                                        + channel1
                                        * filter_height
                                        * filter_width
                                    ]
                                )
                            else:
                                for channel_in_group in range(
                                    channels_per_group
                                ):
                                    var input_channel = (
                                        input_channel_start + channel_in_group
                                    )
                                    accumulator += Float32(
                                        input_host[input_base + input_channel]
                                    ) * Float32(
                                        filter_host[
                                            filter_base
                                            + channel_in_group
                                            * filter_height
                                            * filter_width
                                        ]
                                    )
                    var output_index = (
                        (batch_index * output_height + output_row)
                        * output_width
                        + output_col
                    ) * output_channels + output_channel
                    expected[output_index] = Float16(accumulator)

    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[.float16](input_elements)
        var filter_dev = ctx.enqueue_create_buffer[.float16](filter_elements)
        var output_dev = ctx.enqueue_create_buffer[.float16](
            guarded_output_elements
        )
        ctx.enqueue_copy(input_dev, input_host)
        ctx.enqueue_copy(filter_dev, filter_host)
        ctx.enqueue_copy(output_dev, output_host)

        conv2d_fp16(
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            input_dev.unsafe_ptr().as_unsafe_any_origin(),
            filter_dev.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            input_height,
            input_width,
            input_channels,
            filter_height,
            filter_width,
            channels_per_group,
            output_height,
            output_width,
            output_channels,
            num_groups,
            stride_height,
            stride_width,
            dilation_height,
            dilation_width,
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


def _run_same_conv2d_case[
    batch: Int,
    height: Int,
    width: Int,
    input_channels: Int,
    output_channels: Int,
    filter_size: Int,
    padding: Int,
    seed_value: Int,
    num_groups: Int = 1,
    sparse_input: Bool = False,
    guard_elements: Int = 0,
    expect_mid_row_slab: Bool = False,
    expect_batch_crossing: Bool = False,
]() raises:
    _run_conv2d_case[
        batch,
        height,
        width,
        input_channels,
        filter_size,
        filter_size,
        height,
        width,
        output_channels,
        num_groups,
        1,
        1,
        1,
        1,
        padding,
        padding,
        seed_value,
        sparse_input,
        guard_elements,
        expect_mid_row_slab,
        expect_batch_crossing,
    ]()


def test_conv2d_fp16_nhwc_fcrs() raises:
    _run_same_conv2d_case[1, 8, 8, 32, 128, 1, 0, 1001]()


def test_conv2d_fp16_nhwc_fcrs_multi_nsp() raises:
    _run_same_conv2d_case[1, 64, 32, 32, 1024, 1, 0, 1002]()


def test_conv2d_fp16_nhwc_fcrs_padding() raises:
    _run_same_conv2d_case[1, 65, 31, 33, 1000, 1, 0, 1003]()


def test_conv2d_fp16_nhwc_fcrs_batch_three() raises:
    _run_same_conv2d_case[3, 16, 16, 32, 128, 1, 0, 1004]()


def test_conv2d_fp16_nhwc_fcrs_3x3_filter() raises:
    _run_same_conv2d_case[1, 17, 19, 33, 130, 3, 1, 1005]()


def test_conv2d_fp16_nhwc_fcrs_many_n_tiles() raises:
    _run_same_conv2d_case[1, 8, 8, 32, 16384, 1, 0, 1006]()


def test_conv2d_fp16_nhwc_fcrs_large_k_single_n_tile() raises:
    _run_same_conv2d_case[1, 8, 8, 256, 128, 3, 1, 1007]()


def test_conv2d_fp16_nhwc_fcrs_extreme_vtcm_shape() raises:
    _run_same_conv2d_case[1, 16, 16, 2048, 256, 1, 0, 1008]()


def test_conv2d_fp16_nhwc_fcrs_many_n_tiles_with_n_tail() raises:
    _run_same_conv2d_case[1, 4, 8, 32, 10213, 1, 0, 1009]()


def test_conv2d_fp16_nhwc_fcrs_channel_tail_single_k_tile() raises:
    _run_same_conv2d_case[1, 4, 4, 257, 64, 3, 1, 1010]()


def test_conv2d_fp16_nhwc_fcrs_output_guard_band() raises:
    _run_same_conv2d_case[1, 5, 7, 33, 70, 1, 0, 1011, guard_elements=256]()


def test_conv2d_fp16_nhwc_fcrs_stride_dilation_asymmetric_padding() raises:
    _run_conv2d_case[
        1,
        9,
        10,
        5,
        3,
        2,
        4,
        4,
        7,
        1,
        2,
        3,
        2,
        2,
        1,
        3,
        1012,
        False,
        0,
    ]()


def test_conv2d_fp16_nhwc_fcrs_two_groups() raises:
    _run_same_conv2d_case[1, 8, 8, 64, 128, 3, 1, 1013, num_groups=2]()


def test_conv2d_fp16_nhwc_fcrs_flux_shape() raises:
    _run_same_conv2d_case[1, 1, 512, 1024, 512, 1, 0, 1014, sparse_input=True]()


def test_conv2d_fp16_nhwc_fcrs_large_3x3() raises:
    _run_same_conv2d_case[1, 64, 64, 128, 256, 3, 1, 1015, sparse_input=True]()


def test_conv2d_fp16_nhwc_fcrs_large_5x5() raises:
    _run_same_conv2d_case[1, 64, 64, 128, 256, 5, 2, 1016, sparse_input=True]()


def test_conv2d_fp16_nhwc_fcrs_flux_vae_multi_k_3x3() raises:
    _run_same_conv2d_case[1, 16, 16, 512, 512, 3, 1, 1017, sparse_input=True]()


def test_conv2d_fp16_nhwc_fcrs_region_path() raises:
    _run_same_conv2d_case[1, 4, 1024, 128, 128, 3, 1, 1018, sparse_input=True]()


def test_conv2d_fp16_nhwc_fcrs_three_output_channels() raises:
    _run_same_conv2d_case[1, 8, 1024, 128, 3, 3, 1, 1019, sparse_input=True]()


def test_conv2d_fp16_nhwc_fcrs_batch_two_3x3() raises:
    _run_same_conv2d_case[2, 8, 8, 64, 64, 3, 1, 1020, sparse_input=True]()


def test_conv2d_fp16_nhwc_fcrs_slab_mid_row_tiles() raises:
    # MC = 256 at width 112, so the slab tiles start and end mid-row.
    _run_same_conv2d_case[
        1,
        8,
        112,
        512,
        512,
        3,
        1,
        1021,
        sparse_input=True,
        expect_mid_row_slab=True,
    ]()


def test_conv2d_fp16_nhwc_fcrs_slab_mid_row_batch_boundary() raises:
    # MC = 512 at width 100: one tile crosses the batch boundary and falls
    # back; the tiles on either side take the slab mid-row.
    _run_same_conv2d_case[
        2,
        10,
        100,
        64,
        256,
        3,
        1,
        1022,
        sparse_input=True,
        expect_mid_row_slab=True,
        expect_batch_crossing=True,
    ]()


def test_conv2d_fp16_nhwc_fcrs_slab_mid_row_stride_two() raises:
    # The VAE encoder downsample form: stride 2, bottom and right padding.
    # MC = 512 at width 45, so both tiles start or end mid-row.
    _run_conv2d_case[
        1,
        40,
        90,
        64,
        3,
        3,
        20,
        45,
        256,
        1,
        2,
        2,
        1,
        1,
        0,
        0,
        1023,
        True,
        0,
        expect_mid_row_slab=True,
    ]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
