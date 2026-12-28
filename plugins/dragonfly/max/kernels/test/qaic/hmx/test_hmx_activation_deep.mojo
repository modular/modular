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
"""Shows activation :deep with the FP16 HMX normal and :deep weight modes."""

from std.memory import MutPointer, stack_allocation
from std.testing import TestSuite

from hmx import (
    ACTIVATION_DEEP_BLOCKS,
    WEIGHT_DEEP_FILTER_FIELD,
    WEIGHT_DEEP_OUTPUT_GROUPS,
    WEIGHT_DEEP_TAPS,
    WEIGHT_NORMAL_FILTER_FIELD,
    WEIGHT_NORMAL_TAPS,
    assert_close,
    initialize_float_bias,
)
from layout import MutTileTensor
from max.gpu.host import DeviceContext

from qaic_max import (
    NPUExecutionConfiguration,
    hmx as isa,
)

from builtin_kernels.qaic.tile import (
    CROUTON_DEPTH,
    CROUTON_TILE_BYTES,
    crouton_layout,
)
from qaic_max.hmx import (
    HMX_FLOAT_BIAS_ALIGNMENT,
    HMX_FLOAT_BIAS_WORDS,
    HMX_WEIGHT_RANGE_UNIT_BYTES,
    spatial_field,
)
from qaic_max.target import hmx_mask, is_hmx, npu_thread_idx


def _activation_deep_weight_normal_kernel(
    result: MutPointer[Float32, MutUnsafeUntrackedOrigin]
):
    """Applies a regular X filter across two input-channel croutons.

    Each spatial position has 64 input channels in two consecutive croutons.
    The first block contains ones and the second contains threes, so every
    64-channel reduction must include both blocks. The activation descriptor's
    dC field selects both blocks while the normal weight mode applies two X
    taps and routes their overlap through the two accumulators.

    Args:
        result: Host storage for the two 32 by 32 accumulator outputs.
    """
    comptime rows = CROUTON_DEPTH
    comptime input_channels = ACTIVATION_DEEP_BLOCKS * CROUTON_DEPTH
    comptime output_columns = 2 * CROUTON_DEPTH
    comptime weight_columns = WEIGHT_NORMAL_TAPS * CROUTON_DEPTH
    var activation_storage = stack_allocation[
        rows * input_channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var weight_storage = stack_allocation[
        input_channels * weight_columns,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var output_storage = stack_allocation[
        rows * output_columns,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var bias_storage = stack_allocation[
        HMX_FLOAT_BIAS_WORDS,
        UInt32,
        alignment=HMX_FLOAT_BIAS_ALIGNMENT,
        address_space=.shared,
    ]()
    if not is_hmx(npu_thread_idx()):
        return

    var activation = MutTileTensor(
        activation_storage,
        crouton_layout[DType.float16, rows, input_channels](),
    )
    var weight = MutTileTensor(
        weight_storage,
        crouton_layout[DType.float16, input_channels, weight_columns](),
    )
    var output = MutTileTensor(
        output_storage,
        crouton_layout[DType.float16, rows, output_columns](),
    )
    for row in range(rows):
        for channel in range(input_channels):
            var value = 1 if channel < CROUTON_DEPTH else 3
            activation[row, channel] = Scalar[DType.float16](value)
    for channel in range(input_channels):
        for column in range(weight_columns):
            weight[channel, column] = Scalar[DType.float16](1)
    for row in range(rows):
        for column in range(output_columns):
            output[row, column] = Scalar[DType.float16](0)
    initialize_float_bias(bias_storage)

    comptime channel_field_shift = 2
    comptime channel_block_field_shift = 11
    comptime last_channel = CROUTON_DEPTH - 1
    comptime activation_descriptor = UInt32(
        ((ACTIVATION_DEEP_BLOCKS - 1) << channel_block_field_shift)
        | UInt32(last_channel << channel_field_shift)
    )
    comptime bytes_per_fp16 = 2
    comptime weight_stream_bytes = (
        input_channels * weight_columns * bytes_per_fp16
    )
    comptime weight_descriptor = UInt32(
        weight_stream_bytes - HMX_WEIGHT_RANGE_UNIT_BYTES
    )
    var activation_tile = activation.tile[rows, CROUTON_DEPTH](0, 0)
    var weight_tile = weight.tile[CROUTON_DEPTH, CROUTON_DEPTH](0, 0)
    var primary_tile = output.tile[rows, CROUTON_DEPTH](0, 0)
    var secondary_tile = output.tile[rows, CROUTON_DEPTH](0, 1)

    isa.load_bias(bias_storage)
    isa.clear()
    isa.mac[.deep, .normal](
        activation_tile.unsafe_ptr(),
        activation_descriptor,
        weight_tile.unsafe_ptr(),
        weight_descriptor,
        activation_fields=spatial_field(WEIGHT_NORMAL_FILTER_FIELD),
    )
    isa.store[retain=True](primary_tile.unsafe_ptr())
    isa.swap()
    isa.store(secondary_tile.unsafe_ptr())

    for group in range(2):
        for row in range(rows):
            for column in range(CROUTON_DEPTH):
                result.unsafe_offset(
                    group * rows * CROUTON_DEPTH + row * CROUTON_DEPTH + column
                )[] = output[row, group * CROUTON_DEPTH + column].cast[
                    .float32
                ]()


def _activation_deep_weight_deep_kernel(
    result: MutPointer[Float32, MutUnsafeUntrackedOrigin]
):
    """Produces two output groups from two input-channel croutons.

    Each spatial position has 64 input channels in two consecutive croutons.
    The first block contains ones and the second contains threes, so every
    64-channel reduction must include both blocks. The activation descriptor's
    dC field selects both blocks while weight `:deep` sends output channels
    0-31 and 32-63 to separate accumulators.

    Args:
        result: Host storage for the two 32 by 32 accumulator outputs.
    """
    comptime rows = CROUTON_DEPTH
    comptime input_channels = ACTIVATION_DEEP_BLOCKS * CROUTON_DEPTH
    comptime output_columns = 2 * CROUTON_DEPTH
    comptime weight_columns = WEIGHT_DEEP_TAPS * WEIGHT_DEEP_OUTPUT_GROUPS * CROUTON_DEPTH
    var activation_storage = stack_allocation[
        rows * input_channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var weight_storage = stack_allocation[
        input_channels * weight_columns,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var output_storage = stack_allocation[
        rows * output_columns,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var bias_storage = stack_allocation[
        HMX_FLOAT_BIAS_WORDS,
        UInt32,
        alignment=HMX_FLOAT_BIAS_ALIGNMENT,
        address_space=.shared,
    ]()
    if not is_hmx(npu_thread_idx()):
        return

    var activation = MutTileTensor(
        activation_storage,
        crouton_layout[DType.float16, rows, input_channels](),
    )
    var weight = MutTileTensor(
        weight_storage,
        crouton_layout[DType.float16, input_channels, weight_columns](),
    )
    var output = MutTileTensor(
        output_storage,
        crouton_layout[DType.float16, rows, output_columns](),
    )
    for row in range(rows):
        for channel in range(input_channels):
            var value = 1 if channel < CROUTON_DEPTH else 3
            activation[row, channel] = Scalar[DType.float16](value)
    for channel in range(input_channels):
        for column in range(weight_columns):
            weight[channel, column] = Scalar[DType.float16](1)
    for row in range(rows):
        for column in range(output_columns):
            output[row, column] = Scalar[DType.float16](0)
    initialize_float_bias(bias_storage)

    comptime channel_field_shift = 2
    comptime channel_block_field_shift = 11
    comptime last_channel = CROUTON_DEPTH - 1
    comptime activation_descriptor = UInt32(
        ((ACTIVATION_DEEP_BLOCKS - 1) << channel_block_field_shift)
        | UInt32(last_channel << channel_field_shift)
    )
    comptime bytes_per_fp16 = 2
    comptime weight_stream_bytes = (
        input_channels * weight_columns * bytes_per_fp16
    )
    comptime weight_descriptor = UInt32(
        weight_stream_bytes - HMX_WEIGHT_RANGE_UNIT_BYTES
    )
    var activation_tile = activation.tile[rows, CROUTON_DEPTH](0, 0)
    var weight_tile = weight.tile[CROUTON_DEPTH, CROUTON_DEPTH](0, 0)
    var primary_tile = output.tile[rows, CROUTON_DEPTH](0, 0)
    var secondary_tile = output.tile[rows, CROUTON_DEPTH](0, 1)

    isa.load_bias(bias_storage)
    isa.clear()
    isa.mac[.deep, .deep](
        activation_tile.unsafe_ptr(),
        activation_descriptor,
        weight_tile.unsafe_ptr(),
        weight_descriptor,
        activation_fields=spatial_field(WEIGHT_DEEP_FILTER_FIELD),
    )
    isa.store[retain=True](primary_tile.unsafe_ptr())
    isa.swap()
    isa.store(secondary_tile.unsafe_ptr())

    for group in range(2):
        for row in range(rows):
            for column in range(CROUTON_DEPTH):
                result.unsafe_offset(
                    group * rows * CROUTON_DEPTH + row * CROUTON_DEPTH + column
                )[] = output[row, group * CROUTON_DEPTH + column].cast[
                    .float32
                ]()


def test_fp16_activation_deep_weight_normal() raises:
    with DeviceContext.qaic() as ctx:
        comptime tile_elements = CROUTON_DEPTH * CROUTON_DEPTH
        var result = ctx.enqueue_create_buffer[DType.float32](2 * tile_elements)
        var kernel = ctx.compile_function[
            _activation_deep_weight_normal_kernel
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=1, core_thread_mask=UInt32(hmx_mask())
            ),
            kernel,
            result.unsafe_ptr(),
        )
        ctx.synchronize()
        with result.map_to_host() as values:
            comptime block_sum = 32 * 1 + 32 * 3
            for row in range(CROUTON_DEPTH):
                var primary_expected = block_sum if row == 0 else 2 * block_sum
                var secondary_expected = block_sum if row == 0 else 0
                for column in range(CROUTON_DEPTH):
                    assert_close(
                        values[row * CROUTON_DEPTH + column],
                        Float32(primary_expected),
                        String(
                            t"primary row={row}, column={column},"
                            t" expected={primary_expected}"
                        ),
                    )
                    assert_close(
                        values[tile_elements + row * CROUTON_DEPTH + column],
                        Float32(secondary_expected),
                        String(
                            t"secondary row={row}, column={column},"
                            t" expected={secondary_expected}"
                        ),
                    )


def test_fp16_activation_deep_weight_deep() raises:
    with DeviceContext.qaic() as ctx:
        comptime tile_elements = CROUTON_DEPTH * CROUTON_DEPTH
        var result = ctx.enqueue_create_buffer[DType.float32](2 * tile_elements)
        var kernel = ctx.compile_function[_activation_deep_weight_deep_kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=1, core_thread_mask=UInt32(hmx_mask())
            ),
            kernel,
            result.unsafe_ptr(),
        )
        ctx.synchronize()
        with result.map_to_host() as values:
            comptime block_sum = 32 * 1 + 32 * 3
            for row in range(CROUTON_DEPTH):
                var primary_expected = block_sum
                var secondary_expected = block_sum
                for column in range(CROUTON_DEPTH):
                    assert_close(
                        values[row * CROUTON_DEPTH + column],
                        Float32(primary_expected),
                        String(
                            t"primary row={row}, column={column},"
                            t" expected={primary_expected}"
                        ),
                    )
                    assert_close(
                        values[tile_elements + row * CROUTON_DEPTH + column],
                        Float32(secondary_expected),
                        String(
                            t"secondary row={row}, column={column},"
                            t" expected={secondary_expected}"
                        ),
                    )


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    suite^.run()
