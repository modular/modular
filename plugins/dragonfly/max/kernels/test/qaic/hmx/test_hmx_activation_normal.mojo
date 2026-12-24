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
"""Teaches FP16 HMX MACs using crouton `TileTensor` operands.

One MAC reduces over input channels:
`activation[y, c] * weight[c, x] -> output[y, x]`. Here `y` is a row, `c` is
an input channel, and `x` is an output channel. HMX processes fixed 32-by-32
tiles called croutons. `address_space=.shared` places the operands and results
in VTCM, where HMX reads and writes them.

The first `mac` mode selects activation traversal; the second selects weight
traversal. This file holds activation at `.normal` and varies the weight mode.
Each kernel loads the FP16 output-conversion bias, clears the accumulators,
issues one MAC, and stores both accumulator results to output croutons. The
all-one inputs make a complete 32-channel dot product equal 32.
"""

from std.memory import MutPointer, stack_allocation
from std.testing import TestSuite

from hmx import (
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


def _activation_normal_weight_normal_kernel(
    result: MutPointer[Float32, MutUnsafeUntrackedOrigin]
):
    """Shows the regular activation and regular weight filter paths.

    Each activation row contains 32 input channels. The first activation tile
    starts at spatial row 0; the second crouton provides neighboring rows for
    the regular filter. The weight tensor supplies two 32-column groups, and
    this mode pair routes the overlapping results into HMX's two accumulators.

    The activation descriptor ends at input channel 31. The weight descriptor
    spans the two weight croutons and ends at their final 128-byte vector; it
    encodes an address range, not a tensor shape. After the MAC, the first
    store writes accumulator 0 and retains accumulator 1. `swap()` selects
    accumulator 1 for the second output tile. With all-one inputs, row 0 stores
    32 in both output groups. Rows 1 through 31 store 64 in the primary group
    and zero in the secondary group. These checks expose boundary routing.

    Args:
        result: Host storage for two 32 by 32 output croutons.
    """
    comptime spatial_rows = 64
    comptime channels = CROUTON_DEPTH
    comptime output_columns = 2 * channels
    comptime weight_atoms = WEIGHT_NORMAL_TAPS
    var activation_storage = stack_allocation[
        spatial_rows * channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var weight_storage = stack_allocation[
        weight_atoms * channels * channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var output_storage = stack_allocation[
        channels * output_columns,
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
    # Only the HMX thread owns the accumulator state used by this operation.
    if not is_hmx(npu_thread_idx()):
        return

    var activation = MutTileTensor(
        activation_storage,
        crouton_layout[DType.float16, spatial_rows, channels](),
    )
    var weight = MutTileTensor(
        weight_storage,
        crouton_layout[DType.float16, channels, weight_atoms * channels](),
    )
    var output = MutTileTensor(
        output_storage,
        crouton_layout[DType.float16, channels, output_columns](),
    )
    for row in range(spatial_rows):
        for channel in range(channels):
            activation[row, channel] = Scalar[DType.float16](1)
    for row in range(channels):
        for column in range(weight_atoms * channels):
            weight[row, column] = Scalar[DType.float16](1)
        for column in range(output_columns):
            output[row, column] = Scalar[DType.float16](0)
    initialize_float_bias(bias_storage)

    comptime channel_field_shift = 2
    comptime last_channel = channels - 1
    # The channel field stores the last channel index, not the channel count.
    comptime activation_descriptor = UInt32(last_channel << channel_field_shift)
    # The range ends at the last complete 128-byte weight vector.
    comptime weight_descriptor = UInt32(
        weight_atoms * CROUTON_TILE_BYTES - HMX_WEIGHT_RANGE_UNIT_BYTES
    )
    var activation_tile = activation.tile[channels, channels](0, 0)
    var weight_tile = weight.tile[channels, channels](0, 0)
    var primary_tile = output.tile[channels, channels](0, 0)
    var secondary_tile = output.tile[channels, channels](0, 1)

    # The FP16 store uses this per-channel conversion payload.
    isa.load_bias(bias_storage)
    isa.clear()
    isa.mac[.normal, .normal](
        activation_tile.unsafe_ptr(),
        activation_descriptor,
        weight_tile.unsafe_ptr(),
        weight_descriptor,
        activation_fields=spatial_field(WEIGHT_NORMAL_FILTER_FIELD),
    )
    # Store accumulator 0 while retaining accumulator 1, then write it next.
    isa.store[retain=True](primary_tile.unsafe_ptr())
    isa.swap()
    isa.store(secondary_tile.unsafe_ptr())

    for group in range(2):
        for row in range(channels):
            for column in range(channels):
                result.unsafe_offset(
                    group * channels * channels + row * channels + column
                )[] = output[row, group * channels + column].cast[.float32]()


def _activation_normal_weight_deep_kernel(
    result: MutPointer[Float32, MutUnsafeUntrackedOrigin]
):
    """Shows weight `:deep` producing two output-channel groups.

    Activation loading remains regular and supplies 32 input channels. Weight
    `:deep` reads the two adjacent output groups together and places one result
    in each accumulator. The retained store and `swap()` write those results
    to output columns 0–31 and 32–63. Since every input is one, each checked
    output is the 32-channel dot product, 32.

    Args:
        result: Host storage for two 32 by 32 output croutons.
    """
    comptime spatial_rows = 64
    comptime channels = CROUTON_DEPTH
    comptime output_columns = 2 * channels
    comptime weight_atoms = WEIGHT_DEEP_TAPS * WEIGHT_DEEP_OUTPUT_GROUPS
    var activation_storage = stack_allocation[
        spatial_rows * channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var weight_storage = stack_allocation[
        weight_atoms * channels * channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var output_storage = stack_allocation[
        channels * output_columns,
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
        crouton_layout[DType.float16, spatial_rows, channels](),
    )
    var weight = MutTileTensor(
        weight_storage,
        crouton_layout[DType.float16, channels, weight_atoms * channels](),
    )
    var output = MutTileTensor(
        output_storage,
        crouton_layout[DType.float16, channels, output_columns](),
    )
    for row in range(spatial_rows):
        for channel in range(channels):
            activation[row, channel] = Scalar[DType.float16](1)
    for row in range(channels):
        for column in range(weight_atoms * channels):
            weight[row, column] = Scalar[DType.float16](1)
        for column in range(output_columns):
            output[row, column] = Scalar[DType.float16](0)
    initialize_float_bias(bias_storage)

    comptime channel_field_shift = 2
    comptime last_channel = channels - 1
    comptime activation_descriptor = UInt32(last_channel << channel_field_shift)
    comptime weight_descriptor = UInt32(
        weight_atoms * CROUTON_TILE_BYTES - HMX_WEIGHT_RANGE_UNIT_BYTES
    )
    var activation_tile = activation.tile[channels, channels](0, 0)
    var weight_tile = weight.tile[channels, channels](0, 0)
    var primary_tile = output.tile[channels, channels](0, 0)
    var secondary_tile = output.tile[channels, channels](0, 1)

    isa.load_bias(bias_storage)
    isa.clear()
    isa.mac[.normal, .deep](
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
        for row in range(channels):
            for column in range(channels):
                result.unsafe_offset(
                    group * channels * channels + row * channels + column
                )[] = output[row, group * channels + column].cast[.float32]()


def test_fp16_activation_normal_weight_normal() raises:
    with DeviceContext.qaic() as ctx:
        comptime channels = CROUTON_DEPTH
        comptime tile_elements = channels * channels
        var result = ctx.enqueue_create_buffer[DType.float32](2 * tile_elements)
        var kernel = ctx.compile_function[
            _activation_normal_weight_normal_kernel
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
            for row in range(channels):
                var primary_expected = 32 if row == 0 else 64
                var secondary_expected = 32 if row == 0 else 0
                for column in range(channels):
                    assert_close(
                        values[row * channels + column],
                        Float32(primary_expected),
                        String(
                            t"primary row={row}, column={column},"
                            t" expected={primary_expected}"
                        ),
                    )
                    assert_close(
                        values[tile_elements + row * channels + column],
                        Float32(secondary_expected),
                        String(
                            t"secondary row={row}, column={column},"
                            t" expected={secondary_expected}"
                        ),
                    )


def test_fp16_activation_normal_weight_deep() raises:
    with DeviceContext.qaic() as ctx:
        comptime channels = CROUTON_DEPTH
        comptime tile_elements = channels * channels
        var result = ctx.enqueue_create_buffer[DType.float32](2 * tile_elements)
        var kernel = ctx.compile_function[
            _activation_normal_weight_deep_kernel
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
            for row in range(channels):
                for column in range(channels):
                    assert_close(
                        values[row * channels + column],
                        32.0,
                        String(
                            t"primary row={row}, column={column}, expected=32"
                        ),
                    )
                    assert_close(
                        values[tile_elements + row * channels + column],
                        32.0,
                        String(
                            t"secondary row={row}, column={column}, expected=32"
                        ),
                    )


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    suite^.run()
