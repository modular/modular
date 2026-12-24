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
"""Tests FP16 and BF16 HMX matrix multiplication with crouton TileTensors.

These kernels show the complete TileTensor and HMX instruction flow.
"""

from std.memory import MutPointer, stack_allocation
from std.testing import TestSuite

from hmx import (
    ACTIVATION_DEEP_BLOCKS,
    assert_close,
    initialize_float_bias,
    lhs_value,
    rhs_value,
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
)
from qaic_max.target import hmx_mask, is_aic200, is_hmx, npu_thread_idx


def _tiled_matmul_kernel[
    dtype: DType, output_dtype: DType
](result: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    """Runs a 64-by-64 matmul with separate input and output formats."""
    comptime M = 64
    comptime N = 64
    comptime K = 64
    var a_storage = stack_allocation[
        M * K,
        dtype,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var b_storage = stack_allocation[
        K * N,
        dtype,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var c_storage = stack_allocation[
        M * N,
        output_dtype,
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

    var a = MutTileTensor(a_storage, crouton_layout[dtype, M, K]())
    var b = MutTileTensor(b_storage, crouton_layout[dtype, K, N]())
    var c = MutTileTensor(c_storage, crouton_layout[output_dtype, M, N]())
    for row in range(M):
        for channel in range(K):
            a[row, channel] = Scalar[dtype](lhs_value(row, channel))
    for channel in range(K):
        for column in range(N):
            b[channel, column] = Scalar[dtype](rhs_value(channel, column))
    for row in range(M):
        for column in range(N):
            c[row, column] = Scalar[output_dtype](0)

    initialize_float_bias[output_dtype](bias_storage)
    isa.load_bias[output_dtype](bias_storage)
    comptime m_tiles = M // CROUTON_DEPTH
    comptime n_tiles = N // CROUTON_DEPTH
    comptime k_tiles = K // CROUTON_DEPTH
    for m in range(m_tiles):
        for n in range(n_tiles):
            var c_tile = c.tile[CROUTON_DEPTH, CROUTON_DEPTH](m, n)
            isa.clear()
            for k in range(k_tiles):
                var a_tile = a.tile[CROUTON_DEPTH, CROUTON_DEPTH](m, k)
                var b_tile = b.tile[CROUTON_DEPTH, CROUTON_DEPTH](k, n)
                isa.mac(
                    a_tile.unsafe_ptr(),
                    b_tile.unsafe_ptr(),
                )
            isa.store(c_tile.unsafe_ptr())

    for row in range(M):
        for column in range(N):
            result.unsafe_offset(row * N + column)[] = c[row, column].cast[
                DType.float32
            ]()


def _deep_matmul_kernel(result: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    comptime rows = 32
    comptime input_channels = 64
    comptime output_channels = 64
    comptime matrix_elements = rows * output_channels
    var a_storage = stack_allocation[
        rows * input_channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var b_storage = stack_allocation[
        input_channels * output_channels,
        DType.float16,
        alignment=CROUTON_TILE_BYTES,
        address_space=.shared,
    ]()
    var c_storage = stack_allocation[
        matrix_elements,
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

    var a = MutTileTensor(
        a_storage, crouton_layout[DType.float16, rows, input_channels]()
    )
    var b = MutTileTensor(
        b_storage,
        crouton_layout[DType.float16, input_channels, output_channels](),
    )
    var c = MutTileTensor(
        c_storage, crouton_layout[DType.float16, rows, output_channels]()
    )
    for row in range(rows):
        for channel in range(input_channels):
            a[row, channel] = Scalar[DType.float16](lhs_value(row, channel))
    for channel in range(input_channels):
        for column in range(output_channels):
            b[channel, column] = Scalar[DType.float16](
                rhs_value(channel, column)
            )
    for row in range(rows):
        for column in range(output_channels):
            c[row, column] = Scalar[DType.float16](0)
    initialize_float_bias(bias_storage)

    comptime channels_per_atom = CROUTON_DEPTH
    comptime channel_field_shift = 2
    comptime last_channel = channels_per_atom - 1
    comptime channel_block_field_shift = 11
    comptime activation_blocks = ACTIVATION_DEEP_BLOCKS
    comptime activation_descriptor = UInt32(
        ((activation_blocks - 1) << channel_block_field_shift)
        | UInt32(last_channel << channel_field_shift)
    )
    comptime bytes_per_fp16 = 2
    comptime weight_stream_bytes = (
        input_channels * output_channels * bytes_per_fp16
    )
    comptime weight_descriptor = UInt32(
        weight_stream_bytes - HMX_WEIGHT_RANGE_UNIT_BYTES
    )

    isa.load_bias(bias_storage)
    isa.clear()
    var a_tile = a.tile[rows, channels_per_atom](0, 0)
    var b_tile = b.tile[channels_per_atom, output_channels](0, 0)
    isa.mac[.deep, .deep](
        a_tile.unsafe_ptr(),
        activation_descriptor,
        b_tile.unsafe_ptr(),
        weight_descriptor,
    )
    var c_primary_tile = c.tile[rows, CROUTON_DEPTH](0, 0)
    var c_secondary_tile = c.tile[rows, CROUTON_DEPTH](0, 1)
    isa.store[retain=True](c_primary_tile.unsafe_ptr())
    isa.swap()
    isa.store(c_secondary_tile.unsafe_ptr())

    for row in range(rows):
        for column in range(output_channels):
            result.unsafe_offset(row * output_channels + column)[] = c[
                row, column
            ].cast[DType.float32]()


def _test_tiled_matmul[dtype: DType, output_dtype: DType]() raises:
    with DeviceContext.qaic() as ctx:
        comptime M = 64
        comptime N = 64
        comptime K = 64
        var result = ctx.enqueue_create_buffer[DType.float32](M * N)
        var kernel = ctx.compile_function[
            _tiled_matmul_kernel[dtype, output_dtype]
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
            for row in range(M):
                for column in range(N):
                    var expected = Float32(0)
                    for channel in range(K):
                        expected += lhs_value(row, channel) * rhs_value(
                            channel, column
                        )
                    expected = Scalar[output_dtype](expected).cast[
                        DType.float32
                    ]()
                    var actual = values[row * N + column]
                    assert_close(
                        actual,
                        expected,
                        String(
                            t"row={row}, column={column}, got={actual},"
                            t" expected={expected}"
                        ),
                    )


def test_fp16_tiled_matmul() raises:
    _test_tiled_matmul[DType.float16, DType.float16]()


def test_bf16_tiled_matmul() raises:
    comptime if is_aic200():
        _test_tiled_matmul[DType.bfloat16, DType.bfloat16]()


def test_bf16_mac_fp16_output_tiled_matmul() raises:
    comptime if is_aic200():
        _test_tiled_matmul[DType.bfloat16, DType.float16]()


def test_fp16_deep_matmul() raises:
    with DeviceContext.qaic() as ctx:
        comptime rows = 32
        comptime input_channels = 64
        comptime output_channels = 64
        var result = ctx.enqueue_create_buffer[DType.float32](
            rows * output_channels
        )
        var kernel = ctx.compile_function[_deep_matmul_kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=1, core_thread_mask=UInt32(hmx_mask())
            ),
            kernel,
            result.unsafe_ptr(),
        )
        ctx.synchronize()
        with result.map_to_host() as values:
            for row in range(rows):
                for column in range(output_channels):
                    var expected = Float32(0)
                    for channel in range(input_channels):
                        expected += lhs_value(row, channel) * rhs_value(
                            channel, column
                        )
                    var actual = values[row * output_channels + column]
                    assert_close(
                        actual,
                        expected,
                        String(
                            t"row={row}, column={column}, got={actual},"
                            t" expected={expected}"
                        ),
                    )


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    suite^.run()
