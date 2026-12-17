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
# Device tests of `repeat_interleave_scalar`, the body of the dragonfly
# `repeat_interleave`, at the shapes of the FLUX.2 RoPE tables.
from layout import TileTensor, row_major
from std.testing import assert_equal, TestSuite

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.repeat_interleave import repeat_interleave_scalar


def _check_rows_by_pairs[
    dtype: DType, rows: Int, pairs: Int, repeats: Int
]() raises:
    """Repeats the last axis of a `[rows, pairs]` table and compares every
    element with `input[row, column // repeats]` computed on the host."""
    comptime width = pairs * repeats

    with DeviceContext.qaic() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[dtype](rows * pairs)
        for i in range(rows * pairs):
            # Distinct values that fp16 holds exactly.
            input_host[i] = Scalar[dtype](i % 2039) - 1019

        var input_device = ctx.enqueue_create_buffer[dtype](rows * pairs)
        var output_device = ctx.enqueue_create_buffer[dtype](rows * width)
        ctx.enqueue_copy(input_device, input_host)

        repeat_interleave_scalar(
            TileTensor(input_device, row_major[rows, pairs]()),
            1,
            TileTensor(output_device, row_major[rows, width]()),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[dtype](rows * width)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        for row in range(rows):
            for column in range(width):
                assert_equal(
                    output_host[row * width + column],
                    input_host[row * pairs + column // repeats],
                )


def test_rope_axis_fp32() raises:
    """One axis of the FLUX.2 table: 16 frequencies, each for a cos or sin
    pair, in float32 as the stock graph builds it."""
    _check_rows_by_pairs[.float32, 68, 16, 2]()


def test_rope_axis_fp16() raises:
    _check_rows_by_pairs[.float16, 68, 16, 2]()


def test_rope_axis_long_sequence() raises:
    """More rows than the device has threads, with a row count that the
    threads do not divide evenly."""
    _check_rows_by_pairs[.float32, 4613, 16, 2]()


def test_inner_dimension_fp16() raises:
    """Repeats a middle axis, so that full-width calls copy along the last
    dimension."""
    comptime rows = 5
    comptime mid = 3
    comptime inner = 200
    comptime repeats = 3
    comptime n_in = rows * mid * inner
    comptime n_out = n_in * repeats

    with DeviceContext.qaic() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[.float16](n_in)
        for i in range(n_in):
            input_host[i] = Float16(i % 2039) - 1019

        var input_device = ctx.enqueue_create_buffer[.float16](n_in)
        var output_device = ctx.enqueue_create_buffer[.float16](n_out)
        ctx.enqueue_copy(input_device, input_host)

        repeat_interleave_scalar(
            TileTensor(input_device, row_major[rows, mid, inner]()),
            1,
            TileTensor(output_device, row_major[rows, mid * repeats, inner]()),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[.float16](n_out)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        for row in range(rows):
            for m in range(mid * repeats):
                for i in range(inner):
                    assert_equal(
                        output_host[(row * mid * repeats + m) * inner + i],
                        input_host[(row * mid + m // repeats) * inner + i],
                    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
