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
"""Tests `gelu_gate_up_prod_kernel`, the device body of the declarative
`elementwise.gelu_gate_up_prod`, launched on as many cores as that op asks
for."""

from std.math import abs, max
from std.testing import TestSuite, assert_true

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.elemwise import (
    gelu_gate_up_prod_kernel,
    gelu_gate_up_prod_num_cores,
    gelu_op,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime DTYPE = DType.float16
comptime GELU_SCALE = 1.0 / 256.0
# `prod` stays within [-3, 3], so an element no core wrote keeps this value
# and fails the comparison.
comptime UNWRITTEN = Scalar[DTYPE](100.0)
# The device's fp16 gelu rounds differently from the host's by a few ulps, so
# an element may differ by this fraction of its magnitude, or of 1 if smaller.
comptime TOLERANCE = Float32(1e-2)


def _check(num_rows: Int, length: Int, seed: UInt32) raises:
    """Runs the kernel on a random `[num_rows, 2 * length]` `gate_up` and
    compares every element of `prod` with the host's."""
    var gate_up_size = num_rows * 2 * length
    var prod_size = num_rows * length
    # The cores `GeluGateUpProdOp` launches.
    var num_cores = gelu_gate_up_prod_num_cores[DTYPE, DRAGONFLY_NUM_CORES](
        num_rows, length
    )
    with DeviceContext.qaic() as ctx:
        var gate_up = ctx.enqueue_create_host_buffer[DTYPE](gate_up_size)
        var prod = ctx.enqueue_create_host_buffer[DTYPE](prod_size)
        ctx.synchronize()

        var rng = seed

        def next_signed() {mut rng} -> Float32:
            rng ^= rng << 13
            rng ^= rng >> 17
            rng ^= rng << 5
            return Float32(Int(rng & 0xFFFF)) / 32768.0 - 1.0

        # The gate spans gelu's bend; the up half carries the loss scale.
        for r in range(num_rows):
            for k in range(length):
                gate_up[r * 2 * length + k] = Scalar[DTYPE](next_signed() * 3.0)
                gate_up[r * 2 * length + length + k] = Scalar[DTYPE](
                    next_signed() * 256.0
                )

        var gate_up_dev = ctx.enqueue_create_buffer[DTYPE](gate_up_size)
        var prod_dev = ctx.enqueue_create_buffer[DTYPE](prod_size)
        ctx.enqueue_copy(gate_up_dev, gate_up)
        prod_dev.enqueue_fill(UNWRITTEN)
        comptime kernel = gelu_gate_up_prod_kernel[
            dtype=DTYPE, num_cores=DRAGONFLY_NUM_CORES, gelu_scale=GELU_SCALE
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            prod_dev.unsafe_ptr().as_unsafe_any_origin(),
            gate_up_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
        )
        ctx.enqueue_copy(prod, prod_dev)
        ctx.synchronize()

        var scale = Scalar[DTYPE](GELU_SCALE)
        var max_err = Float32(0)
        for r in range(num_rows):
            for k in range(length):
                var gate = gate_up[r * 2 * length + k]
                var up = gate_up[r * 2 * length + length + k]
                var expected = Float32(gelu_op(gate) * (up * scale))
                var got = Float32(prod[r * length + k])
                var err = abs(got - expected) / max(Float32(1), abs(expected))
                if err > max_err:
                    max_err = err
        print(
            "rows=",
            num_rows,
            " K=",
            length,
            " cores=",
            num_cores,
            " max_rel_err=",
            max_err,
        )
        assert_true(
            max_err <= TOLERANCE,
            String("prod differs from the host by ", max_err),
        )


# Gemma4 31B's MLP width.
comptime GEMMA4_K = 21504


def test_one_row() raises:
    _check(1, 5376, UInt32(0x6E1A0001))


def test_decode_rows() raises:
    """Decode and batched decode, where every core shares each row."""
    _check(1, GEMMA4_K, UInt32(0x6E1A0005))
    _check(2, GEMMA4_K, UInt32(0x6E1A0006))
    _check(5, GEMMA4_K, UInt32(0x6E1A0007))
    _check(8, GEMMA4_K, UInt32(0x6E1A0008))


def test_vectors_left_over_after_every_thread() raises:
    """A prime number of vectors, which leaves some threads a short share and
    some cores' last threads none."""
    _check(1, 67 * 64, UInt32(0x6E1A0009))


def test_rows_of_several_chunks() raises:
    """Each thread's two rows take several chunks each, so a thread loads one
    chunk while it computes another."""
    _check(128, GEMMA4_K, UInt32(0x6E1A000A))


def test_fewer_rows_than_cores() raises:
    _check(5, 128, UInt32(0x6E1A0002))


def test_a_row_per_core() raises:
    _check(DRAGONFLY_NUM_CORES, 640, UInt32(0x6E1A0003))


def test_rows_left_over_after_every_core() raises:
    """More rows than cores, dealt in shares that leave the last cores
    none."""
    _check(37, 256, UInt32(0x6E1A0004))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
