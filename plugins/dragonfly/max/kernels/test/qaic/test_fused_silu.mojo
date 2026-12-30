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
"""Tests `gelu_gate_up_prod_kernel` with the gated activations of
`ep.fused_silu`, `gelu_tanh` and `silu`, each chosen by its name, at the shapes
of Gemma 4 26B-A4B's experts on one device and on four, against a float32
reference. Also tests `gate_up_prod_strided_kernel`, the kernel of
`dragonfly.swiglu`, on `[gate | up]` columns at the end of wider rows."""

from std.math import abs, exp, max, tanh
from std.testing import TestSuite, assert_true
from std.utils.numerics import inf

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.elemwise import (
    gate_up_prod_strided_kernel,
    gelu_gate_up_prod_kernel,
    gelu_gate_up_prod_num_cores,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_activation import get_ffn_activation
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime DTYPE = DType.float16
# Gemma 4 26B-A4B routes each token to 8 experts, each 704 wide.
comptime TOP_K = 8
comptime EXPERT_WIDTH = 704
# Four devices split the width, which leaves rows that end in a partial vector.
comptime EXPERT_WIDTH_TP4 = EXPERT_WIDTH // 4
# The device computes in fp16 and the reference in float32, so an element may
# differ by this fraction of its magnitude, or of 1 if smaller.
comptime TOLERANCE = Float32(1e-2)


def _reference[name: StaticString](gate: Float32, up: Float32) -> Float32:
    """Returns the activation `name` of one `(gate, up)` pair."""
    comptime match name:
        case "gelu_tanh":
            var inner = 0.7978845608028654 * (
                gate + 0.044715 * gate * gate * gate
            )
            return 0.5 * gate * (1.0 + tanh(inner)) * up
        case "silu":
            return gate / (1.0 + exp(-gate)) * up
        case _:
            comptime assert False, "no reference for this activation"


def _check[
    name: StaticString,
    length: Int,
    strided: Bool = False,
](num_rows: Int, seed: UInt32, row_stride: Int = 2 * length) raises:
    """Runs the kernel with the activation `name` on `num_rows` random rows and
    compares every element of `prod` with the reference.

    `gate` and `up` are the last `2 * length` columns of rows `row_stride`
    wide. With `strided`, the kernel is `gate_up_prod_strided_kernel`, else
    `gelu_gate_up_prod_kernel`, which takes rows exactly `2 * length` wide.
    """
    var first_column = row_stride - 2 * length
    var gate_up_size = num_rows * row_stride
    # One row more than the kernel writes, to catch a write past the last row.
    var prod_size = (num_rows + 1) * length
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

        # The gate spans the bend of both activations. The columns before
        # `gate` are infinite, so a read of them makes the result fail.
        for r in range(num_rows):
            var row = r * row_stride
            for c in range(first_column):
                gate_up[row + c] = inf[DTYPE]()
            for k in range(length):
                gate_up[row + first_column + k] = Scalar[DTYPE](
                    next_signed() * 3.0
                )
                gate_up[row + first_column + length + k] = Scalar[DTYPE](
                    next_signed() * 2.0
                )

        var gate_up_dev = ctx.enqueue_create_buffer[DTYPE](gate_up_size)
        var prod_dev = ctx.enqueue_create_buffer[DTYPE](prod_size)
        ctx.enqueue_copy(gate_up_dev, gate_up)
        # An element no core wrote stays infinite and fails the comparison.
        prod_dev.enqueue_fill(inf[DTYPE]())
        # TODO(HWB-505): Drop the unsafe origins once the kernels take
        # untracked-origin pointers.
        comptime if strided:
            comptime kernel = gate_up_prod_strided_kernel[
                dtype=DTYPE,
                num_cores=DRAGONFLY_NUM_CORES,
                gelu_scale=1.0,
                act=get_ffn_activation[name],
            ]
            var compiled = ctx.compile_function[kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=num_cores),
                compiled,
                prod_dev.unsafe_ptr().as_unsafe_any_origin(),
                gate_up_dev.unsafe_ptr().as_unsafe_any_origin(),
                num_rows,
                length,
                row_stride,
                first_column,
            )
        else:
            comptime kernel = gelu_gate_up_prod_kernel[
                dtype=DTYPE,
                num_cores=DRAGONFLY_NUM_CORES,
                gelu_scale=1.0,
                act=get_ffn_activation[name],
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

        var max_err = Float32(0)
        var num_bad = 0
        for r in range(num_rows):
            for k in range(length):
                var gate = Float32(gate_up[r * row_stride + first_column + k])
                var up = Float32(
                    gate_up[r * row_stride + first_column + length + k]
                )
                var expected = _reference[name](gate, up)
                var got = Float32(prod[r * length + k])
                var err = abs(got - expected) / max(Float32(1), abs(expected))
                # A NaN error is not greater than any tolerance, so count the
                # elements that are not within it.
                if not (err <= TOLERANCE):
                    num_bad += 1
                if err > max_err:
                    max_err = err
        var num_past_end = 0
        for k in range(length):
            if prod[num_rows * length + k] != inf[DTYPE]():
                num_past_end += 1
        print(
            t"{name} width={length} rows={num_rows} row_stride={row_stride}"
            t" cores={num_cores} max_rel_err={max_err}"
            t" out_of_tolerance={num_bad} past_end={num_past_end}"
        )
        assert_true(
            num_bad == 0,
            String(t"{name}: {num_bad} elements differ, by up to {max_err}"),
        )
        assert_true(
            num_past_end == 0,
            String(t"{name}: wrote {num_past_end} elements past the last row"),
        )


def _check_shapes[name: StaticString, length: Int](seed: UInt32) raises:
    """Checks one decode token, a decode batch of five, and two prefills,
    whose threads each walk several chunks."""
    _check[name, length](TOP_K * 1, seed)
    _check[name, length](TOP_K * 5, seed + 1)
    _check[name, length](TOP_K * 128, seed + 2)
    _check[name, length](TOP_K * 512, seed + 3)


def test_gelu_tanh() raises:
    _check_shapes["gelu_tanh", EXPERT_WIDTH](0xF5110001)


def test_silu() raises:
    _check_shapes["silu", EXPERT_WIDTH](0xF5110011)


def test_gelu_tanh_tp4() raises:
    _check_shapes["gelu_tanh", EXPERT_WIDTH_TP4](0xF5110021)


def test_silu_tp4() raises:
    _check_shapes["silu", EXPERT_WIDTH_TP4](0xF5110031)


def test_widths_around_one_vector() raises:
    """A row one element short of a vector, one element over, and a prime
    length shorter than a vector."""
    _check["gelu_tanh", 63](TOP_K * 5, 0xF5110041)
    _check["gelu_tanh", 65](TOP_K * 5, 0xF5110042)
    _check["gelu_tanh", 13](TOP_K * 5, 0xF5110043)


# FLUX.2-dev's MLP on four devices: each single-stream block row is the
# attention input (3 * 1536 columns) then `[gate | up]`, each 4608 wide.
comptime FLUX2_MLP_TP4 = 4608
comptime FLUX2_ROW_TP4 = 3 * 1536 + 2 * FLUX2_MLP_TP4


def test_strided_silu() raises:
    """`[gate | up]` at the end of FLUX.2's single-stream block rows, a row
    exactly `[gate | up]` as in its double-stream blocks, and rows whose
    stride and first column are not whole vectors."""
    _check["silu", FLUX2_MLP_TP4, strided=True](96, 0xF5110051, FLUX2_ROW_TP4)
    _check["silu", FLUX2_MLP_TP4, strided=True](96, 0xF5110052)
    _check["silu", 65, strided=True](37, 0xF5110053, 2 * 65 + 37)
    _check["silu", 13, strided=True](5, 0xF5110054, 2 * 13 + 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
