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
"""Tests the stock `mo.round` kernel on the Dragonfly device against `round` on the
host.

The kernel calls `round`, which Dragonfly's stdlib plugin lowers. Each test runs the
kernel through `elementwise`, as a graph does, so it also checks that an
addition on the device rounds ties to even.
"""

from std.sys import simd_width_of
from std.testing import TestSuite, assert_equal
from std.utils.coord import Coord
from std.utils.numerics import isnan

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.elementwise import Round
from layout import TileTensor, row_major
from max.algorithm.functional import elementwise
from qaic_max._qaic_target_info import default_qaic_accelerator

comptime fp16_width = simd_width_of[
    DType.float16, target=default_qaic_accelerator()
]()
comptime fp32_width = simd_width_of[
    DType.float32, target=default_qaic_accelerator()
]()
comptime bf16_width = simd_width_of[
    DType.bfloat16, target=default_qaic_accelerator()
]()
comptime uint8_width = simd_width_of[
    DType.uint8, target=default_qaic_accelerator()
]()

# The most wrong elements a failing check prints.
comptime max_reported = 8


def _is_rounded[dtype: DType](got: Scalar[dtype], value: Scalar[dtype]) -> Bool:
    """Returns whether `got` is what `round` gives for `value`. Any NaN stands
    for any other, because `round` may change the bits of one."""
    var want = round(value)
    return got.to_bits() == want.to_bits() or (isnan(got) and isnan(want))


def _report[dtype: DType](value: Scalar[dtype], got: Scalar[dtype]):
    var want = round(value)
    print(t"round({value}) gave {got}, want {want}")


def _fp16_values() -> List[Float16]:
    """Returns every float16 value, and a few more so that the count is not a
    whole number of vectors."""
    var values = List[Float16]()
    for bits in range(1 << 16):
        values.append(Float16(from_bits=UInt16(bits)))
    for i in range(5):
        values.append(Float16(i) + 0.5)
    return values^


def _bf16_values() -> List[BFloat16]:
    """Returns every bfloat16 value, and a few more so that the count is not a
    whole number of vectors."""
    var values = List[BFloat16]()
    for bits in range(1 << 16):
        values.append(BFloat16(from_bits=UInt16(bits)))
    for i in range(5):
        values.append(BFloat16(i) + 0.5)
    return values^


def _fp32_values() -> List[Float32]:
    """Returns float32 values around each case of the rounding: ties, the
    first whole-only magnitude, zeros, infinities, NaNs, the range the FLUX
    VAE rounds, and random bits."""
    var values: List[Float32] = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        0.49999997,
        0.50000006,
        4194303.5,
        8388607.5,
        -8388607.5,
        8388608.0,
        8388609.0,
        16777216.0,
        3.0e38,
        -3.0e38,
        1.0e-45,
        1.1754944e-38,
    ]
    # Both infinities, a quiet NaN and a signaling one.
    for bits in [0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001]:
        values.append(Float32(from_bits=UInt32(bits)))
    for k in range(-128, 128):
        values.append(Float32(k) + 0.5)
    var rng = UInt32(0x524E4401)
    for _ in range(8192):
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        values.append(Float32(from_bits=rng))
    return values^


def _check_device[
    dtype: DType, //, simd_width: Int
](values: List[Scalar[dtype]]) raises:
    """Rounds `values` on the device, `simd_width` elements a call where the
    range allows, and compares each result with the host's `round`."""
    var size = len(values)
    with DeviceContext.qaic() as ctx:
        var input = ctx.enqueue_create_host_buffer[dtype](size)
        var output = ctx.enqueue_create_host_buffer[dtype](size)
        ctx.synchronize()
        for i in range(size):
            input[i] = values[i]

        var input_dev = ctx.enqueue_create_buffer[dtype](size)
        var output_dev = ctx.enqueue_create_buffer[dtype](size)
        ctx.enqueue_copy(input_dev, input)
        # No value rounds to a quarter, so an element that no thread wrote
        # fails the comparison.
        output_dev.enqueue_fill(Scalar[dtype](0.25))
        var src = TileTensor(input_dev, row_major(size)).as_imm()
        var dst = TileTensor(output_dev, row_major(size))

        def body[
            width: Int, alignment: Int = 1
        ](index: Coord) {var src, var dst}:
            dst.store[width=width, alignment=alignment](
                index,
                Round.elementwise(
                    src.load[width=width, alignment=alignment](index)
                ),
            )

        elementwise[simd_width=simd_width](body, Coord(size), ctx)
        ctx.enqueue_copy(output, output_dev)
        ctx.synchronize()
        # `elementwise` only enqueues the launch, so without a use here the
        # buffer is freed before the launch reads it.
        _ = input_dev

        var wrong = 0
        for i in range(size):
            if not _is_rounded(output[i], values[i]):
                if wrong < max_reported:
                    _report(values[i], output[i])
                wrong += 1
        assert_equal(wrong, 0)


def test_device_fp16_one_register() raises:
    _check_device[fp16_width](_fp16_values())


def test_device_fp32_one_register() raises:
    _check_device[fp32_width](_fp32_values())


def test_device_bf16_one_register() raises:
    _check_device[bf16_width](_bf16_values())


def test_device_fp16_scalar() raises:
    """The width of the elements a thread's range leaves before and after its
    whole vectors."""
    _check_device[1](_fp16_values())


def test_device_fp32_scalar() raises:
    _check_device[1](_fp32_values())


def test_device_bf16_scalar() raises:
    _check_device[1](_bf16_values())


def test_device_fp16_uint8_width() raises:
    _check_device[uint8_width](_fp16_values())


def test_device_fp32_uint8_width() raises:
    _check_device[uint8_width](_fp32_values())


def test_device_bf16_uint8_width() raises:
    _check_device[uint8_width](_bf16_values())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
