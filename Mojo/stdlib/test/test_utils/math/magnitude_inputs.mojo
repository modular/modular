# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Generates test inputs for math functions with equally many values at each
order of magnitude, from the subnormals up to the largest finite values."""

from std.utils.numerics import FPUtils

from .rng import SplitMix64


def inputs_across_magnitudes[
    dtype: DType
](
    min_exponent: Int,
    max_exponent: Int,
    per_power_of_two: Int,
    seed: UInt64 = 0,
) -> List[Scalar[dtype]] where dtype.is_floating_point():
    """Returns `per_power_of_two` random values in each range `[2^e, 2^(e+1))`.

    There is one range for each `e` from `min_exponent` to `max_exponent`,
    so the result has `(max_exponent - min_exponent + 1) * per_power_of_two`
    values. Each value has a random sign and random mantissa bits. For
    example, `inputs_across_magnitudes[.float32](-2, 0, 4)` returns 4 values
    with a magnitude in `[0.25, 0.5)`, then 4 in `[0.5, 1)`, then 4 in
    `[1, 2)`.

    Use this in place of values drawn uniformly from an interval such as
    `[-10, 10]`. Almost all of those have a magnitude near 10, so they never
    test the small inputs where many math functions switch method. The
    values depend only on the arguments, so they are the same on every
    platform.

    Parameters:
        dtype: The floating-point type of the values.

    Args:
        min_exponent: The exponent `e` of the first range. The smallest
            allowed value is one below the exponent of the smallest normal
            number (-127 for `float32`, -1023 for `float64`), which selects
            the subnormal numbers in place of a `[2^e, 2^(e+1))` range.
        max_exponent: The exponent `e` of the last range. The largest
            allowed value is the exponent of the largest finite number (127
            for `float32`, 1023 for `float64`).
        per_power_of_two: The number of values to return for each range.
        seed: The seed of the random number generator. A different seed
            gives different values.

    Returns:
        The values, ordered by range from `min_exponent` to `max_exponent`
        and unordered within a range.
    """
    comptime bias = FPUtils[dtype].exponent_bias()
    comptime mantissa_width = FPUtils[dtype].mantissa_width()
    assert min_exponent + bias >= 0, "min_exponent is below the subnormals"
    assert max_exponent <= bias, "max_exponent must hold finite values"
    var rng = SplitMix64(seed)
    var inputs = List[Scalar[dtype]](
        capacity=(max_exponent - min_exponent + 1) * per_power_of_two
    )
    for exponent in range(min_exponent, max_exponent + 1):
        for _ in range(per_power_of_two):
            var bits = rng.next()
            inputs.append(
                FPUtils[dtype].pack(
                    bits >> 63 == 1,
                    exponent + bias,
                    Int(bits & UInt64((1 << mantissa_width) - 1)),
                )
            )
    return inputs^
