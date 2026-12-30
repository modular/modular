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

from std.math import inf, isnan, nan, tanh
from std.memory import bitcast
from std.sys import bit_width_of

from test_utils.math import inputs_across_magnitudes, libm_call_f64, ulp_diff
from std.testing import assert_equal, assert_true, TestSuite

# The bounds below cover the generic CPU implementation. GPU and accelerator
# targets replace `tanh` with their own, less accurate lowerings.

# The sweeps use the host's float64 libm result rounded to the test dtype.
# The extra precision usually gives the correctly rounded result for narrower
# types, but rounding near a midpoint can still go the other way. For float64
# the bounds allow for error in both implementations.
comptime tanh_reference = libm_call_f64["tanh"]


def _check_known_values[
    dtype: DType
](
    inputs: List[Scalar[dtype]], expected: List[Scalar[dtype]], ulp_bound: Int
) raises where dtype.is_floating_point():
    var worst_ulp_error = 0
    for i in range(len(inputs)):
        var ulp_error = ulp_diff(tanh(inputs[i]), expected[i])
        assert_true(
            ulp_error <= ulp_bound,
            String(
                t"tanh({inputs[i]}) is {ulp_error} ulp from the rounded"
                t" reference"
            ),
        )
        worst_ulp_error = max(worst_ulp_error, ulp_error)
    print(
        t"tanh {dtype} vs correctly rounded max ulp = {worst_ulp_error}"
        t" (bound {ulp_bound})"
    )


def _check_sweep[
    dtype: DType
](
    inputs: List[Scalar[dtype]], ulp_bound: Int, *, check_range: Bool
) raises where dtype.is_floating_point():
    var worst_ulp_error = 0
    var worst_input = Scalar[dtype](0)
    for x in inputs:
        var result = tanh(x)
        # A ULP bound alone can admit values beyond either endpoint.
        if check_range and not (abs(result) <= 1):
            raise Error(t"tanh({x}) = {result} is outside [-1, 1]")
        var ulp_error = ulp_diff(result, tanh_reference(x))
        if ulp_error > worst_ulp_error:
            worst_ulp_error = ulp_error
            worst_input = x
    print(
        t"tanh {dtype} vs libm float64 max ulp = {worst_ulp_error} at"
        t" {worst_input}"
    )
    assert_true(
        worst_ulp_error <= ulp_bound,
        String(t"tanh({worst_input}) is {worst_ulp_error} ulp from libm"),
    )


def _dense_inputs[
    dtype: DType
](limit: Int) -> List[Scalar[dtype]] where dtype.is_floating_point():
    # Equal sampling per exponent leaves few inputs near saturation.
    comptime steps_per_unit = 512
    var end = limit * steps_per_unit
    var inputs = List[Scalar[dtype]](capacity=2 * end + 1)
    for i in range(-end, end + 1):
        inputs.append(Scalar[dtype](i) / steps_per_unit)
    return inputs^


def _check_simd_matches_scalar[
    dtype: DType
]() raises where dtype.is_floating_point():
    var x = SIMD[dtype, 4](-1.2583316564559937, 0.5, 9.5, 25.0)
    var vector_result = tanh(x)
    for i in range(4):
        assert_equal(vector_result[i], tanh(x[i]), String(t"tanh({x[i]})"))


def test_tanh_signed_zero() raises:
    assert_equal(String(tanh(Float32(0))), "0.0")
    assert_equal(String(tanh(Float32(-0.0))), "-0.0")
    assert_equal(String(tanh(Float64(0))), "0.0")
    assert_equal(String(tanh(Float64(-0.0))), "-0.0")


def _check_tanh_special_values[
    dtype: DType
]() raises where dtype.is_floating_point():
    assert_true(isnan(tanh(nan[dtype]())), String(t"tanh(nan) for {dtype}"))
    assert_equal(tanh(inf[dtype]()), 1, String(t"tanh(inf) for {dtype}"))
    assert_equal(tanh(-inf[dtype]()), -1, String(t"tanh(-inf) for {dtype}"))

    var x = SIMD[dtype, 4](0.5, nan[dtype](), -2, nan[dtype]())
    var result = tanh(x)
    assert_true(isnan(result[1]))
    assert_true(isnan(result[3]))
    assert_equal(result[0], tanh(x[0]))
    assert_equal(result[2], tanh(x[2]))


def test_tanh_special_values() raises:
    _check_tanh_special_values[.float64]()
    _check_tanh_special_values[.float32]()
    _check_tanh_special_values[.bfloat16]()
    _check_tanh_special_values[.float16]()


def test_tanh_float32_known_values() raises:
    # Each result is the exact value, correctly rounded.
    var inputs: List[Float32] = [
        -1.2583316564559937,  # From an old accuracy bug report.
        -8.081921577453613,  # From an old accuracy bug report.
        -8.626264572143555,  # From an old accuracy bug report.
        -0.7127348184585571,  # From an old accuracy bug report.
        9.999999747378752e-05,
        0.25,
        0.5,
        0.550000011920929,
        0.75,
        1.0,
        1.5,
        2.5,
        5.0,
        8.899999618530273,
        9.5,
    ]
    var expected: List[Float32] = [
        -0.8506035208702087,
        -0.9999998211860657,
        -0.9999999403953552,
        -0.6123889088630676,
        9.999999747378752e-05,
        0.24491865932941437,
        0.46211716532707214,
        0.5005202293395996,
        0.6351489424705505,
        0.7615941762924194,
        0.9051482677459717,
        0.9866142868995667,
        0.9999092221260071,
        0.9999999403953552,
        1.0,
    ]
    _check_known_values(inputs, expected, ulp_bound=2)


def test_tanh_float64_known_values() raises:
    # Each result is the exact value, correctly rounded.
    var inputs: List[Float64] = [
        -1.2583316564559937,  # From an old accuracy bug report.
        -8.081921577453613,  # From an old accuracy bug report.
        -8.626264572143555,  # From an old accuracy bug report.
        -0.7127348184585571,  # From an old accuracy bug report.
        0.0001,
        0.25,
        0.5,
        0.55,
        0.75,
        1.0,
        1.5,
        2.5,
        5.0,
        8.9,
        9.5,
        19.5,
    ]
    var expected: List[Float64] = [
        -0.8506035106723182,
        -0.9999998089433909,
        -0.9999999356791499,
        -0.6123889022571488,
        9.999999966666667e-05,
        0.24491866240370913,
        0.46211715726000974,
        0.5005202111902353,
        0.6351489523872873,
        0.7615941559557649,
        0.9051482536448664,
        0.9866142981514303,
        0.9999092042625951,
        0.9999999627961221,
        0.9999999887944072,
        1.0,
    ]
    _check_known_values(inputs, expected, ulp_bound=1)


def test_tanh_worst_cases() raises:
    # Keep the larger allowances local to the inputs that need them.
    _check_known_values[.float32](
        [-4.304742336273193], [-0.9996353387832642], ulp_bound=4
    )
    _check_known_values[.float32](
        [3.754955530166626], [0.9989053606987], ulp_bound=5
    )
    _check_known_values[.float64](
        [-2.9663618268918874], [-0.9947115189788971], ulp_bound=2
    )


# TODO(modular/modular#8051): float32 `tanh` is up to 104 ulp from exact for
# |x| below about 1e-36, where the numerator of its rational approximation is
# subnormal. Once that is fixed, enable this test and start the float32 sweep
# at the subnormals (`min_exponent=-127`).
# def test_tanh_float32_tiny_known_values() raises:
#     var inputs: List[Float32] = [
#         1.401298464324817e-45,
#         9.99994610111476e-41,
#         8.945384928802475e-39,
#         1.1754943508222875e-38,
#         1.9828409703956234e-38,
#         4.2036022413357145e-38,
#         9.404659939965548e-38,
#         2.635715061390543e-37,
#         6.188933094894689e-37,
#     ]
#     # tanh(x) rounds to x for inputs this small.
#     _check_known_values(inputs, inputs, ulp_bound=1)


def test_tanh_simd_matches_scalar() raises:
    _check_simd_matches_scalar[.float32]()
    _check_simd_matches_scalar[.float64]()


def test_tanh_float32_sweep() raises:
    # TODO(modular/modular#8051): Check the range once tanh stops exceeding 1.
    _check_sweep(
        inputs_across_magnitudes[.float32](
            min_exponent=-119, max_exponent=3, per_power_of_two=128
        ),
        ulp_bound=4,
        check_range=False,
    )
    _check_sweep(_dense_inputs[.float32](10), ulp_bound=4, check_range=False)


def test_tanh_float64_sweep() raises:
    _check_sweep(
        inputs_across_magnitudes[.float64](
            min_exponent=-1023, max_exponent=4, per_power_of_two=16
        ),
        ulp_bound=2,
        check_range=True,
    )
    _check_sweep(_dense_inputs[.float64](20), ulp_bound=2, check_range=True)


def test_tanh_float64_range() raises:
    # Check accuracy as well as range on both sides of saturation.
    _check_sweep(
        inputs_across_magnitudes[.float64](
            min_exponent=3, max_exponent=5, per_power_of_two=2048
        ),
        ulp_bound=2,
        check_range=True,
    )


# TODO(modular/modular#8051): float32 `tanh` is up to 2 ulp above 1 for about
# 6% of the inputs from 8.13 up to 9. Enable this test once that is fixed.
# def test_tanh_float32_range() raises:
#     _check_sweep(
#         inputs_across_magnitudes[.float32](3, 5, 2048),
#         ulp_bound=4,
#         check_range=True,
#     )


def _check_16bit_exhaustive[
    dtype: DType
]() raises where dtype.is_floating_point():
    comptime assert bit_width_of[dtype]() == 16
    var num_wrong = 0
    var wrong_input = Scalar[dtype](0)
    for bits in range(1 << 16):
        var x = bitcast[dtype](UInt16(bits))
        if isnan(x):
            continue
        if ulp_diff(tanh(x), tanh_reference(x)) != 0:
            num_wrong += 1
            wrong_input = x
    assert_equal(
        num_wrong, 0, String(t"tanh({wrong_input}) differs from rounded libm")
    )


def test_tanh_bfloat16_exhaustive() raises:
    _check_16bit_exhaustive[.bfloat16]()


def test_tanh_16bit_comptime() raises:
    comptime f16 = tanh(Float16(9))
    comptime bf16 = tanh(BFloat16(8))
    assert_equal(f16, 1)
    assert_equal(bf16, 1)


def test_tanh_nan_comptime() raises:
    comptime f64 = tanh(nan[.float64]())
    comptime f32 = tanh(nan[.float32]())
    comptime f16 = tanh(nan[.float16]())
    comptime bf16 = tanh(nan[.bfloat16]())
    assert_true(isnan(f64))
    assert_true(isnan(f32))
    assert_true(isnan(f16))
    assert_true(isnan(bf16))


def test_tanh_float16_exhaustive() raises:
    _check_16bit_exhaustive[.float16]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
