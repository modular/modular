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

from std.math import erf
from std.sys import CompilationTarget

from test_utils.math import inputs_across_magnitudes, libm_call_f64, ulp_diff
from std.testing import assert_equal, assert_true, TestSuite

# The bounds below cover the generic CPU implementation. GPU targets lower the
# `exp` that `erf` calls to approximate instructions.

# The sweeps use the host's float64 libm result rounded to the test dtype.
# The extra precision usually gives the correctly rounded result for narrower
# types, but rounding near a midpoint can still go the other way. For float64
# the bounds allow for error in both implementations.
comptime erf_reference = libm_call_f64["erf"]


def _check_known_values[
    dtype: DType
](
    inputs: List[Scalar[dtype]], expected: List[Scalar[dtype]], ulp_bound: Int
) raises where dtype.is_floating_point():
    var worst_ulp_error = 0
    for i in range(len(inputs)):
        var result = erf(inputs[i])
        var ulp_error = ulp_diff(result, expected[i])
        assert_true(
            ulp_error <= ulp_bound,
            String(
                t"erf({inputs[i]}) is {ulp_error} ulp from the exact result"
            ),
        )
        # The ulp bound alone accepts a result one step beyond -1 or 1.
        assert_true(
            abs(result) <= 1,
            String(t"erf({inputs[i]}) = {result} is outside [-1, 1]"),
        )
        worst_ulp_error = max(worst_ulp_error, ulp_error)
    print(t"erf {dtype} vs correctly rounded max ulp = {worst_ulp_error}")


def _check_sweep[
    dtype: DType
](
    min_exponent: Int, max_exponent: Int, per_power_of_two: Int, ulp_bound: Int
) raises where dtype.is_floating_point():
    var worst_ulp_error = 0
    var worst_input = Scalar[dtype](0)
    var num_out_of_range = 0
    var out_of_range_input = Scalar[dtype](0)
    for x in inputs_across_magnitudes[dtype](
        min_exponent, max_exponent, per_power_of_two
    ):
        var result = erf(x)
        if not (abs(result) <= 1):
            num_out_of_range += 1
            out_of_range_input = x
        var ulp_error = ulp_diff(result, erf_reference(x))
        if ulp_error > worst_ulp_error:
            worst_ulp_error = ulp_error
            worst_input = x
    print(
        t"erf {dtype} vs libm float64 max ulp = {worst_ulp_error} at"
        t" {worst_input}"
    )
    assert_true(
        worst_ulp_error <= ulp_bound,
        String(t"erf({worst_input}) is {worst_ulp_error} ulp from libm"),
    )
    # The ulp bound alone accepts a result one step beyond -1 or 1.
    assert_equal(
        num_out_of_range,
        0,
        String(t"erf({out_of_range_input}) is outside [-1, 1]"),
    )


def _check_simd_matches_scalar[
    dtype: DType
]() raises where dtype.is_floating_point():
    var x = SIMD[dtype, 4](0.1, -0.921875, 1.5, 4.0)
    var vector_result = erf(x)
    for i in range(4):
        assert_equal(vector_result[i], erf(x[i]), String(t"erf({x[i]})"))


def test_erf_signed_zero() raises:
    assert_equal(String(erf(Float32(0))), "0.0")
    assert_equal(String(erf(Float32(-0.0))), "-0.0")
    assert_equal(String(erf(Float64(0))), "0.0")
    assert_equal(String(erf(Float64(-0.0))), "-0.0")


def test_erf_float32_known_values() raises:
    # Each result is the exact value, correctly rounded.
    var inputs: List[Float32] = [
        -5.0,
        -1.8655149936676025,
        9.999999747378752e-06,
        0.009999999776482582,
        0.10000000149011612,
        0.5,
        0.921875,  # The float32 method changes above this input.
        0.9218750596046448,
        1.0,
        1.5,
        2.0,
        3.0,
        3.924999952316284,
        4.0,
        5.0,
    ]
    var expected: List[Float32] = [
        -1.0,
        -0.9916661381721497,
        1.1283791536698118e-05,
        0.011283415369689465,
        0.11246291548013687,
        0.5204998850822449,
        0.8076736927032471,
        0.8076737523078918,
        0.8427007794380188,
        0.9661051630973816,
        0.9953222870826721,
        0.9999778866767883,
        1.0,
        1.0,
        1.0,
    ]
    _check_known_values(inputs, expected, ulp_bound=1)


def test_erf_float64_known_values() raises:
    var inputs: List[Float64] = [
        -6.0,
        1e-05,
        0.01,
        0.1,
        0.5,
        0.921875,
        0.9218750000000001,
        1.0,
        1.5,
        1.5403370246666235,
        2.0,
        3.0,
        3.925,
        4.0,
        5.0,
        6.0,
    ]
    var expected: List[Float64] = [
        -1.0,
        1.1283791670579e-05,
        0.011283415555849618,
        0.1124629160182849,
        0.5204998778130465,
        0.8076737045106557,
        0.8076737045106557,
        0.8427007929497149,
        0.9661051464753108,
        0.9706211645465618,
        0.9953222650189527,
        0.9999779095030014,
        0.9999999715615591,
        0.9999999845827421,
        0.9999999999984626,
        1.0,
    ]
    _check_known_values(inputs, expected, ulp_bound=1)


def test_erf_simd_matches_scalar() raises:
    _check_simd_matches_scalar[.float32]()
    _check_simd_matches_scalar[.float64]()


def test_erf_float32_sweep() raises:
    # From the subnormals up to 8. The result rounds to 1 from about 4.
    _check_sweep[.float32](
        min_exponent=-127, max_exponent=2, per_power_of_two=128, ulp_bound=1
    )


def test_erf_float64_sweep() raises:
    # From the subnormals up to 8. The result rounds to 1 from about 6.
    _check_sweep[.float64](
        min_exponent=-1023, max_exponent=2, per_power_of_two=16, ulp_bound=1
    )


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    comptime if not CompilationTarget.is_linux():
        # This sweep uses the host libm as the reference, and only glibc's
        # float64 erf is accurate enough for the 1-ulp bound.
        suite.skip[test_erf_float64_sweep]()
    suite^.run()
