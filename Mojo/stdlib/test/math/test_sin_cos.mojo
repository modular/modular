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

from std.math import cos, inf, isfinite, isnan, nan, nextafter, pi, sin
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true
from std.utils.numerics import FPUtils

from test_utils.math import inputs_across_magnitudes, libm_call_f64, ulp_diff

comptime sin_reference = libm_call_f64["sin"]
comptime cos_reference = libm_call_f64["cos"]
comptime num_dense = 20000
comptime dense_bound = 100.0
comptime num_half_pi_multiples = 2000
comptime num_huge = 8000


def _check_sweep[
    dtype: DType,
    is_sin: Bool,
](
    name: String, inputs: List[Scalar[dtype]], ulp_bound: Int
) raises where dtype.is_floating_point():
    comptime op_name = "sin" if is_sin else "cos"
    var worst_ulp_error = 0
    var worst_input = Scalar[dtype](0)
    var num_nonfinite = 0
    for i in range(0, len(inputs) - 3, 4):
        # Mix lanes across the Cody-Waite / Payne-Hanek transition.
        var x = SIMD[dtype, 4](
            inputs[i], inputs[i + 1], inputs[i + 2], inputs[i + 3]
        )
        if not isfinite(x).reduce_and():
            num_nonfinite += 1
        var vec_res = sin(x) if is_sin else cos(x)
        for j in range(4):
            var expected = sin_reference(x[j]) if is_sin else cos_reference(
                x[j]
            )
            var scalar_res = sin(x[j]) if is_sin else cos(x[j])
            var ulp_error = max(
                ulp_diff(vec_res[j], expected),
                ulp_diff(scalar_res, expected),
            )
            if ulp_error > worst_ulp_error:
                worst_ulp_error = ulp_error
                worst_input = x[j]
    print(
        t"{op_name} {dtype} {name} vs libm float64 max ulp ="
        t" {worst_ulp_error} at {worst_input}"
    )
    assert_true(
        worst_ulp_error <= ulp_bound,
        String(
            t"{op_name}({worst_input}) is {worst_ulp_error} ulp from libm"
            t" ({name})"
        ),
    )
    assert_equal(num_nonfinite, 0, String(t"Nonfinite {name} inputs"))


def _check_sweeps[
    dtype: DType
](ulp_bound: Int) raises where dtype.is_floating_point():
    var dense = List[Scalar[dtype]]()
    for i in range(num_dense):
        dense.append(
            Scalar[dtype](
                -dense_bound
                + 2 * dense_bound * Float64(i) / Float64(num_dense - 1)
            )
        )
    _check_sweep[dtype, True]("dense", dense, ulp_bound)
    _check_sweep[dtype, False]("dense", dense, ulp_bound)

    var near_half_pi = List[Scalar[dtype]]()
    for k in range(1, num_half_pi_multiples + 1):
        var m = Scalar[dtype](Float64(k) * (pi / 2.0))
        near_half_pi.append(m)
        near_half_pi.append(nextafter(m, inf[dtype]()))
        near_half_pi.append(nextafter(m, -inf[dtype]()))
        near_half_pi.append(-m)
    _check_sweep[dtype, True]("near k*pi/2", near_half_pi, ulp_bound)
    _check_sweep[dtype, False]("near k*pi/2", near_half_pi, ulp_bound)

    comptime bias = FPUtils[dtype].exponent_bias()
    comptime per_power_of_two = 16 if dtype == .float32 else 4
    var across = inputs_across_magnitudes[dtype](-bias, bias, per_power_of_two)
    _check_sweep[dtype, True]("every magnitude", across, ulp_bound)
    _check_sweep[dtype, False]("every magnitude", across, ulp_bound)


def _check_large_angles[
    dtype: DType
](ulp_bound: Int) raises where dtype.is_floating_point():
    var angles: List[Scalar[dtype]] = [
        -123_456_792.0,
        -100_000_000.0,
        -8192.0,
        -1024.0,
        -2.0 * Scalar[dtype](pi),
        -Scalar[dtype](pi) / 2.0,
        Scalar[dtype](pi) / 2.0,
        2.0 * Scalar[dtype](pi),
        1024.0,
        8192.0,
        100_000_000.0,
        123_456_792.0,
    ]
    _check_sweep[dtype, True]("large angles", angles, ulp_bound)
    _check_sweep[dtype, False]("large angles", angles, ulp_bound)


def _check_simd_matches_scalar[
    dtype: DType
]() raises where dtype.is_floating_point():
    var v4 = SIMD[dtype, 4](-100_000_000.0, -1.25, 0.0, 8192.5)
    var s4 = sin(v4)
    var c4 = cos(v4)
    for i in range(4):
        assert_equal(s4[i], sin(v4[i]))
        assert_equal(c4[i], cos(v4[i]))

    var v8 = SIMD[dtype, 8](
        -123_456_792.0, -8192.0, -1.0, -0.0, 0.0, 1.0, 8192.0, 123_456_792.0
    )
    var s8 = sin(v8)
    var c8 = cos(v8)
    for i in range(8):
        assert_equal(s8[i], sin(v8[i]))
        assert_equal(c8[i], cos(v8[i]))


def _check_special_values[
    dtype: DType
]() raises where dtype.is_floating_point():
    assert_true(isnan(sin(inf[dtype]())))
    assert_true(isnan(sin(-inf[dtype]())))
    assert_true(isnan(sin(nan[dtype]())))
    assert_true(isnan(cos(inf[dtype]())))
    assert_true(isnan(cos(-inf[dtype]())))
    assert_true(isnan(cos(nan[dtype]())))

    assert_equal(String(sin(Scalar[dtype](0))), String(Scalar[dtype](0)))
    assert_equal(
        String(sin(-Scalar[dtype](0))),
        String(-Scalar[dtype](0)),
        "sin(-0) must be -0",
    )
    assert_equal(cos(Scalar[dtype](0)), Scalar[dtype](1))
    assert_equal(cos(-Scalar[dtype](0)), Scalar[dtype](1))

    comptime if dtype in (DType.float32, DType.float64):
        var sub = nextafter(Scalar[dtype](0), Scalar[dtype](1))
        assert_equal(sin(sub), sub)
        assert_equal(sin(-sub), -sub)
        assert_equal(cos(sub), Scalar[dtype](1))


def test_sin_cos_float32_sweep() raises:
    _check_sweeps[.float32](ulp_bound=1)


def test_sin_cos_float64_sweep() raises:
    _check_sweeps[.float64](ulp_bound=1)


def test_sin_cos_large_angles() raises:
    _check_large_angles[.float32](ulp_bound=1)
    _check_large_angles[.float64](ulp_bound=1)


def test_sin_cos_simd_matches_scalar() raises:
    _check_simd_matches_scalar[.float32]()
    _check_simd_matches_scalar[.float64]()


def test_sin_cos_special_values() raises:
    _check_special_values[.float16]()
    _check_special_values[.bfloat16]()
    _check_special_values[.float32]()
    _check_special_values[.float64]()


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    comptime if not CompilationTarget.is_linux():
        suite.skip[test_sin_cos_float64_sweep]()
    suite^.run()
