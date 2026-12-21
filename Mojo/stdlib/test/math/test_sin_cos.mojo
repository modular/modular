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

from std.math import inf, isfinite, isnan, nan, nextafter, pi
from std.math.math import _cos_impl, _sin_impl
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true
from std.utils.numerics import FPUtils

from test_utils.math import inputs_across_magnitudes, libm_call_f64, ulp_diff

comptime sin_reference = libm_call_f64["sin"]
comptime cos_reference = libm_call_f64["cos"]
comptime num_dense = 20000
comptime dense_bound = 100.0
comptime num_half_pi_multiples = 2000


def _check_sweep[
    is_sin: Bool
](name: String, inputs: List[Float64], ulp_bound: Int) raises:
    comptime op_name = "sin" if is_sin else "cos"
    var worst_ulp_error = 0
    var worst_input = 0.0
    var num_nonfinite = 0
    for i in range(0, len(inputs) - 3, 4):
        # Mix lanes across the Cody-Waite / Payne-Hanek transition.
        var x = SIMD[.float64, 4](
            inputs[i], inputs[i + 1], inputs[i + 2], inputs[i + 3]
        )
        if not isfinite(x).reduce_and():
            num_nonfinite += 1
        var vec_res = _sin_impl(x) if is_sin else _cos_impl(x)
        for j in range(4):
            var expected = sin_reference(x[j]) if is_sin else cos_reference(
                x[j]
            )
            var scalar_res = _sin_impl(x[j]) if is_sin else _cos_impl(x[j])
            var ulp_error = max(
                ulp_diff(vec_res[j], expected),
                ulp_diff(scalar_res, expected),
            )
            if ulp_error > worst_ulp_error:
                worst_ulp_error = ulp_error
                worst_input = x[j]
    print(
        t"{op_name} float64 {name} vs libm float64 max ulp ="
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


def test_sin_cos_float64_sweep() raises:
    var dense = List[Float64]()
    for i in range(num_dense):
        dense.append(
            -dense_bound + 2 * dense_bound * Float64(i) / Float64(num_dense - 1)
        )
    _check_sweep[True]("dense", dense, ulp_bound=1)
    _check_sweep[False]("dense", dense, ulp_bound=1)

    var near_half_pi = List[Float64]()
    for k in range(1, num_half_pi_multiples + 1):
        var m = Float64(k) * (pi / 2.0)
        near_half_pi.append(m)
        near_half_pi.append(nextafter(m, inf[.float64]()))
        near_half_pi.append(nextafter(m, -inf[.float64]()))
        near_half_pi.append(-m)
    _check_sweep[True]("near k*pi/2", near_half_pi, ulp_bound=1)
    _check_sweep[False]("near k*pi/2", near_half_pi, ulp_bound=1)

    comptime bias = FPUtils[.float64].exponent_bias()
    var across = inputs_across_magnitudes[.float64](-bias, bias, 4)
    _check_sweep[True]("every magnitude", across, ulp_bound=1)
    _check_sweep[False]("every magnitude", across, ulp_bound=1)


def test_sin_cos_large_angles() raises:
    var angles: List[Float64] = [
        -123_456_792.0,
        -100_000_000.0,
        -8192.0,
        -1024.0,
        -2.0 * pi,
        -pi / 2.0,
        pi / 2.0,
        2.0 * pi,
        1024.0,
        8192.0,
        100_000_000.0,
        123_456_792.0,
    ]
    _check_sweep[True]("large angles", angles, ulp_bound=1)
    _check_sweep[False]("large angles", angles, ulp_bound=1)


def test_sin_cos_simd_matches_scalar() raises:
    var v4 = SIMD[.float64, 4](-100_000_000.0, -1.25, 0.0, 8192.5)
    var s4 = _sin_impl(v4)
    var c4 = _cos_impl(v4)
    for i in range(4):
        assert_equal(s4[i], _sin_impl(v4[i]))
        assert_equal(c4[i], _cos_impl(v4[i]))

    var v8 = SIMD[.float64, 8](
        -123_456_792.0, -8192.0, -1.0, -0.0, 0.0, 1.0, 8192.0, 123_456_792.0
    )
    var s8 = _sin_impl(v8)
    var c8 = _cos_impl(v8)
    for i in range(8):
        assert_equal(s8[i], _sin_impl(v8[i]))
        assert_equal(c8[i], _cos_impl(v8[i]))


def test_sin_cos_special_values() raises:
    assert_true(isnan(_sin_impl(inf[.float64]())))
    assert_true(isnan(_sin_impl(-inf[.float64]())))
    assert_true(isnan(_sin_impl(nan[.float64]())))
    assert_true(isnan(_cos_impl(inf[.float64]())))
    assert_true(isnan(_cos_impl(-inf[.float64]())))
    assert_true(isnan(_cos_impl(nan[.float64]())))

    assert_equal(String(_sin_impl(0.0)), String(0.0))
    assert_equal(String(_sin_impl(-0.0)), String(-0.0), "sin(-0) must be -0")
    assert_equal(_cos_impl(0.0), 1.0)
    assert_equal(_cos_impl(-0.0), 1.0)

    var sub = nextafter(0.0, 1.0)
    assert_equal(_sin_impl(sub), sub)
    assert_equal(_sin_impl(-sub), -sub)
    assert_equal(_cos_impl(sub), 1.0)


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    comptime if not CompilationTarget.is_linux():
        suite.skip[test_sin_cos_float64_sweep]()
        suite.skip[test_sin_cos_large_angles]()
    suite^.run()
