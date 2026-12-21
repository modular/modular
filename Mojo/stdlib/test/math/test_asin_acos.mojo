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

from std.math import exp2, inf, isnan, nan, nextafter, pi
from std.math.math import _acos_f64, _asin_f64
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from test_utils.math import libm_call_f64, ulp_diff

comptime asin_reference = libm_call_f64["asin"]
comptime acos_reference = libm_call_f64["acos"]
comptime num_dense = 20000


def _check_sweep[
    is_asin: Bool
](name: String, inputs: List[Float64], ulp_bound: Int) raises:
    comptime op_name = "asin" if is_asin else "acos"
    var worst_ulp_error = 0
    var worst_input = 0.0
    for i in range(0, len(inputs) - 3, 4):
        var x = SIMD[.float64, 4](
            inputs[i], inputs[i + 1], inputs[i + 2], inputs[i + 3]
        )
        var vec_res = _asin_f64(x) if is_asin else _acos_f64(x)
        for j in range(4):
            var expected = asin_reference(x[j]) if is_asin else acos_reference(
                x[j]
            )
            var scalar_res = _asin_f64(x[j]) if is_asin else _acos_f64(x[j])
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


def test_asin_acos_float64_sweep() raises:
    var dense = List[Float64]()
    for i in range(num_dense):
        dense.append(-1.0 + 2.0 * Float64(i) / Float64(num_dense - 1))
    _check_sweep[True]("dense [-1, 1]", dense, ulp_bound=1)
    _check_sweep[False]("dense [-1, 1]", dense, ulp_bound=1)

    var boundary = List[Float64]()
    for s in [-1.0, 1.0]:
        var half = s * 0.5
        boundary.append(half)
        boundary.append(nextafter(half, -s * inf[.float64]()))
        boundary.append(nextafter(half, s * inf[.float64]()))
        var near_half = s * 0.5009
        boundary.append(near_half)
        boundary.append(nextafter(near_half, -s * inf[.float64]()))
        boundary.append(nextafter(near_half, s * inf[.float64]()))
        boundary.append(s)
        for k in range(1, 53):
            var v = s * (1.0 - exp2(Float64(-k)))
            boundary.append(v)
            boundary.append(nextafter(v, 0.0))
    _check_sweep[True]("near +-0.5 and +-1", boundary, ulp_bound=1)
    _check_sweep[False]("near +-0.5 and +-1", boundary, ulp_bound=1)


def test_asin_acos_float64_simd_matches_scalar() raises:
    var v8 = SIMD[.float64, 8](
        -1.0, -0.9999999, -0.5, -0.0, 0.0, 0.5, 0.9999999, 1.0
    )
    var as8 = _asin_f64(v8)
    var ac8 = _acos_f64(v8)
    for i in range(8):
        assert_equal(as8[i].to_bits(), _asin_f64(v8[i]).to_bits())
        assert_equal(ac8[i].to_bits(), _acos_f64(v8[i]).to_bits())


def test_asin_acos_float64_special_values() raises:
    assert_equal(String(_asin_f64(0.0)), String(0.0))
    assert_equal(String(_asin_f64(-0.0)), String(-0.0), "asin(-0) must be -0")
    assert_equal(_asin_f64(1.0), pi / 2.0)
    assert_equal(_asin_f64(-1.0), -(pi / 2.0))

    assert_equal(String(_acos_f64(1.0)), String(0.0))
    assert_equal(_acos_f64(-1.0), pi)
    assert_equal(_acos_f64(0.0), pi / 2.0)
    assert_equal(_acos_f64(-0.0), pi / 2.0)

    var sub = nextafter(0.0, 1.0)
    assert_equal(_asin_f64(sub), sub)
    assert_equal(_asin_f64(-sub), -sub)
    assert_equal(_acos_f64(sub), pi / 2.0)

    for bad in [
        -1.0001,
        1.0001,
        -inf[.float64](),
        inf[.float64](),
        nan[.float64](),
    ]:
        assert_true(isnan(_asin_f64(bad)))
        assert_true(isnan(_acos_f64(bad)))


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    comptime if not CompilationTarget.is_linux():
        # This sweep uses the host libm as the reference.
        suite.skip[test_asin_acos_float64_sweep]()
    suite^.run()
