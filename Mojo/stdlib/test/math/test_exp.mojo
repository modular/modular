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

from std.math import exp
from std.random import randn_float64, seed

from test_utils.math import libm_call, ulp_distance
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_true,
    TestSuite,
)

comptime exp_libm = libm_call["expf", "exp"]


def test_exp_bfloat16() raises:
    assert_equal(exp(BFloat16(2.0)), 7.375)
    assert_equal(exp(5.0) * exp(6.0), exp(5.0 + 6.0))
    assert_equal(exp(5.0) / exp(2.0), exp(5.0 - 2.0))


def test_exp_float16() raises:
    assert_almost_equal(exp(Float16(-0.1)), 0.9047)
    assert_almost_equal(exp(Float16(0.1)), 1.105)
    assert_almost_equal(exp(Float16(2)), 7.389)
    assert_equal(String(exp(Float16(89))), "inf")
    assert_equal(String(exp(Float16(108.5230))), "inf")


def test_exp_float32() raises:
    assert_almost_equal(exp(Float32(-0.1)), 0.90483)
    assert_almost_equal(exp(Float32(0.1)), 1.10517)
    assert_almost_equal(exp(Float32(2)), 7.38905)
    assert_equal(String(exp(Float32(89))), "inf")
    assert_equal(String(exp(Float32(108.5230))), "inf")


def test_exp_float64() raises:
    assert_almost_equal(exp(Float64(-0.1)), 0.90483)
    assert_almost_equal(exp(Float64(0.1)), 1.10517)
    assert_almost_equal(exp(Float64(2)), 7.38905)
    # exp's error grows with |x|, so test large |x| of both signs, up to just
    # below float64 overflow (709.4) and just above the subnormal range
    # (-700). 89 is just past float32 overflow (88.7).
    comptime max_ulp = 1
    for x in [-700.0, 89.0, 700.0, 709.4]:
        var distance = ulp_distance(exp(x), exp_libm(x))
        assert_true(
            distance <= max_ulp, String(t"exp({x}) differs by {distance} ULP")
        )


def _test_exp_libm[dtype: DType]() raises where dtype.is_floating_point():
    seed(0)
    comptime N = 8192
    for _i in range(N):
        var x = randn_float64(0, 9.0).cast[dtype]()
        assert_almost_equal(
            exp(x), exp_libm(x), msg=String("for the input ", x)
        )


def test_exp_libm() raises:
    _test_exp_libm[.float32]()
    _test_exp_libm[.float64]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
