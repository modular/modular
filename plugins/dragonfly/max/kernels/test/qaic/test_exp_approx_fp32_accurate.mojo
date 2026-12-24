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

"""Contract for `exp_approx_fp32_accurate`, the degree-6 `exp` for `x <= 0`.

Host-only (no device needed), three pins:

1. Accuracy: the relative error against f64 `exp` stays within
   `_REL_ERR_BASE + _REL_ERR_PER_X * |x|` over its whole range, `[-80, 0]`,
   including the half-integer base-2 points where the reduction's residual
   is largest. The second term is the fp32 rounding of `x * log2(e)`.
2. Edges: `exp(0)` is exactly 1.0, and arguments below -80 return `exp(-80)`,
   a normal nonzero fp32, rather than zero or a garbage exponent.
3. The vectorized instantiation is lane-for-lane the scalar one.

To run (host only, no device needed):
    mojo test_exp_approx_fp32_accurate.mojo
"""

from std.math import abs, exp as std_exp
from std.sys import exit

from builtin_kernels.qaic.softmax.exp import exp_approx_fp32_accurate

# The degree-6 polynomial's truncation is 1.2e-7 relative and the fp32
# evaluation adds a few 1e-8; the reduction `x * log2(e)` rounds to half an
# ulp of a value of size 1.44 |x| and the constant `log2(e)` is itself
# rounded, a relative error of up to ~7e-8 |x| in the result. The bounds carry
# margin for sweep grids, not for regressions.
comptime _REL_ERR_BASE: Float64 = 2.0e-7
comptime _REL_ERR_PER_X: Float64 = 8.0e-8


def _bound(u: Float32) -> Float64:
    return _REL_ERR_BASE + _REL_ERR_PER_X * abs(Float64(u))


comptime _LN2: Float32 = 0.6931471806


def _rel_err(u: Float32) -> Float64:
    var got = Float64(exp_approx_fp32_accurate(SIMD[.float32, 1](u))[0])
    var want = std_exp(Float64(u))
    return abs(got / want - 1.0)


def test_accuracy_sweep() -> Bool:
    """Relative error over `[-80, 0]` on a dense grid."""
    var worst = Float64(0)
    var worst_at = Float32(0)
    for i in range(800001):
        var u = Float32(Float32(i) * 0.0001 - 80.0)
        var err = _rel_err(u)
        if err > _bound(u):
            print("exp_approx_fp32_accurate accuracy: u=", u, " rel=", err)
            return False
        if u >= -20.0 and err > worst:
            worst = err
            worst_at = u
    print("  worst relative error on [-20, 0]:", worst, "at", worst_at)
    return True


def test_accuracy_spots() -> Bool:
    """Integer and half-integer base-2 arguments (the residual's extremes)."""
    for k in range(-115, 1):
        for half in range(2):
            var u = (Float32(k) + 0.5 * Float32(half)) * _LN2
            if u < -80.0:
                continue
            var err = _rel_err(u)
            if err > _bound(u):
                print("exp_approx_fp32_accurate accuracy: u=", u, " rel=", err)
                return False
    return True


def test_edges() -> Bool:
    """`exp(0)` is exactly 1; below -80 the result is `exp(-80)`, normal."""
    var one = exp_approx_fp32_accurate(SIMD[.float32, 1](0.0))[0].to_bits()
    if one != 0x3F800000:
        print("exp_approx_fp32_accurate(0) != 1.0 exactly: ", hex(one))
        return False
    var floor = exp_approx_fp32_accurate(SIMD[.float32, 1](-80.0))[0]
    if floor <= 0 or abs(Float64(floor) / std_exp(-80.0) - 1.0) > _bound(-80.0):
        print("exp_approx_fp32_accurate(-80) wrong: ", floor)
        return False
    for u in [Float32(-80.5), Float32(-100.0), Float32(-1e30)]:
        var got = exp_approx_fp32_accurate(SIMD[.float32, 1](u))[0]
        if got.to_bits() != floor.to_bits():
            print("exp_approx_fp32_accurate below -80 is not exp(-80): u=", u)
            return False
    return True


def test_vector_lanes() -> Bool:
    """The 64-lane instantiation matches the scalar one bit for bit."""
    comptime W = 64
    var arg = SIMD[.float32, W](0)
    for lane in range(W):
        arg[lane] = -Float32(lane) * 1.37
    var got = exp_approx_fp32_accurate(arg).to_bits()
    for lane in range(W):
        var want = exp_approx_fp32_accurate(SIMD[.float32, 1](arg[lane]))[
            0
        ].to_bits()
        if got[lane] != want:
            print("exp_approx_fp32_accurate vector mismatch lane=", lane)
            return False
    return True


def main():
    var t1 = test_accuracy_sweep()
    var t2 = test_accuracy_spots()
    var t3 = test_edges()
    var t4 = test_vector_lanes()
    print("")
    print("==== summary ====")
    print("  accuracy_sweep : ", "PASS" if t1 else "FAIL")
    print("  accuracy_spots : ", "PASS" if t2 else "FAIL")
    print("  edges          : ", "PASS" if t3 else "FAIL")
    print("  vector_lanes   : ", "PASS" if t4 else "FAIL")
    if not (t1 and t2 and t3 and t4):
        exit(1)
