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

"""Regression contract for `exp_approx_fp32`.

Four pins, all host-only (no device needed):

1. Bit-identity against a frozen reference formulation. The reference shares
   the reduction and polynomial but recovers the exponent integer through a
   numeric float32->int32 conversion, so this pins the production bitcast
   recovery against semantic drift wherever
   the biased sum is exact -- the caller range: max-shifted arguments <= 0,
   above the -127 base-2 clamp. No equivalence is claimed for base-2 |x| >=
   2^22, where the bias rounding itself breaks.

2. The polynomial's interval fit: relative error against f64 exp stays
   within `_REL_ERR_BOUND` over the caller range. The cubic is a minimax fit
   for this reduction's residual r in [-0.5, 0.5]; a fit for a floor
   reduction's [0, 1) residual reaches -1.05% at r = -0.5.

3. Clean underflow: arguments below the r-side of the n = -127 band
   (base-2 x < -126.5, i.e. u < -126.5*ln2 ~ -87.68) return exactly 0.0 --
   including the merge helpers' -1e30 no-state-yet sentinel maximum, whose
   first merge must contribute exactly zero old-state weight. An SM100-style
   direct exponent-bit adjustment would break this: it flushes the n = -127
   band to wrong tiny subnormals and mis-encodes the n = -126 band by up to
   ~2x, which is why the scale-multiply reconstruction stays.

4. The vectorized instantiation the merge helpers use stays identical
   lane-by-lane to the reference.

To run (host only, no device needed):
    mojo test_exp_approx_fp32.mojo
"""

from std.math import abs, exp as std_exp
from std.sys import exit
from std.utils.numerics import FPUtils

from builtin_kernels.qaic.softmax.exp import exp_approx_fp32

# Validated worst case over the caller range is ~1.05e-4 (host, exact f32 op
# order); the bound carries margin for sweep grids, not for regressions.
comptime _REL_ERR_BOUND: Float64 = 1.2e-4
# ln(2) rounded the way the spot-value arguments below build them.
comptime _LN2: Float32 = 0.6931471806


# The pre-bitcast formulation: identical reduction and polynomial, but the
# exponent integer comes from a numeric conversion of the rounded float.
# Deliberately frozen -- do not "sync" it with `exp_approx_fp32`; the point
# is to detect any drift from the semantics this exact code established.
@inline(.never)
def _exp_approx_fp32_ref[
    width: SIMDLength
](vec: SIMD[.float32, width]) -> type_of(vec):
    var x = vec * SIMD[.float32, width](1.442695040)

    comptime C0 = SIMD[.float32, width](1.0000000000)
    comptime C1 = SIMD[.float32, width](0.6932829268)
    comptime C2 = SIMD[.float32, width](0.2422109601)
    comptime C3 = SIMD[.float32, width](0.0550089330)

    comptime ROUND_BIAS_F32 = 3 * (
        1 << (FPUtils[.float32].mantissa_width() - 1)
    )
    comptime NEG_ROUND_BIAS_F32 = -ROUND_BIAS_F32
    comptime EXP2_MIN_INPUT = -FPUtils[.float32].exponent_bias()

    var x_min = max(x, SIMD[.float32, width](EXP2_MIN_INPUT))
    var vb = x_min + SIMD[.float32, width](ROUND_BIAS_F32)
    var vi = vb + SIMD[.float32, width](NEG_ROUND_BIAS_F32)
    var r = x_min - vi

    var p = C3 * r
    p = p + C2
    p = p * r
    p = p + C1
    p = p * r
    p = p + C0

    var n = SIMD[.int32, width](vi)
    var m = n + SIMD[.int32, width](FPUtils[.float32].exponent_bias())

    return p * type_of(p)(
        from_bits=m << SIMD[.int32, width](FPUtils[.float32].mantissa_width())
    )


def _check_lane(u: Float32) -> Bool:
    var arg = SIMD[.float32, 1](u)
    var got = exp_approx_fp32(arg)[0].to_bits()
    var want = _exp_approx_fp32_ref(arg)[0].to_bits()
    if got != want:
        print("exp_approx_fp32 bit mismatch: u=", u)
        print("  got  = ", hex(got))
        print("  want = ", hex(want))
        return False
    return True


def _check_accuracy(u: Float32) -> Bool:
    var got = Float64(exp_approx_fp32(SIMD[.float32, 1](u))[0])
    var want = std_exp(Float64(u))
    var rel = abs(got / want - 1.0)
    if rel > _REL_ERR_BOUND:
        print("exp_approx_fp32 accuracy: u=", u)
        print("  got  = ", got)
        print("  want = ", want)
        print("  rel  = ", rel, " > ", _REL_ERR_BOUND)
        return False
    return True


def _check_zero(u: Float32) -> Bool:
    var got = exp_approx_fp32(SIMD[.float32, 1](u))[0]
    if got != 0:
        print("exp_approx_fp32 underflow not clean: u=", u, " got=", got)
        return False
    return True


def test_dense_sweep() -> Bool:
    """Dense scalar sweep over the full caller range, clamp region included.

    u in [-90, 0] maps to base-2 arguments in about [-129.8, 0], so the sweep
    crosses the -127 clamp and the f32 normal/subnormal boundary (~-88.03).
    """
    for i in range(90001):
        var u = Float32(Float32(i) * 0.001 - 90.0)
        if not _check_lane(u):
            return False
    return True


def test_spot_values() -> Bool:
    """Zeros, integer/half-integer base-2 arguments, and the clamp boundary.

    u = k*ln2 (or (k+0.5)*ln2) puts the internal base-2 argument next to an
    integer or a round-to-nearest tie; the two formulations share the
    rounding, so landing near (rather than exactly on) the boundary still
    exercises the tie paths.
    """
    for u in [
        Float32(0.0),
        Float32(-0.0),
        Float32(1.0),
        Float32(0.5),
        Float32(1e-3),
        Float32(-1000.0),
        Float32(-200.0),
    ]:
        if not _check_lane(u):
            return False

    for k in range(-130, 1):
        if not _check_lane(Float32(k) * _LN2):
            return False
        if not _check_lane((Float32(k) + 0.5) * _LN2):
            return False
    return True


def test_accuracy_sweep() -> Bool:
    """Relative error vs f64 exp over the nonzero range, subnormals included.

    u in [-87.68, 0] keeps the internal base-2 argument above -126.5, the
    r-side edge of the n = -127 band (u = -126.5*ln2 ~ -87.683), so the whole
    sweep is nonzero and the pure relative comparison is meaningful. The
    deepest subnormal results (~2^-126.5) are included: their extra
    quantization is ~1e-7 relative at that magnitude.
    """
    for i in range(876801):
        var u = Float32(Float32(i) * 0.0001 - 87.68)
        if not _check_accuracy(u):
            return False
    return True


def test_accuracy_spots() -> Bool:
    """Integer and half-integer base-2 arguments, plus exp(0) == 1 exactly.

    u = k*ln2 (or (k+0.5)*ln2) lands the residual at (near) 0 or (near) the
    -0.5/+0.5 fit endpoints and round-to-nearest ties; k = -126 is the last
    integer point with a nonzero result, everything below is pinned to zero
    by `test_clean_underflow`.
    """
    # exp(0) must be exactly 1.0: merge weights with an unchanged running
    # max depend on it, so pin bits, not just accuracy.
    var zero_arg = SIMD[.float32, 1](0.0)
    if exp_approx_fp32(zero_arg)[0].to_bits() != 0x3F800000:
        print("exp_approx_fp32(0) != 1.0 exactly")
        return False

    for u in [Float32(-0.0), Float32(1e-3), Float32(-1e-3), Float32(-0.5)]:
        if not _check_accuracy(u):
            return False

    for k in range(-126, 1):
        if not _check_accuracy(Float32(k) * _LN2):
            return False
        if not _check_accuracy((Float32(k) + 0.5) * _LN2):
            return False
    return True


def test_clean_underflow() -> Bool:
    """Everything below the n = -127 band's r-side edge returns exactly 0.0.

    u in [-95, -87.71] keeps the internal base-2 argument below -126.5 (or
    hits the -127 clamp outright, sentinel arguments like the merge's -1e30
    initial maximum included). The scale multiply then zeroes the result via
    from_bits(0 << 23) == 0.0 rather than flushing to garbage subnormals.
    """
    for i in range(72901):
        var u = Float32(Float32(i) * 0.0001 - 95.0)
        if not _check_zero(u):
            return False

    # The sentinel maximum the MSA merge state starts from, and round
    # numbers on both sides of the clamp.
    for u in [
        Float32(-1e30),
        Float32(-1000.0),
        Float32(-100.0),
        Float32(-90.0),
        Float32(-88.5),
        Float32(-88.0),
        Float32(-87.75),
    ]:
        if not _check_zero(u):
            return False
    return True


def test_vector_lanes() -> Bool:
    """The vectorized instantiation the merge helpers use stays identical
    lane-by-lane, across a wide span of the caller range.

    The 32 lanes hit the -127-clamped zero band (u in [-95, -89]) and
    normals down to u = -2; the subnormal band and the (-2, 0] stretch
    are covered by the scalar sweeps, which use the same op sequence
    lane-wise.
    """
    comptime W = 32
    var arg = SIMD[.float32, W](-1.0)
    for lane in range(W):
        arg[lane] = Float32(lane) * 3.0 - 95.0

    var got = exp_approx_fp32(arg).to_bits()
    var want = _exp_approx_fp32_ref(arg).to_bits()
    for lane in range(W):
        if got[lane] != want[lane]:
            print("exp_approx_fp32 vector mismatch lane=", lane)
            print("  got  = ", hex(got[lane]))
            print("  want = ", hex(want[lane]))
            return False
    return True


def main():
    var t1 = test_dense_sweep()
    var t2 = test_spot_values()
    var t3 = test_accuracy_sweep()
    var t4 = test_accuracy_spots()
    var t5 = test_clean_underflow()
    var t6 = test_vector_lanes()

    var all_ok = t1 and t2 and t3 and t4 and t5 and t6
    print("")
    print("==== summary ====")
    print("  dense_sweep      : ", "PASS" if t1 else "FAIL")
    print("  spot_values      : ", "PASS" if t2 else "FAIL")
    print("  accuracy_sweep   : ", "PASS" if t3 else "FAIL")
    print("  accuracy_spots   : ", "PASS" if t4 else "FAIL")
    print("  clean_underflow  : ", "PASS" if t5 else "FAIL")
    print("  vector_lanes     : ", "PASS" if t6 else "FAIL")

    if not all_ok:
        exit(1)
