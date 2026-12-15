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

from std.math import exp as std_exp
from std.math.math import exp_approx_f32
from std.math import iota as std_iota
from std.bit import count_leading_zeros
from std.memory import bitcast
from std.utils import StaticTuple
from std.utils.numerics import FPUtils
from std.math.polynomial import polynomial_evaluate

from qaic_sdk.device.hexagon_activations import exp_approx_fp16


# ===-----------------------------------------------------------------------===#
# hvx utils
# ===-----------------------------------------------------------------------===#

comptime seq[width: Int] = std_iota[.int, width]()
comptime mask[width: Int] = seq[width].lt(SIMD[.int, width](width))


def pred[width: Int](count: Int) -> SIMD[.bool, width]:
    return seq[width].lt(SIMD[.int, width](count))


# std lib exp approx 2; since hexagon doesn't support fma for fp32 modified that part;
# so we can gain most of the vectorization benefit
@inline(.always)
def exp_approx_fp32[
    width: SIMDLength
](vec: SIMD[.float32, width]) -> type_of(vec):
    var x = vec * SIMD[.float32, width](1.442695040)

    # --- Constants ------------------------------------------------------------

    # Minimax fit of 2^r over the residual interval this reduction actually
    # produces, r in [-0.5, 0.5] (nearest integer), with C0 pinned to exactly
    # 1. C0 = 1 keeps exp(0) == 1 bit-exact: the merge and online-softmax weight
    # exp(m_old - m_new) has a 0 argument whenever the running max is
    # unchanged, and those merges must not drift the state. The pin costs
    # about a third of the error budget (1.0e-4 here vs 7.5e-5 with C0 free).
    # Worst case over the caller range is ~1.05e-4 relative, pinned by
    # test_exp_approx_fp32.mojo together with the clean-underflow zero.
    comptime C0 = SIMD[.float32, width](1.0000000000)
    comptime C1 = SIMD[.float32, width](0.6932829268)
    comptime C2 = SIMD[.float32, width](0.2422109601)
    comptime C3 = SIMD[.float32, width](0.0550089330)

    # Rounding bias for IEEE-754 float32 via the “add/subtract big constant”
    # trick.
    # We use 1.5 * 2^23 (i.e., 2^23 + 2^22) so it works cleanly with
    # round-to-nearest-even across positive/negative inputs in this range.
    # Decomposed as (1.5 * 2) * 2^(23 -1) to avoid floating point arithmetic.
    comptime ROUND_BIAS_F32 = 3 * (
        1 << (FPUtils[.float32].mantissa_width() - 1)
    )
    comptime NEG_ROUND_BIAS_F32 = -ROUND_BIAS_F32

    # Lower clamp for exp2 range reduction:
    # The float32 exponent bias is 127. Clamping at −127 keeps n from becoming
    # too negative (extreme subnormals/FTZ) and maintains accuracy of the cubic.
    # If you require strictly normal outputs, use −126.0 instead.
    comptime EXP2_MIN_INPUT = -FPUtils[.float32].exponent_bias()
    # --- Kernel ---------------------------------------------------------------

    # 1) clamp in float
    var x_min = max(x, SIMD[.float32, width](EXP2_MIN_INPUT))

    # 2) bias trick: vi = round(x_min) in float via +bias then −bias
    # (works for |x| < 2^23; we use 1.5*2^23 to behave well around 0 and negatives)
    var vb = x_min + SIMD[.float32, width](ROUND_BIAS_F32)
    var vi = vb + SIMD[.float32, width](NEG_ROUND_BIAS_F32)

    # 3) fractional part in [−0.5, 0.5] without extra clamp
    var r = x_min - vi

    # 4) cubic evaluation of 2^r on the reduced interval. A cubic is the
    #  picked throughput/accuracy trade-off for softmax weights: only
    #  multiplies and adds in the hot path (no fp32 FMA on this target), clean
    #  vectorization, and ~1e-4 relative error, under the fp16 rounding the
    #  merged outputs quantize to. Degree 4/5 would shrink the error but cost
    #  extra ops and registers for no end-to-end benefit.

    var p = C3 * r
    p = p + C2
    p = p * r
    p = p + C1
    p = p * r
    p = p + C0

    # 5) exponent as int lanes (no extra clamp needed due to early float clamp).
    # `vb` is `B + round(x_min)`: after the -127 clamp the sum stays in
    # [2^23, 2^24), where ulp is 1, so the low bits of `vb` already are the
    # rounded integer. Subtracting the bias's bit pattern recovers the signed
    # exponent without the float->int conversion, which lowers to sign tests,
    # variable shifts and selects on this target. Exact wherever the bias
    # rounding itself is (|x_min| < 2^22); callers pass max-shifted
    # arguments <= 0.
    var n = bitcast[.int32, width](vb) - bitcast[.int32, width](
        SIMD[.float32, width](ROUND_BIAS_F32)
    )

    # result: 2^x ≈ 2^n * p

    var m = n.cast[.int32]() + SIMD[.int32, width](
        FPUtils[.float32].exponent_bias()
    )

    return p * type_of(p)(
        from_bits=m << SIMD[.int32, width](FPUtils[.float32].mantissa_width())
    )


@inline(.always)
def exp_approx_fp32_accurate[
    width: SIMDLength
](vec: SIMD[.float32, width]) -> type_of(vec):
    """`exp(x)` for `x` in `[-80, 0]`: a degree-6 polynomial, ~1.2e-7 relative.

    The polynomial's relative error is 1.2e-7; with the fp32 rounding of the
    range reduction (below) the total is `2e-7 + 8e-8 * |x|`.

    The accurate counterpart of `exp_approx_fp32` (1e-4, a cubic): the same
    reduction to `2^k * e^f`, but `k` is the nearest integer of `x * log2(e)`
    from a truncating conversion, `|f| <= 0.35` (in `e^f`), and `e^f` is the
    degree-6 Taylor polynomial (truncation error 1.2e-7), in multiplies and
    adds only (HVX has no fp32 fma). The `8e-8 * |x|` term is the rounding of
    `x * log2(e)` and of `log2(e)` in fp32 (no extended-precision reduction):
    1e-6 at `|x| = 10`, 5.6e-6 at 70. A caller whose output is rounded to fp16
    differs from the library `exp` once in ~20000 values, by one fp16 step.
    It costs four more multiply-adds than the cubic.

    Valid only for `x <= 0`: the truncating conversion picks the nearest `k`
    for negative arguments only, so a positive argument gets a residual up to
    1 and a larger error. Arguments below `-80` return `exp(-80)` (~1.8e-35,
    a normal fp32), not zero, and the exponent bits never leave the normal
    range, so the scale multiply is exact. `exp(0)` is exactly 1.

    Args:
        vec: The arguments, all in `[-80, 0]` (or below, clamped).

    Returns:
        `exp(vec)`.
    """
    comptime F = SIMD[.float32, width]
    comptime I = SIMD[.int32, width]
    var t = max(vec, F(-80.0)) * F(1.4426950408889634)
    var k = (t - F(0.5)).cast[.int32]()
    var x = (t - k.cast[.float32]()) * F(0.6931471805599453)
    var p = x * F(0.0013888889) + F(0.008333334)
    p = p * x + F(0.041666668)
    p = p * x + F(0.16666667)
    p = p * x + F(0.5)
    p = p * x + F(1.0)
    p = p * x + F(1.0)
    return p * bitcast[.float32, width]((k + I(127)) << I(23))


@inline(.always)
def rcp_approx_fp32[width: SIMDLength](x: SIMD[.float32, width]) -> type_of(x):
    """`1 / x` for positive normal `x`: a bit-trick seed and three Newton
    steps, since HVX has no fp32 divide."""
    var y = bitcast[.float32, width](
        SIMD[.int32, width](0x7EF311C7) - bitcast[.int32, width](x)
    )
    comptime for _ in range(3):
        y = y * (SIMD[.float32, width](2) - x * y)
    return y


@inline(.always)
def exp_approx(x: SIMD) -> type_of(x):
    comptime assert x.dtype.is_floating_point(), "value is not a floating type"

    comptime if x.dtype == .float16:
        return rebind[type_of(x)](
            exp_approx_fp16(rebind[SIMD[.float16, x.length]](x))
        )

    comptime if x.dtype == .float32:
        return rebind[type_of(x)](
            exp_approx_fp32(rebind[SIMD[.float32, x.length]](x))
        )

    return std_exp(x)


@inline(.always)
def exp(x: SIMD) -> type_of(x):
    comptime assert x.dtype.is_floating_point(), "value is not a floating type"
    return std_exp(x)
