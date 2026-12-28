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
"""HVX implementations of math functions."""

from std.bit import count_leading_zeros
from std.math import copysign
from std.memory import bitcast
from std.sys import bit_width_of
from std.utils.numerics import FPUtils, inf

from ._qhmath.tanh_vhf import _tanh_lut


@inline(.always)
def _vavg[
    dt: DType, w: SIMDLength, //
](a: SIMD[dt, w], b: SIMD[dt, w]) -> SIMD[dt, w]:
    """Computes `floor((a + b) / 2)` without overflow, like HVX `vavg`."""
    return (a & b) + ((a ^ b) >> type_of(a)(1))


@inline(.always)
def exp(x: SIMD) -> type_of(x):
    """Computes `e^x` for float32 or float16, ported from the SDK's
    `qaic_exp_sf`.

    Computes `e^x = 2^b * p(d)` with `b = round(x * log2(e))` and
    `d = x - b * ln(2)`. Returns `inf` above `ln(max)` and 0 where the result
    would be subnormal or below. Results near the subnormal range are not
    accurate.

    Args:
        x: The input vector.

    Returns:
        `e^x` for each element.
    """
    comptime assert x.dtype in (DType.float32, DType.float16)
    comptime F = type_of(x)
    comptime IT = DType.int32 if x.dtype == .float32 else DType.int16
    comptime UT = DType.uint32 if x.dtype == .float32 else DType.uint16
    comptime I = SIMD[IT, x.length]
    comptime U = SIMD[UT, x.length]
    comptime n = bit_width_of[x.dtype]()
    comptime m = FPUtils[x.dtype].mantissa_width()
    comptime e = n - m - 1
    comptime bias = FPUtils[x.dtype].exponent_bias()

    var a = x * F(1.442695)
    comptime if x.dtype == .float32:
        # Clamp to the int32 range.
        a = a.clamp(-2147483648.0, 2147483520.0)

    # b = round(a), with integer ops only.
    var bi = bitcast[IT](a)
    var neg_one = I(-1)
    var mant = (bi << I(e)) | I(Scalar[IT].min)

    var rshval = min(
        I(bias + n - 3) - ((bi >> I(m)) & I((1 << e) - 1)), I(n - 1)
    )
    var not_bigval = rshval.gt(I(0))
    rshval = not_bigval.select(rshval, rshval + I(1))
    var overflow = rshval.lt(I(0))
    mant = overflow.select(neg_one, mant)
    rshval = max(rshval, I(0))

    mant = (mant.cast[UT]() >> U(1)).cast[IT]()
    mant = mant >> rshval
    mant = _vavg(mant, not_bigval.select(I(0), mant))

    var signbit = overflow.select(neg_one, bi >> I(n - 1))
    var b = overflow.select(mant, mant + signbit) ^ signbit

    # c = float(b), with integer ops only.
    var sign = b.cast[UT]() & U(1 << (n - 1))
    var is_pos = b.gt(I(0))
    var magnitude = is_pos.select(b, (b + neg_one) ^ neg_one).cast[UT]()
    var clz = count_leading_zeros(magnitude)
    var exponent = (U(n - 1) - clz) + U(bias)
    # Clamped so the shift stays in range for saturated lanes.
    var shift = min(max(clz.cast[IT]() - I(e), I(0)), I(n - 1))
    var mantissa = (magnitude << shift.cast[UT]()) & U((1 << m) - 1)
    var c_u = mantissa | sign | (exponent << U(m))
    var c = bitcast[x.dtype](b.eq(I(0)).select(U(0), c_u))

    # ln(2) is split in two parts for precision.
    var d = x - c * F(0.69335937) + c * F(2.1219444e-4)
    var p = F(1.3981999e-3) + d * F(1.9875691e-4)
    p = F(8.333452e-3) + d * p
    p = F(4.1665796e-2) + d * p
    p = F(0.16666666) + d * p
    p = F(0.5) + d * p
    var j = F(1.0) + (d + d * d * p)

    # Multiply by 2^b by adding b to the exponent bits.
    var k = bitcast[x.dtype](bitcast[IT](j) + (b << I(m)))

    # ln(max), and -bias / log2(e): below it the exponent add underflows into
    # the sign bit.
    comptime hi = 88.72283 if x.dtype == .float32 else 11.0898
    comptime lo = -88.02969 if x.dtype == .float32 else -10.39721
    var big = x.gt(F(hi)).select(F(inf[x.dtype]()), k)
    return x.gt(F(lo)).select(big, F(0))


@inline(.always)
def _rcp_f32(x: SIMD) -> type_of(x):
    """Computes `1 / x` for positive normal float32 `x`, since HVX has no
    divide."""
    var y = bitcast[x.dtype](
        SIMD[.int32, x.length](0x7EF311C7) - bitcast[.int32](x)
    )
    comptime for _ in range(3):
        y = y * (type_of(x)(2) - x * y)
    return y


@inline(.always)
def silu(x: SIMD) -> type_of(x):
    """Computes `x * sigmoid(x)` for float32, with the divide done as a
    reciprocal and Newton steps.

    Args:
        x: The input vector.

    Returns:
        `x / (1 + e^-x)` for each element, and 0 below -80.
    """
    comptime assert x.dtype == .float32
    var y = x * _rcp_f32(type_of(x)(1) + exp(-x))
    # Below -80 the result is under 1.5e-33, and `e^-x` heads for the float32
    # overflow that the reciprocal cannot take. 0 is also the limit at -inf.
    return x.lt(type_of(x)(-80.0)).select(type_of(x)(0), y)


@inline(.always)
def _tanh_rational(x: SIMD) -> type_of(x):
    """Computes `tanh(x)` for float32 with the stdlib rational approximation,
    with the divide done as a reciprocal and Newton steps."""
    comptime assert x.dtype == .float32
    comptime F = type_of(x)
    var xc = x.clamp(-9, 9)
    var x2 = xc * xc
    var p = F(-2.76076847742355e-16)
    p = p * x2 + F(2.00018790482477e-13)
    p = p * x2 + F(-8.60467152213735e-11)
    p = p * x2 + F(5.12229709037114e-08)
    p = p * x2 + F(1.48572235717979e-05)
    p = p * x2 + F(6.37261928875436e-04)
    p = p * x2 + F(4.89352455891786e-03)
    var q = F(1.19825839466702e-06)
    q = q * x2 + F(1.18534705686654e-04)
    q = q * x2 + F(2.26843463243900e-03)
    q = q * x2 + F(4.89352518554385e-03)
    # Rounding can give results just above 1.
    return (xc * p * _rcp_f32(q)).clamp(-1, 1)


@inline(.always)
def tanh(x: SIMD) -> type_of(x):
    """Computes `tanh(x)` for float32 or float16 x 64.

    Float32 uses a rational approximation. Float16 uses a piecewise
    polynomial picked with `vlut16`, derived from QHLHub.

    Args:
        x: The input vector.

    Returns:
        `tanh(x)` for each element.
    """
    comptime if x.dtype == .float32:
        return _tanh_rational(x)
    else:
        return _tanh_lut(x)


@inline(.always)
def _round_half_even[
    dtype: DType, width: SIMDLength, //
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Rounds each float16 or float32 element to the nearest whole number,
    with ties to even.

    A value of magnitude `2^m` or more, where `m` is the mantissa width, has
    no bits left for a fraction. Adding `2^m` to a smaller magnitude therefore
    rounds the sum to a whole number, in the rounding mode of the addition,
    and subtracting `2^m` again is exact. The default mode rounds ties to
    even.

    Parameters:
        dtype: The element type, `float16` or `float32`.
        width: The number of elements.

    Args:
        x: The values to round.

    Returns:
        The rounded values, each with the sign of its input. An input that is
        already whole, infinite or NaN comes back as it is.
    """
    comptime assert (
        dtype == .float16 or dtype == .float32
    ), "_round_half_even: dtype must be float16 or float32"
    comptime whole_from = 1 << FPUtils[dtype].mantissa_width()
    comptime limit = SIMD[dtype, width](whole_from)
    var magnitude = abs(x)
    # `copysign` also gives -0 for a negative input that rounds to zero.
    var rounded = copysign((magnitude + limit) - limit, x)
    return magnitude.lt(limit).select(rounded, x)


@inline(.always)
def _round_half_even_bfloat16[
    dtype: DType, width: SIMDLength, //
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Rounds each bfloat16 element to the nearest whole number, with ties to
    even.

    HVX has no bfloat16 arithmetic, so the rounding is done in float32. A
    bfloat16 value has the bits of the high half of the float32 of the same
    value, so a shift converts it in each direction. The shift back loses
    nothing: a rounded value needs no more significant bits than its input.

    Parameters:
        dtype: The element type, `bfloat16`.
        width: The number of elements.

    Args:
        x: The values to round.

    Returns:
        The rounded values, each with the sign of its input. An input that is
        already whole, infinite or NaN comes back as it is.
    """
    comptime assert (
        dtype == .bfloat16
    ), "_round_half_even_bfloat16: dtype must be bfloat16"
    var wide = SIMD[.float32, width](from_bits=x.to_bits[.uint32]() << 16)
    var rounded = _round_half_even(wide)
    return SIMD[dtype, width](
        from_bits=(rounded.to_bits[.uint32]() >> 16).cast[.uint16]()
    )


@inline(.always)
def round(x: SIMD) -> type_of(x):
    """Rounds each element to the nearest whole number, with ties to even,
    for float16, float32 or bfloat16 of any width.

    `llvm.roundeven`, which `round` lowers to by default, is a library call
    for each element on Hexagon. The rounding here is an addition and a
    subtraction, which HVX has.

    Args:
        x: The input vector.

    Returns:
        `round(x)` for each element.
    """
    comptime match x.dtype:
        case .float16 | .float32:
            return _round_half_even(x)
        case .bfloat16:
            return _round_half_even_bfloat16(x)
        case _:
            comptime assert (
                False
            ), "round: Dragonfly supports float16, float32 and bfloat16"
