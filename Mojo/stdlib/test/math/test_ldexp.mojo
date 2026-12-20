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

from std.math import copysign, frexp, inf, isnan, ldexp, nan
from std.ffi import external_call

from std.testing import TestSuite
from std.testing import assert_almost_equal, assert_equal, assert_true


def test_ldexp() raises:
    assert_equal(ldexp(Float32(1.5), 4), 24)
    assert_equal(ldexp(Float64(1.5), Int32(4)), 24)


def test_ldexp_vector() raises:
    assert_equal(
        ldexp(SIMD[.float32, 4](1.5), SIMD[.int32, 4](4)),
        SIMD[.float32, 4](24),
    )
    assert_equal(
        ldexp(SIMD[.float64, 4](1.5), SIMD[.int32, 4](4)),
        SIMD[.float64, 4](24),
    )
    assert_equal(
        ldexp(SIMD[.float32, 32](1.5), SIMD[.int32, 32](4)),
        SIMD[.float32, 32](24),
    )
    assert_equal(
        ldexp(SIMD[.float64, 32](1.5), SIMD[.int32, 32](4)),
        SIMD[.float64, 32](24),
    )


def test_ldexp_subnormal() raises:
    # Results that are subnormal, or that come from a subnormal `x`.
    assert_equal(ldexp(Float64(1.0), -1022), Float64(2.2250738585072014e-308))
    assert_equal(ldexp(Float64(1.0), -1023), Float64(1.1125369292536007e-308))
    assert_equal(ldexp(Float64(1.0), -1030), Float64(8.691694759794e-311))
    assert_equal(ldexp(Float64(1.0), -1074), Float64(5e-324))
    assert_equal(ldexp(Float64(4e-320), 1060), Float64(0.494140625))
    assert_equal(ldexp(Float64(5e-324), 2097), Float64(8.98846567431158e307))
    # Two steps down, then a normal result.
    assert_equal(ldexp(Float64(2.0) ** 1000, -2000), Float64(2.0) ** -1000)
    assert_equal(ldexp(Float32(1.0), -127), Float32(5.877472e-39))
    assert_equal(ldexp(Float32(1.0), -140), Float32(7.174648e-43))
    assert_equal(ldexp(Float32(1.0), -149), Float32(1e-45))
    assert_equal(
        ldexp(BFloat16(1.0), -130),
        BFloat16(7.346839692639297e-40),
    )
    assert_equal(ldexp(Float16(1.0), -24), Float16(5.960464477539063e-08))
    assert_equal(ldexp(Float16(5.960464477539063e-08), 39), Float16(32768))
    # Rounding at the smallest subnormal: a tie goes to even, once.
    assert_equal(ldexp(Float64(1.0), -1075), 0)
    assert_equal(ldexp(Float64(1.5), -1075), Float64(5e-324))
    assert_equal(ldexp(Float64(3.0), -1075), Float64(1e-323))
    assert_equal(
        ldexp(SIMD[.float64, 4](1.0), SIMD[.int32, 4](0, -1023, 1023, -1074)),
        SIMD[.float64, 4](
            1.0, 1.1125369292536007e-308, 8.98846567431158e307, 5e-324
        ),
    )


def test_ldexp_out_of_range() raises:
    assert_equal(ldexp(Float64(1.0), 1024), inf[.float64]())
    assert_equal(ldexp(Float64(-1.0), 5000), -inf[.float64]())
    assert_equal(ldexp(Float64(1.0), -1076), 0)
    assert_equal(ldexp(Float64(1.0), Int32.min), 0)
    assert_equal(ldexp(Float64(1.0), Int32.max), inf[.float64]())
    assert_equal(ldexp(Float32(1.0), 128), inf[.float32]())
    assert_equal(ldexp(Float32(1.0), -151), 0)
    assert_equal(ldexp(Float16(1.0), 16), inf[.float16]())
    assert_equal(ldexp(Float16(1.0), -26), 0)
    assert_equal(ldexp(inf[.float64](), -2000), inf[.float64]())
    assert_equal(ldexp(Float64(0.0), 2000), 0)
    assert_true(isnan(ldexp(nan[.float64](), 3)))
    assert_true(isnan(ldexp(nan[.float32](), -300)))
    # Underflow keeps the sign.
    var neg_zero = ldexp(Float64(-1.0), -1100)
    assert_equal(neg_zero, 0)
    assert_equal(copysign(Float64(1.0), neg_zero), -1)
    # Before the fix, these wrapped around to small or negative values.
    assert_equal(ldexp(Float64(1.0), 1025), inf[.float64]())
    assert_equal(ldexp(Float32(1.0), 200), inf[.float32]())


def test_ldexp_wide_float32() raises:
    # Wide enough for the AVX-512 `scalef` path where it exists.
    var exps: List[Int32] = [-127, -140, -149, -151, 128, 1000]
    var want: List[Float32] = [
        5.877472e-39,
        7.174648e-43,
        1e-45,
        0,
        inf[.float32](),
        inf[.float32](),
    ]
    var e = SIMD[.int32, 16](0)
    for i in range(len(exps)):
        e[i] = exps[i]
    var got = ldexp(SIMD[.float32, 16](1.0), e)
    for i in range(16):
        var expected = want[i] if i < len(want) else Float32(1.0)
        assert_equal(got[i], expected, msg=String(t"lane {i}"))


def test_ldexp_subnormal_matches_libm() raises:
    var x = Float64(0.7853981633974483)
    for e in range(-1080, -1015):
        var exp = Int32(e)
        assert_equal(
            ldexp(x, exp),
            external_call["ldexp", Float64](x, exp),
            msg=String(t"exp={exp}"),
        )
        assert_equal(
            ldexp(x.cast[.float32](), exp + 925),
            external_call["ldexpf", Float32](x.cast[.float32](), exp + 925),
            msg=String(t"exp={exp + 925}"),
        )


def test_ldexp_subnormal_x_matches_libm() raises:
    # Subnormal x scaled up into the normal range.
    var x = Float64(1.2345e-315)
    for e in range(0, 1100, 7):
        var exp = Int32(e)
        assert_equal(
            ldexp(x, exp),
            external_call["ldexp", Float64](x, exp),
            msg=String(t"exp={exp}"),
        )


def ldexp_libm[
    dtype: DType, simd_width: SIMDLength
](arg: SIMD[dtype, simd_width], e: SIMD[.int32, simd_width]) -> SIMD[
    dtype, simd_width
]:
    var res = SIMD[dtype, simd_width]()

    for i in range(simd_width):
        res[i] = external_call["ldexpf", Scalar[dtype]](arg, e)
    return res


def test_ldexp_extensive_float32() raises:
    var i = -1e3
    while i < 1e3:
        var out = frexp(i.cast[.float32]())
        var frac = out[0]
        var exp = out[1].cast[.int32]()
        assert_almost_equal(
            ldexp(frac, exp),
            ldexp_libm(frac, exp),
            msg=String(
                "unmatched results for frac=",
                frac,
                " and exp=",
                exp,
                " at index ",
                i,
            ),
        )
        i += 1007


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
