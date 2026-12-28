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

from std.math import exp2, inf, isfinite, isnan, nan, nextafter, pi, tan
from std.sys import CompilationTarget
from std.utils.numerics import FPUtils

from test_utils.math import inputs_across_magnitudes, libm_call_f64, ulp_diff
from std.testing import assert_equal, assert_true, TestSuite

# The bounds below cover the generic CPU implementation.

# The sweeps use the host's float64 libm result rounded to the test dtype.
# The extra precision usually gives the correctly rounded result for narrower
# types, but rounding near a midpoint can still go the other way. For float64
# the bounds allow for error in both implementations.
comptime tan_reference = libm_call_f64["tan"]
comptime num_dense = 20000
comptime dense_bound = 100.0
comptime num_half_pi_multiples = 2000
comptime num_huge = 8000
comptime two_pow_neg53 = 1.0 / 9007199254740992.0


def _check_known_values[
    dtype: DType
](
    inputs: List[Scalar[dtype]], expected: List[Scalar[dtype]], ulp_bound: Int
) raises where dtype.is_floating_point():
    var worst_ulp_error = 0
    for i in range(len(inputs)):
        var ulp_error = ulp_diff(tan(inputs[i]), expected[i])
        assert_true(
            ulp_error <= ulp_bound,
            String(t"tan({inputs[i]}) is {ulp_error} ulp from exact"),
        )
        worst_ulp_error = max(worst_ulp_error, ulp_error)
    print(t"tan {dtype} vs correctly rounded max ulp = {worst_ulp_error}")


def _check_sweep[
    dtype: DType
](
    name: String, inputs: List[Scalar[dtype]], ulp_bound: Int
) raises where dtype.is_floating_point():
    var worst_ulp_error = 0
    var worst_input = Scalar[dtype](0)
    var num_nonfinite = 0
    for i in range(0, len(inputs) - 3, 4):
        # Vector lanes on both sides of the Cody-Waite / Payne-Hanek switch
        # share a vector, so check the vector result and each scalar result.
        var x = SIMD[dtype, 4](
            inputs[i], inputs[i + 1], inputs[i + 2], inputs[i + 3]
        )
        if not isfinite(x).reduce_and():
            num_nonfinite += 1
        var vector_result = tan(x)
        for j in range(4):
            var expected = tan_reference(x[j])
            var ulp_error = max(
                ulp_diff(vector_result[j], expected),
                ulp_diff(tan(x[j]), expected),
            )
            if ulp_error > worst_ulp_error:
                worst_ulp_error = ulp_error
                worst_input = x[j]
    print(
        t"tan {dtype} {name} vs libm float64 max ulp = {worst_ulp_error} at"
        t" {worst_input}"
    )
    assert_true(
        worst_ulp_error <= ulp_bound,
        String(
            t"tan({worst_input}) is {worst_ulp_error} ulp from libm ({name})"
        ),
    )
    # tan and libm both return NaN for an infinite input, which would pass
    # as a match.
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
    _check_sweep(String(t"[{-dense_bound}, {dense_bound}]"), dense, ulp_bound)

    var near_poles = List[Scalar[dtype]]()
    var up = Scalar[dtype].max_finite
    for k in range(1, num_half_pi_multiples + 1):
        var c = Scalar[dtype](Float64(k) * (pi / 2))
        near_poles.append(c)
        near_poles.append(nextafter(c, -up))
        near_poles.append(nextafter(c, up))
        near_poles.append(-c)
    _check_sweep("near k*pi/2", near_poles, ulp_bound)

    var huge = List[Scalar[dtype]]()
    var max_exp = 127.9 if dtype == .float32 else 1023.9
    var state: UInt64 = 7
    for _ in range(num_huge):
        state = state * 6364136223846793005 + 1442695040888963407
        var u = Float64(state >> 11) * two_pow_neg53
        # exp2 overflows for an exponent of 1023.5 or more.
        var mag = Scalar[dtype](2.0 * exp2(2.0 + (max_exp - 3.0) * u))
        huge.append(mag if (state >> 7) & 1 == 0 else -mag)
    _check_sweep("huge", huge, ulp_bound)

    # From the subnormals to the largest finite values.
    comptime bias = FPUtils[dtype].exponent_bias()
    comptime per_power_of_two = 16 if dtype == .float32 else 4
    _check_sweep(
        "every magnitude",
        inputs_across_magnitudes[dtype](-bias, bias, per_power_of_two),
        ulp_bound,
    )


def _check_simd_matches_scalar[
    dtype: DType
]() raises where dtype.is_floating_point():
    # Each vector mixes lanes that take the Cody-Waite and the Payne-Hanek
    # range reduction.
    var vectors = [
        SIMD[dtype, 4](0.5, 2.2272157892193393e21, -1.5707963267948966, 100.0),
        SIMD[dtype, 4](-960366.8100446416, 1e-10, 3.593053805778685e33, 4.0),
        SIMD[dtype, 4](-1.7742597946605568e16, 600297408.0, -24.5, 8016639.0),
    ]
    for x in vectors:
        var vector_result = tan(x)
        for i in range(4):
            assert_equal(vector_result[i], tan(x[i]), String(t"tan({x[i]})"))


def test_tan_float32_known_values() raises:
    # Each result is correctly rounded. The inputs spread over the dense
    # range, multiples of pi/2 and the full exponent range.
    var inputs: List[Float32] = [
        -3992.179,  # Once had more than 1.5 ulp of error.
        -1541.7366943359375,  # Once had more than 1.5 ulp of error.
        -5.193172931671143,  # Once had more than 1.5 ulp of error.
        24.580339431762695,
        48.357398986816406,
        59.03871154785156,
        88.49005889892578,
        47.979713439941406,
        84.46499633789062,
        -94.1989517211914,
        -6.875469207763672,
        88.67134094238281,
        29.794910430908203,
        80.18009948730469,
        -77.35881042480469,
        1.5707963705062866,
        -1.5707963705062866,
        3.1415927410125732,
        -3.1415927410125732,
        4.71238899230957,
        -4.71238899230957,
        15.707962989807129,
        -15.707962989807129,
        157.0796356201172,
        -157.0796356201172,
        1570.79638671875,
        -1570.79638671875,
        3.593053805778685e33,
        2.2272157892193393e21,
        -24.898075103759766,
        -1.7742597946605568e16,
        -2.272142877961267e35,
        8016639.0,
        -1319948.875,
        464311.71875,
        -2.8950492854759483e37,
        -600297408.0,
        1907.7213134765625,
    ]
    var expected: List[Float32] = [
        0.999819,
        0.99980086,
        1.9171497,
        -0.6164147207149244,
        2.8515417642609635,
        -0.76265126131732,
        0.5798407186257248,
        1.151792001879568,
        -0.3741272601543554,
        0.04886672808332359,
        -0.6728685015431658,
        0.8538875149264434,
        19.895730709297577,
        -14.368048472168038,
        2.4342157169747596,
        -22877332.42885646,
        22877332.42885646,
        8.742278000372508e-08,
        -8.742278000372508e-08,
        -83858283.00668408,
        83858283.00668408,
        -2.7814183728607036e-07,
        2.7814183728607036e-07,
        2.940627525585344e-06,
        -2.940627525585344e-06,
        5.9923853452494896e-05,
        -5.9923853452494896e-05,
        -17.220598462135435,
        1.1941920285355052,
        0.23907071791573364,
        -4.37527126837597,
        -1.3644325015370085,
        6.0274370094121315,
        0.8477454287981488,
        0.032524157478649854,
        0.505377602935248,
        2.599281231677147,
        0.9785802364349365,
    ]
    _check_known_values(inputs, expected, ulp_bound=1)


def test_tan_float64_known_values() raises:
    # Each result is correctly rounded.
    var inputs: List[Float64] = [
        1.3745834964292172e291,  # Once had more than 1.5 ulp of error.
        7.386753707202125,  # Once had more than 1.5 ulp of error.
        -960366.8100446416,  # Once had 1.494 ulp of error.
        960366.8100446416,  # Once had 1.494 ulp of error.
        -99.83999199959997,
        -3.0049329364669744e152,
        -56.903766155053546,
        96.48422176518505,
        74.48155308736037,
        -42.1389664506147,
        92.2955977900167,
        7.844693774162124,
        35.56609545011847,
        -59.04409709324143,
        88.19520021759982,
        38.12838822138164,
        93.31286246343907,
        78.74833551529571,
        1.5707963267948966,
        -1.5707963267948966,
        3.141592653589793,
        -3.141592653589793,
        4.71238898038469,
        -4.71238898038469,
        15.707963267948966,
        -15.707963267948966,
        157.07963267948966,
        -157.07963267948966,
        1570.7963267948967,
        -1570.7963267948967,
        34047032.74514626,
        8.034486851756135e51,
        -9.509917253533272e81,
        3.290240749653878e93,
        -1.148810747970704e184,
        1.5603068473104005e21,
        2.8269032253368798e252,
        8.470043124657052e214,
        -6.19237338839139e148,
        -2.634525703167884e18,
        9.614357245693173e218,
        3.220616911755962e196,  # Apple's libm is over 2 ulp from exact here.
    ]
    var expected: List[Float64] = [
        1.9923528895765197,
        1.9822256111149423,
        -0.9999999999096455,
        0.9999999999096455,
        0.8269730656298917,
        -1.3654261010554134,
        -0.37081704737656795,
        -1.2735748936979772,
        -1.304231666016098,
        -3.577964104191514,
        2.4936404005589696,
        107.66433443838628,
        1.5871843149184384,
        0.754168044791791,
        0.23478258846478495,
        0.45774549050021635,
        -1.3547231402843223,
        0.21159483385641853,
        1.633123935319537e16,
        -1.633123935319537e16,
        -1.2246467991473532e-16,
        1.2246467991473532e-16,
        5443746451065123.0,
        -5443746451065123.0,
        -6.123233995736766e-16,
        6.123233995736766e-16,
        9.82193361864236e-16,
        -9.82193361864236e-16,
        6.666535247945037e-14,
        -6.666535247945037e-14,
        0.38868975194525696,
        -0.5098829404068315,
        -1.19390283139637,
        -0.7654524057585489,
        0.5640005779445127,
        0.17429582615396438,
        -0.5110688225219037,
        -4.422809497415507,
        10.8243303193624,
        0.8897804755781987,
        -0.7937810083409339,
        -0.9702627857856007,
    ]
    _check_known_values(inputs, expected, ulp_bound=1)


def test_tan_simd_matches_scalar() raises:
    _check_simd_matches_scalar[.float32]()
    _check_simd_matches_scalar[.float64]()


def test_tan_float32_sweep() raises:
    _check_sweeps[.float32](ulp_bound=1)


def test_tan_float64_sweep() raises:
    _check_sweeps[.float64](ulp_bound=1)


def test_tan_half_overflow() raises:
    assert_equal(tan(Float16(177.5)), -inf[.float16]())
    assert_equal(tan(Float16(-177.5)), inf[.float16]())


def _check_special_values[
    dtype: DType
]() raises where dtype.is_floating_point():
    assert_true(isnan(tan(inf[dtype]())))
    assert_true(isnan(tan(-inf[dtype]())))
    assert_true(isnan(tan(nan[dtype]())))
    assert_equal(String(tan(Scalar[dtype](0))), String(Scalar[dtype](0)))
    assert_equal(
        String(tan(-Scalar[dtype](0))),
        String(-Scalar[dtype](0)),
        "tan(-0) must be -0",
    )


def test_tan_special_values() raises:
    _check_special_values[.float16]()
    _check_special_values[.bfloat16]()
    _check_special_values[.float32]()
    _check_special_values[.float64]()


def main() raises:
    var suite = TestSuite.discover_tests[__functions_in_module()]()
    comptime if not CompilationTarget.is_linux():
        # This sweep uses the host libm as the reference, and only glibc's
        # float64 tan is accurate enough for the 1-ulp bound.
        suite.skip[test_tan_float64_sweep]()
    suite^.run()
