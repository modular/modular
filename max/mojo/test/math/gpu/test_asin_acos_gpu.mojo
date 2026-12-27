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

from std.math import acos, asin, exp2, inf, isinf, isnan, nan, nextafter
from std.math.math import _call_libm
from std.memory import bitcast
from std.sys import simd_width_of
from std.sys.info import bit_width_of
from std.testing import TestSuite, assert_true
from std.utils.coord import Coord

from max.algorithm.functional import elementwise
from max.gpu.host import DeviceContext, default_accelerator


def _ulp_distance(a: Float64, b: Float64) -> Int:
    comptime sign = UInt64(1 << (bit_width_of[DType.float64]() - 1))
    var ua = bitcast[.uint64](a)
    var ub = bitcast[.uint64](b)
    if ua == ub or (isnan(a) and isnan(b)):
        return 0
    if isnan(a) or isnan(b) or isinf(a) or isinf(b):
        return Int.max
    var ma = Int(ua & ~sign)
    var mb = Int(ub & ~sign)
    if (ua & sign) != (ub & sign) and ma != 0 and mb != 0:
        return Int.max
    return abs(ma - mb)


def _check_gpu[
    is_asin: Bool
](ctx: DeviceContext, inputs: List[Float64], max_ulp: Int) raises:
    comptime pack_size = simd_width_of[DType.float64, target=ctx.target]()
    var length = len(inputs)

    var in_device = ctx.enqueue_create_buffer[DType.float64](length)
    var out_device = ctx.enqueue_create_buffer[DType.float64](length)
    with in_device.map_to_host() as in_host:
        for i in range(length):
            in_host[i] = inputs[i]

    var in_ptr = in_device.unsafe_ptr()
    var out_ptr = out_device.unsafe_ptr()

    @inline(.always)
    def func[
        simd_width: Int, alignment: Int = 1
    ](idx0: Coord) {var out_ptr, var in_ptr}:
        var idx = Int(idx0[0])
        var val = in_ptr.unsafe_load[width=simd_width](idx)
        comptime if is_asin:
            out_ptr.unsafe_store[width=simd_width](idx, asin(val))
        else:
            out_ptr.unsafe_store[width=simd_width](idx, acos(val))

    elementwise[pack_size](func, Coord(length), ctx)

    comptime name = "asin" if is_asin else "acos"
    var worst_gpu = 0
    with out_device.map_to_host() as out_host:
        for i in range(length):
            var x = inputs[i]
            var expected = _call_libm[name](x)
            var got = out_host[i]
            var d = _ulp_distance(got, expected)
            worst_gpu = max(worst_gpu, d)
            assert_true(
                d <= max_ulp,
                String(
                    t"{name}[float64]({x}): gpu={got} libm={expected} ulp={d}"
                ),
            )
            if expected == 0.0:
                assert_true(
                    bitcast[.uint64](got) == bitcast[.uint64](expected),
                    String(t"{name}({x}) lost the sign of zero"),
                )
    print(name, "float64 max ulp vs libm gpu:", worst_gpu)


def _build_inputs() -> List[Float64]:
    var inputs = List[Float64]()
    comptime num_dense = 4096
    for i in range(num_dense):
        inputs.append(-1.0 + 2.0 * Float64(i) / Float64(num_dense - 1))

    for s in [-1.0, 1.0]:
        var half = s * 0.5
        inputs.append(half)
        inputs.append(nextafter(half, -s * inf[.float64]()))
        inputs.append(nextafter(half, s * inf[.float64]()))
        var near_half = s * 0.5009
        inputs.append(near_half)
        inputs.append(nextafter(near_half, -s * inf[.float64]()))
        inputs.append(nextafter(near_half, s * inf[.float64]()))
        for k in range(1, 53):
            var v = s * (1.0 - exp2(Float64(-k)))
            inputs.append(v)
            inputs.append(nextafter(v, 0.0))

    var sub = nextafter(0.0, 1.0)
    for x in [
        -0.0,
        0.0,
        sub,
        -sub,
        -1.0,
        1.0,
        -1.0001,
        1.0001,
        -inf[.float64](),
        inf[.float64](),
        nan[.float64](),
    ]:
        inputs.append(x)
    return inputs^


def test_asin_acos_float64_gpu() raises:
    comptime if not default_accelerator().is_apple_gpu():
        var inputs = _build_inputs()
        with DeviceContext() as ctx:
            _check_gpu[True](ctx, inputs, max_ulp=1)
            _check_gpu[False](ctx, inputs, max_ulp=1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
