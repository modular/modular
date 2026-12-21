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

from std.math import cos, inf, isinf, isnan, nan, nextafter, pi, sin
from std.math.math import _call_libm
from std.memory import bitcast
from std.sys import simd_width_of
from std.sys.info import bit_width_of
from std.testing import TestSuite, assert_almost_equal, assert_true
from std.utils.coord import Coord

from max.algorithm.functional import elementwise
from max.gpu.host import DeviceContext, default_accelerator


def run_func[
    dtype: DType, kernel_fn: def(Scalar[dtype]) thin -> Scalar[dtype]
](
    out_prefix: String,
    val: Scalar[dtype],
    ref_: Scalar[dtype],
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    print("test trigonometric functions on gpu")

    var out = ctx.enqueue_create_buffer[dtype](1)

    def kernel(
        out_dev: Pointer[Scalar[dtype], MutAnyOrigin], lhs: Scalar[dtype]
    ):
        var result = kernel_fn(lhs)
        out_dev.unsafe_offset(0)[] = result

    ctx.enqueue_function[kernel](out, val, grid_dim=1, block_dim=1)
    with out.map_to_host() as out_host:
        assert_almost_equal(
            out_host[0],
            ref_,
            msg=String("while testing ", out_prefix, " for the dtype ", dtype),
            atol=1e-2 if dtype.is_half_float() else 1e-8,
        )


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


def _check_f64_sweep[
    is_sin: Bool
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
        comptime if is_sin:
            out_ptr.unsafe_store[width=simd_width](idx, sin(val))
        else:
            out_ptr.unsafe_store[width=simd_width](idx, cos(val))

    elementwise[pack_size](func, Coord(length), ctx)

    comptime name = "sin" if is_sin else "cos"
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


def test_trig() raises:
    def cos_fn(val: Float16) -> Float16:
        return cos(val)

    def cos_fn(val: Float32) -> Float32:
        return cos(val)

    def cos_fn(val: Float64) -> Float64:
        return cos(val)

    def sin_fn(val: Float16) -> Float16:
        return sin(val)

    def sin_fn(val: Float32) -> Float32:
        return sin(val)

    def sin_fn(val: Float64) -> Float64:
        return sin(val)

    with DeviceContext() as ctx:
        run_func[.float32, cos_fn]("cos", 10, -0.83907192945480347, ctx)
        run_func[.float16, cos_fn]("cos", 10, -0.8388671875, ctx)
        run_func[.float32, sin_fn]("sin", 10, -0.54402029514312744, ctx)
        run_func[.float16, sin_fn]("sin", 10, -0.5439453125, ctx)
        comptime if not default_accelerator().is_apple_gpu():
            run_func[.float64, cos_fn]("cos", 10, -0.8390715290764524, ctx)
            run_func[.float64, sin_fn]("sin", 10, -0.5440211108893698, ctx)


def test_trig_float64_large_angles() raises:
    comptime if not default_accelerator().is_apple_gpu():
        var sub = nextafter(0.0, 1.0)
        var inputs: List[Float64] = [
            -1.0e300,
            -1.0e100,
            -123_456_792.0,
            -100_000_000.0,
            -1_572_864.0,
            -8192.0,
            -1024.0,
            -2.0 * pi,
            -pi / 2.0,
            -sub,
            -0.0,
            0.0,
            sub,
            pi / 2.0,
            2.0 * pi,
            1024.0,
            8192.0,
            1_572_864.0,
            100_000_000.0,
            123_456_792.0,
            1.0e100,
            1.0e300,
            -inf[.float64](),
            inf[.float64](),
            nan[.float64](),
        ]
        for i in range(512):
            inputs.append(-100.0 + 200.0 * Float64(i) / 511.0)
        with DeviceContext() as ctx:
            _check_f64_sweep[True](ctx, inputs, max_ulp=1)
            _check_f64_sweep[False](ctx, inputs, max_ulp=1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
