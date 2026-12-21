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
"""Checks the error of `qaic_max.hvx_math` on device over the whole input
domain, and reports cycles per vector on one HVX thread."""

from std.math import exp, tanh
from std.testing import TestSuite, assert_true
from std.utils import StaticTuple
from std.utils.numerics import inf, isnan, nan

from max.gpu.host import DeviceContext

from qaic_max import (
    NPUExecutionConfiguration,
    hvx_math,
)

from builtin_kernels.qaic.utils import read_cycle_counter

comptime EXP: Int = 0
comptime TANH: Int = 1
comptime SILU: Int = 2

comptime N_VEC: Int = 512
comptime CHAINS: Int = 8
comptime SHORT_REPS: Int = 256
comptime LONG_REPS: Int = 1024
comptime LAUNCHES: Int = 5


@inline(.always)
def _eval[op: Int](x: SIMD) -> type_of(x):
    comptime if op == EXP:
        return hvx_math.exp(x)
    elif op == SILU:
        return hvx_math.silu(x)
    return hvx_math.tanh(x)


def _name[op: Int]() -> StaticString:
    comptime if op == EXP:
        return "exp"
    elif op == SILU:
        return "silu"
    return "tanh"


def sweep_kernel[
    op: Int, dtype: DType, width: Int
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    for v in range(N_VEC):
        var x = input.unsafe_load[width=width](v * width)
        output.unsafe_store[width=width](v * width, _eval[op](x))


@no_inline
@__llvm_metadata(`llvm.hexagon_hvx`)
def _timed_loop[
    op: Int, dtype: DType, width: Int, reps: Int
](input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]) -> SIMD[dtype, width]:
    # `step` is 0 at run time; it keeps the call from being hoisted out.
    var step = input.unsafe_load[width=width](CHAINS * width)
    var x = StaticTuple[SIMD[dtype, width], CHAINS](fill=step)
    var acc = StaticTuple[SIMD[dtype, width], CHAINS](fill=step)
    comptime for k in range(CHAINS):
        x[k] = input.unsafe_load[width=width](k * width)
    for _ in range(reps):
        comptime for k in range(CHAINS):
            x[k] = x[k] + step
            acc[k] = acc[k] + _eval[op](x[k])
    var total = acc[0]
    comptime for k in range(1, CHAINS):
        total = total + acc[k]
    return total


def perf_kernel[
    op: Int, dtype: DType, width: Int
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    sink: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    cycles: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    var t0 = read_cycle_counter()
    var a = _timed_loop[op, dtype, width, SHORT_REPS](input)
    var t1 = read_cycle_counter()
    var b = _timed_loop[op, dtype, width, LONG_REPS](input)
    var t2 = read_cycle_counter()
    sink.unsafe_store[width=width](0, a + b)
    cycles.unsafe_offset(0)[] = t1 - t0
    cycles.unsafe_offset(1)[] = t2 - t1


@fieldwise_init
struct Errors(Copyable, Writable):
    """Error over the sweep.

    `max_rel` is over normal results. `max_abs` is over subnormal results for
    `exp`, in units of the smallest subnormal, and over all results for
    `tanh` and `silu`. `bad` counts wrong overflow or underflow for `exp`,
    results outside [-1, 1] for `tanh`, and nonzero results below -80 for
    `silu`.
    """

    var max_rel: Float64
    var max_abs: Float64
    var bad: Int
    var nan: Int

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "max rel = ",
            self.max_rel,
            ", max abs = ",
            self.max_abs,
            ", bad = ",
            self.bad,
            ", nan = ",
            self.nan,
        )


def _score[
    op: Int, dtype: DType
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    got: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    n: Int,
) -> Errors:
    comptime min_normal = 1.1754943508222875e-38 if dtype == .float32 else 6.103515625e-05
    comptime min_sub = 1.401298464324817e-45 if dtype == .float32 else 5.960464477539063e-08
    comptime max_val = 3.4028234663852886e38 if dtype == .float32 else 65504.0
    var e = Errors(0, 0, 0, 0)
    for i in range(n):
        var x = Float64(input.unsafe_offset(i)[])
        var g = Float64(got.unsafe_offset(i)[])
        if g != g:
            e.nan += 1
            continue
        comptime if op == TANH:
            var want = tanh(x)
            e.max_abs = max(e.max_abs, abs(g - want))
            if abs(want) >= min_normal:
                e.max_rel = max(e.max_rel, abs(g / want - 1))
            if abs(g) > 1:
                e.bad += 1
        elif op == SILU:
            if x < -80:
                if g != 0:
                    e.bad += 1
                continue
            var want = x / (1 + exp(-x))
            e.max_abs = max(e.max_abs, abs(g - want))
            if abs(want) >= min_normal:
                e.max_rel = max(e.max_rel, abs(g / want - 1))
        else:
            var want = exp(x)
            if want > max_val:
                # Past half an ulp of the max, the result rounds to inf.
                if want > max_val * 1.0001 and g != inf[.float64]():
                    e.bad += 1
            elif want >= min_normal:
                e.max_rel = max(e.max_rel, abs(g / want - 1))
            elif want >= min_sub / 2:
                # Flushing to 0 is allowed here.
                if g != 0:
                    e.max_abs = max(e.max_abs, abs(g - want) / min_sub)
                if g < 0:
                    e.bad += 1
            elif g != 0:
                e.bad += 1
    return e^


def _accuracy[
    op: Int, dtype: DType, width: Int
](lo: Float64, hi: Float64, rel_bound: Float64, abs_bound: Float64) raises:
    comptime n = N_VEC * width
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[dtype](n)
    var out_dev = ctx.enqueue_create_buffer[dtype](n)
    var in_host = List(
        length=n,
        fill_with=lambda (i: Int) {lo, hi} -> Scalar[dtype]: Scalar[dtype](
            lo + (hi - lo) * Float64(i) / Float64(n - 1)
        ),
    )
    var out_host = List(length=n, fill=Scalar[dtype](0))
    ctx.enqueue_copy(in_dev, in_host)
    var func = ctx.compile_function[sweep_kernel[op, dtype, width]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    var e = _score[op, dtype](in_host.unsafe_ptr(), out_host.unsafe_ptr(), n)
    print(_name[op](), dtype, e)

    assert_true(e.nan == 0 and e.bad == 0)
    assert_true(e.max_rel <= rel_bound)
    assert_true(e.max_abs <= abs_bound)


def _cycles[op: Int, dtype: DType, width: Int]() raises -> Float64:
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[dtype]((CHAINS + 1) * width)
    var sink_dev = ctx.enqueue_create_buffer[dtype](width)
    var cyc_dev = ctx.enqueue_create_buffer[.uint64](2)
    var in_host = List(length=(CHAINS + 1) * width, fill=Scalar[dtype](0))
    var cyc_host = List(length=2, fill=UInt64(0))
    for i in range(CHAINS * width):
        in_host[i] = Scalar[dtype](-4.0 + Float64(i % 97) / 16)
    ctx.enqueue_copy(in_dev, in_host)
    var func = ctx.compile_function[perf_kernel[op, dtype, width]]()
    var best = Float64.max
    for _ in range(LAUNCHES):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_threads=1),
            func,
            in_dev,
            sink_dev,
            cyc_dev,
        )
        ctx.enqueue_copy(cyc_host, cyc_dev)
        ctx.synchronize()
        var slope = Float64(Int(cyc_host[1]) - Int(cyc_host[0])) / Float64(
            (LONG_REPS - SHORT_REPS) * CHAINS
        )
        best = min(best, slope)
    # This list's last use is an async copy; keep it alive past the sync.
    _ = in_host^
    return best


def _perf[op: Int, dtype: DType, width: Int]() raises:
    print(
        _name[op](),
        dtype,
        "cycles per vector:",
        _cycles[op, dtype, width](),
    )


# The `exp` abs bound is for subnormal results, which are not accurate: the
# error is up to about half the smallest normal.
def test_exp_accuracy_f32() raises:
    _accuracy[EXP, .float32, 32](-104.0, 89.5, 2e-6, 4.2e6)


def test_exp_accuracy_f16() raises:
    _accuracy[EXP, .float16, 64](-18.0, 12.0, 5e-3, 520)


def test_tanh_accuracy_f32() raises:
    _accuracy[TANH, .float32, 32](-12.0, 12.0, 1e-6, 1e-6)


def test_tanh_accuracy_f16() raises:
    _accuracy[TANH, .float16, 64](-8.0, 8.0, 1e-3, 4e-4)


# The abs bound is for results near 200, where `silu(x)` is `x`.
def test_silu_accuracy_f32() raises:
    _accuracy[SILU, .float32, 32](-200.0, 200.0, 4e-6, 1e-3)


def test_silu_special_values() raises:
    """`silu` keeps NaN and +inf, is 0 below -80 and at -inf, and is `x` at
    100."""
    comptime n = N_VEC * 32
    var specials: List[Float32] = [
        nan[.float32](),
        -inf[.float32](),
        inf[.float32](),
        -100.0,
        -80.5,
        0.0,
        -0.0,
        100.0,
    ]
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float32](n)
    var out_dev = ctx.enqueue_create_buffer[.float32](n)
    var in_host = List(
        length=n,
        fill_with=lambda (i: Int) {imm specials} -> Float32: specials[
            i % len(specials)
        ],
    )
    var out_host = List(length=n, fill=Float32(0))
    ctx.enqueue_copy(in_dev, in_host)
    var func = ctx.compile_function[sweep_kernel[SILU, .float32, 32]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()
    var wrong = 0
    for i in range(n):
        var g = out_host[i]
        var k = i % len(specials)
        var ok: Bool
        if k == 0:
            ok = isnan(g)
        elif k == 2:
            ok = g == inf[.float32]()
        elif k == 7:
            ok = abs(g - 100.0) <= 1e-4
        else:
            ok = g == 0
        if not ok:
            wrong += 1
            if wrong <= 8:
                print("silu(", in_host[i], ") =", g)
    assert_true(wrong == 0)


def exp_per_register_kernel[
    dtype: DType, width: Int
](
    input: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    std_out: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    hvx_out: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
) where dtype.is_floating_point():
    """`std.math.exp` on two HVX registers, and `hvx_math.exp` on each."""
    comptime half = width // 2
    for v in range(N_VEC):
        var x = input.unsafe_load[width=width](v * width)
        std_out.unsafe_store(v * width, exp(x))
        var lo = hvx_math.exp(x.slice[half]())
        var hi = hvx_math.exp(x.slice[half, offset=half]())
        hvx_out.unsafe_store(v * width, lo.join(hi))


def _exp_per_register[
    dtype: DType, width: Int
](lo: Float64, hi: Float64) raises where dtype.is_floating_point():
    """`std.math.exp` wider than one register must take the HVX `exp` on each
    register; `llvm.exp`, which would run per element, rounds differently."""
    comptime n = N_VEC * width
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[dtype](n)
    var std_dev = ctx.enqueue_create_buffer[dtype](n)
    var hvx_dev = ctx.enqueue_create_buffer[dtype](n)
    var in_host = List(
        length=n,
        fill_with=lambda (i: Int) {lo, hi} -> Scalar[dtype]: Scalar[dtype](
            lo + (hi - lo) * Float64(i) / Float64(n - 1)
        ),
    )
    var std_host = List(length=n, fill=Scalar[dtype](0))
    var hvx_host = List(length=n, fill=Scalar[dtype](0))
    ctx.enqueue_copy(in_dev, in_host)
    var func = ctx.compile_function[exp_per_register_kernel[dtype, width]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        std_dev.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        hvx_dev.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    ctx.enqueue_copy(std_host, std_dev)
    ctx.enqueue_copy(hvx_host, hvx_dev)
    ctx.synchronize()
    _ = in_dev^
    var differ = 0
    for i in range(n):
        if std_host[i] != hvx_host[i]:
            differ += 1
    print("exp", dtype, "width", width, "lanes off the HVX exp:", differ)
    # This list's last use is an async copy; keep it alive past the sync.
    _ = in_host^
    assert_true(differ == 0)


def test_exp_per_register_f32() raises:
    _exp_per_register[.float32, 64](-80.0, 80.0)


def test_exp_per_register_f16() raises:
    _exp_per_register[.float16, 128](-10.0, 10.0)


def test_exp_perf_f32() raises:
    _perf[EXP, .float32, 32]()


def test_exp_perf_f16() raises:
    _perf[EXP, .float16, 64]()


def test_tanh_perf_f32() raises:
    _perf[TANH, .float32, 32]()


def test_tanh_perf_f16() raises:
    _perf[TANH, .float16, 64]()


def test_silu_perf_f32() raises:
    _perf[SILU, .float32, 32]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
