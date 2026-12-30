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
"""Test various basic math support.

To run (requires QAIC hardware):
    mojo test_qaic_math.mojo
"""

from std.math import exp, pow, tanh
from std.testing import TestSuite, assert_almost_equal, assert_equal

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_work_range


comptime N: Int = 256


# ===-----------------------------------------------------------------------===#
# pow
# ===-----------------------------------------------------------------------===#


def pow_kernel(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Vector pow(x, 3)."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        output.unsafe_offset(i)[] = pow(input.unsafe_offset(i)[], 3)


def test_pow() raises:
    """Test pow(x, 3) over inputs in [-1, 1)."""
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var in_host = List(
        length=N,
        fill_with=lambda (i: Int) -> Float32: (
            (Float32(i) - Float32(N) / 2.0) / Float32(N) * 2.0
        ),
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[pow_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        assert_almost_equal(
            out_host[i],
            pow(in_host[i], 3),
            atol=1e-4,
        )


# ===-----------------------------------------------------------------------===#
# exp
# ===-----------------------------------------------------------------------===#


def exp_kernel(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Vector exp using SIMD width-32 loads/stores for HVX vectorization."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end, 32):
        output.unsafe_store[width=32](i, exp(input.unsafe_load[width=32](i)))


def test_exp() raises:
    """SIMD-vectorized exp with HVX width-32 loads/stores."""
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var in_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i) / Float32(N)
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[exp_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        assert_almost_equal(out_host[i], exp(in_host[i]), atol=1e-4)


def exp_f16_hvx_kernel(
    input: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """HVX-vectorized exp using SIMD[float16, 64]: hits hvx_math.exp."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end, 64):
        output.unsafe_store[width=64](i, exp(input.unsafe_load[width=64](i)))


def test_exp_f16_hvx() raises:
    """SIMD[float16, 64] exp: exercises the hvx_math.exp HVX path."""
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float16](N)
    var out_dev = ctx.enqueue_create_buffer[.float16](N)

    # Spread inputs over [-4, 4); exp stays in [~0.018, ~54.6], well within
    # the float16 range, and this exercises the non-trivial part of the
    # curve on both sides of zero.
    var in_host = List(
        length=N,
        fill_with=lambda (i: Int) -> Float16: Float16(
            (Float32(i) - Float32(N) / 2.0) / Float32(N) * 8.0
        ),
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[exp_f16_hvx_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=Float16(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        # The HVX fp16 exp is an approximation, so use a relative tolerance.
        # test_hvx_math.mojo checks the precise error bound.
        var expected = exp(Float32(in_host[i]))
        assert_almost_equal(Float32(out_host[i]), expected, rtol=3e-2)


def exp_bf16_kernel[
    width: Int
](
    input: Pointer[BFloat16, MutUnsafeAnyOrigin],
    output: Pointer[BFloat16, MutUnsafeAnyOrigin],
):
    """Runs exp on SIMD[bfloat16, width]."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end, width):
        output.unsafe_store[width=width](
            i, exp(input.unsafe_load[width=width](i))
        )


def _check_exp_bf16[width: Int]() raises:
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.bfloat16](N)
    var out_dev = ctx.enqueue_create_buffer[.bfloat16](N)

    # Same [-4, 4) spread as the f16 test; exp stays well inside bfloat16.
    var in_host = List(
        length=N,
        fill_with=lambda (i: Int) -> BFloat16: BFloat16(
            (Float32(i) - Float32(N) / 2.0) / Float32(N) * 8.0
        ),
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[exp_bf16_kernel[width]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=BFloat16(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        # Same check as torch.allclose(rtol=0.01, atol=0.01) against the
        # bfloat16-rounded float32 reference.
        var expected = Float32(BFloat16(exp(Float32(in_host[i]))))
        assert_almost_equal(
            Float32(out_host[i]), expected, rtol=0.01, atol=0.01
        )


def test_exp_bf16_hvx() raises:
    """SIMD[bfloat16, 64]: two registers, split by `_hvx_exp_per_register`."""
    _check_exp_bf16[64]()


def test_exp_bf16_hvx_one_register() raises:
    """SIMD[bfloat16, 32]: one register, calls `hvx_math.exp` directly."""
    _check_exp_bf16[32]()


def test_exp_bf16_narrow_fallback() raises:
    """SIMD[bfloat16, 16]: below the HVX width, falls back to `_llvm_exp`."""
    _check_exp_bf16[16]()


# ===-----------------------------------------------------------------------===#
# tanh
# ===-----------------------------------------------------------------------===#


def tanh_scalar_kernel(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Scalar tanh (width=1)."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        output.unsafe_offset(i)[] = tanh(input.unsafe_offset(i)[])


def test_tanh() raises:
    """Scalar tanh (width=1)."""
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var in_host = List(
        length=N,
        fill_with=lambda (i: Int) -> Float32: (
            (Float32(i) - Float32(N) / 2.0) / Float32(N)
        ),
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[tanh_scalar_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        assert_almost_equal(out_host[i], tanh(in_host[i]), atol=1e-4)


def tanh_f32_hvx_kernel(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """HVX-vectorized tanh using SIMD[float32, 32]: hits hvx_math.tanh."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end, 32):
        output.unsafe_store[width=32](i, tanh(input.unsafe_load[width=32](i)))


def test_tanh_f32_hvx() raises:
    """SIMD[float32, 32] tanh: exercises the hvx_math.tanh HVX path."""
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    # Spread inputs over [-2, 2) to cover the interesting part of tanh.
    var in_host = List(
        length=N,
        fill_with=lambda (i: Int) -> Float32: (
            (Float32(i) - Float32(N) / 2.0) / Float32(N) * 4.0
        ),
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[tanh_f32_hvx_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        assert_almost_equal(out_host[i], tanh(in_host[i]), atol=1e-4)


def tanh_f16_hvx_kernel(
    input: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """HVX-vectorized tanh using SIMD[float16, 64]: hits hvx_math.tanh."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end, 64):
        output.unsafe_store[width=64](i, tanh(input.unsafe_load[width=64](i)))


def test_tanh_f16_hvx() raises:
    """SIMD[float16, 64] tanh: exercises the hvx_math.tanh HVX path."""
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float16](N)
    var out_dev = ctx.enqueue_create_buffer[.float16](N)

    # Spread inputs over [-2, 2); tanh is bounded in [-1, 1] so no
    # float16 overflow risk, and this range exercises the non-trivial
    # part of the curve.
    var in_host = List(
        length=N,
        fill_with=lambda (i: Int) -> Float16: Float16(
            (Float32(i) - Float32(N) / 2.0) / Float32(N) * 4.0
        ),
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[tanh_f16_hvx_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=Float16(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        # Upcast to float32 for comparison; float16 has ~3 decimal digits of
        # precision so 1e-2 is the appropriate tolerance.
        var expected = tanh(Float32(in_host[i]))
        assert_almost_equal(Float32(out_host[i]), expected, atol=1e-2)


# ===-----------------------------------------------------------------------===#
# UInt64 vector addition
# ===-----------------------------------------------------------------------===#


def uint64_vec_add_kernel(
    a: Pointer[UInt64, MutUnsafeAnyOrigin],
    b: Pointer[UInt64, MutUnsafeAnyOrigin],
    c: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    """Vector addition c[i] = a[i] + b[i] over UInt64 elements."""
    var (start, end) = npu_work_range(N)
    var i: UInt64 = UInt64(start)
    while i < UInt64(end):
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]
        i += 1


def test_uint64_vec_add() raises:
    """Vector addition over UInt64 elements with UInt64 loop counter and pointer subscript.
    """
    var ctx = DeviceContext.qaic(device_id=0)
    var a_dev = ctx.enqueue_create_buffer[.uint64](N)
    var b_dev = ctx.enqueue_create_buffer[.uint64](N)
    var c_dev = ctx.enqueue_create_buffer[.uint64](N)

    var a_host = List(length=N, fill_with=lambda (i: Int) -> UInt64: UInt64(i))
    var b_host = List(
        length=N, fill_with=lambda (i: Int) -> UInt64: UInt64(2 * i)
    )
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.synchronize()

    var func = ctx.compile_function[uint64_vec_add_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        a_dev,
        b_dev,
        c_dev,
    )
    ctx.synchronize()

    var c_host = List(length=N, fill=UInt64(0))
    ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()

    for i in range(N):
        assert_equal(c_host[i], UInt64(3 * i))

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = b_host^


# ===-----------------------------------------------------------------------===#
# Int64 vector addition
# ===-----------------------------------------------------------------------===#


def int64_vec_add_kernel(
    a: Pointer[Int64, MutUnsafeAnyOrigin],
    b: Pointer[Int64, MutUnsafeAnyOrigin],
    c: Pointer[Int64, MutUnsafeAnyOrigin],
):
    """Vector addition c[i] = a[i] + b[i] over Int64 elements."""
    var (start, end) = npu_work_range(N)
    var i: Int64 = Int64(start)
    while i < Int64(end):
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]
        i += 1


def test_int64_vec_add() raises:
    """Vector addition over Int64 elements with Int64 loop counter and pointer subscript.
    """
    var ctx = DeviceContext.qaic(device_id=0)
    var a_dev = ctx.enqueue_create_buffer[.int64](N)
    var b_dev = ctx.enqueue_create_buffer[.int64](N)
    var c_dev = ctx.enqueue_create_buffer[.int64](N)

    var a_host = List(length=N, fill_with=lambda (i: Int) -> Int64: Int64(i))
    var b_host = List(
        length=N, fill_with=lambda (i: Int) -> Int64: Int64(2 * i)
    )
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.synchronize()

    var func = ctx.compile_function[int64_vec_add_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        a_dev,
        b_dev,
        c_dev,
    )
    ctx.synchronize()

    var c_host = List(length=N, fill=Int64(0))
    ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()

    for i in range(N):
        assert_equal(c_host[i], Int64(3 * i))

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = b_host^


# ===-----------------------------------------------------------------------===#
# GELU (from elemwise.mojo)
# ===-----------------------------------------------------------------------===#

comptime GELU_SQRT_2_OVER_PI: Float32 = 0.7978845608028654
comptime GELU_COEFF: Float32 = 0.044715


def gelu_kernel(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        var x = input.unsafe_offset(i)[]
        output.unsafe_offset(i)[] = (
            0.5
            * x
            * (1.0 + tanh(GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * pow(x, 3))))
        )


def test_gelu() raises:
    """GELU activation matching the gelu_op formula from elemwise.mojo."""
    var ctx = DeviceContext.qaic(device_id=0)
    var in_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var in_host = List(
        length=N,
        fill_with=lambda (i: Int) -> Float32: (
            (Float32(i) - Float32(N) / 2.0) / Float32(N) * 4.0
        ),
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()

    var func = ctx.compile_function[gelu_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        in_dev,
        out_dev,
    )
    ctx.synchronize()

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        var x = in_host[i]
        var expected = (
            0.5
            * x
            * (1.0 + tanh(GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * pow(x, 3))))
        )
        assert_almost_equal(out_host[i], expected, atol=1e-4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
