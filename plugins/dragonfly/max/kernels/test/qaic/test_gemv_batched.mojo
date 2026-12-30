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
"""Correctness for `gemv_batched_impl` across M, unroll, and row-tail shapes.

Two independent checks per config:

1. Bit-identity against `M` separate launches of the shipped M=1 decode kernel,
   one per A-row. This is the kernel's actual claim: sharing the loop nest
   across M query rows changes only which weight load feeds which accumulator,
   not the order of the per-output K-contiguous fp32 reduction. Exact equality
   is required, not a tolerance — any drift means the accumulation order moved.
   It also pins unroll-independence, since every unroll is compared to the same
   baseline. For speculative decode this is the property that matters: an M-row
   verify step reproduces M sequential decode steps bit for bit, which the HMX
   path it replaces does not.
2. A CPU fp32 reference within tolerance, so a bug common to both device paths
   cannot pass unnoticed.

Shape choice is deliberate. At the benchmark shape (N=5376, 16 cores) every
thread gets 84 rows, which 1, 2 and 3 all divide, so `rows_this` always equals
`unroll` and the kernel's tail loop never runs. The shapes below force the
paths that shape cannot reach:

  K=64,  N=96    threads-with-no-rows (rows_per_nsp=6 over 4 threads, so
                 thread 3 gets zero and must still clear the A-staging barrier)
  K=128, N=257   ragged last NSP (2 rows against 17) and a 5-row thread, so
                 unroll 2 and 3 both leave a remainder for the tail loop
  K=192, N=1000  non-divisible mid-size (thread_rows 16, 16, 16, 15)
  K=320, N=5376  the divisible production ratio, as a control

  mojo --target-accelerator=qaic:aic100 -I plugins/dragonfly/max/kernels/src \
    plugins/dragonfly/max/kernels/test/qaic/test_gemv_batched.mojo
"""
from max.gpu.host import DeviceContext
from std.math import abs
from std.testing import assert_equal, assert_true

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv import gemv_batched_impl, gemv_kernel
from builtin_kernels.qaic.matmul.epilogue import EpilogueStore, plain_store

# vs the CPU fp32 reference. The worst config observes 2.4e-4, so this is ~40x
# headroom — the reference is the only backstop against a bug shared by both
# device paths, so it is worth keeping tight rather than nominal.
comptime TOL = Float32(0.01)
comptime NUM_CORES = 16


@inline(.never)
def gemv_batched_test_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    M: Int,
    unroll: Int,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_batched_impl[num_cores=num_cores, M=M, unroll=unroll](
        plain_store(C, M, N), A, B, K, N
    )


# bias: reads `col` to index a per-column reference array (mirroring
# linear.mojo's production bias_epilogue). `gemv_batched_test_kernel` above
# uses `plain_store`, which ignores both row and col, so it could not
# have caught a row/col argument-order bug in the batched epilogue call
# site -- this one can, since at M > 1 the wrong argument order would apply
# the wrong row's bias.
@inline(.never)
def gemv_batched_bias_test_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    M: Int,
    unroll: Int,
](
    C: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    bias: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    @__allow_legacy_any_origin_fields
    def bias_epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {var bias} -> SIMD[ot, w]:
        return val + bias.unsafe_bitcast[Scalar[ot]]().unsafe_load[width=w](col)

    gemv_batched_impl[num_cores=num_cores, M=M, unroll=unroll](
        EpilogueStore(C, M, N, bias_epilogue), A, B, K, N
    )


def _init_inputs[
    dtype: DType
](
    A: MutPointer[Scalar[dtype], _],
    B: MutPointer[Scalar[dtype], _],
    M: Int,
    K: Int,
    N: Int,
):
    var rng = UInt32(0xC0FFEE)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(M * K):
        A.unsafe_offset(i)[] = Scalar[dtype](next_rand())
    for i in range(N * K):
        B.unsafe_offset(i)[] = Scalar[dtype](next_rand() * 0.05)


def _ref_host[
    dtype: DType
](
    C: MutPointer[Scalar[dtype], _],
    A: ImmPointer[Scalar[dtype], _],
    B: ImmPointer[Scalar[dtype], _],
    M: Int,
    K: Int,
    N: Int,
):
    """C[m, j] = sum_k A[m, k] * B[j, k], fp32 accumulate."""
    for m in range(M):
        for j in range(N):
            var acc = Float32(0)
            for k in range(K):
                acc += Float32(A.unsafe_offset(m * K + k)[]) * Float32(
                    B.unsafe_offset(j * K + k)[]
                )
            C.unsafe_offset(m * N + j)[] = Scalar[dtype](acc)


def _check[
    dtype: DType, num_cores: Int, M: Int, unroll: Int
](ctx: DeviceContext, K: Int, N: Int) raises:
    var tag = String("M=", M, " unroll=", unroll, " K=", K, " N=", N)

    var A_host = List(length=M * K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    # zero so dropped rows surface as mismatches
    var C_batched = List(length=M * N, fill=Scalar[dtype](0))
    var C_perrow = List(length=M * N, fill=Scalar[dtype](0))
    var C_ref = List(length=M * N, fill=Scalar[dtype](0))
    _init_inputs[dtype](A_host.unsafe_ptr(), B_host.unsafe_ptr(), M, K, N)
    _ref_host[dtype](
        C_ref.unsafe_ptr(), A_host.unsafe_ptr(), B_host.unsafe_ptr(), M, K, N
    )

    var A_dev = ctx.enqueue_create_buffer[dtype](M * K)
    var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
    var C_dev = ctx.enqueue_create_buffer[dtype](M * N)
    var C_base_dev = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(A_dev, A_host)
    ctx.enqueue_copy(B_dev, B_host)
    ctx.enqueue_copy(C_dev, C_batched)
    ctx.enqueue_copy(C_base_dev, C_perrow)
    ctx.synchronize()

    var batched = ctx.compile_function[
        gemv_batched_test_kernel[
            dtype=dtype, num_cores=num_cores, M=M, unroll=unroll
        ]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        batched,
        C_dev,
        A_dev,
        B_dev,
        K,
        N,
    )

    # Baseline: the shipped single-row decode kernel at the unroll both
    # dispatchers use for it (`adapter.mojo`, `device_adapter.mojo`), once per
    # A-row into the matching slice of the output. Matching this exactly is what
    # makes an M-row verify step reproduce M sequential decode steps.
    var single = ctx.compile_function[
        gemv_kernel[dtype=dtype, num_cores=num_cores, unroll=8]
    ]()
    var a_base = A_dev.unsafe_ptr().as_unsafe_any_origin()
    var b_base = B_dev.unsafe_ptr().as_unsafe_any_origin()
    var c_base = C_base_dev.unsafe_ptr().as_unsafe_any_origin()
    for m in range(M):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            single,
            c_base.unsafe_offset(m * N),
            a_base.unsafe_offset(m * K),
            b_base,
            K,
            N,
        )
    ctx.synchronize()

    ctx.enqueue_copy(C_batched, C_dev)
    ctx.enqueue_copy(C_perrow, C_base_dev)
    ctx.synchronize()

    var bit_mismatches = 0
    var max_err = Float32(0)
    for i in range(M * N):
        if C_batched[i] != C_perrow[i]:
            bit_mismatches += 1
        var e = abs(Float32(C_batched[i]) - Float32(C_ref[i]))
        if e > max_err:
            max_err = e

    assert_equal(
        bit_mismatches,
        0,
        String(
            "batched gemv differs from per-row gemv at ",
            tag,
            " (",
            bit_mismatches,
            " of ",
            M * N,
            " elements)",
        ),
    )
    assert_true(
        max_err <= TOL,
        String(
            "batched gemv exceeds CPU-reference tolerance at ",
            tag,
            ": max_err=",
            max_err,
            " tol=",
            TOL,
        ),
    )
    print("PASS", tag, " max_err=", max_err)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^


def _check_bias_epilogue[
    dtype: DType, num_cores: Int, M: Int, unroll: Int
](ctx: DeviceContext, K: Int, N: Int) raises:
    """`gemv_batched_kernel` with an epilogue against ref_gemv + per-column
    bias, at an `M` inside the batched band. See
    `gemv_batched_bias_test_kernel`'s docstring for why this (and not the
    `plain_store` sweep above) is the row/col-sensitive check.
    """
    var tag = String(
        "bias-epilogue M=", M, " unroll=", unroll, " K=", K, " N=", N
    )

    var A_host = List(length=M * K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    var bias_host = List(length=N, fill=Scalar[dtype](0))
    var C_dev_host = List(length=M * N, fill=Scalar[dtype](0))
    var C_ref = List(length=M * N, fill=Scalar[dtype](0))
    _init_inputs[dtype](A_host.unsafe_ptr(), B_host.unsafe_ptr(), M, K, N)
    _ref_host[dtype](
        C_ref.unsafe_ptr(), A_host.unsafe_ptr(), B_host.unsafe_ptr(), M, K, N
    )

    var rng = UInt32(0xB145B145)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(N):
        bias_host[i] = Scalar[dtype](next_rand() * 0.2)
    for m in range(M):
        for j in range(N):
            C_ref[m * N + j] = Scalar[dtype](
                Float32(C_ref[m * N + j]) + Float32(bias_host[j])
            )

    var A_dev = ctx.enqueue_create_buffer[dtype](M * K)
    var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
    var bias_dev = ctx.enqueue_create_buffer[dtype](N)
    var C_dev = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(A_dev, A_host)
    ctx.enqueue_copy(B_dev, B_host)
    ctx.enqueue_copy(bias_dev, bias_host)
    ctx.enqueue_copy(C_dev, C_dev_host)
    ctx.synchronize()

    var compiled = ctx.compile_function[
        gemv_batched_bias_test_kernel[
            dtype=dtype, num_cores=num_cores, M=M, unroll=unroll
        ]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        C_dev,
        A_dev,
        B_dev,
        K,
        N,
        bias_dev,
    )
    ctx.synchronize()
    ctx.enqueue_copy(C_dev_host, C_dev)
    ctx.synchronize()

    var max_err = Float32(0)
    for i in range(M * N):
        var e = abs(Float32(C_dev_host[i]) - Float32(C_ref[i]))
        if e > max_err:
            max_err = e

    assert_true(
        max_err <= TOL,
        String(
            "batched gemv bias-epilogue exceeds tolerance at ",
            tag,
            ": max_err=",
            max_err,
            " tol=",
            TOL,
        ),
    )
    print("PASS", tag, " max_err=", max_err)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^
    _ = bias_host^


def _sweep[
    dtype: DType, num_cores: Int
](ctx: DeviceContext, K: Int, N: Int) raises:
    comptime for M in range(1, 9):
        comptime for unroll in range(1, 4):
            _check[dtype, num_cores, M=M, unroll=unroll](ctx, K, N)


def main() raises:
    with DeviceContext.qaic() as ctx:
        # Thread with zero rows; every thread must still reach the A barrier.
        _sweep[.float16, NUM_CORES](ctx, K=64, N=96)
        # Ragged last NSP plus a 5-row thread: forces the tail loop.
        _sweep[.float16, NUM_CORES](ctx, K=128, N=257)
        # Non-divisible mid-size.
        _sweep[.float16, NUM_CORES](ctx, K=192, N=1000)
        # Divisible production ratio, as a control.
        _sweep[.float16, NUM_CORES](ctx, K=320, N=5376)

        # Epilogue coverage at a couple of M inside the batched band,
        # with a bias closure that reads `col` (see
        # `gemv_batched_bias_test_kernel`'s docstring).
        _check_bias_epilogue[.float16, NUM_CORES, M=4, unroll=2](
            ctx, K=320, N=5376
        )
        _check_bias_epilogue[.float16, NUM_CORES, M=8, unroll=1](
            ctx, K=192, N=1000
        )
    print("all gemv_batched configs passed")
