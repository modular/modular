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

# mojo --target-accelerator=qaic:aic100 \
#      -I ~/modular/plugins/dragonfly/max/kernels/src \
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_gemv.mojo
from std.math import abs
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv import gemv_kernel, gemv_store_kernel
from builtin_kernels.qaic.matmul.epilogue import EpilogueStore
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


def ref_gemv[
    dtype: DType
](
    C: MutPointer[Scalar[dtype], _],
    A: ImmPointer[Scalar[dtype], _],
    B: ImmPointer[Scalar[dtype], _],
    K: Int,
    N: Int,
):
    """Scalar reference: C[j] = sum_k A[k] * B[j*K + k]."""
    for j in range(N):
        var acc = Float32(0)
        for k in range(K):
            acc += Float32(A.unsafe_offset(k)[]) * Float32(
                B.unsafe_offset(j * K + k)[]
            )
        C.unsafe_offset(j)[] = Scalar[dtype](acc)


def check[
    dtype: DType,
    //,
    num_cores: Int,
](K: Int, N: Int, tol: Float32) raises:
    var A_host = List(length=K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    var C_host = List(length=N, fill=Scalar[dtype](0))
    var C_ref = List(length=N, fill=Scalar[dtype](0))

    var rng = UInt32(0xC0FFEE)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(K):
        A_host[i] = Scalar[dtype](next_rand())
    for i in range(N * K):
        B_host[i] = Scalar[dtype](next_rand() * 0.05)

    ref_gemv[dtype](
        C_ref.unsafe_ptr(), A_host.unsafe_ptr(), B_host.unsafe_ptr(), K, N
    )

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[dtype](K)
        var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
        var C_dev = ctx.enqueue_create_buffer[dtype](N)
        ctx.enqueue_copy(A_dev, A_host)
        ctx.enqueue_copy(B_dev, B_host)
        ctx.enqueue_copy(C_dev, C_host)
        ctx.synchronize()

        comptime npu_fn = gemv_kernel[dtype=dtype, num_cores=num_cores]
        var compiled = ctx.compile_function[npu_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            C_dev,
            A_dev,
            B_dev,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_host, C_dev)
        ctx.synchronize()

    var max_err = Float32(0)
    for j in range(N):
        var err = abs(Float32(C_host[j]) - Float32(C_ref[j]))
        if err > max_err:
            max_err = err

    if max_err > tol:
        print("FAIL K=", K, "N=", N, "cores=", num_cores, "max_err=", max_err)
    else:
        print("PASS K=", K, "N=", N, "cores=", num_cores, "max_err=", max_err)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^


# Epilogue test kernels — @inline(.never) wrappers around gemv_store_kernel
# with embedded def closures. Matches the production pattern in linear.mojo
# where the epilogue is a def closure, not a struct.
#
# scale2: multiply each output by 2.0 — confirms the epilogue fires
# (a bug that silently skips it would produce output half of reference).
@inline(.never)
def gemv_scale2_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    C: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    def scale2[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
        return val * SIMD[ot, w](2.0)

    gemv_store_kernel[num_cores=num_cores, unroll=2](
        EpilogueStore(C, 1, N, scale2), A, B, K, N
    )


# identity: returns value unchanged — verifies the with_epilogue path gives
# bit-for-bit identical output to plain gemv_kernel.
@inline(.never)
def gemv_identity_epilogue_kernel[
    dtype: DType,
    //,
    num_cores: Int,
](
    C: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    def identity[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
        return val

    gemv_store_kernel[num_cores=num_cores, unroll=2](
        EpilogueStore(C, 1, N, identity), A, B, K, N
    )


def check_with_epilogue[
    dtype: DType,
    //,
    num_cores: Int,
](K: Int, N: Int, tol: Float32) raises:
    """Verify gemv_scale2_kernel against ref_gemv * 2 on CPU.

    The scale factor of 2 means a bug that skips the epilogue would produce
    output half of the reference — a clear, detectable failure.
    """
    var A_host = List(length=K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    var C_host = List(length=N, fill=Scalar[dtype](0))
    var C_ref = List(length=N, fill=Scalar[dtype](0))

    var rng = UInt32(0xDEADBEEF)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(K):
        A_host[i] = Scalar[dtype](next_rand())
    for i in range(N * K):
        B_host[i] = Scalar[dtype](next_rand() * 0.05)

    ref_gemv[dtype](
        C_ref.unsafe_ptr(), A_host.unsafe_ptr(), B_host.unsafe_ptr(), K, N
    )
    for j in range(N):
        C_ref[j] = Scalar[dtype](Float32(C_ref[j]) * 2.0)

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[dtype](K)
        var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
        var C_dev = ctx.enqueue_create_buffer[dtype](N)
        ctx.enqueue_copy(A_dev, A_host)
        ctx.enqueue_copy(B_dev, B_host)
        ctx.enqueue_copy(C_dev, C_host)
        ctx.synchronize()

        comptime epi_fn = gemv_scale2_kernel[dtype=dtype, num_cores=num_cores]
        var compiled = ctx.compile_function[epi_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            C_dev,
            A_dev,
            B_dev,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_host, C_dev)
        ctx.synchronize()

    var max_err = Float32(0)
    for j in range(N):
        var err = abs(Float32(C_host[j]) - Float32(C_ref[j]))
        if err > max_err:
            max_err = err

    if max_err > tol:
        print(
            "FAIL epilogue(x2) K=",
            K,
            "N=",
            N,
            "cores=",
            num_cores,
            "max_err=",
            max_err,
        )
    else:
        print(
            "PASS epilogue(x2) K=",
            K,
            "N=",
            N,
            "cores=",
            num_cores,
            "max_err=",
            max_err,
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^


def check_identity_epilogue[
    dtype: DType,
    //,
    num_cores: Int,
](K: Int, N: Int, tol: Float32) raises:
    """Verify gemv_identity_epilogue_kernel matches gemv_kernel exactly."""
    var A_host = List(length=K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    var C_plain = List(length=N, fill=Scalar[dtype](0))
    var C_epi = List(length=N, fill=Scalar[dtype](0))

    var rng = UInt32(0xABCD1234)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(K):
        A_host[i] = Scalar[dtype](next_rand())
    for i in range(N * K):
        B_host[i] = Scalar[dtype](next_rand() * 0.05)

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[dtype](K)
        var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
        var C_plain_dev = ctx.enqueue_create_buffer[dtype](N)
        var C_epi_dev = ctx.enqueue_create_buffer[dtype](N)
        ctx.enqueue_copy(A_dev, A_host)
        ctx.enqueue_copy(B_dev, B_host)
        ctx.enqueue_copy(C_plain_dev, C_plain)
        ctx.enqueue_copy(C_epi_dev, C_epi)
        ctx.synchronize()

        comptime plain_fn = gemv_kernel[dtype=dtype, num_cores=num_cores]
        var plain_compiled = ctx.compile_function[plain_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            plain_compiled,
            C_plain_dev,
            A_dev,
            B_dev,
            K,
            N,
        )
        ctx.synchronize()

        comptime epi_fn = gemv_identity_epilogue_kernel[
            dtype=dtype, num_cores=num_cores
        ]
        var epi_compiled = ctx.compile_function[epi_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            epi_compiled,
            C_epi_dev,
            A_dev,
            B_dev,
            K,
            N,
        )
        ctx.synchronize()

        ctx.enqueue_copy(C_plain, C_plain_dev)
        ctx.enqueue_copy(C_epi, C_epi_dev)
        ctx.synchronize()

    var max_diff = Float32(0)
    for j in range(N):
        var d = abs(Float32(C_plain[j]) - Float32(C_epi[j]))
        if d > max_diff:
            max_diff = d

    if max_diff > 0:
        print(
            "FAIL identity-epilogue K=",
            K,
            "N=",
            N,
            "cores=",
            num_cores,
            "max_diff=",
            max_diff,
        )
    else:
        print("PASS identity-epilogue K=", K, "N=", N, "cores=", num_cores)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^


# bias: reads `col` to index a per-output-element reference array, mirroring
# linear.mojo's production bias_epilogue. Unlike scale2/identity above (which
# ignore both row and col), this is sensitive to the row/col argument order
# fixed earlier on this branch: at M=1 `row` is always 0, so a swapped call
# site would feed the bias lookup a constant `0` instead of `col`, producing
# the same wrong bias for every output element rather than a per-column one.
@inline(.never)
def gemv_bias_kernel[
    dtype: DType,
    //,
    num_cores: Int,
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

    gemv_store_kernel[num_cores=num_cores, unroll=2](
        EpilogueStore(C, 1, N, bias_epilogue), A, B, K, N
    )


def check_with_bias_epilogue[
    dtype: DType,
    //,
    num_cores: Int,
](K: Int, N: Int, tol: Float32) raises:
    """Verify gemv_bias_kernel against ref_gemv + a per-column bias on CPU.

    Neither `check_with_epilogue`'s scale2 nor `check_identity_epilogue`'s
    identity closure reads `row`/`col`, so neither would have caught the
    row/col argument-order bug fixed earlier on this branch (they would pass
    even with row and col swapped). This closure reads `col` to index the
    bias array, so a swap here corrupts every N > 1 output.
    """
    var A_host = List(length=K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    var bias_host = List(length=N, fill=Scalar[dtype](0))
    var C_host = List(length=N, fill=Scalar[dtype](0))
    var C_ref = List(length=N, fill=Scalar[dtype](0))

    var rng = UInt32(0xB145B145)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(K):
        A_host[i] = Scalar[dtype](next_rand())
    for i in range(N * K):
        B_host[i] = Scalar[dtype](next_rand() * 0.05)
    for i in range(N):
        bias_host[i] = Scalar[dtype](next_rand() * 0.2)

    ref_gemv[dtype](
        C_ref.unsafe_ptr(), A_host.unsafe_ptr(), B_host.unsafe_ptr(), K, N
    )
    for j in range(N):
        C_ref[j] = Scalar[dtype](Float32(C_ref[j]) + Float32(bias_host[j]))

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[dtype](K)
        var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
        var bias_dev = ctx.enqueue_create_buffer[dtype](N)
        var C_dev = ctx.enqueue_create_buffer[dtype](N)
        ctx.enqueue_copy(A_dev, A_host)
        ctx.enqueue_copy(B_dev, B_host)
        ctx.enqueue_copy(bias_dev, bias_host)
        ctx.enqueue_copy(C_dev, C_host)
        ctx.synchronize()

        comptime epi_fn = gemv_bias_kernel[dtype=dtype, num_cores=num_cores]
        var compiled = ctx.compile_function[epi_fn]()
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
        ctx.enqueue_copy(C_host, C_dev)
        ctx.synchronize()

    var max_err = Float32(0)
    for j in range(N):
        var err = abs(Float32(C_host[j]) - Float32(C_ref[j]))
        if err > max_err:
            max_err = err

    if max_err > tol:
        print(
            "FAIL bias-epilogue K=",
            K,
            "N=",
            N,
            "cores=",
            num_cores,
            "max_err=",
            max_err,
        )
    else:
        print(
            "PASS bias-epilogue K=",
            K,
            "N=",
            N,
            "cores=",
            num_cores,
            "max_err=",
            max_err,
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^
    _ = bias_host^


def main() raises:
    check[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=64, N=64, tol=0.05
    )
    check[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=128, N=128, tol=0.05
    )
    check[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=4096, N=512, tol=0.1
    )

    # num_cores correctness sweep, up to the physical NSP count (16). Higher
    # counts silently drop rows (the runtime clamps the grid to 16 while the
    # kernel partitions for the requested count), so they are not tested here.
    check[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES // 2](
        K=2048, N=2048, tol=0.1
    )
    check[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=2048, N=2048, tol=0.1
    )

    # Epilogue tests.
    # check_identity_epilogue: identity-epilogue path must produce bit-for-bit
    # identical output to plain gemv_kernel (max_diff == 0).
    check_identity_epilogue[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=64, N=64, tol=0.0
    )
    check_identity_epilogue[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=768, N=2304, tol=0.0
    )

    # check_with_epilogue: scale-by-2 epilogue — confirms the epilogue fires
    # (a bug that skips it would produce output half of reference).
    check_with_epilogue[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=64, N=64, tol=0.05
    )
    check_with_epilogue[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
        K=768, N=2304, tol=0.1
    )
    check_with_epilogue[
        dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES // 2
    ](K=2048, N=2048, tol=0.1)

    # check_with_bias_epilogue: per-column bias epilogue that reads `col` --
    # the row/col-sensitive check neither of the two above is (see its
    # docstring).
    check_with_bias_epilogue[
        dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES
    ](K=64, N=64, tol=0.05)
    check_with_bias_epilogue[
        dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES
    ](K=768, N=2304, tol=0.1)
