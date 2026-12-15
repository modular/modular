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
"""Host-timed, self-verifying throughput benchmark for the HVX GEMV kernel.

Every config is checked against a CPU reference BEFORE its number is reported:
a line is tagged `[VERIFIED]` only if the device output matches. A config that
silently computes wrong results (e.g. num_cores > physical NSP count, which
drops rows) is tagged `[INVALID]` so its inflated GB/s can't be trusted.

Timing: warm up, then host-time `OUTER` launches with one `synchronize()`. Each
launch runs `gemv_bench_kernel`, which calls `gemv_impl` `REPS` times so the
per-dispatch cost is amortized. GFLOPS = 2*N*K; B-read GB/s = 2*N*K bytes
(fp16 GEMV is ~1 FLOP/byte).

  mojo --target-accelerator=qaic:aic100 -I plugins/dragonfly/max/kernels/src \
    plugins/dragonfly/max/kernels/test/qaic/bench_gemv.mojo
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import abs
from std.time import perf_counter_ns

from std.sys import is_defined

from qaic_max import NPUExecutionConfiguration
from qaic_max.host._qaic_profiling import (
    qaic_start_profiling,
    qaic_stop_profiling,
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
)

from builtin_kernels.qaic.gemv import gemv_impl, gemv_store_kernel
from builtin_kernels.qaic.matmul.epilogue import EpilogueStore, plain_store
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

# `-D hmx` switches the kernel under test from the HVX `gemv_impl` to the HMX
# `matmul` adapter (M=1 decode GEMV — handled internally by its own decode
# fast-path). Both consume the same (N, K) row-major B and the same CPU
# reference, so verification is unchanged.
from builtin_kernels.qaic.matmul.adapter import matmul as hmx_matmul

# comptime REPS = 1000  # GEMVs per launch (amortizes the dispatch)
comptime REPS = 1  # GEMVs per launch (amortizes the dispatch)
comptime OUTER = 5  # launches inside the host-timed region
comptime WARMUP = 2  # untimed warmup launches
comptime TOL = Float32(0.1)  # max abs error vs CPU reference
# comptime PROFILE = False  # True -> emit per-shape on-device trace profiles
comptime PROFILE = True  # True -> emit per-shape on-device trace profiles
comptime PROFILE_DIR = "/tmp/gemv_profiling"


@inline(.never)
def gemv_bench_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    reps: Int,
    unroll: Int = 2,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    """Runs `gemv_impl` `reps` times per launch to amortize dispatch overhead.
    """
    for _ in range(reps):
        gemv_impl[num_cores=num_cores, unroll=unroll](
            plain_store(C, 1, N), A, B, K, N
        )


@inline(.never)
def gemv_bench_epilogue_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    reps: Int,
    unroll: Int = 2,
](
    C: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    """Like gemv_bench_kernel but routes through `gemv_store_kernel`.

    Uses a no-op identity closure (val * 1.0) to confirm the fused-epilogue
    path adds no measurable overhead vs the plain path.
    """

    def identity[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
        return val * SIMD[ot, w](1.0)

    for _ in range(reps):
        gemv_store_kernel[num_cores=num_cores, unroll=unroll](
            EpilogueStore(C, 1, N, identity), A, B, K, N
        )


def _init_inputs[
    dtype: DType
](
    A: MutPointer[Scalar[dtype], _],
    B: MutPointer[Scalar[dtype], _],
    K: Int,
    N: Int,
):
    var rng = UInt32(0xC0FFEE)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(K):
        A.unsafe_offset(i)[] = Scalar[dtype](next_rand())
    for i in range(N * K):
        B.unsafe_offset(i)[] = Scalar[dtype](next_rand() * 0.05)


def _ref_gemv[
    dtype: DType
](
    C: MutPointer[Scalar[dtype], _],
    A: ImmPointer[Scalar[dtype], _],
    B: ImmPointer[Scalar[dtype], _],
    K: Int,
    N: Int,
):
    """CPU reference: C[j] = sum_k A[k] * B[j*K + k] (fp32 accumulate)."""
    for j in range(N):
        var acc = Float32(0)
        for k in range(K):
            acc += Float32(A.unsafe_offset(k)[]) * Float32(
                B.unsafe_offset(j * K + k)[]
            )
        C.unsafe_offset(j)[] = Scalar[dtype](acc)


def _bench_one[
    dtype: DType,
    num_cores: Int,
    reps: Int,
    unroll: Int = 2,
](ctx: DeviceContext, K: Int, N: Int, name: String = "") raises:
    var A_host = List(length=K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    # zero so dropped rows show up as mismatches
    var C_host = List(length=N, fill=Scalar[dtype](0))
    var C_ref = List(length=N, fill=Scalar[dtype](0))
    _init_inputs[dtype](A_host.unsafe_ptr(), B_host.unsafe_ptr(), K, N)
    _ref_gemv[dtype](
        C_ref.unsafe_ptr(), A_host.unsafe_ptr(), B_host.unsafe_ptr(), K, N
    )

    var A_dev = ctx.enqueue_create_buffer[dtype](K)
    var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
    var C_dev = ctx.enqueue_create_buffer[dtype](N)
    ctx.enqueue_copy(A_dev, A_host)
    ctx.enqueue_copy(B_dev, B_host)
    ctx.enqueue_copy(C_dev, C_host)
    ctx.synchronize()

    comptime npu_fn = gemv_bench_kernel[
        dtype=dtype, num_cores=num_cores, reps=reps, unroll=unroll
    ]
    var compiled = ctx.compile_function[npu_fn]()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch() raises {mut C_dev, mut A_dev, mut B_dev, imm}:
        comptime if is_defined["hmx"]():
            # HMX matmul adapter, decode shape (M=1). b_transposed=True consumes
            # B as the (N, K) row-major weight the gemv kernel also uses; the
            # adapter's own M=1 decode fast-path handles it. `reps` is not
            # plumbed through the adapter API; one matmul per launch.
            hmx_matmul[num_cores, b_transposed=True](
                C_dev.unsafe_ptr().as_unsafe_any_origin(),
                A_dev.unsafe_ptr().as_unsafe_any_origin(),
                B_dev.unsafe_ptr().as_unsafe_any_origin(),
                Int32(1),
                Int32(K),
                Int32(N),
                ctx,
            )
        else:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=num_cores),
                compiled,
                C_dev,
                A_dev,
                B_dev,
                K,
                N,
            )

    # Warmup + verify: run once, copy back, compare against the CPU reference.
    launch()
    ctx.synchronize()
    ctx.enqueue_copy(C_host, C_dev)
    ctx.synchronize()
    var max_err = Float32(0)
    for j in range(N):
        var e = abs(Float32(C_host[j]) - Float32(C_ref[j]))
        if e > max_err:
            max_err = e
    var verified = max_err <= TOL

    for _ in range(WARMUP - 1):
        launch()
    ctx.synchronize()

    # Optional: capture on-device trace profiles for this shape. The QAIC
    # JIT profiler times the device-side dispatch (excludes host submit), and
    # writes per-shape files to PROFILE_DIR for offline analysis. SDK 1.23 JIT
    # profiling supports only QAIC_PROFILING_INFERENCE_TRACE_TYPE.
    comptime if PROFILE:
        qaic_start_profiling(
            ctx,
            profiling_level=1,
            profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
            file_name_prefix=String("gemv_")
            + name
            + "_n"
            + String(N)
            + "_k"
            + String(K),
            profiling_dir=PROFILE_DIR,
        )

    # Host-timed region: OUTER launches, one sync.
    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        launch()
    ctx.synchronize()
    var t1 = perf_counter_ns()

    comptime if PROFILE:
        qaic_stop_profiling(ctx)

    var total_gemvs = OUTER * reps
    var sec = Float64(t1 - t0) * 1e-9
    var per_us = sec / Float64(total_gemvs) * 1e6
    var work = 2.0 * Float64(N) * Float64(K) * Float64(total_gemvs)
    var gflops = work / sec / 1e9

    print(
        "[VERIFIED]" if verified else "[INVALID]",
        name,
        " gemv n=",
        N,
        " k=",
        K,
        " cores=",
        num_cores,
        " unroll=",
        unroll,
        " | per_gemv=",
        per_us,
        "us | ",
        gflops,
        "GFLOPS = ",
        gflops,
        "GB/s | max_err=",
        max_err,
        " (tol=",
        TOL,
        ")",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^


def _bench_one_epilogue[
    dtype: DType,
    num_cores: Int,
    reps: Int,
](ctx: DeviceContext, K: Int, N: Int, name: String = "") raises:
    """Like _bench_one but routes through gemv_bench_epilogue_kernel.

    Confirms the fused-epilogue path has the same throughput as the plain
    path (the epilogue fires at accumulator writeback with no DDR round-trip).
    The BenchScaleEpilogue multiplies by 1.0 so verification uses the same
    CPU reference as _bench_one.
    """
    var A_host = List(length=K, fill=Scalar[dtype](0))
    var B_host = List(length=N * K, fill=Scalar[dtype](0))
    var C_host = List(length=N, fill=Scalar[dtype](0))
    var C_ref = List(length=N, fill=Scalar[dtype](0))
    _init_inputs[dtype](A_host.unsafe_ptr(), B_host.unsafe_ptr(), K, N)
    _ref_gemv[dtype](
        C_ref.unsafe_ptr(), A_host.unsafe_ptr(), B_host.unsafe_ptr(), K, N
    )

    var A_dev = ctx.enqueue_create_buffer[dtype](K)
    var B_dev = ctx.enqueue_create_buffer[dtype](N * K)
    var C_dev = ctx.enqueue_create_buffer[dtype](N)
    ctx.enqueue_copy(A_dev, A_host)
    ctx.enqueue_copy(B_dev, B_host)
    ctx.enqueue_copy(C_dev, C_host)
    ctx.synchronize()

    comptime npu_fn = gemv_bench_epilogue_kernel[
        dtype=dtype, num_cores=num_cores, reps=reps
    ]
    var compiled = ctx.compile_function[npu_fn]()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch() raises {imm}:
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            C_dev,
            A_dev,
            B_dev,
            K,
            N,
        )

    launch()
    ctx.synchronize()
    ctx.enqueue_copy(C_host, C_dev)
    ctx.synchronize()
    var max_err = Float32(0)
    for j in range(N):
        var e = abs(Float32(C_host[j]) - Float32(C_ref[j]))
        if e > max_err:
            max_err = e
    var verified = max_err <= TOL

    for _ in range(WARMUP - 1):
        launch()
    ctx.synchronize()

    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        launch()
    ctx.synchronize()
    var t1 = perf_counter_ns()

    var total_gemvs = OUTER * reps
    var sec = Float64(t1 - t0) * 1e-9
    var per_us = sec / Float64(total_gemvs) * 1e6
    var work = 2.0 * Float64(N) * Float64(K) * Float64(total_gemvs)
    var gflops = work / sec / 1e9

    print(
        "[VERIFIED]" if verified else "[INVALID]",
        name,
        " gemv+epi n=",
        N,
        " k=",
        K,
        " cores=",
        num_cores,
        " | per_gemv=",
        per_us,
        "us | ",
        gflops,
        "GFLOPS = ",
        gflops,
        "GB/s | max_err=",
        max_err,
        " (tol=",
        TOL,
        ")",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_host^
    _ = B_host^


def main() raises:
    with DeviceContext.qaic() as ctx:
        _bench_one[.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS](
            ctx, K=4096, N=512
        )
        _bench_one[.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS](
            ctx, K=2048, N=2048
        )

        # num_cores sweep up to the physical NSP count. Counts above it are
        # not tested: the runtime clamps the grid but the kernel still
        # partitions rows for the requested count, silently dropping the rows
        # beyond the last physical core (verified separately; [INVALID]).
        # Skipped under `-D hmx`: the HMX matmul manages its own core
        # partitioning and the M=1 / partial-core case times out.
        comptime if not is_defined["hmx"]():
            print("--- num_cores sweep (n=2048 k=2048) ---")
            comptime for cores in [2, 4, 8, 16]:
                comptime if cores <= DRAGONFLY_NUM_CORES:
                    _bench_one[.float16, num_cores=cores, reps=REPS](
                        ctx, K=2048, N=2048
                    )

        # GPT-2 small (124M) weight GEMV shapes (M=1 decode, y = x @ W^T,
        # so K=in, N=out). n_embd=768, n_inner=3072. Q/K/V are fused into a
        # single c_attn projection (Wqkv = n_embd x 3*n_embd), matching the
        # real model rather than three separate n_embd x n_embd GEMVs.
        #   Wqkv = n_embd x 3*n_embd; Wo = n_embd x n_embd;
        #   Wup = n_embd x n_inner;  Wdown = n_inner x n_embd.
        print(
            "--- GPT-2 small (124M) weight GEMV shapes (cores=",
            DRAGONFLY_NUM_CORES,
            ") ---",
        )
        _bench_one[.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS](
            ctx, K=768, N=2304, name="Wqkv"
        )
        _bench_one[.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS](
            ctx, K=768, N=768, name="Wo"
        )
        _bench_one[.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS](
            ctx, K=768, N=3072, name="Wup"
        )
        _bench_one[.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS](
            ctx, K=3072, N=768, name="Wdown"
        )

        # Gemma4 dense weight GEMV shapes (M=1 decode), the 6 dense shape
        # groups from bench_matmul_gemma4.yaml (embedding/vocab-projection
        # group excluded, same convention as the M=128 matmul benchmarking).
        # num_cores=DRAGONFLY_NUM_CORES (arch-aware: 16 on aic100, 4 on aic200) --
        # a hardcoded 16 on aic200's 4 physical NSPs partitions rows across
        # logical cores that never run, dropping output rows (see
        # test_fa_decode_hvx_ragged_paged.mojo's `DRAGONFLY_NUM_CORES` comment).
        #
        # unroll sweep: production dispatch (adapter.mojo/device_adapter.mojo)
        # hardcodes unroll=8 for every M=1 call site, overriding gemv_impl's
        # own unroll=2 signature default; that 8 has never been measured on
        # aic200 (only ever run at aic100's core/register-file generation).
        # Sweep {2, 4, 8, 16} at each shape to check whether aic200's fewer,
        # higher-thread-count NSPs (4 NSP x 8 HVX vs aic100's 16 x 4) want a
        # different unroll than the aic100-era default.
        print(
            "--- Gemma4 dense weight GEMV shapes: unroll sweep (cores=",
            DRAGONFLY_NUM_CORES,
            ") ---",
        )
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=2
        ](ctx, K=8192, N=5376, name="g4_oproj_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=4
        ](ctx, K=8192, N=5376, name="g4_oproj_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=8
        ](ctx, K=8192, N=5376, name="g4_oproj_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=16
        ](ctx, K=8192, N=5376, name="g4_oproj_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=6
        ](ctx, K=8192, N=5376, name="g4_oproj_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=10
        ](ctx, K=8192, N=5376, name="g4_oproj_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=12
        ](ctx, K=8192, N=5376, name="g4_oproj_sliding")

        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=2
        ](ctx, K=16384, N=5376, name="g4_oproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=4
        ](ctx, K=16384, N=5376, name="g4_oproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=8
        ](ctx, K=16384, N=5376, name="g4_oproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=16
        ](ctx, K=16384, N=5376, name="g4_oproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=6
        ](ctx, K=16384, N=5376, name="g4_oproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=10
        ](ctx, K=16384, N=5376, name="g4_oproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=12
        ](ctx, K=16384, N=5376, name="g4_oproj_full")

        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=2
        ](ctx, K=21504, N=5376, name="g4_down_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=4
        ](ctx, K=21504, N=5376, name="g4_down_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=8
        ](ctx, K=21504, N=5376, name="g4_down_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=16
        ](ctx, K=21504, N=5376, name="g4_down_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=6
        ](ctx, K=21504, N=5376, name="g4_down_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=10
        ](ctx, K=21504, N=5376, name="g4_down_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=12
        ](ctx, K=21504, N=5376, name="g4_down_proj")

        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=2
        ](ctx, K=5376, N=16384, name="g4_qproj_qkv_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=4
        ](ctx, K=5376, N=16384, name="g4_qproj_qkv_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=8
        ](ctx, K=5376, N=16384, name="g4_qproj_qkv_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=16
        ](ctx, K=5376, N=16384, name="g4_qproj_qkv_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=6
        ](ctx, K=5376, N=16384, name="g4_qproj_qkv_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=10
        ](ctx, K=5376, N=16384, name="g4_qproj_qkv_sliding")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=12
        ](ctx, K=5376, N=16384, name="g4_qproj_qkv_sliding")

        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=2
        ](ctx, K=5376, N=18432, name="g4_qproj_kproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=4
        ](ctx, K=5376, N=18432, name="g4_qproj_kproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=8
        ](ctx, K=5376, N=18432, name="g4_qproj_kproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=16
        ](ctx, K=5376, N=18432, name="g4_qproj_kproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=6
        ](ctx, K=5376, N=18432, name="g4_qproj_kproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=10
        ](ctx, K=5376, N=18432, name="g4_qproj_kproj_full")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=12
        ](ctx, K=5376, N=18432, name="g4_qproj_kproj_full")

        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=2
        ](ctx, K=5376, N=43008, name="g4_gate_up_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=4
        ](ctx, K=5376, N=43008, name="g4_gate_up_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=8
        ](ctx, K=5376, N=43008, name="g4_gate_up_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=16
        ](ctx, K=5376, N=43008, name="g4_gate_up_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=6
        ](ctx, K=5376, N=43008, name="g4_gate_up_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=10
        ](ctx, K=5376, N=43008, name="g4_gate_up_proj")
        _bench_one[
            DType.float16, num_cores=DRAGONFLY_NUM_CORES, reps=REPS, unroll=12
        ](ctx, K=5376, N=43008, name="g4_gate_up_proj")

        # Epilogue-fused path: same shapes, expect identical GB/s (epilogue
        # fires at accumulator writeback, not a second DDR pass).
        print("--- GPT-2 epilogue-fused GEMV (cores=16) ---")
        _bench_one_epilogue[DType.float16, num_cores=16, reps=REPS](
            ctx, K=768, N=2304, name="Wqkv"
        )
        _bench_one_epilogue[DType.float16, num_cores=16, reps=REPS](
            ctx, K=3072, N=768, name="Wdown"
        )
