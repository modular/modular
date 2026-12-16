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
"""QAIC matmul benchmark.

Drives the canonical fp16 matmul (`qaic.matmul.matmul` from
`max/kernels/src/qaic/matmul`) under the standard `std.benchmark.Bench`
harness. Mirrors the layout and harness contract of the monorepo's
`max/kernels/benchmarks/gpu/linalg/bench_matmul.mojo`, so timing /
GFLOPS columns are directly comparable side-by-side.

Compile-time parameters (set via `-DName=value` to mojo build):
  N, K            output cols / contraction dim (default N=16384, K=2048)
  num_cores       NSPs to dispatch on              (default 16)
  b_transposed    True if B is stored (N x K)      (default False)

Runtime parameters:
  --M=<int>           output rows                  (default 1024)
  --verify=<bool>     run CPU reference compare   (default False; auto-
                      skipped when M*N*K >= 2048**3)
  --run_benchmark     False for a single launch    (default True)
  --bench-num-warmup-iters, --bench-num-repetitions, …   harness knobs

Buffers are allocated/copied/synchronized through the `DeviceContext`
(ctx) API. The matmul adapter (`qaic.matmul.matmul`) handles compile +
launch internally via `ctx.compile_function` and
`ctx.enqueue_function`, so this file touches zero of the low-level
`_qualcomm_qaic` JIT symbols.
"""

from max.benchmark import bencher_iter_custom
from std.benchmark import (
    Bench,
    BenchConfig,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
)
from max.gpu.host import DeviceBuffer
from std.sys import get_defined_bool, get_defined_int

from layout import Coord, TileTensor, row_major
from linalg.matmul import matmul as _cpu_matmul_kernel

from internal_utils import arg_parse, update_bench_config_args

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.matmul import matmul
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


# ===-----------------------------------------------------------------------===#
# Constants
# ===-----------------------------------------------------------------------===#

# CPU reference compare is too slow above this product; verify auto-skips.
comptime VERIFY_MAX_PRODUCT: Int = 2048 * 2048 * 2048


# ===-----------------------------------------------------------------------===#
# Helpers (host-side)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _init_inputs_f16(
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    b_transposed: Bool,
):
    """Deterministic input pattern shared with the prior bench/test layout.

    B holds the same logical values regardless of `b_transposed`; only the
    physical storage order changes — `[N, K]` (matching the kernel's own
    transposed convention) instead of `[K, N]`.
    """
    for i in range(M):
        for k_idx in range(K):
            A.unsafe_offset(i * K + k_idx)[] = Float16(
                Float64((i + k_idx) % 7) * 0.5
            )
    if b_transposed:
        for j in range(N):
            for k_idx in range(K):
                B.unsafe_offset(j * K + k_idx)[] = Float16(
                    Float64((k_idx * 3 + j) % 5) * 0.25
                )
    else:
        for k_idx in range(K):
            for j in range(N):
                B.unsafe_offset(k_idx * N + j)[] = Float16(
                    Float64((k_idx * 3 + j) % 5) * 0.25
                )


def _cpu_matmul_f16[
    b_transposed: Bool
](
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[Float16, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
) raises:
    """CPU reference matmul: C = A * B (or B^T if `b_transposed`); fp16
    in/out, fp32 accumulate."""
    var C_f32 = List(length=M * N, fill=Float32(0))

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def cast_to_f16_epilogue[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {var C, var N}:
        comptime assert (
            coords.rank == 2
        ), "the matmul epilogue contract is rank 2"
        C.unsafe_offset(Int(coords[0]) * N).unsafe_offset(
            Int(coords[1])
        ).unsafe_store[width=width, alignment=alignment](val.cast[.float16]())

    comptime if b_transposed:
        _cpu_matmul_kernel[transpose_b=True](
            TileTensor(C_f32, row_major(M, N)),
            TileTensor(A, row_major(M, K)),
            TileTensor(B, row_major(N, K)),
            cast_to_f16_epilogue,
        )
    else:
        _cpu_matmul_kernel(
            TileTensor(C_f32, row_major(M, N)),
            TileTensor(A, row_major(M, K)),
            TileTensor(B, row_major(K, N)),
            cast_to_f16_epilogue,
        )


def _verify_against_cpu_reference[
    b_transposed: Bool
](
    A_host: Pointer[Float16, MutUnsafeAnyOrigin],
    B_host: Pointer[Float16, MutUnsafeAnyOrigin],
    C_host: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
) raises -> Bool:
    """Compares device output against the CPU reference with 5% rel tol."""
    var size = M * N
    var expected = List(length=size, fill=Float16(0))
    _cpu_matmul_f16[b_transposed](
        A_host, B_host, expected.unsafe_ptr(), M, K, N
    )

    var errors = 0
    var max_err: Float32 = 0.0
    for idx in range(size):
        var exp = Float32(expected[idx])
        var act = Float32(C_host.unsafe_offset(idx)[])
        var err = abs(act - exp)
        var ref_val = max(abs(exp), Float32(1.0))
        if err / ref_val > 0.05:
            errors += 1
            if errors <= 5:
                print(
                    "  ERROR at idx",
                    idx,
                    ": expected",
                    exp,
                    "got",
                    act,
                    "err",
                    err,
                )
        if err > max_err:
            max_err = err

    print("  Max absolute error:", max_err)
    if errors == 0:
        print("  VERIFY PASS:", size, "elements within tolerance")
        return True
    print("  VERIFY FAIL:", errors, "errors out of", size)
    return False


def _check_qaic_available() raises -> Bool:
    try:
        var ctx = DeviceContext.qaic(device_id=0)
        _ = ctx
        return True
    except e:
        print("QAIC not available:", e)
        return False


# ===-----------------------------------------------------------------------===#
# Bench driver
# ===-----------------------------------------------------------------------===#


def _bench_one_shape[
    N: Int, K: Int, B_TRANSPOSED: Bool
](
    ctx: DeviceContext[default_qaic_accelerator()],
    mut bench: Bench,
    M: Int,
    verify: Bool,
    run_benchmark: Bool,
) raises:
    """Allocates and populates device buffers, then runs/benches/verifies a
    single (M,N,K)."""
    comptime NUM_CORES = DRAGONFLY_NUM_CORES

    var A_size = M * K
    var B_size = K * N
    var C_size = M * N

    var A_host = List(length=A_size, fill=Float16(0))
    var B_host = List(length=B_size, fill=Float16(0))
    _init_inputs_f16(
        A_host.unsafe_ptr(),
        B_host.unsafe_ptr(),
        M,
        K,
        N,
        B_TRANSPOSED,
    )

    var A_dev = ctx.enqueue_create_buffer[.float16](A_size)
    var B_dev = ctx.enqueue_create_buffer[.float16](B_size)
    var C_dev = ctx.enqueue_create_buffer[.float16](C_size)

    ctx.enqueue_copy(A_dev, A_host)
    ctx.enqueue_copy(B_dev, B_host)
    ctx.synchronize()

    # Auto-disable verify above the cutoff — CPU reference is too slow there.
    var verify_effective = verify and ((M * N * K) < VERIFY_MAX_PRODUCT)
    if verify and not verify_effective:
        print(
            "  NOTE: verify requested but M*N*K >=",
            VERIFY_MAX_PRODUCT,
            "— skipping CPU reference compare for this shape.",
        )

    var name = String(
        "qaic_matmul/dtype=float16/m=",
        M,
        "/n=",
        N,
        "/k=",
        K,
        "/num_cores=",
        NUM_CORES,
        "/b_transposed=",
        B_TRANSPOSED,
    )

    var c_ptr = C_dev.unsafe_ptr().as_unsafe_any_origin()
    var a_ptr = A_dev.unsafe_ptr().as_unsafe_any_origin()
    var b_ptr = B_dev.unsafe_ptr().as_unsafe_any_origin()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def kernel_launch(
        ctx: DeviceContext[default_qaic_accelerator()], iteration: Int
    ) raises {var a_ptr, var b_ptr, var c_ptr, imm}:
        matmul[num_cores=NUM_CORES, b_transposed=B_TRANSPOSED](
            c_ptr,
            a_ptr,
            b_ptr,
            Int32(M),
            Int32(K),
            Int32(N),
            ctx,
        )

    @inline(.always)
    def bench_func(mut b: Bencher) raises {imm}:
        bencher_iter_custom(b, kernel_launch, ctx)

    var flops = ThroughputMeasure(BenchMetric.flops, 2 * M * N * K)

    if run_benchmark:
        bench.bench_function(bench_func, BenchId(name), [flops])
    else:
        kernel_launch(ctx, 0)

    if verify_effective:
        ctx.synchronize()
        var C_host = List(length=C_size, fill=Float16(0))
        ctx.enqueue_copy(C_host, C_dev)
        ctx.synchronize()
        var ok = _verify_against_cpu_reference[B_TRANSPOSED](
            A_host.unsafe_ptr(),
            B_host.unsafe_ptr(),
            C_host.unsafe_ptr(),
            M,
            K,
            N,
        )
        if not ok:
            print("  Shape verification failed for", name)

    # Without verification, these lists' last use is an async copy; keep them
    # alive past the sync.
    _ = A_host^
    _ = B_host^
    # Keep the device buffers alive past the launch: the closure captures raw
    # pointers, so nothing else here ties their lifetime to the dispatch.
    _ = A_dev^
    _ = B_dev^
    _ = C_dev^


# ===-----------------------------------------------------------------------===#
# Entry point
# ===-----------------------------------------------------------------------===#


def main() raises:
    comptime N = get_defined_int["N", 16384]()
    comptime K = get_defined_int["K", 2048]()
    comptime B_TRANSPOSED = get_defined_bool["b_transposed", False]()

    var M = Int(arg_parse("M", 1024))
    var verify = arg_parse("verify", False)
    var run_benchmark = arg_parse("run_benchmark", True)

    # Higher-than-default warmup + repetitions because device submit timings
    # are noisy on cold dispatches; both remain overridable via --bench-*.
    var bench = Bench(
        BenchConfig(
            num_warmup_iters=3,
            num_repetitions=5,
        )
    )
    update_bench_config_args(bench)

    if not _check_qaic_available():
        print("QAIC unavailable — skipping benchmark.")
        return

    with DeviceContext.qaic(device_id=0) as ctx:
        _bench_one_shape[N, K, B_TRANSPOSED](
            ctx, bench, M, verify, run_benchmark
        )

    if run_benchmark:
        bench.dump_report()
