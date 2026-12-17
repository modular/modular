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

from std.random import rand
from std.sys import CompilationTarget, argv

from std.benchmark import (
    Bench,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
)
from std.bit import log2_floor
from std.math import isclose
from max.benchmark import bencher_iter_custom
from max.gpu.host import DeviceBuffer, DeviceContext, default_accelerator
from max.gpu.host.info import try_default_accelerator_succeeds
from kernels.matrix_multiplication import MatrixMultiplication
from kernels.tensor_core_mma import TensorCoreMMA
from kernels.top_k import TopK
from layout import TileTensor, row_major

# A build with no accelerator benchmarks only the CPU path, so it takes the
# unknown target, whose GPU queries are all false.
comptime _TARGET = CompilationTarget[
    _mlir_value=(
        default_accelerator()
        ._mlir_value if try_default_accelerator_succeeds() else CompilationTarget._unknown()
        ._mlir_value
    )
]()


def random_buffer[
    dtype: DType
](ctx: DeviceContext, size: Int) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](size)
    with buffer.map_to_host() as host_buffer:
        rand(host_buffer.as_span())
    return buffer


def check_matmul[
    dtype: DType
](
    result: DeviceBuffer[dtype], expected: DeviceBuffer[dtype], impl: String
) raises:
    # The tolerance allows for the TF32 inputs of the float32 tensor core path.
    with result.map_to_host() as got, expected.map_to_host() as want:
        for i in range(len(result)):
            if not isclose(got[i], want[i], rtol=2e-3, atol=1e-3):
                raise Error(
                    "gpu ",
                    impl,
                    ": element ",
                    i,
                    " is ",
                    got[i],
                    ", expected ",
                    want[i],
                )


def top_k() raises:
    print("Running top-k benchmark...")
    comptime batch_size = 30_000
    comptime K = 32
    comptime els = batch_size * K
    comptime val_dtype = DType.float32
    comptime idx_dtype = DType.int32

    comptime layout = row_major[batch_size, K]()

    var cpu_ctx = DeviceContext.cpu()

    var in_vals_buf = random_buffer[val_dtype](cpu_ctx, els)
    var out_vals_buf = random_buffer[val_dtype](cpu_ctx, els)
    var out_idxs_buf = random_buffer[idx_dtype](cpu_ctx, els)
    var in_vals = TileTensor(in_vals_buf, layout)
    var out_vals = TileTensor(out_vals_buf, layout)
    var out_idxs = TileTensor(out_idxs_buf, layout)

    var b = Bench()
    var flops = ThroughputMeasure(BenchMetric.flops, els * log2_floor(K))
    var elements = ThroughputMeasure(BenchMetric.elements, els)
    var metrics: List = [flops, elements]

    def top_k_cpu() raises {imm}:
        TopK.run[K=K](out_vals, out_idxs, in_vals, cpu_ctx)

    b.bench_function(top_k_cpu, BenchId("top_k_custom", "cpu"), metrics)

    comptime if _TARGET.is_nvidia_gpu():
        var gpu_ctx = DeviceContext()

        var out_vals_dev_buf = random_buffer[val_dtype](gpu_ctx, els)
        var out_idxs_dev_buf = random_buffer[idx_dtype](gpu_ctx, els)
        var in_vals_dev_buf = random_buffer[val_dtype](gpu_ctx, els)
        var out_vals_dev = TileTensor(out_vals_dev_buf, layout)
        var out_idxs_dev = TileTensor(out_idxs_dev_buf, layout)
        var in_vals_dev = TileTensor(in_vals_dev_buf, layout)

        # Kernel launches are asynchronous, so time them on the device rather
        # than on the host.
        def top_k_gpu(mut bencher: Bencher) raises {imm}:
            def launch(ctx: DeviceContext[]) raises {imm}:
                TopK.run[K=K](out_vals_dev, out_idxs_dev, in_vals_dev, ctx)

            bencher_iter_custom(bencher, launch, gpu_ctx)

        b.bench_function(top_k_gpu, BenchId("top_k_custom", "gpu"), metrics)
    b.config.verbose_metric_names = False
    print(b)


def matmul() raises:
    # The naive CPU kernel is too slow for the GPU size, so it runs a smaller
    # problem. The tiled kernels don't handle partial tiles, so each size is a
    # multiple of every kernel's tile size.
    comptime CPU_SIZE = 1024
    comptime M = 4096
    comptime K = 4096
    comptime N = 4096
    print(
        "Running matmul benchmark (CPU: ",
        CPU_SIZE,
        "x",
        CPU_SIZE,
        ", GPU: ",
        M,
        "x",
        N,
        ")...",
        sep="",
    )

    comptime dtype = DType.float32

    var cpu_ctx = DeviceContext.cpu()

    var a_buf = random_buffer[dtype](cpu_ctx, CPU_SIZE * CPU_SIZE)
    var b_buf = random_buffer[dtype](cpu_ctx, CPU_SIZE * CPU_SIZE)
    var c_buf = random_buffer[dtype](cpu_ctx, CPU_SIZE * CPU_SIZE)
    var a = TileTensor(a_buf, row_major[CPU_SIZE, CPU_SIZE]())
    var b = TileTensor(b_buf, row_major[CPU_SIZE, CPU_SIZE]())
    var c = TileTensor(c_buf, row_major[CPU_SIZE, CPU_SIZE]())

    var bench = Bench()
    var cpu_metrics: List = [
        ThroughputMeasure(
            BenchMetric.flops, CPU_SIZE * CPU_SIZE * (2 * CPU_SIZE - 1)
        ),
        ThroughputMeasure(BenchMetric.elements, CPU_SIZE * CPU_SIZE),
    ]

    def matmul_cpu() raises {imm}:
        MatrixMultiplication["naive"].run(c, a, b, cpu_ctx)

    bench.bench_function(matmul_cpu, BenchId("cpu", "naive"), cpu_metrics)

    var metrics: List = [
        ThroughputMeasure(BenchMetric.flops, M * N * (2 * K - 1)),
        ThroughputMeasure(BenchMetric.elements, M * N),
    ]

    comptime target = _TARGET

    comptime if (
        target.is_amd_gpu() or target.is_apple_gpu() or target.is_nvidia_gpu()
    ):
        # TODO(MSTDL-3208): Should be DeviceContext[target]
        var gpu_ctx = DeviceContext()
        var a_dev_buf = random_buffer[dtype](gpu_ctx, M * K)
        var b_dev_buf = random_buffer[dtype](gpu_ctx, K * N)
        var c_dev_buf = random_buffer[dtype](gpu_ctx, M * N)
        var a_dev = TileTensor(a_dev_buf, row_major[M, K]())
        var b_dev = TileTensor(b_dev_buf, row_major[K, N]())
        var c_dev = TileTensor(c_dev_buf, row_major[M, N]())

        # Every optimized kernel must match the naive kernel's output.
        var expected_dev_buf = gpu_ctx.enqueue_create_buffer[dtype](M * N)
        MatrixMultiplication["naive"].run(
            TileTensor(expected_dev_buf, row_major[M, N]()),
            a_dev,
            b_dev,
            gpu_ctx,
        )

        def bench_matmul_kernel[impl: StaticString]() raises {mut bench, imm}:
            MatrixMultiplication[impl].run(c_dev, a_dev, b_dev, gpu_ctx)
            check_matmul(c_dev_buf, expected_dev_buf, String(impl))

            # Kernel launches are asynchronous, so time them on the device
            # rather than on the host.
            def bench_gpu(mut bencher: Bencher) raises {imm}:
                def launch(ctx: DeviceContext[]) raises {imm}:
                    MatrixMultiplication[impl].run(c_dev, a_dev, b_dev, ctx)

                bencher_iter_custom(bencher, launch, gpu_ctx)

            bench.bench_function(
                bench_gpu, BenchId("gpu", String(impl)), metrics
            )

        bench_matmul_kernel["naive"]()
        bench_matmul_kernel["coalescing"]()
        bench_matmul_kernel["tiled"]()
        bench_matmul_kernel["tiled_register"]()
        bench_matmul_kernel["block_tiled"]()
        bench_matmul_kernel["block_tiled_vectorized"]()

        comptime if _supports_tensor_cores(target):
            bench_matmul_kernel["tensor_core"]()

    bench.config.verbose_metric_names = False
    print(bench)


def _is_amd_cdna(target: CompilationTarget) -> Bool:
    # The same list as `_is_amd_cdna()` in `std.sys.info`. RDNA GPUs have no
    # MFMA instructions, so TensorCore's loads and `mma()` don't compile there.
    return (
        target.is_amd_gpu["gfx90a"]()
        or target.is_amd_gpu["gfx942"]()
        or target.is_amd_gpu["gfx950"]()
        or target.is_amd_gpu["gfx1250"]()
    )


def _supports_tensor_cores(target: CompilationTarget) -> Bool:
    return target.is_nvidia_gpu() or _is_amd_cdna(target)


def tensor_core_mma() raises:
    print("Running tensor core mma benchmark...")
    comptime M = 4096
    comptime N = 4096
    comptime K = 4096

    comptime dtype = DType.float16

    comptime FLOPS = M * N * (2 * K - 1)

    var bench = Bench()
    var flops = ThroughputMeasure(BenchMetric.flops, FLOPS)
    var elements = ThroughputMeasure(BenchMetric.elements, M * N)
    var metrics: List = [flops, elements]

    comptime perform_validation = False

    comptime if perform_validation:
        bench.config.max_iters = 1
        bench.config.max_batch_size = 1
        bench.config.num_repetitions = 1

    # TODO: Add NVIDIA GPU support
    comptime if _is_amd_cdna(_TARGET):
        var gpu_ctx = DeviceContext()
        var a_dev_buf = random_buffer[dtype](gpu_ctx, M * K)
        var b_dev_buf = random_buffer[dtype](gpu_ctx, K * N)
        var c_dev_buf = random_buffer[DType.float32](gpu_ctx, M * N)
        var a_dev = TileTensor(a_dev_buf, row_major[M, K]())
        var b_dev = TileTensor(b_dev_buf, row_major[K, N]())
        var c_dev = TileTensor(c_dev_buf, row_major[M, N]())

        def bench_matmul_kernel[impl: StaticString]() raises {mut bench, imm}:
            def bench_gpu() raises {imm}:
                TensorCoreMMA[impl].run[M=M, N=N, K=K](
                    c_dev,
                    a_dev,
                    b_dev,
                    perform_validation,
                    gpu_ctx,
                )

            bench.bench_function(
                bench_gpu, BenchId("gpu", String(impl)), metrics
            )

        bench_matmul_kernel["naive_tensor"]()
        bench_matmul_kernel["basic_shared_mem"]()
        bench_matmul_kernel["multi_block_tiled"]()
        bench_matmul_kernel["scheduler_hints"]()
        bench_matmul_kernel["double_buffer"]()
        bench_matmul_kernel["mma_tile_buffers"]()

    bench.config.verbose_metric_names = False
    print(bench)


def main() raises:
    var args = argv()
    if len(args) == 1:
        top_k()
        matmul()
    else:
        for arg in argv():
            if arg == "--top-k":
                top_k()
            if arg == "--matmul":
                matmul()
            if arg == "--tensor-core-mma":
                tensor_core_mma()
