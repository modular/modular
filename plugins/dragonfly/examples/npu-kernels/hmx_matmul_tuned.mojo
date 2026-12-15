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

from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host._qaic_profiling import (
    qaic_start_profiling,
    qaic_stop_profiling,
    qaic_is_profiling_active,
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
)
from qaic_max.host.qaic import (
    qaic_get_jit_device,
    qaic_allocate_jit_buffer,
    qaic_release_jit_buffer,
    qaic_load_jit_function,
    qaic_execute_jit_function,
    qaic_release_jit_function,
    qaic_copy_jit_buffer,
    QAicBuf,
    QAIC_BUFFER_TYPE_DEV_DDR,
    QAIC_DEV_BUF_IO_RW,
    QAIC_COPY_TO_DEVICE,
    QAIC_COPY_FROM_DEVICE,
)

from qaic_max.target import compile_info_npu

from std.compile import compile_info
from std.math import ceildiv, align_up
from std.pathlib import Path
from std.ffi import external_call
from std.sys import is_defined, exit
from std.time import perf_counter_ns

from internal_utils import arg_parse

from helpers import (
    print_separator,
    check_qaic_available,
    print_qaic_not_available_message,
    cpu_matmul_f16,
)

from matmul import (
    multinsp_multithreaded_matmul_hmx_tuned_hf,
    multinsp_multithreaded_matmul_hmx_multicast_tuned_hf,
)

# ===-----------------------------------------------------------------------===#
# Host-side Test
# ===-----------------------------------------------------------------------===#

comptime NUM_NSPS = 16


def main() raises:
    # Shape + verbosity from command-line args:
    #   mojo hmx_matmul_tuned.mojo --m=8192 --n=2048 --k=512 --verbose=True
    # Defaults to a 1024^3 run, quiet output.
    var M: Int = arg_parse("m", 1024)
    var K: Int = arg_parse("k", 1024)
    var N: Int = arg_parse("n", 1024)
    var verbose: Bool = arg_parse("verbose", False)

    if verbose:
        print_separator()
        print("QAIC HMX Matrix Multiplication Test")
        print_separator()
        print()
        print("Step 1: Checking QAIC availability...")
    if not check_qaic_available():
        return

    # -D multicast picks the multicast variant (NSP 0 broadcasts B/A);
    # default is the per-core fetch variant.
    comptime kernel = (
        multinsp_multithreaded_matmul_hmx_multicast_tuned_hf if is_defined[
            "multicast"
        ]() else multinsp_multithreaded_matmul_hmx_tuned_hf
    )

    if verbose:
        print("Step 2: Compiling HMX matmul kernel...")
    var elf = compile_info_npu[kernel]()
    if verbose:
        print("  ELF size:", elf.asm.byte_length(), "bytes")
        print("Step 3: Emitting asm and llvm ir...")
    var asm = compile_info[
        kernel,
        emission_kind="asm",
        target=default_qaic_accelerator(),
    ]()
    var llvm = compile_info[
        kernel,
        emission_kind="llvm",
        target=default_qaic_accelerator(),
    ]()

    var output = Path("./kernel_logs/matmul")
    var ir_dir = output / Path("kernel_ir_asm")
    (ir_dir / ("hmx_matmul" + ".s")).write_text(String(asm.asm))
    (ir_dir / ("hmx_matmul" + ".ll")).write_text(String(llvm.asm))

    if verbose:
        print("Step 4: Creating QAIC DeviceContext...")
    var ctx = DeviceContext.qaic(device_id=0)
    var jit_device = qaic_get_jit_device(ctx)
    if verbose:
        print("  Context and JIT device ready")
        print("Step 5: Loading JIT function...")
    var jit_func = qaic_load_jit_function(
        ctx,
        elf.function_name,
        elf.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(elf.asm.byte_length()),
    )
    if verbose:
        print("  Loaded successfully")
        print()

    var passed_tests = 0
    var failed_tests = 0
    comptime total_tests = 1

    for _ in range(1):
        var A_size = M * K
        var B_size = K * N
        var C_size = M * N

        var A_bytes = A_size * 2
        var B_bytes = B_size * 2
        var C_bytes = C_size * 2
        var dim_bytes: Int = 4

        if verbose:
            print("Matrix dimensions (float16):")
            print(
                "  A:", M, "x", K, "(", A_size, "elements,", A_bytes, "bytes)"
            )
            print(
                "  B:", K, "x", N, "(", B_size, "elements,", B_bytes, "bytes)"
            )
            print(
                "  C:", M, "x", N, "(", C_size, "elements,", C_bytes, "bytes)"
            )
            print("  Launch NSP cores:", NUM_NSPS)
            print()
            print("Step 6: Allocating buffers...")
        var alignment: UInt32 = 128
        var cu_bitmap: UInt64 = 0xFFFFFFFFFFFFFFFF

        var C_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(C_bytes),
            alignment,
            cu_bitmap,
        )
        var A_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(A_bytes),
            alignment,
            cu_bitmap,
        )
        var B_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(B_bytes),
            alignment,
            cu_bitmap,
        )
        var M_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var K_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var N_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var cores_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var mode_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        if verbose:
            print("  Allocated 8 buffers (C, A, B, M, K, N, cores, mode)")
            print()
            print("Step 7: Preparing input data...")
        var A_host = List(length=A_size, fill=Float16(0))
        var B_host = List(length=B_size, fill=Float16(0))

        # initialize host inputs with deterministic values...
        for i in range(M):
            for k_idx in range(K):
                A_host[i * K + k_idx] = Float16(Float64((i + k_idx) % 7) * 0.5)

        for k_idx in range(K):
            for j in range(N):
                B_host[k_idx * N + j] = Float16(
                    Float64((k_idx * 3 + j) % 5) * 0.25
                )

        # Pack B into 64 contiguous column strips (only when packb mode enabled).
        # Each strip i holds columns [i*64, (i+1)*64) as [K, 64] row-major
        # contiguous. This matches the kernel's linear DMA layout.
        comptime TILE_COLS = 64
        var B_packed = List(length=B_size, fill=Float16(0))
        comptime if is_defined["packb"]():
            var num_strips = ceildiv(N, TILE_COLS)
            for strip in range(num_strips):
                var col_start = strip * TILE_COLS
                var cols = min(TILE_COLS, N - col_start)
                for k_idx in range(K):
                    for c in range(cols):
                        B_packed[
                            strip * K * TILE_COLS + k_idx * TILE_COLS + c
                        ] = B_host[k_idx * N + col_start + c]

        var M_host: List[UInt32] = [UInt32(M)]
        var K_host: List[UInt32] = [UInt32(K)]
        var N_host: List[UInt32] = [UInt32(N)]
        var cores_host: List[UInt32] = [UInt32(NUM_NSPS)]
        var mode_host = List(length=1, fill=UInt32(0))
        # tile mode: 0=row-split, 1=col-split
        # Mode selection:
        #   default: M-partition (row-split), no packed B
        #   -D partitionN: N-partition (col-split), no packed B
        #   -D packb: M-partition with packed B
        comptime if is_defined["partitionN"]():
            mode_host[0] = UInt32(1)
        else:
            mode_host[0] = UInt32(0)
        if verbose:
            print("  Done")
            print()
            print("Step 8: Copying data to device...")
        qaic_copy_jit_buffer(
            A_buf,
            A_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(A_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        # Upload the packed layout when packb is enabled, else upload B_host.
        comptime if is_defined["packb"]():
            qaic_copy_jit_buffer(
                B_buf,
                B_packed.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(B_bytes),
                QAIC_COPY_TO_DEVICE,
            )
        else:
            qaic_copy_jit_buffer(
                B_buf,
                B_host.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(B_bytes),
                QAIC_COPY_TO_DEVICE,
            )
        qaic_copy_jit_buffer(
            M_buf,
            M_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            K_buf,
            K_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            N_buf,
            N_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            cores_buf,
            cores_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            mode_buf,
            mode_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        if verbose:
            print("  Copied all data to device")
            print()
            print("Step 9: Executing HMX matmul kernel...")
        var buffers: List[QAicBuf] = [
            C_buf,
            A_buf,
            B_buf,
            M_buf,
            K_buf,
            N_buf,
            cores_buf,
            mode_buf,
        ]

        var perf_output_dir = String(output / "profiling_mojo")

        qaic_start_profiling(
            ctx,
            profiling_level=1,
            profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
            file_name_prefix="hmx_matmul_"
            + String(M)
            + "x"
            + String(K)
            + "x"
            + String(N),
            profiling_dir=perf_output_dir,
        )

        var is_active = qaic_is_profiling_active(ctx)
        if verbose:
            print("  Profiling active after start:", is_active)
            print("  Output directory: ", perf_output_dir)
            print()

        # Warmup before timed iterations to eliminate cold-start overhead
        qaic_execute_jit_function(
            ctx, jit_func, buffers.unsafe_ptr(), 8, NUM_NSPS, 0x1F
        )

        # Run 10 iterations for a stable measurement
        var hmx_t0 = perf_counter_ns()
        for _ in range(10):
            qaic_execute_jit_function(
                ctx,
                jit_func,
                buffers.unsafe_ptr(),
                8,
                NUM_NSPS,
                0x1F,
            )
        var hmx_t1 = perf_counter_ns()
        var hmx_secs = Float64(hmx_t1 - hmx_t0) / 10.0 / 1_000_000_000.0
        var hmx_tflops = (
            2.0 * Float64(M) * Float64(N) * Float64(K) / hmx_secs / 1e12
        )
        if verbose:
            print("  Execution completed (10 iterations after warmup)")
        print("  HMX kernel:", hmx_secs, "s  (", hmx_tflops, "TFLOPS )")
        qaic_stop_profiling(ctx)

        is_active = qaic_is_profiling_active(ctx)
        if verbose:
            print("  Profiling active after stop:", is_active)
            print("  Profiling data written to ", perf_output_dir)
            print()
            print("Step 10: Copying results from device...")
        var C_host = List(length=C_size, fill=Float16(0))
        qaic_copy_jit_buffer(
            C_buf,
            C_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(C_bytes),
            QAIC_COPY_FROM_DEVICE,
        )
        if verbose:
            print("  Copied C from device")
            print()

        var expected = List(length=C_size, fill=Float16(0))
        cpu_matmul_f16(
            A_host.unsafe_ptr(),
            B_host.unsafe_ptr(),
            expected.unsafe_ptr(),
            M,
            K,
            N,
        )

        if verbose:
            print("Step 11: Verifying results...")
        var errors = 0
        var max_err: Float32 = 0.0
        for idx in range(C_size):
            var exp = Float32(expected[idx])
            var act = Float32(C_host[idx])
            var err = abs(act - exp)
            var ref_val = max(abs(exp), Float32(1.0))
            # allow a loose relative tolerance since this is fp16 on the device path...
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
            print("  SUCCESS: All", C_size, "elements verified!")
            passed_tests += 1
        else:
            print("  FAILED:", errors, "errors out of", C_size)
            failed_tests += 1

        if verbose:
            print()
            print("Step 11: Cleaning up...")
        qaic_release_jit_buffer(ctx, C_buf)
        qaic_release_jit_buffer(ctx, A_buf)
        qaic_release_jit_buffer(ctx, B_buf)
        qaic_release_jit_buffer(ctx, M_buf)
        qaic_release_jit_buffer(ctx, K_buf)
        qaic_release_jit_buffer(ctx, N_buf)
        qaic_release_jit_buffer(ctx, cores_buf)
        qaic_release_jit_buffer(ctx, mode_buf)
        if verbose:
            print("  Done")

    if verbose:
        print()
        print_separator()
        print_separator()
        print("  Total  :", total_tests)
        print("  Passed :", passed_tests)
        print("  Failed :", failed_tests)
        print_separator()
    if failed_tests == 0:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")

    # Skip QAIC/host teardown — the OS reclaims driver handles and mmaps at
    # process exit. Profiling traces have already been flushed per-iteration
    # by qaic_stop_profiling before this point.
    exit(0 if failed_tests == 0 else 1)

    qaic_release_jit_function(jit_func)
    _ = ctx
