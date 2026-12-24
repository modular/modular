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
"""Test QAIC matrix multiplication with profiling enabled.

This test demonstrates the QAIC profiling API for capturing hardware-level
execution traces of kernel dispatches, memory transfers, and synchronization.

The profiling API provides:
    - qaic_start_profiling(): Start capturing profiling data
    - qaic_stop_profiling(): Stop and dump profiling data to files
    - qaic_is_profiling_active(): Check if profiling is enabled

Profiling types:
    - QAIC_PROFILING_INFERENCE_LATENCY_TYPE (0x01): Latency samples
    - QAIC_PROFILING_INFERENCE_TRACE_TYPE (0x02): JSON trace (Chrome tracing)
    - QAIC_PROFILING_INFERENCE_RAW_DEVICE_STATS_TYPE (0x03): Raw device stats

Output location: /tmp/qaic_matmul_profiling, the `profiling_dir` it passes.

To run (requires QAIC hardware):
    mojo test_qaic_matmul_profiling.mojo

To view the JSON trace:
    Open chrome://tracing in Chrome and load the generated .json file
"""

from std.testing import TestSuite, assert_equal
from common import print_separator, print_test_header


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


# ===-----------------------------------------------------------------------===#
# Kernel: Matrix Multiplication (Naive i-j-k order)
# ===-----------------------------------------------------------------------===#


def matmul_kernel(
    A: Pointer[Float32, MutUnsafeAnyOrigin],
    B: Pointer[Float32, MutUnsafeAnyOrigin],
    C: Pointer[Float32, MutUnsafeAnyOrigin],
    dims: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Matrix multiplication: C = A * B.

    Computes C[i,j] = sum(A[i,k] * B[k,j]) for k in 0..K.
    Matrices are stored in row-major order.

    Args:
        A: Input matrix A (float32), shape [M, K].
        B: Input matrix B (float32), shape [K, N].
        C: Output matrix C (float32), shape [M, N].
        dims: Dimensions array (uint32): [M, K, N].
    """
    var M = Int(dims.unsafe_offset(0)[])
    var K = Int(dims.unsafe_offset(1)[])
    var N = Int(dims.unsafe_offset(2)[])

    for i in range(M):
        for j in range(N):
            var sum: Float32 = 0.0
            for k in range(K):
                sum += (
                    A.unsafe_offset(i * K + k)[] * B.unsafe_offset(k * N + j)[]
                )
            C.unsafe_offset(i * N + j)[] = sum


# ===-----------------------------------------------------------------------===#
# Test
# ===-----------------------------------------------------------------------===#


def test_qaic_matmul_profiling() raises:
    print_test_header("QAIC Matrix Multiplication Test with Profiling")
    print()

    # Test dimensions: small matrices for quick verification
    var M: Int = 4  # Rows of A and C
    var K: Int = 3  # Cols of A, Rows of B
    var N: Int = 5  # Cols of B and C

    var A_size = M * K  # 12 elements
    var B_size = K * N  # 15 elements
    var C_size = M * N  # 20 elements
    var dims_size: Int = 3  # M, K, N

    var A_bytes = A_size * 4
    var B_bytes = B_size * 4
    var C_bytes = C_size * 4
    var dims_bytes = dims_size * 4

    print("Matrix dimensions:")
    print("  A:", M, "x", K, "(", A_size, "elements )")
    print("  B:", K, "x", N, "(", B_size, "elements )")
    print("  C:", M, "x", N, "(", C_size, "elements )")
    print()

    # Compile the matmul kernel
    print("Step 1: Compiling matmul kernel...")
    var elf = compile_info_npu[matmul_kernel]()
    print("  ELF size:", elf.asm.byte_length(), "bytes")
    print()

    # Create context and get JIT device
    print("Step 2: Creating QAIC DeviceContext...")
    var ctx = DeviceContext.qaic(device_id=0)
    var jit_device = qaic_get_jit_device(ctx)
    print("  Context and JIT device ready")
    print()

    # =========================================================================
    # START PROFILING
    # =========================================================================
    print("Step 3: Starting profiling...")

    # Check initial profiling state
    var was_active = qaic_is_profiling_active(ctx)
    print("  Profiling active before start:", was_active)

    # Start profiling with JSON trace format for visualization in chrome://tracing
    # Parameters:
    #   profiling_level: 1 (basic), 2 (detailed), 3 (verbose)
    #   profiling_type: QAIC_PROFILING_INFERENCE_TRACE_TYPE for JSON traces
    #   file_name_prefix: Optional prefix for output files
    #   profiling_dir: Optional output directory (empty: runtime default)
    qaic_start_profiling(
        ctx,
        profiling_level=1,
        profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
        file_name_prefix="matmul_test",
        profiling_dir="/tmp/qaic_matmul_profiling",
    )

    # Verify profiling is now active
    var is_active = qaic_is_profiling_active(ctx)
    print("  Profiling active after start:", is_active)
    print("  Output directory: /tmp/qaic_matmul_profiling/")
    print()

    # Load kernel
    print("Step 4: Loading JIT function...")
    var jit_func = qaic_load_jit_function(
        ctx,
        elf.function_name,
        elf.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(elf.asm.byte_length()),
    )
    print("  Loaded successfully")
    print()

    # Allocate buffers
    print("Step 5: Allocating buffers...")
    var alignment: UInt32 = 128
    var cu_bitmap: UInt64 = 0xFFFFFFFFFFFFFFFF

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
    var C_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(C_bytes),
        alignment,
        cu_bitmap,
    )
    var dims_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(dims_bytes),
        alignment,
        cu_bitmap,
    )
    print("  Allocated A, B, C, dims buffers")
    print()

    # Prepare input data
    print("Step 6: Preparing input data...")

    # A = [[1,2,3], [4,5,6], [7,8,9], [10,11,12]] (4x3)
    var A_host = List(
        length=A_size, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )

    # B = sparse matrix with 1s at specific positions (3x5)
    # This creates a pattern for easy verification
    var B_host = List(length=B_size, fill=Float32(0))
    # Set specific elements
    B_host[0 * N + 0] = Float32(1)  # B[0,0] = 1
    B_host[0 * N + 4] = Float32(1)  # B[0,4] = 1
    B_host[1 * N + 1] = Float32(1)  # B[1,1] = 1
    B_host[1 * N + 3] = Float32(1)  # B[1,3] = 1
    B_host[2 * N + 2] = Float32(1)  # B[2,2] = 1

    var dims_host: List[UInt32] = [UInt32(M), UInt32(K), UInt32(N)]

    print("  A (4x3):")
    for i in range(M):
        var row = String("    [")
        for k in range(K):
            row += String(Int(A_host[i * K + k]))
            if k < K - 1:
                row += ", "
        row += "]"
        print(row)

    print("  B (3x5): sparse matrix with 1s at specific positions")
    print()

    # Copy to device (these transfers will be captured in the profiling trace)
    print("Step 7: Copying data to device (profiled)...")
    qaic_copy_jit_buffer(
        A_buf,
        A_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(A_bytes),
        QAIC_COPY_TO_DEVICE,
    )
    qaic_copy_jit_buffer(
        B_buf,
        B_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(B_bytes),
        QAIC_COPY_TO_DEVICE,
    )
    qaic_copy_jit_buffer(
        dims_buf,
        dims_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(dims_bytes),
        QAIC_COPY_TO_DEVICE,
    )
    print("  Copied A, B, dims to device")
    print()

    # Execute kernel multiple times to get meaningful profiling data
    print("Step 8: Executing matmul kernel (profiled)...")
    var buffers: List[QAicBuf] = [A_buf, B_buf, C_buf, dims_buf]

    # Run multiple iterations to capture more profiling samples
    var num_iterations = 5
    print("  Running", num_iterations, "iterations for profiling...")
    for iteration in range(num_iterations):
        qaic_execute_jit_function(
            ctx, jit_func, buffers.unsafe_ptr(), 4, 1, 0x01
        )
    print("  Execution completed")
    print()

    # Copy results back (also captured in profiling)
    print("Step 9: Copying results from device (profiled)...")
    var C_host = List(length=C_size, fill=Float32(0))
    qaic_copy_jit_buffer(
        C_buf,
        C_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(C_bytes),
        QAIC_COPY_FROM_DEVICE,
    )
    print("  Copied C from device")
    print()

    # =========================================================================
    # STOP PROFILING
    # =========================================================================
    print("Step 10: Stopping profiling and dumping data...")

    # Check profiling is still active
    is_active = qaic_is_profiling_active(ctx)
    print("  Profiling active before stop:", is_active)

    # Stop profiling - this writes all collected data to files
    qaic_stop_profiling(ctx)

    # Verify profiling is now stopped
    is_active = qaic_is_profiling_active(ctx)
    print("  Profiling active after stop:", is_active)
    print("  Profiling data written to /tmp/qaic_matmul_profiling/")
    print()

    # Compute expected results on host
    var expected = List(length=C_size, fill=Float32(0))
    for i in range(M):
        for j in range(N):
            var sum: Float32 = 0.0
            for k in range(K):
                sum += A_host[i * K + k] * B_host[k * N + j]
            expected[i * N + j] = sum

    # Verify results
    print("Step 11: Verifying results...")
    var errors = 0
    for i in range(M):
        for j in range(N):
            var idx = i * N + j
            var exp = expected[idx]
            var act = C_host[idx]
            if abs(act - exp) > 0.0001:
                errors += 1
                if errors <= 5:
                    print(
                        "  ERROR at C[",
                        i,
                        ",",
                        j,
                        "]: expected",
                        exp,
                        "got",
                        act,
                    )

    if errors == 0:
        print("  SUCCESS: All", C_size, "elements verified!")
        print()
        print("  Result matrix C (4x5):")
        for i in range(M):
            var row = String("    [")
            for j in range(N):
                row += String(Int(C_host[i * N + j]))
                if j < N - 1:
                    row += ", "
            row += "]"
            print(row)
    else:
        print("  FAILED:", errors, "errors")

    # Cleanup
    print()
    print("Step 12: Cleaning up...")
    qaic_release_jit_buffer(ctx, A_buf)
    qaic_release_jit_buffer(ctx, B_buf)
    qaic_release_jit_buffer(ctx, C_buf)
    qaic_release_jit_buffer(ctx, dims_buf)
    qaic_release_jit_function(jit_func)
    print("  Done")

    print()
    print_separator()
    if errors == 0:
        print("TEST PASSED!")
    else:
        print("TEST FAILED!")
    print_separator()
    print()

    # Print profiling usage summary
    print("PROFILING USAGE SUMMARY")
    print_separator()
    print()
    print("To view the profiling trace:")
    print("  1. Open Chrome browser")
    print("  2. Navigate to chrome://tracing")
    print("  3. Click 'Load' and select the JSON file from:")
    print("     /tmp/qaic_matmul_profiling/<timestamp>-<PID>/")
    print()
    print("The trace shows:")
    print("  - Memory copy operations (host <-> device)")
    print("  - Kernel execution timing")
    print("  - Synchronization events")
    print()
    print("Profiling API functions used:")
    print("  - qaic_start_profiling(ctx, level, type, prefix, dir)")
    print("  - qaic_stop_profiling(ctx)")
    print("  - qaic_is_profiling_active(ctx)")
    print()
    print("Available profiling types:")
    print("  - QAIC_PROFILING_INFERENCE_LATENCY_TYPE (0x01)")
    print(
        "  - QAIC_PROFILING_INFERENCE_TRACE_TYPE (0x02) - JSON for"
        " chrome://tracing"
    )
    print("  - QAIC_PROFILING_INFERENCE_RAW_DEVICE_STATS_TYPE (0x03)")
    print_separator()

    assert_equal(errors, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
