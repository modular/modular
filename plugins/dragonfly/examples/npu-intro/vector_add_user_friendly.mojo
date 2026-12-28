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
"""NPU User-Friendly Kernel Pattern Example.

This example demonstrates the recommended pattern for writing NPU kernels
with clean, user-friendly signatures.

Write your kernel with simple Pointer parameters, then pass it to
compile_function[your_kernel] - QAIC wrapping is automatic!

Benefits of this pattern:
- Computation logic is clean and reusable
- No entry_config boilerplate in your algorithms
- Work distribution uses intuitive parameterless functions
- Automatic buffer extraction based on type parameters
- Easy to test computation logic separately
"""

from max.gpu.host import DeviceContext

from qaic_max.target import (
    npu_work_range,
)
from qaic_max import NPUExecutionConfiguration

# Vector data type and size
comptime float_dtype = DType.float32
comptime VECTOR_SIZE = 1024

# NPU execution configuration
comptime NUM_CORES = 8
comptime THREAD_MASK = 0x03  # 2 threads per core = 16 total workers


# ===-----------------------------------------------------------------------===#
# User-Friendly Kernel
# ===-----------------------------------------------------------------------===#
#
# Write your kernel with clean Pointer parameters. The make_npu_wrapper
# will automatically extract buffers from the QAIC pointer_array and call
# your function with the typed pointers.
#
# Note:
# - Simple pointer parameters (no entry_config, no pointer_array)
# - Uses parameterless npu_work_range() for work distribution
# - This function is reusable and easy to test


def vector_add_kernel(
    lhs: Pointer[Float32, MutUnsafeAnyOrigin],
    rhs: Pointer[Float32, MutUnsafeAnyOrigin],
    result: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """User-friendly vector addition kernel.

    This is the actual computation logic you care about.
    Uses parameterless NPU primitives for work distribution.
    """
    # Get work range - no entry_config needed!
    var (start, end) = npu_work_range(VECTOR_SIZE)

    # Simple computation loop
    for i in range(start, end):
        result.unsafe_offset(i)[] = (
            lhs.unsafe_offset(i)[] + rhs.unsafe_offset(i)[]
        )


# ===-----------------------------------------------------------------------===#
# Main
# ===-----------------------------------------------------------------------===#


def main() raises:
    print("=" * 60)
    print("NPU User-Friendly Kernel Pattern Example")
    print("=" * 60)
    print()
    print("This example demonstrates using compile_function to")
    print("auto-generate QAIC wrappers from clean kernel signatures.")
    print()
    print("Vector size:", VECTOR_SIZE)
    print(
        "NPU config:",
        NUM_CORES,
        "cores x 2 threads =",
        NUM_CORES * 2,
        "workers",
    )
    print()

    # Create QAIC DeviceContext
    var ctx = DeviceContext.qaic(device_id=0)
    print("QAIC device context created")

    # Allocate device buffers
    var lhs_device = ctx.enqueue_create_buffer[float_dtype](VECTOR_SIZE)
    var rhs_device = ctx.enqueue_create_buffer[float_dtype](VECTOR_SIZE)
    var result_device = ctx.enqueue_create_buffer[float_dtype](VECTOR_SIZE)

    # Allocate host buffers
    var lhs_host = List(
        length=VECTOR_SIZE, fill_with=lambda (i: Int) -> Float32: Float32(i)
    )
    var rhs_host = List(
        length=VECTOR_SIZE, fill_with=lambda (i: Int) -> Float32: Float32(i * 2)
    )
    var result_host = List(length=VECTOR_SIZE, fill=Float32(0))

    print("Input initialized: lhs[i] = i, rhs[i] = 2*i")
    print("Expected output: out[i] = 3*i")

    # Copy to device
    ctx.enqueue_copy(lhs_device, lhs_host)
    ctx.enqueue_copy(rhs_device, rhs_host)
    ctx.synchronize()

    # Compile and run - compile_function auto-wraps user kernels for NPU
    print("\nCompiling kernel...")
    var kernel_func = ctx.compile_function[vector_add_kernel]()
    print("Kernel compiled")

    print("Executing...")
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=NUM_CORES, core_thread_mask=THREAD_MASK
        ),
        kernel_func,
        lhs_device,
        rhs_device,
        result_device,
    )
    ctx.synchronize()
    print("Execution complete")

    # Copy results back
    ctx.enqueue_copy(result_host, result_device)
    ctx.synchronize()

    # Validate
    print("\nValidating results...")
    var errors = 0
    for i in range(VECTOR_SIZE):
        var expected = Float32(i * 3)  # lhs[i] + rhs[i] = i + 2*i = 3*i
        if result_host[i] != expected:
            if errors < 5:
                print(
                    "  Error at [",
                    i,
                    "]: expected",
                    expected,
                    "got",
                    result_host[i],
                )
            errors += 1

    if errors == 0:
        print("All", VECTOR_SIZE, "elements correct!")
        print()
        print("=" * 60)
        print("SUCCESS!")
        print("=" * 60)
        print()
        print("Key takeaways:")
        print("  1. Kernel (vector_add_kernel) has clean Pointer signature")
        print("  2. compile_function auto-generates QAIC boilerplate")
        print("  3. Parameterless npu_work_range() handles work distribution")
        print("  4. No manual wrapper code needed!")
    else:
        print("Found", errors, "errors!")
        print()
        print("=" * 60)
        print("FAILED!")
        print("=" * 60)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = lhs_host^
    _ = rhs_host^
