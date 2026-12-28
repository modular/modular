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
"""QAIC smoke test: minimal vector-add proving the full QAIC stack works.

Demonstrates the recommended high-level pattern for QAIC tests:
1. Check hardware availability (skip gracefully if absent)
2. Define a user-friendly kernel (Pointer args, no entry_config)
3. Use DeviceContext high-level API (enqueue_create_buffer, enqueue_copy,
   compile_function, enqueue_function)
4. Verify results

The test-specific code (kernel + verification) is under 20 lines.
All boilerplate (device init, buffer management) uses the high-level API.

To run (requires QAIC hardware):
    mojo test_qaic_smoke.mojo
"""

from std.testing import TestSuite, assert_equal

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_work_range


# ===-----------------------------------------------------------------------===#
# Kernel
# ===-----------------------------------------------------------------------===#


def add_kernel(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    b: Pointer[Float32, MutUnsafeAnyOrigin],
    c: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Vector addition: c[i] = a[i] + b[i]."""
    var (start, end) = npu_work_range(256)
    for i in range(start, end):
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]


# ===-----------------------------------------------------------------------===#
# Test
# ===-----------------------------------------------------------------------===#


def test_qaic_smoke() raises:
    # Use a single DeviceContext for both availability check and test execution.
    # Creating a separate probe context corrupts the shared Device's
    # MemoryManager state for subsequent contexts (GEX-XXXX).
    var n = 256
    var ctx = DeviceContext.qaic()

    # Allocate device buffers
    var a_dev = ctx.enqueue_create_buffer[.float32](n)
    var b_dev = ctx.enqueue_create_buffer[.float32](n)
    var c_dev = ctx.enqueue_create_buffer[.float32](n)

    # Prepare host data: a[i] = i, b[i] = 2*i
    var a_host = List(
        length=n, fill_with=lambda (i: Int) -> Float32: Float32(i)
    )
    var b_host = List(
        length=n, fill_with=lambda (i: Int) -> Float32: Float32(2 * i)
    )

    # Copy to device, compile, execute
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.synchronize()

    var func = ctx.compile_function[add_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        a_dev,
        b_dev,
        c_dev,
    )
    ctx.synchronize()

    # Copy results back and verify: c[i] == 3*i
    var c_host = List(length=n, fill=Float32(0))
    ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()

    var errors = 0
    for i in range(n):
        if abs(c_host[i] - Float32(3 * i)) > 0.001:
            errors += 1

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = b_host^

    if errors == 0:
        print("SMOKE TEST PASSED: all", n, "elements correct")
    else:
        print("SMOKE TEST FAILED:", errors, "errors out of", n)
    assert_equal(errors, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
