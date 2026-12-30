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
"""Test passing a scalar value directly to enqueue_function.

Demonstrates that kernel parameters of scalar type (e.g. Float32) can be
passed by value on the host side. The unified `enqueue_function` detects
the scalar at compile time and auto-uploads it to a temporary device
buffer so that the QAIC JIT buffer map validation passes.
`make_npu_wrapper` then dereferences the FAM slot to recover the value
in device memory.

Kernel: output[i] = input[i] * scale

To run (requires QAIC hardware):
    mojo test_qaic_scalar_arg.mojo
"""

from std.testing import TestSuite, assert_equal

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_work_range

comptime N: Int = 256


# ===-----------------------------------------------------------------------===#
# Kernel
# ===-----------------------------------------------------------------------===#


def scale_kernel(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    scale: Float32,
):
    """Multiplies each element by a scalar: output[i] = input[i] * scale."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        output.unsafe_offset(i)[] = input.unsafe_offset(i)[] * scale


def store_scalars(
    a: Int64,
    b: UInt32,
    c: Int64,
    dst: Pointer[Int64, MutUnsafeUntrackedOrigin],
):
    """Stores its scalar arguments in `dst`."""
    dst.unsafe_offset(0)[] = a
    dst.unsafe_offset(1)[] = Int64(b)
    dst.unsafe_offset(2)[] = c


# ===-----------------------------------------------------------------------===#
# Test
# ===-----------------------------------------------------------------------===#


def test_qaic_scalar_arg() raises:
    var ctx = DeviceContext.qaic(device_id=0)

    var input_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )  # 1, 2, ..., N
    var input_dev = ctx.enqueue_create_buffer[.float32](N)
    var output_dev = ctx.enqueue_create_buffer[.float32](N)
    ctx.enqueue_copy(input_dev, input_host)
    ctx.synchronize()

    # Pass the scale factor directly as a Float32 — no device buffer needed.
    var scale: Float32 = 3.0
    var kernel = ctx.compile_function[scale_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        kernel,
        input_dev,
        output_dev,
        scale,
    )
    ctx.synchronize()

    var output_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(output_host, output_dev)
    ctx.synchronize()

    var errors = 0
    for i in range(N):
        var expected = Float32(i + 1) * scale
        if abs(output_host[i] - expected) > Float32(0.001):
            errors += 1

    # This list's last use is an async copy; keep it alive past the sync.
    _ = input_host^

    if errors == 0:
        print("SCALAR ARG TEST PASSED: all", N, "elements correct")
    else:
        print("SCALAR ARG TEST FAILED:", errors, "errors out of", N)
    assert_equal(errors, 0)


def test_qaic_8_byte_scalars() raises:
    """8-byte scalars reach the kernel intact wherever the runtime places
    them: it packs inline arguments at 4-byte granularity with no 8-byte
    alignment, and `c` sits 12 bytes after `a`, so one of the two is always
    at an address that isn't 8-byte aligned."""
    var ctx = DeviceContext.qaic(device_id=0)
    var dst_dev = ctx.enqueue_create_buffer[.int64](3)
    ctx.enqueue_memset(dst_dev, 0)

    comptime a = Int64(0x1122334455667788)
    comptime b = UInt32(0xA1B2C3D4)
    comptime c = Int64(-0x0102030405060708)
    var kernel = ctx.compile_function[store_scalars]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        kernel,
        a,
        b,
        c,
        dst_dev,
    )

    var words = List[Int64](length=3, fill=0)
    ctx.enqueue_copy(words.unsafe_ptr(), dst_dev)
    ctx.synchronize()
    assert_equal(words[0], a)
    assert_equal(words[1], Int64(b))
    assert_equal(words[2], c)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
