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
"""Tests kernels launched across multiple HVX threads.

Each kernel partitions its work with `npu_work_range()`, which reads the
worker id and worker count from qshim, so a 4-thread launch has every
worker write a contiguous quarter of the output. Outputs are pre-filled
with a sentinel: if the dispatch were single-threaded, three quarters
would still hold it.

The two launch paths express the thread count differently. A kernel with
declared arguments takes the hardware dimensions directly, so `block_dim`
*is* the HVX thread mask. A closure takes a logical grid and reaches the
hardware through the `num_cores` / `thread_mask` escape hatches.

To run (requires QAIC hardware):
    mojo test_npu_multithread.mojo
"""

from std.math import exp
from std.testing import TestSuite

from max.gpu.host import DeviceContext, Dim

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_work_range

from qaic_test_utils import alloc_constant, verify_buffer_almost_equal


comptime N: Int = 256
comptime NUM_THREADS: Int = 4
comptime THREAD_MASK: Int = (1 << NUM_THREADS) - 1
comptime SENTINEL: Float32 = -999.0

# HVX register width in float32 elements.
comptime SIMD_WIDTH: Int = 32


def add_kernel(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    b: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Multi-threaded vector addition: output[i] = a[i] + b[i]."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        output.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]


def test_npu_multithread_add() raises:
    var ctx = DeviceContext.qaic(device_id=0)

    var a_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i)
    )
    var b_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(100 + i)
    )

    var a_dev = ctx.enqueue_create_buffer[.float32](N)
    var b_dev = ctx.enqueue_create_buffer[.float32](N)
    var output_dev = ctx.enqueue_create_buffer[.float32](N)
    var sentinel = alloc_constant[.float32](N, SENTINEL)
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.enqueue_copy(output_dev, sentinel)

    var func = ctx.compile_function[add_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=1, core_thread_mask=UInt32(THREAD_MASK)
        ),
        func,
        a_dev,
        b_dev,
        output_dev,
    )

    var output_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(output_host, output_dev)
    ctx.synchronize()

    var expected = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(100 + 2 * i)
    )

    verify_buffer_almost_equal(
        output_host.unsafe_ptr(), expected.unsafe_ptr(), N, atol=0.0001
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = b_host^
    _ = sentinel^


def exp_kernel(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Multi-threaded vector exponential: output[i] = exp(input[i])."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end, SIMD_WIDTH):
        var value = exp(input.unsafe_load[width=SIMD_WIDTH](i))
        output.unsafe_store[width=SIMD_WIDTH](i, value)


def test_npu_multithread_exp() raises:
    var ctx = DeviceContext.qaic(device_id=0)

    var input_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i) / Float32(N)
    )

    var input_dev = ctx.enqueue_create_buffer[.float32](N)
    var output_dev = ctx.enqueue_create_buffer[.float32](N)
    var sentinel = alloc_constant[.float32](N, SENTINEL)
    ctx.enqueue_copy(input_dev, input_host)
    ctx.enqueue_copy(output_dev, sentinel)

    var func = ctx.compile_function[exp_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=1, core_thread_mask=UInt32(THREAD_MASK)
        ),
        func,
        input_dev,
        output_dev,
    )

    var output_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(output_host, output_dev)
    ctx.synchronize()

    var expected = List(
        length=N,
        fill_with=lambda (i: Int) -> Float32: exp(Float32(i) / Float32(N)),
    )

    verify_buffer_almost_equal(
        output_host.unsafe_ptr(), expected.unsafe_ptr(), N, atol=0.0001
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = input_host^
    _ = sentinel^


def test_npu_multithread_closure() raises:
    var ctx = DeviceContext.qaic()

    var input_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )

    var input_dev = ctx.enqueue_create_buffer[.float32](N)
    var output_dev = ctx.enqueue_create_buffer[.float32](N)
    var sentinel = alloc_constant[.float32](N, SENTINEL)
    ctx.enqueue_copy(input_dev, input_host)
    ctx.enqueue_copy(output_dev, sentinel)
    ctx.synchronize()

    var inp = input_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var out = output_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var size: Int32 = Int32(N)

    def kernel() {var inp, var out, var size}:
        var (start, end) = npu_work_range(Int(size))
        for i in range(start, end):
            out.unsafe_offset(i)[] = inp.unsafe_offset(i)[] * 2.0

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func,
        kernel,
        grid_dim=Dim(1),
        block_dim=Dim(1),
        num_cores=1,
        thread_mask=THREAD_MASK,
    )

    _ = input_dev

    var output_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(output_host, output_dev)
    ctx.synchronize()

    var expected = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1) * 2.0
    )

    verify_buffer_almost_equal(
        output_host.unsafe_ptr(), expected.unsafe_ptr(), N
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = input_host^
    _ = sentinel^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
