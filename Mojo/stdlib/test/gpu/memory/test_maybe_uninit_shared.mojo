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
"""Tests initializing `Array.uninitialized()` storage in shared memory."""

from std.testing import assert_equal

from max.gpu import barrier, thread_idx
from max.gpu.host import DeviceContext

comptime THREADS = 32


# In each kernel thread 0 initializes the shared storage, and after the
# barrier every thread reads it back.


def span_init_with_kernel(output: MutPointer[Int32, MutUnsafeUntrackedOrigin]):
    @__address_space(.shared)
    var storage = Array[Int32, THREADS].uninitialized()
    if thread_idx.x == 0:
        _ = Span(storage).unsafe_init_with(lambda i: Int32(i * 2))
    barrier()

    # SAFETY: Thread 0 initialized every element before the barrier.
    var values = Span(storage).unsafe_assume_init()
    comptime assert type_of(values).address_space == .shared
    var i = Int(thread_idx.x)
    output.unsafe_offset(i).unsafe_store(values[i])


def triple_unless_negative(i: Int) raises Int -> Int32:
    if i < 0:
        raise i
    return Int32(i * 3)


def raise_at_two(i: Int) raises Int -> Int32:
    if i == 2:
        raise i
    return Int32(i)


def span_init_with_raising_kernel(
    output: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    raised_at: MutPointer[Int32, MutUnsafeUntrackedOrigin],
):
    @__address_space(.shared)
    var storage = Array[Int32, THREADS].uninitialized()
    if thread_idx.x == 0:
        try:
            _ = Span(storage).unsafe_init_with(raise_at_two)
        except e:
            raised_at.unsafe_store(Int32(e))
        try:
            _ = Span(storage).unsafe_init_with(triple_unless_negative)
        except:
            raised_at.unsafe_store(-1)
    barrier()

    # SAFETY: Thread 0's second `unsafe_init_with()` initialized every element
    # before the barrier.
    var values = Span(storage).unsafe_assume_init()
    var i = Int(thread_idx.x)
    output.unsafe_offset(i).unsafe_store(values[i])


def span_init_copy_from_kernel(
    output: MutPointer[Int32, MutUnsafeUntrackedOrigin]
):
    @__address_space(.shared)
    var storage = Array[Int32, THREADS].uninitialized()
    if thread_idx.x == 0:
        var source = Array[Int32, THREADS](fill_with=lambda i: Int32(i + 1))
        _ = Span(storage).unsafe_init_copy_from(source)
    barrier()

    # SAFETY: Thread 0 initialized every element before the barrier.
    var values = Span(storage).unsafe_assume_init()
    var i = Int(thread_idx.x)
    output.unsafe_offset(i).unsafe_store(values[i])


def pointer_write_kernel(output: MutPointer[Int32, MutUnsafeUntrackedOrigin]):
    @__address_space(.shared)
    var storage = Array[Int32, 4].uninitialized()
    # SAFETY: Thread 0 writes every element before any thread reads one.
    var ptr = storage.ptr().unsafe_assume_init()
    comptime assert type_of(ptr).address_space == .shared
    if thread_idx.x == 0:
        # SAFETY: The elements are uninitialized `Int32`s, so there is nothing
        # to destroy.
        ptr.unsafe_write(1)
        ptr.unsafe_offset(1).unsafe_write(copy=2)
        ptr.unsafe_offset(2).unsafe_write(init_with=lambda () -> Int32: 3)
        ptr.unsafe_offset(3).write(4)
    barrier()

    var i = Int(thread_idx.x)
    output.unsafe_offset(i).unsafe_store(ptr.unsafe_offset(i % 4)[])


def parametric_address_space_kernel[
    address_space: AddressSpace
](output: MutPointer[Int32, MutUnsafeUntrackedOrigin]):
    @__address_space(address_space)
    var storage = Array[Int32, 1].uninitialized()
    # SAFETY: Thread 0 writes the element before any thread reads it.
    var ptr = storage.ptr().unsafe_assume_init()
    comptime assert type_of(ptr).address_space == address_space
    if thread_idx.x == 0:
        ptr.write(7)
    barrier()

    output.unsafe_offset(Int(thread_idx.x)).unsafe_store(ptr[])


def test_span_init_with() raises:
    with DeviceContext() as ctx:
        var out_device = ctx.enqueue_create_buffer[.int32](THREADS)
        ctx.enqueue_function[span_init_with_kernel](
            out_device, grid_dim=1, block_dim=THREADS
        )
        ctx.synchronize()
        with out_device.map_to_host() as out_host:
            for i in range(THREADS):
                assert_equal(
                    out_host[i], Int32(i * 2), msg=String("thread ", i)
                )


def test_span_init_with_raising() raises:
    with DeviceContext() as ctx:
        var out_device = ctx.enqueue_create_buffer[.int32](THREADS)
        var raised_at_device = ctx.enqueue_create_buffer[.int32](1)
        ctx.enqueue_function[span_init_with_raising_kernel](
            out_device, raised_at_device, grid_dim=1, block_dim=THREADS
        )
        ctx.synchronize()
        with raised_at_device.map_to_host() as raised_at_host:
            assert_equal(raised_at_host[0], 2)
        with out_device.map_to_host() as out_host:
            for i in range(THREADS):
                assert_equal(
                    out_host[i], Int32(i * 3), msg=String("thread ", i)
                )


def test_span_init_copy_from() raises:
    with DeviceContext() as ctx:
        var out_device = ctx.enqueue_create_buffer[.int32](THREADS)
        ctx.enqueue_function[span_init_copy_from_kernel](
            out_device, grid_dim=1, block_dim=THREADS
        )
        ctx.synchronize()
        with out_device.map_to_host() as out_host:
            for i in range(THREADS):
                assert_equal(
                    out_host[i], Int32(i + 1), msg=String("thread ", i)
                )


def test_pointer_write() raises:
    with DeviceContext() as ctx:
        var out_device = ctx.enqueue_create_buffer[.int32](THREADS)
        ctx.enqueue_function[pointer_write_kernel](
            out_device, grid_dim=1, block_dim=THREADS
        )
        ctx.synchronize()
        with out_device.map_to_host() as out_host:
            for i in range(THREADS):
                assert_equal(
                    out_host[i], Int32(i % 4 + 1), msg=String("thread ", i)
                )


def test_parametric_address_space() raises:
    with DeviceContext() as ctx:
        var out_device = ctx.enqueue_create_buffer[.int32](THREADS)
        ctx.enqueue_function[parametric_address_space_kernel[.shared]](
            out_device, grid_dim=1, block_dim=THREADS
        )
        ctx.synchronize()
        with out_device.map_to_host() as out_host:
            for i in range(THREADS):
                assert_equal(out_host[i], 7, msg=String("thread ", i))


# The kernels only build for a GPU, so the tests are listed here rather than
# discovered from every function in the module.
def main() raises:
    test_span_init_with()
    test_span_init_with_raising()
    test_span_init_copy_from()
    test_pointer_write()
    test_parametric_address_space()
