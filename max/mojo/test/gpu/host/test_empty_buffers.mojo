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
"""Tests that zero-length device and host buffers work like other buffers.

An empty buffer has no storage, but code that sizes its buffers from the
problem shape creates, copies, fills and frees them like any other. Both
`DeviceContext` backends must accept them.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.testing import assert_equal, TestSuite


def test_empty_device_buffer() raises:
    with DeviceContext() as ctx:
        var dev = ctx.enqueue_create_buffer[.float32](0)
        assert_equal(len(dev), 0)
        _ = dev.unsafe_ptr()
        dev.enqueue_fill(1.0)
        ctx.enqueue_memset(dev, 2.0)
        var other = ctx.enqueue_create_buffer[.float32](0)
        ctx.enqueue_copy(other, dev)
        dev.enqueue_copy_to(other)
        var empty = DeviceBuffer[.float32].empty(ctx)
        assert_equal(len(empty), 0)
        ctx.enqueue_copy(empty, dev)
        ctx.synchronize()


def test_empty_device_buffer_take_ptr() raises:
    with DeviceContext() as ctx:
        var dev = ctx.enqueue_create_buffer[.float32](0)
        var ptr = Int(dev.unsafe_ptr())
        # An empty buffer owns no memory, so the caller has nothing to free.
        assert_equal(Int(dev^.take_ptr()), ptr)
        ctx.synchronize()


def test_empty_host_buffer() raises:
    with DeviceContext() as ctx:
        var host = ctx.enqueue_create_host_buffer[.float32](0)
        assert_equal(len(host), 0)
        _ = host.unsafe_ptr()
        assert_equal(len(host.as_span()), 0)
        host.enqueue_fill(1.0)
        ctx.enqueue_memset(host, 2.0)
        var other = ctx.enqueue_create_host_buffer[.float32](0)
        ctx.enqueue_copy(other, host)
        ctx.synchronize()


def test_empty_copies_between_device_and_host() raises:
    with DeviceContext() as ctx:
        var dev = ctx.enqueue_create_buffer[.float32](0)
        var host = ctx.enqueue_create_host_buffer[.float32](0)
        ctx.enqueue_copy(dev, host)
        ctx.enqueue_copy(host, dev)
        host.enqueue_copy_to(dev)
        dev.enqueue_copy_to(host)
        var values = List[Float32]()
        ctx.enqueue_copy(dev, Span(values))
        ctx.enqueue_copy(Span(values), dev)
        ctx.synchronize()


def test_empty_sub_buffers() raises:
    with DeviceContext() as ctx:
        var dev = ctx.enqueue_create_buffer[.float32](4)
        var host = ctx.enqueue_create_host_buffer[.float32](4)
        for i in range(4):
            host[i] = Float32(i)
        ctx.enqueue_copy(dev, host)

        var dev_tail = dev.create_sub_buffer[.float32](4, 0)
        var host_tail = host.create_sub_buffer[.float32](4, 0)
        assert_equal(len(dev_tail), 0)
        assert_equal(len(host_tail), 0)
        dev_tail.enqueue_fill(-1.0)
        host_tail.enqueue_fill(-1.0)
        ctx.enqueue_copy(dev_tail, host_tail)
        ctx.enqueue_copy(host_tail, dev_tail)

        var empty_dev = ctx.enqueue_create_buffer[.float32](0)
        var empty_host = ctx.enqueue_create_host_buffer[.float32](0)
        assert_equal(len(empty_dev.create_sub_buffer[.float32](0, 0)), 0)
        assert_equal(len(empty_host.create_sub_buffer[.float32](0, 0)), 0)

        # The empty views left the parents' data alone.
        ctx.enqueue_copy(host, dev)
        ctx.synchronize()
        for i in range(4):
            assert_equal(host[i], Float32(i))


def test_empty_wrap_of_null_pointer() raises:
    # Kernels reach this through `TileTensor.to_device_buffer` on the null
    # tensor that an absent `OptionalReg` holds. `unsafe_from_address`
    # refuses address 0, so build the pointer from the address's bytes.
    var address = 0
    var null = Pointer(to=address).unsafe_bitcast[
        Pointer[UInt32, MutUnsafeUntrackedOrigin]
    ]()[]
    with DeviceContext() as ctx:
        var dev = DeviceBuffer[.uint32](ctx, null, 0, owning=False)
        assert_equal(len(dev), 0)
        # Both backends keep the null pointer. A TMA descriptor over the
        # buffer requires an aligned address, and null is one.
        assert_equal(Int(dev.unsafe_ptr()), 0)
        dev.enqueue_fill(1)
        assert_equal(len(dev.create_sub_buffer[.uint32](0, 0)), 0)
        ctx.synchronize()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
