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

from asyncrt_test_utils import create_test_device_context
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max.gpu.host import HostRegisterFlags
from max.gpu import global_idx
from std.sys import size_of
from std.memory import Layout, alloc
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

# Metal aliases whole VM pages, so a wrapped range must be page-aligned and a
# page multiple, and `Layout` carries its alignment as a parameter rather than
# an argument. 16 KiB is the largest page macOS reports and every smaller page
# size divides it, so one constant is page-exact on every host. CUDA and HIP
# accept any range.
comptime _PAGE_BYTES = 16 * 1024
comptime _PageLayout = Layout[Float32, alignment=.of_bytes[_PAGE_BYTES]()]
comptime _COUNT = _PAGE_BYTES // size_of[Float32]()
comptime _BIG_BYTES = 64 * 1024 * 1024


def test_wrap_host_memory_round_trip() raises:
    var ctx = create_test_device_context()

    var src_alloc = alloc(_PageLayout(length=_COUNT)).into_managed()
    var dst_alloc = alloc(_PageLayout(length=_COUNT)).into_managed()
    var src = src_alloc.unsafe_ptr()
    var dst = dst_alloc.unsafe_ptr()

    for i in range(_COUNT):
        src.unsafe_offset(i).unsafe_store(Float32(i))
        dst.unsafe_offset(i).unsafe_store(Float32(0))

    var wrapped_src = ctx.wrap_host_memory[.float32](src, _COUNT)
    var wrapped_dst = ctx.wrap_host_memory[.float32](dst, _COUNT)
    assert_equal(len(wrapped_src), _COUNT)

    # Without this the copies below still pass by falling back to a memcpy of
    # the unwrapped host pointer, proving nothing about the wrap.
    # Only CUDA maps a registered range back at the host address.
    if ctx.api() == "cuda":
        assert_true(wrapped_src.unsafe_ptr() == src)
    else:
        assert_true(wrapped_src.unsafe_ptr() != src)

    var dev = ctx.enqueue_create_buffer[.float32](_COUNT)
    wrapped_src.enqueue_copy_to(dev)
    dev.enqueue_copy_to(wrapped_dst)
    ctx.synchronize()

    for i in range(_COUNT):
        assert_equal(dst.unsafe_offset(i).unsafe_load(), Float32(i))

    # The wrap is non-owning, so these must outlive the copies above: `src`'s
    # last use is the assert, which precedes the DMA.
    _ = src_alloc^
    _ = dst_alloc^
    print("Done")


def test_wrap_host_memory_leaves_pages_to_caller() raises:
    var ctx = create_test_device_context()

    var allocation = alloc(_PageLayout(length=_COUNT)).into_managed()
    var ptr = allocation.unsafe_ptr()
    for i in range(_COUNT):
        ptr.unsafe_offset(i).unsafe_store(Float32(i))

    # The wrap grants access only, so dropping it must leave the pages intact
    # and still the caller's to free.
    var wrapped = ctx.wrap_host_memory[.float32](ptr, _COUNT)
    _ = wrapped^
    ctx.synchronize()

    for i in range(_COUNT):
        assert_equal(ptr.unsafe_offset(i).unsafe_load(), Float32(i))

    _ = allocation^
    print("Done")


def test_wrap_host_memory_rejects_bad_arguments() raises:
    var ctx = create_test_device_context()
    var allocation = alloc(_PageLayout(length=_COUNT)).into_managed()
    # The legacy build has no size check of its own; the driver refuses the
    # wrapped huge size instead.
    comptime if use_legacy_backend():
        with assert_raises():
            _ = ctx.wrap_host_memory[.float32](allocation.unsafe_ptr(), -1)
    else:
        with assert_raises(contains="size is negative"):
            _ = ctx.wrap_host_memory[.float32](allocation.unsafe_ptr(), -1)


def test_io_memory_registration_releases_pages() raises:
    var ctx = create_test_device_context()
    var allocation = alloc(_PageLayout(length=_COUNT)).into_managed()
    var ptr = allocation.unsafe_ptr()

    # A high bit must reach the backend without being narrowed to a bool.
    with assert_raises(contains="registration flags"):
        _ = ctx.wrap_host_memory[.float32](
            ptr, _COUNT, flags=HostRegisterFlags(1 << 31)
        )

    # CUDA rejects RAM tagged as I/O and Metal has no I/O registration.
    # Some HIP drivers accept the range, so exercise teardown there too.
    var accepted = False
    try:
        var io = ctx.wrap_host_memory[.float32](
            ptr, _COUNT, flags=HostRegisterFlags.IO_MEMORY
        )
        accepted = True
        _ = io^
    except e:
        var message = String(e)
        if ctx.api() == "metal":
            assert_true("not supported" in message, message)
        else:
            assert_true(
                "call failed" in message
                or "hipHostGetDevicePointer" in message
                or "failed to register host memory" in message,
                message,
            )
    if accepted:
        assert_equal(ctx.api(), "hip")
        ctx.synchronize()
        ctx.synchronize()

    # Both paths must leave the range available for a normal registration.
    var page = ctx.wrap_host_memory[.float32](ptr, _COUNT)
    var view = page.create_sub_buffer[.float32](1, 1)
    _ = page^
    var owner = view.context_unknown()
    _ = view^
    owner.synchronize()
    owner.synchronize()
    var again = ctx.wrap_host_memory[.float32](ptr, _COUNT)
    _ = again^
    ctx.synchronize()
    _ = allocation^


def test_drop_after_enqueue_keeps_the_copy_valid() raises:
    # A large copy is likely still queued when the wrapped buffer drops, so
    # an unregister that skipped the wait would likely corrupt it. A pass
    # alone does not prove the ordering: the copy may finish first.
    comptime count = _BIG_BYTES // size_of[Float32]()
    var ctx = create_test_device_context()
    var allocation = alloc(_PageLayout(length=count)).into_managed()
    var ptr = allocation.unsafe_ptr()
    for i in range(count):
        ptr.unsafe_offset(i).unsafe_store(Float32(i))

    var dev = ctx.enqueue_create_buffer[.float32](count)
    # The copy is the buffer's last use, so it drops with the copy still
    # queued and no synchronize before the drop.
    ctx.enqueue_copy(dev, ctx.wrap_host_memory[.float32](ptr, count))
    ctx.synchronize()

    with dev.map_to_host() as host:
        for i in range(count):
            assert_equal(host[i], Float32(i))
    var again = ctx.wrap_host_memory[.float32](ptr, count)
    _ = again^
    ctx.synchronize()
    _ = dev^
    _ = allocation^


def test_reregister_after_draining_every_context() raises:
    var ctx = create_test_device_context()
    var other = create_test_device_context()
    var allocation = alloc(_PageLayout(length=_COUNT)).into_managed()
    var ptr = allocation.unsafe_ptr()

    var wrapped = ctx.wrap_host_memory[.float32](ptr, _COUNT)
    var dev = other.enqueue_create_buffer[.float32](_COUNT)
    other.enqueue_copy(dev, wrapped)
    # The caller drains every context that used the range, then drops it.
    other.synchronize()
    ctx.synchronize()
    _ = wrapped^
    ctx.synchronize()
    other.synchronize()

    var again = ctx.wrap_host_memory[.float32](ptr, _COUNT)
    _ = again^
    ctx.synchronize()
    _ = dev^
    _ = allocation^


def _vec_add(
    in0: Pointer[Float32, ImmAnyOrigin],
    in1: Pointer[Float32, ImmAnyOrigin],
    output: Pointer[Float32, MutAnyOrigin],
    len_dev: Int32,
):
    # `Int` is not device-passable; widen the fixed-width arg.
    var length = Int(len_dev)
    var tid = global_idx.x
    if tid >= length:
        return
    output.unsafe_offset(tid)[] = (
        in0.unsafe_offset(tid)[] + in1.unsafe_offset(tid)[]
    )


def test_wrap_host_memory_feeds_kernel_via_device_pointer() raises:
    """A wrapped range is a kernel operand, reached through a `DevicePointer`.

    The kernel writes through it and the caller reads the result from its own
    pages, with no copy back.
    """
    var ctx = create_test_device_context()

    comptime block_dim = 32
    var out_alloc = alloc(_PageLayout(length=_COUNT)).into_managed()
    var out_ptr = out_alloc.unsafe_ptr()
    for i in range(_COUNT):
        out_ptr.unsafe_offset(i).unsafe_store(Float32(0))

    var in0 = ctx.enqueue_create_buffer[.float32](_COUNT)
    var in1 = ctx.enqueue_create_buffer[.float32](_COUNT)
    with in0.map_to_host() as in0_host, in1.map_to_host() as in1_host:
        for i in range(_COUNT):
            in0_host[i] = Float32(i)
            in1_host[i] = Float32(2 * i + 1)

    var wrapped_out = ctx.wrap_host_memory[.float32](out_ptr, _COUNT)

    var kernel = ctx.compile_function[_vec_add]()
    ctx.enqueue_function(
        kernel,
        in0.device_ptr(),
        in1.device_ptr(),
        wrapped_out.device_ptr(),
        Int32(_COUNT),
        grid_dim=(_COUNT // block_dim),
        block_dim=block_dim,
    )
    ctx.synchronize()

    for i in range(_COUNT):
        assert_equal(
            out_ptr.unsafe_offset(i).unsafe_load(),
            Float32(i) + Float32(2 * i + 1),
        )

    # `DevicePointer` is a non-owning view, so the buffers it borrows must
    # outlive the enqueued kernel.
    _ = in0^
    _ = in1^
    _ = wrapped_out^
    _ = out_alloc^
    print("Done")


def main() raises:
    # TODO(MOCO-2556): Use automatic discovery when it can handle global_idx.
    var suite = TestSuite()

    suite.test[test_wrap_host_memory_round_trip]()
    suite.test[test_wrap_host_memory_leaves_pages_to_caller]()
    suite.test[test_wrap_host_memory_rejects_bad_arguments]()
    suite.test[test_io_memory_registration_releases_pages]()
    suite.test[test_drop_after_enqueue_keeps_the_copy_valid]()
    suite.test[test_reregister_after_draining_every_context]()
    suite.test[test_wrap_host_memory_feeds_kernel_via_device_pointer]()

    suite^.run()
