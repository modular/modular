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
"""Tests for the Mojo HAL bindings using a mock plugin.

Exercises the full HAL lifecycle (Driver -> Device -> Context) against a
lightweight C mock that implements the M_driver_* API without GPU hardware.
This catches FFI signature mismatches, status code drift, and basic error
handling paths.
"""

from std.memory import ImmOpaquePointer
from std.sys import align_of, size_of
from std.sys.info import CompilationTarget
from std.os import getenv, setenv, unsetenv
from max._driver import Driver, copy, fill, set_memory
from max.gpu.host.info import default_accelerator
from max._driver.max_license.hal.context import Context
from max._driver.max_license.hal.device import (
    Device,
)
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.stream import Stream
from max._driver.max_license.hal.event import Event, EVENT_FLAG_CPU_VISIBLE
from max._driver.max_license.hal.extensions.peer_access import (
    RawPluginPeerAccess,
)
from max._driver.max_license.hal.extensions.trace_capture import (
    RawPluginTraceCapture,
)
from max._driver.max_license.hal.extensions.completion_flag import (
    RawPluginCompletionFlag,
)
from max._driver.max_license.hal.extensions.traits import (
    extension,
    try_extension,
)
from max._driver.max_license.hal.kernel_args import DenseArgPacker
from max.gpu.host._launch_args import _IdentityWrapper
from max._driver.max_license.hal.status import (
    STATUS_SUCCESS,
    STATUS_INCOMPATIBLE_VERSION,
    STATUS_UNKNOWN_ERROR,
    STATUS_ARGUMENT_OUT_OF_RANGE,
    STATUS_UNKNOWN_PROPERTY_NAME,
    STATUS_NO_DEVICES,
    STATUS_BAD_DRIVER,
    STATUS_BAD_DEVICE,
    STATUS_BAD_CONTEXT,
    STATUS_BAD_MEMORY,
    STATUS_BAD_QUEUE,
    STATUS_BAD_EVENT,
    STATUS_BAD_FUNCTION,
    STATUS_OUT_OF_MEMORY,
    STATUS_INVALID_ARG,
    STATUS_INCOMPATIBLE,
    STATUS_BAD_BUNDLE,
    STATUS_EXECUTE_MODE_NOT_SUPPORTED,
    STATUS_UNSUPPORTED,
    STATUS_UNIMPLEMENTED,
)
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def _get_plugin_spec() -> String:
    return getenv("MODULAR_DRIVER_PLUGINS")


# ===-----------------------------------------------------------------------===#
# Status code value tests
# ===-----------------------------------------------------------------------===#


def test_status_code_values() raises:
    assert_equal(Int(STATUS_SUCCESS), 0)
    assert_equal(Int(STATUS_INCOMPATIBLE_VERSION), -1)
    assert_equal(Int(STATUS_UNKNOWN_ERROR), -2)
    assert_equal(Int(STATUS_ARGUMENT_OUT_OF_RANGE), -3)
    assert_equal(Int(STATUS_UNKNOWN_PROPERTY_NAME), -4)
    assert_equal(Int(STATUS_NO_DEVICES), -5)
    assert_equal(Int(STATUS_BAD_DRIVER), -6)
    assert_equal(Int(STATUS_BAD_DEVICE), -7)
    assert_equal(Int(STATUS_BAD_CONTEXT), -8)
    assert_equal(Int(STATUS_BAD_MEMORY), -9)
    assert_equal(Int(STATUS_BAD_QUEUE), -10)
    assert_equal(Int(STATUS_BAD_EVENT), -11)
    assert_equal(Int(STATUS_BAD_FUNCTION), -12)
    assert_equal(Int(STATUS_OUT_OF_MEMORY), -13)
    assert_equal(Int(STATUS_INVALID_ARG), -14)
    assert_equal(Int(STATUS_INCOMPATIBLE), -15)
    assert_equal(Int(STATUS_BAD_BUNDLE), -16)
    assert_equal(Int(STATUS_EXECUTE_MODE_NOT_SUPPORTED), -17)
    assert_equal(Int(STATUS_UNSUPPORTED), -19)
    assert_equal(Int(STATUS_UNIMPLEMENTED), -20)


# ===-----------------------------------------------------------------------===#
# Driver lifecycle tests
# ===-----------------------------------------------------------------------===#


def test_driver_create() raises:
    var device_count: Int
    try:
        var driver = Driver.create(_get_plugin_spec())
        device_count = Int(driver[].device_count())
    except e:
        raise Error(String(e))
    assert_equal(device_count, 2)


def test_driver_device_enumeration() raises:
    var ok = True
    try:
        var device_count: Int
        var driver = Driver.create(_get_plugin_spec())
        device_count = Int(driver[].device_count())
        for i in range(device_count):
            var device = driver[].get_accelerator(Int64(i))
            if Int(device[]._core[].id) != i:
                ok = False
    except e:
        raise Error(String(e))
    assert_true(ok, "device ID mismatch during enumeration")


def test_device_host_unified() raises:
    # The mock models a discrete accelerator.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_accelerator(Int64(0))
    assert_false(device[].is_host_unified())


def test_device_budgets_from_free_memory_unset() raises:
    # The mock leaves the property out, so the runtime picks its own budget.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_accelerator(Int64(0))
    assert_false(device[].budgets_from_free_memory())


def test_device_max_queues_per_context_unset() raises:
    # The mock leaves the property out, so it sets no queue limit.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_accelerator(Int64(0))
    assert_false(Bool(device[].max_queues_per_context()))


def test_device_suballocation_properties() raises:
    # The mock answers both only when MOCK_RUNTIME_SUBALLOCATION is set.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_accelerator(Int64(0))
    assert_false(device[].runtime_suballocation())
    with assert_raises(contains="no allocation_alignment"):
        _ = device[].allocation_alignment()
    _ = setenv("MOCK_RUNTIME_SUBALLOCATION", "1")
    assert_true(device[].runtime_suballocation())
    assert_equal(device[].allocation_alignment(), 256)
    _ = setenv("MOCK_RUNTIME_SUBALLOCATION", "0")
    assert_false(device[].runtime_suballocation())
    _ = unsetenv("MOCK_RUNTIME_SUBALLOCATION")


def test_device_suballocation_property_errors() raises:
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_accelerator(Int64(0))
    _ = setenv("MOCK_RUNTIME_SUBALLOCATION", "error")
    with assert_raises(contains="runtime_suballocation"):
        _ = device[].runtime_suballocation()
    with assert_raises(contains="allocation_alignment"):
        _ = device[].allocation_alignment()
    _ = setenv("MOCK_RUNTIME_SUBALLOCATION", "1")
    _ = setenv("MOCK_ALLOCATION_ALIGNMENT", "0")
    with assert_raises(contains="not a power of two"):
        _ = device[].allocation_alignment()
    _ = setenv("MOCK_ALLOCATION_ALIGNMENT", "96")
    with assert_raises(contains="not a power of two"):
        _ = device[].allocation_alignment()
    _ = setenv("MOCK_ALLOCATION_ALIGNMENT", "none")
    assert_true(device[].runtime_suballocation())
    with assert_raises(contains="no allocation_alignment"):
        _ = device[].allocation_alignment()
    _ = unsetenv("MOCK_ALLOCATION_ALIGNMENT")
    _ = unsetenv("MOCK_RUNTIME_SUBALLOCATION")


def test_invalid_device_id() raises:
    var driver = Driver.create(_get_plugin_spec())
    with assert_raises():
        _ = driver[].get_device[Int64(99)]()


def test_context_create() raises:
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        _ = device[].get_context()
        # Let ctx go out of scope to exercise Context destructor.
    except e:
        raise Error(String(e))


def test_invalid_device_error_message() raises:
    var driver = Driver.create(_get_plugin_spec())
    with assert_raises(contains="Invalid device ID"):
        _ = driver[].get_device[Int64(99)]()


def test_memory_wrap_unwrap() raises:
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var buf = ctx[].alloc_sync(64)
    var addr = ctx[].memory_get_address(buf)
    var wrapped = ctx[].wrap_memory(addr, 64)
    assert_equal(ctx[].memory_get_address(wrapped), addr)
    assert_equal(ctx[].unwrap_memory(wrapped), addr)
    # `wrapped` is non-owning; dropping it frees nothing, and `buf` still
    # owns the allocation.
    _ = wrapped^
    assert_equal(ctx[].memory_get_address(buf), addr)


def _layout_kernel(
    data: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    scale: Float32,
    n: Int64,
    flag: UInt8,
    tail: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    pass


def _pack[
    target: CompilationTarget,
    declared: TypeList[Trait=AnyType, ...],
    HostArgs: TypeList[Trait=RegisterPassable, ...],
    //,
    kernel: def(*args: *declared) thin -> None,
    *Ts: AnyType,
](
    context: Context[target], *args: *Ts, host_args: Tuple[*HostArgs] = ()
) raises -> DenseArgPacker.Packed[
    target, _IdentityWrapper, declared, Ts, HostArgs
]:
    return DenseArgPacker.pack[_IdentityWrapper, declared](
        context, *args, host_args=host_args
    )


def _slot[T: TrivialRegisterPassable](address: ImmOpaquePointer[_]) -> T:
    return address.unsafe_bitcast[T]()[]


def test_dense_arg_packer_slot_layout() raises:
    # The default packer resolves handles to device addresses and encodes
    # everything else as the kernel declares it, one 8-byte-aligned slot per
    # argument; nothing is launched, so the mock's addresses suffice.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var buf = ctx[].alloc_sync(64)
    var address = ctx[].memory_get_address(buf)

    var packed = _pack[_layout_kernel](
        ctx[],
        buf,
        Float32(1.5),
        Int64(7),
        UInt8(1),
        buf.view(byte_offset=16, byte_size=16),
    )
    assert_equal(packed.num_slots(), 5)
    var slots = packed.slots()
    assert_equal(slots.sizes[0], 8)
    assert_equal(slots.sizes[1], 4)
    assert_equal(slots.sizes[2], 8)
    assert_equal(slots.sizes[3], 1)
    assert_equal(slots.sizes[4], 8)
    assert_equal(_slot[UInt64](slots.addrs[0]), address)
    assert_equal(_slot[Float32](slots.addrs[1]), 1.5)
    assert_equal(_slot[Int64](slots.addrs[2]), 7)
    assert_equal(_slot[UInt8](slots.addrs[3]), 1)
    assert_equal(_slot[UInt64](slots.addrs[4]), address + 16)
    for i in range(1, 5):
        assert_equal(
            Int(slots.addrs[i]) - Int(slots.addrs[i - 1]),
            8,
            "every slot is 8-byte aligned",
        )
    ctx[].free_sync(buf^)


def _wide_kernel(head: Int64, wide: SIMD[.float32, 32], tail: Int32):
    pass


def test_dense_arg_packer_aligns_wide_slots() raises:
    # The host writes each encoded type into its slot, so the slot is aligned
    # for that type.
    comptime Wide = SIMD[.float32, 32]
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()

    var packed = _pack[_wide_kernel](ctx[], Int64(7), Wide(2.5), Int32(3))
    assert_equal(packed.num_slots(), 3)
    var slots = packed.slots()
    assert_equal(Int(slots.addrs[1]) % align_of[Wide](), 0)
    assert_equal(slots.sizes[1], UInt64(size_of[Wide]()))
    assert_equal(_slot[Int64](slots.addrs[0]), 7)
    assert_equal(_slot[Wide](slots.addrs[1]), Wide(2.5))
    assert_equal(_slot[Int32](slots.addrs[2]), 3)


def _host_tail_kernel(n: Int32, state: Int64):
    pass


def test_dense_arg_packer_aligns_host_slots() raises:
    # A host-layout argument slot is 8-byte aligned, also after an encoded
    # argument whose size is not a multiple of 8.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()

    var packed = _pack[_host_tail_kernel](
        ctx[], Int32(3), host_args=(Int64(9),)
    )
    assert_equal(packed.num_slots(), 2)
    var slots = packed.slots()
    assert_equal(Int(slots.addrs[1]) % 8, 0)
    assert_equal(slots.sizes[1], 8)
    assert_equal(_slot[Int32](slots.addrs[0]), 3)
    assert_equal(_slot[Int64](slots.addrs[1]), 9)


def _two_pointer_kernel(
    a: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    b: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
):
    pass


def test_dense_arg_packer_refuses_other_context() raises:
    # A buffer, or a view of one, resolves its address only on the context it
    # was allocated from. The mock gives a device one context, so the other
    # context comes from a second device with the same spec.
    var driver = Driver.create(_get_plugin_spec())
    comptime target = default_accelerator()
    var device = Device[target](driver[], Int64(0))
    var other_device = Device[target](driver[], Int64(1))
    var ctx = device[].get_context()
    var other = other_device[].get_context()
    var buf = ctx[].alloc_sync(64)
    var mine = ctx[].alloc_sync(64)
    with assert_raises(contains="belongs to another context"):
        _ = _pack[_two_pointer_kernel](other[], buf, mine.view())
    with assert_raises(contains="belongs to another context"):
        _ = _pack[_two_pointer_kernel](other[], buf.view(), mine.view())
    _ = _pack[_two_pointer_kernel](ctx[], buf, mine.view())
    ctx[].free_sync(mine^)
    ctx[].free_sync(buf^)


def _no_args_kernel():
    pass


def test_dense_arg_packer_no_args() raises:
    # A kernel with no arguments reads no slots, but the slot arrays keep one
    # entry so they're never empty.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var packed = _pack[_no_args_kernel](ctx[])
    assert_equal(packed.num_slots(), 0)
    assert_equal(type_of(packed).max_slots, 1)


def test_queue_native_handle() raises:
    # The queue exposes its backend handle as a nonzero integer, the value
    # lent to a DLPack producer for stream-scoped import ordering.
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()
    if case .some(handle) = queue.native_handle():
        assert_true(handle != 0)
    else:
        raise Error("queue has no native handle")


# ===-----------------------------------------------------------------------===#
# Queue tests
# ===-----------------------------------------------------------------------===#


def test_queue_create_and_sync() raises:
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        var ctx = device[].get_context()
        var queue = ctx[].create_queue()
        queue.synchronize()
    except e:
        raise Error(String(e))


def test_queue_record_event() raises:
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        var ctx = device[].get_context()
        var queue = ctx[].create_queue()
        var event = queue.record_event()
        queue.wait_for_events(event)
        queue.synchronize()
    except e:
        raise Error(String(e))


def test_queue_wait_for_events() raises:
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        var ctx = device[].get_context()
        var queue1 = ctx[].create_queue()
        var queue2 = ctx[].create_queue()
        var e1 = queue1.record_event()
        var e2 = queue1.record_event()
        queue2.wait_for_events(e1, e2)
        queue2.synchronize()
    except e:
        raise Error(String(e))


def test_queue_wait_for_events_mixed_flags() raises:
    """Variadic accepts events with different flag combos in one call."""
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        var ctx = device[].get_context()
        var queue1 = ctx[].create_queue()
        var queue2 = ctx[].create_queue()
        var e_intra = queue1.record_event()
        var e_host = queue1.record_event[EVENT_FLAG_CPU_VISIBLE]()
        queue2.wait_for_events(e_intra, e_host)
        queue2.synchronize()
    except e:
        raise Error(String(e))


# ===-----------------------------------------------------------------------===#
# Stream tests
# ===-----------------------------------------------------------------------===#


def test_stream_create_and_sync() raises:
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        var ctx = device[].get_context()
        var stream = ctx[].create_stream()
        stream.synchronize()
    except e:
        raise Error(String(e))


def test_stream_record_event() raises:
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        var ctx = device[].get_context()
        var stream = ctx[].create_stream()
        var event = stream.record_event()
        stream.wait_for_events(event)
        stream.synchronize()
    except e:
        raise Error(String(e))


def test_stream_wait_for_events() raises:
    try:
        var driver = Driver.create(_get_plugin_spec())
        var device = driver[].get_device[Int64(0)]()
        var ctx = device[].get_context()
        var producer = ctx[].create_stream()
        var consumer = ctx[].create_stream()
        var ev = producer.record_event()
        consumer.wait_for_events(ev)
        consumer.synchronize()
    except e:
        raise Error(String(e))


# ===-----------------------------------------------------------------------===#
# Unified copy tests
# ===-----------------------------------------------------------------------===#


def test_unified_copy_device_to_device_on_queue() raises:
    """`Queue.copy` does a device-to-device copy between two buffers."""
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()

    comptime n = 64
    var src = List[UInt8](length=n, fill_with=lambda i: UInt8(i))
    var dst = List(length=n, fill=UInt8(0))

    var a_dev = ctx[].alloc_sync(UInt64(n))
    var b_dev = ctx[].alloc_sync(UInt64(n))

    # Stage host bytes into a_dev with the low-level host transfer, copy them
    # device-to-device with the unified copy, then read them back.
    queue.copy_to_device(a_dev.view(), src.unsafe_ptr())
    queue.copy(dst=b_dev, src=a_dev)
    queue.copy_from_device(dst.unsafe_ptr(), b_dev.view())
    queue.synchronize()

    for i in range(n):
        assert_equal(dst[i], src[i])

    ctx[].free_sync(a_dev^)
    ctx[].free_sync(b_dev^)


def test_unified_copy_sync_free_function() raises:
    """The free `copy(dst, src)` copies device-to-device via its own queue."""
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()

    comptime n = 32
    var src = List[UInt8](length=n, fill_with=lambda i: UInt8(i * 2))
    var dst = List(length=n, fill=UInt8(0))

    var a_dev = ctx[].alloc_sync(UInt64(n))
    var b_dev = ctx[].alloc_sync(UInt64(n))

    queue.copy_to_device(a_dev.view(), src.unsafe_ptr())
    queue.synchronize()
    copy(dst=b_dev, src=a_dev)  # device -> device, synchronous
    queue.copy_from_device(dst.unsafe_ptr(), b_dev.view())
    queue.synchronize()

    for i in range(n):
        assert_equal(dst[i], src[i])

    ctx[].free_sync(a_dev^)
    ctx[].free_sync(b_dev^)


def test_sync_set_memory_and_fill_free_functions() raises:
    """The free `set_memory` / `fill` write a device buffer synchronously."""
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()

    comptime n = 32
    var out = List(length=n, fill=UInt8(0))
    var dev = ctx[].alloc_sync(UInt64(n))

    set_memory(dst=dev, value=UInt8(0x11))
    queue.copy_from_device(out.unsafe_ptr(), dev.view())
    queue.synchronize()
    for i in range(n):
        assert_equal(out[i], UInt8(0x11))

    fill(dst=dev, value=UInt64(0x22222222), value_size=UInt64(4))
    queue.copy_from_device(out.unsafe_ptr(), dev.view())
    queue.synchronize()
    for i in range(n):
        assert_equal(out[i], UInt8(0x22))

    ctx[].free_sync(dev^)


def test_unified_copy_on_stream() raises:
    """`Stream.copy` does a device-to-device copy in submission order."""
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var stream = ctx[].create_stream()

    comptime n = 48
    var src = List[UInt8](length=n, fill_with=lambda i: UInt8(255 - i))
    var dst = List(length=n, fill=UInt8(0))

    var a_dev = ctx[].alloc_sync(UInt64(n))
    var b_dev = ctx[].alloc_sync(UInt64(n))

    stream.copy_to_device(a_dev.view(), src.unsafe_ptr())
    stream.copy(dst=b_dev, src=a_dev)  # device -> device
    stream.copy_from_device(dst.unsafe_ptr(), b_dev.view())
    stream.synchronize()

    for i in range(n):
        assert_equal(dst[i], src[i])

    ctx[].free_sync(a_dev^)
    ctx[].free_sync(b_dev^)


def test_unified_copy_dst_too_small_raises() raises:
    """A copy whose destination cannot hold the source raises."""
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()

    var small = ctx[].alloc_sync(UInt64(16))
    var big = ctx[].alloc_sync(UInt64(32))

    with assert_raises(contains="copy overflow"):
        queue.copy(dst=small, src=big)

    ctx[].free_sync(small^)
    ctx[].free_sync(big^)


def test_unified_copy_front_fill() raises:
    """A smaller src lands in the front of a larger dst; the tail is kept."""
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()

    comptime big_n = 32
    comptime small_n = 16
    var small = ctx[].alloc_sync(UInt64(small_n))
    var big = ctx[].alloc_sync(UInt64(big_n))
    var host = List[UInt8](length=small_n, fill_with=lambda i: UInt8(i + 1))
    var out = List(length=big_n, fill=UInt8(0))

    # Fill `big` with 0xBB, stage the 16-byte payload into `small`, copy
    # `small` into the front of `big`, and read it back: front = payload,
    # tail = 0xBB (untouched).
    queue.set_memory(big.view(), UInt8(0xBB))
    queue.copy_to_device(small.view(), host.unsafe_ptr())
    queue.copy(dst=big, src=small)
    queue.copy_from_device(out.unsafe_ptr(), big.view())
    queue.synchronize()
    for i in range(small_n):
        assert_equal(out[i], UInt8(i + 1))
    for i in range(small_n, big_n):
        assert_equal(out[i], UInt8(0xBB))

    # Keep the host list alive until its async copy completes.
    _ = host^
    ctx[].free_sync(big^)
    ctx[].free_sync(small^)


def test_unified_copy_pinned() raises:
    """Pinned host buffers route through host transports in every direction."""
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()

    comptime n = 32
    var pinned_in = ctx[].alloc_host_pinned(UInt64(n))
    var pinned_out = ctx[].alloc_host_pinned(UInt64(n))
    var dev = ctx[].alloc_sync(UInt64(n))

    # A device buffer has no host-dereferenceable address; the plugin refuses
    # rather than hand back a device pointer that would fault on the host.
    with assert_raises(contains="host_address"):
        _ = ctx[].memory_get_host_address[MutAnyOrigin](dev)

    # Pinned memory is CPU-addressable in place: write the input and read the
    # output directly through the host address, with no copies.
    var in_ptr = ctx[].memory_get_host_address[MutAnyOrigin](pinned_in)
    var out_ptr = ctx[].memory_get_host_address[MutAnyOrigin](pinned_out)
    for i in range(n):
        in_ptr.unsafe_offset(i)[] = UInt8(i + 3)
        out_ptr.unsafe_offset(i)[] = UInt8(0)

    # pinned -> device -> pinned through the queue.
    queue.copy(dst=dev, src=pinned_in)
    queue.copy(dst=pinned_out, src=dev)
    queue.synchronize()
    for i in range(n):
        assert_equal(out_ptr.unsafe_offset(i)[], UInt8(i + 3))

    # pinned -> pinned is purely host-side and cannot be enqueued...
    with assert_raises(contains="cannot be enqueued"):
        queue.copy(dst=pinned_out, src=pinned_in)

    # ...but the synchronous free `copy` performs it as a memcpy.
    for i in range(n):
        out_ptr.unsafe_offset(i)[] = UInt8(0)
    copy(dst=pinned_out, src=pinned_in)
    for i in range(n):
        assert_equal(out_ptr.unsafe_offset(i)[], UInt8(i + 3))

    ctx[].free_host_pinned(pinned_in^)
    ctx[].free_host_pinned(pinned_out^)
    ctx[].free_sync(dev^)


def test_unified_copy_free_function_pinned_device() raises:
    var driver = Driver.create(_get_plugin_spec())
    var device = driver[].get_device[Int64(0)]()
    var ctx = device[].get_context()

    comptime n = 24
    var pinned_in = ctx[].alloc_host_pinned(UInt64(n))
    var pinned_out = ctx[].alloc_host_pinned(UInt64(n))
    var dev = ctx[].alloc_sync(UInt64(n))

    # Pinned memory is host-accessible, so seed the input and clear the output
    # in place through their host addresses — no copy needed.
    var in_ptr = ctx[].memory_get_host_address[MutAnyOrigin](pinned_in)
    var out_ptr = ctx[].memory_get_host_address[MutAnyOrigin](pinned_out)
    for i in range(n):
        in_ptr.unsafe_offset(i)[] = UInt8(200 - i)
        out_ptr.unsafe_offset(i)[] = UInt8(0)

    copy(dst=dev, src=pinned_in)
    copy(dst=pinned_out, src=dev)
    for i in range(n):
        assert_equal(out_ptr.unsafe_offset(i)[], UInt8(200 - i))

    ctx[].free_host_pinned(pinned_in^)
    ctx[].free_host_pinned(pinned_out^)
    ctx[].free_sync(dev^)


def test_unified_copy_inter_device_on_queue() raises:
    """`Queue.copy` peer-copies a buffer from one device to another."""
    var driver = Driver.create(_get_plugin_spec())
    # Two devices sharing one arch spec but with different runtime ids — the
    # shape of same-arch multi-GPU (one target arch, several physical devices).
    # The unified `copy` requires both operands to share a comptime target,
    # while the peer path is selected by the differing runtime device ids.
    comptime target = default_accelerator()
    var device0 = Device[target](driver[], Int64(0))
    var device1 = Device[target](driver[], Int64(1))
    var ctx0 = device0[].get_context()
    var ctx1 = device1[].get_context()
    var queue0 = ctx0[].create_queue()
    var queue1 = ctx1[].create_queue()

    comptime n = 64
    var host_src = List[UInt8](length=n, fill_with=lambda i: UInt8(i + 1))
    var host_out = List(length=n, fill=UInt8(0))

    var src = ctx0[].alloc_sync(UInt64(n))  # device 0
    var dst = ctx1[].alloc_sync(UInt64(n))  # device 1

    # Stage the payload onto device 0 and synchronize (the peer copy does not
    # order against the producer queue), peer-copy it to device 1 on device
    # 1's queue, then read it back.
    queue0.copy_to_device(src.view(), host_src.unsafe_ptr())
    queue0.synchronize()
    queue1.copy(dst=dst, src=src)  # device 0 -> device 1
    queue1.copy_from_device(host_out.unsafe_ptr(), dst.view())
    queue1.synchronize()

    for i in range(n):
        assert_equal(host_out[i], UInt8(i + 1))

    # Keep the host list alive until its async copy completes.
    _ = host_src^
    ctx0[].free_sync(src^)
    ctx1[].free_sync(dst^)


def test_unified_copy_inter_device_free_function() raises:
    """The free `copy` peer-copies between buffers on different devices."""
    var driver = Driver.create(_get_plugin_spec())
    # Two devices sharing one arch spec but with different runtime ids — the
    # shape of same-arch multi-GPU (one target arch, several physical devices).
    # The unified `copy` requires both operands to share a comptime target,
    # while the peer path is selected by the differing runtime device ids.
    comptime target = default_accelerator()
    var device0 = Device[target](driver[], Int64(0))
    var device1 = Device[target](driver[], Int64(1))
    var ctx0 = device0[].get_context()
    var ctx1 = device1[].get_context()
    var queue0 = ctx0[].create_queue()
    var queue1 = ctx1[].create_queue()

    comptime n = 40
    var host_src = List[UInt8](length=n, fill_with=lambda i: UInt8(i * 3))
    var host_out = List(length=n, fill=UInt8(0))

    var src = ctx0[].alloc_sync(UInt64(n))  # device 0
    var dst = ctx1[].alloc_sync(UInt64(n))  # device 1

    queue0.copy_to_device(src.view(), host_src.unsafe_ptr())
    queue0.synchronize()
    # Synchronous peer copy; its queue is derived from `dst`'s context, so it
    # runs on device 1.
    copy(dst=dst, src=src)
    queue1.copy_from_device(host_out.unsafe_ptr(), dst.view())
    queue1.synchronize()

    for i in range(n):
        assert_equal(host_out[i], UInt8(i * 3))

    # Keep the host list alive until its async copy completes.
    _ = host_src^
    ctx0[].free_sync(src^)
    ctx1[].free_sync(dst^)


def test_unified_copy_inter_device_dst_not_on_queue_raises() raises:
    """A peer copy whose destination is not on the queue's device raises."""
    var driver = Driver.create(_get_plugin_spec())
    # Two devices sharing one arch spec but with different runtime ids — the
    # shape of same-arch multi-GPU (one target arch, several physical devices).
    # The unified `copy` requires both operands to share a comptime target,
    # while the peer path is selected by the differing runtime device ids.
    comptime target = default_accelerator()
    var device0 = Device[target](driver[], Int64(0))
    var device1 = Device[target](driver[], Int64(1))
    var ctx0 = device0[].get_context()
    var ctx1 = device1[].get_context()
    var queue0 = ctx0[].create_queue()  # device 0

    comptime n = 32
    var src = ctx0[].alloc_sync(UInt64(n))  # device 0
    var dst = ctx1[].alloc_sync(UInt64(n))  # device 1

    # `dst` lives on device 1, but the queue belongs to device 0, so the
    # plugin would use the wrong destination context for the peer copy.
    with assert_raises(contains="queue's device"):
        queue0.copy(dst=dst, src=src)

    ctx0[].free_sync(src^)
    ctx1[].free_sync(dst^)


def test_unified_copy_pinned_cross_device() raises:
    """The free `copy` moves data between a pinned host buffer and a device
    buffer on a DIFFERENT device. The pinned side is only a host pointer, so
    the transfer runs on the device operand's context regardless of which
    device allocated the pinned buffer — no same-device restriction applies.
    """
    var driver = Driver.create(_get_plugin_spec())
    comptime target = default_accelerator()
    var device0 = Device[target](driver[], Int64(0))
    var device1 = Device[target](driver[], Int64(1))
    var ctx0 = device0[].get_context()
    var ctx1 = device1[].get_context()

    comptime n = 32
    var pinned_in = ctx0[].alloc_host_pinned(UInt64(n))  # device 0, pinned
    var pinned_out = ctx0[].alloc_host_pinned(UInt64(n))  # device 0, pinned
    var dev = ctx1[].alloc_sync(UInt64(n))  # device 1, device-resident

    var in_ptr = ctx0[].memory_get_host_address[MutAnyOrigin](pinned_in)
    var out_ptr = ctx0[].memory_get_host_address[MutAnyOrigin](pinned_out)
    for i in range(n):
        in_ptr.unsafe_offset(i)[] = UInt8(100 + i)
        out_ptr.unsafe_offset(i)[] = UInt8(0)

    # pinned (device 0) -> device (device 1): H2D on device 1's context.
    copy(dst=dev, src=pinned_in)
    # device (device 1) -> pinned (device 0): D2H on device 1's context.
    copy(dst=pinned_out, src=dev)
    for i in range(n):
        assert_equal(out_ptr.unsafe_offset(i)[], UInt8(100 + i))

    ctx0[].free_host_pinned(pinned_in^)
    ctx0[].free_host_pinned(pinned_out^)
    ctx1[].free_sync(dev^)


def test_unified_copy_pinned_cross_device_on_queue() raises:
    """`Queue.copy` moves data between a pinned host buffer and a device buffer
    on a different device. The device operand must be on the queue's device;
    the pinned host operand may come from any device's context.
    """
    var driver = Driver.create(_get_plugin_spec())
    comptime target = default_accelerator()
    var device0 = Device[target](driver[], Int64(0))
    var device1 = Device[target](driver[], Int64(1))
    var ctx0 = device0[].get_context()
    var ctx1 = device1[].get_context()
    var queue1 = ctx1[].create_queue()  # device 1

    comptime n = 32
    var pinned_in = ctx0[].alloc_host_pinned(UInt64(n))  # device 0, pinned
    var pinned_out = ctx0[].alloc_host_pinned(UInt64(n))  # device 0, pinned
    var dev = ctx1[].alloc_sync(UInt64(n))  # device 1, device-resident

    var in_ptr = ctx0[].memory_get_host_address[MutAnyOrigin](pinned_in)
    var out_ptr = ctx0[].memory_get_host_address[MutAnyOrigin](pinned_out)
    for i in range(n):
        in_ptr.unsafe_offset(i)[] = UInt8(50 + i)
        out_ptr.unsafe_offset(i)[] = UInt8(0)

    # pinned(dev 0) -> dev(dev 1) -> pinned(dev 0), all on device 1's queue
    # (the device operand's device).
    queue1.copy(dst=dev, src=pinned_in)
    queue1.copy(dst=pinned_out, src=dev)
    queue1.synchronize()
    for i in range(n):
        assert_equal(out_ptr.unsafe_offset(i)[], UInt8(50 + i))

    ctx0[].free_host_pinned(pinned_in^)
    ctx0[].free_host_pinned(pinned_out^)
    ctx1[].free_sync(dev^)


# ===-----------------------------------------------------------------------===#
# Entry point
# ===-----------------------------------------------------------------------===#


def test_peer_access_mock() raises:
    var driver = Driver.create(_get_plugin_spec())
    var dev0 = driver[].get_accelerator(Int64(0))
    var dev1 = driver[].get_accelerator(Int64(1))
    comptime Ext = type_of(dev0[].extensions())
    comptime if Ext.has[RawPluginPeerAccess]():
        # The mock exports the peer group but has no peer-capable pair.
        assert_true(
            Bool(try_extension[RawPluginPeerAccess](dev0[].extensions()))
        )
        var ext = extension[RawPluginPeerAccess](dev0[].extensions())
        var raw = dev0[].raw_driver()
        assert_false(
            ext.can_access_peer(raw[], dev0[].handle(), dev1[].handle())
        )
        assert_equal(
            ext.peer_property["access"](
                raw[], dev0[].handle(), dev1[].handle()
            ),
            0,
        )
        assert_equal(
            ext.peer_property["native_atomics"](
                raw[], dev0[].handle(), dev1[].handle()
            ),
            0,
        )
        assert_equal(
            ext.peer_property["native_atomics"](
                raw[], dev1[].handle(), dev0[].handle()
            ),
            0,
        )
        # `assert_raises` does not catch the typed `HALError`.
        var self_raised = False
        try:
            _ = ext.peer_property["access"](
                raw[], dev0[].handle(), dev0[].handle()
            )
        except e:
            self_raised = True
            assert_equal(e.status, STATUS_INVALID_ARG)
            assert_true("query peer property" in e.message, e.message)
        assert_true(self_raised, "a self pair was accepted")
        var ctx0 = dev0[].get_context()
        var ctx1 = dev1[].get_context()
        var enable_raised = False
        try:
            ext.enable_peer_access(raw[], ctx0[].handle(), ctx1[].handle())
        except e:
            enable_raised = True
            assert_equal(e.status, STATUS_INCOMPATIBLE)
            assert_true("failed to enable peer access" in e.message)
        assert_true(enable_raised)
    else:
        print("extension set has no peer access; nothing to call")


def test_completion_flag_absent() raises:
    # The mock exports no flag symbols, so the optional group stays unloaded
    # and the plugin still loads.
    var driver = Driver.create(_get_plugin_spec())
    var dev = driver[].get_accelerator(Int64(0))
    comptime Ext = type_of(dev[].extensions())
    comptime if Ext.has[RawPluginCompletionFlag]():
        assert_false(
            Bool(try_extension[RawPluginCompletionFlag](dev[].extensions()))
        )
    else:
        print("extension set has no completion flags; nothing to load")


def test_trace_capture_mock() raises:
    var driver = Driver.create(_get_plugin_spec())
    var dev0 = driver[].get_accelerator(Int64(0))
    comptime Ext = type_of(dev0[].extensions())
    comptime if Ext.has[RawPluginTraceCapture]():
        # The mock exports the capture group but refuses every capture.
        var ext = extension[RawPluginTraceCapture](dev0[].extensions())
        var raw = dev0[].raw_driver()
        var ctx0 = dev0[].get_context()
        # `assert_raises` does not catch the typed `HALError`.
        var start_raised = False
        try:
            ext.start_capture(raw[], ctx0[].handle(), "mock.gputrace")
        except e:
            start_raised = True
            assert_equal(e.status, STATUS_UNSUPPORTED)
            assert_true("failed to start trace capture" in e.message)
        assert_true(start_raised)
        var stop_raised = False
        try:
            ext.stop_capture(raw[], ctx0[].handle())
        except e:
            stop_raised = True
            assert_equal(e.status, STATUS_INVALID_ARG)
            assert_true("failed to stop trace capture" in e.message)
        assert_true(stop_raised)
    else:
        print("extension set has no trace capture; nothing to call")


def main() raises:
    test_status_code_values()

    if not _get_plugin_spec():
        raise Error(
            "MODULAR_DRIVER_PLUGINS is unset; set it to"
            " Mock@<path to MockPlugin.so>"
        )

    test_driver_create()
    test_device_host_unified()
    test_device_budgets_from_free_memory_unset()
    test_device_max_queues_per_context_unset()
    test_device_suballocation_properties()
    test_device_suballocation_property_errors()
    test_invalid_device_id()
    test_context_create()
    test_invalid_device_error_message()
    test_memory_wrap_unwrap()
    test_dense_arg_packer_slot_layout()
    test_dense_arg_packer_aligns_wide_slots()
    test_dense_arg_packer_aligns_host_slots()
    test_dense_arg_packer_refuses_other_context()
    test_dense_arg_packer_no_args()
    test_queue_native_handle()
    test_queue_create_and_sync()
    test_queue_record_event()
    test_queue_wait_for_events()
    test_queue_wait_for_events_mixed_flags()
    test_stream_create_and_sync()
    test_stream_record_event()
    test_stream_wait_for_events()
    test_unified_copy_device_to_device_on_queue()
    test_unified_copy_sync_free_function()
    test_sync_set_memory_and_fill_free_functions()
    test_unified_copy_on_stream()
    test_unified_copy_dst_too_small_raises()
    test_unified_copy_front_fill()
    test_unified_copy_pinned()
    test_unified_copy_free_function_pinned_device()
    test_unified_copy_inter_device_on_queue()
    test_unified_copy_inter_device_free_function()
    test_unified_copy_inter_device_dst_not_on_queue_raises()
    test_unified_copy_pinned_cross_device()
    test_unified_copy_pinned_cross_device_on_queue()
    test_peer_access_mock()
    test_completion_flag_absent()
    test_trace_capture_mock()
