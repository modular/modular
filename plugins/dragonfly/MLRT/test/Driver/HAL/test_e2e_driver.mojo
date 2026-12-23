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
"""Dragonfly port of `//MLRT/test/Driver/HAL:test_e2e_driver.mojo`.

It differs only where QAIC forces it: the kernel indexes by NPU thread and
takes its length at comptime, and the launch goes through the raw NPU-mode
`queue_execute`.
"""

from std.sys.info import CompilationTarget
from std.ffi import UnsafeUnion
from std.os import getenv
from qaic_max.target import (
    make_npu_wrapper,
    npu_core_idx,
    npu_thread_idx,
)
from max._driver import Driver, Context
from qaic_max._qaic_target_info import default_qaic_accelerator
from max._driver.max_license.hal.device import (
    Device,
)
from max._driver.max_license.hal.plugins import (
    M_driver_dim,
    M_driver_queue_execute_config,
    M_driver_queue_execute_config_gpu,
    M_driver_queue_execute_mode,
)
from max._driver.max_license.hal.status import STATUS_SUCCESS
from std.memory import ArcPointer, ImmOpaquePointer, Pointer
from std.sys import size_of
from std.testing import assert_equal

comptime LENGTH = 1024


def vec_add(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    result: Pointer[Float32, MutAnyOrigin],
):
    # The plugin passes every argument as a buffer, so the length is comptime.
    # One thread does the whole loop rather than depending on the thread count.
    if npu_core_idx() != 0 or npu_thread_idx() != 0:
        return
    for i in range(LENGTH):
        result.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]


def do_execute[
    target: CompilationTarget,
](mut ctx: Context[target]) raises:
    # Compile the kernel and load it into the plugin.
    comptime kernel = make_npu_wrapper[vec_add]
    var (bundle, info) = ctx.compile[type_of(kernel), kernel]()
    print("Compiled and loaded bundle")
    print("  function_name:", info.function_name)

    # Load function from the bundle.
    var func = ctx.load_function(bundle, info.function_name)
    print("Loaded function handle")

    # Allocate device memory.
    comptime length = LENGTH
    comptime elem_size = size_of[Float32]()
    comptime buf_size = length * elem_size

    var in0_dev = ctx.alloc_sync(UInt64(buf_size))
    var in1_dev = ctx.alloc_sync(UInt64(buf_size))
    var out_dev = ctx.alloc_sync(UInt64(buf_size))

    # Create queue.
    var queue = ctx.create_queue()

    # Fill host buffers and copy to device.
    var in0_host = List(
        length=length, fill_with=lambda (i: Int) -> Float32: Float32(i)
    )
    var in1_host = List(
        length=length,
        fill_with=lambda (i: Int) -> Float32: Float32((i % 2) * -i * 2),
    )
    var out_host = List(length=length, fill=Float32(0.0))

    queue.copy_to_device(
        in0_dev.view(), in0_host.unsafe_ptr().unsafe_bitcast[UInt8]()
    )
    queue.copy_to_device(
        in1_dev.view(),
        in1_host.unsafe_ptr().unsafe_bitcast[UInt8](),
    )
    queue.synchronize()

    # Each buffer argument points at the buffer's device address.
    var buffer_addresses = [
        ctx.memory_get_address(in0_dev),
        ctx.memory_get_address(in1_dev),
        ctx.memory_get_address(out_dev),
    ]
    var addresses_ptr = buffer_addresses.unsafe_ptr()
    var args: List[ImmOpaquePointer[ImmOrigin(origin_of(buffer_addresses))]] = [
        addresses_ptr.unsafe_bitcast[NoneType](),
        addresses_ptr.unsafe_offset(1).unsafe_bitcast[NoneType](),
        addresses_ptr.unsafe_offset(2).unsafe_bitcast[NoneType](),
    ]
    var arg_sizes: List[UInt64] = [
        UInt64(size_of[UInt64]()),
        UInt64(size_of[UInt64]()),
        UInt64(size_of[UInt64]()),
    ]

    # Execute. `Queue.execute` only sends GPU mode and the plugin only accepts
    # NPU mode (1). `_hal` binds just the GPU arm of the config union; the NPU
    # arm's `cuBitmask` overlays `grid.x`.
    var config = M_driver_queue_execute_config[ImmUnsafeUntrackedOrigin](
        mode=M_driver_queue_execute_mode(value=1),
        config=UnsafeUnion[
            M_driver_queue_execute_config_gpu[MutUnsafeUntrackedOrigin]
        ](
            M_driver_queue_execute_config_gpu[MutUnsafeUntrackedOrigin](
                grid=M_driver_dim(x=1, y=0, z=0),
                block=M_driver_dim(x=0, y=0, z=0),
                shared_mem_bytes=0,
                attributes=None,
                num_attributes=0,
            )
        ),
    )
    ref raw = queue._raw[]
    var status = raw._raw.base.queue_execute.get()(
        queue._handle,
        func,
        Pointer(to=config),
        args.unsafe_ptr().as_imm(),
        arg_sizes.unsafe_ptr().as_imm(),
        UInt32(3),
    )
    if status != STATUS_SUCCESS:
        raise Error(raw.get_status_message(status))

    # Copy results back.
    queue.copy_from_device(
        out_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        out_dev.view(),
    )
    queue.synchronize()

    # Verify.
    for i in range(length):
        var fi = Float32(i)
        var expected = (fi % 2) * -fi * 2 + fi
        assert_equal(out_host[i], expected)

    # Also test out DtoD copies
    var out_dev_copy = ctx.alloc_sync(UInt64(buf_size))
    var out_host_copy = List(length=length, fill=Float32(0.0))

    queue.copy_intra_device(out_dev_copy.view(), out_dev.view())
    queue.synchronize()
    queue.copy_from_device(
        out_host_copy.unsafe_ptr().unsafe_bitcast[UInt8](),
        out_dev_copy.view(),
    )
    queue.synchronize()

    for i in range(length):
        assert_equal(out_host_copy[i], out_host[i])

    # Cleanup.
    # Keep the host input lists alive until their async copies complete.
    _ = in0_host^
    _ = in1_host^
    # Unloading the bundle needs the context, which the bundle doesn't keep
    # alive, and it must outlive every launch of `func`.
    ctx.unload_function(func)
    _ = bundle^
    ctx.free_sync(out_dev_copy^)
    ctx.free_sync(out_dev^)
    ctx.free_sync(in1_dev^)
    ctx.free_sync(in0_dev^)


def do_offset_copy_test[
    target: CompilationTarget,
](mut ctx: Context[target]) raises:
    """Copies into the upper half of a buffer through an offset `BufferView`
    and reads the whole buffer back."""
    comptime n = 256
    comptime half = n // 2

    var stream = ctx.create_stream()
    var device_buffer = ctx.alloc_sync(UInt64(n))

    var src = List(length=half, fill=UInt8(0xAB))

    # Fill the lower half, then write the upper half at byte offset `half`.
    stream.set_memory(
        device_buffer.view(byte_offset=UInt64(0), byte_size=UInt64(half)),
        value=UInt8(0xCD),
    )
    stream.copy_to_device(
        device_buffer.view(byte_offset=UInt64(half), byte_size=UInt64(half)),
        src.unsafe_ptr(),
    )

    var host = List(length=n, fill=UInt8(0))
    stream.copy_from_device(host.unsafe_ptr(), device_buffer.view())
    stream.synchronize()
    for i in range(n):
        assert_equal(host[i], UInt8(0xCD) if i < half else UInt8(0xAB))

    # Keep the source list alive until its async copy completes.
    _ = src^
    ctx.free_sync(device_buffer^)


def do_fill_test[
    target: CompilationTarget,
](mut ctx: Context[target]) raises:
    """Fills a buffer with a repeated 32-bit pattern and reads it back."""
    comptime n = 256
    var pattern = 0xDEADBEEF

    var stream = ctx.create_stream()
    var device_buffer = ctx.alloc_sync(UInt64(n))

    stream.fill(
        device_buffer.view(),
        value=UInt64(pattern),
        value_size=UInt64(4),
    )

    var host = List(length=n, fill=UInt8(0))
    stream.copy_from_device(host.unsafe_ptr(), device_buffer.view())
    stream.synchronize()

    # 0xDEADBEEF stored little-endian repeats bytes EF BE AD DE.
    for i in range(n):
        var expected_byte = UInt8((pattern >> (8 * (i % 4))) & 0xFF)
        assert_equal(host[i], expected_byte)

    ctx.free_sync(device_buffer^)


def main() raises:
    # The dragonfly toolchain overwrites `MODULAR_DRIVER_PLUGINS` with the runtime
    # plugin, so the Target plugin arrives through its own variable.
    var plugin_spec = String("qaic@") + getenv("DRAGONFLY_TARGET_SO")

    var driver: ArcPointer[Driver]
    try:
        driver = Driver.create(plugin_spec)
    except e:
        raise Error(e)
    print("Driver:", driver[].name())
    print("Devices:", driver[].device_count())

    var device: Device[default_qaic_accelerator()]
    try:
        device = driver[].get_device[0, default_qaic_accelerator()]()
    except e:
        raise Error(e)
    print("Device", device[]._core[].id, "OK")

    var ctx: Context[default_qaic_accelerator()]
    try:
        ctx = device[].get_context()
    except e:
        raise Error(e)
    print("Context created")

    do_execute(ctx[])
    do_offset_copy_test(ctx[])
    do_fill_test(ctx[])
