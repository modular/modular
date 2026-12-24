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
from std.sys.info import CompilationTarget
from std.os import getenv
from max._driver import Driver, Context, copy
from max.gpu.host.info import default_accelerator
from max._driver.max_license.hal.device import (
    Device,
)
from max._driver.max_license.hal.kernel_args import UntypedKernelArgsSpan
from max._driver.max_license.hal.plugins import (
    M_driver_queue_execute_config_gpu,
)
from max._driver.max_license.hal.status import HALError
from max._driver.max_license.hal.plugin import MemoryHandle
from max.gpu import global_idx
from std.memory import ArcPointer, ImmOpaquePointer, Pointer
from std.sys import size_of
from std.testing import assert_equal


def vec_add(
    a: Pointer[Float32, ImmAnyOrigin],
    b: Pointer[Float32, ImmAnyOrigin],
    result: Pointer[Float32, MutAnyOrigin],
    n: Int,
):
    var tid = global_idx.x
    if tid >= n:
        return
    result.unsafe_offset(tid)[] = (
        a.unsafe_offset(tid)[] + b.unsafe_offset(tid)[]
    )


def do_execute[
    target: CompilationTarget,
](mut ctx: Context[target]) raises:
    # Compile the kernel and load it into the plugin.
    var (bundle, info) = ctx.compile[type_of(vec_add), vec_add]()
    print("Compiled and loaded bundle")
    print("  function_name:", info.function_name)

    # Load function from the bundle.
    var func = ctx.load_function(bundle, info.function_name)
    print("Loaded function handle")

    # Allocate device memory.
    comptime length = 1024
    comptime elem_size = size_of[Float32]()
    comptime buf_size = length * elem_size

    var in0_dev = ctx.alloc_sync(UInt64(buf_size))
    var in1_dev = ctx.alloc_sync(UInt64(buf_size))
    var out_dev = ctx.alloc_sync(UInt64(buf_size))

    # Create queue.
    var queue = ctx.create_queue()

    # Fill host buffers and copy to device.
    var in0_host = List[Float32](length=length, fill_with=lambda i: Float32(i))
    var in1_host = List[Float32](
        length=length,
        fill_with=lambda i: Float32((i % 2) * -i * 2),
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

    # Get GPU addresses for each buffer.
    var in0_ptr = ctx.memory_get_address(in0_dev)
    var in1_ptr = ctx.memory_get_address(in1_dev)
    var out_ptr = ctx.memory_get_address(out_dev)
    var length_val = Int(length)

    # Pack kernel arguments — order must match the kernel signature: a, b, result, n.
    var args: List[
        ImmOpaquePointer[
            ImmOrigin(origin_of(in0_ptr, in1_ptr, out_ptr, length_val))
        ]
    ] = [
        ImmPointer(to=in0_ptr).unsafe_bitcast[NoneType](),
        ImmPointer(to=in1_ptr).unsafe_bitcast[NoneType](),
        ImmPointer(to=out_ptr).unsafe_bitcast[NoneType](),
        ImmPointer(to=length_val).unsafe_bitcast[NoneType](),
    ]
    var arg_sizes: List[UInt64] = [
        UInt64(size_of[UInt64]()),
        UInt64(size_of[UInt64]()),
        UInt64(size_of[UInt64]()),
        UInt64(size_of[Int]()),
    ]

    # Execute.
    comptime block_dim = UInt32(256)
    comptime grid_dim = UInt32(length // Int(block_dim))

    queue.execute_raw_grid_block(
        func,
        config=M_driver_queue_execute_config_gpu(
            grid=(grid_dim, UInt32(1), UInt32(1)),
            block=(block_dim, UInt32(1), UInt32(1)),
        ),
        args=UntypedKernelArgsSpan(
            args.unsafe_ptr(), arg_sizes.unsafe_ptr(), UInt32(4)
        ),
    )
    _ = bundle
    _ = info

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


def do_pinned_copy_test[
    target: CompilationTarget,
](mut ctx: Context[target]) raises:
    """Pinned host buffers ride host transports through the unified copy."""
    comptime n = 256
    var queue = ctx.create_queue()

    var pinned_in = ctx.alloc_host_pinned(UInt64(n))
    var pinned_out = ctx.alloc_host_pinned(UInt64(n))
    var dev = ctx.alloc_sync(UInt64(n))

    # Pinned memory is CPU-addressable in place through its host address; no
    # copy is needed to read or write it from the host.
    var in_ptr = ctx.memory_get_host_address[MutAnyOrigin](pinned_in)
    var out_ptr = ctx.memory_get_host_address[MutAnyOrigin](pinned_out)
    for i in range(n):
        in_ptr.unsafe_offset(i)[] = UInt8(i % 251)
        out_ptr.unsafe_offset(i)[] = UInt8(0)

    # pinned -> device -> pinned through the queue's unified copy.
    queue.copy(dst=dev, src=pinned_in)
    queue.copy(dst=pinned_out, src=dev)
    queue.synchronize()
    for i in range(n):
        assert_equal(out_ptr.unsafe_offset(i)[], UInt8(i % 251))

    # The synchronous free `copy` handles pinned -> pinned as a host memcpy.
    for i in range(n):
        out_ptr.unsafe_offset(i)[] = UInt8(0)
    copy(dst=pinned_out, src=pinned_in)
    for i in range(n):
        assert_equal(out_ptr.unsafe_offset(i)[], UInt8(i % 251))

    print("Pinned copy test OK")

    ctx.free_host_pinned(pinned_in^)
    ctx.free_host_pinned(pinned_out^)
    ctx.free_sync(dev^)


def main() raises:
    var plugin_spec = getenv("MODULAR_DRIVER_PLUGINS")
    if not plugin_spec:
        raise Error("MODULAR_DRIVER_PLUGINS not set")

    var driver: ArcPointer[Driver]
    try:
        driver = Driver.create(plugin_spec)
    except e:
        raise Error(e)
    print("Driver:", driver[].name())
    print("Devices:", driver[].device_count())

    var device: Device[default_accelerator()]
    try:
        device = driver[].get_device[0]()
    except e:
        raise Error(e)
    print("Device", device[]._core[].id, "OK")

    var ctx: Context[default_accelerator()]
    try:
        ctx = device[].get_context()
    except e:
        raise Error(e)
    print("Context created")

    do_execute(ctx[])
    do_offset_copy_test(ctx[])
    do_fill_test(ctx[])
    do_pinned_copy_test(ctx[])
