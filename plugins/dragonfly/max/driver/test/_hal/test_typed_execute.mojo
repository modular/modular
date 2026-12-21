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

"""Launches kernels through the typed HAL `Queue.execute` and
`Stream.execute` with the dragonfly execution config, which pack HAL buffers,
device pointers, scalars and `TileTensor`s into FAM slots."""

from std.sys.info import CompilationTarget
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer
from std.testing import assert_equal, assert_raises

from layout import TensorLayout, TileTensor, row_major
from max.gpu.host import GridBlockLaunchConfig
from max._driver.max_license.device_context_dispatch.device_context import (
    DeviceContext,
    use_legacy_backend,
)
from max._driver.max_license.hal import Buffer

from qaic_max import (
    NPUExecutionConfiguration,
)
from qaic_max.hal.launch import NpuWrapper

from qaic_max.target import npu_core_idx, npu_thread_idx

comptime Config = NPUExecutionConfiguration
comptime TPC = Config.MAX_THREADS_PER_CORE
comptime NUM_THREADS = Config.MAX_THREAD_COUNT
comptime BYTES = UInt64(NUM_THREADS * 4)


def mark_threads(marks: MutPointer[UInt32, MutUnsafeUntrackedOrigin]):
    marks.unsafe_offset(npu_core_idx() * TPC + npu_thread_idx())[] = 1


def add_step(
    src: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    dst: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    step: UInt32,
    n: Int32,
):
    var i = npu_core_idx() * TPC + npu_thread_idx()
    if i < Int(n):
        dst.unsafe_offset(i)[] = src.unsafe_offset(i)[] + step


def no_args():
    pass


def store_scalars(
    a: Int64,
    b: UInt32,
    c: Int64,
    dst: MutPointer[Int64, MutUnsafeUntrackedOrigin],
):
    if npu_core_idx() != 0 or npu_thread_idx() != 0:
        return
    dst.unsafe_offset(0)[] = a
    dst.unsafe_offset(1)[] = Int64(b)
    dst.unsafe_offset(2)[] = c


@fieldwise_init
struct Empty(DevicePassable, TrivialRegisterPassable):
    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        pass


def store_after_empty(
    empty: Empty,
    a: Int64,
    dst: MutPointer[Int64, MutUnsafeUntrackedOrigin],
):
    if npu_core_idx() != 0 or npu_thread_idx() != 0:
        return
    dst[] = a


def copy_tile[
    LT: TensorLayout
](
    src: TileTensor[DType.uint32, LT, ImmUnsafeUntrackedOrigin],
    dst: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
):
    """Copies `src` row by row into `dst`, plus a tag naming its shape, so a
    wrong shape shows up in every word."""
    if npu_core_idx() != 0 or npu_thread_idx() != 0:
        return
    var rows = Int(src.dim[0]())
    var cols = Int(src.dim[1]())
    for row in range(rows):
        for col in range(cols):
            dst.unsafe_offset(row * cols + col)[] = rebind[UInt32](
                src[row, col]
            ) + UInt32(rows * 100 + cols)


def _read[
    target: CompilationTarget
](ctx: DeviceContext, buf: Buffer[target]) raises -> List[
    UInt32
] where not use_legacy_backend():
    var words = List[UInt32](length=NUM_THREADS, fill=0)
    ref stream = ctx._hal_stream()
    stream[].copy_from_device(
        words.unsafe_ptr().unsafe_bitcast[UInt8](), buf.view()
    )
    stream[].synchronize()
    return words^


def test_buffer_on_queue(
    ctx: DeviceContext,
) raises where not use_legacy_backend():
    """A `Buffer` fills a pointer argument with its device address."""
    var func = (
        ctx.unwrap_hal()
        ._context[]
        .compile_function_inline[NpuWrapper.wrap[mark_threads]]()
    )
    var marks = ctx.unwrap_hal()._context[].alloc_sync(BYTES)
    # The dragonfly plugin gives a context one queue, which the device context's
    # stream already holds.
    ref queue = ctx._hal_stream()[]._queue
    queue.set_memory(marks.view(), 0)

    var config = Config(num_cores=2, num_threads_per_core=2)
    queue.execute[mark_threads](marks, function=func, execution_config=config)
    queue.synchronize()

    var words = _read(ctx, marks)
    var expected = config.get_thread_mask()
    for thread in range(NUM_THREADS):
        assert_equal(
            words[thread],
            UInt32(1) if expected.test(thread) else UInt32(0),
            String("thread ", thread),
        )
    ctx.unwrap_hal()._context[].free_sync(marks^)


def test_grid_block_on_queue(
    ctx: DeviceContext,
) raises where not use_legacy_backend():
    """A grid/block config takes the named-kernel launch: `grid_dim.x` cores,
    each running the threads set in `block_dim.x`. A `BufferView` fills a
    pointer argument."""
    var func = (
        ctx.unwrap_hal()
        ._context[]
        .compile_function_inline[NpuWrapper.wrap[mark_threads]]()
    )
    var marks = ctx.unwrap_hal()._context[].alloc_sync(BYTES)
    ref queue = ctx._hal_stream()[]._queue
    queue.set_memory(marks.view(), 0)

    queue.execute[mark_threads](
        marks.view(),
        function=func,
        execution_config=GridBlockLaunchConfig(grid_dim=2, block_dim=0b11),
    )
    queue.synchronize()

    var words = _read(ctx, marks)
    var expected = Config(num_cores=2, num_threads_per_core=2).get_thread_mask()
    for thread in range(NUM_THREADS):
        assert_equal(
            words[thread],
            UInt32(1) if expected.test(thread) else UInt32(0),
            String("thread ", thread),
        )
    ctx.unwrap_hal()._context[].free_sync(marks^)


def test_scalars_on_stream(
    ctx: DeviceContext,
) raises where not use_legacy_backend():
    """A device pointer, an inline `UInt32` and an `Int32`, ordered after the
    stream's earlier work."""
    var func = (
        ctx.unwrap_hal()
        ._context[]
        .compile_function_inline[NpuWrapper.wrap[add_step]]()
    )
    var src = ctx.unwrap_hal()._context[].alloc_sync(BYTES)
    var dst = ctx.unwrap_hal()._context[].alloc_sync(BYTES)
    var host = List[UInt32](capacity=NUM_THREADS)
    for i in range(NUM_THREADS):
        host.append(UInt32(i))

    ref stream = ctx._hal_stream()
    stream[].copy_to_device(
        src.view(), host.unsafe_ptr().unsafe_bitcast[UInt8]()
    )
    stream[].set_memory(dst.view(), 0)
    var dst_ptr = MutPointer[UInt32, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(
            ctx.unwrap_hal()._context[].memory_get_address(dst)
        )
    )
    # Every thread of cores 0 and 1; the last one is past `n`.
    comptime n = 2 * TPC - 1
    stream[].execute[add_step](
        src,
        dst_ptr,
        UInt32(5),
        Int32(n),
        function=func,
        execution_config=Config(num_cores=2),
    )
    stream[].synchronize()

    var words = _read(ctx, dst)
    for i in range(NUM_THREADS):
        assert_equal(
            words[i], UInt32(i + 5) if i < n else UInt32(0), String("word ", i)
        )
    ctx.unwrap_hal()._context[].free_sync(dst^)
    ctx.unwrap_hal()._context[].free_sync(src^)


def test_8_byte_scalars(
    ctx: DeviceContext,
) raises where not use_legacy_backend():
    """8-byte scalars reach the kernel intact wherever the runtime places
    them: it packs inline slots at 4-byte granularity, so `c` follows `b` at
    an address that isn't 8-byte aligned."""
    var dst = ctx.unwrap_hal()._context[].alloc_sync(UInt64(3 * 8))
    ref queue = ctx._hal_stream()[]._queue
    queue.set_memory(dst.view(), 0)
    var dst_ptr = MutPointer[Int64, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(
            ctx.unwrap_hal()._context[].memory_get_address(dst)
        )
    )
    comptime a = Int64(0x1122334455667788)
    comptime c = Int64(-0x0102030405060708)
    queue.compile_and_execute[store_scalars](
        a,
        UInt32(0xA1B2C3D4),
        c,
        dst_ptr,
        execution_config=Config(num_cores=1, num_threads_per_core=1),
    )
    queue.synchronize()

    var words = List[Int64](length=3, fill=0)
    queue.copy_from_device(
        words.unsafe_ptr().unsafe_bitcast[UInt8](), dst.view()
    )
    queue.synchronize()
    assert_equal(words[0], a)
    assert_equal(words[1], Int64(0xA1B2C3D4))
    assert_equal(words[2], c)
    ctx.unwrap_hal()._context[].free_sync(dst^)


def test_zero_sized_scalar(
    ctx: DeviceContext,
) raises where not use_legacy_backend():
    """A zero-sized scalar still gets a slot the runtime accepts, and the
    arguments after it stay in place."""
    var dst = ctx.unwrap_hal()._context[].alloc_sync(UInt64(8))
    ref queue = ctx._hal_stream()[]._queue
    queue.set_memory(dst.view(), 0)
    var dst_ptr = MutPointer[Int64, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(
            ctx.unwrap_hal()._context[].memory_get_address(dst)
        )
    )
    comptime a = Int64(0x1122334455667788)
    queue.compile_and_execute[store_after_empty](
        Empty(),
        a,
        dst_ptr,
        execution_config=Config(num_cores=1, num_threads_per_core=1),
    )
    queue.synchronize()

    var words = List[Int64](length=1, fill=0)
    queue.copy_from_device(
        words.unsafe_ptr().unsafe_bitcast[UInt8](), dst.view()
    )
    queue.synchronize()
    assert_equal(words[0], a)
    ctx.unwrap_hal()._context[].free_sync(dst^)


def test_offset_view(ctx: DeviceContext) raises where not use_legacy_backend():
    """A `BufferView` that starts partway into its allocation fills a pointer
    argument with the allocation's address plus the view's offset."""
    var marks = ctx.unwrap_hal()._context[].alloc_sync(BYTES)
    ref queue = ctx._hal_stream()[]._queue
    queue.set_memory(marks.view(), 0)

    comptime skip = 3
    comptime skip_bytes = UInt64(skip * 4)
    # One thread of core 0, which marks the view's first word.
    queue.compile_and_execute[mark_threads](
        marks.view(byte_offset=skip_bytes, byte_size=BYTES - skip_bytes),
        execution_config=Config(num_cores=1, num_threads_per_core=1),
    )
    queue.synchronize()

    var words = _read(ctx, marks)
    for i in range(NUM_THREADS):
        assert_equal(
            words[i], UInt32(1) if i == skip else UInt32(0), String("word ", i)
        )
    ctx.unwrap_hal()._context[].free_sync(marks^)


def test_dynamic_tile_tensor(
    ctx: DeviceContext,
) raises where not use_legacy_backend():
    """A `TileTensor` whose shape is only known at run time carries its dims
    into the launch inline."""
    ref queue = ctx._hal_stream()[]._queue
    var rows = 3
    var cols = 4
    var src = ctx.unwrap_hal()._context[].alloc_sync(UInt64(rows * cols * 4))
    var dst = ctx.unwrap_hal()._context[].alloc_sync(UInt64(rows * cols * 4))
    var host = List[UInt32](capacity=rows * cols)
    for i in range(rows * cols):
        host.append(UInt32(i))
    queue.copy_to_device(src.view(), host.unsafe_ptr().unsafe_bitcast[UInt8]())
    queue.set_memory(dst.view(), 0)

    var tile = TileTensor(
        ptr=ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(
                ctx.unwrap_hal()._context[].memory_get_address(src)
            )
        ),
        layout=row_major(rows, cols),
    )
    queue.compile_and_execute[copy_tile[tile.LayoutType]](
        tile, dst, execution_config=Config(num_cores=1)
    )
    queue.synchronize()

    var words = List[UInt32](length=rows * cols, fill=0)
    queue.copy_from_device(
        words.unsafe_ptr().unsafe_bitcast[UInt8](), dst.view()
    )
    queue.synchronize()
    for i in range(rows * cols):
        assert_equal(words[i], UInt32(i + 304), String("word ", i))
    ctx.unwrap_hal()._context[].free_sync(dst^)
    ctx.unwrap_hal()._context[].free_sync(src^)


def test_no_args(ctx: DeviceContext) raises where not use_legacy_backend():
    """A kernel that takes no arguments packs no slots."""
    ref queue = ctx._hal_stream()[]._queue
    queue.compile_and_execute[no_args](execution_config=Config(num_cores=1))
    queue.compile_and_execute[no_args](
        execution_config=GridBlockLaunchConfig(grid_dim=1, block_dim=1)
    )
    queue.synchronize()


def test_refuses_what_a_launch_cant_change(
    ctx: DeviceContext,
) raises where not use_legacy_backend():
    """Scratchpad and the vector and matrix units are fixed when the kernel
    is compiled, so a launch that asks for anything else is refused rather
    than run without it."""
    var marks = ctx.unwrap_hal()._context[].alloc_sync(BYTES)
    ref queue = ctx._hal_stream()[]._queue

    var scratchpad = Config(num_cores=1)
    scratchpad.set_near_compute_scratchpad_usage(64)
    with assert_raises(contains="scratchpad"):
        queue.compile_and_execute[mark_threads](
            marks, execution_config=scratchpad
        )

    var no_vector = Config(num_cores=1)
    no_vector.set_vector_unit_usage(False)
    with assert_raises(contains="vector units"):
        queue.compile_and_execute[mark_threads](
            marks, execution_config=no_vector
        )

    var no_matrix = Config(num_cores=1)
    no_matrix.set_matrix_unit_usage(False)
    with assert_raises(contains="matrix units"):
        queue.compile_and_execute[mark_threads](
            marks, execution_config=no_matrix
        )

    with assert_raises(contains="shared memory"):
        queue.compile_and_execute[mark_threads](
            marks,
            execution_config=GridBlockLaunchConfig(
                grid_dim=1, block_dim=1, shared_mem_bytes=64
            ),
        )
    queue.synchronize()
    ctx.unwrap_hal()._context[].free_sync(marks^)


def main() raises:
    # The HAL dragonfly plugin fails on a process's second device context, so every
    # case shares this one. The cases reach the context's HAL queue, which
    # only the HAL `DeviceContext` exposes.
    comptime assert not use_legacy_backend(), "HAL backend only"
    var ctx = DeviceContext.qaic()

    # Every case runs on cores counted up from core 0: a core set with gaps is
    # not supported.
    test_buffer_on_queue(ctx)
    test_grid_block_on_queue(ctx)
    test_scalars_on_stream(ctx)
    test_8_byte_scalars(ctx)
    test_zero_sized_scalar(ctx)
    test_offset_view(ctx)
    test_dynamic_tile_tensor(ctx)
    test_no_args(ctx)
    test_refuses_what_a_launch_cant_change(ctx)
