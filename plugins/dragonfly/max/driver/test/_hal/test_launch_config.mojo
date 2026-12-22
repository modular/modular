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

"""Launches kernels through the HAL `DeviceContext` with the dragonfly execution
config, and checks that exactly the threads it enables run."""

from std.collections import BitSet
from std.testing import assert_equal, assert_raises

from layout import TensorLayout, TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext, Dim

from qaic_max import (
    NPUExecutionConfiguration,
)
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max.target import npu_core_idx, npu_thread_idx

comptime Config = NPUExecutionConfiguration
comptime TPC = Config.MAX_THREADS_PER_CORE
comptime NUM_THREADS = Config.MAX_THREAD_COUNT


def mark_threads(marks: Pointer[UInt32, MutUnsafeUntrackedOrigin]):
    marks.unsafe_offset(npu_core_idx() * TPC + npu_thread_idx())[] = 1


def copy_tile[
    LT: TensorLayout
](
    src: TileTensor[DType.uint32, LT, ImmUnsafeUntrackedOrigin],
    dst: Pointer[UInt32, MutUnsafeUntrackedOrigin],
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


def _marks(
    ctx: DeviceContext, buf: DeviceBuffer[.uint32]
) raises -> List[UInt32]:
    var host = List[UInt32](length=NUM_THREADS, fill=0)
    ctx.enqueue_copy(host.unsafe_ptr(), buf)
    ctx.synchronize()
    return host^


def _assert_ran(marks: List[UInt32], config: Config) raises:
    """Asserts that the threads `config` enables ran, and no others."""
    var expected = config.get_thread_mask()
    for thread in range(NUM_THREADS):
        assert_equal(
            marks[thread],
            UInt32(1) if expected.test(thread) else UInt32(0),
            String("thread ", thread),
        )


def _thread_mask(*threads: Int) -> BitSet[NUM_THREADS]:
    var mask = BitSet[NUM_THREADS]()
    for thread in threads:
        mask.set(thread)
    return mask^


# The execution-config overload for compiled functions is HAL-only.
def _check_compiled(ctx: DeviceContext, config: Config) raises:
    var buf = ctx.enqueue_create_buffer[.uint32](NUM_THREADS)
    ctx.enqueue_memset(buf, 0)
    var func = ctx.compile_function[mark_threads]()
    ctx.enqueue_function(config, func, buf)
    _assert_ran(_marks(ctx, buf), config)


def _check_compile_and_launch(ctx: DeviceContext, config: Config) raises:
    var buf = ctx.enqueue_create_buffer[.uint32](NUM_THREADS)
    ctx.enqueue_memset(buf, 0)
    ctx.enqueue_function[mark_threads](
        buf,
        execution_config=config,
    )
    _assert_ran(_marks(ctx, buf), config)


def _check_stream(ctx: DeviceContext, config: Config) raises:
    var buf = ctx.enqueue_create_buffer[.uint32](NUM_THREADS)
    ctx.enqueue_memset(buf, 0)
    var func = ctx.compile_function[mark_threads]()
    ctx.stream().enqueue_function(config, func, buf)
    _assert_ran(_marks(ctx, buf), config)


def _check_grid_block(ctx: DeviceContext) raises:
    """Checks the named-kernel launch, which reads `grid_dim.x` as a core
    count and `block_dim.x` as a thread mask."""
    var buf = ctx.enqueue_create_buffer[.uint32](NUM_THREADS)
    ctx.enqueue_memset(buf, 0)
    var func = ctx.compile_function[mark_threads]()
    ctx.enqueue_function(func, buf, grid_dim=2, block_dim=0b11)
    _assert_ran(_marks(ctx, buf), Config(num_cores=2, num_threads_per_core=2))


def _check_dynamic_tile_tensor(ctx: DeviceContext) raises:
    """A `TileTensor` over a `DeviceBuffer`, whose shape is only known at run
    time, carries its dims into the launch inline."""
    var rows = 3
    var cols = 4
    var host = List[UInt32](capacity=rows * cols)
    for i in range(rows * cols):
        host.append(UInt32(i))
    var src = ctx.enqueue_create_buffer[.uint32](rows * cols)
    ctx.enqueue_copy(src, host.unsafe_ptr())
    var dst = ctx.enqueue_create_buffer[.uint32](rows * cols)
    ctx.enqueue_memset(dst, 0)

    # The kernel takes an untracked tensor, which doesn't keep `src` alive.
    var tile = TileTensor(
        ptr=src.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        layout=row_major(rows, cols),
    )
    var func = ctx.compile_function[copy_tile[tile.LayoutType]]()
    ctx.enqueue_function(Config(num_cores=1), func, tile, dst)

    var words = List[UInt32](length=rows * cols, fill=0)
    ctx.enqueue_copy(words.unsafe_ptr(), dst)
    ctx.synchronize()
    _ = src
    for i in range(rows * cols):
        assert_equal(words[i], UInt32(i + 304), String("word ", i))


def _check_refused(
    ctx: DeviceContext, config: Config, contains: StringLiteral
) raises:
    """Checks a launch of `config` raises before it reaches the device."""
    var buf = ctx.enqueue_create_buffer[.uint32](NUM_THREADS)
    var func = ctx.compile_function[mark_threads]()
    with assert_raises(contains=contains):
        ctx.enqueue_function(config, func, buf)


def _check_grid_block_refused(ctx: DeviceContext) raises:
    """Checks the grid/block form refuses what it can't launch, rather than
    drop it."""
    var buf = ctx.enqueue_create_buffer[.uint32](NUM_THREADS)
    var func = ctx.compile_function[mark_threads]()
    with assert_raises(contains="doesn't take shared memory"):
        ctx.enqueue_function(
            func, buf, grid_dim=1, block_dim=1, shared_mem_bytes=64
        )
    with assert_raises(contains="doesn't take cluster dims or launch"):
        ctx.enqueue_function(
            func, buf, grid_dim=1, block_dim=1, cluster_dim=Dim(2)
        )


def main() raises:
    comptime assert (
        DeviceContext[default_qaic_accelerator()].ContextExecutionConfigType
        == Config
    )

    # The HAL dragonfly plugin fails on a process's second device context, so every
    # case shares this one.
    var ctx = DeviceContext.qaic()

    # Every case runs on cores counted up from core 0: a core set with gaps is
    # not supported.
    _check_compiled(ctx, Config(num_cores=2))
    _check_compiled(ctx, Config(num_cores=2, num_threads_per_core=2))
    # Thread 1 of cores 0 and 1: one thread mask, without thread 0.
    _check_compiled(ctx, Config(thread_mask=_thread_mask(1, TPC + 1)))
    # Threads 0 and 1 of core 0 and thread 0 of core 1: per-core thread masks.
    _check_compiled(ctx, Config(thread_mask=_thread_mask(0, 1, TPC)))
    # No threads launches nothing.
    _check_compiled(ctx, Config(num_threads=0))

    _check_compile_and_launch(ctx, Config(num_cores=3, num_threads_per_core=2))
    _check_stream(ctx, Config(thread_mask=_thread_mask(0, TPC + 1)))
    _check_grid_block(ctx)

    # Refused before launch, so none of these reach the device.
    comptime gaps = "counted up from core 0, without gaps"
    _check_refused(ctx, Config(thread_mask=_thread_mask(0, 2 * TPC)), gaps)
    _check_refused(ctx, Config(thread_mask=_thread_mask(TPC)), gaps)
    _check_refused(
        ctx,
        Config(_thread_mask(0), enable_vector_unit=False),
        "can't disable the vector units",
    )
    _check_refused(
        ctx,
        Config(_thread_mask(0), enable_matrix_unit=False),
        "can't disable the matrix units",
    )
    _check_refused(
        ctx,
        Config(_thread_mask(0), scratchpad_usage=1),
        "doesn't take scratchpad usage",
    )
    _check_grid_block_refused(ctx)
    _check_dynamic_tile_tensor(ctx)
