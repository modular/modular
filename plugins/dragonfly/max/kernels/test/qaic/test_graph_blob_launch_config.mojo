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
"""Tests a graph blob's launch configuration and primitives on the device."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from std.utils.coord import Coord

from builtin_primitives.primitives import (
    _graph_blob_active_threads,
    _graph_blob_barrier,
    _graph_blob_is_thread_active,
    _graph_blob_launch_config,
)
from max._plugin import CurrentMaxPlugin
from max.algorithm.functional import elementwise
from max.gpu.host import (
    DeviceContext,
    GridBlockExecutionConfig,
    GridBlockLaunchConfig,
)

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.declarative import LaunchConfig
from qaic_max.sync import _relax
from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
    NPU_ALL_THREADS,
    NPU_NUM_CORES,
    NPU_NUM_THREADS,
)

comptime Words = Pointer[UInt32, MutUnsafeUntrackedOrigin]

comptime CORES = 4
comptime ROUNDS = 8


def _config(cores: Int) -> LaunchConfig:
    return LaunchConfig(num_cores=cores)


def test_dims_describe_the_configuration() raises:
    var config = _config(3)
    assert_equal(config.config.get_num_threads(), 3 * NPU_NUM_THREADS)
    assert_equal(config.get_grid_dim().x(), 3)
    assert_equal(config.get_block_dim().x(), NPU_ALL_THREADS)


def _blob_launch() raises -> GridBlockLaunchConfig:
    with DeviceContext.qaic() as ctx:
        return _graph_blob_launch_config(ctx)


def test_blob_launches_every_core_and_thread() raises:
    var launch = _blob_launch()
    assert_equal(launch.get_grid_dim().x(), NPU_NUM_CORES)
    assert_equal(launch.get_block_dim().x(), NPU_ALL_THREADS)


def _active_threads(
    config: LaunchConfig, launch: Some[GridBlockExecutionConfig]
) raises -> Int32:
    return _graph_blob_active_threads(
        config.get_grid_dim(),
        config.get_block_dim(),
        launch.get_grid_dim(),
        launch.get_block_dim(),
    )


def test_active_threads_is_the_call_grid() raises:
    var launch = _blob_launch()
    assert_equal(_active_threads(_config(3), launch), Int32(3))
    assert_equal(
        _active_threads(_config(NPU_NUM_CORES), launch), Int32(NPU_NUM_CORES)
    )


def test_active_threads_rejects_a_call_past_the_launch() raises:
    with assert_raises(contains="at most"):
        _ = _active_threads(_config(3), _config(2))


def _record_runs(dst: Words, active: Int32):
    """Thread 0 of each core records 1 if it runs the op and 2 if it doesn't,
    so that a slot no core wrote stays 0."""
    if npu_thread_idx() == 0:
        var runs = _graph_blob_is_thread_active(active)
        dst.unsafe_offset(npu_core_idx())[] = UInt32(1) if runs else UInt32(2)


def test_op_runs_only_on_its_cores() raises:
    comptime OP_CORES = 2
    var active = _active_threads(_config(OP_CORES), _blob_launch())
    with DeviceContext.qaic() as ctx:
        var out = ctx.enqueue_create_buffer[DType.uint32](CORES)
        out.enqueue_fill(0)
        var o: Words = out.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var f = ctx.compile_function[_record_runs]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=CORES),
            f,
            o,
            active,
        )
        var h = ctx.enqueue_create_host_buffer[DType.uint32](CORES)
        ctx.enqueue_copy(h, out)
        ctx.synchronize()
        _ = out^
        for c in range(CORES):
            assert_equal(h[c], UInt32(1) if c < OP_CORES else UInt32(2))


def _exchange(slots: Words, seen: Words):
    """Each round, thread 0 of each core writes its slot, and after a barrier
    reads its neighbor's.

    Higher cores write later, so a core that left the barrier before its
    neighbor's write would read the previous round's value. The second barrier
    keeps the next round's writes from landing before every core has read.
    """
    var core = npu_core_idx()
    var leader = npu_thread_idx() == 0
    for r in range(ROUNDS):
        if leader:
            for _ in range(core * 256):
                _relax[long_pause=False]()
            slots.unsafe_offset(core)[] = UInt32(r * 100 + core + 1)
        _graph_blob_barrier()
        if leader:
            seen.unsafe_offset(r * CORES + core)[] = slots.unsafe_offset(
                (core + 1) % CORES
            )[]
        _graph_blob_barrier()


def test_barrier_orders_writes_across_cores() raises:
    with DeviceContext.qaic() as ctx:
        var slots = ctx.enqueue_create_buffer[DType.uint32](CORES)
        var seen = ctx.enqueue_create_buffer[DType.uint32](ROUNDS * CORES)
        slots.enqueue_fill(0)
        seen.enqueue_fill(0)
        var s: Words = slots.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var v: Words = seen.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var f = ctx.compile_function[_exchange]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=CORES),
            f,
            s,
            v,
        )
        var h = ctx.enqueue_create_host_buffer[DType.uint32](ROUNDS * CORES)
        ctx.enqueue_copy(h, seen)
        ctx.synchronize()
        _ = slots^
        _ = seen^
        for r in range(ROUNDS):
            for c in range(CORES):
                assert_equal(
                    h[r * CORES + c], UInt32(r * 100 + (c + 1) % CORES + 1)
                )


comptime FOREACH_WIDTH = 32


def _visit[
    rank: Int, width: Int
](idx: Coord, visits: Words, ran_on: Words, cols: Int):
    """Counts a visit to each of the `width` elements from `idx`, and records
    the thread that made it as `16 * core + thread`."""
    var offset: Int
    comptime if rank == 1:
        offset = Int(idx[0])
    else:
        offset = Int(idx[0]) * cols + Int(idx[1])
    var thread = UInt32(16 * npu_core_idx() + npu_thread_idx())
    for k in range(width):
        visits.unsafe_offset(offset + k)[] += 1
        ran_on.unsafe_offset(offset + k)[] = thread


def _foreach_kernel[
    rank: Int
](visits: Words, ran_on: Words, rows: Int32, cols: Int32):
    """Visits `rows` by `cols` elements, or as many in rank 1, through the
    plugin hook a graph blob's generated elementwise kernel runs."""
    var c = Int(cols)

    def body[width: Int, alignment: Int = 1](idx: Coord) {imm}:
        _visit[rank, width](idx, visits, ran_on, c)

    comptime if rank == 1:
        CurrentMaxPlugin.elementwise_device_fn[FOREACH_WIDTH](
            body, Coord(Int(rows) * c)
        )
    else:
        CurrentMaxPlugin.elementwise_device_fn[FOREACH_WIDTH](
            body, Coord(Int(rows), c)
        )


def _visit_with_elementwise[
    rank: Int
](
    ctx: DeviceContext, visits: Words, ran_on: Words, rows: Int, cols: Int
) raises:
    """Visits the same elements as `_foreach_kernel`, in an elementwise
    kernel's own launch."""

    def body[
        width: Int, alignment: Int = 1
    ](idx: Coord) {var visits, var ran_on, var cols}:
        _visit[rank, width](idx, visits, ran_on, cols)

    comptime if rank == 1:
        elementwise[FOREACH_WIDTH](body, Coord(rows * cols), ctx)
    else:
        elementwise[FOREACH_WIDTH](body, Coord(rows, cols), ctx)


def _check_foreach[rank: Int](rows: Int, cols: Int) raises:
    """Checks that `elementwise_device_fn` in a blob's launch visits each
    element once, on an HVX thread, and on the same thread as an elementwise
    kernel's launch."""
    var n = rows * cols
    with DeviceContext.qaic() as ctx:
        var buffers = [
            ctx.enqueue_create_buffer[DType.uint32](n) for _ in range(4)
        ]
        var words = List[Words]()
        for ref buffer in buffers:
            buffer.enqueue_fill(0)
            words.append(
                buffer.unsafe_ptr().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        var launch = _graph_blob_launch_config(ctx)
        var f = ctx.compile_function[_foreach_kernel[rank]]()
        ctx.enqueue_function(
            f,
            words[0],
            words[1],
            Int32(rows),
            Int32(cols),
            grid_dim=launch.get_grid_dim(),
            block_dim=launch.get_block_dim(),
        )
        _visit_with_elementwise[rank](ctx, words[2], words[3], rows, cols)
        var hosts = [
            ctx.enqueue_create_host_buffer[DType.uint32](n) for _ in range(4)
        ]
        for i in range(4):
            ctx.enqueue_copy(hosts[i], buffers[i])
        ctx.synchronize()
        _ = buffers^
        for e in range(n):
            assert_equal(hosts[0][e], UInt32(1))
            assert_equal(hosts[2][e], UInt32(1))
            assert_true(Int(hosts[1][e] % 16) < num_hvx_threads())
            assert_equal(hosts[1][e], hosts[3][e])


def test_foreach_rank_1() raises:
    # Not a multiple of the SIMD width or of the thread count, so threads run
    # aligning prefixes, full-width calls and tails.
    _check_foreach[1](1, 6437)


def test_foreach_rank_2() raises:
    # Rows of 75, not a multiple of the SIMD width, and threads whose ranges
    # start and end mid-row.
    _check_foreach[2](37, 75)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
