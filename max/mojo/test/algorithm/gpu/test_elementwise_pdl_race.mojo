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
"""PDL race test for `elementwise` at each supported `pdl_level`.

A real PDL chain runs with no host sync between launches:

1. `slow_producer` releases its dependent at entry, sleeps, then overwrites the
   stale input (1.0) with the real one (2.0).
2. `elementwise` computes `y = 3 * x` at the level under test. A loop that read
   `x` before its PDL wait would see the stale input.
3. `consumer` waits, then copies `y` out. A store that is not yet visible after
   the consumer's wait shows up as a mismatch.

`ON` and `OVERLAP_AT_BEGINNING` must both give exactly 6.0 everywhere.
"""

from max.algorithm.functional import elementwise
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)
from std.sys import simd_width_of
from std.sys.intrinsics import llvm_intrinsic
from std.testing import assert_equal, TestSuite
from std.utils import IndexList
from std.utils.coord import Coord, coord_to_index_list

comptime dtype = DType.float32


def slow_producer(
    x: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    length: Int32,
    delay_us: Int32,
):
    """Releases the dependent grid at entry, sleeps, then writes `x`."""
    launch_dependent_grids()
    # nanosleep caps at about 1 ms per call.
    var left = Int(delay_us)
    while left > 0:
        llvm_intrinsic["llvm.nvvm.nanosleep", NoneType](Int32(1_000_000))
        left -= 1000
    var tid = thread_idx.x + block_idx.x * block_dim.x
    for i in range(tid, Int(length), grid_dim.x * block_dim.x):
        x.unsafe_offset(i).unsafe_store(2.0)


def consumer(
    src: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    dst: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    length: Int32,
):
    """Waits for the elementwise grid, then copies its output."""
    wait_on_dependent_grids()
    var tid = thread_idx.x + block_idx.x * block_dim.x
    for i in range(tid, Int(length), grid_dim.x * block_dim.x):
        dst.unsafe_offset(i).unsafe_store(src.unsafe_offset(i).unsafe_load())


def run_chain[
    pdl_level: PDLLevel
](ctx: DeviceContext, length: Int, iters: Int) raises:
    comptime width = simd_width_of[dtype, target=ctx.target]()
    var stale_host = ctx.enqueue_create_host_buffer[dtype](length)
    var out_host = ctx.enqueue_create_host_buffer[dtype](length)
    for i in range(length):
        stale_host[i] = 1.0

    var x_device = ctx.enqueue_create_buffer[dtype](length)
    var y_device = ctx.enqueue_create_buffer[dtype](length)
    var out_device = ctx.enqueue_create_buffer[dtype](length)
    var x = Span(unsafe_ptr=x_device.unsafe_ptr(), length=length)
    var y = Span(unsafe_ptr=y_device.unsafe_ptr(), length=length)

    @inline(.always)
    def triple[simd_width: Int, alignment: Int = 1](idx0: Coord) {var x, var y}:
        var i = rebind[IndexList[1]](coord_to_index_list(idx0))[0]
        y.unsafe_ptr().unsafe_store[width=simd_width](
            i, x.unsafe_ptr().unsafe_load[width=simd_width](i) * 3
        )

    for _ in range(iters):
        ctx.enqueue_copy(x_device, stale_host)
        ctx.enqueue_memset[dtype](y_device, 0)
        ctx.enqueue_memset[dtype](out_device, 0)

        ctx.enqueue_function[slow_producer](
            x_device,
            Int32(length),
            Int32(200),
            grid_dim=4,
            block_dim=64,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )
        elementwise[width, pdl_level=pdl_level](triple, Coord(length), ctx)
        ctx.enqueue_function[consumer](
            y_device,
            out_device,
            Int32(length),
            grid_dim=8,
            block_dim=128,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )

        ctx.enqueue_copy(out_host, out_device)
        ctx.synchronize()
        for i in range(length):
            assert_equal(out_host[i], 6.0)


def test_elementwise_pdl_on() raises:
    with DeviceContext() as ctx:
        run_chain[PDLLevel.ON](ctx, 1 << 20, 20)
        run_chain[PDLLevel.ON](ctx, 1003, 20)


def test_elementwise_pdl_overlap_at_beginning() raises:
    with DeviceContext() as ctx:
        run_chain[PDLLevel.OVERLAP_AT_BEGINNING](ctx, 1 << 20, 20)
        run_chain[PDLLevel.OVERLAP_AT_BEGINNING](ctx, 1003, 20)


def main() raises:
    # TODO(MOCO-2556): Use automatic discovery when it can handle thread_idx.
    var suite = TestSuite()

    suite.test[test_elementwise_pdl_on]()
    suite.test[test_elementwise_pdl_overlap_at_beginning]()

    suite^.run()
