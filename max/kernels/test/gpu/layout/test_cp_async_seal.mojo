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
"""Runs the `cp.async` seal route end to end.

Each of a warp's threads copies 16 bytes with `CpAsync` and seals its copy
onto one mbarrier, initialized with one arrival per sealing thread. Every
thread then waits on the barrier and reads its neighbor's copy, so a seal
that does not arrive leaves the phase open. The kernel polls the barrier a
bounded number of times before the route's blocking wait, and reports a
timeout instead of hanging.
"""

from std.memory import unsafe_stack_allocation
from std.testing import assert_equal

from layout import TileTensor, row_major
from layout.atoms.cp_async import CpAsync
from layout.tma_async import SharedMemBarrier

from max.gpu import WARP_SIZE, barrier, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import fence_mbarrier_init

comptime THREADS = WARP_SIZE
comptime VALUES = 4
comptime NUM_ELEMENTS = THREADS * VALUES
comptime POLL_LIMIT = 1 << 20

comptime A = CpAsync[.float32, VALUES * 4]


def seal_kernel[
    src_origin: MutOrigin, dst_origin: MutOrigin, status_origin: MutOrigin
](
    src: MutPointer[Float32, src_origin],
    dst: MutPointer[Float32, dst_origin],
    status: MutPointer[Int32, status_origin],
):
    var smem = unsafe_stack_allocation[
        NUM_ELEMENTS, Float32, address_space=.shared, alignment=16
    ]()
    var mbar = unsafe_stack_allocation[
        1, SharedMemBarrier, address_space=.shared
    ]()
    var t = Int(thread_idx.x)
    if t == 0:
        mbar[].init(Int32(THREADS))
        fence_mbarrier_init()
    barrier()

    var g = src.unsafe_address_space_cast[.global]()
    A()(
        TileTensor(smem.unsafe_offset(t * VALUES), row_major[1, VALUES]()),
        TileTensor(g.unsafe_offset(t * VALUES), row_major[1, VALUES]()),
    )
    A.AsyncEngine.Barrier.Seal[MutUnsafeUntrackedOrigin](mbar)()

    var done = False
    for _ in range(POLL_LIMIT):
        if mbar[].try_wait(0):
            done = True
            break
    if not done:
        status.unsafe_offset(t)[] = 1
        return
    A.AsyncEngine.Barrier.Wait()(mbar, .even)
    status.unsafe_offset(t)[] = 0

    var peer = (t + 1) % THREADS
    for i in range(VALUES):
        dst.unsafe_offset(t * VALUES + i)[] = smem.unsafe_offset(
            peer * VALUES + i
        )[]


def test_seal_arrives_once_copies_complete() raises:
    with DeviceContext() as ctx:
        var src = ctx.enqueue_create_buffer[.float32](NUM_ELEMENTS)
        var dst = ctx.enqueue_create_buffer[.float32](NUM_ELEMENTS)
        var status = ctx.enqueue_create_buffer[.int32](THREADS)
        with src.map_to_host() as host:
            for i in range(NUM_ELEMENTS):
                host[i] = Float32(i)
        dst.enqueue_fill(Float32(-1))
        status.enqueue_fill(Int32(-1))
        ctx.enqueue_function[
            seal_kernel[origin_of(src), origin_of(dst), origin_of(status)]
        ](src, dst, status, grid_dim=1, block_dim=THREADS)

        var dst_host = ctx.enqueue_create_host_buffer[.float32](NUM_ELEMENTS)
        var status_host = ctx.enqueue_create_host_buffer[.int32](THREADS)
        ctx.enqueue_copy(dst_host, dst)
        ctx.enqueue_copy(status_host, status)
        ctx.synchronize()

        for t in range(THREADS):
            assert_equal(status_host[t], 0, String("thread ", t, " timed out"))
        for t in range(THREADS):
            var peer = (t + 1) % THREADS
            for i in range(VALUES):
                assert_equal(
                    dst_host[t * VALUES + i],
                    Float32(peer * VALUES + i),
                    String("thread ", t, " value ", i),
                )


def main() raises:
    test_seal_arrives_once_copies_complete()
