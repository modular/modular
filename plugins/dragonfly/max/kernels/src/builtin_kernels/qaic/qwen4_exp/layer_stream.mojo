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
"""The DMA-thread side of the decode layer skeleton: VTCM flag lines between the
DMA thread and the HVX threads of one core, and the weight stream."""

from std.atomic import Atomic, Ordering
from std.utils import StaticTuple

from qaic_max.qshim import LOG_MASK_FATAL, qshim_log
from qaic_max.sync import _relax, _syncht
from qaic_max.target import HVX_VECTOR_SIZE

from ..glm53.layer_common import U8Ptr
from qaic_max.dma import DMAOps

comptime LS_LINE: Int = HVX_VECTOR_SIZE
"""Bytes of one flag line."""
comptime _SPIN_CAP: Int = 1 << 26


@always_inline
def _ctr(addr: Int) -> Pointer[UInt32, MutUnsafeAnyOrigin]:
    return Pointer[UInt32, MutUnsafeAnyOrigin](unsafe_from_address=addr)


@always_inline
def ls_line(base: Int, i: Int) -> Int:
    """The address of flag line `i` of the block at `base`."""
    return base + i * LS_LINE


@always_inline
def ls_reset(base: Int, lines: Int):
    """Clears `lines` flag lines at `base`. One thread; the caller orders it
    before any use with a core barrier."""
    for i in range(lines):
        Atomic[UInt32].store(_ctr(ls_line(base, i)), 0)
    _syncht()


@always_inline
def ls_publish(addr: Int):
    """Counts one release on the flag at `addr`, after the writer's stores (VTCM
    stores through the HVX and DMA paths) have drained."""
    _syncht()
    var ctr = _ctr(addr)
    ctr[] = ctr[] + 1
    _syncht()


@always_inline
def ls_wait(addr: Int, target: Int):
    """Spins until the flag at `addr` has counted `target` releases."""
    var polls = 0
    while (
        Int(Atomic[UInt32].load[ordering=Ordering.acquire](_ctr(addr))) < target
    ):
        polls += 1
        if polls >= _SPIN_CAP:
            comptime msg: StaticString = "layer_stream: a flag wait gave up"
            qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())
        _relax[long_pause=True]()


@inline(.never)
def ls_issue_copies[
    n: Int
](
    thread: UInt32,
    srcs: StaticTuple[Int, n],
    dsts: StaticTuple[Int, n],
    bytes: StaticTuple[Int, n],
) -> StaticTuple[UInt32, n]:
    """DMA thread: issues the `n` linear copies `bytes[i]` from DDR address
    `srcs[i]` to VTCM address `dsts[i]` back to back, so the descriptors stay
    in flight together, and returns their handles."""
    var handles = StaticTuple[UInt32, n]()
    comptime for i in range(n):
        handles[i] = DMAOps.submit_linear_copy(
            thread,
            U8Ptr(unsafe_from_address=srcs[i]),
            bytes[i],
            U8Ptr(unsafe_from_address=dsts[i]),
            0,
        )
    return handles


@inline(.never)
def ls_drain_copies[
    n: Int
](handles: StaticTuple[UInt32, n], first: Int, count: Int, flags: Int):
    """DMA thread: waits copies `[first, first + count)` in order, each
    handle on the thread that issued it, and publishes flag line `i` of
    `flags` as copy `i` lands."""
    comptime for i in range(n):
        if i >= first and i < first + count:
            _ = DMAOps.wait(handles[i])
            ls_publish(ls_line(flags, i))
