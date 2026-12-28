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
"""Per-thread event trace of `ffn_mega_kernel` (measurement build only).

`-D FFN_STAMP=True` makes every barrier, DMA wait and cross-NSP barrier of the
kernel append one event to the calling thread's slot in a scratch region past
the `partials` rows, so a host tool can rebuild each thread's timeline.

The default build must stay the production kernel, instruction for
instruction. The kernel therefore calls into the trace only inside
`comptime if FFN_STAMP`, with the original call in the `else`: a method call
on the trace, even one that compiles to the bare call it wraps, changed the
kernel's register allocation. The trace holds no state when the flag is off.

Event word, 64 bits: `id << 56 | duration << 32 | begin clock (low 32)`. A
marker (`id >= FFN_EV_MARK`) carries a loop trip count in the duration field
and no clock. Slot layout, in 64-bit words: 8 header words, then events.
Header: events (dropped ones counted), entry clock, end clock, `core | tid
<< 16`, magic, units, routed rows, UTIMER ticks over the kernel.
"""

from std.collections import Array
from std.sys import inlined_assembly
from std.sys.defines import get_defined_bool, get_defined_int
from qaic_max.qshim import qshim_sync_nsps, qshim_udma_wait
from qaic_max.sync import sync_threads

from ..utils import read_cycle_counter


@inline(.always)
def _read_utimer() -> UInt64:
    """The 19.2 MHz UTIMER, the reference the host turns PCYCLE into Hz with."""
    return inlined_assembly[
        "$0=c31:30", UInt64, constraints="=r", has_side_effect=True
    ]()


comptime FFN_STAMP: Bool = get_defined_bool["FFN_STAMP", False]()

comptime FFN_TRACE_SLOT_WORDS: Int = get_defined_int[
    "FFN_TRACE_SLOT_WORDS", 2048
]()
"""Words of one thread's trace slot: 2048 unless `-D FFN_TRACE_SLOT_WORDS=<n>`
(a Qwen-shape launch overflows 2048). Only meaningful with `FFN_STAMP`."""
comptime FFN_TRACE_HDR_WORDS: Int = 8
comptime FFN_TRACE_SLOTS_PER_CORE: Int = 8
comptime FFN_TRACE_MAGIC: UInt64 = 0xF5F5F5F5

# Barrier events (team = every thread of the core).
comptime FFN_EV_ENTRY: Int = 0
comptime FFN_EV_A_PRE: Int = 1
comptime FFN_EV_A_POST: Int = 2
comptime FFN_EV_GU_PRE: Int = 3
comptime FFN_EV_GU_POST: Int = 4
comptime FFN_EV_GU_MM: Int = 5
comptime FFN_EV_GU_FOLD: Int = 6
comptime FFN_EV_ACT: Int = 7
comptime FFN_EV_DN_START: Int = 8
comptime FFN_EV_DN_PRE: Int = 9
comptime FFN_EV_DN_POST: Int = 10
comptime FFN_EV_DN_STRIP: Int = 11
comptime FFN_EV_DN_END: Int = 12
comptime FFN_EV_DRAIN: Int = 13
comptime FFN_EV_NSP: Int = 14
comptime FFN_EV_CPOST: Int = 15
# DMA thread waits on a UDMA handle.
comptime FFN_EV_W_PREV: Int = 16
comptime FFN_EV_W_A: Int = 17
comptime FFN_EV_W_G: Int = 18
comptime FFN_EV_W_U: Int = 19
comptime FFN_EV_W_BD: Int = 20
comptime FFN_EV_W_C_DN: Int = 21
comptime FFN_EV_W_C_END: Int = 22
comptime FFN_EV_W_C_DRAIN: Int = 23
# A timed span that is not a wait: the scheduler fetch.
comptime FFN_EV_SCHED: Int = 24
# Markers.
comptime FFN_EV_MARK: Int = 128
comptime FFN_EV_M_UNIT: Int = 128
comptime FFN_EV_M_A: Int = 129
comptime FFN_EV_M_N1: Int = 130
comptime FFN_EV_M_K: Int = 131
comptime FFN_EV_M_NT: Int = 132


# The trace's running state, in 64-bit words: slot pointer, events counted,
# entry clock, entry UTIMER, tag, work units, routed rows. A disabled trace
# holds none, so the kernel it is compiled into is the untraced one.
comptime _FFN_TRACE_STATE_WORDS: Int = 7 if FFN_STAMP else 0
comptime _WORDS: Int = 0
comptime _COUNT: Int = 1
comptime _T_ENTRY: Int = 2
comptime _U_ENTRY: Int = 3
comptime _TAG: Int = 4
comptime _UNITS: Int = 5
comptime _ROWS: Int = 6


struct FFNTrace(Movable):
    var state: Array[UInt64, _FFN_TRACE_STATE_WORDS]

    @inline(.always)
    def __init__(out self, core: Int, thread_id: UInt32):
        self.state = Array[UInt64, _FFN_TRACE_STATE_WORDS](uninitialized=True)
        comptime if FFN_STAMP:
            self.state[_WORDS] = 0
            self.state[_COUNT] = 0
            self.state[_T_ENTRY] = read_cycle_counter()
            self.state[_U_ENTRY] = _read_utimer()
            self.state[_TAG] = UInt64(core) | (UInt64(thread_id) << 16)
            self.state[_UNITS] = 0
            self.state[_ROWS] = 0

    @inline(.always)
    def open(
        mut self,
        partials: Pointer[UInt8, MutUnsafeAnyOrigin],
        tail_offset: Int,
        core: Int,
        thread_id: UInt32,
    ):
        """Points the trace at this thread's slot of the scratch region that
        starts `tail_offset` bytes into `partials`."""
        comptime if FFN_STAMP:
            self.state[_WORDS] = UInt64(
                Int(
                    partials.unsafe_offset(
                        tail_offset
                        + (core * FFN_TRACE_SLOTS_PER_CORE + Int(thread_id))
                        * FFN_TRACE_SLOT_WORDS
                        * 8
                    )
                )
            )

    @inline(.always)
    def _slot(self) -> Pointer[UInt64, MutUnsafeAnyOrigin]:
        return Pointer[UInt64, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(self.state[_WORDS])
        )

    @inline(.always)
    def begin(self) -> UInt64:
        comptime if FFN_STAMP:
            return read_cycle_counter()
        else:
            return 0

    @inline(.always)
    def _put(mut self, word: UInt64):
        comptime if FFN_STAMP:
            var n = Int(self.state[_COUNT])
            if n < FFN_TRACE_SLOT_WORDS - FFN_TRACE_HDR_WORDS:
                self._slot().unsafe_offset(FFN_TRACE_HDR_WORDS + n)[] = word
            self.state[_COUNT] = UInt64(n + 1)

    @inline(.always)
    def end(mut self, id: Int, t0: UInt64):
        comptime if FFN_STAMP:
            var dur = (read_cycle_counter() - t0) & 0xFFFFFF
            self._put((UInt64(id) << 56) | (dur << 32) | (t0 & 0xFFFFFFFF))

    @inline(.always)
    def mark(mut self, id: Int, value: Int):
        comptime if FFN_STAMP:
            self._put((UInt64(id) << 56) | ((UInt64(value) & 0xFFFFFF) << 32))

    @inline(.always)
    def count_unit(mut self, rows: Int):
        """Counts a work unit of `rows` routed rows, for the slot header."""
        comptime if FFN_STAMP:
            self.state[_UNITS] += 1
            self.state[_ROWS] += UInt64(rows)

    @inline(.always)
    def sync(mut self, thread_id: UInt32, id: Int):
        var t0 = self.begin()
        sync_threads(thread_id)
        self.end(id, t0)

    @inline(.always)
    def sync_mask[mask: Int](mut self, thread_id: UInt32, id: Int):
        var t0 = self.begin()
        sync_threads[mask](thread_id)
        self.end(id, t0)

    @inline(.always)
    def wait(mut self, handle: UInt32, id: Int):
        var t0 = self.begin()
        _ = qshim_udma_wait(handle)
        self.end(id, t0)

    @inline(.always)
    def sync_nsps(mut self, mask: UInt32, id: Int):
        var t0 = self.begin()
        _ = qshim_sync_nsps(mask)
        self.end(id, t0)

    @inline(.always)
    def finish(mut self):
        comptime if FFN_STAMP:
            var slot = self._slot()
            slot.unsafe_offset(0)[] = self.state[_COUNT]
            slot.unsafe_offset(1)[] = self.state[_T_ENTRY]
            slot.unsafe_offset(2)[] = read_cycle_counter()
            slot.unsafe_offset(3)[] = self.state[_TAG]
            slot.unsafe_offset(4)[] = FFN_TRACE_MAGIC
            slot.unsafe_offset(5)[] = self.state[_UNITS]
            slot.unsafe_offset(6)[] = self.state[_ROWS]
            slot.unsafe_offset(7)[] = _read_utimer() - self.state[_U_ENTRY]
