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

"""Pipeline synchronization helpers for QAIC device code.

`QaicPipelineSync` coordinates a fixed-depth ring buffer between producer/consumer.
The producer waits for a free slot, fills it, and marks it ready. The
consumer waits for a ready slot, drains it, and marks it free again.

Because the pipe has multiple slots, the producer can continue filling later
slots while the consumer is still working on earlier ones. This allows DMA, HMX,
and HVX stages to overlap instead of running in strict lock-step.

The implementation uses two monotonic counters:

- `produced`: number of slots made ready by the producer.
- `consumed`: number of slots released by the consumer.

The difference `produced - consumed` is the number of filled slots currently in
the pipe. A value of `0` means the pipe is empty. A value equal to `depth` means
the pipe is full.

Barriers live in `qaic_max.sync`. What stays here are the cross-NSP
barriers over a caller-chosen core set, which that module does not cover.
"""

from std.atomic import Atomic
from std.bit import next_power_of_two
from std.collections.string.string_span import _get_kgen_string
from std.sys import size_of
from std.sys.defines import get_defined_bool
from std.sys.info import _accelerator_arch

from qaic_max.qshim import qshim_sync_nsps
from qaic_max.sync import (
    _relax,
    _syncht,
    sync_threads,
)
from qaic_max.target import (
    hmx_thread_id,
    npu_num_cores,
    npu_thread_idx,
    NPU_NUM_THREADS,
    nsp_mask,
)

comptime _SLOT_PIPES = get_defined_bool["QAIC_SLOT_PIPES", False]()
"""Build-time choice of `QaicPipelineSync`'s protocol: aggregate totals (the
default), or one produced and one consumed counter per slot with every
thread's own trip (`-D QAIC_SLOT_PIPES=1`), which needs no lock-step between
the threads of a side."""

comptime _PIPE_THREADS = NPU_NUM_THREADS
"""Trip words a per-slot pipe keeps after each side's counters, one per
thread of the core."""


# ===-----------------------------------------------------------------------===#
# Cross-NSP barriers
# ===-----------------------------------------------------------------------===#


@inline(.always)
def sync_threads_nsp_group[
    target_arch: StaticString = _accelerator_arch(),
](thread_id: UInt32, nsp_mask: UInt32):
    """All-thread barrier across a caller-selected group of NSP cores.

    Every thread of every core in `nsp_mask` must call this, and cores outside
    the mask must not: the cross-NSP rendezvous counts have to match.

    Thread 0 is the delegate. This is the difference from
    `qaic_max.sync.sync_threads_across_nsps`, which delegates
    through the DMA thread; the fused gemma4 steps and the matmul prepack
    barrier both hang when the announcement moves off T0.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.

    Args:
        thread_id: The calling thread's id.
        nsp_mask: Bitmask of the NSP cores that rendezvous.
    """
    sync_threads(thread_id)
    if thread_id == 0:
        _ = qshim_sync_nsps(nsp_mask)
    sync_threads(thread_id)


@inline(.always)
def sync_threads_all_nsps[
    target_arch: StaticString = _accelerator_arch(),
](thread_id: UInt32):
    """All-thread barrier across all active NSP cores.

    Every thread must call this.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.

    Args:
        thread_id: The calling thread's id.
    """
    sync_threads_nsp_group[target_arch](
        thread_id, UInt32(nsp_mask(npu_num_cores()))
    )


@inline(.always)
def sync_threads_in_mask_all_nsps[
    mask: UInt32,
    target_arch: StaticString = _accelerator_arch(),
    long_pause: Bool = True,
](thread_id: UInt32, nsp_mask: UInt32):
    """Cross-NSP barrier over an explicit local `mask`, HMX thread as delegate.

    Local -> global -> local barrier that syncs the exact `mask` (the FA
    {4 HVX + HMX} set) rather than the arch-wide HVX+HMX group. The HMX thread
    is the NSP delegate because it also drives DMA on the FA path, so it is the
    only thread that can safely announce this NSP's completion; a peer NSP that
    read the shared grid before those DMAs retired would see stale data. The
    explicit `mask` keeps this hang-free on aic200, where the accessor HVX+HMX
    mask spans 8 HVX threads the FA path never launches.

    `nsp_mask` is an arbitrary core set (a kv-head sharing group, not
    necessarily the low `n` cores), which is why this cannot route through
    `qaic_max.sync.sync_threads_across_nsps`.

    Parameters:
        mask: The exact local thread set (e.g. `FA_THREAD_MASK`).
        target_arch: Accelerator arch string; defaults to the compile target.
        long_pause: Use the longer (ms-scale) Hexagon `pause` while spinning.

    Args:
        thread_id: The calling thread's id.
        nsp_mask: Bitmask of NSP cores participating in the cross-NSP barrier.
    """
    sync_threads[Int(mask), long_pause](thread_id)
    if thread_id == UInt32(hmx_thread_id[target_arch]()):
        _ = qshim_sync_nsps(nsp_mask)
    sync_threads[Int(mask), long_pause](thread_id)


# ===-----------------------------------------------------------------------===#
# Shared ring state
# ===-----------------------------------------------------------------------===#


@fieldwise_init
@align(128)
struct _QAicCounter(TrivialRegisterPassable):
    """One cache line isolated monotonic counter."""

    var value: UInt32


@inline(.always)
def _pipe_words(depth: Int) -> Int:
    """Counters one side of a pipe allocates: its total, or its slots'
    counts and every thread's trip."""
    return depth + _PIPE_THREADS if _SLOT_PIPES else 1


comptime _SYNC_SUFFIX: StaticString = "._aic_syncpoint"
"""Marks a zero-initialized intra-kernel sync global. The offload module
splitter keeps every kernel that reaches one mutable global in a single module,
where only one kernel id survives ("missing kernelId"); `HexagonBackend::
isSharedMemoryGlobal` exempts names containing this suffix, as for
`create_syncpoint`, so each kernel gets its own copy."""


@inline(.always)
def _zeroed_counters[
    name: StaticString, suffix: StaticString, words: Int
]() -> Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]:
    """`words` zeroed counters (a cache line each) in one kernel global. An
    allocation with an initializer holds one element, so several counters
    are one vector of their lines."""
    comptime if words == 1:
        return {
            kgen_pointer = __mlir_op.`pop.global_alloc`[
                name=_get_kgen_string[name, suffix, _SYNC_SUFFIX](),
                count=Int(1).__mlir_index__(),
                _type=Pointer[
                    _QAicCounter, MutUnsafeUntrackedOrigin
                ]._mlir_kgen_pointer_type,
                alignment=Int(128).__mlir_index__(),
                initializer=_QAicCounter(value=0),
            ]()
        }
    else:
        comptime lanes = size_of[_QAicCounter]() // size_of[UInt32]()
        comptime width = Int(next_power_of_two(UInt64(words * lanes)))
        var vec: Pointer[
            SIMD[DType.uint32, width], MutUnsafeUntrackedOrigin
        ] = {
            kgen_pointer = __mlir_op.`pop.global_alloc`[
                name=_get_kgen_string[name, suffix, _SYNC_SUFFIX](),
                count=Int(1).__mlir_index__(),
                _type=Pointer[
                    SIMD[DType.uint32, width], MutUnsafeUntrackedOrigin
                ]._mlir_kgen_pointer_type,
                alignment=Int(128).__mlir_index__(),
                initializer=SIMD[DType.uint32, width](0),
            ]()
        }
        return vec.unsafe_bitcast[_QAicCounter]()


@inline(.always)
def _count(
    side: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin], slot: Int
) -> UInt32:
    return Atomic[UInt32].load[ordering=.acquire](
        Pointer(to=side.unsafe_offset(slot)[].value)
    )


@inline(.always)
def _own_trip(
    side: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin], depth: Int
) -> UInt32:
    """The calling thread's trip on this side (only it writes the word)."""
    return side.unsafe_offset(depth + npu_thread_idx())[].value


@inline(.always)
def _slot_done(
    side: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin], depth: Int
):
    """Counts the calling thread's current slot and moves it a trip on."""
    var mine = side.unsafe_offset(depth + npu_thread_idx())
    var trip = mine[].value
    _ = Atomic[UInt32].fetch_add[ordering=.release](
        Pointer(to=side.unsafe_offset(Int(trip % UInt32(depth)))[].value), 1
    )
    mine[].value = trip + 1


# ===-----------------------------------------------------------------------===#
# Producer / consumer handles
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct QaicPipelineProducer[
    depth: Int, num_producers: Int = 1, num_consumers: Int = 1
](TrivialRegisterPassable) where (depth == 1 or depth.is_power_of_two()):
    """Producer end of a `QaicPipelineSync`.

    Parameters:
        depth: Number of in flight slots in the ring (a power of two).
        num_producers: Number of producer threads that must each call
            `done()` per slot (defaults to 1). Set > 1 for N-producer /
            1-consumer patterns where every producer thread contributes
            one ack per slot; the consumer sees a slot only after all
            `num_producers` acks land.
        num_consumers: Number of consumer threads that must each call
            `done()` per slot to fully release it (defaults to 1). Set
            > 1 for 1-producer / N-consumer patterns where the producer
            waits for all N consumer acks before recycling the slot.
    """

    var _produced: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _consumed: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def wait(self) -> UInt32:
        """Blocks until a free slot is available, then returns its index.

        Returns:
            The index in `[0, depth)` of the slot the producer should fill next.
        """
        comptime if _SLOT_PIPES:
            var trip = _own_trip(self._produced, Self.depth)
            var slot = Int(trip % UInt32(Self.depth))
            _ = _spin_until_at_least[0](
                self._consumed.unsafe_offset(slot),
                UInt32(Self.num_consumers) * (trip // UInt32(Self.depth)),
            )
            return UInt32(slot)
        var produced = Atomic[UInt32].load[ordering=.acquire](
            Pointer(to=self._produced[].value)
        )
        # In M-N mode the produced counter advances by num_producers per
        # filled slot and the consumed counter by num_consumers per released
        # slot, so divide each to get logical slot counts.
        while (
            produced // UInt32(Self.num_producers)
            - Atomic[UInt32].load[ordering=.acquire](
                Pointer(to=self._consumed[].value)
            )
            // UInt32(Self.num_consumers)
        ) >= UInt32(Self.depth):
            _relax[long_pause=True]()
        return (produced // UInt32(Self.num_producers)) & UInt32(Self.depth - 1)

    @inline(.always)
    def done(self):
        """Signals the just filled slot to the consumer."""
        _syncht()
        comptime if _SLOT_PIPES:
            _slot_done(self._produced, Self.depth)
            return
        _ = Atomic[UInt32].fetch_add[ordering=.release](
            Pointer(to=self._produced[].value), 1
        )

    @inline(.always)
    def ready(self) -> Bool:
        """Returns True if a free slot is available right now (non-blocking).

        Returns:
            True if `produced/num_producers - consumed/num_consumers < depth`,
            else False.
        """
        comptime if _SLOT_PIPES:
            var trip = _own_trip(self._produced, Self.depth)
            return _count(
                self._consumed, Int(trip % UInt32(Self.depth))
            ) >= UInt32(Self.num_consumers) * (trip // UInt32(Self.depth))
        return self.pending() < UInt32(Self.depth)

    @inline(.always)
    def pending(self) -> UInt32:
        """Returns the current fill level: slots produced but not yet fully released.

        Returns:
            `produced - consumed/num_consumers`, in `[0, depth]`.
        """
        var produced = Atomic[UInt32].load[ordering=.acquire](
            Pointer(to=self._produced[].value)
        )
        var consumed = Atomic[UInt32].load[ordering=.acquire](
            Pointer(to=self._consumed[].value)
        )
        return produced // UInt32(Self.num_producers) - consumed // UInt32(
            Self.num_consumers
        )


@fieldwise_init
struct QaicPipelineConsumer[
    depth: Int, num_producers: Int = 1, num_consumers: Int = 1
](TrivialRegisterPassable) where (depth == 1 or depth.is_power_of_two()):

    """Consumer end of a `QaicPipelineSync`.

    Parameters:
        depth: Number of in flight slots in the ring (a power of two).
        num_producers: Number of producer threads that each contribute
            one ack per slot (defaults to 1). Set > 1 for N-producer /
            1-consumer patterns.
        num_consumers: Number of consumer threads that each contribute
            one ack per slot (defaults to 1). Set > 1 for 1-producer /
            N-consumer patterns.
    """

    var _produced: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _consumed: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def wait(self) -> UInt32:
        """Blocks until a filled slot is available, then returns its index.

        Returns:
            The index in `[0, depth)` of the slot the consumer should read next.
        """
        comptime if _SLOT_PIPES:
            var trip = _own_trip(self._consumed, Self.depth)
            var slot = Int(trip % UInt32(Self.depth))
            _ = _spin_until_at_least[0](
                self._produced.unsafe_offset(slot),
                UInt32(Self.num_producers) * (trip // UInt32(Self.depth) + 1),
            )
            return UInt32(slot)
        var consumed = Atomic[UInt32].load[ordering=.acquire](
            Pointer(to=self._consumed[].value)
        )
        # Logical slot counts on both sides: `produced // num_producers`
        # slots produced so far, `consumed // num_consumers` slots fully
        # released so far. Block while the two are equal (no fresh slot
        # yet). Collapses to the classic `produced > consumed` on both
        # 1-1 and 1-N pipes and correctly waits for all M producer acks
        # in the M-1 case.
        while (
            Atomic[UInt32].load[ordering=.acquire](
                Pointer(to=self._produced[].value)
            )
            // UInt32(Self.num_producers)
        ) <= consumed // UInt32(Self.num_consumers):
            _relax[long_pause=True]()
        return (consumed // UInt32(Self.num_consumers)) & UInt32(Self.depth - 1)

    @inline(.always)
    def done(self):
        """Releases the just drained slot back to the producer.

        In 1-N mode every consumer thread calls `done()` per slot; the
        slot is fully released back to the producer once all
        `num_consumers` acks land.
        """
        _syncht()
        comptime if _SLOT_PIPES:
            _slot_done(self._consumed, Self.depth)
            return
        _ = Atomic[UInt32].fetch_add[ordering=.release](
            Pointer(to=self._consumed[].value), 1
        )

    @inline(.always)
    def ready(self) -> Bool:
        """Returns True if a filled slot is available right now (non-blocking).

        Returns:
            True if `produced/num_producers > consumed/num_consumers`,
            else False.
        """
        comptime if _SLOT_PIPES:
            var trip = _own_trip(self._consumed, Self.depth)
            return _count(
                self._produced, Int(trip % UInt32(Self.depth))
            ) >= UInt32(Self.num_producers) * (trip // UInt32(Self.depth) + 1)
        var produced = Atomic[UInt32].load[ordering=.acquire](
            Pointer(to=self._produced[].value)
        )
        var consumed = Atomic[UInt32].load[ordering=.acquire](
            Pointer(to=self._consumed[].value)
        )
        return produced // UInt32(Self.num_producers) > consumed // UInt32(
            Self.num_consumers
        )


# ===-----------------------------------------------------------------------===#
# Pipe
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct QaicPipelineSync[
    depth: Int, num_producers: Int = 1, num_consumers: Int = 1
](TrivialRegisterPassable) where (depth == 1 or depth.is_power_of_two()):
    """Synchronizes a fixed-depth producer/consumer pipeline.


    Parameters:
        depth: Number of in-flight slots (a power of two). `depth ==
            1` degenerates to a lock-step handoff.
        num_producers: Number of producer threads that each contribute
            one ack per slot (defaults to 1). Set to M > 1 for
            M-producer / 1-consumer patterns.
        num_consumers: Number of consumer threads that each contribute
            one ack per slot (defaults to 1). Set to N > 1 for
            1-producer / N-consumer patterns.
    """

    var _produced: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _consumed: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]

    @staticmethod
    def create[name: StaticString = "_qaic_pipe"]() -> Self:
        """Creates a `QaicPipelineSync` with both counters zeroed, in kernel global memory.

        Parameters:
            name: Base symbol name for the two global allocations.

        Returns:
            A `QaicPipelineSync` whose producer and consumer counters start at 0.
        """
        # Arity is asserted here rather than in the struct's `where` clause:
        # callers derive it from `num_hvx_threads()`, whose target-dependent
        # default is not foldable while a signature constraint is being proven.
        comptime assert (
            Self.num_producers == 1 or Self.num_producers.is_power_of_two()
        ), "num_producers must be 1 or a power of two"
        comptime assert (
            Self.num_consumers == 1 or Self.num_consumers.is_power_of_two()
        ), "num_consumers must be 1 or a power of two"

        comptime words = _pipe_words(Self.depth)
        return Self(
            _zeroed_counters[name, "_produced", words](),
            _zeroed_counters[name, "_consumed", words](),
        )

    @inline(.always)
    def producer(
        self,
    ) -> QaicPipelineProducer[
        Self.depth, Self.num_producers, Self.num_consumers
    ]:
        """Returns the producer handle of this pipe.

        Returns:
            A `QaicPipelineProducer` viewing this pipe's counters.
        """
        return QaicPipelineProducer[
            Self.depth, Self.num_producers, Self.num_consumers
        ](self._produced, self._consumed)

    @inline(.always)
    def consumer(
        self,
    ) -> QaicPipelineConsumer[
        Self.depth, Self.num_producers, Self.num_consumers
    ]:
        """Returns the consumer handle of this pipe.

        Returns:
            A `QaicPipelineConsumer` viewing this pipe's counters.
        """
        return QaicPipelineConsumer[
            Self.depth, Self.num_producers, Self.num_consumers
        ](self._produced, self._consumed)


# ===-----------------------------------------------------------------------===#
# Per-slot pipe
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _spin_until_at_least[
    cap: Int
](
    counter: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin], target: UInt32
) -> Bool:
    """Spins until `counter >= target` with acquire semantics. With `cap`
    above 0, gives up after that many polls and returns False."""
    var polls = 0
    while (
        Atomic[UInt32].load[ordering=.acquire](Pointer(to=counter[].value))
        < target
    ):
        comptime if cap > 0:
            polls += 1
            if polls >= cap:
                return False
        _relax[long_pause=True]()
    return True


@fieldwise_init
struct QaicSlotPipeProducer[
    depth: Int, num_producers: Int = 1, num_consumers: Int = 1, cap: Int = 0
](TrivialRegisterPassable):
    """Producer end of a `QaicSlotPipe`. Each thread keeps its own trip, so
    its slot and the generation it waits for never depend on how far the
    other threads of either side have run."""

    var _produced: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _consumed: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _trip: UInt32

    @inline(.always)
    def wait(mut self) -> UInt32:
        """Blocks until every consumer released this slot's previous
        generation, then returns the slot.

        Returns:
            The slot index, `trip % depth`; `depth` when a capped wait gave
            up.
        """
        var slot = self._trip % UInt32(Self.depth)
        var gen = self._trip // UInt32(Self.depth)
        if not _spin_until_at_least[Self.cap](
            self._consumed.unsafe_offset(Int(slot)),
            UInt32(Self.num_consumers) * gen,
        ):
            return UInt32(Self.depth)
        return slot

    @inline(.always)
    def done(mut self):
        """Publishes this thread's share of the current slot."""
        _syncht()
        var slot = Int(self._trip % UInt32(Self.depth))
        _ = Atomic[UInt32].fetch_add[ordering=.release](
            Pointer(to=self._produced.unsafe_offset(slot)[].value), 1
        )
        self._trip += 1


@fieldwise_init
struct QaicSlotPipeConsumer[
    depth: Int, num_producers: Int = 1, num_consumers: Int = 1, cap: Int = 0
](TrivialRegisterPassable):
    """Consumer end of a `QaicSlotPipe`."""

    var _produced: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _consumed: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _trip: UInt32

    @inline(.always)
    def wait(mut self) -> UInt32:
        """Blocks until every producer published this slot's current
        generation, then returns the slot.

        Returns:
            The slot index, `trip % depth`; `depth` when a capped wait gave
            up.
        """
        var slot = self._trip % UInt32(Self.depth)
        var gen = self._trip // UInt32(Self.depth)
        if not _spin_until_at_least[Self.cap](
            self._produced.unsafe_offset(Int(slot)),
            UInt32(Self.num_producers) * (gen + 1),
        ):
            return UInt32(Self.depth)
        return slot

    @inline(.always)
    def done(mut self):
        """Releases the current slot back to the producers."""
        _syncht()
        var slot = Int(self._trip % UInt32(Self.depth))
        _ = Atomic[UInt32].fetch_add[ordering=.release](
            Pointer(to=self._consumed.unsafe_offset(slot)[].value), 1
        )
        self._trip += 1


@fieldwise_init
struct QaicSlotPipe[
    depth: Int, num_producers: Int = 1, num_consumers: Int = 1, cap: Int = 0
](TrivialRegisterPassable):
    """A fixed-depth ring with one produced and one consumed counter per
    slot, the protocol of a ring of hardware phase barriers.

    `QaicPipelineSync` counts every slot's acknowledgements in one pair of
    totals, so a thread that runs a trip ahead of the rest of its side is
    counted as if the slowest one had arrived: correct only while each side
    is kept within one trip by other barriers. Here a thread waits for
    generation `trip // depth` of slot `trip % depth`, which only that
    slot's own acknowledgements complete, so neither side needs lock-step.

    The counters must be zero when the kernel starts: `create` allocates
    zeroed ones, and a kernel that runs again on them calls `reset` from one
    thread ahead of a barrier every party joins.

    Parameters:
        depth: Number of slots.
        num_producers: Threads that each publish every slot.
        num_consumers: Threads that each release every slot.
        cap: Polls before a wait gives up (0: never).
    """

    var _produced: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]
    var _consumed: Pointer[_QAicCounter, MutUnsafeUntrackedOrigin]

    @staticmethod
    def create[name: StaticString = "_qaic_slot_pipe"]() -> Self:
        """Creates a pipe whose counters are zeroed kernel globals.

        Parameters:
            name: Base symbol name for the two global allocations.

        Returns:
            The pipe.
        """
        return Self(
            _zeroed_counters[name, "_produced", Self.depth](),
            _zeroed_counters[name, "_consumed", Self.depth](),
        )

    @staticmethod
    def over(storage: Pointer[UInt8, MutUnsafeAnyOrigin]) -> Self:
        """A pipe over caller storage: `2 * depth` counters of 128 bytes,
        produced first, zero at kernel start.

        Args:
            storage: The counters' base, 128-byte aligned.

        Returns:
            The pipe.
        """
        var produced = Pointer[_QAicCounter, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(storage)
        )
        return Self(produced, produced.unsafe_offset(Self.depth))

    @inline(.always)
    def reset(self):
        """Zeroes every counter; one thread, ahead of a barrier."""
        comptime for s in range(Self.depth):
            Atomic[UInt32].store(
                Pointer(to=self._produced.unsafe_offset(s)[].value), 0
            )
            Atomic[UInt32].store(
                Pointer(to=self._consumed.unsafe_offset(s)[].value), 0
            )
        _syncht()

    @inline(.always)
    def producer(
        self, trip: UInt32 = 0
    ) -> QaicSlotPipeProducer[
        Self.depth, Self.num_producers, Self.num_consumers, Self.cap
    ]:
        """Returns a producer end at a trip.

        Args:
            trip: The trip the end starts at.

        Returns:
            A `QaicSlotPipeProducer` viewing this pipe's counters.
        """
        return {self._produced, self._consumed, trip}

    @inline(.always)
    def consumer(
        self, trip: UInt32 = 0
    ) -> QaicSlotPipeConsumer[
        Self.depth, Self.num_producers, Self.num_consumers, Self.cap
    ]:
        """Returns a consumer end at a trip.

        Args:
            trip: The trip the end starts at.

        Returns:
            A `QaicSlotPipeConsumer` viewing this pipe's counters.
        """
        return {self._produced, self._consumed, trip}
