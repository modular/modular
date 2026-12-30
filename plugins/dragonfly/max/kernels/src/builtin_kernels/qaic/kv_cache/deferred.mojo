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
"""The deferred-KV kernel module: one home for the paged pool's kernel side.

A pointer kernel argument is mapped for the whole launch, so the KV pool is
bounded by what one launch can map. In deferred mode the pool arrives as a
`DeferredBuffer` instead and the kernels map, on demand, the blocks they
touch. The driver pins whole 16 MiB granules, so each map covers a granule
window that serves every block inside it. This module holds every piece of
that mechanism the kernels share:

- `KVCacheArg`, the pool's kernel-argument type in either mode;
- `KVBlockMapping`, a storing thread's single granule window;
- `KVPageMap`, a load thread's LRU set of granule windows over the blocks
  it reads;
- `DMAKVMap` and `dma_kv_store_row`, the DMA-KV mode's load-side map and
  row store;
- `deferred_kv_blocks`, which builds the pool's `DeferredBuffer` from its
  rank-6 tensor.

A kernel with both storing threads and a load thread holds both:
`KVBlockMapping` for the blocks written, `KVPageMap` for the blocks read.
"""

from std.math import align_down, align_up, ceildiv
from std.os import abort
from std.sys import size_of

from layout import TensorEngine, TensorLayout, TileTensor

from qaic_max.dma import DMAOps, DMAPointer
from qaic_max.mapping import (
    MAP_ALIGN,
    DeferredBuffer,
    MappedSpan,
    unsafe_unmap,
)
from qaic_max.qshim import AicJitPtr, to_aic_jit_ptr
from qaic_max.sync import _syncht
from qaic_max.target import npu_thread_idx

# The mapping window is pinned in whole granules of the buffer, shared by the
# live maps in one granule; a map that crosses a boundary costs two.
comptime KV_MAP_GRANULE_BYTES: Int = 16 * 1024 * 1024
# Granules the kernels' own maps may hold on one core: the page map's 64 plus
# 32 for storing threads' block windows. The rest of the ~235 is the launch's.
# AI200 check: granule size and ~235/core measured on AI100 only; unverified.
comptime KV_MAP_GRANULE_BUDGET: Int = 96
# A mapper's phase before its first map tells it where the granules start.
comptime KV_MAP_PHASE_UNKNOWN: UInt32 = UInt32.max

# A page map's default share: the room the driver leaves for the kernel's own
# maps (kMaxMappableAllocBytes less kPerCommandBufferWorkingSetReserveBytes in
# plugins/dragonfly/runtime/lib/QAICDriver/QAICHardware.h), 64 granules.
comptime KV_PAGE_MAP_WINDOW_BYTES: Int = 1024 * 1024 * 1024
comptime KV_PAGE_MAP_DEFAULT_SLOTS: Int = 8
comptime KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES: Int = (
    KV_PAGE_MAP_WINDOW_BYTES // KV_PAGE_MAP_DEFAULT_SLOTS
)
# The most granules one page map may hold: its share of the budget.
comptime KV_PAGE_MAP_MAX_GRANULES: Int = (
    KV_PAGE_MAP_WINDOW_BYTES // KV_MAP_GRANULE_BYTES
)


comptime KVCacheArg[dtype: DType, deferred_kv: Bool, dma_kv: Bool = False] = (
    DMAPointer[Scalar[dtype]] if dma_kv else (
        DeferredBuffer[dtype] if deferred_kv else Pointer[
            Scalar[dtype], MutUnsafeAnyOrigin
        ]
    )
)
"""The paged KV pool as a kernel argument: in DMA-KV mode (`dma_kv`, AI200) a
`DMAPointer` holding the pool's full 64-bit address, which the launch maps as
HSV39 and the kernel reaches only through DMA, so device memory rather than
the NSP's 32-bit window bounds the pool; in deferred mode (AI100) a
`DeferredBuffer` the kernel maps block by block; otherwise a plain pointer."""


@fieldwise_init
struct GranuleWindow(TrivialRegisterPassable):
    """A granule-aligned region of a buffer: its first element, its element
    count and the granules a map of it pins."""

    var first: UInt64
    var count: Int
    var granules: Int

    @always_inline
    def covers(self, first: UInt64, count: Int) -> Bool:
        """Returns whether elements `[first, first + count)` lie inside the
        window."""
        var stop = self.first + UInt64(self.count)
        return first >= self.first and first + UInt64(count) <= stop


@always_inline
def granules_spanned(lo: UInt64, hi: UInt64, phase: UInt32) -> Int:
    """Returns the granules a map of bytes `[lo, hi)` of a buffer pins, where
    the buffer starts `phase` bytes past a granule boundary. The map starts
    `MAP_ALIGN`-aligned, at or below `lo`. With the phase unknown, the most it
    can pin."""
    comptime G = UInt64(KV_MAP_GRANULE_BYTES)
    var base = align_down(lo, MAP_ALIGN)
    if phase == KV_MAP_PHASE_UNKNOWN:
        return Int(ceildiv(hi - base, G)) + 1
    var p = UInt64(phase)
    return Int((hi + p - 1) // G - (base + p) // G) + 1


@always_inline
def granule_window(
    lo: UInt64, hi: UInt64, end: UInt64, phase: UInt32, elem_bytes: Int
) -> GranuleWindow:
    """Rounds bytes `[lo, hi)` out to whole granules, clamped to the buffer.

    The window never starts where the map's `MAP_ALIGN` rounding would reach
    back into the previous granule, unless `lo` itself is that close to the
    boundary. With the phase unknown the window is `[lo, hi)` itself. Bytes
    past `end` are cut off, so check the window `covers` the block.

    Args:
        lo: First byte needed, a multiple of `elem_bytes`.
        hi: One past the last byte needed, a multiple of `elem_bytes`.
        end: The buffer's byte count.
        phase: Bytes the buffer starts past a granule boundary, or
            `KV_MAP_PHASE_UNKNOWN`.
        elem_bytes: The element size.

    Returns:
        The window, in elements, and its granule cost.
    """
    comptime G = UInt64(KV_MAP_GRANULE_BYTES)
    var start = lo
    var stop = hi
    if phase != KV_MAP_PHASE_UNKNOWN:
        var p = UInt64(phase)
        start = align_down(lo + p, G)
        start = start - p if start > p else UInt64(0)
        start = align_up(start, MAP_ALIGN)
        if start > lo:
            start = align_down(lo, MAP_ALIGN)
        stop = min(align_up(hi + p, G) - p, end)
    var eb = UInt64(elem_bytes)
    start = align_down(start, eb)
    stop = max(align_down(stop, eb), start)
    return GranuleWindow(
        start // eb,
        Int((stop - start) // eb),
        granules_spanned(start, stop, phase),
    )


@always_inline
def granule_phase(va: Int, first_byte: UInt64) -> UInt32:
    """Returns the buffer's phase from a map of byte `first_byte` at `va`: a
    mapped address keeps the offset within its granule. Only the granule
    accounting depends on it, never which bytes a map holds."""
    return (UInt32(va) - UInt32(first_byte)) & UInt32(KV_MAP_GRANULE_BYTES - 1)


trait PageMap:
    """A body's page map: the on-demand mapping of paged-KV blocks."""

    comptime wide: Bool
    """Whether the map names blocks by 64-bit DMA address (`dma_address`)
    rather than by NSP address (`address`)."""

    def address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Int:
        ...

    def dma_address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> AicJitPtr:
        ...

    def reserve(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Bool:
        ...

    def fence(mut self):
        ...

    def release(mut self):
        ...


struct NoPageMap(PageMap):
    """The pointer-mode page map: the launch maps the whole pool, so the
    bodies' page map holds nothing and releases nothing. Its `PageMap`
    members exist only so the shared helpers type-check; the pointer-mode
    bodies never call them."""

    comptime wide = False

    def __init__(out self):
        pass

    def address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Int:
        abort("NoPageMap.address: the launch maps the whole pool")

    def dma_address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> AicJitPtr:
        abort("NoPageMap.dma_address: the launch maps the whole pool")

    def reserve(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Bool:
        abort("NoPageMap.reserve: the launch maps the whole pool")

    def fence(mut self):
        pass

    def release(mut self):
        pass


comptime KV_BLOCK_MAP_GRANULES: Int = 2
"""Granules a `KVBlockMapping` holds: two when its block crosses a boundary."""


struct KVBlockMapping[dtype: DType](Movable):
    """One storing thread's deferred-KV mapping state: one granule window,
    replaced only for a block outside it, and unmapped by the span's deinit.
    `cur_block` starts at -1, which no block id equals.
    """

    var cur_block: Int
    var span: Optional[MappedSpan[Self.dtype]]
    var _first: UInt64
    var _phase: UInt32
    var _va: Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]

    def __init__(out self):
        self.cur_block = -1
        self.span = None
        self._first = 0
        self._phase = KV_MAP_PHASE_UNKNOWN
        self._va = Pointer[
            Scalar[Self.dtype], MutUnsafeUntrackedOrigin
        ].unsafe_dangling()

    def block(
        mut self,
        kv_blocks: DeferredBuffer[Self.dtype],
        block_idx: Int,
        block_elems: Int,
    ) -> Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]:
        """Returns block `block_idx`'s start, mapping it on a change of block.

        The offset is a 64-bit element count: a pool can pass 2^31 elements.
        The caller drains its stores before asking for another block, because
        the old window is unmapped first.

        Args:
            kv_blocks: The pool, unmapped by the launch.
            block_idx: The block the item writes.
            block_elems: Elements per block (the rank-6 block stride).

        Returns:
            The block's first element.
        """
        comptime eb = size_of[Scalar[Self.dtype]]()
        if block_idx != self.cur_block:
            self.cur_block = block_idx
            var off = UInt64(block_idx) * UInt64(block_elems)
            var held = False
            if case .some(ref span) = self.span:
                held = GranuleWindow(self._first, len(span), 0).covers(
                    off, block_elems
                )
            if not held:
                self.span = None
                var w = granule_window(
                    off * UInt64(eb),
                    (off + UInt64(block_elems)) * UInt64(eb),
                    kv_blocks.count64() * UInt64(eb),
                    self._phase,
                    eb,
                )
                if not w.covers(off, block_elems):
                    abort("KVBlockMapping.block: the block is past the pool")
                self._first = w.first
                self.span = kv_blocks.map(w.first, w.count)
            guard case .some(ref span) = self.span else:
                abort("KVBlockMapping.block: the block is not mapped")
            if not held:
                self._phase = granule_phase(
                    Int(span.unsafe_ptr()), self._first * UInt64(eb)
                )
            self._va = Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(span.unsafe_ptr())
            ).unsafe_offset(Int(off - self._first))
        return self._va.as_unsafe_any_origin()


def check_page_map_config[slots: Int, max_granules: Int]():
    """Fails compilation for a `KVPageMap` with no slot, fewer than two
    granules, or more granules than its share of `KV_MAP_GRANULE_BUDGET`.
    One block can span two granules, so one granule never fits a miss."""
    comptime assert KV_PAGE_MAP_MAX_GRANULES < KV_MAP_GRANULE_BUDGET
    comptime assert (
        slots > 0 and max_granules >= 2
    ), "KVPageMap: needs a slot and two granules"
    comptime assert (
        max_granules <= KV_PAGE_MAP_MAX_GRANULES
    ), "KVPageMap: max_granules passes KV_PAGE_MAP_MAX_GRANULES"


def check_page_map_in_flight[slots: Int, max_run_bytes: Int]():
    """Fails compilation when `slots` full windows of `max_run_bytes` pass
    `KV_PAGE_MAP_MAX_GRANULES`: a miss could then evict a window a DMA still
    reads. A caller that keeps DMAs in flight through `address` needs this."""
    comptime assert (
        slots * max(max_run_bytes // KV_MAP_GRANULE_BYTES, 2)
        <= KV_PAGE_MAP_MAX_GRANULES
    ), "KVPageMap: slots full windows pass KV_PAGE_MAP_MAX_GRANULES"


struct KVPageMap[
    dtype: DType,
    slots: Int = KV_PAGE_MAP_DEFAULT_SLOTS,
    max_run_bytes: Int = KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
    max_granules: Int = min(
        slots * max(max_run_bytes // KV_MAP_GRANULE_BYTES, 2),
        KV_PAGE_MAP_MAX_GRANULES,
    ),
](PageMap):
    """Mapped granule windows of a paged cache, LRU-evicted, owned by the one
    load thread that forms KV addresses. Any block inside a window hits it. An
    old window can still have a DMA in flight, so eviction is by last use.

    Parameters:
        dtype: The cache's element type.
        slots: How many windows stay mapped at once.
        max_run_bytes: Cap on one window that the lookup-table extension
            builds, rounded down to granules. One block is always mapped.
        max_granules: Cap on the granules all windows pin together, at most
            `KV_PAGE_MAP_MAX_GRANULES`. A caller of `address` must keep its
            DMAs in flight within it; a caller of `reserve` is told when they
            do not fit.
    """

    comptime wide = False
    comptime _ELEM_BYTES = size_of[Scalar[Self.dtype]]()
    # Each window pins a granule or more, so the table needs no more entries.
    comptime _N = min(Self.slots, Self.max_granules)

    var _buf: DeferredBuffer[Self.dtype]
    var _block_elems: Int
    var _first: Array[UInt64, Self._N]
    var _count: Array[Int, Self._N]
    var _cost: Array[Int, Self._N]
    var _va: Array[
        Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin], Self._N
    ]
    var _stamp: Array[UInt64, Self._N]
    var _tick: UInt64
    var _fence: UInt64
    var _phase: UInt32
    var _held: Int
    var _used: Int

    def __init__(out self, buf: DeferredBuffer[Self.dtype], block_elems: Int):
        """Prepares an empty map over `buf`'s blocks.

        Args:
            buf: The cache, unmapped until `address` needs a block.
            block_elems: Elements per block (the rank-6 block stride).
        """
        check_page_map_config[Self.slots, Self.max_granules]()
        self._buf = buf
        self._block_elems = block_elems
        self._first = Array[UInt64, Self._N](fill=0)
        self._count = Array[Int, Self._N](fill=0)
        self._cost = Array[Int, Self._N](fill=0)
        self._va = Array[
            Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin], Self._N
        ](
            fill=Pointer[
                Scalar[Self.dtype], MutUnsafeUntrackedOrigin
            ].unsafe_dangling()
        )
        self._stamp = Array[UInt64, Self._N](fill=0)
        self._tick = 0
        self._fence = 0
        self._phase = KV_MAP_PHASE_UNKNOWN
        self._held = 0
        self._used = 0

    def held_granules(self) -> Int:
        """Returns the granules the mapped windows pin, at most
        `max_granules`."""
        return self._held

    def address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Int:
        """Returns the VA of block `block_id`'s start, mapping it on a miss.

        A miss extends the run along `lut_row` over consecutive blocks of live
        pages, and unmaps the least recently used windows until it fits.

        Args:
            block_id: The block the next K/V DMA reads.
            lut_row: The row's lookup table in VTCM (already offset to the
                row).
            page_idx: The block's position in the row.
            live_pages: The row's live page count.

        Returns:
            The virtual address of the block's first element.
        """
        var slot = self._find(block_id)
        if slot < 0:
            slot = self._map(block_id, lut_row, page_idx, live_pages, False)
        return self._hit(slot, block_id)

    def reserve(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Bool:
        """Maps block `block_id` as `address` does, unless that would unmap a
        window used since the last `fence`.

        Args:
            block_id: The block a coming DMA reads.
            lut_row: The row's lookup table in VTCM.
            page_idx: The block's position in the row.
            live_pages: The row's live page count.

        Returns:
            False if the DMAs in flight must be waited first.
        """
        var slot = self._find(block_id)
        if slot < 0:
            slot = self._map(block_id, lut_row, page_idx, live_pages, True)
            if slot < 0:
                return False
        _ = self._hit(slot, block_id)
        return True

    def fence(mut self):
        """Declares every DMA through the windows complete."""
        self._fence = self._tick

    def _find(self, block_id: Int) -> Int:
        var lo = UInt64(block_id) * UInt64(self._block_elems)
        for i in range(self._used):
            if GranuleWindow(self._first[i], self._count[i], 0).covers(
                lo, self._block_elems
            ):
                return i
        return -1

    def _hit(mut self, slot: Int, block_id: Int) -> Int:
        self._tick += 1
        self._stamp[slot] = self._tick
        var lo = UInt64(block_id) * UInt64(self._block_elems)
        return Int(self._va[slot]) + (
            Int(lo - self._first[slot]) * Self._ELEM_BYTES
        )

    def _window(self, block_id: Int, blocks: Int) -> GranuleWindow:
        var block_bytes = UInt64(self._block_elems) * UInt64(Self._ELEM_BYTES)
        var lo = UInt64(block_id) * block_bytes
        return granule_window(
            lo,
            lo + UInt64(blocks) * block_bytes,
            self._buf.count64() * UInt64(Self._ELEM_BYTES),
            self._phase,
            Self._ELEM_BYTES,
        )

    def _map(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
        fenced: Bool,
    ) -> Int:
        var w = self._window(block_id, 1)
        var cap = max(Self.max_run_bytes // KV_MAP_GRANULE_BYTES, w.granules)
        var k = 1
        while page_idx + k < live_pages:
            if Int(lut_row.unsafe_offset(page_idx + k)[]) != block_id + k:
                break
            var next = self._window(block_id, k + 1)
            if next.granules > min(cap, Self.max_granules):
                break
            w = next
            k += 1
        if not w.covers(
            UInt64(block_id) * UInt64(self._block_elems), self._block_elems
        ):
            abort("KVPageMap: the block is past the pool")
        if w.granules > Self.max_granules:
            abort("KVPageMap: one block exceeds the granule cap")
        while (
            self._used == Self._N or self._held + w.granules > Self.max_granules
        ):
            # Rows can share prefix pages, so the oldest window can still have
            # a DMA in flight: evict by last use, not by age.
            var old = 0
            for i in range(1, self._used):
                if self._stamp[i] < self._stamp[old]:
                    old = i
            if fenced and self._stamp[old] > self._fence:
                return -1
            self._drop(old)
        var slot = self._used
        # The offset is a full 64-bit element count, so a pool larger than
        # 2^32 elements maps the right block past that point.
        var va = self._buf.unsafe_map(w.first, w.count)
        var first_byte = w.first * UInt64(Self._ELEM_BYTES)
        self._phase = granule_phase(Int(va), first_byte)
        var cost = granules_spanned(
            first_byte,
            first_byte + UInt64(w.count) * UInt64(Self._ELEM_BYTES),
            self._phase,
        )
        self._first[slot] = w.first
        self._count[slot] = w.count
        self._cost[slot] = cost
        self._va[slot] = va
        self._held += cost
        self._used += 1
        return slot

    def _drop(mut self, slot: Int):
        unsafe_unmap(self._va[slot])
        self._held -= self._cost[slot]
        self._used -= 1
        self._first[slot] = self._first[self._used]
        self._count[slot] = self._count[self._used]
        self._cost[slot] = self._cost[self._used]
        self._va[slot] = self._va[self._used]
        self._stamp[slot] = self._stamp[self._used]

    def dma_address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> AicJitPtr:
        """Returns `address` widened to the qshim's 64-bit address ABI."""
        return to_aic_jit_ptr(
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=self.address(
                    block_id, lut_row, page_idx, live_pages
                )
            )
        )

    def release(mut self):
        """Unmaps every mapped window.

        Call only after the last DMA reading the cache has completed: the
        load thread of each body waits its ring empty before it returns.
        """
        for i in range(self._used):
            unsafe_unmap(self._va[i])
        self._used = 0
        self._held = 0


struct DMAKVMap[dtype: DType](PageMap):
    """The DMA-KV page map: every block's 64-bit address, nothing mapped.

    The pool arrives as a `DMAPointer` (see `KVCacheArg`), so a block's
    address is the pool's base plus the block's byte offset, summed in 64
    bits. The load thread DMAs from it directly: there is nothing to map,
    evict or release.

    Parameters:
        dtype: The cache's element type.
    """

    comptime wide = True

    var _base: AicJitPtr
    var _block_bytes: UInt64

    def __init__(
        out self, buf: DMAPointer[Scalar[Self.dtype]], block_elems: Int
    ):
        """Prepares the map over `buf`'s blocks.

        Args:
            buf: The pool's full address.
            block_elems: Elements per block (the rank-6 block stride).
        """
        self._base = buf.addr
        self._block_bytes = UInt64(block_elems) * UInt64(
            size_of[Scalar[Self.dtype]]()
        )

    def address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Int:
        abort("DMAKVMap.address: the pool has no NSP address; use dma_address")

    def dma_address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> AicJitPtr:
        """Returns the 64-bit address of block `block_id`'s first element.

        Args:
            block_id: The block the next K/V DMA reads.
            lut_row: Unused.
            page_idx: Unused.
            live_pages: Unused.

        Returns:
            The block's address in the qshim's 64-bit address ABI.
        """
        return self._base + UInt64(block_id) * self._block_bytes

    def reserve(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, _],
        page_idx: Int,
        live_pages: Int,
    ) -> Bool:
        """Nothing to map: every block is always reachable."""
        return True

    def fence(mut self):
        """Nothing to fence: the map holds no mapping."""
        pass

    def release(mut self):
        """Nothing to release: the map holds no mapping."""
        pass


@inline(.always)
def dma_kv_store_row[
    dtype: DType
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    pool: DMAPointer[Scalar[dtype]],
    elem_offset: UInt64,
    count: Int,
):
    """Stores `count` elements from `src` into a DMA-KV pool and waits.

    The DMA-KV pool has no NSP address, so a storing thread writes a K or V
    row by DMA: one linear transfer from `src` to the pool's 64-bit address
    `elem_offset` elements past its base, on the calling thread's queue. It
    waits, so `src` can be reused as soon as this returns. `src` must be in
    VTCM: the DMA can read a cached row (a stack row) before the stores
    reach memory.

    Args:
        src: The row, in VTCM.
        pool: The pool's full address.
        elem_offset: The row's element offset in the pool, 64-bit so that
            blocks past the first 4 GiB are reachable.
        count: The row's element count.
    """
    comptime elem_bytes = size_of[Scalar[dtype]]()
    var thread = UInt32(npu_thread_idx())
    _syncht()
    var handle = DMAOps.submit_linear(
        thread,
        src.unsafe_bitcast[UInt8](),
        UInt32(count * elem_bytes),
        DMAPointer[UInt8](jit_ptr=pool.addr + elem_offset * UInt64(elem_bytes)),
        True,
        0,
    )
    _ = DMAOps.wait(handle)


def deferred_kv_blocks[
    mut: Bool,
    //,
    dtype: DType,
    layout: TensorLayout,
    origin: Origin[mut=mut],
    Engine: TensorEngine,
](
    kv_blocks: TileTensor[dtype, layout, origin=origin, Engine=Engine],
) -> DeferredBuffer[dtype]:
    """Builds the paged pool's `DeferredBuffer` from its rank-6 tile tensor.

    The count is the pool's whole element count, read from the tensor's own
    shape, so no dimension is re-derived or hard-coded at the call site.

    Args:
        kv_blocks: The `[num_blocks, 2, num_layers, page_size, Hkv, D]` pool.

    Returns:
        The pool as a deferred-map argument the launch maps none of.
    """
    comptime assert layout.rank == 6, "deferred_kv_blocks: the pool is rank 6"
    var elems = Int(kv_blocks.dim[0]())
    comptime for d in range(1, 6):
        elems *= Int(kv_blocks.dim[d]())
    return DeferredBuffer[dtype](
        unsafe_device_ptr=kv_blocks.unsafe_ptr(), count=elems
    )
