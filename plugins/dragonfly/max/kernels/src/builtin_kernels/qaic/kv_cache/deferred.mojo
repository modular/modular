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
`DeferredBuffer` instead and the kernels map, on demand, only the blocks they
touch, releasing each before mapping the next. This module holds every piece
of that mechanism the kernels share:

- `KVCacheArg`, the pool's kernel-argument type in either mode;
- `KVBlockMapping`, a storing thread's one-block-at-a-time mapping state;
- `KVPageMap`, a load thread's map of runs of consecutive blocks;
- `deferred_kv_blocks`, which builds the pool's `DeferredBuffer` from its
  rank-6 tensor.

A kernel whose storing threads map one block at a time and whose load
thread maps runs holds the union of the two: `KVBlockMapping` for the
blocks written, `KVPageMap` for the runs read.
"""

from std.os import abort
from std.sys import size_of

from layout import TensorEngine, TensorLayout, TileTensor

from qaic_max.mapping import DeferredBuffer, MappedSpan, unsafe_unmap

# The kernels' share of one NSP's per-core mapping window: what the driver
# reports as the max single allocation, kMaxMappableAllocBytes minus
# kPerCommandBufferWorkingSetReserveBytes in
# plugins/dragonfly/runtime/lib/QAICDriver/QAICHardware.h -- the room a
# launch's auto-mapped arguments leave for the kernel's own maps. The page
# map's defaults hold exactly this: `KV_PAGE_MAP_DEFAULT_SLOTS` runs of
# `KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES` each.
comptime KV_PAGE_MAP_WINDOW_BYTES: Int = 1024 * 1024 * 1024
comptime KV_PAGE_MAP_DEFAULT_SLOTS: Int = 8
comptime KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES: Int = (
    KV_PAGE_MAP_WINDOW_BYTES // KV_PAGE_MAP_DEFAULT_SLOTS
)


comptime KVCacheArg[dtype: DType, deferred_kv: Bool] = (
    DeferredBuffer[dtype] if deferred_kv else Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ]
)
"""The paged KV pool as a kernel argument: a plain pointer, or in deferred
mode a `DeferredBuffer` the kernel maps block by block."""


trait PageMap:
    """A body's page map: the on-demand mapping of paged-KV blocks."""

    def address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, MutUnsafeAnyOrigin],
        page_idx: Int,
        live_pages: Int,
    ) -> Int:
        ...

    def release(mut self):
        ...


struct NoPageMap(PageMap):
    """The pointer-mode page map: the launch maps the whole pool, so the
    bodies' page map holds nothing and releases nothing. Its `PageMap`
    members exist only so the shared helpers type-check; the pointer-mode
    bodies never call them."""

    def __init__(out self):
        pass

    def address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, MutUnsafeAnyOrigin],
        page_idx: Int,
        live_pages: Int,
    ) -> Int:
        abort("NoPageMap.address: the launch maps the whole pool")

    def release(mut self):
        pass


struct KVBlockMapping[dtype: DType](Movable):
    """One storing thread's deferred-KV mapping state.

    Holds the block currently mapped and the `MappedSpan` owning its mapping.
    When an item writes a different block the old span is released -- unmapped
    -- before the new block is mapped, so a thread never holds two mappings at
    once; the span is dropped, unmapping, when the thread finishes.
    `cur_block` starts at -1, which no block id equals.
    """

    var cur_block: Int
    var span: Optional[MappedSpan[Self.dtype]]

    def __init__(out self):
        self.cur_block = -1
        self.span = None

    def block(
        mut self,
        kv_blocks: DeferredBuffer[Self.dtype],
        block_idx: Int,
        block_elems: Int,
    ) -> Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]:
        """Returns block `block_idx`'s start, mapping it on a change of block.

        One mapping at a time, covering the whole block: the mapping is
        replaced only when an item writes a different block, the old span
        released before the new block is mapped. The block's element offset is
        a full 64-bit count, so a pool past 2^31 elements has block starts a
        32-bit element offset cannot name. The span owns the mapping (its
        deinit unmaps), keeping the RAII discipline; the mapping must outlive
        every store through the returned pointer, which it does wherever this
        serves a work loop.

        Args:
            kv_blocks: The pool, unmapped by the launch.
            block_idx: The block the item writes.
            block_elems: Elements per block (the rank-6 block stride).

        Returns:
            The mapped block's first element.
        """
        if block_idx != self.cur_block:
            self.cur_block = block_idx
            if self.span:
                _ = self.span.take()
            self.span = kv_blocks.map(
                UInt64(block_idx) * UInt64(block_elems), block_elems
            )
        guard case .some(ref span) = self.span else:
            abort("KVBlockMapping.block: the block is not mapped")
        return span.unsafe_ptr().as_unsafe_any_origin()


struct KVPageMap[
    dtype: DType,
    slots: Int = KV_PAGE_MAP_DEFAULT_SLOTS,
    max_run_bytes: Int = KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
](PageMap):
    """Up to `slots` mapped runs of consecutive cache blocks, LRU-evicted.

    Owned by one load thread, which is the only thread that forms KV DDR
    addresses in the paged attention bodies. A run is mapped on the first
    access to any of its blocks and extended forward along the row's lookup
    table while the block ids stay consecutive, the pages stay live and the
    run stays within `max_run_bytes` (one block is always mapped, so a
    `max_run_bytes` below one block's size caps runs at one block). Rows can
    share prefix pages, so a run mapped for one row serves every later row
    that reaches the same blocks -- and an old slot can still have a DMA in
    flight, which is why eviction is LRU rather than FIFO.

    Parameters:
        dtype: The cache's element type.
        slots: How many runs stay mapped at once. Must exceed the body's
            maximum number of K/V tiles in flight, so an evicted run's DMAs
            have all completed.
        max_run_bytes: Byte cap on one mapped run, bounding the address
            window the map holds open.
    """

    comptime _ELEM_BYTES = size_of[Scalar[Self.dtype]]()

    var _buf: DeferredBuffer[Self.dtype]
    var _block_elems: Int
    var _first: Array[UInt32, Self.slots]
    var _count: Array[UInt32, Self.slots]
    var _va: Array[
        Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin], Self.slots
    ]
    var _stamp: Array[UInt64, Self.slots]
    var _tick: UInt64
    var _used: Int

    def __init__(out self, buf: DeferredBuffer[Self.dtype], block_elems: Int):
        """Prepares an empty map over `buf`'s blocks.

        Args:
            buf: The cache, unmapped until `address` needs a block.
            block_elems: Elements per block (the rank-6 block stride).
        """
        self._buf = buf
        self._block_elems = block_elems
        self._first = Array[UInt32, Self.slots](fill=0)
        self._count = Array[UInt32, Self.slots](fill=0)
        self._va = Array[
            Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin], Self.slots
        ](
            fill=Pointer[
                Scalar[Self.dtype], MutUnsafeUntrackedOrigin
            ].unsafe_dangling()
        )
        self._stamp = Array[UInt64, Self.slots](fill=0)
        self._tick = 0
        self._used = 0

    def address(
        mut self,
        block_id: Int,
        lut_row: Pointer[UInt32, MutUnsafeAnyOrigin],
        page_idx: Int,
        live_pages: Int,
    ) -> Int:
        """Returns the VA of block `block_id`'s start, mapping it on a miss.

        A hit is any run covering the block. A miss extends a run forward
        from `block_id` along `lut_row` -- the row's lookup-table entries at
        `page_idx + j` must name `block_id + j` -- while the pages stay live
        (`page_idx + j < live_pages`, so the extension never reads
        lookup-table entries past the live pages) and the run stays within
        `max_run_bytes`; the run is mapped with `DeferredBuffer.unsafe_map`,
        and, when every slot is full, the least-recently-used run is unmapped
        first.

        Args:
            block_id: The block the next K/V DMA reads.
            lut_row: The row's lookup table in VTCM (already offset to the
                row).
            page_idx: The block's position in the row.
            live_pages: The row's live page count.

        Returns:
            The virtual address of the block's first element.
        """
        for i in range(self._used):
            var first = Int(self._first[i])
            if block_id >= first and block_id < first + Int(self._count[i]):
                self._tick += 1
                self._stamp[i] = self._tick
                return Int(self._va[i]) + (
                    (block_id - first) * self._block_elems * Self._ELEM_BYTES
                )
        var k = 1
        while page_idx + k < live_pages:
            if Int(lut_row.unsafe_offset(page_idx + k)[]) != block_id + k:
                break
            if (
                k + 1
            ) * self._block_elems * Self._ELEM_BYTES > Self.max_run_bytes:
                break
            k += 1
        var slot = self._used
        if slot == Self.slots:
            # Rows can share prefix pages, so the oldest slot can still have
            # a DMA in flight: evict by last use, not by age.
            slot = 0
            for i in range(1, Self.slots):
                if self._stamp[i] < self._stamp[slot]:
                    slot = i
            unsafe_unmap(self._va[slot])
        else:
            self._used += 1
        # The offset is a full 64-bit element count, so a pool larger than
        # 2^32 elements maps the right block past that point. The map size
        # is a 32-bit parameter, so the count is passed as its unsigned
        # 32-bit bit pattern; `max_run_bytes` keeps the byte count well under
        # the 4 GiB - 1 map ceiling.
        var off = UInt64(block_id) * UInt64(self._block_elems)
        var count = UInt64(k) * UInt64(self._block_elems)
        self._first[slot] = UInt32(block_id)
        self._count[slot] = UInt32(k)
        self._va[slot] = self._buf.unsafe_map(off, Int(UInt32(count)))
        self._tick += 1
        self._stamp[slot] = self._tick
        return Int(self._va[slot])

    def release(mut self):
        """Unmaps every mapped run.

        Call only after the last DMA reading the cache has completed: the
        load thread of each body waits its ring empty before it returns.
        """
        for i in range(self._used):
            unsafe_unmap(self._va[i])
        self._used = 0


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
