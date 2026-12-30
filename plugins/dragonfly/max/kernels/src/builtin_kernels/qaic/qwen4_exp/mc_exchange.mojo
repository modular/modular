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
"""Intra-SoC multicast exchanges for the qwen4_exp decode layer kernels."""

from std.math import align_up
from std.sys import size_of

from qaic_max.qshim import (
    hexagon_dm_wait,
    qshim_get_base_vtcm_addr,
    qshim_get_vtcm_size,
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_wait_on_multicast,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)

from ..glm53.layer_common import F32Ptr, U8Ptr
from ..utils import DRAGONFLY_NUM_CORES

comptime MC_SYNCPOINTS: Int = 16
"""Multicast syncpoints the target exposes (`MCSP_0` to `MCSP_15`)."""
comptime _TablePtr = Pointer[
    Pointer[UInt32, MutUnsafeAnyOrigin], MutUnsafeAnyOrigin
]
comptime _PTR_BYTES: Int = size_of[Pointer[UInt32, MutUnsafeAnyOrigin]]()
comptime _TABLE_BYTES: Int = DRAGONFLY_NUM_CORES * _PTR_BYTES
"""One destination-offset table: an entry per NSP."""
comptime _CELLS_AT: Int = align_up(MC_SYNCPOINTS * _TABLE_BYTES, 8)

comptime MC_STATE_BYTES: Int = align_up(
    _CELLS_AT + MC_SYNCPOINTS * 4, HVX_VECTOR_SIZE
)
"""Bytes of the per-core bookkeeping `mc_init` fills: a destination-offset
table and one offset cell per syncpoint, so a descriptor in flight never
sees its table rewritten by another syncpoint's call."""


@fieldwise_init
struct McCtx(TrivialRegisterPassable):
    """One core's view of the exchange machinery: where its bookkeeping lives,
    the VTCM base the destination offsets are relative to, its core id, the
    live core count and its thread."""

    var state: Int
    var base: Int
    var core: Int
    var cores: Int
    var thread: UInt32

    @staticmethod
    @always_inline
    def make(state: U8Ptr) -> Self:
        """The context of the calling thread, with its bookkeeping at
        `state` (`MC_STATE_BYTES` of this core's VTCM, the same offset on
        every core)."""
        return Self(
            Int(state),
            Int(qshim_get_base_vtcm_addr()),
            Int(npu_core_idx()),
            Int(npu_num_cores()),
            UInt32(npu_thread_idx()),
        )

    @always_inline
    def is_dma(self) -> Bool:
        """Whether the calling thread is this core's DMA thread."""
        return self.thread == UInt32(dma_thread_id())

    @always_inline
    def full(self) -> UInt32:
        """The mask of every live core."""
        return UInt32((1 << self.cores) - 1)

    @always_inline
    def table(self, sp: Int) -> _TablePtr:
        """The destination-offset table of syncpoint `sp`."""
        return _TablePtr(unsafe_from_address=self.state + sp * _TABLE_BYTES)

    @always_inline
    def cell(self, sp: Int) -> Pointer[UInt32, MutUnsafeAnyOrigin]:
        """The destination-offset cell of syncpoint `sp`."""
        return Pointer[UInt32, MutUnsafeAnyOrigin](
            unsafe_from_address=self.state + _CELLS_AT + sp * 4
        )


@inline(.never)
def mc_init(ctx: McCtx):
    """DMA thread: clears the bookkeeping. Call once per launch before the
    first exchange, ordered before it by the caller's barrier."""
    comptime assert (
        DRAGONFLY_NUM_CORES <= MC_SYNCPOINTS
    ), "one syncpoint per sending core"
    if not ctx.is_dma():
        return
    for sp in range(MC_SYNCPOINTS):
        var t = ctx.table(sp)
        for o in range(DRAGONFLY_NUM_CORES):
            t.unsafe_offset(o)[] = Pointer[
                UInt32, MutUnsafeAnyOrigin
            ].unsafe_dangling()
        ctx.cell(sp)[] = 0


@always_inline
def mc_send(
    ctx: McCtx,
    src: U8Ptr,
    mask: UInt32,
    sp: Int,
    nbytes: Int,
) -> UInt32:
    """DMA thread: multicasts `nbytes` at `src` to the same VTCM offset on
    every core of `mask` on syncpoint `sp`, and returns the status. The mask
    must be non-empty and must not hold this core."""
    debug_assert(mask != UInt32(0), "an empty multicast mask hangs")
    debug_assert(
        (mask >> UInt32(ctx.core)) & UInt32(1) == UInt32(0),
        "the source core is not a destination",
    )
    debug_assert(
        Int(src) >= ctx.base
        and Int(src) - ctx.base + nbytes <= Int(qshim_get_vtcm_size()),
        "a multicast slot lies outside this core's VTCM",
    )
    var cell = ctx.cell(sp)
    cell[] = UInt32(Int(src) - ctx.base)
    var table = ctx.table(sp)
    for o in range(ctx.cores):
        if ((mask >> UInt32(o)) & UInt32(1)) != UInt32(0):
            table.unsafe_offset(o)[] = cell
    return qshim_multicast_xfer(
        ctx.thread, src, table, mask, UInt32(sp), UInt32(nbytes)
    )


@inline(.never)
def mc_flat_gather(
    ctx: McCtx, slots: U8Ptr, slot_bytes: Int, nbytes: Int, owners: UInt32
) -> UInt32:
    """DMA thread: one flat round."""
    if not ctx.is_dma():
        return 0
    debug_assert(owners != UInt32(0), "a gather needs an owner")
    var status = UInt32(0)
    var mine = slots.unsafe_offset(ctx.core * slot_bytes)
    var mask = owners & ~(UInt32(1) << UInt32(ctx.core))
    if mask != UInt32(0):
        status |= mc_send(ctx, mine, mask, ctx.core, nbytes)
        # A DMA stalls on a TLB miss until its issuing thread executes DMWait;
        # spinning on the receive side first can leave every core's own send
        # unserviced (the slots here sit high in VTCM, unlike the microtest's).
        _ = hexagon_dm_wait()
    if ((owners >> UInt32(ctx.core)) & UInt32(1)) != UInt32(0):
        for c in range(ctx.cores):
            if c != ctx.core:
                status |= qshim_wait_on_multicast(UInt32(c))
    _ = hexagon_dm_wait()
    return status


@inline(.never)
def mc_bcast(
    ctx: McCtx, src: U8Ptr, nbytes: Int, mask: UInt32, sp: Int, root: Int
) -> UInt32:
    """DMA thread: core `root` multicasts `nbytes` at `src` to `mask` on
    syncpoint `sp`; every core of `mask` waits for it. A receiver has not
    sent on the root's. Returns the status, the DMA thread having drained."""
    if not ctx.is_dma():
        return 0
    var status = UInt32(0)
    if ctx.core == root:
        status |= mc_send(ctx, src, mask, sp, nbytes)
        _ = hexagon_dm_wait()
    elif ((mask >> UInt32(ctx.core)) & UInt32(1)) != UInt32(0):
        status |= qshim_wait_on_multicast(UInt32(sp))
    _ = hexagon_dm_wait()
    return status


@inline(.never)
def mc_fence(ctx: McCtx) -> UInt32:
    """DMA thread: a masked sync of every core's DMA thread. Everything the
    cores waited for before it is waited for everywhere after it, so a
    syncpoint may be armed again. Returns the status."""
    if not ctx.is_dma():
        return 0
    var status = qshim_sync_nsps(ctx.full())
    _ = hexagon_dm_wait()
    return status


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def mc_reduce_f32(
    dst: F32Ptr,
    slots: F32Ptr,
    slot_floats: Int,
    n_slots: Int,
    nfloats: Int,
    tid: Int,
    n_threads: Int,
):
    """HVX threads (`tid` of `n_threads` of this core): `dst[i]` is the fp32 sum
    over slots `0 .. n_slots - 1` (slot `s` at `slots + s * slot_floats`) of
    element `i`."""
    comptime W = HVX_VECTOR_SIZE // 4
    for v in range(tid, nfloats // W, n_threads):
        var acc = slots.unsafe_load[width=W, alignment=HVX_VECTOR_SIZE](v * W)
        for s in range(1, n_slots):
            acc += slots.unsafe_load[width=W, alignment=HVX_VECTOR_SIZE](
                s * slot_floats + v * W
            )
        dst.unsafe_store[width=W, alignment=HVX_VECTOR_SIZE](v * W, acc)
