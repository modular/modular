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
"""Expert-parallel dispatch and combine over qshmem.

With `N` ranks and `E` experts, rank `r` owns the `L = E/N` experts
`[r*L, (r+1)*L)`. `distributed.dragonfly.ep.dispatch` sends each rank's routed rows to the
ranks owning their experts. A rank's `permutated_states` are already in global
expert order (the stable counting sort of `moe.create.indices`), so the
rows bound for one rank are one contiguous span of them, and a padding row's
slots sit at the end of each expert's segment.

The protocol is the qshmem allgather's, pull-based: a rank stages its rows in
area A of its `ep_data` region and publishes, per global expert, where its
segment starts and how many of its rows are real (`STAB`). After the READY
entry barrier each rank pulls its experts' `STAB` entries from every peer,
drops a peer whose entries run past its slots or out of order, then pulls
the span holding their real rows into its area B block for that peer,
and owes every peer a DONE whether or not it pulled anything. Received rows
land in `tokens` grouped by local expert, then by source rank, the upstream
`ep.dispatch` contract.

`distributed.dragonfly.ep.combine` is the dispatch run backwards. Each expert owner stages
its experts' outputs for a source's rows back where those rows landed in its
area B block for that source; each source pulls them into its own area A at
the rows it shipped them from, then scatters every slot to its token. A slot
whose row a dispatch dropped, and every padding slot, comes back as zeros.

The routing tables live in the `ep_data` header (see `_EP_HEADER_BYTES`). The
NSP builds and reads them in VTCM and moves them to and from DDR by DMA, so
every table and row the protocol moves goes through the DMA engine, which the
qshim API documents as bypassing the NSP's cache for DDR. `SEG` stays in the
header after the call, for the combine that sends the expert outputs back.
"""

from std.sys.info import size_of

from algorithm.bisect import bisect_left

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext, DeviceContextArray

from qaic_max.host.qshmem import qshmem_copy
from qaic_max.host.qaic import (
    qaic_launch,
    QAIC_COPY_FROM_DEVICE,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicJitScalarArg,
    qaic_get_jit_buffer,
)

from qaic_max.qshmem_device import (
    QSHMEM_CMP_GE,
    QSHMEM_SIGNAL_SET,
    qshmem_my_pe,
    qshmem_n_pes,
)
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .qccl_comms import _collective_group_base
from .qshmem_allreduce import (
    QshmemEpConfig,
    SINGLE_THREAD_MASK,
    _AR2_PART_BYTES,
    _AR_EXCHANGE_ELEM_BYTES,
    _AR_PROGRESS_DONE,
    _AR_PROGRESS_DONE_SENT_BASE,
    _AR_PROGRESS_ENTER,
    _AR_PROGRESS_GET_BASE,
    _AR_PROGRESS_GETS_DONE,
    _AR_PROGRESS_READY_SENT_BASE,
    _AR_PROGRESS_SLOT_PUBLISHED,
    _AR_PROGRESS_WAIT_PEER_DONE_BASE,
    _AR_PROGRESS_WAIT_PEER_READY_BASE,
    _AR_PROGRESS_WROTE_OUTPUT,
    _EP_COMBINE_SIGNAL_DONE_BASE,
    _EP_COMBINE_SIGNAL_READY_BASE,
    _EP_DISPATCH_SIGNAL_DONE_BASE,
    _EP_DISPATCH_SIGNAL_READY_BASE,
    _EP_HEADER_BYTES,
    _QSHMEM_AR_MAX_RANKS,
    _QshmemAllReduceSet,
    _ar_desc,
    _ar_require_pow2,
    _ep_ptab_offset,
    _ep_pull_offset,
    _ep_seg_offset,
    _ep_stab_offset,
    _qshmem_ep_require,
    _qshmem_ep_set,
    _qshmem_ready_set,
    _qshmem_signal_retry,
    _qshmem_uint_get_retry,
    _qshmem_wait_until_retry,
)
from qaic_max.dma import DMAOps

comptime _EP_HDR_DISPATCH_SEQ: Int = 0
"""`ep_data` header word holding the dispatch's device-maintained call
counter. Zeroed at allocation."""

comptime _EP_HDR_COMBINE_SEQ: Int = 1
"""`ep_data` header word holding the sequence of the dispatch the last
combine undid; a combine signals with it. Zeroed at allocation."""

comptime _EP_HDR_DISPATCH_PROGRESS: Int = 2
"""The dispatch's progress marker, in the `_AR_PROGRESS_*` codes; see
`qshmem_ep_read_progress`."""

comptime _EP_HDR_LAST_DISPATCH_SEQ: Int = 3
"""Sequence number of the last dispatch, whose `SEG` the header holds; a
combine pairs with it if no combine has yet."""

comptime _EP_HDR_LAST_VALID: Int = 4
"""That dispatch's `valid_rows`."""

comptime _EP_HDR_LAST_RECEIVED: Int = 5
"""Rows that dispatch received, `expert_start_indices[L]`."""

comptime _EP_HDR_COMBINE_PROGRESS: Int = 6
"""The combine's progress marker, in the `_AR_PROGRESS_*` codes; see
`qshmem_ep_read_progress`."""

comptime _EP_HDR_STATUS: Int = 7
"""Sticky `_EP_STATUS_*` bits; zero unless a call dropped rows or a combine
ran unpaired."""

comptime _EP_HDR_WORDS: Int = 8
"""Header words the diagnostics read back."""

comptime _EP_STATUS_SPAN_OVERFLOW: UInt32 = 1
"""A source's table entries ran past its slots or out of order, or its span
for a peer did not fit that peer's area B block; the owner's dispatch
dropped that source's rows, and the source's combine returns zeros for
them."""

comptime _EP_STATUS_TOKENS_OVERFLOW: UInt32 = 2
"""The received rows did not fit `tokens`; the excess was dropped."""

comptime _EP_STATUS_UNPAIRED: UInt32 = 4
"""A combine ran with no dispatch since the last combine. It returned zeros
and gave its peers zeros for its experts' rows."""

comptime _EP_PROGRESS_TABLE_GET_BASE: UInt32 = 900
"""Progress code base, plus the peer, while pulling that peer's `STAB`
entries; `_AR_PROGRESS_GET_BASE` marks the row get."""

comptime _EP_GET_CHUNK_BYTES: Int = Int(_AR2_PART_BYTES)
"""Largest single get the dispatch issues: the 2-stage allreduce's partition
size."""

comptime _EP_VTCM_BUDGET: Int = 1 << 22
"""VTCM an EP kernel's tables may take: half of the smallest NSP VTCM."""

comptime _EP_DMA_WINDOW: Int = 64
"""Copies the combine keeps in flight. It issues one per token slot, so the
window bounds them instead of relying on the depth of the DMA queue."""


@inline(.always)
def _ep_dispatch_vtcm_bytes(n_experts: Int, slots: Int) -> Int:
    """Upper bound on the dispatch kernel's VTCM, allocation padding
    included: the global expert offsets, `STAB`, `PULL`, `PTAB`, `SEG`, the
    two small outputs, the DMA handles and this rank's slot order."""
    return 4 * (15 * n_experts + slots + 6) + 10 * 128


@inline(.always)
def _ep_combine_vtcm_bytes(n_experts: Int, slots: Int, row_bytes: Int) -> Int:
    """Upper bound on the combine kernel's VTCM, allocation padding included:
    `STAB`, `PTAB`, `SEG`, this rank's slot order, the copy window and one
    row of zeros."""
    return 4 * (7 * n_experts + slots + _EP_DMA_WINDOW) + row_bytes + 6 * 128


@inline(.always)
def _ep_entry_bad(
    start: UInt32, n: UInt32, next: UInt32, slots: UInt32
) -> Bool:
    """Whether a `STAB` entry runs past the slots, or the next one, starting
    at `next`, starts before its rows end or past the slots. The dispatch and
    the combine both judge a table by it.

    Unsigned, because the device's `Int` is 32 bits wide and a corrupt word
    would compare negative; the order of the tests keeps `start + n` from
    wrapping."""
    return (
        start > slots or n > slots - start or next > slots or next < start + n
    )


@inline(.always)
def _ep_dma_wait(
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    nbytes: Int,
):
    if nbytes > 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(UInt32(0), src, nbytes, dst, 0)
        )


@inline(.always)
def _ep_get_chunked(
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    nbytes: Int,
    pe: Int,
):
    """Pulls `nbytes`, a multiple of 4, at `src` of peer `pe`'s region into
    `dst` of this one."""
    var done = 0
    while done < nbytes:
        var chunk = min(_EP_GET_CHUNK_BYTES, nbytes - done)
        _qshmem_uint_get_retry(
            dst.unsafe_offset(done)
            .unsafe_bitcast[UInt32]()
            .as_unsafe_any_origin(),
            src.unsafe_offset(done)
            .unsafe_bitcast[UInt32]()
            .as_unsafe_any_origin(),
            UInt32(chunk // 4),
            Int32(pe),
        )
        done += chunk


@inline(.always)
def _ep_copy_windowed(
    ring: Pointer[UInt32, MutUnsafeAnyOrigin],
    mut submitted: Int,
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    nbytes: Int,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Submits one copy, first retiring the one submitted `_EP_DMA_WINDOW`
    copies before it."""
    var slot = submitted % _EP_DMA_WINDOW
    if submitted >= _EP_DMA_WINDOW:
        _ = DMAOps.wait(ring.unsafe_offset(slot)[])
    ring.unsafe_offset(slot)[] = DMAOps.submit_linear_copy(
        UInt32(0), src, nbytes, dst, 0
    )
    submitted += 1


@inline(.always)
def _ep_drain_window(ring: Pointer[UInt32, MutUnsafeAnyOrigin], submitted: Int):
    for i in range(min(submitted, _EP_DMA_WINDOW)):
        _ = DMAOps.wait(ring.unsafe_offset(i)[])


@inline(.always)
@__allow_legacy_any_origin_fields
def _first_slot_at_least(
    order: Pointer[UInt32, MutUnsafeAnyOrigin],
    start: Int,
    end: Int,
    bound: UInt32,
) -> Int:
    """First `i` in `[start, end)` with `order[i] >= bound`, else `end`.
    `order` ascends over the range: one expert's slots in sorted order."""
    return start + bisect_left(
        end - start,
        bound,
        lambda (offset: Int) {order, start} -> UInt32: order.unsafe_offset(
            start + offset
        )[],
    )


# ===-----------------------------------------------------------------------===#
# distributed.dragonfly.ep.dispatch
# ===-----------------------------------------------------------------------===#


@inline(.never)
def qshmem_ep_dispatch_kernel(
    perm: Pointer[UInt8, MutUnsafeAnyOrigin],
    teo: Pointer[UInt32, MutUnsafeAnyOrigin],
    esi_g: Pointer[UInt32, MutUnsafeAnyOrigin],
    valid: Pointer[UInt32, MutUnsafeAnyOrigin],
    tokens: Pointer[UInt8, MutUnsafeAnyOrigin],
    esi_l: Pointer[UInt32, MutUnsafeAnyOrigin],
    eids: Pointer[Int32, MutUnsafeAnyOrigin],
    ep_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    rows_per_rank: Int,
    top_k: Int,
    n_experts: Int,
    row_bytes: Int,
    b_offset: Int,
    b_block_bytes: Int,
):
    """Sends this rank's routed rows to their experts' owners on NSP0.

    Protocol invariants are the qshmem allgather's: a device-maintained
    sequence in the `ep_data` header, sender-indexed sequence-valued signals
    on this path's own words, an entry barrier before any get, and the mutual
    DONE before exit. A peer with nothing for this rank still gets its DONE.
    """
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var local = n_experts // n_pes
    var first = pe * local
    var slots = rows_per_rank * top_k
    var signals_any = signals.as_unsafe_any_origin()
    var header = ep_data.unsafe_bitcast[UInt32]()
    var area_a = ep_data.unsafe_offset(_EP_HEADER_BYTES)
    var area_b = ep_data.unsafe_offset(b_offset)
    var stab_d = ep_data.unsafe_offset(_ep_stab_offset())
    var ptab_d = ep_data.unsafe_offset(_ep_ptab_offset(n_experts))
    var pull_d = ep_data.unsafe_offset(_ep_pull_offset(n_experts))

    var seq = header.unsafe_offset(_EP_HDR_DISPATCH_SEQ)[] + 1
    header.unsafe_offset(_EP_HDR_DISPATCH_SEQ)[] = seq
    header.unsafe_offset(_EP_HDR_DISPATCH_PROGRESS)[] = _AR_PROGRESS_ENTER
    var v = Int(valid[])

    var vtcm = VTCMAllocator()
    var esig_v = vtcm.alloc[UInt32](n_experts + 1)
    var stab_v = vtcm.alloc[UInt32](2 * n_experts)
    var ptab_v = vtcm.alloc[UInt32](2 * n_experts)
    var pull_v = vtcm.alloc[UInt32](2 * (n_experts + n_pes))
    var seg_v = vtcm.alloc[UInt32](3 * n_experts)
    var esil_v = vtcm.alloc[UInt32](local + 1)
    var eids_v = vtcm.alloc[Int32](local)
    var handles = vtcm.alloc[UInt32](n_experts + 4)
    var teo_v = vtcm.alloc[UInt32](slots)

    # Peers can only pull from a qshmem region, so the rows are staged into
    # area A; the copy runs underneath the table build.
    var staged = DMAOps.submit_linear_copy(
        UInt32(0), perm, slots * row_bytes, area_a, 0
    )
    _ep_dma_wait(
        esi_g.unsafe_bitcast[UInt8](),
        esig_v.unsafe_bitcast[UInt8](),
        4 * (n_experts + 1),
    )
    if v < rows_per_rank:
        _ep_dma_wait(
            teo.unsafe_bitcast[UInt8](),
            teo_v.unsafe_bitcast[UInt8](),
            4 * slots,
        )
    var bound = UInt32(v * top_k)
    for e in range(n_experts):
        var start = Int(esig_v.unsafe_offset(e)[])
        var end = Int(esig_v.unsafe_offset(e + 1)[])
        if v < rows_per_rank:
            end = _first_slot_at_least(teo_v, start, end, bound)
        stab_v.unsafe_offset(2 * e)[] = UInt32(start)
        stab_v.unsafe_offset(2 * e + 1)[] = UInt32(end - start)
    _ep_dma_wait(stab_v.unsafe_bitcast[UInt8](), stab_d, 8 * n_experts)
    _ = DMAOps.wait(staged)
    header.unsafe_offset(
        _EP_HDR_DISPATCH_PROGRESS
    )[] = _AR_PROGRESS_SLOT_PUBLISHED

    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_EP_DISPATCH_SIGNAL_READY_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _EP_HDR_DISPATCH_PROGRESS
        )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

    # Entry barrier: no get of this call starts until every rank has retired
    # the previous one and published this one's table and rows.
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _EP_HDR_DISPATCH_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _EP_DISPATCH_SIGNAL_READY_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )

    # Every peer's entries for this rank's experts first, with the entry
    # after them, whose start bounds the last of them, so the row spans below
    # come from one DMA into VTCM. Rotated, so the ranks' first pulls hit
    # different sources.
    var pull_words = 2 * (local + 1) if pe + 1 < n_pes else 2 * local
    for j in range(1, n_pes):
        var p = (pe - j + n_pes) % n_pes
        header.unsafe_offset(
            _EP_HDR_DISPATCH_PROGRESS
        )[] = _EP_PROGRESS_TABLE_GET_BASE + UInt32(p)
        _qshmem_uint_get_retry(
            pull_d.unsafe_offset(8 * p * (local + 1))
            .unsafe_bitcast[UInt32]()
            .as_unsafe_any_origin(),
            stab_d.unsafe_offset(8 * first)
            .unsafe_bitcast[UInt32]()
            .as_unsafe_any_origin(),
            UInt32(pull_words),
            Int32(p),
        )
    _ep_dma_wait(
        pull_d, pull_v.unsafe_bitcast[UInt8](), 8 * n_pes * (local + 1)
    )
    var bounds = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=UInt32(slots))
    for s in range(n_pes):
        var entries = pull_v.unsafe_offset(2 * s * (local + 1))
        if s == pe:
            entries = stab_v.unsafe_offset(2 * first)
        for i in range(2 * local):
            ptab_v.unsafe_offset(2 * s * local + i)[] = entries.unsafe_offset(
                i
            )[]
        if pe + 1 < n_pes:
            bounds[s] = entries.unsafe_offset(2 * local)[]

    # A source whose entries run past its slots or out of order is dropped
    # before any of them reach the span or DMA arithmetic below; in order,
    # its first non-empty entry starts the span and its last ends it.
    for s in range(n_pes):
        var corrupt = False
        for e in range(local):
            var entry = 2 * (s * local + e)
            var next = (
                ptab_v.unsafe_offset(entry + 2)[] if e + 1
                < local else bounds[s]
            )
            if _ep_entry_bad(
                ptab_v.unsafe_offset(entry)[],
                ptab_v.unsafe_offset(entry + 1)[],
                next,
                UInt32(slots),
            ):
                corrupt = True
        if corrupt:
            header.unsafe_offset(_EP_HDR_STATUS)[] = (
                header.unsafe_offset(_EP_HDR_STATUS)[]
                | _EP_STATUS_SPAN_OVERFLOW
            )
            for e in range(local):
                ptab_v.unsafe_offset(2 * (s * local + e) + 1)[] = 0

    # `lo[s]` is where source `s`'s span starts in its rows, so a received
    # row's position in its area B block is its source row minus `lo[s]`.
    # Own rows are read in place, at their own row.
    var lo = Array[Int, _QSHMEM_AR_MAX_RANKS](fill=0)
    var b_block_rows = b_block_bytes // row_bytes
    for j in range(1, n_pes):
        var p = (pe - j + n_pes) % n_pes
        var span_lo = -1
        var span_hi = 0
        for e in range(local):
            var n = Int(ptab_v.unsafe_offset(2 * (p * local + e) + 1)[])
            if n > 0:
                var start = Int(ptab_v.unsafe_offset(2 * (p * local + e))[])
                if span_lo < 0:
                    span_lo = start
                span_hi = start + n
        if span_lo >= 0 and span_hi - span_lo > b_block_rows:
            header.unsafe_offset(_EP_HDR_STATUS)[] = (
                header.unsafe_offset(_EP_HDR_STATUS)[]
                | _EP_STATUS_SPAN_OVERFLOW
            )
            for e in range(local):
                ptab_v.unsafe_offset(2 * (p * local + e) + 1)[] = 0
            span_lo = -1
        if span_lo >= 0:
            header.unsafe_offset(
                _EP_HDR_DISPATCH_PROGRESS
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            _ep_get_chunked(
                area_b.unsafe_offset(p * b_block_bytes),
                area_a.unsafe_offset(span_lo * row_bytes),
                (span_hi - span_lo) * row_bytes,
                p,
            )
            lo[p] = span_lo
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_EP_DISPATCH_SIGNAL_DONE_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _EP_HDR_DISPATCH_PROGRESS
        )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    # Buffers are sized for distinct experts per token, at most
    # `min(top_k, L)` of a token's rows per rank.
    var tokens_rows = n_pes * rows_per_rank * min(top_k, local)
    var received = 0
    var nh = 0
    for e in range(local):
        esil_v.unsafe_offset(e)[] = UInt32(received)
        eids_v.unsafe_offset(e)[] = Int32(e)
        for s in range(n_pes):
            var entry = 2 * (s * local + e)
            var n = Int(ptab_v.unsafe_offset(entry + 1)[])
            var src_row = (
                Int(ptab_v.unsafe_offset(entry)[]) - lo[s] if n > 0 else 0
            )
            if received + n > tokens_rows:
                header.unsafe_offset(_EP_HDR_STATUS)[] = (
                    header.unsafe_offset(_EP_HDR_STATUS)[]
                    | _EP_STATUS_TOKENS_OVERFLOW
                )
                n = tokens_rows - received
            var seg = 3 * (e * n_pes + s)
            seg_v.unsafe_offset(seg)[] = UInt32(n)
            seg_v.unsafe_offset(seg + 1)[] = UInt32(received)
            seg_v.unsafe_offset(seg + 2)[] = UInt32(src_row)
            if n > 0:
                var src = perm
                if s != pe:
                    src = area_b.unsafe_offset(s * b_block_bytes)
                handles.unsafe_offset(nh)[] = DMAOps.submit_linear_copy(
                    UInt32(0),
                    src.unsafe_offset(src_row * row_bytes),
                    n * row_bytes,
                    tokens.unsafe_offset(received * row_bytes),
                    0,
                )
                nh += 1
            received += n
    esil_v.unsafe_offset(local)[] = UInt32(received)

    handles.unsafe_offset(nh)[] = DMAOps.submit_linear_copy(
        UInt32(0),
        seg_v.unsafe_bitcast[UInt8](),
        12 * n_experts,
        ep_data.unsafe_offset(_ep_seg_offset(n_experts)),
        0,
    )
    handles.unsafe_offset(nh + 1)[] = DMAOps.submit_linear_copy(
        UInt32(0),
        esil_v.unsafe_bitcast[UInt8](),
        4 * (local + 1),
        esi_l.unsafe_bitcast[UInt8](),
        0,
    )
    handles.unsafe_offset(nh + 2)[] = DMAOps.submit_linear_copy(
        UInt32(0),
        eids_v.unsafe_bitcast[UInt8](),
        4 * local,
        eids.unsafe_bitcast[UInt8](),
        0,
    )
    # The combine zero-fills by each source's checked counts.
    handles.unsafe_offset(nh + 3)[] = DMAOps.submit_linear_copy(
        UInt32(0), ptab_v.unsafe_bitcast[UInt8](), 8 * n_experts, ptab_d, 0
    )
    nh += 4
    header.unsafe_offset(
        _EP_HDR_DISPATCH_PROGRESS
    )[] = _AR_PROGRESS_WROTE_OUTPUT

    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _EP_HDR_DISPATCH_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _EP_DISPATCH_SIGNAL_DONE_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
    header.unsafe_offset(_EP_HDR_DISPATCH_PROGRESS)[] = _AR_PROGRESS_GETS_DONE

    # The next call's gets land in the same area B blocks.
    for i in range(nh):
        _ = DMAOps.wait(handles.unsafe_offset(i)[])
    header.unsafe_offset(_EP_HDR_LAST_DISPATCH_SEQ)[] = seq
    header.unsafe_offset(_EP_HDR_LAST_VALID)[] = UInt32(v)
    header.unsafe_offset(_EP_HDR_LAST_RECEIVED)[] = UInt32(received)
    header.unsafe_offset(_EP_HDR_DISPATCH_PROGRESS)[] = _AR_PROGRESS_DONE


def _ep_check_call[
    dtype: DType, name: StaticString
](
    rows_per_rank: Int,
    cfg: QshmemEpConfig,
    n_ranks: UInt32,
    base: Int,
) raises -> MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin]:
    """The set with the EP/SP regions, after the checks every EP collective
    makes before it launches."""
    comptime assert (
        size_of[dtype]() == _AR_EXCHANGE_ELEM_BYTES
    ), "qshmem EP collectives: the EP regions hold 2-byte elements"
    var n = Int(n_ranks)
    _ar_require_pow2[name](n)
    cfg.validate(n)
    if rows_per_rank < 1 or rows_per_rank > cfg.max_tokens_per_rank:
        raise Error(
            name,
            ": ",
            rows_per_rank,
            " rows per rank outside [1, max_tokens_per_rank] for ",
            cfg,
        )
    var set = _qshmem_ep_set(n_ranks, base)
    _qshmem_ep_require(set, cfg, n_ranks)
    return set


def _ep_enqueue[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
](
    ctx: DeviceContext,
    set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin],
    index: Int,
    tensors: List[Pointer[NoneType, MutAnyOrigin]],
    tensor_bytes: List[Int],
    sizes: List[Int],
) raises:
    """Launches an EP kernel whose arguments are its op tensors, `ep_data`,
    the SIGNAL buffer, then its sizes, in that order.

    The sizes ride as inline scalars; the recorder copies their bytes, so
    their descriptors are placeholders.
    """
    var first_scalar = len(tensors) + 2
    var nargs = first_scalar + len(sizes)
    var ep_buf = set[].ep_data_bufs[index]
    var scalars = List(length=nargs, fill=QAicJitScalarArg(0, 0))
    var descs = List(
        length=nargs,
        fill=_ar_desc(
            ep_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for i in range(len(sizes)):
        scalars[first_scalar + i] = QAicJitScalarArg(
            UInt64(Int(sizes.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    for i in range(len(tensors)):
        var buf, off, _ = qaic_get_jit_buffer(ctx, tensors[i])
        descs[i] = _ar_desc(
            buf,
            off,
            UInt64(tensor_bytes[i]),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    descs[len(tensors)] = _ar_desc(
        ep_buf, UInt64(0), set[].ep_data_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    descs[len(tensors) + 1] = _ar_desc(
        set[].signal_bufs[index],
        UInt64(0),
        UInt64(4096),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        nargs,
        1,
        SINGLE_THREAD_MASK,
        scalar_args=scalars,
    )


def qshmem_ep_dispatch_rank[
    dtype: DType
](
    tokens: Pointer[NoneType, MutAnyOrigin],
    expert_start_indices: Pointer[NoneType, MutAnyOrigin],
    expert_ids: Pointer[NoneType, MutAnyOrigin],
    permutated_states: Pointer[NoneType, MutAnyOrigin],
    token_expert_order: Pointer[NoneType, MutAnyOrigin],
    global_expert_start_indices: Pointer[NoneType, MutAnyOrigin],
    valid_rows: Pointer[NoneType, MutAnyOrigin],
    rows_per_rank: Int,
    cfg: QshmemEpConfig,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's dispatch of its `[rows_per_rank * top_k, H]`
    routed rows.

    Writes `[N * rows_per_rank * min(top_k, L), H]` `tokens`, of which the
    first `expert_start_indices[L]` rows are filled, `expert_start_indices`
    `[L + 1]` and `expert_ids = arange(L)`. Needs the regions
    `qshmem_setup` allocates; the ranks rendezvous on device, so the call
    does not block on its peers.

    Raises:
        If the rank count is not a power of two, `cfg` is invalid,
        `rows_per_rank` is outside `[1, cfg.max_tokens_per_rank]`, the EP/SP
        regions are missing or smaller than `cfg`, or the tables would not
        fit the kernel's VTCM budget.
    """
    var set = _ep_check_call[dtype, "qshmem_ep_dispatch"](
        rows_per_rank, cfg, n_ranks, _collective_group_base(ctx, rank)
    )
    var n = Int(n_ranks)
    var slots = rows_per_rank * cfg.top_k
    if _ep_dispatch_vtcm_bytes(cfg.n_experts, slots) > _EP_VTCM_BUDGET:
        raise Error(
            "qshmem_ep_dispatch: the routing tables for ",
            cfg,
            " exceed the kernel's VTCM budget of ",
            _EP_VTCM_BUDGET,
            " bytes",
        )

    var index = Int(rank)
    var local = cfg.n_experts // n
    var row_bytes = cfg.row_bytes()
    var tokens_rows = n * rows_per_rank * min(cfg.top_k, local)
    var tensors: List[Pointer[NoneType, MutAnyOrigin]] = [
        permutated_states,
        token_expert_order,
        global_expert_start_indices,
        valid_rows,
        tokens,
        expert_start_indices,
        expert_ids,
    ]
    var tensor_bytes: List[Int] = [
        slots * row_bytes,
        4 * slots,
        4 * (cfg.n_experts + 1),
        4,
        tokens_rows * row_bytes,
        4 * (local + 1),
        4 * local,
    ]
    var sizes: List[Int] = [
        rows_per_rank,
        cfg.top_k,
        cfg.n_experts,
        row_bytes,
        _EP_HEADER_BYTES + set[].ep_cfg.ep_area_a_bytes(n),
        set[].ep_cfg.ep_area_b_block_bytes(n),
    ]
    comptime kernel = qshmem_ep_dispatch_kernel
    _ep_enqueue[kernel](
        ctx,
        set,
        index,
        tensors,
        tensor_bytes,
        sizes,
    )
    set[].ep_dispatch_calls[index] += 1
    set[].ep_dispatch_rows[index] = rows_per_rank
    set[].ep_dispatch_cfg[index] = cfg


# Per-device, like the SP collectives: each rank's graph carries its own
# instance, told its rank by a parameter, and the ranks rendezvous on device
# through the signal words.
@extensibility.register("distributed.dragonfly.ep.dispatch", DRAGONFLY)
struct DragonflyEpDispatch:
    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
        top_k: Int,
        n_experts: Int,
        max_tokens_per_rank: Int,
    ](
        tokens: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        permutated_states: Some[Input & Tensor],
        token_expert_order: Some[Input & Tensor],
        global_expert_start_indices: Some[Input & Tensor],
        valid_rows: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Sends this rank's routed rows to the ranks owning their experts.

        Args:
            tokens: `[N*P*min(top_k, L), H]`: the rows routed to this rank's
                `L` experts, grouped by local expert, then by source rank,
                each source's in its slot order. Rows past
                `expert_start_indices[L]` are left untouched.
            expert_start_indices: `[L + 1]`, the exclusive prefix of each
                local expert's row count in `tokens`.
            expert_ids: `[L]`, `arange(L)`.
            permutated_states: `[P*top_k, H]`, this rank's rows gathered in
                global expert order by `token_expert_order`, for
                `P = ceil(S/N)` (padding rows included).
            token_expert_order: `[P*top_k]` from `moe.create.indices`
                over the global experts.
            global_expert_start_indices: `[n_experts + 1]` from the same.
            valid_rows: `[1]`, this rank's real rows from `distributed.dragonfly.sp.split`;
                slots of the rows past it are not sent.
            ctx: This rank's device.
        """
        comptime assert conforms_to(type_of(tokens), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(permutated_states), TileTensorable)
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(
            type_of(global_expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(valid_rows), TileTensorable)
        comptime dtype = type_of(tokens).dtype
        comptime assert type_of(tokens).rank == 2
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_start_indices).dtype == DType.uint32
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_ids).dtype == DType.int32
        comptime assert type_of(permutated_states).rank == 2
        comptime assert type_of(permutated_states).dtype == dtype
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(token_expert_order).dtype == DType.uint32
        comptime assert type_of(global_expert_start_indices).rank == 1
        comptime assert (
            type_of(global_expert_start_indices).dtype == DType.uint32
        )
        comptime assert type_of(valid_rows).rank == 1
        comptime assert type_of(valid_rows).dtype == DType.uint32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "distributed.dragonfly.ep.dispatch: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "distributed.dragonfly.ep.dispatch on QAIC: fp16/bf16 only"
        var hidden = Int(permutated_states.shape()[1].value())
        var slots = Int(permutated_states.shape()[0].value())
        var rows_per_rank, slot_rem = divmod(slots, top_k)
        var local = n_experts // num_ranks
        if (
            slot_rem != 0
            or Int(token_expert_order.shape()[0].value()) != slots
            or Int(global_expert_start_indices.shape()[0].value())
            != n_experts + 1
            or Int(valid_rows.shape()[0].value()) != 1
        ):
            raise Error(
                "distributed.dragonfly.ep.dispatch: expects permutated_states"
                " [P*top_k, H], token_expert_order [P*top_k],"
                " global_expert_start_indices [n_experts + 1] and"
                " valid_rows [1]"
            )
        if (
            Int(tokens.shape()[0].value())
            != num_ranks * rows_per_rank * min(top_k, local)
            or Int(tokens.shape()[1].value()) != hidden
            or Int(expert_start_indices.shape()[0].value()) != local + 1
            or Int(expert_ids.shape()[0].value()) != local
        ):
            raise Error(
                "distributed.dragonfly.ep.dispatch: expects tokens [",
                num_ranks * rows_per_rank * min(top_k, local),
                ", ",
                hidden,
                "], expert_start_indices [",
                local + 1,
                "] and expert_ids [",
                local,
                "]",
            )
        qshmem_ep_dispatch_rank[dtype](
            tokens.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            expert_ids.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            permutated_states.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            token_expert_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            global_expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            valid_rows.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            rows_per_rank,
            QshmemEpConfig(hidden, top_k, n_experts, max_tokens_per_rank),
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# distributed.dragonfly.ep.combine
# ===-----------------------------------------------------------------------===#


@inline(.never)
def qshmem_ep_combine_kernel(
    c: Pointer[UInt8, MutUnsafeAnyOrigin],
    teo: Pointer[UInt32, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    ep_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    rows_per_rank: Int,
    top_k: Int,
    n_experts: Int,
    row_bytes: Int,
    b_offset: Int,
    b_block_bytes: Int,
):
    """Returns every routed row's expert output to the rank owning its token,
    on NSP0, into `dst` in token-major slot order.

    The protocol invariants are the dispatch's, on the combine's own signal
    words. It signals with the sequence of the dispatch it undoes, and
    `COMBINE_SEQ` records the last one undone. The tables are that
    dispatch's, still in the header: `SEG` places this rank's expert outputs
    back in its area B blocks, and this rank's own `STAB` gives the span of
    its area A each owner fills, by the rule the owner used to ship it.
    """
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var local = n_experts // n_pes
    var first = pe * local
    var slots = rows_per_rank * top_k
    var signals_any = signals.as_unsafe_any_origin()
    var header = ep_data.unsafe_bitcast[UInt32]()
    var area_a = ep_data.unsafe_offset(_EP_HEADER_BYTES)
    var area_b = ep_data.unsafe_offset(b_offset)

    # A combine undoes the last dispatch unless a combine already has. It
    # signals with that dispatch's sequence, which every rank shares and
    # which only grows.
    var seq = header.unsafe_offset(_EP_HDR_LAST_DISPATCH_SEQ)[]
    var paired = seq > header.unsafe_offset(_EP_HDR_COMBINE_SEQ)[]
    header.unsafe_offset(_EP_HDR_COMBINE_SEQ)[] = seq
    header.unsafe_offset(_EP_HDR_COMBINE_PROGRESS)[] = _AR_PROGRESS_ENTER
    if not paired:
        header.unsafe_offset(_EP_HDR_STATUS)[] = (
            header.unsafe_offset(_EP_HDR_STATUS)[] | _EP_STATUS_UNPAIRED
        )

    var vtcm = VTCMAllocator()
    var stab_v = vtcm.alloc[UInt32](2 * n_experts)
    var ptab_v = vtcm.alloc[UInt32](2 * n_experts)
    var seg_v = vtcm.alloc[UInt32](3 * n_experts)
    var teo_v = vtcm.alloc[UInt32](slots)
    var ring = vtcm.alloc[UInt32](_EP_DMA_WINDOW)
    var zeros = vtcm.alloc[UInt8](row_bytes)

    var staged = 0
    _ep_copy_windowed(
        ring,
        staged,
        ep_data.unsafe_offset(_ep_stab_offset()),
        8 * n_experts,
        stab_v.unsafe_bitcast[UInt8](),
    )
    _ep_copy_windowed(
        ring,
        staged,
        ep_data.unsafe_offset(_ep_ptab_offset(n_experts)),
        8 * n_experts,
        ptab_v.unsafe_bitcast[UInt8](),
    )
    _ep_copy_windowed(
        ring,
        staged,
        ep_data.unsafe_offset(_ep_seg_offset(n_experts)),
        12 * n_experts,
        seg_v.unsafe_bitcast[UInt8](),
    )
    _ep_copy_windowed(
        ring,
        staged,
        teo.unsafe_bitcast[UInt8](),
        4 * slots,
        teo_v.unsafe_bitcast[UInt8](),
    )
    var zero_words = zeros.unsafe_bitcast[UInt32]()
    for i in range(row_bytes // 4):
        zero_words.unsafe_offset(i)[] = 0
    _ep_drain_window(ring, staged)

    # An owner shipped this rank's span only if this rank's table passed the
    # owner's checks; the same checks on the same table say which spans came.
    var lo = Array[Int, _QSHMEM_AR_MAX_RANKS](fill=0)
    var hi = Array[Int, _QSHMEM_AR_MAX_RANKS](fill=0)
    var dropped = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=not paired)
    var b_block_rows = b_block_bytes // row_bytes
    for p in range(n_pes):
        var span_lo = -1
        var span_hi = 0
        var corrupt = False
        for e in range(local):
            var g = p * local + e
            var start = stab_v.unsafe_offset(2 * g)[]
            var n = stab_v.unsafe_offset(2 * g + 1)[]
            var next = (
                UInt32(slots) if g + 1
                == n_experts else stab_v.unsafe_offset(2 * (g + 1))[]
            )
            if _ep_entry_bad(start, n, next, UInt32(slots)):
                corrupt = True
            elif n > 0:
                if span_lo < 0:
                    span_lo = Int(start)
                span_hi = Int(start + n)
        if corrupt or (
            p != pe and span_lo >= 0 and span_hi - span_lo > b_block_rows
        ):
            dropped[p] = True
            header.unsafe_offset(_EP_HDR_STATUS)[] = (
                header.unsafe_offset(_EP_HDR_STATUS)[]
                | _EP_STATUS_SPAN_OVERFLOW
            )
        elif span_lo >= 0:
            lo[p] = span_lo
            hi[p] = span_hi

    # Back where each source's rows landed in its area B block. Rows the
    # dispatch received but dropped go back as zeros.
    var copies = 0
    if paired:
        for e in range(local):
            for s in range(n_pes):
                if s == pe:
                    continue
                var seg = 3 * (e * n_pes + s)
                var n = Int(seg_v.unsafe_offset(seg)[])
                var block = area_b.unsafe_offset(
                    s * b_block_bytes
                    + Int(seg_v.unsafe_offset(seg + 2)[]) * row_bytes
                )
                if n > 0:
                    _ep_copy_windowed(
                        ring,
                        copies,
                        c.unsafe_offset(
                            Int(seg_v.unsafe_offset(seg + 1)[]) * row_bytes
                        ),
                        n * row_bytes,
                        block,
                    )
                for j in range(
                    n, Int(ptab_v.unsafe_offset(2 * (s * local + e) + 1)[])
                ):
                    _ep_copy_windowed(
                        ring,
                        copies,
                        zeros,
                        row_bytes,
                        block.unsafe_offset(j * row_bytes),
                    )
    else:
        # Peers that did pair still pull this rank's block for them, by the
        # span the dispatch shipped; they get zeros instead of its rows.
        for s in range(n_pes):
            if s == pe:
                continue
            var span_lo = -1
            var span_hi = 0
            for e in range(local):
                var n = Int(ptab_v.unsafe_offset(2 * (s * local + e) + 1)[])
                if n > 0:
                    if span_lo < 0:
                        span_lo = Int(
                            ptab_v.unsafe_offset(2 * (s * local + e))[]
                        )
                    span_hi = (
                        Int(ptab_v.unsafe_offset(2 * (s * local + e))[]) + n
                    )
            for j in range(span_hi - span_lo if span_lo >= 0 else 0):
                _ep_copy_windowed(
                    ring,
                    copies,
                    zeros,
                    row_bytes,
                    area_b.unsafe_offset(s * b_block_bytes + j * row_bytes),
                )
    _ep_drain_window(ring, copies)
    header.unsafe_offset(
        _EP_HDR_COMBINE_PROGRESS
    )[] = _AR_PROGRESS_SLOT_PUBLISHED

    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_EP_COMBINE_SIGNAL_READY_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _EP_HDR_COMBINE_PROGRESS
        )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

    # Entry barrier: every owner has staged before any pull starts.
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _EP_HDR_COMBINE_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _EP_COMBINE_SIGNAL_READY_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )

    # Owner `p`'s block for this rank holds this rank's rows `[lo, hi)` from
    # its row 0, so they land back at their own rows of area A.
    for j in range(1, n_pes):
        var p = (pe - j + n_pes) % n_pes
        if not dropped[p] and hi[p] > lo[p]:
            header.unsafe_offset(
                _EP_HDR_COMBINE_PROGRESS
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            _ep_get_chunked(
                area_a.unsafe_offset(lo[p] * row_bytes),
                area_b.unsafe_offset(pe * b_block_bytes),
                (hi[p] - lo[p]) * row_bytes,
                p,
            )
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_EP_COMBINE_SIGNAL_DONE_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _EP_HDR_COMBINE_PROGRESS
        )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    # Every slot, in global expert order, to its token's row. Segments stay
    # monotone and inside the slots, so a corrupt table can neither reach past
    # them nor write a row twice: a bound past the slots leaves its expert's
    # slots to the neighbouring expert. Unsigned, as in the dispatch.
    var written = 0
    var seg_end = 0
    for g in range(n_experts):
        var owner = g // local
        var raw_start = stab_v.unsafe_offset(2 * g)[]
        var raw_next = (
            UInt32(slots) if g + 1
            == n_experts else stab_v.unsafe_offset(2 * (g + 1))[]
        )
        var start = seg_end
        if raw_start <= UInt32(slots):
            start = max(seg_end, Int(raw_start))
        var end = start
        if raw_next <= UInt32(slots):
            end = max(start, Int(raw_next))
        var valid = Int(stab_v.unsafe_offset(2 * g + 1)[])
        var own_rows = 0
        var own_row = 0
        if owner == pe:
            var seg = 3 * ((g - first) * n_pes + pe)
            own_rows = Int(seg_v.unsafe_offset(seg)[])
            own_row = Int(seg_v.unsafe_offset(seg + 1)[])
        for i in range(seg_end, end):
            if teo_v.unsafe_offset(i)[] >= UInt32(slots):
                continue
            var token_slot = Int(teo_v.unsafe_offset(i)[])
            var src = zeros
            var j = i - start
            if i >= start and j < valid and not dropped[owner]:
                if owner != pe:
                    src = area_a.unsafe_offset(i * row_bytes)
                elif j < own_rows:
                    src = c.unsafe_offset((own_row + j) * row_bytes)
            _ep_copy_windowed(
                ring,
                written,
                src,
                row_bytes,
                dst.unsafe_offset(token_slot * row_bytes),
            )
        seg_end = end
    header.unsafe_offset(_EP_HDR_COMBINE_PROGRESS)[] = _AR_PROGRESS_WROTE_OUTPUT

    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _EP_HDR_COMBINE_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _EP_COMBINE_SIGNAL_DONE_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
    header.unsafe_offset(_EP_HDR_COMBINE_PROGRESS)[] = _AR_PROGRESS_GETS_DONE
    _ep_drain_window(ring, written)
    header.unsafe_offset(_EP_HDR_COMBINE_PROGRESS)[] = _AR_PROGRESS_DONE


def qshmem_ep_combine_rank[
    dtype: DType
](
    output: Pointer[NoneType, MutAnyOrigin],
    expert_outputs: Pointer[NoneType, MutAnyOrigin],
    token_expert_order: Pointer[NoneType, MutAnyOrigin],
    rows_per_rank: Int,
    cfg: QshmemEpConfig,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's combine: the inverse of the dispatch it ran last.

    Takes `[N * rows_per_rank * min(top_k, L), H]` expert outputs in that
    dispatch's `tokens` order and the same `token_expert_order`; writes
    `[rows_per_rank * top_k, H]`, each of this rank's slots' expert output in
    token-major slot order, zero for padding slots and for rows the dispatch
    dropped. A dispatch that every rank leaves uncombined is dropped by the
    next one; the ranks must agree on which dispatches they combine.

    Raises:
        If this rank has run no dispatch since its last combine, if the
        shape differs from that dispatch's, or for any reason
        `qshmem_ep_dispatch_rank` raises.
    """
    var set = _ep_check_call[dtype, "qshmem_ep_combine"](
        rows_per_rank, cfg, n_ranks, _collective_group_base(ctx, rank)
    )
    var index = Int(rank)
    var dispatches = set[].ep_dispatch_calls[index]
    if dispatches <= set[].ep_combine_calls[index]:
        raise Error(
            "qshmem_ep_combine: rank ",
            rank,
            " has run no dispatch since its last combine",
        )
    ref shape = set[].ep_dispatch_cfg[index]
    if (
        rows_per_rank != set[].ep_dispatch_rows[index]
        or cfg.hidden_size != shape.hidden_size
        or cfg.top_k != shape.top_k
        or cfg.n_experts != shape.n_experts
    ):
        raise Error(
            "qshmem_ep_combine: rank ",
            rank,
            "'s combine of ",
            rows_per_rank,
            " rows per rank with ",
            cfg,
            " differs from its dispatch's, of ",
            set[].ep_dispatch_rows[index],
            " rows with ",
            shape,
        )
    var n = Int(n_ranks)
    var slots = rows_per_rank * cfg.top_k
    var row_bytes = cfg.row_bytes()
    if (
        _ep_combine_vtcm_bytes(cfg.n_experts, slots, row_bytes)
        > _EP_VTCM_BUDGET
    ):
        raise Error(
            "qshmem_ep_combine: the routing tables for ",
            cfg,
            " exceed the kernel's VTCM budget of ",
            _EP_VTCM_BUDGET,
            " bytes",
        )

    var local = cfg.n_experts // n
    var tokens_rows = n * rows_per_rank * min(cfg.top_k, local)
    var tensors: List[Pointer[NoneType, MutAnyOrigin]] = [
        expert_outputs,
        token_expert_order,
        output,
    ]
    var tensor_bytes: List[Int] = [
        tokens_rows * row_bytes,
        4 * slots,
        slots * row_bytes,
    ]
    var sizes: List[Int] = [
        rows_per_rank,
        cfg.top_k,
        cfg.n_experts,
        row_bytes,
        _EP_HEADER_BYTES + set[].ep_cfg.ep_area_a_bytes(n),
        set[].ep_cfg.ep_area_b_block_bytes(n),
    ]
    comptime kernel = qshmem_ep_combine_kernel
    _ep_enqueue[kernel](
        ctx,
        set,
        index,
        tensors,
        tensor_bytes,
        sizes,
    )
    set[].ep_combine_calls[index] = dispatches


@extensibility.register("distributed.dragonfly.ep.combine", DRAGONFLY)
struct DragonflyEpCombine:
    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
        top_k: Int,
        n_experts: Int,
        max_tokens_per_rank: Int,
    ](
        output: Some[Output & Tensor],
        expert_outputs: Some[Input & Tensor],
        token_expert_order: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Returns this rank's expert outputs to the ranks owning their tokens.

        Args:
            output: `[P, top_k, H]`: every one of this rank's token slots'
                expert output, unweighted, zero for padding rows and for rows
                the dispatch dropped. `moe.combine` takes it as is.
            expert_outputs: `[N*P*min(top_k, L), H]`: this rank's experts'
                outputs for the rows its last dispatch received, in that
                dispatch's `tokens` order.
            token_expert_order: `[P*top_k]`, as that dispatch took it.
            ctx: This rank's device.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(expert_outputs), TileTensorable)
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(expert_outputs).rank == 2
        comptime assert type_of(token_expert_order).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "distributed.dragonfly.ep.combine: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "distributed.dragonfly.ep.combine on QAIC: fp16/bf16 only"
        var rows_per_rank = Int(Int(output.shape()[0].value()))
        var hidden = Int(Int(output.shape()[2].value()))
        var local = n_experts // num_ranks
        var tokens_rows = num_ranks * rows_per_rank * min(top_k, local)
        if (
            Int(Int(output.shape()[1].value())) != top_k
            or Int(Int(expert_outputs.shape()[0].value())) != tokens_rows
            or Int(Int(expert_outputs.shape()[1].value())) != hidden
            or Int(Int(token_expert_order.shape()[0].value()))
            != rows_per_rank * top_k
        ):
            raise Error(
                "distributed.dragonfly.ep.combine: expects output [P, ",
                top_k,
                ", H], expert_outputs [",
                tokens_rows,
                ", H] and token_expert_order [P*",
                top_k,
                "]",
            )
        qshmem_ep_combine_rank[dtype](
            output.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            expert_outputs.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            token_expert_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            rows_per_rank,
            QshmemEpConfig(hidden, top_k, n_experts, max_tokens_per_rank),
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# Diagnostics
# ===-----------------------------------------------------------------------===#


def qshmem_ep_read_header_word[
    num_devices: Int
](dev_ctxs: DeviceContextArray, word: Int, base: Int = 0) raises -> Array[
    UInt32, num_devices
]:
    """Reads one `ep_data` header word from every rank by host copy.

    `base` is the device id of the group's rank 0.

    `0xFFFFFFFF` for a rank whose readback fails, and for every rank when no
    set with EP/SP regions exists. The copy blocks with no timeout, so call it
    only after the kernels retired or against a device known to be healthy.

    Raises:
        If `word` is not one of the first `_EP_HDR_WORDS` header words.
    """
    if word < 0 or word >= _EP_HDR_WORDS:
        raise Error(
            "qshmem_ep_read_header_word: word ",
            word,
            " outside the ",
            _EP_HDR_WORDS,
            "-word header",
        )
    var out = Array[UInt32, num_devices](fill=UInt32(0xFFFFFFFF))
    if case .some(set) = _qshmem_ready_set(UInt32(num_devices), base):
        if not set[].has_ep:
            return out^
        var host = List[UInt32](length=_EP_HDR_WORDS, fill=0)
        for i in range(num_devices):
            try:
                qshmem_copy(
                    dev_ctxs[i],
                    set[].ep_data_bufs[i],
                    host.unsafe_ptr().unsafe_bitcast[UInt8](),
                    UInt64(_EP_HDR_WORDS * 4),
                    QAIC_COPY_FROM_DEVICE,
                )
                out[i] = host[word]
            except:
                pass
    return out^


def qshmem_ep_read_progress[
    num_devices: Int
](
    dev_ctxs: DeviceContextArray, combine: Bool = False, base: Int = 0
) raises -> Array[UInt32, num_devices]:
    """Every rank's dispatch progress marker, or combine's with `combine`
    (`_AR_PROGRESS_DONE` once a call retired), for locating where a hung rank
    stopped. `base` is the device id of the group's rank 0. See
    `qshmem_ep_read_header_word` for the failure values and the caveat."""
    return qshmem_ep_read_header_word[num_devices](
        dev_ctxs,
        _EP_HDR_COMBINE_PROGRESS if combine else _EP_HDR_DISPATCH_PROGRESS,
        base,
    )
