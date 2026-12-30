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
"""Latency-bound 1-stage allreduce for small payloads, built on qshmem.

Unlike QCCL's `qccl_all_reduce` (a vendor collective library call on a
dedicated stream), this dispatches one small NSP0 kernel per rank that reads
peers' contributions directly via `qshmem_get_mem` and reduces locally
-- no fan-in/fan-out staging. Intended for small messages (the allreduce.mojo
caller gates on a size threshold) where a generic collective call's
fixed overhead dominates.

qshmem has no pointer-mapped cross-device memory and no `put`/`fence`/`quiet`
(all `QSHMEM_ERROR_UNSUPPORTED`), so this can't mirror the GPU 1-stage
kernel's direct-load-plus-barrier shape (`allreduce.mojo`'s
`_allreduce_1stage_kernel`). Instead every rank publishes readiness and
read-completion through signal slots keyed by a monotonically increasing
sequence number (checked with `QSHMEM_CMP_GE`, never reset to zero -- there
is no barrier primitive that would make a reset safe between calls).

The reduction is a **full mesh**: one round in which every rank pulls every
peer's contribution, `n_pes - 1` gets per rank, then sums all `n_pes`
contributions locally. A previous revision used a recursive-doubling butterfly
instead, because the mesh hung intermittently on real hardware -- but that hang
had a cause rather than being inherent to the topology. A rank that returned
from the kernel while a peer's inbound get was still in flight against its
DATA buffer stranded that get; collecting every peer's DONE before returning
(see `qshmem_allreduce_1stage_kernel`) closes it. The mesh is preferred once it
is sound: it accumulates every rank's *original* contribution in one fp32
register chain, where the butterfly has to publish each round's partial sum for
its peer to read and therefore rounds to `dtype` between rounds.

The mesh takes any rank count up to the cap, unlike `pe ^ (1 << round)`,
which only permutes the ranks when the count is a power of two.

Contributions cross the wire and sit in memory as `dtype`; only the
accumulator is fp32, widened in register as each element is loaded and narrowed
once on the store (`_ar_reduce_slots`). That keeps the accumulator as wide as a
staging buffer of fp32 would, without the buffer, without the two memory passes
that would fill and drain it, and with every get moving half the bytes an fp32
payload would.

A *mutual* DONE handshake is required, not just a READY. A returned
`qshmem_uint_get` tells the initiator that *it* has finished reading the peer;
it says nothing about whether the peer has finished reading *it*. Since the
kernel exits right after its own gets complete, without the reverse
confirmation it can exit -- and let the host reuse its DATA buffer for the next
call -- while a peer is still pulling from it. That same collect subsumes any
cross-call gate: by the time a call returns, every peer that read this rank's
slot has confirmed it is done.

`qaic_execute_jit_function`'s explicit-descriptor dispatch takes no scalar
arguments, so the epoch and this call's byte count are written into the
head of each rank's DATA buffer before every dispatch, with the contribution
slots following at a fixed `_AR_SLOTS_OFFSET`. The input
and output tensors' offsets within their parent allocations don't need to
travel through the header -- each is instead spelled out in that buffer's
own `QAicBufferDescriptor` (see `qshmem_allreduce_1stage`'s `launch`), which
positions the pointer the kernel receives at the right element range
already (confirmed by `test_qaic_buffer_mapping.mojo`'s `AUTO_MAP` kernel,
which indexes from 0 despite a non-zero per-core descriptor offset -- adding
the offset again on top of that double-counts it). The header rides in the
DATA buffer rather than the SIGNAL buffer because SIGNAL
buffers are TCM-backed and the runtime rejects host-DMA copies into them
(`qaicJitDeviceBufferCopy` -> `QS_UNSUPPORTED`); SIGNAL is therefore only
ever written by device-side kernels (the zero-init kernel below, and
`qshmem_signal_op` itself). DATA has no such restriction, so it can carry
both the host-written header and the payload every peer's `qshmem_get_mem`
pulls from.

The main kernel's dispatch mixes a `qaic_get_jit_buffer`-resolved buffer
(the op's own input/output tensors) with `qshmem_malloc`-origin buffers
(DATA/SIGNAL). The runtime's buffer-only `qaic_execute_jit_function`
overload can't build a command-buffer descriptor for a
`qaic_get_jit_buffer` result (`processCommandSetAicBufferDescriptor:
failed to add buffer descriptor node`, confirmed on real hardware) --
`qaic_split` is the only other caller that dispatches a
`qaic_get_jit_buffer` result, and it does so through the
explicit-descriptor overload instead. This kernel's dispatch follows that
precedent: every buffer, regardless of origin, goes through an explicit
`QAicBufferDescriptor` with `AUTO_MAP` / `ADDR_MODE_HSV32` and offset/length
spelled out per buffer. Residency is `RESIDENT_CMD_BUF`, not `qaic_split`'s
`RESIDENT_KEEP` -- that's the value the buffer-only overload's own descriptor
construction uses internally for every buffer it dispatches (`QAicBuf*`,
offset 0, full size), so it's the one already proven safe for the
`qshmem_malloc`-origin DATA/SIGNAL buffers via that overload elsewhere in
this file (the zero-init kernel below).
"""

from std.atomic import Atomic
from std.ffi import _Global, _get_global_or_null, c_int, external_call
from std.os import getenv
from std.memory.alloc import Layout, alloc
from std.sys.info import size_of

from max.gpu.host import DeviceContext, DeviceContextArray

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qshmem import (
    qshmem_copy,
    QAicQshmemComm,
    QAicQshmemUniqueId,
    QSHMEM_ALLOC_DATA,
    QSHMEM_ALLOC_SIGNAL,
    QSHMEM_ALLOC_TCM,
    qshmem_comm_init_rank,
    qshmem_get_unique_id,
    qshmem_malloc,
)
from qaic_max.host.qaic import (
    qaic_launch,
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
    QAIC_DEV_BUF_ADDR_MODE_HSV32,
    QAIC_DEV_BUF_AUTO_MAP,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAIC_DEV_BUF_RESIDENT_KEEP,
    QAicBuf,
    QAicBufferDescriptor,
    QAicJitScalarArg,
    qaic_get_jit_buffer,
)

from qaic_max.qshmem_device import (
    QSHMEM_CMP_GE,
    QSHMEM_ERROR_AGAIN,
    QSHMEM_SIGNAL_SET,
    qshmem_get_mem_nbi,
    qshmem_my_pe,
    qshmem_n_pes,
    qshmem_put_mem_nbi,
    qshmem_signal_op,
    qshmem_uint_get,
    qshmem_wait_until,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)

from qaic_max.sync import (
    _syncht,
    sync_hvx_threads,
    sync_hvx_threads_across_nsps,
)
from .utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES, read_cycle_counter
from qaic_max.dma import DMAOps
from .qccl_comms import (
    _QCCL_MAX_RANKS,
    _collective_group_base,
    _collective_group_key,
    _collective_group_stride,
    _launch_per_rank,
)
from std.math import align_up, ceildiv

comptime _QSHMEM_AR_MAX_RANKS: Int = _QCCL_MAX_RANKS
"""Most ranks one rank set holds; the same cap as `_QCCL_MAX_RANKS`.

Every per-rank array, DATA slot array and SIGNAL range is sized from it. At 16
the SIGNAL map ends at word 416 of a level's 512 (`_AR_SIGNAL_LEVEL_WORDS`),
with the SP all-to-all's range in `qshmem_sp.mojo`, and the 1-stage slots take
4 MiB of NSP0's VTCM chunk; at 8, word 208 and 2 MiB.
"""

comptime QSHMEM_ALLREDUCE_MAX_BYTES: UInt64 = 1 << 18
"""Capacity of one contribution slot in the DATA buffer, in bytes.

The op-level dispatch in `allreduce.mojo` must never route a call larger
than this to `qshmem_allreduce_1stage`.

Nothing in qshmem forces a cap here: a DATA region is any nonzero size behind
one BAR4/iATU mapping, and a single get may be up to `UINT32_MAX` bytes. The
cap exists because the DATA buffer is allocated once per rank set, before any
payload is known (`_qshmem_allreduce_state_for_rank`), so it has to be sized
for the worst case at compile time.

256 KiB, so 65536 elements -- the element cap is fp32-derived (see
`QSHMEM_ALLREDUCE_MAX_ELEMS`) while slots hold `dtype`, which is two bytes.

The mesh puts `(n - 1) x` the payload on the wire against the 2-stage path's
`2(n - 1)/n x`, so it wins while per-call latency dominates and loses as the
payload grows. `bench_qshmem_allreduce.mojo` times both paths over the same
buffers to place the crossover.

The threshold stops below the crossover rather than at it: 65536 takes the
sizes where the mesh leads -- 21504 among them, which is both a 4-token speculative verify and a
batch-4 decode step -- and leaves the ambiguous size to the path that keeps
scaling past it. The mesh holds `_QSHMEM_AR_MAX_RANKS` slots of this size in
one compute unit's VTCM, so 256 KiB costs 2 MiB at 8 ranks and 4 MiB at 16.

The mesh leads this far only because its reduce is threaded.
"""

comptime QSHMEM_ALLREDUCE_MAX_ELEMS: Int = Int(
    QSHMEM_ALLREDUCE_MAX_BYTES
) // size_of[Float32]()
"""Max elements per rank this path supports, for any `dtype`.

Derived with `Float32` rather than `dtype` so the ceiling `allreduce.mojo`
gates on is one dtype-independent element count. Since slots actually hold
`dtype` and both supported dtypes are two bytes wide, that leaves every slot
over-provisioned by 2x -- see `_AR_SLOT_BYTES`.
"""

comptime _AR_HEADER_BYTES: UInt64 = 12
"""Byte size of the epoch/nbytes/progress header prefixed to every DATA
buffer -- see the module docstring for why it lives there instead of a
separate allocation or the SIGNAL buffer.
"""

comptime _AR_HEADER_PE_WORD: Int = 4
comptime _AR_HEADER_NPES_WORD: Int = 5
"""Header words the 2-stage kernel's lead publishes `pe` / `n_pes` through.

They sit in the padding between the header and the first slot
(`_AR2_RAW_OFFSET`), which the host never writes.
"""

comptime _AR_PROGRESS_WORD: Int = 2
"""Index (in `UInt32` words) of the progress marker within the header.

Written directly by this rank's own kernel invocation as it reaches each
checkpoint below -- a plain local store into this rank's own DATA buffer,
not an RDMA op, so it needs no signal/ack. `qshmem_allreduce_read_progress`
reads it back host-side after a call (including one that raised) to narrow
down which checkpoint a hung rank last reached.
"""

comptime _AR_PROGRESS_ENTER: UInt32 = 1
comptime _AR_PROGRESS_SLOT_PUBLISHED: UInt32 = 2
comptime _AR_PROGRESS_GETS_DONE: UInt32 = 3
comptime _AR_PROGRESS_WROTE_OUTPUT: UInt32 = 4
comptime _AR_PROGRESS_DONE: UInt32 = 5
comptime _AR_PROGRESS_READY_SENT_BASE: UInt32 = 100
comptime _AR_PROGRESS_WAIT_PEER_READY_BASE: UInt32 = 200
comptime _AR_PROGRESS_GET_BASE: UInt32 = 300
comptime _AR_PROGRESS_DONE_SENT_BASE: UInt32 = 400
comptime _AR_PROGRESS_WAIT_PEER_DONE_BASE: UInt32 = 500
"""Progress marker checkpoint codes, the scalars for whole-call phases and
the bases for per-peer checkpoints (`_AR_PROGRESS_GET_BASE + p`, where `p` is
the peer's rank -- at most `_QSHMEM_AR_MAX_RANKS`, so bases spaced 100 apart
never collide). See `qshmem_allreduce_1stage_kernel` for where each is
written."""

comptime _AR_SLOTS_OFFSET: UInt64 = 128
"""Offset of the first contribution slot within the DATA buffer.

The header needs only `_AR_HEADER_BYTES`, but the slots are accumulated with
`HVX_LANES`-wide loads, so they start one HVX vector in rather than 12 bytes in
-- an unaligned slot base would misalign every vector access in the reduce. The
allocation is page-rounded regardless, so the padding costs nothing.
"""

comptime _AR_SLOT_BYTES: UInt64 = QSHMEM_ALLREDUCE_MAX_BYTES
"""Capacity of one contribution slot.

Sized from `QSHMEM_ALLREDUCE_MAX_BYTES`, which is an fp32-derived element cap
(see `QSHMEM_ALLREDUCE_MAX_ELEMS`) while slots hold `dtype`, so for fp16/bf16
every slot is over-provisioned by 2x. Deliberate: it keeps the host-side gate a
single dtype-independent constant, and the slack absorbs the get's word-granular
round-up without a separate guard.
"""

comptime _AR_TCM_BUF_BYTES: UInt64 = UInt64(DRAGONFLY_NUM_CORES) * UInt64(
    DRAGONFLY_VTCM_BYTES
)
"""Size of the symmetric VTCM region holding the 1-stage contribution slots.

The API fixes this at the JIT device's `numComputeUnits * VTCM size`, exposing
one VTCM-sized chunk per compute unit; only
NSP0's chunk is addressed, since this kernel
runs there and only NSP0 may call the qshmem device APIs. The slots need
`_QSHMEM_AR_MAX_RANKS * _AR_SLOT_BYTES`, 2 MiB on aic100.

One TCM allocation is allowed per communicator, and this is it: the 2-stage
path keeps its slots in device DDR so that its reduce can spread across every
core, which a VTCM-resident array cannot do (a core cannot read another core's
VTCM).

"""

comptime _AR_DATA_BUF_BYTES: UInt64 = _AR_SLOTS_OFFSET + UInt64(
    _QSHMEM_AR_MAX_RANKS
) * _AR_SLOT_BYTES
"""Total per-rank DATA buffer size: padded header plus one slot per rank.

Every rank's DATA buffer is laid out identically, so slot `p` sits at the same
offset on every rank -- which is what lets a rank pull peer `p`'s contribution
straight into its own slot `p` using one address computed locally, with no
exchange of remote offsets.
"""

comptime AR_PHASE_PROFILE: Bool = False
"""Accumulate per-phase device cycle counts in the DATA header pad.

Answers where the collective's device time goes. Six UInt64 accumulators plus
a call count live at byte 32 of DATA, inside the 128-byte pad ahead of the
slots, and `qshmem_allreduce_report_phases` reads them back.

The barrier span can include inter-SoC arrival skew, which any collective
waits out. The gets span covers the mesh's `(n - 1) x` payload transfers and
the DONE signals.

Off by default: the timestamps are cheap, a GETPCYCLE pair each, but they are
still work on the collective's critical path."""

comptime _AR_PHASE_ACC_OFFSET: Int = 32
"""Byte offset of the phase accumulators in DATA. 8-byte aligned, and clear of
words 0-5 (sequence, byte count, progress, PE, NPES)."""

comptime _AR_PHASE_STAGE: Int = 0
comptime _AR_PHASE_PUBLISH: Int = 1
comptime _AR_PHASE_BARRIER: Int = 2
comptime _AR_PHASE_GETS: Int = 3
comptime _AR_PHASE_WAIT_DONE: Int = 4
comptime _AR_PHASE_REDUCE: Int = 5
comptime _AR_PHASE_CALLS: Int = 6

comptime AR2_PHASE_PROFILE: Bool = False
"""Accumulate per-phase device cycle counts for the 2-STAGE kernel.

Separate from `AR_PHASE_PROFILE` so prefill can be instrumented without
perturbing decode: the two paths keep independent DATA buffers, so their
accumulators never collide even with both flags on.

Sixteen `UInt64` slots live at byte 32 of the 2-stage DATA buffer, inside the
256-byte pad ahead of `_AR2_RAW_OFFSET`, and
`qshmem_allreduce_report_phases2` reads them back. The pad is zeroed for
`data2_buf` at state init, so the accumulators start at zero.

Read the spans with these caveats:

* `reduce_own` and `stage` are THE LEAD WORKER'S slice only. Both phases are
  split across `npu_num_cores() * _AR_NUM_COMPUTE_THREADS` workers, so a
  straggler on another core lands in the following `*_wait` span, not in the
  phase itself.
* `barrier` is inter-SoC arrival skew, which QCCL waits out too. It is not
  automatically addressable cost.
* `wait_ready2` and `gets2` separate each peer's READY2 wait from the
  transfer, and `done_send`/`done_wait` separate the terminating handshake's
  sends from its waits. Keep them apart: a combined span cannot tell signal
  latency from wire time.
* `ONE_SIGNAL` times exactly one `qshmem_signal_op`, so the per-send cost can
  be read directly rather than divided out of a multi-send span.
* `qshmem_allreduce_2stage_pipe_kernel` fills the same slots with the lead's
  spans summed over every unit of the call, and `ONE_SIGNAL` with the whole
  call, entry to exit; its span names follow the stage they time, not the
  chain kernel's sequence.
* PCYCLE is per-core; every span here is a difference of two timestamps taken
  by the same worker, which is the only valid way to read it.
* Values are raw cycles. Convert with the measured-regression method in
  `benchmarks/qaic/linalg/bench_mxfp6_unpack.mojo`; there is no clock constant
  in the tree.

Off by default: the timestamps are cheap, a GETPCYCLE pair each, but they are
still work on the collective's critical path."""

comptime _AR2_PHASE_STAGE: Int = 0
comptime _AR2_PHASE_STAGE_WAIT: Int = 1
comptime _AR2_PHASE_PUBLISH: Int = 2
comptime _AR2_PHASE_BARRIER: Int = 3
comptime _AR2_PHASE_GETS1: Int = 4
comptime _AR2_PHASE_REDUCE_OWN: Int = 5
comptime _AR2_PHASE_REDUCE_WAIT: Int = 6
comptime _AR2_PHASE_PUBLISH2: Int = 7
comptime _AR2_PHASE_WAIT_READY2: Int = 8
comptime _AR2_PHASE_GETS2: Int = 9
comptime _AR2_PHASE_DONE_SEND: Int = 10
comptime _AR2_PHASE_DONE_WAIT: Int = 11
comptime _AR2_PHASE_ASSEMBLE: Int = 12
comptime _AR2_PHASE_ONE_SIGNAL: Int = 13
comptime _AR2_PHASE_CALLS: Int = 14
comptime _AR2_PHASE_ENTERED: Int = 15
"""Sixteen slots, inside bytes 32..256 of the 2-stage header pad."""

comptime _AR_SIGNAL_READY_BASE: Int = 0
comptime _AR_SIGNAL_DONE_BASE: Int = _QSHMEM_AR_MAX_RANKS
"""Layout of the 4096-byte SIGNAL buffer, in `UInt32` words:

* `[0, max_ranks)` `data_ready` slots -- rank `r` sets slot `r` on every peer
  once its own slot holds its contribution and is safe to pull.
* `[max_ranks, 2*max_ranks)` `read_done` slots -- rank `r` sets slot `r` on a
  peer once it has finished pulling that peer's contribution.

Slots are indexed by **sender**, never by target: a rank signals
`BASE + pe` and waits on `BASE + peer`. `qshmem_signal_op`'s `SET` writes
the value into the local staging word before enqueueing the outbound DMA, so
a kernel that signals and waits on the *same* local address satisfies its own
wait from its own staging write and the rendezvous silently degrades to a
no-op that still "passes". Sender-indexing makes that unrepresentable.

One slot pair per rank suffices for every call because the value written is a
per-call sequence number, not a bare flag (see
`qshmem_allreduce_1stage_kernel`).
"""

comptime _AR_SIGNAL_BUF_BYTES: UInt64 = 4096
"""Size of one rank's SIGNAL region."""

comptime _AR_SIGNAL_LEVEL_WORDS: Int = Int(_AR_SIGNAL_BUF_BYTES) // 4 // 2
"""SIGNAL words each communicator level owns.

The vendor gives every SoC one SIGNAL slot, so every communicator on a SoC
sees the same 1024 words. A hierarchical collective puts each SoC in an inner
group and an outer one, so the words are split in two halves, one per level
(`_qshmem_signal_level`); the layout above is relative to the half.
"""

comptime HVX_LANES: Int = HVX_VECTOR_SIZE // 2
"""Number of fp16/bf16 elements in one HVX vector.

Both supported dtypes are two bytes wide (`allreduce.mojo` rejects everything
else), so this is a constant rather than a per-dtype computation.
"""

# ===-----------------------------------------------------------------------===#
# 2-stage (reduce-scatter + allgather) layout
# ===-----------------------------------------------------------------------===#
#
# The 1-stage mesh moves `(n_pes - 1) x payload` over the wire per rank and
# reduces the full payload on every rank — right for latency-bound decode
# payloads, wrong for bandwidth-bound prefill ones. The 2-stage path is the
# GPU `_allreduce_2stage_kernel` shape: stage 1 reduce-scatters (each rank
# pulls only its 1/n_pes partition from every peer and reduces it), stage 2
# allgathers the reduced partitions — `2 x (n_pes - 1)/n_pes x payload` per
# rank, and the reduction split n_pes ways.

comptime QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES: UInt64 = 1 << 22
"""Capacity of the 2-stage raw contribution slot, in bytes.

Sized for prefill chunks: gemma4's hidden 5376 x fp16 covers ~390 tokens per
chunk at this cap; larger payloads are chunked into a chain of slot-capacity
collectives by `qshmem_allreduce_2stage`."""

comptime _AR_EXCHANGE_ELEM_BYTES: Int = 2
"""Width of a slot element for every supported dtype.

`allreduce.mojo` rejects everything but fp16 and bf16, both two bytes wide, so
one constant stands in for a per-dtype computation -- the same reasoning as
`HVX_LANES`.
"""

comptime QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS: Int = Int(
    QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES
) // _AR_EXCHANGE_ELEM_BYTES
"""Max elements per rank for the 2-stage path.

Derived from the two-byte exchange element, so the cap is the raw slot's real
capacity and a payload chains into as few collectives as the slot allows. One
dtype-independent constant across the supported set, since both dtypes are two
bytes; the largest partition is the two-rank case at `MAX_ELEMS / 2` elements,
which is exactly `_AR2_PART_BYTES`.
"""

comptime _AR2_RAW_OFFSET: UInt64 = 256
"""Offset of the raw contribution slot in the 2-stage DATA buffer (same
HVX-alignment reasoning as `_AR_SLOTS_OFFSET`; the 12-byte header precedes
it)."""

comptime _AR2_PART_BYTES: UInt64 = QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES // 2
"""Capacity of one reduced-partition slot.

The largest partition is `payload / 2`, the two-rank case, which this holds
exactly."""

comptime _AR2_RED_OFFSET: UInt64 = _AR2_RAW_OFFSET + (
    QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES
)
"""Offset of the reduced-partition slot array in the 2-stage DATA buffer.

Slot `p != pe` is stage 1's landing area for peer `p`'s share of this rank's
partition; the reduction writes this rank's reduced partition into slot `pe`;
stage 2 pulls each peer's reduced partition into slot `p`.

Device DDR rather than VTCM, because DDR is shared across compute units and
the reduce is split across every core -- a core cannot read another core's
VTCM.
"""

comptime _AR2_DATA_BUF_BYTES: UInt64 = _AR2_RED_OFFSET + UInt64(
    _QSHMEM_AR_MAX_RANKS
) * _AR2_PART_BYTES
"""Total per-rank 2-stage DATA buffer: header pad, raw contribution slot, and
the reduced-partition slot array. All three live in device DDR."""


def _ar2_data_buf_bytes_for(slot_bytes: UInt64) -> UInt64:
    """Per-rank 2-stage DATA buffer for a raw slot of `slot_bytes`, laid out like
    `_AR2_DATA_BUF_BYTES` (equal for `QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES`)."""
    return (
        _AR2_RAW_OFFSET
        + slot_bytes
        + UInt64(_QSHMEM_AR_MAX_RANKS) * (slot_bytes // 2)
    )


comptime _AR2_SET_BYTES: UInt64 = QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES + UInt64(
    _QSHMEM_AR_MAX_RANKS
) * _AR2_PART_BYTES
"""Bytes of one slot set: the raw contribution slot and the reduced-partition
slot array. Set 0 is the layout above, so every kernel that knows only
`_AR2_DATA_BUF_BYTES` keeps working on it."""


def _ar2_pipe_data_buf_bytes(n_ranks: Int) -> UInt64:
    """Per-rank 2-stage DATA buffer: the header pad and TWO slot sets, the
    second directly after the first. Only `qshmem_allreduce_2stage_pipe_kernel`
    uses set 1, and only its first `n_ranks` partition slots, so set 1 stops
    there. Set 0 keeps the full `_QSHMEM_AR_MAX_RANKS` layout of
    `_AR2_DATA_BUF_BYTES`, which other kernels address directly."""
    return (
        _AR2_RAW_OFFSET
        + _AR2_SET_BYTES
        + QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES
        + UInt64(n_ranks) * _AR2_PART_BYTES
    )


comptime _AR2_PIPE_PIECE_ELEMS: Int = 1 << 19
"""Elements a chunk needs per piece: a chunk is cut into at most
`n_elements / _AR2_PIPE_PIECE_ELEMS` pieces."""

comptime _AR2_PIPE_PIECED_CHUNKS: Int = 2
"""Most chunks a call may have and still cut them into pieces. Pieces shorten
the pipeline's fill and drain, which only matters when a call has few chunks;
past that each extra unit costs more (its signals and a smaller get) than the
shorter fill returns."""

comptime _AR2_PIPE_MAX_ELEMS: Int = 1 << 28
"""Most elements one pipelined launch takes, so its byte count fits the UInt32
header word and one launch stays well under the device's limit on how long a
kernel may run. A multiple of the slot's element count; larger payloads chain
pipelined launches on the host."""

comptime _AR2_SIGNAL_READY_BASE: Int = 2 * _QSHMEM_AR_MAX_RANKS
comptime _AR2_SIGNAL_READY2_BASE: Int = 3 * _QSHMEM_AR_MAX_RANKS
comptime _AR2_SIGNAL_DONE_BASE: Int = 4 * _QSHMEM_AR_MAX_RANKS
comptime _AR2_SIGNAL_ENTERED_BASE: Int = 7 * _QSHMEM_AR_MAX_RANKS
"""2-stage signal slots, `[2*max_ranks, 5*max_ranks)` plus ENTERED at
`[7*max_ranks, 8*max_ranks)`: per-partition READY, stage-2 `reduced_ready`,
terminating DONE, and the entry barrier's ENTERED. READY says only that the
single partition its target pulls has landed, so the barrier collects ENTERED
instead. Same sender-indexed,
sequence-valued scheme as the 1-stage slots, but on PRIVATE ranges: the two
paths keep independent device-maintained sequence counters (separate DATA
headers), so sharing a slot would let one path's stale high sequence satisfy
the other's CMP_GE wait. The one-time zero kernel covers the whole 4 KiB
region, these ranges included."""

comptime _AR2_MODE_FULL: Int = 0
comptime _AR2_MODE_RS: Int = 1
comptime _AR2_MODE_AG: Int = 2
"""Which phases a 2-stage kernel runs: both (the allreduce), only stage 1
(reduce-scatter, each rank's reduced partition left in its slice of
`output`), or only stage 2 (allgather, from the slices in `output` to the whole
of it). All three share the DATA header, call sequence and signal words, so
calls of any mode can follow one another on one set."""

comptime _AR_PROGRESS_REDUCED: UInt32 = 6
comptime _AR_PROGRESS_WAIT_PEER_READY2_BASE: UInt32 = 600
comptime _AR_PROGRESS_GET2_BASE: UInt32 = 700
comptime _AR_PROGRESS_WAIT_PEER_ENTERED_BASE: UInt32 = 800
"""2-stage additions to the progress-marker space (see the 1-stage codes
above; per-peer bases stay 100 apart)."""

# ===-----------------------------------------------------------------------===#
# Allgather layout
# ===-----------------------------------------------------------------------===#
#
# The allgather is the 1-stage allreduce minus the reduction: publish, entry
# barrier, pull every peer's slot, mutual DONE — then instead of summing the
# slots, copy slot `r` into the caller's per-rank output buffer `r`. It backs
# `mo.distributed.allgather` (host-side sampling's logits gather), whose
# contract hands every device one DISCRETE output buffer per contributing
# rank, so the kernel takes a fixed set of `_AG_KERNEL_OUTS` output
# pointer arguments (a JIT kernel may only dereference buffers passed as its
# own arguments) and the launcher fills unused ones with harmless dummies.

comptime _AG_KERNEL_OUTS: Int = 16
"""Output pointer arguments the allgather kernel takes (`out0`..`out15`): the
largest rank cap on any target, so one kernel signature serves both."""

comptime QSHMEM_ALLGATHER_MAX_BYTES: UInt64 = 1 << 18
"""Capacity of one allgather contribution slot, in bytes (fp32-derived, like
the allreduce caps). Sized for the logits gather: a vocab/4 fp16 shard of
gemma4's 262k vocab is 128 KiB; larger payloads are chunked into a chain of
slot-capacity gathers by `qshmem_allgather`."""

comptime QSHMEM_ALLGATHER_MAX_ELEMS: Int = Int(
    QSHMEM_ALLGATHER_MAX_BYTES
) // size_of[Float32]()
"""Max elements per rank for the qshmem allgather path."""

comptime _AG_SLOTS_OFFSET: UInt64 = 128
"""Slot base in the allgather DATA buffer (header pad + HVX alignment, as in
`_AR_SLOTS_OFFSET`)."""

comptime _AG_DATA_BUF_BYTES: UInt64 = _AG_SLOTS_OFFSET + UInt64(
    _QSHMEM_AR_MAX_RANKS
) * QSHMEM_ALLGATHER_MAX_BYTES
"""Total per-rank allgather DATA buffer: header pad + one slot per rank."""

comptime _AG_SIGNAL_READY_BASE: Int = 5 * _QSHMEM_AR_MAX_RANKS
comptime _AG_SIGNAL_DONE_BASE: Int = 6 * _QSHMEM_AR_MAX_RANKS
"""Allgather signal slots, `[5*max_ranks, 7*max_ranks)` — private ranges for
the same reason as the 2-stage ones: this path keeps its own
device-maintained sequence counter."""

comptime _EP_DISPATCH_SIGNAL_READY_BASE: Int = 8 * _QSHMEM_AR_MAX_RANKS
comptime _EP_DISPATCH_SIGNAL_DONE_BASE: Int = 9 * _QSHMEM_AR_MAX_RANKS
comptime _EP_COMBINE_SIGNAL_READY_BASE: Int = 10 * _QSHMEM_AR_MAX_RANKS
comptime _EP_COMBINE_SIGNAL_DONE_BASE: Int = 11 * _QSHMEM_AR_MAX_RANKS
comptime _SP_AG_SIGNAL_READY_BASE: Int = 12 * _QSHMEM_AR_MAX_RANKS
comptime _SP_AG_SIGNAL_DONE_BASE: Int = 13 * _QSHMEM_AR_MAX_RANKS
comptime _SP_RS_SIGNAL_READY_BASE: Int = 14 * _QSHMEM_AR_MAX_RANKS
comptime _SP_RS_SIGNAL_DONE_BASE: Int = 15 * _QSHMEM_AR_MAX_RANKS
"""Expert- and sequence-parallel signal slots, `[8*max_ranks, 16*max_ranks)`.

The whole SIGNAL map, in `UInt32` words, each range `max_ranks` wide and
indexed by sender. Offsets at 16 ranks; at 8 ranks they halve:

      0  1-stage READY          128  EP dispatch READY
     16  1-stage DONE           144  EP dispatch DONE
     32  2-stage READY          160  EP combine READY
     48  2-stage READY2         176  EP combine DONE
     64  2-stage DONE           192  SP allgather READY
     80  allgather READY        208  SP allgather DONE
     96  allgather DONE         224  SP reduce-scatter READY
    112  2-stage ENTERED        240  SP reduce-scatter DONE
    256  layer 2-stage READY    272  layer 2-stage READY2
    288  layer 2-stage DONE     304  put ENTER

Words from 320 (aic100: 160) up to a level's 512 are free, except the SP
all-to-all's 384-415 (aic100: 192-207, `qshmem_sp.mojo`). Each EP/SP kernel
type has ranges of its own, for the reason the 2-stage slots give. The
dispatch and the SP collectives keep their sequence counters in the `ep_data`
or `sp_data` header; the combine signals with the sequence of the dispatch it
undoes, so on the dispatch's words its signals would pass for that
dispatch's."""

comptime _LAYER_AR2_SIGNAL_READY_BASE: Int = 16 * _QSHMEM_AR_MAX_RANKS
comptime _LAYER_AR2_SIGNAL_READY2_BASE: Int = 17 * _QSHMEM_AR_MAX_RANKS
comptime _LAYER_AR2_SIGNAL_DONE_BASE: Int = 18 * _QSHMEM_AR_MAX_RANKS
"""Signal slots of the in-kernel 2-stage all-reduce of the GLM-5.3 prefill
layers (`glm53.layer_common.prefill_allreduce_phase`), which runs in the
2-stage DATA buffer and keeps its own sequence counter there, in header word
`_AR_LAYER_AR2_SEQ_WORD`."""

comptime _AR_SIGNAL_ENTER_BASE: Int = 19 * _QSHMEM_AR_MAX_RANKS
"""Signal slots of `qshmem_allreduce_put_body`'s entry round. They take the
1-stage sequence, which the put body shares with the pull kernel."""

comptime _AR_LAYER_AR2_SEQ_WORD: Int = 6
"""2-stage DATA header word that holds the call counter of
`prefill_allreduce_phase`. It sits in the zeroed padding before the raw slot,
which no other path uses."""

comptime SINGLE_THREAD_MASK: UInt32 = 0x01

comptime _AR_NUM_COMPUTE_THREADS: Int = num_hvx_threads()
"""HVX compute threads the payload-proportional phases are split across."""

comptime HVX_THREAD_MASK: UInt32 = UInt32((1 << _AR_NUM_COMPUTE_THREADS) - 1)
"""Dispatch mask selecting exactly the HVX compute threads.

Deliberately excludes the HMX/DMA thread (`0x1F` would include it): it has no
work here and `sync_hvx_threads` must not be called by it, so leaving it out
keeps the barrier's participants exactly the set of threads that reach it.
"""


@inline(.always)
def _ar_worker_span(
    nelems: Int, worker_id: Int, n_workers: Int
) -> Tuple[Int, Int]:
    """This worker's `(start, count)` slice of `nelems`.

    A worker is one HVX thread on one core, so a payload-proportional phase
    spreads over `DRAGONFLY_NUM_CORES * _AR_NUM_COMPUTE_THREADS` of them. Slices
    are contiguous and `HVX_LANES`-aligned, so no two workers share a vector.
    Trailing workers may get a short or empty slice and must still take every
    barrier.
    """
    var per = (
        (ceildiv(nelems, n_workers) + HVX_LANES - 1) // HVX_LANES * HVX_LANES
    )
    var start = worker_id * per
    if start >= nelems:
        return (nelems, 0)
    var remaining = nelems - start
    return (start, per if remaining > per else remaining)


@inline(.always)
def _ar_thread_span(nelems: Int, thread_id: Int) -> Tuple[Int, Int]:
    """This thread's `(start, count)` slice of `nelems`.

    Slices are contiguous and `HVX_LANES`-aligned so every thread's vector
    accesses stay aligned and no two threads write the same vector. Trailing
    threads may get a short or empty slice; callers must still take every
    barrier, since a thread that returned early would hang the rest.
    """
    var per = (
        (ceildiv(nelems, _AR_NUM_COMPUTE_THREADS) + HVX_LANES - 1)
        // HVX_LANES
        * HVX_LANES
    )
    var start = thread_id * per
    if start >= nelems:
        return (nelems, 0)
    var remaining = nelems - start
    return (start, per if remaining > per else remaining)


# ===-----------------------------------------------------------------------===#
# Host-side launch helpers
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _ar_desc(
    buf: QAicBuf, offset: UInt64, length: UInt64, residency: UInt32
) -> QAicBufferDescriptor:
    """One explicit-dispatch buffer descriptor.

    Every caller passes `QAIC_DEV_BUF_RESIDENT_CMD_BUF`, the symmetric qshmem
    regions included: a region's mapping is released when its command buffer
    completes rather than held for the life of the process. The mapping rule
    and address mode are the same everywhere.
    """
    return QAicBufferDescriptor(
        buf,
        offset,
        length,
        residency,
        QAIC_DEV_BUF_AUTO_MAP,
        QAIC_DEV_BUF_ADDR_MODE_HSV32,
    )


@inline(.always)
def _ar_require_ranks[name: StaticString](num_devices: Int) raises:
    """Rejects a rank count past `_QSHMEM_AR_MAX_RANKS`.

    Past the cap, ranks index beyond the per-rank arrays and their SIGNAL
    ranges overlap the next range, which hangs rather than fails.
    Deliberately a runtime raise rather than a `comptime assert`, which would
    reject the *instantiation* of a rank count even where the path is never
    called.
    """
    # The graph ops check rank counts against the QCCL cap, then route here.
    comptime assert (
        _QSHMEM_AR_MAX_RANKS >= _QCCL_MAX_RANKS
    ), "qshmem rank cap must cover every rank count QCCL accepts"
    if num_devices > _QSHMEM_AR_MAX_RANKS:
        raise Error(
            name,
            " supports at most ",
            _QSHMEM_AR_MAX_RANKS,
            " ranks, got ",
            num_devices,
        )


@inline(.always)
def _ar_require_pow2[name: StaticString](num_devices: Int) raises:
    """Rejects a rank count past the cap or not a power of two.

    The allreduce and allgather paths take any rank count up to the cap
    (`_ar_require_ranks`). The expert- and sequence-parallel kernels and the
    m31 tails have only run at power-of-two counts, so they keep this check.
    """
    _ar_require_ranks[name](num_devices)
    if not num_devices.is_power_of_two():
        raise Error(
            name, " requires a power-of-two rank count, got ", num_devices
        )


@inline(.always)
def _ar_write_header_nbytes(
    ctx: DeviceContext, data_buf: QAicBuf, nbytes: UInt32
) raises:
    """Writes the payload byte count into header word 1 of a DATA buffer.

    Callers must have retired any kernel running against this header first --
    the write has no ordering against one. See the launchers' size-change
    branch for why that is the only time this fires.
    """
    var nbytes_host: List[UInt32] = [nbytes]
    qshmem_copy(
        ctx,
        data_buf,
        nbytes_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(4),
        QAIC_COPY_TO_DEVICE,
        offset=UInt64(4),
    )


def _ar_drain(
    ctx: DeviceContext,
    site: StaticString,
    rank: Int,
    nbytes: UInt32,
    drains: MutPointer[UInt32, MutAnyOrigin],
) raises:
    """Drains `ctx` for a qshmem launcher and counts it against `rank`; with
    `DRAGONFLY_QSHMEM_DRAIN_TRACE=1` each drain prints the running total.
    """
    ctx.synchronize()
    drains[] += 1
    if getenv("DRAGONFLY_QSHMEM_DRAIN_TRACE") == "1":
        print(
            "[dragonfly-qshmem-drain] site=",
            site,
            " rank=",
            rank,
            " nbytes=",
            nbytes,
            " total=",
            drains[],
            sep="",
        )


@inline(.always)
def _ar_sync_header_nbytes(
    ctx: DeviceContext,
    data_buf: QAicBuf,
    cached: MutPointer[UInt32, MutAnyOrigin],
    nbytes: UInt32,
    already_drained: Bool,
    site: StaticString,
    rank: Int,
    drains: MutPointer[UInt32, MutAnyOrigin],
) raises:
    """Brings header word 1 up to date for this call's payload size.

    Steady state writes nothing: only a size CHANGE touches the header, and
    only under a drain, so the write cannot land beneath a still-running
    kernel. `already_drained` skips a redundant drain when the caller has
    just done one.
    """
    if cached[] == nbytes:
        return
    if not already_drained:
        _ar_drain(ctx, site, rank, nbytes, drains)
    _ar_write_header_nbytes(ctx, data_buf, nbytes)
    cached[] = nbytes


# ===-----------------------------------------------------------------------===#
# Retry wrappers
# ===-----------------------------------------------------------------------===#
#
# `qshmem_signal_op`/`qshmem_wait_until`/`qshmem_uint_get` return a status,
# and the vendor API defines `QSHMEM_ERROR_AGAIN` as distinct from success --
# its own documented "transient, try again" signal. The kernel below has no
# use for any other error code (nothing it could do about one), but silently
# treating an `AGAIN` as success would drop a signal, or skip a get, and
# since `qshmem_wait_until` has no timeout, a peer waiting on that dropped
# signal blocks forever. Retry until the call reports something other than
# `AGAIN`.


@inline(.always)
def _qshmem_signal_retry(
    sig_addr: MutPointer[UInt32, MutAnyOrigin],
    value: UInt32,
    op: UInt32,
    pe: Int32,
):
    while qshmem_signal_op(sig_addr, value, op, pe) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _qshmem_wait_until_retry(
    sig_addr: MutPointer[UInt32, MutAnyOrigin],
    cmp: UInt32,
    value: UInt32,
):
    while qshmem_wait_until(sig_addr, cmp, value) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _qshmem_uint_get_retry(
    dest: MutPointer[UInt32, MutAnyOrigin],
    source: MutPointer[UInt32, MutAnyOrigin],
    nelems: UInt32,
    pe: Int32,
):
    while qshmem_uint_get(dest, source, nelems, pe) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _qshmem_put_nbi_retry(
    dest: MutPointer[UInt8, MutAnyOrigin],
    source: MutPointer[UInt8, MutAnyOrigin],
    nbytes: UInt32,
    pe: Int32,
):
    while qshmem_put_mem_nbi(dest, source, nbytes, pe) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _qshmem_get_nbi_retry(
    dest: MutPointer[UInt8, MutAnyOrigin],
    source: MutPointer[UInt8, MutAnyOrigin],
    nbytes: UInt32,
    pe: Int32,
):
    while qshmem_get_mem_nbi(dest, source, nbytes, pe) == QSHMEM_ERROR_AGAIN:
        pass


# ===-----------------------------------------------------------------------===#
# NSP0 kernel
# ===-----------------------------------------------------------------------===#
#
# Both loops below run `HVX_LANES` elements per iteration with a scalar tail.
# The width is not a marginal tuning choice: every access here lands in
# peer-visible qshmem DATA memory, where the per-access cost dwarfs the element
# count, so a scalar version of the reduce costs far more than the vector one,
# not only the 64x the lane count would suggest. The tails are scalar rather
# than masked because they run at most `HVX_LANES - 1` elements, which is not
# worth the masking machinery.


@inline(.always)
def _ar_copy[
    dtype: DType
](
    dest: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    nelems: Int,
):
    """Copies `nelems` elements of `src` into `dest`."""
    var vec_elems = (nelems // HVX_LANES) * HVX_LANES
    for i in range(0, vec_elems, HVX_LANES):
        dest.unsafe_store[HVX_LANES](i, src.unsafe_load[HVX_LANES](i))
    for i in range(vec_elems, nelems):
        dest.unsafe_offset(i)[] = src.unsafe_offset(i)[]


@inline(.always)
def _ar_reduce_slots[
    dtype: DType
](
    slots: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    slot_elems: Int,
    n_pes: Int,
    nelems: Int,
):
    """Sums the first `nelems` elements of all `n_pes` slots into `output`.

    Accumulates in fp32 while the slots stay in `dtype`: each load widens in
    register, the sum runs there, and the result narrows once on the store. So
    the accumulator is as wide as a separate fp32 staging buffer would make it,
    without the buffer, without the two memory passes that would fill and drain
    it, and with peers transferring `dtype` rather than double the bytes.

    Slot 0 seeds the accumulator and slots 1.. fold in, independent of this
    rank's own index -- every slot is populated by the time this runs, this
    rank's by `_ar_copy` and the rest by their gets.

    Element-major with the slot walk innermost, so each element costs one store
    rather than `n_pes` read-modify-writes of `output`.
    """
    var vec_elems = (nelems // HVX_LANES) * HVX_LANES
    for i in range(0, vec_elems, HVX_LANES):
        var acc = slots.unsafe_load[HVX_LANES](i).cast[DType.float32]()
        for p in range(1, n_pes):
            acc += slots.unsafe_load[HVX_LANES](p * slot_elems + i).cast[
                DType.float32
            ]()
        output.unsafe_store[HVX_LANES](i, acc.cast[dtype]())

    for i in range(vec_elems, nelems):
        var acc = slots.unsafe_offset(i)[].cast[DType.float32]()
        for p in range(1, n_pes):
            acc += slots.unsafe_offset(p * slot_elems + i)[].cast[
                DType.float32
            ]()
        output.unsafe_offset(i)[] = acc.cast[dtype]()


@inline(.always)
def _ar2_part_elems(nelems: Int, n_pes: Int) -> Int:
    """Elements per partition: `ceil(nelems / n_pes)` rounded up to
    `HVX_LANES`, so every partition base stays vector-aligned."""
    return align_up(ceildiv(nelems, n_pes), HVX_LANES)


def qshmem_2stage_slice(nelems: Int, n_pes: Int, pe: Int) -> Tuple[Int, Int]:
    """Start and element count of rank `pe`'s partition of an `nelems`-element
    2-stage payload; the count is zero for a rank past the end."""
    var part_elems = _ar2_part_elems(nelems, n_pes)
    return (pe * part_elems, _ar2_part_count(pe, nelems, part_elems))


@inline(.always)
def _ar2_part_count(p: Int, nelems: Int, part_elems: Int) -> Int:
    """Element count of rank `p`'s partition: `part_elems` for interior
    ranks, the remainder for the last non-empty one, zero past the end."""
    var start = p * part_elems
    if start >= nelems:
        return 0
    var remaining = nelems - start
    return part_elems if remaining > part_elems else remaining


@inline(.always)
def _ar2_reduce_partition[
    dtype: DType
](
    raw_part: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    landings: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    part_stride: Int,
    n_pes: Int,
    pe: Int,
    out_part: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    nelems: Int,
):
    """Sums this rank's partition across all ranks into `out_part`.

    `raw_part` is this rank's own contribution for the partition; peer `p`'s
    share sits in landing slot `p` (`landings + p * part_stride`). Same
    fp32-in-register accumulation as `_ar_reduce_slots`. `out_part` may alias
    landing slot `pe` — that slot is never read (this rank pulls no partition
    from itself), and every other slot is stride-disjoint from it.
    """
    var vec_elems = (nelems // HVX_LANES) * HVX_LANES
    for i in range(0, vec_elems, HVX_LANES):
        var acc = raw_part.unsafe_load[HVX_LANES](i).cast[DType.float32]()
        for p in range(n_pes):
            if p == pe:
                continue
            acc += landings.unsafe_load[HVX_LANES](p * part_stride + i).cast[
                DType.float32
            ]()
        out_part.unsafe_store[HVX_LANES](i, acc.cast[dtype]())

    for i in range(vec_elems, nelems):
        var acc = raw_part.unsafe_offset(i)[].cast[DType.float32]()
        for p in range(n_pes):
            if p == pe:
                continue
            acc += landings.unsafe_offset(p * part_stride + i)[].cast[
                DType.float32
            ]()
        out_part.unsafe_offset(i)[] = acc.cast[dtype]()


@inline(.never)
def qshmem_allreduce_1stage_kernel[
    dtype: DType, push: Bool = False, level: Int = 0
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signal_slot: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`qshmem_allreduce_1stage_body`, or `qshmem_allreduce_put_body` with
    `push`, over the payload size the host wrote into header word 1; see
    there."""
    var signals = signal_slot.unsafe_offset(level * _AR_SIGNAL_LEVEL_WORDS)
    var header = data.unsafe_bitcast[UInt32]()
    comptime if push:
        qshmem_allreduce_put_body[dtype](
            input, output, data, tcm, signals, UInt32(header.unsafe_offset(1)[])
        )
    else:
        qshmem_allreduce_1stage_body[dtype](
            input, output, data, tcm, signals, UInt32(header.unsafe_offset(1)[])
        )


@inline(.always)
def qshmem_allreduce_1stage_body[
    dtype: DType
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    nbytes: UInt32,
):
    """Reduces across all ranks with a full mesh of gets on NSP0.

    `nbytes` is this call's payload size. The stand-alone kernel takes it
    from header word 1, which the host rewrites only under a drain when the
    size changes; a fused kernel whose collective sits between phases passes
    it as a launch argument instead, so collectives of different sizes can
    share one rank state within a single graph (the attention composite's
    `[rows, hidden]` and the MoE layer's `[rows, 2 * hidden]`) with no host
    write per call.

    Every rank copies its contribution into its own slot of the DATA buffer,
    pulls each peer's slot into the matching local slot, then sums all `n_pes`
    slots into `output`. One round of `n_pes - 1` gets, and the slots hold
    `dtype` -- accumulation widens to fp32 in register (see
    `_ar_reduce_slots`), so nothing on the wire or in memory is fp32.

    `data[0..12)` is the header: word 0 a persistent call counter this kernel
    increments on entry (device-maintained; the host zeroes it once at init),
    word 1 the byte count (host-written only when the payload size changes),
    word 2 the progress marker; the
    slots start at `_AR_SLOTS_OFFSET` (see the module docstring for why the
    header rides in DATA). `input`/`output` already point at this call's
    element range -- the dispatching `QAicBufferDescriptor`'s offset
    positions them, so no further pointer arithmetic is needed here.
    """

    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()
    var phase = data.unsafe_offset(_AR_PHASE_ACC_OFFSET).unsafe_bitcast[
        UInt64
    ]()
    var t_entry: UInt64 = 0
    comptime if AR_PHASE_PROFILE:
        t_entry = read_cycle_counter()

    # The call sequence number is maintained ON DEVICE: header word 0 is a
    # persistent counter this kernel increments on entry (NSP0 is its only
    # writer; the host zeroes it once at state init and never touches it
    # again). Devices execute their kernels in queue order, so the Nth
    # collective on every rank derives the same seq with no host-written
    # epoch, no host header DMA per call, and no host-side never-overlap
    # requirement — the same self-clocking scheme as the GPU barrier's
    # counters. The element count (word 1) is host-written but only when the
    # payload size CHANGES, under a full drain — steady-state calls involve
    # no host writes at all.
    var thread_id = Int(npu_thread_idx())

    var nelems = Int(nbytes) // size_of[dtype]()
    var seq: UInt32 = 0

    # Thread 0 owns the header and the entire qshmem handshake: the sequence
    # counter needs a single writer and the device APIs are NSP0's. The other
    # HVX threads are here for the two payload-proportional phases, staging
    # and the reduce. The reduce is why this path degrades with payload: a
    # full mesh sums `n_pes` slots over every element, so it runs on every
    # HVX thread rather than one.
    if thread_id == 0:
        seq = header[] + 1
        header[] = seq
        # `qshmem_my_pe` / `qshmem_n_pes` answer for the qshmem command, which
        # is thread 0's alone here, so it publishes both through the header
        # padding rather than three more threads calling into qshmem metadata
        # concurrently. The 2-stage kernel does the same.
        header.unsafe_offset(_AR_HEADER_PE_WORD)[] = UInt32(qshmem_my_pe())
        header.unsafe_offset(_AR_HEADER_NPES_WORD)[] = UInt32(qshmem_n_pes())
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER

    # Slot `p` holds rank `p`'s contribution, at the same offset on every rank
    # (see `_AR_DATA_BUF_BYTES`). `input` is an op tensor buffer rather than a
    # `qshmem_malloc` region, so peers cannot pull from it -- which is why this
    # rank's own contribution is copied into slot `pe` instead of the slot
    # simply aliasing `input`.
    sync_hvx_threads(UInt32(thread_id))

    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])

    var slot_elems = Int(_AR_SLOT_BYTES) // size_of[dtype]()
    # Slots live in VTCM rather than the DATA buffer: the staged
    # contribution, every peer's landing and the reduce's reads all hit this
    # array, and gets write into it directly.
    var slots = tcm.unsafe_bitcast[Scalar[dtype]]()

    var stage_start, stage_count = _ar_thread_span(nelems, thread_id)
    _ar_copy(
        slots.unsafe_offset(pe * slot_elems + stage_start),
        input.unsafe_offset(stage_start),
        stage_count,
    )
    # Every thread's slice must land before any peer is told it may pull.
    sync_hvx_threads(UInt32(thread_id))

    var t_staged: UInt64 = 0
    var t_published: UInt64 = 0
    var t_barrier: UInt64 = 0
    var t_gets: UInt64 = 0
    var t_done: UInt64 = 0
    comptime if AR_PHASE_PROFILE:
        t_staged = read_cycle_counter()

    if thread_id == 0:
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED

    # `qshmem_get_mem`'s untyped byte-based get is documented as unverified on
    # real hardware (`qshmem_device.mojo`); the typed word-granularity get is
    # the one exercised by the proven 2-PE handshake
    # (`test_qshmem_basic.mojo`). Two `dtype` elements pack into one `UInt32`,
    # so an odd element count rounds up and pulls one element of slot padding
    # -- harmless, and `_AR_SLOT_BYTES`'s over-provisioning guarantees the
    # padding is there to pull.
    var nwords = UInt32((nelems * size_of[dtype]() + 3) // 4)

    # Publish READY to every peer before waiting on any of them. Interleaving
    # the two would deadlock the moment two ranks picked different peers to
    # wait on first.
    if thread_id == 0:
        for p in range(n_pes):
            if p == pe:
                continue
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_AR_SIGNAL_READY_BASE + pe),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

        comptime if AR_PHASE_PROFILE:
            t_published = read_cycle_counter()

        # ENTRY BARRIER: collect EVERY peer's READY before starting ANY get.
        # With async launches, consecutive collectives overlap across ranks (a
        # fast rank enters call N+1 while a slow rank finishes call N); the
        # transfer machinery does not tolerate transfers from two collectives in
        # flight at once (see the co-queue case in test_qshmem_collectives_4pe.mojo:
        # gets stall mid-flight and signal deliveries starve). Waiting for all
        # arrivals up front means no rank's call-N+1 gets can start until every
        # rank has fully retired call N — the `_multi_gpu_barrier is_start`
        # analog, enforced on device with no host involvement.
        for p in range(n_pes):
            if p == pe:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _AR_SIGNAL_READY_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )

        comptime if AR_PHASE_PROFILE:
            t_barrier = read_cycle_counter()

        # Every get but the last is issued without waiting, so the transfers
        # queue back to back. The queue completes in order, so the last peer's
        # blocking get completes them all, and DONE goes out only after that.
        var final_peer = n_pes - 1 if pe != n_pes - 1 else n_pes - 2
        for p in range(n_pes):
            if p == pe:
                continue

            # Symmetric offsets: peer `p`'s own slot sits at the same offset in its
            # DATA region as the slot this rank lands it in locally, so one locally
            # computed address serves as both source and destination.
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            var slot = slots.unsafe_offset(p * slot_elems).unsafe_bitcast[
                UInt32
            ]()
            if p == final_peer:
                _qshmem_uint_get_retry(
                    slot.as_unsafe_any_origin(),
                    slot.as_unsafe_any_origin(),
                    nwords,
                    Int32(p),
                )
            else:
                _qshmem_get_nbi_retry(
                    slot.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                    slot.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                    nwords * 4,
                    Int32(p),
                )

        for p in range(n_pes):
            if p == pe:
                continue
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_AR_SIGNAL_DONE_BASE + pe),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

        comptime if AR_PHASE_PROFILE:
            t_gets = read_cycle_counter()

        # A returned `qshmem_uint_get` confirms only that *this* rank finished
        # reading its peers; it says nothing about whether the peers have finished
        # reading this rank. Exiting the kernel with a peer's inbound get still in
        # flight against this rank's slot strands that get, so every peer's DONE is
        # collected before returning. Collecting in a loop separate from the sends
        # keeps the shared ascending peer order from closing a cycle.
        for p in range(n_pes):
            if p == pe:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _AR_SIGNAL_DONE_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
        comptime if AR_PHASE_PROFILE:
            t_done = read_cycle_counter()
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE

    # Every peer's slot has landed; all threads share the reduce.
    sync_hvx_threads(UInt32(thread_id))

    var red_start, red_count = _ar_thread_span(nelems, thread_id)
    if red_count > 0:
        _ar_reduce_slots(
            slots.unsafe_offset(red_start),
            output.unsafe_offset(red_start),
            slot_elems,
            n_pes,
            red_count,
        )

    if thread_id == 0:
        comptime if AR_PHASE_PROFILE:
            # One accumulation point, every span from this call's own
            # timestamps: accumulating a difference of running totals instead
            # would mix this call's delta with every prior call's.
            phase.unsafe_offset(_AR_PHASE_STAGE)[] += t_staged - t_entry
            phase.unsafe_offset(_AR_PHASE_PUBLISH)[] += t_published - t_staged
            phase.unsafe_offset(_AR_PHASE_BARRIER)[] += t_barrier - t_published
            phase.unsafe_offset(_AR_PHASE_GETS)[] += t_gets - t_barrier
            phase.unsafe_offset(_AR_PHASE_WAIT_DONE)[] += t_done - t_gets
            phase.unsafe_offset(_AR_PHASE_REDUCE)[] += (
                read_cycle_counter() - t_done
            )
            phase.unsafe_offset(_AR_PHASE_CALLS)[] += 1
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_WROTE_OUTPUT
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


@inline(.always)
def _ar_put_peer(pe: Int, i: Int, n_pes: Int) -> Int:
    """The `i`-th peer (`1 <= i < n_pes`) that rank `pe` serves in the put
    allreduce: `(pe + i) % n_pes`, so the `i`-th transfer of every rank goes to
    a distinct target. `i` over `[1, n_pes)` visits every peer but `pe` once."""
    var p = pe + i
    return p - n_pes if p >= n_pes else p


@inline(.always)
def _ar_put_prologue[
    dtype: DType, entry_round: Bool
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    nelems: Int,
) -> Tuple[UInt32, Int, Int, Pointer[Scalar[dtype], MutUnsafeAnyOrigin]]:
    """Shared start of the put all-reduces: header, optional ENTER signals
    (sent before staging so the round trip overlaps it), `input` staged into
    this rank's VTCM slot. Returns `(seq, pe, n_pes, landings)`."""
    var header = data.unsafe_bitcast[UInt32]()
    var thread_id = Int(npu_thread_idx())
    if thread_id == 0:
        header[] = header[] + 1
        header.unsafe_offset(_AR_HEADER_PE_WORD)[] = UInt32(qshmem_my_pe())
        header.unsafe_offset(_AR_HEADER_NPES_WORD)[] = UInt32(qshmem_n_pes())
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER
        comptime if entry_round:
            var entry_pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
            var entry_n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])
            for i in range(1, entry_n_pes):
                _qshmem_signal_retry(
                    signals.as_unsafe_any_origin().unsafe_offset(
                        _AR_SIGNAL_ENTER_BASE + entry_pe
                    ),
                    header[],
                    QSHMEM_SIGNAL_SET,
                    Int32(_ar_put_peer(entry_pe, i, entry_n_pes)),
                )
    sync_hvx_threads(UInt32(thread_id))

    var seq = header[]
    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])
    var slot_elems = Int(_AR_SLOT_BYTES) // size_of[dtype]()
    var slots = tcm.unsafe_bitcast[Scalar[dtype]]()
    var landings = data.unsafe_offset(
        Int(_AR_SLOTS_OFFSET) + Int(seq & 1) * Int(_AR_SLOT_BYTES // 2)
    ).unsafe_bitcast[Scalar[dtype]]()

    var start, count = _ar_thread_span(nelems, thread_id)
    _ar_copy(
        slots.unsafe_offset(pe * slot_elems + start),
        input.unsafe_offset(start),
        count,
    )
    sync_hvx_threads(UInt32(thread_id))
    return (seq, pe, n_pes, landings)


@inline(.always)
def _ar_wait_entered[
    entry_round: Bool
](
    header: Pointer[UInt32, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    pe: Int,
    n_pes: Int,
    seq: UInt32,
):
    """Thread 0: marks the slot published, then with `entry_round` waits for
    every peer's ENTER (a put before the peer attached the region faults)."""
    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED
    comptime if entry_round:
        for i in range(1, n_pes):
            var p = _ar_put_peer(pe, i, n_pes)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_ENTERED_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _AR_SIGNAL_ENTER_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )


def qshmem_allreduce_put_body[
    dtype: DType, entry_round: Bool = False, local_reduce: Bool = True
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    nbytes: UInt32,
):
    """`qshmem_allreduce_1stage_body` with each contribution pushed to the
    peers rather than pulled from them.

    Every rank puts its staged slot into each peer's DATA buffer, then
    signals READY. A put into a peer's DATA is safe only once a command on
    that peer has attached the region since the peer's last device-to-device
    copy (a pipeline stage hand-off): one that lands earlier faults the
    device. Gets do not have this problem, since every get follows the
    peer's READY. A caller that cannot rule it out, the first collective of
    a launch that may follow such a copy, passes `entry_round`: every rank
    then signals ENTER to its peers and waits for theirs before its puts. A
    put completes locally only: its bytes can still be on
    the way to the peer when a later signal arrives there. So before READY
    each rank reads back the last word it put to each peer; a get from a
    peer is ordered behind the puts to it and returns once the word is
    here, so a peer's READY means its contribution has landed. There is no
    DONE round: nothing reads this rank's memory after it has sent READY.

    The landing slots sit in DATA, not VTCM, because a put can arrive
    before this rank reaches the collective, while its VTCM still holds
    another phase's buffers. They alternate between two halves by call
    parity: a peer puts call `seq + 2` into the half this rank reads for
    `seq` only after this rank's READY for `seq + 1`, which follows its
    reduce for `seq` (with `local_reduce=False`, the caller's barrier after
    `qshmem_allreduce_reduce_slice`). The reduce copies each landing into its
    VTCM slot first, since DDR loads inside the reduce loop do not pipeline.

    Takes the same arguments as `qshmem_allreduce_1stage_body` and shares
    its header, READY signals and fp32 accumulation, so the output is the
    same; `nbytes` must fit in half a slot. `local_reduce=False` returns after
    the READY wait; the caller sums with `qshmem_allreduce_reduce_slice`.
    """
    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()
    var phase = data.unsafe_offset(_AR_PHASE_ACC_OFFSET).unsafe_bitcast[
        UInt64
    ]()
    var t_entry: UInt64 = 0
    comptime if AR_PHASE_PROFILE:
        t_entry = read_cycle_counter()
    var thread_id = Int(npu_thread_idx())
    var nelems = Int(nbytes) // size_of[dtype]()
    debug_assert(
        UInt64(nbytes) <= _AR_SLOT_BYTES // 2,
        "a put allreduce's payload must fit in half a slot",
    )

    var seq, pe, n_pes, landings = _ar_put_prologue[dtype, entry_round](
        input, data, tcm, signals, nelems
    )
    var slot_elems = Int(_AR_SLOT_BYTES) // size_of[dtype]()
    var slots = tcm.unsafe_bitcast[Scalar[dtype]]()
    var start, count = _ar_thread_span(nelems, thread_id)

    var t_staged: UInt64 = 0
    var t_published: UInt64 = 0
    var t_barrier: UInt64 = 0
    comptime if AR_PHASE_PROFILE:
        t_staged = read_cycle_counter()

    if thread_id == 0:
        _ar_wait_entered[entry_round](header, signals, pe, n_pes, seq)
        var own = slots.unsafe_offset(pe * slot_elems).unsafe_bitcast[UInt8]()
        var dest = landings.unsafe_offset(pe * slot_elems).unsafe_bitcast[
            UInt8
        ]()
        # Peer `i` of each loop is `_ar_put_peer(pe, i, n_pes)`, which skips
        # `pe` itself. The waits need no particular order, since every put
        # and READY goes out before the first wait.
        for i in range(1, n_pes):
            var p = _ar_put_peer(pe, i, n_pes)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            _qshmem_put_nbi_retry(
                dest.as_unsafe_any_origin(),
                own.as_unsafe_any_origin(),
                nbytes,
                Int32(p),
            )
        # Each read-back lands in peer `p`'s VTCM slot, which the reduce
        # overwrites from the landing. The queue completes in order, so the
        # last peer's blocking get also completes every transfer before it.
        var tail = dest.unsafe_offset((Int(nbytes) - 1) // 4 * 4)
        var last = n_pes - 1 if pe != n_pes - 1 else n_pes - 2
        for p in range(n_pes):
            if p == pe:
                continue
            var scratch = slots.unsafe_offset(p * slot_elems)
            if p == last:
                _qshmem_uint_get_retry(
                    scratch.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                    tail.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                    1,
                    Int32(p),
                )
            else:
                _qshmem_get_nbi_retry(
                    scratch.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                    tail.as_unsafe_any_origin(),
                    4,
                    Int32(p),
                )
        for i in range(1, n_pes):
            var p = _ar_put_peer(pe, i, n_pes)
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_AR_SIGNAL_READY_BASE + pe),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

        comptime if AR_PHASE_PROFILE:
            t_published = read_cycle_counter()

        for i in range(1, n_pes):
            var p = _ar_put_peer(pe, i, n_pes)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _AR_SIGNAL_READY_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
        comptime if AR_PHASE_PROFILE:
            t_barrier = read_cycle_counter()
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE
    sync_hvx_threads(UInt32(thread_id))

    comptime if not local_reduce:
        # The header words the slice reduce reads on other cores must be in
        # DDR before the cross-core barrier that follows the caller's return.
        if thread_id == 0:
            _syncht()
        return

    for p in range(n_pes):
        if p != pe:
            _ar_copy(
                slots.unsafe_offset(p * slot_elems + start),
                landings.unsafe_offset(p * slot_elems + start),
                count,
            )
    if count > 0:
        _ar_reduce_slots(
            slots.unsafe_offset(start),
            output.unsafe_offset(start),
            slot_elems,
            n_pes,
            count,
        )

    if thread_id == 0:
        comptime if AR_PHASE_PROFILE:
            phase.unsafe_offset(_AR_PHASE_STAGE)[] += t_staged - t_entry
            phase.unsafe_offset(_AR_PHASE_PUBLISH)[] += t_published - t_staged
            phase.unsafe_offset(_AR_PHASE_BARRIER)[] += t_barrier - t_published
            phase.unsafe_offset(_AR_PHASE_REDUCE)[] += (
                read_cycle_counter() - t_barrier
            )
            phase.unsafe_offset(_AR_PHASE_CALLS)[] += 1
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


comptime _AR_SLICE_BLOCK_ELEMS: Int = 2048
"""Elements one worker reduces per round: its VTCM scratch holds one such
block of every rank's slot (64 KB at 16 ranks and fp16)."""


@inline(.never)
def qshmem_allreduce_reduce_slice[
    dtype: DType
](
    partial: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    nbytes: UInt32,
):
    """Sums the landed slots into `partial` on every core and HVX thread,
    between barriers after `qshmem_allreduce_put_body[local_reduce=False]`.
    `partial` is its `input`; `tcm` is its `tcm` (>= 256 KB per core)."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _AR_NUM_COMPUTE_THREADS:
        return
    var header = data.unsafe_bitcast[UInt32]()
    var seq = header[]
    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])
    var nelems = Int(nbytes) // size_of[dtype]()
    var slot_elems = Int(_AR_SLOT_BYTES) // size_of[dtype]()
    var landings = data.unsafe_offset(
        Int(_AR_SLOTS_OFFSET) + Int(seq & 1) * Int(_AR_SLOT_BYTES // 2)
    ).unsafe_bitcast[Scalar[dtype]]()
    debug_assert(
        n_pes >= 2 and n_pes <= _QSHMEM_AR_MAX_RANKS,
        "the slice reduce needs 2 to _QSHMEM_AR_MAX_RANKS ranks",
    )
    debug_assert(
        UInt64(nbytes) <= _AR_SLOT_BYTES // 2,
        "a put allreduce's payload must fit in half a slot",
    )
    comptime block = _AR_SLICE_BLOCK_ELEMS
    comptime scratch_bytes = _QSHMEM_AR_MAX_RANKS * block * size_of[dtype]()
    comptime assert (
        _AR_NUM_COMPUTE_THREADS * scratch_bytes
        <= _QSHMEM_AR_MAX_RANKS * Int(_AR_SLOT_BYTES)
    ), "the slice reduce's scratch reaches past the all-reduce `tcm` region"
    var scratch = (
        tcm.unsafe_offset(thread_id * scratch_bytes)
        .unsafe_bitcast[Scalar[dtype]]()
        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
    )
    var worker = Int(npu_core_idx()) * _AR_NUM_COMPUTE_THREADS + thread_id
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var start, count = _ar_worker_span(nelems, worker, n_workers)
    for off in range(0, count, block):
        var n = min(block, count - off)
        var out = partial.unsafe_offset(start + off)
        for p in range(n_pes):
            if p == pe:
                _ar_copy(scratch.unsafe_offset(p * block), out, n)
            else:
                _ar_copy(
                    scratch.unsafe_offset(p * block),
                    landings.unsafe_offset(p * slot_elems + start + off),
                    n,
                )
        _ar_reduce_slots(scratch, out, block, n_pes, n)
    _syncht()


@inline(.always)
def _ar_rs_round[
    dtype: DType, scatter: Bool
](
    slots: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    landings: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    header: Pointer[UInt32, MutUnsafeAnyOrigin],
    pe: Int,
    n_pes: Int,
    slot_elems: Int,
    seq: UInt32,
    nelems: Int,
    part: Int,
    dest_off: Int,
    ready_base: Int,
):
    """One round of `qshmem_allreduce_rs_body` on thread 0: put, read back,
    signal `ready_base`, wait for the peers. `scatter` sends peer `p` its
    partition; else every peer gets this rank's sum, at `dest_off`."""
    var signals_any = signals.as_unsafe_any_origin()
    var own_slot = slots.unsafe_offset(pe * slot_elems)
    var dest = landings.unsafe_offset(pe * slot_elems + dest_off)
    for i in range(1, n_pes):
        var p = _ar_put_peer(pe, i, n_pes)
        var src_elems = 0
        var count = _ar2_part_count(pe, nelems, part)
        comptime if scatter:
            src_elems = p * part
            count = _ar2_part_count(p, nelems, part)
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
        if count > 0:
            _qshmem_put_nbi_retry(
                dest.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                own_slot.unsafe_offset(src_elems)
                .unsafe_bitcast[UInt8]()
                .as_unsafe_any_origin(),
                UInt32(count * size_of[dtype]()),
                Int32(p),
            )
    # The read-back of each peer's last landed word completes its puts; the
    # queue is in order, so the last peer's blocking get completes them all.
    var last = n_pes - 1 if pe != n_pes - 1 else n_pes - 2
    for p in range(n_pes):
        if p == pe:
            continue
        var count = _ar2_part_count(pe, nelems, part)
        comptime if scatter:
            count = _ar2_part_count(p, nelems, part)
        var tail = dest.unsafe_bitcast[UInt8]().unsafe_offset(
            max(count * size_of[dtype]() - 1, 0) // 4 * 4
        )
        var scratch = slots.unsafe_offset(p * slot_elems)
        if p == last:
            _qshmem_uint_get_retry(
                scratch.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                tail.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                1,
                Int32(p),
            )
        else:
            _qshmem_get_nbi_retry(
                scratch.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                tail.as_unsafe_any_origin(),
                4,
                Int32(p),
            )
    for i in range(1, n_pes):
        var p = _ar_put_peer(pe, i, n_pes)
        _qshmem_signal_retry(
            signals_any.unsafe_offset(ready_base + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)
    for i in range(1, n_pes):
        var p = _ar_put_peer(pe, i, n_pes)
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(ready_base + p).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )


def qshmem_allreduce_rs_body[
    dtype: DType, entry_round: Bool = False
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    nbytes: UInt32,
):
    """Puts each peer its partition, sums this rank's, and puts the sum to all.
    `output` gets this rank's partition (`qshmem_allreduce_rs_gather`'s
    `partial`); `entry_round` as in the put body. Needs `n_pes >= 2`."""
    var header = data.unsafe_bitcast[UInt32]()
    var thread_id = Int(npu_thread_idx())
    var nelems = Int(nbytes) // size_of[dtype]()
    debug_assert(
        UInt64(nbytes) <= _AR_SLOT_BYTES // 2,
        "a put allreduce's payload must fit in half a slot",
    )
    var seq, pe, n_pes, landings = _ar_put_prologue[dtype, entry_round](
        input, data, tcm, signals, nelems
    )
    var slot_elems = Int(_AR_SLOT_BYTES) // size_of[dtype]()
    var slots = tcm.unsafe_bitcast[Scalar[dtype]]()
    var part = _ar2_part_elems(nelems, n_pes)
    var pc = _ar2_part_count(pe, nelems, part)

    if thread_id == 0:
        _ar_wait_entered[entry_round](header, signals, pe, n_pes, seq)
        _ar_rs_round[dtype, True](
            slots,
            landings,
            signals,
            header,
            pe,
            n_pes,
            slot_elems,
            seq,
            nelems,
            part,
            0,
            _AR_SIGNAL_READY_BASE,
        )
    sync_hvx_threads(UInt32(thread_id))

    # Sum this rank's partition: peers' pieces copied into their VTCM slots
    # (DDR loads inside the sum loop do not pipeline), its own moved to the
    # head of its slot, and the result left there as round 2's source.
    var ts, tc = _ar_thread_span(pc, thread_id)
    if tc > 0:
        for p in range(n_pes):
            if p != pe:
                _ar_copy(
                    slots.unsafe_offset(p * slot_elems + ts),
                    landings.unsafe_offset(p * slot_elems + ts),
                    tc,
                )
            elif pe != 0:
                _ar_copy(
                    slots.unsafe_offset(pe * slot_elems + ts),
                    slots.unsafe_offset(pe * slot_elems + pe * part + ts),
                    tc,
                )
        _ar_reduce_slots(
            slots.unsafe_offset(ts),
            slots.unsafe_offset(pe * slot_elems + ts),
            slot_elems,
            n_pes,
            tc,
        )
        _ar_copy(
            output.unsafe_offset(pe * part + ts),
            slots.unsafe_offset(pe * slot_elems + ts),
            tc,
        )
    sync_hvx_threads(UInt32(thread_id))

    if thread_id == 0:
        _ar_rs_round[dtype, False](
            slots,
            landings,
            signals,
            header,
            pe,
            n_pes,
            slot_elems,
            seq,
            nelems,
            part,
            slot_elems // 4,
            _AR_SIGNAL_DONE_BASE,
        )
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE
    sync_hvx_threads(UInt32(thread_id))
    # The header words the gather reads on other cores, and this thread's
    # stores to `output`, must be in DDR before the caller's barrier.
    _syncht()


@inline(.never)
def qshmem_allreduce_rs_gather[
    dtype: DType
](
    partial: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    nbytes: UInt32,
):
    """Copies the other ranks' summed partitions into `partial` on every core
    and HVX thread; barrier before and after, since peers then reuse the
    landings. `partial` is `qshmem_allreduce_rs_body`'s `output`."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _AR_NUM_COMPUTE_THREADS:
        return
    var header = data.unsafe_bitcast[UInt32]()
    var seq = header[]
    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])
    var nelems = Int(nbytes) // size_of[dtype]()
    var slot_elems = Int(_AR_SLOT_BYTES) // size_of[dtype]()
    var landings = data.unsafe_offset(
        Int(_AR_SLOTS_OFFSET) + Int(seq & 1) * Int(_AR_SLOT_BYTES // 2)
    ).unsafe_bitcast[Scalar[dtype]]()
    var part = _ar2_part_elems(nelems, n_pes)
    var worker = Int(npu_core_idx()) * _AR_NUM_COMPUTE_THREADS + thread_id
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var start, count = _ar_worker_span(nelems, worker, n_workers)
    for k in range(n_pes):
        if k == pe:
            continue
        var lo = max(start, k * part)
        var hi = min(start + count, min((k + 1) * part, nelems))
        if hi > lo:
            _ar_copy(
                partial.unsafe_offset(lo),
                landings.unsafe_offset(
                    k * slot_elems + slot_elems // 4 + lo - k * part
                ),
                hi - lo,
            )
    _syncht()


def qshmem_allreduce_2stage_kernel[
    dtype: DType,
    slot_bytes: UInt64 = QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES,
    sig_off: Int = 0,
    level: Int = 0,
    mode: Int = _AR2_MODE_FULL,
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signal_slot: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Reduce-scatter + allgather allreduce for bandwidth-bound payloads.

    `slot_bytes` is the raw-slot capacity and `sig_off` shifts the signal
    words, for a caller-owned buffer (`_qshmem_ar2_big_for_rank`).

    Stage 1: every rank stages its contribution into the raw slot a PARTITION
    at a time, publishing partition `k` to peer `k` as soon as that one
    transfer lands, then pulls its OWN partition (`pe`'s 1/n_pes share) from
    every peer and reduces it into its reduced slot. Stage 2: every rank pulls
    each peer's reduced partition into the matching local slot and copies it
    out to `output`. Per rank the wire carries
    `2 x (n_pes - 1)/n_pes x payload` instead of the 1-stage mesh's
    `(n_pes - 1) x payload`, and each rank reduces 1/n_pes of the elements.

    The transfers dominate, so everything that is not a transfer is arranged
    to happen underneath one: staging is published partition by partition so a
    peer need not wait for a whole payload, partition `pe` is never staged at
    all since the local reduce is its only reader and takes it from `input`,
    each output copy is submitted as its partition becomes final, and both
    stages' pulls are rotated so the ranks start on different sources.

    Protocol invariants are inherited from the 1-stage kernel: the header's
    device-maintained call sequence, sender-indexed sequence-valued signals
    with CMP_GE waits, an entry barrier before any get, and the terminating
    mutual DONE. The barrier collects ENTERED rather than READY, which covers
    only one partition; a rank sends ENTERED on entry, so it cannot have sent
    it before retiring the previous call. One DONE round suffices for both
    stages: a rank sends
    DONE only after its last stage-2 get, and nothing it publishes (raw slot,
    reduced slot) is modified again until the next call, which its own entry
    cannot begin until every peer's DONE arrived.

    Partitions are `ceil(nelems / n_pes)` rounded up to `HVX_LANES` so every
    partition base stays vector-aligned; trailing ranks may hold short or
    empty partitions, whose gets are simply skipped. Every rank still runs the
    whole handshake: sequence numbers stay in lockstep, and a rank with an
    empty partition still owns READYs its peers block on.

    `mode` splits the two stages for a caller that has work between them
    (`_AR2_MODE_RS`, `_AR2_MODE_AG`). Reduce-scatter runs stage 1 and copies
    this rank's reduced partition to its slice of `output`; allgather starts
    from the slice of `output` this rank's partition occupies (`input` is
    unused), publishes it, and runs stage 2. Each ends in the same DONE round
    as the full kernel, which is what permits the next call, of any mode, to
    overwrite what its peers just pulled. Reduce-scatter sends its DONE as soon
    as its gets retire, since nothing of its is read afterwards; the reduced
    partition is only ever read by the allgather, from `output`, after this
    rank's own READY2 -- so a peer cannot pull it before whatever the caller
    ran between the stages has written it.
    """
    var signals = signal_slot.unsafe_offset(level * _AR_SIGNAL_LEVEL_WORDS)
    var thread_id = Int(npu_thread_idx())
    var core_id = Int(npu_core_idx())
    # Runtime, not `DRAGONFLY_NUM_CORES`: the dispatch is capped at the device's
    # nspCount, so a comptime core count can over-partition the reduce and
    # leave the slices of workers that never ran unreduced.
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var worker_id = core_id * _AR_NUM_COMPUTE_THREADS + thread_id
    # Core 0's thread 0 alone drives transport: it is where the qshmem calls
    # run, and the sequence counter needs a single writer. Every other
    # worker exists to split the reduce.
    var is_lead = core_id == 0 and thread_id == 0

    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()
    var phase = data.unsafe_offset(_AR_PHASE_ACC_OFFSET).unsafe_bitcast[
        UInt64
    ]()

    # Declared unconditionally so the non-profiling build still type-checks,
    # exactly as the 1-stage kernel does.
    var t_entry: UInt64 = 0
    var t_entered: UInt64 = 0
    var t_staged: UInt64 = 0
    var t_gets1: UInt64 = 0
    var t_reduce: UInt64 = 0
    var t_reduce_sync: UInt64 = 0
    var t_published2: UInt64 = 0
    var t_gets2: UInt64 = 0
    var t_done_sent: UInt64 = 0
    var t_done: UInt64 = 0
    var acc_stage_dmaw: UInt64 = 0
    var acc_pub: UInt64 = 0
    var acc_barrier: UInt64 = 0
    var acc_wait1: UInt64 = 0
    var acc_get1: UInt64 = 0
    var acc_wait2: UInt64 = 0
    var acc_get2: UInt64 = 0
    var t_one_signal: UInt64 = 0
    comptime if AR2_PHASE_PROFILE:
        if is_lead:
            t_entry = read_cycle_counter()

    # Only thread 0 touches the header and the qshmem transport: the device
    # APIs are NSP0's alone and the sequence number has a single writer. The
    # other HVX threads exist purely to split the payload-proportional
    # phases -- staging, the reduce, and the output assembly -- which is where
    # a large collective spends its time.
    var nbytes = UInt32(header.unsafe_offset(1)[])
    var nelems = Int(nbytes) // size_of[dtype]()
    var seq: UInt32 = 0

    # `qshmem_my_pe` and `qshmem_n_pes` answer only on NSP0 -- they return -1
    # on any other virtual NSP -- so the lead publishes both through the
    # header padding and every other core reads them after the barrier.
    # Deriving them locally would leave the other cores computing partitions
    # from -1 and silently reducing nothing.
    if is_lead:
        seq = header[] + 1
        header[] = seq
        header.unsafe_offset(_AR_HEADER_PE_WORD)[] = UInt32(qshmem_my_pe())
        header.unsafe_offset(_AR_HEADER_NPES_WORD)[] = UInt32(qshmem_n_pes())
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])

    var part_elems = _ar2_part_elems(nelems, n_pes)
    var part_stride = Int(slot_bytes // 2) // size_of[dtype]()
    var raw = data.unsafe_offset(Int(_AR2_RAW_OFFSET)).unsafe_bitcast[
        Scalar[dtype]
    ]()
    var landings = data.unsafe_offset(
        Int(_AR2_RAW_OFFSET + slot_bytes)
    ).unsafe_bitcast[Scalar[dtype]]()

    comptime if mode == _AR2_MODE_AG:
        if is_lead:
            for p in range(n_pes):
                if p == pe:
                    continue
                _qshmem_signal_retry(
                    signals_any.unsafe_offset(
                        (_AR2_SIGNAL_ENTERED_BASE + sig_off) + pe
                    ),
                    seq,
                    QSHMEM_SIGNAL_SET,
                    Int32(p),
                )
            # The slice moves to the landing slot peers pull from before
            # READY2 goes out, which `DMAOps.wait` guarantees.
            var slice_count = _ar2_part_count(pe, nelems, part_elems)
            if slice_count > 0:
                var staged = DMAOps.submit_linear(
                    UInt32(0),
                    output.unsafe_offset(pe * part_elems).unsafe_bitcast[
                        UInt8
                    ](),
                    UInt32(slice_count * size_of[dtype]()),
                    landings.unsafe_offset(pe * part_stride).unsafe_bitcast[
                        UInt8
                    ](),
                    True,
                    0,
                )
                _ = DMAOps.wait(staged)
            for p in range(n_pes):
                if p == pe:
                    continue
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_WAIT_PEER_ENTERED_BASE + UInt32(p)
                _qshmem_wait_until_retry(
                    signals.unsafe_offset(
                        (_AR2_SIGNAL_ENTERED_BASE + sig_off) + p
                    ).as_unsafe_any_origin(),
                    QSHMEM_CMP_GE,
                    seq,
                )

    # ENTERED carries call lockstep: a rank publishes it before staging
    # anything and collects every peer's before its first get, so no rank's
    # call-N gets can start until every rank has retired call N-1 -- the ENTRY
    # BARRIER requirement the 1-stage kernel documents.
    if is_lead and mode != _AR2_MODE_AG:
        for p in range(n_pes):
            if p == pe:
                continue
            _qshmem_signal_retry(
                signals_any.unsafe_offset(
                    (_AR2_SIGNAL_ENTERED_BASE + sig_off) + pe
                ),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )
        comptime if AR2_PHASE_PROFILE:
            t_entered = read_cycle_counter()

        # Staging is pure data movement, so it goes to the DMA engine rather
        # than occupying HVX threads, one transfer per PARTITION. Partition
        # `k` is read by peer `k` and nobody else, since every rank pulls the
        # partition carrying its own index, so each can be published the
        # moment its own transfer lands. This rank's own partition is not
        # staged at all: its only reader is the local reduce, which takes it
        # straight from `input`.
        #
        # The transfers go out rotated -- rank `pe` stages peer `pe+1`'s
        # partition first -- so the peer served first differs on every rank,
        # and the pull order below is the mirror of it.
        var stage_handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        var stage_pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)
        for j in range(1, n_pes):
            var k = (pe + j) % n_pes
            var k_count = _ar2_part_count(k, nelems, part_elems)
            if k_count == 0:
                continue
            stage_handles[k] = DMAOps.submit_linear(
                UInt32(0),
                input.unsafe_offset(k * part_elems).unsafe_bitcast[UInt8](),
                UInt32(k_count * size_of[dtype]()),
                raw.unsafe_offset(k * part_elems).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            stage_pending[k] = True

        comptime if AR2_PHASE_PROFILE:
            t_staged = read_cycle_counter()
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED

        # Publishing is drip-fed so only the first partition's transfer is
        # ever waited on with nothing else to do: peer `pe+1`'s is published
        # here, the next right after the entry barrier, and the rest between
        # the stage-1 gets. Each peer still hears in time -- peer `pe+j` waits
        # on this rank at the `j`-th position of its own mirrored pull order,
        # so it needs this rank's `j`-th publish only after `j-1` gets of its
        # own.
        var published = 0
        var first_signal = True

        @always_inline
        @__allow_legacy_any_origin_fields
        def publish_next() {
            mut published,
            mut first_signal,
            mut acc_stage_dmaw,
            mut acc_pub,
            mut t_one_signal,
            imm stage_pending,
            imm stage_handles,
            imm signals_any,
            imm header,
            imm pe,
            imm n_pes,
            imm seq,
        }:
            if published >= n_pes - 1:
                return
            var p0: UInt64 = 0
            comptime if AR2_PHASE_PROFILE:
                p0 = read_cycle_counter()
            published += 1
            var k = (pe + published) % n_pes
            var d0: UInt64 = 0
            if stage_pending[k]:
                comptime if AR2_PHASE_PROFILE:
                    d0 = read_cycle_counter()
                _ = DMAOps.wait(stage_handles[k])
                comptime if AR2_PHASE_PROFILE:
                    acc_stage_dmaw += read_cycle_counter() - d0
            var s0: UInt64 = 0
            comptime if AR2_PHASE_PROFILE:
                if first_signal:
                    s0 = read_cycle_counter()
            _qshmem_signal_retry(
                signals_any.unsafe_offset(
                    (_AR2_SIGNAL_READY_BASE + sig_off) + pe
                ),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(k),
            )
            comptime if AR2_PHASE_PROFILE:
                if first_signal:
                    t_one_signal = read_cycle_counter() - s0
                    first_signal = False
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(k)
            comptime if AR2_PHASE_PROFILE:
                acc_pub += read_cycle_counter() - p0

        publish_next()

        # Entry barrier, on ENTERED rather than READY. Every send above is
        # gated only on local transfers, so no rank can be waiting here while
        # a peer waits on it.
        var b0: UInt64 = 0
        comptime if AR2_PHASE_PROFILE:
            b0 = read_cycle_counter()
        for p in range(n_pes):
            if p == pe:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_ENTERED_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    (_AR2_SIGNAL_ENTERED_BASE + sig_off) + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )

        comptime if AR2_PHASE_PROFILE:
            acc_barrier += read_cycle_counter() - b0

        publish_next()

        # Stage 1: pull this rank's partition from every peer's raw slot into
        # landing slot `p`. Source and destination offsets differ (the source is
        # the partition inside the peer's raw slot, the destination a whole
        # landing slot), which the get API supports directly — the source pointer
        # only names a symmetric coordinate.
        var my_words = UInt32(
            (_ar2_part_count(pe, nelems, part_elems) * size_of[dtype]() + 3)
            // 4
        )
        # Pulled in the mirror of the staging rotation: peer `pe-1` staged this
        # rank's partition first, so it is asked first, and every later peer
        # has had another partition's worth of time to finish.
        for j in range(1, n_pes):
            var p = (pe - j + n_pes) % n_pes
            var r0: UInt64 = 0
            comptime if AR2_PHASE_PROFILE:
                r0 = read_cycle_counter()
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    (_AR2_SIGNAL_READY_BASE + sig_off) + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
            comptime if AR2_PHASE_PROFILE:
                acc_wait1 += read_cycle_counter() - r0
            # A rank whose own partition is empty pulls nothing, but must
            # still reach `publish_next` -- its peers block on READYs only it
            # can send. Skip the get, never the iteration.
            if my_words > 0:
                var g0: UInt64 = 0
                comptime if AR2_PHASE_PROFILE:
                    g0 = read_cycle_counter()
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
                var landing = landings.unsafe_offset(p * part_stride)
                var source = raw.unsafe_offset(pe * part_elems)
                # The last peer's get blocks, completing the earlier
                # non-blocking ones before the reduce reads any landing.
                if j == n_pes - 1:
                    _qshmem_uint_get_retry(
                        landing.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                        source.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                        my_words,
                        Int32(p),
                    )
                else:
                    _qshmem_get_nbi_retry(
                        landing.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                        source.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                        my_words * 4,
                        Int32(p),
                    )
                comptime if AR2_PHASE_PROFILE:
                    acc_get1 += read_cycle_counter() - g0
            publish_next()

        # Past the last blocking get no peer's raw slot is read again, and
        # nothing else of this rank's is pulled in this mode.
        comptime if mode == _AR2_MODE_RS:
            for p in range(n_pes):
                if p == pe:
                    continue
                _qshmem_signal_retry(
                    signals_any.unsafe_offset(
                        (_AR2_SIGNAL_DONE_BASE + sig_off) + pe
                    ),
                    seq,
                    QSHMEM_SIGNAL_SET,
                    Int32(p),
                )
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    comptime if AR2_PHASE_PROFILE:
        if is_lead:
            t_gets1 = read_cycle_counter()

    # Every landing has arrived; all threads now share the reduce over this
    # rank's partition.
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    var my_count = 0
    comptime if mode != _AR2_MODE_AG:
        my_count = _ar2_part_count(pe, nelems, part_elems)
    var red_start, red_count = _ar_worker_span(my_count, worker_id, n_workers)
    if red_count > 0:
        _ar2_reduce_partition(
            input.unsafe_offset(
                pe * part_elems + red_start
            ).as_unsafe_any_origin(),
            landings.unsafe_offset(red_start).as_unsafe_any_origin(),
            part_stride,
            n_pes,
            pe,
            landings.unsafe_offset(
                pe * part_stride + red_start
            ).as_unsafe_any_origin(),
            red_count,
        )
    comptime if AR2_PHASE_PROFILE:
        if is_lead:
            t_reduce = read_cycle_counter()

    # The reduced partition must be complete before peers are told to pull it.
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    if is_lead and mode != _AR2_MODE_RS:
        comptime if AR2_PHASE_PROFILE:
            t_reduce_sync = read_cycle_counter()
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_REDUCED

        # Assembly is data movement, so it goes to the DMA engine. This rank's
        # own partition is final when the reduce retires, so its copy runs
        # underneath the stage-2 transfers; the peers' partitions are final
        # once the stage-2 gets complete, so theirs run underneath the DONE
        # round. All are awaited at the end. Partitions are
        # disjoint in source and destination, and nothing rewrites a landing
        # slot before the next call's entry, which the DONE round fences.
        var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)

        for p in range(n_pes):
            if p == pe:
                continue
            _qshmem_signal_retry(
                signals_any.unsafe_offset(
                    (_AR2_SIGNAL_READY2_BASE + sig_off) + pe
                ),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )

        comptime if AR2_PHASE_PROFILE:
            t_published2 = read_cycle_counter()

        # This rank's own partition is final once the reduce retires. The copy
        # goes out after the READY2 fanout, not before: it has the whole of
        # stage 2 to land in either way.
        var own_count = _ar2_part_count(pe, nelems, part_elems)
        if own_count > 0 and mode == _AR2_MODE_FULL:
            handles[pe] = DMAOps.submit_linear(
                UInt32(0),
                landings.unsafe_offset(pe * part_stride).unsafe_bitcast[
                    UInt8
                ](),
                UInt32(own_count * size_of[dtype]()),
                output.unsafe_offset(pe * part_elems).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            pending[pe] = True

        # Stage 2: pull each peer's reduced partition into the matching local
        # slot (symmetric offsets again). The stage-1 landing that occupied
        # slot `p` was consumed by the reduction above.
        #
        # Mirror-rotated like the stage-1 pulls, starting each rank at `pe-1`,
        # so every rank's first pull hits a different source instead of all
        # but one queueing on rank 0.
        var last_peer = (pe + 1) % n_pes
        # The last peer in pull order that has a partition takes the one
        # blocking get. Trailing partitions can be empty at small payloads, so
        # this is not always `last_peer`.
        var final_get = -1
        for j in range(1, n_pes):
            var p = (pe - j + n_pes) % n_pes
            if _ar2_part_count(p, nelems, part_elems) > 0:
                final_get = p
        for j in range(1, n_pes):
            var p = (pe - j + n_pes) % n_pes
            var w0: UInt64 = 0
            var w1: UInt64 = 0
            comptime if AR2_PHASE_PROFILE:
                w0 = read_cycle_counter()
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_READY2_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    (_AR2_SIGNAL_READY2_BASE + sig_off) + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
            comptime if AR2_PHASE_PROFILE:
                w1 = read_cycle_counter()
                acc_wait2 += w1 - w0
            var p_count = _ar2_part_count(p, nelems, part_elems)
            if p_count == 0:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_GET2_BASE + UInt32(p)
            var slot = landings.unsafe_offset(p * part_stride).unsafe_bitcast[
                UInt32
            ]()
            var p_words = UInt32((p_count * size_of[dtype]() + 3) // 4)
            if p == final_get:
                _qshmem_uint_get_retry(
                    slot.as_unsafe_any_origin(),
                    slot.as_unsafe_any_origin(),
                    p_words,
                    Int32(p),
                )
            else:
                _qshmem_get_nbi_retry(
                    slot.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                    slot.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
                    p_words * 4,
                    Int32(p),
                )
            comptime if AR2_PHASE_PROFILE:
                acc_get2 += read_cycle_counter() - w1

        # No landing is final until the blocking get returns, so the copies
        # out start here. The last peer's is deferred past the DONE fanout
        # below.
        for p in range(n_pes):
            if p == pe or p == last_peer:
                continue
            var p_count = _ar2_part_count(p, nelems, part_elems)
            if p_count == 0:
                continue
            handles[p] = DMAOps.submit_linear(
                UInt32(0),
                landings.unsafe_offset(p * part_stride).unsafe_bitcast[UInt8](),
                UInt32(p_count * size_of[dtype]()),
                output.unsafe_offset(p * part_elems).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            pending[p] = True

        comptime if AR2_PHASE_PROFILE:
            t_gets2 = read_cycle_counter()

        for p in range(n_pes):
            if p == pe:
                continue
            _qshmem_signal_retry(
                signals_any.unsafe_offset(
                    (_AR2_SIGNAL_DONE_BASE + sig_off) + pe
                ),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

        comptime if AR2_PHASE_PROFILE:
            t_done_sent = read_cycle_counter()

        var last_count = _ar2_part_count(last_peer, nelems, part_elems)
        if last_peer != pe and last_count > 0:
            handles[last_peer] = DMAOps.submit_linear(
                UInt32(0),
                landings.unsafe_offset(last_peer * part_stride).unsafe_bitcast[
                    UInt8
                ](),
                UInt32(last_count * size_of[dtype]()),
                output.unsafe_offset(last_peer * part_elems).unsafe_bitcast[
                    UInt8
                ](),
                True,
                0,
            )
            pending[last_peer] = True

        for p in range(n_pes):
            if p == pe:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    (_AR2_SIGNAL_DONE_BASE + sig_off) + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
        comptime if AR2_PHASE_PROFILE:
            t_done = read_cycle_counter()
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE

        # Whatever is left of the copies once the transfers and the DONE
        # round have run over them -- ideally nothing.
        for p in range(n_pes):
            if pending[p]:
                _ = DMAOps.wait(handles[p])

        # Full calls only: a split call skips the spans the table is cut
        # into, so its differences would be meaningless.
        comptime if AR2_PHASE_PROFILE and mode == _AR2_MODE_FULL:
            # One accumulation point, every span from this call's own
            # timestamps -- accumulating a difference of running totals would
            # mix this call's delta with every prior call's.
            phase.unsafe_offset(_AR2_PHASE_ENTERED)[] += t_entered - t_entry
            phase.unsafe_offset(_AR2_PHASE_STAGE)[] += t_staged - t_entered
            phase.unsafe_offset(_AR2_PHASE_STAGE_WAIT)[] += acc_stage_dmaw
            phase.unsafe_offset(_AR2_PHASE_PUBLISH)[] += (
                acc_pub - acc_stage_dmaw
            )
            phase.unsafe_offset(_AR2_PHASE_BARRIER)[] += acc_barrier + acc_wait1
            phase.unsafe_offset(_AR2_PHASE_GETS1)[] += acc_get1
            phase.unsafe_offset(_AR2_PHASE_REDUCE_OWN)[] += t_reduce - t_gets1
            phase.unsafe_offset(_AR2_PHASE_REDUCE_WAIT)[] += (
                t_reduce_sync - t_reduce
            )
            phase.unsafe_offset(_AR2_PHASE_PUBLISH2)[] += (
                t_published2 - t_reduce_sync
            )
            phase.unsafe_offset(_AR2_PHASE_WAIT_READY2)[] += acc_wait2
            phase.unsafe_offset(_AR2_PHASE_GETS2)[] += acc_get2
            phase.unsafe_offset(_AR2_PHASE_DONE_SEND)[] += t_done_sent - t_gets2
            phase.unsafe_offset(_AR2_PHASE_DONE_WAIT)[] += t_done - t_done_sent
            phase.unsafe_offset(_AR2_PHASE_ASSEMBLE)[] += (
                read_cycle_counter() - t_done
            )
            phase.unsafe_offset(_AR2_PHASE_ONE_SIGNAL)[] += t_one_signal
            phase.unsafe_offset(_AR2_PHASE_CALLS)[] += 1

        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_WROTE_OUTPUT
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE

    comptime if mode == _AR2_MODE_RS:
        if is_lead:
            header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_REDUCED
            var own_count = _ar2_part_count(pe, nelems, part_elems)
            var copy_out: UInt32 = 0
            if own_count > 0:
                copy_out = DMAOps.submit_linear(
                    UInt32(0),
                    landings.unsafe_offset(pe * part_stride).unsafe_bitcast[
                        UInt8
                    ](),
                    UInt32(own_count * size_of[dtype]()),
                    output.unsafe_offset(pe * part_elems).unsafe_bitcast[
                        UInt8
                    ](),
                    True,
                    0,
                )
            for p in range(n_pes):
                if p == pe:
                    continue
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
                _qshmem_wait_until_retry(
                    signals.unsafe_offset(
                        (_AR2_SIGNAL_DONE_BASE + sig_off) + p
                    ).as_unsafe_any_origin(),
                    QSHMEM_CMP_GE,
                    seq,
                )
            header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE
            if own_count > 0:
                _ = DMAOps.wait(copy_out)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WROTE_OUTPUT
            header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


@inline(.always)
def _ar2_pipe_chunk_elems(nelems: Int) -> Int:
    """Elements per chunk of a pipelined 2-stage call; the last chunk takes the
    remainder.

    A payload past one slot is cut exactly as the host chain of
    `qshmem_allreduce_2stage` cuts it (`_ar2_chunk_elems`), a payload within one
    slot is one chunk, so every element lands in the same partition and is
    reduced in the same order: the result equals the chain's bit for bit.
    """
    if nelems > QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS:
        return _ar2_chunk_elems(nelems)
    return max(nelems, 1)


@fieldwise_init
struct _Ar2PipeUnit(TrivialRegisterPassable):
    """One pipeline unit of `qshmem_allreduce_2stage_pipe_kernel`: piece `q`
    of every partition of chunk `c`."""

    var c: Int
    """Chunk index."""
    var q: Int
    """Piece index within the chunk."""
    var q_count: Int
    """Pieces in the chunk."""
    var n_c: Int
    """Elements in the chunk."""
    var part: Int
    """Elements per partition of the chunk (`_ar2_part_elems`)."""
    var piece: Int
    """Elements per piece of a partition; a multiple of `HVX_LANES`."""

    @inline(.always)
    def start(self) -> Int:
        """Offset of this unit's piece inside a partition."""
        return self.q * self.piece

    @inline(.always)
    def count(self, p: Int) -> Int:
        """Elements of this unit's piece of rank `p`'s partition."""
        var cnt = _ar2_part_count(p, self.n_c, self.part)
        return max(0, min(self.piece, cnt - self.start()))


@inline(.always)
def _ar2p_pieces(n_c: Int, n_chunks: Int, q_max: Int, piece_elems: Int) -> Int:
    """Pieces a chunk of `n_c` elements is cut into, in a call of `n_chunks`."""
    if n_chunks > _AR2_PIPE_PIECED_CHUNKS:
        return 1
    return max(1, min(q_max, n_c // piece_elems))


@inline(.always)
def _ar2p_unit(
    v: Int,
    nelems: Int,
    chunk_elems: Int,
    n_chunks: Int,
    q_full: Int,
    q_last: Int,
    n_pes: Int,
) -> _Ar2PipeUnit:
    """Unit `v` of the call: every chunk but the last has `q_full` units, the
    last has `q_last`."""
    var c = n_chunks - 1
    var q = v - c * q_full
    if v < c * q_full:
        c = v // q_full
        q = v % q_full
    var n_c = min(chunk_elems, nelems - c * chunk_elems)
    var q_count = q_last if c == n_chunks - 1 else q_full
    var part = _ar2_part_elems(n_c, n_pes)
    return _Ar2PipeUnit(
        c, q, q_count, n_c, part, align_up(ceildiv(part, q_count), HVX_LANES)
    )


@inline(.always)
def _ar2p_now() -> UInt64:
    """Cycle counter when `AR2_PHASE_PROFILE` is on, else a constant the
    optimizer folds out of every span."""
    comptime if AR2_PHASE_PROFILE:
        return read_cycle_counter()
    else:
        return 0


@inline(.always)
def _ar2p_signal_peers(
    signals: MutPointer[UInt32, MutAnyOrigin],
    word_base: Int,
    pe: Int,
    n_pes: Int,
    value: UInt32,
):
    """Sets this rank's sender-indexed word at `word_base` on every peer."""
    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals.unsafe_offset(word_base + pe),
            value,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )


@inline(.always)
def _ar2p_wait_peer(
    signals: MutPointer[UInt32, MutAnyOrigin],
    word_base: Int,
    p: Int,
    value: UInt32,
):
    _qshmem_wait_until_retry(
        signals.unsafe_offset(word_base + p), QSHMEM_CMP_GE, value
    )


@inline(.always)
def _ar2p_stage_chunk[
    dtype: DType, q_max: Int
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    raw: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mut handles: Array[UInt32, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    mut pending: Array[Bool, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    parity: Int,
    pe: Int,
    n_pes: Int,
    first: _Ar2PipeUnit,
):
    """Submits the DMAs staging every peer's partition of a chunk into `raw`,
    piece by piece in unit order, each piece rotated so rank `pe` serves peer
    `pe + 1` first. This rank's own partition is never staged: its only reader
    is the local reduce, which takes it from `input`. `first` is the chunk's
    unit 0; handles land at `((parity * q_max + q) * R + peer)`."""
    for q in range(first.q_count):
        var u = _Ar2PipeUnit(
            first.c, q, first.q_count, first.n_c, first.part, first.piece
        )
        for j in range(1, n_pes):
            var k = (pe + j) % n_pes
            var k_count = u.count(k)
            if k_count == 0:
                continue
            var off = k * u.part + u.start()
            var h = (parity * q_max + q) * _QSHMEM_AR_MAX_RANKS + k
            handles[h] = DMAOps.submit_linear(
                UInt32(0),
                input.unsafe_offset(off).unsafe_bitcast[UInt8](),
                UInt32(k_count * size_of[dtype]()),
                raw.unsafe_offset(off).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            pending[h] = True


@inline(.always)
def _ar2p_publish[
    q_max: Int
](
    signals: MutPointer[UInt32, MutAnyOrigin],
    pe: Int,
    k: Int,
    value: UInt32,
    mut handles: Array[UInt32, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    mut pending: Array[Bool, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    hidx: Int,
    mut dma_wait: UInt64,
):
    """Tells peer `k` its piece is staged, once the DMA behind it landed."""
    if pending[hidx]:
        var d0 = _ar2p_now()
        _ = DMAOps.wait(handles[hidx])
        dma_wait += _ar2p_now() - d0
        pending[hidx] = False
    _qshmem_signal_retry(
        signals.unsafe_offset(_AR2_SIGNAL_READY_BASE + pe),
        value,
        QSHMEM_SIGNAL_SET,
        Int32(k),
    )


@inline(.always)
def _ar2p_copy_out[
    dtype: DType, q_max: Int
](
    src: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    count: Int,
    mut handles: Array[UInt32, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    mut pending: Array[Bool, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    hidx: Int,
):
    handles[hidx] = DMAOps.submit_linear(
        UInt32(0),
        src.unsafe_bitcast[UInt8](),
        UInt32(count * size_of[dtype]()),
        dst.unsafe_bitcast[UInt8](),
        True,
        0,
    )
    pending[hidx] = True


@inline(.always)
def _ar2p_wait_copies[
    q_max: Int
](
    mut handles: Array[UInt32, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    mut pending: Array[Bool, 2 * q_max * _QSHMEM_AR_MAX_RANKS],
    parity: Int,
    q_lo: Int,
    q_hi: Int,
    p_lo: Int,
    p_hi: Int,
):
    """Waits for the output copies of slots `[p_lo, p_hi)`, pieces
    `[q_lo, q_hi)` of the set `parity`."""
    for q in range(q_lo, q_hi):
        for p in range(p_lo, p_hi):
            var h = (parity * q_max + q) * _QSHMEM_AR_MAX_RANKS + p
            if pending[h]:
                _ = DMAOps.wait(handles[h])
                pending[h] = False


@inline(.always)
def _ar2p_get[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    count: Int,
    p: Int,
    blocking: Bool,
):
    """Pulls `count` elements at `src` on rank `p` into `dst`. A blocking get
    also completes every earlier non-blocking one, the queue being in order."""
    var words = UInt32((count * size_of[dtype]() + 3) // 4)
    if blocking:
        _qshmem_uint_get_retry(
            dst.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
            src.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
            words,
            Int32(p),
        )
    else:
        _qshmem_get_nbi_retry(
            dst.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            src.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            words * 4,
            Int32(p),
        )


def qshmem_allreduce_2stage_pipe_kernel[
    dtype: DType,
    level: Int = 0,
    q_max: Int = 1,
    piece_elems: Int = _AR2_PIPE_PIECE_ELEMS,
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signal_slot: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`qshmem_allreduce_2stage_kernel` for a payload of any size in ONE launch,
    software-pipelined over two slot sets.

    The payload is cut into chunks exactly as the host chain of
    `qshmem_allreduce_2stage` cuts it (`_ar2_pipe_chunk_elems`); chunk `c` uses
    set `c % 2` of the DATA buffer (`_ar2_pipe_data_buf_bytes`). A chunk is
    further cut into up to `q_max` PIECES when the call has few chunks
    (`_ar2p_pieces`): piece `q` is the same sub-range of every partition.
    Partitions, so owners and reduction order, are the chain's, which keeps the
    result bit-identical to it. The pipeline unit is one piece
    (`_Ar2PipeUnit`).

    The entry barrier (ENTERED) and the closing DONE round happen once per
    call. Per unit only READY (stage 1 may pull this piece) and READY2 (stage 2
    may pull this piece's reduced part) remain, both valued `seq0 + 1 + u` for
    unit `u`, so every word stays monotonic across units and calls; the call
    advances the header counter by its unit count.

    Per unit `u`, in the lead's order:

    1. publish READY(u+1), pull stage 1 of unit u+1 with non-blocking gets;
    2. reduce unit u (all workers), publish READY2(u);
    3. pull stage 2 of unit u. Once the last READY2 of a chunk's last unit is
       in, stage chunk c+2 into the set `c % 2`. The last get is blocking and,
       the queue being in order, also completes the stage-1 gets of step 1, so
       unit u+1's landings are final when its own reduce starts;
    4. submit unit u's output copies.

    The wire carries stage 1 of u+1 while u reduces and waits on its peers'
    READY2; the reduce, signals and staging DMAs of one unit hide behind
    another's transfers.

    Slot-reuse invariant (no signal beyond READY and READY2 is needed). A
    set's contents are read only by remote gets: peers' stage 1 reads this
    rank's raw slot and peers' stage 2 reads its reduced partition (landing
    slot `pe`). Chunk c+2 rewrites set `c % 2`: this rank's staging DMA (raw),
    its reduce (landing `pe`), and the local landing writes.

    * Raw slot: chunk c+2 is staged once every peer's READY2 of chunk c's last
      unit is collected. A peer sends READY2 after its reduce of that unit,
      which follows its stage-1 gets of every unit of c from this rank's raw
      slot, so none is outstanding.
    * Landing `pe`: this rank reduces a unit of chunk c+2 only after
      collecting every peer's READY of it (step 1 of the previous unit). A peer
      sends that READY after its step 3 of every unit of chunk c returned,
      i.e. after its stage-2 gets from this rank completed.
    * Local writes to set `c % 2` (stage-1 and stage-2 landings, copy-outs):
      the output copy of each landing slot of chunk c is waited for in step 1
      of the unit before chunk c+2's, just before the stage-1 get that
      overwrites it, and a get lands only in this rank's own memory.

    So the rule is: a rank stages and publishes chunk c+2 only after finishing
    chunk c's stage 2, and publishes READY2 only after the stage-1 gets of the
    unit, which together are the per-slot signal.

    The ENTERED/DONE rounds and the header sequence are as in
    `qshmem_allreduce_2stage_kernel`: ENTERED carries `seq0 + 1`, DONE the last
    unit's value, DONE is sent after the final stage-2 get, and the next call
    cannot begin before every peer's arrived, so both sets are idle at entry.
    Chunks 0 and 1 are staged right after ENTERED goes out.

    A unit's stage-2 blocking get is the fence for the next unit's stage-1
    gets, so every unit that has a successor needs one non-empty peer piece:
    a chunk cut into `q_count > 1` pieces has at least `q_count * piece_elems`
    elements, whose pieces are non-empty at every rank count the kernel
    supports.
    """
    comptime R = _QSHMEM_AR_MAX_RANKS
    comptime slot_elems = Int(QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES) // size_of[
        dtype
    ]()
    comptime part_stride = slot_elems // 2
    comptime set_elems = Int(_AR2_SET_BYTES) // size_of[dtype]()

    var signals = signal_slot.unsafe_offset(level * _AR_SIGNAL_LEVEL_WORDS)
    var thread_id = Int(npu_thread_idx())
    var core_id = Int(npu_core_idx())
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var worker_id = core_id * _AR_NUM_COMPUTE_THREADS + thread_id
    var is_lead = core_id == 0 and thread_id == 0

    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()
    var phase = data.unsafe_offset(_AR_PHASE_ACC_OFFSET).unsafe_bitcast[
        UInt64
    ]()

    var t_entry = _ar2p_now()
    var acc_enter: UInt64 = 0
    var acc_stage: UInt64 = 0
    var acc_dmaw: UInt64 = 0
    var acc_pub: UInt64 = 0
    var acc_bar: UInt64 = 0
    var acc_get1: UInt64 = 0
    var acc_red: UInt64 = 0
    var acc_redw: UInt64 = 0
    var acc_pub2: UInt64 = 0
    var acc_wait2: UInt64 = 0
    var acc_get2: UInt64 = 0
    var acc_done_send: UInt64 = 0
    var acc_done_wait: UInt64 = 0
    var acc_asm: UInt64 = 0

    var nelems = Int(UInt32(header.unsafe_offset(1)[])) // size_of[dtype]()
    var chunk_elems = _ar2_pipe_chunk_elems(nelems)
    var n_chunks = max(1, ceildiv(nelems, chunk_elems))
    var n_last = nelems - (n_chunks - 1) * chunk_elems
    var q_last = _ar2p_pieces(n_last, n_chunks, q_max, piece_elems)
    var q_full = q_last
    if n_chunks > 1:
        q_full = _ar2p_pieces(chunk_elems, n_chunks, q_max, piece_elems)
    var n_units = (n_chunks - 1) * q_full + q_last

    var seq0: UInt32 = 0
    if is_lead:
        seq0 = header[]
        header[] = seq0 + UInt32(n_units)
        header.unsafe_offset(_AR_HEADER_PE_WORD)[] = UInt32(qshmem_my_pe())
        header.unsafe_offset(_AR_HEADER_NPES_WORD)[] = UInt32(qshmem_n_pes())
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])
    var raw0 = data.unsafe_offset(Int(_AR2_RAW_OFFSET)).unsafe_bitcast[
        Scalar[dtype]
    ]()

    # Staging DMAs and output copies in flight, one handle per (set, piece,
    # peer).
    var stg_h = Array[UInt32, 2 * q_max * R](fill=0)
    var stg_p = Array[Bool, 2 * q_max * R](fill=False)
    var co_h = Array[UInt32, 2 * q_max * R](fill=0)
    var co_p = Array[Bool, 2 * q_max * R](fill=False)

    if is_lead:
        var v0 = seq0 + 1
        var t0 = _ar2p_now()
        _ar2p_signal_peers(signals_any, _AR2_SIGNAL_ENTERED_BASE, pe, n_pes, v0)
        acc_enter += _ar2p_now() - t0

        t0 = _ar2p_now()
        var u0 = _ar2p_unit(
            0, nelems, chunk_elems, n_chunks, q_full, q_last, n_pes
        )
        _ar2p_stage_chunk[dtype, q_max](
            input, raw0, stg_h, stg_p, 0, pe, n_pes, u0
        )
        if n_chunks > 1:
            var u1 = _ar2p_unit(
                q_full, nelems, chunk_elems, n_chunks, q_full, q_last, n_pes
            )
            _ar2p_stage_chunk[dtype, q_max](
                input.unsafe_offset(chunk_elems),
                raw0.unsafe_offset(set_elems),
                stg_h,
                stg_p,
                1,
                pe,
                n_pes,
                u1,
            )
        acc_stage += _ar2p_now() - t0
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED

        # Unit 0 is published as the chain kernel publishes its one chunk: the
        # first partition before the entry barrier, the second right after it
        # and the rest between the stage-1 gets, so only one staging DMA is
        # ever waited on with nothing else to do.
        t0 = _ar2p_now()
        var k1 = (pe + 1) % n_pes
        _ar2p_publish[q_max](
            signals_any, pe, k1, v0, stg_h, stg_p, k1, acc_dmaw
        )
        acc_pub += _ar2p_now() - t0

        t0 = _ar2p_now()
        for p in range(n_pes):
            if p == pe:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_ENTERED_BASE + UInt32(p)
            _ar2p_wait_peer(signals_any, _AR2_SIGNAL_ENTERED_BASE, p, v0)
        acc_bar += _ar2p_now() - t0

        if n_pes > 2:
            t0 = _ar2p_now()
            var k2 = (pe + 2) % n_pes
            _ar2p_publish[q_max](
                signals_any, pe, k2, v0, stg_h, stg_p, k2, acc_dmaw
            )
            acc_pub += _ar2p_now() - t0

        var my_count0 = u0.count(pe)
        var land0 = raw0.unsafe_offset(slot_elems)
        for j in range(1, n_pes):
            var p = (pe - j + n_pes) % n_pes
            t0 = _ar2p_now()
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
            _ar2p_wait_peer(signals_any, _AR2_SIGNAL_READY_BASE, p, v0)
            var t1 = _ar2p_now()
            acc_bar += t1 - t0
            if my_count0 > 0:
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
                # The last get blocks, so the reduce sees every landing.
                _ar2p_get[dtype](
                    land0.unsafe_offset(p * part_stride),
                    raw0.unsafe_offset(pe * u0.part),
                    my_count0,
                    p,
                    j == n_pes - 1,
                )
            acc_get1 += _ar2p_now() - t1
            if j + 2 <= n_pes - 1:
                t0 = _ar2p_now()
                var kn = (pe + j + 2) % n_pes
                _ar2p_publish[q_max](
                    signals_any, pe, kn, v0, stg_h, stg_p, kn, acc_dmaw
                )
                acc_pub += _ar2p_now() - t0

    for u in range(n_units):
        var unit = _ar2p_unit(
            u, nelems, chunk_elems, n_chunks, q_full, q_last, n_pes
        )
        var s = unit.c & 1
        var in_c = input.unsafe_offset(unit.c * chunk_elems)
        var out_c = output.unsafe_offset(unit.c * chunk_elems)
        var raw_s = raw0.unsafe_offset(s * set_elems)
        var land_s = raw_s.unsafe_offset(slot_elems)
        var v_u = seq0 + 1 + UInt32(u)
        var po = unit.start()

        # Step 1: publish and start stage 1 of the next unit.
        if is_lead and u + 1 < n_units:
            var next_unit = _ar2p_unit(
                u + 1, nelems, chunk_elems, n_chunks, q_full, q_last, n_pes
            )
            var sn = next_unit.c & 1
            var v_n = v_u + 1
            var raw_n = raw0.unsafe_offset(sn * set_elems)
            var land_n = raw_n.unsafe_offset(slot_elems)
            # The last chunk's pieces are laid out for its own, possibly
            # shorter, partitions, so they can overlap any piece of the chunk
            # whose set it takes.
            var q_lo = next_unit.q
            var q_hi = next_unit.q + 1
            if n_chunks > 1 and next_unit.c == n_chunks - 1:
                q_lo = 0
                q_hi = q_max

            var t0 = _ar2p_now()
            for j in range(1, n_pes):
                var k = (pe + j) % n_pes
                _ar2p_publish[q_max](
                    signals_any,
                    pe,
                    k,
                    v_n,
                    stg_h,
                    stg_p,
                    (sn * q_max + next_unit.q) * R + k,
                    acc_dmaw,
                )
            acc_pub += _ar2p_now() - t0

            var count_n = next_unit.count(pe)
            for j in range(1, n_pes):
                var p = (pe - j + n_pes) % n_pes
                t0 = _ar2p_now()
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
                _ar2p_wait_peer(signals_any, _AR2_SIGNAL_READY_BASE, p, v_n)
                var t1 = _ar2p_now()
                acc_bar += t1 - t0
                # The output copies of the slot's previous occupant must be
                # out before a get overwrites it.
                _ar2p_wait_copies[q_max](co_h, co_p, sn, q_lo, q_hi, p, p + 1)
                acc_asm += _ar2p_now() - t1
                var t2 = _ar2p_now()
                if count_n > 0:
                    header.unsafe_offset(
                        _AR_PROGRESS_WORD
                    )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
                    _ar2p_get[dtype](
                        land_n.unsafe_offset(
                            p * part_stride + next_unit.start()
                        ),
                        raw_n.unsafe_offset(
                            pe * next_unit.part + next_unit.start()
                        ),
                        count_n,
                        p,
                        False,
                    )
                acc_get1 += _ar2p_now() - t2
            # What is left of the previous occupant's copies (this rank's own
            # slot) must be out before the unit's reduce rewrites it.
            t0 = _ar2p_now()
            _ar2p_wait_copies[q_max](co_h, co_p, sn, q_lo, q_hi, 0, n_pes)
            acc_asm += _ar2p_now() - t0

        # Step 2: reduce this rank's piece of unit u. Its stage-1 landings are
        # final: the blocking get that ended the previous unit's stage 2 (or
        # the prologue's) completed every get before it.
        var t_a = _ar2p_now()
        sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())
        var t_b = _ar2p_now()
        var my_count = unit.count(pe)
        var red_start, red_count = _ar_worker_span(
            my_count, worker_id, n_workers
        )
        if red_count > 0:
            _ar2_reduce_partition(
                in_c.unsafe_offset(
                    pe * unit.part + po + red_start
                ).as_unsafe_any_origin(),
                land_s.unsafe_offset(po + red_start).as_unsafe_any_origin(),
                part_stride,
                n_pes,
                pe,
                land_s.unsafe_offset(
                    pe * part_stride + po + red_start
                ).as_unsafe_any_origin(),
                red_count,
            )
        var t_c = _ar2p_now()
        sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())
        var t_d = _ar2p_now()
        acc_redw += (t_b - t_a) + (t_d - t_c)
        acc_red += t_c - t_b

        if is_lead:
            header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_REDUCED
            var t0 = _ar2p_now()
            _ar2p_signal_peers(
                signals_any, _AR2_SIGNAL_READY2_BASE, pe, n_pes, v_u
            )
            acc_pub2 += _ar2p_now() - t0

            t0 = _ar2p_now()
            if my_count > 0:
                _ar2p_copy_out[dtype, q_max](
                    land_s.unsafe_offset(pe * part_stride + po),
                    out_c.unsafe_offset(pe * unit.part + po),
                    my_count,
                    co_h,
                    co_p,
                    (s * q_max + unit.q) * R + pe,
                )
            acc_asm += _ar2p_now() - t0

            # Step 3: stage 2. The last peer in pull order that has a piece
            # takes the one blocking get.
            var final_get = -1
            for j in range(1, n_pes):
                var p = (pe - j + n_pes) % n_pes
                if unit.count(p) > 0:
                    final_get = p
            for j in range(1, n_pes):
                var p = (pe - j + n_pes) % n_pes
                t0 = _ar2p_now()
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_WAIT_PEER_READY2_BASE + UInt32(p)
                _ar2p_wait_peer(signals_any, _AR2_SIGNAL_READY2_BASE, p, v_u)
                var t1 = _ar2p_now()
                acc_wait2 += t1 - t0
                # Every peer's READY2 of the chunk's last unit is in: no peer
                # reads this raw slot any more, so chunk c+2 can be staged
                # underneath the transfers below.
                if (
                    j == n_pes - 1
                    and unit.q == unit.q_count - 1
                    and unit.c + 2 < n_chunks
                ):
                    var u2 = _ar2p_unit(
                        (unit.c + 2) * q_full,
                        nelems,
                        chunk_elems,
                        n_chunks,
                        q_full,
                        q_last,
                        n_pes,
                    )
                    _ar2p_stage_chunk[dtype, q_max](
                        input.unsafe_offset((unit.c + 2) * chunk_elems),
                        raw_s,
                        stg_h,
                        stg_p,
                        s,
                        pe,
                        n_pes,
                        u2,
                    )
                    acc_stage += _ar2p_now() - t1
                    t1 = _ar2p_now()
                var p_count = unit.count(p)
                if p_count == 0:
                    continue
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_GET2_BASE + UInt32(p)
                var slot = land_s.unsafe_offset(p * part_stride + po)
                _ar2p_get[dtype](slot, slot, p_count, p, p == final_get)
                acc_get2 += _ar2p_now() - t1

            # Step 4: every landing is final. Copy the peers' pieces out, in
            # the order the next stage-1 gets overwrite them.
            t0 = _ar2p_now()
            for j in range(1, n_pes):
                var p = (pe - j + n_pes) % n_pes
                var p_count = unit.count(p)
                if p_count == 0:
                    continue
                _ar2p_copy_out[dtype, q_max](
                    land_s.unsafe_offset(p * part_stride + po),
                    out_c.unsafe_offset(p * unit.part + po),
                    p_count,
                    co_h,
                    co_p,
                    (s * q_max + unit.q) * R + p,
                )
            acc_asm += _ar2p_now() - t0

    if is_lead:
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE
        var t0 = _ar2p_now()
        _ar2p_signal_peers(
            signals_any,
            _AR2_SIGNAL_DONE_BASE,
            pe,
            n_pes,
            seq0 + UInt32(n_units),
        )
        var t1 = _ar2p_now()
        acc_done_send += t1 - t0
        for p in range(n_pes):
            if p == pe:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
            _ar2p_wait_peer(
                signals_any,
                _AR2_SIGNAL_DONE_BASE,
                p,
                seq0 + UInt32(n_units),
            )
        var t2 = _ar2p_now()
        acc_done_wait += t2 - t1
        _ar2p_wait_copies[q_max](co_h, co_p, 0, 0, q_max, 0, n_pes)
        _ar2p_wait_copies[q_max](co_h, co_p, 1, 0, q_max, 0, n_pes)
        acc_asm += _ar2p_now() - t2

        comptime if AR2_PHASE_PROFILE:
            # Spans are the lead's own, one accumulation point per call.
            # ONE_SIGNAL holds the whole call, entry to exit.
            phase.unsafe_offset(_AR2_PHASE_ENTERED)[] += acc_enter
            phase.unsafe_offset(_AR2_PHASE_STAGE)[] += acc_stage
            phase.unsafe_offset(_AR2_PHASE_STAGE_WAIT)[] += acc_dmaw
            phase.unsafe_offset(_AR2_PHASE_PUBLISH)[] += acc_pub - acc_dmaw
            phase.unsafe_offset(_AR2_PHASE_BARRIER)[] += acc_bar
            phase.unsafe_offset(_AR2_PHASE_GETS1)[] += acc_get1
            phase.unsafe_offset(_AR2_PHASE_REDUCE_OWN)[] += acc_red
            phase.unsafe_offset(_AR2_PHASE_REDUCE_WAIT)[] += acc_redw
            phase.unsafe_offset(_AR2_PHASE_PUBLISH2)[] += acc_pub2
            phase.unsafe_offset(_AR2_PHASE_WAIT_READY2)[] += acc_wait2
            phase.unsafe_offset(_AR2_PHASE_GETS2)[] += acc_get2
            phase.unsafe_offset(_AR2_PHASE_DONE_SEND)[] += acc_done_send
            phase.unsafe_offset(_AR2_PHASE_DONE_WAIT)[] += acc_done_wait
            phase.unsafe_offset(_AR2_PHASE_ASSEMBLE)[] += acc_asm
            phase.unsafe_offset(_AR2_PHASE_ONE_SIGNAL)[] += (
                _ar2p_now() - t_entry
            )
            phase.unsafe_offset(_AR2_PHASE_CALLS)[] += 1

        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_WROTE_OUTPUT
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


@inline(.always)
def _ar2_confirm_puts[
    dtype: DType
](
    scratch: MutPointer[UInt32, MutUnsafeAnyOrigin],
    dest: MutPointer[UInt8, MutUnsafeAnyOrigin],
    pe: Int,
    n_pes: Int,
    nelems: Int,
    part_elems: Int,
    own_partition: Bool,
):
    """Returns once every put this rank made to its peers since the last
    confirmation has landed there.

    A put completes locally only, so this reads back the last word put to
    each peer; a get from a peer is ordered behind the earlier puts to it.
    The put to peer `p` covers partition `pe` if `own_partition`, else
    partition `p`, and an empty one was not put at all. Read-back `p` lands
    in `scratch[p]`. The transfer queue completes in order, so the last
    read-back blocks and the earlier ones need not.
    """
    var final_peer = -1
    for i in range(1, n_pes):
        var p = _ar_put_peer(pe, i, n_pes)
        if _ar2_part_count(pe if own_partition else p, nelems, part_elems) > 0:
            final_peer = p
    for i in range(1, n_pes):
        var p = _ar_put_peer(pe, i, n_pes)
        var count = _ar2_part_count(
            pe if own_partition else p, nelems, part_elems
        )
        if count == 0:
            continue
        var tail = dest.unsafe_offset((count * size_of[dtype]() - 1) // 4 * 4)
        if p == final_peer:
            _qshmem_uint_get_retry(
                scratch.unsafe_offset(p).as_unsafe_any_origin(),
                tail.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                1,
                Int32(p),
            )
        else:
            _qshmem_get_nbi_retry(
                scratch.unsafe_offset(p)
                .unsafe_bitcast[UInt8]()
                .as_unsafe_any_origin(),
                tail.as_unsafe_any_origin(),
                4,
                Int32(p),
            )


def qshmem_allreduce_2stage_put_kernel[
    dtype: DType, level: Int = 0
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signal_slot: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`qshmem_allreduce_2stage_kernel` with both stages pushed to the peers
    rather than pulled from them.

    Stage 1: every rank stages its contribution into the raw slot, puts
    partition `k` into landing slot `pe` of peer `k`, and sends READY. Each
    rank then reduces its own partition into its raw slot. Stage 2: every
    rank puts its reduced partition into the same place in each peer's raw
    slot and sends READY2; each rank copies partition `p` out once READY2
    from `p` arrives.

    Runs on aic200 only: aic100 puts have a hardware bug and are slower
    than gets.

    Uses the DATA region, header and signal words of the get kernel, with
    the same meaning of a sequence-valued signal. Before its first put to
    peer `k`, a rank waits for ENTERED from `k` for this call. That one wait
    makes every put safe:

    - `k` has attached its DATA region, so the put cannot fault the device
      (see `qshmem_allreduce_put_body`).
    - `k` has retired the previous call, so nothing it still reads is
      overwritten.

    Inside a call, a stage-2 put to `k` lands on the raw partition that `k`
    staged for this rank, and it starts only after READY from `k`, which `k`
    sends once that partition has landed here. Before each READY and READY2
    the rank confirms its puts (`_ar2_confirm_puts`). There is no DONE
    round: no peer reads this rank's memory.
    """
    var signals = signal_slot.unsafe_offset(level * _AR_SIGNAL_LEVEL_WORDS)
    var thread_id = Int(npu_thread_idx())
    var core_id = Int(npu_core_idx())
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var worker_id = core_id * _AR_NUM_COMPUTE_THREADS + thread_id
    var is_lead = core_id == 0 and thread_id == 0

    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()
    var nbytes = UInt32(header.unsafe_offset(1)[])
    var nelems = Int(nbytes) // size_of[dtype]()
    var seq: UInt32 = 0

    if is_lead:
        seq = header[] + 1
        header[] = seq
        header.unsafe_offset(_AR_HEADER_PE_WORD)[] = UInt32(qshmem_my_pe())
        header.unsafe_offset(_AR_HEADER_NPES_WORD)[] = UInt32(qshmem_n_pes())
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])

    comptime slot_bytes = QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES
    var part_elems = _ar2_part_elems(nelems, n_pes)
    var part_stride = Int(slot_bytes // 2) // size_of[dtype]()
    var raw = data.unsafe_offset(Int(_AR2_RAW_OFFSET)).unsafe_bitcast[
        Scalar[dtype]
    ]()
    var landings = data.unsafe_offset(
        Int(_AR2_RAW_OFFSET + slot_bytes)
    ).unsafe_bitcast[Scalar[dtype]]()
    # Landing slot `pe` takes no put, since no rank sends to itself.
    var scratch = landings.unsafe_offset(pe * part_stride).unsafe_bitcast[
        UInt32
    ]()

    if is_lead:
        for i in range(1, n_pes):
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_AR2_SIGNAL_ENTERED_BASE + pe),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(_ar_put_peer(pe, i, n_pes)),
            )

        # Partition `pe` is not staged: the local reduce reads it from
        # `input`.
        var stage_handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        for i in range(1, n_pes):
            var k = _ar_put_peer(pe, i, n_pes)
            var k_count = _ar2_part_count(k, nelems, part_elems)
            if k_count == 0:
                continue
            stage_handles[k] = DMAOps.submit_linear(
                UInt32(0),
                input.unsafe_offset(k * part_elems).unsafe_bitcast[UInt8](),
                UInt32(k_count * size_of[dtype]()),
                raw.unsafe_offset(k * part_elems).unsafe_bitcast[UInt8](),
                True,
                0,
            )
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED

        # Peer `i` goes to `_ar_put_peer(pe, i, n_pes)`, so the `i`-th put of
        # every rank has a different target.
        var landing_pe = landings.unsafe_offset(
            pe * part_stride
        ).unsafe_bitcast[UInt8]()
        for i in range(1, n_pes):
            var k = _ar_put_peer(pe, i, n_pes)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_ENTERED_BASE + UInt32(k)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _AR2_SIGNAL_ENTERED_BASE + k
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
            var k_count = _ar2_part_count(k, nelems, part_elems)
            if k_count == 0:
                continue
            _ = DMAOps.wait(stage_handles[k])
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_GET_BASE + UInt32(k)
            _qshmem_put_nbi_retry(
                landing_pe.as_unsafe_any_origin(),
                raw.unsafe_offset(k * part_elems)
                .unsafe_bitcast[UInt8]()
                .as_unsafe_any_origin(),
                UInt32(k_count * size_of[dtype]()),
                Int32(k),
            )
        _ar2_confirm_puts[dtype](
            scratch, landing_pe, pe, n_pes, nelems, part_elems, False
        )
        for i in range(1, n_pes):
            var k = _ar_put_peer(pe, i, n_pes)
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_AR2_SIGNAL_READY_BASE + pe),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(k),
            )
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(k)

        for i in range(1, n_pes):
            var p = _ar_put_peer(pe, i, n_pes)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _AR2_SIGNAL_READY_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE

    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    var own_count = _ar2_part_count(pe, nelems, part_elems)
    var red_start, red_count = _ar_worker_span(own_count, worker_id, n_workers)
    if red_count > 0:
        _ar2_reduce_partition(
            input.unsafe_offset(
                pe * part_elems + red_start
            ).as_unsafe_any_origin(),
            landings.unsafe_offset(red_start).as_unsafe_any_origin(),
            part_stride,
            n_pes,
            pe,
            raw.unsafe_offset(
                pe * part_elems + red_start
            ).as_unsafe_any_origin(),
            red_count,
        )

    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    if is_lead:
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_REDUCED
        var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)
        var reduced = raw.unsafe_offset(pe * part_elems).unsafe_bitcast[UInt8]()
        if own_count > 0:
            for i in range(1, n_pes):
                var p = _ar_put_peer(pe, i, n_pes)
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_GET2_BASE + UInt32(p)
                _qshmem_put_nbi_retry(
                    reduced.as_unsafe_any_origin(),
                    reduced.as_unsafe_any_origin(),
                    UInt32(own_count * size_of[dtype]()),
                    Int32(p),
                )
            handles[pe] = DMAOps.submit_linear(
                UInt32(0),
                reduced,
                UInt32(own_count * size_of[dtype]()),
                output.unsafe_offset(pe * part_elems).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            pending[pe] = True
            _ar2_confirm_puts[dtype](
                scratch, reduced, pe, n_pes, nelems, part_elems, True
            )
        for i in range(1, n_pes):
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_AR2_SIGNAL_READY2_BASE + pe),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(_ar_put_peer(pe, i, n_pes)),
            )

        # Peer `p` puts its partition into the raw slot at the offset it
        # takes in `output`.
        for i in range(1, n_pes):
            var p = _ar_put_peer(pe, i, n_pes)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_READY2_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _AR2_SIGNAL_READY2_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
            var p_count = _ar2_part_count(p, nelems, part_elems)
            if p_count == 0:
                continue
            handles[p] = DMAOps.submit_linear(
                UInt32(0),
                raw.unsafe_offset(p * part_elems).unsafe_bitcast[UInt8](),
                UInt32(p_count * size_of[dtype]()),
                output.unsafe_offset(p * part_elems).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            pending[p] = True

        for p in range(n_pes):
            if pending[p]:
                _ = DMAOps.wait(handles[p])
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_WROTE_OUTPUT
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


@inline(.always)
def _ar2pp_put[
    dtype: DType
](
    base: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst_off: Int,
    count: Int,
    k: Int,
    mut tails: Array[Int, _QSHMEM_AR_MAX_RANKS],
):
    """Puts `count` elements from `base + src_off` to `base + dst_off` on
    peer `k`, and records the byte offset of the put's last word for
    `_ar2pp_confirm`."""
    var nbytes = count * size_of[dtype]()
    _qshmem_put_nbi_retry(
        base.unsafe_offset(dst_off)
        .unsafe_bitcast[UInt8]()
        .as_unsafe_any_origin(),
        base.unsafe_offset(src_off)
        .unsafe_bitcast[UInt8]()
        .as_unsafe_any_origin(),
        UInt32(nbytes),
        Int32(k),
    )
    tails[k] = dst_off * size_of[dtype]() + (nbytes - 1) // 4 * 4


@inline(.always)
def _ar2pp_confirm(
    base: MutPointer[UInt8, MutUnsafeAnyOrigin],
    scratch: MutPointer[UInt32, MutUnsafeAnyOrigin],
    mut tails: Array[Int, _QSHMEM_AR_MAX_RANKS],
    pe: Int,
    n_pes: Int,
):
    """Returns once every put recorded in `tails` has landed, and clears
    `tails`.

    Reads back the last word put to each peer, as `_ar2_confirm_puts` does:
    a get from a peer is ordered behind the earlier puts to it, and the last
    read-back, which blocks, completes the earlier ones.
    """
    var final_peer = -1
    for i in range(1, n_pes):
        var p = _ar_put_peer(pe, i, n_pes)
        if tails[p] >= 0:
            final_peer = p
    for i in range(1, n_pes):
        var p = _ar_put_peer(pe, i, n_pes)
        if tails[p] < 0:
            continue
        var tail = base.unsafe_offset(tails[p])
        if p == final_peer:
            _qshmem_uint_get_retry(
                scratch.unsafe_offset(p).as_unsafe_any_origin(),
                tail.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
                1,
                Int32(p),
            )
        else:
            _qshmem_get_nbi_retry(
                scratch.unsafe_offset(p)
                .unsafe_bitcast[UInt8]()
                .as_unsafe_any_origin(),
                tail.as_unsafe_any_origin(),
                4,
                Int32(p),
            )
        tails[p] = -1


def qshmem_allreduce_2stage_put_pipe_kernel[
    dtype: DType,
    level: Int = 0,
    q_max: Int = 1,
    piece_elems: Int = _AR2_PIPE_PIECE_ELEMS,
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signal_slot: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`qshmem_allreduce_2stage_pipe_kernel` with both stages put to the peers,
    as in `qshmem_allreduce_2stage_put_kernel`.

    Chunks, pieces, units and signal values are those of the get pipeline.
    Chunk `c` uses set `c % 2`. A set holds three regions, at the same offsets
    on every rank:

    - stage: the chunk's input, DMA-staged, partition `k` at its chunk offset.
      It is the source of the stage-1 put to peer `k`.
    - result: the reduced partitions at their chunk offsets. This rank's
      reduce writes partition `pe`, and peer `p`'s stage-2 put writes
      partition `p`. The output copies read it.
    - landings: slot `p` takes peer `p`'s stage-1 put of partition `pe`.

    Per unit `u`, the lead:

    1. puts stage 1 of unit u+1, without waiting for it;
    2. waits for READY(u) from every peer, then all workers reduce unit u;
    3. puts stage 2 of unit u, confirms every put of steps 1 and 3
       (`_ar2pp_confirm`), and sends READY(u+1) and READY2(u);
    4. as READY2(u) arrives from each peer, copies its partition out.

    The wire carries stage 1 of u+1 while u reduces.

    Slot reuse. Chunk c+2 reuses the set of chunk c:

    - Stage region: chunk c+2 is staged once the stage-1 puts of chunk c's
      last unit are confirmed, which is the last read of it.
    - Landings of peer `k`: the stage-1 put of a unit of chunk c+2 follows
      READY2 from `k` of chunk c's last unit, since that unit is at least two
      units earlier. `k` sends READY2 after its reduce of the unit.
    - Result region: peer `p` puts stage 2 of a unit only after READY of that
      unit, which this rank sends once the output copies of the piece's
      previous occupant are complete. The reduce of the unit follows the
      same wait.

    ENTERED is sent once per call. Before its first put to peer `k`, the lead
    waits for ENTERED from `k`, so `k` has attached its DATA region and has
    finished the previous call. There is no DONE round: the last READY2 from
    a peer follows the confirmation of its last put here.
    """
    comptime R = _QSHMEM_AR_MAX_RANKS
    comptime slot_elems = Int(QSHMEM_ALLREDUCE_2STAGE_MAX_BYTES) // size_of[
        dtype
    ]()

    var signals = signal_slot.unsafe_offset(level * _AR_SIGNAL_LEVEL_WORDS)
    var thread_id = Int(npu_thread_idx())
    var core_id = Int(npu_core_idx())
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var worker_id = core_id * _AR_NUM_COMPUTE_THREADS + thread_id
    var is_lead = core_id == 0 and thread_id == 0

    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()

    var nelems = Int(UInt32(header.unsafe_offset(1)[])) // size_of[dtype]()
    var chunk_elems = _ar2_pipe_chunk_elems(nelems)
    var n_chunks = max(1, ceildiv(nelems, chunk_elems))
    var n_last = nelems - (n_chunks - 1) * chunk_elems
    var q_last = _ar2p_pieces(n_last, n_chunks, q_max, piece_elems)
    var q_full = q_last
    if n_chunks > 1:
        q_full = _ar2p_pieces(chunk_elems, n_chunks, q_max, piece_elems)
    var n_units = (n_chunks - 1) * q_full + q_last

    var seq0: UInt32 = 0
    if is_lead:
        seq0 = header[]
        header[] = seq0 + UInt32(n_units)
        header.unsafe_offset(_AR_HEADER_PE_WORD)[] = UInt32(qshmem_my_pe())
        header.unsafe_offset(_AR_HEADER_NPES_WORD)[] = UInt32(qshmem_n_pes())
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
    var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])

    # Landing slots hold one partition of a full slot, the largest any chunk
    # has. Both sets and the read-back words fit `_ar2_pipe_data_buf_bytes`.
    var land_stride = _ar2_part_elems(slot_elems, n_pes)
    var set_elems = 2 * slot_elems + n_pes * land_stride
    var base_u8 = data.unsafe_offset(Int(_AR2_RAW_OFFSET))
    var base = base_u8.unsafe_bitcast[Scalar[dtype]]()
    var scratch = base.unsafe_offset(2 * set_elems).unsafe_bitcast[UInt32]()

    var stg_h = Array[UInt32, 2 * q_max * R](fill=0)
    var stg_p = Array[Bool, 2 * q_max * R](fill=False)
    var co_h = Array[UInt32, 2 * q_max * R](fill=0)
    var co_p = Array[Bool, 2 * q_max * R](fill=False)
    var tails = Array[Int, R](fill=-1)

    @inline(.always)
    def unit(v: Int) {imm} -> _Ar2PipeUnit:
        return _ar2p_unit(
            v, nelems, chunk_elems, n_chunks, q_full, q_last, n_pes
        )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def stage(
        c: Int,
    ) {
        mut stg_h,
        mut stg_p,
        imm unit,
        imm input,
        imm base,
        imm chunk_elems,
        imm set_elems,
        imm q_full,
        imm pe,
        imm n_pes,
    }:
        var first = unit(c * q_full)
        _ar2p_stage_chunk[dtype, q_max](
            input.unsafe_offset(c * chunk_elems),
            base.unsafe_offset((c & 1) * set_elems),
            stg_h,
            stg_p,
            c & 1,
            pe,
            n_pes,
            first,
        )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def put_stage1(
        T: _Ar2PipeUnit,
    ) {
        mut stg_h,
        mut stg_p,
        mut tails,
        imm header,
        imm base,
        imm set_elems,
        imm land_stride,
        imm pe,
        imm n_pes,
    }:
        """Puts this rank's piece of every peer's partition of unit `T`."""
        var s = T.c & 1
        for i in range(1, n_pes):
            var k = _ar_put_peer(pe, i, n_pes)
            var h = (s * q_max + T.q) * R + k
            if stg_p[h]:
                _ = DMAOps.wait(stg_h[h])
                stg_p[h] = False
            var k_count = T.count(k)
            if k_count == 0:
                continue
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_GET_BASE + UInt32(k)
            _ar2pp_put[dtype](
                base,
                s * set_elems + k * T.part + T.start(),
                s * set_elems + 2 * slot_elems + pe * land_stride + T.start(),
                k_count,
                k,
                tails,
            )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def release(
        T: _Ar2PipeUnit,
    ) {
        mut co_h,
        mut co_p,
        mut stage,
        imm signals_any,
        imm seq0,
        imm n_chunks,
        imm q_full,
        imm pe,
        imm n_pes,
    }:
        """Readies the result region for unit `T`, then sends READY of it.
        Stages chunk c+2 once the stage-1 puts of chunk c are confirmed."""
        var s = T.c & 1
        # The last chunk's pieces are laid out for its own, possibly shorter,
        # partitions, so they can overlap any piece of the chunk before.
        var q_lo = T.q
        var q_hi = T.q + 1
        if n_chunks > 1 and T.c == n_chunks - 1:
            q_lo = 0
            q_hi = q_max
        _ar2p_wait_copies[q_max](co_h, co_p, s, q_lo, q_hi, 0, n_pes)
        if T.q == T.q_count - 1 and T.c + 2 < n_chunks:
            stage(T.c + 2)
        _ar2p_signal_peers(
            signals_any,
            _AR2_SIGNAL_READY_BASE,
            pe,
            n_pes,
            seq0 + 1 + UInt32(T.c * q_full + T.q),
        )

    if is_lead:
        var v0 = seq0 + 1
        _ar2p_signal_peers(signals_any, _AR2_SIGNAL_ENTERED_BASE, pe, n_pes, v0)
        stage(0)
        if n_chunks > 1:
            stage(1)
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED
        for i in range(1, n_pes):
            var k = _ar_put_peer(pe, i, n_pes)
            header.unsafe_offset(
                _AR_PROGRESS_WORD
            )[] = _AR_PROGRESS_WAIT_PEER_ENTERED_BASE + UInt32(k)
            _ar2p_wait_peer(signals_any, _AR2_SIGNAL_ENTERED_BASE, k, v0)
        var u0 = unit(0)
        put_stage1(u0)
        _ar2pp_confirm(base_u8, scratch, tails, pe, n_pes)
        release(u0)

    for u in range(n_units):
        var U = unit(u)
        var s = U.c & 1
        var v_u = seq0 + 1 + UInt32(u)
        var po = U.start()
        var result_s = base.unsafe_offset(s * set_elems + slot_elems)
        var land_s = base.unsafe_offset(s * set_elems + 2 * slot_elems)
        var out_c = output.unsafe_offset(U.c * chunk_elems)

        if is_lead:
            if u + 1 < n_units:
                put_stage1(unit(u + 1))
            for i in range(1, n_pes):
                var p = _ar_put_peer(pe, i, n_pes)
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
                _ar2p_wait_peer(signals_any, _AR2_SIGNAL_READY_BASE, p, v_u)
            header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE

        sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())
        var my_count = U.count(pe)
        var red_start, red_count = _ar_worker_span(
            my_count, worker_id, n_workers
        )
        if red_count > 0:
            _ar2_reduce_partition(
                input.unsafe_offset(
                    U.c * chunk_elems + pe * U.part + po + red_start
                ).as_unsafe_any_origin(),
                land_s.unsafe_offset(po + red_start).as_unsafe_any_origin(),
                land_stride,
                n_pes,
                pe,
                result_s.unsafe_offset(
                    pe * U.part + po + red_start
                ).as_unsafe_any_origin(),
                red_count,
            )
        sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

        if is_lead:
            header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_REDUCED
            var own_off = s * set_elems + slot_elems + pe * U.part + po
            if my_count > 0:
                for i in range(1, n_pes):
                    var p = _ar_put_peer(pe, i, n_pes)
                    header.unsafe_offset(
                        _AR_PROGRESS_WORD
                    )[] = _AR_PROGRESS_GET2_BASE + UInt32(p)
                    _ar2pp_put[dtype](
                        base, own_off, own_off, my_count, p, tails
                    )
                _ar2p_copy_out[dtype, q_max](
                    base.unsafe_offset(own_off),
                    out_c.unsafe_offset(pe * U.part + po),
                    my_count,
                    co_h,
                    co_p,
                    (s * q_max + U.q) * R + pe,
                )
            _ar2pp_confirm(base_u8, scratch, tails, pe, n_pes)
            if u + 1 < n_units:
                release(unit(u + 1))
            _ar2p_signal_peers(
                signals_any, _AR2_SIGNAL_READY2_BASE, pe, n_pes, v_u
            )

            for i in range(1, n_pes):
                var p = _ar_put_peer(pe, i, n_pes)
                header.unsafe_offset(
                    _AR_PROGRESS_WORD
                )[] = _AR_PROGRESS_WAIT_PEER_READY2_BASE + UInt32(p)
                _ar2p_wait_peer(signals_any, _AR2_SIGNAL_READY2_BASE, p, v_u)
                var p_count = U.count(p)
                if p_count == 0:
                    continue
                _ar2p_copy_out[dtype, q_max](
                    result_s.unsafe_offset(p * U.part + po),
                    out_c.unsafe_offset(p * U.part + po),
                    p_count,
                    co_h,
                    co_p,
                    (s * q_max + U.q) * R + p,
                )

    if is_lead:
        _ar2p_wait_copies[q_max](co_h, co_p, 0, 0, q_max, 0, n_pes)
        _ar2p_wait_copies[q_max](co_h, co_p, 1, 0, q_max, 0, n_pes)
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_WROTE_OUTPUT
        header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


def qshmem_allgather_kernel[
    dtype: DType, level: Int = 0
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out0: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out1: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out2: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out3: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out4: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out5: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out6: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out7: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out8: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out9: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out10: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out11: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out12: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out13: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out14: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out15: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signal_slot: MutPointer[UInt32, MutUnsafeAnyOrigin],
    nbytes: Int,
):
    """Gathers every rank's contribution into per-rank output buffers: the 1-stage
    allreduce protocol minus the reduction. Outputs beyond `n_pes` are dummies;
    `nbytes` is an inline scalar, so alternating payload sizes never drain."""
    var signals = signal_slot.unsafe_offset(level * _AR_SIGNAL_LEVEL_WORDS)
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())

    var outs: Array[
        MutPointer[Scalar[dtype], MutUnsafeAnyOrigin], _AG_KERNEL_OUTS
    ] = [
        out0,
        out1,
        out2,
        out3,
        out4,
        out5,
        out6,
        out7,
        out8,
        out9,
        out10,
        out11,
        out12,
        out13,
        out14,
        out15,
    ]

    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()

    var seq = header[] + 1
    header[] = seq
    var nelems = nbytes // size_of[dtype]()

    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER

    var slot_elems = Int(QSHMEM_ALLGATHER_MAX_BYTES) // size_of[dtype]()
    var slots = data.unsafe_offset(Int(_AG_SLOTS_OFFSET)).unsafe_bitcast[
        Scalar[dtype]
    ]()
    _ar_copy(slots.unsafe_offset(pe * slot_elems), input, nelems)
    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED

    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_AG_SIGNAL_READY_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

    # Entry barrier — see the 1-stage kernel.
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _AG_SIGNAL_READY_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )

    var nwords = UInt32((nelems * size_of[dtype]() + 3) // 4)
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
        var slot = slots.unsafe_offset(p * slot_elems).unsafe_bitcast[UInt32]()
        _qshmem_uint_get_retry(
            slot.as_unsafe_any_origin(),
            slot.as_unsafe_any_origin(),
            nwords,
            Int32(p),
        )

    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_AG_SIGNAL_DONE_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _AG_SIGNAL_DONE_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE

    for r in range(n_pes):
        _ar_copy(
            outs[r],
            slots.unsafe_offset(r * slot_elems).as_unsafe_any_origin(),
            nelems,
        )
    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_WROTE_OUTPUT

    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


def _ag_copy_rows[
    dtype: DType
](
    dest: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dest_stride: Int,
    src: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_stride: Int,
    rows: Int,
    cols: Int,
):
    """Copies a `rows x cols` block between two row-strided layouts.

    `_ar_copy`'s vector accesses assume only element alignment, so a row may
    start at any element offset.
    """
    for i in range(rows):
        _ar_copy(
            dest.unsafe_offset(i * dest_stride),
            src.unsafe_offset(i * src_stride),
            cols,
        )


def qshmem_allgather_concat_kernel[
    dtype: DType, level: Int = 0
](
    input: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signal_slot: MutPointer[UInt32, MutUnsafeAnyOrigin],
    rows: Int,
    cols: Int,
    in_stride: Int,
    place: Int,
    out_stride: Int,
):
    """Gathers every rank's contribution into one concatenated output.

    The same protocol as `qshmem_allgather_kernel`, which this replaces for
    `mo.distributed.allgather.concat`. The launcher points `input` and
    `output` at the first element of this call's block; the block is
    `rows x cols` elements (`rows` is a launch argument, so a size change
    needs no host header write and no drain), whose rows are `in_stride`
    elements apart in `input`. Rank `r`'s rows land `r * place` elements into
    each output row, the output rows being `out_stride` apart. A flat gather
    has `in_stride == place` and `out_stride == n_pes * place`, so a gather
    along axis 0 is the one-row case and a gather along an inner axis
    interleaves the pieces row by row. The levels of a two-level gather widen
    the block to a whole group's pieces, which is why the three strides are
    separate.
    """
    var signals = signal_slot.unsafe_offset(level * _AR_SIGNAL_LEVEL_WORDS)
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())

    var signals_any = signals.as_unsafe_any_origin()
    var header = data.unsafe_bitcast[UInt32]()

    var seq = header[] + 1
    header[] = seq

    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_ENTER

    var slot_elems = Int(QSHMEM_ALLGATHER_MAX_BYTES) // size_of[dtype]()
    var slots = data.unsafe_offset(Int(_AG_SLOTS_OFFSET)).unsafe_bitcast[
        Scalar[dtype]
    ]()
    _ag_copy_rows(
        slots.unsafe_offset(pe * slot_elems).as_unsafe_any_origin(),
        cols,
        input,
        in_stride,
        rows,
        cols,
    )
    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_SLOT_PUBLISHED

    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_AG_SIGNAL_READY_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

    # Entry barrier -- see the 1-stage kernel.
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _AG_SIGNAL_READY_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )

    var nwords = UInt32(ceildiv(rows * cols * size_of[dtype](), 4))
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
        var slot = slots.unsafe_offset(p * slot_elems).unsafe_bitcast[UInt32]()
        _qshmem_uint_get_retry(
            slot.as_unsafe_any_origin(),
            slot.as_unsafe_any_origin(),
            nwords,
            Int32(p),
        )

    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_AG_SIGNAL_DONE_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _AR_PROGRESS_WORD
        )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _AG_SIGNAL_DONE_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_GETS_DONE

    for r in range(n_pes):
        _ag_copy_rows(
            output.unsafe_offset(r * place),
            out_stride,
            slots.unsafe_offset(r * slot_elems).as_unsafe_any_origin(),
            cols,
            rows,
            cols,
        )
    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_WROTE_OUTPUT

    header.unsafe_offset(_AR_PROGRESS_WORD)[] = _AR_PROGRESS_DONE


def _qshmem_allreduce_zero_signal_kernel[
    level: Int
](signals: MutPointer[UInt32, MutUnsafeAnyOrigin],):
    """Zeroes the SIGNAL buffer from NSP0.

    SIGNAL buffers reject host-DMA copies (see the module docstring), so
    the epoch-gated protocol's one-time zero-fill -- every `data_ready` /
    `read_done` slot must start at 0 -- runs as its own tiny device-side
    kernel instead of a host `qaic_copy_jit_buffer` call. Only `level`'s
    half, since the other level's communicator may be live.
    """
    # The highest range is the SP all-to-all's DONE, at 25 x max ranks
    # (`qshmem_sp.mojo`).
    comptime assert (
        26 * _QSHMEM_AR_MAX_RANKS <= _AR_SIGNAL_LEVEL_WORDS
    ), "the SIGNAL map no longer fits one level's half"
    comptime first = level * _AR_SIGNAL_LEVEL_WORDS
    for i in range(first, first + _AR_SIGNAL_LEVEL_WORDS):
        signals.unsafe_offset(i)[] = UInt32(0)


# ===-----------------------------------------------------------------------===#
# Expert- and sequence-parallel regions
# ===-----------------------------------------------------------------------===#

comptime _SP_HEADER_BYTES: Int = 4096
"""Header ahead of the `sp_data` blocks: the SP kernels' sequence counters and
progress marker. A whole page: block 0 starts page-aligned, and every block
HVX-aligned."""

comptime _EP_HEADER_BYTES: Int = 1 << 16
"""Header ahead of the `ep_data` areas: `_EP_HEADER_WORDS_BYTES` of the EP
kernels' sequence counters and status words, then the dispatch's routing
tables (`_ep_stab_offset`, `_ep_ptab_offset`, `_ep_seg_offset`,
`_ep_pull_offset`)."""

comptime _EP_HEADER_WORDS_BYTES: Int = 128
"""The `ep_data` header's scalar words, ahead of its tables."""


@inline(.always)
def _ep_stab_offset() -> Int:
    """`ep_data` offset of `STAB[E][2]`, the `(start, valid)` pair a rank
    publishes for each global expert's segment of its routed rows."""
    return _EP_HEADER_WORDS_BYTES


@inline(.always)
def _ep_ptab_offset(n_experts: Int) -> Int:
    """`ep_data` offset of `PTAB[N][L][2]`, where a rank lands its peers'
    `STAB` entries for its own `L` experts. After the dispatch the block of
    every source holds its checked entries, a dropped source's counts zero,
    for the combine."""
    return align_up(_ep_stab_offset() + 8 * n_experts, 128)


@inline(.always)
def _ep_seg_offset(n_experts: Int) -> Int:
    """`ep_data` offset of `SEG[L][N][3]`, the `(rows, tokens row, source
    row)` of every (local expert, source rank) segment a dispatch received,
    kept for the combine that sends it back.

    The source row of a rank's own segment is its row in `permutated_states`
    (and area A). A peer `s`'s is its row in this rank's area B block `s`:
    the segment's start in `s`'s rows minus `lo_s`, the start of the first
    non-empty segment `s` holds for this rank's experts, where the pull from
    `s` began. A consumer recomputes `lo_s` by the same rule."""
    return align_up(_ep_ptab_offset(n_experts) + 8 * n_experts, 128)


@inline(.always)
def _ep_pull_offset(n_experts: Int) -> Int:
    """`ep_data` offset of `PULL[N][L+1][2]`, where a dispatch's table gets
    land: from each peer, its `STAB` entries for this rank's `L` experts and
    the entry after them, whose start bounds the last of them. The entries
    move on to `PTAB` once checked."""
    return align_up(_ep_seg_offset(n_experts) + 12 * n_experts, 128)


@inline(.always)
def _ep_tables_end(n_experts: Int) -> Int:
    """End of the `ep_data` header tables. `N*L == E`, so the rank count
    drops out of every table size but `PULL`'s, which is sized for the most
    ranks."""
    return _ep_pull_offset(n_experts) + 8 * (n_experts + _QSHMEM_AR_MAX_RANKS)


struct QshmemEpConfig(TrivialRegisterPassable, Writable):
    """Sizes the expert- and sequence-parallel qshmem regions.

    Field names follow the upstream EP config. A row is `hidden_size` fp16
    elements. With `N` ranks, `M = max_tokens_per_rank`, `k = top_k` and
    `L = n_experts // N` local experts:

    * `sp_data`: header, then `2*N` blocks of `M` rows. The allgather uses
      blocks `[0, N)`, block `p` holding rank `p`'s rows; the reduce-scatter
      stages into the other `N` and lands in the allgather's.
    * `ep_data`: header (with the dispatch's routing tables, which must fit
      it), area A of `max(M*k, N*M)` rows (dispatch staging, combine
      landing), then area B of `N` blocks of `M*min(k, L)` rows, one per
      source rank (dispatch landing, combine staging).

    Every block and area is rounded to 128 bytes so each starts HVX-aligned.
    """

    var hidden_size: Int
    var top_k: Int
    var n_experts: Int
    var max_tokens_per_rank: Int
    var ep_rows: Int
    """Rows per rank the `ep_data` areas hold; 0 means `max_tokens_per_rank`.
    A user of `sp_data` alone sets it to 1 to leave `ep_data` a header."""

    def __init__(
        out self,
        hidden_size: Int,
        top_k: Int,
        n_experts: Int,
        max_tokens_per_rank: Int,
        ep_rows: Int = 0,
    ):
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.n_experts = n_experts
        self.max_tokens_per_rank = max_tokens_per_rank
        self.ep_rows = ep_rows

    def ep_tokens(self) -> Int:
        return self.ep_rows if self.ep_rows > 0 else self.max_tokens_per_rank

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "(hidden_size=",
            self.hidden_size,
            ", top_k=",
            self.top_k,
            ", n_experts=",
            self.n_experts,
            ", max_tokens_per_rank=",
            self.max_tokens_per_rank,
            ")",
        )

    def row_bytes(self) -> Int:
        return self.hidden_size * _AR_EXCHANGE_ELEM_BYTES

    def sp_block_bytes(self) -> Int:
        return align_up(self.max_tokens_per_rank * self.row_bytes(), 128)

    def sp_data_bytes(self, n_ranks: Int) -> Int:
        return _SP_HEADER_BYTES + 2 * n_ranks * self.sp_block_bytes()

    def ep_area_a_bytes(self, n_ranks: Int) -> Int:
        var m = self.ep_tokens()
        return align_up(
            max(m * self.top_k, n_ranks * m) * self.row_bytes(), 128
        )

    def ep_area_b_block_bytes(self, n_ranks: Int) -> Int:
        var local_experts = self.n_experts // n_ranks
        return align_up(
            self.ep_tokens()
            * min(self.top_k, local_experts)
            * self.row_bytes(),
            128,
        )

    def ep_data_bytes(self, n_ranks: Int) -> Int:
        return (
            _EP_HEADER_BYTES
            + self.ep_area_a_bytes(n_ranks)
            + n_ranks * self.ep_area_b_block_bytes(n_ranks)
        )

    def fits_within(self, allocated: Self, n_ranks: Int) -> Bool:
        """Whether regions laid out for `allocated` hold this config.

        The kernels address the regions with the allocated layout, so every
        block and area must fit, not just the region totals.
        """
        return (
            self.sp_block_bytes() <= allocated.sp_block_bytes()
            and self.ep_area_a_bytes(n_ranks)
            <= allocated.ep_area_a_bytes(n_ranks)
            and self.ep_area_b_block_bytes(n_ranks)
            <= allocated.ep_area_b_block_bytes(n_ranks)
        )

    def validate(self, n_ranks: Int) raises:
        if (
            self.hidden_size <= 0
            or self.top_k <= 0
            or self.max_tokens_per_rank <= 0
        ):
            raise Error("qshmem EP config needs positive sizes, got ", self)
        if self.n_experts < n_ranks or self.n_experts % n_ranks != 0:
            raise Error(
                (
                    "qshmem EP config: n_experts must be a positive multiple of"
                    " the rank count "
                ),
                n_ranks,
                ", got ",
                self,
            )
        if self.top_k > self.n_experts:
            raise Error("qshmem EP config: top_k exceeds n_experts, got ", self)
        if self.hidden_size % 2 != 0:
            raise Error(
                (
                    "qshmem EP config: hidden_size must be even, since the"
                    " qshmem get moves whole words; got "
                ),
                self,
            )
        if _ep_tables_end(self.n_experts) > _EP_HEADER_BYTES:
            raise Error(
                "qshmem EP config: the routing tables for ",
                self.n_experts,
                " experts need ",
                _ep_tables_end(self.n_experts),
                " bytes of the ",
                _EP_HEADER_BYTES,
                "-byte ep_data header, got ",
                self,
            )


# ===-----------------------------------------------------------------------===#
# Per-process qshmem allreduce state cache (comm + buffers)
# ===-----------------------------------------------------------------------===#


struct _QshmemAllReduceSet(Movable):
    """Process-global per-rank qshmem allreduce state for one rank count.

    Mirrors `_QcclCommSet`'s rank-0-mints-`unique_id` + two-barrier
    rendezvous, but additionally caches each rank's DATA/SIGNAL buffers,
    plus a `call_seq` arrival counter shared by every rank of this group
    (see `qshmem_allreduce_1stage` for how it derives a per-call epoch every
    rank agrees on without an extra barrier).

    The EP/SP regions exist only in a set that `qshmem_setup` created with an
    EP config; the collectives that need them raise on a set without them
    rather than grow it, since a qshmem allocation is collective and must
    happen in the same order on every rank.

    No region depends on the element type: each collective compiles its
    kernel for its caller's dtype and records payload sizes in bytes, so
    callers of every dtype share one set.
    """

    var n_ranks: UInt32
    var signal_level: Int
    """Which half of the SoC's SIGNAL words this group uses
    (`_qshmem_signal_level`)."""
    var arrive1: UInt32
    var arrive2: UInt32
    var ready: UInt32
    var name: String
    """The set's process-global name (`_qshmem_set_name`), fixed once the set
    is published."""
    var retired_by: UInt64
    """The address of the set that took over this set's SIGNAL level on one of
    its devices (`_qshmem_take_level`), or 0. A retired set must not run
    again."""
    var call_seq: UInt32
    var unique_id: QAicQshmemUniqueId
    var comms: Array[QAicQshmemComm, _QSHMEM_AR_MAX_RANKS]
    var header_nbytes: Array[UInt32, _QSHMEM_AR_MAX_RANKS]
    var data_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var tcm_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var signal_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var header2_nbytes: Array[UInt32, _QSHMEM_AR_MAX_RANKS]
    var data2_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var ag_data_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var big_arrive1: UInt32
    var big_arrive2: UInt32
    var big_ready: UInt32
    var big_header_nbytes: Array[UInt32, _QSHMEM_AR_MAX_RANKS]
    var big_data_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var profile_calls: UInt32
    var profile_calls2: UInt32
    var drains: Array[UInt32, _QSHMEM_AR_MAX_RANKS]
    var ag_last_nbytes: Array[UInt32, _QSHMEM_AR_MAX_RANKS]
    var has_ep: Bool
    var ep_cfg: QshmemEpConfig
    var sp_data_bytes: UInt64
    var ep_data_bytes: UInt64
    var sp_data_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var ep_data_bufs: Array[QAicBuf, _QSHMEM_AR_MAX_RANKS]
    var ep_dispatch_calls: Array[UInt32, _QSHMEM_AR_MAX_RANKS]
    var ep_combine_calls: Array[UInt32, _QSHMEM_AR_MAX_RANKS]
    var ep_dispatch_rows: Array[Int, _QSHMEM_AR_MAX_RANKS]
    var ep_dispatch_cfg: Array[QshmemEpConfig, _QSHMEM_AR_MAX_RANKS]

    def __init__(
        out self,
        n_ranks: UInt32,
        var unique_id: QAicQshmemUniqueId,
        ep_cfg: Optional[QshmemEpConfig],
    ):
        self.n_ranks = n_ranks
        self.signal_level = 0
        self.arrive1 = 0
        self.arrive2 = 0
        self.ready = 0
        self.name = String()
        self.retired_by = 0
        self.call_seq = 0
        self.unique_id = unique_id^
        self.comms = Array[QAicQshmemComm, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.header_nbytes = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.data_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.tcm_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](uninitialized=True)
        self.signal_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.header2_nbytes = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.data2_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.ag_data_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.big_arrive1 = 0
        self.big_arrive2 = 0
        self.big_ready = 0
        self.big_header_nbytes = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.big_data_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.profile_calls = 0
        self.profile_calls2 = 0
        self.drains = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.ag_last_nbytes = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.has_ep = Bool(ep_cfg)
        self.ep_cfg = ep_cfg.value() if self.has_ep else QshmemEpConfig(
            0, 0, 0, 0
        )
        self.sp_data_bytes = 0
        self.ep_data_bytes = 0
        if self.has_ep:
            self.sp_data_bytes = UInt64(self.ep_cfg.sp_data_bytes(Int(n_ranks)))
            self.ep_data_bytes = UInt64(self.ep_cfg.ep_data_bytes(Int(n_ranks)))
        self.sp_data_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.ep_data_bufs = Array[QAicBuf, _QSHMEM_AR_MAX_RANKS](
            uninitialized=True
        )
        self.ep_dispatch_calls = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.ep_combine_calls = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.ep_dispatch_rows = Array[Int, _QSHMEM_AR_MAX_RANKS](fill=0)
        self.ep_dispatch_cfg = Array[QshmemEpConfig, _QSHMEM_AR_MAX_RANKS](
            fill=QshmemEpConfig(0, 0, 0, 0)
        )


def _spin_barrier(counter: MutPointer[UInt32, MutUnsafeAnyOrigin], n: UInt32):
    _ = Atomic[UInt32].fetch_add(counter, UInt32(1))
    while Atomic[UInt32].load(counter) < n:
        _ = external_call["sched_yield", c_int]()


def _get_or_create_set(
    ctx: DeviceContext,
    name: String,
    rank: UInt32,
    n_ranks: UInt32,
    ep_cfg: Optional[QshmemEpConfig] = None,
    signal_level: Int = 0,
) raises -> MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin]:
    """Returns the process-global allreduce set, creating it on rank 0.

    Only rank 0's `ep_cfg` is used, since it creates the set; every rank of
    one fan-out passes the same one.
    """
    if rank == 0:
        var existing = _get_global_or_null(name)
        if case .some(existing) = existing:
            return existing.unsafe_bitcast[
                _QshmemAllReduceSet
            ]().unsafe_origin_cast[MutUnsafeAnyOrigin]()
        var set = (
            alloc(Layout[_QshmemAllReduceSet](length=1))
            .unsafe_leak()
            .unsafe_origin_cast[MutUnsafeAnyOrigin]()
        )
        set.unsafe_write(
            _QshmemAllReduceSet(n_ranks, qshmem_get_unique_id(ctx), ep_cfg)
        )
        set[].signal_level = signal_level
        set[].name = name.copy()
        external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
            StringSpan(name), set.unsafe_bitcast[NoneType]()
        )
        return set

    while True:
        var published = _get_global_or_null(name)
        if case .some(published) = published:
            return published.unsafe_bitcast[
                _QshmemAllReduceSet
            ]().unsafe_origin_cast[MutUnsafeAnyOrigin]()
        _ = external_call["sched_yield", c_int]()


def _ep_attach_kernel(
    sp_data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    ep_data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Touches nothing: launching it attaches the regions."""
    pass


def _ep_attach_regions(
    ctx: DeviceContext,
    set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin],
    rank: UInt32,
) raises:
    """Attaches this rank's EP/SP regions and SIGNAL buffer to one command of
    their own, before any collective launches with them."""
    comptime kernel = _ep_attach_kernel
    var index = Int(rank)
    comptime _NARGS = 3
    # Mapped once and kept, the only descriptors here that are. Every
    # collective's own descriptors are RESIDENT_CMD_BUF, so without this
    # setup-time mapping the expert-parallel dispatch and combine read
    # garbage from their peers (`test_qshmem_ep_4pe_decode`).
    var descs: List[QAicBufferDescriptor] = [
        _ar_desc(
            set[].sp_data_bufs[index],
            UInt64(0),
            set[].sp_data_bytes,
            QAIC_DEV_BUF_RESIDENT_KEEP,
        ),
        _ar_desc(
            set[].ep_data_bufs[index],
            UInt64(0),
            set[].ep_data_bytes,
            QAIC_DEV_BUF_RESIDENT_KEEP,
        ),
        _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            _AR_SIGNAL_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_KEEP,
        ),
    ]
    qaic_launch[kernel](
        ctx, descs.unsafe_ptr(), _NARGS, 1, SINGLE_THREAD_MASK, wait=True
    )


def _init_rank_state(
    ctx: DeviceContext,
    set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin],
    rank: UInt32,
) raises:
    """One-time per-rank setup: comm and DATA/SIGNAL buffers.

    Zeroes the SIGNAL buffer (`qshmem_malloc` gives no zero-fill guarantee)
    since the epoch-gated protocol depends on every slot starting at 0 --
    via a device-side kernel, since SIGNAL buffers reject host-DMA copies
    (see `_qshmem_allreduce_zero_signal_kernel`).
    """
    var comm = qshmem_comm_init_rank(ctx, set[].unique_id, rank, set[].n_ranks)
    set[].comms[Int(rank)] = comm

    var data_buf = qshmem_malloc(
        ctx,
        comm,
        rank,
        _AR_DATA_BUF_BYTES,
        QSHMEM_ALLOC_DATA,
    )
    # Symmetric VTCM for the 1-stage slots: every stage of that kernel touches
    # them -- the staged contribution, each peer's landing, and the reduce's
    # reads -- so they are the one array worth keeping off device DDR.
    var tcm_buf = qshmem_malloc(
        ctx,
        comm,
        rank,
        _AR_TCM_BUF_BYTES,
        QSHMEM_ALLOC_TCM,
    )
    var signal_buf = qshmem_malloc(
        ctx, comm, rank, _AR_SIGNAL_BUF_BYTES, QSHMEM_ALLOC_SIGNAL
    )
    # Second DATA region for the 2-stage path (multiple DATA allocations per
    # communicator are supported; SIGNAL is one-per-comm and shared, with the
    # 2-stage rounds on their own slot ranges). Allocated eagerly so the
    # collective allocation ORDER is identical on every rank regardless of
    # which path a rank's first call takes.
    var data2_buf = qshmem_malloc(
        ctx,
        comm,
        rank,
        _ar2_pipe_data_buf_bytes(Int(set[].n_ranks)),
        QSHMEM_ALLOC_DATA,
    )
    var ag_data_buf = qshmem_malloc(
        ctx,
        comm,
        rank,
        _AG_DATA_BUF_BYTES,
        QSHMEM_ALLOC_DATA,
    )
    set[].data_bufs[Int(rank)] = data_buf
    set[].tcm_bufs[Int(rank)] = tcm_buf
    set[].signal_bufs[Int(rank)] = signal_buf
    set[].data2_bufs[Int(rank)] = data2_buf
    set[].ag_data_bufs[Int(rank)] = ag_data_buf

    # Last, so a set without them allocates exactly what it always has, in the
    # same order. `has_ep` comes from rank 0's creation of the set, so every
    # rank takes the same branch.
    if set[].has_ep:
        set[].sp_data_bufs[Int(rank)] = qshmem_malloc(
            ctx,
            comm,
            rank,
            set[].sp_data_bytes,
            QSHMEM_ALLOC_DATA,
        )
        set[].ep_data_bufs[Int(rank)] = qshmem_malloc(
            ctx,
            comm,
            rank,
            set[].ep_data_bytes,
            QSHMEM_ALLOC_DATA,
        )

    # One-time header zero-init: word 0 is the device-maintained call counter
    # (the kernel is its only writer after this), word 1 the byte count
    # (host-written on size change), word 2 the progress marker. qshmem_malloc
    # guarantees no zero fill, and the counter scheme requires starting at 0.
    # The whole 128-byte pad, not just the three live words: the phase
    # accumulators live inside it (see AR_PHASE_PROFILE) and qshmem_malloc
    # gives no zero-fill guarantee, so an unzeroed accumulator reads garbage.
    # The 2-stage pad is larger than the 1-stage one (it carries more phase
    # accumulators), so the scratch is sized for the larger and each copy uses
    # its own buffer's pad length.
    comptime _AR_PAD_WORDS = Int(_AR2_RAW_OFFSET) // 4
    var header_init = List[UInt32](length=_AR_PAD_WORDS, fill=0)
    qshmem_copy(
        ctx,
        data_buf,
        header_init.unsafe_ptr().unsafe_bitcast[UInt8](),
        _AR_SLOTS_OFFSET,
        QAIC_COPY_TO_DEVICE,
    )
    qshmem_copy(
        ctx,
        data2_buf,
        header_init.unsafe_ptr().unsafe_bitcast[UInt8](),
        _AR2_RAW_OFFSET,
        QAIC_COPY_TO_DEVICE,
    )
    qshmem_copy(
        ctx,
        ag_data_buf,
        header_init.unsafe_ptr().unsafe_bitcast[UInt8](),
        _AR_SLOTS_OFFSET,
        QAIC_COPY_TO_DEVICE,
    )

    # The EP/SP headers hold device-maintained sequence counters too.
    if set[].has_ep:
        comptime _EP_HEADER_WORDS = _EP_HEADER_BYTES // 8
        var zeros = List[UInt64](length=_EP_HEADER_WORDS, fill=0)
        qshmem_copy(
            ctx,
            set[].sp_data_bufs[Int(rank)],
            zeros.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(_SP_HEADER_BYTES),
            QAIC_COPY_TO_DEVICE,
        )
        qshmem_copy(
            ctx,
            set[].ep_data_bufs[Int(rank)],
            zeros.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(_EP_HEADER_BYTES),
            QAIC_COPY_TO_DEVICE,
        )

    var zero_desc = _ar_desc(
        signal_buf,
        UInt64(0),
        _AR_SIGNAL_BUF_BYTES,
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    if set[].signal_level == 0:
        qaic_launch[_qshmem_allreduce_zero_signal_kernel[0]](
            ctx, Pointer(to=zero_desc), 1, 1, SINGLE_THREAD_MASK, wait=True
        )
    else:
        qaic_launch[_qshmem_allreduce_zero_signal_kernel[1]](
            ctx, Pointer(to=zero_desc), 1, 1, SINGLE_THREAD_MASK, wait=True
        )
    if set[].has_ep:
        _ep_attach_regions(ctx, set, rank)


def _qshmem_signal_level(stride: Int) -> Int:
    """The SIGNAL half a group uses: 0 for a contiguous group, 1 for an evenly
    spaced one. A hierarchical collective's inner groups are contiguous and
    its outer groups spaced, so a SoC's two groups never share words."""
    return 0 if stride == 1 else 1


comptime _QSHMEM_LEVEL_DEVICES = 256
"""The device ids `_qshmem_take_level` can track per SIGNAL level."""


def _qshmem_level_owners_once() -> Array[UInt64, 2 * _QSHMEM_LEVEL_DEVICES]:
    return Array[UInt64, 2 * _QSHMEM_LEVEL_DEVICES](fill=0)


# The address of the set holding each (level, device)'s SIGNAL words, or 0.
# Created under the runtime's global-table lock and updated only by
# compare-exchange, so groups built concurrently never tear an entry.
comptime _QSHMEM_LEVEL_OWNERS = _Global[
    "SKYE_QSHMEM_LEVEL_OWNERS", _qshmem_level_owners_once
]


def _qshmem_take_level(
    set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin],
    level: Int,
    device: Int,
) raises:
    """Records that `set` holds `level`'s SIGNAL words on `device`, retiring
    the set that held them before.

    Two groups at one level on a device share its SIGNAL words: running both
    in turn would let each wait on the other's counters and read buffers its
    peers have not filled, returning wrong sums without an error. A group that
    replaces another one, the way a test moves from 4 to 8 ranks, is fine,
    since building the new set clears the level's words. The old group cannot
    take the words back, so it raises from then on
    (`_qshmem_check_not_retired`).

    Groups at one level must be used one after another. Building a group while
    another one at its level is mid-collective on a shared device is not
    detected reliably: the old group's ranks can disagree about whether it was
    retired and hang waiting for each other.
    """
    if device < 0 or device >= _QSHMEM_LEVEL_DEVICES:
        raise Error(
            "qshmem tracks SIGNAL owners for devices below ",
            _QSHMEM_LEVEL_DEVICES,
            "; got device ",
            device,
        )
    var owners = _QSHMEM_LEVEL_OWNERS.get_or_create_ptr()
    var slot = Pointer(to=owners[][level * _QSHMEM_LEVEL_DEVICES + device])
    var mine = UInt64(Int(set))
    var prev = Atomic[UInt64].load(slot)
    while not Atomic[UInt64].compare_exchange(slot, prev, mine):
        pass
    if prev != 0 and prev != mine:
        # Sets are leaked, so the address still names a live set.
        var old = MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(prev)
        )
        Atomic[UInt64].store(Pointer(to=old[].retired_by), mine)


def _qshmem_check_not_retired(
    set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin],
) raises:
    """Raises if a later group took over `set`'s SIGNAL level on one of its
    devices (`_qshmem_take_level`)."""
    var by = Atomic[UInt64].load(Pointer(to=set[].retired_by))
    if by != 0:
        var taker = MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(by)
        )
        raise Error(
            "qshmem group ",
            set[].name,
            " was superseded by group ",
            taker[].name,
            (
                " at the same SIGNAL level on a shared device and cannot run"
                " again; a device runs one contiguous and one evenly spaced"
                " group at a time, so use groups at one level one after"
                " another and keep using only the latest"
            ),
        )


def _qshmem_set_name(n_ranks: UInt32, base: Int, stride: Int = 1) -> String:
    """The process-global name of one group's set: its size, the device its
    rank 0 runs on, and the device spacing."""
    return "QSHMEM_ALLREDUCE_" + _collective_group_key(n_ranks, base, stride)


def _qshmem_ready_set(
    n_ranks: UInt32,
    base: Int,
    stride: Int = 1,
) -> Optional[MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin]]:
    """The process-global set for the `n_ranks` group whose rank 0 runs on
    device `base` and whose devices are `stride` apart, if one is fully
    built."""
    var existing = _get_global_or_null(_qshmem_set_name(n_ranks, base, stride))
    if case .some(existing) = existing:
        var s = existing.unsafe_bitcast[
            _QshmemAllReduceSet
        ]().unsafe_origin_cast[MutUnsafeAnyOrigin]()
        if Atomic[UInt32].load(Pointer(to=s[].ready)) == 1:
            return s
    return None


def qshmem_drain_count(n_ranks: Int, base: Int, rank: Int) -> Int:
    """Returns how many host drains (`ctx.synchronize()`) the qshmem
    launchers have issued on `rank` of the `n_ranks` group whose rank 0 runs
    on device `base`, so a test can assert a call pattern drains nothing.
    """
    if case .some(s) = _qshmem_ready_set(UInt32(n_ranks), base):
        return Int(s[].drains[rank])
    return 0


def _qshmem_set_for_rank(
    ctx: DeviceContext,
    rank: UInt32,
    n_ranks: UInt32,
    ep_cfg: Optional[QshmemEpConfig],
    stride: Int = 1,
) raises -> MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin]:
    """Gets this rank's cached state, building the set once per group (keyed
    like `_qccl_comm_for_rank`). `ep_cfg` only matters to the call that
    builds it.
    """
    var base = _collective_group_base(ctx, rank, stride)
    var set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin]
    if case .some(ready) = _qshmem_ready_set(n_ranks, base, stride):
        set = ready
        _qshmem_check_not_retired(set)
    else:
        var name = _qshmem_set_name(n_ranks, base, stride)
        var level = _qshmem_signal_level(stride)
        var device = Int(ctx.device().id)
        set = _get_or_create_set(ctx, name, rank, n_ranks, ep_cfg, level)
        _spin_barrier(Pointer(to=set[].arrive1), n_ranks)
        _qshmem_take_level(set, level, device)
        _init_rank_state(ctx, set, rank)
        _spin_barrier(Pointer(to=set[].arrive2), n_ranks)
        # Every rank's take is done by now, so a group built concurrently with
        # this one at its level is seen here rather than on its first call.
        _qshmem_check_not_retired(set)
        Atomic[UInt32].store(Pointer(to=set[].ready), UInt32(1))
    return set


def _qshmem_ar2_big_for_rank[
    dtype: DType, slot_bytes: UInt64, sig_off: Int
](
    ctx: DeviceContext,
    set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """Builds once per process a caller-owned 2-stage DATA buffer for `slot_bytes` in
    `set[].big_data_bufs`. Collective: every rank thread must call it at the same point.
    """
    if Atomic[UInt32].load(Pointer(to=set[].big_ready)) == 1:
        return
    _spin_barrier(Pointer(to=set[].big_arrive1), n_ranks)
    var buf = qshmem_malloc(
        ctx,
        set[].comms[Int(rank)],
        rank,
        _ar2_data_buf_bytes_for(slot_bytes),
        QSHMEM_ALLOC_DATA,
    )
    var zeros = List[UInt32](length=Int(_AR2_RAW_OFFSET) // 4, fill=0)
    qshmem_copy(
        ctx,
        buf,
        zeros.unsafe_ptr().unsafe_bitcast[UInt8](),
        _AR2_RAW_OFFSET,
        QAIC_COPY_TO_DEVICE,
    )
    set[].big_data_bufs[Int(rank)] = buf
    _spin_barrier(Pointer(to=set[].big_arrive2), n_ranks)
    Atomic[UInt32].store(Pointer(to=set[].big_ready), UInt32(1))


def _qshmem_allreduce_state_for_rank(
    ctx: DeviceContext,
    rank: UInt32,
    n_ranks: UInt32,
    stride: Int = 1,
) raises -> MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin]:
    """Gets this rank's cached allreduce state, building the set once per
    group (keyed like `_qccl_comm_for_rank`)."""
    return _qshmem_set_for_rank(ctx, rank, n_ranks, None, stride)


@inline(.always)
def _ar_active(n_ranks: UInt32) -> Bool:
    """Whether a fused launch over `n_ranks` runs its collective: one rank
    has none, and its kernel is built with `with_allreduce=False`."""
    return n_ranks > 1


def _ar_region_descs(
    ctx: DeviceContext,
    rank: UInt32,
    n_ranks: UInt32,
    payload_bytes: Int,
    residency: UInt32,
    site: StaticString,
    placeholder: QAicBufferDescriptor,
) raises -> List[QAicBufferDescriptor]:
    """Returns the data, TCM and signal region descriptors of a fused
    launch's one-stage collective, and first sets the data region's header
    size to `payload_bytes`.

    Without a collective (`_ar_active` is false) the kernel never reads the
    regions, so all three are `placeholder` and `residency` is unused.
    """
    if not _ar_active(n_ranks):
        return List(length=3, fill=placeholder)
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(payload_bytes),
        already_drained=False,
        site=site,
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )
    return [
        _ar_desc(data_buf, UInt64(0), _AR_DATA_BUF_BYTES, residency),
        _ar_desc(
            set[].tcm_bufs[index], UInt64(0), _AR_TCM_BUF_BYTES, residency
        ),
        _ar_desc(set[].signal_bufs[index], UInt64(0), UInt64(4096), residency),
    ]


def _qshmem_ep_require(
    set: MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin],
    cfg: QshmemEpConfig,
    n_ranks: UInt32,
) raises:
    """Raises unless `set` carries EP/SP regions large enough for `cfg`."""
    if not set[].has_ep:
        raise Error(
            "qshmem EP/SP regions missing: the shared set for ",
            n_ranks,
            (
                " ranks was built without them. Pass the EP config to"
                " distributed.dragonfly.collectives.setup, before the first"
                " collective of the process."
            ),
        )
    if not cfg.fits_within(set[].ep_cfg, Int(n_ranks)):
        raise Error(
            "qshmem EP/SP regions too small: allocated for ",
            set[].ep_cfg,
            ", requested ",
            cfg,
            (
                ". distributed.dragonfly.collectives.setup must run first,"
                " with the largest config."
            ),
        )


def _qshmem_ep_set(
    n_ranks: UInt32,
    base: Int,
) raises -> MutPointer[_QshmemAllReduceSet, MutUnsafeAnyOrigin]:
    """The set `qshmem_setup` built with EP/SP regions, for the collectives
    that use them. Never builds one: a set built here would lack the
    regions."""
    match _qshmem_ready_set(n_ranks, base):
        case .some(set):
            _qshmem_check_not_retired(set)
            _qshmem_ep_require(set, set[].ep_cfg, n_ranks)
            return set
        case .none:
            raise Error(
                "qshmem EP/SP regions missing: no shared set exists for the ",
                n_ranks,
                "-rank group whose rank 0 runs on device ",
                base,
                ". Run distributed.dragonfly.collectives.setup first.",
            )


def _ep_write_rank_kernel(
    rank_out: Pointer[Int32, MutUnsafeAnyOrigin], rank: Int
):
    if Int(npu_thread_idx()) == 0:
        rank_out[] = Int32(rank)


def _ep_write_rank(
    rank_out: Pointer[Int32, MutUnsafeAnyOrigin], rank: Int, ctx: DeviceContext
) raises:
    var compiled = ctx.compile_function[_ep_write_rank_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        compiled,
        rank_out,
        rank,
    )


# ===-----------------------------------------------------------------------===#
# Public entry point
# ===-----------------------------------------------------------------------===#
def qshmem_allreduce_1stage[
    num_devices: Int,
    //,
    dtype: DType,
    pre_drain: Bool = False,
    push: Bool = False,
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
    repeat: Int = 1,
) raises:
    """1-stage device-side allreduce over qshmem for small (<=
    `QSHMEM_ALLREDUCE_MAX_ELEMS` elements per rank) payloads.

    `_qshmem_allreduce_state_for_rank`'s comm/buffer/kernel setup has its own
    barrier and must run inside `_launch_per_rank`'s concurrent fan-out
    (like `_qccl_comm_for_rank` in the QCCL path) -- a sequential per-rank
    pre-loop would deadlock the first time, since each rank's arrival would
    block on peers that haven't been launched yet. The call sequence number
    is maintained ON DEVICE (the kernel increments header word 0 on entry;
    see `qshmem_allreduce_1stage_kernel`), so ranks agree on it through
    their queues' execution order and no host-side epoch bookkeeping or
    never-overlap invariant is required for it. Steady-state calls perform
    no host writes to the device at all; only a payload-size change writes
    header word 1, under a drain. With `push` each rank puts its
    contribution to its peers (`qshmem_allreduce_put_body`) instead of
    pulling theirs.

    Raises:
        If `num_devices` exceeds `_QSHMEM_AR_MAX_RANKS`, or any rank's element
        count exceeds `QSHMEM_ALLREDUCE_MAX_ELEMS`.
    """
    comptime elem_bytes = size_of[dtype]()
    comptime assert elem_bytes == 2, "qshmem allreduce: fp16/bf16 only"

    _ar_require_ranks["qshmem_allreduce_1stage"](num_devices)

    # Each rank's contribution slot inside the DATA buffer is a fixed
    # `_AR_SLOT_BYTES` region; an over-capacity call would walk one rank's
    # contribution into the next slot and corrupt it silently rather than fail.
    for i in range(num_devices):
        if counts[i] > QSHMEM_ALLREDUCE_MAX_ELEMS:
            raise Error(
                "qshmem_allreduce_1stage payload exceeds capacity: rank ",
                i,
                " has ",
                counts[i],
                " elements, max is ",
                QSHMEM_ALLREDUCE_MAX_ELEMS,
            )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch[
        index: Int
    ]() raises {
        imm in_ptrs,
        imm out_ptrs,
        imm counts,
        imm dev_ctxs,
        imm repeat,
    }:
        var ctx = dev_ctxs[index]
        var set = _qshmem_allreduce_state_for_rank(
            ctx,
            UInt32(index),
            UInt32(num_devices),
            _collective_group_stride[num_devices](dev_ctxs),
        )
        var data_buf = set[].data_bufs[index]
        var tcm_buf = set[].tcm_bufs[index]

        # No pre-submit drain by default: on current runtime drops a queued
        # collective command buffer stays inert until the one ahead of it
        # retires, so collectives pipeline like any other kernel — record is
        # cached, submit is async, and all sequencing happens on device (the
        # sequence-numbered entry barrier below). Older drops stall the
        # RUNNING collective's transfers the moment a second collective CB is
        # queued (test_qshmem_collectives_4pe.mojo's co-queue case reproduces
        # both behaviors); on those, `pre_drain=True` restores the workaround
        # of fully retiring call N before call N+1's CB exists, at the cost of a
        # host wait per collective.
        var nbytes = UInt32(counts[index] * elem_bytes)
        comptime if pre_drain:
            _ar_drain(
                ctx,
                "ar1_pre",
                index,
                nbytes,
                Pointer(to=set[].drains[index]),
            )

        var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, in_ptrs[index])
        var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, out_ptrs[index])

        # The call sequence number is device-maintained (header word 0; see
        # the kernel), so steady-state calls write nothing to the device.
        # Only a payload-size CHANGE touches the header: write word 1 under a
        # drain so it cannot land beneath a still-running kernel.
        _ar_sync_header_nbytes(
            ctx,
            data_buf,
            Pointer(to=set[].header_nbytes[index]),
            nbytes,
            already_drained=pre_drain,
            site="ar1_size",
            rank=index,
            drains=Pointer(to=set[].drains[index]),
        )

        var payload_bytes = UInt64(counts[index] * elem_bytes)
        var descs: List[QAicBufferDescriptor] = [
            _ar_desc(
                in_buf,
                in_off,
                payload_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                out_buf,
                out_off,
                payload_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                data_buf,
                UInt64(0),
                _AR_DATA_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            # Only NSP0's 8 MiB chunk is addressed, but the descriptor covers
            # the whole region so the offsets the kernel derives stay in
            # bounds.
            _ar_desc(
                tcm_buf,
                UInt64(0),
                _AR_TCM_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                set[].signal_bufs[index],
                UInt64(0),
                _AR_SIGNAL_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        ]
        # Async with retained command buffers: the first call for a given
        # buffer binding records the batch; repeats are one resubmit — the
        # graph's per-layer intermediate addresses recur across steps, so
        # steady-state decode skips the rebuild. FIFO order runs this
        # after the kernels that produced `input`; completion errors surface
        # at the next synchronize, as for compute kernels.
        # `repeat` > 1 enqueues the same collective back-to-back inside one
        # fan-out, which is what fusing this into a larger kernel would do:
        # the device-side handshake stays in lockstep because every rank
        # enqueues the same count. Benchmark-only; production uses 1.
        for _ in range(repeat):
            # Deliberately NOT the retained variant. That path caches recorded
            # command buffers keyed on their descriptor addresses, which is sound
            # only while those buffers stay put -- and a graph's payload tensors
            # move between executes, which is why they are RESIDENT_CMD_BUF here.
            # Replaying a cached batch whose mappings no longer match leaves one
            # rank reading stale memory, mixing this call's contributions with the
            # previous call's. The failure is intermittent, so a passing run
            # proves nothing.
            if set[].signal_level == 0:
                qaic_launch[
                    qshmem_allreduce_1stage_kernel[dtype, push=push, level=0]
                ](ctx, descs.unsafe_ptr(), 5, 1, HVX_THREAD_MASK)
            else:
                qaic_launch[
                    qshmem_allreduce_1stage_kernel[dtype, push=push, level=1]
                ](ctx, descs.unsafe_ptr(), 5, 1, HVX_THREAD_MASK)

        # Report the phase split periodically. Rank 0 only, and rarely: the
        # readback is a host copy, so doing it per call would drain the device
        # and change the very skew being measured.
        comptime if AR_PHASE_PROFILE:
            if index == 0:
                set[].profile_calls += 1
                if set[].profile_calls % 2000 == 0:
                    qshmem_allreduce_report_phases[num_devices](dev_ctxs)

    _launch_per_rank[num_devices, strided=True](
        launch, dev_ctxs, "qshmem_allreduce_1stage"
    )


def _ar2_chunk_elems(nelems: Int) -> Int:
    """Elements per call when `nelems` exceeds one 2-stage slot and the
    launcher has to chain several."""
    # Chunks are sized to divide the payload EVENLY rather than to fill
    # the slot. A payload size that changes between chunks makes
    # `_ar_sync_header_nbytes` drain the device before rewriting the
    # header, so a slot-filling split with a short tail stalls twice per
    # call however long the chain is. Equal chunks hold the size constant,
    # so the header is written once when the payload changes.
    var min_chunks = ceildiv(nelems, QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS)
    # No chunk count need divide the payload exactly, so search a bounded
    # window above the minimum and fall back to the ragged split when none
    # does. The window stays narrow: past a point the extra collectives
    # cost more than the two drains they avoid. Any `n` at or above
    # `min_chunks` keeps `nelems // n` within the slot.
    var chunk_elems = QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS
    for n in range(min_chunks, 2 * min_chunks + 1):
        if nelems % n == 0:
            chunk_elems = nelems // n
            break
    return chunk_elems


@__allow_legacy_any_origin_fields
def qshmem_allreduce_2stage[
    num_devices: Int,
    //,
    dtype: DType,
    pre_drain: Bool = False,
    mode: Int = _AR2_MODE_FULL,
    pipe_pieces: Int = 0,
    push: Bool = False,
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
    repeat: Int = 1,
) raises:
    """2-stage (reduce-scatter + allgather) allreduce for payloads past the
    1-stage cap.

    Shares the process-global comm/SIGNAL state (and its setup barriers) with
    `qshmem_allreduce_1stage`; only the DATA region, kernel, and header cache
    are its own. Submission semantics are identical: drain-free by default on
    runtimes where a queued collective is inert, `pre_drain=True` for older
    drops.

    Without `pipe_pieces`, payloads past `QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS`
    are CHUNKED: the call becomes a chain of slot-capacity collectives over
    consecutive element ranges, so there is no payload ceiling. Chunks
    pipeline like consecutive collectives do, so the chain adds only per-chunk
    submit cost on the host.

    No size-based reroute to QCCL: every size stays on this qshmem path, so
    there is one collective path to tune.

    `pipe_pieces` above 0 runs any payload as ONE launch of
    `qshmem_allreduce_2stage_pipe_kernel`, cutting each chunk into at most that
    many pieces, instead of a host chain of slot-capacity calls; full mode only.
    Payloads past `_AR2_PIPE_MAX_ELEMS` chain such launches.

    `mode` runs one stage only, for `qshmem_reduce_scatter_2stage` and
    `qshmem_allgather_2stage`, whose payloads must fit one slot: the caller
    chains, since it has work between the stages of each chunk.

    `push` puts the data to the peers instead of getting it, through
    `qshmem_allreduce_2stage_put_kernel`, or
    `qshmem_allreduce_2stage_put_pipe_kernel` with `pipe_pieces`. It
    supports only the full allreduce, and only on aic200.

    Raises:
        If `num_devices` exceeds `_QSHMEM_AR_MAX_RANKS`, or a single-stage
        payload exceeds `QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS`.
    """
    comptime elem_bytes = size_of[dtype]()
    comptime assert elem_bytes == 2, "qshmem allreduce: fp16/bf16 only"
    comptime assert (
        not push or mode == _AR2_MODE_FULL
    ), "the put 2-stage runs only the full allreduce"
    comptime assert (
        not push or is_aic200()
    ), "the put 2-stage runs only on aic200"

    _ar_require_ranks["qshmem_allreduce_2stage"](num_devices)
    comptime pipe = pipe_pieces > 0
    comptime assert (
        not pipe or mode == _AR2_MODE_FULL
    ), "the pipelined 2-stage kernel runs full allreduces only"

    comptime launch_max = (
        _AR2_PIPE_MAX_ELEMS if pipe else QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS
    )
    if counts[0] > launch_max:
        comptime if mode != _AR2_MODE_FULL:
            raise Error(
                "qshmem 2-stage reduce-scatter and allgather take at most ",
                QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS,
                " elements per call, got ",
                counts[0],
            )
        # Allreduce semantics guarantee equal counts on every rank, so every
        # rank slices identically and the chunked calls stay collective.
        #
        var chunk_elems = _AR2_PIPE_MAX_ELEMS if pipe else _ar2_chunk_elems(
            counts[0]
        )

        var done = 0
        while done < counts[0]:
            var this_count = counts[0] - done
            if this_count > chunk_elems:
                this_count = chunk_elems
            var byte_off = done * elem_bytes
            comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
            var c_in = Array[RawPtr, num_devices](
                fill_with=lambda i: (
                    in_ptrs[i].unsafe_bitcast[UInt8]().unsafe_offset(byte_off)
                ).unsafe_bitcast[NoneType]()
            )
            var c_out = Array[RawPtr, num_devices](
                fill_with=lambda i: (
                    out_ptrs[i].unsafe_bitcast[UInt8]().unsafe_offset(byte_off)
                ).unsafe_bitcast[NoneType]()
            )
            var c_counts = Array[Int, num_devices](fill=this_count)
            qshmem_allreduce_2stage[
                dtype,
                pre_drain=pre_drain,
                pipe_pieces=pipe_pieces,
                push=push,
            ](c_in, c_out, c_counts, dev_ctxs)
            done += this_count
        return

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch[
        index: Int
    ]() raises {
        imm in_ptrs,
        imm out_ptrs,
        imm counts,
        imm dev_ctxs,
        imm repeat,
    }:
        var ctx = dev_ctxs[index]
        var set = _qshmem_allreduce_state_for_rank(
            ctx,
            UInt32(index),
            UInt32(num_devices),
            _collective_group_stride[num_devices](dev_ctxs),
        )
        var data_buf = set[].data2_bufs[index]

        var nbytes = UInt32(counts[index] * elem_bytes)
        comptime if pre_drain:
            _ar_drain(
                ctx,
                "ar2_pre",
                index,
                nbytes,
                Pointer(to=set[].drains[index]),
            )

        var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, in_ptrs[index])
        var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, out_ptrs[index])

        _ar_sync_header_nbytes(
            ctx,
            data_buf,
            Pointer(to=set[].header2_nbytes[index]),
            nbytes,
            already_drained=False,
            site="ar2_size",
            rank=index,
            drains=Pointer(to=set[].drains[index]),
        )

        var payload_bytes = UInt64(counts[index] * elem_bytes)
        # Core-major per-core descriptors: every core is handed the same four
        # buffers and slices them itself by worker index, so the reduce -- the
        # kernel's only near-linearly-scaling phase -- spreads across all of
        # them. Transport stays on NSP0, the only core that may call the
        # qshmem device APIs.
        comptime n_cores = DRAGONFLY_NUM_CORES
        var one: List[QAicBufferDescriptor] = [
            _ar_desc(
                in_buf,
                in_off,
                payload_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                out_buf,
                out_off,
                payload_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                data_buf,
                UInt64(0),
                _ar2_pipe_data_buf_bytes(num_devices) if pipe else (
                    _AR2_DATA_BUF_BYTES
                ),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                set[].signal_bufs[index],
                UInt64(0),
                _AR_SIGNAL_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        ]
        var descs = List(
            length=4 * n_cores,
            fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
                i % 4
            ],
        )
        # `repeat` > 1 enqueues the same collective back-to-back inside one
        # fan-out, which is what fusing this into a larger kernel would do:
        # the device-side handshake stays in lockstep because every rank
        # enqueues the same count. Benchmark-only; production uses 1.
        for _ in range(repeat):
            # Deliberately NOT the retained variant. That path caches recorded
            # command buffers keyed on their descriptor addresses, which is sound
            # only while those buffers stay put -- and a graph's payload tensors
            # move between executes, which is why they are RESIDENT_CMD_BUF here.
            # Replaying a cached batch whose mappings no longer match leaves one
            # rank reading stale memory, mixing this call's contributions with the
            # previous call's. The failure is intermittent, so a passing run
            # proves nothing.
            comptime if pipe and push:
                if set[].signal_level == 0:
                    qaic_launch[
                        qshmem_allreduce_2stage_put_pipe_kernel[
                            dtype, level=0, q_max=pipe_pieces
                        ]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
                else:
                    qaic_launch[
                        qshmem_allreduce_2stage_put_pipe_kernel[
                            dtype, level=1, q_max=pipe_pieces
                        ]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
            elif pipe:
                if set[].signal_level == 0:
                    qaic_launch[
                        qshmem_allreduce_2stage_pipe_kernel[
                            dtype, level=0, q_max=pipe_pieces
                        ]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
                else:
                    qaic_launch[
                        qshmem_allreduce_2stage_pipe_kernel[
                            dtype, level=1, q_max=pipe_pieces
                        ]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
            elif push and mode == _AR2_MODE_FULL:
                if set[].signal_level == 0:
                    qaic_launch[
                        qshmem_allreduce_2stage_put_kernel[dtype, level=0]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
                else:
                    qaic_launch[
                        qshmem_allreduce_2stage_put_kernel[dtype, level=1]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
            else:
                if set[].signal_level == 0:
                    qaic_launch[
                        qshmem_allreduce_2stage_kernel[
                            dtype, level=0, mode=mode
                        ]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
                else:
                    qaic_launch[
                        qshmem_allreduce_2stage_kernel[
                            dtype, level=1, mode=mode
                        ]
                    ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)

        # Driven from rank 0's launch, but the report itself covers every
        # rank. Rarely, because the readback is a synchronous host copy: doing
        # it per call would drain the device and change the very skew being
        # measured.
        comptime if AR2_PHASE_PROFILE:
            if index == 0:
                set[].profile_calls2 += 1
                if set[].profile_calls2 % 200 == 0:
                    qshmem_allreduce_report_phases2[num_devices](dev_ctxs)

    _launch_per_rank[num_devices, strided=True](
        launch, dev_ctxs, "qshmem_allreduce_2stage"
    )


def qshmem_reduce_scatter_2stage[
    num_devices: Int, //, dtype: DType
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """Stage 1 of the 2-stage allreduce: rank `r`'s output holds the sum over
    ranks of its partition `qshmem_2stage_slice(counts[0], num_devices, r)`.

    The rest of each output is left as it was. Ends in the DONE round of a
    full allreduce, so it can be followed by any 2-stage call, in particular
    `qshmem_allgather_2stage` over the same payload.
    """
    qshmem_allreduce_2stage[dtype, mode=_AR2_MODE_RS](
        in_ptrs, out_ptrs, counts, dev_ctxs
    )


def qshmem_allgather_2stage[
    num_devices: Int, //, dtype: DType
](
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """Stage 2 of the 2-stage allreduce: every rank's output ends up holding
    every rank's partition, each as it stands in that rank's own output.

    Takes the same `counts[0]` as the reduce-scatter it follows, so the
    partitions line up, and may run any other work on the slices in between:
    a rank publishes its slice only once its queue reaches this call.
    """
    qshmem_allreduce_2stage[dtype, mode=_AR2_MODE_AG](
        out_ptrs, out_ptrs, counts, dev_ctxs
    )


@__allow_legacy_any_origin_fields
def qshmem_allgather[
    num_devices: Int, //, dtype: DType, pre_drain: Bool = False
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[
        MutPointer[NoneType, MutAnyOrigin], num_devices * num_devices
    ],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """Device-side allgather over qshmem, for `mo.distributed.allgather`.

    `out_ptrs` is flattened device-major like the op's output pack: device
    `i`'s destination for rank `r`'s contribution is
    `out_ptrs[i * num_devices + r]`. Shares the process-global comm/SIGNAL
    state with the allreduce paths; its DATA region, kernel, sequence
    counter, and signal ranges are its own.

    Payloads past `QSHMEM_ALLGATHER_MAX_ELEMS` are CHUNKED into a chain of
    slot-capacity gathers over consecutive element ranges (each chunk lands
    at the same element offset in every output buffer), so there is no
    payload ceiling.

    Raises:
        If `num_devices` exceeds `_QSHMEM_AR_MAX_RANKS`.
    """
    comptime elem_bytes = size_of[dtype]()

    _ar_require_ranks["qshmem_allgather"](num_devices)

    if counts[0] > QSHMEM_ALLGATHER_MAX_ELEMS:
        var done = 0
        while done < counts[0]:
            var this_count = counts[0] - done
            if this_count > QSHMEM_ALLGATHER_MAX_ELEMS:
                this_count = QSHMEM_ALLGATHER_MAX_ELEMS
            var byte_off = done * elem_bytes
            comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
            var c_counts = Array[Int, num_devices](fill=this_count)
            var c_in = Array[RawPtr, num_devices](
                fill_with=lambda i: (
                    in_ptrs[i].unsafe_bitcast[UInt8]().unsafe_offset(byte_off)
                ).unsafe_bitcast[NoneType]()
            )
            var c_out = Array[RawPtr, num_devices * num_devices](
                fill_with=lambda i: (
                    out_ptrs[i].unsafe_bitcast[UInt8]().unsafe_offset(byte_off)
                ).unsafe_bitcast[NoneType]()
            )
            qshmem_allgather[dtype, pre_drain=pre_drain](
                c_in, c_out, c_counts, dev_ctxs
            )
            done += this_count
        return

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch[
        index: Int
    ]() raises {imm in_ptrs, imm out_ptrs, imm counts, imm dev_ctxs,}:
        var ctx = dev_ctxs[index]
        var set = _qshmem_allreduce_state_for_rank(
            ctx,
            UInt32(index),
            UInt32(num_devices),
            _collective_group_stride[num_devices](dev_ctxs),
        )
        var data_buf = set[].ag_data_bufs[index]

        var payload_bytes = UInt64(counts[index] * elem_bytes)
        comptime if pre_drain:
            _ar_drain(
                ctx,
                "ag_pre",
                index,
                UInt32(payload_bytes),
                Pointer(to=set[].drains[index]),
            )
        # A/B arm only: `DRAGONFLY_QSHMEM_AG_SIZE_DRAIN=1` re-adds the drain the
        # header-word path took on every size change, so the drain's cost can
        # be measured paired against this path on one build.
        if UInt32(payload_bytes) != set[].ag_last_nbytes[index]:
            if getenv("DRAGONFLY_QSHMEM_AG_SIZE_DRAIN") == "1":
                _ar_drain(
                    ctx,
                    "ag_size_legacy",
                    index,
                    UInt32(payload_bytes),
                    Pointer(to=set[].drains[index]),
                )
            set[].ag_last_nbytes[index] = UInt32(payload_bytes)

        var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, in_ptrs[index])

        comptime assert (
            _AG_KERNEL_OUTS >= _QSHMEM_AR_MAX_RANKS
        ), "the allgather kernel needs an output argument per rank"
        # Argument order matches the kernel: input, out0..out15, data,
        # signals, nbytes. Output slots past `num_devices` get a harmless
        # 4-byte dummy view of the DATA buffer — the kernel never touches
        # them; `nbytes` is an inline scalar, so a size change needs no drain.
        comptime _AG_NARGS = 4 + _AG_KERNEL_OUTS
        var nbytes_host: List[Int] = [counts[index] * elem_bytes]
        var scalars = List(length=_AG_NARGS, fill=QAicJitScalarArg(0, 0))
        scalars[_AG_NARGS - 1] = QAicJitScalarArg(
            UInt64(Int(nbytes_host.unsafe_ptr())), UInt32(size_of[Int]())
        )
        var descs = List(
            length=_AG_NARGS,
            fill=_ar_desc(
                data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
            ),
        )
        descs[0] = _ar_desc(
            in_buf,
            in_off,
            payload_bytes,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        for r in range(_AG_KERNEL_OUTS):
            if r < num_devices:
                var out_buf, out_off, _ = qaic_get_jit_buffer(
                    ctx, out_ptrs[index * num_devices + r]
                )
                descs[1 + r] = _ar_desc(
                    out_buf,
                    out_off,
                    payload_bytes,
                    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
                )
            else:
                descs[1 + r] = _ar_desc(
                    data_buf,
                    UInt64(0),
                    UInt64(4),
                    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
                )
        descs[1 + _AG_KERNEL_OUTS] = _ar_desc(
            data_buf,
            UInt64(0),
            _AG_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[2 + _AG_KERNEL_OUTS] = _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            _AR_SIGNAL_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        # Deliberately NOT the retained variant. That path caches recorded
        # command buffers keyed on their descriptor addresses, which is sound
        # only while those buffers stay put -- and a graph's payload tensors
        # move between executes, which is why they are RESIDENT_CMD_BUF here.
        # Replaying a cached batch whose mappings no longer match leaves one
        # rank reading stale memory, mixing this call's contributions with the
        # previous call's. The failure is intermittent, so a passing run
        # proves nothing.
        if set[].signal_level == 0:
            qaic_launch[qshmem_allgather_kernel[dtype, level=0]](
                ctx,
                descs.unsafe_ptr(),
                _AG_NARGS,
                1,
                SINGLE_THREAD_MASK,
                scalar_args=scalars,
            )
        else:
            qaic_launch[qshmem_allgather_kernel[dtype, level=1]](
                ctx,
                descs.unsafe_ptr(),
                _AG_NARGS,
                1,
                SINGLE_THREAD_MASK,
                scalar_args=scalars,
            )
        # The launch reads this list only through its address; keep it alive
        # past the launch.
        _ = nbytes_host^

    _launch_per_rank[num_devices, strided=True](
        launch, dev_ctxs, "qshmem_allgather"
    )


def qshmem_allgather_concat[
    num_devices: Int, //, dtype: DType
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    rows: Int,
    piece_row: Int,
    dev_ctxs: DeviceContextArray,
) raises:
    """Device-side allgather into one concatenated output per device, for
    `mo.distributed.allgather.concat`.

    Every rank's input is `rows x piece_row` elements; device `i`'s output
    `out_ptrs[i]` is `rows x (num_devices * piece_row)`, rank `r`'s piece at
    column `r * piece_row` of every row. A gather along axis 0 is `rows == 1`.
    Shares the allgather DATA region, sequence counter and signal ranges with
    `qshmem_allgather`; the two never run at once. Blocks past one slot are
    chained, see `qshmem_allgather_concat_strided`.

    Raises:
        If `num_devices` exceeds `_QSHMEM_AR_MAX_RANKS`.
    """
    qshmem_allgather_concat_strided[dtype](
        in_ptrs,
        out_ptrs,
        0,
        0,
        rows,
        piece_row,
        piece_row,
        piece_row,
        num_devices * piece_row,
        False,
        dev_ctxs,
    )


def qshmem_allgather_concat_strided[
    num_devices: Int, //, dtype: DType
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    in_elem_off: Int,
    out_elem_off: Int,
    rows: Int,
    cols: Int,
    in_stride: Int,
    place: Int,
    out_stride: Int,
    in_at_place: Bool,
    dev_ctxs: DeviceContextArray,
) raises:
    """Gathers a `rows x cols` block from every rank into rows of a wider
    output, the building block of `qshmem_allgather_concat` and of each level
    of a two-level gather.

    Rank `r`'s input rows start at element `in_elem_off` of `in_ptrs[r]`, plus
    `r * place` when `in_at_place`, and are `in_stride` elements apart. They
    land at `out_elem_off + r * place` of `out_ptrs[r']`'s rows, which are
    `out_stride` apart, on every rank `r'`. `in_at_place` is for an input that
    is already the rank's own block of its output, as at the outer level of a
    two-level gather, where a rank's piece is its whole group's block.

    Blocks past one slot (`QSHMEM_ALLGATHER_MAX_ELEMS`) run as a chain of
    calls over whole rows, or over column ranges of one row when a single row
    is larger than a slot.

    Raises:
        If `num_devices` exceeds `_QSHMEM_AR_MAX_RANKS`.
    """
    _ar_require_ranks["qshmem_allgather_concat"](num_devices)
    if rows == 0 or cols == 0:
        return
    comptime max_elems = QSHMEM_ALLGATHER_MAX_ELEMS
    if cols <= max_elems:
        var rows_per_call = max_elems // cols
        var row0 = 0
        while row0 < rows:
            var n = min(rows_per_call, rows - row0)
            _qshmem_allgather_concat_call[dtype](
                in_ptrs,
                out_ptrs,
                in_elem_off + row0 * in_stride,
                out_elem_off + row0 * out_stride,
                n,
                cols,
                in_stride,
                place,
                out_stride,
                in_at_place,
                dev_ctxs,
            )
            row0 += n
        return
    for row in range(rows):
        var col0 = 0
        while col0 < cols:
            var w = min(max_elems, cols - col0)
            _qshmem_allgather_concat_call[dtype](
                in_ptrs,
                out_ptrs,
                in_elem_off + row * in_stride + col0,
                out_elem_off + row * out_stride + col0,
                1,
                w,
                in_stride,
                place,
                out_stride,
                in_at_place,
                dev_ctxs,
            )
            col0 += w


def _qshmem_allgather_concat_call[
    num_devices: Int, //, dtype: DType
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    in_elem_off: Int,
    out_elem_off: Int,
    rows: Int,
    cols: Int,
    in_stride: Int,
    place: Int,
    out_stride: Int,
    in_at_place: Bool,
    dev_ctxs: DeviceContextArray,
) raises:
    """Launches `qshmem_allgather_concat_kernel` once on every rank for one
    `rows x cols` block starting at the given element offsets, laid out as
    `qshmem_allgather_concat_strided` describes."""
    comptime elem_bytes = size_of[dtype]()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch[
        index: Int
    ]() raises {
        imm in_ptrs,
        imm out_ptrs,
        imm in_elem_off,
        imm out_elem_off,
        imm rows,
        imm cols,
        imm in_stride,
        imm place,
        imm out_stride,
        imm in_at_place,
        imm dev_ctxs,
    }:
        var ctx = dev_ctxs[index]
        var set = _qshmem_allreduce_state_for_rank(
            ctx,
            UInt32(index),
            UInt32(num_devices),
            _collective_group_stride[num_devices](dev_ctxs),
        )
        var data_buf = set[].ag_data_bufs[index]

        var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, in_ptrs[index])
        var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, out_ptrs[index])
        var in_start = in_elem_off + (index * place if in_at_place else 0)
        var in_extent = (rows - 1) * in_stride + cols
        var out_extent = (
            (rows - 1) * out_stride + (num_devices - 1) * place + cols
        )

        # Argument order matches the kernel: input, output, data, signals,
        # then the five scalars, whose descriptor slots are zero-length.
        comptime _NARGS = 9
        var descs = List(
            length=_NARGS,
            fill=_ar_desc(
                data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
            ),
        )
        descs[0] = _ar_desc(
            in_buf,
            in_off + UInt64(in_start * elem_bytes),
            UInt64(in_extent * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[1] = _ar_desc(
            out_buf,
            out_off + UInt64(out_elem_off * elem_bytes),
            UInt64(out_extent * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[2] = _ar_desc(
            data_buf,
            UInt64(0),
            _AG_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[3] = _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            _AR_SIGNAL_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        var ints: List[Int] = [rows, cols, in_stride, place, out_stride]
        var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
        for i in range(5):
            scalars[4 + i] = QAicJitScalarArg(
                UInt64(Int(ints.unsafe_ptr().unsafe_offset(i))),
                UInt32(size_of[Int]()),
            )
        # Not the retained variant, for the reason given in `qshmem_allgather`.
        if set[].signal_level == 0:
            qaic_launch[qshmem_allgather_concat_kernel[dtype, level=0]](
                ctx,
                descs.unsafe_ptr(),
                _NARGS,
                1,
                SINGLE_THREAD_MASK,
                scalar_args=scalars,
            )
        else:
            qaic_launch[qshmem_allgather_concat_kernel[dtype, level=1]](
                ctx,
                descs.unsafe_ptr(),
                _NARGS,
                1,
                SINGLE_THREAD_MASK,
                scalar_args=scalars,
            )
        # The launch reads this list only through its address; keep it alive
        # past the launch.
        _ = ints^

    _launch_per_rank[num_devices, strided=True](
        launch, dev_ctxs, "qshmem_allgather_concat"
    )


# ===-----------------------------------------------------------------------===#
# Diagnostics
# ===-----------------------------------------------------------------------===#


def _ar_print_phase(
    tag: StaticString, cycles: UInt64, total: UInt64, calls: UInt64
):
    """Prints one phase's mean cycles and its share of the collective."""
    print(
        "[arphase]",
        tag,
        "cycles/call=",
        cycles // calls,
        "share=",
        (100 * cycles) // total if total > 0 else 0,
        "%",
    )


def qshmem_allreduce_report_phases[
    num_devices: Int
](dev_ctxs: DeviceContextArray) raises:
    """Prints rank 0's accumulated per-phase device cycles and their shares.

    Reads the accumulators `AR_PHASE_PROFILE` fills, so it prints nothing
    useful unless that is on. Rank 0 only: every rank's totals have the same
    shape and four copies of the table obscure rather than inform.
    """
    var name = _qshmem_set_name(
        UInt32(num_devices),
        Int(dev_ctxs[0].device().id),
        _collective_group_stride[num_devices](dev_ctxs),
    )
    guard case .some(existing) = _get_global_or_null(name) else:
        return
    var set = existing.unsafe_bitcast[_QshmemAllReduceSet]().unsafe_origin_cast[
        MutUnsafeAnyOrigin
    ]()
    comptime _NACC = Int(_AR_SLOTS_OFFSET) // 8
    var host = List[UInt64](length=_NACC, fill=0)
    try:
        qshmem_copy(
            dev_ctxs[0],
            set[].data_bufs[0],
            host.unsafe_ptr().unsafe_bitcast[UInt8](),
            _AR_SLOTS_OFFSET,
            QAIC_COPY_FROM_DEVICE,
        )
    except:
        return

    # The copy lands the whole pad; the accumulators start at byte 32.
    var acc = (
        host.unsafe_ptr()
        .unsafe_bitcast[UInt8]()
        .unsafe_offset(_AR_PHASE_ACC_OFFSET)
    ).unsafe_bitcast[UInt64]()
    var calls = acc.unsafe_offset(_AR_PHASE_CALLS)[]
    if calls == 0:
        return
    var total = (
        acc.unsafe_offset(_AR_PHASE_STAGE)[]
        + acc.unsafe_offset(_AR_PHASE_PUBLISH)[]
        + acc.unsafe_offset(_AR_PHASE_BARRIER)[]
        + acc.unsafe_offset(_AR_PHASE_GETS)[]
        + acc.unsafe_offset(_AR_PHASE_WAIT_DONE)[]
        + acc.unsafe_offset(_AR_PHASE_REDUCE)[]
    )

    print("[arphase] calls=", calls, "total_cycles/call=", total // calls)
    _ar_print_phase(
        "stage    ", acc.unsafe_offset(_AR_PHASE_STAGE)[], total, calls
    )
    _ar_print_phase(
        "publish  ", acc.unsafe_offset(_AR_PHASE_PUBLISH)[], total, calls
    )
    _ar_print_phase(
        "BARRIER  ", acc.unsafe_offset(_AR_PHASE_BARRIER)[], total, calls
    )
    _ar_print_phase(
        "gets     ", acc.unsafe_offset(_AR_PHASE_GETS)[], total, calls
    )
    _ar_print_phase(
        "wait_done", acc.unsafe_offset(_AR_PHASE_WAIT_DONE)[], total, calls
    )
    _ar_print_phase(
        "reduce   ", acc.unsafe_offset(_AR_PHASE_REDUCE)[], total, calls
    )


def qshmem_allreduce_report_phases2[
    num_devices: Int
](dev_ctxs: DeviceContextArray) raises:
    """Prints EVERY rank's accumulated per-phase device cycles for the 2-stage
    path.

    The `AR2_PHASE_PROFILE` counterpart of `qshmem_allreduce_report_phases`,
    reading `data2_bufs` rather than `data_bufs`. Prints nothing useful unless
    that flag is on. See `AR2_PHASE_PROFILE` for how to read the spans -- in
    particular that `stage` and `reduce_own` cover only the lead worker's
    slice, with other workers' stragglers landing in the `*_wait` spans.

    All ranks, unlike the 1-stage report, because the waiting spans are
    asymmetric BY CONSTRUCTION: a wait measures how much earlier this rank
    arrived than the slowest peer, so one rank's table cannot tell "every rank
    waits here" from "only the earliest rank waits here".
    """
    var name = _qshmem_set_name(
        UInt32(num_devices),
        Int(dev_ctxs[0].device().id),
        _collective_group_stride[num_devices](dev_ctxs),
    )
    guard case .some(existing) = _get_global_or_null(name) else:
        return
    var set = existing.unsafe_bitcast[_QshmemAllReduceSet]().unsafe_origin_cast[
        MutUnsafeAnyOrigin
    ]()
    comptime _NACC = Int(_AR2_RAW_OFFSET) // 8
    var host = List[UInt64](length=_NACC, fill=0)
    for rank in range(num_devices):
        for i in range(_NACC):
            host[i] = 0
        try:
            qshmem_copy(
                dev_ctxs[rank],
                set[].data2_bufs[rank],
                host.unsafe_ptr().unsafe_bitcast[UInt8](),
                _AR2_RAW_OFFSET,
                QAIC_COPY_FROM_DEVICE,
            )
        except:
            continue
        _ar2_print_rank_phases(host.unsafe_ptr(), rank)


def _ar2_print_rank_phases(host: ImmPointer[UInt64, _], rank: Int):
    """One rank's phase table."""
    var acc = (
        host.unsafe_bitcast[UInt8]().unsafe_offset(_AR_PHASE_ACC_OFFSET)
    ).unsafe_bitcast[UInt64]()
    var calls = acc.unsafe_offset(_AR2_PHASE_CALLS)[]
    if calls == 0:
        return
    var total = (
        acc.unsafe_offset(_AR2_PHASE_STAGE)[]
        + acc.unsafe_offset(_AR2_PHASE_STAGE_WAIT)[]
        + acc.unsafe_offset(_AR2_PHASE_PUBLISH)[]
        + acc.unsafe_offset(_AR2_PHASE_BARRIER)[]
        + acc.unsafe_offset(_AR2_PHASE_GETS1)[]
        + acc.unsafe_offset(_AR2_PHASE_REDUCE_OWN)[]
        + acc.unsafe_offset(_AR2_PHASE_REDUCE_WAIT)[]
        + acc.unsafe_offset(_AR2_PHASE_PUBLISH2)[]
        + acc.unsafe_offset(_AR2_PHASE_WAIT_READY2)[]
        + acc.unsafe_offset(_AR2_PHASE_GETS2)[]
        + acc.unsafe_offset(_AR2_PHASE_DONE_SEND)[]
        + acc.unsafe_offset(_AR2_PHASE_DONE_WAIT)[]
        + acc.unsafe_offset(_AR2_PHASE_ASSEMBLE)[]
        + acc.unsafe_offset(_AR2_PHASE_ENTERED)[]
    )

    print(
        "[arphase2] rank=",
        rank,
        "calls=",
        calls,
        "total_cycles/call=",
        total // calls,
    )
    _ar_print_phase(
        "ENTERED    ", acc.unsafe_offset(_AR2_PHASE_ENTERED)[], total, calls
    )
    _ar_print_phase(
        "stage_sub  ", acc.unsafe_offset(_AR2_PHASE_STAGE)[], total, calls
    )
    _ar_print_phase(
        "stage_dmaw ", acc.unsafe_offset(_AR2_PHASE_STAGE_WAIT)[], total, calls
    )
    _ar_print_phase(
        "publish    ", acc.unsafe_offset(_AR2_PHASE_PUBLISH)[], total, calls
    )
    _ar_print_phase(
        "BARRIER    ", acc.unsafe_offset(_AR2_PHASE_BARRIER)[], total, calls
    )
    _ar_print_phase(
        "gets1      ", acc.unsafe_offset(_AR2_PHASE_GETS1)[], total, calls
    )
    _ar_print_phase(
        "reduce_own ", acc.unsafe_offset(_AR2_PHASE_REDUCE_OWN)[], total, calls
    )
    _ar_print_phase(
        "reduce_wait", acc.unsafe_offset(_AR2_PHASE_REDUCE_WAIT)[], total, calls
    )
    _ar_print_phase(
        "publish2   ", acc.unsafe_offset(_AR2_PHASE_PUBLISH2)[], total, calls
    )
    _ar_print_phase(
        "wait_ready2", acc.unsafe_offset(_AR2_PHASE_WAIT_READY2)[], total, calls
    )
    _ar_print_phase(
        "gets2      ", acc.unsafe_offset(_AR2_PHASE_GETS2)[], total, calls
    )
    _ar_print_phase(
        "done_send  ", acc.unsafe_offset(_AR2_PHASE_DONE_SEND)[], total, calls
    )
    _ar_print_phase(
        "done_wait  ", acc.unsafe_offset(_AR2_PHASE_DONE_WAIT)[], total, calls
    )
    _ar_print_phase(
        "asm_wait   ", acc.unsafe_offset(_AR2_PHASE_ASSEMBLE)[], total, calls
    )
    _ar_print_phase(
        "ONE_SIGNAL ", acc.unsafe_offset(_AR2_PHASE_ONE_SIGNAL)[], total, calls
    )


def qshmem_allreduce_read_progress[
    num_devices: Int
](dev_ctxs: DeviceContextArray) raises -> Array[UInt32, num_devices]:
    """Best-effort post-mortem readback of every rank's progress marker
    (see `_AR_PROGRESS_WORD`), for narrowing down which checkpoint a hung
    rank last reached after a call to `qshmem_allreduce_1stage` raises.

    Reads directly from each rank's cached DATA buffer via a host DMA copy;
    the marker is whatever that rank's kernel last wrote. On the legacy DC
    the copy bypasses the queue, so this works even after the call that hung
    has already unwound the stack. Under DC-compat the copy runs after the
    work queued on the rank's context, so it waits behind a kernel that is
    still stuck and reads the marker only once that work has retired or
    failed. Returns `0xFFFFFFFF` for any rank whose own readback fails, e.g.
    because that rank's device is already in an error state from the same
    timeout that produced the hang.

    Only valid to call after `qshmem_allreduce_1stage[dtype]` has run at
    least once for this `num_devices` (so the per-rank state is cached);
    returns all-`0xFFFFFFFF` otherwise.
    """
    var name = _qshmem_set_name(
        UInt32(num_devices),
        Int(dev_ctxs[0].device().id),
        _collective_group_stride[num_devices](dev_ctxs),
    )
    var out = Array[UInt32, num_devices](fill=UInt32(0xFFFFFFFF))

    guard case .some(existing) = _get_global_or_null(name) else:
        return out^

    var set = existing.unsafe_bitcast[_QshmemAllReduceSet]().unsafe_origin_cast[
        MutUnsafeAnyOrigin
    ]()
    for i in range(num_devices):
        var ctx = dev_ctxs[i]
        var header_host = List(length=3, fill=UInt32(0xFFFFFFFF))
        try:
            qshmem_copy(
                ctx,
                set[].data_bufs[i],
                header_host.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(12),
                QAIC_COPY_FROM_DEVICE,
            )
            out[i] = header_host[_AR_PROGRESS_WORD]
        except:
            out[i] = UInt32(0xFFFFFFFF)
    return out^
