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
"""The qshmem expert-parallel dispatch and combine on four ranks.

Cases, in the order `main` runs them:

1. The raise paths: routing tables too large for the `ep_data` header, an
   odd hidden size, a config larger than the regions, and more rows per rank
   than the config.
2. Dispatch, a stand-in for the experts that adds each row's global expert
   id, and combine, under every routing, three epochs back to back with no
   host synchronization and a 1-stage allreduce between epochs, all verified
   afterwards: seeded uniform over S = N*M tokens; every token to one rank's
   experts (which fills that rank's `tokens` exactly); every token to its own
   rank's experts (every peer span empty); uniform at S = 1 and S = 5, where
   some ranks have no real rows; and with 16 experts (fewer per rank than
   top-k), every token to one rank (which again fills its `tokens`) and every
   slot to one expert (which overflows them: the excess is dropped and the
   header's status says so); and a corrupt table one rank publishes, out of
   range, or, from a rank with a padding row, in range but descending, which
   its reader's dispatch and its own combine must each drop and flag. Per
   rank and epoch: the local
   `expert_start_indices` and `expert_ids`; every received row's source rank
   and token at its (local expert, source rank, slot) position; the NaN
   sentinels past `expert_start_indices[L]` untouched. Per routing: every
   rank's `STAB`, `PTAB` and `SEG` for the last epoch, read back from its
   `ep_data` header; every rank's progress marker DONE, the ranks' sequence
   counters equal, the header's record of the last call right, its status
   clear. Per rank and epoch for the combine: every slot of every real token
   holds its row plus the id of the expert it was routed to, and every padding
   slot and every slot an owner dropped holds zeros; every rank's combine
   progress marker DONE and its sequence counter equal to the dispatch's.
3. Pairing: a combine with no dispatch since the last combine raises; after
   a dispatch no combine undid, the next combine undoes the latest dispatch;
   a combine of another shape than its dispatch raises; and with one rank's
   header saying it already undid the dispatch, that rank returns zeros and
   flags it, its peers get zeros for its experts' rows, and none hangs.

Each rank routes its `P = ceil(S/N)` rows (padding rows included, as the
router sees them) to `top_k` distinct experts from a seeded generator, runs
`moe.create.indices` on its own device (checked against a host stable
counting sort), and gathers `permutated_states` on the host from the result.

Row `t` of rank `r` in epoch `e` is `x[t][0] = t+1`, `x[t][1] = r+1`,
`x[t][2] = e+1` and `((t+h) % 7) + 1` elsewhere, so every value is exact in
fp16, the checks are bit-exact, and a row names its source and epoch. Padding
rows are zero, as `distributed.dragonfly.sp.split` leaves them.

The default config is gemma4's 2048-token prefill chunk: hidden 2816, top-k 8,
128 experts, 512 tokens per rank. `QSHMEM_EP_TEST_MAX_TOKENS` overrides the
tokens per rank; the `test_qshmem_ep_4pe_decode` target sets 2, a
decode-sized config. `qshmem_setup` builds the process's shared qshmem
set with the EP/SP regions before anything else uses qshmem.
"""

from std.collections.string import atol
from std.os import getenv
from std.testing import assert_equal, assert_raises

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max.host.qshmem import qshmem_copy
from qaic_max.host.qaic import (
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
)

from builtin_kernels.qaic.moe_create_indices import _moe_create_indices
from builtin_kernels.qaic.qshmem_allreduce import (
    QshmemEpConfig,
    _AR_PROGRESS_DONE,
    _ep_ptab_offset,
    _ep_seg_offset,
    _ep_stab_offset,
    _ep_tables_end,
    _qshmem_ep_set,
    qshmem_allreduce_1stage,
)
from builtin_kernels.qaic.qshmem_setup import qshmem_setup
from builtin_kernels.qaic.qshmem_ep import (
    _EP_HDR_COMBINE_SEQ,
    _EP_HDR_DISPATCH_SEQ,
    _EP_HDR_LAST_DISPATCH_SEQ,
    _EP_HDR_LAST_RECEIVED,
    _EP_HDR_LAST_VALID,
    _EP_HDR_STATUS,
    _EP_STATUS_SPAN_OVERFLOW,
    _EP_STATUS_TOKENS_OVERFLOW,
    _EP_STATUS_UNPAIRED,
    qshmem_ep_combine_rank,
    qshmem_ep_dispatch_rank,
    qshmem_ep_read_header_word,
    qshmem_ep_read_progress,
)
from builtin_kernels.qaic.qshmem_sp import sp_rows, sp_valid_rows

from qshmem_test_utils import (
    ep_add_expert_ids,
    qshmem_test_has_devices,
    qshmem_test_ptrs,
)

comptime NUM_DEVICES: Int = 4
comptime DTYPE: DType = DType.float16
comptime HIDDEN: Int = 2816
comptime TOP_K: Int = 8
comptime N_EXPERTS: Int = 128
comptime LOCAL: Int = N_EXPERTS // NUM_DEVICES
comptime EPOCHS: Int = 3
comptime NBUF: Int = EPOCHS * NUM_DEVICES
"""Per-call buffers: index `e * NUM_DEVICES + r` is epoch `e`, rank `r`."""
comptime AR_NELEMS: Int = 5376
"""The interleaved 1-stage allreduce's payload: gemma4's decode size."""
comptime SENTINEL: UInt16 = 0x7E01
"""A NaN no row of the pattern can equal."""
comptime UNWRITTEN: UInt32 = 0xFFFFFFFF

comptime ROUTE_UNIFORM: Int = 0
comptime ROUTE_ONE_RANK: Int = 1
comptime ROUTE_LOCAL: Int = 2
comptime ROUTE_DUPLICATE: Int = 3
"""Every slot of every token to one expert of `TARGET_RANK`: breaks the
distinct-experts assumption, so the target's `tokens` overflow."""
comptime TARGET_RANK: Int = 2
"""The rank every token routes to under `ROUTE_ONE_RANK`."""


def _alloc_bufs[
    dtype: DType, n: Int
](dev_ctxs: DeviceContextArray, elems: Int) raises -> Array[
    DeviceBuffer[dtype], n
]:
    """`n` buffers of `elems` elements, buffer `k` on device
    `k % NUM_DEVICES`."""

    def make_buf(k: Int) raises {imm} -> DeviceBuffer[dtype]:
        return dev_ctxs[k % NUM_DEVICES].enqueue_create_buffer[dtype](elems)

    return Array[DeviceBuffer[dtype], n](fill_with=make_buf)


def _sync_all(dev_ctxs: DeviceContextArray) raises:
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()


def _none_ptr[
    dtype: DType
](mut buf: DeviceBuffer[dtype]) -> Pointer[NoneType, MutAnyOrigin]:
    return (
        buf.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )


def _x_value(rank: Int, t: Int, h: Int, epoch: Int) -> Scalar[DTYPE]:
    if h == 0:
        return Scalar[DTYPE](t + 1)
    if h == 1:
        return Scalar[DTYPE](rank + 1)
    if h == 2:
        return Scalar[DTYPE](epoch + 1)
    return Scalar[DTYPE](((t + h) % 7) + 1)


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next(mut self) -> Int:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return Int(self.s)


def _route(
    kind: Int, rank: Int, rows: Int, seed: Int, n_experts: Int
) -> List[Int32]:
    """`top_k` expert ids for each of `rows` tokens, distinct per token
    except under `ROUTE_DUPLICATE`. Under `ROUTE_ONE_RANK` and `ROUTE_LOCAL`
    a token takes as many of its experts from the one rank as it owns, the
    rest from the other ranks."""
    var local = n_experts // NUM_DEVICES
    var owner = TARGET_RANK if kind == ROUTE_ONE_RANK else rank
    var one_rank = kind == ROUTE_ONE_RANK or kind == ROUTE_LOCAL
    var rng = Rng(UInt32((seed * 1103515245 + 12345) & 0x7FFFFFFF) | 1)
    var ids = List[Int32](capacity=rows * TOP_K)
    for t in range(rows):
        for kk in range(TOP_K):
            if kind == ROUTE_DUPLICATE:
                ids.append(Int32(TARGET_RANK * local))
                continue
            while True:
                var e = rng.next() % n_experts
                if one_rank and kk < local:
                    e = owner * local + e % local
                elif one_rank and e // local == owner:
                    continue
                var dup = False
                for j in range(kk):
                    if Int(ids[t * TOP_K + j]) == e:
                        dup = True
                if not dup:
                    ids.append(Int32(e))
                    break
    return ids^


def _ref_sort(
    ids: List[Int32],
    mut order: List[UInt32],
    mut starts: List[UInt32],
    n_experts: Int,
):
    """The stable counting sort `moe.create.indices` implements."""
    var counts = List[Int](length=n_experts, fill=0)
    for i in range(len(ids)):
        counts[Int(ids[i])] += 1
    var offset = 0
    for e in range(n_experts):
        starts.append(UInt32(offset))
        offset += counts[e]
    starts.append(UInt32(offset))
    for e in range(n_experts):
        for i in range(len(ids)):
            if Int(ids[i]) == e:
                order.append(UInt32(i))


struct Inputs(Movable):
    """One routing's dispatch inputs for every epoch and rank, and the host
    copies the expected outputs are derived from."""

    var p_rows: Int
    var n_experts: Int
    var perm: Array[DeviceBuffer[DTYPE], NBUF]
    var teo: Array[DeviceBuffer[DType.uint32], NBUF]
    var esi: Array[DeviceBuffer[DType.uint32], NBUF]
    var valid: Array[DeviceBuffer[DType.uint32], NBUF]
    var host_teo: List[List[UInt32]]
    var host_esi: List[List[UInt32]]
    var host_valid: List[Int]
    var host_ids: List[List[Int32]]

    def __init__(
        out self,
        dev_ctxs: DeviceContextArray,
        kind: Int,
        total_rows: Int,
        seed: Int,
        n_experts: Int = N_EXPERTS,
    ) raises:
        var p = sp_rows(total_rows, NUM_DEVICES)
        var slots = p * TOP_K
        self.p_rows = p
        self.n_experts = n_experts
        self.perm = _alloc_bufs[DTYPE, NBUF](dev_ctxs, slots * HIDDEN)
        self.teo = _alloc_bufs[DType.uint32, NBUF](dev_ctxs, slots)
        self.esi = _alloc_bufs[DType.uint32, NBUF](dev_ctxs, n_experts + 1)
        self.valid = _alloc_bufs[DType.uint32, NBUF](dev_ctxs, 1)
        self.host_teo = List[List[UInt32]]()
        self.host_esi = List[List[UInt32]]()
        self.host_valid = List[Int]()
        self.host_ids = List[List[Int32]]()

        var topk = _alloc_bufs[DType.int32, NBUF](dev_ctxs, slots)
        var rto = _alloc_bufs[DType.uint32, NBUF](dev_ctxs, slots)
        var eids = _alloc_bufs[DType.int32, NBUF](dev_ctxs, n_experts)
        var stats = _alloc_bufs[DType.uint32, NBUF](dev_ctxs, 2)
        var host_ids = List(length=slots, fill=Int32(0))
        var host_u32 = List(length=max(slots, n_experts + 1), fill=UInt32(0))
        var host_x = List(length=slots * HIDDEN, fill=Scalar[DTYPE](0))

        var routes = List[List[Int32]]()
        for k in range(NBUF):
            var r = k % NUM_DEVICES
            var ids = _route(kind, r, p, seed * 7919 + k, n_experts)
            for i in range(slots):
                host_ids[i] = ids[i]
            dev_ctxs[r].enqueue_copy(topk[k], host_ids)
            dev_ctxs[r].synchronize()
            _moe_create_indices(
                topk[k].unsafe_ptr().as_unsafe_any_origin(),
                self.teo[k].unsafe_ptr().as_unsafe_any_origin(),
                self.esi[k].unsafe_ptr().as_unsafe_any_origin(),
                rto[k].unsafe_ptr().as_unsafe_any_origin(),
                eids[k].unsafe_ptr().as_unsafe_any_origin(),
                stats[k].unsafe_ptr().as_unsafe_any_origin(),
                slots,
                n_experts,
                dev_ctxs[r],
            )
            routes.append(ids^)
        _sync_all(dev_ctxs)

        for k in range(NBUF):
            var epoch, r = divmod(k, NUM_DEVICES)
            var want_order = List[UInt32]()
            var want_starts = List[UInt32]()
            _ref_sort(routes[k], want_order, want_starts, n_experts)

            var order = List[UInt32](capacity=slots)
            dev_ctxs[r].enqueue_copy(host_u32, self.teo[k])
            dev_ctxs[r].synchronize()
            for i in range(slots):
                order.append(host_u32[i])
            var starts = List[UInt32](capacity=n_experts + 1)
            dev_ctxs[r].enqueue_copy(host_u32, self.esi[k])
            dev_ctxs[r].synchronize()
            for e in range(n_experts + 1):
                starts.append(host_u32[e])
            if order != want_order or starts != want_starts:
                raise Error(
                    "moe.create.indices disagrees with the host sort on rank ",
                    r,
                    ", buffer ",
                    k,
                )

            var v = sp_valid_rows(r, p, total_rows)
            for i in range(slots):
                var t = Int(order[i]) // TOP_K
                for h in range(HIDDEN):
                    host_x[i * HIDDEN + h] = _x_value(
                        r, t, h, epoch
                    ) if t < v else Scalar[DTYPE](0)
            dev_ctxs[r].enqueue_copy(self.perm[k], host_x)
            host_u32[0] = UInt32(v)
            dev_ctxs[r].enqueue_copy(self.valid[k], host_u32)
            dev_ctxs[r].synchronize()
            self.host_teo.append(order^)
            self.host_esi.append(starts^)
            self.host_valid.append(v)

        self.host_ids = routes^
        _ = topk^
        _ = rto^
        _ = eids^
        _ = stats^


struct Outputs(Movable):
    var capacity: Int
    var local: Int
    var tokens: Array[DeviceBuffer[DTYPE], NBUF]
    var esi_l: Array[DeviceBuffer[DType.uint32], NBUF]
    var eids: Array[DeviceBuffer[DType.int32], NBUF]

    def __init__(
        out self, dev_ctxs: DeviceContextArray, p_rows: Int, local: Int
    ) raises:
        """Every output pre-filled with what no dispatch writes."""
        self.capacity = NUM_DEVICES * p_rows * min(TOP_K, local)
        self.local = local
        self.tokens = _alloc_bufs[DTYPE, NBUF](dev_ctxs, self.capacity * HIDDEN)
        self.esi_l = _alloc_bufs[DType.uint32, NBUF](dev_ctxs, local + 1)
        self.eids = _alloc_bufs[DType.int32, NBUF](dev_ctxs, local)
        var host = List(
            length=self.capacity * HIDDEN,
            fill=Scalar[DTYPE](from_bits=SENTINEL),
        )
        var host_u32 = List(length=local + 1, fill=UNWRITTEN)
        for k in range(NBUF):
            var r = k % NUM_DEVICES
            dev_ctxs[r].enqueue_copy(self.tokens[k], host)
            dev_ctxs[r].enqueue_copy(self.esi_l[k], host_u32)
            dev_ctxs[r].enqueue_copy(
                self.eids[k], host_u32.unsafe_ptr().unsafe_bitcast[Int32]()
            )
        _sync_all(dev_ctxs)
        # These lists' last use is an async copy; keep them alive past the sync.
        _ = host^
        _ = host_u32^


struct Combined(Movable):
    """Every call's expert outputs and combine output, the latter pre-filled
    with what no combine writes."""

    var c: Array[DeviceBuffer[DTYPE], NBUF]
    var out: Array[DeviceBuffer[DTYPE], NBUF]

    def __init__(
        out self, dev_ctxs: DeviceContextArray, capacity: Int, p_rows: Int
    ) raises:
        var out_elems = p_rows * TOP_K * HIDDEN
        self.c = _alloc_bufs[DTYPE, NBUF](dev_ctxs, capacity * HIDDEN)
        self.out = _alloc_bufs[DTYPE, NBUF](dev_ctxs, out_elems)
        var host = List(
            length=out_elems, fill=Scalar[DTYPE](from_bits=SENTINEL)
        )
        for k in range(NBUF):
            dev_ctxs[k % NUM_DEVICES].enqueue_copy(self.out[k], host)
        _sync_all(dev_ctxs)
        # This list's last use is an async copy; keep it alive past the sync.
        _ = host^


def _dispatch(
    dev_ctxs: DeviceContextArray,
    mut inp: Inputs,
    mut out: Outputs,
    k: Int,
    cfg: QshmemEpConfig,
) raises:
    var r = k % NUM_DEVICES
    qshmem_ep_dispatch_rank[DTYPE](
        _none_ptr(out.tokens[k]),
        _none_ptr(out.esi_l[k]),
        _none_ptr(out.eids[k]),
        _none_ptr(inp.perm[k]),
        _none_ptr(inp.teo[k]),
        _none_ptr(inp.esi[k]),
        _none_ptr(inp.valid[k]),
        inp.p_rows,
        QshmemEpConfig(
            cfg.hidden_size, cfg.top_k, inp.n_experts, cfg.max_tokens_per_rank
        ),
        UInt32(r),
        UInt32(NUM_DEVICES),
        dev_ctxs[r],
    )


def _experts(
    dev_ctxs: DeviceContextArray,
    inp: Inputs,
    dispatched: Outputs,
    cmb: Combined,
    k: Int,
) raises:
    var r = k % NUM_DEVICES
    var local = inp.n_experts // NUM_DEVICES
    ep_add_expert_ids(
        cmb.c[k],
        dispatched.tokens[k],
        dispatched.esi_l[k],
        local,
        r * local,
        HIDDEN,
        dev_ctxs[r],
    )


def _combine(
    dev_ctxs: DeviceContextArray,
    inp: Inputs,
    dst: Pointer[NoneType, MutAnyOrigin],
    expert_outputs: Pointer[NoneType, MutAnyOrigin],
    teo: Pointer[NoneType, MutAnyOrigin],
    k: Int,
    cfg: QshmemEpConfig,
) raises:
    var r = k % NUM_DEVICES
    qshmem_ep_combine_rank[DTYPE](
        dst,
        expert_outputs,
        teo,
        inp.p_rows,
        QshmemEpConfig(
            cfg.hidden_size, cfg.top_k, inp.n_experts, cfg.max_tokens_per_rank
        ),
        UInt32(r),
        UInt32(NUM_DEVICES),
        dev_ctxs[r],
    )


def _round_trip(
    dev_ctxs: DeviceContextArray,
    mut inp: Inputs,
    mut out: Outputs,
    mut cmb: Combined,
    k: Int,
    cfg: QshmemEpConfig,
) raises:
    """Combine `k`, from the expert outputs the stand-in made of dispatch
    `k`'s rows."""
    _experts(dev_ctxs, inp, out, cmb, k)
    var dst = _none_ptr(cmb.out[k])
    var expert_outputs = _none_ptr(cmb.c[k])
    _combine(dev_ctxs, inp, dst, expert_outputs, _none_ptr(inp.teo[k]), k, cfg)


def _capacity_drops(
    inp: Inputs, epoch_base: Int, capacity: Int
) -> List[List[Bool]]:
    """Per source rank and slot, whether the owner of the slot's expert
    dropped its row, its `tokens` being full: the dispatch's own order and
    cap."""
    var local = inp.n_experts // NUM_DEVICES
    var slots = inp.p_rows * TOP_K
    var drops = List[List[Bool]]()
    for _ in range(NUM_DEVICES):
        drops.append(List[Bool](length=slots, fill=False))
    for owner in range(NUM_DEVICES):
        var received = 0
        for e in range(local):
            var g = owner * local + e
            for s in range(NUM_DEVICES):
                ref order = inp.host_teo[epoch_base + s]
                ref starts = inp.host_esi[epoch_base + s]
                var bound = inp.host_valid[epoch_base + s] * TOP_K
                for i in range(Int(starts[g]), Int(starts[g + 1])):
                    if Int(order[i]) >= bound:
                        continue
                    if received < capacity:
                        received += 1
                    else:
                        drops[s][i] = True
    return drops^


def _check_combine(
    inp: Inputs,
    k: Int,
    host: ImmPointer[Scalar[DTYPE], _],
    drops: List[List[Bool]],
    zero_lo: Int,
    zero_hi: Int,
) -> Int:
    """Mismatches of rank `k % N`'s combine output for epoch `k / N`: a real
    token's slot holds its row plus its expert's id; a padding slot, a
    dropped one and every slot in `[zero_lo, zero_hi)` hold zeros."""
    var epoch, r = divmod(k, NUM_DEVICES)
    ref order = inp.host_teo[k]
    ref ids = inp.host_ids[k]
    var bound = inp.host_valid[k] * TOP_K
    var bits = host.unsafe_bitcast[UInt16]()
    var errors = 0
    for i in range(inp.p_rows * TOP_K):
        var q = Int(order[i])
        var t, slot = divmod(q, TOP_K)
        var zero = q >= bound or drops[r][i] or zero_lo <= i < zero_hi
        var expert = Scalar[DTYPE](Int(ids[q]))
        for h in range(HIDDEN):
            var ok: Bool
            if zero:
                ok = bits.unsafe_offset(q * HIDDEN + h)[] == 0
            else:
                ok = (
                    host.unsafe_offset(q * HIDDEN + h)[]
                    == _x_value(r, t, h, epoch) + expert
                )
            if not ok:
                if errors < 4:
                    print(
                        "  MISMATCH combine rank",
                        r,
                        "epoch",
                        epoch,
                        "token",
                        t,
                        "slot",
                        slot,
                        "expert",
                        ids[q],
                        "col",
                        h,
                        "got",
                        host.unsafe_offset(q * HIDDEN + h)[],
                        "want zero" if zero else "want row + expert",
                    )
                errors += 1
                break
    return errors


comptime ZEROS_NONE: Int = 0
comptime ZEROS_CORRUPT: Int = 1
"""Rank `writer`'s slots routed to rank 1's experts come back zero."""
comptime ZEROS_UNPAIRED: Int = 2
"""All of rank 0's slots, and every rank's slots routed to rank 0's experts,
come back zero."""


def _check_combines(
    dev_ctxs: DeviceContextArray,
    inp: Inputs,
    cmb: Combined,
    capacity: Int,
    zeros: Int = ZEROS_NONE,
    first_epoch: Int = 0,
    end_epoch: Int = EPOCHS,
    writer: Int = 0,
) raises -> Int:
    """Mismatches of the combine outputs of epochs `[first_epoch,
    end_epoch)`, with the slots `zeros` names expected zero."""
    var slots = inp.p_rows * TOP_K
    var local = inp.n_experts // NUM_DEVICES
    var host = List(length=slots * HIDDEN, fill=Scalar[DTYPE](0))
    var errors = 0
    for e in range(first_epoch, end_epoch):
        var drops = _capacity_drops(inp, e * NUM_DEVICES, capacity)
        for r in range(NUM_DEVICES):
            var k = e * NUM_DEVICES + r
            dev_ctxs[r].enqueue_copy(host, cmb.out[k])
            dev_ctxs[r].synchronize()
            var zero_lo = slots
            var zero_hi = slots
            if zeros == ZEROS_CORRUPT and r == writer:
                zero_lo = Int(inp.host_esi[k][local])
                zero_hi = Int(inp.host_esi[k][2 * local])
            elif zeros == ZEROS_UNPAIRED:
                zero_lo = 0
                zero_hi = slots if r == 0 else Int(inp.host_esi[k][local])
            errors += _check_combine(
                inp, k, host.unsafe_ptr(), drops, zero_lo, zero_hi
            )
    return errors


def _check_combine_header(
    dev_ctxs: DeviceContextArray, calls: Int
) raises -> Int:
    var progress = qshmem_ep_read_progress[NUM_DEVICES](dev_ctxs, combine=True)
    var seqs = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_COMBINE_SEQ
    )
    var errors = 0
    for r in range(NUM_DEVICES):
        if progress[r] != _AR_PROGRESS_DONE or Int(seqs[r]) != calls:
            print(
                "  rank",
                r,
                "combine progress",
                progress[r],
                "sequence",
                seqs[r],
                "; expected",
                _AR_PROGRESS_DONE,
                calls,
            )
            errors += 1
    return errors


# ===-----------------------------------------------------------------------===#
# Case: raise paths
# ===-----------------------------------------------------------------------===#


def _case_raises(dev_ctxs: DeviceContextArray, cfg: QshmemEpConfig) raises:
    print("\n==== ep.dispatch: raise paths ====")
    with assert_raises(contains="ep_data header"):
        QshmemEpConfig(HIDDEN, TOP_K, 4096, 1).validate(NUM_DEVICES)
    with assert_raises(contains="must be even"):
        QshmemEpConfig(HIDDEN - 1, TOP_K, N_EXPERTS, 1).validate(NUM_DEVICES)
    # The EP/SP collectives look up only a contiguous group.
    var ctxs = Array[type_of(dev_ctxs[0]), 2](fill=dev_ctxs[0])
    ctxs[1] = dev_ctxs[2]
    var spaced = DeviceContextArray[2, type_of(dev_ctxs).target](ctxs^)
    with assert_raises(contains="contiguous devices"):
        qshmem_setup(spaced, QshmemEpConfig(HIDDEN, TOP_K, N_EXPERTS, 1))

    var inp = Inputs(dev_ctxs, ROUTE_UNIFORM, 1, 1)
    var out = Outputs(dev_ctxs, inp.p_rows, LOCAL)
    with assert_raises(contains="too small"):
        _dispatch(
            dev_ctxs,
            inp,
            out,
            0,
            QshmemEpConfig(
                HIDDEN, TOP_K, N_EXPERTS, 2 * cfg.max_tokens_per_rank
            ),
        )
    inp.p_rows = cfg.max_tokens_per_rank + 1
    with assert_raises(contains="rows per rank outside"):
        _dispatch(dev_ctxs, inp, out, 0, cfg)
    _ = inp^
    _ = out^
    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: routings
# ===-----------------------------------------------------------------------===#


def _check_rank(
    inp: Inputs,
    k: Int,
    tokens: ImmPointer[Scalar[DTYPE], _],
    esi_l: ImmPointer[UInt32, _],
    eids: ImmPointer[Int32, _],
    capacity: Int,
    dropped_source: Int = -1,
) -> Tuple[Int, Int]:
    """Mismatches of rank `k % N`'s outputs for epoch `k / N`, and the rows
    routed to it, which may exceed `capacity`: the dispatch keeps the first
    `capacity` in output order and drops the rest, and all of
    `dropped_source`'s."""
    var epoch, r = divmod(k, NUM_DEVICES)
    var epoch_base = k - r
    var local = inp.n_experts // NUM_DEVICES
    var errors = 0
    var row = 0
    for e in range(local):
        if esi_l.unsafe_offset(e)[] != UInt32(min(row, capacity)):
            if errors < 4:
                print(
                    "  MISMATCH rank",
                    r,
                    "esi_l",
                    e,
                    esi_l.unsafe_offset(e)[],
                    "want",
                    row,
                )
            errors += 1
        if eids.unsafe_offset(e)[] != Int32(e):
            errors += 1
        var g = r * local + e
        for s in range(NUM_DEVICES):
            if s == dropped_source:
                continue
            var src = epoch_base + s
            ref order = inp.host_teo[src]
            ref starts = inp.host_esi[src]
            var bound = inp.host_valid[src] * TOP_K
            for i in range(Int(starts[g]), Int(starts[g + 1])):
                if Int(order[i]) >= bound:
                    continue
                var t = Int(order[i]) // TOP_K
                if row >= capacity:
                    row += 1
                    continue
                for h in range(HIDDEN):
                    var got = tokens.unsafe_offset(row * HIDDEN + h)[]
                    var want = _x_value(s, t, h, epoch)
                    if got != want:
                        if errors < 4:
                            print(
                                "  MISMATCH rank",
                                r,
                                "expert",
                                e,
                                "source",
                                s,
                                "token",
                                t,
                                "row",
                                row,
                                "col",
                                h,
                                "got",
                                got,
                                "want",
                                want,
                            )
                        errors += 1
                        break
                row += 1
    if esi_l.unsafe_offset(local)[] != UInt32(min(row, capacity)):
        print(
            "  MISMATCH rank",
            r,
            "esi_l[L]",
            esi_l.unsafe_offset(local)[],
            "want",
            row,
        )
        errors += 1
    var bits = tokens.unsafe_bitcast[UInt16]()
    for i in range(min(row, capacity) * HIDDEN, capacity * HIDDEN):
        if bits.unsafe_offset(i)[] != SENTINEL:
            if errors < 4:
                print("  rank", r, "wrote past its rows at element", i)
            errors += 1
            break
    return (errors, row)


def _check_tables(dev_ctxs: DeviceContextArray, inp: Inputs) raises -> Int:
    """Mismatches of every rank's `ep_data` routing tables, which hold the
    last epoch's: the `STAB` it published, the `PTAB` it pulled from its
    peers, and the `SEG` it keeps for the combine."""
    var base = NBUF - NUM_DEVICES
    var n_experts = inp.n_experts
    var local = n_experts // NUM_DEVICES
    var capacity = NUM_DEVICES * inp.p_rows * min(TOP_K, local)
    var stab = List[UInt32](length=NUM_DEVICES * 2 * n_experts, fill=0)
    for s in range(NUM_DEVICES):
        ref order = inp.host_teo[base + s]
        ref starts = inp.host_esi[base + s]
        var bound = inp.host_valid[base + s] * TOP_K
        for g in range(n_experts):
            var n = 0
            for i in range(Int(starts[g]), Int(starts[g + 1])):
                if Int(order[i]) < bound:
                    n += 1
            stab[2 * (s * n_experts + g)] = starts[g]
            stab[2 * (s * n_experts + g) + 1] = UInt32(n)

    # The test's group is devices 0-3, so rank 0 runs on device 0.
    var set = _qshmem_ep_set(UInt32(NUM_DEVICES), base=0)
    var nbytes = _ep_tables_end(n_experts)
    var host = List(length=nbytes // 4, fill=UInt32(0))
    var stab_w = _ep_stab_offset() // 4
    var ptab_w = _ep_ptab_offset(n_experts) // 4
    var seg_w = _ep_seg_offset(n_experts) // 4
    var errors = 0
    for r in range(NUM_DEVICES):
        qshmem_copy(
            dev_ctxs[r],
            set[].ep_data_bufs[r],
            host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(nbytes),
            QAIC_COPY_FROM_DEVICE,
        )
        for i in range(2 * n_experts):
            var want = stab[2 * r * n_experts + i]
            if host[stab_w + i] != want:
                if errors < 8:
                    print(
                        "  rank",
                        r,
                        "STAB word",
                        i,
                        "got",
                        host[stab_w + i],
                        "want",
                        want,
                    )
                errors += 1
        for p in range(NUM_DEVICES):
            if p == r:
                continue
            for i in range(2 * local):
                var got = host[ptab_w + 2 * p * local + i]
                var want = stab[2 * (p * n_experts + r * local) + i]
                if got != want:
                    if errors < 8:
                        print(
                            "  rank",
                            r,
                            "PTAB peer",
                            p,
                            "word",
                            i,
                            "got",
                            got,
                            "want",
                            want,
                        )
                    errors += 1

        var received = 0
        for e in range(local):
            for s in range(NUM_DEVICES):
                var entry = 2 * (s * n_experts + r * local + e)
                var n = Int(stab[entry + 1])
                var src_row = 0
                if n > 0:
                    src_row = Int(stab[entry])
                    if s != r:
                        for first in range(local):
                            var f = 2 * (s * n_experts + r * local + first)
                            if stab[f + 1] > 0:
                                src_row -= Int(stab[f])
                                break
                n = min(n, capacity - received)
                var w = seg_w + 3 * (e * NUM_DEVICES + s)
                if (
                    host[w] != UInt32(n)
                    or host[w + 1] != UInt32(received)
                    or host[w + 2] != UInt32(src_row)
                ):
                    if errors < 8:
                        print(
                            "  rank",
                            r,
                            "SEG",
                            e,
                            s,
                            "got",
                            host[w],
                            host[w + 1],
                            host[w + 2],
                            "want",
                            n,
                            received,
                            src_row,
                        )
                    errors += 1
                received += n
    return errors


def _case_routing(
    dev_ctxs: DeviceContextArray,
    cfg: QshmemEpConfig,
    name: StaticString,
    kind: Int,
    total_rows: Int,
    seed: Int,
    mut ar_in: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    mut ar_out: Array[DeviceBuffer[DTYPE], (EPOCHS - 1) * NUM_DEVICES],
    mut calls: Int,
    n_experts: Int = N_EXPERTS,
) raises:
    var local = n_experts // NUM_DEVICES
    var inp = Inputs(dev_ctxs, kind, total_rows, seed, n_experts)
    var out = Outputs(dev_ctxs, inp.p_rows, local)
    var cmb = Combined(dev_ctxs, out.capacity, inp.p_rows)
    print(
        "  ",
        name,
        ": S =",
        total_rows,
        " P =",
        inp.p_rows,
        " valid rows per rank:",
        inp.host_valid[0],
        inp.host_valid[1],
        inp.host_valid[2],
        inp.host_valid[3],
    )

    var ar_in_ptrs = qshmem_test_ptrs(ar_in)
    var counts = Array[Int, NUM_DEVICES](fill=AR_NELEMS)
    for e in range(EPOCHS):
        for r in range(NUM_DEVICES):
            _dispatch(dev_ctxs, inp, out, e * NUM_DEVICES + r, cfg)
        for r in range(NUM_DEVICES):
            _round_trip(dev_ctxs, inp, out, cmb, e * NUM_DEVICES + r, cfg)
        if e + 1 < EPOCHS:
            comptime RawPtr = Pointer[NoneType, MutAnyOrigin]
            var ar_out_ptrs = Array[RawPtr, NUM_DEVICES](
                fill_with=lambda i {ref ar_out, imm}: _none_ptr(
                    ar_out[e * NUM_DEVICES + i]
                )
            )
            qshmem_allreduce_1stage[DTYPE](
                ar_in_ptrs, ar_out_ptrs, counts, dev_ctxs
            )
    _sync_all(dev_ctxs)
    calls += EPOCHS

    var host = List(length=out.capacity * HIDDEN, fill=Scalar[DTYPE](0))
    var esi_l = List(length=local + 1, fill=UInt32(0))
    var eids = List(length=local, fill=Int32(0))
    var errors = 0
    var received = Array[Int, NBUF](fill=0)
    for k in range(NBUF):
        var r = k % NUM_DEVICES
        dev_ctxs[r].enqueue_copy(host, out.tokens[k])
        dev_ctxs[r].enqueue_copy(esi_l, out.esi_l[k])
        dev_ctxs[r].enqueue_copy(eids, out.eids[k])
        dev_ctxs[r].synchronize()
        var bad, rows = _check_rank(
            inp,
            k,
            host.unsafe_ptr(),
            esi_l.unsafe_ptr(),
            eids.unsafe_ptr(),
            out.capacity,
        )
        if rows > out.capacity and kind != ROUTE_DUPLICATE:
            print("  rank", r, "was routed", rows, "rows past its capacity")
            bad += 1
        errors += bad
        received[k] = min(rows, out.capacity)

    for k in range(NBUF):
        var r = k % NUM_DEVICES
        var want = -1
        var all_valid = total_rows == NUM_DEVICES * inp.p_rows
        if (kind == ROUTE_ONE_RANK and all_valid) or kind == ROUTE_DUPLICATE:
            if r == TARGET_RANK:
                want = out.capacity
            elif local >= TOP_K or kind == ROUTE_DUPLICATE:
                want = 0
        elif kind == ROUTE_LOCAL and local >= TOP_K:
            want = inp.host_valid[k] * TOP_K
        if want >= 0 and received[k] != want:
            print("  rank", r, "received", received[k], "rows, want", want)
            errors += 1
    print(
        "    rows received in the last epoch:",
        received[NBUF - 4],
        received[NBUF - 3],
        received[NBUF - 2],
        received[NBUF - 1],
    )

    # Ranks contribute 1..4 everywhere, so every element sums to 10.
    var ar_host = List(length=AR_NELEMS, fill=Scalar[DTYPE](0))
    for k in range((EPOCHS - 1) * NUM_DEVICES):
        dev_ctxs[k % NUM_DEVICES].enqueue_copy(ar_host, ar_out[k])
        dev_ctxs[k % NUM_DEVICES].synchronize()
        for i in range(AR_NELEMS):
            if ar_host[i] != Scalar[DTYPE](10):
                errors += 1

    errors += _check_tables(dev_ctxs, inp)
    errors += _check_combines(dev_ctxs, inp, cmb, out.capacity)
    errors += _check_combine_header(dev_ctxs, calls)
    var progress = qshmem_ep_read_progress[NUM_DEVICES](dev_ctxs)
    var seqs = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_DISPATCH_SEQ
    )
    var last = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_LAST_DISPATCH_SEQ
    )
    var last_valid = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_LAST_VALID
    )
    var last_received = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_LAST_RECEIVED
    )
    var status = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_STATUS
    )
    for r in range(NUM_DEVICES):
        var k = NBUF - NUM_DEVICES + r
        var want_status: UInt32 = 0
        if kind == ROUTE_DUPLICATE and r == TARGET_RANK:
            want_status = _EP_STATUS_TOKENS_OVERFLOW
        if (
            progress[r] != _AR_PROGRESS_DONE
            or Int(seqs[r]) != calls
            or last[r] != seqs[r]
            or Int(last_valid[r]) != inp.host_valid[k]
            or Int(last_received[r]) != received[k]
            or status[r] != want_status
        ):
            print(
                "  rank",
                r,
                "progress",
                progress[r],
                "sequence",
                seqs[r],
                "last",
                last[r],
                "valid",
                last_valid[r],
                "received",
                last_received[r],
                "status",
                status[r],
                "; expected",
                _AR_PROGRESS_DONE,
                calls,
                calls,
                inp.host_valid[k],
                received[k],
                want_status,
            )
            errors += 1
    print("    errors:", errors)
    _ = inp^
    _ = out^
    _ = cmb^
    assert_equal(errors, 0)


def _case_corrupt_table(
    dev_ctxs: DeviceContextArray,
    cfg: QshmemEpConfig,
    mut calls: Int,
    descending: Bool,
) raises:
    """A rank publishes a corrupt `STAB` entry for rank 1's experts, from a
    corrupted `global_expert_start_indices`. Rank 1's dispatch must drop that
    rank's rows, and that rank's combine must return zeros for its slots
    routed to rank 1; both set `_EP_STATUS_SPAN_OVERFLOW` and nothing else,
    the other ranks' status stays clear, every other output must be right,
    and no rank may hang.

    An entry out of range comes from rank 0, at S = N*M. An entry in range
    but below its predecessor comes from the last rank, at an S that gives it
    a padding row: its counts then come from a search bounded by its real
    slots, so the predecessor's is an empty entry in range, and only the
    order check rejects the table."""
    comptime READER = 1
    var full = NUM_DEVICES * cfg.max_tokens_per_rank
    var writer = NUM_DEVICES - 1 if descending else 0
    var total_rows = full - 1 if descending else full
    var inp = Inputs(
        dev_ctxs, ROUTE_UNIFORM, total_rows, 14 if descending else 8
    )
    var out = Outputs(dev_ctxs, inp.p_rows, LOCAL)
    var cmb = Combined(dev_ctxs, out.capacity, inp.p_rows)
    var host_u32 = List(length=N_EXPERTS + 1, fill=UInt32(0))
    var first = READER * LOCAL
    for e in range(EPOCHS):
        var k = e * NUM_DEVICES + writer
        for i in range(N_EXPERTS + 1):
            host_u32[i] = inp.host_esi[k][i]
        if not descending:
            host_u32[first + 1] = 0x80000001
        elif host_u32[first] == 0:
            raise Error(
                "rank ", writer, " routes no slot below rank 1's experts"
            )
        else:
            host_u32[first + 1] = host_u32[first] - 1
        dev_ctxs[writer].enqueue_copy(inp.esi[k], host_u32)
    _sync_all(dev_ctxs)
    # This list's last use is an async copy; keep it alive past the sync.
    _ = host_u32^
    for r in range(NUM_DEVICES):
        _set_header_word(dev_ctxs, r, _EP_HDR_STATUS, 0)
    print(
        "   corrupt table : S =",
        total_rows,
        " rank",
        writer,
        "-> rank 1 entries",
        "descending" if descending else "out of range",
    )

    for e in range(EPOCHS):
        for r in range(NUM_DEVICES):
            _dispatch(dev_ctxs, inp, out, e * NUM_DEVICES + r, cfg)
        for r in range(NUM_DEVICES):
            _round_trip(dev_ctxs, inp, out, cmb, e * NUM_DEVICES + r, cfg)
    _sync_all(dev_ctxs)
    calls += EPOCHS

    var host = List(length=out.capacity * HIDDEN, fill=Scalar[DTYPE](0))
    var esi_l = List(length=LOCAL + 1, fill=UInt32(0))
    var eids = List(length=LOCAL, fill=Int32(0))
    var errors = 0
    for k in range(NBUF):
        var r = k % NUM_DEVICES
        dev_ctxs[r].enqueue_copy(host, out.tokens[k])
        dev_ctxs[r].enqueue_copy(esi_l, out.esi_l[k])
        dev_ctxs[r].enqueue_copy(eids, out.eids[k])
        dev_ctxs[r].synchronize()
        var bad, _ = _check_rank(
            inp,
            k,
            host.unsafe_ptr(),
            esi_l.unsafe_ptr(),
            eids.unsafe_ptr(),
            out.capacity,
            writer if r == READER else -1,
        )
        errors += bad
    errors += _check_combines(
        dev_ctxs, inp, cmb, out.capacity, zeros=ZEROS_CORRUPT, writer=writer
    )
    errors += _check_combine_header(dev_ctxs, calls)

    var progress = qshmem_ep_read_progress[NUM_DEVICES](dev_ctxs)
    var seqs = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_DISPATCH_SEQ
    )
    var status = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_STATUS
    )
    for r in range(NUM_DEVICES):
        var flagged = r == writer or r == READER
        var want_status = _EP_STATUS_SPAN_OVERFLOW if flagged else UInt32(0)
        if (
            progress[r] != _AR_PROGRESS_DONE
            or Int(seqs[r]) != calls
            or status[r] != want_status
        ):
            print(
                "  rank",
                r,
                "progress",
                progress[r],
                "sequence",
                seqs[r],
                "status",
                status[r],
                "; expected",
                _AR_PROGRESS_DONE,
                calls,
                want_status,
            )
            errors += 1
    print("    errors:", errors)
    _ = inp^
    _ = out^
    _ = cmb^
    assert_equal(errors, 0)


def _case_routings(
    dev_ctxs: DeviceContextArray, cfg: QshmemEpConfig, mut calls: Int
) raises:
    print("\n==== ep.dispatch: 4-PE routings, three epochs each ====")
    var ar_in = _alloc_bufs[DTYPE, NUM_DEVICES](dev_ctxs, AR_NELEMS)
    var ar_out = _alloc_bufs[DTYPE, (EPOCHS - 1) * NUM_DEVICES](
        dev_ctxs, AR_NELEMS
    )
    var host = List(length=AR_NELEMS, fill=Scalar[DTYPE](0))
    for r in range(NUM_DEVICES):
        for i in range(AR_NELEMS):
            host[i] = Scalar[DTYPE](r + 1)
        dev_ctxs[r].enqueue_copy(ar_in[r], host)
        dev_ctxs[r].synchronize()

    # The allreduce writes its payload size into its header only when the
    # size changes, under a drain; doing it once here keeps that drain out of
    # the epochs, which must run with no host synchronization.
    comptime RawPtr = Pointer[NoneType, MutAnyOrigin]
    var ar_out_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: _none_ptr(ar_out[i])
    )
    qshmem_allreduce_1stage[DTYPE](
        qshmem_test_ptrs(ar_in),
        ar_out_ptrs,
        Array[Int, NUM_DEVICES](fill=AR_NELEMS),
        dev_ctxs,
    )
    _sync_all(dev_ctxs)

    var full = NUM_DEVICES * cfg.max_tokens_per_rank
    _case_routing(
        dev_ctxs, cfg, "uniform", ROUTE_UNIFORM, full, 1, ar_in, ar_out, calls
    )
    _case_routing(
        dev_ctxs,
        cfg,
        "all to one rank",
        ROUTE_ONE_RANK,
        full,
        2,
        ar_in,
        ar_out,
        calls,
    )
    _case_routing(
        dev_ctxs, cfg, "all local", ROUTE_LOCAL, full, 3, ar_in, ar_out, calls
    )
    _case_routing(
        dev_ctxs, cfg, "decode", ROUTE_UNIFORM, 1, 4, ar_in, ar_out, calls
    )
    _case_routing(
        dev_ctxs, cfg, "S = 5", ROUTE_UNIFORM, 5, 5, ar_in, ar_out, calls
    )
    # Fewer local experts than top_k, so `tokens` holds min(top_k, L) = L
    # rows per token. The duplicate routing runs last: its status bit stays.
    _case_routing(
        dev_ctxs,
        cfg,
        "E = 16, all to one rank",
        ROUTE_ONE_RANK,
        full,
        6,
        ar_in,
        ar_out,
        calls,
        16,
    )
    _case_routing(
        dev_ctxs,
        cfg,
        "E = 16, duplicate experts",
        ROUTE_DUPLICATE,
        full,
        7,
        ar_in,
        ar_out,
        calls,
        16,
    )
    _case_corrupt_table(dev_ctxs, cfg, calls, descending=False)
    _case_corrupt_table(dev_ctxs, cfg, calls, descending=True)
    _ = ar_in^
    _ = ar_out^
    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: pairing
# ===-----------------------------------------------------------------------===#


def _set_header_word(
    dev_ctxs: DeviceContextArray, rank: Int, word: Int, value: UInt32
) raises:
    """Writes word `word` of `rank`'s `ep_data` header."""
    # The test's group is devices 0-3, so rank 0 runs on device 0.
    var set = _qshmem_ep_set(UInt32(NUM_DEVICES), base=0)
    var host: List[UInt32] = [value]
    qshmem_copy(
        dev_ctxs[rank],
        set[].ep_data_bufs[rank],
        host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(4),
        QAIC_COPY_TO_DEVICE,
        offset=UInt64(4 * word),
    )


def _case_pairing(
    dev_ctxs: DeviceContextArray, cfg: QshmemEpConfig, mut calls: Int
) raises:
    """A combine undoes the last dispatch on its rank, once."""
    print("\n==== ep.combine: pairing ====")
    var full = NUM_DEVICES * cfg.max_tokens_per_rank
    var inp = Inputs(dev_ctxs, ROUTE_UNIFORM, full, 12)
    var out = Outputs(dev_ctxs, inp.p_rows, LOCAL)
    var cmb = Combined(dev_ctxs, out.capacity, inp.p_rows)

    var dst = _none_ptr(cmb.out[0])
    var expert_outputs = _none_ptr(out.tokens[0])
    with assert_raises(contains="no dispatch since its last combine"):
        _combine(
            dev_ctxs, inp, dst, expert_outputs, _none_ptr(inp.teo[0]), 0, cfg
        )
    print("  with every dispatch combined: raises")

    # Epoch 0's dispatch is never combined; epoch 1's combine undoes epoch 1.
    for e in range(2):
        for r in range(NUM_DEVICES):
            _dispatch(dev_ctxs, inp, out, e * NUM_DEVICES + r, cfg)
    for r in range(NUM_DEVICES):
        _round_trip(dev_ctxs, inp, out, cmb, NUM_DEVICES + r, cfg)
    _sync_all(dev_ctxs)
    calls += 2
    var errors = _check_combines(
        dev_ctxs, inp, cmb, out.capacity, first_epoch=1, end_epoch=2
    )
    errors += _check_combine_header(dev_ctxs, calls)
    assert_equal(errors, 0)
    print("  after a dispatch no combine undid: undoes the latest")

    var small = Inputs(dev_ctxs, ROUTE_UNIFORM, 1, 13)
    var small_out = Outputs(dev_ctxs, small.p_rows, LOCAL)
    var small_cmb = Combined(dev_ctxs, small_out.capacity, small.p_rows)
    for r in range(NUM_DEVICES):
        _dispatch(dev_ctxs, inp, out, 2 * NUM_DEVICES + r, cfg)
    calls += 1
    var small_dst = _none_ptr(small_cmb.out[0])
    var small_outputs = _none_ptr(small_out.tokens[0])
    with assert_raises(contains="differs from its dispatch's"):
        _combine(
            dev_ctxs,
            small,
            small_dst,
            small_outputs,
            _none_ptr(small.teo[0]),
            0,
            cfg,
        )
    for r in range(NUM_DEVICES):
        _round_trip(dev_ctxs, inp, out, cmb, 2 * NUM_DEVICES + r, cfg)
    _sync_all(dev_ctxs)
    errors = _check_combines(
        dev_ctxs, inp, cmb, out.capacity, first_epoch=2, end_epoch=3
    )
    assert_equal(errors, 0)
    print("  of another shape than its dispatch: raises")

    # Rank 0's header says it already undid this dispatch, so only it is
    # unpaired; it must not leave its peers pulling its stale rows.
    for r in range(NUM_DEVICES):
        _dispatch(dev_ctxs, inp, out, r, cfg)
    _sync_all(dev_ctxs)
    calls += 1
    _set_header_word(dev_ctxs, 0, _EP_HDR_COMBINE_SEQ, UInt32(calls))
    for r in range(NUM_DEVICES):
        _round_trip(dev_ctxs, inp, out, cmb, r, cfg)
    _sync_all(dev_ctxs)
    errors = _check_combines(
        dev_ctxs,
        inp,
        cmb,
        out.capacity,
        zeros=ZEROS_UNPAIRED,
        end_epoch=1,
    )
    errors += _check_combine_header(dev_ctxs, calls)
    var status = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_STATUS
    )
    for r in range(NUM_DEVICES):
        if ((status[r] & _EP_STATUS_UNPAIRED) != 0) != (r == 0):
            print("  rank", r, "status", status[r])
            errors += 1
    assert_equal(errors, 0)
    print("  one rank unpaired: zeros from it and for its experts")
    print("PASS")
    _ = inp^
    _ = out^
    _ = cmb^
    _ = small^
    _ = small_out^
    _ = small_cmb^


# ===-----------------------------------------------------------------------===#
# Runner
# ===-----------------------------------------------------------------------===#


def main() raises:
    if not qshmem_test_has_devices("test_qshmem_ep_4pe", NUM_DEVICES):
        print("\nALL CASES PASS")
        return

    var max_tokens = atol(getenv("QSHMEM_EP_TEST_MAX_TOKENS", "512"))
    var cfg = QshmemEpConfig(HIDDEN, TOP_K, N_EXPERTS, max_tokens)

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )

    print("config", cfg, "ep_data", cfg.ep_data_bytes(NUM_DEVICES), "B")
    qshmem_setup(dev_ctxs, cfg)

    var calls = 0
    _case_raises(dev_ctxs, cfg)
    _case_routings(dev_ctxs, cfg, calls)
    _case_pairing(dev_ctxs, cfg, calls)
    print("\nALL CASES PASS")
