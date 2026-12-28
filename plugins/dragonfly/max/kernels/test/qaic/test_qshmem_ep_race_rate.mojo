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
"""Rate test for the qshmem expert-parallel collectives on four ranks.

Each iteration runs, on every rank, the sequence-parallel allgather, a
reduce-scatter of its output, the EP dispatch, a stand-in for the experts that
adds each row's global expert id, and the EP combine, then checks the
allgather, reduce-scatter and combine results on device. The reduce-scatter
lands in the allgather's blocks, so this is also the test of their sharing
them with no host drain in between. It follows this discipline:

* Every iteration allocates its own payload buffers, so no descriptor
  address repeats from one iteration to the next.
* Nothing is read back until the end: a host round trip drains the devices,
  and a drained device hides overlap faults.
* The data varies per iteration: the iteration picks one of seven routings,
  each with its own token count, rows and experts, so a rank that reads a
  stale buffer compares unequal.
* 1000 iterations, and the test is meant to be run more than once.

The check kernel compares every word of those outputs against
expectations the host built once per routing, and counts the
iterations with any mismatch. `FAULT_AT` makes one iteration fail on purpose,
to show the counter can report one.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray

from qaic_max import NPUExecutionConfiguration
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max.target import npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

from builtin_kernels.qaic.qshmem_allreduce import (
    QshmemEpConfig,
    _AR_PROGRESS_DONE,
)
from builtin_kernels.qaic.qshmem_setup import qshmem_setup
from builtin_kernels.qaic.qshmem_ep import (
    _EP_HDR_COMBINE_SEQ,
    _EP_HDR_DISPATCH_SEQ,
    _EP_HDR_STATUS,
    qshmem_ep_combine_rank,
    qshmem_ep_dispatch_rank,
    qshmem_ep_read_header_word,
    qshmem_ep_read_progress,
)
from builtin_kernels.qaic.qshmem_sp import (
    qshmem_sp_allgather_rank,
    qshmem_sp_reduce_scatter_rank,
    sp_rows,
    sp_valid_rows,
)
from qaic_max.dma import DMAOps

from qshmem_test_utils import ep_add_expert_ids, qshmem_test_has_devices

comptime NUM_DEVICES: Int = 4
comptime DTYPE: DType = DType.float16
comptime HIDDEN: Int = 2816
comptime TOP_K: Int = 8
comptime N_EXPERTS: Int = 128
comptime LOCAL: Int = N_EXPERTS // NUM_DEVICES
comptime MAX_TOKENS: Int = 8
"""Tokens per rank the regions are sized for: S up to 32."""
comptime ROUTINGS: Int = 7
comptime ITERS: Int = 1000
comptime FAULT_AT: Int = 0
"""Set non-zero to fail the check at that execution on purpose; 0 disables
it."""
comptime _CHUNK_WORDS: Int = 1 << 14


def _x_value(rank: Int, t: Int, h: Int, routing: Int) -> Scalar[DTYPE]:
    if h == 0:
        return Scalar[DTYPE](t + 1)
    if h == 1:
        return Scalar[DTYPE](rank + 1)
    if h == 2:
        return Scalar[DTYPE](routing + 1)
    return Scalar[DTYPE](((t + h + routing) % 7) + 1)


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next(mut self) -> Int:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return Int(self.s)


def _alloc[
    dtype: DType
](
    ctx: DeviceContext,
    host: ImmPointer[Scalar[dtype], _],
    n: Int,
) raises -> DeviceBuffer[dtype]:
    """A device copy of `n` elements of `host`, which is free to reuse on
    return."""
    var buf = ctx.enqueue_create_buffer[dtype](n)
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()
    return buf^


struct Routing(Movable):
    """One routing's inputs and expected outputs, resident on every rank."""

    var total_rows: Int
    var p_rows: Int
    var x_sp: List[DeviceBuffer[DTYPE]]
    var perm: List[DeviceBuffer[DTYPE]]
    var teo: List[DeviceBuffer[DType.uint32]]
    var esi: List[DeviceBuffer[DType.uint32]]
    var valid: List[DeviceBuffer[DType.uint32]]
    var want_gather: List[DeviceBuffer[DTYPE]]
    var want_sum: List[DeviceBuffer[DTYPE]]
    var want_combine: List[DeviceBuffer[DTYPE]]

    def __init__(out self, dev_ctxs: DeviceContextArray, routing: Int) raises:
        var total_rows = NUM_DEVICES * MAX_TOKENS - 3 * routing
        var p = sp_rows(total_rows, NUM_DEVICES)
        var slots = p * TOP_K
        self.total_rows = total_rows
        self.p_rows = p
        self.x_sp = List[DeviceBuffer[DTYPE]]()
        self.perm = List[DeviceBuffer[DTYPE]]()
        self.teo = List[DeviceBuffer[DType.uint32]]()
        self.esi = List[DeviceBuffer[DType.uint32]]()
        self.valid = List[DeviceBuffer[DType.uint32]]()
        self.want_gather = List[DeviceBuffer[DTYPE]]()
        self.want_sum = List[DeviceBuffer[DTYPE]]()
        self.want_combine = List[DeviceBuffer[DTYPE]]()

        var gather = List(length=total_rows * HIDDEN, fill=Scalar[DTYPE](0))
        var x = List(length=p * HIDDEN, fill=Scalar[DTYPE](0))
        var x_sum = List(length=p * HIDDEN, fill=Scalar[DTYPE](0))
        var perm = List(length=slots * HIDDEN, fill=Scalar[DTYPE](0))
        var combine = List(length=slots * HIDDEN, fill=Scalar[DTYPE](0))
        var u32 = List(length=max(slots, N_EXPERTS + 1), fill=UInt32(0))
        for r in range(NUM_DEVICES):
            var ctx = dev_ctxs[r]
            var v = sp_valid_rows(r, p, total_rows)
            for t in range(p):
                for h in range(HIDDEN):
                    var value = _x_value(r, t, h, routing) if t < v else Scalar[
                        DTYPE
                    ](0)
                    x[t * HIDDEN + h] = value
                    x_sum[t * HIDDEN + h] = value * Scalar[DTYPE](NUM_DEVICES)
                    if t < v:
                        gather[(r * p + t) * HIDDEN + h] = value

            var rng = Rng(UInt32(routing * 7919 + r * 104729 + 1))
            var ids = List[Int](capacity=slots)
            for t in range(p):
                for kk in range(TOP_K):
                    while True:
                        var e = rng.next() % N_EXPERTS
                        var dup = False
                        for j in range(kk):
                            if ids[t * TOP_K + j] == e:
                                dup = True
                        if not dup:
                            ids.append(e)
                            break
            # The stable counting sort `moe.create.indices` implements.
            var order = List[Int](capacity=slots)
            var starts = List[Int](capacity=N_EXPERTS + 1)
            for e in range(N_EXPERTS):
                starts.append(len(order))
                for i in range(slots):
                    if ids[i] == e:
                        order.append(i)
            starts.append(slots)

            for i in range(slots):
                var t = order[i] // TOP_K
                for h in range(HIDDEN):
                    perm[i * HIDDEN + h] = x[t * HIDDEN + h]
            for q in range(slots):
                var t = q // TOP_K
                for h in range(HIDDEN):
                    combine[q * HIDDEN + h] = x[t * HIDDEN + h] + Scalar[DTYPE](
                        ids[q]
                    ) if t < v else Scalar[DTYPE](0)

            self.x_sp.append(_alloc(ctx, x.unsafe_ptr(), p * HIDDEN))
            # Every rank reduces the same gathered rows.
            self.want_sum.append(_alloc(ctx, x_sum.unsafe_ptr(), p * HIDDEN))
            self.perm.append(_alloc(ctx, perm.unsafe_ptr(), slots * HIDDEN))
            self.want_combine.append(
                _alloc(ctx, combine.unsafe_ptr(), slots * HIDDEN)
            )
            for i in range(slots):
                u32[i] = UInt32(order[i])
            self.teo.append(_alloc(ctx, u32.unsafe_ptr(), slots))
            for e in range(N_EXPERTS + 1):
                u32[e] = UInt32(starts[e])
            self.esi.append(_alloc(ctx, u32.unsafe_ptr(), N_EXPERTS + 1))
            u32[0] = UInt32(v)
            self.valid.append(_alloc(ctx, u32.unsafe_ptr(), 1))
            ctx.synchronize()
        for r in range(NUM_DEVICES):
            self.want_gather.append(
                _alloc(dev_ctxs[r], gather.unsafe_ptr(), total_rows * HIDDEN)
            )
            dev_ctxs[r].synchronize()


@inline(.always)
def _differs(
    got: Pointer[UInt8, MutUnsafeAnyOrigin],
    want: Pointer[UInt8, MutUnsafeAnyOrigin],
    words: Int,
    a: Pointer[UInt32, MutUnsafeAnyOrigin],
    b: Pointer[UInt32, MutUnsafeAnyOrigin],
) -> UInt32:
    var done = 0
    while done < words:
        var n = min(_CHUNK_WORDS, words - done)
        var got_copy = DMAOps.submit_linear_copy(
            UInt32(0),
            got.unsafe_offset(4 * done),
            4 * n,
            a.unsafe_bitcast[UInt8](),
            0,
        )
        var want_copy = DMAOps.submit_linear_copy(
            UInt32(0),
            want.unsafe_offset(4 * done),
            4 * n,
            b.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(got_copy)
        _ = DMAOps.wait(want_copy)
        for i in range(n):
            if a.unsafe_offset(i)[] != b.unsafe_offset(i)[]:
                return 1
        done += n
    return 0


def _check_kernel(
    got_gather: Pointer[Float16, MutUnsafeAnyOrigin],
    want_gather: Pointer[Float16, MutUnsafeAnyOrigin],
    gather_words: Int,
    got_sum: Pointer[Float16, MutUnsafeAnyOrigin],
    want_sum: Pointer[Float16, MutUnsafeAnyOrigin],
    sum_words: Int,
    got_combine: Pointer[Float16, MutUnsafeAnyOrigin],
    want_combine: Pointer[Float16, MutUnsafeAnyOrigin],
    combine_words: Int,
    state: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """`state[0]` counts iterations with any wrong word, `state[2]` counts
    executions, so a check that never ran cannot pass."""
    if Int(npu_thread_idx()) != 0:
        return
    var vtcm = VTCMAllocator()
    var a = vtcm.alloc[UInt32](_CHUNK_WORDS)
    var b = vtcm.alloc[UInt32](_CHUNK_WORDS)
    var bad = (
        _differs(
            got_gather.unsafe_bitcast[UInt8](),
            want_gather.unsafe_bitcast[UInt8](),
            gather_words,
            a,
            b,
        )
        | _differs(
            got_sum.unsafe_bitcast[UInt8](),
            want_sum.unsafe_bitcast[UInt8](),
            sum_words,
            a,
            b,
        )
        | _differs(
            got_combine.unsafe_bitcast[UInt8](),
            want_combine.unsafe_bitcast[UInt8](),
            combine_words,
            a,
            b,
        )
    )
    state.unsafe_offset(2)[] = state.unsafe_offset(2)[] + 1
    if (
        state.unsafe_offset(3)[] != 0
        and state.unsafe_offset(2)[] == state.unsafe_offset(3)[]
    ):
        bad = 1
    state[] = state[] + bad


def _none_ptr[
    dtype: DType
](mut buf: DeviceBuffer[dtype]) -> Pointer[NoneType, MutAnyOrigin]:
    return (
        buf.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )


def main() raises:
    if not qshmem_test_has_devices("test_qshmem_ep_race_rate", NUM_DEVICES):
        return

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )
    var cfg = QshmemEpConfig(HIDDEN, TOP_K, N_EXPERTS, MAX_TOKENS)
    qshmem_setup(dev_ctxs, cfg)

    var routings = List[Routing]()
    for routing in range(ROUTINGS):
        routings.append(Routing(dev_ctxs, routing))

    var states = List[DeviceBuffer[DType.uint32]]()
    var host_u: List[UInt32] = [0, 0, 0, UInt32(FAULT_AT)]
    for r in range(NUM_DEVICES):
        var s = dev_ctxs[r].enqueue_create_buffer[DType.uint32](4)
        dev_ctxs[r].enqueue_copy(s, host_u)
        states.append(s^)
        dev_ctxs[r].synchronize()
    print("iterations:", ITERS, "routings:", ROUTINGS)

    for iteration in range(ITERS):
        ref rt = routings[iteration % ROUTINGS]
        var p = rt.p_rows
        var slots = p * TOP_K
        var capacity = NUM_DEVICES * p * min(TOP_K, LOCAL)
        var x_sp = List[DeviceBuffer[DTYPE]]()
        var gathered = List[DeviceBuffer[DTYPE]]()
        var summed = List[DeviceBuffer[DTYPE]]()
        var perm = List[DeviceBuffer[DTYPE]]()
        var tokens = List[DeviceBuffer[DTYPE]]()
        var starts = List[DeviceBuffer[DType.uint32]]()
        var ids = List[DeviceBuffer[DType.int32]]()
        var expert_out = List[DeviceBuffer[DTYPE]]()
        var combined = List[DeviceBuffer[DTYPE]]()
        for r in range(NUM_DEVICES):
            var ctx = dev_ctxs[r]
            x_sp.append(ctx.enqueue_create_buffer[DTYPE](p * HIDDEN))
            rt.x_sp[r].enqueue_copy_to(x_sp[r])
            perm.append(ctx.enqueue_create_buffer[DTYPE](slots * HIDDEN))
            rt.perm[r].enqueue_copy_to(perm[r])
            gathered.append(
                ctx.enqueue_create_buffer[DTYPE](rt.total_rows * HIDDEN)
            )
            summed.append(ctx.enqueue_create_buffer[DTYPE](p * HIDDEN))
            tokens.append(ctx.enqueue_create_buffer[DTYPE](capacity * HIDDEN))
            starts.append(ctx.enqueue_create_buffer[DType.uint32](LOCAL + 1))
            ids.append(ctx.enqueue_create_buffer[DType.int32](LOCAL))
            expert_out.append(
                ctx.enqueue_create_buffer[DTYPE](capacity * HIDDEN)
            )
            combined.append(ctx.enqueue_create_buffer[DTYPE](slots * HIDDEN))

        for r in range(NUM_DEVICES):
            qshmem_sp_allgather_rank[DTYPE](
                _none_ptr(gathered[r]),
                _none_ptr(x_sp[r]),
                p,
                rt.total_rows,
                HIDDEN,
                UInt32(r),
                UInt32(NUM_DEVICES),
                dev_ctxs[r],
            )
        for r in range(NUM_DEVICES):
            qshmem_sp_reduce_scatter_rank[DTYPE](
                _none_ptr(summed[r]),
                _none_ptr(gathered[r]),
                p,
                rt.total_rows,
                HIDDEN,
                UInt32(r),
                UInt32(NUM_DEVICES),
                dev_ctxs[r],
            )
        for r in range(NUM_DEVICES):
            qshmem_ep_dispatch_rank[DTYPE](
                _none_ptr(tokens[r]),
                _none_ptr(starts[r]),
                _none_ptr(ids[r]),
                _none_ptr(perm[r]),
                _none_ptr(rt.teo[r]),
                _none_ptr(rt.esi[r]),
                _none_ptr(rt.valid[r]),
                p,
                cfg,
                UInt32(r),
                UInt32(NUM_DEVICES),
                dev_ctxs[r],
            )
        for r in range(NUM_DEVICES):
            ep_add_expert_ids(
                expert_out[r],
                tokens[r],
                starts[r],
                LOCAL,
                r * LOCAL,
                HIDDEN,
                dev_ctxs[r],
            )
        for r in range(NUM_DEVICES):
            qshmem_ep_combine_rank[DTYPE](
                _none_ptr(combined[r]),
                _none_ptr(expert_out[r]),
                _none_ptr(rt.teo[r]),
                p,
                cfg,
                UInt32(r),
                UInt32(NUM_DEVICES),
                dev_ctxs[r],
            )
        for r in range(NUM_DEVICES):
            var ctx = dev_ctxs[r]
            var compiled = ctx.compile_function[_check_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_threads=1),
                compiled,
                gathered[r],
                rt.want_gather[r],
                rt.total_rows * HIDDEN // 2,
                summed[r],
                rt.want_sum[r],
                p * HIDDEN // 2,
                combined[r],
                rt.want_combine[r],
                slots * HIDDEN // 2,
                states[r],
            )

    var total = 0
    for r in range(NUM_DEVICES):
        dev_ctxs[r].synchronize()
        dev_ctxs[r].enqueue_copy(host_u, states[r])
        dev_ctxs[r].synchronize()
        print(
            "  rank",
            r,
            "corrupt iterations:",
            host_u[0],
            " check-kernel executions:",
            host_u[2],
        )
        if Int(host_u[2]) != ITERS:
            print("    INSTRUMENT INVALID: expected", ITERS, "executions")
            total += ITERS
        total += Int(host_u[0])

    var progress = qshmem_ep_read_progress[NUM_DEVICES](dev_ctxs)
    var combine_progress = qshmem_ep_read_progress[NUM_DEVICES](
        dev_ctxs, combine=True
    )
    var dispatches = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_DISPATCH_SEQ
    )
    var combines = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_COMBINE_SEQ
    )
    var status = qshmem_ep_read_header_word[NUM_DEVICES](
        dev_ctxs, _EP_HDR_STATUS
    )
    for r in range(NUM_DEVICES):
        if (
            progress[r] != _AR_PROGRESS_DONE
            or combine_progress[r] != _AR_PROGRESS_DONE
            or Int(dispatches[r]) != ITERS
            or Int(combines[r]) != ITERS
            or status[r] != 0
        ):
            print(
                "  rank",
                r,
                "progress",
                progress[r],
                combine_progress[r],
                "sequences",
                dispatches[r],
                combines[r],
                "status",
                status[r],
            )
            total += 1

    print("RATE", total, "/", ITERS * NUM_DEVICES, "rank-iterations corrupt")
    if total != 0 and FAULT_AT == 0:
        raise Error("qshmem EP race rate: ", total, " corrupt rank-iterations")
