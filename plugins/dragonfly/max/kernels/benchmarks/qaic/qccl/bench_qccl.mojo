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
"""QCCL communication performance benchmark.

Times QAIC collective / point-to-point operations across one or more
communicators and emits machine-readable CSV rows (`QCCLBENCH,...`) to
stdout. The Python orchestrator (`run_qccl_perf.py`) drives this binary,
selecting the physical devices for each configuration via
`QAIC_VISIBLE_DEVICES` while holding flock-based exclusive access to the
whole device pool; the plotter (`plot_qccl_perf.py`) renders the CSV.

The harness generalizes the tensor-parallel test runner
(`qaic_plugin/test/qaic_test_utils/tp.mojo`): instead of verifying a
result it times the op. It supports

* one communicator of `ranks_per_group` ranks (size-scaling, size sweep,
  pairwise device pairs), and
* `n_groups` independent communicators of `ranks_per_group` ranks each, all
  firing concurrently (contention / aggregate-bandwidth study).

Each rank runs on its own pthread (the QAIC SDK drives one device per host
thread). Rank `r` in group `g` binds to logical device
`g * ranks_per_group + r`; logical-to-physical mapping is owned by the
caller's `QAIC_VISIBLE_DEVICES`.

Timing methodology (per (rank, message-size)):

* `warmup` serialized ops trigger JIT compilation and warm caches.
* `lat_iters` serialized ops, each timed individually
  (issue -> wait on the JIT completion semaphore -> stop), yield the latency
  distribution (min / median / mean / p99). Effective bandwidth is derived
  from the median by the plotter.

Collectives are self-synchronizing, so a single barrier aligns all ranks
before the timed loop. Point-to-point send/recv additionally barriers every
iteration (`--per_iter_barrier`) so sender and receiver stay in lockstep; the
barrier sits outside the timed region.

Runtime arguments (all `--key=value`):
  --op                 all_reduce|all_gather|all_gather_discrete|
                       broadcast|send_recv          (default all_reduce)
  --dtype              float16|bfloat16              (default float16)
  --n_groups           independent communicators     (default 1)
  --ranks_per_group    ranks per communicator        (default 2)
  --sizes              comma-separated payload bytes  (default 4 sizes)
  --warmup             warmup iterations              (default 5)
  --lat_iters          serialized timed iterations    (default 30)
  --pipe_depth         ops per pipelined burst (<=1 disables)  (default 16)
  --pipe_reps          pipelined bursts (peak = min)  (default 5)
  --per_iter_barrier   barrier every timed iter       (default False)
  --experiment         free-form tag echoed in CSV    (default adhoc)

Two timings per (rank, size): a serialized per-op latency distribution, and
a pipelined-peak per-op time (issue `pipe_depth` ops back-to-back, wait once,
take the best of `pipe_reps` bursts) that amortizes host submit + semaphore
overhead to expose steady-state throughput.
"""

from std.atomic import Atomic
from std.ffi import c_int, external_call
from std.memory import alloc, Allocation, Layout, dealloc
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext


from qaic_max.host.qccl import (
    QAicQcclComm,
    QAicQcclUniqueId,
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWaitList,
    QCCL_DTYPE_BFLOAT16,
    QCCL_DTYPE_FLOAT16,
    QCCL_REDUCE_OP_SUM,
    QAIC_SEM_CHK_GE,
    QAIC_SEM_OP_INC,
    qaic_jit_semaphore_create,
    qaic_jit_semaphore_free,
    qaic_jit_semaphore_wait,
    qccl_all_gather,
    qccl_all_gather_discrete,
    qccl_all_reduce,
    qccl_broadcast,
    qccl_comm_destroy,
    qccl_comm_init_rank,
    qccl_get_unique_id,
    qccl_recv,
    qccl_send,
)
from qaic_max.host.qaic import (
    QAicBuf,
    QAicDevice,
    QAicStream,
    qaic_allocate_jit_buffer,
    qaic_copy_jit_buffer,
    qaic_create_jit_stream,
    qaic_get_jit_device,
    qaic_release_jit_buffer,
    qaic_release_jit_stream,
    QAIC_BUFFER_TYPE_DEV_DDR,
    QAIC_COPY_TO_DEVICE,
    QAIC_DEV_BUF_IO_RW,
)

from internal_utils import arg_parse


# ===-----------------------------------------------------------------------===#
# Constants
# ===-----------------------------------------------------------------------===#

comptime ALIGNMENT: UInt32 = 128
comptime CU_BITMAP: UInt64 = 0xFFFFFFFFFFFFFFFF

# Op codes (kept in sync with the `--op` parser in `main`).
comptime OP_ALL_REDUCE: UInt32 = 0
comptime OP_ALL_GATHER: UInt32 = 1
comptime OP_ALL_GATHER_DISCRETE: UInt32 = 2
comptime OP_BROADCAST: UInt32 = 3
comptime OP_SEND_RECV: UInt32 = 4

comptime DTYPE_SIZE_BYTES: UInt64 = 2  # fp16 / bf16

comptime U32Ptr = Pointer[UInt32, MutUnsafeUntrackedOrigin]


# ===-----------------------------------------------------------------------===#
# Result record (worker -> main, one per (rank, size))
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct PerfResult(Copyable, Movable):
    var valid: Bool
    var group_id: UInt32
    var local_rank: UInt32
    var global_idx: UInt32
    var n_ranks: UInt32
    var payload_bytes: UInt64
    var lat_min_ns: UInt64
    var lat_med_ns: UInt64
    var lat_mean_ns: UInt64
    var lat_p99_ns: UInt64
    var lat_iters: UInt64
    # Pipelined-peak: per-op time amortized over a back-to-back burst of
    # `pipe_depth` ops (0 when pipelining disabled).
    var pipe_depth: UInt64
    var pipe_min_ns: UInt64
    var pipe_med_ns: UInt64


# ===-----------------------------------------------------------------------===#
# Per-rank context shared between the main thread and a worker thread
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _PerfRankCtx(Copyable, Movable):
    var group_id: UInt32
    var local_rank: UInt32
    var global_idx: UInt32
    var n_groups: UInt32
    var ranks_per_group: UInt32
    var op: UInt32
    var dtype: UInt32
    var warmup: UInt64
    var lat_iters: UInt64
    var pipe_depth: UInt64
    var pipe_reps: UInt64
    var per_iter_barrier: Bool
    var ok: Bool

    # Read-mostly inputs.
    var sizes: List[UInt64]
    var n_sizes: UInt64
    var unique_id: QAicQcclUniqueId

    # Shared synchronization primitives (raw uint32 cells driven by the
    # static Atomic ops; Atomic isn't Movable so we can't store the objects).
    var dev_token: U32Ptr
    var barriers: U32Ptr
    var abort: U32Ptr
    var n_threads: UInt32

    # Output: results[s], one per message size.
    var results: List[PerfResult]


# ===-----------------------------------------------------------------------===#
# Synchronization helpers (raw-cell atomics)
# ===-----------------------------------------------------------------------===#


def _round_up(x: UInt64, a: UInt64) -> UInt64:
    return (x + a - 1) & ~(a - 1)


def _abort_all(abort: U32Ptr):
    Atomic[UInt32].store(abort, UInt32(1))


def _aborted(abort: U32Ptr) -> Bool:
    return Atomic[UInt32].load(abort) != 0


# One-shot barrier: every thread hits `barriers[idx]` exactly once, in the
# same order, so indices stay in lockstep. Spins until all `n` arrive or an
# abort is signalled.
def _barrier(barriers: U32Ptr, idx: UInt64, n: UInt32, abort: U32Ptr) raises:
    var slot = barriers.unsafe_offset(Int(idx))
    _ = Atomic[UInt32].fetch_add(slot, UInt32(1))
    while True:
        if _aborted(abort):
            raise Error("barrier aborted by peer rank")
        if Atomic[UInt32].load(slot) >= n:
            return
        _ = external_call["sched_yield", c_int]()


# ===-----------------------------------------------------------------------===#
# Latency-sample statistics
# ===-----------------------------------------------------------------------===#


def _insertion_sort(samples: MutPointer[UInt64, _], n: Int):
    for i in range(1, n):
        var key = samples.unsafe_offset(i)[]
        var j = i - 1
        while j >= 0 and samples.unsafe_offset(j)[] > key:
            samples.unsafe_offset(j + 1)[] = samples.unsafe_offset(j)[]
            j -= 1
        samples.unsafe_offset(j + 1)[] = key


@fieldwise_init
struct _LatStats(Copyable, Movable):
    var min: UInt64
    var med: UInt64
    var mean: UInt64
    var p99: UInt64


def _summarize(samples: MutPointer[UInt64, _], n: Int) -> _LatStats:
    _insertion_sort(samples, n)
    var total: UInt64 = 0
    for i in range(n):
        total += samples.unsafe_offset(i)[]
    var p99_idx = (99 * n) // 100
    if p99_idx >= n:
        p99_idx = n - 1
    return _LatStats(
        samples.unsafe_offset(0)[],
        samples.unsafe_offset(n // 2)[],
        total // UInt64(n),
        samples.unsafe_offset(p99_idx)[],
    )


# ===-----------------------------------------------------------------------===#
# Op issue (one collective / p2p call, signalling `signal_list`)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _OpBufs(Copyable, Movable):
    """Device buffers for the current message size, sized per op."""

    var src: QAicBuf  # all_reduce/broadcast/send src; all_gather aliased buf
    var dst: QAicBuf  # all_reduce/broadcast/recv dst; all_gather aliased buf
    var discrete: List[QAicBuf]  # all_gather_discrete
    var discrete_offsets: List[UInt64]


def _issue_op(
    ctx: DeviceContext,
    stream: QAicStream,
    op: UInt32,
    dtype: UInt32,
    elems: UInt64,
    local_rank: UInt32,
    comm: QAicQcclComm,
    bufs: _OpBufs,
    signal_list: Pointer[QAicSemaphoreSignalList, ImmUnsafeAnyOrigin],
) raises:
    var null_wait = Optional[
        Pointer[QAicSemaphoreWaitList, ImmUnsafeAnyOrigin]
    ]()
    if op == OP_ALL_REDUCE:
        qccl_all_reduce(
            stream,
            bufs.src,
            0,
            bufs.dst,
            0,
            dtype,
            elems,
            comm,
            QCCL_REDUCE_OP_SUM,
            null_wait,
            signal_list,
        )
    elif op == OP_ALL_GATHER:
        # In-place: src==dst, src offset = local_rank * elems.
        qccl_all_gather(
            stream,
            bufs.src,
            UInt64(local_rank) * elems,
            bufs.src,
            0,
            dtype,
            elems,
            comm,
            null_wait,
            signal_list,
        )
    elif op == OP_ALL_GATHER_DISCRETE:
        # In-place: src aliases discrete[local_rank] (set up by the worker).
        qccl_all_gather_discrete(
            stream,
            bufs.src,
            0,
            bufs.discrete.unsafe_ptr(),
            bufs.discrete_offsets.unsafe_ptr(),
            dtype,
            elems,
            comm,
            null_wait,
            signal_list,
        )
    elif op == OP_BROADCAST:
        qccl_broadcast(
            stream,
            bufs.src,
            0,
            bufs.dst,
            0,
            dtype,
            elems,
            comm,
            UInt32(0),
            null_wait,
            signal_list,
        )
    else:  # OP_SEND_RECV (ranks_per_group must be 2)
        if local_rank == UInt32(0):
            qccl_send(
                stream,
                bufs.src,
                0,
                dtype,
                elems,
                UInt32(1),
                comm,
                null_wait,
                signal_list,
            )
        else:
            qccl_recv(
                stream,
                bufs.dst,
                0,
                dtype,
                elems,
                UInt32(0),
                comm,
                null_wait,
                signal_list,
            )


# ===-----------------------------------------------------------------------===#
# Worker thread
# ===-----------------------------------------------------------------------===#


def _alloc_dev(
    ctx: DeviceContext, jit_device: QAicDevice, nbytes: UInt64
) raises -> QAicBuf:
    return qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        _round_up(nbytes, UInt64(ALIGNMENT)),
        ALIGNMENT,
        CU_BITMAP,
    )


def _perf_rank_main(ctx_ptr: Pointer[_PerfRankCtx, MutUnsafeAnyOrigin]) raises:
    var c = ctx_ptr[].copy()
    var local_rank = c.local_rank
    var n_ranks = c.ranks_per_group
    var op = c.op
    var n_threads = c.n_threads

    # Serialize device creation across all threads (the SDK's device
    # registration table races under concurrent qaicJitDeviceCreate).
    while True:
        if _aborted(c.abort):
            raise Error("dev_token aborted by peer rank")
        if Atomic[UInt32].load(c.dev_token) == c.global_idx:
            break
        _ = external_call["sched_yield", c_int]()

    print("[t", c.global_idx, "g", c.group_id, "r", local_rank, "] device up")
    var ctx = DeviceContext.qaic(device_id=Int(c.global_idx))
    var jit_device = qaic_get_jit_device(ctx)
    _ = Atomic[UInt32].fetch_add(c.dev_token, UInt32(1))

    var stream = qaic_create_jit_stream(jit_device)
    var done_sem = qaic_jit_semaphore_create(0)
    var signal = QAicSemaphoreSignal(done_sem, QAIC_SEM_OP_INC, 1)
    var signal_list = QAicSemaphoreSignalList(
        1, Pointer(to=signal).as_unsafe_any_origin()
    )
    var signal_ptr = Pointer(to=signal_list).as_unsafe_any_origin()

    # Pre-comm rendezvous (barrier 0).
    var bidx: UInt64 = 0
    _barrier(c.barriers, bidx, n_threads, c.abort)
    bidx += 1

    var comm = qccl_comm_init_rank(
        jit_device,
        c.unique_id.copy(),
        local_rank,
        n_ranks,
    )
    print("[t", c.global_idx, "] comm ready")

    var sem_count: UInt64 = 0
    var samples = List(length=Int(c.lat_iters), fill=UInt64(0))

    for s in range(Int(c.n_sizes)):
        var payload = c.sizes[s]
        var elems = payload // DTYPE_SIZE_BYTES

        # Allocate device buffers sized for this op + message size.
        var bufs = _OpBufs(
            QAicBuf.unsafe_dangling(),
            QAicBuf.unsafe_dangling(),
            List[QAicBuf](),
            List[UInt64](),
        )
        var n_discrete = 0
        if op == OP_ALL_GATHER:
            bufs.src = _alloc_dev(ctx, jit_device, payload * UInt64(n_ranks))
            bufs.dst = bufs.src
        elif op == OP_ALL_GATHER_DISCRETE:
            n_discrete = Int(n_ranks)
            for _ in range(n_discrete):
                bufs.discrete.append(_alloc_dev(ctx, jit_device, payload))
            bufs.discrete_offsets = List(length=n_discrete, fill=UInt64(0))
            bufs.src = bufs.discrete[Int(local_rank)]
        else:
            bufs.src = _alloc_dev(ctx, jit_device, payload)
            bufs.dst = _alloc_dev(ctx, jit_device, payload)

        # Materialize / map the buffers with a one-time host->device copy.
        var zeros = List(length=Int(payload), fill=UInt8(0))
        if op == OP_ALL_GATHER:
            var full_bytes = payload * UInt64(n_ranks)
            var full = List(length=Int(full_bytes), fill=UInt8(0))
            qaic_copy_jit_buffer(
                bufs.src,
                full.unsafe_ptr(),
                full_bytes,
                QAIC_COPY_TO_DEVICE,
            )
        elif op == OP_ALL_GATHER_DISCRETE:
            for i in range(n_discrete):
                qaic_copy_jit_buffer(
                    bufs.discrete[i],
                    zeros.unsafe_ptr(),
                    payload,
                    QAIC_COPY_TO_DEVICE,
                )
        else:
            qaic_copy_jit_buffer(
                bufs.src,
                zeros.unsafe_ptr(),
                payload,
                QAIC_COPY_TO_DEVICE,
            )
            qaic_copy_jit_buffer(
                bufs.dst,
                zeros.unsafe_ptr(),
                payload,
                QAIC_COPY_TO_DEVICE,
            )

        # Warmup (serialized; also triggers JIT compile on first size).
        for _ in range(Int(c.warmup)):
            _issue_op(
                ctx,
                stream,
                op,
                c.dtype,
                elems,
                local_rank,
                comm,
                bufs,
                signal_ptr,
            )
            sem_count += 1
            qaic_jit_semaphore_wait(done_sem, QAIC_SEM_CHK_GE, sem_count)

        # Align all ranks before the timed loop.
        _barrier(c.barriers, bidx, n_threads, c.abort)
        bidx += 1

        for it in range(Int(c.lat_iters)):
            if c.per_iter_barrier:
                _barrier(c.barriers, bidx, n_threads, c.abort)
                bidx += 1
            var t0 = perf_counter_ns()
            _issue_op(
                ctx,
                stream,
                op,
                c.dtype,
                elems,
                local_rank,
                comm,
                bufs,
                signal_ptr,
            )
            sem_count += 1
            qaic_jit_semaphore_wait(done_sem, QAIC_SEM_CHK_GE, sem_count)
            var t1 = perf_counter_ns()
            samples[it] = UInt64(t1 - t0)

        # Pipelined-peak throughput: issue `pipe_depth` ops back-to-back and
        # wait once, amortizing host submit + semaphore round-trip across the
        # burst. Best (min) per-op time over `pipe_reps` bursts is the peak.
        # Kept under the per-command-buffer dispatch limit by capping depth.
        var pipe_min: UInt64 = 0
        var pipe_med: UInt64 = 0
        if c.pipe_depth > 1:
            _barrier(c.barriers, bidx, n_threads, c.abort)
            bidx += 1
            var pipe_samples = List(length=Int(c.pipe_reps), fill=UInt64(0))
            for rep in range(Int(c.pipe_reps)):
                var pt0 = perf_counter_ns()
                for _ in range(Int(c.pipe_depth)):
                    _issue_op(
                        ctx,
                        stream,
                        op,
                        c.dtype,
                        elems,
                        local_rank,
                        comm,
                        bufs,
                        signal_ptr,
                    )
                    sem_count += 1
                qaic_jit_semaphore_wait(done_sem, QAIC_SEM_CHK_GE, sem_count)
                var pt1 = perf_counter_ns()
                pipe_samples[rep] = UInt64(pt1 - pt0) // c.pipe_depth
            var pst = _summarize(pipe_samples.unsafe_ptr(), Int(c.pipe_reps))
            pipe_min = pst.min
            pipe_med = pst.med

        var st = _summarize(samples.unsafe_ptr(), Int(c.lat_iters))
        ctx_ptr[].results[s] = PerfResult(
            True,
            c.group_id,
            local_rank,
            c.global_idx,
            n_ranks,
            payload,
            st.min,
            st.med,
            st.mean,
            st.p99,
            c.lat_iters,
            c.pipe_depth,
            pipe_min,
            pipe_med,
        )

        # Free this size's device buffers.
        if op == OP_ALL_GATHER:
            qaic_release_jit_buffer(ctx, bufs.src)
        elif op == OP_ALL_GATHER_DISCRETE:
            for i in range(n_discrete):
                qaic_release_jit_buffer(ctx, bufs.discrete[i])
        else:
            qaic_release_jit_buffer(ctx, bufs.src)
            qaic_release_jit_buffer(ctx, bufs.dst)

        print("[t", c.global_idx, "] size", payload, "done med_ns", st.med)

    qaic_jit_semaphore_free(done_sem)
    qccl_comm_destroy(comm)
    qaic_release_jit_stream(stream)
    ctx_ptr[].ok = True


def _perf_rank_worker(
    arg: Pointer[NoneType, MutUnsafeAnyOrigin],
) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    var ctx_ptr = arg.unsafe_bitcast[_PerfRankCtx]()
    try:
        _perf_rank_main(ctx_ptr)
    except e:
        print("[t", ctx_ptr[].global_idx, "] error:", e)
        ctx_ptr[].ok = False
        _abort_all(ctx_ptr[].abort)
    return Pointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()


# ===-----------------------------------------------------------------------===#
# Driver
# ===-----------------------------------------------------------------------===#


def run_grouped_perf(
    op: UInt32,
    op_name: String,
    dtype: UInt32,
    dtype_name: String,
    experiment: String,
    n_groups: Int,
    ranks_per_group: Int,
    sizes: List[UInt64],
    warmup: Int,
    lat_iters: Int,
    pipe_depth: Int,
    pipe_reps: Int,
    per_iter_barrier: Bool,
) raises -> Bool:
    var n_threads = n_groups * ranks_per_group
    var n_sizes = len(sizes)
    print(
        "Running QCCL perf:",
        op_name,
        "groups=",
        n_groups,
        "ranks/group=",
        ranks_per_group,
        "threads=",
        n_threads,
        "sizes=",
        n_sizes,
    )

    # Probe the highest logical device — if missing, skip the quorum.
    try:
        var probe = DeviceContext.qaic(device_id=n_threads - 1)
        _ = probe^
    except e:
        print("  SKIP — need", n_threads, "visible QAIC devices:", e)
        return True

    var unique_ids = List[QAicQcclUniqueId](capacity=n_groups)
    for _ in range(n_groups):
        unique_ids.append(qccl_get_unique_id())

    # One-shot barrier cells: pre-comm (1) + per size (align + optional
    # per-iter + optional pipelined-section align). Backed by raw uint32 so we
    # can drive them with static Atomic.
    var per_size = (
        1
        + (lat_iters if per_iter_barrier else 0)
        + (1 if pipe_depth > 1 else 0)
    )
    var n_barriers = 1 + n_sizes * per_size
    var barriers = alloc(Layout[UInt32](length=n_barriers)).unsafe_leak()
    for i in range(n_barriers):
        barriers.unsafe_offset(i)[] = UInt32(0)

    var dev_token: UInt32 = 0
    var abort: UInt32 = 0
    var dev_token_ptr = Pointer(to=dev_token).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var abort_ptr = Pointer(to=abort).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    var no_result = PerfResult(False, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    def make_ctx(t: Int) {imm} -> _PerfRankCtx:
        var g, lr = divmod(t, ranks_per_group)
        return _PerfRankCtx(
            UInt32(g),
            UInt32(lr),
            UInt32(t),
            UInt32(n_groups),
            UInt32(ranks_per_group),
            op,
            dtype,
            UInt64(warmup),
            UInt64(lat_iters),
            UInt64(pipe_depth),
            UInt64(pipe_reps),
            per_iter_barrier,
            False,
            sizes.copy(),
            UInt64(n_sizes),
            unique_ids[g].copy(),
            dev_token_ptr,
            barriers,
            abort_ptr,
            UInt32(n_threads),
            List(length=n_sizes, fill=no_result),
        )

    var ctxs = List(length=n_threads, fill_with=make_ctx)

    var tids = List(length=n_threads, fill=UInt64(0))
    var nullattr = Optional[Pointer[NoneType, MutUnsafeAnyOrigin]]()

    var created = 0
    var create_ok = True
    for t in range(n_threads):
        var rc = external_call["pthread_create", c_int](
            tids.unsafe_ptr().unsafe_offset(t),
            nullattr,
            _perf_rank_worker,
            ctxs.unsafe_ptr().unsafe_offset(t).unsafe_bitcast[NoneType](),
        )
        if rc != 0:
            print("  FAIL — pthread_create failed for thread", t, ":", rc)
            create_ok = False
            break
        created += 1

    if not create_ok:
        _abort_all(abort_ptr)

    var retval = Pointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()
    var join_ok = True
    for t in range(created):
        var jrc = external_call["pthread_join", c_int](
            tids[t], Pointer(to=retval)
        )
        if jrc != 0:
            print("  FAIL — pthread_join failed for thread", t, ":", jrc)
            join_ok = False

    var all_ok = create_ok and join_ok
    for t in range(n_threads):
        if not ctxs[t].ok:
            all_ok = False

    # Emit CSV rows (parsed by the orchestrator). One row per (thread, size).
    # Columns:
    #   QCCLBENCH,experiment,op,dtype,n_groups,group_id,local_rank,global_idx,
    #   n_ranks,payload_bytes,lat_iters,lat_min_ns,lat_med_ns,lat_mean_ns,
    #   lat_p99_ns,pipe_depth,pipe_min_ns,pipe_med_ns
    for i in range(n_threads * n_sizes):
        var t, s = divmod(i, n_sizes)
        var r = ctxs[t].results[s].copy()
        if not r.valid:
            continue
        print(
            "QCCLBENCH,",
            experiment,
            ",",
            op_name,
            ",",
            dtype_name,
            ",",
            n_groups,
            ",",
            r.group_id,
            ",",
            r.local_rank,
            ",",
            r.global_idx,
            ",",
            r.n_ranks,
            ",",
            r.payload_bytes,
            ",",
            r.lat_iters,
            ",",
            r.lat_min_ns,
            ",",
            r.lat_med_ns,
            ",",
            r.lat_mean_ns,
            ",",
            r.lat_p99_ns,
            ",",
            r.pipe_depth,
            ",",
            r.pipe_min_ns,
            ",",
            r.pipe_med_ns,
            sep="",
        )

    dealloc(
        Allocation(
            unsafe_owned_ptr=barriers, layout=Layout[UInt32](length=n_barriers)
        )
    )

    if all_ok:
        print("  PASS")
    else:
        print("  FAIL")
    return all_ok


# ===-----------------------------------------------------------------------===#
# Argument parsing
# ===-----------------------------------------------------------------------===#


def _parse_u64(s: StringSpan) raises -> UInt64:
    var acc: UInt64 = 0
    for cp in s.codepoints():
        var d = Int(cp)
        if d < 48 or d > 57:
            raise Error("non-digit in size token: " + String(s))
        acc = acc * 10 + UInt64(d - 48)
    return acc


def _parse_sizes(spec: String) raises -> List[UInt64]:
    var result = List[UInt64]()
    for tok in spec.split(","):
        var t = tok.strip()
        if t.byte_length() == 0:
            continue
        result.append(_parse_u64(t))
    return result^


def main() raises:
    var op_name = arg_parse("op", String("all_reduce"))
    var dtype_name = arg_parse("dtype", String("float16"))
    var experiment = arg_parse("experiment", String("adhoc"))
    var n_groups = arg_parse("n_groups", 1)
    var ranks_per_group = arg_parse("ranks_per_group", 2)
    var warmup = arg_parse("warmup", 5)
    var lat_iters = arg_parse("lat_iters", 30)
    var pipe_depth = arg_parse("pipe_depth", 16)
    var pipe_reps = arg_parse("pipe_reps", 5)
    var per_iter_barrier = arg_parse("per_iter_barrier", False)
    var sizes_spec = arg_parse("sizes", String("4096,65536,1048576,16777216"))

    var op: UInt32
    if op_name == "all_reduce":
        op = OP_ALL_REDUCE
    elif op_name == "all_gather":
        op = OP_ALL_GATHER
    elif op_name == "all_gather_discrete":
        op = OP_ALL_GATHER_DISCRETE
    elif op_name == "broadcast":
        op = OP_BROADCAST
    elif op_name == "send_recv":
        op = OP_SEND_RECV
    else:
        raise Error("unknown --op: " + op_name)

    var dtype: UInt32
    if dtype_name == "float16":
        dtype = QCCL_DTYPE_FLOAT16
    elif dtype_name == "bfloat16":
        dtype = QCCL_DTYPE_BFLOAT16
    else:
        raise Error("unknown --dtype: " + dtype_name)

    var sizes = _parse_sizes(sizes_spec)
    if len(sizes) == 0:
        raise Error("no --sizes provided")

    var ok = run_grouped_perf(
        op,
        op_name,
        dtype,
        dtype_name,
        experiment,
        n_groups,
        ranks_per_group,
        sizes,
        warmup,
        lat_iters,
        pipe_depth,
        pipe_reps,
        per_iter_barrier,
    )
    if not ok:
        raise Error("benchmark reported failures")
