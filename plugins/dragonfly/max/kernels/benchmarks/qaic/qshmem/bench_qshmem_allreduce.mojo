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
"""Side-by-side latency harness for the three multi-device reduction paths, at
one payload size, under one timing methodology.

`--variant` selects what runs:

  butterfly  `qshmem_allreduce_1stage` -- our device-side recursive-doubling
             allreduce. Host orchestrates one launch per call; the kernel does
             the fp16<->fp32 conversion, the peer gets, and the accumulate.
  mesh       raw qshmem full mesh: every rank pulls every peer's payload
             concurrently, with the mutual DONE handshake, and **reduces
             nothing**. This is not an allreduce -- it is the comms floor the
             butterfly is built on.
  mesh_reduce
             the same exchange, then a sum of the gathered slots into an output
             slot. This one *is* an allreduce. It accumulates in the exchange
             dtype, so unlike the butterfly there is no fp32 payload buffer and
             no converting in or out of one. `mesh_reduce - mesh` at equal
             `--inner` is the arithmetic, isolated.
  mesh_reduce_hvx
             `mesh_reduce` with the sum vectorized to `HVX_LANES` fp16 elements
             per access, still on one thread of one NSP. Against `mesh_reduce` it
             prices access width alone -- the addresses, their order, and the
             thread count are all unchanged.
  2stage_put `qshmem_allreduce_2stage` with `push=True`: both stages put
             the data to the peers instead of getting it.
  2stage_put_pipe `2stage_pipe` with `push=True`: one launch,
             double-buffered, both stages put to the peers.
  hier       the two-level allreduce as production runs it past 16 ranks, forced
             at `--n_pes` (groups of at most half the ranks; 2x2 at 4): inner
             reduce-scatter, outer allreduce of each rank's slice, inner
             allgather.
  hier_full  the same two levels with a full inner allreduce and a full outer
             one, which `hier` replaced for payloads past the 1-stage cap. Run
             the two at one `--nelems` (e.g. 2064384) to compare the routes.
  qccl       the vendor collective, `qccl_all_reduce` on a per-rank stream with
             a completion semaphore. The reference number an improved
             device-side allreduce has to beat.
  launch     the mesh kernel with `--inner=0`: it reads its header and returns.
             Prices the blocking launch on its own.

**Launch cost is amortized for the device-side paths, and that is not symmetric
with QCCL.** Timing one blocking launch per collective bills every sample the
full host dispatch round trip. For the qshmem paths that cost is avoidable in
principle: the allreduce is meant to be device-side and fused into a larger
kernel, so production would not pay a dispatch per collective. For QCCL it is
not avoidable -- `qccl_all_reduce` is a host call the model must issue once per
collective -- so QCCL's amortized figure measures something production cannot
realize and is **not** the bar to beat. The bar is QCCL at `--inner=1`.

`--inner` sets how many collectives happen per timed sample -- inside the kernel
for mesh, and as ops issued back-to-back against one completion semaphore for
qccl -- and both the per-launch and the per-collective figures are reported. The
per-collective figure still carries a `1/inner` share of the launch, so the
marginal device-and-link cost is the **slope** between two `--inner` values, in
which launch cancels exactly:

    per-collective = (T(inner=B) - T(inner=A)) / (B - A)

and `--variant=launch` gives the intercept directly. Sweep e.g. 0, 1, 4, 16.
Read the slopes as what the hardware is capable of, and the `--inner=1` numbers
as what a caller pays today.

The `launch` floor is the load-bearing number for the butterfly, not a footnote:
it is charged once per collective by any device-side allreduce that is not fused
into a neighbouring kernel, so if it exceeds QCCL's whole per-call cost then no
amount of arithmetic speedup makes an unfused device-side allreduce competitive.

The butterfly cannot take an `--inner` above 1: `qshmem_allreduce_1stage` is a
host entry point that launches once per collective, so amortizing it would mean
editing the shipped kernel. Compare it against the amortized numbers by
subtracting the `launch` floor.

**One variant per process invocation, always.** Two reasons, both load-bearing:
the butterfly's per-process rank-state cache is keyed by rank count alone, and a
process that drives QCCL before the butterfly is the shape under which the
butterfly has been seen to wedge. Mixing variants would confound exactly the
comparison this harness exists to make.

`--nelems` is counted in `--dtype` elements per rank; the default 5376 fp16 is
gemma4's TP=4 decode payload, 10752 B / 10.5 KiB. The mesh variant moves the
same byte count through `qshmem_uint_get`, as `nelems / 2` uint32 words.

Timing is wall clock around a blocking completion, `--iters` samples after
`--warmup` untimed samples, reported as min / median / mean / max microseconds
per launch, then mean/`inner` per collective plus payload bandwidth (for mesh
that is the payload each rank contributes, not the `n_pes - 1` payloads it pulls,
so mesh bandwidth understates link utilization by that factor).

The threaded variants (mesh, qccl) run a host barrier before every timed sample
so a rank's sample cannot absorb its peers' arrival skew, and each rank keeps its
own sample stream. The reported figure is the slowest rank's, since a collective
is not complete until its last rank is; every rank's line is printed too.

Correctness is checked once after warmup and again after the timed loop, so a
path that degrades with epoch reuse without hanging still shows up. For
butterfly and qccl, rank `r` contributes the constant `r + 1` and every output
element must equal the triangular number (exact in fp16). For the mesh variants,
each peer slot must hold that peer's pattern -- disjoint per-rank value ranges, so
a slot holding the wrong rank's data is caught immediately -- and under
`mesh_reduce`/`mesh_reduce_hvx` the output slot must hold their exact sum.
Skipped at `--inner=0`, which exchanges nothing by construction and so has
nothing to verify.

Progress lines flush every `--progress_every` samples, so a hang localizes to a
sample number instead of hanging silently; the butterfly additionally dumps every
rank's `qshmem_allreduce_read_progress` marker on a raised failure.

Runtime arguments (all `--key=value`):
  --variant          butterfly | 1stage | 2stage | 2stage_pipe | 2stage_check
                     | 2stage_put | 2stage_put_pipe
                     | 2stage_ab
                     | hier | hier_full
                     | mesh | mesh_reduce | mesh_reduce_hvx | qccl | launch
                     (default butterfly)
  --n_pes            ranks / devices: 2 up to the rank cap, or 24, 32, 48,
                     64 or 72 for hier and hier_full     (default 4)
  --group            hier / hier_full group size at 16+ ranks (default: the
                     largest that fits)
  --nelems           elements per rank                  (default 5376)
  --iters            timed samples                      (default 2000)
  --inner            collectives per timed sample       (default 1)
  --warmup           untimed samples before timing      (default 3)
  --pieces           pieces per chunk for 2stage_pipe, 2stage_check and
                     2stage_ab: 1, 2, 4 or 8             (default 1)
  --progress_every   flush a progress line every N      (default 100)
  --experiment       free-form tag echoed in the CSV     (default adhoc)

Emits one `QSHMEMBENCH,...` CSV row per run for machine consumption.
"""

from std.atomic import Atomic
from std.ffi import c_int, external_call
from std.memory import Allocation, Layout, alloc, dealloc
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max.host.qshmem import (
    qshmem_copy,
    qshmem_free,
    QAicQshmemUniqueId,
    QSHMEM_ALLOC_DATA,
    QSHMEM_ALLOC_SIGNAL,
    qshmem_comm_init_rank,
    qshmem_finalize,
    qshmem_get_unique_id,
    qshmem_malloc,
)
from qaic_max.host.qccl import (
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWaitList,
    QAicQcclUniqueId,
    QCCL_DTYPE_FLOAT16,
    QCCL_REDUCE_OP_SUM,
    QAIC_SEM_CHK_GE,
    QAIC_SEM_OP_INC,
    qaic_jit_semaphore_create,
    qaic_jit_semaphore_free,
    qaic_jit_semaphore_wait,
    qccl_all_reduce,
    qccl_comm_destroy,
    qccl_comm_init_rank,
    qccl_get_unique_id,
)
from qaic_max.host.qaic import (
    QAicBuf,
    qaic_allocate_jit_buffer,
    qaic_copy_jit_buffer,
    qaic_create_jit_stream,
    qaic_execute_jit_function,
    qaic_get_jit_device,
    qaic_load_jit_function,
    qaic_release_jit_buffer,
    qaic_release_jit_function,
    qaic_release_jit_stream,
    QAicJitFunction,
    QAIC_BUFFER_TYPE_DEV_DDR,
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
    QAIC_DEV_BUF_IO_RW,
)

from qaic_max.qshmem_device import (
    QSHMEM_CMP_EQ,
    QSHMEM_ERROR_AGAIN,
    QSHMEM_SIGNAL_SET,
    qshmem_my_pe,
    qshmem_n_pes,
    qshmem_signal_op,
    qshmem_uint_get,
    qshmem_wait_until,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    compile_info_npu,
    is_aic200,
)

from internal_utils import arg_parse

from builtin_kernels.qaic.allreduce import _qshmem_allreduce_hier
from builtin_kernels.qaic.qccl_comms import _HIER_MAX_GROUP, _hier_group_size
from builtin_kernels.qaic.qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _QSHMEM_AR_MAX_RANKS,
    qshmem_allreduce_1stage,
    qshmem_allreduce_2stage,
    qshmem_allreduce_read_progress,
)

comptime DTYPE: DType = DType.float16
comptime DTYPE_SIZE_BYTES: Int = 2

comptime SINGLE_THREAD_MASK: UInt32 = 0x01
comptime ALIGNMENT: UInt32 = 128
comptime CU_BITMAP: UInt64 = 0xFFFFFFFFFFFFFFFF

# fp16 lanes in one HVX vector: 64.
comptime HVX_LANES: Int = HVX_VECTOR_SIZE // DTYPE_SIZE_BYTES

comptime U32Ptr = MutPointer[UInt32, MutUnsafeUntrackedOrigin]

# Mesh DATA layout, in uint32 words. The header is device-readable so one
# compiled kernel serves every `--nelems`: word 0 is the per-rank payload word
# count, word 1 the device-incremented epoch, word 2 the completion status.
# After the header sit `n_pes` payload slots of `n` words each, one per rank at a
# symmetric offset; the reducing variant appends one more slot to hold the sum.
comptime MESH_N_OFFSET: Int = 0
comptime MESH_EPOCH_OFFSET: Int = 1
comptime MESH_STATUS_OFFSET: Int = 2
comptime MESH_INNER_OFFSET: Int = 3
# Padded to one HVX vector so the payload slots start 128-byte aligned, which
# the vectorized accumulate wants and the four header words alone would not
# give. The allocation is page-rounded anyway, so the padding is free.
comptime MESH_HDR_WORDS: Int = HVX_VECTOR_SIZE // 4
comptime MESH_ELEMS_PER_WORD: Int = 4 // DTYPE_SIZE_BYTES

# Which accumulate `mesh_reduce_kernel` runs. Selected per process invocation via
# `--variant`, never mixed within one, so each measurement prices exactly one.
comptime MESH_SUM_NONE: Int = 0
comptime MESH_SUM_SCALAR: Int = 1
comptime MESH_SUM_HVX: Int = 2

# Signal slots are sender-indexed by global pe, so no two ranks share one and a
# rank can never satisfy its own wait from its own staging write.
comptime MESH_READY_BASE: Int = 0
comptime MESH_DONE_BASE: Int = 16
comptime MESH_SIGNAL_WORDS: Int = 32

# Signal values carry the epoch in their low bits, so a call cannot be satisfied
# by the previous call's leftover value. The two bases are far enough apart that
# READY and DONE can never collide for any epoch this harness reaches.
comptime MESH_READY_BASE_VALUE: UInt32 = 0x52000000
comptime MESH_DONE_BASE_VALUE: UInt32 = 0x44000000
comptime MESH_STATUS_DONE: UInt32 = 0x4D4F4A03

# Payload pattern, in the exchange dtype. Rank `p` element `i` holds
# `(i % 128) + 1 + p * 128`, so the per-rank ranges are disjoint -- a slot
# holding some other rank's data is caught on the first element rather than
# looking like a value error -- and the `n_pes`-rank sum stays a small integer
# (<= 1280 for 4 ranks), which fp16 represents exactly. So the reduction check is
# an equality, with no tolerance to argue about. The 128 period means a gather
# skewed by exactly 128 elements would alias; nothing else does.
comptime MESH_PATTERN_PERIOD: Int = 128

comptime _HIER_BENCH_RANKS = (24, 32, 48, 64, 72)
"""Rank counts past one rank set that the two-level variants run at."""


# ===-----------------------------------------------------------------------===#
# Latency-sample statistics
# ===-----------------------------------------------------------------------===#


def _probe_unique_id() raises -> QAicQshmemUniqueId:
    """Mints a group ID through a device 0 context that closes before this
    returns. A SoC takes one context at a time, and the PEs open their own."""
    return qshmem_get_unique_id(DeviceContext.qaic(device_id=0))


def _insertion_sort(samples: MutPointer[UInt64, _], n: Int):
    for i in range(1, n):
        var key = samples.unsafe_offset(i)[]
        var j = i - 1
        while j >= 0 and samples.unsafe_offset(j)[] > key:
            samples.unsafe_offset(j + 1)[] = samples.unsafe_offset(j)[]
            j -= 1
        samples.unsafe_offset(j + 1)[] = key


@fieldwise_init
struct _LatStats(Copyable, ImplicitlyCopyable, Movable):
    var min: UInt64
    var med: UInt64
    var mean: UInt64
    var max: UInt64


def _summarize(samples: MutPointer[UInt64, _], n: Int) -> _LatStats:
    _insertion_sort(samples, n)
    var total: UInt64 = 0
    for i in range(n):
        total += samples.unsafe_offset(i)[]
    return _LatStats(
        samples.unsafe_offset(0)[],
        samples.unsafe_offset(n // 2)[],
        total // UInt64(n),
        samples.unsafe_offset(n - 1)[],
    )


def _report(
    variant: String,
    experiment: String,
    n_pes: Int,
    nelems: Int,
    iters: Int,
    inner: Int,
    st: _LatStats,
    errors: Int,
):
    """Prints the human summary and the machine-readable CSV row.

    `st` is per *launch*; `inner` is how many collectives each launch performed,
    so the per-collective figures divide it out. Dividing does not remove the
    launch cost -- it only spreads it -- so the marginal cost is the slope across
    two `inner` values, which is why both appear in the CSV and why the
    `inner=0` row (launch and nothing else) is worth taking. For QCCL, note that
    only the `inner=1` row is a cost a model can actually pay; see the module
    docstring on why the amortization is not symmetric across variants.
    """
    var payload_bytes = nelems * DTYPE_SIZE_BYTES
    var per_call_ns = st.mean // UInt64(inner) if inner > 0 else st.mean
    # Bytes per nanosecond is numerically GB/s.
    var gbps = (
        Float64(payload_bytes) / Float64(per_call_ns) if (inner > 0) else 0.0
    )
    print(
        "\n",
        variant,
        ": ",
        iters,
        " launches x ",
        inner,
        " inner  per launch: min ",
        st.min // 1000,
        " med ",
        st.med // 1000,
        " mean ",
        st.mean // 1000,
        " max ",
        st.max // 1000,
        " us",
        sep="",
        flush=True,
    )
    print(
        "  per collective (mean/inner): ",
        per_call_ns // 1000,
        " us   payload ",
        payload_bytes,
        " B  ",
        gbps,
        " GB/s",
        sep="",
        flush=True,
    )
    print(
        "QSHMEMBENCH,",
        experiment,
        ",",
        variant,
        ",",
        n_pes,
        ",",
        nelems,
        ",",
        payload_bytes,
        ",",
        iters,
        ",",
        inner,
        ",",
        st.min // 1000,
        ",",
        st.med // 1000,
        ",",
        st.mean // 1000,
        ",",
        st.max // 1000,
        ",",
        per_call_ns // 1000,
        ",",
        gbps,
        ",",
        errors,
        sep="",
        flush=True,
    )
    print("verdict:", "PASS" if errors == 0 else "FAIL", flush=True)


# ===-----------------------------------------------------------------------===#
# Cross-thread synchronization (raw uint32 cells driven by static Atomic ops,
# since Atomic itself is not Movable and so cannot live in a context struct)
# ===-----------------------------------------------------------------------===#


def _abort_all(abort: U32Ptr):
    Atomic[UInt32].store(abort, UInt32(1))


def _aborted(abort: U32Ptr) -> Bool:
    return Atomic[UInt32].load(abort) != 0


def _barrier(barriers: U32Ptr, idx: UInt64, n: UInt32, abort: U32Ptr) raises:
    """One-shot barrier: every thread hits `barriers[idx]` exactly once, in the
    same order, so indices stay in lockstep across ranks."""
    var slot = barriers.unsafe_offset(Int(idx))
    _ = Atomic[UInt32].fetch_add(slot, UInt32(1))
    while True:
        if _aborted(abort):
            raise Error("barrier aborted by peer rank")
        if Atomic[UInt32].load(slot) >= n:
            return
        _ = external_call["sched_yield", c_int]()


def _await_device_token(token: U32Ptr, abort: U32Ptr, idx: UInt32) raises:
    """Serializes DeviceContext creation: the SDK's device registration table
    races under concurrent `qaicJitDeviceCreate`."""
    while True:
        if _aborted(abort):
            raise Error("dev_token aborted by peer rank")
        if Atomic[UInt32].load(token) == idx:
            return
        _ = external_call["sched_yield", c_int]()


def _round_up(x: UInt64, a: UInt64) -> UInt64:
    return (x + a - 1) & ~(a - 1)


# ===-----------------------------------------------------------------------===#
# Variant 1: butterfly (`qshmem_allreduce_1stage`, host-orchestrated launches)
# ===-----------------------------------------------------------------------===#


def _check_butterfly[
    num_devices: Int, dtype: DType
](
    out_devs: Array[DeviceBuffer[dtype], num_devices],
    dev_ctxs: DeviceContextArray[num_devices, default_qaic_accelerator()],
    nelems: Int,
    expected: Scalar[dtype],
    label: String,
) raises -> Int:
    """Reads every rank's output back and counts elements that differ from
    `expected`. Returns the total mismatch count (0 on success)."""
    var host_buf = List(length=nelems, fill=Scalar[dtype](0))
    var errors = 0
    for i in range(num_devices):
        dev_ctxs[i].synchronize()
        dev_ctxs[i].enqueue_copy(host_buf, out_devs[i])
        dev_ctxs[i].synchronize()
        for j in range(nelems):
            if host_buf[j] != expected:
                if errors < 5:
                    print(
                        "  MISMATCH [",
                        label,
                        "] rank",
                        i,
                        "elem",
                        j,
                        "got",
                        host_buf[j],
                        "expected",
                        expected,
                        flush=True,
                    )
                errors += 1
    return errors


def _dump_progress[
    num_devices: Int
](dev_ctxs: DeviceContextArray[num_devices, default_qaic_accelerator()]):
    """Best-effort per-rank progress readback after a failure. Never raises --
    a failed dump must not mask the original error."""
    comptime if num_devices > _QSHMEM_AR_MAX_RANKS:
        return
    try:
        var prog = qshmem_allreduce_read_progress[num_devices](dev_ctxs)
        for r in range(num_devices):
            print("  rank", r, "last progress marker:", prog[r], flush=True)
    except e:
        print("  (progress readback failed:", e, ")", flush=True)


def _call_allreduce[
    num_devices: Int, //
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray[num_devices, default_qaic_accelerator()],
    two_stage: Bool,
    hier: Int,
    group_arg: Int = 0,
    pipe: Int = 0,
    push: Bool = False,
) raises:
    """One collective of the selected route; `hier` is 1 for the reduce-scatter
    route, 2 for the full inner and outer allreduces, 0 for neither."""
    comptime if num_devices >= 16:
        if group_arg != 0 and hier != 0:
            comptime for g in range(2, _HIER_MAX_GROUP + 1):
                comptime if (
                    num_devices % g == 0
                    and num_devices // g >= 2
                    and num_devices // g <= _HIER_MAX_GROUP
                ):
                    if group_arg == g:
                        if hier == 1:
                            _qshmem_allreduce_hier[DTYPE, g](
                                in_ptrs, out_ptrs, counts, dev_ctxs
                            )
                        else:
                            _qshmem_allreduce_hier[DTYPE, g, rs_ag=False](
                                in_ptrs, out_ptrs, counts, dev_ctxs
                            )
                        return
            raise Error(
                "--group must split --n_pes into 2 to ",
                _HIER_MAX_GROUP,
                " groups of at most ",
                _HIER_MAX_GROUP,
            )
    comptime group = _hier_group_size(num_devices, mode=1)
    comptime if group >= 2:
        if hier == 1:
            _qshmem_allreduce_hier[DTYPE, group](
                in_ptrs, out_ptrs, counts, dev_ctxs
            )
            return
        if hier == 2:
            _qshmem_allreduce_hier[DTYPE, group, rs_ag=False](
                in_ptrs, out_ptrs, counts, dev_ctxs
            )
            return
    else:
        if hier != 0:
            raise Error(
                "hier variants need a rank count that splits in two levels"
            )
    comptime if num_devices > _QSHMEM_AR_MAX_RANKS:
        raise Error("past the rank cap only the hier variants run")
    else:
        if two_stage:
            if pipe > 0:
                comptime for e in range(4):
                    comptime q = 1 << e
                    if pipe == q:
                        if push:
                            comptime if is_aic200():
                                qshmem_allreduce_2stage[
                                    DTYPE, pipe_pieces=q, push=True
                                ](in_ptrs, out_ptrs, counts, dev_ctxs)
                            else:
                                raise Error(
                                    "2stage_put_pipe runs only on aic200"
                                )
                        else:
                            qshmem_allreduce_2stage[DTYPE, pipe_pieces=q](
                                in_ptrs, out_ptrs, counts, dev_ctxs
                            )
                        return
                raise Error("--pieces must be 1, 2, 4 or 8, got ", pipe)
            elif push:
                comptime if is_aic200():
                    qshmem_allreduce_2stage[DTYPE, push=True](
                        in_ptrs, out_ptrs, counts, dev_ctxs
                    )
                else:
                    raise Error("2stage_put runs only on aic200")
            else:
                qshmem_allreduce_2stage[DTYPE](
                    in_ptrs, out_ptrs, counts, dev_ctxs
                )
        else:
            qshmem_allreduce_1stage[DTYPE](in_ptrs, out_ptrs, counts, dev_ctxs)


def _run_butterfly[
    num_devices: Int
](
    nelems: Int,
    iters: Int,
    warmup: Int,
    progress_every: Int,
    experiment: String,
    two_stage: Bool = False,
    hier: Int = 0,
    group_arg: Int = 0,
    pipe: Int = 0,
    push: Bool = False,
) raises:
    comptime Ctx = DeviceContext[default_qaic_accelerator()]

    def make_ctx(i: Int) raises -> Ctx:
        return DeviceContext.qaic(i)

    var ctx_arr = Array[Ctx, num_devices](fill_with=make_ctx)
    var dev_ctxs = DeviceContextArray[num_devices, default_qaic_accelerator()](
        ctx_arr^
    )

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](nelems)

    var in_devs = Array[DeviceBuffer[DTYPE], num_devices](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], num_devices](fill_with=make_dev)

    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var in_ptrs = Array[RawPtr, num_devices](
        fill_with=lambda i {ref}: in_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var out_ptrs = Array[RawPtr, num_devices](
        fill_with=lambda i {ref}: out_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var counts = Array[Int, num_devices](fill=nelems)

    # Rank `r` contributes the constant `r + 1`, so the reduced value is the
    # triangular number and is exact in fp16 for any rank count we support.
    var host_buf = List(length=nelems, fill=Scalar[DTYPE](0))
    var expected_sum = 0
    for i in range(num_devices):
        expected_sum += i + 1
    var expected = Scalar[DTYPE](expected_sum)
    for i in range(num_devices):
        for j in range(nelems):
            host_buf[j] = Scalar[DTYPE](i + 1)
        dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
    for i in range(num_devices):
        dev_ctxs[i].synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = host_buf^

    var variant: StaticString = "1stage"
    if pipe > 0 and push:
        variant = "2stage_put_pipe"
    elif pipe > 0:
        variant = "2stage_pipe"
    elif hier == 1:
        variant = "hier"
    elif hier == 2:
        variant = "hier_full"
    elif push:
        variant = "2stage_put"
    elif two_stage:
        variant = "2stage"
    print(
        "==== " + variant + ":",
        num_devices,
        "PEs,",
        nelems,
        "elems,",
        iters,
        "timed calls (warmup",
        warmup,
        ") ====",
        flush=True,
    )

    for it in range(warmup):
        try:
            _call_allreduce(
                in_ptrs,
                out_ptrs,
                counts,
                dev_ctxs,
                two_stage,
                hier,
                group_arg,
                pipe,
                push,
            )
        except e:
            print("FAILED during warmup call", it, ":", e, flush=True)
            _dump_progress[num_devices](dev_ctxs)
            raise e

    var warm_errors = _check_butterfly[num_devices, DTYPE](
        out_devs, dev_ctxs, nelems, expected, "after warmup"
    )
    if warm_errors != 0:
        print("  after warmup: errors =", warm_errors, flush=True)

    var samples = List(length=iters, fill=UInt64(0))
    var window_ns: UInt64 = 0
    var t_start = perf_counter_ns()

    for it in range(iters):
        var t0 = perf_counter_ns()
        try:
            _call_allreduce(
                in_ptrs,
                out_ptrs,
                counts,
                dev_ctxs,
                two_stage,
                hier,
                group_arg,
                pipe,
                push,
            )
        except e:
            print(
                "FAILED at timed call",
                it,
                "of",
                iters,
                "(after",
                (perf_counter_ns() - t_start) // 1_000_000,
                "ms):",
                e,
                flush=True,
            )
            _dump_progress[num_devices](dev_ctxs)
            raise e
        var dt = UInt64(perf_counter_ns() - t0)
        samples[it] = dt
        window_ns += dt

        if progress_every > 0 and (it + 1) % progress_every == 0:
            print(
                "  call",
                it + 1,
                "/",
                iters,
                " window mean",
                window_ns // UInt64(progress_every * 1000),
                "us",
                flush=True,
            )
            window_ns = 0

    # Pipelined per-collective cost: the launchers enqueue asynchronously, so
    # one drain AFTER the whole batch gives the steady-state figure the model
    # actually sees. Awaiting each call instead would reintroduce the
    # per-collective host drain this path exists to avoid, and measuring
    # without any drain times only command-buffer submission -- which is
    # payload-independent and hides the collective entirely.
    for d in range(num_devices):
        dev_ctxs[d].synchronize()
    var batch_ns = UInt64(perf_counter_ns() - t_start)
    # After the timer, so the batch time excludes copying every output back.
    var final_errors = _check_butterfly[num_devices, DTYPE](
        out_devs, dev_ctxs, nelems, expected, "after timed loop"
    )
    var pl_bytes = nelems * 2
    print(
        "  pipelined per collective: ",
        batch_ns // UInt64(iters) // 1000,
        " us (",
        Float64(pl_bytes) * Float64(iters) / Float64(batch_ns),
        " GB/s)",
        sep="",
        flush=True,
    )
    print(
        "QSHMEMPIPE,",
        experiment,
        ",",
        num_devices,
        ",",
        nelems,
        ",",
        pl_bytes,
        ",",
        iters,
        ",",
        batch_ns // UInt64(iters) // 1000,
        ",",
        Float64(pl_bytes) * Float64(iters) / Float64(batch_ns),
        sep="",
        flush=True,
    )

    var st = _summarize(samples.unsafe_ptr(), iters)
    # inner = 1: `qshmem_allreduce_1stage` is a host entry point that launches
    # once per collective, so there is no in-kernel repeat to amortize against
    # without editing the shipped kernel. Subtract the `launch` variant's floor
    # to compare it against an amortized mesh number.
    _report(
        "butterfly",
        experiment,
        num_devices,
        nelems,
        iters,
        1,
        st,
        warm_errors + final_errors,
    )


# ===-----------------------------------------------------------------------===#
# Variant 1c: pipelined 2-stage correctness check
# ===-----------------------------------------------------------------------===#


def _pipe_value(kind: Int, rank: Int, i: Int) -> Scalar[DTYPE]:
    """Input element `i` of `rank`. Kind 0 is a small integer, so every sum is
    exact in fp16; kind 1 is a pseudo-random fraction whose fp32 sum rounds
    differently under a different reduction order."""
    if kind == 0:
        return Scalar[DTYPE](((i * 7 + rank * 13 + (i >> 10) * 5) % 61) - 30)
    var x = UInt64(i) * 2654435761 + UInt64(rank) * 40503 + 12345
    x = (x ^ (x >> 13)) * 1274126177
    x = x ^ (x >> 16)
    return Scalar[DTYPE](Float32(Int((x >> 3) & 0xFFFF)) / 16384.0 - 2.0)


def _check_2stage_pipe[num_devices: Int](pieces: Int) raises:
    """Runs the pipelined 2-stage allreduce against the single-slot chain and a
    CPU reference over sizes around the chunk boundaries.

    Per size and input kind: four back-to-back calls (pipelined, pipelined,
    chain, pipelined) with no sync between them, then every output is read back
    and compared (a) bit for bit against the chain's, which also fixes the
    reduction order, and (b) against the CPU sum within a fp16-scale
    tolerance. Outputs start as a sentinel, so a
    write past `nelems` or a skipped partition shows up too.
    """
    comptime Ctx = DeviceContext[default_qaic_accelerator()]
    comptime sentinel = Scalar[DTYPE](77)
    var sizes: List[Int] = [
        100003,
        2097153,
        70,
        4198401,
        2097152,
        773,
        6291457,
        8388608,
        1048577,
        262144,
        524287,
        3145729,
        12582917,
    ]
    var max_n = 0
    for n in sizes:
        max_n = max(max_n, n)

    def make_ctx(i: Int) raises -> Ctx:
        return DeviceContext.qaic(i)

    var ctx_arr = Array[Ctx, num_devices](fill_with=make_ctx)
    var dev_ctxs = DeviceContextArray[num_devices, default_qaic_accelerator()](
        ctx_arr^
    )

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](max_n)

    var in_devs = Array[DeviceBuffer[DTYPE], num_devices](fill_with=make_dev)
    var pipe_devs = Array[DeviceBuffer[DTYPE], num_devices](fill_with=make_dev)
    var main_devs = Array[DeviceBuffer[DTYPE], num_devices](fill_with=make_dev)

    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var in_ptrs = Array[RawPtr, num_devices](
        fill_with=lambda i {ref}: in_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var pipe_ptrs = Array[RawPtr, num_devices](
        fill_with=lambda i {ref}: pipe_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var main_ptrs = Array[RawPtr, num_devices](
        fill_with=lambda i {ref}: main_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )

    var host = List(length=max_n, fill=Scalar[DTYPE](0))
    var host_pipe = List(length=max_n, fill=Scalar[DTYPE](0))
    var host_main = List(length=max_n, fill=Scalar[DTYPE](0))
    var failures = 0

    for kind in range(2):
        for size_idx in range(len(sizes)):
            var nelems = sizes[size_idx]
            var counts = Array[Int, num_devices](fill=nelems)
            for r in range(num_devices):
                for i in range(max_n):
                    host[i] = _pipe_value(kind, r, i) if i < nelems else 0
                dev_ctxs[r].enqueue_copy(in_devs[r], host)
                for i in range(max_n):
                    host[i] = sentinel
                dev_ctxs[r].enqueue_copy(pipe_devs[r], host)
                dev_ctxs[r].enqueue_copy(main_devs[r], host)
            for r in range(num_devices):
                dev_ctxs[r].synchronize()

            _call_allreduce(
                in_ptrs, pipe_ptrs, counts, dev_ctxs, True, 0, 0, pieces
            )
            _call_allreduce(
                in_ptrs, pipe_ptrs, counts, dev_ctxs, True, 0, 0, pieces
            )
            _call_allreduce(in_ptrs, main_ptrs, counts, dev_ctxs, True, 0, 0, 0)
            _call_allreduce(
                in_ptrs, pipe_ptrs, counts, dev_ctxs, True, 0, 0, pieces
            )

            var bad_vs_main = 0
            var bad_vs_cpu = 0
            var bad_tail = 0
            for r in range(num_devices):
                dev_ctxs[r].synchronize()
                dev_ctxs[r].enqueue_copy(host_pipe, pipe_devs[r])
                dev_ctxs[r].enqueue_copy(host_main, main_devs[r])
                dev_ctxs[r].synchronize()
                for i in range(max_n):
                    if i >= nelems:
                        if host_pipe[i] != sentinel:
                            bad_tail += 1
                        continue
                    if host_pipe[i] != host_main[i]:
                        if bad_vs_main < 3:
                            print(
                                "  MISMATCH vs chain: rank",
                                r,
                                "elem",
                                i,
                                "pipe",
                                host_pipe[i],
                                "chain",
                                host_main[i],
                                flush=True,
                            )
                        bad_vs_main += 1
                    var acc = Float32(0)
                    for q in range(num_devices):
                        acc += _pipe_value(kind, q, i).cast[DType.float32]()
                    var got = host_pipe[i].cast[DType.float32]()
                    var tol = abs(acc) * 0.002 + 0.002
                    if abs(got - acc) > tol:
                        if bad_vs_cpu < 3:
                            print(
                                "  MISMATCH vs cpu: rank",
                                r,
                                "elem",
                                i,
                                "pipe",
                                got,
                                "cpu",
                                acc,
                                flush=True,
                            )
                        bad_vs_cpu += 1
            var ok = bad_vs_main == 0 and bad_vs_cpu == 0 and bad_tail == 0
            if not ok:
                failures += 1
            print(
                "CHECK2STAGEPIPE kind",
                kind,
                "nelems",
                nelems,
                "vs_chain",
                bad_vs_main,
                "vs_cpu",
                bad_vs_cpu,
                "tail",
                bad_tail,
                "PASS" if ok else "FAIL",
                flush=True,
            )
    _ = host^
    if failures != 0:
        raise Error("2stage_pipe check: ", failures, " cases failed")
    print("CHECK2STAGEPIPE ALL PASS", flush=True)


def _run_2stage_ab[
    num_devices: Int
](nelems: Int, iters: Int, rounds: Int, warmup: Int, pieces: Int) raises:
    """Interleaved A/B of the single-slot chain (A) against the pipelined kernel
    (B) in one process.

    Each round times both paths, the leader alternating from round to round;
    each path is timed as a back-to-back batch of `iters / 4` calls and one of
    `iters` calls, each ended by a drain of every rank. The per-call cost is the
    slope between the two batches, which cancels the launch, the pipeline fill
    and any one-off cost. Prints one `QSHMEMAB,...` row per path and round:
    `size_bytes,path,round,per_call_us,bus_GBps`, bus bandwidth being
    `2 (n - 1) / n x bytes / time`. `--inner` is the round count.
    """
    comptime Ctx = DeviceContext[default_qaic_accelerator()]

    def make_ctx(i: Int) raises -> Ctx:
        return DeviceContext.qaic(i)

    var ctx_arr = Array[Ctx, num_devices](fill_with=make_ctx)
    var dev_ctxs = DeviceContextArray[num_devices, default_qaic_accelerator()](
        ctx_arr^
    )

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](nelems)

    var in_devs = Array[DeviceBuffer[DTYPE], num_devices](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], num_devices](fill_with=make_dev)
    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var in_ptrs = Array[RawPtr, num_devices](
        fill_with=lambda i {ref}: in_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var out_ptrs = Array[RawPtr, num_devices](
        fill_with=lambda i {ref}: out_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var counts = Array[Int, num_devices](fill=nelems)
    var host = List(length=nelems, fill=Scalar[DTYPE](0))
    for r in range(num_devices):
        for i in range(nelems):
            host[i] = Scalar[DTYPE](r + 1)
        dev_ctxs[r].enqueue_copy(in_devs[r], host)
    for r in range(num_devices):
        dev_ctxs[r].synchronize()
    _ = host^

    var n_small = max(2, iters // 4)
    if iters <= n_small:
        raise Error("2stage_ab needs --iters above 2, got ", iters)
    var bytes = nelems * 2
    var per_call = List(length=2, fill=Float64(0))

    def run_batch(n: Int, pipe: Int) raises {imm} -> UInt64:
        var t0 = perf_counter_ns()
        for _ in range(n):
            _call_allreduce(
                in_ptrs, out_ptrs, counts, dev_ctxs, True, 0, 0, pipe
            )
        for r in range(num_devices):
            dev_ctxs[r].synchronize()
        return UInt64(perf_counter_ns() - t0)

    for _ in range(warmup):
        _ = run_batch(1, 0)
        _ = run_batch(1, pieces)

    for rd in range(rounds):
        for k in range(2):
            var is_pipe = (k == 1) != (rd % 2 == 1)
            var pipe = pieces if is_pipe else 0
            var t_small = run_batch(n_small, pipe)
            var t_big = run_batch(iters, pipe)
            var us = (
                Float64(Int(t_big) - Int(t_small))
                / Float64(iters - n_small)
                / 1000.0
            )
            var gbps = (
                2.0
                * Float64(num_devices - 1)
                / Float64(num_devices)
                * Float64(bytes)
                / (us * 1000.0)
            )
            print(
                "QSHMEMAB,",
                bytes,
                ",",
                ("pipe" + String(pieces)) if is_pipe else "chain",
                ",",
                rd,
                ",",
                us,
                ",",
                gbps,
                sep="",
                flush=True,
            )
    # The raw pointers above hide the buffers' uses from the compiler.
    _ = in_devs^
    _ = out_devs^


# ===-----------------------------------------------------------------------===#
# Variant 2: mesh (raw qshmem full mesh, with or without the reduction)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _signal_retry(
    sig_addr: MutPointer[UInt32, MutAnyOrigin],
    value: UInt32,
    op: UInt32,
    pe: Int32,
):
    """`qshmem_signal_op` enqueues an outbound DMA and so may legitimately
    report AGAIN when the queue is full; retry rather than fail."""
    while qshmem_signal_op(sig_addr, value, op, pe) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _wait_retry(
    sig_addr: MutPointer[UInt32, MutAnyOrigin],
    cmp: UInt32,
    value: UInt32,
):
    while qshmem_wait_until(sig_addr, cmp, value) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _get_retry(
    dest: MutPointer[UInt32, MutAnyOrigin],
    source: MutPointer[UInt32, MutAnyOrigin],
    nelems: UInt32,
    pe: Int32,
):
    while qshmem_uint_get(dest, source, nelems, pe) == QSHMEM_ERROR_AGAIN:
        pass


def mesh_clear_kernel(
    data: MutPointer[UInt32, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    for i in range(MESH_SIGNAL_WORDS):
        signals.unsafe_offset(i)[] = 0
    data.unsafe_offset(MESH_EPOCH_OFFSET)[] = 0
    data.unsafe_offset(MESH_STATUS_OFFSET)[] = 0


@inline(.always)
def _mesh_exchange_pass(
    data: MutPointer[UInt32, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
    pe: Int,
    n_pes: Int,
    n: Int,
):
    """Performs one full-mesh exchange: publish READY to every peer, pull every
    peer's payload, then collect DONE from every peer.

    The DONE collect is not optional: a returning blocking get confirms only the
    caller's own completion doorbell, so a rank that exits while a peer's inbound
    get against its DATA is still in flight strands that get. Collecting in a
    loop separate from the sends keeps the shared ascending peer order from
    closing a cycle.

    Signal values carry the epoch, incremented per pass, so a pass cannot be
    satisfied by the previous one's leftover value -- which is what makes the
    in-kernel repeat sound rather than a rendezvous that degenerates after the
    first pass. Every rank runs the same pass count in the same order, so the
    epochs agree without any cross-rank exchange.
    """
    var signals_any = signals.as_unsafe_any_origin()

    var epoch = data.unsafe_offset(MESH_EPOCH_OFFSET)[] + 1
    data.unsafe_offset(MESH_EPOCH_OFFSET)[] = epoch
    var ready_value = MESH_READY_BASE_VALUE + epoch
    var done_value = MESH_DONE_BASE_VALUE + epoch

    for p in range(n_pes):
        if p == pe:
            continue
        _signal_retry(
            signals_any.unsafe_offset(MESH_READY_BASE + pe),
            ready_value,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )

    for p in range(n_pes):
        if p == pe:
            continue
        _wait_retry(
            signals_any.unsafe_offset(MESH_READY_BASE + p),
            QSHMEM_CMP_EQ,
            ready_value,
        )
        # Symmetric offsets: peer `p`'s own slot sits at the same offset in
        # its DATA region as the slot we land it in locally.
        var slot = data.unsafe_offset(
            MESH_HDR_WORDS + p * n
        ).as_unsafe_any_origin()
        _get_retry(slot, slot, UInt32(n), Int32(p))
        _signal_retry(
            signals_any.unsafe_offset(MESH_DONE_BASE + pe),
            done_value,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )

    for p in range(n_pes):
        if p == pe:
            continue
        _wait_retry(
            signals_any.unsafe_offset(MESH_DONE_BASE + p),
            QSHMEM_CMP_EQ,
            done_value,
        )


@inline(.always)
def _mesh_accumulate[
    vector: Bool
](data: MutPointer[UInt32, MutUnsafeAnyOrigin], n_pes: Int, n: Int,):
    """Sums the `n_pes` gathered slots element-wise into the slot past them.

    Parameters:
        vector: When True the bulk of the sum runs `HVX_LANES` fp16 elements at a
            time; when False every access is a scalar load or store. Both walk
            the same addresses in the same order, so the pair prices the width of
            the access and nothing else.

    Accumulation happens in fp32 while the slots stay in the exchange dtype: each
    load converts to fp32 in register, the sum runs there, and the result narrows
    once on the store. So the accumulator is as wide as
    `qshmem_allreduce_1stage`'s without its two convert loops (input -> fp32
    payload, fp32 payload -> output) or the fp32 payload buffer they exist to
    fill -- and every byte a peer transfers stays at the exchange dtype's width
    rather than doubling. What is left is the traffic the sum itself needs.

    Slot-major with `i` innermost would touch `n_pes` reads and one write per
    element; this order instead walks all `n_pes` slots for each `i`, keeping one
    write per element rather than `n_pes` read-modify-writes of the output. Every
    access lands in peer-visible DATA memory, which is the region under test --
    whether a vector access to it costs proportionally less than a scalar one is
    the open question, not something to assume.
    """
    var nelems = n * MESH_ELEMS_PER_WORD
    var slots = data.unsafe_bitcast[Scalar[DTYPE]]().unsafe_offset(
        MESH_HDR_WORDS * MESH_ELEMS_PER_WORD
    )
    var out = slots.unsafe_offset(n_pes * nelems)

    # A scalar tail rather than a masked vector one: `--nelems` is a multiple of
    # `HVX_LANES` at every size measured, so the tail is dead code there and not
    # worth the masking machinery. With `vector` False this is the whole loop,
    # and it compiles to exactly what the scalar variant ran before.
    var vec_elems = 0
    comptime if vector:
        vec_elems = (nelems // HVX_LANES) * HVX_LANES
        for i in range(0, vec_elems, HVX_LANES):
            var acc = slots.unsafe_load[HVX_LANES](i).cast[DType.float32]()
            for p in range(1, n_pes):
                acc += slots.unsafe_load[HVX_LANES](p * nelems + i).cast[
                    DType.float32
                ]()
            out.unsafe_store[HVX_LANES](i, acc.cast[DTYPE]())

    for i in range(vec_elems, nelems):
        var acc = slots.unsafe_offset(i)[].cast[DType.float32]()
        for p in range(1, n_pes):
            acc += slots.unsafe_offset(p * nelems + i)[].cast[DType.float32]()
        out.unsafe_offset(i)[] = acc.cast[DTYPE]()


def mesh_kernel(
    data: MutPointer[UInt32, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Runs `data[MESH_INNER_OFFSET]` full-mesh exchanges per launch, moving the
    payload and reducing nothing. This is the comms floor under an allreduce, not
    an allreduce: see `mesh_reduce_kernel` for the same exchange with the sum.

    The repeat count is the whole point. One blocking `executeJitFunction` per
    exchange charges every sample the un-amortized host dispatch, which for a
    10 KiB payload is not small next to the exchange itself; and in a model the
    allreduce is device-side and fused into a larger kernel, so that dispatch is
    a cost production never pays. Sweeping the count and taking the slope of
    time against it cancels the launch exactly, and a count of zero prices the
    launch on its own.

    The payload itself is staged by the host once, before the timed loop, so
    what this kernel costs is comms and nothing else -- the point of the mesh
    variant.
    """
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var n = Int(data.unsafe_offset(MESH_N_OFFSET)[])
    var inner = Int(data.unsafe_offset(MESH_INNER_OFFSET)[])

    for _ in range(inner):
        _mesh_exchange_pass(data, signals, pe, n_pes, n)

    data.unsafe_offset(MESH_STATUS_OFFSET)[] = MESH_STATUS_DONE


@inline(.always)
def _mesh_reduce_body[
    vector: Bool
](
    data: MutPointer[UInt32, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`mesh_kernel` plus the reduction: each pass gathers every peer's payload
    and then sums the gathered slots into the output slot.

    Together with `mesh_kernel` at the same `--inner` sweep this isolates the
    arithmetic: the difference of the two slopes is the accumulate and nothing
    else, since the exchange body, the launch, and the payload staging are
    identical between them. The two `vector` instantiations then split that
    difference into what the arithmetic costs scalar versus vectorized.

    The sum runs after the DONE collect rather than overlapping it. Overlapping
    would be faster -- a rank's own slots are complete once its gets return, and
    the output slot is a region no peer reads -- but it would also hide part of
    the arithmetic behind peers' inbound traffic, which is exactly the quantity
    this variant exists to measure.
    """
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var n = Int(data.unsafe_offset(MESH_N_OFFSET)[])
    var inner = Int(data.unsafe_offset(MESH_INNER_OFFSET)[])

    for _ in range(inner):
        _mesh_exchange_pass(data, signals, pe, n_pes, n)
        _mesh_accumulate[vector](data, n_pes, n)

    data.unsafe_offset(MESH_STATUS_OFFSET)[] = MESH_STATUS_DONE


def mesh_reduce_kernel(
    data: MutPointer[UInt32, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Gather plus a scalar sum. See `_mesh_reduce_body`."""
    _mesh_reduce_body[False](data, signals)


def mesh_reduce_hvx_kernel(
    data: MutPointer[UInt32, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Gather plus an HVX-vectorized sum. See `_mesh_reduce_body`.

    Still one thread of one NSP: this changes the width of each access, not how
    many threads make them, so it prices vectorization on its own.
    """
    _mesh_reduce_body[True](data, signals)


@fieldwise_init
struct _MeshRankCtx(Copyable, Movable):
    var pe: UInt32
    var n_pes: UInt32
    var words: UInt32  # payload uint32 words per rank
    var inner: UInt32  # mesh exchanges performed per launch
    var sum_impl: UInt32  # MESH_SUM_*: which accumulate, or none
    var iters: UInt64
    var warmup: UInt64
    var progress_every: UInt64
    var ok: Bool
    var errors: Int

    var unique_id: QAicQshmemUniqueId
    var dev_token: U32Ptr
    var barriers: U32Ptr
    var abort: U32Ptr
    var samples: List[UInt64]


@inline(.always)
def _mesh_value(pe: Int, i: Int) -> Scalar[DTYPE]:
    """Rank `pe`'s contribution at element `i`. See `MESH_PATTERN_PERIOD`."""
    return Scalar[DTYPE](
        (i % MESH_PATTERN_PERIOD) + 1 + pe * MESH_PATTERN_PERIOD
    )


def _mesh_check(
    host: ImmPointer[UInt32, _],
    pe: Int,
    n_pes: Int,
    words: Int,
    reduce: Bool,
    label: String,
) -> Int:
    """Every slot must hold its owner's pattern, and under `reduce` the slot past
    them must hold their exact sum."""
    var nelems = words * MESH_ELEMS_PER_WORD
    var slots = host.unsafe_bitcast[Scalar[DTYPE]]().unsafe_offset(
        MESH_HDR_WORDS * MESH_ELEMS_PER_WORD
    )
    var errors = 0
    for p in range(n_pes):
        for i in range(nelems):
            var got = slots.unsafe_offset(p * nelems + i)[]
            var want = _mesh_value(p, i)
            if got != want:
                if errors < 5:
                    print(
                        "  MISMATCH [",
                        label,
                        "] pe",
                        pe,
                        "slot",
                        p,
                        "elem",
                        i,
                        "got",
                        got,
                        "expected",
                        want,
                        flush=True,
                    )
                errors += 1
    if not reduce:
        return errors

    var out = slots.unsafe_offset(n_pes * nelems)
    for i in range(nelems):
        var want = Scalar[DTYPE](0)
        for p in range(n_pes):
            want += _mesh_value(p, i)
        var got = out.unsafe_offset(i)[]
        if got != want:
            if errors < 5:
                print(
                    "  MISMATCH [",
                    label,
                    "] pe",
                    pe,
                    "reduced elem",
                    i,
                    "got",
                    got,
                    "expected",
                    want,
                    flush=True,
                )
            errors += 1
    return errors


def _mesh_rank_main(
    ctx_ptr: MutPointer[_MeshRankCtx, MutUnsafeAnyOrigin]
) raises:
    var pe = ctx_ptr[].pe
    var n_pes = ctx_ptr[].n_pes
    var words = Int(ctx_ptr[].words)
    var inner = Int(ctx_ptr[].inner)
    var sum_impl = Int(ctx_ptr[].sum_impl)
    var reduce = sum_impl != MESH_SUM_NONE
    var iters = Int(ctx_ptr[].iters)
    var abort = ctx_ptr[].abort
    var barriers = ctx_ptr[].barriers

    _await_device_token(ctx_ptr[].dev_token, abort, pe)
    var ctx = DeviceContext.qaic(device_id=Int(pe))
    _ = Atomic[UInt32].fetch_add(ctx_ptr[].dev_token, UInt32(1))

    var clear_elf = compile_info_npu[mesh_clear_kernel]()
    var clear_func = qaic_load_jit_function(
        ctx,
        clear_elf.function_name,
        clear_elf.asm.unsafe_ptr()
        .unsafe_bitcast[UInt8]()
        .as_unsafe_any_origin(),
        UInt64(clear_elf.asm.byte_length()),
    )
    var main_func: QAicJitFunction
    if sum_impl == MESH_SUM_HVX:
        var main_elf = compile_info_npu[mesh_reduce_hvx_kernel]()
        main_func = qaic_load_jit_function(
            ctx,
            main_elf.function_name,
            main_elf.asm.unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .as_unsafe_any_origin(),
            UInt64(main_elf.asm.byte_length()),
        )
    elif sum_impl == MESH_SUM_SCALAR:
        var main_elf = compile_info_npu[mesh_reduce_kernel]()
        main_func = qaic_load_jit_function(
            ctx,
            main_elf.function_name,
            main_elf.asm.unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .as_unsafe_any_origin(),
            UInt64(main_elf.asm.byte_length()),
        )
    else:
        var main_elf = compile_info_npu[mesh_kernel]()
        main_func = qaic_load_jit_function(
            ctx,
            main_elf.function_name,
            main_elf.asm.unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .as_unsafe_any_origin(),
            UInt64(main_elf.asm.byte_length()),
        )

    var bidx: UInt64 = 0
    _barrier(barriers, bidx, n_pes, abort)
    bidx += 1

    var comm = qshmem_comm_init_rank(ctx, ctx_ptr[].unique_id.copy(), pe, n_pes)

    # The reducing variant needs one slot past the per-rank ones to land the sum
    # in. Allocating it only when it is used keeps the non-reducing variant's
    # DATA region -- peer-visible memory, whose size the exchange is measured
    # against -- exactly the size it was before the variant existed.
    var payload_slots = Int(n_pes) + (1 if reduce else 0)
    var total_words = MESH_HDR_WORDS + payload_slots * words
    var data_bytes = _round_up(UInt64(total_words) * 4, UInt64(4096))
    var data_buf = qshmem_malloc(ctx, comm, pe, data_bytes, QSHMEM_ALLOC_DATA)
    var signal_buf = qshmem_malloc(
        ctx, comm, pe, UInt64(4096), QSHMEM_ALLOC_SIGNAL
    )

    # Stage the header and this rank's payload once. Zeroing every other slot
    # first means a peer's pattern showing up later can only have arrived over
    # the wire.
    var host = List(length=Int(data_bytes) // 4, fill=UInt32(0))
    host[MESH_N_OFFSET] = UInt32(words)
    host[MESH_INNER_OFFSET] = UInt32(inner)
    var host_elems = host.unsafe_ptr().unsafe_bitcast[Scalar[DTYPE]]()
    var mine = (MESH_HDR_WORDS + Int(pe) * words) * MESH_ELEMS_PER_WORD
    for i in range(words * MESH_ELEMS_PER_WORD):
        host_elems.unsafe_offset(mine + i)[] = _mesh_value(Int(pe), i)
    qshmem_copy(
        ctx,
        data_buf,
        host.unsafe_ptr().unsafe_bitcast[UInt8](),
        data_bytes,
        QAIC_COPY_TO_DEVICE,
    )

    var buffers: List[QAicBuf] = [data_buf, signal_buf]
    var buf_ptr = buffers.unsafe_ptr().as_unsafe_any_origin()
    var n_bufs = UInt32(len(buffers))

    qaic_execute_jit_function(
        ctx, clear_func, buf_ptr, n_bufs, 1, SINGLE_THREAD_MASK
    )

    for _ in range(Int(ctx_ptr[].warmup)):
        _barrier(barriers, bidx, n_pes, abort)
        bidx += 1
        qaic_execute_jit_function(
            ctx, main_func, buf_ptr, n_bufs, 1, SINGLE_THREAD_MASK
        )

    # With `inner == 0` the kernel exchanges nothing by construction, so peer
    # slots stay zero and the pattern check would report every word as wrong.
    # That configuration measures the launch alone and has nothing to verify.
    var errors = 0
    if inner > 0:
        qshmem_copy(
            ctx,
            data_buf,
            host.unsafe_ptr().unsafe_bitcast[UInt8](),
            data_bytes,
            QAIC_COPY_FROM_DEVICE,
        )
        errors = _mesh_check(
            host.unsafe_ptr(),
            Int(pe),
            Int(n_pes),
            words,
            reduce,
            "after warmup",
        )

    var samples = ctx_ptr[].samples.unsafe_ptr()
    for it in range(iters):
        _barrier(barriers, bidx, n_pes, abort)
        bidx += 1
        var t0 = perf_counter_ns()
        qaic_execute_jit_function(
            ctx, main_func, buf_ptr, n_bufs, 1, SINGLE_THREAD_MASK
        )
        samples.unsafe_offset(it)[] = UInt64(perf_counter_ns() - t0)

        var every = Int(ctx_ptr[].progress_every)
        if pe == 0 and every > 0 and (it + 1) % every == 0:
            print("  call", it + 1, "/", iters, flush=True)

    if inner > 0:
        qshmem_copy(
            ctx,
            data_buf,
            host.unsafe_ptr().unsafe_bitcast[UInt8](),
            data_bytes,
            QAIC_COPY_FROM_DEVICE,
        )
        errors += _mesh_check(
            host.unsafe_ptr(),
            Int(pe),
            Int(n_pes),
            words,
            reduce,
            "after timed loop",
        )

    ctx_ptr[].errors = errors
    ctx_ptr[].ok = True

    qshmem_free(ctx, data_buf)
    qshmem_free(ctx, signal_buf)
    qshmem_finalize(ctx, comm)
    qaic_release_jit_function(clear_func)
    qaic_release_jit_function(main_func)


def _mesh_rank_worker(
    arg: MutPointer[NoneType, MutUnsafeAnyOrigin],
) -> MutPointer[NoneType, MutUnsafeAnyOrigin]:
    var ctx_ptr = arg.unsafe_bitcast[_MeshRankCtx]()
    try:
        _mesh_rank_main(ctx_ptr)
    except e:
        print("[pe", ctx_ptr[].pe, "] error:", e, flush=True)
        ctx_ptr[].ok = False
        _abort_all(ctx_ptr[].abort)
        _abort_all(ctx_ptr[].dev_token)
    return MutPointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()


def _run_mesh(
    n_pes: Int,
    nelems: Int,
    iters: Int,
    inner: Int,
    sum_impl: Int,
    warmup: Int,
    progress_every: Int,
    experiment: String,
) raises:
    if nelems % MESH_ELEMS_PER_WORD != 0:
        print("mesh needs an even --nelems (it moves uint32 words)")
        return
    var words = nelems // MESH_ELEMS_PER_WORD

    var label: String
    var what: String
    if sum_impl == MESH_SUM_HVX:
        label = String("mesh_reduce_hvx")
        what = String(" (gets + HVX sum):")
    elif sum_impl == MESH_SUM_SCALAR:
        label = String("mesh_reduce")
        what = String(" (gets + scalar sum):")
    else:
        label = String("mesh")
        what = String(" (gets only, no reduction):")

    print(
        "==== ",
        label,
        what,
        n_pes,
        "PEs,",
        nelems,
        "elems =",
        words,
        "words,",
        iters,
        "timed launches x",
        inner,
        "inner exchanges (warmup",
        warmup,
        ") ====",
        flush=True,
    )

    var unique_id = _probe_unique_id()
    var n_barriers = 1 + iters + warmup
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

    def make_ctx(p: Int) {imm} -> _MeshRankCtx:
        return _MeshRankCtx(
            UInt32(p),
            UInt32(n_pes),
            UInt32(words),
            UInt32(inner),
            UInt32(sum_impl),
            UInt64(iters),
            UInt64(warmup),
            UInt64(progress_every),
            False,
            0,
            unique_id.copy(),
            dev_token_ptr,
            barriers,
            abort_ptr,
            List(length=iters, fill=UInt64(0)),
        )

    var ctxs = List(length=n_pes, fill_with=make_ctx)

    var tids = List(length=n_pes, fill=UInt64(0))
    var nullattr = Optional[MutPointer[NoneType, MutUnsafeAnyOrigin]]()
    var created = 0
    for p in range(n_pes):
        var rc = external_call["pthread_create", c_int](
            tids.unsafe_ptr().unsafe_offset(p),
            nullattr,
            _mesh_rank_worker,
            ctxs.unsafe_ptr().unsafe_offset(p).unsafe_bitcast[NoneType](),
        )
        if rc != 0:
            print("  FAIL — pthread_create failed for pe", p, ":", rc)
            _abort_all(abort_ptr)
            break
        created += 1

    var retval = MutPointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()
    for p in range(created):
        _ = external_call["pthread_join", c_int](tids[p], Pointer(to=retval))

    var errors = 0
    var all_ok = True
    var rank_samples = List[List[UInt64]](capacity=created)
    for p in range(created):
        errors += ctxs[p].errors
        if not ctxs[p].ok:
            all_ok = False
        rank_samples.append(ctxs[p].samples.copy())
    _summarize_ranks(
        label,
        experiment,
        n_pes,
        nelems,
        iters,
        inner,
        created,
        errors,
        all_ok,
        rank_samples,
    )

    dealloc(
        Allocation(
            unsafe_owned_ptr=barriers, layout=Layout[UInt32](length=n_barriers)
        )
    )


def _summarize_ranks(
    variant: String,
    experiment: String,
    n_pes: Int,
    nelems: Int,
    iters: Int,
    inner: Int,
    created: Int,
    errors: Int,
    all_ok: Bool,
    mut rank_samples: List[List[UInt64]],
) raises:
    """Prints each rank's distribution, then reports the slowest rank's -- a
    collective is not complete until its last rank is.

    `errors` / `all_ok` come pre-aggregated because the two variants keep
    different context structs (a qshmem comm is a `Pointer` and a qccl comm is
    not, so they cannot share one) and a trait bound would not expose fields.
    """
    var total_errors = errors
    var worst = _LatStats(0, 0, 0, 0)
    for p in range(created):
        var st = _summarize(rank_samples[p].unsafe_ptr(), iters)
        print(
            "  rank ",
            p,
            ": min ",
            st.min // 1000,
            " med ",
            st.med // 1000,
            " mean ",
            st.mean // 1000,
            " max ",
            st.max // 1000,
            " us",
            sep="",
            flush=True,
        )
        if st.mean > worst.mean:
            worst = st
    if not all_ok or created != n_pes:
        total_errors += 1
    _report(
        variant, experiment, n_pes, nelems, iters, inner, worst, total_errors
    )


# ===-----------------------------------------------------------------------===#
# Variant 3: qccl (vendor collective, one stream + completion semaphore/rank)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _QcclRankCtx(Copyable, Movable):
    var rank: UInt32
    var n_ranks: UInt32
    var nelems: UInt64
    var inner: UInt32  # ops issued before each completion wait
    var iters: UInt64
    var warmup: UInt64
    var progress_every: UInt64
    var ok: Bool
    var errors: Int

    var unique_id: QAicQcclUniqueId
    var dev_token: U32Ptr
    var barriers: U32Ptr
    var abort: U32Ptr
    var samples: List[UInt64]


def _qccl_check(
    ctx: DeviceContext,
    dst: QAicBuf,
    host: MutPointer[Scalar[DTYPE], _],
    nbytes: UInt64,
    nelems: Int,
    rank: Int,
    expected: Scalar[DTYPE],
    label: String,
) raises -> Int:
    qaic_copy_jit_buffer(
        dst,
        host.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        nbytes,
        QAIC_COPY_FROM_DEVICE,
    )
    var errors = 0
    for i in range(nelems):
        if host.unsafe_offset(i)[] != expected:
            if errors < 5:
                print(
                    "  MISMATCH [",
                    label,
                    "] rank",
                    rank,
                    "elem",
                    i,
                    "got",
                    host.unsafe_offset(i)[],
                    "expected",
                    expected,
                    flush=True,
                )
            errors += 1
    return errors


def _qccl_rank_main(
    ctx_ptr: MutPointer[_QcclRankCtx, MutUnsafeAnyOrigin]
) raises:
    var rank = ctx_ptr[].rank
    var n_ranks = ctx_ptr[].n_ranks
    var nelems = Int(ctx_ptr[].nelems)
    var inner = Int(ctx_ptr[].inner)
    var iters = Int(ctx_ptr[].iters)
    var abort = ctx_ptr[].abort
    var barriers = ctx_ptr[].barriers

    _await_device_token(ctx_ptr[].dev_token, abort, rank)
    var ctx = DeviceContext.qaic(device_id=Int(rank))
    var jit_device = qaic_get_jit_device(ctx)
    _ = Atomic[UInt32].fetch_add(ctx_ptr[].dev_token, UInt32(1))

    var stream = qaic_create_jit_stream(jit_device)
    var done_sem = qaic_jit_semaphore_create(0)
    var signal = QAicSemaphoreSignal(done_sem, QAIC_SEM_OP_INC, 1)
    var signal_list = QAicSemaphoreSignalList(
        1, Pointer(to=signal).as_unsafe_any_origin()
    )
    # The annotation is load-bearing: `qccl_all_reduce`'s `signal_list` is an
    # immutable-origin parameter, and the conversion only happens at a typed
    # boundary.
    var signal_ptr: ImmPointer[
        QAicSemaphoreSignalList, ImmUnsafeAnyOrigin
    ] = Pointer(to=signal_list).as_unsafe_any_origin()
    var null_wait = Optional[
        ImmPointer[QAicSemaphoreWaitList, ImmUnsafeAnyOrigin]
    ]()

    var bidx: UInt64 = 0
    _barrier(barriers, bidx, n_ranks, abort)
    bidx += 1

    var comm = qccl_comm_init_rank(
        jit_device, ctx_ptr[].unique_id.copy(), rank, n_ranks
    )

    var nbytes = UInt64(nelems * DTYPE_SIZE_BYTES)
    var src = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        _round_up(nbytes, UInt64(ALIGNMENT)),
        ALIGNMENT,
        CU_BITMAP,
    )
    var dst = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        _round_up(nbytes, UInt64(ALIGNMENT)),
        ALIGNMENT,
        CU_BITMAP,
    )

    # Rank `r` contributes the constant `r + 1`, matching the butterfly variant,
    # so the reduced value is the triangular number and exact in fp16.
    var host = List(length=nelems, fill=Scalar[DTYPE](Int(rank) + 1))
    qaic_copy_jit_buffer(
        src,
        host.unsafe_ptr().unsafe_bitcast[UInt8](),
        nbytes,
        QAIC_COPY_TO_DEVICE,
    )
    for i in range(nelems):
        host[i] = Scalar[DTYPE](0)
    qaic_copy_jit_buffer(
        dst,
        host.unsafe_ptr().unsafe_bitcast[UInt8](),
        nbytes,
        QAIC_COPY_TO_DEVICE,
    )

    var expected_sum = 0
    for r in range(Int(n_ranks)):
        expected_sum += r + 1
    var expected = Scalar[DTYPE](expected_sum)

    # `inner` ops are issued back-to-back against one completion semaphore,
    # which amortizes the host completion wait and lets the stream pipeline. It
    # does *not* make this the number a model would see: the model has to issue
    # `qccl_all_reduce` from the host once per collective, so `inner=1` is what a
    # caller pays and anything above it measures headroom in the hardware rather
    # than a cost QCCL can be relieved of. The semaphore is INC-per-op, so
    # waiting once for `sem_count` after `inner` increments waits for all of them.
    var sem_count: UInt64 = 0
    for _ in range(Int(ctx_ptr[].warmup)):
        for _ in range(inner):
            qccl_all_reduce(
                stream,
                src,
                0,
                dst,
                0,
                QCCL_DTYPE_FLOAT16,
                UInt64(nelems),
                comm,
                QCCL_REDUCE_OP_SUM,
                null_wait,
                signal_ptr,
            )
        sem_count += UInt64(inner)
        qaic_jit_semaphore_wait(done_sem, QAIC_SEM_CHK_GE, sem_count)

    var errors = _qccl_check(
        ctx,
        dst,
        host.unsafe_ptr(),
        nbytes,
        nelems,
        Int(rank),
        expected,
        "after warmup",
    )

    _barrier(barriers, bidx, n_ranks, abort)
    bidx += 1

    var samples = ctx_ptr[].samples.unsafe_ptr()
    for it in range(iters):
        _barrier(barriers, bidx, n_ranks, abort)
        bidx += 1
        var t0 = perf_counter_ns()
        for _ in range(inner):
            qccl_all_reduce(
                stream,
                src,
                0,
                dst,
                0,
                QCCL_DTYPE_FLOAT16,
                UInt64(nelems),
                comm,
                QCCL_REDUCE_OP_SUM,
                null_wait,
                signal_ptr,
            )
        sem_count += UInt64(inner)
        qaic_jit_semaphore_wait(done_sem, QAIC_SEM_CHK_GE, sem_count)
        samples.unsafe_offset(it)[] = UInt64(perf_counter_ns() - t0)

        var every = Int(ctx_ptr[].progress_every)
        if rank == 0 and every > 0 and (it + 1) % every == 0:
            print("  call", it + 1, "/", iters, flush=True)

    errors += _qccl_check(
        ctx,
        dst,
        host.unsafe_ptr(),
        nbytes,
        nelems,
        Int(rank),
        expected,
        "after timed loop",
    )

    ctx_ptr[].errors = errors
    ctx_ptr[].ok = True

    qaic_release_jit_buffer(ctx, src)
    qaic_release_jit_buffer(ctx, dst)
    qaic_jit_semaphore_free(done_sem)
    qccl_comm_destroy(comm)
    qaic_release_jit_stream(stream)


def _qccl_rank_worker(
    arg: MutPointer[NoneType, MutUnsafeAnyOrigin],
) -> MutPointer[NoneType, MutUnsafeAnyOrigin]:
    var ctx_ptr = arg.unsafe_bitcast[_QcclRankCtx]()
    try:
        _qccl_rank_main(ctx_ptr)
    except e:
        print("[rank", ctx_ptr[].rank, "] error:", e, flush=True)
        ctx_ptr[].ok = False
        _abort_all(ctx_ptr[].abort)
        _abort_all(ctx_ptr[].dev_token)
    return MutPointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()


def _run_qccl(
    n_pes: Int,
    nelems: Int,
    iters: Int,
    inner: Int,
    warmup: Int,
    progress_every: Int,
    experiment: String,
) raises:
    if inner < 1:
        print("qccl needs --inner >= 1 (it has no launch-only configuration)")
        return
    print(
        "==== qccl all_reduce:",
        n_pes,
        "ranks,",
        nelems,
        "elems,",
        iters,
        "timed groups x",
        inner,
        "ops per completion wait (warmup",
        warmup,
        ") ====",
        flush=True,
    )

    var unique_id = qccl_get_unique_id()
    var n_barriers = 2 + iters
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

    def make_ctx(p: Int) {imm} -> _QcclRankCtx:
        return _QcclRankCtx(
            UInt32(p),
            UInt32(n_pes),
            UInt64(nelems),
            UInt32(inner),
            UInt64(iters),
            UInt64(warmup),
            UInt64(progress_every),
            False,
            0,
            unique_id.copy(),
            dev_token_ptr,
            barriers,
            abort_ptr,
            List(length=iters, fill=UInt64(0)),
        )

    var ctxs = List(length=n_pes, fill_with=make_ctx)

    var tids = List(length=n_pes, fill=UInt64(0))
    var nullattr = Optional[MutPointer[NoneType, MutUnsafeAnyOrigin]]()
    var created = 0
    for p in range(n_pes):
        var rc = external_call["pthread_create", c_int](
            tids.unsafe_ptr().unsafe_offset(p),
            nullattr,
            _qccl_rank_worker,
            ctxs.unsafe_ptr().unsafe_offset(p).unsafe_bitcast[NoneType](),
        )
        if rc != 0:
            print("  FAIL — pthread_create failed for rank", p, ":", rc)
            _abort_all(abort_ptr)
            break
        created += 1

    var retval = MutPointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()
    for p in range(created):
        _ = external_call["pthread_join", c_int](tids[p], Pointer(to=retval))

    var errors = 0
    var all_ok = True
    var rank_samples = List[List[UInt64]](capacity=created)
    for p in range(created):
        errors += ctxs[p].errors
        if not ctxs[p].ok:
            all_ok = False
        rank_samples.append(ctxs[p].samples.copy())
    _summarize_ranks(
        "qccl",
        experiment,
        n_pes,
        nelems,
        iters,
        inner,
        created,
        errors,
        all_ok,
        rank_samples,
    )

    dealloc(
        Allocation(
            unsafe_owned_ptr=barriers, layout=Layout[UInt32](length=n_barriers)
        )
    )


# ===-----------------------------------------------------------------------===#
# Entry
# ===-----------------------------------------------------------------------===#


def main() raises:
    var variant = arg_parse("variant", String("butterfly"))
    var n_pes = arg_parse("n_pes", 4)
    var group_arg = arg_parse("group", 0)
    var pieces = arg_parse("pieces", 1)
    var nelems = arg_parse("nelems", 5376)
    var iters = arg_parse("iters", 2000)
    var inner = arg_parse("inner", 1)
    var warmup = arg_parse("warmup", 3)
    var progress_every = arg_parse("progress_every", 100)
    var experiment = arg_parse("experiment", String("adhoc"))

    var available = DeviceContext.number_of_devices(api="qaic")
    if available < n_pes:
        # A nonzero exit, so a scripted sweep cannot count a run that never
        # happened as a pass.
        raise Error(
            "--n_pes ", n_pes, " needs ", n_pes, " devices, found ", available
        )

    if variant == "launch":
        # The mesh kernel with zero inner exchanges: it reads its header and
        # returns, so what the sample contains is the blocking
        # `executeJitFunction` round trip and nothing else. This is the floor to
        # subtract before crediting or blaming any comms number.
        _run_mesh(
            n_pes,
            nelems,
            iters,
            0,
            MESH_SUM_NONE,
            warmup,
            progress_every,
            experiment,
        )
        return
    if (
        variant == "mesh"
        or variant == "mesh_reduce"
        or variant == "mesh_reduce_hvx"
    ):
        var sum_impl = MESH_SUM_NONE
        if variant == "mesh_reduce":
            sum_impl = MESH_SUM_SCALAR
        elif variant == "mesh_reduce_hvx":
            sum_impl = MESH_SUM_HVX
        _run_mesh(
            n_pes,
            nelems,
            iters,
            inner,
            sum_impl,
            warmup,
            progress_every,
            experiment,
        )
        return
    if variant == "qccl":
        _run_qccl(
            n_pes, nelems, iters, inner, warmup, progress_every, experiment
        )
        return
    var hier = 1 if variant == "hier" else 2 if variant == "hier_full" else 0
    if (
        variant == "2stage_pipe"
        or variant == "2stage_put_pipe"
        or variant == "2stage_check"
        or variant == "2stage_ab"
    ) and not (pieces == 1 or pieces == 2 or pieces == 4 or pieces == 8):
        raise Error("--pieces must be 1, 2, 4 or 8, got ", pieces)
    var push = variant == "2stage_put" or variant == "2stage_put_pipe"
    var pipe = (
        pieces if variant == "2stage_pipe"
        or variant == "2stage_put_pipe" else 0
    )
    var two_stage = variant == "2stage" or pipe > 0 or push or hier != 0
    if variant == "2stage_ab":
        comptime for n in range(2, _QSHMEM_AR_MAX_RANKS + 1):
            if n_pes == n:
                _run_2stage_ab[n](nelems, iters, inner, warmup, pieces)
                return
        raise Error("--n_pes ", n_pes, " is outside the rank cap")
    if variant == "2stage_check":
        comptime for n in range(2, _QSHMEM_AR_MAX_RANKS + 1):
            if n_pes == n:
                _check_2stage_pipe[n](pieces)
                return
        raise Error("--n_pes ", n_pes, " is outside the rank cap")
    if variant == "1stage" or two_stage:
        variant = String("butterfly")

    if variant != "butterfly":
        print(
            "Unsupported --variant",
            variant,
            (
                "-- expected butterfly, mesh, mesh_reduce, mesh_reduce_hvx,"
                " hier, hier_full, 2stage_pipe, 2stage_check, 2stage_ab, qccl,"
                " or launch"
            ),
        )
        return

    if not two_stage and nelems > QSHMEM_ALLREDUCE_MAX_ELEMS:
        print(
            "nelems",
            nelems,
            "exceeds QSHMEM_ALLREDUCE_MAX_ELEMS",
            QSHMEM_ALLREDUCE_MAX_ELEMS,
            "-- the butterfly does not serve payloads this large",
        )
        return

    # `num_devices` is a comptime parameter for the butterfly (it sizes the
    # pointer/count arrays the kernel launch marshals), so the runtime `--n_pes`
    # selects among instantiations rather than being threaded through as a value.
    # One instantiation per rank count up to the library's rank cap.
    if group_arg != 0 and (hier == 0 or n_pes < 16):
        print(
            "--group applies to the hier and hier_full variants at --n_pes 16"
            " and above"
        )
        return

    comptime for n in range(2, _QSHMEM_AR_MAX_RANKS + 1):
        if n_pes == n:
            _run_butterfly[n](
                nelems,
                iters,
                warmup,
                progress_every,
                experiment,
                two_stage,
                hier,
                group_arg,
                pipe,
                push,
            )
            return
    # Past one rank set only the two-level variants run, at each count the
    # target can split into two levels.
    comptime for i in range(len(_HIER_BENCH_RANKS)):
        comptime n = _HIER_BENCH_RANKS[i]
        comptime if _hier_group_size(n, mode=0) >= 2:
            if n_pes == n:
                if hier == 0:
                    print("--n_pes", n, "runs only the hier variants")
                    return
                _run_butterfly[n](
                    nelems,
                    iters,
                    warmup,
                    progress_every,
                    experiment,
                    two_stage,
                    hier,
                    group_arg,
                )
                return
    print(
        "Unsupported --n_pes",
        n_pes,
        "-- expected 2 to",
        _QSHMEM_AR_MAX_RANKS,
        "(or 24, 32, 48, 64 or 72 for the hier variants)",
    )
