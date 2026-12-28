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
"""Shared QCCL communicator cache + per-device fan-out for dragonfly collectives.

A QCCL communicator is collective-agnostic: the same per-rank communicators
drive `qccl_all_reduce`, `qccl_broadcast`, etc. So every distributed overlay
shares one process-global cache, keyed by the group: its rank count and the
device its rank 0 runs on, so a process can hold several groups of one size
(one per pipeline stage). A group's set is built on its first collective via a
rank-0-mints-`unique_id` + two-barrier rendezvous and reused thereafter.

`_launch_per_device` runs one task per device on its affinity worker so every
rank can rendezvous in the (blocking) QCCL collective concurrently.
`_launch_per_rank` does the same for a fan-out whose ranks rendezvous on a
group-keyed set, after checking the group's devices on the host.
"""

from std.os import getenv
from std.sys.info import CompilationTarget
from std.atomic import Atomic
from std.ffi import _get_global_or_null, c_int, external_call
from max.gpu.host import DeviceContext, DeviceContextArray
from std.memory.alloc import Layout, alloc

from std.runtime._asyncrt import StaticForkJoin
from max.runtime.asyncrt import task_id_for_device
from max.runtime.tracing import _is_range_recording, _range_begin, _range_end

from qaic_max.host.qccl import (
    QAicQcclComm,
    QAicQcclUniqueId,
    qccl_comm_init_rank,
    qccl_get_unique_id,
)
from qaic_max.host.qaic import QAicDevice

from qaic_max.target import is_aic200


comptime _QCCL_MAX_RANKS: Int = 16 if is_aic200() else 8
"""Most ranks one collective may span on the target. The qshmem cap sizes
buffers from the same number, so a build with the smaller cap keeps the
smaller sizes."""


# ===-----------------------------------------------------------------------===#
# Per-process QCCL communicator cache
# ===-----------------------------------------------------------------------===#


struct _QcclCommSet(Movable):
    """Process-global per-rank QCCL communicators for one device group.

    `arrive1`/`arrive2`/`ready` are plain `UInt32` driven through the `Atomic`
    statics (the struct lives behind a stable heap pointer, so the addresses are
    valid for atomic access). `comms[rank]` holds each rank's communicator.
    """

    var n_ranks: UInt32
    var arrive1: UInt32
    var arrive2: UInt32
    var ready: UInt32
    var unique_id: QAicQcclUniqueId
    var comms: Array[QAicQcclComm, _QCCL_MAX_RANKS]

    def __init__(out self, n_ranks: UInt32, var unique_id: QAicQcclUniqueId):
        self.n_ranks = n_ranks
        self.arrive1 = 0
        self.arrive2 = 0
        self.ready = 0
        self.unique_id = unique_id^
        self.comms = Array[QAicQcclComm, _QCCL_MAX_RANKS](uninitialized=True)


def _spin_barrier(counter: Pointer[UInt32, MutUnsafeAnyOrigin], n: UInt32):
    """Arrives at `counter`, then spins until all `n` ranks have arrived."""
    _ = Atomic[UInt32].fetch_add(counter, UInt32(1))
    while Atomic[UInt32].load(counter) < n:
        _ = external_call["sched_yield", c_int]()


def _get_or_create_set(
    name: String, rank: UInt32, n_ranks: UInt32
) raises -> Pointer[_QcclCommSet, MutUnsafeAnyOrigin]:
    """Returns the process-global comm set, creating it on rank 0 if absent."""
    if rank == 0:
        var existing = _get_global_or_null(name)
        if case .some(existing) = existing:
            return existing.unsafe_bitcast[_QcclCommSet]().unsafe_origin_cast[
                MutUnsafeAnyOrigin
            ]()
        var set = (
            alloc(Layout[_QcclCommSet](length=1))
            .unsafe_leak()
            .unsafe_origin_cast[MutUnsafeAnyOrigin]()
        )
        set.unsafe_write(_QcclCommSet(n_ranks, qccl_get_unique_id()))
        external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
            StringSpan(name), set.unsafe_bitcast[NoneType]()
        )
        return set

    # Peer ranks wait for rank 0 to publish the set.
    while True:
        var published = _get_global_or_null(name)
        if case .some(published) = published:
            return published.unsafe_bitcast[_QcclCommSet]().unsafe_origin_cast[
                MutUnsafeAnyOrigin
            ]()
        _ = external_call["sched_yield", c_int]()


comptime _QSHMEM_COMM_MAX_PES: Int = 16
"""Most PEs one qshmem communicator holds, a vendor runtime limit."""


comptime _HIER_MAX_GROUP: Int = min(_QSHMEM_COMM_MAX_PES, _QCCL_MAX_RANKS)
"""Most ranks one level of a two-level collective spans: one communicator's
worth, and no more than a rank set holds (8 on aic100)."""


def _hier_group_size(n_ranks: Int, *, mode: Int) -> Int:
    """The inner group size of a two-level collective over `n_ranks`.

    Both levels must fit `_HIER_MAX_GROUP`. Mode 0 and 1 take the largest
    divisor that fits, so the outer level is as small as it can be; mode 1
    also caps the group at half the ranks, so a rank count one communicator
    could take still splits in two. Mode 2 takes the smallest, for the most
    groups. Returns 1 when no divisor fits.
    """
    var cap = _HIER_MAX_GROUP
    if mode == 1:
        cap = min(cap, n_ranks // 2)
    var best = 1
    for size in range(2, cap + 1):
        if n_ranks % size == 0 and n_ranks // size <= _HIER_MAX_GROUP:
            if mode == 2:
                return size
            best = size
    return best


def _graph_collective_fits(n_ranks: Int) -> Bool:
    """Whether a graph collective can span `n_ranks`: one rank set, or two
    levels of qshmem communicators. Only qshmem has the two-level route, so a
    rank count past `_QCCL_MAX_RANKS` also needs qshmem at run time."""
    return n_ranks <= _QCCL_MAX_RANKS or _hier_group_size(n_ranks, mode=0) >= 2


def _group_slice[
    T: Copyable, n: Int, //, group: Int, g: Int
](a: Array[T, n]) -> Array[T, group]:
    """Returns the entries of contiguous group `g` of `group` ranks."""
    comptime assert (g + 1) * group <= n, "group g is past the ranks"
    return Array[T, group](fill_with=lambda i: a[g * group + i].copy())


def _group_ctxs[
    n: Int, target: CompilationTarget, //, group: Int, g: Int
](dev_ctxs: DeviceContextArray[n, target]) -> DeviceContextArray[group, target]:
    """Returns the device contexts of contiguous group `g` of `group` ranks."""
    return DeviceContextArray[group, target](
        _group_slice[group, g](dev_ctxs.device_contexts)
    )


def _hier_forced() -> Int:
    """The two-level route `QAIC_HIER_COLLECTIVES` asks for at rank counts one
    communicator could take, so the route can be tested on a few SoCs: 1
    splits into two groups, 2 into as many as possible, anything else
    leaves the route to rank counts that need it. Read once per process, so
    every call of a run takes the same route."""
    comptime key = "QAIC_HIER_COLLECTIVES_MODE"
    if case .some(cached) = _get_global_or_null(key):
        return cached.unsafe_bitcast[Int]()[]
    var value = getenv("QAIC_HIER_COLLECTIVES")
    var mode = 1 if value == "1" else 2 if value == "2" else 0
    var stored = alloc(Layout[Int](length=1)).unsafe_leak()
    stored.unsafe_write(mode)
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(key), stored.unsafe_bitcast[NoneType]()
    )
    return mode


def _collective_group_base(
    ctx: DeviceContext, rank: UInt32, stride: Int = 1
) raises -> Int:
    """Returns the device id of rank 0 of `ctx`'s collective group.

    A process can run several groups of one size, one per pipeline stage or
    one per level of a hierarchical collective, so the per-process
    communicator caches name the group as well as its size. A group's devices
    are evenly spaced in rank order, `stride` apart, so rank 0's device is
    this rank's device less `rank * stride`.

    Each rank derives the base on its own, so the ranks of a group that is not
    evenly spaced would disagree on it and wait forever at the rendezvous. The
    raise below only catches some of those ranks; `_check_collective_group`
    rejects such a group on the host before any rank starts.
    """
    var device_id = Int(ctx.device().id)
    var offset = Int(rank) * stride
    if stride < 1 or device_id < offset:
        raise Error(
            "collective rank ",
            rank,
            " runs on device ",
            device_id,
            " with stride ",
            stride,
            "; a group must be evenly spaced devices in rank order",
        )
    return device_id - offset


def _collective_group_key(n_ranks: UInt32, base: Int, stride: Int) -> String:
    """The suffix that names one group in a process-global cache: its size,
    rank 0's device, and the spacing when the devices are not contiguous."""
    if stride == 1:
        return String(t"{n_ranks}@{base}")
    return String(t"{n_ranks}@{base}/{stride}")


def _collective_group_stride[
    num_devices: Int
](dev_ctxs: DeviceContextArray) -> Int:
    """The device spacing of a group `_check_collective_group` accepted."""
    comptime if num_devices < 2:
        return 1
    return Int(dev_ctxs[1].device().id) - Int(dev_ctxs[0].device().id)


def _qccl_comm_for_rank(
    ctx: DeviceContext,
    jit_device: QAicDevice,
    rank: UInt32,
    n_ranks: UInt32,
) raises -> QAicQcclComm:
    """Gets this rank's QCCL communicator, building the set once per group.

    Contiguous groups only: QCCL is the fallback for runtimes without qshmem,
    which have no two-level collectives."""
    var base = _collective_group_base(ctx, rank)
    var name = "QCCL_COMMS_" + _collective_group_key(n_ranks, base, 1)

    # Fast path: the set is already fully initialized.
    var existing = _get_global_or_null(name)
    if case .some(existing) = existing:
        var s = existing.unsafe_bitcast[_QcclCommSet]().unsafe_origin_cast[
            MutUnsafeAnyOrigin
        ]()
        if Atomic[UInt32].load(Pointer(to=s[].ready)) == 1:
            return s[].comms[Int(rank)]

    # Initialization cohort: barrier, init this rank, barrier, publish ready.
    var set = _get_or_create_set(name, rank, n_ranks)
    _spin_barrier(Pointer(to=set[].arrive1), n_ranks)
    var comm = qccl_comm_init_rank(jit_device, set[].unique_id, rank, n_ranks)
    set[].comms[Int(rank)] = comm
    _spin_barrier(Pointer(to=set[].arrive2), n_ranks)
    Atomic[UInt32].store(Pointer(to=set[].ready), UInt32(1))
    return comm


# ===-----------------------------------------------------------------------===#
# Per-device fan-out (device-affinity workers; mirrors the builtin helper)
# ===-----------------------------------------------------------------------===#


def _check_collective_group[
    num_devices: Int, strided: Bool = False
](dev_ctxs: DeviceContextArray, op: StaticString) raises:
    """Raises unless the group's devices are evenly spaced in rank order.

    The group-keyed caches name a group by the device its rank 0 runs on and
    the spacing, from which each rank derives rank 0's device on its own
    (`_collective_group_base`). A group that is not evenly spaced would leave
    its ranks waiting on different sets, so it is refused here, before any
    rank enters a rendezvous.

    Only a caller that passes the group's stride to every set lookup can take
    a spaced group, so the others (`strided` off) still require a contiguous
    run.
    """
    var first = Int(dev_ctxs[0].device().id)
    var stride = _collective_group_stride[num_devices](dev_ctxs)
    comptime for i in range(1, num_devices):
        if (
            stride < 1
            or (not strided and stride != 1)
            or Int(dev_ctxs[i].device().id) != first + i * stride
        ):
            var ids = String()
            comptime for j in range(num_devices):
                if j:
                    ids += ","
                ids += String(Int(dev_ctxs[j].device().id))
            var rule: StaticString = "a contiguous run"
            if strided:
                rule = "evenly spaced"
            raise Error(
                op,
                ": the collective group's devices [",
                ids,
                "] must be ",
                rule,
                " in rank order",
            )


@inline(.always)
def _launch_per_rank[
    num_devices: Int,
    F: def[Int]() raises -> None,
    strided: Bool = False,
](func: F, dev_ctxs: DeviceContextArray, op: StaticString) raises:
    """`_launch_per_device` for a fan-out whose ranks rendezvous on a
    group-keyed set: checks the group first, so a bad one raises instead of
    leaving ranks waiting for peers that use another set. `strided` allows
    evenly spaced groups, for callers that key their sets by the stride."""
    _check_collective_group[num_devices, strided](dev_ctxs, op)
    _launch_per_device[num_devices](func, dev_ctxs, op)


@inline(.always)
def _launch_per_device[
    num_devices: Int,
    F: def[Int]() raises -> None,
](func: F, dev_ctxs: DeviceContextArray, op: StaticString) raises:
    """Runs `func[i]()` for each device concurrently on its affinity worker.

    The op's own profiler range is open only on the dispatching thread, so
    each task opens a range named `op` on its worker. The kernels it launches
    are then attributed to the collective rather than to a runtime range.
    """
    var errors = Array[Optional[Error], num_devices](fill=Optional[Error]())

    @inline(.always)
    def lane[index: Int]() {mut errors, imm}:
        var range_opened = _is_range_recording()
        if range_opened:
            _range_begin(op, 0)
        try:
            func[index]()
        except e:
            errors[index] = e^
        if range_opened:
            _range_end()

    # Resolved first so that a raise cannot leave started lanes unwaited.
    var worker_ids = Array[Int, num_devices](fill=-1)
    comptime for i in range(num_devices):
        worker_ids[i] = task_id_for_device(Int(dev_ctxs[i].device().id))

    var group = StaticForkJoin[num_devices](lane)
    comptime for i in range(num_devices):
        group.start[i](desired_worker_id=worker_ids[i])
    group.wait()

    comptime for i in range(num_devices):
        if errors[i]:
            raise errors[i].take()
