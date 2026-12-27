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
"""Explicit setup of the qshmem groups that the collectives use.

A qshmem group's communicator and regions come from collective calls
(`comm_init`, `malloc`) that every rank must make at once, on its own thread.
`qshmem_setup` makes those calls for every group a set of devices needs, from
one fan-out, before any model graph runs. The collectives then find their
group ready, so a per-device op or a graph blob never has to build one.
"""

import extensibility
from extensibility import Input, Output, Tensor, TensorTuple, TileTensorable
from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)
from max.gpu.host import DeviceContextArray

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qshmem import qshmem_enabled
from qaic_max.target import npu_thread_idx

from ._device import DRAGONFLY
from .allreduce import FORCE_QCCL_ALLREDUCE
from .qccl_comms import (
    _HIER_MAX_GROUP,
    _check_collective_group,
    _collective_group_base,
    _collective_group_stride,
    _group_ctxs,
    _hier_forced,
    _hier_group_size,
    _launch_per_rank,
)
from .qshmem_allreduce import (
    QshmemEpConfig,
    _AR_DATA_BUF_BYTES,
    _AR_SIGNAL_BUF_BYTES,
    _AR_TCM_BUF_BYTES,
    _ar_require_pow2,
    _ar_require_ranks,
    _ep_write_rank,
    _qshmem_check_not_retired,
    _qshmem_ep_require,
    _qshmem_ready_set,
    _qshmem_set_for_rank,
)


def _qshmem_setup_group[
    num_devices: Int
](dev_ctxs: DeviceContextArray, ep_cfg: Optional[QshmemEpConfig]) raises:
    """Builds the group of `dev_ctxs`, or checks the one that exists."""
    _ar_require_ranks["qshmem_setup"](num_devices)
    if case .some(cfg) = ep_cfg:
        _ar_require_pow2["qshmem_setup"](num_devices)
        cfg.validate(num_devices)
    var stride = _collective_group_stride[num_devices](dev_ctxs)
    # The EP/SP collectives look up only a contiguous group.
    if Bool(ep_cfg) and stride != 1:
        raise Error(
            (
                "qshmem_setup: the EP/SP regions need contiguous devices, but"
                " these are "
            ),
            stride,
            " apart",
        )

    @inline(.always)
    def launch[index: Int]() raises {imm dev_ctxs, imm ep_cfg, imm stride}:
        var set = _qshmem_set_for_rank(
            dev_ctxs[index],
            UInt32(index),
            UInt32(num_devices),
            ep_cfg,
            stride,
        )
        if case .some(cfg) = ep_cfg:
            _qshmem_ep_require(set, cfg, UInt32(num_devices))

    _launch_per_rank[num_devices, strided=True](
        launch, dev_ctxs, "qshmem_setup"
    )


def _qshmem_setup_hier[
    num_devices: Int, //, group: Int
](dev_ctxs: DeviceContextArray[num_devices, _]) raises:
    """Builds the groups of the two-level collectives: each contiguous run of
    `group` ranks, then the ranks at each position across the runs."""
    comptime n_groups = num_devices // group
    comptime for g in range(n_groups):
        var ctxs = Array[type_of(dev_ctxs[0]), group](fill=dev_ctxs[0])
        comptime for i in range(group):
            ctxs[i] = dev_ctxs[g * group + i]
        _qshmem_setup_group[group](
            DeviceContextArray[group, type_of(dev_ctxs).target](ctxs^), None
        )
    comptime for l in range(group):
        var ctxs = Array[type_of(dev_ctxs[0]), n_groups](fill=dev_ctxs[0])
        comptime for j in range(n_groups):
            ctxs[j] = dev_ctxs[j * group + l]
        _qshmem_setup_group[n_groups](
            DeviceContextArray[n_groups, type_of(dev_ctxs).target](ctxs^), None
        )


def qshmem_setup[
    num_devices: Int, //
](
    dev_ctxs: DeviceContextArray[num_devices, _],
    ep_cfg: Optional[QshmemEpConfig] = None,
) raises:
    """Builds every qshmem group that the collectives over `dev_ctxs` use.

    The groups follow the route `allreduce_sum` and `allgather` take: one
    group of all the ranks, or, past `_HIER_MAX_GROUP` ranks or when
    `QAIC_HIER_COLLECTIVES` asks for it, the contiguous inner groups and the
    evenly spaced outer groups of the two-level route. The one group carries
    the EP/SP regions when `ep_cfg` is given.

    A group that exists is kept as it is: nothing is allocated or zeroed
    again, since the sequence counters in its headers must never reset. So a
    second call for the same devices is safe while collectives run. A call
    for other devices builds a group of its own. Where that group shares a
    device with an earlier one at the same SIGNAL level (both contiguous or
    both evenly spaced), it takes the level over (`_qshmem_take_level`): the
    earlier group raises from then on, and a collective it is running can
    hang. Does nothing for one device, or
    without `ep_cfg` when the collectives use QCCL.

    Raises:
        If the rank count exceeds what one group or two levels hold, if
        `ep_cfg` is invalid, comes with the two-level route or with devices
        that are not contiguous, if `ep_cfg` is given and the runtime has no
        qshmem, or if the group exists without EP/SP regions that fit
        `ep_cfg`.
    """
    comptime if num_devices < 2:
        return
    if not qshmem_enabled(dev_ctxs[0]):
        if Bool(ep_cfg):
            raise Error(
                "qshmem_setup: the EP/SP collectives need qshmem, which this"
                " runtime lacks"
            )
        return
    # The EP/SP collectives use qshmem whichever library the all-reduce uses.
    comptime if FORCE_QCCL_ALLREDUCE:
        if not Bool(ep_cfg):
            return
    comptime group = _hier_group_size(num_devices, mode=0)
    comptime few_groups = _hier_group_size(num_devices, mode=1)
    comptime many_groups = _hier_group_size(num_devices, mode=2)
    var forced = 0
    comptime if num_devices <= _HIER_MAX_GROUP and few_groups >= 2:
        forced = _hier_forced()
    comptime two_level = num_devices > _HIER_MAX_GROUP
    if (two_level or forced != 0) and Bool(ep_cfg):
        raise Error(
            "qshmem_setup: the EP/SP regions need one group of all ",
            num_devices,
            " ranks, but the collectives take the two-level route",
        )
    comptime if two_level:
        comptime if group < 2:
            raise Error(
                "qshmem_setup over ",
                num_devices,
                " ranks needs a group size of at most ",
                _HIER_MAX_GROUP,
                " that divides the rank count into at most as many groups",
            )
        else:
            _qshmem_setup_hier[group](dev_ctxs)
        return
    comptime if few_groups >= 2:
        if forced == 1:
            _qshmem_setup_hier[few_groups](dev_ctxs)
            return
        if forced == 2:
            _qshmem_setup_hier[many_groups](dev_ctxs)
            return
    _qshmem_setup_group[num_devices](dev_ctxs, ep_cfg)


# Multi-device, because every rank must make the collective allocations in one
# fan-out. Run it once, from a one-off graph, before any model graph. It takes
# one input per device even though it reads only their placement: the graph
# compiler treats an op with no inputs as a constant, runs it at model init and
# serves its results from a cache. Its `my_rank` results must reach a graph
# output: the op declares no memory effects, so the compiler may delete it when
# they go unused.
@extensibility.register("distributed.dragonfly.collectives.setup", DRAGONFLY)
struct DragonflyCollectivesSetup:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        //,
        hidden_size: Int = 0,
        top_k: Int = 0,
        n_experts: Int = 0,
        max_tokens_per_rank: Int = 0,
        ep_rows: Int = 0,
        group_size: Int = 0,
    ](
        my_rank: TensorTuple[*Outs],
        placement: TensorTuple[*Ins],
        dev_ctxs: DeviceContextArray,
    ) raises:
        """Builds the qshmem groups of the collectives over every device
        (`qshmem_setup`).

        Parameters:
            Outs: The `my_rank` tensor types.
            Ins: The `placement` tensor types.
            hidden_size: The EP/SP row width, or 0 for no EP/SP regions.
            top_k: Experts per token.
            n_experts: Experts across every rank.
            max_tokens_per_rank: Tokens one rank holds at most.
            ep_rows: Rows per rank the `ep_data` areas hold; 0 means
                `max_tokens_per_rank`.
            group_size: Devices per independent group of contiguous ranks,
                each set up as its own collectives' devices; 0 or the device
                count sets up one set over every device.

        Args:
            my_rank: One `int32[1]` per device, set to that device's rank in
                its group.
                `my_rank[i]` must live on `placement[i]`'s device: devices
                share pointer bases, so a mismatch silently writes another
                device's buffer.
            placement: One `int32` tensor per device, in rank order, from
                a graph input; only where it lives is read.
            dev_ctxs: The participating devices, in rank order.
        """
        comptime for i in range(len(Outs)):
            comptime assert (
                Outs[i].dtype == DType.int32
            ), "unexpected my_rank dtype"
            comptime assert Outs[i].rank == 1, "unexpected my_rank rank"
        comptime for i in range(len(Ins)):
            comptime assert (
                Ins[i].dtype == DType.int32
            ), "unexpected placement dtype"
            comptime assert Ins[i].rank == 1, "unexpected placement rank"
        comptime if not dev_ctxs.target.is_accelerator():
            raise Error(
                "distributed.dragonfly.collectives.setup: unsupported target ",
                dev_ctxs.target.device_kind_label(),
            )
        comptime num_devices = len(Outs)
        comptime assert len(Ins) == num_devices, (
            "distributed.dragonfly.collectives.setup: one placement input per"
            " my_rank output"
        )
        comptime assert 0 <= group_size <= num_devices, (
            "distributed.dragonfly.collectives.setup: group_size must be 0 or"
            " at most the device count"
        )
        comptime assert dev_ctxs.length == num_devices, (
            "distributed.dragonfly.collectives.setup: placement inputs must be"
            " on distinct devices"
        )
        comptime for i in range(num_devices):
            if Int(my_rank[i].shape().product()) < 1:
                raise Error(
                    "distributed.dragonfly.collectives.setup: each my_rank"
                    " output needs 1 element"
                )
        var ep_cfg: Optional[QshmemEpConfig] = None
        comptime if hidden_size > 0:
            ep_cfg = QshmemEpConfig(
                hidden_size, top_k, n_experts, max_tokens_per_rank, ep_rows
            )
        comptime grouped = 0 < group_size < num_devices
        comptime if grouped:
            comptime assert group_size >= 2 and num_devices % group_size == 0, (
                "distributed.dragonfly.collectives.setup: group_size must be"
                " at least 2 and divide the device count"
            )
            comptime for g in range(num_devices // group_size):
                qshmem_setup(_group_ctxs[group_size, g](dev_ctxs), ep_cfg)
        else:
            qshmem_setup(dev_ctxs, ep_cfg)
        # On each device's queue, so the write is ordered with the graph.
        comptime for i in range(num_devices):
            comptime assert conforms_to(type_of(my_rank[i]), TileTensorable)
            _ep_write_rank(
                my_rank[i]
                .to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                i % group_size if grouped else i,
                dev_ctxs[i],
            )


comptime _REGION_WORDS = 6
"""Words in one device's `distributed.dragonfly.qshmem.regions` output:
DATA, SIGNAL and TCM, each an address and a size in bytes."""


def _write_regions_kernel(
    words: Pointer[Int64, MutUnsafeAnyOrigin],
    data: Int64,
    data_bytes: Int64,
    signal: Int64,
    signal_bytes: Int64,
    tcm: Int64,
    tcm_bytes: Int64,
):
    if Int(npu_thread_idx()) == 0:
        words.unsafe_offset(0)[] = data
        words.unsafe_offset(1)[] = data_bytes
        words.unsafe_offset(2)[] = signal
        words.unsafe_offset(3)[] = signal_bytes
        words.unsafe_offset(4)[] = tcm
        words.unsafe_offset(5)[] = tcm_bytes


def _setup_builds_flat_group[
    num_devices: Int
](dev_ctxs: DeviceContextArray) raises -> Bool:
    """Whether `qshmem_setup` without EP regions builds one flat qshmem group
    of the contiguous `dev_ctxs`, the only group whose regions a graph reads.

    Must match the routes `qshmem_setup` takes.
    """
    if not qshmem_enabled(dev_ctxs[0]):
        return False
    comptime if FORCE_QCCL_ALLREDUCE or num_devices > _HIER_MAX_GROUP:
        return False
    comptime if _hier_group_size(num_devices, mode=1) >= 2:
        if _hier_forced() != 0:
            return False
    return _collective_group_stride[num_devices](dev_ctxs) == 1


# Multi-device for the same reasons as the setup op: one placement input per
# device keeps it out of model init, and its results must reach a graph output.
@extensibility.register("distributed.dragonfly.qshmem.regions", DRAGONFLY)
struct DragonflyQshmemRegions:
    """Returns each rank's DATA, SIGNAL and TCM regions of the process-wide
    qshmem group over every device, for a model to pass as graph inputs to an
    op that reads them, such as `dragonfly.allreduce.sum`.

    Run it after `distributed.dragonfly.collectives.setup`, with the setup's
    `my_rank` outputs as its `placement` inputs so the data dependency orders
    the two. It builds and resets nothing. The regions are the group's own, so
    an op that reads them shares the group's call counters with the host
    collectives.

    Where setup builds no flat group of these contiguous devices, because
    the collectives route through QCCL or take the two-level route or the
    devices are spaced, it writes zeros for every word. Those collectives
    still work, setting themselves up when they first run; only an op that
    reads the regions can't run.

    The group is hidden process-global state: setup stores it in a runtime
    global keyed by the group's size and first device, and this op and every
    later graph's collectives find it by that key. Nothing in a graph's
    signature says it depends on that state, so a graph that runs before
    setup fails at run time.

    TODO(DRIV-814): Own the group in the driver plugin, so its lifetime and
    lookup are explicit.
    TODO(GEX-4723): Supply the regions from compiler-managed collective
    state, which replaces this op and the startup graph that runs it.
    """

    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        //,
    ](
        regions: TensorTuple[*Outs],
        placement: TensorTuple[*Ins],
        dev_ctxs: DeviceContextArray,
    ) raises:
        """Writes each rank's regions.

        Parameters:
            Outs: The `regions` tensor types.
            Ins: The `placement` tensor types.

        Args:
            regions: One `int64[6]` per device, set to that rank's DATA,
                SIGNAL and TCM address and size in bytes, in that order, or
                to zeros when setup builds no flat group of these devices.
                `regions[i]` must live on `placement[i]`'s device.
            placement: One tensor per device, in rank order; only where it
                lives is read.
            dev_ctxs: The participating devices, in rank order.

        Raises:
            If the devices are not evenly spaced, if setup should have built
            their flat group but didn't run, or if a later group took over
            its SIGNAL level.
        """
        comptime assert HAL_DEVICE_CONTEXT, (
            "distributed.dragonfly.qshmem.regions: qshmem regions are named by"
            " address only under the HAL"
        )
        comptime num_devices = len(Outs)
        comptime assert len(Ins) == num_devices, (
            "distributed.dragonfly.qshmem.regions: one placement input per"
            " regions output"
        )
        comptime assert dev_ctxs.length == num_devices, (
            "distributed.dragonfly.qshmem.regions: placement inputs must be on"
            " distinct devices"
        )
        comptime assert num_devices >= 2, "a qshmem group needs two ranks"
        comptime for i in range(num_devices):
            comptime assert (
                Outs[i].dtype == DType.int64
            ), "unexpected regions dtype"
            if Int(regions[i].shape().product()) < _REGION_WORDS:
                raise Error(
                    (
                        "distributed.dragonfly.qshmem.regions: each regions"
                        " output needs "
                    ),
                    _REGION_WORDS,
                    " elements",
                )

        _check_collective_group[num_devices, strided=True](
            dev_ctxs, "distributed.dragonfly.qshmem.regions"
        )
        var has_group = _setup_builds_flat_group[num_devices](dev_ctxs)
        comptime for i in range(num_devices):
            var ctx = dev_ctxs[i]
            comptime assert conforms_to(type_of(regions[i]), TileTensorable)
            var words = (
                regions[i]
                .to_tile_tensor[DType.int64]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            # On the device's queue, so the write is ordered with the graph.
            var compiled = ctx.compile_function[_write_regions_kernel]()
            if not has_group:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_threads=1),
                    compiled,
                    words,
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                )
                continue
            # Look the group up only: building one needs every rank at once,
            # and this op visits the ranks one after another.
            guard case .some(set) = _qshmem_ready_set(
                UInt32(num_devices), _collective_group_base(ctx, UInt32(i))
            ) else:
                raise Error(
                    (
                        "distributed.dragonfly.qshmem.regions: no flat qshmem"
                        " group of "
                    ),
                    num_devices,
                    " contiguous devices exists. Run",
                    " distributed.dragonfly.collectives.setup first",
                )
            _qshmem_check_not_retired(set)
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_threads=1),
                compiled,
                words,
                Int64(Int(set[].data_bufs[i])),
                Int64(_AR_DATA_BUF_BYTES),
                Int64(Int(set[].signal_bufs[i])),
                Int64(_AR_SIGNAL_BUF_BYTES),
                Int64(Int(set[].tcm_bufs[i])),
                Int64(_AR_TCM_BUF_BYTES),
            )
