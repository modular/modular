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
"""Dragonfly `mo.distributed.allgather` and `mo.distributed.allgather.concat`.

`ops.allgather` stages `mo.distributed.allgather.concat` when a target
registers it, so on QAIC every device receives one concatenated tensor. With
qshmem, `qshmem_allgather_concat` writes it in one kernel that takes a single
output argument, so the kernel's arguments no longer grow with the rank
count; without qshmem, each row runs as a discrete allgather into views of
the output. The rest of this docstring
describes the discrete `mo.distributed.allgather`, kept for direct users.

The builtin allgather lowers to a GPU peer-to-peer Signal kernel that doesn't
run on QAIC. Registering the same op name here makes the overlay win for the
QAIC target (user packages override builtins) and routes each rank through
`qccl_all_gather_discrete`.

The op hands us `num_devices` input tensors and `num_devices * num_devices`
output tensors (device `i` owns `outputs[i*num_devices + r]`, holding rank `r`'s
contribution) plus a `DeviceContextArray`. That per-rank-into-its-own-buffer
layout is why we use the discrete `qccl_all_gather_discrete` rather than the
contiguous `qccl_all_gather`. `_launch_per_device` runs one task per device on
its affinity worker so every rank can rendezvous in the (blocking) QCCL
collective concurrently; the communicator comes from the shared per-process
cache in `qccl_comms`.

The op's `signal_buffers` operand is GPU-P2P scratch QCCL doesn't use; we accept
and ignore it, fencing completion with a JIT semaphore instead.
"""

import extensibility
from max.gpu.host import DeviceBuffer, DeviceContextArray
from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)
from std.sys.info import size_of

from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
)

from qaic_max.host.qshmem import qshmem_enabled
from qaic_max.host.qccl import (
    QAIC_SEM_CHK_GE,
    QAIC_SEM_OP_INC,
    QCCL_DTYPE_BFLOAT16,
    QCCL_DTYPE_FLOAT16,
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWait,
    QAicSemaphoreWaitList,
    qaic_collective_stream,
    qaic_jit_semaphore_create,
    qaic_jit_semaphore_free,
    qaic_jit_semaphore_wait,
    qaic_main_stream_completion,
    qaic_register_collective_wait,
    qccl_all_gather_discrete,
)
from qaic_max.host.qaic import (
    QAicBuf,
    qaic_async_host_copies,
    qaic_create_jit_stream,
    qaic_get_jit_buffer,
    qaic_get_jit_device,
    qaic_release_jit_stream,
)

from ._device import DRAGONFLY
from .hal_collectives import hal_allgather
from .qccl_comms import (
    _QCCL_MAX_RANKS,
    _HIER_MAX_GROUP,
    _graph_collective_fits,
    _group_ctxs,
    _group_slice,
    _hier_forced,
    _hier_group_size,
    _launch_per_device,
    _launch_per_rank,
    _qccl_comm_for_rank,
)

from .qshmem_allreduce import (
    qshmem_allgather,
    qshmem_allgather_concat,
    qshmem_allgather_concat_strided,
)
from .utils import memcopy


# ===-----------------------------------------------------------------------===#
# Registration
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.distributed.allgather", DRAGONFLY)
struct DistributedAllGather:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        //,
        _trace_name: StaticString,
    ](
        outputs: TensorTuple[*Outs],
        inputs: TensorTuple[*Ins],
        signal_buffers: TensorTuple[*Sigs],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """All-gather each rank's input into every rank's outputs via QCCL.

        Args:
            outputs: `num_devices * num_devices` output tensors; device `i`'s
                gathered copies are `outputs[i*num_devices + r]` for rank `r`.
            inputs: Per-device input tensors to gather.
            signal_buffers: GPU-P2P scratch (unused on QAIC; QCCL has its own
                JIT semaphores).
            dev_ctxs_input: Device contexts for the participating devices.
        """
        comptime dtype = Outs[0].dtype
        comptime rank = Outs[0].rank
        comptime for i in range(len(Outs)):
            comptime assert Outs[i].dtype == dtype, "unexpected outputs dtype"
            comptime assert Outs[i].rank == rank, "unexpected outputs rank"
        comptime for i in range(len(Ins)):
            comptime assert Ins[i].dtype == dtype, "unexpected inputs dtype"
            comptime assert Ins[i].rank == rank, "unexpected inputs rank"
        comptime for i in range(len(Sigs)):
            comptime assert (
                Sigs[i].dtype == DType.uint8
            ), "unexpected signal_buffers dtype"
            comptime assert Sigs[i].rank == 1, "unexpected signal_buffers rank"
        comptime num_devices = len(Ins)
        comptime assert _graph_collective_fits(num_devices), (
            "mo.distributed.allgather on QAIC: at most 8 ranks on aic100 and"
            " 16 on aic200, or a rank count that splits into two levels of at"
            " most that many"
        )
        comptime assert len(Outs) == num_devices * num_devices, (
            "mo.distributed.allgather on QAIC: expected num_devices *"
            " num_devices outputs (one gathered copy per rank, per device)"
        )
        comptime assert dtype == .float16 or dtype == .bfloat16, (
            "mo.distributed.allgather on QAIC: only float16/bfloat16 are"
            " supported (qccl FLOAT32 bricks the device)"
        )
        # Every path below moves one count from every rank. Only the concat
        # form pads inputs of different lengths.
        comptime for i in range(1, num_devices):
            if Int(inputs[i].shape().product()) != Int(
                inputs[0].shape().product()
            ):
                raise Error(
                    "mo.distributed.allgather on QAIC: every input must have"
                    " the same number of elements"
                )
        # An empty buffer has no device memory for the copies to use.
        if Int(inputs[0].shape().product()) == 0:
            return
        comptime if num_devices == 1:
            # Single-rank all-gather is identity: copy input -> output.
            comptime assert conforms_to(type_of(inputs[0]), TileTensorable)
            comptime assert conforms_to(type_of(outputs[0]), TileTensorable)
            memcopy(
                inputs[0]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                outputs[0]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                Int(inputs[0].shape().product()),
                dev_ctxs_input[0],
            )
            return

        # The device-side qshmem allgather (same protocol family as the
        # qshmem allreduce paths, see `qshmem_allreduce.mojo`) chunks payloads
        # past its slot capacity internally. It runs when the loaded runtime
        # library carries the qshmem entry points (overlay builds only; stock
        # SDKs stay on QCCL, and the two stacks never mix because a QCCL call
        # after any qshmem call wedges the device).
        if qshmem_enabled(dev_ctxs_input[0]):
            comptime QsPtr = MutPointer[NoneType, MutAnyOrigin]

            def make_qs_in[i: Int]() {imm inputs} -> QsPtr:
                comptime assert conforms_to(type_of(inputs[i]), TileTensorable)
                return (
                    inputs[i]
                    .to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[NoneType]()
                )

            def make_qs_out[i: Int]() {imm outputs} -> QsPtr:
                comptime assert conforms_to(type_of(outputs[i]), TileTensorable)
                return (
                    outputs[i]
                    .to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[NoneType]()
                )

            var qs_in = Array[QsPtr, num_devices](fill_with_unrolled=make_qs_in)
            var qs_counts = Array[Int, num_devices](
                fill_with_unrolled=lambda [i](): Int(
                    inputs[i].shape().product()
                )
            )
            var qs_out = Array[QsPtr, num_devices * num_devices](
                fill_with_unrolled=make_qs_out
            )
            # One qshmem communicator holds at most `_HIER_MAX_GROUP` ranks, so
            # a larger group gathers in two levels; `_hier_forced` takes that
            # route at smaller rank counts too, for testing.
            comptime group = _hier_group_size(num_devices, mode=0)
            comptime few_groups = _hier_group_size(num_devices, mode=1)
            comptime many_groups = _hier_group_size(num_devices, mode=2)
            comptime if num_devices > _HIER_MAX_GROUP:
                comptime if group < 2:
                    raise Error(
                        "qshmem allgather over ",
                        num_devices,
                        " ranks needs a group size of at most ",
                        _HIER_MAX_GROUP,
                        (
                            " that divides the rank count into at most as many"
                            " groups"
                        ),
                    )
                else:
                    _qshmem_allgather_hier[dtype, group](
                        qs_in, qs_out, qs_counts, dev_ctxs_input
                    )
                    return
            comptime if few_groups >= 2:
                var forced = _hier_forced()
                if forced == 1:
                    _qshmem_allgather_hier[dtype, few_groups](
                        qs_in, qs_out, qs_counts, dev_ctxs_input
                    )
                    return
                if forced == 2:
                    _qshmem_allgather_hier[dtype, many_groups](
                        qs_in, qs_out, qs_counts, dev_ctxs_input
                    )
                    return
            qshmem_allgather[dtype](qs_in, qs_out, qs_counts, dev_ctxs_input)
            return

        # Marshal raw pointers + per-rank element counts so the per-device
        # closure captures plain arrays rather than the variadic tensor packs.
        # `out_ptrs` is flattened device-major: device `i`'s destination for
        # rank `r` lives at `out_ptrs[i * num_devices + r]`.
        comptime RawPtr = Pointer[NoneType, MutUnsafeAnyOrigin]

        def make_in_ptr[i: Int]() {imm inputs} -> RawPtr:
            comptime assert conforms_to(type_of(inputs[i]), TileTensorable)
            return (
                inputs[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
            )

        def make_out_ptr[i: Int]() {imm outputs} -> RawPtr:
            comptime assert conforms_to(type_of(outputs[i]), TileTensorable)
            return (
                outputs[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
            )

        var in_ptrs = Array[RawPtr, num_devices](fill_with_unrolled=make_in_ptr)
        var counts = Array[Int, num_devices](
            fill_with_unrolled=lambda [i](): Int(inputs[i].shape().product())
        )
        var out_ptrs = Array[RawPtr, num_devices * num_devices](
            fill_with_unrolled=make_out_ptr
        )

        _allgather_discrete[dtype](in_ptrs, out_ptrs, counts, dev_ctxs_input)


@extensibility.register("mo.distributed.allgather.concat", DRAGONFLY)
struct DistributedAllGatherConcat:
    """Gathers every rank's input into one concatenated tensor per device.

    `ops.allgather` stages this op when the target registers it, instead of
    `mo.distributed.allgather` plus a per-device `concat`. With qshmem the
    kernel writes the concatenation itself through one output argument instead
    of one per rank; without qshmem each row runs as a discrete allgather into
    views of the output. Past `_HIER_MAX_GROUP` ranks (16, or 8 on aic100),
    or when `QAIC_HIER_COLLECTIVES` forces it (`_hier_forced`), the qshmem path
    gathers in two levels, see `_qshmem_allgather_concat_hier`.
    """

    @staticmethod
    @__allow_legacy_any_origin_fields
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        //,
        _trace_name: StaticString,
        axis: Int = -1,
        group_size: Int = 0,
    ](
        outputs: TensorTuple[*Outs],
        inputs: TensorTuple[*Ins],
        signal_buffers: TensorTuple[*Sigs],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """Gathers `inputs` along `axis` into every device's output.

        Parameters:
            Outs: The types of `outputs` (inferred).
            Ins: The types of `inputs` (inferred).
            Sigs: The types of `signal_buffers` (inferred).
            _trace_name: The trace name, unused.
            axis: The axis the inputs are concatenated along; may be negative.
            group_size: Devices per independent group of contiguous ranks; 0
                or the device count gathers over every device.

        Args:
            outputs: One concatenation per device.
            inputs: One input per device, all the same shape within a group.
                A gather over every device also takes inputs of different
                lengths along axis 0.
            signal_buffers: GPU-P2P scratch, unused on QAIC.
            dev_ctxs_input: Device contexts for the participating devices.
        """
        comptime num_devices = len(Ins)
        comptime dtype = Ins[0].dtype
        comptime rank = Ins[0].rank
        comptime assert len(Outs) == num_devices, (
            "mo.distributed.allgather.concat on QAIC: expected one output per"
            " input"
        )
        comptime for i in range(num_devices):
            comptime assert (
                Ins[i].dtype == dtype and Outs[i].dtype == dtype
            ), "an allgather takes one dtype on every device"
            comptime assert (
                Ins[i].rank == rank and Outs[i].rank == rank
            ), "an allgather takes one rank on every device"
        comptime assert 0 <= group_size <= num_devices, (
            "mo.distributed.allgather.concat on QAIC: group_size must be 0 or"
            " at most the device count"
        )
        comptime grouped = 0 < group_size < num_devices
        comptime ranks = group_size if grouped else num_devices
        comptime assert not grouped or (
            group_size >= 2
            and num_devices % group_size == 0
            and group_size <= _HIER_MAX_GROUP
        ), (
            "mo.distributed.allgather.concat on QAIC: group_size must be at"
            " least 2, divide the device count and fit one communicator"
        )
        comptime assert _graph_collective_fits(num_devices), (
            "mo.distributed.allgather.concat on QAIC: at most 8 ranks on"
            " aic100 and 16 on aic200, or a rank count that splits into two"
            " levels of at most that many"
        )
        comptime assert dtype == .float16 or dtype == .bfloat16, (
            "mo.distributed.allgather.concat on QAIC: only float16/bfloat16"
            " are supported (qccl FLOAT32 bricks the device)"
        )
        comptime gather_axis = axis + rank if axis < 0 else axis
        comptime assert (
            0 <= gather_axis and gather_axis < rank
        ), "mo.distributed.allgather.concat on QAIC: axis out of range"

        # The tensors are device memory that the graph keeps allocated for
        # the whole call, so the gather holds untracked pointers into them.
        def make_in_ptr[i: Int]() {imm inputs} -> _InPtr:
            comptime assert conforms_to(type_of(inputs[i]), TileTensorable)
            return (
                inputs[i]
                .to_tile_tensor[dtype]()
                .unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                .unsafe_bitcast[NoneType]()
            )

        def make_out_ptr[i: Int]() {imm outputs} -> _OutPtr:
            comptime assert conforms_to(type_of(outputs[i]), TileTensorable)
            return (
                outputs[i]
                .to_tile_tensor[dtype]()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                .unsafe_bitcast[NoneType]()
            )

        var in_ptrs = Array[_InPtr, num_devices](fill_with_unrolled=make_in_ptr)
        var out_ptrs = Array[_OutPtr, num_devices](
            fill_with_unrolled=make_out_ptr
        )

        comptime num_groups = num_devices // ranks
        comptime if not grouped:
            # The collectives move the same count from every rank, so inputs
            # of different lengths along axis 0 take a padded gather.
            var elems = Int(inputs[0].shape().product())
            var counts = Array[Int, num_devices](
                fill_with_unrolled=lambda [i](): Int(
                    inputs[i].shape().product()
                )
            )
            var even = True
            var total = 0
            comptime for i in range(num_devices):
                even = even and counts[i] == elems
                total += counts[i]
            if not even:
                comptime if gather_axis != 0:
                    raise Error(
                        "mo.distributed.allgather.concat on QAIC: inputs of"
                        " different shapes are supported only along axis 0"
                    )
                comptime for i in range(num_devices):
                    comptime for d in range(1, rank):
                        if Int(inputs[i].shape()[d]) != Int(
                            inputs[0].shape()[d]
                        ):
                            raise Error(
                                "mo.distributed.allgather.concat on QAIC: the"
                                " inputs may differ only along the gather axis"
                            )
                    if Int(outputs[i].shape().product()) != total:
                        raise Error(
                            "mo.distributed.allgather.concat on QAIC: an output"
                            " does not hold every input"
                        )
                _allgather_concat_uneven[dtype](
                    in_ptrs, out_ptrs, counts, dev_ctxs_input
                )
                return

        # Every group is checked before the first launch, so a bad shape
        # leaves nothing enqueued.
        var group_rows = Array[Int, num_groups](fill=0)
        var group_piece_row = Array[Int, num_groups](fill=0)
        comptime for g in range(num_groups):
            _group_gather_layout[g * ranks, ranks, gather_axis](
                outputs, inputs, group_rows[g], group_piece_row[g]
            )

        comptime if grouped:
            comptime RawPtr = Pointer[NoneType, MutUnsafeAnyOrigin]
            # Each group launches on its own devices' queues, so groups run
            # concurrently. A group is a data-parallel replica with its own
            # shape; an idle one is empty and gathers nothing.
            comptime for g in range(num_groups):
                var g_rows = group_rows[g]
                var g_piece_row = group_piece_row[g]
                if g_rows * g_piece_row != 0:
                    var g_in = _group_slice[group_size, g](in_ptrs)
                    var g_out = _group_slice[group_size, g](out_ptrs)
                    var g_ctxs = _group_ctxs[group_size, g](dev_ctxs_input)
                    if qshmem_enabled(dev_ctxs_input[0]):
                        qshmem_allgather_concat[dtype](
                            Array[
                                MutPointer[NoneType, MutAnyOrigin], group_size
                            ](
                                fill_with=lambda i: (
                                    _legacy_ptr(g_in[i]).unsafe_origin_cast[
                                        MutAnyOrigin
                                    ]()
                                )
                            ),
                            Array[
                                MutPointer[NoneType, MutAnyOrigin], group_size
                            ](
                                fill_with=lambda i: (
                                    _legacy_ptr(g_out[i]).unsafe_origin_cast[
                                        MutAnyOrigin
                                    ]()
                                )
                            ),
                            g_rows,
                            g_piece_row,
                            g_ctxs,
                        )
                    else:
                        _allgather_concat_discrete[dtype](
                            Array[RawPtr, group_size](
                                fill_with=lambda i: _legacy_ptr(g_in[i])
                            ),
                            Array[RawPtr, group_size](
                                fill_with=lambda i: _legacy_ptr(g_out[i])
                            ),
                            g_rows,
                            g_piece_row,
                            g_ctxs,
                        )
            return

        var rows = group_rows[0]
        var piece_row = group_piece_row[0]

        _allgather_concat_even[dtype](
            in_ptrs, out_ptrs, rows, piece_row, dev_ctxs_input
        )


comptime _InPtr = ImmPointer[NoneType, ImmUnsafeUntrackedOrigin]
comptime _OutPtr = MutPointer[NoneType, MutUnsafeUntrackedOrigin]


# TODO(HWB-505): Delete this once `memcopy`, `qshmem_allgather_concat`, and
# `_allgather_concat_discrete` take `ImmPointer` sources and `MutPointer` outputs.
@inline(.always)
@__allow_legacy_any_origin_fields
def _legacy_ptr(
    p: ImmPointer[NoneType, _]
) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    """Converts a pointer for the collectives and `memcopy`, which take
    any-origin pointers.

    The copy kernels take mutable pointers but only read their sources, so
    making an input mutable here doesn't let anything write to it.
    """
    return p.unsafe_mut_cast[True]().unsafe_origin_cast[MutUnsafeAnyOrigin]()


@__allow_legacy_any_origin_fields
def _allgather_concat_even[
    num_devices: Int,
    in_origin: ImmOrigin,
    out_origin: MutOrigin,
    //,
    dtype: DType,
](
    in_ptrs: Array[ImmPointer[NoneType, in_origin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, out_origin], num_devices],
    rows: Int,
    piece_row: Int,
    dev_ctxs_input: DeviceContextArray,
) raises:
    """Gathers equal pieces into one concatenation per device.

    Each of the `rows` rows of an output holds one `piece_row`-element piece
    from every rank, in rank order.
    """
    comptime RawPtr = Pointer[NoneType, MutUnsafeAnyOrigin]
    # An empty buffer has no device memory for the copies to use.
    if rows * piece_row == 0:
        return
    comptime if num_devices == 1:
        memcopy(
            _legacy_ptr(in_ptrs[0]).unsafe_bitcast[Scalar[dtype]](),
            _legacy_ptr(out_ptrs[0]).unsafe_bitcast[Scalar[dtype]](),
            rows * piece_row,
            dev_ctxs_input[0],
        )
        return

    if qshmem_enabled(dev_ctxs_input[0]):
        comptime QsPtr = MutPointer[NoneType, MutAnyOrigin]
        var qs_in = Array[QsPtr, num_devices](
            fill_with=lambda i: (
                _legacy_ptr(in_ptrs[i]).unsafe_origin_cast[MutAnyOrigin]()
            )
        )
        var qs_out = Array[QsPtr, num_devices](
            fill_with=lambda i: (
                _legacy_ptr(out_ptrs[i]).unsafe_origin_cast[MutAnyOrigin]()
            )
        )
        comptime group = _hier_group_size(num_devices, mode=0)
        comptime few_groups = _hier_group_size(num_devices, mode=1)
        comptime many_groups = _hier_group_size(num_devices, mode=2)
        comptime if num_devices > _HIER_MAX_GROUP:
            comptime if group < 2:
                raise Error(
                    "qshmem allgather over ",
                    num_devices,
                    " ranks needs a group size of at most ",
                    _HIER_MAX_GROUP,
                    " that divides the rank count into at most as many groups",
                )
            else:
                _qshmem_allgather_concat_hier[dtype, group](
                    qs_in, qs_out, rows, piece_row, dev_ctxs_input
                )
                return
        comptime if few_groups >= 2:
            var forced = _hier_forced()
            if forced == 1:
                _qshmem_allgather_concat_hier[dtype, few_groups](
                    qs_in, qs_out, rows, piece_row, dev_ctxs_input
                )
                return
            if forced == 2:
                _qshmem_allgather_concat_hier[dtype, many_groups](
                    qs_in, qs_out, rows, piece_row, dev_ctxs_input
                )
                return
        qshmem_allgather_concat[dtype](
            qs_in, qs_out, rows, piece_row, dev_ctxs_input
        )
        return

    _allgather_concat_discrete[dtype](
        Array[RawPtr, num_devices](fill_with=lambda i: _legacy_ptr(in_ptrs[i])),
        Array[RawPtr, num_devices](
            fill_with=lambda i: _legacy_ptr(out_ptrs[i])
        ),
        rows,
        piece_row,
        dev_ctxs_input,
    )


def _group_gather_layout[
    Outs: TypeList[Trait=Output & Tensor, ...],
    Ins: TypeList[Trait=Input & Tensor, ...],
    //,
    first: Int,
    ranks: Int,
    gather_axis: Int,
](
    outputs: TensorTuple[*Outs],
    inputs: TensorTuple[*Ins],
    mut rows: Int,
    mut piece_row: Int,
) raises:
    """Checks that the `ranks` inputs from `first` share one shape and each
    output holds one piece per rank, then sets the rows before `gather_axis`
    and the elements per row of one piece."""
    var elems = Int(inputs[first].shape().product())
    comptime for j in range(ranks):
        if (
            Int(inputs[first + j].shape().product()) != elems
            or Int(outputs[first + j].shape().product()) != elems * ranks
        ):
            raise Error(
                "mo.distributed.allgather.concat on QAIC: every input of a"
                " group must have the same shape"
            )
    var shape = inputs[first].shape()
    rows = 1
    piece_row = 1
    comptime for d in range(Ins[first].rank):
        comptime if d < gather_axis:
            rows *= Int(shape[d])
        else:
            piece_row *= Int(shape[d])


@__allow_legacy_any_origin_fields
def _allgather_concat_discrete[
    num_devices: Int, //, dtype: DType
](
    in_ptrs: Array[Pointer[NoneType, MutUnsafeAnyOrigin], num_devices],
    out_ptrs: Array[Pointer[NoneType, MutUnsafeAnyOrigin], num_devices],
    rows: Int,
    var piece_row: Int,
    dev_ctxs_input: DeviceContextArray,
) raises:
    """`mo.distributed.allgather.concat` without qshmem: each row's pieces are
    contiguous runs of the output row, so one discrete allgather per row
    writes them in place."""
    comptime RawPtr = Pointer[NoneType, MutUnsafeAnyOrigin]
    comptime elem_bytes = size_of[dtype]()
    var counts = Array[Int, num_devices](fill=piece_row)
    for row in range(rows):
        var row_in = Array[RawPtr, num_devices](
            fill_with=lambda i: in_ptrs[i]
            .unsafe_bitcast[UInt8]()
            .unsafe_offset(row * piece_row * elem_bytes)
            .unsafe_bitcast[NoneType]()
        )

        # Element `i` is device `i // num_devices`'s slot for rank
        # `i % num_devices`.
        def make_row_out(i: Int) {ref} -> RawPtr:
            var r = i % num_devices
            return (
                out_ptrs[i // num_devices]
                .unsafe_bitcast[UInt8]()
                .unsafe_offset((row * num_devices + r) * piece_row * elem_bytes)
                .unsafe_bitcast[NoneType]()
            )

        var row_out = Array[RawPtr, num_devices * num_devices](
            fill_with=make_row_out
        )
        _allgather_discrete[dtype](row_in, row_out, counts, dev_ctxs_input)


@__allow_legacy_any_origin_fields
def _allgather_concat_uneven[
    num_devices: Int,
    in_origin: ImmOrigin,
    out_origin: MutOrigin,
    //,
    dtype: DType,
](
    in_ptrs: Array[ImmPointer[NoneType, in_origin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, out_origin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """Gathers inputs of different lengths into one concatenation per device.

    Each input is padded to the longest one, the padded pieces are gathered,
    and then each device copies every rank's piece into place in its output.

    This moves the padding too and launches up to `num_devices` copies to pad
    and `num_devices * num_devices` to unpad, which costs more than an even
    gather of the same size.
    """
    var padded = 0
    comptime for i in range(num_devices):
        padded = max(padded, counts[i])
    # An empty input's buffer has no device memory, and every input is empty.
    if padded == 0:
        return

    var padded_in = List[DeviceBuffer[dtype]](capacity=num_devices)
    var padded_out = List[DeviceBuffer[dtype]](capacity=num_devices)
    comptime for i in range(num_devices):
        padded_in.append(dev_ctxs[i].enqueue_create_buffer[dtype](padded))
        padded_out.append(
            dev_ctxs[i].enqueue_create_buffer[dtype](num_devices * padded)
        )
    # SAFETY: the buffers are freed only at the end of this function, after
    # every launch that uses these pointers is enqueued. The device queues
    # keep them alive until those launches run.
    var in_scratch = Array[_OutPtr, num_devices](
        fill_with_unrolled=lambda [i]() {ref}: (
            padded_in[i]
            .unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[NoneType]()
        )
    )
    var out_scratch = Array[_OutPtr, num_devices](
        fill_with_unrolled=lambda [i]() {ref}: (
            padded_out[i]
            .unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[NoneType]()
        )
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_pad[
        index: Int
    ]() raises {imm in_ptrs, imm in_scratch, imm counts, imm dev_ctxs}:
        # An empty input has no device memory to copy from.
        if counts[index] == 0:
            return
        # SAFETY: both pointers address `dtype` elements, and the input's
        # `counts[index]` elements fit the `padded >= counts[index]` scratch.
        memcopy(
            _legacy_ptr(in_ptrs[index]).unsafe_bitcast[Scalar[dtype]](),
            _legacy_ptr(in_scratch[index]).unsafe_bitcast[Scalar[dtype]](),
            counts[index],
            dev_ctxs[index],
        )

    _launch_per_device[num_devices](launch_pad, dev_ctxs, "allgather_pad")

    # SAFETY: every rank's scratch holds `padded` elements in and
    # `num_devices * padded` out, which is what an even gather of one
    # `padded`-element piece per rank reads and writes.
    _allgather_concat_even[dtype](
        Array[_InPtr, num_devices](
            fill_with=lambda i: in_scratch[i]
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        ),
        out_scratch,
        1,
        padded,
        dev_ctxs,
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_unpad[
        index: Int
    ]() raises {
        imm out_scratch,
        imm out_ptrs,
        imm counts,
        imm padded,
        imm dev_ctxs,
    }:
        var offset = 0
        comptime for r in range(num_devices):
            # An empty piece has nothing to copy.
            if counts[r] > 0:
                # SAFETY: rank `r`'s piece is the first `counts[r] <= padded`
                # elements of its `padded` slot in the scratch, and `offset`
                # is the sum of the earlier counts, so the piece ends at or
                # before the output's `sum(counts)` elements.
                memcopy(
                    _legacy_ptr(out_scratch[index])
                    .unsafe_bitcast[Scalar[dtype]]()
                    .unsafe_offset(r * padded),
                    _legacy_ptr(out_ptrs[index])
                    .unsafe_bitcast[Scalar[dtype]]()
                    .unsafe_offset(offset),
                    counts[r],
                    dev_ctxs[index],
                )
            offset += counts[r]

    _launch_per_device[num_devices](launch_unpad, dev_ctxs, "allgather_unpad")
    # The collective and the copies use the padded buffers through untracked
    # pointers, so they must stay allocated until every copy is enqueued.
    _ = padded_in^
    _ = padded_out^


def _qshmem_allgather_concat_hier[
    num_devices: Int, //, dtype: DType, group: Int
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    rows: Int,
    piece_row: Int,
    dev_ctxs: DeviceContextArray,
) raises:
    """Two-level `qshmem_allgather_concat`: each contiguous run of `group`
    ranks gathers its pieces into their final columns of every output row,
    then the ranks at each position across the runs exchange those blocks.

    A run's pieces are `group * piece_row` contiguous elements of each output
    row, so the outer level moves them as one wide piece, read from the
    rank's own output (`in_at_place`) and written to its run's columns of the
    others'. The outer groups are evenly spaced, so they use the other half
    of each SoC's SIGNAL words (`_qshmem_signal_level`), and each device runs
    its inner call before its outer one because both go on its queue in that
    order.
    """
    comptime n_groups = num_devices // group
    comptime assert n_groups * group == num_devices, "group must divide ranks"
    comptime assert n_groups >= 2, "a two-level allgather needs two groups"
    var out_stride = num_devices * piece_row
    comptime for g in range(n_groups):
        var ctxs = Array[type_of(dev_ctxs[0]), group](fill=dev_ctxs[0])
        var ins = Array[MutPointer[NoneType, MutAnyOrigin], group](
            fill=in_ptrs[0]
        )
        var outs = Array[MutPointer[NoneType, MutAnyOrigin], group](
            fill=out_ptrs[0]
        )
        comptime for i in range(group):
            ctxs[i] = dev_ctxs[g * group + i]
            ins[i] = in_ptrs[g * group + i]
            outs[i] = out_ptrs[g * group + i]
        qshmem_allgather_concat_strided[dtype](
            ins,
            outs,
            0,
            g * group * piece_row,
            rows,
            piece_row,
            piece_row,
            piece_row,
            out_stride,
            False,
            DeviceContextArray[group, type_of(dev_ctxs).target](ctxs^),
        )
    comptime for l in range(group):
        var ctxs = Array[type_of(dev_ctxs[0]), n_groups](fill=dev_ctxs[0])
        var outs = Array[MutPointer[NoneType, MutAnyOrigin], n_groups](
            fill=out_ptrs[0]
        )
        comptime for j in range(n_groups):
            ctxs[j] = dev_ctxs[j * group + l]
            outs[j] = out_ptrs[j * group + l]
        qshmem_allgather_concat_strided[dtype](
            outs,
            outs,
            0,
            0,
            rows,
            group * piece_row,
            out_stride,
            group * piece_row,
            out_stride,
            True,
            DeviceContextArray[n_groups, type_of(dev_ctxs).target](ctxs^),
        )


def _qshmem_allgather_hier[
    num_devices: Int, //, dtype: DType, group: Int
](
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[
        MutPointer[NoneType, MutAnyOrigin], num_devices * num_devices
    ],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """Two-level `qshmem_allgather`: each contiguous run of `group` ranks
    gathers into its members' outputs, then the ranks at each position across
    the runs exchange the run's pieces, one outer gather per position in the
    run.

    `out_ptrs` is device-major like the op's output pack. Outer gather `b`
    contributes the buffer that already holds rank `run * group + b`'s piece
    and lands every other run's piece `b` in place, so the discrete outputs
    need no staging.
    """
    comptime n_groups = num_devices // group
    comptime assert n_groups * group == num_devices, "group must divide ranks"
    comptime assert n_groups >= 2, "a two-level allgather needs two groups"
    comptime for g in range(n_groups):
        var ctxs = Array[type_of(dev_ctxs[0]), group](fill=dev_ctxs[0])
        var ins = Array[MutPointer[NoneType, MutAnyOrigin], group](
            fill=in_ptrs[0]
        )
        var outs = Array[MutPointer[NoneType, MutAnyOrigin], group * group](
            fill=out_ptrs[0]
        )
        var cnts = Array[Int, group](fill=0)
        comptime for i in range(group):
            ctxs[i] = dev_ctxs[g * group + i]
            ins[i] = in_ptrs[g * group + i]
            cnts[i] = counts[g * group + i]
            comptime for b in range(group):
                outs[i * group + b] = out_ptrs[
                    (g * group + i) * num_devices + g * group + b
                ]
        qshmem_allgather[dtype](
            ins,
            outs,
            cnts,
            DeviceContextArray[group, type_of(dev_ctxs).target](ctxs^),
        )
    comptime for l in range(group):
        comptime for b in range(group):
            var ctxs = Array[type_of(dev_ctxs[0]), n_groups](fill=dev_ctxs[0])
            var ins = Array[MutPointer[NoneType, MutAnyOrigin], n_groups](
                fill=in_ptrs[0]
            )
            var outs = Array[
                MutPointer[NoneType, MutAnyOrigin], n_groups * n_groups
            ](fill=out_ptrs[0])
            var cnts = Array[Int, n_groups](fill=0)
            comptime for j in range(n_groups):
                ctxs[j] = dev_ctxs[j * group + l]
                cnts[j] = counts[j * group + b]
                ins[j] = out_ptrs[(j * group + l) * num_devices + j * group + b]
                comptime for k in range(n_groups):
                    outs[j * n_groups + k] = out_ptrs[
                        (j * group + l) * num_devices + k * group + b
                    ]
            qshmem_allgather[dtype](
                ins,
                outs,
                cnts,
                DeviceContextArray[n_groups, type_of(dev_ctxs).target](ctxs^),
            )


def _allgather_discrete[
    num_devices: Int,
    num_outputs: Int,
    //,
    dtype: DType,
](
    in_ptrs: Array[Pointer[NoneType, MutUnsafeAnyOrigin], num_devices],
    out_ptrs: Array[Pointer[NoneType, MutUnsafeAnyOrigin], num_outputs],
    counts: Array[Int, num_devices],
    dev_ctxs_input: DeviceContextArray,
) raises:
    """Runs a discrete allgather without qshmem: through the HAL collectives,
    or through `qccl_all_gather_discrete` on the legacy device context.

    `out_ptrs` is flattened device-major: device `i`'s destination for rank
    `r` is `out_ptrs[i * num_devices + r]`.
    """
    comptime assert num_outputs == num_devices * num_devices
    comptime if num_devices > _QCCL_MAX_RANKS:
        raise Error(
            "allgather over ",
            num_devices,
            " ranks needs qshmem: QCCL takes at most ",
            _QCCL_MAX_RANKS,
        )
    comptime qccl_dt: UInt32 = (
        QCCL_DTYPE_FLOAT16 if dtype == .float16 else QCCL_DTYPE_BFLOAT16
    )
    comptime elem_bytes = size_of[dtype]()

    comptime if HAL_DEVICE_CONTEXT:
        hal_allgather[dtype](in_ptrs, out_ptrs, counts, dev_ctxs_input)
    else:

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch[
            index: Int
        ]() raises {imm in_ptrs, imm out_ptrs, imm counts, imm dev_ctxs_input,}:
            var ctx = dev_ctxs_input[index]
            var jit_device = qaic_get_jit_device(ctx)
            var comm = _qccl_comm_for_rank(
                ctx, jit_device, UInt32(index), UInt32(num_devices)
            )

            # This device owns one destination slot per contributing rank:
            # `out_ptrs[index*num_devices + r]`. Resolve each to its JIT buffer
            # + element offset.
            var dst_offs = Array[UInt64, num_devices](fill=0)

            def make_dst_buf(r: Int) raises {ref} -> QAicBuf:
                var b, off, _ = qaic_get_jit_buffer(
                    ctx, out_ptrs[index * num_devices + r]
                )
                dst_offs[r] = off // UInt64(elem_bytes)
                return b

            var dst_bufs = Array[QAicBuf, num_devices](fill_with=make_dst_buf)

            # `qccl_all_gather_discrete` is in-place: `src_buf` must alias this
            # rank's own slot (`dst_bufs[index]`), and the collective fills only
            # the peer slots. So preload this rank's own slot with its input
            # first — the gather won't write it. (See the host reference
            # `test_qaic_qccl_all_gather_discrete.mojo`.)
            memcopy(
                in_ptrs[index].unsafe_bitcast[Scalar[dtype]](),
                out_ptrs[index * num_devices + index].unsafe_bitcast[
                    Scalar[dtype]
                ](),
                counts[index],
                ctx,
            )

            if not qaic_async_host_copies():
                # The preload (and the producer of `inputs[index]`) runs on
                # ctx's main stream; QCCL runs on its own JIT stream, so fence
                # first.
                ctx.synchronize()

                var sync_stream = qaic_create_jit_stream(jit_device)
                var done = qaic_jit_semaphore_create(0)
                var done_signal = QAicSemaphoreSignal(done, QAIC_SEM_OP_INC, 1)
                var done_list = QAicSemaphoreSignalList(
                    1, Pointer(to=done_signal).as_unsafe_any_origin()
                )
                var null_wait = Optional[
                    Pointer[QAicSemaphoreWaitList, ImmUnsafeAnyOrigin]
                ]()
                qccl_all_gather_discrete(
                    sync_stream,
                    dst_bufs[index],
                    dst_offs[index],
                    dst_bufs.unsafe_ptr().as_imm().as_unsafe_any_origin(),
                    dst_offs.unsafe_ptr().as_imm().as_unsafe_any_origin(),
                    qccl_dt,
                    UInt64(counts[index]),
                    comm,
                    null_wait,
                    Pointer(to=done_list).as_imm().as_unsafe_any_origin(),
                )
                qaic_jit_semaphore_wait(done, QAIC_SEM_CHK_GE, 1)
                qaic_jit_semaphore_free(done)
                qaic_release_jit_stream(sync_stream)
                return

            # With stream-ordered host copies, fence device-side as the
            # allreduce does: the collective waits on the latest main-stream
            # submission, and the next main-stream submission waits on the
            # collective's exit semaphore.
            var prod_sem, prod_target = qaic_main_stream_completion(ctx)
            var stream = qaic_collective_stream(ctx)
            var coll_sem, _ = qaic_register_collective_wait(ctx)
            var signal = QAicSemaphoreSignal(coll_sem, QAIC_SEM_OP_INC, 1)
            var signal_list = QAicSemaphoreSignalList(
                1, Pointer(to=signal).as_unsafe_any_origin()
            )
            # Without a producer, `coll_sem` only fills the struct, which is
            # never passed.
            var prod_wait = QAicSemaphoreWait(
                prod_sem.or_else(coll_sem), QAIC_SEM_CHK_GE, prod_target
            )
            var prod_wait_list = QAicSemaphoreWaitList(
                1, Pointer(to=prod_wait).as_unsafe_any_origin()
            )
            var prod_wait_arg = Optional[
                Pointer[QAicSemaphoreWaitList, ImmUnsafeAnyOrigin]
            ]()
            if prod_sem:
                prod_wait_arg = (
                    Pointer(to=prod_wait_list).as_imm().as_unsafe_any_origin()
                )

            qccl_all_gather_discrete(
                stream,
                dst_bufs[index],
                dst_offs[index],
                dst_bufs.unsafe_ptr().as_imm().as_unsafe_any_origin(),
                dst_offs.unsafe_ptr().as_imm().as_unsafe_any_origin(),
                qccl_dt,
                UInt64(counts[index]),
                comm,
                prod_wait_arg,
                Pointer(to=signal_list).as_imm().as_unsafe_any_origin(),
            )

        _launch_per_rank[num_devices](launch, dev_ctxs_input, "allgather")
