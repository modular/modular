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
"""Dragonfly `mo.distributed.allreduce.sum` registration backed by QCCL.

The builtin allreduce lowers to a GPU peer-to-peer Signal kernel that doesn't
run on QAIC. Registering the same op name here makes the overlay win for the
QAIC target (user packages override builtins). With qshmem enabled, payloads
up to the 1-stage cap take the latency-optimized `qshmem_allreduce_1stage`
path and larger ones `qshmem_allreduce_2stage` -- see `qshmem_allreduce.mojo`
for why they get dedicated kernels rather than a vendor collective call.
Otherwise each rank goes through `qccl_all_reduce`.

The op hands us one input/output tensor per device plus a `DeviceContextArray`.
`_launch_per_device` runs one task per device on its affinity worker so every
rank can rendezvous in the (blocking) QCCL collective concurrently; the
communicator comes from the shared per-process cache in `qccl_comms`.

The op's `signal_buffers` operand is GPU-P2P scratch QCCL doesn't use; we accept
and ignore it, fencing completion with a JIT semaphore instead.
"""

import extensibility
from max.gpu.host import DeviceContextArray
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

from std.time import perf_counter_ns

from qaic_max.host.qshmem import qshmem_enabled
from qaic_max.host.qccl import (
    QAIC_SEM_CHK_GE,
    QAIC_SEM_OP_INC,
    QCCL_DTYPE_BFLOAT16,
    QCCL_DTYPE_FLOAT16,
    QCCL_REDUCE_OP_SUM,
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWait,
    QAicSemaphoreWaitList,
    qaic_collective_stream,
    qaic_main_stream_completion,
    qaic_register_collective_wait,
    qccl_all_reduce,
)
from qaic_max.host.qaic import (
    qaic_get_jit_buffer,
    qaic_get_jit_device,
)

from qaic_max.target import npu_thread_idx

comptime AR_HOST_PROBE: Bool = False
"""Print the host-side cost of every collective call, for either backend.

Off by default: one line per call. Splits a qshmem-versus-QCCL gap into host
and device halves. Findings in HWB-534."""


def _ar_host_probe(tag: StaticString, ns: Int):
    """Reports the host-side cost of one whole collective call.

    Brackets the whole host call for either backend so the two compare like
    with like. Prints per call rather than accumulating: Mojo has no module
    globals, and the print costs both backends the same.
    """
    comptime if AR_HOST_PROBE:
        print("[arhost]", tag, ns)


comptime FORCE_QCCL_ALLREDUCE: Bool = False
"""Route the allreduce to QCCL even with qshmem enabled.

Isolates the collective from the rest of a qshmem build: flipping this changes
only which allreduce runs, so any TPOT difference it moves is the collective's
and any it does not is elsewhere. Findings in HWB-534."""

comptime _PIPE_MAX_RANKS: Int = 4
"""Most ranks in a communicator that take the pipelined 2-stage kernel. It
queues more staging DMAs per call than the chained kernel, and only 4 ranks
are verified on device; larger communicators keep the chained kernel."""

from ._device import DRAGONFLY
from .declarative import LaunchConfig
from .hal_collectives import hal_allreduce_sum
from .qccl_comms import (
    _QCCL_MAX_RANKS,
    _HIER_MAX_GROUP,
    _graph_collective_fits,
    _group_ctxs,
    _group_slice,
    _hier_forced,
    _hier_group_size,
    _launch_per_rank,
    _qccl_comm_for_rank,
)
from .qshmem_allreduce import (
    QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS,
    QSHMEM_ALLREDUCE_MAX_BYTES,
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_SIGNAL_BUF_BYTES,
    _AR_SIGNAL_LEVEL_WORDS,
    _AR_TCM_BUF_BYTES,
    _ar2_chunk_elems,
    qshmem_2stage_slice,
    qshmem_allgather_2stage,
    qshmem_allreduce_1stage,
    qshmem_allreduce_2stage,
    qshmem_allreduce_put_body,
    qshmem_reduce_scatter_2stage,
)
from .utils import memcopy


# ===-----------------------------------------------------------------------===#
# Registration
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.distributed.allreduce.sum", DRAGONFLY)
struct DistributedAllReduceSum:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        //,
        _trace_name: StaticString,
        group_size: Int = 0,
    ](
        outputs: TensorTuple[*Outs],
        inputs: TensorTuple[*Ins],
        signal_buffers: TensorTuple[*Sigs],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """All-reduce (sum) each rank's input into its output via QCCL.

        Parameters:
            Outs: The types of `outputs` (inferred).
            Ins: The types of `inputs` (inferred).
            Sigs: The types of `signal_buffers` (inferred).
            _trace_name: The trace name, unused.
            group_size: Devices per independent group of contiguous ranks; 0
                or the device count reduces over every device.

        Args:
            outputs: Per-device output tensors (reduced result, in place).
            inputs: Per-device input tensors to reduce.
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
        comptime assert 0 <= group_size <= num_devices, (
            "mo.distributed.allreduce.sum on QAIC: group_size must be 0 or at"
            " most the device count"
        )
        comptime assert _graph_collective_fits(num_devices), (
            "mo.distributed.allreduce.sum on QAIC: at most 8 ranks on aic100"
            " and 16 on aic200, or a rank count that splits into two levels"
            " of at most that many"
        )
        comptime assert dtype == .float16 or dtype == .bfloat16, (
            "mo.distributed.allreduce.sum on QAIC: only float16/bfloat16 are"
            " supported (qccl FLOAT32 bricks the device)"
        )

        comptime if num_devices == 1:
            # Single-rank allreduce is identity: copy input -> output.
            comptime assert conforms_to(type_of(inputs[0]), TileTensorable)
            comptime assert conforms_to(type_of(outputs[0]), TileTensorable)
            # An empty tensor has no device memory to copy.
            if Int(inputs[0].shape().product()) == 0:
                return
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

        # Marshal raw pointers + element counts so the per-rank closure captures
        # plain arrays rather than the variadic tensor packs.
        comptime RawPtr = Pointer[NoneType, MutAnyOrigin]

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
        var out_ptrs = Array[RawPtr, num_devices](
            fill_with_unrolled=make_out_ptr
        )
        var counts = Array[Int, num_devices](
            fill_with_unrolled=lambda [i](): Int(inputs[i].shape().product())
        )

        comptime if 0 < group_size < num_devices:
            comptime assert group_size >= 2 and num_devices % group_size == 0, (
                "mo.distributed.allreduce.sum on QAIC: group_size must be at"
                " least 2 and divide the device count"
            )
            # Each group's work goes on its own devices' queues, so the groups
            # run concurrently, as the two-level route's inner level does.
            # An idle data-parallel replica's group has nothing to reduce.
            comptime for g in range(num_devices // group_size):
                if counts[g * group_size] != 0:
                    allreduce_sum[dtype](
                        _group_slice[group_size, g](in_ptrs),
                        _group_slice[group_size, g](out_ptrs),
                        _group_slice[group_size, g](counts),
                        _group_ctxs[group_size, g](dev_ctxs_input),
                    )
            return
        allreduce_sum[dtype](in_ptrs, out_ptrs, counts, dev_ctxs_input)


comptime DEVICE_ALLREDUCE_MAX_BYTES = Int(QSHMEM_ALLREDUCE_MAX_BYTES) // 2
"""The largest payload `dragonfly.allreduce.sum` takes: half a DATA slot, since
consecutive calls alternate between the slot's halves.

Model code that chooses this op when it builds a graph keeps its own copy of
this limit. Change the copy with this value."""

comptime _ALLREDUCE_SIGNAL_LEVEL = 0
"""The SIGNAL half of a contiguous group (`_qshmem_signal_level(1)`), the one
`dragonfly.allreduce.sum` uses."""


def device_allreduce_check[
    dtype: DType
](count: Int, data_bytes: Int, signal_bytes: Int, tcm_bytes: Int) raises:
    """Checks one `dragonfly.allreduce.sum` launch's payload and regions.

    Args:
        count: Elements in the payload.
        data_bytes: Size of the DATA region passed in.
        signal_bytes: Size of the SIGNAL region passed in.
        tcm_bytes: Size of the TCM region passed in.

    Raises:
        If the payload is empty or over `DEVICE_ALLREDUCE_MAX_BYTES`, or a
        region is smaller than the qshmem group's.
    """
    comptime name = "dragonfly.allreduce.sum"
    if count <= 0:
        raise Error(t"{name}: the payload is empty")
    var nbytes = count * size_of[dtype]()
    if nbytes > DEVICE_ALLREDUCE_MAX_BYTES:
        raise Error(
            t"{name}: a {nbytes}-byte payload is over the one-stage"
            t" limit of {DEVICE_ALLREDUCE_MAX_BYTES} bytes"
        )
    if (
        data_bytes < Int(_AR_DATA_BUF_BYTES)
        or signal_bytes < Int(_AR_SIGNAL_BUF_BYTES)
        or tcm_bytes < Int(_AR_TCM_BUF_BYTES)
    ):
        raise Error(
            t"{name}: the DATA, SIGNAL and TCM regions must be the qshmem"
            t" group's"
        )


def device_allreduce_sum_body[
    dtype: DType
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    signal: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    count: Int,
):
    """One rank's share of a one-stage qshmem all-reduce (sum), run on every
    hardware thread of one core.

    The body of `dragonfly.allreduce.sum`. The threads past the compute ones
    return at once.

    Args:
        input: This rank's `count` elements.
        output: Where the `count`-element sum goes.
        data: This rank's DATA region of the qshmem group.
        signal: This rank's SIGNAL region of the qshmem group.
        tcm: This rank's TCM region of the qshmem group.
        count: Elements in the payload, at most `DEVICE_ALLREDUCE_MAX_BYTES`
            bytes' worth.
    """
    if Int(npu_thread_idx()) >= _AR_NUM_COMPUTE_THREADS:
        return
    # Every call runs the entry round: the op can't tell whether a peer's
    # previous command was a device-to-device copy, after which a put that
    # lands early faults the device.
    qshmem_allreduce_put_body[dtype, entry_round=True](
        input,
        output,
        data,
        tcm,
        signal.unsafe_bitcast[UInt32]().unsafe_offset(
            _ALLREDUCE_SIGNAL_LEVEL * _AR_SIGNAL_LEVEL_WORDS
        ),
        UInt32(count * size_of[dtype]()),
    )


@extensibility.register("dragonfly.allreduce.sum", DRAGONFLY)
struct DeviceAllReduceSum:
    """One device's share of an all-reduce (sum), declarative, so a graph blob
    can hold it instead of ending at it.

    A model builds one of these per device in place of
    `mo.distributed.allreduce.sum`, in the same order on every device. It
    takes the device's input and its qshmem DATA, SIGNAL and TCM regions as
    buffers, since a launch can only dereference memory passed as its own
    buffer argument. The exchange is the qshmem protocol in
    `qshmem_allreduce_put_body`, the one the fused Gemma4 layers run
    in-kernel.

    The regions must be the process-wide group's own, so this kernel shares
    one call counter with the host 1-stage all-reduce. Every rank must make
    the same kind of call at each position.

    One stage only: the payload must be at most
    `DEVICE_ALLREDUCE_MAX_BYTES`. A model picks this op only where the shape
    is static and fits.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        input: Some[Tensor],
        data: Some[Tensor],
        signal: Some[Tensor],
        tcm: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on core 0 only, as the fused layers' in-kernel
        all-reduce runs.

        Raises:
            If `input` and `output` differ in size, or
            `device_allreduce_check` rejects the launch.
        """
        var count = Int(output.shape().product())
        if Int(input.shape().product()) != count:
            raise Error(
                "dragonfly.allreduce.sum: input and output sizes differ"
            )
        device_allreduce_check[type_of(output).dtype](
            count,
            Int(data.shape().product()),
            Int(signal.shape().product()),
            Int(tcm.shape().product()),
        )
        return LaunchConfig(num_cores=1)

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        data: Some[MutableInput & TileTensorable],
        signal: Some[MutableInput & TileTensorable],
        tcm: Some[MutableInput & TileTensorable],
    ):
        comptime dtype = type_of(output).dtype
        comptime assert (
            type_of(input).dtype == dtype
        ), "dragonfly.allreduce.sum: input and output dtypes must match"
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "dragonfly.allreduce.sum: only float16 and bfloat16 are supported"

        comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        comptime Bytes = Pointer[UInt8, MutUnsafeAnyOrigin]
        device_allreduce_sum_body[dtype](
            rebind[T](
                input.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Bytes](
                data.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Bytes](
                signal.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Bytes](
                tcm.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            Int(output.shape().product()),
        )


def _mesh_max_elems(num_devices: Int) -> Int:
    """The largest payload, in elements, one communicator of `num_devices`
    ranks reduces with the 1-stage mesh rather than the 2-stage path."""
    # The mesh pulls `(n - 1) x payload` per rank, so its lead over the
    # 2-stage path shrinks as ranks are added. At 8 ranks the two tie near
    # 49152 elements (4-rank tie: ~86016) and the 2-stage path is 15-20%
    # faster at 65536, so the cap halves there. The 16-rank tie is near
    # 37500 elements, so the halved cap holds.
    return QSHMEM_ALLREDUCE_MAX_ELEMS // (2 if num_devices >= 8 else 1)


def _allreduce_takes_mesh[
    num_devices: Int
](dev_ctxs: DeviceContextArray, count: Int) raises -> Bool:
    """Returns whether `allreduce_sum` reduces `count` elements per rank with
    the 1-stage mesh of one flat qshmem communicator."""
    if not qshmem_enabled(dev_ctxs[0]) or FORCE_QCCL_ALLREDUCE:
        return False
    comptime if num_devices > _HIER_MAX_GROUP:
        return False
    comptime if _hier_group_size(num_devices, mode=1) >= 2:
        if _hier_forced() != 0:
            return False
    return count <= _mesh_max_elems(num_devices)


def _qshmem_allreduce_flat[
    num_devices: Int, //, dtype: DType
](
    in_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """One communicator's allreduce: the mesh for small payloads, 2-stage for
    the rest."""
    comptime mesh_max_elems = _mesh_max_elems(num_devices)
    if counts[0] <= mesh_max_elems:
        qshmem_allreduce_1stage[dtype](in_ptrs, out_ptrs, counts, dev_ctxs)
        return
    # Larger payloads take the 2-stage reduce-scatter + allgather path. From
    # one slot up, the pipelined kernel overlaps each chunk's reduce, staging
    # and handshake with the next chunk's transfers; below that it has nothing
    # to overlap and its longer prologue costs a little.
    comptime if num_devices <= _PIPE_MAX_RANKS:
        if counts[0] >= QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS:
            qshmem_allreduce_2stage[dtype, pipe_pieces=2](
                in_ptrs, out_ptrs, counts, dev_ctxs
            )
            return
    qshmem_allreduce_2stage[dtype](in_ptrs, out_ptrs, counts, dev_ctxs)


def _offset_elems[
    dtype: DType
](ptr: Pointer[NoneType, MutAnyOrigin], elems: Int) -> Pointer[
    NoneType, MutAnyOrigin
]:
    return (
        ptr.unsafe_bitcast[UInt8]()
        .unsafe_offset(elems * size_of[dtype]())
        .unsafe_bitcast[NoneType]()
    )


def _qshmem_allreduce_hier_rs_ag[
    num_devices: Int, //, dtype: DType, group: Int
](
    in_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """The two-level allreduce for payloads past the 1-stage cap: each inner
    group reduce-scatters, the ranks at each position reduce their slice
    across the groups in place, and each inner group allgathers.

    The outer level carries `1 / group` of the payload instead of all of it,
    and the inner level moves the same bytes as one full allreduce. A payload
    over one 2-stage slot goes through in chunks, each making all three
    steps, since the allgather of a chunk must follow the outer reduce of its
    slices. Every device's queue holds a chunk's steps in that order, which is
    what lets the allgather read a slice only after the outer level wrote it:
    a rank publishes its slice from the allgather kernel itself.
    """
    comptime n_groups = num_devices // group
    comptime elem_bytes = size_of[dtype]()
    var total = counts[0]
    var chunk_elems = total
    if total > QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS:
        chunk_elems = _ar2_chunk_elems(total)

    var done = 0
    while done < total:
        var n = min(chunk_elems, total - done)
        comptime for g in range(n_groups):
            var ctxs = Array[type_of(dev_ctxs[0]), group](fill=dev_ctxs[0])
            var ins = Array[Pointer[NoneType, MutAnyOrigin], group](
                fill=in_ptrs[0]
            )
            var outs = Array[Pointer[NoneType, MutAnyOrigin], group](
                fill=out_ptrs[0]
            )
            comptime for i in range(group):
                ctxs[i] = dev_ctxs[g * group + i]
                ins[i] = _offset_elems[dtype](in_ptrs[g * group + i], done)
                outs[i] = _offset_elems[dtype](out_ptrs[g * group + i], done)
            qshmem_reduce_scatter_2stage[dtype](
                ins,
                outs,
                Array[Int, group](fill=n),
                DeviceContextArray[group, type_of(dev_ctxs).target](ctxs^),
            )
        comptime for l in range(group):
            var start, count = qshmem_2stage_slice(n, group, l)
            # Every group has the same slice, so a rank past the end of the
            # payload is skipped by all of its outer group together.
            if count > 0:
                var ctxs = Array[type_of(dev_ctxs[0]), n_groups](
                    fill=dev_ctxs[0]
                )
                var slices = Array[Pointer[NoneType, MutAnyOrigin], n_groups](
                    fill=out_ptrs[0]
                )
                comptime for j in range(n_groups):
                    ctxs[j] = dev_ctxs[j * group + l]
                    slices[j] = _offset_elems[dtype](
                        out_ptrs[j * group + l], done + start
                    )
                _qshmem_allreduce_flat[dtype](
                    slices,
                    slices,
                    Array[Int, n_groups](fill=count),
                    DeviceContextArray[n_groups, type_of(dev_ctxs).target](
                        ctxs^
                    ),
                )
        comptime for g in range(n_groups):
            var ctxs = Array[type_of(dev_ctxs[0]), group](fill=dev_ctxs[0])
            var outs = Array[Pointer[NoneType, MutAnyOrigin], group](
                fill=out_ptrs[0]
            )
            comptime for i in range(group):
                ctxs[i] = dev_ctxs[g * group + i]
                outs[i] = _offset_elems[dtype](out_ptrs[g * group + i], done)
            qshmem_allgather_2stage[dtype](
                outs,
                Array[Int, group](fill=n),
                DeviceContextArray[group, type_of(dev_ctxs).target](ctxs^),
            )
        done += n


def _qshmem_allreduce_hier[
    num_devices: Int, //, dtype: DType, group: Int, rs_ag: Bool = True
](
    in_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs: DeviceContextArray,
) raises:
    """Two-level allreduce: each contiguous run of `group` ranks reduces into
    its outputs, then the ranks at each position across the runs reduce those
    outputs in place.

    The outer groups are evenly spaced, so they use the other half of each
    SoC's SIGNAL words from the inner ones (`_qshmem_signal_level`). Each
    device runs its inner call before its outer one because both go on its
    queue in that order.

    Payloads past the inner mesh cap take `_qshmem_allreduce_hier_rs_ag`;
    `rs_ag=False` keeps the full inner and outer allreduces for them, to
    benchmark against.
    """
    comptime n_groups = num_devices // group
    comptime assert n_groups * group == num_devices, "group must divide ranks"
    comptime assert n_groups >= 2, "a two-level allreduce needs two groups"
    comptime if rs_ag:
        if counts[0] > _mesh_max_elems(group):
            _qshmem_allreduce_hier_rs_ag[dtype, group](
                in_ptrs, out_ptrs, counts, dev_ctxs
            )
            return
    comptime for g in range(n_groups):
        var ctxs = Array[type_of(dev_ctxs[0]), group](fill=dev_ctxs[0])
        var ins = Array[Pointer[NoneType, MutAnyOrigin], group](fill=in_ptrs[0])
        var outs = Array[Pointer[NoneType, MutAnyOrigin], group](
            fill=out_ptrs[0]
        )
        var cnts = Array[Int, group](fill=0)
        comptime for i in range(group):
            ctxs[i] = dev_ctxs[g * group + i]
            ins[i] = in_ptrs[g * group + i]
            outs[i] = out_ptrs[g * group + i]
            cnts[i] = counts[g * group + i]
        _qshmem_allreduce_flat[dtype](
            ins,
            outs,
            cnts,
            DeviceContextArray[group, type_of(dev_ctxs).target](ctxs^),
        )
    comptime for l in range(group):
        var ctxs = Array[type_of(dev_ctxs[0]), n_groups](fill=dev_ctxs[0])
        var outs = Array[Pointer[NoneType, MutAnyOrigin], n_groups](
            fill=out_ptrs[0]
        )
        var cnts = Array[Int, n_groups](fill=0)
        comptime for j in range(n_groups):
            ctxs[j] = dev_ctxs[j * group + l]
            outs[j] = out_ptrs[j * group + l]
            cnts[j] = counts[j * group + l]
        _qshmem_allreduce_flat[dtype](
            outs,
            outs,
            cnts,
            DeviceContextArray[n_groups, type_of(dev_ctxs).target](ctxs^),
        )


def allreduce_sum[
    num_devices: Int, //, dtype: DType
](
    in_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    out_ptrs: Array[Pointer[NoneType, MutAnyOrigin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs_input: DeviceContextArray,
) raises:
    """All-reduces (sums) each rank's buffer into its output buffer.

    Shared by `mo.distributed.allreduce.sum` and the fused
    `mo.composite.distributed.allreduce_add_rms_norm_quant_fp8`. Requires at
    least two ranks; callers handle the single-rank identity copy.

    Parameters:
        num_devices: Number of participating ranks.
        dtype: Element type of the buffers.

    Args:
        in_ptrs: Per-rank input device pointers.
        out_ptrs: Per-rank output device pointers.
        counts: Per-rank element counts.
        dev_ctxs_input: Device contexts for the participating ranks, in rank
            order.
    """
    comptime assert num_devices >= 2, "allreduce_sum needs at least two ranks"
    # An empty buffer has no device memory for the collective to use, and
    # there is nothing to sum.
    var empty = True
    comptime for i in range(num_devices):
        empty = empty and counts[i] == 0
    if empty:
        return
    comptime qccl_dt: UInt32 = (
        QCCL_DTYPE_FLOAT16 if dtype == .float16 else QCCL_DTYPE_BFLOAT16
    )
    comptime elem_bytes = size_of[dtype]()

    # Small payloads take the latency-optimized qshmem path (a full mesh of
    # gets on NSP0, see `qshmem_allreduce.mojo`) instead of a vendor
    # collective-library call. Its ceiling is an element count rather than a
    # byte count so the gate is one dtype-independent constant.
    # qshmem only exists in overlay builds and is opt-in on top of
    # that (`qshmemEnabled` in QAICMojoBindings.cpp explains why); on
    # a stock SDK every collective stays on QCCL.
    #
    # Two vendor blockers are fixed as of the 2026-08-26 drop: a
    # device-to-device copy between two collectives stranded the next
    # one (`QAIC_FORCE_HOST_BOUNCE_D2D` works around it on older
    # drops), and a QCCL call after any qshmem call timed out. Both
    # are covered by `test_qshmem_qccl_mixed`.
    if qshmem_enabled(dev_ctxs_input[0]) and not FORCE_QCCL_ALLREDUCE:
        # `_allreduce_takes_mesh` repeats this route for the fused collectives.
        # One qshmem communicator holds at most `_HIER_MAX_GROUP` ranks, so a
        # larger group reduces in two levels; `_hier_forced` takes that route
        # at smaller rank counts too, for testing.
        comptime group = _hier_group_size(num_devices, mode=0)
        comptime few_groups = _hier_group_size(num_devices, mode=1)
        comptime many_groups = _hier_group_size(num_devices, mode=2)
        comptime if num_devices > _HIER_MAX_GROUP:
            comptime if group < 2:
                raise Error(
                    "qshmem allreduce over ",
                    num_devices,
                    " ranks needs a group size of at most ",
                    _HIER_MAX_GROUP,
                    " that divides the rank count into at most as many groups",
                )
            else:
                _qshmem_allreduce_hier[dtype, group](
                    in_ptrs, out_ptrs, counts, dev_ctxs_input
                )
                return
        comptime if few_groups >= 2:
            var forced = _hier_forced()
            if forced == 1:
                _qshmem_allreduce_hier[dtype, few_groups](
                    in_ptrs, out_ptrs, counts, dev_ctxs_input
                )
                return
            if forced == 2:
                _qshmem_allreduce_hier[dtype, many_groups](
                    in_ptrs, out_ptrs, counts, dev_ctxs_input
                )
                return
        var _t0 = perf_counter_ns()
        _qshmem_allreduce_flat[dtype](in_ptrs, out_ptrs, counts, dev_ctxs_input)
        _ar_host_probe("qshmem", Int(perf_counter_ns() - _t0))
        return

    comptime if num_devices > _QCCL_MAX_RANKS:
        raise Error(
            "allreduce over ",
            num_devices,
            " ranks needs qshmem: QCCL takes at most ",
            _QCCL_MAX_RANKS,
        )
    comptime if HAL_DEVICE_CONTEXT:
        hal_allreduce_sum[dtype](in_ptrs, out_ptrs, counts, dev_ctxs_input)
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

            var src_buf, src_off, _ = qaic_get_jit_buffer(ctx, in_ptrs[index])
            var dst_buf, dst_off, _ = qaic_get_jit_buffer(ctx, out_ptrs[index])

            # Producer fence: the producer of `inputs[index]` runs on ctx's
            # main stream; QCCL runs on its own JIT stream, so that work must
            # be fenced before the collective reads `inputs[index]`.
            # `qaic_main_stream_completion` returns a bounded per-submission
            # producer semaphore at the pinned value 1, so the fence is
            # device-side and the wait targets a fixed value rather than a
            # growing counter. It returns no semaphore only when nothing has
            # been submitted since the last full drain.
            var prod_sem, prod_target = qaic_main_stream_completion(ctx)

            # Operation-exit edge, device-side: run the collective on the
            # persistent collective stream and signal a fresh per-collective
            # semaphore on its exit. `qaic_register_collective_wait` arms the
            # next main-stream submission (the downstream consumer) to wait on
            # that semaphore, so the collective is fully asynchronous.
            var stream = qaic_collective_stream(ctx)
            var coll_sem, _ = qaic_register_collective_wait(ctx)
            var signal = QAicSemaphoreSignal(coll_sem, QAIC_SEM_OP_INC, 1)
            var signal_list = QAicSemaphoreSignalList(
                1, Pointer(to=signal).as_unsafe_any_origin()
            )

            # Producer wait_list: empty when nothing is pending (no prod_sem),
            # else the bounded device-side fence {prod_sem, GE, 1}. The
            # per-submission producer semaphore is signaled from 0 to 1 on the
            # producing submission's completion; jitStream_'s first-in-first-out
            # ordering makes waiting on the latest one subsume all prior
            # main-stream work. Without a producer, `coll_sem` only fills the
            # struct, which is never passed.
            var prod_wait = QAicSemaphoreWait(
                prod_sem.or_else(coll_sem), QAIC_SEM_CHK_GE, prod_target
            )
            var prod_wait_list = QAicSemaphoreWaitList(
                1, Pointer(to=prod_wait).as_unsafe_any_origin()
            )
            var prod_wait_arg = Optional[
                Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]
            ]()
            if prod_sem:
                prod_wait_arg = (
                    Pointer(to=prod_wait_list).as_imm().as_unsafe_any_origin()
                )

            qccl_all_reduce(
                stream,
                src_buf,
                src_off // UInt64(elem_bytes),
                dst_buf,
                dst_off // UInt64(elem_bytes),
                qccl_dt,
                UInt64(counts[index]),
                comm,
                QCCL_REDUCE_OP_SUM,
                prod_wait_arg,
                Pointer(to=signal_list).as_imm().as_unsafe_any_origin(),
            )

        var _tq = perf_counter_ns()
        _launch_per_rank[num_devices](launch, dev_ctxs_input, "allreduce_sum")
        _ar_host_probe("qccl", Int(perf_counter_ns() - _tq))
