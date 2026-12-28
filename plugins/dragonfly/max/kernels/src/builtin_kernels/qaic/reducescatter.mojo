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
"""Dragonfly `mo.distributed.reducescatter.sum` registration.

The builtin reduce-scatter lowers to a GPU peer-to-peer Signal kernel that
doesn't run on dragonfly. Here it is two steps per rank:

1. Allreduce `inputs` into a scratch buffer through the same QCCL/qshmem path
   as `mo.distributed.allreduce.sum`.
2. Copy the rank's rows of the sum from the scratch buffer into its output.

The rows split the way the op's verifier requires: rank `r` of `N` keeps
`S // N` of the `S` rows, and one more when `r < S % N`, in rank order.

Only the whole device set as one group and a scatter along axis 0 are
supported.
"""

import extensibility
from max.gpu.host import DeviceBuffer, DeviceContextArray

from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
)

from ._device import DRAGONFLY
from .allreduce import allreduce_sum
from .qccl_comms import _graph_collective_fits, _launch_per_device
from .utils import memcopy


@inline(.always)
def _reducescatter_rows(
    rank: Int, total_rows: Int, num_ranks: Int
) -> Tuple[Int, Int]:
    """Returns the first row and the row count of `rank`'s share of the sum.

    Args:
        rank: The rank whose share to locate.
        total_rows: Rows of the reduced tensor.
        num_ranks: Ranks the rows are split over.

    Returns:
        The index of the share's first row and its number of rows.
    """
    var base, remainder = divmod(total_rows, num_ranks)
    return (
        rank * base + min(rank, remainder),
        base + (1 if rank < remainder else 0),
    )


@extensibility.register("mo.distributed.reducescatter.sum", DRAGONFLY)
struct DistributedReduceScatterSum:
    @staticmethod
    @__allow_legacy_any_origin_fields
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        //,
        _trace_name: StaticString,
        axis: Int = 0,
        group_size: Int = 0,
    ](
        outputs: TensorTuple[*Outs],
        inputs: TensorTuple[*Ins],
        signal_buffers: TensorTuple[*Sigs],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """Sums every rank's input and gives each rank its rows of the sum.

        Parameters:
            Outs: The element types of `outputs` (inferred).
            Ins: The element types of `inputs` (inferred).
            Sigs: The element types of `signal_buffers` (inferred).
            _trace_name: Trace name for profiling.
            axis: Axis along which the sum is scattered; only axis 0 is
                supported.
            group_size: Devices per independent group; only the whole device
                set is supported.

        Args:
            outputs: Per-device output tensors, each one rank's rows.
            inputs: Per-device input tensors to reduce.
            signal_buffers: GPU-P2P scratch, unused on dragonfly.
            dev_ctxs_input: Device contexts for the participating devices.

        Raises:
            If the inputs differ in shape, hold fewer rows than there are
            ranks, or an output is not its rank's share of the rows.
        """
        comptime dtype = Ins[0].dtype
        comptime rank = Ins[0].rank
        comptime for i in range(len(Outs)):
            comptime assert Outs[i].dtype == dtype, "unexpected outputs dtype"
            comptime assert Outs[i].rank == rank, "unexpected outputs rank"
        comptime for i in range(len(Ins)):
            comptime assert Ins[i].dtype == dtype, "unexpected inputs dtype"
            comptime assert Ins[i].rank == rank, "unexpected inputs rank"
        comptime for i in range(len(Sigs)):
            comptime assert (
                Sigs[i].dtype == .uint8
            ), "unexpected signal_buffers dtype"
            comptime assert Sigs[i].rank == 1, "unexpected signal_buffers rank"
        comptime num_devices = len(Ins)
        comptime assert len(Outs) == num_devices, (
            "mo.distributed.reducescatter.sum on dragonfly: expected one output"
            " per device"
        )
        # The graph compiler folds a reduce-scatter over one rank away, so
        # that case does not reach this kernel.
        comptime assert num_devices >= 2, (
            "mo.distributed.reducescatter.sum on dragonfly: needs at least two"
            " ranks"
        )
        comptime assert _graph_collective_fits(num_devices), (
            "mo.distributed.reducescatter.sum on dragonfly: at most 8 ranks on"
            " aic100 and 16 on aic200, or a rank count that splits into two"
            " levels of at most that many"
        )
        comptime assert dtype == .float16 or dtype == .bfloat16, (
            "mo.distributed.reducescatter.sum on dragonfly: only"
            " float16/bfloat16 are supported"
        )
        comptime assert group_size == 0 or group_size == num_devices, (
            "mo.distributed.reducescatter.sum on dragonfly reduces the whole"
            " device set as one group"
        )
        comptime assert axis == 0 or axis == -rank, (
            "mo.distributed.reducescatter.sum on dragonfly scatters along axis"
            " 0 only"
        )

        comptime ElemPtr = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]

        var total_rows = Int(inputs[0].shape()[0].value())
        var count = Int(inputs[0].shape().product())
        # A rank with no rows would get a zero-row output. An empty tensor's
        # buffer can be null, which a kernel launch rejects, and not every
        # kernel guards against that.
        if total_rows < num_devices:
            raise Error(
                t"mo.distributed.reducescatter.sum on dragonfly: {total_rows}"
                t" rows do not give each of {num_devices} ranks a row"
            )
        var row_elems = count // total_rows

        var counts = Array[Int, num_devices](fill=count)
        var scratch = List[DeviceBuffer[dtype]](capacity=num_devices)
        comptime for i in range(num_devices):
            comptime assert conforms_to(type_of(inputs[i]), TileTensorable)
            comptime assert conforms_to(type_of(outputs[i]), TileTensorable)
            if (
                Int(inputs[i].shape()[0].value()) != total_rows
                or Int(inputs[i].shape().product()) != count
            ):
                raise Error(
                    t"mo.distributed.reducescatter.sum on dragonfly: input {i}"
                    t" differs in shape from input 0"
                )
            var _, rows = _reducescatter_rows(i, total_rows, num_devices)
            if (
                Int(outputs[i].shape()[0].value()) != rows
                or Int(outputs[i].shape().product()) != rows * row_elems
            ):
                raise Error(
                    t"mo.distributed.reducescatter.sum on dragonfly: output {i}"
                    t" is not rank {i}'s {rows} of {total_rows} rows"
                )
            # TODO(HWB-968): every rank receives the whole sum, `num_devices`
            # times the rows it keeps. Move only each rank's rows once a model
            # runs sequence-parallel on dragonfly.
            var buffer = dev_ctxs_input[i].enqueue_create_buffer[dtype](count)
            scratch.append(buffer)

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

        def make_out_ptr[i: Int]() {imm outputs} -> ElemPtr:
            comptime assert conforms_to(type_of(outputs[i]), TileTensorable)
            return (
                outputs[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )

        var in_ptrs = Array[RawPtr, num_devices](fill_with_unrolled=make_in_ptr)
        var out_ptrs = Array[ElemPtr, num_devices](
            fill_with_unrolled=make_out_ptr
        )
        var scratch_ptrs = Array[ElemPtr, num_devices](
            fill_with_unrolled=lambda [i]() {ref}: (
                scratch[i].unsafe_ptr().as_unsafe_any_origin()
            )
        )
        var reduced_ptrs = Array[RawPtr, num_devices](
            fill_with_unrolled=lambda [i](): (
                scratch_ptrs[i].unsafe_bitcast[NoneType]()
            )
        )

        allreduce_sum[dtype](in_ptrs, reduced_ptrs, counts, dev_ctxs_input)

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_copy[
            index: Int
        ]() raises {
            imm scratch_ptrs,
            imm out_ptrs,
            imm total_rows,
            imm row_elems,
            imm dev_ctxs_input,
        }:
            var start, rows = _reducescatter_rows(
                index, total_rows, num_devices
            )
            memcopy(
                scratch_ptrs[index].unsafe_offset(start * row_elems),
                out_ptrs[index],
                rows * row_elems,
                dev_ctxs_input[index],
            )

        _launch_per_device[num_devices](
            launch_copy, dev_ctxs_input, "reducescatter_sum"
        )
        # The collectives and the copies read the scratch buffers through raw
        # pointers, so they must stay allocated until every copy is enqueued.
        _ = scratch^
