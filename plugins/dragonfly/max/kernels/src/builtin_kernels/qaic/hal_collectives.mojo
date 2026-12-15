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
"""The dragonfly collectives under the HAL `DeviceContext`.

`allreduce`, `allgather` and `broadcast` call these when `HAL_DEVICE_CONTEXT` is
set. Each rank's communicator lives on its plugin context.
"""

from std.sys.info import CompilationTarget

from max._driver.max_license.hal.plugins import ContextHandle
from max.gpu.host import DeviceContext, DeviceContextArray

from qaic_max.hal.extensions import (
    DragonflyCollectives,
    DragonflyCommHandle,
    SupportsDragonflyCollectivesV1,
)

from .qccl_comms import _launch_per_device
from .utils import memcopy


def _collectives[
    target: CompilationTarget, //
](ctx: DeviceContext[target]) raises -> DragonflyCollectives:
    var hal = ctx.unwrap_hal()
    comptime Ext = type_of(hal._context[].extensions())
    comptime if conforms_to(Ext, SupportsDragonflyCollectivesV1):
        return rebind[DragonflyCollectives](
            hal._context[].extensions().dragonfly_collectives()
        )
    else:
        raise Error("dragonfly collectives need the dragonfly HAL plugin")


@inline(.always)
def _address(ptr: Pointer[NoneType, _]) -> UInt64:
    return UInt64(Int(ptr))


def _comm_for_rank[
    n_ranks: Int
](dev_ctxs: DeviceContextArray, rank: Int) raises -> DragonflyCommHandle:
    var hal = dev_ctxs[rank].unwrap_hal()
    var contexts = Array[ContextHandle, n_ranks](
        fill=hal._context[]._core[]._handle
    )
    comptime for r in range(n_ranks):
        contexts[r] = dev_ctxs[r].unwrap_hal()._context[]._core[]._handle
    return _collectives(dev_ctxs[rank]).comm(
        hal._context[]._core[]._raw[], contexts, rank
    )


def hal_allreduce_sum[
    num_devices: Int,
    in_origin: MutOrigin,
    out_origin: MutOrigin,
    //,
    dtype: DType,
](
    in_ptrs: Array[Pointer[NoneType, in_origin], num_devices],
    out_ptrs: Array[Pointer[NoneType, out_origin], num_devices],
    counts: Array[Int, num_devices],
    dev_ctxs_input: DeviceContextArray,
) raises:
    """Runs `allreduce_sum` under the HAL `DeviceContext`.

    Parameters:
        num_devices: Number of participating ranks.
        in_origin: Origin of the input pointers.
        out_origin: Origin of the output pointers.
        dtype: Element type of the buffers.

    Args:
        in_ptrs: Per-rank input device pointers.
        out_ptrs: Per-rank output device pointers.
        counts: Per-rank element counts.
        dev_ctxs_input: Device contexts for the participating ranks, in rank
            order.
    """

    @inline(.always)
    def launch[
        index: Int
    ]() raises {imm in_ptrs, imm out_ptrs, imm counts, imm dev_ctxs_input,}:
        var ctx = dev_ctxs_input[index]
        var comm = _comm_for_rank[num_devices](dev_ctxs_input, index)
        var hal = ctx.unwrap_hal()
        _collectives(ctx).all_reduce_sum[dtype](
            hal._context[]._core[]._raw[],
            hal._stream[]._queue._handle,
            comm,
            _address(in_ptrs[index]),
            _address(out_ptrs[index]),
            counts[index],
        )

    _launch_per_device[num_devices](launch, dev_ctxs_input, "allreduce_sum")


def hal_allgather[
    num_devices: Int,
    num_outputs: Int,
    in_origin: MutOrigin,
    out_origin: MutOrigin,
    //,
    dtype: DType,
](
    in_ptrs: Array[Pointer[NoneType, in_origin], num_devices],
    out_ptrs: Array[Pointer[NoneType, out_origin], num_outputs],
    counts: Array[Int, num_devices],
    dev_ctxs_input: DeviceContextArray,
) raises:
    """Runs `mo.distributed.allgather` under the HAL `DeviceContext`.

    Parameters:
        num_devices: Number of participating ranks.
        num_outputs: `num_devices * num_devices`, flattened device-major.
        in_origin: Origin of the input pointers.
        out_origin: Origin of the output pointers.
        dtype: Element type of the buffers.

    Args:
        in_ptrs: Per-rank input device pointers.
        out_ptrs: Device `i`'s destination for rank `r` at
            `out_ptrs[i * num_devices + r]`.
        counts: Per-rank element counts.
        dev_ctxs_input: Device contexts for the participating ranks, in rank
            order.
    """
    comptime assert num_outputs == num_devices * num_devices

    @inline(.always)
    def launch[
        index: Int
    ]() raises {imm in_ptrs, imm out_ptrs, imm counts, imm dev_ctxs_input,}:
        var ctx = dev_ctxs_input[index]
        var comm = _comm_for_rank[num_devices](dev_ctxs_input, index)

        var dsts = Array[UInt64, num_devices](fill=0)
        comptime for r in range(num_devices):
            dsts[r] = _address(out_ptrs[index * num_devices + r])

        # The gather fills only the peer slots, so copy this rank's own slot
        # first.
        # `memcopy` takes `MutUnsafeAnyOrigin` pointers.
        memcopy(
            in_ptrs[index]
            .unsafe_bitcast[Scalar[dtype]]()
            .unsafe_origin_cast[MutUnsafeAnyOrigin](),
            out_ptrs[index * num_devices + index]
            .unsafe_bitcast[Scalar[dtype]]()
            .unsafe_origin_cast[MutUnsafeAnyOrigin](),
            counts[index],
            ctx,
        )
        var hal = ctx.unwrap_hal()
        _collectives(ctx).all_gather[dtype](
            hal._context[]._core[]._raw[],
            hal._stream[]._queue._handle,
            comm,
            dsts,
            counts[index],
        )

    _launch_per_device[num_devices](launch, dev_ctxs_input, "allgather")


def hal_broadcast[
    num_devices: Int,
    out_origin: MutOrigin,
    //,
    dtype: DType,
    root: Int,
](
    in_ptr: Pointer[NoneType, _],
    out_ptrs: Array[Pointer[NoneType, out_origin], num_devices],
    count: Int,
    dev_ctxs_input: DeviceContextArray,
) raises:
    """Runs `mo.distributed.broadcast` under the HAL `DeviceContext`.

    Parameters:
        num_devices: Number of participating ranks.
        out_origin: Origin of the output pointers.
        dtype: Element type of the buffers.
        root: The rank whose input is broadcast.

    Args:
        in_ptr: The root's input device pointer.
        out_ptrs: Per-rank output device pointers.
        count: Number of elements.
        dev_ctxs_input: Device contexts for the participating ranks, in rank
            order.
    """

    @inline(.always)
    def launch[
        index: Int
    ]() raises {imm in_ptr, imm out_ptrs, imm count, imm dev_ctxs_input,}:
        var ctx = dev_ctxs_input[index]
        var comm = _comm_for_rank[num_devices](dev_ctxs_input, index)
        # Only the root's source is read, so peers pass their own output.
        var src = _address(out_ptrs[index])
        comptime if index == root:
            src = _address(in_ptr)
        var hal = ctx.unwrap_hal()
        _collectives(ctx).broadcast[dtype](
            hal._context[]._core[]._raw[],
            hal._stream[]._queue._handle,
            comm,
            src,
            _address(out_ptrs[index]),
            count,
            UInt32(root),
        )

    _launch_per_device[num_devices](launch, dev_ctxs_input, "broadcast")
