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
"""Rank-generic TileTensor DMA operations for Dragonfly kernels."""

from std.memory import AddressSpace
from std.sys import size_of

from layout import TileTensor

from qaic_max.dma import DMAOps


@fieldwise_init
struct _CoalescedAxes[Rank: Int](Copyable, Movable):
    """Contiguous-axis view shared by a source and destination tensor."""

    var dim: Array[Int, Self.Rank]
    var src_stride: Array[Int, Self.Rank]
    var dst_stride: Array[Int, Self.Rank]
    var count: Int


@inline(.always)
def _coalesce_axes[
    Rank: Int
](
    dst_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
    src_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
) -> _CoalescedAxes[Rank]:
    """Fuses adjacent axes that are contiguous in both tensors."""
    var dim = Array[Int, Rank](uninitialized=True)
    var src_stride = Array[Int, Rank](uninitialized=True)
    var dst_stride = Array[Int, Rank](uninitialized=True)

    dim[0] = Int(dst_tensor.dim(Rank - 1))
    src_stride[0] = Int(src_tensor.dynamic_stride(Rank - 1))
    dst_stride[0] = Int(dst_tensor.dynamic_stride(Rank - 1))
    var count = 1

    comptime for ii in range(Rank - 1):
        var axis = Rank - 2 - ii
        var axis_dim = Int(dst_tensor.dim(axis))
        var src_axis_stride = Int(src_tensor.dynamic_stride(axis))
        var dst_axis_stride = Int(dst_tensor.dynamic_stride(axis))
        var inner = count - 1

        if axis_dim == 1 or (
            src_axis_stride == dim[inner] * src_stride[inner]
            and dst_axis_stride == dim[inner] * dst_stride[inner]
        ):
            dim[inner] *= axis_dim
        else:
            dim[count] = axis_dim
            src_stride[count] = src_axis_stride
            dst_stride[count] = dst_axis_stride
            count += 1

    return _CoalescedAxes[Rank](
        dim=dim^,
        src_stride=src_stride^,
        dst_stride=dst_stride^,
        count=count,
    )


@inline(.always)
def _assert_unit_inner_stride[
    Rank: Int
](tensor: TileTensor[_, origin=MutAnyOrigin, ...]):
    comptime if tensor.stride_known:
        comptime assert (
            tensor.static_stride[Rank - 1] == 1
        ), "innermost tensor dimension must have unit stride"
    else:
        assert (
            Int(tensor.dynamic_stride(Rank - 1)) == 1
        ), "innermost tensor dimension must have unit stride"


@inline(.always)
def _fire_dma[
    Rank: Int
](
    axes: _CoalescedAxes[Rank],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    dtype_size: Int,
    thread_id: UInt32,
    requested_order: UInt32,
) -> UInt32:
    if axes.count == 1:
        return DMAOps.submit_linear_copy(
            thread_id,
            src,
            axes.dim[0] * dtype_size,
            dst,
            requested_order,
        )

    comptime if Rank > 1:
        var height = axes.dim[1]
        var width_bytes = axes.dim[0] * dtype_size
        var src_stride_bytes = axes.src_stride[1] * dtype_size
        var dst_stride_bytes = axes.dst_stride[1] * dtype_size

        var outer_count = 1
        for axis in range(2, axes.count):
            outer_count *= axes.dim[axis]

        var handle: UInt32 = 0

        for outer in range(outer_count):
            var src_offset = 0
            var dst_offset = 0
            var rem = outer
            for axis in range(2, axes.count):
                var coord = rem % axes.dim[axis]
                rem //= axes.dim[axis]
                src_offset += coord * axes.src_stride[axis]
                dst_offset += coord * axes.dst_stride[axis]

            handle = DMAOps.submit_2d_region(
                thread_id,
                src.unsafe_offset(src_offset * dtype_size),
                dst.unsafe_offset(dst_offset * dtype_size),
                UInt32(height),
                UInt32(width_bytes),
                UInt32(dst_stride_bytes),
                UInt32(src_stride_bytes),
                outer + 1 == outer_count,
                outer_count > 1,
                requested_order,
            )
        return handle

    return 0


@inline(.always)
def copy(
    dst_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
    src_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
    thread_id: UInt32,
    order: UInt32 = 0,
) -> UInt32:
    """Copies an identically shaped and typed TileTensor via UDMA.

    The supported directions are DDR to DDR, DDR to VTCM, and VTCM to DDR.
    The innermost dimension must be contiguous; outer dimensions may be padded
    and are coalesced when both tensors permit it.
    """
    comptime Rank = dst_tensor.rank
    comptime dtype_size = size_of[type_of(src_tensor).dtype]()

    comptime assert Rank >= 1, "DMA copy requires rank >= 1"
    comptime assert (
        Rank == type_of(src_tensor).rank
    ), "source and destination ranks must match"
    comptime assert (
        type_of(dst_tensor).dtype == type_of(src_tensor).dtype
    ), "source and destination dtypes must match"
    comptime assert (
        (
            dst_tensor.address_space == AddressSpace.shared
            and src_tensor.address_space == AddressSpace.generic
        )
        or (
            dst_tensor.address_space == AddressSpace.generic
            and src_tensor.address_space == AddressSpace.shared
        )
        or (
            dst_tensor.address_space == AddressSpace.generic
            and src_tensor.address_space == AddressSpace.generic
        )
    ), "unsupported DMA direction; expected DDR -> DDR or DDR <-> VTCM"

    comptime for axis in range(Rank):
        assert Int(dst_tensor.dim(axis)) == Int(
            src_tensor.dim(axis)
        ), "source and destination shapes must match"
        assert (
            Int(dst_tensor.dim(axis)) > 0
        ), "DMA copy dimensions must be positive"
        assert (
            Int(dst_tensor.dynamic_stride(axis)) > 0
        ), "destination strides must be positive"
        assert (
            Int(src_tensor.dynamic_stride(axis)) > 0
        ), "source strides must be positive"

    _assert_unit_inner_stride[Rank](src_tensor)
    _assert_unit_inner_stride[Rank](dst_tensor)

    var unsafe_src = src_tensor.as_unsafe_any_origin()
    var unsafe_dst = dst_tensor.as_unsafe_any_origin()
    var src = (
        unsafe_src.unsafe_ptr()
        .unsafe_bitcast[UInt8]()
        .unsafe_address_space_cast[AddressSpace.generic]()
    )
    var dst = (
        unsafe_dst.unsafe_ptr()
        .unsafe_bitcast[UInt8]()
        .unsafe_address_space_cast[AddressSpace.generic]()
    )
    var axes = _coalesce_axes[Rank](dst_tensor, src_tensor)

    return _fire_dma[Rank](axes, src, dst, dtype_size, thread_id, order)


@inline(.always)
def copy_async(
    dst_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
    src_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
    thread_id: UInt32,
) -> UInt32:
    """Submits a copy that may overlap DMA work already in flight.

    The returned handle covers every descriptor generated for this logical
    copy. Call `wait` before consuming the destination.
    """
    return copy(dst_tensor, src_tensor, thread_id, 0)


@inline(.always)
def copy_sync(
    dst_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
    src_tensor: TileTensor[_, origin=MutAnyOrigin, ...],
    thread_id: UInt32,
) -> UInt32:
    """Submits a copy ordered after all DMA work already in flight.

    The returned handle covers every descriptor generated for this logical
    copy. Call `wait` before consuming the destination.
    """
    return copy(dst_tensor, src_tensor, thread_id, 1)


@inline(.always)
def wait(handle: UInt32) -> UInt32:
    """Waits for a handle returned by `copy`, `copy_async`, or `copy_sync`."""
    return DMAOps.wait(handle)
