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

from std.collections.string.string_span import _get_kgen_string
from std.sys import align_of
from std.utils import StaticTuple

from qaic_max.qshim import (
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_wait_on_multicast,
    QShimUdmaDescCommonAttrs,
    qshim_linear_udma_submit,
    QShim2DUdmaDescAttrs,
    qshim_2d_udma_submit,
    qshim_udma_wait,
    to_aic_jit_ptr,
)

# ===----------------------------------------------------------------------=== #
# Utilities
# ===----------------------------------------------------------------------=== #

comptime UINT16_MAX_U32: UInt32 = 65535

comptime NUM_NSPS: Int = 16


@inline(.always)
def static_alloc[
    type: AnyType,
    /,
    count: Int,
    *,
    alignment: Int = align_of[type](),
    name: StringSpan[ImmStaticOrigin],
]() -> Pointer[type, MutUnsafeUntrackedOrigin]:
    return {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string[name](),
            count=count.__mlir_index__(),
            _type=Pointer[type, MutUnsafeAnyOrigin]._mlir_kgen_pointer_type,
            alignment=alignment.__mlir_index__(),
        ]()
    }


def all_nsp_mask() -> UInt32:
    var mask: UInt32 = UInt32(1 << 0)  # Include NSP0 (sender)
    for i in range(1, NUM_NSPS):
        mask |= UInt32(1 << i)
    return mask


def compute_dst_mask[
    num_nsps: Int,
]() -> UInt32:
    var mask: UInt32 = UInt32(1 << 1)
    comptime for i in range(2, num_nsps):
        mask |= UInt32(1 << i)
    return mask


# ===----------------------------------------------------------------------=== #
# Multicast qshim utilities
# ===----------------------------------------------------------------------=== #


struct MulticastOps:
    comptime ALL_NSP_MASK = all_nsp_mask()

    @staticmethod
    @inline(.always)
    def _multicast[
        name: StringLiteral, *, num_nsps: Int = 16, root_nsp: Int = 0
    ](
        thread_id: UInt32,
        vtcm_addr: Pointer[UInt8, MutUnsafeAnyOrigin],
        vtcm_offset: UInt32,
        total_bytes: UInt32,
        syncpoint: UInt32,
        dst_nsp_mask: UInt32,
    ) -> UInt32:
        var offset = vtcm_offset

        # NOTE: Using global_alloc as standard alloc causing issues with the qshim multicast API.
        # Logs indicate that it is causing some double frees, leading to hangs.
        # Using global_alloc seems to resolve this issue, but it is not clear why.
        # This may be worth investigating further.

        var offsets = static_alloc[
            Pointer[UInt32, MutUnsafeAnyOrigin], num_nsps, name=name
        ]()

        comptime for i in range(num_nsps):
            if i == Int(root_nsp):
                offsets.unsafe_offset(i)[] = Pointer[
                    UInt32, MutUnsafeAnyOrigin
                ].unsafe_dangling()
            else:
                offsets.unsafe_offset(i)[] = Pointer(
                    to=offset
                ).as_unsafe_any_origin()

        return qshim_multicast_xfer(
            thread_id,
            vtcm_addr,
            offsets,
            dst_nsp_mask,
            syncpoint,
            total_bytes,
        )

    @staticmethod
    @inline(.always)
    def _multicast[
        name: StringLiteral, *, num_nsps: Int = 16, root_nsp: Int = 0
    ](
        thread_id: UInt32,
        vtcm_addr: Pointer[UInt8, MutUnsafeAnyOrigin],
        vtcm_offsets: StaticTuple[UInt32, num_nsps],
        tile_bytes: UInt32,
        syncpoint: UInt32,
        dst_nsp_mask: UInt32,
    ) -> UInt32:
        var offsets = static_alloc[
            Pointer[UInt32, MutUnsafeAnyOrigin], num_nsps, name=name
        ]()

        comptime for i in range(num_nsps):
            var offset = vtcm_offsets.get[i]()
            if i == Int(root_nsp):
                offsets.unsafe_offset(i)[] = Pointer[
                    UInt32, MutUnsafeAnyOrigin
                ].unsafe_dangling()
            else:
                offsets.unsafe_offset(i)[] = Pointer(
                    to=offset
                ).as_unsafe_any_origin()

        return qshim_multicast_xfer(
            thread_id,
            vtcm_addr,
            offsets,
            dst_nsp_mask,
            syncpoint,
            tile_bytes,
        )

    @staticmethod
    @inline(.always)
    def wait(syncpoint: UInt32) -> UInt32:
        return qshim_wait_on_multicast(syncpoint)

    @staticmethod
    @inline(.always)
    def sync_nsps() -> UInt32:
        return qshim_sync_nsps(Self.ALL_NSP_MASK)


# ===----------------------------------------------------------------------=== #
# DMA utilities
# ===----------------------------------------------------------------------=== #


struct DMAOps:
    @staticmethod
    @inline(.always)
    def submit_linear(
        thread_id: UInt32,
        src: Pointer[UInt8, MutUnsafeAnyOrigin],
        size: UInt32,
        dst: Pointer[UInt8, MutUnsafeAnyOrigin],
        require_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        """Submits a linear (1D) DMA transfer."""
        var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)
        var status: UInt32 = 0
        return qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(src),
            size,
            to_aic_jit_ptr(dst),
            Pointer(to=attrs),
            require_handle,
            Pointer(to=status),
        )

    @staticmethod
    @inline(.always)
    def submit_2d_linear_fallback(
        thread_id: UInt32,
        src: Pointer[UInt8, MutUnsafeAnyOrigin],
        dst: Pointer[UInt8, MutUnsafeAnyOrigin],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        require_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        """Emulates a 2D DMA transfer using a sequence of linear submits.

        Used as a fallback when height, width, or strides exceed 16 bits.
        """
        var last_handle: UInt32 = 0
        for i in range(Int(height)):
            var src_row = src.unsafe_offset(i * Int(src_stride_bytes))
            var dst_row = dst.unsafe_offset(i * Int(dst_stride_bytes))
            var bytes_done: UInt32 = 0
            while bytes_done < width_bytes:
                var chunk = width_bytes - bytes_done
                if chunk > UINT16_MAX_U32:
                    chunk = UINT16_MAX_U32

                var is_last = (i == Int(height) - 1) and (
                    bytes_done + chunk >= width_bytes
                )
                var submit_order: UInt32 = 0
                if is_last:
                    submit_order = order

                last_handle = Self.submit_linear(
                    thread_id,
                    src_row.unsafe_offset(Int(bytes_done)),
                    chunk,
                    dst_row.unsafe_offset(Int(bytes_done)),
                    is_last and require_handle,
                    submit_order,
                )
                bytes_done = bytes_done + chunk
        return last_handle

    @staticmethod
    def submit_2d_unsafe(
        thread_id: UInt32,
        src: Pointer[UInt8, MutUnsafeAnyOrigin],
        dst: Pointer[UInt8, MutUnsafeAnyOrigin],
        height: UInt32,
        width: UInt32,
        dst_stride: UInt32,
        src_stride: UInt32,
        requires_handle: Bool,
        order: UInt32 = 1,
    ) -> UInt32:
        var common_attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)
        var dma_attrs = QShim2DUdmaDescAttrs(
            desc_type_reserved=0,
            height_width=(height) | (width << 16),
            dest_stride_src_stride=(dst_stride) | (src_stride << 16),
            reserved=0,
            common_attrs=Pointer(to=common_attrs),
        )
        var status: UInt32 = 0
        return qshim_2d_udma_submit(
            thread_id,
            to_aic_jit_ptr(src),
            to_aic_jit_ptr(dst),
            Pointer(to=dma_attrs),
            requires_handle,
            Pointer(to=status),
        )

    @staticmethod
    @inline(.always)
    def submit_2d_tall(
        thread_id: UInt32,
        src: Pointer[UInt8, MutUnsafeAnyOrigin],
        dst: Pointer[UInt8, MutUnsafeAnyOrigin],
        height: UInt32,
        width: UInt32,
        dst_stride: UInt32,
        src_stride: UInt32,
        require_handle: Bool,
        order: UInt32 = 1,
    ) -> UInt32:
        """Submits a 2D DMA transfer, splitting into multiple submits if height > 16 bits.
        """
        var i: UInt32 = 0
        var dma_handle: UInt32 = 0
        while i < height:
            var dst_row = dst.unsafe_offset(Int(i * dst_stride))
            var src_row = src.unsafe_offset(Int(i * src_stride))

            var rows_this_iter = height - i
            if rows_this_iter > UINT16_MAX_U32:
                rows_this_iter = UINT16_MAX_U32

            var last_iter = i + rows_this_iter >= height
            var order: UInt32 = 0
            if last_iter:
                order = 1

            dma_handle = DMAOps.submit_2d_unsafe(
                thread_id,
                src_row,
                dst_row,
                rows_this_iter,
                width,
                dst_stride,
                src_stride,
                last_iter,
                order,
            )
            i = i + rows_this_iter

        return dma_handle

    @staticmethod
    def nsp_dma_submit(
        thread_id: UInt32,
        src_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
        dst_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
        height: UInt32,
        width: UInt32,
        dest_stride: UInt32,
        src_stride: UInt32,
        udma_desc_attrs_order: UInt32,
    ) -> UInt32:
        """Submits a 2D DMA transfer, falling back to linear submits if needed.

        Uses a single native 2D descriptor when height, width, and strides all
        fit in 16 bits. Falls back to a sequence of linear submits otherwise.
        """
        if (
            dest_stride <= UINT16_MAX_U32
            and src_stride <= UINT16_MAX_U32
            and height <= UINT16_MAX_U32
        ):
            return DMAOps.submit_2d_unsafe(
                thread_id,
                src_ptr,
                dst_ptr,
                height,
                width,
                dest_stride,
                src_stride,
                True,
                udma_desc_attrs_order,
            )

        # Fallback: only height exceeds 16-bit limits => split into multiple 2D DMAs.
        if (
            height > UINT16_MAX_U32
            and width <= UINT16_MAX_U32
            and src_stride <= UINT16_MAX_U32
            and dest_stride <= UINT16_MAX_U32
        ):
            return DMAOps.submit_2d_tall(
                thread_id,
                src_ptr,
                dst_ptr,
                height,
                width,
                dest_stride,
                src_stride,
                True,
                udma_desc_attrs_order,
            )

        return DMAOps.submit_2d_linear_fallback(
            thread_id,
            src_ptr,
            dst_ptr,
            height,
            width,
            dest_stride,
            src_stride,
            True,
            udma_desc_attrs_order,
        )

    @staticmethod
    def wait(handle: UInt32) -> UInt32:
        return qshim_udma_wait(handle)


# ===----------------------------------------------------------------------=== #
# Double buffer state
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct DoubleBufferState(TrivialRegisterPassable):
    var prev: Int
    var curr: Int
    var next: Int

    def __init__(out self):
        self.prev = 1
        self.curr = 0
        self.next = 1

    def toggle(mut self):
        self.prev = self.curr
        self.curr = self.next
        self.next = self.prev
