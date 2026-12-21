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

from std.sys import size_of

from .qshim import (
    AicJitPtr,
    QShim2DUdmaDescAttrs,
    QShimUdmaDescCommonAttrs,
    qshim_2d_udma_submit,
    qshim_linear_udma_submit,
    qshim_udma_wait,
    to_aic_jit_ptr,
)
from .target import HVX_VECTOR_SIZE

comptime UINT16_MAX_U32: UInt32 = 65535


enum DMAPointerSource(Equatable, TrivialRegisterPassable, Writable):
    """Where a `DMAPointer`'s address came from."""

    case pointer
    """An NSP pointer, to DDR or VTCM, so always a 32-bit address."""

    case jit_ptr
    """An `AicJitPtr` kernel argument."""


trait DMAAddress:
    """A UDMA address whose source the launch checks."""

    comptime pointer_source: DMAPointerSource
    """Where the address came from."""


struct DMAPointer[T: AnyType = UInt8, source: DMAPointerSource = .jit_ptr](
    DMAAddress, TrivialRegisterPassable
):
    """A UDMA source or destination address in the qshim `AicJitPtr` ABI,
    to elements of `T`.

    Converts implicitly from a device pointer, so `DMAOps` callers can pass
    either. A kernel can declare a `DMAPointer[T]` parameter, which a device
    buffer fills with its full 64-bit address: the launch maps the buffer as
    HSV39 where the part supports it.

    Parameters:
        T: The element type.
        source: Where the address came from.
    """

    comptime pointer_source = Self.source

    var addr: AicJitPtr
    """The device address."""

    @implicit
    @inline(.always)
    def __init__(out self: DMAPointer[Self.T, .pointer], p: Pointer[Self.T, _]):
        """Converts a device pointer.

        Args:
            p: The pointer to convert.
        """
        self.addr = to_aic_jit_ptr(p.unsafe_bitcast[UInt8]())

    @inline(.always)
    def __init__(out self: DMAPointer[Self.T, .jit_ptr], *, jit_ptr: AicJitPtr):
        """Wraps an `AicJitPtr` kernel argument.

        Not implicit, since any `UInt64` would then pass as an address.

        Args:
            jit_ptr: The device address.
        """
        self.addr = jit_ptr

    @doc_hidden
    @inline(.always)
    def __init__(out self, *, unsafe_addr: AicJitPtr):
        self.addr = unsafe_addr

    @inline(.always)
    def unsafe_offset(self, offset: Int) -> Self:
        """Returns the address `offset` elements of `T` past this one.

        Args:
            offset: The non-negative element offset.

        Returns:
            The offset address.
        """
        return {unsafe_addr = self.addr + AicJitPtr(offset * size_of[Self.T]())}

    @inline(.always)
    def unsafe_bitcast[U: AnyType](self) -> DMAPointer[U, Self.source]:
        """Returns the same address, to elements of `U`.

        Parameters:
            U: The new element type.

        Returns:
            The address as a `DMAPointer` to `U`.
        """
        return {unsafe_addr = self.addr}


struct DMAOps:
    @staticmethod
    @inline(.always)
    def _descriptor_order(
        requested_order: UInt32,
        is_last: Bool,
        has_multiple_submits: Bool,
    ) -> UInt32:
        """Returns ordering attributes for one descriptor in a logical copy.

        Ordered copies put an ordering point on every descriptor so none can
        bypass DMA work submitted before the logical copy. Unordered split
        copies make only the final descriptor an ordering point, so its handle
        covers all earlier descriptors in that logical copy.
        """
        if (requested_order & UInt32(1)) != UInt32(0):
            return requested_order
        if is_last and has_multiple_submits:
            return requested_order | UInt32(1)
        return requested_order

    @staticmethod
    @inline(.always)
    def _fits_native_2d_descriptor(
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
    ) -> Bool:
        """Returns whether every packed native 2-D field fits in 16 bits."""
        return (
            height <= UINT16_MAX_U32
            and width_bytes <= UINT16_MAX_U32
            and dst_stride_bytes <= UINT16_MAX_U32
            and src_stride_bytes <= UINT16_MAX_U32
        )

    @staticmethod
    @inline(.always)
    def submit_linear(
        thread_id: UInt32,
        src: DMAPointer[_, _],
        size: UInt32,
        dst: DMAPointer[_, _],
        requires_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)
        var status: UInt32 = 0

        return qshim_linear_udma_submit(
            thread_id,
            src.addr,
            size,
            dst.addr,
            Pointer(to=attrs),
            requires_handle,
            Pointer(to=status),
        )

    @staticmethod
    @inline(.always)
    def submit_linear_copy(
        thread_id: UInt32,
        src: DMAPointer[_, _],
        size_bytes: Int,
        dst: DMAPointer[_, _],
        order: UInt32,
        requires_handle: Bool = True,
    ) -> UInt32:
        """Submits a logical linear copy in descriptor-sized chunks.

        With `requires_handle=False` no descriptor asks for a handle: use it
        for all but the last copy of a burst."""
        # Whole vectors, so every descriptor of a split copy keeps the
        # copy's own alignment.
        var max_chunk = Int(UINT16_MAX_U32) // HVX_VECTOR_SIZE * HVX_VECTOR_SIZE
        var has_multiple_submits = size_bytes > max_chunk
        var bytes_done = 0
        var handle: UInt32 = 0

        while bytes_done < size_bytes:
            var chunk = min(max_chunk, size_bytes - bytes_done)
            var is_last = bytes_done + chunk >= size_bytes
            handle = Self.submit_linear(
                thread_id,
                src.unsafe_bitcast[UInt8]().unsafe_offset(bytes_done),
                UInt32(chunk),
                dst.unsafe_bitcast[UInt8]().unsafe_offset(bytes_done),
                is_last and requires_handle,
                Self._descriptor_order(order, is_last, has_multiple_submits),
            )
            bytes_done += chunk

        return handle

    @staticmethod
    @inline(.always)
    def submit_linear_burst(
        thread_id: UInt32,
        src: DMAPointer[_, _],
        size_bytes: Int,
        dst: DMAPointer[_, _],
        is_last: Bool,
    ) -> UInt32:
        """Submits one copy of a burst: only the last takes a handle and orders
        after the earlier ones, so waiting on it covers the whole burst."""
        return Self.submit_linear_copy(
            thread_id,
            src,
            size_bytes,
            dst,
            UInt32(1) if is_last else UInt32(0),
            is_last,
        )

    @staticmethod
    def submit_2d_unsafe(
        thread_id: UInt32,
        src: DMAPointer[_, _],
        dst: DMAPointer[_, _],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        requires_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        var common_attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)
        var attrs = QShim2DUdmaDescAttrs(
            desc_type_reserved=0,
            height_width=height | (width_bytes << 16),
            dest_stride_src_stride=dst_stride_bytes | (src_stride_bytes << 16),
            reserved=0,
            common_attrs=Pointer(to=common_attrs),
        )
        var status: UInt32 = 0

        var handle = qshim_2d_udma_submit(
            thread_id,
            src.addr,
            dst.addr,
            Pointer(to=attrs),
            requires_handle,
            Pointer(to=status),
        )
        # qshim reads `common_attrs` through `attrs`, and the erased origin
        # hides that use: without this, its lifetime ends before the call and
        # its initializing store is dropped.
        _ = common_attrs
        return handle

    @staticmethod
    def submit_2d_tall(
        thread_id: UInt32,
        src: DMAPointer[_, _],
        dst: DMAPointer[_, _],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        requires_handle: Bool,
        order: UInt32,
        is_final_region: Bool = True,
        has_other_regions: Bool = False,
    ) -> UInt32:
        var row: UInt32 = 0
        var handle: UInt32 = 0
        var has_multiple_submits = has_other_regions or height > UINT16_MAX_U32

        while row < height:
            var rows_this_submit = height - row
            if rows_this_submit > UINT16_MAX_U32:
                rows_this_submit = UINT16_MAX_U32

            var is_last = is_final_region and (row + rows_this_submit >= height)
            var submit_order = Self._descriptor_order(
                order, is_last, has_multiple_submits
            )

            handle = Self.submit_2d_unsafe(
                thread_id,
                src.unsafe_bitcast[UInt8]().unsafe_offset(
                    Int(row * src_stride_bytes)
                ),
                dst.unsafe_bitcast[UInt8]().unsafe_offset(
                    Int(row * dst_stride_bytes)
                ),
                rows_this_submit,
                width_bytes,
                dst_stride_bytes,
                src_stride_bytes,
                is_last and requires_handle,
                submit_order,
            )

            row = row + rows_this_submit

        return handle

    @staticmethod
    def submit_2d_linear_fallback(
        thread_id: UInt32,
        src: DMAPointer[_, _],
        dst: DMAPointer[_, _],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        requires_handle: Bool,
        order: UInt32,
        is_final_region: Bool = True,
        has_other_regions: Bool = False,
    ) -> UInt32:
        var handle: UInt32 = 0
        var has_multiple_submits = (
            has_other_regions
            or height > UInt32(1)
            or width_bytes > UINT16_MAX_U32
        )

        for row in range(Int(height)):
            var bytes_done: UInt32 = 0
            while bytes_done < width_bytes:
                var chunk = width_bytes - bytes_done
                if chunk > UINT16_MAX_U32:
                    chunk = UINT16_MAX_U32

                var is_last = (
                    is_final_region
                    and row == Int(height) - 1
                    and bytes_done + chunk >= width_bytes
                )

                var submit_order = Self._descriptor_order(
                    order, is_last, has_multiple_submits
                )

                handle = Self.submit_linear(
                    thread_id,
                    src.unsafe_bitcast[UInt8]().unsafe_offset(
                        row * Int(src_stride_bytes) + Int(bytes_done)
                    ),
                    chunk,
                    dst.unsafe_bitcast[UInt8]().unsafe_offset(
                        row * Int(dst_stride_bytes) + Int(bytes_done)
                    ),
                    is_last and requires_handle,
                    submit_order,
                )

                bytes_done = bytes_done + chunk

        return handle

    @staticmethod
    def submit_2d_region(
        thread_id: UInt32,
        src_ptr: DMAPointer[_, _],
        dst_ptr: DMAPointer[_, _],
        height: UInt32,
        width: UInt32,
        dest_stride: UInt32,
        src_stride: UInt32,
        is_final_region: Bool,
        has_other_regions: Bool,
        order: UInt32,
    ) -> UInt32:
        """Submits one region belonging to a potentially larger logical copy."""
        if Self._fits_native_2d_descriptor(
            height, width, dest_stride, src_stride
        ):
            return DMAOps.submit_2d_unsafe(
                thread_id,
                src_ptr,
                dst_ptr,
                height,
                width,
                dest_stride,
                src_stride,
                is_final_region,
                Self._descriptor_order(
                    order, is_final_region, has_other_regions
                ),
            )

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
                order,
                is_final_region,
                has_other_regions,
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
            order,
            is_final_region,
            has_other_regions,
        )

    @staticmethod
    def submit_2d(
        thread_id: UInt32,
        src_ptr: DMAPointer[_, _],
        dst_ptr: DMAPointer[_, _],
        height: UInt32,
        width: UInt32,
        dest_stride: UInt32,
        src_stride: UInt32,
        order: UInt32,
    ) -> UInt32:
        """Submits a 2D DMA transfer, falling back to linear submits if needed.

        Uses one native descriptor when all packed fields fit in 16 bits.
        Splits a tall transfer into native 2-D descriptors when only its height
        exceeds that limit, and uses chunked linear descriptors otherwise.
        """
        return DMAOps.submit_2d_region(
            thread_id,
            src_ptr,
            dst_ptr,
            height,
            width,
            dest_stride,
            src_stride,
            True,
            False,
            order,
        )

    @staticmethod
    @inline(.always)
    def wait(handle: UInt32) -> UInt32:
        return qshim_udma_wait(handle)
