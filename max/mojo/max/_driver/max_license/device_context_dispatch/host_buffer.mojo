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
"""Dispatching `HostBuffer`."""

from std.format import Writer
from std.memory import ArcPointer, Pointer
from std.sys import is_gpu, size_of
from std.utils._serialize import _serialize_elements

from max._driver.max_license.hal import Buffer
from max.gpu.host._legacy.device_context import LegacyHostBuffer
from .device_context import use_legacy_backend
from .host_types import Device
from max._driver.max_license.device_context_dispatch.device_context import (
    DeviceContext,
)
from max._driver.max_license.device_context_dispatch.device_buffer import (
    DeviceBuffer,
    _sub_buffer_byte_range,
)


# Buffers of this many elements or more are written in the compact form.
comptime _COMPACT_WRITE_SIZE = 1000


def _write_elements[
    dtype: DType
](buf: HostBuffer[dtype], mut writer: Some[Writer]):
    """Writes the elements of a buffer as a bracketed, comma-separated list.

    A buffer of `_COMPACT_WRITE_SIZE` elements or more is written as its
    first and last three elements around an ellipsis.

    Parameters:
        dtype: The element data type.

    Args:
        buf: The buffer to write the elements of.
        writer: The writer to output the formatted elements to.
    """

    def serialize[T: Writable](val: T) {mut writer}:
        writer.write(val)

    var size = len(buf)
    if size < _COMPACT_WRITE_SIZE:
        writer.write("[")
        _serialize_elements(buf.unsafe_ptr(), size, serialize)
        writer.write("]")
    else:
        _serialize_elements[compact=True](buf.unsafe_ptr(), size, serialize)


@fieldwise_init
struct _HostBufferInner(Movable):
    """Refcountable wrapper around a pinned-host HAL `Buffer`.

    Owns the pinned `Buffer`, which holds its `Context`, so destruction can
    call `Context.free_host_pinned`. Caches the host pointer up front so
    `unsafe_ptr` / `__getitem__` / `__setitem__` are non-raising.
    """

    var _buffer: Buffer.Unknown
    var _host_ptr: Pointer[UInt8, MutUnsafeUntrackedOrigin]
    # For sub-buffer views: keeps the parent allocation alive for the view's
    # lifetime. A view's `_buffer` is a non-owning wrapper over the parent's
    # pinned memory, so it is released with `free_sync`, not freed.
    var _parent: Optional[ArcPointer[_HostBufferInner]]

    def __deinit__(deinit self):
        var context = self._buffer._context
        if self._parent:
            try:
                context[].free_sync(self._buffer^)
            except e:
                print("warning: free_sync failed:", e)
            # Release the parent only after the view's wrapper is freed.
            _ = self._parent^
            return
        try:
            context[].free_host_pinned(self._buffer^)
        except e:
            print("warning: free_host_pinned failed:", e)


@fieldwise_init
struct _HALHostBuffer[dtype: DType](ImplicitlyCopyable, Movable):
    """The state of a `HostBuffer` on the HAL backend."""

    var _ctx: DeviceContext.Unknown
    var _inner: ArcPointer[_HostBufferInner]


struct HostBuffer[dtype: DType](ImplicitlyCopyable, Sized, Writable):
    """Represents a block of host-resident storage. For GPU devices, a host
    buffer is allocated in the host's global memory.

    To allocate a `HostBuffer`, use one of the methods provided by
    `DeviceContext`, such as
    [`enqueue_create_host_buffer()`](/api/mojo/max/gpu/host/device_context/DeviceContext/#enqueue_create_host_buffer).

    Parameters:
        dtype: Data type to be stored in the buffer.
    """

    # ===-------------------------------------------------------------------===#
    # Backend selection
    # ===-------------------------------------------------------------------===#

    comptime _Legacy = LegacyHostBuffer[Self.dtype]
    comptime _HAL = _HALHostBuffer[Self.dtype]
    comptime _Impl = Self._Legacy if use_legacy_backend() else Self._HAL

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _impl: Self._Impl

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    def __init__(out self, ctx: DeviceContext, size: Int) raises:
        """This init takes in a constructed `DeviceContext` and schedules an
        owned buffer allocation using the stream in the device context.
        """
        comptime guard not use_legacy_backend() else:
            self._impl = Self._Legacy(
                ctx._impl,
                size=size,
            )
            return

        var byte_size = UInt64(size * size_of[Self.dtype]())
        var buffer = ctx._impl._context[].alloc_host_pinned(byte_size)
        # `Pointer` is non-nullable, so an empty buffer gets a dangling
        # address, as an empty `DeviceBuffer` does.
        # SAFETY: Nothing reads or writes through the pointer of an empty
        # buffer.
        var host_ptr = Self._HostPtr.unsafe_dangling().unsafe_bitcast[UInt8]()
        if byte_size > 0:
            host_ptr = ctx._impl._context[].memory_get_host_address[
                MutUnsafeUntrackedOrigin
            ](buffer)
        self._impl = Self._HAL(
            ctx.copy().into_unknown_target(),
            ArcPointer(
                _HostBufferInner(buffer^.into_unknown_target(), host_ptr, None)
            ),
        )

    @doc_hidden
    def __init__(
        out self,
        ctx: DeviceContext,
        host_ptr: Self._HostPtr,
        size: Int,
        *,
        owning: Bool,
    ):
        """Constructs a `HostBuffer` that wraps an externally-managed pointer.

        Args:
            ctx: The device context the pointer belongs to.
            host_ptr: The host pointer to wrap.
            size: Number of elements addressable through the pointer.
            owning: Whether releasing this buffer should free the pointer.
        """
        comptime assert use_legacy_backend(), (
            "wrapping an external host pointer is only available on the"
            " legacy DeviceContext"
        )
        self._impl = Self._Legacy(
            ctx._impl,
            host_ptr,
            size,
            owning=owning,
        )

    def __init__(out self, *, var _impl: Self._Impl):
        """Wraps an already-constructed backend buffer.

        Args:
            _impl: The backend buffer to take ownership of.
        """
        self._impl = _impl^

    # ===-------------------------------------------------------------------===#
    # Aliases
    # ===-------------------------------------------------------------------===#

    comptime _HostPtr = Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]

    # ===-------------------------------------------------------------------===#
    # Escape hatches
    # ===-------------------------------------------------------------------===#

    def unwrap_legacy(self) -> Self._Legacy:
        """Returns the underlying legacy buffer.

        Only valid in a build whose backend is the legacy one.

        Returns:
            The legacy buffer this wrapper holds.
        """
        comptime assert (
            use_legacy_backend()
        ), "unwrap_legacy is only available in a legacy DeviceContext build"
        return self._impl

    def unwrap_hal(self) -> Self._HAL:
        """Returns the underlying HAL buffer.

        Only valid in a build whose backend is the HAL one.

        Returns:
            The HAL buffer this wrapper holds.
        """
        comptime assert (
            not use_legacy_backend()
        ), "unwrap_hal is only available in a HAL DeviceContext build"
        return self._impl

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __getitem__(self, idx: Int) -> Scalar[Self.dtype]:
        """Retrieves the element at the specified index from the host buffer.

        This operator allows direct access to individual elements in the host
        buffer using array indexing syntax.

        Args:
            idx: The index of the element to retrieve.

        Returns:
            The scalar value at the specified index.
        """
        comptime guard not use_legacy_backend() else:
            return self._impl[idx]

        return self._untracked_ptr().unsafe_offset(idx)[]

    @inline(.always)
    def __setitem__(mut self, idx: Int, val: Scalar[Self.dtype]):
        """Sets the element at the specified index in the host buffer.

        This operator allows direct modification of individual elements in the
        host buffer using array indexing syntax.

        Args:
            idx: The index of the element to set.
            val: The value to store at the specified index.
        """
        comptime guard not use_legacy_backend() else:
            self._impl[idx] = val
            return

        self._untracked_ptr().unsafe_offset(idx)[] = val

    def __len__(self) -> Int:
        """Returns the number of elements in this buffer.

        This method calculates the number of elements by dividing the total
        byte size of the buffer by the size of each element.

        Returns:
            The number of elements in the buffer.
        """
        comptime guard not use_legacy_backend() else:
            return len(self._impl)

        return (
            Int(self._impl._inner[]._buffer._core.byte_size)
            // size_of[Self.dtype]()
        )

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    def _untracked_ptr(self) -> Self._HostPtr:
        """Returns the raw host pointer with an untracked origin.

        The pointer does not keep the buffer alive.

        Returns:
            The raw host pointer that this buffer owns.
        """
        comptime guard not use_legacy_backend() else:
            return rebind[Self._HostPtr](self._impl.unsafe_ptr())

        return self._impl._inner[]._host_ptr.unsafe_bitcast[
            Scalar[Self.dtype]
        ]()

    def unsafe_ptr[
        mut: Bool, //, origin: Origin[mut=mut]
    ](ref[origin] self) -> Pointer[Scalar[Self.dtype], origin]:
        """Returns the raw host pointer without transferring ownership.

        The pointer carries the origin of this buffer, so the compiler does
        not destroy the buffer before the last use of the pointer. A copy of
        the address that the compiler cannot follow, such as `Int(ptr)`, a
        pointer cast to an untracked origin, or a kernel argument, does not
        keep the buffer alive. A new value assigned to the buffer's variable
        destroys the old buffer even while a pointer to it is in use.

        Parameters:
            mut: Whether the returned pointer is mutable.
            origin: The origin of the buffer reference.

        Returns:
            The raw host pointer that this buffer owns.
        """
        return (
            self._untracked_ptr()
            .unsafe_mut_cast[mut]()
            .unsafe_origin_cast[origin]()
        )

    def as_span[
        origin: Origin, //
    ](ref[origin] self) -> Span[
        Scalar[Self.dtype], origin_of(self)._get_owned_interior["buffer"]
    ]:
        """Returns a `Span` pointing to the underlying memory of the `HostBuffer`.

        Parameters:
            origin: The origin of the buffer reference.

        Returns:
            A `Span` over the buffer's memory. The span carries an interior
            origin derived from `self`, so any subsequent mutation of the
            `HostBuffer` invalidates it at compile time.
        """
        # Built from the buffer's own pointer rather than forwarded: the
        # interior origin belongs to this wrapper, so neither backend's span
        # carries it.
        return {
            unsafe_ptr = Pointer[
                Scalar[Self.dtype],
                origin_of(self)._get_owned_interior["buffer"],
            ](
                to=self._untracked_ptr()._get_ref_with_unsafe_interior_origin[
                    "buffer", origin_of(self)
                ]()
            ),
            length = len(self),
        }

    def context(self) raises -> DeviceContext[]:
        """Returns the device context associated with this buffer.

        Returns:
            The device context that owns this buffer.

        Raises:
            If the query fails.
        """
        comptime guard not use_legacy_backend() else:
            return DeviceContext[](_impl=self._impl.context())

        return rebind_var[DeviceContext[]](self._impl._ctx)

    def context_unknown(self) raises -> DeviceContext.Unknown:
        """Returns the device context associated with this buffer, with its
        static target erased.

        A `HostBuffer` carries no target, so its context has none to give.

        Returns:
            The device context that owns this buffer.

        Raises:
            If the query fails.
        """
        comptime guard not use_legacy_backend() else:
            return rebind_var[DeviceContext.Unknown](
                DeviceContext[](_impl=self._impl.context())
            )

        return rebind_var[DeviceContext.Unknown](self._impl._ctx)

    def create_sub_buffer[
        view_type: DType
    ](self, offset: Int, size: Int) raises -> HostBuffer[view_type]:
        """Creates a sub-buffer view of this buffer with a different element dtype.

        Parameters:
            view_type: Element dtype of the sub-buffer.

        Args:
            offset: Offset from the start of this buffer, in elements of
                `view_type`.
            size: Size of the sub-buffer in elements of `view_type`.

        Returns:
            A host buffer viewing the requested range.

        Raises:
            If the range is invalid.
        """
        comptime guard not use_legacy_backend() else:
            return HostBuffer[view_type](
                _impl=self._impl.create_sub_buffer[view_type](offset, size)
            )

        comptime assert not is_gpu(), "HostBuffer is not supported on GPUs"
        var byte_range = _sub_buffer_byte_range(
            offset,
            size,
            size_of[view_type](),
            self._impl._inner[]._buffer._core.byte_size,
        )
        var byte_size = byte_range[1]
        var host_ptr = self._impl._inner[]._host_ptr.unsafe_offset(
            byte_range[0]
        )
        # The view's buffer is a non-owning wrapper over the parent's pinned
        # memory. An empty view has no memory to wrap, so it takes a zero-byte
        # allocation instead, as `DeviceBuffer` does; both are released with
        # `free_sync`.
        var context = self._impl._inner[]._buffer._context
        var buffer = context[].alloc_sync(
            0
        ) if byte_size == 0 else context[].wrap_memory(
            UInt64(Int(host_ptr)), UInt64(byte_size)
        )
        return HostBuffer[view_type](
            _impl=_HALHostBuffer[view_type](
                self._impl._ctx,
                ArcPointer(
                    _HostBufferInner(buffer^, host_ptr, self._impl._inner)
                ),
            )
        )

    def enqueue_copy_to(self, dst: HostBuffer[Self.dtype]) raises:
        """Enqueues an asynchronous copy to another host buffer.

        Args:
            dst: Host buffer to copy to.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy_to(dst._impl)
            return

        # The HAL host buffer copies through spans; it has no direct
        # host-to-host overload.
        self.context_unknown().enqueue_copy(dst, self.as_span())

    def enqueue_copy_to(self, dst: DeviceBuffer[Self.dtype]) raises:
        """Enqueues an asynchronous copy from this buffer to a device buffer.

        This method schedules a memory copy operation from this buffer to the
        destination device buffer. The operation is asynchronous and will be
        executed in the stream associated with the destination buffer's
        context.

        Args:
            dst: Device buffer to copy to.

        Raises:
            If the operation fails.
        """
        dst.context_unknown().enqueue_copy(dst, self)

    def enqueue_copy_to(
        self, dst_ptr: Pointer[mut=True, Scalar[Self.dtype], _]
    ) raises:
        """Enqueues an asynchronous copy to host memory.

        Args:
            dst_ptr: Pointer to the destination host memory.

        Raises:
            If the operation fails.
        """
        self.context_unknown().enqueue_copy(dst_ptr, self)

    def enqueue_copy_from(self, src: HostBuffer[Self.dtype]) raises:
        """Enqueues an asynchronous copy from another host buffer.

        Args:
            src: Host buffer to copy from.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy_from(src._impl)
            return

        # The HAL host buffer copies through spans; it has no direct
        # host-to-host overload.
        self.context_unknown().enqueue_copy(self, src.as_span())

    def enqueue_copy_from(self, src: DeviceBuffer[Self.dtype]) raises:
        """Enqueues an asynchronous copy from a device buffer to this buffer.

        This method schedules a memory copy operation from the source device
        buffer to this buffer. The operation is asynchronous and will be
        executed in the stream associated with this buffer's context.

        Args:
            src: Device buffer to copy from.

        Raises:
            If the operation fails.
        """
        self.context_unknown().enqueue_copy(self, src)

    def enqueue_copy_from(
        self, src_ptr: Pointer[mut=False, Scalar[Self.dtype], _]
    ) raises:
        """Enqueues an asynchronous copy from host memory.

        Args:
            src_ptr: Pointer to the source host memory.

        Raises:
            If the operation fails.
        """
        self.context_unknown().enqueue_copy(self, src_ptr)

    def enqueue_copy_from(
        self, src: Span[mut=False, Scalar[Self.dtype], _]
    ) raises:
        """Enqueues an asynchronous copy from a host span.

        Args:
            src: Host span to copy from.

        Raises:
            If the operation fails.
        """
        self.context_unknown().enqueue_copy(self, src)

    def enqueue_copy_to(
        self, dst: Span[mut=True, Scalar[Self.dtype], _]
    ) raises:
        """Enqueues an asynchronous copy from this buffer to a host `Span`.

        Args:
            dst: Host span to copy to.

        Raises:
            If the operation fails.
        """
        self.context_unknown().enqueue_copy(dst, self)

    def enqueue_fill(self, val: Scalar[Self.dtype]) raises:
        """Enqueues an operation to fill this buffer with a specified value.

        Args:
            val: The value to fill the buffer with.

        Raises:
            If the operation fails.
        """
        self.context_unknown().enqueue_memset(self, val)

    def take_ptr(deinit self) -> Self._HostPtr:
        """Takes ownership of the host pointer from this buffer.

        Returns:
            The raw host pointer that was owned by this buffer.
        """
        comptime assert (
            use_legacy_backend()
        ), "take_ptr is only available on the legacy DeviceContext"
        return rebind[Self._HostPtr](self._impl.take_ptr())

    def write_to(self, mut writer: Some[Writer]):
        """Writes a string representation of this buffer to the provided writer.

        A large buffer is written in a compact form: its first and last
        three elements around an ellipsis.

        Args:
            writer: The writer to output the formatted string to.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.write_to(writer)
            return

        comptime assert not is_gpu(), "HostBuffer is not supported on GPUs"
        writer.write("HostBuffer(")
        _write_elements(self, writer)
        writer.write(")")
