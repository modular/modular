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
"""`DevicePointer`: a host-side pointer into a `DeviceBuffer`.

A `DevicePointer` borrows a `DeviceBuffer` and an offset into it. The pointer
logic is shared by both backends; buffer identity comes from
`DeviceBuffer._identity()`, and only the Metal buffer handle differs.
"""

from std.builtin.device_passable import (
    DevicePassable,
    DevicePointerLike,
    DeviceTypeEncoder,
)
from std.format import Writer
from std.memory import MutOpaquePointer, OpaquePointer
from std.sys.info import CompilationTarget

from max._driver.max_license.device_context_dispatch.device_buffer import (
    DeviceBuffer,
)
from .device_context import use_legacy_backend
from max.gpu.host.info import default_accelerator


struct DevicePointer[
    mut: Bool,
    //,
    dtype: DType,
    origin: Origin[mut=mut],
](
    DevicePassable,
    DevicePointerLike,
    Equatable,
    ImplicitlyCopyable,
    TrivialRegisterPassable,
    Writable,
):
    """A host-side representation of a pointer to device memory that resides
    within a `DeviceBuffer`.

    A `DevicePointer` is a non-owning borrow of a `DeviceBuffer`; it must not
    outlive the buffer it points into.

    - Supports pointer arithmetic which may result in a new `DevicePointer`
      instance referring to the same `DeviceBuffer` with a new offset.
    - Supports equality comparison and ordering of `DevicePointer`s pointing
      into the same `DeviceBuffer`.
    - May support accessing device pointer address on supported hardware.
    - Does not support load/store operations.

    At the device function execution boundary a `DevicePointer` is transformed
    into a `Pointer` on the device at the point of being handed over to
    the device driver.

    Parameters:
        mut: Whether the borrow of the underlying `DeviceBuffer` is mutable
            (inferred from `origin`).
        dtype: Data dtype to be stored in the pointer.
        origin: The origin of the borrowed `DeviceBuffer`.
    """

    var _buffer: Pointer[DeviceBuffer[Self.dtype], Self.origin]
    var _offset: Int
    var _size: Int

    comptime PointeeType: AnyType = Scalar[Self.dtype]
    """The type this pointer points to."""

    comptime device_type: AnyType = Pointer[
        mut=True, Scalar[Self.dtype], AnyOrigin[mut=True]
    ]
    """The type this pointer has inside a kernel."""

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    def __init__(
        out self, ref[Self.origin] buffer: DeviceBuffer[Self.dtype]
    ) raises:
        """Constructs a `DevicePointer` referencing the start of `buffer`.

        Args:
            buffer: The `DeviceBuffer` this pointer references. Must outlive
                the resulting `DevicePointer`.

        Raises:
            If `buffer` has size 0.
        """
        var size = len(buffer)
        if size == 0:
            raise Error("DevicePointer: size of DeviceBuffer must not be 0")
        self._buffer = Pointer(to=buffer)
        self._offset = 0
        self._size = size

    def __init__(
        out self,
        ref[Self.origin] buffer: DeviceBuffer[Self.dtype],
        offset: Int,
    ) raises:
        """Constructs a `DevicePointer` into `buffer` at `offset`.

        Args:
            buffer: The `DeviceBuffer` this pointer references. Must outlive
                the resulting `DevicePointer`.
            offset: Element offset from the start of `buffer`.

        Raises:
            If `buffer` has size 0, or if `offset` is outside the half-open
            range `[0, len(buffer))`.
        """
        var size = len(buffer)
        if size == 0:
            raise Error("DevicePointer: invalid DeviceBuffer of size '0'")
        if offset < 0 or offset >= size:
            raise Error(
                t"DevicePointer: invalid offset '{offset}' for DeviceBuffer of"
                t" size '{size}'"
            )
        self._buffer = Pointer(to=buffer)
        self._offset = offset
        self._size = size

    # ===-------------------------------------------------------------------===#
    # Accessors
    # ===-------------------------------------------------------------------===#

    def buffer(self) -> ref[Self.origin] DeviceBuffer[Self.dtype]:
        """Returns a reference to the `DeviceBuffer` this pointer references.

        The reference is non-owning; the underlying `DeviceBuffer` must
        outlive `self`.

        Returns:
            A reference to the referenced `DeviceBuffer`.
        """
        return self._buffer[]

    def offset(self) -> Int:
        """Returns the element offset from the start of the owning buffer.

        Returns:
            The element offset.
        """
        return self._offset

    @doc_hidden
    def unsafe_ptr(
        ref self,
    ) -> Pointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Returns the raw device pointer, if supported by the target.

        On targets that expose raw device pointers (for example CUDA and HIP),
        this returns the underlying address adjusted by the current offset.
        On targets that do not (for example Metal), this raises an error.

        Returns:
            The raw device pointer.
        """
        # TODO: GEX-3693: Assert/raise when target doesn't support raw device
        # pointer access
        # `DeviceBuffer.unsafe_ptr()` ties its mutability to the borrow of the
        # buffer; force mutable to preserve this helper's `MutAnyOrigin`
        # contract.
        return (
            self._buffer[]
            .unsafe_ptr()
            .unsafe_offset(self._offset)
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )

    def _buffer_handle(
        ref self,
    ) -> Optional[OpaquePointer[MutUnsafeUntrackedOrigin]]:
        # Metal's argument encoder binds each buffer by its C++ handle. HAL
        # buffers have none.
        comptime guard not use_legacy_backend() else:
            return Optional(
                self._buffer[]
                ._legacy_buffer()
                ._handle.value()
                .unsafe_bitcast[NoneType]()
            )

        return None

    # ===-------------------------------------------------------------------===#
    # Origin and mutability casts
    # ===-------------------------------------------------------------------===#

    comptime _OriginCastType[
        target_mut: Bool, //, target_origin: Origin[mut=target_mut]
    ] = DevicePointer[Self.dtype, target_origin]

    @always_inline("builtin")
    def unsafe_mut_cast[
        target_mut: Bool
    ](self) -> Self._OriginCastType[Self.origin.unsafe_mut_cast[target_mut]()]:
        """Changes the mutability of the borrowed buffer.

        Parameters:
            target_mut: The mutability to cast to.

        Returns:
            This pointer with the new mutability.
        """
        return rebind[
            Self._OriginCastType[Self.origin.unsafe_mut_cast[target_mut]()]
        ](self)

    @always_inline("builtin")
    def unsafe_origin_cast[
        target_origin: Origin[mut=Self.mut]
    ](self) -> Self._OriginCastType[target_origin]:
        """Changes the origin of the borrowed buffer.

        Parameters:
            target_origin: The origin to cast to.

        Returns:
            This pointer with the new origin.
        """
        return rebind[Self._OriginCastType[target_origin]](self)

    @always_inline("builtin")
    def as_imm(self) -> Self._OriginCastType[ImmOrigin(Self.origin)]:
        """Returns this pointer with an immutable origin.

        Returns:
            This pointer, immutable.
        """
        return self.unsafe_mut_cast[False]()

    @always_inline("builtin")
    def as_unsafe_any_origin(
        self,
    ) -> Self._OriginCastType[UnsafeAnyOrigin[mut=Self.mut]]:
        """Returns this pointer with the any-origin escape hatch.

        Returns:
            This pointer, with its origin erased.
        """
        return self.unsafe_origin_cast[UnsafeAnyOrigin[mut=Self.mut]]()

    # ===-------------------------------------------------------------------===#
    # Pointer arithmetic
    # ===-------------------------------------------------------------------===#

    def __add__(self, n: Int) raises -> Self:
        """Returns a new `DevicePointer` offset forward by `n` elements.

        Args:
            n: Number of elements to offset by.

        Returns:
            A new `DevicePointer` referencing the same `DeviceBuffer` at the
            new offset.

        Raises:
            If the resulting offset is outside the bounds of the owning
            `DeviceBuffer`.
        """
        var result = self
        result += n
        return result

    def __sub__(self, n: Int) raises -> Self:
        """Returns a new `DevicePointer` offset backward by `n` elements.

        Args:
            n: Number of elements to offset by.

        Returns:
            A new `DevicePointer` referencing the same `DeviceBuffer` at the
            new offset.

        Raises:
            If the resulting offset is outside the bounds of the owning
            `DeviceBuffer`.
        """
        var result = self
        result -= n
        return result

    def __iadd__(mut self, n: Int) raises:
        """Offsets this `DevicePointer` forward by `n` elements in place.

        Args:
            n: Number of elements to offset by.

        Raises:
            If the resulting offset is outside the bounds of the owning
            `DeviceBuffer`.
        """
        var offset = self._offset + n
        if offset < 0 or offset >= self._size:
            raise Error(
                t"DevicePointer: addition of '{n}' results in invalid offset of"
                t" '{offset}' for DeviceBuffer of size {self._size}"
            )
        self._offset = offset

    def __isub__(mut self, n: Int) raises:
        """Offsets this `DevicePointer` backward by `n` elements in place.

        Args:
            n: Number of elements to offset by.

        Raises:
            If the resulting offset is outside the bounds of the owning
            `DeviceBuffer`.
        """
        var offset = self._offset - n
        if offset < 0 or offset >= self._size:
            raise Error(
                t"DevicePointer: subtraction of '{n}' results in invalid offset"
                t" of '{offset}' for DeviceBuffer of size {self._size}"
            )
        self._offset = offset

    # ===-------------------------------------------------------------------===#
    # Comparison
    # ===-------------------------------------------------------------------===#

    def __eq__(self, other: Self) -> Bool __accesses(imm Self.origin):
        """Returns whether both pointers refer to the same element.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether the pointers are equal.
        """
        return (
            self._buffer[]._identity() == other._buffer[]._identity()
            and self._offset == other._offset
        )

    def __eq__(
        self, other: DevicePointer[Self.dtype, _]
    ) -> Bool __accesses(imm Self.origin, imm other.origin):
        """Returns whether both pointers refer to the same element.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether the pointers are equal.
        """
        return (
            self._buffer[]._identity() == other._buffer[]._identity()
            and self._offset == other._offset
        )

    def __ne__(self, other: Self) -> Bool __accesses(imm Self.origin):
        """Returns whether the pointers refer to different elements.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether the pointers differ.
        """
        return not (self == other)

    def __ne__(
        self, other: DevicePointer[Self.dtype, _]
    ) -> Bool __accesses(imm Self.origin, imm other.origin):
        """Returns whether the pointers refer to different elements.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether the pointers differ.
        """
        return not (self == other)

    def __lt__(
        self, other: DevicePointer[Self.dtype, _]
    ) raises -> Bool __accesses(imm Self.origin, imm other.origin):
        """Returns whether this pointer is before `other` in the same buffer.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether this pointer is before `other`.

        Raises:
            If the pointers are into different buffers.
        """
        if self._buffer[]._identity() != other._buffer[]._identity():
            raise Error(
                "DevicePointer: less than comparison not supported when the"
                " underlying DeviceBuffer does not match"
            )
        return self._offset < other._offset

    def __le__(
        self, other: DevicePointer[Self.dtype, _]
    ) raises -> Bool __accesses(imm Self.origin, imm other.origin):
        """Returns whether this pointer is at or before `other`.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether this pointer is at or before `other`.

        Raises:
            If the pointers are into different buffers.
        """
        if self._buffer[]._identity() != other._buffer[]._identity():
            raise Error(
                "DevicePointer: less than or equal comparison not supported"
                " when the underlying DeviceBuffer does not match"
            )
        return self._offset <= other._offset

    def __gt__(
        self, other: DevicePointer[Self.dtype, _]
    ) raises -> Bool __accesses(imm Self.origin, imm other.origin):
        """Returns whether this pointer is after `other` in the same buffer.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether this pointer is after `other`.

        Raises:
            If the pointers are into different buffers.
        """
        if self._buffer[]._identity() != other._buffer[]._identity():
            raise Error(
                "DevicePointer: greater than comparison not supported when the"
                " underlying DeviceBuffer does not match"
            )
        return self._offset > other._offset

    def __ge__(
        self, other: DevicePointer[Self.dtype, _]
    ) raises -> Bool __accesses(imm Self.origin, imm other.origin):
        """Returns whether this pointer is at or after `other`.

        Args:
            other: The pointer to compare with.

        Returns:
            Whether this pointer is at or after `other`.

        Raises:
            If the pointers are into different buffers.
        """
        if self._buffer[]._identity() != other._buffer[]._identity():
            raise Error(
                "DevicePointer: greater than or equal comparison not supported"
                " when the underlying DeviceBuffer does not match"
            )
        return self._offset >= other._offset

    # ===-------------------------------------------------------------------===#
    # Writable and DevicePassable
    # ===-------------------------------------------------------------------===#

    def write_to(self, mut writer: Some[Writer]):
        """Writes a description of this pointer to `writer`.

        Args:
            writer: The writer to write to.
        """
        writer.write(
            t"DevicePointer[{Self.dtype}]("
            t"buffer=DeviceBuffer(size={len(self._buffer[])}), "
            t"offset={self._offset})"
        )

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_device_ptr(self, target)

    @staticmethod
    def get_type_name() -> String:
        """Returns the name of this type for kernel signatures.

        Returns:
            The type name.
        """
        return String(t"DevicePointer[{Self.dtype}]")
