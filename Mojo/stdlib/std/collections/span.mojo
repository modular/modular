# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Implements the `Span` type.

You can import these APIs from the `memory` module. For example:

```mojo
from std.collections import Span
```
"""
from std.builtin.builtin_slice import ContiguousSlice
from std.reflection import reflect
from std.bit.mask import splat
from std.memory import (
    unsafe_destroy_n,
    unsafe_memcmp,
    unsafe_uninit_copy_n,
    unsafe_memcpy,
    MaybeUninit,
    MutOpaquePointer,
)
from std.collections import check_bounds, check_slice_bounds
from std.builtin.rebind import downcast
from std.sys import size_of
from std.sys.info import simd_width_of
from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)

from std.algorithm import vectorize
from std.hash import Hasher
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.utils._nicheable import (
    NicheIndex,
    UnsafeNicheable,
    _NonNegativeScalarNiche,
)
import std.format._utils as fmt


def _is_bitwise_eq_comparable[T: Equatable]() -> Bool:
    """Returns True if the type has bitwise equality semantics.

    This is true for integer and boolean types, where `memcmp` can safely
    replace element-wise comparison. Float types are excluded because
    IEEE 754 requires NaN != NaN and +0.0 == -0.0, which differ from
    bitwise comparison.
    """
    return (
        T == Byte
        or T == Int8
        or T == UInt16
        or T == Int16
        or T == UInt32
        or T == Int32
        or T == UInt64
        or T == Int64
        or T == UInt
        or T == Int
        or T == Bool
    )


# ===-----------------------------------------------------------------------===#
# Span aliases
# ===-----------------------------------------------------------------------===#


@stable(since="1.3")
comptime MutSpan[
    T: AnyType,
    origin: MutOrigin,
    *,
    address_space: AddressSpace = .generic,
] = Span[T, origin, address_space=address_space]
"""A span providing mutable access to its elements.

Parameters:
    T: The type of the elements in the span.
    origin: The origin of the span.
    address_space: The address space of the span.
"""


@stable(since="1.3")
comptime ImmSpan[
    T: AnyType,
    origin: ImmOrigin,
    *,
    address_space: AddressSpace = .generic,
] = Span[T, origin, address_space=address_space]
"""A span providing read-only access to its elements.

Parameters:
    T: The type of the elements in the span.
    origin: The origin of the span.
    address_space: The address space of the span.
"""


struct _SpanIter[
    mut: Bool,
    //,
    T: Copyable,
    origin: Origin[mut=mut],
    forward: Bool = True,
](ImplicitlyCopyable, Iterable, IterableOwned, Iterator, Sized):
    """Iterator for Span.

    Parameters:
        mut: Whether the reference to the span is mutable.
        T: The type of the elements in the span.
        origin: The origin of the `Span`.
        forward: The iteration direction. False is backwards.
    """

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self
    """The iterator type for this span iterator.

    Parameters:
        iterable_mut: Whether the iterable is mutable.
        iterable_origin: The origin of the iterable.
    """
    comptime IteratorOwnedType: Iterator = Self
    """The owned iterator type for this span iterator."""

    comptime Element = Self.T
    """The element type yielded by iteration."""

    var index: Int
    var src: Span[Self.T, Self.origin]

    @inline(.always)
    def __init__(
        out self, index: Int, src: Span[Self.T, Self.origin]
    ) __accesses(none Self.origin):
        self.index = index
        self.src = src

    @inline(.always)
    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        return self.copy()

    @inline(.always)
    def __iter__(
        var self,
    ) -> Self.IteratorOwnedType __accesses(none Self.origin):
        return {index = self.index, src = self.src}

    @inline(.always)
    def __next__(
        mut self,
    ) raises StopIteration -> ref[Self.origin] Self.Element __accesses(
        none Self.origin
    ):
        comptime if Self.forward:
            # FIXME(accesses): Use len() once it preserves no-access contracts.
            if self.index >= self.src._len:
                raise StopIteration()

            var curr = self.index
            self.index += 1
            return self.src._data.unsafe_offset(curr)[]
        else:
            if self.index <= 0:
                raise StopIteration()
            self.index -= 1
            return self.src._data.unsafe_offset(self.index)[]

    @inline(.always)
    def __len__(self) -> Int __accesses(none Self.origin):
        """Returns the number of elements remaining in this iterator.

        Returns:
            The number of elements remaining in this iterator.
        """
        comptime if Self.forward:
            # FIXME(accesses): Use len() once it preserves no-access contracts.
            return self.src._len - self.index
        else:
            return self.index

    @inline(.always)
    def bounds(self) -> Tuple[Int, Optional[Int]] __accesses(none Self.origin):
        """Returns bounds `[lower, upper]` for the remaining iterator length.

        Returns:
            The lower and upper bound of this iterator. For `_SpanIter` both
            bounds are exact and equal to `len(self)`.
        """
        # FIXME(accesses): Use len() once it preserves no-access contracts.
        var n = self.src._len - self.index if Self.forward else self.index
        return (n, {n})


@stable(since="1.0")
struct Span[
    mut: Bool,
    //,
    T: AnyType,
    origin: Origin[mut=mut],
    *,
    address_space: AddressSpace = .generic,
](
    Boolable,
    Defaultable,
    DevicePassable where address_space == .generic,
    Equatable where conforms_to(T, Equatable) and address_space == .generic,
    Hashable where conforms_to(T, Hashable) and address_space == .generic,
    ImplicitlyCopyable,
    Iterable where address_space == .generic,
    IterableOwned where conforms_to(T, Copyable) and address_space == .generic,
    Sized,
    TrivialRegisterPassable,
    UnsafeNicheable,
    Writable where conforms_to(T, Writable) and address_space == .generic,
):
    """A non-owning view of contiguous data.

    Parameters:
        mut: Whether the span is mutable.
        T: The type of the elements in the span.
        origin: The origin of the Span.
        address_space: The address space of the data the span views.
    """

    # Aliases
    comptime Immutable = Span[
        Self.T, ImmOrigin(Self.origin), address_space=Self.address_space
    ]
    """The immutable version of the `Span`."""
    comptime _PointerType = Pointer[
        Self.T, Self.origin, address_space=Self.address_space
    ]
    """The (safe) pointer type for this `Span`."""
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = _SpanIter[downcast[Self.T, Copyable], Self.origin]
    """The iterator type for this `Span`.

    Parameters:
        iterable_mut: Whether the iterable is mutable.
        iterable_origin: The origin of the iterable.
    """
    comptime IteratorOwnedType: Iterator = _SpanIter[
        downcast[Self.T, Copyable], Self.origin
    ]
    """The owned iterator type for this `Span`."""

    # Fields
    var _data: Self._PointerType
    var _len: Int

    comptime device_type: AnyType = Self
    """The device-side type for this `Span`."""

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ) where Self.address_space == .generic:
        """Device type mapping is the identity function."""
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        """
        Gets this type's name, for use in error messages when handing arguments
        to kernels.

        Returns:
            This type's name.
        """
        return String(
            "Span[",
            reflect[Self.T].name(),
            "]",
        )

    # ===------------------------------------------------------------------===#
    # Life cycle methods
    # ===------------------------------------------------------------------===#

    @inline(.nodebug)
    @stable(since="1.0")
    def __init__(out self):
        """Creates an empty / zero-length span."""
        self._data = Self._PointerType.unsafe_dangling()
        self._len = 0

    @doc_hidden
    @implicit
    @inline(.nodebug)
    @stable(since="1.0")
    def __init__(
        other: Span,
        out self: ImmSpan[
            other.T, other.origin, address_space=other.address_space
        ],
    ):
        """Implicitly cast the mutable origin of self to an immutable one.

        Args:
            other: The Span to cast.
        """
        self = rebind[type_of(self)](other)

    @always_inline("builtin")
    @stable(since="1.4")
    def __init__(
        out self,
        *,
        unsafe_ptr: Pointer[
            Self.T, Self.origin, address_space=Self.address_space
        ],
        length: Int,
    ) __accesses(none Self.origin):
        """Unsafe construction from a pointer and length.

        Args:
            unsafe_ptr: The underlying pointer of the span.
            length: The length of the view, must be non-negative.
        """
        self._data = unsafe_ptr
        self._len = length

    # `list_origin` takes its mutability from the target span, so that a
    # conversion to `ImmSpan[T, _]` can infer the origin from a mutable list.
    @inline(.always)
    @stable(since="1.3")
    @implicit
    def __init__[
        list_origin: Origin[mut=Self.mut], //
    ](
        ref[list_origin] list: List[Self.T],
        /,
        out self: Span[Self.T, List[Self.T]._InteriorOrigin[list_origin]],
    ):
        """Constructs a `Span` from a `List`.

        The span carries the list's interior origin. Mutating or reassigning
        the list can move its storage, so the compiler rejects any use of the
        span after that.

        Parameters:
            list_origin: The origin of the list.

        Args:
            list: The list to which the span refers.
        """
        self = {unsafe_ptr = list.unsafe_ptr(), length = len(list)}

    @inline(.always)
    @stable(since="1.3")
    @implicit
    def __init__(
        out self,
        ref[Self.origin, Self.address_space] array: Array[Self.T, _],
        /,
    ):
        """Constructs a `Span` from an `Array`.

        Args:
            array: The array to which the span refers.
        """
        self._data = array.unsafe_ptr()
        self._len = array.length

    @inline(.always)
    def _unchecked_get(
        self, index: Int, /
    ) -> ref[Self.origin, Self.address_space] Self.T:
        return self._data.unsafe_offset(index)[]

    @inline(.always)
    def _unchecked_subspan(
        self,
        *,
        start: Int,
        end: Optional[Int] = None,
    ) -> Self __accesses(none Self.origin):
        return Self(
            unsafe_ptr=self._data.unsafe_offset(start),
            length=end.or_else(self._len) - start,
        )

    # ===------------------------------------------------------------------===#
    # Operator dunders
    # ===------------------------------------------------------------------===#

    @stable(since="1.0")
    @inline(.always)
    def __getitem__(
        self, idx: Int, /
    ) -> ref[Self.origin, Self.address_space] Self.T __accesses(
        none Self.origin
    ):
        """Gets the span element at the given index.

        Args:
            idx: The index of the element.

        Returns:
            A reference to the element at the given index.
        """
        # FIXME(accesses): Use len() once it preserves no-access contracts.
        check_bounds(idx, length=self._len)
        return self._data.unsafe_offset(idx)[]

    @inline(.always)
    def __getitem__(
        self, idx: Some[Indexer]
    ) -> ref[Self.origin, Self.address_space] Self.T __accesses(
        none Self.origin
    ):
        """Gets the span element at the given index.

        Args:
            idx: The index of the element.

        Returns:
            A reference to the element at the given index.
        """
        # FIXME(accesses): Use len() once it preserves no-access contracts.
        check_bounds(index(idx), length=self._len)
        return self._data.unsafe_offset(idx)[]

    @inline(.always)
    def __getitem__(
        self, idx: IntLiteral
    ) -> ref[Self.origin, Self.address_space] Self.T __accesses(
        none Self.origin
    ):
        """Gets the span element at the given index.

        Args:
            idx: The index of the element.

        Returns:
            A reference to the element at the given index.
        """
        comptime assert IntLiteral[idx.value]() >= 0, (
            "negative indexing is not supported, use e.g. `x[len(x) - 1]`"
            " instead"
        )
        # FIXME(accesses): Use len() once it preserves no-access contracts.
        check_bounds(idx, length=self._len)
        return self._data.unsafe_offset(idx)[]

    @inline(.always)
    @stable(since="1.3")
    def __getitem__(
        self, slice: ContiguousSlice
    ) -> Self __accesses(none Self.origin):
        """Gets a new span from a slice of the current span.

        Aborts if `slice`'s start or end index is out of bounds (valid range is
        `0` to `len(self)`, inclusive), or if start is greater than end.
        Negative indices are not supported and always abort.

        Args:
            slice: The slice specifying the range of the new subslice.

        Returns:
            A new span that points to the same data as the current span.
        """
        var start, end = check_slice_bounds(slice, self._len)
        return self._unchecked_subspan(start=start, end=end)

    @inline(.always)
    def __iter__(
        var self,
    ) -> Self.IteratorOwnedType where Self.address_space == .generic __accesses(
        none Self.origin
    ):
        """Consume the span and return an iterator over its elements.

        Returns:
            An iterator over the elements of the span.
        """
        comptime assert conforms_to(
            Self.T, Copyable
        ), "Span iteration requires the element to be `Copyable`"
        return {
            index = 0,
            src = rebind[Span[downcast[Self.T, Copyable], Self.origin]](self),
        }

    @inline(.always)
    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where (
        Self.address_space == .generic
    ):
        """Gets an iterator over the elements of the `Span`.

        Returns:
            An iterator over the elements of the `Span`.
        """
        comptime assert conforms_to(
            Self.T, Copyable
        ), "Span iteration requires the element to be `Copyable`"
        return _SpanIter(
            0, rebind[Span[downcast[Self.T, Copyable], Self.origin]](self)
        )

    @inline(.always)
    def __reversed__(
        self,
    ) -> _SpanIter[
        downcast[Self.T, Copyable], Self.origin, forward=False
    ] where (Self.address_space == .generic) __accesses(none Self.origin):
        """Iterates backwards over the `Span`.

        Returns:
            A reversed iterator of the `Span` elements.
        """
        comptime assert conforms_to(
            Self.T, Copyable
        ), "Span iteration requires the element to be `Copyable`"
        return {
            index = self._len,
            src = rebind[Span[downcast[Self.T, Copyable], Self.origin]](self),
        }

    # ===------------------------------------------------------------------===#
    # Trait implementations
    # ===------------------------------------------------------------------===#

    @always_inline("builtin")
    @stable(since="1.3")
    def __len__(self) -> Int __accesses(none Self.origin):
        """Returns the length of the span. This is a known constant value.

        Returns:
            The size of the span.
        """
        return self._len

    @__allow_legacy_custom_self_type
    @stable(since="1.0")
    def __contains__[
        dtype: DType, //
    ](
        self: Span[Scalar[dtype], _, address_space=_],
        value: Scalar[dtype],
    ) -> Bool __accesses(imm self.origin):
        """Verifies if a given value is present in the Span.

        Parameters:
            dtype: The DType of the scalars stored in the Span.

        Args:
            value: The value to find.

        Returns:
            True if the value is contained in the list, False otherwise.
        """

        comptime widths: Array[Int, 6] = [256, 128, 64, 32, 16, 8]
        var ptr = self.unsafe_ptr()
        var length = self._len
        var processed = 0

        comptime for i in range(len(widths)):
            comptime width = widths[i]

            comptime if simd_width_of[dtype]() >= width:
                for _ in range((length - processed) // width):
                    if (
                        value
                        in ptr.unsafe_offset(processed).unsafe_load[
                            width=width
                        ]()
                    ):
                        return True
                    processed += width

        for i in range(length - processed):
            if ptr.unsafe_offset(processed + i)[] == value:
                return True
        return False

    @stable(since="1.0")
    @__allow_legacy_custom_self_type
    def __contains__(
        self: Span[Self.T, _], value: Self.T
    ) -> Bool where conforms_to(Self.T, Equatable):
        """Verifies if a given value is present in the span.

        Performs a linear scan over all elements comparing with `==`.

        Args:
            value: The value to find.

        Returns:
            True if the value is contained in the span, False
            otherwise.
        """
        for i in range(len(self)):
            if self[i] == value:
                return True
        return False

    def _write_self_to[
        f: def(Self.T, mut Some[Writer]) thin
    ](self, mut writer: Some[Writer]) where Self.address_space == .generic:
        var iterator = self.__iter__()

        def iterate(mut w: Some[Writer]) raises StopIteration {mut iterator}:
            f(iterator.__next__(), w)

        fmt.write_sequence_to(writer, iterate)
        _ = iterator^

    @inline(.never)
    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable) and Self.address_space == .generic:
        """Writes this span to a `Writer`.

        Args:
            writer: The object to write to.
        """
        self._write_self_to[f=fmt.write_to[Self.T]](writer)

    @inline(.never)
    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable) and Self.address_space == .generic:
        """Writes this span to a `Writer`.

        Args:
            writer: The object to write to.
        """

        var self_ptr = Pointer(to=self)

        def write_fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_self_to[f=fmt.write_repr_to[Self.T]](w)

        fmt.FormatStruct(writer, "Span").params(
            fmt.Named("mut", Self.mut),
            fmt.TypeNames[Self.T](),
        ).fields(write_fields)

    @stable(since="1.3")
    def __hash__[
        H: Hasher
    ](self, mut hasher: H) where (
        conforms_to(Self.T, Hashable) and Self.address_space == .generic
    ):
        """Updates hasher with the hash of each element in the span.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        # The `where` clause guarantees a generic address space, but doesn't
        # narrow `Self`, so rebind before borrowing elements out of the span.
        var this = rebind[Span[Self.T, Self.origin]](self)
        hasher._update_with_simd(Int64(len(this)))
        for i in range(len(this)):
            this[i].__hash__(hasher)

    comptime _Niche = _NonNegativeScalarNiche[Self, "_len"]

    @staticmethod
    @inline(.always)
    @doc_hidden
    def niche_count() -> Int:
        return Self._Niche.niche_count()

    @staticmethod
    @inline(.always)
    @doc_hidden
    def write_niche[index: Int](memory: MutPointer[MaybeUninit[Self], _]):
        Self._Niche.write_niche[index](memory)

    @staticmethod
    @inline(.always)
    @doc_hidden
    def classify_niche(memory: ImmPointer[MaybeUninit[Self], _]) -> NicheIndex:
        return Self._Niche.classify_niche(memory)

    # ===------------------------------------------------------------------===#
    # Methods
    # ===------------------------------------------------------------------===#

    @inline(.always)
    def as_imm(self) -> Self.Immutable __accesses(none Self.origin):
        """Returns an immutable version of this `Span`.

        Returns:
            An immutable version of the same `Span`.
        """
        return rebind[Self.Immutable](self)

    comptime _OriginCastType[target_origin: Origin[mut=Self.mut]] = Span[
        Self.T, target_origin, address_space=Self.address_space
    ]

    @always_inline("builtin")
    def unsafe_origin_cast[
        target_origin: Origin[mut=Self.mut]
    ](self) -> Self._OriginCastType[target_origin] __accesses(none Self.origin):
        """Changes the origin of a span.

        Parameters:
            target_origin: Origin of the destination span.

        Returns:
            A span with the same element type, mutability, address space, and
            length as the original span, but with the specified origin.

        Safety:
            Casting the origin of a span is inherently unsafe. Improper usage
            can lead to undefined behavior or unexpected variable destruction.
            Consider parameterizing the origin at the function level to avoid
            unnecessary casts.
        """
        return {
            unsafe_ptr = self._data.unsafe_origin_cast[target_origin](),
            length = self._len,
        }

    # TODO(MSTDL-3326): Promote to a safe implicit conversion, once the compiler
    #   can prove `Self.origin` is not `UnsafeUntrackedOrigin`.
    @inline(.always)
    def _as_origin_superset[
        target_origin: Origin[mut=Self.mut]
    ](self) -> Self._OriginCastType[target_origin] where target_origin.contains[
        Self.origin
    ] __accesses(none Self.origin):
        """Widens this span's origin to a superset origin `target_origin`.

        Parameters:
            target_origin: The destination origin. Must contain `Self.origin`.

        Returns:
            A span over the same elements with origin `target_origin`.

        Safety:

        The `contains` constraint does not reject `UnsafeUntrackedOrigin`,
        because the empty origin is contained by every origin. Do not call
        this on a span whose origin is `UnsafeUntrackedOrigin` (or
        `UnsafeAnyOrigin`); doing so silently attaches an arbitrary tracked
        origin to untracked memory.
        """
        return self.unsafe_origin_cast[target_origin]()

    @inline(.always)
    def unsafe_get(
        self, idx: Some[Indexer], /
    ) -> ref[Self.origin, Self.address_space] Self.T __accesses(
        none Self.origin
    ):
        """Gets a reference to the element at `index` without bounds checking.

        Args:
            idx: The index of the element to get.

        Returns:
            A reference to the element at the specified index.

        Safety:
            - This function does not do bounds checking and assumes the provided
            index is in: [0, len(self)). Not upholding this contract will result
            in undefined behavior.
            - This function does not support wraparound for negative indices.
        """
        # FIXME(accesses): Use len() once it preserves no-access contracts.
        check_bounds[cpu_default=False](index(idx), length=self._len)
        return self._data.unsafe_offset(idx)[]

    @always_inline("builtin")
    @stable(since="1.4")
    def unsafe_ptr(
        self,
    ) -> Pointer[
        Self.T, Self.origin, address_space=Self.address_space
    ] __accesses(none Self.origin):
        """Retrieves a pointer to the underlying memory, or a dangling
        pointer if the span doesn't point to anything.

        You should use the `len` of this `Span` to determine if the pointer
        is valid for reads and writes.

        Returns:
            The pointer to the underlying memory.

        Safety:

        - The pointer does not carry the span's length. Dereferencing it, or
          an offset from it, is undefined behavior unless the result is in
          `[0, len(self))` elements from the start. When the span is empty,
          the pointer dangles and must not be dereferenced at all.
        """
        return self._data

    @deprecated(use=unsafe_ptr)
    @inline(.always)
    def as_ref(
        self,
    ) -> Pointer[
        Self.T, Self.origin, address_space=Self.address_space
    ] __accesses(none Self.origin):
        """
        Gets a `Pointer` to the first element of this span.

        Returns:
            A `Pointer` pointing at the first element of this span.
        """

        return self._data

    @inline(.always)
    @stable(since="1.4")
    def copy_from(
        self, other: ImmSpan[Self.T, _], /
    ) where (
        conforms_to(Self.T, Copyable & Deinitable)
        and Self.mut
        and Self.address_space == .generic
    ):
        """
        Performs an element wise copy from all elements of `other` into all elements of `self`.

        Args:
            other: The `Span` to copy all elements from.
        """
        assert len(self) == len(other), "Spans must be of equal length"
        # The `where` clause guarantees a mutable span in the generic address
        # space, but doesn't narrow `Self`.
        # TODO(MOCO-4220): Drop the cast once `Self.mut` narrows the origin.
        var dest = (
            rebind[Span[Self.T, Self.origin]](self)
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        # For trivial types, unsafe_uninit_copy_n is a single memcpy (no destroy
        # needed). For non-trivial types, we keep the single-pass assignment
        # loop rather than unsafe_destroy_n + unsafe_uninit_copy_n, which would
        # be two passes over memory with worse cache locality.
        comptime if is_trivially_copyable[Self.T] and is_trivially_deinitable[
            Self.T
        ]:
            unsafe_uninit_copy_n[overlapping=False](
                dest=dest,
                src=other.unsafe_ptr(),
                count=len(self),
            )
        else:
            for i in range(len(self)):
                dest.unsafe_offset(i)[] = other[i].copy()

    @stable(since="1.4")
    def __bool__(self) -> Bool __accesses(none Self.origin):
        """Checks if a span is non-empty.

        Returns:
           True if a span is non-empty, False otherwise.
        """
        # FIXME(accesses): Use len() once it preserves no-access contracts.
        return self._len > 0

    @__unsafe_nested_origins_read_only
    @__allow_legacy_custom_self_type
    def _eq(
        self: ImmSpan[Self.T, _], rhs: ImmSpan[Self.T, _], /
    ) -> Bool where conforms_to(Self.T, Equatable):
        """Shared implementation of all `__eq__` and `__ne__` overloads.

        Two `__eq__`/`__ne__` overload pairs exist: one taking `Self`, which
        `Equatable` requires, and one taking a span of any origin. A
        positional-only call with operands of identical type matches both,
        so one overload cannot call the other unambiguously. Keeping the
        comparison in this separately named method lets every overload
        delegate to one implementation.

        `self` and `rhs` may have different origins, so this method also
        serves the cross-origin overloads directly.
        """
        if len(self) != len(rhs):
            return False
        # Shortcut for empty spans and spans with the same pointer.
        if len(self) == 0 or self.unsafe_ptr() == rhs.unsafe_ptr():
            return True
        # Fast path: use memcmp for types with bitwise equality semantics.
        comptime if _is_bitwise_eq_comparable[Self.T]():
            return (
                unsafe_memcmp(
                    self.unsafe_ptr().unsafe_bitcast[Byte](),
                    rhs.unsafe_ptr().unsafe_bitcast[Byte](),
                    len(self) * size_of[Self.T](),
                )
                == 0
            )
        for i in range(len(self)):
            if self[i] != rhs[i]:
                return False
        return True

    # These methods also promise read-only access to origins nested in `T`.
    # Explicit access sets cannot name those origins through `Equatable` yet.
    # TODO: We require these first two overload of `__eq/ne__` to conform to the
    # `Equatable` trait as the `__eq/ne__` signature must match exactly. Ideally
    # we wouldn't need a separate overload to match origins and conform to the
    # trait.
    @__unsafe_nested_origins_read_only
    @inline(.always)
    @stable(since="1.4")
    def __eq__(
        self, rhs_exact: Self, /
    ) -> Bool where (
        conforms_to(Self.T, Equatable) and Self.address_space == .generic
    ):
        """Verifies if span is equal to another span of exactly the same type.

        Args:
            rhs_exact: The span to compare against.

        Returns:
            True if the spans are equal in length and contain the same
            elements, False otherwise.
        """
        comptime Generic = Span[Self.T, Self.origin]
        return (
            rebind[Generic](self)
            .as_imm()
            ._eq(rebind[Generic](rhs_exact).as_imm())
        )

    @__unsafe_nested_origins_read_only
    @inline(.always)
    @stable(since="1.4")
    def __ne__(
        self, rhs_exact: Self, /
    ) -> Bool where (
        conforms_to(Self.T, Equatable) and Self.address_space == .generic
    ):
        """Verifies if span is not equal to another span of exactly the same
        type.

        Args:
            rhs_exact: The span to compare against.

        Returns:
            True if the spans are not equal in length or contents, False
            otherwise.
        """
        comptime Generic = Span[Self.T, Self.origin]
        return (
            not rebind[Generic](self)
            .as_imm()
            ._eq(rebind[Generic](rhs_exact).as_imm())
        )

    # TODO: These follow two overloads of `__eq/ne__` are required so that we
    # can compare `Span`s with different origins. Ideally we'd only need a
    # single eq/ne method that handles origins and conforms to the `Equatable`
    # trait properly.
    @__unsafe_nested_origins_read_only
    @inline(.always)
    @stable(since="1.4")
    def __eq__(
        self, rhs: ImmSpan[Self.T, _], /
    ) -> Bool where (
        conforms_to(Self.T, Equatable) and Self.address_space == .generic
    ):
        """Verifies if span is equal to another span.

        Overload resolution selects this overload when the two spans have
        different origins. Spans of identical type use the `rhs_exact`
        overload.

        Args:
            rhs: The span to compare against.

        Returns:
            True if the spans are equal in length and contain the same
            elements, False otherwise.
        """
        return rebind[Span[Self.T, Self.origin]](self).as_imm()._eq(rhs)

    @__unsafe_nested_origins_read_only
    @inline(.always)
    @stable(since="1.4")
    def __ne__(
        self, rhs: ImmSpan[Self.T, _], /
    ) -> Bool where (
        conforms_to(Self.T, Equatable) and Self.address_space == .generic
    ):
        """Verifies if span is not equal to another span.

        Overload resolution selects this overload when the two spans have
        different origins. Spans of identical type use the `rhs_exact`
        overload.

        Args:
            rhs: The span to compare against.

        Returns:
            True if the spans are not equal in length or contents, False
            otherwise.
        """
        return not rebind[Span[Self.T, Self.origin]](self).as_imm()._eq(rhs)

    @stable(since="1.4")
    def fill(
        self, value: Self.T, /
    ) where Self.mut and (
        (
            Self.address_space == .generic
            and conforms_to(Self.T, Copyable & Deinitable)
        )
        or conforms_to(Self.T, TrivialRegisterPassable)
    ):
        """
        Fills the memory that a span references with a given value.

        Args:
            value: The value to assign to each element.

        Constraints:
            The span must be mutable. A register-passable element type works in
            any address space. All other element types require the span
            to view the default (generic) address space.
        """
        comptime if conforms_to(Self.T, TrivialRegisterPassable):
            for i in range(len(self)):
                # TODO(MOCO-4220) once fixed update body to:
                # self._data.unsafe_offset(i)[]= value
                var p = self._data.unsafe_offset(i).unsafe_mut_cast[True]()
                p[] = value
        else:
            comptime assert Self.address_space == .generic
            comptime assert conforms_to(Self.T, Copyable & Deinitable)
            for ref element in self:
                # TODO(MOCO-4220) once fixed update body to:
                # element = value.copy()
                var p = Pointer(to=element).unsafe_mut_cast[True]()
                p[] = value.copy()

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_swap_elements(
        self: MutSpan[Self.T, _], a: Int, b: Int
    ) where conforms_to(Self.T, Movable):
        """Swaps the values at indices `a` and `b` without performing bounds checking.

        Args:
            a: The first element's index.
            b: The second element's index.

        Safety:
            - Both `a` and `b` must be in: [0, len(self)).
        """
        debug_assert(
            0 <= a < len(self),
            "Index `a` out of bounds: ",
            a,
        )
        debug_assert(
            0 <= b < len(self),
            "Index `b` out of bounds: ",
            b,
        )
        var ptr = self.unsafe_ptr()

        # `a` and `b` may be equal, so we cannot use `swap` directly.  The
        # unsafe_origin_cast silence the (correct) exclusivity error.
        ptr.unsafe_offset(a).unsafe_origin_cast[MutAnyOrigin]().swap_pointees(
            ptr.unsafe_offset(b)
        )

    @__allow_legacy_custom_self_type
    def swap_elements(
        self: MutSpan[Self.T, _], a: Int, b: Int
    ) raises where conforms_to(Self.T, Movable):
        """
        Swaps the values at indices `a` and `b`.

        Args:
            a: The first argument index.
            b: The second argument index.

        Raises:
            If `a` or `b` is greater than or equal to the length of the span.
        """
        var length = len(self)
        if a >= length or b >= length:
            raise Error(
                "index out of bounds (length: ",
                length,
                ", a: ",
                a,
                ", b: ",
                b,
                ")",
            )

        self.unsafe_swap_elements(a, b)

    @inline(.nodebug)
    def __merge_with__[
        other_type: type_of(Span[Self.T, _, address_space=Self.address_space]),
    ](
        self,
        out result: Span[
            Self.T,
            origin_of(Self.origin, other_type.origin),
            address_space=Self.address_space,
        ],
    ):
        """Returns a pointer merged with the specified `other_type`.

        Parameters:
            other_type: The type of the pointer to merge with.

        Returns:
            A pointer merged with the specified `other_type`.
        """
        return {
            unsafe_ptr = self._data.unsafe_mut_cast[
                result.mut
            ]().unsafe_origin_cast[result.origin](),
            length = self._len,
        }

    @__allow_legacy_custom_self_type
    def reverse[dtype: DType, //](self: MutSpan[Scalar[dtype], _]):
        """Reverses the elements of the `Span` inplace.

        Parameters:
            dtype: The DType of the scalars the `Span` stores.
        """

        comptime widths = (256, 128, 64, 32, 16, 8, 4, 2)
        var ptr = self.unsafe_ptr()
        var length = len(self)
        var middle = length // 2
        var processed = 0

        comptime for i in range(len(widths)):
            comptime w = widths[i]

            comptime if simd_width_of[dtype]() >= w:
                for _ in range((middle - processed) // w):
                    var lhs_ptr = ptr.unsafe_offset(processed)
                    var rhs_ptr = ptr.unsafe_offset(length - (processed + w))
                    var lhs_v = lhs_ptr.unsafe_load[width=w]().reversed()
                    var rhs_v = rhs_ptr.unsafe_load[width=w]().reversed()
                    lhs_ptr.unsafe_store(rhs_v)
                    rhs_ptr.unsafe_store(lhs_v)
                    processed += w

        for i in range(processed, middle):
            var lhs_ptr = ptr.unsafe_offset(i)
            var rhs_ptr = ptr.unsafe_offset(length - 1 - i)
            var lhs_v = lhs_ptr.unsafe_load()
            lhs_ptr.unsafe_store(rhs_ptr.unsafe_load())
            rhs_ptr.unsafe_store(lhs_v)

    @__allow_legacy_custom_self_type
    def apply[
        dtype: DType,
        //,
    ](
        self: MutSpan[Scalar[dtype], _],
        func: Some[def[w: SIMDLength](SIMD[dtype, w]) -> SIMD[dtype, w]],
    ):
        """Applies the function to the `Span` inplace.

        Parameters:
            dtype: The DType.

        Args:
            func: The function to evaluate.
        """

        comptime widths = (256, 128, 64, 32, 16, 8, 4)
        var ptr = self.unsafe_ptr()
        var length = len(self)
        var processed = 0

        comptime for i in range(len(widths)):
            comptime w = widths[i]

            comptime if simd_width_of[dtype]() >= w:
                for _ in range((length - processed) // w):
                    var p_curr = ptr.unsafe_offset(processed)
                    p_curr.unsafe_store(func(p_curr.unsafe_load[width=w]()))
                    processed += w

        for i in range(length - processed):
            ptr.unsafe_offset(processed + i).unsafe_write(
                func(ptr.unsafe_offset(processed + i)[])
            )

    @__allow_legacy_custom_self_type
    def apply[
        dtype: DType,
        //,
    ](
        self: MutSpan[Scalar[dtype], _],
        func: Some[def[w: SIMDLength](SIMD[dtype, w]) -> SIMD[dtype, w]],
        *,
        cond: Some[def[w: SIMDLength](SIMD[dtype, w]) -> SIMD[.bool, w]],
    ):
        """Applies the function to the `Span` inplace where the condition is
        `True`.

        Parameters:
            dtype: The DType.

        Args:
            func: The function to evaluate.
            cond: The condition to apply the function.
        """

        comptime widths = (256, 128, 64, 32, 16, 8, 4)
        var ptr = self.unsafe_ptr()
        var length = len(self)
        var processed = 0

        comptime for i in range(len(widths)):
            comptime w = widths[i]

            comptime if simd_width_of[dtype]() >= w:
                for _ in range((length - processed) // w):
                    var p_curr = ptr.unsafe_offset(processed)
                    var vec = p_curr.unsafe_load[width=w]()
                    p_curr.unsafe_store(cond(vec).select(func(vec), vec))
                    processed += w

        for i in range(length - processed):
            var vec = ptr.unsafe_offset(processed + i)[]
            if cond(vec):
                ptr.unsafe_offset(processed + i).unsafe_write(func(vec))

    @__allow_legacy_custom_self_type
    def map_reduce[
        dtype: DType,
        map_dtype: DType,
        accum_dtype: DType,
        MapFn: def[w: SIMDLength](SIMD[dtype, w]) -> SIMD[map_dtype, w],
        ReduceFn: def(SIMD[map_dtype, _]) -> Scalar[accum_dtype],
        AccumFn: def(Scalar[accum_dtype], Scalar[accum_dtype]) -> Scalar[
            accum_dtype
        ],
        //,
    ](
        self: Span[Scalar[dtype], _, address_space=_],
        map_fn: MapFn,
        reduce_fn: ReduceFn,
        accum_fn: AccumFn = lambda lhs, rhs: (lhs + rhs),
        *,
        start: Scalar[accum_dtype] = 0,
    ) -> Scalar[accum_dtype]:
        """Maps each element, reduces each SIMD chunk, then accumulates.

        Parameters:
            dtype: Element dtype of the span.
            map_dtype: DType produced by `map_fn`.
            accum_dtype: DType of the accumulator.
            MapFn: Type of the elementwise map.
            ReduceFn: Type of the per-chunk reduction.
            AccumFn: Type of the scalar accumulation.

        Args:
            map_fn: Maps each element of a loaded SIMD chunk.
            reduce_fn: Reduces one mapped chunk to an accumulator value.
            accum_fn: Combines the accumulator with a chunk value. Defaults to
                addition.
            start: Runtime value the accumulator starts from.

        Returns:
            The reduced scalar.

        Examples:

        ```mojo
        var data = Span([1, 2, 3, 4])
        var start = 10
        var total = data.map_reduce(
            lambda [w: SIMDLength](chunk: SIMD[DType.int, w]) -> SIMD[DType.int, w]:
                chunk,
            lambda (chunk: SIMD[DType.int, _]) -> Scalar[DType.int]: chunk.reduce_add(),
            start=start,
        )
        print(total) # 20
        ```
        """

        comptime simd_width = simd_width_of[dtype]()
        var ptr = self.unsafe_ptr().as_imm()
        var length = len(self)
        var acc = start

        def run[
            width: Int
        ](idx: Int) {mut acc, imm ptr, imm map_fn, imm reduce_fn, imm accum_fn}:
            var mapped = map_fn[width](ptr.unsafe_load[width=width](idx))
            acc = accum_fn(acc, reduce_fn(mapped))

        vectorize[simd_width](length, run)
        return acc

    @__allow_legacy_custom_self_type
    def count[
        dtype: DType,
        //,
        F: def[w: SIMDLength](v: SIMD[dtype, w]) -> SIMD[.bool, w],
    ](self: Span[Scalar[dtype], _, address_space=_], func: F) -> Int:
        """Counts the amount of times the function returns `True`.

        Parameters:
            dtype: The DType.
            F: The function type to evaluate.

        Args:
            func: The function value to evaluate.

        Returns:
            The amount of times the function returns `True`.
        """

        return self.map_reduce(
            func, lambda mask -> Int: mask.reduce_bit_count()
        )

    @inline(.always)
    def unsafe_subspan(
        self, *, offset: Int, length: Int
    ) -> Self __accesses(none Self.origin):
        """Returns a subspan of the current span.

        Args:
            offset: The starting offset of the subspan (self._data + offset).
            length: The length of the new subspan.

        Returns:
            A new span representing the specified subspan.

        Safety:
            This function does not do bounds checking and assumes the current
            span contains the specified subspan.
        """
        assert (
            0 <= offset and 0 <= length and offset + length <= self._len
        ), "subspan out of bounds."
        return Self(unsafe_ptr=self._data.unsafe_offset(offset), length=length)

    @__allow_legacy_custom_self_type
    def _binary_search_index[
        dtype: DType,
        //,
    ](
        self: Span[Scalar[dtype], _, address_space=_], needle: Scalar[dtype]
    ) -> Optional[Int]:
        """Finds the index of `needle` with binary search.
        Args:
            needle: The value to binary search for.
        Returns:
            Returns None if `needle` is not present.
        Notes:
            This function will return an unspecified index if `self` is not
            sorted in ascending order.
        """

        var cursor = UInt(0)
        var length = UInt(len(self))
        var value = needle - Scalar[dtype](1)  # just to make it different
        while length > 0:
            var half = length >> 1 if length > 1 else length
            length -= half
            value = self.unsafe_get(cursor + half - 1)
            cursor += UInt(splat(value < needle)) & half

        return Optional(Int(cursor)) if value == needle else None

    def binary_search_by[
        FuncType: def(Self.T) -> Int,
    ](self, func: FuncType) -> Optional[Int] where (
        Self.address_space == .generic
    ):
        """Finds an element using binary search with a custom comparison function.

        The comparison function should return:
        - A negative value if the element is less than the target
        - Zero if the element matches the target
        - A positive value if the element is greater than the target

        Parameters:
            FuncType: The type of the supplied function.

        Args:
            func: A function that takes an element and returns an Int representing
                    the comparison result.

        Returns:
            Returns the index of the matching element if found, None otherwise.

        Notes:
            This function assumes that `self` is sorted according to the ordering
            defined by `func`. If not sorted, the result is unspecified.

        Example:
            ```mojo
            def main():
                var data: List[String] = ["a", "bb", "ccc"]
                var span = Span(data)
                var target = "bb"

                def cmp(elem: String) {target} -> Int:
                    if elem < target:
                        return -1
                    elif elem > target:
                        return 1
                    else:
                        return 0

                var index = span.binary_search_by(cmp)
                if case .some(i) = index:
                    print("Found at index: ", i)
                else:
                    print("Not found")
            ```
        """

        var span = rebind[Span[Self.T, Self.origin]](self)
        var cursor = 0
        var length = len(span)
        var cmp_result = 1  # Initialize to non-zero value

        while length > 0:
            var half = length >> Int(length > 1)
            length -= half
            var mid_idx = cursor + half - 1
            cmp_result = func(span.unsafe_get(mid_idx))

            # If cmp_result < 0, search in the right half
            cursor += splat(cmp_result < 0) & half

        return Optional(cursor) if cmp_result == 0 else None

    # ===------------------------------------------------------------------===#
    # Uninitialized memory
    # ===------------------------------------------------------------------===#

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_deinit_elements[U: Deinitable](self: MutSpan[U, _]):
        """Destroys every element, leaving the memory uninitialized.

        Each element's deinitializer runs in place, in index order, so the
        storage behind the span can be reused or released without moving
        anything out of it.

        Parameters:
            U: The span's element type.

        Safety:

        - Every element must hold a live `U`. Deinitializing an element that
          was never initialized, or that was already deinitialized, is
          undefined behavior.
        - The elements are left uninitialized. Reading them, or deinitializing
          them a second time, is undefined behavior.
        """
        comptime if is_trivially_deinitable[Self.T]:
            pass
        else:
            for i in range(len(self)):
                self._data.unsafe_offset(i).unsafe_deinit_pointee()

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_deinit_elements_with[
        U: AnyType
    ](self: MutSpan[U, _], f: Some[def(var U)], /):
        """Destroys every element by passing it to `f`, leaving the memory
        uninitialized.

        This is the `Deinitable`-free counterpart to `unsafe_deinit_elements`:
        each element is handed to `f` as an owned value, in index order, so a
        span of elements that have no destructor of their own can still be
        torn down. `U` is unconstrained, so this works for element types that
        are neither `Deinitable` nor `Movable`.

        Parameters:
            U: The span's element type.

        Args:
            f: The function that consumes, and is responsible for disposing
                of, each element.

        Safety:

        - Every element must hold a live `U`. Deinitializing an element that
          was never initialized, or that was already deinitialized, is
          undefined behavior.
        - The elements are left uninitialized. Reading them, or deinitializing
          them a second time, is undefined behavior.
        """
        for i in range(len(self)):
            self._data.unsafe_offset(i).unsafe_deinit_pointee_with(f)

    @inline(.always)
    def _unsafe_bitcast_span[
        To: AnyType
    ](self) -> Span[To, Self.origin, address_space=Self.address_space]:
        """Reinterprets this span's elements as `To`."""
        return {
            unsafe_ptr = self._data.unsafe_bitcast[To](),
            length = len(self),
        }

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_assume_init[
        U: AnyType
    ](self: Span[MaybeUninit[U], _, address_space=Self.address_space]) -> Span[
        U, self.origin, address_space=Self.address_space
    ]:
        """Reinterprets this span as a span of initialized `U` elements.

        Parameters:
            U: The type held by this span's `MaybeUninit` elements.

        Returns:
            A span of the same length over the same memory, typed as `U`, in
            the same address space.

        Safety:

        - Every element must hold a live `U`. Reading an element that was never
          initialized is undefined behavior.

        Examples:

        ```mojo
        var storage = Array[MaybeUninit[Int], 3]()
        var uninit = Span(storage)
        for i in range(len(uninit)):
            uninit[i].write(i + 1)

        # SAFETY: the loop above wrote every element.
        print(uninit.unsafe_assume_init()) # [1, 2, 3]
        ```
        """
        return self._unsafe_bitcast_span[U]()

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_init_with[
        U: AnyType
    ](
        self: MutSpan[MaybeUninit[U], _, address_space=Self.address_space],
        f: Some[def(Int) -> U],
        /,
    ) -> MutSpan[
        U, self.origin, address_space=Self.address_space
    ] where Self.address_space == .generic or conforms_to(
        U, TrivialRegisterPassable
    ):
        """Initializes every element with the result of `f(i)`.

        Constraints:
            The span must be in the generic address space unless `U`
            conforms to `TrivialRegisterPassable`.

        Parameters:
            U: The type held by this span's `MaybeUninit` elements.

        Args:
            f: A function called with each index in `[0, len(self))`,
                whose result is written to that position.

        Returns:
            A span over the newly initialized elements, covering all of `self`.

        Safety:

        - Writing over an element does not destroy what it held, so an
          element already holding a live `U` leaks whatever that `U` owns.
          Deinitialize those first.

        Examples:

        ```mojo
        var storage = Array[MaybeUninit[Int], 5]()
        var squares = Span(storage).unsafe_init_with(
            lambda (i: Int) -> Int: i * i
        )
        print(squares) # [0, 1, 4, 9, 16]
        ```
        """
        # `Pointer[U]`, not the `MaybeUninit[U]` elements: see the note in
        # `unsafe_assume_init`.
        var data = self._data.unsafe_bitcast[U]()
        for i in range(len(self)):
            data.unsafe_offset(i).unsafe_write(init_with=lambda () {ref}: f(i))
        return {unsafe_ptr = data, length = len(self)}

    # TODO: Merge into the non-raising overload above once a call that
    # `raises Never` counts as non-raising. Until then, a merged overload
    # can't run in a comptime initializer, and its cleanup on error requires
    # `U: Deinitable` even when `E` is `Never`.
    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_init_with[
        U: Deinitable, E: Movable, //
    ](
        self: MutSpan[MaybeUninit[U], _, address_space=Self.address_space],
        f: Some[def(Int) raises E -> U],
        /,
    ) raises E -> MutSpan[
        U, self.origin, address_space=Self.address_space
    ] where Self.address_space == .generic or conforms_to(
        U, TrivialRegisterPassable
    ):
        """Initializes every element with the result of `f(i)`, where `f` can
        raise.

        `U` does not need to be `Movable`. If `f` raises, this destroys the
        elements it already initialized and propagates the error, leaving
        every element uninitialized.

        Constraints:
            The span must be in the generic address space unless `U`
            conforms to `TrivialRegisterPassable`.

        Parameters:
            U: The type held by this span's `MaybeUninit` elements.
            E: The type of error that `f` raises.

        Args:
            f: A function called with each index in `[0, len(self))`,
                whose result is written to that position.

        Returns:
            A span over the newly initialized elements, covering all of `self`.

        Raises:
            E: If `f` raises for any index.

        Safety:

        - Writing over an element does not destroy what it held, so an
          element already holding a live `U` leaks whatever that `U` owns.
          Deinitialize those first.

        Examples:

        ```mojo
        def parse(i: Int) raises -> Int:
            if i == 2:
                raise "no value at index 2"
            return i

        var storage = Array[Int, 3].uninitialized()
        try:
            _ = Span(storage).unsafe_init_with(parse)
        except e:
            print(e)  # no value at index 2
        ```
        """
        # SAFETY: `MaybeUninit[U]` has the layout of `U`.
        var data = self._data.unsafe_bitcast[U]()
        var initialized = 0
        try:
            for i in range(len(self)):
                # SAFETY: `i` is in bounds, and the caller accepts that the
                # write does not destroy what the element held.
                data.unsafe_offset(i).unsafe_write(
                    init_with=lambda () raises E {ref}: f(i)
                )
                initialized += 1
        except e:
            # Other address spaces hold only `TrivialRegisterPassable`
            # elements, which have nothing to destroy.
            comptime if Self.address_space == .generic:
                # SAFETY: The loop wrote exactly the first `initialized`
                # elements, and nothing else owns them.
                unsafe_destroy_n(
                    data.unsafe_address_space_cast[.generic](), initialized
                )
            raise e^
        return {unsafe_ptr = data, length = len(self)}

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_init_copy_from[
        U: Copyable
    ](
        self: MutSpan[MaybeUninit[U], _, address_space=Self.address_space],
        copy_from: ImmSpan[U, _],
        /,
    ) -> MutSpan[
        U, self.origin, address_space=Self.address_space
    ] where Self.address_space == .generic or conforms_to(
        U, TrivialRegisterPassable
    ):
        """Initializes every element with a copy of the matching `copy_from`
        element.

        Aborts if `copy_from` is not the same length as `self`.

        Constraints:
            The span must be in the generic address space unless `U`
            conforms to `TrivialRegisterPassable`.

        Parameters:
            U: The type held by this span's `MaybeUninit` elements.

        Args:
            copy_from: The elements to copy, of the same length as `self`.

        Returns:
            A span over the newly initialized elements, covering all of `self`.

        Safety:

        - Writing over an element does not destroy what it held, so an
          element already holding a live `U` leaks whatever that `U` owns.
          Deinitialize those first.

        Examples:

        ```mojo
        var source: Array[Int, 3] = [1, 2, 3]
        var storage = Array[MaybeUninit[Int], 3]()
        var copied = Span(storage).unsafe_init_copy_from(source)
        print(copied) # [1, 2, 3]
        ```
        """
        debug_assert[assert_mode="safe"](
            len(self) == len(copy_from),
            (
                "Span.unsafe_init_copy_from: source span length does not match"
                " destination span length."
            ),
        )

        # SAFETY: `MaybeUninit[U]` has the layout of `U`.
        var data = self._data.unsafe_bitcast[U]()
        comptime if Self.address_space == .generic and is_trivially_copyable[U]:
            # SAFETY: `data` is already in the generic address space, both
            # spans have `len(self)` elements, and the caller's uninitialized
            # storage cannot overlap the initialized `copy_from`.
            unsafe_memcpy(
                dest=data.unsafe_address_space_cast[.generic](),
                src=copy_from._data,
                count=len(self),
            )
        else:
            for i in range(len(self)):
                # SAFETY: `i` is in bounds of both spans, and the caller
                # accepts that the write does not destroy what the element
                # held.
                data.unsafe_offset(i).unsafe_write(
                    copy=copy_from._data.unsafe_offset(i)[]
                )

        return self._unsafe_bitcast_span[U]()

    @inline(.always)
    @__allow_legacy_custom_self_type
    def unsafe_init_move_from[
        U: Movable
    ](
        self: MutSpan[MaybeUninit[U], _],
        move_from: MutSpan[U, _],
        /,
    ) -> MutSpan[U, self.origin]:
        """Initializes every element by moving out of the matching `move_from`
        element.

        Aborts if `move_from` is not the same length as `self`.

        Parameters:
            U: The type held by this span's `MaybeUninit` elements.

        Args:
            move_from: The elements to move out of, of the same length as
                `self`.

        Returns:
            A span over the newly initialized elements, covering all of `self`.

        Safety:

        - Writing over an element does not destroy what it held, so an
          element already holding a live `U` leaks whatever that `U` owns.
          Deinitialize those first.
        - Every element of `move_from` is left uninitialized. Reading them, or
          letting their owner destroy them, is undefined behavior.

        Examples:

        ```mojo
        var source: Array[String, 2] = ["a", "b"]
        var storage = Array[MaybeUninit[String], 2]()
        var moved = Span(storage).unsafe_init_move_from(source)
        print(moved) # ["a", "b"]
        # `source` now holds two uninitialized elements.
        ```
        """
        debug_assert[assert_mode="safe"](
            len(self) == len(move_from),
            (
                "Span.unsafe_init_move_from: source span length does not match"
                " destination span length."
            ),
        )

        comptime if is_trivially_movable[U]:
            unsafe_memcpy(
                dest=self.unsafe_ptr().unsafe_bitcast[U](),
                src=move_from.unsafe_ptr(),
                count=len(self),
            )
        else:
            for i in range(len(self)):
                self._data.unsafe_offset(i)[].unsafe_write(
                    init_with=lambda (): move_from._data.unsafe_offset(
                        i
                    ).unsafe_take_pointee()
                )

        return self._unsafe_bitcast_span[U]()
