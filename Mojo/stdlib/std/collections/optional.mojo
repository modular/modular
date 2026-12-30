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
"""Defines Optional, a type modeling a value which may or may not be present.

Optional values can be thought of as a type-safe nullable pattern.
Your value can take on a value or `None`, and you need to check
and explicitly extract the value to get it out.

Examples:

```mojo
var a = Optional(1)
var b = Optional[Int](None)
if case .some(value) = a:
    print(value)  # prints 1
if case .some(value) = b:  # b is empty, so no print
    print(value)
var c = a.or_else(2)
var d = b.or_else(2)
print(c)  # prints 1
print(d)  # prints 2
```
"""

from std.os import abort

from std.builtin._enum import EnumLike
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.builtin.rebind import downcast, rebind, rebind_var
from std.builtin.variadics import ParameterList, TypeList, _MLIR
from std.format._utils import FormatStruct, TypeNames, write_to, write_repr_to
from std.hash import Hasher
from std.memory import MaybeUninit, MutOpaquePointer, unsafe_forget_deinit
from std.reflection import call_location, reflect
from std.sys import align_of, size_of
from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)
from std.utils._nicheable import UnsafeNicheable, UnsafeCustomNicheStorage


@fieldwise_init
struct _NoneType(TrivialRegisterPassable):
    pass


@fieldwise_init
struct EmptyOptionalError[T: AnyType](
    ImplicitlyCopyable, RegisterPassable, Writable
):
    """An error type for when an empty `Optional` is accessed.

    Parameters:
        T: The type of the value that was accessed in the `Optional`.
    """

    def write_to(self, mut writer: Some[Writer]):
        """Writes the error to a `Writer`.

        Args:
            writer: The `Writer` to write to.
        """
        FormatStruct(writer, "EmptyOptionalError").params(
            TypeNames[Self.T]()
        ).fields()

    def write_repr_to(self, mut writer: Some[Writer]):
        """Writes the error to a `Writer`.

        Args:
            writer: The `Writer` to write to.
        """
        self.write_to(writer)


# ===-----------------------------------------------------------------------===#
# Optional storage
# ===-----------------------------------------------------------------------===#


trait _OptionalStorage(Deinitable, ImplicitlyCopyable):
    """The layout of an `Optional[T]`: either empty, or holding a `T`.

    A storage is raw bits. It never copies, moves or destroys the element;
    `Optional` does that, so each storage only decides where the element and
    the empty state live:

    - `_TaggedOptionalStorage`: an untagged union followed by a one-byte tag.
    - `_NichedOptionalStorage`: for an `UnsafeNicheable` `T`, stores the empty
      state as niche 0 of `T`, so the storage is no larger than `T`.
    """

    def __init__(out self):
        """Creates empty storage."""
        ...

    # TODO: Replace this with an `init_with` initializer that writes the
    # element, so that storage never claims an element it does not hold. The
    # value initializer of `Optional` needs call-once (`def() deinit`) closures
    # to move its value into such a closure, and `_to_device_type` needs a form
    # that writes the element through a pointer.
    def __init__(out self, *, unsafe_some_uninit: Tuple[]):
        """Creates storage that holds an element, without writing it.

        The caller must write the element through `unsafe_element_ptr()`
        before the storage is read.
        """
        ...

    def is_some(self) -> Bool:
        """Returns whether the storage holds an element."""
        ...

    def unsafe_element_ptr[U: AnyType](ref self) -> Pointer[U, origin_of(self)]:
        """Returns a pointer to the element, without checking that the storage
        holds one.

        Parameters:
            U: The element type of the `Optional`.
        """
        ...


struct _TaggedOptionalStorage[T: AnyType](
    ImplicitlyCopyable,
    RegisterPassable where conforms_to(T, RegisterPassable),
    _OptionalStorage,
):
    """Stores the element in an untagged union, followed by a tag.

    This is the layout of `!kgen.variant<_NoneType, Tuple[T]>`, the storage of
    `OptionalReg[T]`: the element at offset 0, then a one-byte tag holding the
    index of the active case. `Optional[T]` can therefore bitcast from
    `OptionalReg[T]`.

    The tag is a `UInt8`, not a `Bool`. A `Bool` field is an `i1` in memory,
    and LLVM does not forward an `i1` store to the byte-sized load that
    copying the storage through a union (an enum payload) produces, so the
    tag of such a copy would no longer fold to a constant.
    """

    var _payload: __mlir_type[`!kgen.untagged_union<`, Tuple[Self.T], `>`]
    var _tag: Bool

    @inline(.always)
    def __init__(out self):
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(self._payload)
        )
        self._tag = False

    @inline(.always)
    def __init__(out self, *, unsafe_some_uninit: Tuple[]):
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(self._payload)
        )
        self._tag = True

    @inline(.always)
    def is_some(self) -> Bool:
        return self._tag

    @inline(.always)
    def unsafe_element_ptr[U: AnyType](ref self) -> Pointer[U, origin_of(self)]:
        comptime assert U == Self.T
        # SAFETY: The only member of `_payload` is a `Tuple[T]`, which has the
        # layout of `T`. `_payload` is part of `self`, so the pointer can have
        # the origin of `self`.
        return (
            Pointer(to=self._payload)
            .unsafe_origin_cast[origin_of(self)]()
            .unsafe_bitcast[U]()
        )


trait _NicheBits(Deinitable, ImplicitlyCopyable):
    """The raw memory of a niche-optimized element."""

    pass


struct _DefaultNicheBits[T: AnyType](
    ImplicitlyCopyable,
    RegisterPassable where conforms_to(T, RegisterPassable),
    _NicheBits,
):
    """Stores the element's bytes in an untagged union."""

    var _bits: __mlir_type[`!kgen.untagged_union<`, Tuple[Self.T], `>`]


struct _CustomNicheBits[T: UnsafeCustomNicheStorage](
    ImplicitlyCopyable, RegisterPassable, _NicheBits
):
    """Stores the element's bytes as its `NicheStorage`, so the storage lowers
    to the MLIR type the element chooses (for example `!kgen.pointer`)."""

    var _bits: Self.T.NicheStorage


comptime _NicheBitsFor[T: AnyType]: _NicheBits = _CustomNicheBits[
    downcast[T, UnsafeCustomNicheStorage]
] if conforms_to(T, UnsafeCustomNicheStorage) else _DefaultNicheBits[T]


struct _NichedOptionalStorage[T: UnsafeNicheable](
    ImplicitlyCopyable,
    RegisterPassable where conforms_to(T, RegisterPassable),
    _OptionalStorage,
):
    """Stores the empty state as niche 0 of the element, so the storage has
    no tag and is the size of `T`."""

    var _bits: _NicheBitsFor[Self.T]

    @inline(.always)
    def _memory(
        ref self,
    ) -> Pointer[MaybeUninit[Self.T], origin_of(self)]:
        comptime assert (
            size_of[_NicheBitsFor[Self.T]]() == size_of[Self.T]()
        ), "the niche storage must be the size of the element"
        comptime assert (
            align_of[_NicheBitsFor[Self.T]]() == align_of[Self.T]()
        ), "the niche storage must have the alignment of the element"
        # SAFETY: The asserts above make `_bits` the size and alignment of `T`,
        # and `MaybeUninit` accepts any bits. `_bits` is part of `self`, so the
        # pointer can have the origin of `self`.
        return (
            Pointer(to=self._bits)
            .unsafe_origin_cast[origin_of(self)]()
            .unsafe_bitcast[MaybeUninit[Self.T]]()
        )

    @inline(.always)
    def __init__(out self):
        comptime assert (
            Self.T.niche_count() > 0
        ), "UnsafeNicheable must specify at least 1 invalid bit pattern"
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(self._bits)
        )
        Self.T.write_niche[index=0](self._memory())

    @inline(.always)
    def __init__(out self, *, unsafe_some_uninit: Tuple[]):
        # Writing the element overwrites the niche.
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(self._bits)
        )

    @inline(.always)
    def is_some(self) -> Bool:
        return Self.T.classify_niche(self._memory()) == .not_a_niche

    @inline(.always)
    def unsafe_element_ptr[U: AnyType](ref self) -> Pointer[U, origin_of(self)]:
        comptime assert U == Self.T
        # SAFETY: `MaybeUninit[T]` has the layout of `T`.
        return self._memory().unsafe_bitcast[U]()


comptime _OptionalStorageFor[T: AnyType] = _NichedOptionalStorage[
    downcast[T, UnsafeNicheable]
] if conforms_to(T, UnsafeNicheable) else _TaggedOptionalStorage[T]


# ===-----------------------------------------------------------------------===#
# Optional
# ===-----------------------------------------------------------------------===#


@stable(since="1.0")
struct Optional[T: AnyType](
    Boolable,
    Copyable where conforms_to(T, Copyable),
    Defaultable,
    Deinitable where conforms_to(T, Deinitable),
    DevicePassable where conforms_to(T, DevicePassable) and conforms_to(
        T, Copyable
    ),
    EnumLike,
    Equatable where conforms_to(T, Equatable),
    Hashable where conforms_to(T, Hashable),
    ImplicitlyCopyable where conforms_to(T, ImplicitlyCopyable),
    Iterable,
    IterableOwned where conforms_to(T, Movable & Deinitable),
    Movable where conforms_to(T, Movable),
    RegisterPassable where conforms_to(T, RegisterPassable),
    Writable where conforms_to(T, Writable),
):
    """A type modeling a value which may or may not be present.

    Parameters:
        T: The type of value stored in the `Optional`.

    Optional values can be thought of as a type-safe nullable pattern.
    Your value can take on a value or `None`, and you need to check
    and explicitly extract the value to get it out.

    ## Layout

    The layout of `Optional` is not guaranteed and may change at any time.
    The implementation may apply niche optimizations (for example, storing the
    `None` sentinel inside spare bits of `T`) that alter the resulting layout.
    Do not rely on `size_of[Optional[T]]()` or `align_of[Optional[T]]()` being
    stable across compiler versions. The only guarantee is that the size and
    alignment will be at least as large as those of `T` itself.

    If you need to inspect the current size or alignment, use `size_of` and
    `align_of`, but treat the results as non-stable implementation details.

    Examples:

    ```mojo
    var a = Optional(1)
    var b = Optional[Int](None)
    if case .some(value) = a:
        print(value)  # prints 1
    if case .some(value) = b:  # b is empty, so no print
        print(value)
    var c = a.or_else(2)
    var d = b.or_else(2)
    print(c)  # prints 1
    print(d)  # prints 2
    ```
    """

    # A `where`-gated member can't satisfy a parameterized associated alias, so
    # this alias stays well-formed for every `T` via `downcast` (mirroring
    # `Array`); only the unparameterized `IteratorOwnedType` can be gated.
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = _OptionalIter[downcast[Self.T, Movable & Deinitable]]
    """The iterator type for this optional.

    Parameters:
        iterable_mut: Whether the iterable is mutable.
        iterable_origin: The origin of the iterable.
    """

    # TODO(MOCO-4308): Remove redundant 'Movable' constraint
    comptime IteratorOwnedType: Iterator where conforms_to(
        Self.T, Movable & Deinitable
    ) = _OptionalIter[Self.T]
    """The owned iterator type for this optional."""

    comptime Element = Self.T
    """The element type of this optional."""

    comptime _DevicePayloadType: AnyType = Self.T.device_type if conforms_to(
        Self.T, DevicePassable
    ) else Self.T
    """The device-side payload type: the payload's `device_type` when it is
    `DevicePassable`, otherwise the payload type itself."""

    comptime device_type: AnyType = Optional[Self._DevicePayloadType]
    """The device-side type for this optional."""

    comptime _Storage: _OptionalStorage = _OptionalStorageFor[Self.T]
    var _storage: Self._Storage

    comptime __unsafe_is_trivially_deinitable = is_trivially_deinitable[Self.T]
    comptime __unsafe_is_trivially_copyable = is_trivially_copyable[Self.T]
    comptime __unsafe_is_trivially_movable = is_trivially_movable[Self.T]

    comptime _InteriorOrigin[origin: Origin] = origin._get_owned_interior[
        "value"
    ]

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @stable(since="1.0")
    def __init__(out self):
        """Constructs an empty `Optional`.

        Examples:

        ```mojo
        var instance = Optional[String]()
        print(instance) # Output: None
        ```
        """
        self._storage = Self._Storage()

    @stable(since="1.0")
    @implicit
    def __init__(
        out self, var value: Self.T
    ) where conforms_to(Self.T, Movable):
        """Constructs an `Optional` containing a value.

        Args:
            value: The value to store in the `Optional`.

        Examples:

        ```mojo
        var instance = Optional[String]("Hello")
        print(instance) # Output: 'Hello'
        ```
        """
        # SAFETY: The new storage holds an element that is not written yet.
        self._storage = Self._Storage(unsafe_some_uninit=())
        self._unsafe_element_ptr().unsafe_write(value^)

    def __init__[F: def() -> Self.T](out self, *, init_with: F):
        """Constructs an `Optional` holding a value produced in place by `call`.

        The value returned by `call` is constructed directly into the
        `Optional`'s storage without being moved, so this is the only way to
        populate an `Optional` whose element type is not `Movable`. For a
        `Movable` element type, prefer the value constructor.

        The `init_with` keyword is required to disambiguate from the value
        constructor: a closure is itself a storable value, so a positional
        `Optional(f)` would store `f` rather than call it.

        Parameters:
            F: The type of the initializer closure.

        Args:
            init_with: A closure returning the value to store. Called exactly once.

        Examples:

        ```mojo
        @fieldwise_init
        struct Pinned(not Movable):
            var value: Int

        def make() -> Pinned:
            return Pinned(7)

        def main():
            var opt = Optional[Pinned](init_with=make)
            print(opt.value().value)  # Output: 7
        ```
        """
        # SAFETY: The new storage holds an element that is not written yet.
        self._storage = Self._Storage(unsafe_some_uninit=())
        self._unsafe_element_ptr().unsafe_write(init_with=init_with)

    @stable(since="1.0")
    @inline(.always)
    def __init__(out self, *, copy: Self) where conforms_to(Self.T, Copyable):
        """Copies an `Optional`, copying its value when it holds one.

        Args:
            copy: The `Optional` to copy.
        """
        comptime if Self.__unsafe_is_trivially_copyable:
            self._storage = copy._storage
        else:
            if copy:
                # SAFETY: `copy` holds an element, and the new storage holds an
                # element that is not written yet.
                self._storage = Self._Storage(unsafe_some_uninit=())
                self._unsafe_element_ptr().unsafe_write(
                    copy=copy._unsafe_unchecked_value()
                )
            else:
                self._storage = Self._Storage()

    @stable(since="1.0")
    @inline(.always)
    def __init__(
        out self, *, deinit move: Self
    ) where conforms_to(Self.T, Movable):
        """Moves an `Optional`, moving its value when it holds one.

        Args:
            move: The `Optional` to move.
        """
        comptime if Self.__unsafe_is_trivially_movable:
            self._storage = move._storage
        else:
            if move:
                # SAFETY: `move` holds an element, and the new storage holds an
                # element that is not written yet. `move` is `deinit` and its
                # storage never destroys the element, so nothing reads or
                # destroys the moved-from element.
                self._storage = Self._Storage(unsafe_some_uninit=())
                self._unsafe_element_ptr().unsafe_write_move_from(
                    move._unsafe_element_ptr()
                )
            else:
                self._storage = Self._Storage()

    @stable(since="1.0")
    @inline(.always)
    def __deinit__(deinit self) where conforms_to(Self.T, Deinitable):
        """Destroys the value, if the `Optional` holds one."""
        comptime if not Self.__unsafe_is_trivially_deinitable:
            if self:
                # SAFETY: `self` holds an element, and the storage never
                # destroys it, so this is the only place that does.
                self._unsafe_element_ptr().unsafe_deinit_pointee()

    # TODO(MSTDL-715):
    #   This initializer should not be necessary, we should need
    #   only the initializer from a `NoneType`.
    @doc_hidden
    @implicit
    def __init__(out self, value: NoneType._mlir_type):
        """Constructs an empty `Optional`.

        Args:
            value: Must be exactly `None`.

        Examples:

        ```mojo
        var instance = Optional[String](None)
        print(instance) # Output: None
        ```
        """
        self = Self(value=NoneType(value))

    @implicit
    def __init__(out self, value: NoneType):
        """Constructs an empty `Optional`.

        Args:
            value: Must be exactly `None`.

        Examples:

        ```mojo
        var instance = Optional[String](None)
        print(instance) # Output: None
        ```
        """
        self = Self()

    @inline(.nodebug)
    @implicit
    @doc_hidden
    def __init__(
        out self, optional_reg: OptionalReg[Self.T]
    ) where conforms_to(Self.T, TrivialRegisterPassable):
        """Implicitly cast an `OptionalReg[T]` to an `Optional[T]`."""
        # SAFETY: Each `OptionalReg` storage matches the storage that
        # `Optional` selects for the same `T`. The asserts check size and
        # alignment only; the tests check the tag's position and values.
        comptime assert (
            size_of[Self]() == size_of[OptionalReg[Self.T]]()
        ), "Optional and OptionalReg must have the same size"
        comptime assert (
            align_of[Self]() == align_of[OptionalReg[Self.T]]()
        ), "Optional and OptionalReg must have the same alignment"
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))
        Pointer(to=self).unsafe_bitcast[OptionalReg[Self.T]]()[] = optional_reg

    @inline(.always)
    @implicit
    def __init__[
        mut: Bool,
        U: AnyType,
        origin: Origin[mut=mut],
        address_space: AddressSpace,
        //,
    ](
        out self: Optional[
            Pointer[U, ImmOrigin(origin), address_space=address_space]
        ],
        value: Optional[Pointer[U, origin, address_space=address_space]],
    ):
        """Implicitly casts an optional mutable pointer to an optional
        immutable pointer, mirroring the implicit mutable-to-immutable
        initializer on `Pointer` itself.

        Parameters:
            mut: The mutability of the source pointer's origin.
            U: The pointee type.
            origin: The origin of the source pointer.
            address_space: The address space of the pointer.

        Args:
            value: The optional pointer to cast from.
        """
        # SAFETY:
        # The types here only differ in origin however the layout of them
        # is the exact same and it's always safe to cast to an immutable origin.
        self = Pointer(to=value).unsafe_bitcast[type_of(self)]()[]

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    def __is__(self, other: NoneType) -> Bool:
        """Returns `True` if the Optional has no value.

        Args:
            other: The value to compare to (None).

        Returns:
            True if the Optional has no value and False otherwise.

        Notes:
            It allows you to use the following syntax:
            `if my_optional is None:`.
        """
        return not self.__bool__()

    def __isnot__(self, other: NoneType) -> Bool:
        """Returns `True` if the Optional has a value.

        Args:
            other: The value to compare to (None).

        Returns:
            True if the Optional has a value and False otherwise.

        Notes:
            It allows you to use the following syntax:
            `if my_optional is not None:`.
        """
        return self.__bool__()

    def __eq__(self, rhs: type_of(None)) -> Bool:
        """Returns `True` if a value is not present.

        Args:
            rhs: The `None` value to compare to.

        Returns:
            `True` if a value is not present, `False` otherwise.
        """
        return self is None

    def __eq__(self, rhs: Self) -> Bool where conforms_to(Self.T, Equatable):
        """Returns `True` if this is the same as another `Optional` value,
        meaning both are absent, or both are present and have the same
        underlying value.

        Args:
            rhs: The value to compare to.

        Returns:
            True if the values are the same.
        """
        if self:
            if rhs:
                return (
                    self._unsafe_unchecked_value()
                    == rhs._unsafe_unchecked_value()
                )
            return False
        return not rhs

    def __ne__(self, rhs: type_of(None)) -> Bool:
        """Returns `True` if a value is present.

        Args:
            rhs: The `None` value to compare to.

        Returns:
            `False` if a value is not present, `True` otherwise.
        """
        return self is not None

    # ===-------------------------------------------------------------------===#
    # Trait implementations
    # ===-------------------------------------------------------------------===#

    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        """Iterates over the Optional's possibly contained value.

        Optionals act as a collection of size 0 or 1.

        Returns:
            An iterator over the Optional's value (if present).

        Examples:

        ```mojo
        var instance = Optional("Hello")
        for value in instance:
            print(value) # Output: Hello
        instance = None
        for value in instance:
            print(value) # Does not reach line
        ```
        """
        comptime assert conforms_to(
            Self.T, Movable & Deinitable
        ) and conforms_to(
            Self.T, Copyable
        ), "Cannot iterate over a non-copyable or non-movable Optional."
        # Rebind the copy to the `downcast` element type that the borrow-side
        # `IteratorType` alias names.
        comptime E = downcast[Self.T, Movable & Deinitable]
        return _OptionalIter[E](rebind_var[Optional[E]](self.copy()))

    def __iter__(
        var self,
    ) -> Self.IteratorOwnedType where conforms_to(Self.T, Movable & Deinitable):
        """Consume the Optional and return an iterator over its value.

        Optionals act as a collection of size 0 or 1.

        Returns:
            An iterator that owns the Optional's value (if present).
        """
        return _OptionalIter[Self.T](self^)

    @inline(.always)
    def bounds(self) -> Tuple[Int, Optional[Int]]:
        """Returns the bounds of the `Optional`, which is 0 or 1.

        Returns:
            A tuple containing the length (0 or 1) and an `Optional` containing the length.

        Examples:

        ```mojo
        def bounds():
            var empty_instance = Optional[Int]()
            var populated_instance = Optional[Int](50)

            # Bounds returns a tuple: (`bounds`, `Optional` version of `bounds`)
            # with the length of the `Optional`.
            print(empty_instance.bounds()[0])     # 0
            print(populated_instance.bounds()[0]) # 1
            print(empty_instance.bounds()[1])     # 0
            print(populated_instance.bounds()[1]) # 1
        ```
        """
        var len = 1 if self else 0
        return (len, {len})

    @stable(since="1.0")
    @inline(.always)
    def __bool__(self) -> Bool:
        """Returns true if the Optional has a value.

        Returns:
            True if the `Optional` has a value and False otherwise.
        """
        return self._storage.is_some()

    @inline(.always)
    def __invert__(self) -> Bool:
        """Returns False if the `Optional` has a value.

        Returns:
            False if the `Optional` has a value and True otherwise.
        """
        return not self

    @inline(.always)
    def __getitem__(
        ref self,
    ) raises EmptyOptionalError[Self.T] -> ref[
        Self._InteriorOrigin[origin_of(self)]
    ] Self.T:
        """Retrieves a reference to the value inside the `Optional`.

        Returns:
            A reference to the value inside the `Optional`.

        Raises:
            On empty `Optional`.
        """
        if not self:
            raise EmptyOptionalError[Self.T]()
        return self._unsafe_unchecked_value()

    def _write_to[
        *, is_repr: Bool
    ](self, mut writer: Some[Writer]) where conforms_to(Self.T, Writable):
        if self:
            comptime if is_repr:
                self._unsafe_unchecked_value().write_repr_to(writer)
            else:
                self._unsafe_unchecked_value().write_to(writer)
        else:
            writer.write_string("None")

    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes this `Optional` to a `Writer`.

        Args:
            writer: The object to write to.
        """
        self._write_to[is_repr=False](writer)

    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes this `Optional`'s representation to a `Writer`.

        Args:
            writer: The object to write to.
        """

        var self_ptr = Pointer(to=self)

        def fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_to[is_repr=True](w)

        FormatStruct(writer, "Optional").params(TypeNames[Self.T]()).fields(
            fields
        )

    @stable(since="1.3")
    def __hash__[
        H: Hasher
    ](self, mut hasher: H) where conforms_to(Self.T, Hashable):
        """Updates hasher with the hash of the contained value, if present.

        A `None` optional hashes differently from any present value.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        if self:
            # Tag the hash so that hash(T) != hash(Optional[T](..)).
            UInt8(1).__hash__(hasher)
            self._unsafe_unchecked_value().__hash__(hasher)
        else:
            UInt8(0).__hash__(hasher)

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ) where conforms_to(Self.T, DevicePassable) and conforms_to(
        Self.T, Copyable
    ):
        """Convert to device type and store at the target address.

        Args:
            encoder: Target specific device type encoder.
            target: The target pointer to store the device type.
        """
        comptime DevT = Self._DevicePayloadType
        ref dev = target.unsafe_bitcast[Optional[DevT]]()[]
        if self:
            dev._storage = Optional[DevT]._Storage(unsafe_some_uninit=())
            self._unsafe_unchecked_value()._to_device_type(
                encoder, dev._unsafe_element_ptr().unsafe_bitcast[NoneType]()
            )
        else:
            dev._storage = Optional[DevT]._Storage()

    @staticmethod
    def get_type_name() -> (
        String
    ) where conforms_to(Self.T, DevicePassable) and conforms_to(
        Self.T, Copyable
    ):
        """Gets the human-readable type name for this `Optional` type.

        Returns:
            A string representation of the type, e.g. `Optional[Int]`.
        """
        return String(t"Optional[{reflect[Self.T].name()}]")

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def value(ref self) -> ref[Self._InteriorOrigin[origin_of(self)]] Self.T:
        """Retrieves a reference to the value of the `Optional`.

        Returns:
            A reference to the contained data of the `Optional` as a reference.

        Notes:
            This will abort on empty `Optional`.

        Examples:

        ```mojo
        var instance = Optional("Hello")
        var x = instance.value()
        print(x) # Hello
        # instance = Optional[String]() # Uncomment both lines to crash
        # print(instance.value())       # Attempts to take value from `None`
        ```
        """
        if not self.__bool__():
            abort(
                (
                    "`Optional.value()` called on empty `Optional`. Consider"
                    " using `if optional:` to check whether the `Optional` is"
                    " empty before calling `.value()`, or use `.or_else()` to"
                    " provide a default value."
                ),
                location=call_location(),
            )

        return self._unsafe_unchecked_value()

    @inline(.always)
    def _unsafe_unchecked_value(
        ref self,
    ) -> ref[Self._InteriorOrigin[origin_of(self)]] Self.T:
        return self._unsafe_element_ptr()._get_ref_with_unsafe_interior_origin[
            "value", origin_of(self)
        ]()

    @inline(.always)
    def _unsafe_element_ptr(
        ref self,
    ) -> Pointer[Self.T, origin_of(self._storage)]:
        """Returns a pointer to the element of the `some` payload, without
        checking that the `Optional` holds one."""
        return self._storage.unsafe_element_ptr[Self.T]()

    @inline(.always)
    def _unsafe_take_element(
        deinit self, out value: Self.T
    ) where conforms_to(Self.T, Movable):
        """Moves the element out of the `some` payload, without checking that
        the `Optional` holds one."""
        value = self._unsafe_element_ptr().unsafe_take_pointee()

    # ===-------------------------------------------------------------------===#
    # EnumLike
    # ===-------------------------------------------------------------------===#

    comptime _enum_case_names = ParameterList.Of[
        "none".value, "some".value
    ].values
    comptime _enum_case_types: _MLIR.KGENParamListType[AnyType] = TypeList.Of[
        Trait=AnyType, Tuple[], Tuple[Self.T]
    ].values

    @inline(.always)
    def _get_enum_discriminant(self) -> Int:
        """Returns 0 for `none` and 1 for `some`."""
        return 1 if self else 0

    @inline(.always)
    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[Self._InteriorOrigin[origin_of(self)]] TypeList[
        Trait=AnyType, Self._enum_case_types
    ]()[id]:
        """Returns a reference to the `some` payload.

        Only valid when the discriminant is `1` (`some`).
        """
        comptime assert id != 0, "cannot get payload for the none case"
        return rebind[TypeList[Trait=AnyType, Self._enum_case_types]()[id]](
            self._unsafe_element_ptr()
            .unsafe_bitcast[Tuple[Self.T]]()
            ._get_ref_with_unsafe_interior_origin["value", origin_of(self)]()
        )

    @inline(.always)
    def unsafe_value(
        ref self,
    ) -> ref[Self._InteriorOrigin[origin_of(self)]] Self.T:
        """Unsafely retrieve a reference to the value of the `Optional`.

        Returns:
            A reference to the contained data of the `Optional` as a reference.

        Notes:
            This will **not** abort on empty `Optional`.

        Examples:

        ```mojo
        var instance = Optional("Hello")
        var x = instance.unsafe_value()
        print(x) # Hello
        instance = Optional[String](None)

        # Best practice:
        if instance:
            var y = instance.unsafe_value() # Will not reach this line
            print(y)

        # In debug builds, this will deterministically abort:
        var y = instance.unsafe_value()
        print(y)
        ```
        """
        assert self.__bool__(), "`.value()` on empty `Optional`"
        return self._unsafe_unchecked_value()

    def take(mut self) -> Self.T where conforms_to(Self.T, Movable):
        """Moves the value out of the `Optional`.

        Returns:
            The contained data of the `Optional` as an owned T value.

        Notes:
            This will abort on empty `Optional`.

        Examples:

        ```mojo
        var instance = Optional("Hello")
        print(instance.bounds()[0])  # Output: 1
        var x = instance.take() # Moves value from `instance` to `x`
        print(x)  # Output: Hello

        # `instance` is now `Optional(None)`
        print(instance.bounds()[0])  # Output: 0
        print(instance)  # Output: None

        # Best practice
        if instance:
            var y = instance.take()  # Won't reach this line
            print(y)

        # Used directly
        # y = instance.take()         # ABORT: `Optional.take()` called on empty `Optional` (via runtime `abort`)
        # print(y)                    # Does not reach this line
        ```
        """
        if not self.__bool__():
            abort(
                "`Optional.take()` called on empty `Optional`. Consider using"
                " `if optional:` to check whether the `Optional` is empty"
                " before calling `.take()`, or use `.or_else()` to provide a"
                " default value."
            )
        return self.unsafe_take()

    def unsafe_take(mut self) -> Self.T where conforms_to(Self.T, Movable):
        """Unsafely move the value out of the `Optional`.

        Returns:
            The contained data of the `Optional` as an owned T value.

        Notes:
            This will **not** abort on empty `Optional`.

        Examples:

        ```mojo
        var instance = Optional("Hello")
        print(instance.bounds()[0])     # Output: 1
        var x = instance.unsafe_take()  # Moves value from `instance` to `x`
        print(x)                        # Output: Hello

        # `instance` is now `Optional(None)`
        print(instance.bounds()[0])     # Output: 0
        print(instance)                 # Output: None

        # Best practice:
        if instance:
            var y = instance.unsafe_take() # Won't reach this line
            print(y)

        # In debug builds, this will deterministically abort:
        var y = instance.unsafe_take()      # ABORT: `Optional.take()` called on empty `Optional` (via `debug_assert`)
        print(y)                        # Does not reach this line
        ```
        """
        assert self.__bool__(), "`.unsafe_take()` on empty `Optional`"
        var value = self._unsafe_element_ptr().unsafe_take_pointee()
        self._storage = Self._Storage()
        return value^

    def deinit_with[F: def(var Self.T)](deinit self, deinit_func: F, /):
        """Destroys the value contained in this `Optional` in-place using a
        caller-provided deinitializer function.

        This method can be used to destroy `Optional` values whose element
        type is not `Deinitable`. The `__deinit__` on `Optional`
        requires `T: Deinitable`, so explicit-deinit users must
        destroy an `Optional[T]` through this API instead.

        If `self` is empty, `deinit_func` is not called. Otherwise
        `deinit_func` is called exactly once on the contained value.

        Parameters:
            F: The type of the caller-provided deinitializer function.

        Args:
            deinit_func: Caller-provided deinitializer function for destroying
                an instance of `Self.T`. Not called when `self` is empty.

        Examples:

        ```mojo
        @fieldwise_init
        struct ExplicitDeinit(Movable, not Deinitable):
            var data: Int

            def explicit_deinit(deinit self):
                pass

        def main():
            var opt = Optional(ExplicitDeinit(5))
            opt^.deinit_with(ExplicitDeinit.explicit_deinit)
        ```
        """
        if self:
            # SAFETY: We just checked that the `Optional` holds a `T`.
            self._unsafe_element_ptr().unsafe_deinit_pointee_with(deinit_func)

    def deinit_assert_empty(deinit self):
        """Destroys an empty `Optional`, asserting that it holds no value.

        Use this on an `Optional[T]` whose element type is not
        `Deinitable` when the value is known to be empty. Unlike
        `deinit_with`, it takes no deinitializer function (there is no live
        value to destroy). In safe-assert builds it aborts if the `Optional`
        is non-empty.

        Examples:

        ```mojo
        @fieldwise_init
        struct ExplicitDeinit(Movable, not Deinitable):
            var data: Int

        def main():
            var opt: Optional[ExplicitDeinit] = None
            opt^.deinit_assert_empty()
        ```
        """
        debug_assert[assert_mode="safe"](
            not self,
            "`deinit_assert_empty()` called on a non-empty `Optional`",
        )

    def or_else(
        deinit self, var default: Self.T
    ) -> Self.T where conforms_to(Self.T, Movable & Deinitable):
        """Returns the underlying value contained in the `Optional` or a default
        value if the `Optional`'s underlying value is not present.

        Args:
            default: The new value to use if no value was present.

        Returns:
            The underlying value contained in the `Optional` or a default value.

        Examples:

        ```mojo
        var instance = Optional("Hello")
        print(instance)                  # Output: 'Hello'
        print(instance.or_else("Bye"))   # Output: Hello
        instance = None
        print(instance)                  # Output: None
        print(instance.or_else("Bye"))   # Output: Bye
        ```
        """
        if self:
            return self^._unsafe_take_element()
        return default^

    # TODO(MOCO-5645): Accept a closure that `raises E` once overload
    # inference no longer crashes on a contextual `.member` argument such as
    # `or_else(.single(x))`.
    def or_else(
        deinit self, default_with: Some[def() -> Self.T]
    ) -> Self.T where conforms_to(Self.T, Movable):
        """Returns the underlying value contained in the `Optional`, or the
        result of calling `default_with` if the `Optional` is empty.

        Unlike the overload that takes a value, this one computes the fallback
        only when it is needed, so the fallback can be expensive to compute or
        have side effects.

        Args:
            default_with: A closure that returns the value to use if no value
                was present. Not called if a value is present.

        Returns:
            The underlying value contained in the `Optional`, or the result of
            `default_with`.

        Constraints:
            `T` must be `Movable`, because the contained value is moved out
            and returned.

        Examples:

        ```mojo
        var instance = Optional("Hello")
        print(instance.or_else(lambda: String("Bye")))  # Output: Hello
        instance = None
        print(instance.or_else(lambda: String("Bye")))  # Output: Bye
        ```
        """
        if self:
            return self^._unsafe_take_element()
        # SAFETY: `self` is empty, so there is no value to destroy.
        unsafe_forget_deinit(self^)
        return default_with()

    @__allow_legacy_custom_self_type
    def copied[
        mut: Bool,
        origin: Origin[mut=mut],
        //,
        _T: Copyable,
    ](self: Optional[Pointer[_T, origin]]) -> Optional[_T]:
        """Converts an `Optional` containing a Pointer to an `Optional` of an
        owned value by copying.

        Parameters:
            mut: Mutability of the pointee origin.
            origin: Origin of the contained `Pointer`.
            _T: Type of the owned result value.

        Returns:
            An `Optional` containing an owned copy of the pointee value.

        Examples:

        Copy the value of an `Optional[Pointer[_]]`

        ```mojo
        var data = "foo"
        var opt = Optional(Pointer(to=data))
        var opt_owned: Optional[String] = opt.copied()
        print(opt_owned)  # Output: foo
        ```

        Notes:
            If `self` is an empty `Optional`, the returned `Optional` will be
            empty as well.
        """
        if case .some(ptr) = self:
            return ptr[].copy()
        return None

    @__allow_legacy_custom_self_type
    @inline(.nodebug)
    def _unsafe_nullable[
        U: AnyType, origin: Origin, address_space: AddressSpace
    ](
        self: Optional[Pointer[U, origin, address_space=address_space]],
        out result: type_of(self).T,
    ):
        result = Pointer(to=self).unsafe_bitcast[type_of(result)]()[]

    def map[
        To: Movable,
        //,
        Mapper: def(var Self.T) -> To,
    ](deinit self, mapper: Mapper) -> Optional[To] where conforms_to(
        Self.T, Movable
    ):
        """Applies a function to the contained value (if any), returning an
        `Optional` containing the result.

        Transforms `Optional[T]` into `Optional[To]` by applying `mapper` to
        the contained value. If `self` is empty, returns an empty `Optional[To]`
        without calling `mapper`.

        Parameters:
            To: The result type of the mapping closure.
            Mapper: The type of the mapping closure.

        Args:
            mapper: The closure to apply to the contained value.

        Returns:
            An `Optional[To]` containing the mapped value, or `None` if `self`
            was empty.

        Examples:

        Map the value inside an `Optional` to a different type:

        ```mojo
        var opt = Optional("hello")
        var length = opt.map(String.byte_length)
        print(length.value())  # Output: 5
        ```

        If the `Optional` is empty, the mapper is not called:

        ```mojo
        var opt = Optional[String](None)
        var length = opt.map(String.byte_length)
        print(length.or_else(-1))  # Output: -1
        ```
        """
        if self:
            return {mapper(self^._unsafe_take_element())}
        else:
            # SAFETY:
            # We are `None` therefore we can safely forget self.
            unsafe_forget_deinit(self^)
            return None

    def and_then[
        To: Movable,
        //,
        Mapper: def(var Self.T) -> Optional[To],
    ](deinit self, mapper: Mapper) -> Optional[To] where conforms_to(
        Self.T, Movable
    ):
        """Calls `mapper` on the contained value (if any), returning the result.

        Unlike `map()`, the mapper function itself returns an `Optional`. This
        allows chaining operations that may each independently fail. Sometimes
        called "flat map" in other languages.

        Parameters:
            To: The value type of the `Optional` returned by the mapper.
            Mapper: The type of the mapping function.

        Args:
            mapper: The function to apply to the contained value. Must return
                an `Optional[To]`.

        Returns:
            The `Optional[To]` returned by `mapper`, or `None` if `self` was
            empty.

        Examples:

        Chain operations that may each return `None`:

        ```mojo
        def try_parse_int(s: String) -> Optional[Int]:
            try:
                return Int(s)
            except:
                return None

        def main():
            var opt = Optional("42")
            var parsed = opt.and_then(try_parse_int)
            print(parsed.value())  # Output: 42
        ```

        If the `Optional` is empty, the mapper is not called:

        ```mojo
        def try_parse_int(s: String) -> Optional[Int]:
            try:
                return Int(s)
            except:
                return None

        def main():
            var opt = Optional[String](None)
            var parsed = opt.and_then(try_parse_int)
            print(parsed.or_else(-1))  # Output: -1
        ```
        """
        if self:
            return mapper(self^._unsafe_take_element())
        else:
            # Destroy the empty `Optional` explicitly: an implicit drop here
            # would require `T: Deinitable`, ruling out linear `T`.
            # SAFETY:
            # We are `None` therefore we can safely forget self.
            unsafe_forget_deinit(self^)
            return None


# ===-----------------------------------------------------------------------===#
# _OptionalIter
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _OptionalIter[T: Movable & Deinitable](
    Copyable where conforms_to(T, Copyable),
    Deinitable,
    Iterable where conforms_to(T, Copyable),
    IterableOwned,
    Iterator,
    Movable,
):
    """Iterator over an `Optional`'s zero-or-one contained value."""

    comptime Element = Self.T

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = Self

    comptime IteratorOwnedType: Iterator = Self

    var _inner: Optional[Self.T]

    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)] where conforms_to(
        Self.Element, Copyable
    ):
        return self.copy()

    def __next__(mut self) raises StopIteration -> Self.Element:
        if not self._inner:
            raise StopIteration()
        return self._inner.unsafe_take()

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        return self._inner.bounds()


# ===-----------------------------------------------------------------------===#
# OptionalReg
# ===-----------------------------------------------------------------------===#


comptime _OptionalRegElement = ImplicitlyCopyable & Deinitable & RegisterPassable
"""The payload bounds of `OptionalReg`. Its `where` clause adds triviality."""


trait _OptionalRegStorageTraits(TrivialRegisterPassable):
    def __init__(out self):
        ...

    def __init__[U: _OptionalRegElement](out self, value: U):
        ...

    def value[U: _OptionalRegElement](self) -> U:
        ...

    def _unsafe_payload_ptr[
        U: _OptionalRegElement
    ](ref self) -> Pointer[Tuple[U], origin_of(self)]:
        ...

    def __bool__(self) -> Bool:
        ...


@__transparent_wrapper
struct _DefaultOptionalRegStorage[T: _OptionalRegElement](
    TrivialRegisterPassable, _OptionalRegStorageTraits
):
    # `_TaggedOptionalStorage[T]`, the storage of `Optional[T]`, has this
    # union's layout, so that `Optional[T]` can bitcast from `OptionalReg[T]`.
    comptime _mlir_type = __mlir_type[
        `!kgen.variant<`, _NoneType, `, `, Tuple[Self.T], `>`
    ]
    comptime _none_index: Int = 0
    comptime _some_index: Int = 1
    var _value: Self._mlir_type

    @inline(.always)
    def __init__(out self):
        self._value = __mlir_op.`kgen.variant.create`[
            _type=Self._mlir_type, index=Self._none_index.__mlir_index__()
        ](_NoneType())

    @inline(.always)
    def __init__[U: _OptionalRegElement](out self, value: U):
        comptime assert U == Self.T
        self._value = __mlir_op.`kgen.variant.create`[
            _type=Self._mlir_type, index=Self._some_index.__mlir_index__()
        ](Tuple[Self.T](rebind[Self.T](value)))

    @inline(.always)
    def value[U: _OptionalRegElement](self) -> U:
        comptime assert U == Self.T
        var payload = __mlir_op.`kgen.variant.get`[
            index=Self._some_index.__mlir_index__()
        ](self._value)
        return rebind[U](payload[0])

    @inline(.always)
    def _unsafe_payload_ptr[
        U: _OptionalRegElement
    ](ref self) -> Pointer[Tuple[U], origin_of(self)]:
        comptime assert U == Self.T
        comptime Payload = Pointer[Tuple[Self.T], origin_of(self)]
        # The op checks the payload type and index, but not the active tag.
        return rebind[Pointer[Tuple[U], origin_of(self)]](
            Payload(
                kgen_pointer=__mlir_op.`pop.variant.bitcast`[
                    _type=Payload._mlir_kgen_pointer_type,
                    index=Self._some_index.__mlir_index__(),
                ](Pointer(to=self._value)._get_kgen_pointer())
            )
        )

    @inline(.always)
    def __bool__(self) -> Bool:
        return __mlir_op.`kgen.variant.is`[
            index=Self._some_index.__mlir_index__()
        ](self._value)


comptime _CustomNicheStorageOf[
    T: UnsafeCustomNicheStorage
]: TrivialRegisterPassable = T.NicheStorage
"""`T`'s custom niche storage, typed by the trait, so that it can be a branch
of a conditional type."""


@__transparent_wrapper
struct _TupleBits[T: _OptionalRegElement](TrivialRegisterPassable):
    """The bits of a `Tuple[T]`, for a `TrivialRegisterPassable` struct, which
    cannot have a `Tuple` field."""

    var _bits: Tuple[Self.T]._mlir_type


struct _NicheableOptionalRegStorage[T: _OptionalRegElement & UnsafeNicheable](
    TrivialRegisterPassable, _OptionalRegStorageTraits
):
    comptime StorageType: TrivialRegisterPassable = _CustomNicheStorageOf[
        downcast[Tuple[Self.T], UnsafeCustomNicheStorage]
    ] if conforms_to(Tuple[Self.T], UnsafeCustomNicheStorage) else _TupleBits[
        Self.T
    ]
    var storage: Self.StorageType

    # A `TrivialRegisterPassable` struct cannot have a `Tuple` field, so the
    # payload is stored as `Tuple[T]`'s niche storage or bits, and reached
    # through this cast.
    @inline(.always)
    def _payload(
        ref self,
    ) -> Pointer[MaybeUninit[Tuple[Self.T]], origin_of(self)]:
        return (
            Pointer(to=self.storage)
            .unsafe_bitcast[MaybeUninit[Tuple[Self.T]]]()
            .unsafe_origin_cast[origin_of(self)]()
        )

    @inline(.always)
    def __init__(out self):
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))
        Tuple[Self.T].write_niche[index=0](self._payload())

    @inline(.always)
    def __init__[U: _OptionalRegElement](out self, value: U):
        comptime assert U == Self.T
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))
        self._payload()[].unsafe_write(Tuple[Self.T](rebind[Self.T](value)))

    @inline(.always)
    def value[U: _OptionalRegElement](self) -> U:
        comptime assert U == Self.T
        return rebind[U](self._payload()[].unsafe_ptr()[][0])

    @inline(.always)
    def _unsafe_payload_ptr[
        U: _OptionalRegElement
    ](ref self) -> Pointer[Tuple[U], origin_of(self)]:
        comptime assert U == Self.T
        return rebind[Pointer[Tuple[U], origin_of(self)]](
            self._payload()[].unsafe_ptr()
        )

    @inline(.always)
    def __bool__(self) -> Bool:
        return Tuple[Self.T].classify_niche(self._payload()) == .not_a_niche


comptime _OptionalRegStorageFor[
    T: _OptionalRegElement
]: _OptionalRegStorageTraits = _NicheableOptionalRegStorage[T] if conforms_to(
    T, UnsafeNicheable
) else _DefaultOptionalRegStorage[
    T
]


struct OptionalReg[T: _OptionalRegElement](
    Boolable, Defaultable, DevicePassable, EnumLike, TrivialRegisterPassable
) where (is_trivially_copyable[T] and is_trivially_deinitable[T]):
    """A register-passable optional type.

    This struct optionally contains a value. It only works with trivially
    copyable and trivially destructible register-passable types.

    Parameters:
        T: The type of value stored in the Optional.
    """

    comptime _Storage = _OptionalRegStorageFor[Self.T]
    var _value: Self._Storage

    comptime device_type: AnyType = OptionalReg[
        downcast[Self.T.device_type, TrivialRegisterPassable]
    ] if conforms_to(Self.T, DevicePassable) else Self
    """The device-side type for this optional register."""

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        """Convert to device type and store at the target address.

        Args:
            encoder: Target specific device type encoder.
            target: The target pointer to store the device type.
        """
        comptime if conforms_to(Self.T, DevicePassable):
            comptime DevT = downcast[
                Self.T.device_type, TrivialRegisterPassable
            ]
            var dev: OptionalReg[DevT]
            if case .some(value) = self:
                var payload = MaybeUninit[DevT]()
                value._to_device_type(
                    encoder, payload.unsafe_ptr().unsafe_bitcast[NoneType]()
                )
                dev = OptionalReg[DevT](payload.unsafe_ptr()[])
            else:
                dev = OptionalReg[DevT]()
            target.unsafe_bitcast[OptionalReg[DevT]]().unsafe_write(dev)
        else:
            encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        """Gets the human-readable type name for this `OptionalReg` type.

        Returns:
            A string representation of the type, e.g. `OptionalReg[Int]`.
        """
        return String(t"OptionalReg[{reflect[Self.T].name()}]")

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __init__(out self):
        """Creates an optional with a value of None."""
        self = Self(None)

    @inline(.always)
    @implicit
    def __init__(out self, value: Self.T):
        """Creates an optional with a value.

        Args:
            value: The value.
        """
        self._value = Self._Storage(value)

    # TODO(MSTDL-715):
    #   This initializer should not be necessary, we should need
    #   only the initializer from a `NoneType`.
    @doc_hidden
    @inline(.always)
    @implicit
    def __init__(out self, value: NoneType._mlir_type):
        """Constructs an empty Optional.

        Args:
            value: Must be exactly `None`.
        """
        self = Self(value=NoneType(value))

    @inline(.always)
    @implicit
    def __init__(out self, value: NoneType):
        """Creates an optional without a value from a None literal.

        Args:
            value: The None value.
        """
        self._value = {}

    @inline(.always)
    @implicit
    def __init__(
        out self: OptionalReg[Self.T],
        optional: Optional[Self.T],
    ):
        """Implicitly convert an `Optional[T]` to an `OptionalReg[T]`.

        Args:
            optional: The `Optional` to convert from.
        """
        if case .some(value) = optional:
            self = value
        else:
            self = {}

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    def __is__(self, other: NoneType) -> Bool:
        """Returns `True` if the Optional has no value.

        It allows you to use the following syntax: `if my_optional is None:`

        Args:
            other: The value to compare to (None).

        Returns:
            True if the Optional has no value and False otherwise.
        """
        return not self.__bool__()

    def __isnot__(self, other: NoneType) -> Bool:
        """Returns `True` if the Optional has a value.

        It allows you to use the following syntax: `if my_optional is not None:`

        Args:
            other: The value to compare to (None).

        Returns:
            True if the Optional has a value and False otherwise.
        """
        return self.__bool__()

    # ===-------------------------------------------------------------------===#
    # Trait implementations
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __bool__(self) -> Bool:
        """Returns true if the optional has a value.

        Returns:
            True if the optional has a value and False otherwise.
        """
        return self._value.__bool__()

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def value(self) -> Self.T:
        """Gets the optional value.

        Returns:
            The contained value.
        """
        return self.unsafe_value()

    @inline(.always)
    def unsafe_value(self) -> Self.T:
        """Gets the optional value.

        Returns:
            The contained value.
        """
        return self._value.value[Self.T]()

    # ===-------------------------------------------------------------------===#
    # EnumLike
    # ===-------------------------------------------------------------------===#

    comptime _enum_case_names = ParameterList.Of[
        "none".value, "some".value
    ].values
    comptime _enum_case_types: _MLIR.KGENParamListType[AnyType] = TypeList.Of[
        Trait=AnyType, Tuple[], Tuple[Self.T]
    ].values

    @inline(.always)
    def _get_enum_discriminant(self) -> Int:
        """Returns 0 for `none` and 1 for `some`."""
        return 1 if self else 0

    @inline(.always)
    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[origin_of(self)._get_owned_interior["value"]] TypeList[
        Trait=AnyType, Self._enum_case_types
    ]()[id]:
        """Returns a reference to the `some` payload.

        Only valid when the discriminant is `1` (`some`).
        """
        comptime assert id != 0, "cannot get payload for the none case"
        return rebind[TypeList[Trait=AnyType, Self._enum_case_types]()[id]](
            self._value._unsafe_payload_ptr[
                Self.T
            ]()._get_ref_with_unsafe_interior_origin["value", origin_of(self)]()
        )

    def or_else(var self, var default: Self.T) -> Self.T:
        """Returns the underlying value contained in the Optional or a default
        value if the Optional's underlying value is not present.

        Args:
            default: The new value to use if no value was present.

        Returns:
            The underlying value contained in the Optional or a default value.
        """
        if case .some(value) = self:
            return value
        return default

    @__allow_legacy_custom_self_type
    @inline(.nodebug)
    def _unsafe_nullable[
        U: AnyType, origin: Origin, address_space: AddressSpace
    ](
        self: OptionalReg[Pointer[U, origin, address_space=address_space]],
        out result: type_of(self).T,
    ):
        result = Pointer(to=self).unsafe_bitcast[type_of(result)]()[]
