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
"""Defines `_OptionalArgument`, an `Optional`-like type whose presence or
absence of a value is fixed at compile time.
"""

from std.builtin._enum import EnumLike
from std.builtin.rebind import downcast, rebind_var
from std.builtin.variadics import ParameterList, TypeList, _MLIR
from std.collections.optional import _OptionalIter
from std.format._utils import FormatStruct, TypeNames
from std.hash import Hasher
from std.memory import unsafe_forget_deinit


struct _OptionalArgument[T: AnyType, present: Bool](
    Copyable where conforms_to(T, Copyable),
    Defaultable where not present,
    Deinitable where conforms_to(T, Deinitable),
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
    """An `Optional`-like type where the presence or absence of a value is
    determined at compile time. Specifically, engaged and unengaged instances
    are actually separate types.

    The expected use case is for a function argument that can be omitted, but
    for which there is no logical default, e.g., an optional integer where 0 is
    a valid value distinct from 'not provided'. Leave `present` unbound and
    default the argument to `None`; the call site then determines `present`:

    ```mojo
    def process(data: DataTable, size: _OptionalArgument[Int, _] = None):
        comptime if size.present:
            # do something with size[]
            ...

    process(table)      # size.present is False
    process(table, 0)   # size.present is True
    ```

    Because presence is part of the type, test it at compile time with the
    `present` parameter. Unlike `Optional`, this type has no run-time presence
    tests (`__bool__()`, `is None`, `== None`), and no operations that change
    presence in place (`take()` and `unsafe_take()`). Attempting to assign a
    variable of type `_OptionalArgument[T, True]` the value of an
    `_OptionalArgument[T, False]` or vice versa will likewise fail to compile
    because of the type mismatch.

    Parameters:
        T: The type of value stored in the `_OptionalArgument`.
        present: Whether this `_OptionalArgument` holds a value.
    """

    # A `where`-gated member can't satisfy a parameterized associated alias, so
    # this alias stays well-formed for every `T` via `downcast`, as in
    # `Optional`.
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = _OptionalIter[downcast[Self.T, Movable & Deinitable]]
    """The iterator type for this `_OptionalArgument`.

    Parameters:
        iterable_mut: Whether the iterable is mutable.
        iterable_origin: The origin of the iterable.
    """

    comptime IteratorOwnedType: Iterator where conforms_to(
        Self.T, Movable & Deinitable
    ) = _OptionalIter[Self.T]
    """The owned iterator type for this `_OptionalArgument`."""

    comptime Element = Self.T
    """The element type of this `_OptionalArgument`."""

    # The storage has the type of the active case's `EnumLike` payload. Code
    # that must compile for both values of `present`, such as
    # `_unsafe_get_enum_payload`, reaches the element through a pointer
    # bitcast, because `_StorageType` is `Tuple[Self.T]` only when `present`.
    comptime _StorageType: AnyType = Tuple[Self.T] if Self.present else Tuple[]
    var _storage: Self._StorageType

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __init__(out self) where not Self.present:
        """Constructs an empty `_OptionalArgument`."""
        self._storage = rebind_var[Self._StorageType](Tuple[]())

    @implicit
    @inline(.always)
    def __init__(
        out self: _OptionalArgument[Self.T, True], var value: Self.T
    ) where conforms_to(Self.T, Movable):
        """Constructs an `_OptionalArgument` containing a value.

        Args:
            value: The value to store.
        """
        self._storage = (value^,)

    def __init__[
        F: def() -> Self.T
    ](out self: _OptionalArgument[Self.T, True], *, init_with: F):
        """Constructs an `_OptionalArgument` holding a value produced in place
        by `init_with`.

        This is the only way to populate an `_OptionalArgument` whose element
        type is not `Movable`.

        Parameters:
            F: The type of the initializer closure.

        Args:
            init_with: A closure returning the value to store. Called exactly
                once.
        """
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))
        # SAFETY: The element is uninitialized, so writing it overwrites
        # nothing.
        self._element_ptr().unsafe_write(init_with=init_with)

    @implicit
    @inline(.always)
    def __init__(
        out self: _OptionalArgument[Self.T, False], value: type_of(None)
    ):
        """Constructs an empty `_OptionalArgument`.

        Args:
            value: Must be exactly `None`.
        """
        self._storage = ()

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    def __eq__(self, rhs: Self) -> Bool where conforms_to(Self.T, Equatable):
        """Returns `True` if both are empty, or both hold equal values.

        Args:
            rhs: The value to compare to.

        Returns:
            `True` if the values are the same.
        """
        comptime if Self.present:
            return self[] == rhs[]
        return True

    @inline(.always)
    def __eq__[
        rhs_present: Bool, //
    ](self, rhs: _OptionalArgument[Self.T, rhs_present]) -> Bool where (
        conforms_to(Self.T, Equatable) and Self.present != rhs_present
    ):
        """Compares with an `_OptionalArgument` of the opposite presence.

        Exactly one side holds a value, so the two are never equal.

        Parameters:
            rhs_present: Whether `rhs` holds a value.

        Args:
            rhs: The value to compare to.

        Returns:
            Always `False`.
        """
        return False

    @inline(.always)
    def __ne__[
        rhs_present: Bool, //
    ](self, rhs: _OptionalArgument[Self.T, rhs_present]) -> Bool where (
        conforms_to(Self.T, Equatable) and Self.present != rhs_present
    ):
        """Compares with an `_OptionalArgument` of the opposite presence.

        Exactly one side holds a value, so the two are always unequal.

        Parameters:
            rhs_present: Whether `rhs` holds a value.

        Args:
            rhs: The value to compare to.

        Returns:
            Always `True`.
        """
        return True

    @inline(.always)
    def __getitem__(
        ref self,
    ) -> ref[self._storage] Self.T where Self.present else (
        "`_OptionalArgument[]` used on an empty `_OptionalArgument`"
    ):
        """Retrieves a reference to the value.

        Unlike `Optional.__getitem__()`, this does not raise: using it on an
        empty `_OptionalArgument` is a compile-time error.

        Returns:
            A reference to the contained value.
        """
        return self._element_ptr()[]

    # ===-------------------------------------------------------------------===#
    # Trait implementations
    # ===-------------------------------------------------------------------===#

    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]:
        """Iterates over the possibly contained value.

        An `_OptionalArgument` acts as a collection of size 0 or 1.

        Returns:
            An iterator over the value (if present).
        """
        comptime assert conforms_to(
            Self.T, Movable & Deinitable
        ) and conforms_to(Self.T, Copyable), (
            "Cannot iterate over a non-copyable or non-movable"
            " _OptionalArgument."
        )
        comptime E = downcast[Self.T, Movable & Deinitable]
        return _OptionalIter[E](
            rebind_var[Optional[E]](self.copy().to_optional())
        )

    def __iter__(
        var self,
    ) -> Self.IteratorOwnedType where conforms_to(Self.T, Movable & Deinitable):
        """Consumes the `_OptionalArgument` and returns an iterator over its
        value.

        Returns:
            An iterator that owns the value (if present).
        """
        return _OptionalIter[Self.T](self^.to_optional())

    @staticmethod
    @inline(.always)
    def bounds() -> Tuple[Int, Optional[Int]]:
        """Returns the bounds of the `_OptionalArgument`, which is 0 or 1.

        Returns:
            A tuple containing the length (0 or 1) and an `Optional` containing
            the length.
        """
        comptime length = 1 if Self.present else 0
        return (length, {length})

    def _write_to[
        *, is_repr: Bool
    ](self, mut writer: Some[Writer]) where conforms_to(Self.T, Writable):
        comptime if Self.present:
            comptime if is_repr:
                self[].write_repr_to(writer)
            else:
                self[].write_to(writer)
        else:
            writer.write_string("None")

    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes this `_OptionalArgument` to a `Writer`.

        Args:
            writer: The object to write to.
        """
        self._write_to[is_repr=False](writer)

    def write_repr_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        """Writes this `_OptionalArgument`'s representation to a `Writer`.

        Args:
            writer: The object to write to.
        """
        var self_ptr = Pointer(to=self)

        def fields(mut w: Some[Writer]) {self_ptr}:
            self_ptr[]._write_to[is_repr=True](w)

        FormatStruct(writer, "_OptionalArgument").params(
            TypeNames[Self.T]()
        ).fields(fields)

    def __hash__[
        H: Hasher
    ](self, mut hasher: H) where conforms_to(Self.T, Hashable):
        """Updates `hasher` with the hash of the contained value, if present.

        Hashes the same as an `Optional` with the same contents.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        comptime if Self.present:
            UInt8(1).__hash__(hasher)
            self[].__hash__(hasher)
        else:
            UInt8(0).__hash__(hasher)

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def _element_ptr(
        ref self,
    ) -> Pointer[Self.T, origin_of(self._storage)] where Self.present:
        """Returns a pointer to the element."""
        # SAFETY: `_StorageType` is `Tuple[Self.T]` when `present` is true.
        return Pointer(
            to=Pointer(to=self._storage).unsafe_bitcast[Tuple[Self.T]]()[][0]
        )

    def to_optional(
        deinit self,
    ) -> Optional[Self.T] where conforms_to(Self.T, Movable):
        """Converts this `_OptionalArgument` to an `Optional`.

        Returns:
            An `Optional` holding the value, if present.
        """
        comptime if Self.present:
            return Optional[Self.T](self^._take_value())
        unsafe_forget_deinit(self^)
        return Optional[Self.T]()

    @inline(.always)
    def _take_value(
        deinit self, out value: Self.T
    ) where Self.present and conforms_to(Self.T, Movable):
        """Moves the value out, consuming `self`."""
        # SAFETY: `self` is consumed, and its storage is forgotten below, so
        # the moved-from element is not destroyed again.
        value = self._element_ptr().unsafe_take_pointee()
        unsafe_forget_deinit(self._storage^)

    def deinit_with[F: def(var Self.T)](deinit self, deinit_func: F, /):
        """Destroys the contained value in place using a caller-provided
        deinitializer function.

        Use this to destroy an `_OptionalArgument` whose element type is not
        `Deinitable`. If `self` is empty, `deinit_func` is not called.

        Parameters:
            F: The type of the caller-provided deinitializer function.

        Args:
            deinit_func: Caller-provided deinitializer function for destroying
                an instance of `Self.T`.
        """
        comptime if Self.present:
            # SAFETY: `self` is consumed, and its storage is forgotten below,
            # so the element is not destroyed again.
            self._element_ptr().unsafe_deinit_pointee_with(deinit_func)
        unsafe_forget_deinit(self._storage^)

    def deinit_assert_empty(
        deinit self,
    ) where not Self.present else (
        "`deinit_assert_empty()` used on a non-empty `_OptionalArgument`"
    ):
        """Destroys an empty `_OptionalArgument`.

        Unlike `Optional.deinit_assert_empty()`, calling this on a non-empty
        `_OptionalArgument` is a compile-time error.
        """
        unsafe_forget_deinit(self^)

    def or_else(
        deinit self, var default: Self.T
    ) -> Self.T where conforms_to(Self.T, Movable & Deinitable):
        """Returns the contained value, or `default` if there is none.

        Args:
            default: The value to use if no value is present.

        Returns:
            The contained value or `default`.
        """
        comptime if Self.present:
            return self^._take_value()
        unsafe_forget_deinit(self^)
        return default^

    # TODO(MOCO-5645): Accept a closure that `raises E` once overload
    # inference no longer crashes on a contextual `.member` argument such as
    # `or_else(.single(x))`.
    def or_else(
        deinit self, default_with: Some[def() -> Self.T]
    ) -> Self.T where conforms_to(Self.T, Movable):
        """Returns the contained value, or the result of calling
        `default_with` if there is none.

        Unlike the overload that takes a value, this one computes the fallback
        only when no value is present.

        Args:
            default_with: A closure that returns the value to use if no value
                is present. Not called if a value is present.

        Returns:
            The contained value or the result of `default_with`.

        Constraints:
            `T` must be `Movable`, because the contained value is moved out
            and returned.
        """
        comptime if Self.present:
            return self^._take_value()
        # SAFETY: `present` is false, so the storage is an empty tuple and
        # there is no value to destroy.
        unsafe_forget_deinit(self^)
        return default_with()

    def map[
        To: Movable,
        //,
        Mapper: def(var Self.T) -> To,
    ](deinit self, mapper: Mapper) -> _OptionalArgument[
        To, Self.present
    ] where conforms_to(Self.T, Movable):
        """Applies a function to the contained value (if any), returning an
        `_OptionalArgument` containing the result.

        Parameters:
            To: The result type of the mapping closure.
            Mapper: The type of the mapping closure.

        Args:
            mapper: The closure to apply to the contained value.

        Returns:
            An `_OptionalArgument` containing the mapped value, or an empty one
            if `self` was empty.
        """
        comptime if Self.present:
            return rebind_var[_OptionalArgument[To, Self.present]](
                _OptionalArgument[To, True](mapper(self^._take_value()))
            )
        unsafe_forget_deinit(self^)
        return rebind_var[_OptionalArgument[To, Self.present]](
            _OptionalArgument[To, False]()
        )

    def and_then[
        To: Movable,
        mapped_present: Bool,
        //,
        Mapper: def(var Self.T) -> _OptionalArgument[To, mapped_present],
    ](deinit self, mapper: Mapper) -> _OptionalArgument[
        To, Self.present and mapped_present
    ] where conforms_to(Self.T, Movable):
        """Calls `mapper` on the contained value (if any), returning the
        result.

        Unlike `map()`, `mapper` itself returns an `_OptionalArgument`.

        Parameters:
            To: The value type of the `_OptionalArgument` returned by `mapper`.
            mapped_present: Whether `mapper` returns a value.
            Mapper: The type of the mapping function.

        Args:
            mapper: The function to apply to the contained value.

        Returns:
            The result of `mapper`, or an empty `_OptionalArgument` if `self`
            was empty.
        """
        comptime ResultType = _OptionalArgument[
            To, Self.present and mapped_present
        ]
        comptime if Self.present:
            return rebind_var[ResultType](mapper(self^._take_value()))
        unsafe_forget_deinit(self^)
        return rebind_var[ResultType](_OptionalArgument[To, False]())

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
        return 1 if Self.present else 0

    @inline(.always)
    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[self] TypeList[Trait=AnyType, Self._enum_case_types]()[
        id
    ]:
        """Returns a reference to the `some` payload.

        Only valid when the discriminant is `1` (`some`).
        """
        comptime assert id != 0, "cannot get payload for none case"
        # SAFETY: Callers pass `id == 1` only when the discriminant is 1, that
        # is, when `present` is true and `_StorageType` is `Tuple[Self.T]`.
        return rebind[TypeList[Trait=AnyType, Self._enum_case_types]()[id]](
            Pointer(to=self._storage)
            .unsafe_bitcast[Tuple[Self.T]]()
            .unsafe_origin_cast[origin_of(self)]()[]
        )
