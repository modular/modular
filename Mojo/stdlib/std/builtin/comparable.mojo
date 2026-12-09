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
"""Implements comparison and equality traits for Mojo types."""

from std.builtin.constrained import _field_conforms_to_error
from std.builtin.enum_like import EnumLike
from std.builtin.variadics import ParameterList, TypeList
from std.os import abort
from std.reflection import reflect


trait Equatable:
    """A type which can be compared for equality with other instances of itself.

    The `Equatable` trait has a default implementation of `__eq__()` that uses
    reflection to compare all fields. This means simple structs can conform to
    `Equatable` without implementing any methods:

    ```mojo
    @fieldwise_init
    struct Point(Equatable):
        var x: Int
        var y: Int

    var p1 = Point(1, 2)
    var p2 = Point(1, 2)
    print(p1 == p2)  # True
    ```

    All fields must conform to `Equatable`. Override `__eq__()` for custom
    equality semantics.

    Note: The default implementation performs memberwise equality comparison.
    This may not be appropriate for types containing floating-point fields
    (due to NaN semantics) or types requiring custom equality logic.

    Note: The default reflection-based implementation iterates over all fields
    at compile time. For mutually recursive types (e.g., struct `A` has a field
    of type `List[B]` and struct `B` has a field of type `A`), this creates an
    infinite monomorphization cycle that causes the compiler to hang. To fix
    this, provide an explicit `__eq__()` implementation for at least one type
    in the cycle.
    """

    @inline(.always)
    def __eq__(self, other: Self, /) -> Bool:
        """Define whether two instances of the object are equal to each other.

        The default implementation uses reflection to compare all fields for
        equality. All fields must conform to `Equatable`.

        Args:
            other: Another instance of the same type.

        Returns:
            True if the instances are equal according to the type's definition
            of equality, False otherwise.
        """

        # An `EnumLike` type compares its active case and that case's payload.
        # Its fields are storage: an `__enum` has one field that holds the
        # payload of whichever case is active.
        comptime if conforms_to(Self, EnumLike):
            return _enum_reflection_eq(self, other)
        else:
            return _fieldwise_reflection_eq(self, other)

    @inline(.always)
    def __ne__(self, other: Self, /) -> Bool:
        """Define whether two instances of the object are not equal to each
        other.

        Args:
            other: Another instance of the same type.

        Returns:
            True if the instances are not equal according to the type's
            definition of equality, False otherwise.
        """
        return not self == other


@inline(.always)
def _fieldwise_reflection_eq[T: Equatable](this: T, other: T) -> Bool:
    """Compares every field of `T`."""
    comptime r = reflect[T]
    comptime names = r.field_names()
    comptime types = r.field_types()

    comptime for i in range(names.length):
        comptime FieldType = types[i]
        comptime assert conforms_to(
            FieldType, Equatable
        ), _field_conforms_to_error[
            Parent=T,
            field_index=i,
            parent_conforms_to="Equatable",
        ]()
        if r.field_ref[i](this) != r.field_ref[i](other):
            return False
    return True


@inline(.always)
def _enum_reflection_eq[T: EnumLike & Equatable](this: T, other: T) -> Bool:
    """Compares the index of the active case, then the payloads of that case."""
    var discriminant = this._get_enum_discriminant()
    if discriminant != other._get_enum_discriminant():
        return False
    comptime if T._enum_has_no_payloads:
        return True
    else:
        return _enum_payload_eq(this, other, discriminant)


# Not always-inline: the case loop unrolls to one branch per case, which would
# otherwise be copied into every `==` on the type.
def _enum_payload_eq[
    T: EnumLike & Equatable
](this: T, other: T, discriminant: Int) -> Bool:
    """Compares the payloads of case `discriminant`, active in both values.

    In an open enum, a discriminant that is not a case index has no payload.
    """
    comptime names = ParameterList[T._enum_case_names]()
    comptime types = TypeList[Trait=AnyType, T._enum_case_types]()
    comptime for i in range(names.length):
        if discriminant == i:
            comptime PayloadType = types[i]
            comptime if PayloadType != Tuple[]:
                comptime assert conforms_to(PayloadType, Equatable), (
                    "the payload of every case must conform to `Equatable` to"
                    " use the default `Equatable` implementation for an"
                    " `EnumLike` type"
                )
                return (
                    this._unsafe_get_enum_payload[i]()
                    == other._unsafe_get_enum_payload[i]()
                )
            return True
    comptime if T._enum_is_exhaustive:
        abort("`_get_enum_discriminant` returned an index that names no case")
    else:
        return True


trait Comparable(Equatable):
    """A type which can be compared for order with other instances of itself.

    Implementers of this trait must define the `__lt__` and `__eq__` methods.

    The default implementations of the default comparison methods can be
    potentially inefficient for types where comparison is expensive. For such
    types, it is recommended to override all the default implementations.
    """

    def __lt__(self, rhs: Self) -> Bool:
        """Define whether `self` is less than `rhs`.

        Args:
            rhs: The value to compare with.

        Returns:
            True if `self` is less than `rhs`.
        """
        ...

    @inline(.always)
    def __gt__(self, rhs: Self) -> Bool:
        """Define whether `self` is greater than `rhs`.

        Args:
            rhs: The value to compare with.

        Returns:
            True if `self` is greater than `rhs`.
        """
        return rhs < self

    @inline(.always)
    def __le__(self, rhs: Self) -> Bool:
        """Define whether `self` is less than or equal to `rhs`.

        Args:
            rhs: The value to compare with.

        Returns:
            True if `self` is less than or equal to `rhs`.
        """
        return not rhs < self

    @inline(.always)
    def __ge__(self, rhs: Self) -> Bool:
        """Define whether `self` is greater than or equal to `rhs`.

        Args:
            rhs: The value to compare with.

        Returns:
            True if `self` is greater than or equal to `rhs`.
        """
        return not self < rhs
