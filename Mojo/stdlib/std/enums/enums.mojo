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
"""Implements case-name lookup and case ordering for `enum` and `union` types.

You can import these APIs from the `std.enums` package. For example:

```mojo
from std.enums import enum_to_string
```
"""

from std.builtin._enum import EnumLike, __Enum
from std.builtin.globals import global_constant
from std.builtin.variadics import ParameterList, TypeList
from std.os import abort
from std.reflection.type_info import _unqualified_type_name


def _case_name_table[
    T: EnumLike
]() -> Array[StaticString, ParameterList[T._enum_case_names]().length]:
    """Returns the case names of `T`, indexed by discriminant."""
    comptime names = ParameterList[T._enum_case_names]()
    return Array[StaticString, names.length](
        fill_with_unrolled=lambda [i]: StringLiteral[
            names[i]
        ]().as_string_slice()
    )


def enum_to_string(value: Some[EnumLike], /) -> StaticString:
    """Returns the name of the case `value` holds, without the type name.

    The default `write_to()` of an `enum` writes `TypeName.case`.
    `enum_to_string()` returns only `case`, which suits a custom
    `write_to()`:

    ```mojo
    from std.enums import enum_to_string

    enum Color(Writable):
        case red
        case green

        def write_to(self, mut writer: Some[Writer]):
            writer.write(enum_to_string(self))

    def main():
        print(Color.green)  # green
        comptime name = enum_to_string(Color.red)
        print(name)  # red
    ```

    For a `union`, the result names the case and omits its payload. The
    function also works at compile time, as the `comptime` line shows.

    Args:
        value: The value whose case name to return.

    Returns:
        The name of the active case.

    Preconditions:
        `value` must hold one of the declared cases. Only a value of an open
        `EnumLike` type (`_enum_is_exhaustive` is `False`) can hold none.
    """
    comptime table = _case_name_table[type_of(value)]()
    var discriminant = value._get_enum_discriminant()
    if 0 <= discriminant < comptime (len(table)):
        # The compile-time interpreter can't read a `global_constant`. Copy
        # the table there only: at run time the copy would cost a stack
        # array the size of the table on every call.
        if __is_run_in_comptime_interpreter:
            return materialize[table]()[discriminant]
        return global_constant[table]()[discriminant]
    abort("`_get_enum_discriminant` returned an index that names no case")


def string_to_enum[T: __Enum & Movable](name: StringSpan, /) -> Optional[T]:
    """Returns the `enum` value whose case is named `name`, if there is one.

    This is the inverse of `enum_to_string()`. The match is exact and
    case-sensitive.

    ```mojo
    from std.enums import string_to_enum

    enum Color(Writable):
        case red
        case green

    def main():
        var name = String("green")
        print(string_to_enum[Color](name).value())  # Color.green
        print(Bool(string_to_enum[Color](String("blue"))))  # False
        comptime red = string_to_enum[Color](StaticString("red"))
        print(red.value())  # Color.red
    ```

    The function also works at compile time, as the `comptime` line shows.

    To let users construct an `enum` from a name, call `string_to_enum()` in
    an initializer that raises for an unknown name. Leave the initializer
    explicit, since it can raise. Add a second initializer that takes a
    `StringLiteral`, so that a literal name is checked at compile time and
    doesn't raise:

    ```mojo
    from std.enums import string_to_enum

    enum Color(Writable):
        case red
        case green

        def __init__(out self, name: StringSpan) raises:
            guard case .some(value) = string_to_enum[Self](name) else:
                raise Error(t"'{name}' is not a `Color`")
            self = value

        def __init__(out self, name: StringLiteral[_]):
            self = string_to_enum[Self](name)

    def main() raises:
        var red = Color("red")  # Checked at compile time.
        var name = String("green")
        var green = Color(name)  # Raises if `name` isn't a case name.
        print(red, green)  # Color.red Color.green
    ```

    Parameters:
        T: The `enum` type to construct.

    Args:
        name: The name to look up among the cases of `T`.

    Returns:
        The value of `T` whose case is named `name`, or `None` if `T` has no
        case named `name`.
    """
    comptime table = _case_name_table[T]()
    comptime if len(table) == 0:
        return None
    else:
        var index: Int
        # See `enum_to_string()` for why only the interpreter copies the table.
        if __is_run_in_comptime_interpreter:
            index = _case_index(materialize[table](), name)
        else:
            index = _case_index(global_constant[table](), name)
        if index < 0:
            return None
        return _enum_from_index[T](index)


def string_to_enum[T: __Enum, name: StaticString]() -> T:
    """Returns the `enum` value whose case is named by a compile-time string.

    Unlike the overload that takes `name` as an argument, this overload
    returns a `T` rather than an `Optional[T]`: an unknown name is a
    compile-time error.

    ```mojo
    from std.enums import string_to_enum

    enum Color(Writable):
        case red
        case green

    def main():
        comptime color = string_to_enum[Color, "green"]()
        print(color)  # Color.green
    ```

    Parameters:
        T: The `enum` type to construct.
        name: The name of a case of `T`.

    Returns:
        The value of `T` whose case is named `name`.

    Constraints:
        `T` must have a case named `name`.
    """
    comptime table = _case_name_table[T]()
    comptime index = _case_index(table, name)
    comptime assert index >= 0, _unknown_case_message[T](table, name)
    return T.__enum_init[index]()


def string_to_enum[T: __Enum](name: StringLiteral[_], /) -> T:
    """Returns the `enum` value whose case is named by a string literal.

    A literal's value is known at compile time, so this overload forwards to
    `string_to_enum[T, name]()`: it returns a `T` rather than an
    `Optional[T]`, and an unknown name is a compile-time error.

    ```mojo
    from std.enums import string_to_enum

    enum Color(Writable):
        case red
        case green

    def main():
        print(string_to_enum[Color]("green"))  # Color.green
    ```

    Parameters:
        T: The `enum` type to construct.

    Args:
        name: The name of a case of `T`.

    Returns:
        The value of `T` whose case is named `name`.

    Constraints:
        `T` must have a case named `name`.
    """
    return string_to_enum[T, StaticString(type_of(name)())]()


def _case_index[n: Int](names: Array[StaticString, n], name: StringSpan) -> Int:
    """Returns the index of `name` in `names`, or -1."""
    # A linear scan is enough: parsing a case name is rarely on a hot path,
    # and a compile-time hash table costs more than it saves at the case
    # counts enums have.
    for i in range(n):
        if name == names[i]:
            return i
    return -1


def _unknown_case_message[
    T: EnumLike, n: Int
](names: Array[StaticString, n], name: StringSpan) -> String:
    var valid_names = StaticString(", ").join(names)
    return String(
        t"'{name}' is not a case of `{_unqualified_type_name[T]()}`;"
        t" valid names are: {valid_names}"
    )


def _enum_from_index[T: __Enum](index: Int, out result: T):
    """Returns the value of `T` whose discriminant is `index`.

    `index` must be a case index of `T`.
    """
    # `__enum_init` takes the index as a parameter, so build a value of the
    # first case and overwrite its discriminant.
    result = T.__enum_init[0]()
    result.__get_enum_storage() = type_of(result.__get_enum_storage())(
        from_int=index
    )


trait _ComparableEnumLike(Comparable, EnumLike):
    """An `EnumLike` type ordered by the declaration order of its cases.

    Conforming to it implements `__lt__()`, from which `Comparable` derives
    `<=`, `>`, and `>=`. A case declared earlier orders before a case declared
    later, and two values of the same case compare by their payloads. For an
    open `EnumLike` type (`_enum_is_exhaustive` is `False`), values outside
    the declared cases order by their discriminants.

    The trait is private: `enum` should conform to `Comparable` this way
    without help once the compiler supports it.

    ```mojo
    from std.enums.enums import _ComparableEnumLike

    enum Level(_ComparableEnumLike):
        case low
        case medium
        case high

    def main():
        print(Level.low < Level.high)  # True
    ```
    """

    def __lt__(self, rhs: Self) -> Bool:
        """Returns whether `self` orders before `rhs` by declaration order.

        Args:
            rhs: The value on the right of `<`.

        Returns:
            True if `self` orders before `rhs`.

        Constraints:
            Every case payload of `Self` must conform to `Comparable`.
        """
        var lhs_discriminant = self._get_enum_discriminant()
        var rhs_discriminant = rhs._get_enum_discriminant()
        if lhs_discriminant != rhs_discriminant:
            return lhs_discriminant < rhs_discriminant
        comptime if Self._enum_has_no_payloads:
            return False
        else:
            return _enum_payload_lt(self, rhs, lhs_discriminant)


# Not always-inline: the case loop unrolls to one branch per case, which would
# otherwise be copied into every comparison on the type.
def _enum_payload_lt[T: EnumLike](lhs: T, rhs: T, discriminant: Int) -> Bool:
    """Compares the payloads of case `discriminant`, active in both values.

    In an open enum, a discriminant that is not a case index has no payload.
    """
    comptime types = TypeList[Trait=AnyType, T._enum_case_types]()
    comptime for i in range(types.length):
        if discriminant == i:
            comptime PayloadType = types[i]
            comptime if PayloadType != Tuple[]:
                comptime assert conforms_to(PayloadType, Comparable), (
                    "the payload of every case must conform to `Comparable` to"
                    " conform to `_ComparableEnumLike`"
                )
                return (
                    lhs._unsafe_get_enum_payload[i]()
                    < rhs._unsafe_get_enum_payload[i]()
                )
            return False
    comptime if T._enum_is_exhaustive:
        abort("`_get_enum_discriminant` returned an index that names no case")
    else:
        return False
