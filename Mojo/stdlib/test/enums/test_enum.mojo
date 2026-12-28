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

from std.builtin._enum import EnumLike, __Enum
from std.builtin.variadics import ParameterList, TypeList
from std.enums import enum_to_string, string_to_enum
from std.enums.enums import _ComparableEnumLike
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)


enum Color(Writable):
    case red
    case green
    case blue


enum Name(Writable):
    case first
    case second

    def __init__(out self, name: StringSpan) raises:
        guard case .some(value) = string_to_enum[Self](name) else:
            raise Error(t"'{name}' is not a `Name`")
        self = value

    def write_to(self, mut writer: Some[Writer]):
        writer.write(enum_to_string(self))


enum Level(Writable, _ComparableEnumLike):
    case low
    case medium
    case high


union Shape(Copyable, Writable, _ComparableEnumLike):
    case point()
    case circle(Int)
    case rect(Int, Int)


enum Empty:
    pass


enum Unhashable(not Equatable, not Hashable):
    case a
    case b


enum Immovable(not Movable):
    case a
    case b


@fieldwise_init
struct OpenTag(ImplicitlyCopyable, _ComparableEnumLike):
    """An open `EnumLike` type whose unnamed values keep their discriminant."""

    var value: Int

    comptime A = Self(0)
    comptime B = Self(1)

    comptime _enum_is_exhaustive = False
    comptime _enum_case_names = ParameterList.Of["A".value, "B".value].values
    comptime _enum_case_types = TypeList.Splat[2, Tuple[]].values

    def __eq__(self, rhs: Self) -> Bool:
        return self.value == rhs.value

    def _get_enum_discriminant(self) -> Int:
        return self.value

    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[self] TypeList[Trait=AnyType, Self._enum_case_types]()[
        id
    ]:
        comptime assert False, "OpenTag has no payload"


def _name_of[T: EnumLike](value: T) -> StaticString:
    return enum_to_string(value)


def _round_trip[
    T: __Enum & Equatable & ImplicitlyCopyable & Deinitable
](value: T) raises -> Bool:
    return string_to_enum[T](enum_to_string(value)).value() == value


def test_enum_to_string() raises:
    assert_equal(enum_to_string(Color.red), "red")
    assert_equal(enum_to_string(Color.green), "green")
    assert_equal(enum_to_string(Color.blue), "blue")
    assert_equal(_name_of(Color.blue), "blue")


def test_enum_to_string_union() raises:
    assert_equal(enum_to_string(Shape.point()), "point")
    assert_equal(enum_to_string(Shape.circle(3)), "circle")
    assert_equal(enum_to_string(Shape.rect(1, 2)), "rect")


def test_enum_to_string_optional() raises:
    assert_equal(enum_to_string(Optional[Int](5)), "some")
    assert_equal(enum_to_string(Optional[Int]()), "none")


def test_enum_to_string_at_compile_time() raises:
    comptime green = enum_to_string(Color.green)
    assert_equal(green, "green")
    comptime circle = enum_to_string(Shape.circle(3))
    assert_equal(circle, "circle")


def test_enum_to_string_in_write_to() raises:
    assert_equal(String(Name.second), "second")
    assert_equal(String(Color.green), "Color.green")


def test_string_to_enum() raises:
    assert_true(string_to_enum[Color]("red") == Color.red)
    assert_true(string_to_enum[Color]("green") == Color.green)
    assert_true(string_to_enum[Color]("blue") == Color.blue)
    var name = String("second")
    assert_true(string_to_enum[Name](name).value() == Name.second)


def test_string_to_enum_round_trip() raises:
    assert_true(_round_trip(Color.red))
    assert_true(_round_trip(Level.high))


def test_string_to_enum_unknown() raises:
    assert_false(Bool(string_to_enum[Color](String("purple"))))
    assert_false(Bool(string_to_enum[Color](String("Red"))))
    assert_false(Bool(string_to_enum[Color](String())))


def test_string_to_enum_in_init() raises:
    assert_true(Name("first") == Name.first)
    var name = String("second")
    assert_true(Name(name) == Name.second)
    assert_equal(String(Name("second")), "second")
    with assert_raises():
        _ = Name(String("third"))


def test_string_to_enum_caseless() raises:
    assert_false(Bool(string_to_enum[Empty](String("a"))))


def test_string_to_enum_without_default_conformances() raises:
    var b = string_to_enum[Unhashable](String("b"))
    assert_equal(enum_to_string(b.value()), "b")
    assert_equal(enum_to_string(string_to_enum[Immovable, "a"]()), "a")


def test_open_enum_like() raises:
    assert_equal(enum_to_string(OpenTag.A), "A")
    assert_equal(enum_to_string(OpenTag.B), "B")
    assert_true(OpenTag.B < OpenTag(5))
    assert_true(OpenTag(-1) < OpenTag.A)
    assert_true(OpenTag(5) < OpenTag(6))
    assert_false(OpenTag(5) < OpenTag(5))
    assert_false(OpenTag(-1) < OpenTag(-1))


def _no_raise_from_literal() -> Color:
    # Fails to compile if the literal overload raises.
    return string_to_enum[Color]("blue")


def test_string_to_enum_literal() raises:
    assert_true(_no_raise_from_literal() == Color.blue)
    assert_true(string_to_enum[Level]("high") == Level.high)


def test_string_to_enum_comptime() raises:
    comptime red = string_to_enum[Color, "red"]()
    assert_true(red == Color.red)
    assert_true(string_to_enum[Color, "blue"]() == Color.blue)
    assert_true(string_to_enum[Level, "medium"]() == Level.medium)


def test_string_to_enum_runtime_overload_at_compile_time() raises:
    comptime blue = string_to_enum[Color](StaticString("blue"))
    assert_true(blue.value() == Color.blue)
    comptime unknown = string_to_enum[Color](StaticString("purple"))
    assert_false(Bool(unknown))
    comptime high = string_to_enum[Level](enum_to_string(Level.high))
    assert_true(high.value() == Level.high)


def test_string_to_enum_every_case() raises:
    var names: Array[StaticString, 3] = ["low", "medium", "high"]
    var levels: Array[Level, 3] = [.low, .medium, .high]
    for i in range(3):
        assert_true(string_to_enum[Level](names[i]).value() == levels[i])


def test_comparable_enum() raises:
    assert_true(Level.low < Level.medium)
    assert_true(Level.medium < Level.high)
    assert_false(Level.high < Level.low)
    assert_false(Level.medium < Level.medium)
    assert_true(Level.medium <= Level.medium)
    assert_true(Level.low <= Level.high)
    assert_false(Level.high <= Level.low)
    assert_true(Level.high > Level.low)
    assert_false(Level.low > Level.low)
    assert_true(Level.high >= Level.high)
    assert_false(Level.low >= Level.medium)
    assert_true(Level.low == Level.low)
    assert_true(Level.low != Level.high)


def test_enum_comparison_union() raises:
    assert_true(Shape.point() < Shape.circle(0))
    assert_true(Shape.circle(100) < Shape.rect(0, 0))
    assert_true(Shape.circle(1) < Shape.circle(2))
    assert_false(Shape.circle(2) < Shape.circle(1))
    assert_false(Shape.circle(2) < Shape.circle(2))
    assert_true(Shape.rect(1, 5) < Shape.rect(2, 0))
    assert_true(Shape.rect(1, 2) < Shape.rect(1, 3))
    assert_false(Shape.point() < Shape.point())
    assert_true(Shape.circle(2) <= Shape.circle(2))
    assert_true(Shape.rect(0, 0) > Shape.circle(100))
    assert_true(Shape.rect(1, 2) >= Shape.rect(1, 2))


def test_comparable_enum_sort() raises:
    var levels: List[Level] = [.high, .low, .medium, .low]
    sort(levels)
    assert_true(levels[0] == Level.low)
    assert_true(levels[1] == Level.low)
    assert_true(levels[2] == Level.medium)
    assert_true(levels[3] == Level.high)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
