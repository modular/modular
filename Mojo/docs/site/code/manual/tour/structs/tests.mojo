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
# Tests for structs.mdx prose claims and exercises. Each primary runnable
# example is also a `stepN_*.mojo` file whose output is checked against
# `# CHECK:` lines.
#
# Page claims, and where each is verified:
#   1. A hand-written `__init__()` assigns each field.
#      -> test_hand_written_initializer
#   1a. A field declaration can set a default. An initializer that doesn't
#       assign that field leaves the default in place, and one that does
#       overrides it.
#      -> test_field_default
#   2. `@fieldwise_init` assigns arguments to fields in declaration order.
#      -> test_fieldwise_initializer
#   3. Plain `self` reads the instance, `Self` names its type, and `mut self`
#      changes the caller's value.
#      -> test_methods
#   4. `Writable` supplies default formatting and `Equatable` compares every
#      field.
#      -> test_trait_conformance
#   5. A context manager runs `__enter__()` before its block and `__exit__()`
#      afterward, including when the block raises.
#      -> test_context_manager, test_context_manager_error
#   6. A parameterized `Point[T]` infers `T` from constructor arguments.
#      -> test_parameterized_point
#   7. Test yourself: equality, the two valid initializer choices, mutation
#      through a copied field, corrected `mut self`, cleanup order, and
#      distinct `Point[Int]` vs `Point[Float64]` types.
#      -> test_unequal_field, test_initializer_choices, test_mutation_copy,
#         test_mutable_method, test_context_manager_error,
#         test_parameterized_point
#
# Compile errors from the exercises are verified in
# `Mojo/test/mojo-parser/decls/manual_structs_examples_errors.mojo`.
#
# Not tested (prose claims without runnable behavior):
#   - leaving a field without a default uninitialized (compile error,
#     verified by hand on the repo compiler 2026-12-29)
#   - comparing a struct that doesn't conform to `Equatable`
from std.math import abs
from std.reflection import reflect
from std.testing import assert_equal, assert_false, assert_true


def same_type[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


comptime Recorder = Pointer[List[String], MutUnsafeUntrackedOrigin]


def recorder(mut events: List[String]) -> Recorder:
    return Pointer(to=events).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()


def record(into: Recorder, var event: String):
    into[].append(event^)


def assert_events(events: List[String], expected: List[String]) raises:
    assert_equal(len(events), len(expected))
    for i in range(len(expected)):
        assert_equal(events[i], expected[i])


struct ManualPoint:
    var x: Int
    var y: Int

    def __init__(out self, x: Int, y: Int):
        self.x = x
        self.y = y


struct DefaultedPoint:
    var x: Int
    var y: Int = 0

    def __init__(out self, x: Int):
        self.x = x

    def __init__(out self, x: Int, y: Int):
        self.x = x
        self.y = y


@fieldwise_init
struct Point(Equatable, Writable):
    var x: Int
    var y: Int

    def distance_to(self, other: Self) -> Int:
        return abs(other.x - self.x) + abs(other.y - self.y)

    def move(mut self, dx: Int, dy: Int):
        self.x += dx
        self.y += dy


@fieldwise_init
struct ParamPoint[T: Copyable & Deinitable]:
    var x: Self.T
    var y: Self.T


@fieldwise_init
struct CopyingPoint:
    var x: Int
    var y: Int

    def move_x(mut self, distance: Int):
        var x = self.x
        x += distance


@fieldwise_init
struct Scope:
    var label: String
    var events: Recorder

    def __enter__(self):
        record(self.events, String(t"entering {self.label}"))

    def __exit__(self):
        record(self.events, String(t"exiting {self.label}"))


def fail() raises:
    raise Error("stopped")


# --- Define a struct ---


def test_hand_written_initializer() raises:
    var point = ManualPoint(1, 2)
    assert_equal(point.x, 1)
    assert_equal(point.y, 2)


def test_field_default() raises:
    var point = DefaultedPoint(1, 2)
    assert_equal(point.y, 2)

    var point2 = DefaultedPoint(3)
    assert_equal(point2.x, 3)
    assert_equal(point2.y, 0)


# --- Generate an initializer with `@fieldwise_init` ---


def test_fieldwise_initializer() raises:
    var point = Point(1, 2)
    assert_equal(point.x, 1)
    assert_equal(point.y, 2)

    var by_name = Point(x=1, y=2)
    assert_equal(by_name, point)


# --- Add methods ---


def test_methods() raises:
    var point = Point(1, 2)
    assert_equal(point.distance_to(Point(4, 6)), 7)
    point.move(2, 3)
    assert_equal(point, Point(3, 5))


# --- Print and compare with traits ---


def test_trait_conformance() raises:
    comptime assert conforms_to(Point, Equatable)
    comptime assert conforms_to(Point, Writable)
    comptime assert not conforms_to(ManualPoint, Equatable)
    comptime assert not conforms_to(ManualPoint, Writable)

    var point = Point(1, 2)
    assert_equal(String(point), "Point(x=1, y=2)")
    assert_true(point == Point(1, 2))
    assert_false(point == Point(2, 1))
    assert_true(point != Point(1, 3))


# --- Write a context manager ---


def test_context_manager() raises:
    var events = List[String]()
    var log = recorder(events)
    with Scope("example", log):
        record(log, "inside")
    assert_events(events, ["entering example", "inside", "exiting example"])


def test_context_manager_error() raises:
    var events = List[String]()
    var log = recorder(events)
    try:
        with Scope("example", log):
            record(log, "inside")
            fail()
            record(log, "after")
    except e:
        record(log, String(e))
    assert_events(
        events, ["entering example", "inside", "exiting example", "stopped"]
    )


# --- Parameterize a struct ---


def test_parameterized_point() raises:
    var ints = ParamPoint(1, 2)
    var floats = ParamPoint(1.5, 2.5)
    assert_equal(ints.x, 1)
    assert_equal(ints.y, 2)
    assert_equal(floats.x, 1.5)
    assert_equal(floats.y, 2.5)
    assert_true(same_type[type_of(ints), ParamPoint[Int]]())
    assert_true(same_type[type_of(floats), ParamPoint[Float64]]())
    assert_false(same_type[type_of(ints), type_of(floats)]())


# --- Test yourself ---


def test_unequal_field() raises:
    assert_false(Point(1, 2) == Point(1, 3))


def test_initializer_choices() raises:
    var generated = Point(1, 2)
    var hand_written = ManualPoint(1, 2)
    assert_equal(generated.x, hand_written.x)
    assert_equal(generated.y, hand_written.y)


def test_mutation_copy() raises:
    var point = CopyingPoint(1, 2)
    point.move_x(2)
    assert_equal(point.x, 1)


def test_mutable_method() raises:
    var point = Point(1, 2)
    point.move(2, 0)
    assert_equal(point.x, 3)


def main() raises:
    test_hand_written_initializer()
    test_field_default()
    test_fieldwise_initializer()
    test_methods()
    test_trait_conformance()
    test_context_manager()
    test_context_manager_error()
    test_parameterized_point()
    test_unequal_field()
    test_initializer_choices()
    test_mutation_copy()
    test_mutable_method()
