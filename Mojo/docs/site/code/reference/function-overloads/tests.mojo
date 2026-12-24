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
# tests.mojo
# Tests for the function-overloads.mdx claims.
#
# Compiler verified: 2026-12-14, Mojo 1.3.0.dev2026121017 (07012fe3)
# Last updated: 2026-12-14 (1.3 refresh of the page)
#
# Page claims, and where each is verified
#
#   1. Overloads that differ in argument types each get their own calls.
#      -> test_type_overloads
#   2. Argument count and keyword names distinguish overloads.
#      -> test_count_and_keyword_overloads
#   3. Nested functions with the same name form an overload set.
#      -> test_function_scope_overloads
#   4. Trait methods with the same name form an overload set.
#      -> test_trait_scope_overloads
#   5. Importing under another name keeps both functions.
#      -> test_import_alias
#   6. An exact match beats an implicit conversion. -> test_exact_match_wins
#   7. A non-variadic candidate beats a variadic one, including an empty
#      `*args` match. -> test_non_variadic_wins
#   8. A concrete candidate beats a parametric one, including one written
#      with `Some[...]`. -> test_concrete_wins
#   9. An instance method beats a `@staticmethod`; the type reaches the
#      static one. -> test_instance_wins
#  10. An explicit initializer beats an `@implicit` one.
#      -> test_explicit_initializer_wins
#  11. Overloads can differ in compile-time parameter types.
#      -> test_parameter_overloads
#  12. Complementary `where` clauses select by the parameter's value.
#      -> test_where_overloads
#  13. A plain call uses `ref self`; `^` reaches `var self`.
#      -> test_self_convention_overloads
#  14. A struct with only an `Int` field that doesn't declare
#      `TrivialRegisterPassable` still reaches `var self` with `^`.
#      -> test_int_field_struct_reaches_var_self
#  15. An explicit conversion resolves an ambiguous call.
#      -> test_explicit_conversion_resolves
#  16. An integer literal argument picks `Int` over `Float64`.
#      -> test_literal_argument_picks_int
#
# Not tested (each is a compile error, so there's no runtime behavior to
# assert; each was confirmed against the compiler on the build above):
#   - two overloads reached through one implicit conversion each
#   - an integer literal parameter matching `Int` and `Float64` overloads
#   - a `where`-constrained and an unconstrained overload that both match
#   - overloads that differ only in a non-`self` argument convention
#   - overloads that differ only in return type, `raises`, error type, or
#     parameter names
#   - a function with the same name as an import
#
# Not tested (compiles, but with a warning that CI's -Werror build rejects):
#   - `^` on a `TrivialRegisterPassable` type calling the `ref self` overload;
#     the compiler warns that the transfer has no effect
#
# Headings with no banner: Redefinition errors (every claim is a compile
# error listed above) and Errors.
from std.math import sqrt as math_sqrt
from std.testing import assert_equal

# --- Function overloads ---


def combine(lhs: Int, rhs: Int) -> Int:
    return lhs + rhs


def combine(lhs: String, rhs: String) -> String:
    return lhs + rhs


def test_type_overloads() raises:
    assert_equal(combine(40, 2), 42)
    assert_equal(combine("should", "wonder"), "shouldwonder")
    # Spelling corrected for CI


# --- What distinguishes overloads ---


def area(side: Int) -> Int:
    return side * side


def area(width: Int, height: Int) -> Int:
    return width * height


def make_box(*, side: Int) -> Int:
    return side * side


def make_box(*, width: Int, height: Int) -> Int:
    return width * height


def test_count_and_keyword_overloads() raises:
    assert_equal(area(4), 16)
    assert_equal(area(4, 5), 20)
    assert_equal(make_box(side=4), 16)
    assert_equal(make_box(width=4, height=5), 20)


# --- Overload sets ---


def test_function_scope_overloads() raises:
    def label(value: Int) -> String:
        return "Int"

    def label(value: String) -> String:
        return "String"

    assert_equal(label(5500), "Int")
    assert_equal(label("shoulder"), "String")


trait Recorder:
    def record(self, value: Int) -> String:
        return "Int"

    def record(self, value: String) -> String:
        return "String"


@fieldwise_init
struct Log(Recorder):
    var count: Int


def test_trait_scope_overloads() raises:
    var log = Log(0)
    assert_equal(log.record(5500), "Int")
    assert_equal(log.record("shoulder"), "String")


def sqrt(value: Int) -> Int:
    return value


def test_import_alias() raises:
    assert_equal(sqrt(4), 4)
    assert_equal(math_sqrt(16.0), 4.0)


# --- Resolution rules ---

# --- Exact match beats conversion ---


def describe(value: Int) -> String:
    return "Int"


def describe(value: Float64) -> String:
    return "Float64"


def test_exact_match_wins() raises:
    var count: Int = 5500
    assert_equal(describe(count), "Int")
    assert_equal(describe(2.5), "Float64")


# --- Non-variadic beats variadic ---


def take(reading: Int) -> String:
    return "single"


def take(*readings: Int) -> String:
    return "variadic"


def start() -> String:
    return "no args"


def start(*delays: Int) -> String:
    return "variadic"


def test_non_variadic_wins() raises:
    assert_equal(take(5500), "single")
    assert_equal(take(5500, 5480), "variadic")  # the only match
    assert_equal(start(), "no args")


# --- Concrete beats parametric ---


def show(value: Int) -> String:
    return "concrete"


def show[T: Writable](value: T) -> String:
    return "parametric"


def show_some(value: Int) -> String:
    return "concrete"


def show_some(value: Some[Writable]) -> String:
    return "some"


def test_concrete_wins() raises:
    assert_equal(show(5500), "concrete")
    assert_equal(show("shoulder"), "parametric")  # the only match
    assert_equal(show_some(5500), "concrete")
    assert_equal(show_some("shoulder"), "some")


# --- Instance beats static ---


struct Gauge:
    def __init__(out self):
        pass

    def read(mut self) -> String:
        return "instance"

    @staticmethod
    def read() -> String:
        return "static"


def test_instance_wins() raises:
    var gauge = Gauge()
    assert_equal(gauge.read(), "instance")
    assert_equal(Gauge.read(), "static")


# --- Explicit initializer beats `@implicit` ---


struct Level:
    var value: Int

    @implicit
    def __init__(out self, value: Int):
        self.value = value

    def __init__(out self, value: Int, *, scaled: Bool = False):
        self.value = value * 10


def test_explicit_initializer_wins() raises:
    var level = Level(3)
    assert_equal(level.value, 30)


# --- Overloading parameters ---


def tag[width: Int, label: Int]() -> String:
    return "Int label"


def tag[width: Int, label: String]() -> String:
    return "String label"


def chunk_kind[size: Int]() -> String where size > 64:
    return "large"


def chunk_kind[size: Int]() -> String where size <= 64:
    return "small"


def test_parameter_overloads() raises:
    assert_equal(tag[1, 2](), "Int label")
    assert_equal(tag[1, "shoulder"](), "String label")


def test_where_overloads() raises:
    assert_equal(chunk_kind[128](), "large")
    assert_equal(chunk_kind[16](), "small")
    assert_equal(chunk_kind[64](), "small")


# --- Overloading the `self` convention ---


@fieldwise_init
struct Buffer(Copyable):
    var data: List[Int]

    def which(ref self) -> Int:
        return 1

    def which(var self) -> Int:
        return 2


def test_self_convention_overloads() raises:
    var first = Buffer([5500])
    assert_equal(first.which(), 1)
    var second = Buffer([5500])
    assert_equal((second^).which(), 2)


@fieldwise_init
struct Counter(Copyable):
    var count: Int

    def which(ref self) -> Int:
        return 1

    def which(var self) -> Int:
        return 2


def test_int_field_struct_reaches_var_self() raises:
    var counter = Counter(0)
    assert_equal((counter^).which(), 2)


# --- Ambiguous calls ---


struct Meters:
    @implicit
    def __init__(out self, reading: String):
        pass


struct Feet:
    @implicit
    def __init__(out self, reading: String):
        pass


def record(distance: Meters) -> String:
    return "meters"


def record(distance: Feet) -> String:
    return "feet"


def test_explicit_conversion_resolves() raises:
    assert_equal(record(Meters("42")), "meters")
    assert_equal(record(Feet("42")), "feet")


def test_literal_argument_picks_int() raises:
    assert_equal(describe(5500), "Int")


def main() raises:
    test_type_overloads()
    test_count_and_keyword_overloads()
    test_function_scope_overloads()
    test_trait_scope_overloads()
    test_import_alias()
    test_exact_match_wins()
    test_non_variadic_wins()
    test_concrete_wins()
    test_instance_wins()
    test_explicit_initializer_wins()
    test_parameter_overloads()
    test_where_overloads()
    test_self_convention_overloads()
    test_int_field_struct_reaches_var_self()
    test_explicit_conversion_resolves()
    test_literal_argument_picks_int()
