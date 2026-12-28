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
# Tests for operators.mdx claims.
#
# Compiler verified: 2026-12-15, Mojo 1.3.0.dev2026121017 (07012fe3)
# Last updated: 2026-12-15 (DOCS-3192: new suite)
#
# Operands are typed variables, not literals, so each test checks typed
# operator behavior rather than literal folding.
#
# Not tested (compile errors, confirmed on the build above):
#   - An in-place operator on a type without its `__i*__()` method
#   - `!=` on a type that defines `__eq__()` without declaring `Equatable`
#   - `is not` on a type that defines `__is__()` without `Identifiable`
#   - `is` between two `Optional` values
#   - An augmented assignment used as an expression
#   - Using a name after transferring it; `a^` into a `mut` argument
#   - `a^` into a read argument under `-Werror` (a warning otherwise)
# Not tested (needs a Python runtime): `**` and `pow()` on `PythonObject`.
# Headings with no banner: From highest to lowest precedence (covered under
# Precedence table) and Infix operator method types (covered by the dispatch
# tests under Arithmetic and Bitwise).
from std.testing import assert_equal, assert_false, assert_true


# --- Precedence table ---


def test_precedence_levels() raises:
    var one = 1
    var two = 2
    var three = 3
    var four = 4
    var six = 6
    var seven = 7
    # Each pair gives a different result under the other grouping.
    # `mojo format` adds parentheses to `-two**two`, which would remove
    # what this line checks.
    # fmt: off
    assert_equal(-two**two, -4)  # ** above unary minus
    # fmt: on
    assert_equal(two + three * four, 14)  # * above +
    assert_equal(one << two + one, 8)  # + above <<
    assert_equal(six & one << one, 2)  # << above &
    assert_equal(six ^ three & one, 7)  # & above ^
    assert_equal(four | six ^ six, 4)  # ^ above |
    assert_true(one | two == three)  # | above ==
    assert_true(not one == two)  # == above not
    var yes = True
    var no = False
    assert_false(not no and no)  # not above and
    assert_true(yes or yes and no)  # and above or
    assert_equal(seven % four * three, 9)  # % and * share a level


def test_unary_right_operand_of_pow() raises:
    var base = Float64(2.0)
    var exponent = 1
    assert_equal(base**-exponent, 0.5)


def test_division_and_modulo() raises:
    var minus_seven = -7
    var seven = 7
    var two = 2
    assert_equal(minus_seven / two, -3)  # integer types round towards zero
    assert_equal(minus_seven // two, -4)  # towards negative infinity
    assert_equal(seven // -two, -4)
    assert_equal(minus_seven % two, 1)  # sign of the divisor
    assert_equal(seven % -two, -1)
    assert_equal(Float64(-7.0) % 2.0, 1.0)
    var literal_quotient = 7 / 2  # integer literals give a float
    assert_equal(literal_quotient, 3.5)


def test_left_associative() raises:
    var ten = 10
    var four = 4
    var three = 3
    var hundred = 100
    var five = 5
    assert_equal(ten - four - three, 3)
    assert_equal(hundred // ten // five, 2)


# --- Right-associative operators ---

# --- Exponentiation (`**`) ---


def test_pow_right_associative() raises:
    var two = 2
    var three = 3
    assert_equal(two**three**two, 512)  # not 64


def test_pow_function_matches_operator() raises:
    var base = 3
    var exponent = 4
    assert_equal(pow(base, exponent), base**exponent)
    var fbase = Float64(1.5)
    assert_equal(pow(fbase, 2.0), fbase**2.0)
    assert_equal(pow(3, 4, 5), 1)  # three-argument form has no operator


# --- Ternary (`if`-`else`) ---


def classify(value: Int) -> String:
    return "low" if value < 10 else "high" if value > 100 else "mid"


def test_ternary_right_associative() raises:
    assert_equal(classify(5), "low")
    assert_equal(classify(50), "mid")
    assert_equal(classify(500), "high")


# --- Chaining operations ---


def counted(mut calls: Int, value: Int) -> Int:
    calls += 1
    return value


def test_chaining() raises:
    var a = 1
    var b = 2
    var c = 3
    var d = 4
    assert_true(a < b < c)
    assert_false(a == b == c)
    assert_true(a < b <= c != d)
    var two = 2
    var three = 3
    assert_true(two**three == 8)  # not a chain
    var values: List[Int] = [2, 3]
    var five = 5
    assert_true(five != a < b in values)


def test_chain_evaluates_once_and_stops_early() raises:
    var calls = 0
    var one = 1
    var three = 3
    assert_true(one < counted(calls, 2) < three)
    assert_equal(calls, 1)  # the middle operand ran once
    var five = 5
    var two = 2
    assert_false(five < two < counted(calls, 9))
    assert_equal(calls, 1)  # the chain stopped before the third operand


def test_short_circuit() raises:
    var calls = 0
    var yes = True
    var no = False
    assert_false(no and counted(calls, 1) > 0)
    assert_true(yes or counted(calls, 1) > 0)
    assert_equal(calls, 0)


# --- Implementing operators for custom types ---

# --- Arithmetic ---


struct Probe:
    var last: String

    def __init__(out self):
        self.last = ""

    def __add__(self, other: Int) -> String:
        return "add"

    def __radd__(self, other: Int) -> String:
        return "radd"

    def __iadd__(mut self, other: Int):
        self.last = "iadd"

    def __and__(self, other: Int) -> String:
        return "and"

    def __rand__(self, other: Int) -> String:
        return "rand"

    def __iand__(mut self, other: Int):
        self.last = "iand"

    def __neg__(self) -> String:
        return "neg"

    def __pos__(self) -> String:
        return "pos"

    def __invert__(self) -> String:
        return "invert"


def test_arithmetic_dispatch() raises:
    var probe = Probe()
    var five = 5
    assert_equal(probe + five, "add")
    assert_equal(five + probe, "radd")
    probe += five
    assert_equal(probe.last, "iadd")


# --- Bitwise ---


def test_bitwise_dispatch() raises:
    var probe = Probe()
    var five = 5
    assert_equal(probe & five, "and")
    assert_equal(five & probe, "rand")
    probe &= five
    assert_equal(probe.last, "iand")


# --- Unary operators ---


def test_unary_dispatch() raises:
    var probe = Probe()
    assert_equal(-probe, "neg")
    assert_equal(+probe, "pos")
    assert_equal(~probe, "invert")


def consume(var items: List[Int]) -> Int:
    return len(items)


@fieldwise_init
struct Pair(Movable):
    var left: List[Int]
    var right: List[Int]


def test_transfer() raises:
    var items: List[Int] = [1, 2, 3]
    assert_equal(consume(items^), 3)
    items = [4]  # assigning a new value makes the name usable again
    assert_equal(len(items), 1)
    # fmt: off
    assert_equal(consume(items ^), 1)  # spacing doesn't change a transfer
    # fmt: on
    var six = 6
    var three = 3
    assert_equal(six ^ three, 5)  # a value follows, so this is XOR
    var pair = Pair([1, 2], [3])
    var moved = consume(pair.left^)
    pair.left = [9]  # the field needs a new value before pair is used
    assert_equal(moved, 2)
    assert_equal(len(pair.left), 1)


# --- Comparison operators ---


@fieldwise_init
struct Version(Comparable, Copyable):
    var major: Int

    def __lt__(self, other: Self) -> Bool:
        return self.major < other.major


def test_comparison_defaults() raises:
    var older = Version(1)
    var newer = Version(2)
    # Comparable refines Equatable, so == and != come with it
    assert_true(older == Version(1))
    assert_true(older != newer)
    # <=, >, and >= derive from __lt__
    assert_true(older <= newer)
    assert_true(newer > older)
    assert_true(newer >= newer)


# --- Identity and membership operators ---


struct Token(Identifiable):
    var id: Int

    def __init__(out self, id: Int):
        self.id = id

    def __is__(self, other: Self) -> Bool:
        return self.id == other.id


struct Bag:
    def __init__(out self):
        pass

    def __contains__(self, value: Int) -> Bool:
        return value == 7


def test_identity_and_membership() raises:
    var first = Token(1)
    var second = Token(2)
    assert_true(first is Token(1))
    assert_true(first is not second)  # is not comes from Identifiable
    var bag = Bag()
    var seven = 7
    var eight = 8
    assert_true(seven in bag)  # calls bag.__contains__(seven)
    assert_true(eight not in bag)
    var present: Optional[Int] = 5
    var absent: Optional[Int] = None
    assert_true(present is not None)
    assert_true(absent is None)


# --- Subscript operators ---


struct Grid:
    def __init__(out self):
        pass

    def __getitem__(self, row: Int, column: Int) -> Int:
        return row * 10 + column


struct Cube:
    def __init__(out self):
        pass

    def __getitem__(self, *index: Int) -> Int:
        var total = 0
        for value in index:
            total = total * 10 + value
        return total


struct Cell:
    var value: Int

    def __init__(out self):
        self.value = 0

    def __getitem__(ref self, index: Int) -> ref[self.value] Int:
        return self.value


def test_subscripts() raises:
    var grid = Grid()
    assert_equal(grid[2, 3], 23)  # calls __getitem__(2, 3)
    var cube = Cube()
    assert_equal(cube[1, 2, 3], 123)
    var cell = Cell()
    cell[0] = 42  # a ref-returning __getitem__ supports assignment
    cell[0] += 1
    assert_equal(cell.value, 43)


def main() raises:
    test_precedence_levels()
    test_unary_right_operand_of_pow()
    test_division_and_modulo()
    test_left_associative()
    test_pow_right_associative()
    test_pow_function_matches_operator()
    test_ternary_right_associative()
    test_chaining()
    test_chain_evaluates_once_and_stops_early()
    test_short_circuit()
    test_arithmetic_dispatch()
    test_bitwise_dispatch()
    test_unary_dispatch()
    test_transfer()
    test_comparison_defaults()
    test_identity_and_membership()
    test_subscripts()
