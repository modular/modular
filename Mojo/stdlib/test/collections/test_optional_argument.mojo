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

from std.collections._optional_argument import _OptionalArgument
from std.hash import hash
from std.sys import size_of

from std.testing import TestSuite, assert_equal, assert_false, assert_true
from test_utils import (
    DelCounter,
    ExplicitDelOnly,
    MoveOnly,
    Pinned,
    PinnedExplicitDelOnly,
)


def _size_or_minus_one[
    known: Bool = False
](size: _OptionalArgument[Int, known]) -> Int:
    comptime if size.present:
        return size[]
    return -1


def _size_or_minus_one_unbound(size: _OptionalArgument[Int, _] = None) -> Int:
    comptime if size.present:
        return size[]
    return -1


def _is_empty[
    T: AnyType, present: Bool
](arg: _OptionalArgument[T, present]) -> Bool:
    """Returns `True` if empty. This function is necessary to avoid unused
    variable warnings when testing a the `present` value of an
    otherwise-discarded variable."""
    return not present


def test_unbound_flag() raises:
    assert_equal(_size_or_minus_one_unbound(), -1)
    assert_equal(_size_or_minus_one_unbound(None), -1)
    assert_equal(_size_or_minus_one_unbound(0), 0)
    assert_equal(_size_or_minus_one_unbound(7), 7)


def test_deduced_flag() raises:
    assert_equal(_size_or_minus_one(0), 0)
    assert_equal(_size_or_minus_one(7), 7)
    assert_equal(_size_or_minus_one(None), -1)


def test_engaged_basics() raises:
    var a = _OptionalArgument[Int, True](42)
    assert_true(a.present)
    assert_equal(a[], 42)
    a[] = 43
    assert_equal(a[], 43)


def test_empty_basics() raises:
    var a = _OptionalArgument[Int, False]()
    var b: _OptionalArgument[Int, False] = None
    assert_true(_is_empty(a))
    assert_true(_is_empty(b))


def test_equality() raises:
    comptime Present = _OptionalArgument[Int, True]
    comptime Absent = _OptionalArgument[Int, False]
    assert_true(Present(1) == Present(1))
    assert_false(Present(1) == Present(2))
    assert_false(Present(1) != Present(1))
    assert_true(Present(1) != Present(2))
    assert_true(Absent() == Absent())
    assert_false(Absent() != Absent())


def test_equality_mismatched_presence() raises:
    comptime Present = _OptionalArgument[Int, True]
    comptime Absent = _OptionalArgument[Int, False]
    assert_false(Present(1) == Absent())
    assert_false(Absent() == Present(1))
    assert_true(Present(1) != Absent())
    assert_true(Absent() != Present(1))


def test_bounds() raises:
    assert_equal(_OptionalArgument[Int, True].bounds()[0], 1)
    assert_equal(_OptionalArgument[Int, False].bounds()[0], 0)
    assert_equal(_OptionalArgument[Int, True](3).bounds()[1], Optional(1))
    assert_equal(_OptionalArgument[Int, False]().bounds()[1], Optional(0))


def test_size() raises:
    assert_equal(
        size_of[_OptionalArgument[Float64, True]](), size_of[Float64]()
    )
    assert_equal(size_of[_OptionalArgument[Float64, False]](), 0)


def test_write() raises:
    assert_equal(String(_OptionalArgument[Int, True](5)), "5")
    assert_equal(String(_OptionalArgument[Int, False]()), "None")
    assert_equal(
        repr(_OptionalArgument[String, True]("hi")),
        "_OptionalArgument[String]('hi')",
    )


def test_hash_matches_optional() raises:
    assert_equal(hash(_OptionalArgument[Int, True](9)), hash(Optional(9)))
    assert_equal(hash(_OptionalArgument[Int, False]()), hash(Optional[Int]()))


def test_iter() raises:
    var count = 0
    for v in _OptionalArgument[Int, True](11):
        assert_equal(v, 11)
        count += 1
    assert_equal(count, 1)

    count = 0
    for _ in _OptionalArgument[Int, False]():
        count += 1
    assert_equal(count, 0)

    count = 0
    var a = _OptionalArgument[String, True]("x")
    for v in a:
        assert_equal(v, "x")
        count += 1
    assert_equal(count, 1)


def test_to_optional() raises:
    assert_equal(_OptionalArgument[Int, True](4).to_optional(), Optional(4))
    assert_equal(
        _OptionalArgument[Int, False]().to_optional(), Optional[Int](None)
    )


def test_or_else() raises:
    assert_equal(_OptionalArgument[Int, True](1).or_else(2), 1)
    assert_equal(_OptionalArgument[Int, False]().or_else(2), 2)


def test_or_else_lazy() raises:
    var calls = 0

    def fallback() {mut calls} -> Int:
        calls += 1
        return 2

    assert_equal(_OptionalArgument[Int, True](1).or_else(fallback), 1)
    assert_equal(calls, 0)
    assert_equal(_OptionalArgument[Int, False]().or_else(fallback), 2)
    assert_equal(calls, 1)
    assert_equal(_OptionalArgument[Int, False]().or_else(lambda: 3), 3)


def test_or_else_lazy_linear_type() raises:
    var kept = _OptionalArgument[ExplicitDelOnly, True](
        ExplicitDelOnly(5)
    ).or_else(lambda: ExplicitDelOnly(9))
    var kept_data = kept.data
    kept^.destroy()
    assert_equal(kept_data, 5)

    var fallback = _OptionalArgument[ExplicitDelOnly, False]().or_else(
        lambda: ExplicitDelOnly(9)
    )
    var fallback_data = fallback.data
    fallback^.destroy()
    assert_equal(fallback_data, 9)


def _twice(var x: Int) -> Int:
    return x * 2


def _non_empty_string(var x: Int) -> _OptionalArgument[String, True]:
    return String(x)


def _always_empty(var x: Int) -> _OptionalArgument[String, False]:
    return None


def test_map() raises:
    var a = _OptionalArgument[Int, True](21).map(_twice)
    assert_equal(a[], 42)
    var b = _OptionalArgument[Int, False]().map(_twice)
    assert_true(_is_empty(b))


def test_and_then() raises:
    var a = _OptionalArgument[Int, True](5).and_then(_non_empty_string)
    assert_equal(a[], "5")
    var b = _OptionalArgument[Int, True](5).and_then(_always_empty)
    assert_true(_is_empty(b))
    var c = _OptionalArgument[Int, False]().and_then(_non_empty_string)
    assert_true(_is_empty(c))


def _make_string() -> String:
    return "built"


def test_init_with() raises:
    var a = _OptionalArgument[String, True](init_with=_make_string)
    assert_equal(a[], "built")


def test_match() raises:
    var a = _OptionalArgument[Int, True](8)
    var seen = -1
    if case .some(v) = a:
        seen = v
    assert_equal(seen, 8)

    var matched_none = False
    if case .none = a:
        matched_none = True
    assert_false(matched_none)

    seen = -1
    var b = _OptionalArgument[Int, False]()
    if case .some(v) = b:
        seen = v
    assert_equal(seen, -1)

    matched_none = False
    if case .none = b:
        matched_none = True
    assert_true(matched_none)


def test_copy() raises:
    var a = _OptionalArgument[Int, True](1)
    var b = a
    b[] = 2
    assert_equal(a[], 1)
    assert_equal(b[], 2)

    var s = _OptionalArgument[String, True]("x")
    var t = s.copy()
    t[] = "y"
    assert_equal(s[], "x")
    assert_equal(t[], "y")

    var e = _OptionalArgument[Int, False]()
    var f = e
    assert_true(_is_empty(f))


def test_move() raises:
    var a = _OptionalArgument[MoveOnly[Int], True](MoveOnly(5))
    var b = a^
    assert_equal(b[].data, 5)

    var e = _OptionalArgument[MoveOnly[Int], False]()
    var f = e^
    assert_true(_is_empty(f))


def test_destroys_value_once() raises:
    var del_count = 0
    var counter_ptr = Pointer(to=del_count)
    comptime Counter = DelCounter[origin_of(del_count)]

    var a = _OptionalArgument[Counter, True](Counter(counter_ptr))
    _ = a^
    assert_equal(del_count, 1)


def test_empty_destroys_nothing() raises:
    var del_count = 0
    comptime Counter = DelCounter[origin_of(del_count)]

    var e = _OptionalArgument[Counter, False]()
    _ = e^
    assert_equal(del_count, 0)


def test_init_with_destroys_value_once() raises:
    var del_count = 0
    var counter_ptr = Pointer(to=del_count)
    comptime Counter = DelCounter[origin_of(del_count)]

    def make() {counter_ptr} -> Counter:
        return Counter(counter_ptr)

    var a = _OptionalArgument[Counter, True](init_with=make)
    _ = a^
    assert_equal(del_count, 1)


def test_to_optional_destroys_value_once() raises:
    var del_count = 0
    var counter_ptr = Pointer(to=del_count)
    comptime Counter = DelCounter[origin_of(del_count)]

    var opt = _OptionalArgument[Counter, True](
        Counter(counter_ptr)
    ).to_optional()
    assert_equal(del_count, 0)
    _ = opt^
    assert_equal(del_count, 1)


def test_or_else_destroys_each_value_once() raises:
    var del_count = 0
    var counter_ptr = Pointer(to=del_count)
    comptime Counter = DelCounter[origin_of(del_count)]

    # The unused `default` is destroyed; the contained value is returned.
    var kept = _OptionalArgument[Counter, True](Counter(counter_ptr)).or_else(
        Counter(counter_ptr)
    )
    assert_equal(del_count, 1)
    _ = kept^
    assert_equal(del_count, 2)

    del_count = 0
    var fallback = _OptionalArgument[Counter, False]().or_else(
        Counter(counter_ptr)
    )
    assert_equal(del_count, 0)
    _ = fallback^
    assert_equal(del_count, 1)


def _unwrap_linear(var x: ExplicitDelOnly) -> Int:
    var data = x.data
    x^.destroy()
    return data


def _unwrap_linear_present(
    var x: ExplicitDelOnly,
) -> _OptionalArgument[Int, True]:
    return _unwrap_linear(x^)


def test_map_linear_type() raises:
    var a = _OptionalArgument[ExplicitDelOnly, True](ExplicitDelOnly(5))
    assert_equal(a^.map(_unwrap_linear)[], 5)

    var e = _OptionalArgument[ExplicitDelOnly, False]()
    assert_false(e^.map(_unwrap_linear).present)


def test_and_then_linear_type() raises:
    var a = _OptionalArgument[ExplicitDelOnly, True](ExplicitDelOnly(7))
    assert_equal(a^.and_then(_unwrap_linear_present)[], 7)

    var e = _OptionalArgument[ExplicitDelOnly, False]()
    assert_false(e^.and_then(_unwrap_linear_present).present)


def test_iter_owned_move_only() raises:
    var count = 0
    var a = _OptionalArgument[MoveOnly[Int], True](MoveOnly(5))
    for v in a^:
        assert_equal(v.data, 5)
        count += 1
    assert_equal(count, 1)

    count = 0
    var e = _OptionalArgument[MoveOnly[Int], False]()
    for _ in e^:
        count += 1
    assert_equal(count, 0)


def test_conditional_conformances() raises:
    assert_true(conforms_to(_OptionalArgument[Int, True], ImplicitlyCopyable))
    assert_true(conforms_to(_OptionalArgument[Int, True], RegisterPassable))
    assert_true(conforms_to(_OptionalArgument[List[Int], True], Copyable))
    assert_false(
        conforms_to(_OptionalArgument[List[Int], True], ImplicitlyCopyable)
    )
    assert_false(
        conforms_to(_OptionalArgument[List[Int], True], RegisterPassable)
    )
    assert_false(conforms_to(_OptionalArgument[MoveOnly[Int], True], Copyable))
    assert_true(conforms_to(_OptionalArgument[MoveOnly[Int], True], Movable))
    assert_false(conforms_to(_OptionalArgument[Pinned, True], Movable))
    assert_false(
        conforms_to(_OptionalArgument[ExplicitDelOnly, True], Deinitable)
    )
    # An empty value is default-constructible even when `T` is not, and a
    # present value never is, even when `T` is.
    assert_false(conforms_to(ExplicitDelOnly, Defaultable))
    assert_true(
        conforms_to(_OptionalArgument[ExplicitDelOnly, False], Defaultable)
    )
    assert_true(conforms_to(Int, Defaultable))
    assert_false(conforms_to(_OptionalArgument[Int, True], Defaultable))
    # Presence is tested at compile time, so there is no run-time truth value.
    assert_false(conforms_to(_OptionalArgument[Int, True], Boolable))


def test_init_with_non_movable() raises:
    def make() -> Pinned:
        return Pinned(7)

    var a = _OptionalArgument[Pinned, True](init_with=make)
    assert_equal(a[].data, 7)


def test_init_with_calls_closure_once() raises:
    var calls = 0

    def make() {mut calls} -> Int:
        calls += 1
        return 7

    var a = _OptionalArgument[Int, True](init_with=make)
    assert_equal(a[], 7)
    assert_equal(calls, 1)


def test_deinit_with() raises:
    var counter = 0

    def destroy(var value: ExplicitDelOnly) {mut counter}:
        counter += 1
        value^.destroy()

    var a = _OptionalArgument[ExplicitDelOnly, True](ExplicitDelOnly(5))
    var data = a[].data
    a^.deinit_with(destroy)
    assert_equal(data, 5)
    assert_equal(counter, 1)

    counter = 0
    var e = _OptionalArgument[ExplicitDelOnly, False]()
    e^.deinit_with(destroy)
    assert_equal(counter, 0)


def test_deinit_with_pinned() raises:
    var counter = 0

    def destroy(var value: PinnedExplicitDelOnly) {mut counter}:
        counter += 1
        value^.destroy()

    def make() -> PinnedExplicitDelOnly:
        return PinnedExplicitDelOnly(7)

    var a = _OptionalArgument[PinnedExplicitDelOnly, True](init_with=make)
    var data = a[].data
    a^.deinit_with(destroy)
    assert_equal(data, 7)
    assert_equal(counter, 1)


def test_deinit_assert_empty() raises:
    var a = _OptionalArgument[ExplicitDelOnly, False]()
    a^.deinit_assert_empty()

    var b = _OptionalArgument[PinnedExplicitDelOnly, False]()
    b^.deinit_assert_empty()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
