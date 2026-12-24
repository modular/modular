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

from std.testing import TestSuite
from std.sys import size_of
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from test_utils import (
    CopyCounter,
    DelCounter,
    DelRecorder,
    MoveCounter,
    MoveOnly,
    Pinned,
    PinnedDelRecorder,
    check_niches,
    check_write_to,
)
from std.memory import alloc, MaybeUninit, unsafe_forget_deinit
from std.math import iota
from std.hash import Hasher
from std.collections.string._utf8 import _is_utf8_continuation_byte


def test_span_list_int() raises:
    var l: List = [1, 2, 3, 4, 5, 6, 7]
    var s = Span(l)
    assert_equal(len(s), len(l))
    for i in range(len(s)):
        assert_equal(l[i], s[i])
    # subslice
    var s2 = s[2:]
    assert_equal(s2[0], l[2])
    assert_equal(s2[1], l[3])
    assert_equal(s2[2], l[4])
    assert_equal(s2[3], l[5])
    assert_equal(s[len(s) - 1], l[len(l) - 1])

    # Test mutation
    s[0] = 9
    assert_equal(s[0], 9)
    assert_equal(l[0], 9)

    s[len(s) - 1] = 0
    assert_equal(s[len(s) - 1], 0)
    assert_equal(l[len(l) - 1], 0)


def test_span_list_str() raises:
    var l = ["a", "b", "c", "d", "e", "f", "g"]
    var s = Span(l)
    assert_equal(len(s), len(l))
    for i in range(len(s)):
        assert_equal(l[i], s[i])
    # subslice
    var s2 = s[2:]
    assert_equal(s2[0], l[2])
    assert_equal(s2[1], l[3])
    assert_equal(s2[2], l[4])
    assert_equal(s2[3], l[5])

    # Test mutation
    s[0] = "h"
    assert_equal(s[0], "h")
    assert_equal(l[0], "h")

    s[len(s) - 1] = "i"
    assert_equal(s[len(s) - 1], "i")
    assert_equal(l[len(l) - 1], "i")


def test_span_array_int() raises:
    var l: Array[Int, 7] = [1, 2, 3, 4, 5, 6, 7]
    var s = Span(l)
    assert_equal(len(s), len(l))
    for i in range(len(s)):
        assert_equal(l[i], s[i])
    # subslice
    var s2 = s[2:]
    assert_equal(s2[0], l[2])
    assert_equal(s2[1], l[3])
    assert_equal(s2[2], l[4])
    assert_equal(s2[3], l[5])

    # Test mutation
    s[0] = 9
    assert_equal(s[0], 9)
    assert_equal(l[0], 9)

    s[len(s) - 1] = 0
    assert_equal(s[len(s) - 1], 0)
    assert_equal(l[len(l) - 1], 0)


def test_span_array_str() raises:
    var l: Array[String, 7] = ["a", "b", "c", "d", "e", "f", "g"]
    var s = Span(l)
    assert_equal(len(s), len(l))
    for i in range(len(s)):
        assert_equal(l[i], s[i])
    # subslice
    var s2 = s[2:]
    assert_equal(s2[0], l[2])
    assert_equal(s2[1], l[3])
    assert_equal(s2[2], l[4])
    assert_equal(s2[3], l[5])

    # Test mutation
    s[0] = "h"
    assert_equal(s[0], "h")
    assert_equal(l[0], "h")

    s[len(s) - 1] = "i"
    assert_equal(s[len(s) - 1], "i")
    assert_equal(l[len(l) - 1], "i")


def test_indexing() raises:
    var l: Array[Int, 7] = [1, 2, 3, 4, 5, 6, 7]
    var s = Span(l)
    assert_equal(s[Int(0)], 1)
    assert_equal(s[3], 4)


def test_span_slice() raises:
    def compare(s: Span[Int, ...], l: List[Int]) raises -> Bool:
        if len(s) != len(l):
            return False
        for i in range(len(s)):
            if s[i] != l[i]:
                return False
        return True

    var l = [1, 2, 3, 4, 5]
    var s = Span(l)
    var res = s[1:2]
    assert_equal(res[0], 2)
    res = s[1 : len(l) - 1]
    assert_equal(res[0], 2)
    assert_equal(res[1], 3)
    assert_equal(res[2], 4)


def test_copy_from() raises:
    var a = [0, 1, 2, 3]
    var b = [4, 5, 6, 7, 8, 9, 10]
    var s = Span(a)
    var s2 = Span(b)
    s.copy_from(s2[: len(a)])
    for i, val in enumerate(a):
        assert_equal(val, b[i])
        assert_equal(s[i], s2[i])


def test_bool() raises:
    var l: Array[String, 7] = ["a", "b", "c", "d", "e", "f", "g"]
    var s = Span(l)
    assert_true(s)
    assert_true(not s[0:0])


def test_contains() raises:
    var items: List[Byte] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    var span = Span(items)
    assert_true(0 not in span)
    assert_true(16 not in span)
    for item in items:
        assert_true(item in span)


def test_contains_non_scalar() raises:
    var items = ["a", "b", "c", "d"]
    var span = Span(items)
    assert_true("a" in span)
    assert_true("d" in span)
    assert_true("e" not in span)
    assert_true("" not in span)


def test_equality() raises:
    var l: Array[String, 7] = ["a", "b", "c", "d", "e", "f", "g"]
    var l2 = [String("a"), "b", "c", "d", "e", "f", "g"]
    var sp = Span(l)
    var sp2 = Span(l)
    var sp3 = Span(l2)
    # same pointer
    assert_true(sp == sp2)
    assert_false(sp != sp2)
    # different pointer
    assert_true(sp == sp3)
    # different length
    assert_true(sp != sp3[0 : len(l2) - 1])
    # empty
    assert_true(sp[0:0] == sp3[0:0])


def test_byte_span_equality() raises:
    # equal spans (same content, different pointers)
    var a: List[Byte] = [1, 2, 3, 4]
    var b: List[Byte] = [1, 2, 3, 4]
    assert_true(Span(a) == Span(b))
    assert_false(Span(a) != Span(b))
    # not equal
    var c: List[Byte] = [1, 2, 3, 5]
    assert_false(Span(a) == Span(c))
    assert_true(Span(a) != Span(c))
    # different lengths
    var d: List[Byte] = [1, 2, 3]
    assert_false(Span(a) == Span(d))
    # empty spans
    var e: List[Byte] = []
    var f: List[Byte] = []
    assert_true(Span(e) == Span(f))
    # same pointer (identity check)
    assert_true(Span(a) == Span(a))
    # single element
    var g: List[Byte] = [0]
    var h: List[Byte] = [0]
    assert_true(Span(g) == Span(h))
    var i: List[Byte] = [1]
    assert_false(Span(g) == Span(i))


def test_integer_span_equality() raises:
    """Verify memcmp fast path works for various integer types."""
    # Int32
    var a: List[Int32] = [1, 2, 3]
    var b: List[Int32] = [1, 2, 3]
    assert_true(Span(a) == Span(b))
    var c: List[Int32] = [1, 2, 4]
    assert_false(Span(a) == Span(c))

    # Int64
    var d: List[Int64] = [100, 200]
    var e: List[Int64] = [100, 200]
    assert_true(Span(d) == Span(e))
    var f: List[Int64] = [100, 201]
    assert_false(Span(d) == Span(f))

    # UInt16
    var g: List[UInt16] = [0, 65535]
    var h: List[UInt16] = [0, 65535]
    assert_true(Span(g) == Span(h))

    # Bool
    var i: List[Bool] = [True, False, True]
    var j: List[Bool] = [True, False, True]
    assert_true(Span(i) == Span(j))
    var k: List[Bool] = [True, True, True]
    assert_false(Span(i) == Span(k))


def test_float_span_equality() raises:
    """Verify float spans use element-wise comparison (not memcmp).

    IEEE 754 requires: NaN != NaN, and +0.0 == -0.0. These would fail
    if memcmp were used, since memcmp compares raw bytes.
    """
    from std.utils.numerics import nan

    # NaN != NaN (element-wise), but memcmp would say True (same bits)
    var nan64 = nan[DType.float64]()
    var a = List[Float64]()
    a.append(nan64)
    var b = List[Float64]()
    b.append(nan64)
    assert_false(Span(a) == Span(b))
    assert_true(Span(a) != Span(b))

    # +0.0 == -0.0 (element-wise), but memcmp would say False (different bits)
    var c: List[Float64] = [0.0]
    var d: List[Float64] = [-0.0]
    assert_true(Span(c) == Span(d))
    assert_false(Span(c) != Span(d))

    # Same checks for Float32
    var nan32 = nan[DType.float32]()
    var e = List[Float32]()
    e.append(nan32)
    var f = List[Float32]()
    f.append(nan32)
    assert_false(Span(e) == Span(f))

    var g: List[Float32] = [Float32(0.0)]
    var h: List[Float32] = [Float32(-0.0)]
    assert_true(Span(g) == Span(h))


struct NotEquatable:
    pass


def test_span_conforms_to_equatable() raises:
    assert_true(conforms_to(Span[Int, ImmStaticOrigin], Equatable))
    assert_false(conforms_to(Span[NotEquatable, ImmStaticOrigin], Equatable))
    assert_false(
        conforms_to(
            Span[Int, ImmStaticOrigin, address_space=.shared], Equatable
        )
    )

    # This is purposefully not using `assert_equal` because there is currently
    # an overload of `assert_equal` which does manual element-wise comparison
    # instead of actually going through the `Equatable` trait as expected.
    # This test catches cases were we rely on the default implementation of
    # Equatable.__eq__ which only does field-wise comparison.
    def do_eq[T: Equatable](a: T, b: T) -> Bool:
        return a == b

    # Equal elements at different addresses, so a field-wise comparison of the
    # two spans would report them unequal.
    var a: List = [1, 2, 3, 1, 2, 3]
    var span: ImmSpan[Int, _] = a
    assert_true(do_eq(span[0:3], span[3:6]))


def test_fill() raises:
    var a = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    var s = Span(a)

    s.fill(2)

    for i, val in enumerate(a):
        assert_equal(val, 2)
        assert_equal(s[i], 2)


def test_fill_bytes() raises:
    # Exercises the single-byte `memset` fast path in `Span.fill`: a non-zero
    # pattern, a length past the SIMD width (tail handling), and zeroing.
    var a = Array[Byte, 37](fill=0)
    var s = Span(a)

    s.fill(0xAB)
    for i in range(len(s)):
        assert_equal(s[i], 0xAB)

    s.fill(0)
    for i in range(len(s)):
        assert_equal(s[i], 0)


def test_fill_empty() raises:
    var a = Array[Byte, 4](fill=0)
    var s = Span(a)
    var empty = s[0:0]
    # Filling a zero-length span is a no-op and must not touch memory.
    empty.fill(0xFF)
    assert_equal(len(empty), 0)
    for i in range(len(s)):
        assert_equal(s[i], 0)


def test_fill_multibyte() raises:
    # Exercises the element-wise (non-`memset`) branch for a wider element type.
    var a = Array[Int32, 5](fill=0)
    var s = Span(a)

    s.fill(-1)
    for i in range(len(s)):
        assert_equal(s[i], -1)


def test_unsafe_ptr() raises:
    var l: Array[Int, 3] = [1, 2, 3]
    var s = Span(l)
    assert_true(s.unsafe_ptr() == Pointer(to=l.ptr()[]))


def test_reversed() raises:
    var forward: Array[Int, 3] = [1, 2, 3]
    var backward: Array[Int, 3] = [3, 2, 1]
    var s = Span(forward)
    var i = 0
    for num in reversed(s):
        assert_equal(num, backward[i])
        i += 1


# We don't actually need to call this test
# but we want to make sure it compiles
def test_span_coerce() raises:
    var l = [1, 2, 3]
    var a: Array[Int, 3] = [1, 2, 3]

    def takes_span(s: Span[Int, ...]):
        pass

    takes_span(l)
    takes_span(a)


def test_swap_elements() raises:
    var l = [1, 2, 3, 4, 5]
    var s = Span(l)
    s.swap_elements(1, 4)
    assert_equal(l[1], 5)
    assert_equal(l[4], 2)

    var l2 = ["hi", "hello", "hey"]
    var s2 = Span(l2)
    s2.swap_elements(0, 2)
    assert_equal(l2[0], "hey")
    assert_equal(l2[2], "hi")

    with assert_raises(contains="index out of bounds"):
        s2.swap_elements(0, 4)
    with assert_raises(contains="index out of bounds"):
        s2.swap_elements(0, 3)
    with assert_raises(contains="index out of bounds"):
        s2.swap_elements(3, 0)


def test_merge() raises:
    var a: List = [1, 2, 3]
    var b: List = [4, 5, 6]

    def inner(cond: Bool, mut a: List[Int], mut b: List[Int]):
        var either = Span(a) if cond else Span(b)
        either[0] = 0
        either[len(either) - 1] = 10

    inner(True, a, b)
    inner(False, a, b)

    assert_equal(a, [0, 2, 10])
    assert_equal(b, [0, 5, 10])


def test_reverse() raises:
    def _test_dtype[D: DType]() raises:
        var forward: Array[Scalar[D], 11] = [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
        ]
        var backward: Array[Scalar[D], 11] = [
            11,
            10,
            9,
            8,
            7,
            6,
            5,
            4,
            3,
            2,
            1,
        ]
        var s = Span(forward)
        s.reverse()
        var i = 0
        for num in s:
            assert_equal(num, backward[i])
            i += 1

    _test_dtype[.uint8]()
    _test_dtype[.uint16]()
    _test_dtype[.uint32]()
    _test_dtype[.uint64]()
    _test_dtype[.int8]()
    _test_dtype[.int16]()
    _test_dtype[.int32]()
    _test_dtype[.int64]()
    _test_dtype[.float16]()
    _test_dtype[.float32]()
    _test_dtype[.float64]()


def test_reverse_all_lengths() raises:
    for length in range(40):
        var values = List[Int32](capacity=length)
        for i in range(length):
            values.append(Int32(i))
        Span(values).reverse()
        for i in range(length):
            assert_equal(values[i], Int32(length - 1 - i))


def test_apply() raises:
    def _test[D: DType]() raises:
        def _twice[w: SIMDLength](x: SIMD[D, w]) -> SIMD[D, w]:
            return x * 2

        def _where[w: SIMDLength](x: SIMD[D, w]) -> SIMD[.bool, w]:
            return (x % 2).eq(0)

        var items: List[Scalar[D]] = [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
        ]
        var twice = items.copy()
        var span = Span(twice)
        span.apply(_twice)
        for i, item in enumerate(items):
            assert_true(span[i] == item * 2)

        # twice only even numbers
        twice = items.copy()
        span = Span(twice)
        span.apply(_twice, cond=_where)
        for i, item in enumerate(items):
            if item % 2 == 0:
                assert_true(span[i] == item * 2)
            else:
                assert_true(span[i] == item)

    _test[.uint8]()
    _test[.uint16]()
    _test[.uint32]()
    _test[.uint64]()
    _test[.int8]()
    _test[.int16]()
    _test[.int32]()
    _test[.int64]()
    _test[.float16]()
    _test[.float32]()
    _test[.float64]()


def test_count_func() raises:
    def is_2[w: SIMDLength](v: SIMD[.uint8, w]) -> SIMD[.bool, w]:
        return v.eq(2)

    var data = Span([Byte(0), 1, 2, 1, 2, 1, 2])
    assert_equal(3, Int(data.count(is_2)))
    assert_equal(2, Int(data[0 : len(data) - 1].count(is_2)))
    assert_equal(1, Int(data[:3].count(is_2)))


def test_unsafe_subspan() raises:
    var data = Span([0, 1, 2, 3, 4])

    var subspan1 = data.unsafe_subspan(offset=0, length=4)
    assert_equal(List(subspan1), [0, 1, 2, 3])

    var subspan2 = data.unsafe_subspan(offset=1, length=3)
    assert_equal(List(subspan2), [1, 2, 3])


def test_binary_search() raises:
    def _test[dtype: DType]() raises:
        comptime max_val = Int(Scalar[dtype].max)
        var data = List[Scalar[dtype]](unsafe_uninit_length=max_val + 1)
        iota(data)

        # make sure we aren't reading an empty pointer
        var view = Span(data)[:0]
        assert_true(view._binary_search_index(0) is None)
        view = Span(data)[:1]
        assert_true(view._binary_search_index(0))
        assert_equal(view._binary_search_index(0), Optional(0))
        view = Span(data)[: len(data) - 1]
        assert_true(view._binary_search_index(1))
        assert_equal(view._binary_search_index(1), Optional(1))
        view = Span(data)
        assert_true(view._binary_search_index(Scalar[dtype](max_val)))
        assert_equal(
            view._binary_search_index(Scalar[dtype](max_val)),
            Optional(max_val),
        )
        view = Span(data)[: len(data) - 1]
        assert_true(view._binary_search_index(Scalar[dtype](max_val - 1)))
        assert_equal(
            view._binary_search_index(Scalar[dtype](max_val - 1)),
            Optional(max_val - 1),
        )

    _test[.uint8]()
    _test[.int8]()
    _test[.uint16]()
    _test[.int16]()


def test_binary_search_by() raises:
    var data: List[Int] = [1, 3, 5, 7, 9, 11, 13]
    var span = Span(data)

    var result = span.binary_search_by(lambda x: x - 7)
    assert_equal(Optional(3), result)

    var result2 = span.binary_search_by(lambda x: x - 6)
    assert_true(not result2)

    var result3 = span.binary_search_by(lambda x: x - 1)
    assert_equal(Optional(0), result3)

    var result4 = span.binary_search_by(lambda x: x - 13)
    assert_equal(Optional(6), result4)


def test_binary_search_by_unified() raises:
    var data: List[Int] = [1, 3, 5, 7, 9, 11, 13]
    var span = Span(data)

    var seven = 7

    def cmp_7(x: Int) {var} -> Int:
        return x - seven

    var result = span.binary_search_by(cmp_7)
    assert_equal(Optional(3), result)

    var six = 6

    def cmp_6(x: Int) {var six} -> Int:
        return x - six

    var result2 = span.binary_search_by(cmp_6)
    assert_true(not result2)

    var one = 1

    def cmp_1(x: Int) {var one} -> Int:
        return x - one

    var result3 = span.binary_search_by(cmp_1)
    assert_equal(Optional(0), result3)

    var thirteen = 13

    def cmp_13(x: Int) {var thirteen} -> Int:
        return x - thirteen

    var result4 = span.binary_search_by(cmp_13)
    assert_equal(Optional(6), result4)


def test_iter() raises:
    var data = [1, 2, 3, 4, 5]
    var span = Span(data)
    var it = iter(span)
    assert_equal(len(it), len(span))
    assert_equal(next(it), 1)
    assert_equal(next(it), 2)
    assert_equal(next(it), 3)
    assert_equal(next(it), 4)
    assert_equal(next(it), 5)
    assert_equal(len(it), 0)
    with assert_raises[StopIteration]():
        _ = it.__next__()


def test_iter_empty() raises:
    var data: List[Int] = []
    var span = Span(data)
    var it = iter(span)
    with assert_raises[StopIteration]():
        _ = it.__next__()


def test_mut_span_alias() raises:
    var data = [1, 2, 3, 4, 5]

    def fill_span(span: MutSpan[Int, _]):
        span.fill(42)

    fill_span(data)
    for val in data:
        assert_equal(val, 42)


def test_immut_span_alias() raises:
    var data: List[Int] = [1, 2, 3, 4, 5]

    def sum_span(span: ImmSpan[Int, _]) -> Int:
        var total = 0
        for i in range(len(span)):
            total += span[i]
        return total

    # ImmSpan works with both mutable and immutable data
    assert_equal(sum_span(data), 15)


def test_span_write_to() raises:
    check_write_to(Span([1, 2, 3]), expected="[1, 2, 3]", is_repr=False)
    check_write_to(Span(List[Int]()), expected="[]", is_repr=False)
    check_write_to(Span([42]), expected="[42]", is_repr=False)


def test_span_write_repr_to() raises:
    check_write_to(
        Span([1, 2, 3]),
        expected=(
            "Span[mut=False, SIMD[DType.int, 1]]([Int(1), Int(2), Int(3)])"
        ),
        is_repr=True,
    )
    check_write_to(
        Span(List[Int]()),
        expected="Span[mut=False, SIMD[DType.int, 1]]([])",
        is_repr=True,
    )
    check_write_to(
        Span([42]),
        expected="Span[mut=False, SIMD[DType.int, 1]]([Int(42)])",
        is_repr=True,
    )


def test_span_hashable() raises:
    var a = [1, 2, 3]
    var b = [1, 2, 3]
    var c = [3, 2, 1]

    # Same contents should produce same hash.
    assert_equal(hash(Span(a)), hash(Span(b)))

    # Different contents should (almost certainly) produce different hashes.
    assert_true(hash(Span(a)) != hash(Span(c)))

    # Different lengths with shared prefix should produce different hashes
    # (prefix-freedom).
    var d = [1, 2]
    assert_true(hash(Span(a)) != hash(Span(d)))

    # Empty spans should hash equally.
    var empty1 = List[Int]()
    var empty2 = List[Int]()
    assert_equal(hash(Span(empty1)), hash(Span(empty2)))


@fieldwise_init
struct HashableOnly(Deinitable, Hashable, Movable):
    var value: Int

    def __hash__(self, mut hasher: Some[Hasher]):
        self.value.__hash__(hasher)


def test_span_hashable_non_copyable() raises:
    var allocation = alloc[HashableOnly]({length = 2}).into_managed()
    var ptr = allocation.unsafe_ptr()
    ptr.unsafe_write(HashableOnly(1))
    ptr.unsafe_offset(1).unsafe_write(HashableOnly(2))
    var span = Span(unsafe_ptr=ptr, length=2)
    _ = hash(span)
    ptr.unsafe_offset(1).unsafe_deinit_pointee()
    ptr.unsafe_deinit_pointee()


def test_span_with_move_only_type() raises:
    var allocation = alloc[MoveOnly[Int]]({length = 1}).into_managed()
    var ptr = allocation.unsafe_ptr()
    ptr.unsafe_write(MoveOnly(42))
    var span = Span(unsafe_ptr=ptr, length=1)
    assert_equal(span[0].data, 42)
    ptr.unsafe_deinit_pointee()


struct NonMovable:
    var x: Int


def test_span_with_non_movable_type() raises:
    var allocation = alloc[NonMovable]({length = 1}).into_managed()
    var ptr = allocation.unsafe_ptr()
    var _span = Span(unsafe_ptr=ptr, length=0)


def test_span_iter_owned() raises:
    var list = [10, 20, 30]
    var result = List[Int]()
    for elem in Span(list):
        result.append(elem)

    assert_equal(len(result), 3)
    assert_equal(result[0], 10)
    assert_equal(result[1], 20)
    assert_equal(result[2], 30)
    # Original list is still intact (Span doesn't own data).
    assert_equal(len(list), 3)


def test_unsafe_deinit_elements() raises:
    var count = 0
    var array = [
        DelCounter(Pointer(to=count)),
        DelCounter(Pointer(to=count)),
    ]
    Span(array).unsafe_deinit_elements()

    unsafe_forget_deinit(array^)

    # Both elements ran their deinitializer exactly once.
    assert_equal(count, 2)


def test_unsafe_deinit_elements_trivial() raises:
    var count = 0
    var array = [DelCounter[_, trivial_del=True](Pointer(to=count))]

    Span(array).unsafe_deinit_elements()
    assert_equal(count, 0)


def test_unsafe_assume_init() raises:
    var array = Array[MaybeUninit[Int], 3]()
    var uninit = Span(array)
    for i in range(len(uninit)):
        uninit[i].write(i + 1)

    assert_equal(uninit.unsafe_assume_init(), Span([1, 2, 3]))


def test_unsafe_init_with() raises:
    var array = Array[MaybeUninit[Int], 5]()
    var initialized = Span(array).unsafe_init_with(lambda i: i * i)

    assert_equal(initialized, Span([0, 1, 4, 9, 16]))


def test_unsafe_init_with_empty() raises:
    var array = Array[MaybeUninit[Int], 4]()
    var initialized = Span(array)[:0].unsafe_init_with(lambda i: i)

    assert_equal(len(initialized), 0)


def test_unsafe_init_with_raising_closure() raises:
    var storage = Array[Int, 3].uninitialized()
    var squares = Span(storage).unsafe_init_with(lambda (i) raises: i * i)

    assert_equal(squares, Span([0, 1, 4]))


def raise_for_any_index(i: Int) raises -> Int:
    raise "no element at this index"


def test_unsafe_init_with_raising_closure_empty() raises:
    var storage = Array[Int, 2].uninitialized()
    var initialized = Span(storage)[:0].unsafe_init_with(raise_for_any_index)

    assert_equal(len(initialized), 0)


@fieldwise_init
struct InitError(Movable):
    var index: Int


def destroyed_by_init_with(fail_at: Int) raises -> List[Int]:
    var destructor_recorder = List[Int]()
    var ptr = Pointer(to=destructor_recorder).as_imm()

    def init(i: Int) raises InitError {imm} -> DelRecorder[ptr.origin]:
        if i == fail_at:
            raise InitError(i)
        return DelRecorder(i, ptr)

    def forget(var element: MaybeUninit[DelRecorder[ptr.origin]]) {imm}:
        element^.unsafe_forget()

    var storage = Array[DelRecorder[ptr.origin], 4].uninitialized()
    var raised_at = -1
    try:
        _ = Span(storage).unsafe_init_with(init)
    except e:
        raised_at = e.index
    # The error destroyed the elements written before it, so no element
    # holds a value.
    storage^.deinit_with(forget)

    assert_equal(raised_at, fail_at)
    return destructor_recorder^


def test_unsafe_init_with_raises_destroys_written_elements() raises:
    assert_equal(destroyed_by_init_with(fail_at=0), List[Int]())
    assert_equal(destroyed_by_init_with(fail_at=2), [0, 1])
    assert_equal(destroyed_by_init_with(fail_at=3), [0, 1, 2])


def test_unsafe_init_with_raising_closure_non_movable() raises:
    var storage = Array[Pinned, 3].uninitialized()
    var initialized = Span(storage).unsafe_init_with(
        lambda (i) raises: Pinned(i * 10)
    )

    assert_equal(initialized[0].data, 0)
    assert_equal(initialized[1].data, 10)
    assert_equal(initialized[2].data, 20)


def pinned_destroyed_by_init_with(fail_at: Int) raises -> List[Int]:
    var destructor_recorder = List[Int]()
    var ptr = Pointer(to=destructor_recorder).as_imm()

    def init(i: Int) raises InitError {imm} -> PinnedDelRecorder[ptr.origin]:
        if i == fail_at:
            raise InitError(i)
        return PinnedDelRecorder(i, ptr)

    def forget(var element: MaybeUninit[PinnedDelRecorder[ptr.origin]]) {imm}:
        element^.unsafe_forget()

    var storage = Array[PinnedDelRecorder[ptr.origin], 4].uninitialized()
    var raised_at = -1
    try:
        _ = Span(storage).unsafe_init_with(init)
    except e:
        raised_at = e.index
    # The error destroyed the elements written before it, so no element
    # holds a value.
    storage^.deinit_with(forget)

    assert_equal(raised_at, fail_at)
    return destructor_recorder^


def test_unsafe_init_with_raises_destroys_written_non_movable_elements() raises:
    assert_equal(pinned_destroyed_by_init_with(fail_at=0), List[Int]())
    assert_equal(pinned_destroyed_by_init_with(fail_at=2), [0, 1])
    assert_equal(pinned_destroyed_by_init_with(fail_at=3), [0, 1, 2])


def test_unsafe_init_copy_from() raises:
    var source: Array[Int, 3] = [1, 2, 3]
    var array = Array[MaybeUninit[Int], 3]()
    var copied = Span(array).unsafe_init_copy_from(source)

    assert_equal(copied, Span(source))


def test_unsafe_init_copy_from_empty() raises:
    var source: Array[Int, 3] = [1, 2, 3]
    var array = Array[MaybeUninit[Int], 3]()
    var copied = Span(array)[:0].unsafe_init_copy_from(Span(source)[:0])

    assert_equal(len(copied), 0)


def test_unsafe_init_copy_from_non_trivial() raises:
    var source: Array[CopyCounter[Int], 2] = [CopyCounter(1), CopyCounter(2)]
    var uninit = Array[MaybeUninit[CopyCounter[Int]], 2]()
    var copied = Span(uninit).unsafe_init_copy_from(source)

    assert_equal(len(copied), 2)
    assert_equal(copied[0].value, 1)
    assert_equal(copied[1].value, 2)

    # Each element went through `CopyCounter.__init__(copy=)` exactly once.
    assert_equal(copied[0].copy_count, 1)
    assert_equal(copied[1].copy_count, 1)

    # The source is untouched by a copy.
    assert_equal(source[0].copy_count, 0)


def test_unsafe_init_move_from() raises:
    var source: Array[Int, 3] = [1, 2, 3]
    var uninit = Array[MaybeUninit[Int], 3]()
    var moved = Span(uninit).unsafe_init_move_from(source)

    assert_equal(moved, Span([1, 2, 3]))


def test_unsafe_init_move_from_empty() raises:
    var source: Array[Int, 3] = [1, 2, 3]
    var uninit = Array[MaybeUninit[Int], 3]()
    var moved = Span(uninit)[:0].unsafe_init_move_from(Span(source)[:0])

    assert_equal(len(moved), 0)


def test_unsafe_init_move_from_non_trivial() raises:
    var source: Array[MoveCounter[Int], 2] = [MoveCounter(1), MoveCounter(2)]
    var uninit = Array[MaybeUninit[MoveCounter[Int]], 2]()
    var moved = Span(uninit).unsafe_init_move_from(source)

    assert_equal(len(moved), 2)
    assert_equal(moved[0].value, 1)
    assert_equal(moved[1].value, 2)

    # Every element of `source` was moved out of, so its deinitializer must
    # not run over the uninitialized storage left behind.
    unsafe_forget_deinit(source^)


def test_span_niche() raises:
    var list: List = [1, 2, 3]
    comptime SpanType = Span[Int, origin_of(list)]
    assert_equal(SpanType.niche_count(), Int.max)
    assert_equal(size_of[Optional[SpanType]](), size_of[SpanType]())
    check_niches[SpanType]()

    var some = Optional(Span(list))
    assert_true(some)
    assert_equal(some.value()[2], 3)

    var empty = Optional(SpanType())
    assert_true(empty)
    assert_equal(len(empty.value()), 0)

    var none = Optional[SpanType](None)
    assert_false(none)


def test_map_reduce() raises:
    def _count_utf8_continuation_bytes(span: Span[Byte, _]) -> Int:
        return span.map_reduce(
            _is_utf8_continuation_byte,
            lambda mask -> Int: mask.reduce_bit_count(),
        )

    comptime c = UInt8(0b1000_0000)
    comptime b1 = UInt8(0b0100_0000)
    comptime b2 = UInt8(0b1100_0000)
    comptime b3 = UInt8(0b1110_0000)
    comptime b4 = UInt8(0b1111_0000)

    def _test(amnt: Int, items: Span[Byte, _]) raises:
        assert_equal(amnt, _count_utf8_continuation_bytes(items))

    _test(5, Span([c, c, c, c, c]))
    _test(2, Span([b2, c, b2, c, b1]))
    _test(2, Span([b2, c, b1, b2, c]))
    _test(2, Span([b2, c, b2, c, b1]))
    _test(2, Span([b2, c, b1, b2, c]))
    _test(2, Span([b1, b2, c, b2, c]))
    _test(2, Span([b3, c, c, b1, b1]))
    _test(2, Span([b1, b1, b3, c, c]))
    _test(2, Span([b1, b3, c, c, b1]))
    _test(3, Span([b1, b4, c, c, c]))
    _test(3, Span([b4, c, c, c, b1]))
    _test(3, Span([b3, c, c, b2, c]))
    _test(3, Span([b2, c, b3, c, c]))

    var data = Span([1, 2, 3, 4, 5])
    var start = 10
    assert_equal(
        25,
        Int(
            data.map_reduce(
                lambda [w: SIMDLength](value) -> SIMD[DType.int, w]: value,
                lambda value -> Int: value.reduce_add(),
                start=start,
            )
        ),
    )
    assert_equal(
        start,
        Int(
            data[:0].map_reduce(
                lambda [w: SIMDLength](value) -> SIMD[DType.int, w]: value,
                lambda value -> Int: value.reduce_add(),
                start=start,
            )
        ),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
