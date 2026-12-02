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

from std.testing import TestSuite, assert_equal, assert_false
from test_utils import MoveOnly


@fieldwise_init
struct NegativeElement(TrivialRegisterPassable, Writable):
    var value: Int


def add_non_negative(a: Int, b: Int) raises NegativeElement -> Int:
    if b < 0:
        raise NegativeElement(b)
    return a + b


# Compiles only if a non-raising reducer makes `reduce` non-raising.
def offset_sum(nums: List[Int], offset: Int) -> Optional[Int]:
    return iter(nums).reduce(
        lambda (a: Int, b: Int) {offset} -> Int: a + b + offset
    )


def test_reduce_visits_elements_in_order() raises:
    var digits = [1, 2, 3]
    var number = iter(digits).reduce(
        lambda (acc: Int, x: Int) -> Int: acc * 10 + x
    )
    assert_equal(number, Optional(123))


def test_reduce_empty_returns_none() raises:
    var nums = List[Int]()
    assert_false(iter(nums).reduce(Int.__add__))


def test_reduce_single_element_skips_reducer() raises:
    var nums = [7]
    var result = iter(nums).reduce(lambda (a: Int, b: Int) -> Int: -1)
    assert_equal(result, Optional(7))


def test_reduce_move_only_elements() raises:
    def add(var a: MoveOnly[Int], b: MoveOnly[Int]) -> MoveOnly[Int]:
        a.data += b.data
        return a^

    var items: List[MoveOnly[Int]] = [MoveOnly(1), MoveOnly(2), MoveOnly(3)]
    assert_equal(iter(items^).reduce(add), Optional(MoveOnly(6)))


def test_reduce_non_raising_reducer_does_not_raise() raises:
    var nums: List[Int] = [1, 2, 3]
    assert_equal(offset_sum(nums, 100), Optional(206))


def test_reduce_propagates_typed_error() raises:
    var nums = [1, -2, -3]
    try:
        _ = iter(nums).reduce(add_non_negative)
    except e:
        assert_equal(e.value, -2)
        return
    raise Error("expected `reduce` to raise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
