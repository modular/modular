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

from std.testing import TestSuite, assert_equal
from test_utils import MoveOnly


@fieldwise_init
struct NegativeElement(TrivialRegisterPassable, Writable):
    var value: Int


def add_non_negative(acc: Int, x: Int) raises NegativeElement -> Int:
    if x < 0:
        raise NegativeElement(x)
    return acc + x


# Compiles only if a non-raising folder makes `fold` non-raising.
def scaled_sum(nums: List[Int], scale: Int) -> Int:
    return iter(nums).fold(
        0, lambda (acc: Int, x: Int) {scale} -> Int: acc + x * scale
    )


def test_fold_visits_elements_in_order() raises:
    var digits = [1, 2, 3]
    var number = iter(digits).fold(
        0, lambda (acc: Int, x: Int) -> Int: acc * 10 + x
    )
    assert_equal(number, 123)


def test_fold_empty_returns_initial() raises:
    var nums = List[Int]()
    assert_equal(iter(nums).fold(42, Int.__add__), 42)


def test_fold_moves_accumulator_and_elements() raises:
    def push(
        var acc: List[MoveOnly[Int]], var x: MoveOnly[Int]
    ) -> List[MoveOnly[Int]]:
        acc.append(x^)
        return acc^

    var items: List[MoveOnly[Int]] = [MoveOnly(1), MoveOnly(2), MoveOnly(3)]
    var collected = iter(items^).fold(List[MoveOnly[Int]](), push)
    assert_equal(len(collected), 3)


def test_fold_non_raising_folder_does_not_raise() raises:
    var nums: List[Int] = [1, 2, 3]
    assert_equal(scaled_sum(nums, 10), 60)


def test_fold_propagates_typed_error() raises:
    var nums = [1, -2, -3]
    try:
        _ = iter(nums).fold(0, add_non_negative)
    except e:
        assert_equal(e.value, -2)
        return
    raise Error("expected `fold` to raise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
