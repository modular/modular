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
from std.reflection import reflect
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def same_type[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


def add(left: Int, right: Int) -> Int:
    return left + right


def scale(n: Int, factor: Int = 2) -> Int:
    return n * factor


def countdown(n: Int) -> Optional[Int]:
    if n <= 0:
        return None
    return n - 1


def step_down(mut number: Int) -> Bool:
    if number == 0:
        return False
    number -= 1
    return True


def subtract(x: Int, y: Int = 1) -> Int:
    return x - y


def subtract(left: UInt8, right: UInt8) -> UInt8:
    return left - right


def subtract_or_raise(left: UInt8, right: UInt8) raises Error -> UInt8:
    if left < right:
        raise Error("result is negative")
    return left - right


def filled[size: Int](value: Int) -> Array[Int, size]:
    return Array[Int, size](fill=value)


def is_empty[T: Sized](value: T) -> Bool:
    return len(value) == 0


# --- Define a function with typed arguments ---


def test_add() raises:
    assert_equal(add(2, 3), 5)


# --- Add argument defaults and pass values by keyword ---


def test_default_and_keyword_arguments() raises:
    assert_equal(scale(5), 10)
    assert_equal(scale(5, factor=3), 15)
    assert_equal(scale(factor=4, n=5), 20)


# --- Return `None` with `Optional` ---


def test_countdown_returns_optional() raises:
    assert_true(same_type[type_of(countdown(3)), Optional[Int]]())
    assert_false(Bool(countdown(0)))
    assert_equal(countdown(3).value(), 2)


def test_walrus_loop() raises:
    var visited = List[Int]()
    var n = 3
    var remaining: Optional[Int]
    while remaining := countdown(n):
        n = remaining.value()
        visited.append(n)
    assert_equal(visited, [2, 1, 0])
    assert_false(Bool(remaining))


def test_optional_truthiness() raises:
    var zero: Optional[Int] = 0
    assert_true(Bool(zero))
    assert_true(same_type[type_of(zero.value()), Int]())
    assert_equal(zero.value(), 0)
    var empty: Optional[Int] = None
    assert_false(Bool(empty))


# --- Make an argument mutable with `mut` ---


def test_step_down_mut() raises:
    var visited = List[Int]()
    var n = 3
    while step_down(n):
        visited.append(n)
    assert_equal(visited, [2, 1, 0])
    assert_equal(n, 0)
    assert_false(step_down(n))
    assert_equal(n, 0)


# --- Parameterize a function ---


def test_filled_array() raises:
    assert_equal(filled[4](7), [7, 7, 7, 7])
    comptime size = 4
    assert_equal(filled[size](7), [7, 7, 7, 7])


def test_is_empty() raises:
    var empty: List[Int] = []
    var nums = [1, 2, 3]
    assert_true(is_empty(empty))
    assert_false(is_empty(nums))
    assert_true(same_type[type_of(nums), Array[Int, 3]]())


# --- Predict the output of the function calls ---


def test_predict_the_output_of_the_function_calls() raises:
    assert_equal(subtract(y=5, x=3), -2)
    assert_equal(subtract(3), 2)


# --- Fix the problem with the walrus operator ---


def test_fix_the_walrus_operator() raises:
    var n = 3
    var remaining: Optional[Int]
    while remaining := countdown(n):
        n = remaining.value()
    assert_equal(n, 0)


# --- Fix the problem with the arguments ---


def test_fix_the_argument_order() raises:
    var a: UInt8 = 10
    var b: UInt8 = 3
    assert_equal(subtract(b, a), 249)
    assert_equal(subtract(a, b), 7)
    assert_equal(subtract(left=a, right=b), 7)


def test_subtract_or_raise() raises:
    var a: UInt8 = 10
    var b: UInt8 = 3
    assert_equal(subtract_or_raise(a, b), 7)
    with assert_raises(contains="result is negative"):
        _ = subtract_or_raise(b, a)


# --- Fix the problem with the `Optional` access ---


def test_fix_the_optional_access() raises:
    var remaining = countdown(0)
    assert_false(Bool(remaining))
    var message: String = "done"
    if remaining:
        message = String(remaining.value())
    assert_equal(message, "done")


def main() raises:
    test_add()
    test_default_and_keyword_arguments()
    test_countdown_returns_optional()
    test_walrus_loop()
    test_optional_truthiness()
    test_step_down_mut()
    test_filled_array()
    test_is_empty()
    test_predict_the_output_of_the_function_calls()
    test_fix_the_walrus_operator()
    test_fix_the_argument_order()
    test_subtract_or_raise()
    test_fix_the_optional_access()
