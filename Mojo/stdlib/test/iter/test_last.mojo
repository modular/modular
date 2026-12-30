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
from test_utils import DelRecorder


def test_last_basic() raises:
    var nums = [10, 20, 30, 40]
    assert_equal(iter(nums).last(), 40)


def test_last_single_element() raises:
    var nums = [7]
    assert_equal(iter(nums).last(), 7)


def test_last_empty() raises:
    var nums = List[Int]()
    assert_false(iter(nums).last())


def test_last_partially_consumed() raises:
    var nums = [1, 2, 3]
    var it = iter(nums)
    _ = next(it)
    _ = next(it)
    assert_equal(it^.last(), 3)


def test_last_exhausted() raises:
    var nums = [1, 2]
    var it = iter(nums)
    _ = next(it)
    _ = next(it)
    assert_false(it^.last())


def test_last_owned() raises:
    var words: List[String] = ["a", "b", "c"]
    assert_equal(iter(words^).last(), String("c"))


def test_last_of_filtered_iterator() raises:
    var nums = [1, 2, 3, 4, 5]
    var evens = filter(nums, lambda (x: Int) -> Bool: x % 2 == 0)
    assert_equal(evens^.last(), 4)


def test_last_destroys_earlier_elements_in_order() raises:
    var destructor_recorder = List[Int]()
    var ptr = Pointer(to=destructor_recorder).as_imm()
    var items = List[DelRecorder[ptr.origin]]()
    for i in range(3):
        items.append(DelRecorder(i, ptr))

    var result = iter(items^).last()
    assert_equal(destructor_recorder, [0, 1])
    guard case .some(last) = result else:
        raise Error("expected the last element")
    assert_equal(last.value, 2)


@fieldwise_init
struct KnownLastIter(Copyable, Iterator):
    """Yields nothing, but reports a fixed last element through `last()`."""

    comptime Element = Int
    var _last: Int

    def __next__(mut self) raises StopIteration -> Int:
        raise StopIteration()

    def last(var self) -> Optional[Int]:
        return self._last


def test_last_can_be_overridden() raises:
    # The default implementation would walk the iterator and return `None`.
    assert_equal(KnownLastIter(42).last(), 42)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
