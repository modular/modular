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

from std.testing import assert_equal


# start-immutable-reference
def callee(list_view: List[Int]):
    print(list_view)
    # list_view.append(0)  # error: invalid use of mutating method ...


def caller():
    var list: List = [1, 2, 3]
    callee(list)
    # end-immutable-reference


# start-mutable-reference
def add_one(mut values: List[Int]):
    for i in range(len(values)):
        values[i] += 1


def call_add_one():
    var list: List = [1, 2, 3]
    add_one(list)
    print(list)  # [2, 3, 4]
    # end-mutable-reference


# start-shift-right
def shift_right(mut dst: List[Int], src: List[Int]):
    for i in range(len(src) - 1):
        dst[i + 1] = src[i]
        # end-shift-right


# start-two-lists
def two_lists():
    var values: List = [1, 2, 3, 4]
    var shifted: List = [0, 0, 0, 0]
    shift_right(shifted, values)
    print(shifted)  # [0, 1, 2, 3]
    # end-two-lists


# start-in-place-copy
def in_place_copy():
    var values: List = [1, 2, 3, 4]
    shift_right(values, values.copy())
    print(values)  # [1, 1, 2, 3]
    # end-in-place-copy


# start-clamp
def clamp(mut values: List[Int], lower_bound: Int):
    for i in range(len(values)):
        values[i] = max(values[i], lower_bound)


def call_clamp():
    var values: List = [2, 3, 0, 1, 4]
    clamp(values, values[0])
    print(values)  # [2, 3, 2, 2, 4]
    # end-clamp


def check_outputs() raises:
    var view_list: List = [1, 2, 3]
    callee(view_list)
    assert_equal(view_list, [1, 2, 3])

    var list: List = [1, 2, 3]
    add_one(list)
    assert_equal(list, [2, 3, 4])

    var shift_values: List = [1, 2, 3, 4]
    var shifted: List = [0, 0, 0, 0]
    shift_right(shifted, shift_values)
    assert_equal(shifted, [0, 1, 2, 3])

    shift_right(shift_values, shift_values.copy())
    assert_equal(shift_values, [1, 1, 2, 3])

    var values: List = [2, 3, 0, 1, 4]
    clamp(values, values[0])
    assert_equal(values, [2, 3, 2, 2, 4])


# The result the doc attributes to the rejected `shift_right(values, values)`
# call (and to the equivalent Python code): the first write copies element 0
# into slot 1, and every later iteration copies that same value forward again.
def aliased_result() raises:
    var values: List = [1, 2, 3, 4]
    for i in range(len(values) - 1):
        values[i + 1] = values[i]
    assert_equal(values, [1, 1, 1, 1])


def main() raises:
    caller()
    call_add_one()
    two_lists()
    in_place_copy()
    call_clamp()
    check_outputs()
    aliased_result()
