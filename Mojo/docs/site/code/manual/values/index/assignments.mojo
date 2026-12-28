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


def transferable_values() raises:
    # start-transferable-values
    # a function that returns a value
    def get_list() -> List[Int]:
        return [2, 3, 5, 7]

    var list1: List = [1, 2, 3, 4]
    var list2 = get_list()
    # list1 = list2  # error: value cannot be implicitly copied
    # end-transferable-values
    assert_equal(list1, [1, 2, 3, 4])
    assert_equal(list2, [2, 3, 5, 7])


# start-show-copy
def show_copy():
    var list1: List = [1, 2, 3]
    var list2 = list1.copy()  # explicit copy
    list2.append(4)
    print(list1)  # [1, 2, 3]
    print(list2)  # [1, 2, 3, 4]

    var x = 10
    var y = x  # implicit copy
    print(x, y)  # 10 10 -- both x and y are still initialized
    # end-show-copy


def deep_copy_is_independent() raises:
    var list1: List = [1, 2, 3]
    var list2 = list1.copy()
    list2.append(4)
    assert_equal(list1, [1, 2, 3])
    assert_equal(list2, [1, 2, 3, 4])


# start-show-transfer
def show_transfer():
    var list: List = [1, 2, 3]
    var list2 = list^
    print(list2)  # [1, 2, 3]
    # print(list)  # error: use of uninitialized value 'list'
    # end-show-transfer


# The assertions the doc blocks above leave implicit: `y` is a copy, so `x`
# survives it, and the transfer leaves `list2` holding the original value.
def check_outputs() raises:
    var x = 10
    var y = x
    assert_equal(x, 10)
    assert_equal(y, 10)

    var list: List = [1, 2, 3]
    var list2 = list^
    assert_equal(list2, [1, 2, 3])


def main() raises:
    transferable_values()
    show_copy()
    deep_copy_is_independent()
    show_transfer()
    check_outputs()
