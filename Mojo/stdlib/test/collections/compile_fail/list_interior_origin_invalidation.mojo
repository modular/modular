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

# RUN: not %mojo %s 2>&1 | FileCheck %s

# Pointers, element references, and iterators carry the list's interior
# origin. Mutating or reassigning the list invalidates them.


def unsafe_ptr_then_append():
    var appended: List = [1]
    var ptr = appended.unsafe_ptr()
    for i in range(100):
        appended.append(i)
    # CHECK: use of invalidated interior reference 'appended["element"]'
    print(ptr[])


def unsafe_ptr_then_reassign():
    var reassigned: List = [1]
    var ptr = reassigned.unsafe_ptr()
    reassigned = [2, 3]
    # CHECK: use of invalidated interior reference 'reassigned["element"]'
    print(ptr[])


def unsafe_ptr_then_clear():
    var cleared: List = [String("hello")]
    var ptr = cleared.unsafe_ptr()
    cleared.clear()
    # CHECK: use of invalidated interior reference 'cleared["element"]'
    print(ptr[])


def getitem_then_append():
    var values: List = [1]
    ref element = values[0]
    values.append(2)
    # CHECK: use of invalidated interior reference 'values["element"]'
    print(element)


def iterator_then_reassign():
    var values: List = [1]
    var it = values.__iter__()
    values = [2]
    # CHECK: use of invalidated interior reference 'values["element"]'
    for element in it:
        print(element)


def generic_iterator_then_append():
    var values: List = [1]
    var it = iter(values)
    values.append(2)
    # CHECK: use of invalidated interior reference 'values["element"]'
    for element in it:
        print(element)


def reversed_iterator_then_clear():
    var values: List = [1]
    var it = reversed(values)
    values.clear()
    # CHECK: use of invalidated interior reference 'values["element"]'
    for element in it:
        print(element)


def iterator_element_then_append() raises:
    var values: List = [1]
    var it = values.__iter__()
    ref element = it.__next__()
    values.append(2)
    # CHECK: use of invalidated interior reference 'values["element"]'
    print(element)


def comprehension_reassign():
    var values: List[Int] = [1, 2, 3]
    # MOCO-5404: The destination is initialized before the comprehension runs.
    # CHECK: use of invalidated interior reference 'values["element"]'
    values = [value + 1 for value in values]
    print(len(values))


def main() raises:
    unsafe_ptr_then_append()
    unsafe_ptr_then_reassign()
    unsafe_ptr_then_clear()
    getitem_then_append()
    iterator_then_reassign()
    generic_iterator_then_append()
    reversed_iterator_then_clear()
    iterator_element_then_append()
    comprehension_reassign()
