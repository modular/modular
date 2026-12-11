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

from std.collections._optional_argument import _OptionalArgument

# The presence of an `_OptionalArgument` value is part of its type, so reading
# a missing value or treating a present value as empty is rejected at compile
# time. Only a `comptime if` on `present` is evidence that a value exists.


def empty_getitem() -> Int:
    var empty = _OptionalArgument[Int, False]()
    # CHECK: [[@LINE+3]]:17: error: invalid call to '__getitem__': violated constraint
    # CHECK: note: constraint declared here evaluated to False, expected 'present':
    # CHECK-SAME: `_OptionalArgument[]` used on an empty `_OptionalArgument`
    return empty[]


def unguarded_getitem(arg: _OptionalArgument[Int, _]) -> Int:
    # CHECK: [[@LINE+2]]:15: error: invalid call to '__getitem__': lacking evidence to prove correctness
    # CHECK: note: constraint declared here needs evidence for 'arg.present'
    return arg[]


def runtime_guarded_getitem(arg: _OptionalArgument[Int, _]) -> Int:
    if arg.present:
        # CHECK: [[@LINE+2]]:19: error: invalid call to '__getitem__': lacking evidence to prove correctness
        # CHECK: note: constraint declared here needs evidence for 'arg.present'
        return arg[]
    return -1


def deinit_assert_empty_on_present():
    var present = _OptionalArgument[Int, True](1)
    # CHECK: [[@LINE+3]]:13: error: invalid call to 'deinit_assert_empty': violated constraint
    # CHECK: note: constraint declared here evaluated to False, expected 'not present':
    # CHECK-SAME: `deinit_assert_empty()` used on a non-empty `_OptionalArgument`
    present^.deinit_assert_empty()


def main():
    _ = empty_getitem()
    _ = unguarded_getitem(None)
    _ = runtime_guarded_getitem(None)
    deinit_assert_empty_on_present()
