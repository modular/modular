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

from std.collections import OptionalReg

# A reference vended by an `Optional` carries an interior origin, so
# reassigning the `Optional` or calling a `mut self` method on it invalidates
# the reference at compile time. The same holds for pattern bindings on
# `Optional`, `OptionalReg` and `__union` payloads.


def value_then_reassign():
    var reassigned: Optional[Int] = 5
    ref i = reassigned.value()
    reassigned = None
    # CHECK: use of invalidated interior reference 'reassigned["value"]'
    print(i)


def getitem_then_reassign() raises:
    var replaced = Optional(String("hello"))
    ref s = replaced[]
    replaced = String("goodbye")
    # CHECK: use of invalidated interior reference 'replaced["value"]'
    print(s)


def unsafe_value_then_take():
    var taken = Optional(String("hello"))
    ref s = taken.unsafe_value()
    var owned = taken.take()
    # CHECK: use of invalidated interior reference 'taken["value"]'
    print(s, owned)


def unchecked_value_then_reassign():
    var opt: Optional[Int] = 5
    ref payload = opt._unsafe_unchecked_value()
    opt = None
    # CHECK: use of invalidated interior reference 'opt["value"]'
    print(payload)


def match_then_reassign():
    var opt: Optional[Int] = 5
    match opt:
        case .some(ref payload):
            payload += 1
            opt = None
            # CHECK: use of invalidated interior reference 'opt["value"]'
            print(payload)
        case _:
            pass


def if_case_then_reassign():
    var opt: Optional[Int] = 5
    if case .some(ref payload) = opt:
        opt = None
        # CHECK: use of invalidated interior reference 'opt["value"]'
        print(payload)


def guard_case_then_reassign():
    var opt: Optional[Int] = 5
    guard case .some(payload) = opt else:
        return
    opt = None
    # CHECK: use of invalidated interior reference 'opt["value"]'
    print(payload)


def optional_reg_if_case_then_reassign():
    var opt = OptionalReg[Int](5)
    if case .some(ref payload) = opt:
        opt = None
        # CHECK: use of invalidated interior reference 'opt["value"]'
        print(payload)


__union E:
    case text(String)
    case list(List[Int])


def enum_match_then_reassign():
    var subject = E.list(List[Int]([1, 2]))
    match subject:
        case .list(ref payload):
            payload.append(42)
            subject = E.text("replacement")
            # CHECK: use of invalidated interior reference 'subject["untagged_union"]'
            print(len(payload))
        case _:
            pass


def enum_if_case_then_reassign():
    var subject = E.list(List[Int]([1, 2]))
    if case .list(ref payload) = subject:
        subject = E.text("replacement")
        # CHECK: use of invalidated interior reference 'subject["untagged_union"]'
        print(len(payload))


def union_guard_case_then_reassign():
    var subject = E.list(List[Int]([1, 2]))
    guard case .list(payload) = subject else:
        return
    subject = E.text("replacement")
    # CHECK: use of invalidated interior reference 'subject["untagged_union"]'
    print(len(payload))


def main() raises:
    value_then_reassign()
    getitem_then_reassign()
    unsafe_value_then_take()
    unchecked_value_then_reassign()
    match_then_reassign()
    if_case_then_reassign()
    guard_case_then_reassign()
    optional_reg_if_case_then_reassign()
    enum_match_then_reassign()
    enum_if_case_then_reassign()
    union_guard_case_then_reassign()
