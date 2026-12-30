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

# Checks:
# 1. Borrowed and guarded union payloads cannot move into `var` bindings.
# 2. Aggregates with a custom deinitializer must stay intact.


struct MoveOnly(Movable):
    pass


union MovePayload(Movable):
    case value(MoveOnly)


def borrowed_payload(u: MovePayload):
    match u:
        # CHECK: error: value of type 'MoveOnly' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'
        # CHECK-NEXT: case .value(var value):
        case .value(var value):
            _ = value^


union TwoMoveOnly(Movable):
    case two(MoveOnly, MoveOnly)


def guarded_moveonly_payload(var u: TwoMoveOnly, should_take: Bool):
    match u^:
        # CHECK: error: value of type 'MoveOnly' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'
        # CHECK-NEXT: case .two(var a, var b) if should_take:
        case .two(var a, var b) if should_take:
            _ = a^
            _ = b^
        case _:
            pass


union CustomUnion(Movable):
    case value(MoveOnly)

    def __deinit__(deinit self):
        pass


def custom_union(var u: CustomUnion):
    match u^:
        # CHECK: error: value of type 'MoveOnly' cannot be implicitly copied
        # CHECK-NEXT: case .value(var element):
        case .value(var element):
            _ = element^


@fieldwise_init
struct CustomStruct(Movable):
    var value: MoveOnly

    def __deinit__(deinit self):
        pass


def custom_struct(var s: CustomStruct):
    match s^:
        # CHECK: error: value of type 'MoveOnly' cannot be implicitly copied
        # CHECK-NEXT: case CustomStruct(value=var element):
        case CustomStruct(value=var element):
            _ = element^


def main():
    pass
