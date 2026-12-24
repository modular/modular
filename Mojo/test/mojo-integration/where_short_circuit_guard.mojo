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

# Short-circuit guards must prevent invalid downcasts and division by zero in
# `where` clauses, aliases, and conditional conformances.
# RUN: %mojo %s | FileCheck %s

from std.builtin.rebind import downcast


struct NotMovable(not Movable):
    pass


def guarded_downcast[
    T: AnyType
]() where (
    not conforms_to(T, Movable)
    or downcast[T, Movable].__unsafe_is_trivially_movable
):
    print("guarded_downcast")


def forwards_downcast[
    T: AnyType
]() where (
    not conforms_to(T, Movable)
    or downcast[T, Movable].__unsafe_is_trivially_movable
):
    guarded_downcast[T]()


comptime old_style[T: AnyType]: Bool = conforms_to(T, Movable) and (
    downcast[T, Movable].__unsafe_is_trivially_movable
)


def use_alias[T: AnyType]():
    print(old_style[T])


struct Box[T: AnyType](
    Copyable where (
        not conforms_to(T, Movable)
        or downcast[T, Movable].__unsafe_is_trivially_movable
    )
):
    pass


def needs_copyable[T: Copyable]():
    print("copyable")


def guarded_division[d: Int, m: Int]() where d == 0 or 12 // d == m:
    print("guarded_division")


def forwards_division[d: Int, m: Int]() where d == 0 or 12 // d == m:
    guarded_division[d, m]()


def main():
    # CHECK: guarded_downcast
    guarded_downcast[NotMovable]()
    # CHECK: guarded_downcast
    forwards_downcast[NotMovable]()
    # CHECK: guarded_division
    guarded_division[0, 5]()
    # CHECK: guarded_division
    forwards_division[0, 5]()
    # CHECK: False
    use_alias[NotMovable]()
    # CHECK: copyable
    needs_copyable[Box[NotMovable]]()
