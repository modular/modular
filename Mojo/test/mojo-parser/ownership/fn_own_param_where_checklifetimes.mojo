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

# RUN: %parse-mojo-isolated %s --mlir-print-debuginfo -o %t.mlir
# RUN: kgen-opt %t.mlir -lower-semantic-cf -check-lifetimes -verify-parameters -verify-diagnostics | FileCheck %s

# A function's own trailing where-clause about an associated type of its own
# generic parameter must be a known assumption when reasoning about values of
# that associated type in the function's body. This previously failed because
# the function's own body constraints reference its own parameters by index,
# while types elsewhere in the body reference them by name.

trait MyIterator(Deinitable):
    comptime Element: Movable

    def next(mut self) -> Self.Element:
        ...


# CHECK-LABEL: lit.fn @"take_and_peek
# CHECK: lit.var.decl "x" var
# CHECK: lit.call{{.*}}"next
# CHECK: get_witness<:!AnyType_Movable #kgen.get_witness<{{.*}}"Element">, @std::@builtin::@stubs::@Deinitable, "__deinit__
def take_and_peek[Iter: MyIterator](var it: Iter) where conforms_to(
    Iter.Element, Deinitable
):
    var x = it.next()
    _ = x


# MOCO-5725: The arms of a `comptime if` are assumptions when CheckLifetimes
# decides whether a destructor is trivial. Only the arm that proves the
# destructor trivial skips the call; the else arm and the code after the
# `comptime if` do not get that assumption.

# CHECK-LABEL: lit.fn @"store
# CHECK: hlcf.comptime.if {{.*}}"__unsafe_is_trivially_deinitable"
# CHECK-NOT: "__deinit__
# CHECK: Copyable, "__init__(copy:$0)"
# CHECK: } else {
# CHECK: Deinitable, "__deinit__
# CHECK: Copyable, "__init__(copy:$0)"
# CHECK: }
# CHECK: Deinitable, "__deinit__
# CHECK: Copyable, "__init__(copy:$0)"
def store[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o], value: T
):
    comptime if T.__unsafe_is_trivially_deinitable:
        p[] = value
    else:
        p[] = value
    p[] = value


# Each elif arm assumes that the earlier arms' conditions are false.
# CHECK-LABEL: lit.fn @"store_elif
# CHECK: hlcf.comptime.if
# CHECK: Deinitable, "__deinit__
# CHECK: Copyable, "__init__(copy:$0)"
# CHECK: } elif {{.*}} {
# CHECK-NOT: "__deinit__
# CHECK: lit.memcpy
# CHECK: } else {
def store_elif[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o], value: T
):
    comptime if not T.__unsafe_is_trivially_deinitable:
        p[] = value
    elif T.__unsafe_is_trivially_copyable:
        p[] = value
