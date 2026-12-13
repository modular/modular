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

# A `comptime` type alias makes a variable's def/use sites flow through a
# `kgen.rebind`. CheckLifetimes must look through `kgen.rebind` symmetrically
# for both lifetime end markers (already handled) and lifetime start markers,
# otherwise a def that only goes through a rebind gets an unbalanced
# `lit.var.lifetime.end` with no matching `lit.var.lifetime.start`.


struct Inner(Copyable, Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


comptime Aliased = Inner


def use(a: Inner):
    pass


struct RefinedDtor(Movable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value

    def __deinit__(deinit self):
        pass


@fieldwise_init
struct RefinedContainer[n: Int](Movable):
    var field: Int
    var payload: RefinedDtor


# A field access through the selected arm represents a use of the whole
# conditional value. Its destructor must use the tracked root, not the
# rebound field reference.
# CHECK-LABEL: lit.fn @"use_refined_arg
# CHECK: hlcf.comptime.if
# CHECK: kgen.rebind %value
# CHECK: lit.ref.struct.ger
# CHECK: lit.ref.load
# CHECK: lit.call{{.*}}__deinit__{{.*}}(%value)
# CHECK: hlcf.return
def use_refined_arg[n: Int](
    var value: RefinedContainer[n] if n > 0 else RefinedDtor,
) -> Int:
    comptime if n > 0:
        return value.field
    else:
        return 0


# CHECK-LABEL: lit.fn @"use_refined_local
# CHECK: %local = lit.var.decl "local"
# CHECK: hlcf.comptime.if
# CHECK: kgen.rebind %local
# CHECK: lit.ref.struct.ger
# CHECK: lit.ref.load
# CHECK: lit.call{{.*}}__deinit__{{.*}}(%local)
# CHECK: hlcf.return
def use_refined_local[n: Int](
    var value: RefinedContainer[n] if n > 0 else RefinedDtor,
) -> Int:
    var local: RefinedContainer[n] if n > 0 else RefinedDtor = value^
    comptime if n > 0:
        return local.field
    else:
        return 0


# CHECK-LABEL: lit.fn @"use_assert_refined_arg
# CHECK: kgen.rebind %value
# CHECK: lit.ref.struct.ger
# CHECK: lit.ref.load
# CHECK: lit.call{{.*}}__deinit__{{.*}}(%value)
# CHECK: hlcf.return
def use_assert_refined_arg[n: Int](
    var value: RefinedContainer[n] if n > 0 else RefinedDtor,
) -> Int:
    comptime assert n > 0
    return value.field


# CHECK-LABEL: lit.fn @"main()"
def main() raises:
    # CHECK: %v = lit.var.decl "v"

    # The initial def of `v` is rebound from the alias to the concrete type
    # before being passed as the `__init__` call's byref_result argument.
    # CHECK: kgen.rebind %v
    # CHECK-NEXT: lit.var.lifetime.start %v
    var v: Aliased = Inner(0)
    use(v)

    # CHECK: lit.var.lifetime.end %v

    _ = use_refined_arg[1](RefinedContainer[1](7, RefinedDtor(1)))
    _ = use_refined_arg[0](RefinedDtor(2))
    _ = use_refined_local[1](RefinedContainer[1](7, RefinedDtor(3)))
    _ = use_refined_local[0](RefinedDtor(4))
    _ = use_assert_refined_arg[1](RefinedContainer[1](7, RefinedDtor(5)))

    # The reassignment's def goes through a `kgen.rebind` too. This is the
    # start marker that used to be dropped.
    # CHECK: kgen.rebind %v
    # CHECK-NEXT: lit.var.lifetime.start %v
    v = Inner(2)
    use(v)

    # CHECK: lit.var.lifetime.end %v
