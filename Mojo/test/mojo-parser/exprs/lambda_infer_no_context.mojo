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
# RUN: env MOJO_LAMBDA_PARTIAL_PARSING=1 %parse-mojo-isolated %s -split-input-file -verify-diagnostics | FileCheck %s

# A fully typed lambda with no contextual type still constructs a closure.
# Without a contextual type there is no candidate to select, so the lambda is
# emitted where it is written.

# CHECK-LABEL: lit.fn @"bound_to_var()"
# CHECK: %f = lit.var.decl "f" var : !lit.ref<!lit.generator<("x": !Int) -> !alias_Int1>
# CHECK: kgen.create_func_ptr[!lit.generator<("x": !Int) -> !alias_Int1>: @lambda_infer_no_context::@"`lambda_0(::SIMD[DType.int, 1])`0x"]()
# CHECK-LABEL: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x"(%x: !Int) -> !alias_Int1
# CHECK: %0 = kgen.rebind %x : !Int to !alias_Int1
# CHECK: lit.return %0 : !alias_Int1


def bound_to_var():
    var f = lambda (x: Int) -> Int: x


# // -----

# COM: A discarded lambda is still emitted.
# CHECK-LABEL: lit.fn @"bound_to_discard()"
# CHECK-NOT: kgen.create_func_ptr
# CHECK: lit.end_fn
# CHECK-LABEL: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x"(%x: !Int) -> !alias_Int1


def bound_to_discard():
    _ = lambda (x: Int) -> Int: x


# // -----

# CHECK-LABEL: lit.fn @"bare_lambda()"
# CHECK-LABEL: lit.fn @"`lambda_0()`0x"() -> !kgen.none
# CHECK: lit.return %none : !kgen.none


def bare_lambda():
    _ = lambda: None


# // -----

# CHECK: lit.alias.decl *"inc`0x": !lit.generator<<>!kgen.func.literal<:!lit.fn<("x": !Int) -> !alias_Int1> #kgen.func.symbol<@lambda_infer_no_context::@"`lambda_0(::SIMD[DType.int, 1])`0x1">>>
# CHECK-LABEL: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x1"(%x: !Int) -> !alias_Int1

comptime inc = lambda (x: Int) -> Int: x


# // -----

# COM: The struct parameter the body uses becomes a parameter of the lambda.
# CHECK: lit.struct.decl @Grid<cols: !Int>
# CHECK: lit.alias.decl *"to_index`": {{.*}}#kgen.func.symbol<@lambda_infer_no_context::@"`lambda_0(::SIMD[DType.int, 1])`0x"<:!Int cols>>
# CHECK-LABEL: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x"<cols: !Int, +>(%x: !Int) -> !alias_Int1
# CHECK: %0 = kgen.param.constant: !Int = <cols>
# CHECK: lit.call tail @std::@builtin::@stubs::@SIMD::@"__mul__({{.*}}(%x, %0)


struct Grid[cols: Int]:
    comptime to_index = lambda (x: Int) -> Int: x * Self.cols


# // -----

# CHECK-LABEL: lit.fn @"called_directly()"
# CHECK: %[[RES:.*]] = lit.call tail @lambda_infer_no_context::@"`lambda_0(::SIMD[DType.int, 1])`0x"(%0) : !lit.generator<("z": !Int) -> !alias_Int1>
# CHECK: %[[ARG:.*]] = kgen.rebind %[[RES]] : !alias_Int1 to !Int
# CHECK: lit.call tail @lambda_infer_no_context::@"use(::SIMD[DType.int, 1])"(%[[ARG]])
# CHECK-LABEL: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x"(%z: !Int) -> !alias_Int1


def use(x: Int):
    pass


def called_directly():
    use((lambda (z: Int) -> Int: z)(1))


# // -----

# COM: An elided return type is inferred from the body.
# CHECK-LABEL: lit.fn @"elided_return_inferred()"
# CHECK-LABEL: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x"(%x: !Int) -> !Int
# CHECK: %[[SUM:.*]] = lit.call tail @std::@builtin::@stubs::@SIMD::@"__add__({{.*}}(%x, %0)
# CHECK: lit.return %[[SUM]] : !Int


def elided_return_inferred() raises:
    _ = lambda (x: Int) {}: x + 1


# // -----

# COM: An `out` argument names the result slot, which the body initializes.
# CHECK-LABEL: lit.fn @"out_argument()"
# CHECK: kgen.create_func_ptr[!lit.generator<[1]("x": !Int, ?, "y": !lit.ref<!Pinned, mut *[0,0]> byref_result) -> !kgen.none>: @lambda_infer_no_context::@"`lambda_0(::SIMD[DType.int, 1])`0x"]()
# CHECK: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x"[mut *"[[ORIGIN:[^"]*]]"](%x: !Int, ?, %y: !lit.ref<!Pinned, mut *"[[ORIGIN]]"> byref_result) -> !kgen.none
# CHECK-SAME: namedResult = "y"
# CHECK: lit.call tail @lambda_infer_no_context::@Pinned::@"__init__(::SIMD[DType.int, 1])"[mut *"[[ORIGIN]]"](%x, %y)


struct Pinned(not Movable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value


def out_argument():
    var f = lambda (x: Int, out y: Pinned): y.__init__(x)


# // -----

# COM: The body that infers an elided return type transfers a non-trivial
# COM: argument, so origin tracking reads the argument's convention.
# CHECK-LABEL: lit.fn @"elided_return_transfers_arg()"
# CHECK: kgen.create_func_ptr[!lit.generator<[1]("t": !lit.ref<!Tally, mut *[0,0]> owned_in_mem) -> !kgen.none>: @lambda_infer_no_context::@"`lambda_0({{.*}}Tally$)`0x"]()
# CHECK-LABEL: lit.fn @"`lambda_0({{.*}}Tally$)`0x"
# CHECK: lit.call tail @lambda_infer_no_context::@Tally::@"destroy({{.*}}"[{{.*}}](%t)


struct Tally(Movable):
    var x: Int

    def destroy(deinit self):
        pass


def elided_return_transfers_arg():
    var f = lambda (var t: Tally): t^.destroy()


# // -----

# COM: An `abi("C")` lambda has explicit effects, so its signature has no error
# COM: or result slot.
# CHECK-LABEL: lit.fn @"c_abi()"
# CHECK: kgen.create_func_ptr[!lit.generator<("a": !Int) cabi -> !alias_Int1>: @lambda_infer_no_context::@"`lambda_0(::SIMD[DType.int, 1])`0x"]()
# CHECK-LABEL: lit.fn @"`lambda_0(::SIMD[DType.int, 1])`0x"(%a: !Int) cabi -> !alias_Int1


def c_abi():
    var f = lambda (a: Int) abi("C") -> Int: a
