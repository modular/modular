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
# RUN: env MOJO_LAMBDA_PARTIAL_PARSING=1 %parse-mojo-isolated %s --kgen-print-inline-type-values | FileCheck %s

# A lambda whose signature is only partially typed infers its missing types
# from the contextual type. The closure is emitted only after a candidate is
# selected, so overload resolution does not emit one per candidate.


def take_lambda_param[t: def(Int) thin -> Int]():
    pass


def take_lambda_arg(T: Some[def(Int) -> Int]):
    pass

def take_lambda_va_list(T: Some[def(*x: Int) -> Int]):
    pass


def take_lambda_va_pack(T: Some[def[*Ts: AnyType](*x: *Ts) -> Int]):
    pass


def take_lambda_mut_va_pack(T: Some[def[*Ts: AnyType](mut *x: *Ts) -> Int]):
    pass


def take_lambda_kwargs(T: Some[def(var **kw: Int) -> Int]):
    pass


def take_lambda_pos_kwargs(T: Some[def(x: Int, var **kw: Int) -> Int]):
    pass


def take_lambda_va_pack_kwargs(
    T: Some[def[*Ts: AnyType](*x: *Ts, var **kw: Int) -> Int]
):
    pass


def take_lambda_var_arg(T: Some[def(var x: Int) -> Int]):
    pass


def take_raising_lambda[E: AnyType](f: Some[def(Int) raises E -> Int]):
    pass


# An untyped `*x` is a homogeneous variadic or a pack, depending on the
# contextual type. It takes its element convention from the declaration, and
# an untyped `var **kw` takes its dictionary type from the contextual type.
# CHECK-LABEL: lit.struct.decl @"closure$infer()::`lambda_{{[0-9]+}}::__storage"
# CHECK: lit.fn @"`lambda_{{[0-9]+}}[{{.*}}%x: !lit.ref<!lit.struct<#VariadicPack {{.*}}> imm_mem|pack_vararg, *, %kw: !lit.ref<!lit.struct<#StringDict <:{{.*}} !Int>>, mut {{.*}}> owned_in_mem|kw_vararg) -> !Int
# CHECK-LABEL: lit.struct.decl @"closure$infer()::`lambda_{{[0-9]+}}::__storage"
# CHECK: lit.fn @"`lambda_{{[0-9]+}}[{{.*}}%x: !lit.ref<!lit.struct<#VariadicPack {{.*}}> mut|pack_vararg) -> !Int
# CHECK-LABEL: lit.struct.decl @"closure$infer()::`lambda_{{[0-9]+}}::__storage"
# CHECK: lit.fn @"`lambda_{{[0-9]+}}[{{.*}}%x: !lit.ref<!lit.struct<#VariadicPack {{.*}}> imm_mem|pack_vararg) -> !Int

# A lambda that captures `y` becomes a closure struct that stores `y`. Its body
# adds the argument to the captured value.
# CHECK-LABEL: lit.struct.decl @"closure$infer()::`lambda_{{[0-9]+}}::__storage"
# CHECK: lit.struct.field y : !lit.ref<:meta<!Int> #alias_Int, imm *"y`">
# CHECK: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`"{{.*}}(%0[*""]: {{.*}}, %1[*""]: !Int, |) -> !Int
# CHECK: lit.ref.struct.ger %0[y]
# CHECK: %[[Y:.*]] = lit.ref.load %{{.*}} : <!Int, imm *"y`">
# CHECK: lit.call tail @std::@builtin::@stubs::@SIMD::@"__add__(::SIMD[$0, $1],::SIMD[$0, $1])"{{.*}}(%1, %[[Y]])

# CHECK-LABEL: lit.fn @"infer()"
# CHECK: lit.call tail @lambda_infer::@"take_lambda_param[def(::SIMD[DType.int, 1]) thin -> ::SIMD[DType.int, 1]]()"<:!lit.generator<(!Int, |) -> !alias_Int1> @lambda_infer::@"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`0x">()
# CHECK: %[[CLOSURE:.*]] = lit.var.decl "`lambda_{{[0-9]+}}" var
# CHECK: lit.call @lambda_infer::@"closure$infer()::`lambda_{{[0-9]+}}::__storage"::@"__init__(::SIMD[DType.int, 1]%)"{{.*}}(%{{.*}}, %[[CLOSURE]])
# CHECK: lit.call @lambda_infer::@"take_lambda_arg[

# A lambda matched against `raises E` infers `E`: a bare `raises` throws
# `Error`, and a lambda without `raises` throws `Never`.
# CHECK: lit.call @"inflated$def(::SIMD[DType.int, 1]) raises thin -> ::SIMD[DType.int, 1]|{{.*}}"::@"__init__()"
# CHECK: lit.call @lambda_infer::@"take_raising_lambda[
# CHECK: lit.call @"inflated$def(::SIMD[DType.int, 1]) raises Never thin -> ::SIMD[DType.int, 1]|{{.*}}"::@"__init__()"
# CHECK: lit.call @lambda_infer::@"take_raising_lambda[

# The lambda passed as a thin function parameter captures nothing, so it folds
# to a plain function.
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`0x"(%0[*""]: !Int, |) -> !alias_Int1
# CHECK-NEXT: %[[ONE:.*]] = kgen.param.constant: !Int = <{:scalar<index> 1}>
# CHECK-NEXT: %[[SUM:.*]] = lit.call tail @std::@builtin::@stubs::@SIMD::@"__add__(::SIMD[$0, $1],::SIMD[$0, $1])"{{.*}}(%0, %[[ONE]])
# CHECK-NEXT: %[[RET:.*]] = kgen.rebind %[[SUM]] : !Int to !alias_Int1
# CHECK-NEXT: lit.return %[[RET]] : !alias_Int1

# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}[LITImmOrigin,::Origin[False, $0]](::SIMD[DType.int, 1]*)`
# CHECK-SAME: (%x: !lit.ref<!lit.struct<#VariadicList <{{.*}}:!AnyType !Int, {{.*}}> imm_mem|pos_vararg) -> !Int
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(kw:::SIMD[DType.int, 1]**)`
# CHECK-SAME: (*, %kw: !lit.ref<!lit.struct<#StringDict <:{{.*}} !Int>>, mut {{.*}}> owned_in_mem|kw_vararg) -> !Int
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1],kw:::SIMD[DType.int, 1]**)`
# CHECK-SAME: (%x: !Int, *, %kw: !lit.ref<!lit.struct<#StringDict <:{{.*}} !Int>>, mut {{.*}}> owned_in_mem|kw_vararg) -> !Int
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1]$)`
# CHECK-SAME: (%x: !lit.ref<!Int, mut {{.*}}> owned_in_mem) -> !Int
def infer():
    take_lambda_param[lambda (x): x + 1]()

    var y = 1
    take_lambda_arg(lambda (x): x + y)

    take_lambda_va_list(lambda (*x): 1)
    take_lambda_va_pack(lambda [*Ts](*x): 1)
    take_lambda_mut_va_pack(lambda [*Ts](mut *x): 1)
    take_lambda_kwargs(lambda (var **kw): 1)
    take_lambda_pos_kwargs(lambda (x, var **kw): x)
    take_lambda_va_pack_kwargs(lambda [*Ts](*x, var **kw): 1)
    take_lambda_var_arg(lambda (var x): x)

    take_raising_lambda(lambda (x) raises: x)
    take_raising_lambda(lambda (x): x)
