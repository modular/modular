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


def infer_result[T: AnyType](f: Some[def() -> T]):
    pass


def infer_raising_result[T: AnyType, E: AnyType](f: Some[def() raises E -> T]):
    pass


def make_string() raises Int -> String:
    return ""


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

# `T` is unresolved, so the contextual type cannot give the lambda its result
# type. The lambda takes `Int` from its body, which infers `T`.
# CHECK: lit.call @lambda_infer::@"infer_result[{{.*}}]<:!AnyType !Int,

# The body also gives the lambda its error type, which infers `E`: a call to
# `make_string` throws `Int`, and a body that does not raise throws `Never`.
# CHECK: lit.call @lambda_infer::@"infer_raising_result[{{.*}}]<:!AnyType !String, :!AnyType !Int,
# CHECK: lit.call @lambda_infer::@"infer_raising_result[{{.*}}]<:!AnyType !Int, :!AnyType [{{.*}}, !kgen.never],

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
# CHECK-SAME: (%x: !Int owned) -> !Int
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

    infer_result(lambda: 1)
    infer_raising_result(lambda: make_string())
    infer_raising_result(lambda: 1)


# Lambda uses reduced from the standard library.

# COM: An argument written without a convention matches a `var` argument in the
# COM: contextual type (`Optional.map`).


def take[To: Movable, //, F: def(var String) -> To](f: F) -> Int:
    return 0


def convention_from_context():
    _ = take(lambda (s: String) -> String: s)


# COM: A lambda passed as a parameter whose type uses a parameter inferred from a
# COM: later argument.


def apply[T: Copyable, //, f: def(T) thin -> Int](x: T) -> Int:
    return f(x)


def param_inferred_from_argument():
    _ = apply[lambda (v: Int) -> Int: v](1)


# COM: As above, where an origin parameter is inferred only from a lambda's
# COM: result type (`_to_string_list`).


def apply_spans[
    origin: ImmOrigin,
    T: Copyable,
    //,
    len_fn: def(T) thin -> Int,
    span_fn: def(T) thin -> StringSpan[origin],
](items: List[T]) -> Int:
    return 0


def origin_inferred_from_lambda[
    origin: ImmOrigin
](items: List[StringSpan[origin]],):
    _ = apply_spans[
        lambda (v: StringSpan[origin]) -> Int: 0,
        lambda (v: StringSpan[origin]) -> StringSpan[origin]: v,
    ](items)


# COM: A lambda as the default value of an argument whose type is an inferred
# COM: parameter (`Span.map_reduce`).


def reduce[
    F: def(Int, Int) -> Int, //
](x: Int, f: F = lambda (a, b): a + b) -> Int:
    return f(x, x)


def default_argument():
    _ = reduce(1)


# COM: An untyped argument with a result type that names an enclosing origin.
def apply_span[o: ImmOrigin, //, f: def(StringSpan[o]) thin -> StringSpan[o]]():
    pass


def untyped_arg_with_origin_result[origin: ImmOrigin]():
    apply_span[lambda (v) -> StringSpan[origin]: v]()


# COM: Unparenthesized arguments end at `->` or `{`, with or without a trailing
# COM: comma.
def bare_args_before_result_or_captures():
    take_lambda_arg(lambda x -> Int: x)
    take_lambda_arg(lambda x, -> Int: x)
    take_lambda_arg(lambda x {}: x)
    take_lambda_arg(lambda x, {}: x)
    _ = reduce(1, lambda a, b, -> Int: a + b)


# COM: The lambdas above are emitted after every function, in source order.

# COM: A fully typed lambda keeps its own signature, here an `imm` argument,
# COM: and converts to the `var` argument of the contextual type.
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::String)`
# CHECK-SAME: %s: !lit.ref<!String, imm {{.*}}> imm_mem, ?, %__result__: !lit.ref<!String, {{.*}}> byref_result) -> !kgen.none

# COM: Fully typed lambdas passed as parameters keep their own signatures.
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`
# CHECK-SAME: (%v: !Int) -> !alias_Int1

# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::StringSpan[origin._mlir_origin`, origin])`
# CHECK-SAME: (%v: !lit.struct<#StringSpan {{.*}}) -> !alias_Int1
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::StringSpan[origin._mlir_origin`, origin])`
# CHECK-SAME: (%v: !lit.struct<#StringSpan {{.*}}) -> !lit.struct<#StringSpan

# COM: The untyped default takes its argument and result types from `F`.
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1],::SIMD[DType.int, 1])`
# CHECK-SAME: !Int, {{.*}}!Int, |) -> !Int

# COM: The untyped argument takes its type from the contextual type.
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::StringSpan[origin._mlir_origin`, origin])`
# CHECK-SAME: (%0[*""]: !lit.struct<#StringSpan {{.*}}, |) -> !lit.struct<#StringSpan

# COM: Each unparenthesized form takes its argument types from the contextual
# COM: type.
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`
# CHECK-SAME: (%0[*""]: !Int, |) -> !Int
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`
# CHECK-SAME: (%0[*""]: !Int, |) -> !Int
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`
# CHECK-SAME: (%0[*""]: !Int, |) -> !Int
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1])`
# CHECK-SAME: (%0[*""]: !Int, |) -> !Int
# CHECK-LABEL: lit.fn @"`lambda_{{[0-9]+}}(::SIMD[DType.int, 1],::SIMD[DType.int, 1])`
# CHECK-SAME: (%0[*""]: !Int, %1[*""]: !Int, |) -> !Int
