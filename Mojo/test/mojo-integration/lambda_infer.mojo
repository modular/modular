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
# RUN: env MOJO_LAMBDA_PARTIAL_PARSING=1 %mojo %s | FileCheck %s

# A lambda whose signature is only partially typed takes its missing types and
# conventions from the contextual type, and then runs like any other lambda.
# Type inference is covered by mojo-parser/exprs/lambda_infer.mojo.


def call_param[f: def(Int) thin -> Int]() -> Int:
    return f(1)


def call_arg(f: Some[def(Int) -> Int]) -> Int:
    return f(1)


def call_var_arg(f: Some[def(var x: Int) -> Int]) -> Int:
    return f(21)


def call_va_list(f: Some[def(*x: Int) -> Int]) -> Int:
    return f(1, 2, 3)


def call_va_pack(f: Some[def[*Ts: AnyType](*x: *Ts) -> Int]) -> Int:
    return f(1, "a", 2.0)


def call_mut_va_pack(f: Some[def[*Ts: AnyType](mut *x: *Ts) -> Int]) -> Int:
    var a = 1
    var b = String("b")
    return f(a, b)


def call_kwargs(f: Some[def(var **kw: Int) -> Int]) -> Int:
    return f(a=1, b=2)


def call_pos_kwargs(f: Some[def(x: Int, var **kw: Int) -> Int]) -> Int:
    return f(10, a=2)


def call_va_pack_kwargs(
    f: Some[def[*Ts: AnyType](*x: *Ts, var **kw: Int) -> Int]
) -> Int:
    return f(1, "a", k=3)


def main():
    # CHECK: 2
    print(call_param[lambda (x): x + 1]())

    # A capturing lambda becomes a closure that stores `y`.
    var y = 10
    # CHECK: 11
    print(call_arg(lambda (x): x + y))

    # CHECK: 42
    print(call_var_arg(lambda (var x): x * 2))

    # An untyped `*x` is a homogeneous variadic or a pack, depending on the
    # contextual type.
    # CHECK: 4
    print(call_va_list(lambda (*x): x[0] + x[2]))
    # CHECK: 3
    print(call_va_pack(lambda [*Ts](*x): len(x)))
    # CHECK: 2
    print(call_mut_va_pack(lambda [*Ts](mut *x): len(x)))

    # An untyped `var **kw` takes its dictionary type from the contextual type.
    # CHECK: 2
    print(call_kwargs(lambda (var **kw): len(kw)))
    # CHECK: 11
    print(call_pos_kwargs(lambda (x, var **kw): x + len(kw)))
    # CHECK: 3
    print(call_va_pack_kwargs(lambda [*Ts](*x, var **kw): len(x) + len(kw)))
