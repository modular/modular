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
# RUN: env MOJO_LAMBDA_PARTIAL_PARSING=1 %parse-mojo-isolated %s -verify-diagnostics

# A partially typed lambda must declare its variadic parameters and arguments,
# and their conventions, the same way as the contextual type. Successful
# inference is covered by mojo-parser/exprs/lambda_infer.mojo.


# expected-note @below {{function declared here}}
def take_va_list(f: Some[def(*x: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_plain(f: Some[def(x: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_va_pack_param(f: Some[def[*Ts: AnyType](*x: *Ts) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_va_pack_arg(f: Some[def[*Ts: AnyType](*x: *Ts) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_va_list_conv(f: Some[def(*x: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_typed_va_list_conv(f: Some[def(*x: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_va_pack_conv(f: Some[def[*Ts: AnyType](*x: *Ts) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_var_arg(f: Some[def(var x: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_kwargs_plain(f: Some[def(var **kw: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_kwargs_va(f: Some[def(var **kw: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_va_list_kwargs(f: Some[def(*x: Int) -> Int]):
    pass


# expected-note @below {{function declared here}}
def take_plain_kwargs(f: Some[def(x: Int) -> Int]):
    pass


def test_variadic_kind_mismatch():
    # expected-error @below {{invalid call to 'take_va_list': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, argument 'x' must be variadic}}
    take_va_list(lambda (x): 1)

    # expected-error @below {{invalid call to 'take_plain': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, argument 'x' must not be variadic}}
    take_plain(lambda (*x): 1)

    # expected-error @below {{invalid call to 'take_va_pack_param': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, compile-time parameter 'T' must be variadic}}
    take_va_pack_param(lambda [T](*x): 1)

    # expected-error @below {{invalid call to 'take_va_pack_arg': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, argument 'x' must be a variadic pack}}
    take_va_pack_arg(lambda [*Ts](x): 1)


def test_convention_mismatch():
    # expected-error @below {{invalid call to 'take_va_list_conv': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, argument 'x': expected 'imm' convention, found 'mut'}}
    take_va_list_conv(lambda (mut *x): 1)

    # expected-error @below {{invalid call to 'take_typed_va_list_conv': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, argument 'x': expected 'imm' convention, found 'mut'}}
    take_typed_va_list_conv(lambda (mut *x: Int): 1)

    # expected-error @below {{invalid call to 'take_va_pack_conv': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, argument 'x': expected 'imm' convention, found 'mut'}}
    take_va_pack_conv(lambda [*Ts](mut *x): 1)

    # expected-error @below {{invalid call to 'take_var_arg': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, argument 'x': expected 'var' convention, found 'mut'}}
    take_var_arg(lambda (mut x): x)


def test_kwargs_mismatch():
    # expected-error @below {{invalid call to 'take_kwargs_plain': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, function must take a '**kwargs' argument}}
    take_kwargs_plain(lambda (kw): 1)

    # expected-error @below {{invalid call to 'take_kwargs_va': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, function must take a '**kwargs' argument}}
    take_kwargs_va(lambda (*kw): 1)

    # expected-error @below {{invalid call to 'take_va_list_kwargs': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, function must not take a '**kwargs' argument}}
    take_va_list_kwargs(lambda (var **x): 1)

    # expected-error @below {{invalid call to 'take_plain_kwargs': value passed to 'f' cannot be converted from lambda expression to 'T'}}
    # expected-note @below {{try resolving the overloaded function first, function must not take a '**kwargs' argument}}
    take_plain_kwargs(lambda (var **x): 1)
