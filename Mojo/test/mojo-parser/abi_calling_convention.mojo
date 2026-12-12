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

# RUN: %parse-mojo-isolated %s -verify-diagnostics

# Tests that every spelling of the `abi()` operand gives the same function type.


def takes_c(f: def(Int) thin abi("C") -> Int):
    pass


def takes_c_enum(f: def(Int) thin abi(CallingConvention.c) -> Int):
    pass


def takes_mojo(f: def(Int) thin -> Int):
    pass


def c_shorthand(x: Int) abi(.c) -> Int:
    return x


def c_qualified(x: Int) abi(CallingConvention.c) -> Int:
    return x


comptime c_alias = CallingConvention.c


def c_from_alias(x: Int) abi(c_alias) -> Int:
    return x


comptime c_string = "C"


def c_from_string_alias(x: Int) abi(c_string) -> Int:
    return x


comptime c_lower_string = "c"


def c_from_lower_string_alias(x: Int) abi(c_lower_string) -> Int:
    return x


comptime mojo_lower_string = "mojo"


def mojo_from_lower_string_alias(x: Int) abi(mojo_lower_string) -> Int:
    return x


def mojo_shorthand(x: Int) abi(.mojo) -> Int:
    return x


def mojo_qualified(x: Int) abi(CallingConvention.mojo) -> Int:
    return x


def test_conversions():
    takes_c(c_shorthand)
    takes_c(c_qualified)
    takes_c(c_from_alias)
    takes_c(c_from_string_alias)
    takes_c(c_from_lower_string_alias)
    takes_c_enum(c_shorthand)
    takes_mojo(mojo_shorthand)
    takes_mojo(mojo_qualified)
    takes_mojo(mojo_from_lower_string_alias)


# expected-error @below {{cannot implicitly convert 'StringLiteral["fastcall"]' value to 'CallingConvention'}}
def bad_string(x: Int) abi("fastcall") -> Int:
    return x


# expected-error @below {{'CallingConvention' value has no attribute 'fastcall'}}
def bad_member(x: Int) abi(.fastcall) -> Int:
    return x


# expected-error @below {{cannot implicitly convert 'IntLiteral[1]' value to 'CallingConvention'}}
def bad_type(x: Int) abi(1) -> Int:
    return x


# expected-error @below {{'abi()' operand must fold to a concrete CallingConvention; the calling convention is part of the function type and cannot depend on a parameter}}
def parametric[conv: CallingConvention](x: Int) abi(conv) -> Int:
    return x


# expected-error @below {{'abi("C")' function may not be marked 'raises'; remove 'raises' or use 'abi("Mojo")'}}
def raises_qualified(x: Int) raises abi(CallingConvention.c) -> Int:
    return x
