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
# Known bug: a StringLiteral or String passed to external_call where C expects
# const char* is passed as the 24-byte string struct (indirect on arm64, byval
# on x86-64), not as the string data pointer.
#
# XFAIL: *
# RUN: %mojo %s | FileCheck %s
#
# TODO: Remove XFAIL when fixed in MOCO-3375.

from std.ffi import external_call


def test_string_literal():
    # StringLiteral is always null-terminated; its data pointer is a valid const char*.
    var n = external_call["strlen", Int]("hello")
    print("string_literal:", n)


# CHECK: string_literal: 5


def test_string_literal_empty():
    var n = external_call["strlen", Int]("")
    print("string_literal_empty:", n)


# CHECK: string_literal_empty: 0


def test_string():
    # String constructed from a literal has _flag_has_nul_terminator set.
    var s = String("hello")
    var n = external_call["strlen", Int](s)
    print("string:", n)


# CHECK: string: 5


def test_string_empty():
    var s = String("")
    var n = external_call["strlen", Int](s)
    print("string_empty:", n)


# CHECK: string_empty: 0


def main():
    test_string_literal()
    test_string_literal_empty()
    test_string()
    test_string_empty()
