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

from std.testing import assert_equal, assert_true, TestSuite


def add_one_shorthand(x: Int32) abi(.c) -> Int32:
    return x + 1


def add_one_qualified(x: Int32) abi(CallingConvention.c) -> Int32:
    return x + 1


def add_one_string(x: Int32) abi("C") -> Int32:
    return x + 1


def call_c(f: def(Int32) thin abi(.c) -> Int32, x: Int32) -> Int32:
    return f(x)


def test_abi_c_spellings_agree() raises:
    assert_equal(call_c(add_one_shorthand, 41), 42)
    assert_equal(call_c(add_one_qualified, 41), 42)
    assert_equal(call_c(add_one_string, 41), 42)


def test_implicit_string_conversion() raises:
    var c: CallingConvention = "C"
    var mojo: CallingConvention = "Mojo"
    var lower_c: CallingConvention = "c"
    var lower_mojo: CallingConvention = "mojo"
    assert_true(c == CallingConvention.c)
    assert_true(mojo == CallingConvention.mojo)
    assert_true(lower_c == CallingConvention.c)
    assert_true(lower_mojo == CallingConvention.mojo)
    assert_true(c != mojo)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
