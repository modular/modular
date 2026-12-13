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
from std.testing import assert_equal


# --- Create a variable with `var` ---


def test_explicit_variable_types() raises:
    var x: Int = 5
    var y: Int = 2
    assert_equal(x / y, 2)


def test_integer_arithmetic() raises:
    var x = 5
    var y = 2
    assert_equal(x / y, 2)
    assert_equal(x // y, 2)


def test_float_arithmetic() raises:
    var x: Float32 = 5.0
    var y: Float32 = 2.0
    assert_equal(x / y, 2.5)
    assert_equal(x // y, 2.0)


def test_integer_literal_as_float() raises:
    var x: Float32 = 1
    assert_equal(x, 1.0)


# --- Create a reference with `ref` ---


def test_copy_and_reference() raises:
    var numbers = [1, 2, 3]
    var num_copy = numbers[1]
    ref num_ref = numbers[1]
    num_ref = 4
    assert_equal(num_copy, 2)
    assert_equal(numbers[1], 4)


# --- Create a compile-time constant with `comptime` ---

comptime the_answer = 42


def test_comptime_constant() raises:
    assert_equal(the_answer, 42)


# --- Convert between numeric types ---


def test_numeric_conversion() raises:
    var x = 5
    var y = 2
    assert_equal(Float64(x) / Float64(y), 2.5)


# --- Compare variable and literal division ---


def test_variable_and_literal_division() raises:
    var x = 5
    var y = 2
    assert_equal(x / y, 2)
    assert_equal(String(5 / 2), "2.5")


# --- Fix the conversion error ---


def test_fixed_conversion() raises:
    var x = 5
    var y = Float64(x) / 2
    assert_equal(y, 2.5)


# --- Choose between a copy and a reference ---


def test_copy_leaves_source_unchanged() raises:
    var numbers = [1, 2, 3]
    var num = numbers[1]
    assert_equal(num, 2)
    num = 4
    assert_equal(num, 4)
    assert_equal(numbers[1], 2)


def main() raises:
    test_explicit_variable_types()
    test_integer_arithmetic()
    test_float_arithmetic()
    test_integer_literal_as_float()
    test_copy_and_reference()
    test_comptime_constant()
    test_numeric_conversion()
    test_variable_and_literal_division()
    test_fixed_conversion()
    test_copy_leaves_source_unchanged()
