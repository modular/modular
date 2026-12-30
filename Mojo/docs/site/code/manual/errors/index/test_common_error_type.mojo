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
from std.reflection import reflect
from std.testing import assert_equal, assert_true, TestSuite

from common_error_type import raises_a, raises_b, raises_c


def test_common_error_type_is_b() raises:
    var type_name = String()
    try:
        raises_a()
        raises_b()
        raises_c()
    except as e:
        type_name = String(reflect[type_of(e)].name())
        _ = e  # suppress unused variable warning
    assert_true(
        type_name.endswith(".B"), String(t"expected B, got {type_name}")
    )


def test_common_error_type_message() raises:
    var message = String()
    try:
        raises_a()
        raises_b()
        raises_c()
    except as e:
        message = String(e)
    assert_equal(message, "B(msg=converted from C: raises_c failed.)")


def test_mixed_merges_to_error() raises:
    var type_name = String()
    var message = String()
    try:
        raises_a()
        raises_c()
    except as e:
        type_name = String(reflect[type_of(e)].name())
        message = String(e)
    assert_equal(type_name, "std.builtin.error.Error")
    assert_equal(message, "C(msg=raises_c failed.)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
