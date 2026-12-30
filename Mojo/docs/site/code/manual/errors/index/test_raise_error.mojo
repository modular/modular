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

from std.testing import assert_equal, assert_raises, TestSuite

from raise_error import raise_explicit_form, raise_implicit_form, read_file_fn


def test_raise_forms() raises:
    with assert_raises(contains="file not found"):
        raise_explicit_form()
    with assert_raises(contains="file not found"):
        raise_implicit_form()


def test_read_file_fn_success() raises:
    assert_equal(read_file_fn("data.txt"), "contents of data.txt")


def test_read_file_fn_empty_path() raises:
    with assert_raises(contains="path cannot be empty"):
        _ = read_file_fn("")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
