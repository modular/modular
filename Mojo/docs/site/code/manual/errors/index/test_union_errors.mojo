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

from union_errors import FileError, open_file


def test_open_file_success() raises:
    assert_equal(open_file("/data"), "Contents of /data")


def test_not_found_error() raises:
    with assert_raises(contains="file not found"):
        _ = open_file("")


def test_permission_denied_error() raises:
    with assert_raises(contains="permission denied"):
        _ = open_file("/secret")


def test_not_found_payload() raises:
    var path = String("unset")
    try:
        _ = open_file("")
    except as e:
        if case .not_found(err) = e:
            path = err.path
    assert_equal(path, "")


def test_permission_denied_payload() raises:
    var path = String("")
    var role = String("")
    try:
        _ = open_file("/secret")
    except as e:
        match e:
            case .not_found(_):
                pass
            case .permission_denied(err):
                path = err.path
                role = err.required_role
    assert_equal(path, "/secret")
    assert_equal(role, "admin")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
