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

from std.logger import Level

from std.testing import assert_equal, assert_false, assert_true
from std.testing import TestSuite
from test_utils import check_write_to

comptime _LEVELS = [
    Level.notset,
    Level.trace,
    Level.debug,
    Level.info,
    Level.warning,
    Level.error,
    Level.critical,
]


def test_level_ordering() raises:
    var levels = materialize[_LEVELS]()
    for i in range(len(levels)):
        for j in range(len(levels)):
            assert_equal(levels[i] < levels[j], i < j)
            assert_equal(levels[i] == levels[j], i == j)


def test_level_comptime_ordering() raises:
    comptime assert Level.debug < Level.info
    comptime assert Level.critical > Level.error
    assert_false(Level.warning < Level.warning)


def test_level_write_to() raises:
    check_write_to(Level.notset, expected="notset", is_repr=False)
    check_write_to(Level.trace, expected="trace", is_repr=False)
    check_write_to(Level.debug, expected="debug", is_repr=False)
    check_write_to(Level.info, expected="info", is_repr=False)
    check_write_to(Level.warning, expected="warning", is_repr=False)
    check_write_to(Level.error, expected="error", is_repr=False)
    check_write_to(Level.critical, expected="critical", is_repr=False)


def test_level_from_str() raises:
    var levels = materialize[_LEVELS]()
    for level in levels:
        assert_true(Level._from_str(String(level)) == level)
    assert_true(Level._from_str("WARNING") == Level.warning)
    assert_true(Level._from_str("bogus") == Level.notset)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
