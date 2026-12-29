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

# `std.pathlib` is the deprecated alias of `std.path`. The names must stay the
# same declarations, so that values pass between old and new callers.
from std.path import Path as NewPath
from std.pathlib import Path, cwd, dir_separator
from std.testing import assert_equal, TestSuite


def _takes_new(path: NewPath) -> String:
    return String(path)


def test_alias() raises:
    var path: Path = Path("a") / "b"
    assert_equal(_takes_new(path), "a" + dir_separator + "b")
    assert_equal(cwd(), NewPath())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
