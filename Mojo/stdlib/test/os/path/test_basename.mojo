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

from std.os.path import basename
from std.path import Path

from std.reflection import source_location
from std.testing import TestSuite, assert_equal


def test_basename() raises:
    # Root directories
    assert_equal("", basename("/"))

    # Empty strings
    assert_equal("", basename(""))

    # Current directory (matching behavior of python, doesn't resolve `..` etc.)
    assert_equal(".", basename("."))

    # Parent directory
    assert_equal("..", basename(".."))

    # Absolute paths
    assert_equal("file", basename("/file"))
    assert_equal("file.txt", basename("/file.txt"))
    assert_equal("file", basename("/dir/file"))
    assert_equal("file", basename("/dir/subdir/file"))

    # Relative paths
    assert_equal("file", basename("dir/file"))
    assert_equal("file", basename("dir/subdir/file"))
    assert_equal("file", basename("file"))

    # Trailing slashes
    assert_equal("", basename("/path/to/"))
    assert_equal("", basename("/path/to/dir/"))

    # Multiple slashes
    assert_equal("file", basename("/path/to//file"))
    assert_equal("to", basename("/path//to"))
    assert_equal("", basename("//"))
    assert_equal("file", basename("///file"))

    # Non-ASCII
    assert_equal("🔥.txt", basename("/café/文//🔥.txt"))

    # Paths with spaces
    assert_equal("file", basename("/path to/file"))
    assert_equal("file", basename("/path to/dir/file"))

    # Paths with special characters
    assert_equal("file", basename("/path-to/file"))
    assert_equal("file", basename("/path_to/dir/file"))

    # Paths with dots
    assert_equal("file", basename("/path/./to/file"))
    assert_equal("file", basename("/path/../to/file"))

    # Paths with double dots
    assert_equal("file", basename("/path/../file"))
    assert_equal("file", basename("/path/to/../file"))

    # Root and relative mixed
    assert_equal("file", basename("/dir/./file"))
    assert_equal("file", basename("/dir/subdir/../file"))

    # Edge cases
    assert_equal("file", basename("/./file"))
    assert_equal("file", basename("/../file"))

    # Unix hidden files
    assert_equal(".hiddenfile", basename("/path/to/.hiddenfile"))
    assert_equal(".hiddenfile", basename("/path/to/dir/.hiddenfile"))

    assert_equal("test_basename.mojo", basename(source_location().file_name()))
    assert_equal(
        "some_file.txt", basename(Path.home() / "dir" / "some_file.txt")
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
