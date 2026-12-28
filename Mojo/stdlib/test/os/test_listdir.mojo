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

from std.os import listdir, mkdir, remove, rmdir
from std.pathlib import Path
from std.tempfile import mkdtemp

from std.testing import TestSuite, assert_equal, assert_true


def test_listdir() raises:
    var ls = listdir(Path())
    assert_true(len(ls) > 0)


def test_listdir_names() raises:
    # Tests a bug specific to Intel Macs, but runs on every platform. On Intel
    # Macs, `listdir` must call `readdir$INODE64`, not the plain `readdir`
    # (see `_readdir_symbol` in `std/os/os.mojo`). The plain symbol returns
    # entries in an older layout, so `listdir` reads each name from the wrong
    # offset: names lose their first bytes, and "." and ".." are no longer
    # filtered out. Checking the exact names catches both. The old layout puts
    # each name 13 bytes before where `listdir` reads it, so the long name would
    # come back with its start cut off.
    #
    # Cleanup deletes each entry by name instead of calling `listdir`, so a
    # broken `listdir` can't make it delete the wrong files.
    var dir = Path(mkdtemp())
    var short_file = dir / "a"
    var long_file = dir / "a_name_longer_than_thirteen_bytes.txt"
    var subdir = dir / "subdir"
    try:
        _ = open(short_file, "w")
        _ = open(long_file, "w")
        mkdir(subdir)

        var names = listdir(dir)
        sort(names)
        assert_equal(len(names), 3)
        assert_equal(names[0], "a")
        assert_equal(names[1], "a_name_longer_than_thirteen_bytes.txt")
        assert_equal(names[2], "subdir")
    finally:
        # Each deletion is tried on its own, so one failure doesn't leave the
        # rest behind.
        for file in [short_file, long_file]:
            try:
                remove(file)
            except:
                pass
        for d in [subdir, dir]:
            try:
                rmdir(d)
            except:
                pass


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
