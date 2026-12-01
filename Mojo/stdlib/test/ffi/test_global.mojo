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

from std.ffi import _Global
from std.testing import assert_equal, TestSuite


struct MoveCopyTracker(Copyable):
    var copied: Int
    var moved: Int

    def __init__(out self):
        self.copied = 0
        self.moved = 0

    def __init__(out self, *, copy: Self):
        self.copied = copy.copied + 1
        self.moved = copy.moved

    def __init__(out self, *, deinit move: Self):
        self.copied = move.copied
        self.moved = move.moved + 1


def _init_tracker() -> MoveCopyTracker:
    return MoveCopyTracker()


comptime TRACKER_GLOBAL = _Global["_TEST_GLOBAL_TRACKER", _init_tracker]


def test_global_init_does_not_move() raises:
    var ptr = TRACKER_GLOBAL.get_or_create_ptr()
    assert_equal(ptr[].moved, 0)
    assert_equal(ptr[].copied, 0)
    # A second lookup returns the same storage.
    assert_equal(TRACKER_GLOBAL.get_or_create_ptr()[].moved, 0)


struct Pinned(not Movable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value


def _init_pinned() -> Pinned:
    return Pinned(42)


comptime PINNED_GLOBAL = _Global["_TEST_GLOBAL_PINNED", _init_pinned]


def test_global_non_movable() raises:
    assert_equal(PINNED_GLOBAL.get_or_create_ptr()[].value, 42)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
