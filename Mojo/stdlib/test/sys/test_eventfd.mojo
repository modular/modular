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

from std.ffi import c_int
from std.io import RawFileDescriptor
from std.io._syscall import check
from std.testing import TestSuite, assert_equal

from std.sys._libc import EFD_CLOEXEC, EFD_NONBLOCK, eventfd


def add(fd: c_int, value: UInt64) raises:
    var file = RawFileDescriptor(fd)
    file.write_all_bytes(value.as_bytes())


def drain(fd: c_int) raises -> List[UInt64]:
    """Returns what each read takes from the counter, until a read finds it
    empty."""
    var file = RawFileDescriptor(fd)
    var values = List[UInt64]()
    while True:
        var bytes = UInt64(0).as_bytes()
        var count: Int
        try:
            count = file.read_bytes(bytes)
        except e:
            if e.kind() == .would_block:
                return values^
            raise e
        assert_equal(count, 8)
        values.append(.from_bytes(bytes))


def test_read_takes_the_whole_counter() raises:
    var fd = check(eventfd(1, EFD_CLOEXEC | EFD_NONBLOCK), "eventfd")
    var values: List[UInt64]
    try:
        add(fd, 2)
        add(fd, 3)
        values = drain(fd)
    finally:
        RawFileDescriptor(fd).close()
    assert_equal(values, [6])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
