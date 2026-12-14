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

from std.ffi import _null, c_int
from std.io import RawFileDescriptor
from std.io._syscall import check
from std.testing import TestSuite, assert_equal, assert_true

from std.sys._libc import (
    CLOCK_MONOTONIC,
    TFD_CLOEXEC,
    TFD_TIMER_ABSTIME,
    itimerspec,
    timerfd_create,
    timerfd_gettime,
    timerfd_settime,
    timespec,
)

comptime zero = timespec(tv_sec=0, tv_nsec=0)
comptime disarmed = itimerspec(it_interval=zero, it_value=zero)


def create_timer() raises -> c_int:
    return check(timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC), "timerfd_create")


def set_time(fd: c_int, flags: c_int, value: itimerspec) raises:
    _ = check(
        timerfd_settime(fd, flags, Pointer(to=value), _null[itimerspec]),
        "timerfd_settime",
    )


def get_time(fd: c_int) raises -> itimerspec:
    var value = disarmed
    _ = check(timerfd_gettime(fd, Pointer(to=value)), "timerfd_gettime")
    return value


def test_gettime_reports_the_armed_timer() raises:
    var fd = create_timer()
    var value: itimerspec
    try:
        set_time(
            fd,
            0,
            itimerspec(
                it_interval=timespec(tv_sec=5, tv_nsec=0),
                it_value=timespec(tv_sec=60, tv_nsec=0),
            ),
        )
        value = get_time(fd)
    finally:
        RawFileDescriptor(fd).close()
    assert_equal(value.it_interval.tv_sec, 5)
    assert_equal(value.it_interval.tv_nsec, 0)
    assert_true(value.it_value.tv_sec > 0 and value.it_value.tv_sec <= 60)


def test_disarming_returns_the_old_setting() raises:
    var fd = create_timer()
    var disarm = disarmed
    var old = disarmed
    var value: itimerspec
    try:
        set_time(
            fd,
            0,
            itimerspec(
                it_interval=zero, it_value=timespec(tv_sec=60, tv_nsec=0)
            ),
        )
        _ = check(
            timerfd_settime(fd, 0, Pointer(to=disarm), Pointer(to=old)),
            "timerfd_settime",
        )
        value = get_time(fd)
    finally:
        RawFileDescriptor(fd).close()
    assert_true(old.it_value.tv_sec > 0)
    assert_equal(value.it_value.tv_sec, 0)
    assert_equal(value.it_value.tv_nsec, 0)


def test_expired_timer_reads_its_count() raises:
    var fd = create_timer()
    var bytes = UInt64(0).as_bytes()
    var count: Int
    try:
        # 1 ns after the clock's start has long passed. An `it_value` of 0
        # would disarm the timer instead.
        set_time(
            fd,
            TFD_TIMER_ABSTIME,
            itimerspec(
                it_interval=zero, it_value=timespec(tv_sec=0, tv_nsec=1)
            ),
        )
        # A blocking read, because the expiry comes from a timer interrupt
        # that can arrive after `timerfd_settime` returns.
        var file = RawFileDescriptor(fd)
        count = file.read_bytes(bytes)
    finally:
        RawFileDescriptor(fd).close()
    assert_equal(count, 8)
    assert_equal(UInt64.from_bytes(bytes), 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
