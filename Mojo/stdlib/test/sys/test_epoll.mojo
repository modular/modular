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
from std.testing import TestSuite, assert_equal

from std.net._sys.unix import AF_UNIX, SOCK_STREAM, send, socketpair
from std.sys._epoll import (
    EPOLLIN,
    EPOLLOUT,
    EPOLL_CLOEXEC,
    EPOLL_CTL_ADD,
    EPOLL_CTL_DEL,
    EPOLL_CTL_MOD,
    epoll_create1,
    epoll_ctl,
    epoll_event,
    epoll_wait,
)

# The high half is non-zero, so a `data` field at the wrong offset can't
# round-trip through the kernel.
comptime token: UInt64 = 0x0123456789ABCDEF


def control(
    epfd: c_int, op: c_int, fd: c_int, events: UInt32, data: UInt64
) raises:
    var event = epoll_event(events=events, data=data)
    _ = check(epoll_ctl(epfd, op, fd, Pointer(to=event).as_imm()), "epoll_ctl")


def poll(epfd: c_int) raises -> List[epoll_event]:
    """Returns the pending events without waiting."""
    var events = List[epoll_event](length=4, fill=epoll_event(events=0, data=0))
    var count = check(
        epoll_wait(epfd, events.unsafe_ptr(), c_int(len(events)), 0),
        "epoll_wait",
    )
    events.shrink(Int(count))
    return events^


def socket_pair() raises -> Array[c_int, 2]:
    # TODO: Replace with "real" `UnixSocket` types once we have them in the
    # stdlib.
    var pair = Array[c_int, 2](fill=-1)
    _ = check(
        socketpair(AF_UNIX, SOCK_STREAM, 0, Pointer(to=pair)), "socketpair"
    )
    return pair^


def close(*fds: c_int) raises:
    for fd in fds:
        RawFileDescriptor(fd).close()


def test_readable_socket_reports_its_data() raises:
    var pair = socket_pair()
    var epfd = check(epoll_create1(EPOLL_CLOEXEC), "epoll_create1")
    var message = "hello".as_bytes()
    var events: List[epoll_event]
    try:
        control(epfd, EPOLL_CTL_ADD, pair[0], EPOLLIN, token)
        _ = check(
            send(pair[1], message.unsafe_ptr(), UInt(len(message)), 0), "send"
        )
        events = poll(epfd)
    finally:
        close(epfd, pair[0], pair[1])
    assert_equal(len(events), 1)
    assert_equal(events[0].events(), EPOLLIN)
    assert_equal(events[0].data(), token)


def test_mod_replaces_the_event() raises:
    var pair = socket_pair()
    var epfd = check(epoll_create1(EPOLL_CLOEXEC), "epoll_create1")
    var before: List[epoll_event]
    var after: List[epoll_event]
    try:
        control(epfd, EPOLL_CTL_ADD, pair[0], EPOLLIN, 0)
        before = poll(epfd)
        control(epfd, EPOLL_CTL_MOD, pair[0], EPOLLOUT, token)
        after = poll(epfd)
    finally:
        close(epfd, pair[0], pair[1])
    assert_equal(len(before), 0)
    assert_equal(len(after), 1)
    assert_equal(after[0].events(), EPOLLOUT)
    assert_equal(after[0].data(), token)


def test_del_stops_the_events() raises:
    var pair = socket_pair()
    var epfd = check(epoll_create1(EPOLL_CLOEXEC), "epoll_create1")
    var before: List[epoll_event]
    var after: List[epoll_event]
    try:
        control(epfd, EPOLL_CTL_ADD, pair[0], EPOLLOUT, token)
        before = poll(epfd)
        _ = check(
            epoll_ctl(epfd, EPOLL_CTL_DEL, pair[0], _null[epoll_event]),
            "epoll_ctl",
        )
        after = poll(epfd)
    finally:
        close(epfd, pair[0], pair[1])
    assert_equal(len(before), 1)
    assert_equal(len(after), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
