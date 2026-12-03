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
"""Linux epoll constants, event layouts, and syscall bindings.

The values mirror glibc's `<sys/epoll.h>`. glibc lays out
`struct epoll_event` differently on x86, so each architecture's layout lives
in its own module, such as `x86_64`, and `epoll_event` selects the
compilation target's.

C declares the event's `data` as a union of `ptr`, `fd`, `u32`, and `u64`.
Mojo has no unions, so `data` is its `u64` member.
"""

from std.builtin.rebind import downcast
from std.ffi import c_int, external_call
from std.sys.info import CompilationTarget

from .aarch64 import epoll_event as aarch64_epoll_event
from .x86_64 import epoll_event as x86_64_epoll_event

# ===----------------------------------------------------------------------=== #
# Creation flags and control operations
# ===----------------------------------------------------------------------=== #

comptime EPOLL_CLOEXEC: c_int = 0o2000000
"""Set close-on-exec on the new epoll descriptor."""

comptime EPOLL_CTL_ADD: c_int = 1
"""Register a descriptor."""
comptime EPOLL_CTL_DEL: c_int = 2
"""Deregister a descriptor."""
comptime EPOLL_CTL_MOD: c_int = 3
"""Change a registered descriptor's events and data."""

# ===----------------------------------------------------------------------=== #
# Event flags
# ===----------------------------------------------------------------------=== #

comptime EPOLLIN: UInt32 = 0x001
"""The descriptor has data to read."""
comptime EPOLLPRI: UInt32 = 0x002
"""The descriptor has an exceptional condition, such as out-of-band data."""
comptime EPOLLOUT: UInt32 = 0x004
"""The descriptor can be written to."""
comptime EPOLLERR: UInt32 = 0x008
"""The descriptor has an error. It's reported whether it's asked for or not."""
comptime EPOLLHUP: UInt32 = 0x010
"""The descriptor hung up. It's reported whether it's asked for or not."""
comptime EPOLLRDNORM: UInt32 = 0x040
"""Normal data can be read."""
comptime EPOLLRDBAND: UInt32 = 0x080
"""Priority data can be read."""
comptime EPOLLWRNORM: UInt32 = 0x100
"""Normal data can be written."""
comptime EPOLLWRBAND: UInt32 = 0x200
"""Priority data can be written."""
comptime EPOLLMSG: UInt32 = 0x400
"""Unused by Linux."""
comptime EPOLLRDHUP: UInt32 = 0x2000
"""The peer closed its end of the connection, or shut down writing."""
comptime EPOLLEXCLUSIVE: UInt32 = 1 << 28
"""Wake one of the epoll descriptors that added the file with this flag,
rather than all of them."""
comptime EPOLLWAKEUP: UInt32 = 1 << 29
"""Keep the system from suspending while the event is pending."""
comptime EPOLLONESHOT: UInt32 = 1 << 30
"""Disable the descriptor after it reports an event, until `EPOLL_CTL_MOD`
re-arms it."""
comptime EPOLLET: UInt32 = 1 << 31
"""Report the descriptor only when its state changes (edge-triggered)."""

# ===----------------------------------------------------------------------=== #
# Events
# ===----------------------------------------------------------------------=== #


trait EpollEvent(Deinitable, ImplicitlyCopyable):
    """An architecture's C `struct epoll_event`."""

    def __init__(out self, *, events: UInt32, data: UInt64):
        ...

    def events(self) -> UInt32:
        ...

    def data(self) -> UInt64:
        ...


# glibc packs the struct only on x86. Every other architecture has the
# natural layout that `aarch64` declares.
comptime epoll_event = downcast[
    x86_64_epoll_event if CompilationTarget.is_x86() else aarch64_epoll_event,
    EpollEvent,
]
"""The compilation target's C `struct epoll_event`."""

# ===----------------------------------------------------------------------=== #
# Syscalls
# ===----------------------------------------------------------------------=== #


def epoll_create1(flags: c_int) -> c_int:
    """C `epoll_create1(2)`: creates an epoll instance and returns its
    descriptor."""
    comptime assert CompilationTarget.is_linux(), "epoll is Linux-only"
    return external_call["epoll_create1", c_int](flags)


def epoll_ctl(
    epfd: c_int,
    op: c_int,
    fd: c_int,
    event: Optional[ImmPointer[epoll_event, _]],
) -> c_int:
    """C `epoll_ctl(2)`: adds, changes, or removes a descriptor. `event` can
    be null for `EPOLL_CTL_DEL`."""
    comptime assert CompilationTarget.is_linux(), "epoll is Linux-only"
    # C declares `event` non-const, but the kernel only reads it.
    return external_call["epoll_ctl", c_int](epfd, op, fd, event)


def epoll_wait(
    epfd: c_int,
    events: MutPointer[epoll_event, _],
    maxevents: c_int,
    timeout: c_int,
) -> c_int:
    """C `epoll_wait(2)`: waits up to `timeout` milliseconds for events, or
    forever if it's -1."""
    comptime assert CompilationTarget.is_linux(), "epoll is Linux-only"
    return external_call["epoll_wait", c_int](epfd, events, maxevents, timeout)
