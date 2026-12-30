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
"""The x86 layout of `struct epoll_event`.

glibc declares the struct packed on x86, so it's 12 bytes with alignment 1,
and `data` follows `events` with no padding.
"""

from std.sys import size_of
from std.testing._ffi import CField

from . import EpollEvent


# TODO(https://github.com/modular/modular/issues/7040): Declare `events` and
# `data` as plain `UInt32` and `UInt64` fields under `@align(1)` once `@align`
# can lower a struct's alignment. It can only raise it today, so `@align(1)`
# would leave `data` at offset 8. The fields are bytes instead, whose
# alignment of 1 matches the packed C struct's.
struct epoll_event(EpollEvent):
    """C `struct epoll_event` on x86."""

    @__annotation(CField(rename="events", c_type="uint32_t"))
    var _events: Array[Byte, size_of[UInt32]()]

    @__annotation(CField(rename="data", c_type="epoll_data_t"))
    var _data: Array[Byte, size_of[UInt64]()]

    def __init__(out self, *, events: UInt32, data: UInt64):
        self._events = events.as_bytes()
        self._data = data.as_bytes()

    def __init__(out self, *, copy: Self):
        self._events = copy._events.copy()
        self._data = copy._data.copy()

    def events(self) -> UInt32:
        return .from_bytes(self._events)

    def data(self) -> UInt64:
        return .from_bytes(self._data)
