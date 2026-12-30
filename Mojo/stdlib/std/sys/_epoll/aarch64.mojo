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
"""The aarch64 layout of `struct epoll_event`.

The struct is 16 bytes with alignment 8, so `data` sits at offset 8, after 4
bytes of padding.
"""

from std.testing._ffi import CField

from . import EpollEvent


struct epoll_event(EpollEvent, TrivialRegisterPassable):
    """C `struct epoll_event` on aarch64."""

    @__annotation(CField(rename="events"))
    var _events: UInt32

    @__annotation(CField(rename="data", c_type="epoll_data_t"))
    var _data: UInt64

    def __init__(out self, *, events: UInt32, data: UInt64):
        self._events = events
        self._data = data

    def events(self) -> UInt32:
        return self._events

    def data(self) -> UInt64:
        return self._data
