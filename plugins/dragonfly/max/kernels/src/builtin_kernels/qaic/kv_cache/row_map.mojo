# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""On-demand mapping of buffers addressed by per-request rows, such as the
pooled keys: a thread maps one run of a row, not a paged block, and replaces
the run when it moves on."""

from std.math import max
from std.os import abort
from std.sys import size_of

from qaic_max.mapping import DeferredBuffer, unsafe_unmap

from .deferred import (
    KV_MAP_PHASE_UNKNOWN,
    granule_phase,
    granule_window,
)


struct RowRunMap[dtype: DType]:
    """One thread's mapped run of a `DeferredBuffer`, in whole granules. Before
    an `address` that may replace the run, the caller waits its DMAs and drains
    its stores; it calls `release` before the kernel exits."""

    var _buf: DeferredBuffer[Self.dtype]
    var _lo: UInt64
    var _n: Int
    var _va: Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]
    var _phase: UInt32

    def __init__(out self, buf: DeferredBuffer[Self.dtype]):
        self._buf = buf
        self._lo = 0
        self._n = 0
        self._va = Pointer[
            Scalar[Self.dtype], MutUnsafeUntrackedOrigin
        ].unsafe_dangling()
        self._phase = KV_MAP_PHASE_UNKNOWN

    def covers(self, first: UInt64, need: Int) -> Bool:
        """Whether elements `[first, first + need)` are already mapped."""
        return (
            self._n != 0
            and first >= self._lo
            and first + UInt64(need) <= self._lo + UInt64(self._n)
        )

    def address(mut self, first: UInt64, need: Int, want: Int) -> Int:
        """Returns the address of element `first` (64-bit), mapping `want`
        elements (at least `need`) on a miss. Aborts if `[first, first + need)`
        reaches past the buffer."""
        comptime eb = size_of[Scalar[Self.dtype]]()
        if not self.covers(first, need):
            self.release()
            var w = granule_window(
                first * UInt64(eb),
                (first + UInt64(max(need, want))) * UInt64(eb),
                self._buf.count64() * UInt64(eb),
                self._phase,
                eb,
            )
            self._va = self._buf.unsafe_map(w.first, w.count)
            self._phase = granule_phase(Int(self._va), w.first * UInt64(eb))
            self._lo = w.first
            self._n = w.count
            if not self.covers(first, need):
                abort("RowRunMap: the run is past the pool")
        return Int(self._va) + Int(first - self._lo) * eb

    def release(mut self):
        """Unmaps the run, if any."""
        if self._n != 0:
            unsafe_unmap(self._va)
            self._n = 0
