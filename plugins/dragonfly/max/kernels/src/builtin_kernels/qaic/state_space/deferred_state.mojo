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
"""On-demand mapping of the recurrent-state pools (conv taps, GDN state): the
thread that issues a state's DMAs maps the rows or heads it touches, and
`state_at` keeps the pointer mode's address arithmetic."""

from std.os import abort
from std.sys import size_of

from qaic_max.mapping import DeferredBuffer, unsafe_unmap


comptime DEFERRED_COUNT_UNIT = 64
"""Elements per unit of a deferred pool's count in a launch int. Launch ints
are 32-bit on the device, so a count in units can describe pools past 2^31
elements."""


def deferred_units(elems: Int) -> Int:
    """Returns `elems` in `DEFERRED_COUNT_UNIT`s, rounded up (host side). Pools
    are whole pages or state rows, so rounding up stays inside the allocation.
    """
    return (elems + DEFERRED_COUNT_UNIT - 1) // DEFERRED_COUNT_UNIT


def _pool_of[
    dtype: DType
](ptr: Pointer[Scalar[dtype], _], n: UInt64) -> DeferredBuffer[dtype]:
    return DeferredBuffer[dtype].with_count64(ptr, n)


def deferred_pool[
    dtype: DType
](ptr: Pointer[Scalar[dtype], _], units: Int) -> DeferredBuffer[dtype]:
    """Wraps a deferred pool slot whose count arrives in units."""
    return _pool_of[dtype](ptr, UInt64(units) * UInt64(DEFERRED_COUNT_UNIT))


def deferred_pool_bytes[
    dtype: DType
](ptr: Pointer[Scalar[dtype], _], units: Int) -> DeferredBuffer[dtype]:
    """Wraps a pool slot whose count arrives as 64-byte units."""
    return _pool_of[dtype](
        ptr,
        UInt64(units)
        * UInt64(DEFERRED_COUNT_UNIT)
        // UInt64(size_of[Scalar[dtype]]()),
    )


trait StateMap:
    """A thread's on-demand mapping of state-pool regions."""

    def address(mut self, key: Int, offset: UInt64, count: Int) -> Int:
        ...

    def drop(mut self, key: Int):
        ...

    def release(mut self):
        ...


struct NoRegionMap(StateMap):
    """The pointer-mode map: the launch maps the pools, so it holds nothing."""

    def __init__(out self):
        pass

    def address(mut self, key: Int, offset: UInt64, count: Int) -> Int:
        abort("NoRegionMap.address: the launch maps the whole pool")

    def drop(mut self, key: Int):
        pass

    def release(mut self):
        pass


struct RegionMap[dtype: DType, slots: Int](StateMap):
    """Up to `slots` mapped regions of one state pool, found by `key`.

    Owned by the one thread that issues the pool's DMAs. A region stays mapped
    until `drop` or `release`, which the owner calls only after the DMAs that
    read or write it have been waited.

    Parameters:
        dtype: The pool's element type.
        slots: How many regions may be mapped at once.
    """

    var _buf: DeferredBuffer[Self.dtype]
    var _key: Array[Int, Self.slots]
    var _va: Array[
        Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin], Self.slots
    ]
    var _used: Int

    def __init__(out self, buf: DeferredBuffer[Self.dtype]):
        self._buf = buf
        self._key = Array[Int, Self.slots](fill=-1)
        self._va = Array[
            Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin], Self.slots
        ](
            fill=Pointer[
                Scalar[Self.dtype], MutUnsafeUntrackedOrigin
            ].unsafe_dangling()
        )
        self._used = 0

    def address(mut self, key: Int, offset: UInt64, count: Int) -> Int:
        """Returns the VA of the region's first element, mapping it on a miss.

        Args:
            key: Names the region (a row or head id); equal keys must name
                the same `offset` and `count`.
            offset: First element of the region in the pool (a 64-bit count).
            count: Elements in the region.

        Returns:
            The mapped region's start address.
        """
        for i in range(self._used):
            if self._key[i] == key:
                return Int(self._va[i])
        if self._used == Self.slots:
            abort("RegionMap.address: no free slot")
        var va = self._buf.unsafe_map(offset, count)
        self._key[self._used] = key
        self._va[self._used] = va
        self._used += 1
        return Int(va)

    def drop(mut self, key: Int):
        """Unmaps the region named `key`, if mapped."""
        for i in range(self._used):
            if self._key[i] == key:
                unsafe_unmap(self._va[i])
                self._used -= 1
                self._key[i] = self._key[self._used]
                self._va[i] = self._va[self._used]
                return

    def release(mut self):
        """Unmaps every mapped region."""
        for i in range(self._used):
            unsafe_unmap(self._va[i])
        self._used = 0


@always_inline
def state_at[
    dtype: DType, MapT: StateMap, //, deferred: Bool
](
    pool: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mut map: MapT,
    key: Int,
    region_elems: Int,
    inner: Int,
) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    """Returns the address of element `inner` of region `key` (regions of
    `region_elems` elements, back to back from the pool's start). Deferred,
    the region is mapped and the address is inside it."""
    comptime if deferred:
        var at = map.address(
            key, UInt64(key) * UInt64(region_elems), region_elems
        )
        return Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
            unsafe_from_address=at
        ).unsafe_offset(inner)
    else:
        return pool.unsafe_offset(key * region_elems + inner)
