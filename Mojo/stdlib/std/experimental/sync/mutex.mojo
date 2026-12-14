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
"""Provides synchronization primitives for sharing data between threads.

This module defines `Mutex`, which owns a value and serializes access to it,
and `LockGuard`, the scoped handle that `Mutex.lock()` returns.

Examples:

```mojo
from std.experimental.sync import Mutex

var counter = Mutex[Int](0)
counter.lock()[] += 1
```
"""

from ._sys import pthread


struct LockGuard[
    T: Deinitable, origin: MutOrigin, *, address_space: AddressSpace = .generic
]:
    """Holds a `Mutex` locked and provides access to the value it protects.

    A `LockGuard` locks its `Mutex` when created and unlocks it when
    destroyed, so the protected value is only reachable while the lock is
    held. Obtain one with `Mutex.lock()` rather than constructing it directly.

    Parameters:
        T: The type of the protected value.
        origin: The origin of the `Mutex` the guard borrows.
        address_space: The address space of the `Mutex`.

    Examples:

    ```mojo
    from std.experimental.sync import Mutex

    var names = Mutex[List[String]](List[String]())
    var guard = names.lock()
    guard[].append("worker-1")
    # The mutex unlocks when `guard` is destroyed.
    ```
    """

    var _lock: MutPointer[Mutex[Self.T], Self.origin]

    def __init__(out self, ref[Self.origin] mtx: Mutex[Self.T]):
        """Locks `mtx` and creates a guard over it.

        Blocks until the lock is acquired. Locking a `Mutex` that the current
        thread already holds is undefined behavior.

        Args:
            mtx: The mutex to lock.
        """
        mtx._mtx.unsafe_lock()
        self._lock = MutPointer(to=mtx)

    def __getitem__(ref self) -> ref[self, self._lock[]._data] Self.T:
        """Gets a reference to the protected value.

        Returns:
            A reference to the value owned by the locked `Mutex`.
        """
        return self._lock[]._data

    def __deinit__(deinit self):
        """Unlocks the `Mutex` this guard holds."""
        self._lock[]._mtx.unsafe_unlock()


struct Mutex[T: Deinitable](
    Defaultable where conforms_to(T, Defaultable),
    Movable where conforms_to(T, Movable),
):
    """Owns a value and ensures only one thread accesses it at a time.

    Call `lock()` to get a `LockGuard`, which blocks until no other guard
    exists for this mutex and releases the lock when it is destroyed. The
    mutex is not recursive: locking it again on a thread that already holds
    it is undefined behavior.

    Parameters:
        T: The type of the protected value.
    """

    var _mtx: pthread.Mutex
    var _data: Self.T

    def __init__(
        out self, var value: Self.T, /
    ) where conforms_to(Self.T, Movable):
        """Creates an unlocked mutex that owns `value`.

        Args:
            value: The value to protect.
        """
        self._mtx = pthread.Mutex()
        self._data = value^

    def lock(mut self) -> LockGuard[Self.T, origin_of(self)]:
        """Locks the mutex and returns a guard for the protected value.

        Blocks until the lock is acquired. The lock is released when the
        returned guard is destroyed. Calling `lock()` again on the same thread
        while a guard is alive is undefined behavior.

        Returns:
            A `LockGuard` that gives access to the protected value.
        """
        return LockGuard(self)
