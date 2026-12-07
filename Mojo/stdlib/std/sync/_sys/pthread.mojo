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
from std.io.error import IOError, IOErrorKind
from std.ffi import c_int
from std.memory.alloc import Allocation, alloc, Layout, dealloc
from std.memory import MaybeUninit, OwnedPointer
from std.sys._libc_errno import ErrNo

from std.sys.libc._pthread import (
    pthread_mutex_t,
    pthread_mutex_lock,
    pthread_mutex_unlock,
    pthread_mutex_trylock,
    pthread_mutex_destroy,
)


struct Mutex(Defaultable, Deinitable, Movable):
    # Boxed so the pthread_mutex_t keeps a stable address when the Mutex moves.
    var _mtx: OwnedPointer[pthread_mutex_t]

    def __init__(out self):
        var allocation = alloc(Layout[pthread_mutex_t].single())
        allocation.unsafe_ptr().unsafe_write(
            init_with=lambda -> pthread_mutex_t: pthread_mutex_t()
        )
        self._mtx = OwnedPointer(
            unsafe_from_raw_pointer=allocation^.unsafe_leak()
        )

    def unsafe_lock(mut self):
        """Locks the mutex.

        recursive locking is undefined behavior"""
        var err = pthread_mutex_lock(self._mtx.ptr())
        # non-recursive default locks are not permitted to return anything except EINVAL
        # and then only if the lock was not properly initialized
        debug_assert(err == 0)

    def unsafe_unlock(mut self):
        """Unlocks the mutex.

        Safety:
            If the mutex was already unlocked the behavior is undefined.
            If the mutex was locked by a different thread the behavior is undefined.
        """
        var err = pthread_mutex_unlock(self._mtx.ptr())
        debug_assert(err == 0)

    def unsafe_try_lock(mut self) -> Bool:
        return pthread_mutex_trylock(self._mtx.ptr()) == 0

    def __deinit__(deinit self):
        var alloc = self._mtx^.unsafe_take_allocation()
        var err = pthread_mutex_destroy(alloc.unsafe_ptr())
        dealloc(alloc^)
        debug_assert(err == 0)
