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
"""This module implements the low level concurrency library.

The primitives here — `ForkJoin`, `StaticForkJoin` and `Fork` — run plain
callbacks on AsyncRT workers and wait for them. They are not a general-purpose
async runtime, and their design is expected to change with Mojo's async
support. This module is private for that reason; code outside the standard
library and the kernel library should not depend on it.
"""

from std.atomic import Atomic
from std.ffi import external_call
from std.memory import MutOpaquePointer

# ===-----------------------------------------------------------------------===#
# _Chain
# ===-----------------------------------------------------------------------===#


struct _Chain(Boolable, Defaultable, ImplicitlyCopyable, RegisterPassable):
    """A proxy for the C++ runtime's AsyncValueRef<_Chain> type."""

    # Actually an AsyncValueRef<_Chain>, which is just an AsyncValue*
    var storage: Optional[Pointer[Int, MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self.storage = {}

    def __bool__(self) -> Bool:
        return Bool(self.storage)


# ===-----------------------------------------------------------------------===#
# AsyncRT C Shims
# ===-----------------------------------------------------------------------===#


def _init_asyncrt_chain(chain: MutPointer[_Chain, _]):
    external_call["KGEN_CompilerRT_AsyncRT_InitializeChain", NoneType](chain)


def _del_asyncrt_chain(chain: MutPointer[_Chain, _]):
    external_call["KGEN_CompilerRT_AsyncRT_DestroyChain", NoneType](chain)


# ===-----------------------------------------------------------------------===#
# Callbacks
# ===-----------------------------------------------------------------------===#


comptime Callback = def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None
"""The C ABI AsyncRT runs a type-erased task through: `callback(handle)`."""


def _call[F: def() -> None](handle: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    """The `Callback` for `F`: recovers the body and runs it."""
    handle.unsafe_bitcast[F]()[]()


def _async_and_then_call[
    F: def() -> None
](mut func: F, chain: MutPointer[_Chain, _]):
    """Runs `func()` once `chain` is available.

    It runs on whichever worker completes the chain, or on this thread if the
    chain is already available. The chain is only read during the call. `func`
    must stay alive until it has run.

    Parameters:
        F: The body's type.

    Args:
        func: The body to run.
        chain: The chain to wait on.
    """
    comptime callback: Callback = _call[F]
    external_call["KGEN_CompilerRT_AsyncRT_AndThen", NoneType](
        callback, chain, Pointer(to=func).unsafe_bitcast[NoneType]()
    )


# ===-----------------------------------------------------------------------===#
# ForkJoin
# ===-----------------------------------------------------------------------===#


struct _Latch(Movable):
    """A countdown that completes a chain when it reaches zero."""

    var pending: Atomic[Int]
    var chain: _Chain

    def __init__(out self, count: Int):
        self.pending = Atomic[Int](count)
        var chain = _Chain()
        _init_asyncrt_chain(Pointer(to=chain))
        self.chain = chain
        if count == 0:
            _async_complete(Pointer(to=self.chain))

    def __deinit__(deinit self):
        _del_asyncrt_chain(Pointer(to=self.chain))

    def count_down(mut self):
        """Drops the count. The call that reaches zero wakes the waiter, which
        may then destroy the latch, so it must be the caller's last access.
        """
        if self.pending.fetch_sub(1) == 1:
            _async_complete(Pointer(to=self.chain))

    def wait(mut self):
        """Blocks until the count reaches zero."""
        _async_wait(Pointer(to=self.chain))


@fieldwise_init
struct _Lane[F: ImplicitlyCopyable & Deinitable & def(Int) -> None](
    Copyable, Movable
):
    """The arguments of lane `i` of a `ForkJoin`."""

    var func: MutPointer[Self.F, MutUnsafeUntrackedOrigin]
    var latch: MutPointer[_Latch, MutUnsafeUntrackedOrigin]
    var i: Int


def _run_lane[
    F: ImplicitlyCopyable & Deinitable & def(Int) -> None
](handle: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    """The `Callback` for a `ForkJoin` lane: runs the body, then counts down."""
    ref lane = handle.unsafe_bitcast[_Lane[F]]()[]
    lane.func[](lane.i)
    lane.latch[].count_down()


struct ForkJoin[F: ImplicitlyCopyable & Deinitable & def(Int) -> None](
    not Movable
):
    """Runs `func(i)` for each lane `i` on an AsyncRT worker.

    Each lane is started on a worker of the caller's choosing, and `wait`
    returns once every lane has finished. The lanes point into the group, so
    it cannot move; keep it alive until `wait` returns.

    Parameters:
        F: The body's type.
    """

    var _func: Self.F
    var _latch: _Latch
    var _lanes: List[_Lane[Self.F]]

    def __init__(out self, count: Int, func: Self.F):
        """Creates `count` lanes that are not started yet.

        Args:
            count: The number of lanes.
            func: The body each lane runs with its index.
        """
        self._func = func
        self._latch = _Latch(count)
        self._lanes = List[_Lane[Self.F]](capacity=count)
        var func_ptr = Pointer(to=self._func).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var latch_ptr = Pointer(to=self._latch).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        for i in range(count):
            self._lanes.append(_Lane(func_ptr, latch_ptr, i))

    def start(mut self, i: Int, desired_worker_id: Int = -1):
        """Starts lane `i`. Start every lane exactly once before `wait`.

        Args:
            i: The lane to start.
            desired_worker_id: Worker to run on, or -1 for the next free one.
        """
        comptime callback: Callback = _run_lane[Self.F]
        external_call["KGEN_CompilerRT_AsyncRT_Execute", NoneType](
            callback,
            self._lanes.unsafe_ptr()
            .unsafe_offset(i)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[NoneType](),
            desired_worker_id,
        )

    def wait(mut self):
        """Blocks until every lane has finished."""
        self._latch.wait()


def _run_fork[
    F: ImplicitlyCopyable & Deinitable & def() -> None
](handle: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    """The `Callback` for a `Fork`: runs the body, then counts down."""
    ref fork = handle.unsafe_bitcast[Fork[F]]()[]
    fork._func()
    fork._latch.count_down()


struct Fork[F: ImplicitlyCopyable & Deinitable & def() -> None](not Movable):
    """Runs `func()` once on an AsyncRT worker.

    `start` runs the body on a worker of the caller's choosing, and `wait`
    returns once it has finished. The worker points into the fork, so it
    cannot move; keep it alive until `wait` returns.

    Parameters:
        F: The body's type.
    """

    var _func: Self.F
    var _latch: _Latch

    def __init__(out self, func: Self.F):
        """Creates a fork that is not started yet.

        Args:
            func: The body to run.
        """
        self._func = func
        self._latch = _Latch(1)

    def start(mut self, desired_worker_id: Int = -1):
        """Starts the body. Call it exactly once before `wait`.

        Args:
            desired_worker_id: Worker to run on, or -1 for the next free one.
        """
        comptime callback: Callback = _run_fork[Self.F]
        external_call["KGEN_CompilerRT_AsyncRT_Execute", NoneType](
            callback,
            Pointer(to=self)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[NoneType](),
            desired_worker_id,
        )

    def wait(mut self):
        """Blocks until the body has finished."""
        self._latch.wait()


def _run_static_lane[
    count: Int,
    F: ImplicitlyCopyable & Deinitable & def[Int]() -> None,
    i: Int,
](handle: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    """The `Callback` for lane `i` of a `StaticForkJoin`."""
    ref group = handle.unsafe_bitcast[StaticForkJoin[count, F]]()[]
    group._func[i]()
    group._latch.count_down()


struct StaticForkJoin[
    count: Int, F: ImplicitlyCopyable & Deinitable & def[Int]() -> None
](not Movable):
    """Runs `func[i]()` for each lane `i` in `range(count)` on an AsyncRT
    worker.

    Like `ForkJoin`, but the lane index is a compile-time parameter, so each
    lane runs its own instantiation of `func`. The lanes point into the group,
    so it cannot move; keep it alive until `wait` returns.

    Parameters:
        count: The number of lanes.
        F: The body's type.
    """

    var _func: Self.F
    var _latch: _Latch

    def __init__(out self, func: Self.F):
        """Creates `count` lanes that are not started yet.

        Args:
            func: The body each lane runs, parameterized on its index.
        """
        self._func = func
        self._latch = _Latch(Self.count)

    def start[i: Int](mut self, desired_worker_id: Int = -1):
        """Starts lane `i`. Start every lane exactly once before `wait`.

        Parameters:
            i: The lane to start.

        Args:
            desired_worker_id: Worker to run on, or -1 for the next free one.
        """
        comptime assert 0 <= i < Self.count, "lane index out of range"
        comptime callback: Callback = _run_static_lane[Self.count, Self.F, i]
        external_call["KGEN_CompilerRT_AsyncRT_Execute", NoneType](
            callback,
            Pointer(to=self)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[NoneType](),
            desired_worker_id,
        )

    def wait(mut self):
        """Blocks until every lane has finished."""
        self._latch.wait()


def _async_wait(chain: MutPointer[_Chain, _]):
    external_call["KGEN_CompilerRT_AsyncRT_Wait", NoneType](chain)


def _async_complete(chain: MutPointer[_Chain, _]):
    external_call["KGEN_CompilerRT_AsyncRT_Complete", NoneType](chain)


def _async_wait_timeout(chain: MutPointer[_Chain, _], timeout: Int) -> Bool:
    return external_call["KGEN_CompilerRT_AsyncRT_Wait_Timeout", Bool](
        chain, timeout
    )
