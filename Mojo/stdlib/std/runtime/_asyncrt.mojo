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

Mojo's async support is unfinished. The task primitives here — `create_task`,
`Task`, `TaskGroup` — are the substrate that `parallelize()` is built on, not a
general-purpose async runtime, and their design is expected to change
substantially. This module is private for that reason; code outside the
standard library and the kernel library should not depend on it.
"""

from std.os import abort
from std.atomic import Atomic
from std.ffi import external_call
from std.memory import MutOpaquePointer

from std.builtin._coroutine import (
    AnyCoroutine,
    Coroutine,
    _coro_resume_fn,
    _suspend_async,
)

# ===-----------------------------------------------------------------------===#
# _AsyncContext
# ===-----------------------------------------------------------------------===#


struct _Chain(Boolable, Defaultable, ImplicitlyCopyable, RegisterPassable):
    """A proxy for the C++ runtime's AsyncValueRef<_Chain> type."""

    # Actually an AsyncValueRef<_Chain>, which is just an AsyncValue*
    var storage: Optional[Pointer[Int, MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self.storage = {}

    def __bool__(self) -> Bool:
        return Bool(self.storage)


struct _AsyncContext(ImplicitlyCopyable, RegisterPassable):
    """This struct models the coroutine context contained in every coroutine
    instance. The struct consists of a unary callback function that accepts a
    pointer argument. It is invoked with the second struct field, which is an
    opaque pointer. This struct is essentially a completion callback closure
    that is invoked by a coroutine when it completes and its results are made
    available.

    In async execution, a task's completion callback is to set its async token
    to available.
    """

    comptime callback_fn_type = def(_Chain) thin -> None

    var callback: Self.callback_fn_type
    var chain: _Chain

    @staticmethod
    def get_chain(
        ctx: MutPointer[_AsyncContext, _]
    ) -> Pointer[_Chain, origin_of(ctx[].chain)]:
        return Pointer(to=ctx[].chain)

    @staticmethod
    def complete(ch: _Chain):
        var tmp = ch
        _async_complete(Pointer(to=tmp))


# ===-----------------------------------------------------------------------===#
# AsyncRT C Shims
# ===-----------------------------------------------------------------------===#


def _init_asyncrt_chain(chain: MutPointer[_Chain, _]):
    external_call["KGEN_CompilerRT_AsyncRT_InitializeChain", NoneType](chain)


def _del_asyncrt_chain(chain: MutPointer[_Chain, _]):
    external_call["KGEN_CompilerRT_AsyncRT_DestroyChain", NoneType](chain)


def _async_and_then(hdl: AnyCoroutine, chain: MutPointer[_Chain, _]):
    external_call["KGEN_CompilerRT_AsyncRT_AndThen", NoneType](
        _coro_resume_fn, chain, hdl
    )


def _async_execute[T: AnyType](handle: AnyCoroutine, desired_worker_id: Int):
    external_call["KGEN_CompilerRT_AsyncRT_Execute", NoneType](
        _coro_resume_fn, handle, desired_worker_id
    )


# ===-----------------------------------------------------------------------===#
# Callbacks
# ===-----------------------------------------------------------------------===#


comptime Callback = def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None
"""The C ABI AsyncRT runs a type-erased task through: `callback(handle)`."""


def _call[F: def() -> None](handle: MutOpaquePointer[MutUntrackedOrigin]):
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
](handle: MutOpaquePointer[MutUntrackedOrigin]):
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
            .unsafe_origin_cast[MutUntrackedOrigin]()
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
](handle: MutOpaquePointer[MutUntrackedOrigin]):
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
            .unsafe_origin_cast[MutUntrackedOrigin]()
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


def create_task(
    var handle: Coroutine[...], out task: Task[handle.T, handle.origins]
):
    """Runs the coroutine as a task on the AsyncRT Runtime.

    This function creates a task from a coroutine and schedules it for execution
    on the async runtime. The task will execute asynchronously without blocking
    the current execution context.

    Args:
        handle: The coroutine to execute as a task. Ownership is transferred.

    Returns:
        The `task` output parameter is initialized with the created task.
    """
    var ctx = handle._get_ctx[_AsyncContext]()
    _init_asyncrt_chain(_AsyncContext.get_chain(ctx))
    ctx[].callback = _AsyncContext.complete
    task = Task(handle^)
    _async_execute[handle.T](task._handle._handle, desired_worker_id=-1)


def _create_task(
    var handle: Coroutine[...],
    *,
    desired_worker_id: Int,
    out task: Task[handle.T, handle.origins],
):
    """Runs the coroutine as a task on the AsyncRT Runtime with a worker affinity hint.

    Package-private variant of `create_task` that accepts a `desired_worker_id`
    so that callers can pin the task to a CPU worker with affinity for a
    particular device. Pass the return value of `task_id_for_device` here;
    pass -1 to get the same behavior as the public `create_task`.

    This is intentionally not part of the public API. Use `create_task` for
    unaffinitized launches. Use this function only when you have a concrete
    reason to pin to a specific worker (e.g. NUMA-aware GPU collective dispatch).

    Args:
        handle: The coroutine to execute as a task. Ownership is transferred.
        desired_worker_id: A preferred AsyncRT worker thread index. The runtime
            may ignore this hint if the requested worker is unavailable.

    Returns:
        The `task` output parameter is initialized with the created task.
    """
    var ctx = handle._get_ctx[_AsyncContext]()
    _init_asyncrt_chain(_AsyncContext.get_chain(ctx))
    ctx[].callback = _AsyncContext.complete
    task = Task(handle^)
    _async_execute[handle.T](task._handle._handle, desired_worker_id)


# ===-----------------------------------------------------------------------===#
# Task
# ===-----------------------------------------------------------------------===#


struct Task[T: Deinitable, origins: OriginSet](not Movable):
    """Represents an asynchronous task that will produce a value of the specified type.

    A Task encapsulates a coroutine that is executing asynchronously and will eventually
    produce a result. Tasks can be awaited in async functions or waited on in synchronous code.

    Parameters:
        T: The type of value that this task will produce when completed.
        origins: The set of origins for the coroutine wrapped by this task.
    """

    var _handle: Coroutine[Self.T, Self.origins]
    """The underlying coroutine that executes the task."""

    var _result: Self.T
    """Storage for the result value produced by the task."""

    def __init__(out self, var handle: Coroutine[Self.T, Self.origins]):
        """Initializes a task with a coroutine.

        Takes ownership of the provided coroutine and sets up the task to receive
        its result when completed.

        Args:
            handle: The coroutine to execute as a task. Ownership is transferred.
        """
        self._handle = handle^
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(self._result)
        )
        self._handle._set_result_slot(Pointer(to=self._result))

    def get(self) -> ref[self._result] Self.T:
        """Gets the task's result value. Calling this on an incomplete task is
        undefined behavior.

        Returns:
            A reference to the result value produced by the task.
        """
        return self._result

    def __deinit__(deinit self):
        """Destroys the memory associated with a task. This must be manually
        called when a task goes out of scope.
        """
        var ctx = self._handle._get_ctx[_AsyncContext]()
        _del_asyncrt_chain(_AsyncContext.get_chain(ctx))
        self._handle^._unsafe_force_deinit()

    @inline(.always)
    def __await__(self) -> ref[self.get()] Self.T:
        """Suspends the current async function until the task completes and its
        result becomes available. This function must be force inlined into the
        calling async function.

        This method enables the use of the '__await' keyword with Task objects
        in async functions.

        Returns:
            A reference to the result value produced by the task.
        """

        var ctx = self._handle._get_ctx[_AsyncContext]()

        @inline(.always)
        def await_body(cur_hdl: AnyCoroutine) {var}:
            _async_and_then(
                cur_hdl,
                _AsyncContext.get_chain(ctx),
            )

        _suspend_async(await_body)
        return self.get()

    def wait(self) -> ref[self.get()] Self.T:
        """Blocks the current thread until the future value becomes available.

        This method is used in synchronous code to wait for an asynchronous task
        to complete. Unlike `__await__`, this method does not suspend the current
        coroutine but instead blocks the entire thread.

        Returns:
            A reference to the result value produced by the task.
        """
        _async_wait(
            _AsyncContext.get_chain(self._handle._get_ctx[_AsyncContext]())
        )
        return self.get()


# ===-----------------------------------------------------------------------===#
# TaskGroup
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct TaskGroupContext(TrivialRegisterPassable):
    """Context structure for task group operations.

    This structure holds a callback function and a pointer to a TaskGroup,
    allowing asynchronous operations to interact with their parent TaskGroup
    when they complete.
    """

    comptime tg_callback_fn_type = def(mut TaskGroup) thin -> None
    """Type definition for callback functions that operate on TaskGroups."""

    var callback: Self.tg_callback_fn_type
    """Callback function to be invoked on the TaskGroup when an operation completes."""

    var task_group: Pointer[TaskGroup, MutUnsafeUntrackedOrigin]
    """Pointer to the TaskGroup that owns or is associated with this context."""


@__transparent_wrapper
struct _TaskGroupBox(Copyable, RegisterPassable):
    """This struct is a type-erased owning box for an opaque coroutine."""

    var handle: AnyCoroutine

    def __init__[T: Deinitable](out self, var coro: Coroutine[T, ...]):
        self.handle = coro^._take_handle()

    def __deinit__(deinit self):
        __mlir_op.`co.destroy`(self.handle)

    # FIXME(MSTDL-573): `List` requires copyability. Just crash here because it
    # should never get called.
    def __init__(out self, *, copy: Self):
        abort("_TaskGroupBox copy ctor should never get called")


struct TaskGroup(Defaultable):
    """A group of tasks that can be executed concurrently.

    TaskGroup manages a collection of coroutines that can be executed in parallel.
    It provides mechanisms to create, track, and wait for the completion of tasks.
    """

    var counter: Atomic[Int]
    """Atomic counter tracking the number of active tasks in the group."""

    var chain: _Chain
    """Chain used for asynchronous completion notification."""

    var tasks: List[_TaskGroupBox]
    """Collection of tasks managed by this TaskGroup."""

    def __init__(out self):
        """Initializes a new TaskGroup with an empty task list and initialized chain.
        """
        var chain = _Chain()
        _init_asyncrt_chain(Pointer(to=chain))
        self.counter = Atomic[Int](1)
        self.chain = chain
        self.tasks = List[_TaskGroupBox](capacity=16)

    def __deinit__(deinit self):
        """Cleans up resources associated with the TaskGroup."""
        _del_asyncrt_chain(Pointer(to=self.chain))

    @inline(.always)
    def _counter_decr(mut self) -> Int:
        var prev: Int = self.counter.fetch_sub(1)
        return prev - 1

    @staticmethod
    def _task_complete_callback(mut tg: TaskGroup):
        tg._task_complete()

    def _task_complete(mut self):
        if self._counter_decr() == 0:
            _async_complete(Pointer(to=self.chain))

    def create_task(
        mut self,
        # FIXME(MSTDL-722): Avoid accessing ._mlir_type here, use `NoneType`.
        var task: Coroutine[NoneType._mlir_type, ...],
    ):
        """Adds a new task to the TaskGroup for execution.

        Args:
            task: The coroutine to be executed as a task.
        """
        self._create_task(task^, desired_worker_id=-1)

    # Deprecated, use create_task() instead
    # Only sync_parallelize() uses this to pass desired_worker_id
    def _create_task(
        mut self,
        # FIXME(MSTDL-722): Avoid accessing ._mlir_type here, use `NoneType`.
        var task: Coroutine[NoneType._mlir_type, ...],
        desired_worker_id: Int = -1,
    ):
        # TODO(MOCO-771): Enforce that `task.origins` is a subset of
        # `Self.origins`.
        self.counter += 1
        task._get_ctx[TaskGroupContext]()[] = TaskGroupContext(
            Self._task_complete_callback,
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        _async_execute[NoneType](task._handle, desired_worker_id)
        self.tasks.append(_TaskGroupBox(task^))

    @staticmethod
    def await_body_impl(hdl: AnyCoroutine, mut task_group: Self):
        """Implementation of the await functionality for TaskGroup.

        Args:
            hdl: The coroutine handle to be awaited.
            task_group: The TaskGroup to be awaited.
        """
        _async_and_then(hdl, Pointer(to=task_group.chain))
        task_group._task_complete()

    @inline(.always)
    def __await__(mut self):
        """Makes TaskGroup awaitable in async contexts.

        This allows using '__await task_group' syntax in async functions.
        """

        @inline(.always)
        def await_body(cur_hdl: AnyCoroutine) {mut}:
            Self.await_body_impl(cur_hdl, self)

        _suspend_async(await_body)

    # FIXME: OriginSet isn't a first class type.  This API isn't very usable.
    def wait[origins: OriginSet = origin_of()._mlir_origin](mut self):
        """Waits for all tasks in the `TaskGroup` to complete.

        This is a blocking call that returns only when all tasks have finished.

        Parameters:
            origins: The origin set for the wait operation.
        """
        self._task_complete()
        _async_wait(Pointer(to=self.chain))
