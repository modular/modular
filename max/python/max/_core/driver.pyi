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
# GENERATED FILE, DO NOT EDIT MANUALLY!
# ===----------------------------------------------------------------------=== #

"""
MAX Driver Python bindings.

Provides low-level access to hardware devices and memory management.
"""

import enum
import os
import types
from collections.abc import Callable, Generator, Mapping, Sequence
from typing import Annotated, Any, overload

import max._core.dtype
import numpy
from numpy.typing import NDArray

class ArchitectureVersion:
    """
    Represents the architecture version of a device.

    The fields follow the vendor's own numbering, so compare versions only
    between devices with the same :attr:`Device.api`. A version supports
    ``==`` and hashing but not ordering, because a higher version is not
    always a newer or more capable part: ``gfx1100`` (RDNA3) is 11.0.0 and
    ``gfx950`` (CDNA4) is 9.5.0.
    """

    def __init__(self, major: int, minor: int, stepping: int = 0) -> None:
        """
        Creates an architecture version.

        Args:
            major: The major version.
            minor: The minor version.
            stepping: The stepping.
        """

    @property
    def major(self) -> int:
        """The major version."""

    @property
    def minor(self) -> int:
        """The minor version."""

    @property
    def stepping(self) -> int:
        """The stepping. Only AMD GPUs report a nonzero one."""

    def __eq__(self, arg: object, /) -> bool: ...
    def __hash__(self) -> int: ...

class Device:
    """
    Represents a compute device available for tensor operations.

    This is the base class for :class:`CPU` and :class:`Accelerator`.
    Do not instantiate this class directly; use :class:`CPU` for host
    devices and :class:`Accelerator` for any hardware accelerator.

    .. invisible-code-block: python

        from max import driver

    .. code-block:: python

        from max import driver

        cpu = driver.CPU()
        device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
    """

    def can_access(self, other: Device) -> bool:
        """
        Checks if this device can directly access memory of another device.

        .. invisible-code-block: python

             from max import driver

        .. skip: next if(driver.accelerator_count() < 2, reason="requires two accelerators")

        .. code-block:: python

             from max import driver

             gpu0 = driver.Accelerator(id=0)
             gpu1 = driver.Accelerator(id=1)

             if gpu0.can_access(gpu1):
                 print("GPU0 can directly access GPU1 memory.")

        Args:
            other: The other device to check peer access against.

        Returns:
            ``True`` if peer access is possible, ``False`` otherwise.
        """

    def synchronize(self) -> None:
        """
        Ensures all operations on this device complete before returning.

        Raises:
            ValueError: If any enqueued operations had an internal error.
        """

    @property
    def is_host(self) -> bool:
        """
        Whether this device is the CPU (host) device.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            device.is_host
        """

    @property
    def is_host_unified(self) -> bool:
        """
        Whether this device and the host draw from one physical memory pool.

        Reports hardware topology, so it does not predict whether a particular
        buffer is readable from the host.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            device.is_host_unified
        """

    @property
    def budgets_from_free_memory(self) -> bool:
        """
        Whether to budget long-lived memory from what is free after load.

        The device's driver declares it: long-lived memory, such as a KV
        cache, takes a share of what is free once a model has loaded, instead
        of a budget measured over warmup runs. It is ``False`` when the
        driver does not declare it.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            device.budgets_from_free_memory
        """

    @property
    def stats(self) -> Mapping[str, Any]:
        """
        Returns utilization data for the device.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            stats = device.stats

        Returns:
            A dictionary containing device utilization statistics.
        """

    @property
    def memory_manager_stats(self) -> Mapping[str, Any]:
        """
        MLRT memory-manager allocation statistics for the device.

        Keys: ``live_bytes``, ``peak_live_bytes``, ``max_request_bytes``,
        ``driver_fallbacks``, ``driver_fallback_bytes`` and
        ``request_sizes`` (distinct request sizes
        of at least 256 MiB since the last reset). Every count is zero when
        the memory manager is disabled.
        """

    def reset_memory_manager_peaks(self) -> None:
        """
        Restarts the memory manager's peak statistics from its live bytes, and clears the largest request, the recorded request sizes and the driver fallback counts.
        """

    @property
    def max_single_alloc_size(self) -> int:
        """Largest single contiguous allocation, in bytes."""

    def _allocation_range(self, address: int) -> tuple[int, int]:
        """
        Returns ``(base, size)`` of the driver allocation that contains ``address``.
        """

    @property
    def label(self) -> str:
        """
        Returns device label.

        Possible values are:

        - ``cpu`` for host devices.
        - ``gpu`` for accelerators.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            device.label
        """

    @property
    def api(self) -> str:
        """
        Returns the API used to program the device.

        Possible values are:

        - ``cpu`` for host devices.
        - ``cuda`` for NVIDIA GPUs.
        - ``hip`` for AMD GPUs.
        - ``metal`` for Apple GPUs.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            device.api
        """

    @property
    def architecture_name(self) -> str:
        """
        Returns the architecture name of the device.

        Examples of possible values:

        - ``gfx90a``, ``gfx942`` for AMD GPUs.
        - ``sm_80``, ``sm_86`` for NVIDIA GPUs.
        - CPU devices raise an exception.

        .. invisible-code-block: python

            from max import driver

        .. skip: next if(driver.accelerator_count() == 0, reason="requires an accelerator")

        .. code-block:: python

            from max import driver

            device = driver.Accelerator()
            device.architecture_name
        """

    @property
    def architecture_version(self) -> ArchitectureVersion:
        """
        Returns the architecture version as an :class:`ArchitectureVersion`.

        Compare versions instead of parsing :attr:`architecture_name`:

        - NVIDIA GPUs report the compute capability: ``sm_100a`` is 10.0.0.
        - AMD GPUs report the processor version: ``gfx950`` is 9.5.0 and
          ``gfx90a`` is 9.0.10.
        - Apple GPUs report the Apple silicon generation: an M5 is 5.0.0.

        A virtual device for compile-only mode whose target is an
        architecture name, such as ``sm_100a`` or ``gfx950``, reports the
        version of that architecture.

        Raises:
            ValueError: If the device is the CPU, if its API has no known
                numbering, or if its architecture name can't be read, as for
                a virtual device whose target is an alias such as ``mi355x``.

        .. invisible-code-block: python

            from max import driver

        .. skip: next if(driver.accelerator_count() == 0, reason="requires an accelerator")

        .. code-block:: python

            from max import driver

            device = driver.Accelerator()
            version = device.architecture_version
        """

    @property
    def model_name(self) -> str:
        """
        Returns the model name of the device.

        Examples of possible values:

        - ``NVIDIA H100 80GB HBM3`` for an H100.
        - ``NVIDIA B200`` for a B200.
        - ``AMD Instinct MI300X`` for an MI300X.
        - ``cpu`` for a CPU device.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            device.model_name
        """

    @property
    def id(self) -> int:
        """
        Returns a zero-based device id.

        For a CPU device this is always 0.
        For GPU accelerators this is the ID of the device relative to this host.
        Along with the ``label``, an ID can uniquely identify a device,
        such as ``gpu:0`` or ``gpu:1``.

        .. code-block:: python

            from max import driver

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            device_id = device.id

        Returns:
            The device ID.
        """

    @property
    def default_queue(self) -> DeviceQueue:
        """
        Returns the default queue for this device.

        The default queue is initialized when the device object is created.

        Returns:
            The default execution queue for this device.
        """

    @property
    def is_compatible(self) -> bool:
        """
        Returns whether this device is compatible with MAX.

        Returns:
            ``True`` if the device is compatible with MAX, ``False``
            otherwise.
        """

    def __unsafe_enqueue_py_host_func(self, fn: Callable) -> None:
        """
        Enqueues a Python callable to run on the host after preceding work.

        The callable runs on a driver thread once the device's default
        queue reaches this point, after all previously enqueued work has
        completed. It must not call any device APIs (per the
        ``cuLaunchHostFunc`` contract). Currently only supported on CUDA
        devices.

        This API is intentionally namespaced with a ``__unsafe_`` prefix
        to discourage casual use: there is no safety net for callbacks
        that capture state that outlives the compiled graph, and
        misuse can deadlock or corrupt memory.

        Args:
            fn (Callable[[], None]): A zero-argument callable.

        Raises:
            RuntimeError: If the underlying device does not support host
                callbacks, or if the driver rejects the enqueue.
        """

    def __unsafe_enqueue_async_py_host_func(
        self, fn: Callable, flag: CompletionFlag, value: int, cpu: CPU
    ) -> None:
        """
        Async kickoff variant of ``__unsafe_enqueue_py_host_func``.

        Like ``__unsafe_enqueue_py_host_func``, except the kickoff host
        node dispatches ``fn`` onto ``cpu``'s AsyncRT worker pool and
        returns immediately, so the GPU queue can proceed to
        subsequent nodes concurrently with ``fn`` running on an
        AsyncRT worker thread.

        When ``fn`` finishes, the worker atomic-stores ``value``
        (release ordering) to the 64-bit memory at ``flag``. Pair with
        ``DeviceQueue.wait_for_host_value(flag, value)`` on the same
        queue to gate the downstream consumer kernel.

        The trampoline keeps refcounts on ``flag``'s underlying MLRT
        allocation AND on ``cpu``'s AsyncRT CPUDevice, so neither can
        be released out from under the in-flight task even if the
        Python wrappers are GC'd between enqueue and signal.

        Args:
            fn (Callable[[], None]): A zero-argument callable.
            flag (CompletionFlag): The completion flag the worker will
                signal when ``fn`` returns.
            value (int): The 64-bit value to store on completion
                (matched against the
                ``wait_for_host_value(flag, value)`` consumer).
            cpu (CPU): The CPU device whose AsyncRT worker pool will
                execute ``fn``. Typically just ``max.driver.CPU()``;
                callers needing fine-grained scheduling can pass a
                specific CPU device.

        Raises:
            RuntimeError: If the underlying device does not support
                host callbacks, if the supplied ``cpu`` has no
                associated AsyncRT CPUDevice, or if the driver rejects
                the enqueue.
        """

    def __eq__(self, arg: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def _device_context_ptr(self) -> int:
        """Gets the device context pointer."""

    @staticmethod
    def cpu(id: int = 0) -> CPU:
        """
        Creates a CPU device.

        Args:
            id: The device ID. Currently ignored.
        """

class Accelerator(Device):
    """
    Represents any hardware accelerator attached to the host.

    The graph compiler reaches CUDA, HIP, Metal and plugin-provided
    backends alike through this one device class. Use
    ``isinstance(device, Accelerator)`` to mean "any non-CPU device",
    and :attr:`api` to tell the concrete backends apart.

    .. invisible-code-block: python

        from max import driver

    .. skip: next if(driver.accelerator_count() == 0, reason="requires an accelerator")

    .. code-block:: python

        from max import driver

        device = driver.Accelerator()
        first = driver.Accelerator(id=0)

    Args:
        id: The zero-based ID of the accelerator to select. Defaults to
            -1, which selects the first available accelerator.

    Raises:
        ValueError: If the device cannot be created, for example when no
            compatible accelerator is available.
    """

    def __init__(self, id: int = -1) -> None: ...

class CPU(Device):
    """
    A host (CPU) device.

    .. code-block:: python

        from max import driver

        device = driver.CPU()
        device_id = device.id

    Args:
        id: The device ID. Defaults to 0.
    """

    def __init__(self, id: int = 0) -> None: ...

class CompletionFlag:
    """
    A 64-bit completion flag that the host signals and a device queue waits on.

    Pair with :meth:`DeviceQueue.wait_for_host_value` or the
    ``runtime.wait_host_value`` graph op to gate downstream GPU work on a
    host-produced result without a second queue or a blocking host
    callback.

    Requires a CUDA, HIP or Metal :class:`Device`; other backends
    raise ``RuntimeError``.

    .. invisible-code-block: python

        from max import driver

    .. skip: next if(driver.accelerator_count() == 0 or driver.Accelerator().api != "cuda", reason="requires a CUDA device")

    .. code-block:: python

        from max.driver import Accelerator, CompletionFlag

        flag = CompletionFlag(Accelerator())
        assert flag.load() == 0  # initialized to zero

    Args:
        device: A CUDA, HIP or Metal device.
    """

    def __init__(self, device: Device) -> None: ...
    def reset(self) -> None:
        """
        Clears the flag back to ``0``.

        Don't reset while a wait on the flag is pending; doing so is
        undefined behavior. Don't signal a lower value without a reset
        in between.
        """

    def signal(self, value: int) -> None:
        """
        Release-ordered store of ``value`` to the flag.

        Pairs with a queued device wait on the flag (or a host-side
        acquire ``load``).

        Primary intended use is priming the flag at setup time so
        the first captured-graph replay's ``runtime.wait_host_value``
        passes immediately, before any async kickoff has run.
        Direct Python signalling on the hot path is usually a
        mistake; prefer the async-host-func trampoline, which
        signals from its AsyncRT worker.

        Args:
            value: The 64-bit value to store.
        """

    def load(self) -> int:
        """
        Acquire-ordered load of the current flag value.

        Pairs with a release-ordered store on the producer side.

        Returns:
            The current 64-bit flag value.
        """

    @property
    def _unsafe_ptr(self) -> int:
        """
        Raw 64-bit address of the underlying ``M::Driver::CompletionFlag``.

        Intended for packing into a graph-op payload buffer
        (such as for ``runtime.wait_host_value``); parallels the
        trampoline/user_data pointers returned by
        ``__unsafe_pack_py_host_func`` for ``runtime.launch_host_func``.

        The caller must keep this ``CompletionFlag`` Python object
        alive for the duration of any graph execution that
        references the pointer; the underlying allocation is
        freed when the last ref to the wrapper is dropped. The
        leading underscore marks this as an escape hatch with no
        safety net.
        """

class DeviceEvent:
    """
    Provides access to an event object.

    An event can be used to wait for the GPU execution to reach a certain
    point on the given queue.

    For example, create an event, record it on the default queue, and
    wait for the queue to reach it:

    .. code-block:: python

        from max import driver

        device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
        event = driver.DeviceEvent(device)
        device.default_queue.record_event(event)
        event.synchronize()

    Args:
        device: The device on which to create the event.
        enable_timing: If ``True``, enables GPU timing on this event.
            Events created with ``enable_timing=True`` can be used with
            :meth:`elapsed_time` to measure GPU execution time.
            Defaults to ``False``.

    Raises:
        ValueError: If event creation failed.
    """

    def __init__(self, device: Device, enable_timing: bool = False) -> None: ...
    def synchronize(self) -> None:
        """
        Ensures all operations on this queue complete before returning.

        Raises:
            ValueError: If any enqueued operations had an internal error.
        """

    def is_ready(self) -> bool:
        """
        Returns whether this event is ready.

        Returns:
            ``True`` if the event is complete, ``False`` otherwise.

        Raises:
            ValueError: If querying the event status returned an error.
        """

    def elapsed_time(self, end_event: DeviceEvent) -> float:
        """
        Returns the elapsed GPU time in milliseconds between this event and ``end_event``.

        Both events must have been created with ``enable_timing=True``
        and recorded on a queue before calling this method. The end
        event must be synchronized before calling this method.

        For example, time the GPU work enqueued between two recorded events:

        .. invisible-code-block: python

            from max import driver

        .. skip: next if(driver.accelerator_count() == 0 or driver.Accelerator().api not in ("cuda", "hip"), reason="requires a CUDA or HIP device")

        .. code-block:: python

            from max import driver

            device = driver.Accelerator()
            start = driver.DeviceEvent(device, enable_timing=True)
            end = driver.DeviceEvent(device, enable_timing=True)

            queue = device.default_queue
            queue.record_event(start)
            # ... GPU work ...
            queue.record_event(end)
            end.synchronize()

            elapsed_ms = start.elapsed_time(end)

        Args:
            end_event: The ending event.

        Returns:
            The elapsed time in milliseconds.

        Raises:
            RuntimeError: If either event was not created with timing
                enabled, or if the events have not been recorded.
        """

    def __eq__(self, arg: object, /) -> bool: ...

class LaunchTraceEntry:
    """
    One operation recorded by ``max.driver.begin_launch_trace``.

    Describes a kernel launch, memory copy, or memset enqueued on a
    device stream. Only the field group matching ``kind`` is
    meaningful; the other groups hold zero values. ``stream_index``
    identifies which stream enqueued the operation, so entries from
    different streams can be told apart in the single enqueue-ordered
    list. ``semantic_hash`` is a deterministic hash of the launch
    parameters that excludes memory addresses, so it is stable across
    runs and suitable for change-detection in tests.
    """

    class OperationKind(enum.Enum):
        """The kind of operation a trace entry describes."""

        KERNEL_LAUNCH = 0
        """A compute kernel launched on the device."""

        MEMCPY = 1
        """A memory copy between device or host locations."""

        MEMSET = 2
        """A region of memory filled with a value."""

    class MemcpyKind(enum.Enum):
        """The direction of a memcpy entry."""

        NONE = 0
        """Not a memcpy; the entry is a kernel launch or memset."""

        HTOD = 1
        """Host-to-device copy."""

        DTOH = 2
        """Device-to-host copy."""

        DTOD = 3
        """Device-to-device copy."""

    @property
    def kind(self) -> LaunchTraceEntry.OperationKind:
        """The kind of operation this entry represents."""

    @property
    def name(self) -> str:
        """
        The kernel name, or the driver API name for copies/memsets (such as ``cuMemcpyHtoD``).
        """

    @property
    def semantic_hash(self) -> int:
        """Deterministic, address-free hash of the operation parameters."""

    @property
    def grid_x(self) -> int:
        """X dimension of the launch grid, in blocks."""

    @property
    def grid_y(self) -> int:
        """Y dimension of the launch grid, in blocks."""

    @property
    def grid_z(self) -> int:
        """Z dimension of the launch grid, in blocks."""

    @property
    def block_x(self) -> int:
        """X dimension of each thread block."""

    @property
    def block_y(self) -> int:
        """Y dimension of each thread block."""

    @property
    def block_z(self) -> int:
        """Z dimension of each thread block."""

    @property
    def shared_mem_bytes(self) -> int:
        """Bytes of dynamic shared memory requested by the launch."""

    @property
    def stream_index(self) -> int:
        """
        Identifies the stream this operation was enqueued on, assigned in first-seen order within a trace.
        """

    @property
    def memcpy_kind(self) -> LaunchTraceEntry.MemcpyKind:
        """The copy direction; ``NONE`` unless ``kind`` is ``MEMCPY``."""

    @property
    def memcpy_byte_size(self) -> int:
        """Bytes copied; zero unless ``kind`` is ``MEMCPY``."""

    @property
    def memset_byte_size(self) -> int:
        """Bytes written; zero unless ``kind`` is ``MEMSET``."""

    @property
    def memset_value(self) -> int:
        """The fill value; zero unless ``kind`` is ``MEMSET``."""

    @property
    def memset_value_size(self) -> int:
        """
        Element size of the fill value in bytes; zero unless ``kind`` is ``MEMSET``.
        """

class DeviceQueue:
    """
    Provides access to a queue of execution on a device.

    A queue represents a sequence of operations that will be executed in order.
    Multiple queues on the same device can execute concurrently.

    .. code-block:: python

        from max import driver
        device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
        queue = device.default_queue
        new_queue = driver.DeviceQueue(device)
    """

    def __init__(self, device: Device) -> None:
        """
        Creates a new queue of execution associated with the device.

        Args:
            device: The device to create the queue on.
        """

    def synchronize(self) -> None:
        """
        Ensures all operations on this queue complete before returning.

        Raises:
            ValueError: If any enqueued operations had an internal error.
        """

    @overload
    def record_event(self) -> DeviceEvent:
        """
        Records an event on this queue.

        Returns:
            A new event that will be signaled when all operations
            submitted to this queue before this call have completed.

        Raises:
            ValueError: If recording the event failed.
        """

    @overload
    def record_event(self, event: DeviceEvent) -> None:
        """
        Records an existing event on this queue.

        Args:
            event: The event to record on this queue.

        Raises:
            ValueError: If recording the event failed.
        """

    @overload
    def wait_for(self, stream: DeviceQueue) -> None:
        """
        Ensures all operations on the other queue complete before future work submitted to this queue is scheduled.

        Args:
            stream: The queue to wait for.
        """

    @overload
    def wait_for(self, device: Device) -> None:
        """
        Ensures all operations on the device's default queue complete before future work submitted to this queue is scheduled.

        Args:
            device: The device whose default queue to wait for.
        """

    def wait_for_host_value(self, flag: CompletionFlag, value: int) -> None:
        """
        Stalls the queue until ``flag`` holds at least ``value``.

        Wraps the MLRT ``DeviceStream::enqueueWaitOnFlag`` primitive
        (CUDA's ``cuStreamWaitValue64``). Typically paired with
        ``Device.__unsafe_enqueue_async_py_host_func`` to gate
        downstream GPU work on a host-side AsyncRT task that signals
        ``flag`` when it finishes -- a queue-internal sync that
        avoids a host ``synchronize()`` and captures cleanly into a
        CUDA graph as a wait-value node.

        While the wait is pending, the thread that signals ``flag`` must
        not block on this queue first: no ``synchronize()``, no copy into
        or out of pageable host memory, and don't drop ``flag``. Each of
        those waits for the queue, which is waiting for the flag.

        Args:
            flag: The completion flag to wait on.
            value: The 64-bit value to wait for. Keep values below
                2**63: HIP compares them as signed.

        Raises:
            RuntimeError: If the underlying device does not support
                stream memory ops, or if the driver rejects the
                enqueue.
        """

    def __unsafe_enqueue_async_py_host_func(
        self, fn: Callable, flag: CompletionFlag, value: int, cpu: CPU
    ) -> None:
        """
        Queue-targeted variant of ``Device.__unsafe_enqueue_async_py_host_func``.

        Enqueues a kickoff host node on **this** queue that dispatches ``fn``
        onto ``cpu``'s AsyncRT worker pool and returns immediately. When ``fn``
        finishes, the worker atomic-stores ``value`` (release ordering) to the
        64-bit memory at ``flag``. Pair with
        ``DeviceQueue.wait_for_host_value(flag, value)`` on a consumer queue
        to gate downstream GPU work.

        Use this overload when you need the host callback to run on a side
        queue concurrently with the model queue's forward pass; the
        ``Device`` overload always targets the default queue and therefore
        serializes against any other default-queue work. As of this
        writing no production caller dispatches via this queue
        overload -- ``StructuredOutputOverlapState.enqueue_async_callback``
        intentionally lands on the device default queue so the
        trampoline's ``flag.reset()`` is naturally ordered against the
        next iter's captured-graph wait. The queue variant is exposed
        as future-facing API and exercised by the GPU integration test
        (``test_structured_output_overlap_gpu.py``).

        Args:
            fn (Callable[[], None]): A zero-argument callable.
            flag (CompletionFlag): The completion flag the worker will
                signal when ``fn`` returns.
            value (int): The 64-bit value to store on completion.
            cpu (CPU): The CPU device whose AsyncRT worker pool will
                execute ``fn``.

        Raises:
            RuntimeError: If the underlying device does not support host
                callbacks, if the supplied ``cpu`` has no associated AsyncRT
                CPUDevice, or if the driver rejects the enqueue.
        """

    @property
    def device(self) -> Device:
        """The device this queue is executing on."""

    def _device_context_ptr(self) -> int:
        """Gets the AsyncRT DeviceContext pointer for this specific queue."""

    @property
    def native_stream_handle(self) -> int:
        """
        The native stream handle as an integer, or ``0`` if there is none.

        The handle is the CUDA ``CUstream`` / HIP ``hipStream_t``; ``0`` means
        the stream has no native handle (such as a CPU device). Native code
        outside MLRT can use the handle to order its own work against this
        stream, for example by recording a CUDA event on it. The handle
        remains owned by this stream; do not destroy it.

        Returns:
            The native stream handle, or ``0`` if there is none.
        """

    def __eq__(self, arg: object, /) -> bool: ...

def accelerator_count() -> int:
    """Returns the number of accelerator devices available."""

def begin_launch_trace() -> None:
    """
    Starts a process-global recording of enqueued device operations.

    Records kernel launches, memory copies, and memsets across **all**
    streams into one enqueue-ordered list, clearing any previous trace.
    No stream or device handle is needed, so work enqueued on streams the
    caller does not hold (such as a compiled graph's internal stream) is still
    captured. Only CUDA and HIP devices record entries; on other devices the
    trace is always empty. Intended for tests and debugging: pair with
    ``take_launch_trace`` to assert which device work a code path enqueues
    and on which stream.
    """

def take_launch_trace() -> list[LaunchTraceEntry]:
    """
    Stops the global recording and returns the recorded entries.

    Returns:
        list[LaunchTraceEntry]: The operations enqueued since
        ``begin_launch_trace``, in enqueue order across all streams.
        Each entry's ``stream_index`` identifies its stream.
    """

def __unsafe_pack_py_host_func(fn: Callable) -> tuple[int, int]:
    """
    Packs a Python callable into a `(trampoline_ptr, user_data_ptr)` pair.

    The returned integers are suitable for passing to
    ``MLRT::DeviceStream::enqueueHostFunc`` (and, by extension, to the
    ``runtime.launch_host_func`` custom op). The trampoline is a C ABI
    ``void(void*)`` function; ``user_data_ptr`` owns a heap allocation
    holding the Python callable.

    Ownership transfers to the caller: the user-data pointer MUST be
    consumed by exactly one ``enqueue_host_func`` invocation, which
    causes the trampoline to free it after calling the callable.
    Discarding the pair without enqueueing leaks the callable.

    Args:
        fn (Callable[[], None]): A zero-argument callable.

    Returns:
        tuple[int, int]: ``(trampoline_ptr, user_data_ptr)`` as integers.
    """

def set_virtual_device_count(count: int) -> None:
    """
    Sets the number of virtual devices for device creation.

    When ``count`` is greater than 0, device creation returns virtual
    devices for GPU APIs, and device enumeration reports this count. This
    allows creating devices for GPU configurations beyond the current
    hardware.

    Args:
        count: The number of virtual devices. Set to 0 to disable
            virtual device mode.
    """

def get_virtual_device_count() -> int:
    """
    Gets the current virtual device count.

    Returns:
        The number of virtual devices, or 0 if virtual device mode is
        disabled.
    """

def is_virtual_device_mode() -> bool:
    """
    Checks if virtual device mode is currently enabled.

    Returns:
        ``True`` if virtual device mode is enabled (``count > 0``),
        ``False`` otherwise.
    """

def enable_all_peer_access() -> None:
    """
    Enables peer-to-peer memory access between all available GPU pairs.

    This must be called before any collective operations (allreduce,
    broadcast, and similar) that require direct GPU-to-GPU memory access.
    It is safe to call multiple times; the underlying runtime caches
    the result after the first successful enablement.

    Raises:
        RuntimeError: If P2P access cannot be enabled between any GPU pair.
    """

def set_virtual_device_api(api: str) -> None:
    """
    Sets the target API for virtual devices in compile-only mode.

    This specifies which GPU API virtual devices use for compilation,
    such as ``"cuda"``, ``"hip"``, or ``"metal"``. Must be called
    before creating virtual devices via
    :func:`~max.driver.set_virtual_device_count`.

    Args:
        api: The target API string, such as ``"cuda"`` for NVIDIA,
            ``"hip"`` for AMD, or ``"metal"`` for Apple.
    """

def get_virtual_device_api() -> str:
    """
    Gets the current target API for virtual devices.

    Returns:
        The target API string, or an empty string if not set.
    """

def set_virtual_device_target_arch(arch: str) -> None:
    """
    Sets the target GPU architecture for virtual devices in compile-only mode.

    This specifies the GPU architecture that virtual devices target
    when compiling code, such as ``"sm_80"`` or ``"sm_90"``. Must be
    called before creating virtual devices via
    :func:`~max.driver.set_virtual_device_count`.

    Args:
        arch: The target GPU architecture string, such as ``"sm_80"``
            for Ampere/A100 or ``"sm_90"`` for Hopper/H100.
    """

def get_virtual_device_target_arch() -> str:
    """
    Gets the current target GPU architecture for virtual devices.

    Returns:
        The target GPU architecture string, or an empty string if not
        set.
    """

def set_virtual_cpu_target(cpu: str) -> None:
    """
    Sets the CPU target for host-independent kernel codegen.

    Set this before any CPU kernel is compiled. CPU kernels compiled
    afterwards target this CPU, so the kernel cache can be shipped to,
    and reused on, a host with a different CPU. Mirrors
    :func:`set_virtual_device_target_arch` for GPUs.

    Args:
        cpu: An LLVM target-CPU name, such as ``x86-64-v3`` or
            ``neoverse-n1``; ``generic``, for the most portable baseline
            of the host architecture family (``x86-64`` on x86_64, the
            armv8-a baseline on AArch64, an error for other families);
            or an empty string, which restores host-CPU codegen.
            ``native`` is rejected because it would compile for the
            host's CPU.
    """

def get_virtual_cpu_target() -> str:
    """
    Gets the current virtual CPU target.

    Returns:
        The CPU target string, or an empty string if not set (host CPU).
    """

class Usage(enum.Flag):
    """
    Allocation-intent descriptor for :obj:`Buffer`.

    Flags compose with ``|`` and are tested with ``in``. ``max.driver``
    owns the flag set and its per-backend mapping.
    """

    _boundary_: enum.FlagBoundary = ...

    _flag_mask_: int = 3

    _singles_mask_: int = 3

    _all_bits_: int = 7

    _inverted_: None = None

    DEFAULT = 0
    """
    The allocation Buffer performs today: device memory for a non-host device, ordinary host memory for the CPU.
    """

    STAGING = 1
    """
    Host memory for staging transfers to and from the given device. May be page-locked, depending on the backend.
    """

    UNTRACKED = 2
    """
    Memory opting out of host side hazard tracking. Useless unless paired with STAGING.
    """

class HostHazardError(RuntimeError): ...

class HostHazardCompletion:
    """
    A completion shared by host hazard tracked resources.

    Internal to max.driver's hazard tracking. Facilitates ordering of host
    access to resources.

    .. code-block:: python

        import numpy as np

        from max import driver
        from max.dtype import DType

        device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
        staging = driver.Buffer(
            DType.float32, [4], device=device, usage=driver.Usage.STAGING
        )
        host = np.zeros(4, dtype=np.float32)
        source = driver.Buffer.from_numpy(host).to(device)

        # Record a token on the queue that will signal the copy, then
        # stamp it onto every buffer that submission touched.
        staging.inplace_copy_from(source)

        # The host read waits on that token without draining the device.
        value = staging[0].item()
    """

    @staticmethod
    def record_on(queue: DeviceQueue) -> HostHazardCompletion:
        """
        Records an event on ``queue`` for the work already submitted to it.

        Args:
            queue (DeviceQueue): The queue whose submitted work to record.

        Returns:
            HostHazardCompletion: A completion that resolves when that work
            finishes.
        """

    @staticmethod
    def poisoned(queue: DeviceQueue, error: str) -> HostHazardCompletion:
        """
        Creates a completion that raises instead of waiting.

        For a producer that failed after enqueuing work, so a later host
        access reports the failure rather than trusting unfinished bytes.

        Args:
            queue (DeviceQueue): The queue the failed work was submitted to.
            error (str): The producer's rendered error.

        Returns:
            HostHazardCompletion: A poisoned completion.
        """

    def is_ready(self) -> bool:
        """
        Returns whether the recorded work has finished.

        A poisoned completion reports ready: waiting on it raises rather
        than blocking, so it can never hold up a caller.

        Returns:
            bool: Whether the work has finished.
        """

    def wait(self) -> None:
        """
        Blocks until the recorded work finishes.

        Raises:
            HostHazardError: If the completion is poisoned, carrying the
                producer's error.
        """

    def poison(self, message: str) -> None:
        """
        Marks the completion failed, so every later wait raises.

        Args:
            message (str): The producer's error, reported by the raise.
        """

class Buffer:
    """
    A multi-dimensional buffer allocated on a device.

    Allocates memory onto a given device with the provided shape and dtype.
    Buffers can be sliced to provide strided views of the underlying memory,
    but any buffers input into model execution must be contiguous.

    Supports numpy-style slicing but does not currently support setting
    items across multiple indices.

    .. code-block:: python

        from max import driver
        from max.dtype import DType

        cpu_buffer = driver.Buffer(shape=[2, 3], dtype=DType.float32)

    .. code-block:: python

        from max import driver
        from max.dtype import DType

        device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
        device_buffer = driver.Buffer(shape=[2, 3], dtype=DType.float32, device=device)

    Args:
        dtype: The data type of buffer elements.
        shape: The buffer shape as a sequence of positive, non-zero
            integers.
        device: The device to allocate the buffer on. Defaults to the
            CPU.
        stream: The queue to associate the buffer with.
        usage: The allocation intent, see :obj:`Usage`. Defaults to
            ``Usage.DEFAULT``.
    """

    @overload
    def __init__(
        self,
        dtype: max._core.dtype.DType,
        shape: Sequence[int],
        device: Device | None = None,
        usage: Usage = Usage.DEFAULT,
    ) -> None: ...
    @overload
    def __init__(
        self,
        dtype: max._core.dtype.DType,
        shape: Sequence[int],
        stream: DeviceQueue,
        usage: Usage = Usage.DEFAULT,
    ) -> None: ...
    @overload
    def __init__(
        self, shape: Annotated[NDArray, dict(writable=False)], device: Device
    ) -> None: ...
    @property
    def device(self) -> Device:
        """The device on which the buffer is resident."""

    @property
    def stream(self) -> DeviceQueue:
        """The stream to which the buffer is bound."""

    @property
    def dtype(self) -> max._core.dtype.DType:
        """The data type of the buffer elements."""

    @property
    def element_size(self) -> int:
        """The size of the element type in bytes."""

    @property
    def is_contiguous(self) -> bool:
        """
        Whether the buffer is contiguously allocated in memory.

        Returns ``False`` if the buffer is a non-contiguous slice.

        Currently, some situations that are contiguous are considered
        non-contiguous for the purposes of the engine, such as when a
        buffer has negative steps.
        """

    @property
    def strides(self) -> tuple:
        """
        How far apart consecutive elements are, per dimension.

        Counted in elements, not bytes.

        Slicing does not move any data, so a slice keeps its parent's
        strides. Narrow a 10-wide buffer to 6 columns and it still takes
        10 elements to reach the next row:

        .. code-block:: python

            parent = driver.Buffer(shape=[8, 10], dtype=DType.uint8)
            rows = parent[:, :6]
            rows.shape          # (8, 6)
            rows.strides        # (10, 1) -- still 10 to the next row
            rows.is_contiguous  # False

        A buffer must be contiguous to be passed into model execution.
        """

    @property
    def is_host(self) -> bool:
        """
        Whether the buffer is host-resident.

        Returns ``False`` for GPU buffers and ``True`` for CPU buffers.

        .. code-block:: python

            from max import driver
            from max.dtype import DType

            cpu_buffer = driver.Buffer(shape=[2, 3], dtype=DType.bfloat16, device=driver.CPU())

            print(cpu_buffer.is_host)
        """

    @property
    def num_elements(self) -> int:
        """
        Returns the number of elements in this buffer.

        Rank-0 buffers have 1 element by convention.
        """

    @property
    def rank(self) -> int:
        """The rank of the buffer."""

    @property
    def shape(self) -> tuple:
        """The shape of the buffer."""

    def contiguous(self) -> Buffer:
        """Creates a contiguous copy of the buffer."""

    def copy(self, device: Device | None = None) -> Buffer:
        """
        Creates a deep copy on an optionally given device.

        If ``device`` is ``None`` (the default), a copy is created on the
        same device.

        .. code-block:: python

            from max import driver
            from max.dtype import DType

            cpu_buffer = driver.Buffer(shape=[2, 3], dtype=DType.bfloat16, device=driver.CPU())
            cpu_copy = cpu_buffer.copy()

        .. code-block:: python

            from max import driver
            from max.dtype import DType

            device = driver.Accelerator() if driver.accelerator_count() else driver.CPU()
            cpu_buffer = driver.Buffer(shape=[2, 3], dtype=DType.bfloat16, device=driver.CPU())
            device_copy = cpu_buffer.copy(device=device)

        Args:
            device: The device to create the copy on. Defaults to ``None``
                (same device).

        Returns:
            A new buffer that is a copy of this buffer.
        """

    @staticmethod
    def mmap(
        filename: os.PathLike,
        dtype: max._core.dtype.DType,
        shape: Sequence[int],
        mode: numpy._MemMapModeKind = "copyonwrite",
        offset: int = 0,
    ) -> Buffer:
        """
        Creates a memory-mapped buffer from a binary file on disk.

        The constructor argument semantics follow those of
        ``numpy.memmap``.
        """

    def inplace_copy_from(self, src: Buffer) -> None:
        """
        Copies the contents of another buffer into this one.

        These buffers may be on different devices.
        Requires that both buffers are contiguous and have the same size.
        """

    @staticmethod
    def from_dlpack(array: Any, *, copy: bool | None = None) -> Buffer:
        """
        Creates a buffer from an object implementing the DLPack protocol.

        This usually does not result in a copy, and the producer of the object
        retains ownership of the underlying memory.

        Args:
            array: An object that implements the DLPack protocol.
            copy: Whether to create a copy of the data. Defaults to ``None``.

        Returns:
            A new buffer that views or copies the DLPack data.
        """

    @staticmethod
    def from_numpy(arr: numpy.ndarray) -> Buffer:
        """
        Creates a buffer from a NumPy array on the host device.

        The underlying data is not copied unless the array is noncontiguous.
        If it is, a contiguous copy is returned.

        Args:
            arr: The NumPy array to convert.

        Returns:
            A new buffer that views or copies the NumPy array data.
        """

    def item(self) -> Any:
        """
        Returns the scalar value at a given location.

        Currently implemented only for zero-rank buffers. The return type is
        converted to a Python built-in type.
        """

    @staticmethod
    def scalar(
        value: Any, dtype: max._core.dtype.DType, device: Device | None = None
    ) -> Buffer:
        """
        Creates a scalar value of a given dtype and value.

        Args:
            value: The scalar value.
            dtype: The data type of the scalar.
            device: The device to allocate the buffer on. Defaults to
                ``None``, which allocates the buffer on the CPU.

        Returns:
            A new rank-0 buffer holding the scalar value.
        """

    @overload
    def to(self, device: Device, *, after: DeviceEvent | None = None) -> Buffer:
        """
        Returns a buffer that's guaranteed to be on the given device.

        The buffer is only copied if the requested device is different from the
        device upon which the buffer is already resident. A buffer on another
        queue of the same device becomes a view on the default queue, ordered
        after ``after``.

        Args:
            device (Device): The device to move the buffer to.
            after (DeviceEvent, optional): Recorded on the buffer's current
                queue. Required when the result is a view.

        Raises:
            ValueError: If the result is a view and ``after`` is not given.
        """

    @overload
    def to(
        self, devices: Sequence[Device], *, after: DeviceEvent | None = None
    ) -> list[Buffer]:
        """
        Returns a list of buffers that are guaranteed to be on the given devices.

        The buffers are only copied if the requested devices are different from the
        device upon which the buffer is already resident.
        """

    def to_numpy(self) -> numpy.ndarray:
        """
        Converts the buffer to a numpy array.

        If the buffer is on the host (CPU), the NumPy array aliases the
        existing memory. Otherwise, it is copied to the host device.

        Returns:
            A NumPy array containing the buffer data.
        """

    @property
    def pinned(self) -> bool:
        """
        Whether the allocation landed in the device's host memory space. Ask ``usage`` for what was requested.
        """

    @property
    def usage(self) -> Usage:
        """Allocation intent. Slices and views report their parent's usage."""

    @property
    def _host_hazard_tracked(self) -> bool:
        """Whether the allocation is instrumented for host hazard tracking."""

    def view(
        self, dtype: max._core.dtype.DType, shape: Sequence[int] | None = None
    ) -> Buffer:
        """
        Returns a new buffer with the given type and shape that shares the underlying memory.

        If ``shape`` is not given, it is deduced by resizing the last axis to fit
        the new dtype. A rank-0 buffer has no axis to resize, so it keeps shape
        ``()`` and only accepts a dtype of the same size. A ``ValueError`` is raised
        when no shape can be deduced.
        """

    def memset(self, value: int) -> None:
        """
        Fills the buffer's bytes in place with a repeated byte value.

        The fill is enqueued on the buffer's device stream. Contiguous slices
        are supported and only their bytes are changed. The value is a byte
        pattern, not a typed element value; zero clears every byte.

        Args:
            value: The byte value, between 0 and 255 inclusive.

        Raises:
            ValueError: If the buffer is not contiguous, is a sub-byte slice
                that does not start and end on whole bytes, or the value is
                outside the byte range.
        """

    @staticmethod
    def zeros(
        shape: Sequence[int],
        dtype: max._core.dtype.DType,
        device: Device | None = None,
        usage: Usage = Usage.DEFAULT,
    ) -> Buffer:
        """
        Allocates a buffer with all elements initialized to zero.

        Args:
            shape: The shape of the buffer.
            dtype: The data type of the buffer.
            device: The device to allocate the buffer on. Defaults to
                ``None`` (CPU).
            usage: The allocation intent, see :obj:`Usage`. Defaults to
                ``Usage.DEFAULT``.

        Returns:
            A new buffer filled with zeros.
        """

    def __dlpack__(
        self, *, stream: int | None = None, **kwargs
    ) -> types.CapsuleType:
        """Implements part of the DLPack contract."""

    def __dlpack_device__(self) -> tuple:
        """Implements part of the DLPack contract."""

    def __getitem__(self, idx: int | slice | Sequence[int | slice]) -> Buffer:
        """
        Gets a buffer slice.

        Supports full numpy-style slicing. Invocations
        using only integer-based indexes will return zero-rank buffers.
        """

    def __setitem__(
        self, idx: int | slice | Sequence[int | slice], value: Any
    ) -> None:
        """Sets an item in the buffer."""

    def _aligned(self, alignment: int | None = None) -> bool:
        """Returns whether the buffer is aligned to the desired alignment."""

    @overload
    @staticmethod
    def _from_dlpack(arg: object, /) -> Buffer: ...
    @overload
    @staticmethod
    def _from_dlpack(
        arg0: types.CapsuleType, arg1: Device, arg2: int, /
    ) -> Buffer: ...
    def _iterate_indices(self) -> Generator[Sequence[int]]: ...
    def _view(
        self, dtype: max._core.dtype.DType, shape: Sequence[int]
    ) -> Buffer: ...
    def _inplace_copy_from(self, src: Buffer) -> None: ...
    def _data_ptr(self) -> int:
        """Gets the memory address of the buffer data. Internal use only."""

    def _driver_buffer_handle(self) -> int:
        """
        Returns a new driver C API handle to this buffer's memory.

        The result is an ``M_DriverBuffer *`` address. Internal use only.
        The handle holds its own reference to the memory, so the memory
        stays allocated until both the buffer and the handle are gone. The
        caller owns the handle and releases it with ``M_DriverBufferDestroy``
        from this same library; another copy of the driver cannot use it.

        Raises:
            ValueError: If the buffer is strided, empty, a sub-byte slice
                that is not byte-aligned, borrowed, or host-hazard tracked.
                A borrowed buffer, such as a graph-capture output, does not
                own its memory, so no handle could keep it alive. A tracked
                buffer is refused because a copy through the handle is not
                ordered after pending host access to it.
        """

    def _stamp_read(self, completion: HostHazardCompletion) -> None:
        """Add a read completion to the buffer. Internal use only."""

    def _stamp_write(self, completion: HostHazardCompletion) -> None:
        """Add a write completion to the buffer. Internal use only."""

def _batch_inplace_copy(dsts: Sequence[Buffer], srcs: Sequence[Buffer]) -> None:
    """
    Batched copy of ``srcs`` into ``dsts``.

    Sources may be host, pinned, same-device or peer memory in any mix. One
    submission only orders the writes on its own stream, so destinations are
    grouped by device and submitted one batch per device. Identical pairs
    (``dst is src``) are skipped. All buffers must have matching sizes.
    """

def _batch_copy_rows(
    dsts: Sequence[Buffer],
    srcs: Sequence[Buffer],
    dst_rows: Sequence[int],
    src_rows: Sequence[int],
) -> None:
    """
    Copies one row of each source buffer into its destination buffer.

    Pair ``i`` copies row ``src_rows[i]`` of ``srcs[i]`` into row
    ``dst_rows[i]`` of ``dsts[i]``. The four sequences must have the same
    length. Every buffer must be contiguous, untracked and of rank at least
    one. Row indices must be in bounds for the leading axis. Each pair's rows
    must have the same byte size. Zero-byte rows and pairs naming the same
    memory are skipped. Destinations are grouped by device and submitted one
    batch per device.
    """

class _ChunkedStagingRegion:
    """
    A host mapping made device-accessible in chunks.

    Page-locking a multi-hundred-GiB range in one call is slow, and above
    1 TiB it fails outright. This maps the range once, faults it in across
    parallel workers, and registers it in chunks while they run ahead.

    Not a :obj:`Buffer`: a ``Buffer`` promises a range the device addresses
    in a single transfer, and a transfer crossing a chunk boundary here
    fails. Callers work from :obj:`address` and keep each transfer inside
    one ``row_bytes`` row, which no chunk boundary splits.

    With ``driver_alloc``, each chunk is instead its own pinned host
    allocation from the GPU driver, which the kernel cannot migrate during
    memory compaction. The chunks are then not contiguous, so callers work
    from :obj:`chunk_addresses`.

    Releases on garbage collection: drains the device, unregisters every
    chunk, then unmaps (or frees every driver-allocated chunk).

    Internal to ``max``; no compatibility guarantee.

    Args:
        byte_size (int): Total bytes to map. Must be a positive multiple of ``row_bytes``.
        row_bytes (int): Row width no chunk boundary may fall inside.
        device (Device): GPU/Accelerator the range is made accessible to. Must not be CPU.
        threads (int, optional): Parallel page-touch workers. Defaults to 16. Unused with ``driver_alloc``.
        chunk_bytes (int, optional): Registration granularity, rounded up to whole rows and pages. Defaults to 512 MiB.
        driver_alloc (bool, optional): Allocate each chunk as pinned host memory from the GPU driver instead of registering one host mapping. Defaults to False.
        mlock_pages (bool, optional): ``mlock`` the registered mapping. Not allowed with ``driver_alloc``. Defaults to False.

    Raises:
        ValueError: If ``device`` is a CPU device, any size is zero, or ``byte_size`` is not a multiple of ``row_bytes``.
        RuntimeError: If registering or allocating a chunk fails.
    """

    def __init__(
        self,
        byte_size: int,
        row_bytes: int,
        device: Device,
        threads: int = 16,
        chunk_bytes: int = 536870912,
        driver_alloc: bool = False,
        mlock_pages: bool = False,
    ) -> None: ...
    @property
    def address(self) -> int:
        """
        Base host address, valid until this is released. Raises for a ``driver_alloc`` region, which has no single base.
        """

    @property
    def chunk_addresses(self) -> list[int]:
        """
        Host address of each chunk, in order; chunk ``i`` holds region bytes ``[i * chunk_bytes, (i + 1) * chunk_bytes)``.
        """

    @property
    def driver_alloc(self) -> bool: ...
    @property
    def mlocked(self) -> bool: ...
    @property
    def byte_size(self) -> int: ...
    @property
    def row_bytes(self) -> int: ...
    @property
    def chunk_bytes(self) -> int:
        """The requested ``chunk_bytes`` rounded up to whole rows and pages."""

    @property
    def num_chunks(self) -> int: ...
    @property
    def device(self) -> Device: ...

def _release_buffers_to_borrowed(buffers: Sequence[Buffer]) -> list[Buffer]:
    """Convert owning buffers into borrowed wrappers over the same storage."""

class SymmetricPool:
    """
    A driver-owned symmetric multicast pool shared by a set of devices.

    The pool is a single fixed-capacity allocation, created once per device
    set and registered in the driver. It outlives this handle: dropping the
    Python object does not free device memory, and two handles for the same
    devices refer to the same allocation.

    Not constructible directly. Use :meth:`allocate()` once during session
    setup, and :meth:`lookup()` afterwards.
    """

    @staticmethod
    def allocate(devices: Sequence[Device], byte_size: int) -> SymmetricPool:
        """
        Allocates the pool over ``devices`` and registers it in the driver.

        Args:
            devices (Sequence[Device]): The devices to span, at least two,
                in any order.
            byte_size (int): Usable bytes per device. The driver rounds
                the real allocation up to the multicast granularity.

        Returns:
            SymmetricPool: The newly registered pool.

        Raises:
            RuntimeError: If a pool is already registered for these
                devices, fewer than two devices are given, a device lacks
                multicast support, or the allocation fails.
        """

    @staticmethod
    def lookup(devices: Sequence[Device]) -> SymmetricPool | None:
        """
        Returns the pool registered for ``devices``, or ``None``.

        A registry read, never an allocation.

        Args:
            devices (Sequence[Device]): The devices the pool spans.

        Returns:
            SymmetricPool | None: The registered pool, if any.
        """

    @staticmethod
    def is_supported(devices: Sequence[Device]) -> bool:
        """
        Returns whether ``devices`` can back a multicast pool.

        Answers before any memory is committed. A device that cannot
        report its capability counts as unsupported.

        Args:
            devices (Sequence[Device]): The devices a pool would span.

        Returns:
            bool: True when every device supports multicast.
        """

    @property
    def byte_size(self) -> int:
        """Usable bytes per device; the views are exactly this long."""

    def unicast_view(self, device: Device) -> Buffer:
        """
        Returns the device's own view of the pool as a flat ``uint8`` buffer.

        The buffer is non-owning; the driver owns the memory. Retype a
        sub-region with :meth:`Buffer.view()`.

        Args:
            device (Device): One of the devices the pool spans.

        Returns:
            Buffer: A flat ``uint8`` view, ``byte_size`` bytes long.

        Raises:
            RuntimeError: If ``device`` is not one the pool spans.
        """

    def multicast_view(self, device: Device) -> Buffer:
        """
        Returns the multicast alias the switch reduces through.

        Only meaningful to a kernel issuing multimem instructions; host
        loads and stores through it are undefined.

        Args:
            device (Device): One of the devices the pool spans.

        Returns:
            Buffer: A flat ``uint8`` view, ``byte_size`` bytes long.
        """
