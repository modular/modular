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

from std.sys.info import CompilationTarget
from .plugin import OpaquePointer, FunctionHandle, OutParam, ContextHandle
from .extensions.traits import try_extension
from max._plugin import MaxPluginForTarget
from std.collections import OptionalReg
from .buffer import Buffer, BufferView
from .context import Context, _comptime_assert_known_static_target
from .execution_config.gpu_execution_config import GPUExecutionConfiguration
from .kernel_args import UntypedKernelArgsSpan
from .queue import Queue
from .event import Event, EventFlags, EVENT_FLAG_NONE, Waitable
from .extensions.completion_flag import FlagCondition, RawPluginCompletionFlag
from .plugins import FlagHandle
from .status import STATUS_SUCCESS, STATUS_UNKNOWN_SYMBOL, HALError
from std.atomic import Atomic
from std.ffi import _Global
from std.memory import (
    ArcPointer,
    Pointer,
    MaybeUninit,
)
from std.os import abort
from std.reflection import SourceLocation, call_location
from max.gpu.host import (
    ExecutionConfig,
    LaunchAttribute,
)
from max.gpu.host._launch_args import DeviceFunctionWrapper


def _new_stream_id_counter() -> Int64:
    return 0


comptime _NEXT_STREAM_ID = _Global[
    "MODULAR_HAL_NEXT_STREAM_ID", _new_stream_id_counter
]


def _next_stream_id() -> Int:
    try:
        return Int(
            Atomic[Int64].fetch_add(_NEXT_STREAM_ID.get_or_create_ptr(), 1)
        )
    except e:
        abort(t"failed to allocate a HAL stream id: {e}")


struct Stream[target: CompilationTarget](Deinitable, Movable):
    """An in-order command stream bound to a context.

    Operations submitted to a Stream complete in submission order. Each op
    implicitly waits for the previous one to finish.

    Parameters:
        target: The compilation target this stream is set up for.
    """

    # ===-------------------------------------------------------------------===#
    # Comptime members
    # ===-------------------------------------------------------------------===#

    comptime MaxPlugin = MaxPluginForTarget[Self.target]

    comptime HALExtensions = Self.MaxPlugin.extensions

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _queue: Queue[Self.target]
    var _chain_event: Optional[Event[EVENT_FLAG_NONE]]
    var _queue_is_stream: Bool
    # Unlike the stream's address, the process never reuses an id.
    var _id: Int

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    def __init__(
        out self: Stream[Self.target],
        ref context: Context[Self.target],
        *,
        priority_hint: Int32 = 0,
    ) raises HALError:
        self._queue = Queue[Self.target](context, priority_hint=priority_hint)

        var is_stream = MaybeUninit[Bool]()
        var status = (
            context._core[]
            ._raw[]
            ._raw.base.queue_is_stream.get()(
                self._queue._handle, OutParam[Bool](to=is_stream)
            )
        )
        if status != STATUS_SUCCESS:
            var err = context._core[]._raw[].get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to query queue_is_stream: {err.message}"
                ),
            )
        self._queue_is_stream = is_stream.unsafe_assume_init()
        self._chain_event = None
        self._id = _next_stream_id()

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    def extensions[
        origin: ImmOrigin, //
    ](ref[origin] self) -> ref[origin] Self.HALExtensions:
        """Returns a ref to the HAL extension carrier object that
        lives on the `Device` this is peripherally derived from.

        Returns:
            An immutable ref to the extension carrier.
        """

        return self._queue.extensions()

    # ===-------------------------------------------------------------------===#
    # Internal helpers
    # ===-------------------------------------------------------------------===#

    def _chain_wait(mut self) raises HALError:
        """Waits on the chain event if a previous op has recorded one."""
        if self._queue_is_stream or not self._chain_event:
            return
        self._queue.wait_for_events(self._chain_event.value())

    def _chain_signal(mut self) raises HALError:
        """Records a fresh chain event after the just-submitted op."""
        if self._queue_is_stream:
            return
        self._chain_event = Optional(self._queue.record_event())

    @inline(.always)
    def _pack_and_launch_chained[
        HostArgs: TypeList[Trait=RegisterPassable, ...],
        //,
        Wrapper: DeviceFunctionWrapper,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        *Ts: AnyType,
    ](
        mut self,
        func: FunctionHandle,
        execution_config: Self.MaxPlugin.ExecutionConfigType,
        *args: *Ts,
        host_args: Tuple[*HostArgs] = (),
    ) raises HALError:
        """Packs and launches as `Queue._pack_and_launch` does, after all
        previous Stream ops."""
        self._chain_wait()
        self._queue._pack_and_launch[Wrapper, declared_arg_types](
            func, execution_config, *args, host_args=host_args
        )
        self._chain_signal()

    # ===-------------------------------------------------------------------===#
    # Stream operations
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def execute[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        ExecutionConfigType: ExecutionConfig,
        //,
        kernel: def(*args: *declared_arg_types) thin -> None,
        *Ts: AnyType,
    ](
        mut self,
        *args: *Ts,
        function: FunctionHandle,
        execution_config: ExecutionConfigType,
        location: Optional[SourceLocation] = None,
    ) raises HALError:
        """Enqueues `function`, the loaded `kernel`, with `args` as
        `execution_config` describes. Runs after all previous Stream ops.

        See `Queue.execute` for what `function` and `args` must be.

        Parameters:
            declared_arg_types: The kernel's declared argument types.
            ExecutionConfigType: The type of `execution_config`.
            kernel: The kernel `function` was compiled from.
            Ts: The argument types.

        Args:
            args: The kernel's arguments.
            function: The loaded function.
            execution_config: How to launch it.
            location: Where the launch was requested, for errors; the
                caller's location by default.

        Raises:
            If an argument can't be packed or the launch fails.
        """
        self._chain_wait()
        self._queue.execute[kernel](
            *args,
            function=function,
            execution_config=execution_config,
            location=location.or_else(call_location()),
        )
        self._chain_signal()

    @inline(.always)
    def compile_and_execute[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        ExecutionConfigType: ExecutionConfig,
        //,
        kernel: def(*args: *declared_arg_types) thin -> None,
        *Ts: AnyType,
    ](
        mut self,
        *args: *Ts,
        execution_config: ExecutionConfigType,
        location: Optional[SourceLocation] = None,
    ) raises HALError:
        """Compiles `kernel` for this stream's device, loads it, and enqueues
        it with `args` as `execution_config` describes. Runs after all
        previous Stream ops.

        See `Queue.execute` for how `kernel` stays loaded and what `args` and
        `execution_config` must be.

        Parameters:
            declared_arg_types: The kernel's declared argument types.
            ExecutionConfigType: The type of `execution_config`.
            kernel: The kernel to launch.
            Ts: The argument types.

        Args:
            args: The kernel's arguments.
            execution_config: How to launch it.
            location: Where the launch was requested, for errors; the
                caller's location by default.

        Raises:
            If `kernel` can't be loaded, an argument can't be packed or the
            launch fails.
        """
        self._chain_wait()
        self._queue.compile_and_execute[kernel](
            *args,
            execution_config=execution_config,
            location=location.or_else(call_location()),
        )
        self._chain_signal()

    def execute_raw_grid_block[
        attributes_origin: ImmOrigin
    ](
        mut self,
        func: FunctionHandle,
        grid: Tuple[UInt32, UInt32, UInt32],
        block: Tuple[UInt32, UInt32, UInt32],
        args: UntypedKernelArgsSpan,
        shared_mem_bytes: UInt32 = 0,
        attributes: Optional[
            ImmSpan[LaunchAttribute, attributes_origin]
        ] = Optional[ImmSpan[LaunchAttribute, ImmUnsafeUntrackedOrigin]](),
    ) raises HALError:
        """Enqueues a function execution. Runs after all previous Stream ops."""
        self._chain_wait()
        self._queue.execute_raw_grid_block(
            func,
            grid,
            block,
            args,
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes,
        )
        self._chain_signal()

    def execute_grid_block(
        mut self,
        func: FunctionHandle,
        execution_config: GPUExecutionConfiguration[
            has_cluster_dim=_,
            has_launch_attributes=_,
            has_constant_memory=_,
            has_asm=_,
            has_vendor_ir=_,
            has_ptxas_info=_,
            dumps=_,
        ],
        args: UntypedKernelArgsSpan,
    ) raises HALError:
        """Enqueues a function execution. Runs after all previous Stream ops."""
        self._chain_wait()
        self._queue.execute_grid_block(
            func,
            execution_config,
            args,
        )
        self._chain_signal()

    # Direction-specific transports. Callable directly for fine-grained
    # control, and the raw-host path (a bare pointer, not a `Buffer`) that
    # `copy` cannot express; `copy` (below) dispatches to these by residency.
    def copy_to_device(
        mut self,
        dst: BufferView,
        src: Pointer[mut=False, UInt8, _],
    ) raises HALError:
        """Host-to-device copy. Runs after all previous Stream ops."""
        self._chain_wait()
        self._queue.copy_to_device(dst, src)
        self._chain_signal()

    def copy_from_device(
        mut self,
        dst: Pointer[mut=True, UInt8, _],
        src: BufferView,
    ) raises HALError:
        """Device-to-host copy. Runs after all previous Stream ops."""
        self._chain_wait()
        self._queue.copy_from_device(dst, src)
        self._chain_signal()

    def copy_intra_device(
        mut self,
        dst: BufferView,
        src: BufferView,
    ) raises HALError:
        """Same-device buffer copy. Runs after all previous Stream ops."""
        self._chain_wait()
        self._queue.copy_intra_device(dst, src)
        self._chain_signal()

    def copy_inter_device(
        mut self,
        dst: BufferView,
        src: BufferView,
        src_context: ContextHandle,
    ) raises HALError:
        """Peer copy. Runs after all previous Stream ops, not the source's."""
        self._chain_wait()
        self._queue.copy_inter_device(dst, src, src_context)
        self._chain_signal()

    def set_memory(
        mut self,
        dst: BufferView,
        value: UInt8,
    ) raises HALError:
        """Sets every byte of `dst` to `value`. Runs after all previous Stream
        ops."""
        self._chain_wait()
        self._queue.set_memory(dst, value)
        self._chain_signal()

    def fill(
        mut self,
        dst: BufferView,
        value: UInt64,
        value_size: UInt64,
    ) raises HALError:
        """Fills `dst` with a repeated `value_size`-byte value. Runs after all
        previous Stream ops. `value_size` must be one of 1, 2, 4, or 8; a
        `value_size` of 1 is equivalent to `set_memory`."""
        self._chain_wait()
        self._queue.fill(dst, value, value_size)
        self._chain_signal()

    # ===-------------------------------------------------------------------===#
    # Unified copy
    # ===-------------------------------------------------------------------===#

    def copy(
        mut self,
        *,
        dst: Buffer[Self.target],
        src: Buffer[Self.target],
    ) raises HALError:
        """Buffer-to-buffer copy of `src` into the front of `dst`. Runs after
        all previous Stream ops.

        Transfers exactly `src.byte_size` bytes; `dst` must be at least that
        large, and any remaining tail of `dst` is left untouched. The transfer
        runs on this stream, so the device-resident operand it touches must
        reside on this stream's device — `dst` for a to-device or same-device
        copy, `src` for a device-to-pinned-host copy. A pinned host operand may
        come from any device's context. A device-to-device copy whose source is
        on another device is a peer copy that the caller must order against the
        source's producers itself.

        Args:
            dst: Destination buffer.
            src: Source buffer.
        """
        self._chain_wait()
        self._queue.copy(dst=dst, src=src)
        self._chain_signal()

    def wait_flag(
        mut self,
        flag: FlagHandle,
        value: UInt64,
        cond: FlagCondition,
    ) raises HALError:
        """Enqueues a wait until `flag` meets `cond` against `value`. Runs
        after all previous Stream ops.

        Args:
            flag: The flag to wait on, created by this stream's plugin.
            value: The target value. Keep it below 2^63: HIP compares flag
                values as signed.
            cond: The comparison, one the plugin reports.

        Raises:
            `STATUS_UNKNOWN_SYMBOL` if the stream's plugin has no completion
            flags, or the plugin's error if it refuses the wait.
        """
        _comptime_assert_known_static_target[Self.target]()
        comptime if Self.HALExtensions.has[RawPluginCompletionFlag]():
            if case .some(flags) = try_extension[RawPluginCompletionFlag](
                self.extensions()
            ):
                self._chain_wait()
                flags.wait(
                    self._queue._raw[],
                    self._queue._handle,
                    flag,
                    value,
                    cond,
                )
                self._chain_signal()
                return
        raise HALError(
            STATUS_UNKNOWN_SYMBOL,
            message="plugin does not export completion flags",
        )

    def signal_flag(mut self, flag: FlagHandle, value: UInt64) raises HALError:
        """Enqueues a write of `value` to `flag`. Runs after all previous
        Stream ops, and a host load or a wait that sees `value` also sees
        their writes.

        Args:
            flag: The flag to set, created by this stream's plugin. Only this
                stream signals it.
            value: The new value, not lower than an earlier one. Keep it below
                2^63: HIP compares flag values as signed.

        Raises:
            `STATUS_UNKNOWN_SYMBOL` if the stream's plugin has no completion
            flags, or the plugin's error if it refuses the signal.
        """
        _comptime_assert_known_static_target[Self.target]()
        comptime if Self.HALExtensions.has[RawPluginCompletionFlag]():
            if case .some(flags) = try_extension[RawPluginCompletionFlag](
                self.extensions()
            ):
                self._chain_wait()
                flags.queue_signal(
                    self._queue._raw[], self._queue._handle, flag, value
                )
                self._chain_signal()
                return
        raise HALError(
            STATUS_UNKNOWN_SYMBOL,
            message="plugin does not export completion flags",
        )

    def record_event[
        flags: EventFlags = EVENT_FLAG_NONE,
    ](mut self) raises HALError -> Event[flags]:
        """Returns an event signaled when all previous stream ops complete.

        Parameters:
            flags: Capability bitmask. Default `EVENT_FLAG_NONE` is intra-GPU
                only. Pass `EVENT_FLAG_CPU_VISIBLE` to enable host-side
                synchronization on the returned event.
        """
        return self._queue.record_event[flags]()

    def wait_for_events[
        *EventTypes: Waitable,
    ](mut self, *events: *EventTypes) raises HALError:
        """Inserts a wait for cross-stream events into the in-order chain.

        Accepts any combination of events with different flag combos.
        """
        self._queue.wait_for_events(*events)
        self._chain_signal()

    def enqueue_host_func[
        origin: MutOrigin
    ](
        mut self,
        func: def(OpaquePointer[origin]) thin -> None,
        user_data: OpaquePointer[origin],
    ) raises HALError:
        """Enqueues a host function callback. Runs after all previous Stream
        ops."""
        self._chain_wait()
        self._queue.launch_host_func(func, user_data)
        self._chain_signal()

    def synchronize(self) raises HALError:
        """Blocks the host until all submitted ops on this stream complete."""
        self._queue.synchronize()

    def native_handle(self) raises HALError -> OptionalReg[UInt64]:
        """Returns the backend stream/queue handle, or None if the underlying
        queue has none (a device with no OS-level stream object)."""
        return self._queue.native_handle()


def _is_same_stream(
    first: ArcPointer[Stream[_]], second: ArcPointer[Stream[_]]
) -> Bool:
    """Returns whether two `ArcPointer`s of streams, of any targets, share one
    `Stream` object.

    Args:
        first: The first stream.
        second: The second stream.

    Returns:
        True when both point at the same object.
    """
    # Compares the addresses of the shared objects, which are stable. The
    # address of an `ArcPointer` argument, or of a `Stream` argument, is not.
    return Int(Pointer(to=first[])) == Int(Pointer(to=second[]))
