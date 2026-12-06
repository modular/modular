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
from .plugin import (
    RawDriver,
    OutParam,
    EventHandle,
    QueueHandle,
    FunctionHandle,
    ContextHandle,
)
from .plugins import M_driver_queue_execute_config_gpu
from max._plugin import MaxPluginForTarget
from .buffer import Buffer, BufferView
from .context import Context
from .memory import _enqueue_copy
from .event import Event, EventFlags, EVENT_FLAG_NONE, Waitable, _EventInner
from .status import (
    STATUS_SUCCESS,
    HALError,
)
from std.collections import Array, OptionalReg
from std.memory import (
    ArcPointer,
    OpaquePointer,
    Pointer,
    MaybeUninit,
)
from std.reflection import SourceLocation, call_location, reflect
from max.gpu.host import (
    ClusterExecutionConfig,
    ExecutionConfig,
    GridBlockExecutionConfig,
)
from max.gpu.host import LaunchAttribute
from max.gpu.host.nvidia import LaunchAttributeHolderExecutionConfig
from max.gpu.host._launch_args import DeviceFunctionWrapper
from .execution_config import (
    ConstantMemoryMappingExecutionConfig,
    check_config_fields_launchable,
)
from .execution_config.gpu_execution_config import GPUExecutionConfiguration
from .kernel_args import _is_kernel_arg, UntypedKernelArgsSpan


@fieldwise_init
struct Queue[target: CompilationTarget](Deinitable, Movable):
    """A command queue bound to a context.

    Parameters:
        target: The compilation target this queue is set up for.
    """

    # ===-------------------------------------------------------------------===#
    # Comptime members
    # ===-------------------------------------------------------------------===#

    comptime MaxPlugin = MaxPluginForTarget[Self.target]

    comptime HALExtensions = Self.MaxPlugin.extensions

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _handle: QueueHandle
    var _raw: ArcPointer[RawDriver]
    var _context: Context[Self.target]

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @staticmethod
    def _create(
        out _self: ArcPointer[Self], context: Context[Self.target]
    ) raises HALError:
        _self = ArcPointer(Self(context))

    @doc_hidden
    def __init__(
        out self: Queue[Self.target],
        ref context: Context[Self.target],
    ) raises HALError:
        self._context = context
        self._raw = context._core[]._raw

        ref raw = context._core[]._raw[]

        var queue_handle_uninit = MaybeUninit[QueueHandle]()
        var status = raw._raw.base.queue_create.get()(
            context._core[]._handle,
            OutParam[QueueHandle](to=queue_handle_uninit),
        )

        if status != STATUS_SUCCESS:
            var err = raw.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to create queue: {err.message}"),
            )

        self._handle = queue_handle_uninit.unsafe_assume_init()

    def __deinit__(deinit self):
        try:
            self._raw[].destroy_queue(self._context[].handle(), self._handle)
        except e:
            print("warning: destroy_queue failed:", e)

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    def extensions(
        imm self,
    ) -> ref[
        ImmOrigin(origin_of(self._context[]._extensions))
    ] Self.HALExtensions:
        """Returns a ref to the HAL extension carrier object that
        lives on the `Device` this is peripherally derived from.

        Returns:
            An immutable ref to the extension carrier.
        """

        return self._context[].extensions()

    @inline(.always)
    def execute[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        ExecutionConfigType: ExecutionConfig,
        //,
        kernel: def(*args: *declared_arg_types) thin -> None,
        *Ts: AnyType,
    ](
        self,
        *args: *Ts,
        function: FunctionHandle,
        execution_config: ExecutionConfigType,
        location: Optional[SourceLocation] = None,
    ) raises HALError:
        """Enqueues `function`, the loaded `kernel`, with `args` as
        `execution_config` describes.

        `function` must be loaded from `kernel` compiled behind the plugin's
        `FunctionWrapper`, and stay loaded until the launch completes. Every
        argument must already be on this queue's device: a
        `DeviceMemoryHandle`, such as a `Buffer` or `BufferView`, fills a
        pointer argument with its device address, and any other argument is
        a `DevicePassable` value, such as a fixed-width scalar, a device
        pointer or a `TileTensor`, encoded as `kernel` declares it. `Int` and
        `UInt` are a compile-time error, since their width differs between
        host and device.

        The MAX plugin's `ArgPacker` packs the arguments and its `enqueue`
        launches them. The default `enqueue` takes grid/block configs whose
        dimensions are all in `[1, Int32.max]`; a plugin's own `enqueue`
        decides what else it takes, and a config it can't launch fails to
        compile. A grid/block config that can hold constant memory mappings
        is a compile-time error too, since they don't reach the launch, and
        so is a cluster or launch-attribute config on a device that can't
        launch them.

        Totally ordered with respect to other operations within this queue
        if backed by a stream.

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
        comptime assert Ts.length == declared_arg_types.length, String(
            "the kernel takes ",
            declared_arg_types.length,
            " arguments but the launch passes ",
            Ts.length,
        )
        comptime for i in range(Ts.length):
            comptime assert _is_kernel_arg[Ts[i]](), String(
                "argument #",
                i,
                " of type '",
                reflect[Ts[i]].name(),
                "' is neither a `DeviceMemoryHandle` nor `DevicePassable`",
            )
            comptime assert not (Ts[i] == Int or Ts[i] == UInt), String(
                "argument #",
                i,
                (
                    " is an `Int` or `UInt`, whose width differs between host"
                    " and device; use a fixed-width type such as `Int32` or"
                    " `Int64`"
                ),
            )

        try:
            self._pack_and_launch[
                Self.MaxPlugin.FunctionWrapper,
                declared_arg_types,
                "HAL `Queue.execute`",
            ](function, execution_config, *args)
        except e:
            raise HALError(
                e.status,
                message=location.or_else(call_location()).prefix(e.message),
            )

    @doc_hidden
    @inline(.always)
    def _pack_and_launch[
        ExecutionConfigType: ExecutionConfig,
        HostArgs: TypeList[Trait=RegisterPassable, ...],
        //,
        Wrapper: DeviceFunctionWrapper,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        api_name: StringLiteral,
        *Ts: AnyType,
    ](
        self,
        func: FunctionHandle,
        execution_config: ExecutionConfigType,
        *args: *Ts,
        host_args: Tuple[*HostArgs] = (),
        var attributes: List[LaunchAttribute] = [],
    ) raises HALError:
        """Packs `args` with the plugin's `ArgPacker` and launches `func` as
        `execution_config` describes.

        Every typed launch ends here, from `execute` and from the
        `DeviceContext` and plugin launches that reach the MAX plugin's
        `enqueue`, so the launch-support checks and the packed bytes' lifetime
        live in one place.

        Parameters:
            ExecutionConfigType: The type of `execution_config`.
            HostArgs: The types of the host-layout arguments.
            Wrapper: The wrapper `func`'s kernel was compiled behind.
            declared_arg_types: The kernel's declared argument types.
            api_name: The launch API, for error messages.
            Ts: The argument types.

        Args:
            func: The loaded function.
            execution_config: How to launch it.
            args: The kernel's arguments.
            host_args: Arguments that follow `args`, passed with their host
                layout, such as a capturing closure.
            attributes: Launch attributes to apply, such as a cluster
                dimension.

        Raises:
            If an argument can't be packed, or the MAX plugin's `enqueue`
            refuses the config or fails to launch.
        """
        comptime if conforms_to(ExecutionConfigType, GridBlockExecutionConfig):
            check_config_fields_launchable[ExecutionConfigType, api_name]()

        comptime if conforms_to(ExecutionConfigType, ClusterExecutionConfig):
            comptime assert conforms_to(
                Self.MaxPlugin.ExecutionConfigType,
                ClusterExecutionConfig,
            ), "cluster launch is not supported on this device"

        # A config that can hold constant memory is refused above.
        comptime if conforms_to(
            ExecutionConfigType, LaunchAttributeHolderExecutionConfig
        ) and not conforms_to(
            ExecutionConfigType, ConstantMemoryMappingExecutionConfig
        ):
            comptime assert conforms_to(
                Self.MaxPlugin.ExecutionConfigType,
                LaunchAttributeHolderExecutionConfig,
            ), "this target does not support launch attributes"

        var config = Self.MaxPlugin._normalize_config(
            execution_config, Span(attributes)
        )
        var packed = Self.MaxPlugin.ArgPacker.pack[Wrapper, declared_arg_types](
            self._context[], *args, host_args=host_args
        )
        Self.MaxPlugin.enqueue(self, func, packed, config)
        # `enqueue` may only have queued the launch; keep the packed bytes
        # alive until it returns.
        _ = packed^

    @inline(.always)
    def compile_and_execute[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        ExecutionConfigType: ExecutionConfig,
        //,
        kernel: def(*args: *declared_arg_types) thin -> None,
        *Ts: AnyType,
    ](
        self,
        *args: *Ts,
        execution_config: ExecutionConfigType,
        location: Optional[SourceLocation] = None,
    ) raises HALError:
        """Compiles `kernel` for this queue's device, loads it, and enqueues
        it with `args` as `execution_config` describes.

        The context compiles and loads `kernel` behind the plugin's
        `FunctionWrapper` on first use and keeps it loaded, so later launches
        reuse it. See the overload that takes a loaded function for what
        `args` and `execution_config` must be.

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
        var loc = location.or_else(call_location())
        var func: FunctionHandle
        try:
            func = self._context[].compile_function_inline[
                Self.MaxPlugin.FunctionWrapper.wrap[kernel]
            ]()
        except e:
            raise HALError(e.status, message=loc.prefix(e.message))
        self.execute[kernel](
            *args,
            function=func,
            execution_config=execution_config,
            location=loc,
        )

    # TODO: revisit all of these when we get to queue dependency ordering
    def execute_raw_grid_block[
        attributes_origin: ImmOrigin
    ](
        self,
        func: FunctionHandle,
        grid: Tuple[UInt32, UInt32, UInt32],
        block: Tuple[UInt32, UInt32, UInt32],
        args: UntypedKernelArgsSpan,
        shared_mem_bytes: UInt32 = 0,
        attributes: Optional[
            ImmSpan[LaunchAttribute, attributes_origin]
        ] = Optional[ImmSpan[LaunchAttribute, ImmUntrackedOrigin]](),
    ) raises HALError:
        """
        Enqueue an execution of the passed function as a kernel on this queue.

        Totally ordered with respect to other operations within this queue
        if backed by a stream.
        """
        self._raw[].execute_function(
            self._handle,
            func,
            M_driver_queue_execute_config_gpu(
                grid=grid,
                block=block,
                shared_mem_bytes=shared_mem_bytes,
                attributes=attributes,
            ),
            args,
        )

    def execute_grid_block(
        self,
        func: FunctionHandle,
        execution_config: GPUExecutionConfiguration[
            has_cluster_dim=_,
            has_launch_attributes=_,
            has_constant_memory=_,
        ],
        args: UntypedKernelArgsSpan,
    ) raises HALError:
        """
        Enqueue an execution of the passed function as a kernel on this queue.

        Totally ordered with respect to other operations within this queue
        if backed by a stream.
        """
        var grid_dim = execution_config.get_grid_dim()
        var block_dim = execution_config.get_block_dim()

        var attribute_span = Optional[
            ImmSpan[LaunchAttribute, origin_of(execution_config)]
        ]()
        comptime if execution_config.has_launch_attributes:
            if execution_config.attributes:
                attribute_span = Optional(
                    execution_config.get_launch_attributes()
                )
        comptime if execution_config.has_cluster_dim:
            var cluster_dim = execution_config.get_cluster_dim()
            debug_assert(
                cluster_dim.x() == 1
                and cluster_dim.y() == 1
                and cluster_dim.z() == 1,
                "a cluster dimension must be a launch attribute",
            )
        comptime if execution_config.has_constant_memory:
            debug_assert(
                len(execution_config.constant_memory) == 0,
                "constant memory mappings don't reach the launch",
            )

        var gpu_config = M_driver_queue_execute_config_gpu(
            grid=Tuple(
                UInt32(grid_dim.x()), UInt32(grid_dim.y()), UInt32(grid_dim.z())
            ),
            block=Tuple(
                UInt32(block_dim.x()),
                UInt32(block_dim.y()),
                UInt32(block_dim.z()),
            ),
            shared_mem_bytes=UInt32(
                execution_config.get_near_compute_scratchpad_usage()
            ),
            attributes=attribute_span,
        )
        self._raw[].execute_function(self._handle, func, gpu_config, args)

    # Direction-specific transports. Callable directly for fine-grained
    # control, and the raw-host path (a bare pointer, not a `Buffer`) that
    # `copy` cannot express; `copy` (below) dispatches to these by residency.
    def copy_to_device(
        self,
        dst: BufferView,
        src: Pointer[mut=False, UInt8, _],
    ) raises HALError:
        """
        Explicit host-to-device copy of `dst.byte_size` bytes into `dst`.
        Enqueues on this queue. Totally ordered with respect to other
        operations within this queue if backed by a stream.
        """
        self._raw[].copy_to_device(self._handle, dst._view, src)

    def copy_from_device(
        self,
        dst: Pointer[mut=True, UInt8, _],
        src: BufferView,
    ) raises HALError:
        """
        Explicit device-to-host copy of `src.byte_size` bytes from `src`.
        Enqueues on this queue. Totally ordered with respect to other
        operations within this queue if backed by a stream.
        """
        self._raw[].copy_from_device(self._handle, dst, src._view)

    def copy_intra_device(
        self,
        dst: BufferView,
        src: BufferView,
    ) raises HALError:
        """
        Same-device copy of `dst.byte_size` bytes from `src` into `dst`.
        Enqueues on this queue. Totally ordered with respect to other
        operations within this queue if backed by a stream.
        """
        debug_assert(
            src.byte_size() >= dst.byte_size(),
            "copy_intra_device source view smaller than destination",
        )
        self._raw[].copy_intra_device(self._handle, dst._view, src._view)

    def copy_inter_device(
        self,
        dst: BufferView,
        src: BufferView,
        src_context: ContextHandle,
    ) raises HALError:
        """
        Peer copy of `dst.byte_size` bytes from `src` on `src_context`'s
        device into `dst`. Not ordered against work on the source device.
        """
        debug_assert(
            src.byte_size() >= dst.byte_size(),
            "copy_inter_device source view smaller than destination",
        )
        self._raw[].copy_inter_device(
            self._handle, dst._view, src._view, src_context
        )

    def launch_host_func[
        origin: MutOrigin
    ](
        self,
        func: def(OpaquePointer[origin]) thin -> None,
        user_data: OpaquePointer[origin],
    ) raises HALError:
        """Enqueues a host function callback (e.g. cuLaunchHostFunc)."""
        self._raw[].queue_launch_host_func(self._handle, func, user_data)

    def set_memory(
        self,
        dst: BufferView,
        value: UInt8,
    ) raises HALError:
        """
        Set every byte of `dst` to `value`. Enqueues on this queue. Sets
        `dst.byte_size` bytes.
        """
        self._raw[].set_memory(self._handle, dst._view, value)

    def fill(
        self,
        dst: BufferView,
        value: UInt64,
        value_size: UInt64,
    ) raises HALError:
        """
        Fill `dst` with a repeated `value_size`-byte `value`. Enqueues on this
        queue. Fills `dst.byte_size` bytes. `value_size` must be one of 1, 2, 4,
        or 8; a `value_size` of 1 is equivalent to `set_memory`.
        """
        self._raw[].fill(self._handle, dst._view, value, value_size)

    # ===-------------------------------------------------------------------===#
    # Unified copy
    # ===-------------------------------------------------------------------===#

    def copy(
        self,
        *,
        dst: Buffer[Self.target],
        src: Buffer[Self.target],
    ) raises HALError:
        """Enqueues a buffer-to-buffer copy of `src` into the front of `dst`.

        Transfers exactly `src.byte_size` bytes; `dst` must be at least that
        large, and any remaining tail of `dst` is left untouched. The transfer
        runs on this queue, so the device-resident operand it touches must
        reside on this queue's device — `dst` for a to-device or same-device
        copy, `src` for a device-to-pinned-host copy. A pinned host operand is
        only a host pointer and may come from any device's context. A
        device-to-device copy whose source is on another device is a peer copy;

        Args:
            dst: Destination buffer.
            src: Source buffer.
        """
        _enqueue_copy(
            self._raw,
            self._handle,
            self._context[]._core[]._device[].id,
            dst=dst,
            src=src,
        )

    def record_event[
        flags: EventFlags = EVENT_FLAG_NONE,
    ](self, out event: Event[flags]) raises HALError:
        """Creates a fresh event, records it on this queue's timeline, and
        returns it.

        The returned event is signaled when all operations enqueued on the
        queue before this call have completed.

        Parameters:
            flags: Capability bitmask. Default `EVENT_FLAG_NONE` is intra-GPU
                only — the cheapest path. Pass `EVENT_FLAG_CPU_VISIBLE` to
                enable host-side `synchronize()` / `is_ready()` calls.
        """
        var event_handle = self._raw[].create_event(
            self._context[]._core[]._handle, flags
        )
        event = Event[flags](
            _EventInner(
                _handle=event_handle,
                _context_handle=self._context[]._core[]._handle,
                _raw=self._raw,
            )
        )
        self._raw[].record_event(self._handle, event._inner[]._handle)

    def wait_for_events[
        *EventTypes: Waitable,
    ](self, *events: *EventTypes) raises HALError:
        """Enqueues a wait for the given events on this queue.

        Accepts any combination of events with different flag combos.
        """
        comptime n = events.__len__()

        comptime if n == 0:
            return

        var handles = Array[EventHandle, n](
            fill_with_unrolled=lambda [i: Int]() -> EventHandle: events[
                i
            ]._handle()
        )
        self._raw[].wait_for_events(
            self._handle, handles.unsafe_ptr(), UInt32(n)
        )

    def synchronize(self) raises HALError:
        """
        Totally ordered with respect to other operations within this queue
        if backed by a stream.
        """
        self._raw[].synchronize_queue(self._handle)

    def native_handle(self) raises HALError -> OptionalReg[UInt64]:
        """Returns the backend stream/queue handle, or None if the queue has
        none (a device with no OS-level stream object, e.g. CPU)."""
        return self._raw[].get_optional_queue_property["native_handle", UInt64](
            self._handle
        )
