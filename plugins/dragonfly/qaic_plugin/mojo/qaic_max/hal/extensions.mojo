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
"""HAL extension set for dragonfly: collectives (`M_driver_dragonfly_comm.h`), JIT device
attributes (`M_driver_dragonfly_device.h`), qshmem (`M_driver_dragonfly_qshmem.h`),
profiling (`M_driver_dragonfly_profiling.h`) and thread-mask launches
(`M_driver_dragonfly_queue.h`)."""

from std.collections import OptionalReg
from std.memory import ImmOpaquePointer, MaybeUninit, OpaquePointer

from max._driver.max_license.hal.kernel_args import UntypedKernelArgsSpan
from max._driver.max_license.hal.plugin import RawDriver
from max._driver.max_license.hal.plugins import (
    ContextHandle,
    FunctionHandle,
    HALFunction,
    HALSymbolGroup,
    MemoryHandle,
    OptionalGroup,
    OutParam,
    PluginResultCode,
    QueueHandle,
)
from max._driver.max_license.hal.status import STATUS_SUCCESS, HALError
from max._driver.max_license.hal.extensions.traits import HALExtensions
from qaic_sdk.host.qaic_runtime_types import (
    _QAIC_BFLOAT16_TYPE,
    _QAIC_FLOAT16_TYPE,
    _QAIC_INT32_I_TYPE,
    _QAIC_INT64_I_TYPE,
)


def _check(
    driver: RawDriver, status: PluginResultCode, what: StaticString
) raises HALError:
    if status != STATUS_SUCCESS:
        var err = driver.get_status_message(status)
        raise HALError(
            err.status,
            message=String(t"dragonfly {what} failed: {err.message}"),
        )


@inline(.always)
def _comm_dtype[dtype: DType]() -> UInt32:
    """Returns the SDK's `QAicIoDataTypeEnum` value for `dtype`."""
    comptime assert (
        dtype == .float16
        or dtype == .bfloat16
        or dtype == .int32
        or dtype == .uint32
        or dtype == .int64
    ), (
        "dragonfly collectives support float16, bfloat16, int32, uint32 and"
        " int64"
    )
    comptime if dtype == .float16:
        return _QAIC_FLOAT16_TYPE
    elif dtype == .bfloat16:
        return _QAIC_BFLOAT16_TYPE
    elif dtype == .int64:
        return _QAIC_INT64_I_TYPE
    else:
        return _QAIC_INT32_I_TYPE


comptime DragonflyCommHandle = OpaquePointer[MutUnsafeUntrackedOrigin]
"""A rank's communicator, owned by the plugin context it runs on."""


struct DragonflyCollectives(HALSymbolGroup):
    """The `dragonfly_collectives` group of `M_driver_dragonfly_comm.h`.

    The group runs collectives across one device per rank.

    Each rank calls them from its own thread and queue, with device addresses.
    Each collective runs after the work already submitted on `queue`.
    """

    comptime manifest_group = "dragonfly_collectives"
    comptime manifest_required = False

    var dragonfly_comm_get: HALFunction[
        "M_driver_dragonfly_comm_get",
        def(
            contexts: ImmPointer[ContextHandle, ImmUnsafeUntrackedOrigin],
            n_ranks: UInt32,
            rank: UInt32,
            comm: OutParam[DragonflyCommHandle, _],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_all_reduce_sum: HALFunction[
        "M_driver_dragonfly_all_reduce_sum",
        def(
            queue: QueueHandle,
            comm: DragonflyCommHandle,
            src: UInt64,
            dst: UInt64,
            dtype: UInt32,
            count: UInt64,
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_broadcast: HALFunction[
        "M_driver_dragonfly_broadcast",
        def(
            queue: QueueHandle,
            comm: DragonflyCommHandle,
            src: UInt64,
            dst: UInt64,
            dtype: UInt32,
            count: UInt64,
            root: UInt32,
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_all_gather: HALFunction[
        "M_driver_dragonfly_all_gather",
        def(
            queue: QueueHandle,
            comm: DragonflyCommHandle,
            dsts: Pointer[UInt64, ImmUnsafeUntrackedOrigin],
            n_ranks: UInt32,
            dtype: UInt32,
            count: UInt64,
        ) thin abi(.c) -> PluginResultCode,
    ]

    def comm[
        n_ranks: Int, //
    ](
        self,
        driver: RawDriver,
        contexts: Array[ContextHandle, n_ranks],
        rank: Int,
    ) raises HALError -> DragonflyCommHandle:
        """Returns `rank`'s communicator over `contexts`, one per rank in rank
        order. `contexts[rank]` owns it and destroys it with itself. The first
        call for a group of contexts blocks until every rank has made it."""
        var comm = MaybeUninit[DragonflyCommHandle]()
        _check(
            driver,
            self.dragonfly_comm_get.get()(
                contexts.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                UInt32(n_ranks),
                UInt32(rank),
                OutParam[DragonflyCommHandle](to=comm),
            ),
            "comm",
        )
        return comm.unsafe_assume_init()

    def all_reduce_sum[
        dtype: DType
    ](
        self,
        driver: RawDriver,
        queue: QueueHandle,
        comm: DragonflyCommHandle,
        src: UInt64,
        dst: UInt64,
        count: Int,
    ) raises HALError:
        """Enqueues a sum of every rank's `src` into every rank's `dst`.

        The SDK reduces only float16 and bfloat16.
        """
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "dragonfly all-reduce supports float16 and bfloat16"
        _check(
            driver,
            self.dragonfly_all_reduce_sum.get()(
                queue, comm, src, dst, _comm_dtype[dtype](), UInt64(count)
            ),
            "all-reduce",
        )

    def broadcast[
        dtype: DType
    ](
        self,
        driver: RawDriver,
        queue: QueueHandle,
        comm: DragonflyCommHandle,
        src: UInt64,
        dst: UInt64,
        count: Int,
        root: UInt32,
    ) raises HALError:
        """Enqueues a copy of `root`'s `src` into every rank's `dst`."""
        _check(
            driver,
            self.dragonfly_broadcast.get()(
                queue,
                comm,
                src,
                dst,
                _comm_dtype[dtype](),
                UInt64(count),
                root,
            ),
            "broadcast",
        )

    def all_gather[
        n_ranks: Int, //, dtype: DType
    ](
        self,
        driver: RawDriver,
        queue: QueueHandle,
        comm: DragonflyCommHandle,
        dsts: Array[UInt64, n_ranks],
        count: Int,
    ) raises HALError:
        """Enqueues a gather of every rank's `count` elements: `dsts[r]`
        receives rank `r`'s, and the slot for `comm`'s rank must already hold
        this rank's."""
        _check(
            driver,
            self.dragonfly_all_gather.get()(
                queue,
                comm,
                dsts.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                UInt32(n_ranks),
                _comm_dtype[dtype](),
                UInt64(count),
            ),
            "all-gather",
        )


comptime DragonflyQshmemCommHandle = OpaquePointer[MutUnsafeUntrackedOrigin]
"""A rank's qshmem communicator, owned by the plugin context it runs on."""

comptime DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES = 128
"""The size of a qshmem group ID."""


struct DragonflyQshmem(HALSymbolGroup):
    """The `dragonfly_qshmem` group of `M_driver_dragonfly_qshmem.h`.

    The group manages symmetric qshmem buffers that kernels on one device per
    rank reach one-sided.

    Each rank calls these from its own thread. Initialization and allocation
    are collective: every rank makes the same calls in the same order, and
    each blocks until all have.
    """

    comptime manifest_group = "dragonfly_qshmem"
    comptime manifest_required = False

    var dragonfly_qshmem_available: HALFunction[
        "M_driver_dragonfly_qshmem_available",
        def(
            context: ContextHandle, available: OutParam[Bool, _]
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_qshmem_get_unique_id: HALFunction[
        "M_driver_dragonfly_qshmem_get_unique_id",
        def(
            context: ContextHandle,
            unique_id: Pointer[UInt8, MutUnsafeUntrackedOrigin],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_qshmem_comm_init: HALFunction[
        "M_driver_dragonfly_qshmem_comm_init",
        def(
            context: ContextHandle,
            unique_id: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
            rank: UInt32,
            n_ranks: UInt32,
            comm: OutParam[DragonflyQshmemCommHandle, _],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_qshmem_malloc: HALFunction[
        "M_driver_dragonfly_qshmem_malloc",
        def(
            comm: DragonflyQshmemCommHandle,
            size: UInt64,
            kind: UInt32,
            memory: OutParam[MemoryHandle, _],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_qshmem_finalize: HALFunction[
        "M_driver_dragonfly_qshmem_finalize",
        def(comm: DragonflyQshmemCommHandle) thin abi(.c) -> PluginResultCode,
    ]

    def available(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        """Returns whether `context`'s SDK carries qshmem."""
        var available = MaybeUninit[Bool]()
        _check(
            driver,
            self.dragonfly_qshmem_available.get()(
                context, OutParam[Bool](to=available)
            ),
            "qshmem availability",
        )
        return available.unsafe_assume_init()

    def unique_id(
        self,
        driver: RawDriver,
        context: ContextHandle,
        unique_id: Pointer[UInt8, MutUnsafeUntrackedOrigin],
    ) raises HALError:
        """Writes a new group ID, `DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES` bytes, to
        `unique_id`. One rank makes it and hands it to every rank."""
        _check(
            driver,
            self.dragonfly_qshmem_get_unique_id.get()(context, unique_id),
            "qshmem unique ID",
        )

    def comm_init(
        self,
        driver: RawDriver,
        context: ContextHandle,
        unique_id: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        rank: Int,
        n_ranks: Int,
    ) raises HALError -> DragonflyQshmemCommHandle:
        """Joins `rank` of the group `unique_id` names. `context` owns the
        communicator and finalizes it with itself."""
        var comm = MaybeUninit[DragonflyQshmemCommHandle]()
        _check(
            driver,
            self.dragonfly_qshmem_comm_init.get()(
                context,
                unique_id,
                UInt32(rank),
                UInt32(n_ranks),
                OutParam[DragonflyQshmemCommHandle](to=comm),
            ),
            "qshmem communicator init",
        )
        return comm.unsafe_assume_init()

    def malloc(
        self,
        driver: RawDriver,
        comm: DragonflyQshmemCommHandle,
        size: UInt64,
        kind: UInt32,
    ) raises HALError -> MemoryHandle:
        """Allocates this rank's part of a symmetric buffer as memory of
        `comm`'s context, which `free_sync` frees."""
        var mem = MaybeUninit[MemoryHandle]()
        _check(
            driver,
            self.dragonfly_qshmem_malloc.get()(
                comm, size, kind, OutParam[MemoryHandle](to=mem)
            ),
            "qshmem malloc",
        )
        return mem.unsafe_assume_init()

    def finalize(
        self, driver: RawDriver, comm: DragonflyQshmemCommHandle
    ) raises HALError:
        """Frees `comm`'s live buffers, then finalizes and destroys `comm`."""
        _check(
            driver,
            self.dragonfly_qshmem_finalize.get()(comm),
            "qshmem finalize",
        )


struct DragonflyProfiling(HALSymbolGroup):
    """The `dragonfly_profiling` group of `M_driver_dragonfly_profiling.h`.

    The group runs device profiling sessions, at most one per context,
    covering the work submitted between their start and stop.
    """

    comptime manifest_group = "dragonfly_profiling"
    comptime manifest_required = False

    var dragonfly_profiling_start: HALFunction[
        "M_driver_dragonfly_profiling_start",
        def(
            context: ContextHandle,
            level: UInt32,
            type: UInt32,
            file_name_prefix: OptionalReg[
                ImmPointer[Int8, ImmUnsafeUntrackedOrigin]
            ],
            profiling_dir: OptionalReg[
                ImmPointer[Int8, ImmUnsafeUntrackedOrigin]
            ],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_profiling_stop: HALFunction[
        "M_driver_dragonfly_profiling_stop",
        def(context: ContextHandle) thin abi(.c) -> PluginResultCode,
    ]
    var dragonfly_profiling_active: HALFunction[
        "M_driver_dragonfly_profiling_active",
        def(
            context: ContextHandle, active: OutParam[Bool, _]
        ) thin abi(.c) -> PluginResultCode,
    ]

    def start(
        self,
        driver: RawDriver,
        context: ContextHandle,
        level: UInt32,
        type: UInt32,
        file_name_prefix: OptionalReg[
            ImmPointer[Int8, ImmUnsafeUntrackedOrigin]
        ],
        profiling_dir: OptionalReg[ImmPointer[Int8, ImmUnsafeUntrackedOrigin]],
    ) raises HALError:
        """Starts a session collecting `type`, the SDK's
        `QAicProfilingTypeEnum`. Work submitted before the start stays out of
        the session. A name left as None takes the SDK's default."""
        _check(
            driver,
            self.dragonfly_profiling_start.get()(
                context, level, type, file_name_prefix, profiling_dir
            ),
            "profiling start",
        )

    def stop(self, driver: RawDriver, context: ContextHandle) raises HALError:
        """Stops the session once the work submitted so far has finished, and
        writes its dump."""
        _check(
            driver,
            self.dragonfly_profiling_stop.get()(context),
            "profiling stop",
        )

    def active(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        """Returns whether `context` has a session running."""
        var active = MaybeUninit[Bool]()
        _check(
            driver,
            self.dragonfly_profiling_active.get()(
                context, OutParam[Bool](to=active)
            ),
            "profiling query",
        )
        return active.unsafe_assume_init()


@fieldwise_init
struct DragonflyArgKind(TrivialRegisterPassable):
    """How a dragonfly launch interprets an argument (`M_driver_dragonfly_arg_kind_t`).
    """

    var value: UInt8

    comptime BUFFER = Self(value=0)
    """The argument points at a 64-bit device address."""
    comptime INLINE = Self(value=1)
    """The argument points at bytes copied at launch."""
    comptime BUFFER_PER_CORE = Self(value=2)
    """The argument points at one memory view per enabled core."""
    comptime DESCRIPTORS = Self(value=3)
    """The argument points at one SDK buffer descriptor per enabled core."""
    comptime BUFFER_READ_ONLY = Self(value=4)
    """Like `BUFFER`, for an argument the kernel only reads."""
    comptime DMA_BUFFER = Self(value=5)
    """Like `BUFFER`, for a `DMAPointer`: HSV39 where supported."""
    comptime BUFFER_DEFERRED = Self(value=6)
    """Like `BUFFER`, for a buffer the launch does not map; the kernel maps
    regions of it itself."""


struct DragonflyLaunch[
    masks_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
    arg_kinds_origin: ImmOrigin = ImmUnsafeUntrackedOrigin,
](Copyable, Movable):
    """The cores, threads and argument kinds of a launch
    (`M_driver_dragonfly_launch_t`).

    A launch points at its per-core thread masks and argument kinds only
    through `with_core_thread_masks()` and `with_arg_kinds()`, so the origin
    parameters name the values it borrows. A launch without them has
    untracked origins, since it points at nothing.

    Parameters:
        masks_origin: The origin of the `core_thread_masks` pointee.
        arg_kinds_origin: The origin of the `arg_kinds` pointee.
    """

    var core_mask: UInt64
    """One bit per enabled core."""
    var thread_mask: UInt32
    """The threads of every enabled core; 0 selects every thread."""
    var core_thread_masks: OptionalReg[ImmPointer[UInt32, Self.masks_origin]]
    """One thread mask per enabled core, overriding `thread_mask`."""
    var arg_kinds: OptionalReg[
        ImmPointer[DragonflyArgKind, Self.arg_kinds_origin]
    ]
    """One kind per argument; None passes every argument as `BUFFER`."""

    def __init__(out self, *, num_cores: Int, thread_mask: UInt32 = 0):
        """Creates a launch on the first `num_cores` cores, each running the
        threads set in `thread_mask`.

        Args:
            num_cores: The number of cores to enable, counted up from core 0.
                64 or more enables all 64 core bits.
            thread_mask: The threads of every enabled core. The default, 0,
                runs every thread.
        """

        # TODO: Error on core counts greater than 64?
        var core_mask = (
            UInt64.max if num_cores
            >= 64 else (UInt64(1) << UInt64(num_cores)) - 1
        )
        self = Self(core_mask=core_mask, thread_mask=thread_mask)

    def __init__(out self, *, core_mask: UInt64, thread_mask: UInt32 = 0):
        """Creates a launch on the cores in `core_mask`.

        Args:
            core_mask: One bit per enabled core.
            thread_mask: The threads of every enabled core. The default, 0,
                runs every thread.
        """
        self.core_mask = core_mask
        self.thread_mask = thread_mask
        self.core_thread_masks = None
        self.arg_kinds = None

    def with_core_thread_masks[
        new_origin: ImmOrigin, //
    ](deinit self, masks: ImmPointer[UInt32, new_origin]) -> DragonflyLaunch[
        new_origin, Self.arg_kinds_origin
    ]:
        """Returns this launch with one thread mask per enabled core,
        overriding `thread_mask`.

        Args:
            masks: The thread masks, one per enabled core in ascending core
                order. The launch borrows them.

        Returns:
            The launch, tied to the origin of `masks`.
        """
        var launch = DragonflyLaunch[new_origin, Self.arg_kinds_origin](
            core_mask=self.core_mask, thread_mask=self.thread_mask
        )
        launch.core_thread_masks = masks
        launch.arg_kinds = self.arg_kinds
        return launch^

    def with_arg_kinds[
        new_origin: ImmOrigin, //
    ](
        deinit self, kinds: ImmPointer[DragonflyArgKind, new_origin]
    ) -> DragonflyLaunch[Self.masks_origin, new_origin]:
        """Returns this launch with the kind of each argument.

        Args:
            kinds: One kind per argument. The launch borrows them.

        Returns:
            The launch, tied to the origin of `kinds`.
        """
        var launch = DragonflyLaunch[Self.masks_origin, new_origin](
            core_mask=self.core_mask, thread_mask=self.thread_mask
        )
        launch.core_thread_masks = self.core_thread_masks
        launch.arg_kinds = kinds
        return launch^


struct DragonflyLauncher(HALSymbolGroup):
    """The `dragonfly_launch` group of `M_driver_dragonfly_queue.h`.

    The group launches kernels with core and thread masks and typed arguments.
    """

    comptime manifest_group = "dragonfly_launch"
    comptime manifest_required = False

    var dragonfly_queue_execute: HALFunction[
        "M_driver_dragonfly_queue_execute",
        def(
            queue: QueueHandle,
            function: FunctionHandle,
            launch: ImmPointer[DragonflyLaunch[_, _], _],
            args: ImmPointer[ImmOpaquePointer[_], _],
            arg_sizes: ImmPointer[UInt64, _],
            num_args: UInt32,
        ) thin abi(.c) -> PluginResultCode,
    ]

    def execute(
        self,
        driver: RawDriver,
        queue: QueueHandle,
        function: FunctionHandle,
        launch: DragonflyLaunch,
        args: UntypedKernelArgsSpan,
    ) raises HALError:
        """Enqueues `function` on `queue` after the work submitted before it."""
        _check(
            driver,
            self.dragonfly_queue_execute.get()(
                queue,
                function,
                Pointer(to=launch),
                args.addrs,
                args.sizes,
                args.num_args,
            ),
            "launch",
        )


struct DragonflyDevice(HALSymbolGroup):
    """The `dragonfly_device` group of `M_driver_dragonfly_device.h`.

    The group reads attributes of the SDK's JIT device behind a context.
    """

    comptime manifest_group = "dragonfly_device"
    comptime manifest_required = False

    var dragonfly_device_attribute: HALFunction[
        "M_driver_dragonfly_device_attribute",
        def(
            context: ContextHandle,
            attribute: UInt32,
            value: OutParam[Int64, _],
        ) thin abi(.c) -> PluginResultCode,
    ]

    def attribute(
        self, driver: RawDriver, context: ContextHandle, attribute: UInt32
    ) raises HALError -> Int64:
        """Returns `attribute`, the SDK's `QAicJitDeviceAttribute`, of
        `context`'s JIT device."""
        var value = MaybeUninit[Int64]()
        _check(
            driver,
            self.dragonfly_device_attribute.get()(
                context, attribute, OutParam[Int64](to=value)
            ),
            "device attribute",
        )
        return value.unsafe_assume_init()


struct DragonflyHALExtensions(HALExtensions):
    """`HALExtensions` implementation for dragonfly."""

    # A CPU device in a dragonfly build also gets this set, on `CPUPlugin.so`,
    # where every group is absent. A deployment requires the groups of the
    # dragonfly plugin by its name, with `MODULAR_DRIVER_REQUIRED_GROUPS`.
    var collectives: OptionalGroup[DragonflyCollectives]
    var device: OptionalGroup[DragonflyDevice]
    var launch: OptionalGroup[DragonflyLauncher]
    var qshmem: OptionalGroup[DragonflyQshmem]
    var profiling: OptionalGroup[DragonflyProfiling]
