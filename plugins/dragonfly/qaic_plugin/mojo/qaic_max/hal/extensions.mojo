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
from std.ffi import OwnedDLHandle
from std.memory import ImmOpaquePointer, MaybeUninit, OpaquePointer

from max._driver.max_license.hal.kernel_args import UntypedKernelArgsSpan
from max._driver.max_license.hal.plugin import RawDriver
from max._driver.max_license.hal.plugins import (
    ContextHandle,
    FunctionHandle,
    HALFunction,
    MemoryHandle,
    OutParam,
    PluginResultCode,
    QueueHandle,
    RawPluginComponent,
)
from max._driver.max_license.hal.status import (
    STATUS_SUCCESS,
    STATUS_UNKNOWN_SYMBOL,
    HALError,
)
from max._driver.max_license.hal.extensions.traits import HALExtensions
from qaic_sdk.host.qaic_runtime_types import (
    _QAIC_BFLOAT16_TYPE,
    _QAIC_FLOAT16_TYPE,
    _QAIC_INT32_I_TYPE,
    _QAIC_INT64_I_TYPE,
)


comptime DragonflyCommHandle = OpaquePointer[MutUntrackedOrigin]
"""A rank's communicator, owned by the plugin context it runs on."""


struct RawPluginDragonflyCollectives(
    RawPluginComponent, TrivialRegisterPassable
):
    """Collective entry points of the dragonfly plugin."""

    var comm_get: HALFunction[
        "M_driver_dragonfly_comm_get",
        def(
            contexts: ImmPointer[ContextHandle, ImmUntrackedOrigin],
            n_ranks: UInt32,
            rank: UInt32,
            comm: OutParam[DragonflyCommHandle, _],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var all_reduce_sum: HALFunction[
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
    var broadcast: HALFunction[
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
    var all_gather: HALFunction[
        "M_driver_dragonfly_all_gather",
        def(
            queue: QueueHandle,
            comm: DragonflyCommHandle,
            dsts: Pointer[UInt64, ImmUntrackedOrigin],
            n_ranks: UInt32,
            dtype: UInt32,
            count: UInt64,
        ) thin abi(.c) -> PluginResultCode,
    ]

    @staticmethod
    def load(
        lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError -> OptionalReg[Self]:
        """Resolves the group, or None when `lib` doesn't export it."""
        try:
            return Self(lib, so_path)
        except e:
            if e.status == STATUS_UNKNOWN_SYMBOL:
                return None
            raise e^


comptime DragonflyQshmemCommHandle = OpaquePointer[MutUntrackedOrigin]
"""A rank's qshmem communicator, owned by the plugin context it runs on."""

comptime DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES = 128
"""The size of a qshmem group ID."""


struct RawPluginDragonflyQshmem(RawPluginComponent, TrivialRegisterPassable):
    """The qshmem entry points of the dragonfly plugin."""

    var available: HALFunction[
        "M_driver_dragonfly_qshmem_available",
        def(
            context: ContextHandle, available: OutParam[Bool, _]
        ) thin abi(.c) -> PluginResultCode,
    ]
    var get_unique_id: HALFunction[
        "M_driver_dragonfly_qshmem_get_unique_id",
        def(
            context: ContextHandle,
            unique_id: Pointer[UInt8, MutUntrackedOrigin],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var comm_init: HALFunction[
        "M_driver_dragonfly_qshmem_comm_init",
        def(
            context: ContextHandle,
            unique_id: ImmPointer[UInt8, ImmUntrackedOrigin],
            rank: UInt32,
            n_ranks: UInt32,
            comm: OutParam[DragonflyQshmemCommHandle, _],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var malloc: HALFunction[
        "M_driver_dragonfly_qshmem_malloc",
        def(
            comm: DragonflyQshmemCommHandle,
            size: UInt64,
            kind: UInt32,
            memory: OutParam[MemoryHandle, _],
        ) thin abi(.c) -> PluginResultCode,
    ]
    var finalize: HALFunction[
        "M_driver_dragonfly_qshmem_finalize",
        def(comm: DragonflyQshmemCommHandle) thin abi(.c) -> PluginResultCode,
    ]

    @staticmethod
    def load(
        lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError -> OptionalReg[Self]:
        """Resolves the group, or None when `lib` doesn't export it."""
        try:
            return Self(lib, so_path)
        except e:
            if e.status == STATUS_UNKNOWN_SYMBOL:
                return None
            raise e^


struct RawPluginDragonflyProfiling(RawPluginComponent, TrivialRegisterPassable):
    """The profiling entry points of the dragonfly plugin."""

    var start: HALFunction[
        "M_driver_dragonfly_profiling_start",
        def(
            context: ContextHandle,
            level: UInt32,
            type: UInt32,
            file_name_prefix: OptionalReg[ImmPointer[Int8, ImmUntrackedOrigin]],
            profiling_dir: OptionalReg[ImmPointer[Int8, ImmUntrackedOrigin]],
        ) thin abi("C") -> PluginResultCode,
    ]
    var stop: HALFunction[
        "M_driver_dragonfly_profiling_stop",
        def(context: ContextHandle) thin abi("C") -> PluginResultCode,
    ]
    var active: HALFunction[
        "M_driver_dragonfly_profiling_active",
        def(
            context: ContextHandle, active: OutParam[Bool, _]
        ) thin abi("C") -> PluginResultCode,
    ]

    @staticmethod
    def load(
        lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError -> OptionalReg[Self]:
        """Resolves the group, or None when `lib` doesn't export it."""
        try:
            return Self(lib, so_path)
        except e:
            if e.status == STATUS_UNKNOWN_SYMBOL:
                return None
            raise e^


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


struct DragonflyLaunch[
    masks_origin: ImmOrigin = ImmUntrackedOrigin,
    arg_kinds_origin: ImmOrigin = ImmUntrackedOrigin,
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


struct RawPluginDragonflyLaunch(RawPluginComponent, TrivialRegisterPassable):
    """Thread-mask launch entry point of the dragonfly plugin."""

    var queue_execute: HALFunction[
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

    @staticmethod
    def load(
        lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError -> OptionalReg[Self]:
        """Resolves the entry point, or None when `lib` doesn't export it."""
        try:
            return Self(lib, so_path)
        except e:
            if e.status == STATUS_UNKNOWN_SYMBOL:
                return None
            raise e^


struct RawPluginDragonflyDevice(RawPluginComponent, TrivialRegisterPassable):
    """JIT device attribute entry point of the dragonfly plugin."""

    var attribute: HALFunction[
        "M_driver_dragonfly_device_attribute",
        def(
            context: ContextHandle,
            attribute: UInt32,
            value: OutParam[Int64, _],
        ) thin abi("C") -> PluginResultCode,
    ]

    @staticmethod
    def load(
        lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError -> OptionalReg[Self]:
        """Resolves the entry point, or None when `lib` doesn't export it."""
        try:
            return Self(lib, so_path)
        except e:
            if e.status == STATUS_UNKNOWN_SYMBOL:
                return None
            raise e^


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


trait DragonflyCollectivesV1(TrivialRegisterPassable):
    """Collectives across one device per rank.

    Each rank calls them from its own thread and queue, with device addresses.
    Each collective runs after the work already submitted on `queue`.
    """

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
        ...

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
        ...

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
        ...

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
        ...


trait DragonflyQshmemV1(TrivialRegisterPassable):
    """Symmetric qshmem buffers that kernels on one device per rank reach
    one-sided.

    Each rank calls these from its own thread. Initialization and allocation
    are collective: every rank makes the same calls in the same order, and
    each blocks until all have.
    """

    def available(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        """Returns whether `context`'s SDK carries qshmem."""
        ...

    def unique_id(
        self,
        driver: RawDriver,
        context: ContextHandle,
        unique_id: Pointer[UInt8, MutUntrackedOrigin],
    ) raises HALError:
        """Writes a new group ID, `DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES` bytes, to
        `unique_id`. One rank makes it and hands it to every rank."""
        ...

    def comm_init(
        self,
        driver: RawDriver,
        context: ContextHandle,
        unique_id: ImmPointer[UInt8, ImmUntrackedOrigin],
        rank: Int,
        n_ranks: Int,
    ) raises HALError -> DragonflyQshmemCommHandle:
        """Joins `rank` of the group `unique_id` names. `context` owns the
        communicator and finalizes it with itself."""
        ...

    def malloc(
        self,
        driver: RawDriver,
        comm: DragonflyQshmemCommHandle,
        size: UInt64,
        kind: UInt32,
    ) raises HALError -> MemoryHandle:
        """Allocates this rank's part of a symmetric buffer as memory of
        `comm`'s context, which `free_sync` frees."""
        ...

    def finalize(
        self, driver: RawDriver, comm: DragonflyQshmemCommHandle
    ) raises HALError:
        """Frees `comm`'s live buffers, then finalizes and destroys `comm`."""
        ...


trait DragonflyProfilingV1(TrivialRegisterPassable):
    """Device profiling sessions, at most one per context, covering the work
    submitted between their start and stop."""

    def start(
        self,
        driver: RawDriver,
        context: ContextHandle,
        level: UInt32,
        type: UInt32,
        file_name_prefix: OptionalReg[ImmPointer[Int8, ImmUntrackedOrigin]],
        profiling_dir: OptionalReg[ImmPointer[Int8, ImmUntrackedOrigin]],
    ) raises HALError:
        """Starts a session collecting `type`, the SDK's
        `QAicProfilingTypeEnum`. Work submitted before the start stays out of
        the session. A name left as None takes the SDK's default."""
        ...

    def stop(self, driver: RawDriver, context: ContextHandle) raises HALError:
        """Stops the session once the work submitted so far has finished, and
        writes its dump."""
        ...

    def active(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        """Returns whether `context` has a session running."""
        ...


trait DragonflyLaunchV1(TrivialRegisterPassable):
    """Kernel launches with core and thread masks and typed arguments."""

    def execute(
        self,
        driver: RawDriver,
        queue: QueueHandle,
        function: FunctionHandle,
        launch: DragonflyLaunch,
        args: UntypedKernelArgsSpan,
    ) raises HALError:
        """Enqueues `function` on `queue` after the work submitted before it."""
        ...


trait DragonflyDeviceV1(TrivialRegisterPassable):
    """Attributes of the SDK's JIT device behind a context."""

    def attribute(
        self, driver: RawDriver, context: ContextHandle, attribute: UInt32
    ) raises HALError -> Int64:
        """Returns `attribute`, the SDK's `QAicJitDeviceAttribute`, of
        `context`'s JIT device."""
        ...


# TODO(DRIV-4): a CPU device in a dragonfly build also gets `DragonflyHALExtensions`,
# on `CPUPlugin.so`, so these load their entry points optionally and raise
# when called there. Load them unconditionally once a `Device`'s spec follows
# its loaded plugin.


struct DragonflyCollectives(DragonflyCollectivesV1):
    """`DragonflyCollectivesV1` over the dragonfly plugin's `M_driver_dragonfly_comm.h`.
    """

    var _fns: OptionalReg[RawPluginDragonflyCollectives]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._fns = RawPluginDragonflyCollectives.load(lib, so_path)

    def _get(self) raises HALError -> RawPluginDragonflyCollectives:
        guard case .some(ref fns) = self._fns else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="this plugin doesn't export dragonfly collectives",
            )
        return fns

    def comm[
        n_ranks: Int, //
    ](
        self,
        driver: RawDriver,
        contexts: Array[ContextHandle, n_ranks],
        rank: Int,
    ) raises HALError -> DragonflyCommHandle:
        var comm = MaybeUninit[DragonflyCommHandle]()
        _check(
            driver,
            self._get().comm_get.get()(
                contexts.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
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
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "dragonfly all-reduce supports float16 and bfloat16"
        _check(
            driver,
            self._get().all_reduce_sum.get()(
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
        _check(
            driver,
            self._get().broadcast.get()(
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
        _check(
            driver,
            self._get().all_gather.get()(
                queue,
                comm,
                dsts.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
                UInt32(n_ranks),
                _comm_dtype[dtype](),
                UInt64(count),
            ),
            "all-gather",
        )


struct DragonflyQshmem(DragonflyQshmemV1):
    """`DragonflyQshmemV1` over the dragonfly plugin's `M_driver_dragonfly_qshmem.h`.
    """

    var _fns: OptionalReg[RawPluginDragonflyQshmem]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._fns = RawPluginDragonflyQshmem.load(lib, so_path)

    def _get(self) raises HALError -> RawPluginDragonflyQshmem:
        guard case .some(ref fns) = self._fns else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="this plugin doesn't export dragonfly qshmem",
            )
        return fns

    def available(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        var available = MaybeUninit[Bool]()
        _check(
            driver,
            self._get().available.get()(context, OutParam[Bool](to=available)),
            "qshmem availability",
        )
        return available.unsafe_assume_init()

    def unique_id(
        self,
        driver: RawDriver,
        context: ContextHandle,
        unique_id: Pointer[UInt8, MutUntrackedOrigin],
    ) raises HALError:
        _check(
            driver,
            self._get().get_unique_id.get()(context, unique_id),
            "qshmem unique ID",
        )

    def comm_init(
        self,
        driver: RawDriver,
        context: ContextHandle,
        unique_id: ImmPointer[UInt8, ImmUntrackedOrigin],
        rank: Int,
        n_ranks: Int,
    ) raises HALError -> DragonflyQshmemCommHandle:
        var comm = MaybeUninit[DragonflyQshmemCommHandle]()
        _check(
            driver,
            self._get().comm_init.get()(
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
        var mem = MaybeUninit[MemoryHandle]()
        _check(
            driver,
            self._get().malloc.get()(
                comm, size, kind, OutParam[MemoryHandle](to=mem)
            ),
            "qshmem malloc",
        )
        return mem.unsafe_assume_init()

    def finalize(
        self, driver: RawDriver, comm: DragonflyQshmemCommHandle
    ) raises HALError:
        _check(driver, self._get().finalize.get()(comm), "qshmem finalize")


struct DragonflyProfiling(DragonflyProfilingV1):
    """`DragonflyProfilingV1` over the dragonfly plugin's `M_driver_dragonfly_profiling.h`.
    """

    var _fns: OptionalReg[RawPluginDragonflyProfiling]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._fns = RawPluginDragonflyProfiling.load(lib, so_path)

    def _get(self) raises HALError -> RawPluginDragonflyProfiling:
        guard case .some(ref fns) = self._fns else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="this plugin doesn't export dragonfly profiling",
            )
        return fns

    def start(
        self,
        driver: RawDriver,
        context: ContextHandle,
        level: UInt32,
        type: UInt32,
        file_name_prefix: OptionalReg[ImmPointer[Int8, ImmUntrackedOrigin]],
        profiling_dir: OptionalReg[ImmPointer[Int8, ImmUntrackedOrigin]],
    ) raises HALError:
        _check(
            driver,
            self._get().start.get()(
                context, level, type, file_name_prefix, profiling_dir
            ),
            "profiling start",
        )

    def stop(self, driver: RawDriver, context: ContextHandle) raises HALError:
        _check(driver, self._get().stop.get()(context), "profiling stop")

    def active(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        var active = MaybeUninit[Bool]()
        _check(
            driver,
            self._get().active.get()(context, OutParam[Bool](to=active)),
            "profiling query",
        )
        return active.unsafe_assume_init()


struct DragonflyLauncher(DragonflyLaunchV1):
    """`DragonflyLaunchV1` over the dragonfly plugin's `M_driver_dragonfly_queue.h`.
    """

    var _fns: OptionalReg[RawPluginDragonflyLaunch]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._fns = RawPluginDragonflyLaunch.load(lib, so_path)

    def execute(
        self,
        driver: RawDriver,
        queue: QueueHandle,
        function: FunctionHandle,
        launch: DragonflyLaunch,
        args: UntypedKernelArgsSpan,
    ) raises HALError:
        guard case .some(ref fns) = self._fns else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message="this plugin doesn't export dragonfly launches",
            )
        _check(
            driver,
            fns.queue_execute.get()(
                queue,
                function,
                Pointer(to=launch),
                args.addrs,
                args.sizes,
                args.num_args,
            ),
            "launch",
        )


struct DragonflyDevice(DragonflyDeviceV1):
    """`DragonflyDeviceV1` over the dragonfly plugin's `M_driver_dragonfly_device.h`.
    """

    var _fns: OptionalReg[RawPluginDragonflyDevice]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._fns = RawPluginDragonflyDevice.load(lib, so_path)

    def attribute(
        self, driver: RawDriver, context: ContextHandle, attribute: UInt32
    ) raises HALError -> Int64:
        guard case .some(ref fns) = self._fns else:
            raise HALError(
                STATUS_UNKNOWN_SYMBOL,
                message=(
                    "this plugin doesn't export dragonfly device attributes"
                ),
            )
        var value = MaybeUninit[Int64]()
        _check(
            driver,
            fns.attribute.get()(context, attribute, OutParam[Int64](to=value)),
            "device attribute",
        )
        return value.unsafe_assume_init()


trait SupportsDragonflyCollectivesV1(Deinitable, Movable):
    """Capability: dragonfly collectives (`M_driver_dragonfly_comm.h`)."""

    comptime DragonflyCollectivesTy: DragonflyCollectivesV1

    def dragonfly_collectives(self) -> Self.DragonflyCollectivesTy:
        ...


trait SupportsDragonflyQshmemV1(Deinitable, Movable):
    """Capability: dragonfly qshmem (`M_driver_dragonfly_qshmem.h`)."""

    comptime DragonflyQshmemTy: DragonflyQshmemV1

    def dragonfly_qshmem(self) -> Self.DragonflyQshmemTy:
        ...


trait SupportsDragonflyDeviceV1(Deinitable, Movable):
    """Capability: dragonfly JIT device attributes (`M_driver_dragonfly_device.h`).
    """

    comptime DragonflyDeviceTy: DragonflyDeviceV1

    def dragonfly_device(self) -> Self.DragonflyDeviceTy:
        ...


trait SupportsDragonflyProfilingV1(Deinitable, Movable):
    """Capability: dragonfly profiling (`M_driver_dragonfly_profiling.h`)."""

    comptime DragonflyProfilingTy: DragonflyProfilingV1

    def dragonfly_profiling(self) -> Self.DragonflyProfilingTy:
        ...


trait SupportsDragonflyLaunchV1(Deinitable, Movable):
    """Capability: dragonfly thread-mask launches (`M_driver_dragonfly_queue.h`).
    """

    comptime DragonflyLaunchTy: DragonflyLaunchV1

    def dragonfly_launch(self) -> Self.DragonflyLaunchTy:
        ...


struct DragonflyHALExtensions(
    HALExtensions,
    SupportsDragonflyCollectivesV1,
    SupportsDragonflyDeviceV1,
    SupportsDragonflyLaunchV1,
    SupportsDragonflyProfilingV1,
    SupportsDragonflyQshmemV1,
):
    """`HALExtensions` implementation for dragonfly."""

    comptime DragonflyCollectivesTy = DragonflyCollectives
    comptime DragonflyDeviceTy = DragonflyDevice
    comptime DragonflyLaunchTy = DragonflyLauncher
    comptime DragonflyQshmemTy = DragonflyQshmem
    comptime DragonflyProfilingTy = DragonflyProfiling

    var _collectives: DragonflyCollectives
    var _device: DragonflyDevice
    var _launch: DragonflyLauncher
    var _qshmem: DragonflyQshmem
    var _profiling: DragonflyProfiling

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._collectives = DragonflyCollectives(lib, so_path)
        self._device = DragonflyDevice(lib, so_path)
        self._launch = DragonflyLauncher(lib, so_path)
        self._qshmem = DragonflyQshmem(lib, so_path)
        self._profiling = DragonflyProfiling(lib, so_path)

    def dragonfly_collectives(self) -> Self.DragonflyCollectivesTy:
        return self._collectives

    def dragonfly_device(self) -> Self.DragonflyDeviceTy:
        return self._device

    def dragonfly_qshmem(self) -> Self.DragonflyQshmemTy:
        return self._qshmem

    def dragonfly_profiling(self) -> Self.DragonflyProfilingTy:
        return self._profiling

    def dragonfly_launch(self) -> Self.DragonflyLaunchTy:
        return self._launch
