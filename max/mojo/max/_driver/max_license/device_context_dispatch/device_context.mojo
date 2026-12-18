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
"""Backend-dispatching `DeviceContext`, `DeviceBuffer`, and `HostBuffer`.

Each struct forwards to the legacy or the HAL implementation, whichever
`use_legacy_backend` names for the target. Where the two backends disagree on a
signature, the wrapper keeps the legacy one, because that is what call sites are
written against.
"""

from std.builtin.device_passable import DevicePassable
from std.collections.optional import OptionalReg
from std.atomic import Atomic
from std.ffi import _Global, c_size_t
from std.iter import downcast
from std.memory import ArcPointer, OpaquePointer, Pointer
from std.memory.arc_pointer import WeakPointer
from std.os import abort, getenv
from std.runtime import parallelism_level
from std.runtime._asyncrt import ForkJoin
from std.time import monotonic
from std.utils.lock import BlockingScopedLock, BlockingSpinLock
from std.reflection import (
    SourceLocation,
    call_location,
    get_linkage_name,
)
from std.memory.unsafe import bitcast
from std.sys import size_of
from std.sys.info import CompilationTarget

from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)
from max._driver.max_license.device_context_dispatch.device_function import (
    DeviceExternalFunction,
    DeviceFunction,
)
from ._hal_launch import (
    _hal_enqueue_external,
)
from max._driver.max_license.hal import (
    Buffer,
    BufferView,
    Context,
    Device as _HALDevice,
    Driver,
    Event,
    MEMORY_UNKNOWN,
    Stream,
)
from max._driver.max_license.hal.device import _DeviceCore
from max._driver.max_license.hal.extensions.host_register import (
    HostRegistration,
    RawPluginHostRegister,
)
from max._driver.max_license.hal.extensions.peer_access import (
    RawPluginPeerAccess,
)
from max._driver.max_license.hal.context import (
    _ContextCore,
    _comptime_assert_known_static_target,
)
from max._driver.max_license.hal.extensions.traits import (
    extension,
    try_extension,
)
from max._driver.max_license.hal.event import EVENT_FLAG_CPU_VISIBLE
from max._driver.max_license.hal.stream import _is_same_stream
from max._driver.max_license.hal.execution_config import (
    AsmDumpableExecutionConfig,
    PtxasInfoExecutionConfig,
    VendorIRDumpableExecutionConfig,
    _config_dumps,
)
from max._driver.max_license.hal.extensions.completion_flag import (
    RawPluginCompletionFlag,
    RawPluginCompletionFlagReset,
)
from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
)
from max._driver.max_license.hal.plugin_spec import (
    DriverPluginEntry,
    parse_driver_plugins,
)
from max._plugin import MaxPluginForTarget
from max._plugin.cuda import _supports_cluster_launch
from max.gpu.host import (
    ClusterExecutionConfig,
    ClusterLaunchConfig,
    GridBlockLaunchConfig,
)
from max.gpu.host.nvidia.launch_config import (
    _CLUSTER_DIM_ATTRIBUTE_ERROR,
    _holds_cluster_dim_attribute,
)
from max.gpu.host.nvidia import (
    ClusterAttributeLaunchConfig,
    GridBlockAttributeLaunchConfig,
    LaunchAttributeHolderExecutionConfig,
)
from max.gpu.host._legacy.constant_memory_mapping import ConstantMemoryMapping
from max.gpu.host._legacy.device_attribute import DeviceAttribute
from max.gpu.host._legacy.dim import Dim
from max.gpu.host._legacy.func_attribute import Attribute, FuncAttribute
from max.gpu.host._legacy.launch_attribute import LaunchAttribute
from max.gpu.host._legacy.device_context import (
    LegacyDeviceContext,
    LegacyDeviceFunction,
    _LegacyDeviceContextScope,
)
from max.gpu.host._driver_common import _DumpPath
from max.gpu.host._dump import _KernelDumps, _requests_any
from max.gpu.host._launch_args import _IdentityWrapper
from max.gpu.host._driver_common import (
    HostRegisterFlags,
    StreamPriorityRange as _OverlayStreamPriorityRange,
    _check_dim_in_range,
)
from max.gpu.host._driver_handles import _DeviceContextPtr
from max.gpu.host.info import default_accelerator
from max.gpu.host.launch_config import (
    ExecutionConfig,
    GridBlockExecutionConfig,
    NearComputeGeneralPurposeScratchpadExecutionConfig,
)
from .host_types import (
    CompletionFlag,
    _CompletionFlagBox,
    Device,
    DeviceEvent,
    DeviceStream,
    _HALDeviceStream,
)
from max._driver.max_license.device_context_dispatch.device_buffer import (
    DeviceBuffer,
    _HALBufferInner,
    _HALDeviceBuffer,
    _HostRegisterHold,
)
from max._driver.max_license.device_context_dispatch.host_buffer import (
    HostBuffer,
)


# ===-------------------------------------------------------------------===#
# HAL driver and plugin loading
# ===-------------------------------------------------------------------===#
# The HAL backend loads its accelerator and CPU plugins from
# `MODULAR_DRIVER_PLUGINS` once per process. This section holds the loaders and
# the process-global handles they fill in; `DeviceContext.__init__` reads them.


def _driver_satisfies_api(driver_name: String, api: String) -> Bool:
    """Reports whether the single loaded HAL driver satisfies a requested API.

    The HAL backend loads exactly one accelerator driver. A request is
    satisfied by a case-insensitive match against the driver's name (for
    example `"cuda" == "cuda"`), or by the generic accelerator alias `"gpu"`,
    which any loaded GPU driver answers regardless of its concrete vendor name.
    """
    var d = driver_name.lower()
    var a = api.lower()
    if a == "gpu":
        return d != "cpu"
    return d == a


def _plugin_spec_entry(api: String) raises -> DriverPluginEntry:
    """Returns the first `MODULAR_DRIVER_PLUGINS` entry that satisfies `api`.

    Args:
        api: The requested device API, such as "cpu", "gpu" or "cuda".

    Returns:
        The matching entry.

    Raises:
        If `MODULAR_DRIVER_PLUGINS` is not set or no entry satisfies `api`.
    """
    var plugin_spec = getenv("MODULAR_DRIVER_PLUGINS")
    if not plugin_spec:
        raise Error("MODULAR_DRIVER_PLUGINS not set")
    # The spec may list several plugins ("CUDA@/x.so;CPU@/y.so").
    for entry in parse_driver_plugins(plugin_spec):
        if _driver_satisfies_api(entry.name, api):
            return entry.copy()
    raise Error(
        String(t"Requested API {api} not provided by MODULAR_DRIVER_PLUGINS")
    )


def _load_gpu_driver() -> Optional[ArcPointer[Driver]]:
    """Loads the accelerator plugin named by `MODULAR_DRIVER_PLUGINS`.

    Used as the one-time initializer for `_GPU_DRIVER`; see that global. It
    backs a `_Global` initializer, so it must not raise: a missing or
    unloadable plugin is reported as an empty `Optional`.
    """
    try:
        return Optional(Driver.create(_plugin_spec_entry("gpu")))
    except:
        return None


comptime _GPU_DRIVER = _Global["MODULAR_HAL_GPU_DRIVER", _load_gpu_driver]


@fieldwise_init
struct _CPUPlugin(Copyable, Movable):
    """The CPU plugin's driver and its device 0."""

    var driver: ArcPointer[Driver]
    var device_core: ArcPointer[_DeviceCore]


def _open_cpu_plugin() raises -> _CPUPlugin:
    """Loads the CPU plugin named by `MODULAR_DRIVER_PLUGINS` and opens device 0.

    Returns:
        The loaded driver and device.

    Raises:
        If the plugin is not named, does not load, or has no device 0.
    """
    var driver = Driver.create(_plugin_spec_entry("cpu"))
    var device_core = ArcPointer(_DeviceCore(driver[], 0))
    return _CPUPlugin(driver=driver^, device_core=device_core^)


def _load_cpu_plugin() -> Optional[_CPUPlugin]:
    """Opens the CPU plugin; the one-time initializer for `_CPU_PLUGIN`.

    It backs a `_Global` initializer, so it must not raise: a missing or
    unloadable plugin is reported as an empty `Optional`.
    """
    try:
        return Optional(_open_cpu_plugin())
    except:
        return None


# CPU kernels create a CPU context per call (`sync_parallelize` does when it is
# given none). Loading the plugin per context would put a `dlopen`, and a
# symbol lookup per entry point and extension, on every CPU kernel launch.
comptime _CPU_PLUGIN = _Global["MODULAR_HAL_CPU_PLUGIN", _load_cpu_plugin]


def _accelerator_api_and_arch(device_id: Int) raises -> Tuple[String, String]:
    """Returns the accelerator plugin's API and a device's arch.

    Reads both from the process-global driver without opening a context, which
    some plugins allow only one of per device.

    Args:
        device_id: The device to query.

    Returns:
        The device API, as `DeviceContext.api()` reports it, and the plugin's
        arch name.

    Raises:
        If no accelerator plugin is loaded, the plugin was loaded without an
        API name, or the plugin has no arch for the device.
    """
    var maybe_driver = _GPU_DRIVER.get_or_create_ptr()
    guard case .some(driver) = maybe_driver[] else:
        raise Error("no accelerator driver plugin is loaded")
    var api = String(driver[].name()).lower()
    # A plugin listed as a bare path, without a `name@`, is named after
    # its file, which is no API and so no `--target-accelerator` vendor
    # either.
    if "/" in api or api.endswith(".so"):
        raise Error("the accelerator plugin has no API name: ", api)
    # The arch is read from the device, which needs no static target.
    var device = _HALDevice[CompilationTarget._unknown()](
        driver[], Int64(device_id)
    )
    return (api, device.arch())


def _open_cpu_driver_and_device_core() raises -> (
    Tuple[ArcPointer[Driver], ArcPointer[_DeviceCore]]
):
    """Opens the CPU plugin's driver and its device 0 core."""
    # `_open_cpu_plugin` only loads a plugin that satisfies "cpu", so the
    # driver needs no api check here.
    var maybe_plugin = _CPU_PLUGIN.get_or_create_ptr()
    guard case .some(plugin) = maybe_plugin[] else:
        # The cached load drops its error; load again to raise it.
        _ = _open_cpu_plugin()
        raise Error("failed to load the CPU plugin")
    return (plugin.driver.copy(), plugin.device_core.copy())


def _open_accelerator_driver_and_device_core(
    api: String, device_id: Int
) raises -> Tuple[ArcPointer[Driver], ArcPointer[_DeviceCore]]:
    """Opens the accelerator driver and the core of one of its devices."""
    var chosen = _plugin_spec_entry(api)
    # Shared so peer calls get both contexts from one driver.
    var maybe_driver = _GPU_DRIVER.get_or_create_ptr()
    guard case .some(driver) = maybe_driver[] else:
        # `_Global` init drops the load error; reload to raise it.
        _ = Driver.create(chosen)
        raise Error(String(t"failed to load accelerator plugin '{chosen}'"))
    var driver_name = driver[].name()
    if not _driver_satisfies_api(String(driver_name), api):
        raise Error(
            String(t"Requested API {api} not supported by driver {driver_name}")
        )
    var count = Int(driver[].device_count())
    if device_id < 0 or device_id >= count:
        raise Error(String(t"device_id {device_id} out of range [0, {count})"))
    return (
        driver.copy(),
        ArcPointer(_DeviceCore(driver[], Int64(device_id))),
    )


def _open_driver_and_device_core[
    is_cpu: Optional[Bool] = None
](api: String, device_id: Int) raises -> Tuple[
    ArcPointer[Driver], ArcPointer[_DeviceCore]
]:
    """Opens the driver and device core that serve `api`.

    Parameters:
        is_cpu: Whether `api` is "cpu", if the caller knows at compile time.
            Then only the matching branch is compiled, which cuts compile time
            for CPU-only code by leaving out the accelerator path.
    """
    comptime if is_cpu:
        comptime if is_cpu.value():
            return _open_cpu_driver_and_device_core()
        else:
            return _open_accelerator_driver_and_device_core(api, device_id)
    else:
        if api.lower() == "cpu":
            return _open_cpu_driver_and_device_core()
        return _open_accelerator_driver_and_device_core(api, device_id)


struct _PeerState(Movable):
    """Process-wide peer-access state, as in the legacy C++ `canAccessPeer_`.

    `lock` guards only this bookkeeping, never a driver call, because
    collectives read `all_enabled` from AsyncRT workers. The writer that
    completes the matrix publishes `all_enabled`, so readers never lock.
    """

    var lock: BlockingSpinLock
    var all_enabled: Atomic[Int32]
    var device_count: Int
    var enabled: List[Bool]
    # Releasing the last ref resets the CUDA primary context and its peer grant.
    var contexts: List[Optional[Context.Unknown]]

    def __init__(out self, device_count: Int):
        self.lock = BlockingSpinLock()
        self.all_enabled = Atomic[Int32](0)
        self.device_count = device_count
        self.enabled = List[Bool](
            length=device_count * device_count, fill=False
        )
        self.contexts = List[Optional[Context.Unknown]](
            length=device_count, fill=None
        )

    def retain(mut self, device_id: Int, context: Context[_]):
        if not self.contexts[device_id]:
            self.contexts[device_id] = context.copy().into_unknown_target()

    def record_enabled(
        mut self,
        src: Int,
        src_context: Context[_],
        dst: Int,
        dst_context: Context[_],
    ):
        """Records a granted `src` -> `dst` pair. Call with `lock` held."""
        self.retain(src, src_context)
        self.retain(dst, dst_context)
        self.enabled[src * self.device_count + dst] = True
        self.enabled[src * self.device_count + src] = True
        if self.all_set():
            self.all_enabled.store(1)

    def all_set(self) -> Bool:
        if self.device_count < 2:
            return False
        for b in self.enabled:
            if not b:
                return False
        return True


def _init_peer_state() -> _PeerState:
    # `_Global` initializers must not raise; no plugin means zero devices.
    try:
        var maybe_driver = _GPU_DRIVER.get_or_create_ptr()
        if case .some(driver) = maybe_driver[]:
            return _PeerState(Int(driver[].device_count()))
        return _PeerState(0)
    except:
        return _PeerState(0)


comptime _PEER_STATE = _Global["MODULAR_HAL_PEER_STATE", _init_peer_state]


@fieldwise_init
struct _SharedContexts(Movable):
    """One HAL context per device: plugins keep buffer tables per context."""

    var lock: BlockingSpinLock
    # Device ids repeat across drivers, so the key includes the driver.
    var contexts: Dict[Tuple[Int, Int], WeakPointer[_ContextCore]]


def _init_shared_contexts() -> _SharedContexts:
    return _SharedContexts(
        lock=BlockingSpinLock(),
        contexts=Dict[Tuple[Int, Int], WeakPointer[_ContextCore]](),
    )


comptime _SHARED_CONTEXTS = _Global[
    "MODULAR_HAL_SHARED_CONTEXTS", _init_shared_contexts
]


# TODO(DRIV-839): move into the HAL as an explicit `Device.shared_context()`.
def _shared_context[
    target: CompilationTarget
](driver: ArcPointer[Driver], device: _HALDevice[target]) raises -> Context[
    target
]:
    """Returns the device's live context, or creates and records one."""
    # Each `DeviceContext` makes its own stream, so a plugin that limits the
    # queues per context gets a context per `DeviceContext`.
    if Bool(device.max_queues_per_context()):
        return device.get_context()
    var key = (Int(Pointer(to=driver[])), Int(device._core[].id))
    var shared = _SHARED_CONTEXTS.get_or_create_ptr()
    # Create under the lock: a one-context-per-device plugin refuses a second.
    with BlockingScopedLock(shared[].lock):
        if case .some(weak) = shared[].contexts.get(key):
            if case .some(core) = weak.try_upgrade():
                return Context[target](core)
        var context = device.get_context()
        shared[].contexts[key] = WeakPointer(downgrade=context._core)
        return context


def _check_copy_src_size(dst: Buffer[_], src: Buffer[_]) raises:
    """Raises if `src` holds fewer bytes than a copy sized by `dst` reads."""
    if src._core.byte_size < dst._core.byte_size:
        raise Error(
            String(
                t"enqueue_copy: src is {src._core.byte_size} bytes but dst"
                t" needs {dst._core.byte_size} bytes"
            )
        )


def _memset_value_as_u64[dtype: DType](val: Scalar[dtype]) -> UInt64:
    """Packs a scalar value into the low bytes of a UInt64 for `set_memory`.

    This logic is copied directly from the existing DeviceContext, but is
    refactored into a separate function for conciceness.
    """
    comptime bitwidth = 8 * size_of[dtype]()
    comptime assert (
        bitwidth == 8 or bitwidth == 16 or bitwidth == 32 or bitwidth == 64
    ), "bitwidth of memset dtype must be one of [8, 16, 32, 64]"
    comptime if dtype == .bool:
        return UInt64(val.cast[.uint8]())
    elif bitwidth == 8:
        return UInt64(Int(bitcast[.uint8, 1](val)))
    elif bitwidth == 16:
        return UInt64(Int(bitcast[.uint16, 1](val)))
    elif bitwidth == 32:
        return UInt64(bitcast[.uint32, 1](val))
    else:
        return bitcast[.uint64, 1](val)


def _check_device_to_device_copy[
    target: CompilationTarget, dtype: DType
](
    ctx: _HALDeviceContext[target],
    dst_buf: _HALDeviceBuffer[dtype],
    src_buf: _HALDeviceBuffer[dtype],
) raises:
    # Runs before any cross-stream wait, which would hand this plugin
    # another driver's event.
    var dst_device = dst_buf._inner[]._buffer._context[].device_id()
    if dst_device != ctx._device[]._core[].id:
        raise Error(
            String(
                t"enqueue_copy destination is on device {dst_device}, not"
                t" on this context's device {ctx._device[]._core[].id}"
            )
        )
    var src_context = src_buf._inner[]._buffer._context
    if src_context[].device_id() != ctx._device[]._core[].id and not (
        src_context[]._core[]._raw is ctx._context[]._core[]._raw
    ):
        raise Error(
            "enqueue_copy source is on another driver; cross-device"
            " copies need both buffers on the same driver"
        )


def _enqueue_copy_device_to_device[
    target: CompilationTarget, dtype: DType
](
    ctx: _HALDeviceContext[target],
    dst_buf: _HALDeviceBuffer[dtype],
    src_buf: _HALDeviceBuffer[dtype],
) raises:
    ref src = src_buf._inner[]._buffer
    _enqueue_copy_device_to_device(
        ctx, dst_buf._inner[]._buffer.view(), src.view(), src._context[]
    )


def _enqueue_copy_device_to_device[
    target: CompilationTarget, src_target: CompilationTarget
](
    ctx: _HALDeviceContext[target],
    dst: BufferView,
    src: BufferView,
    src_context: Context[src_target],
) raises:
    if src_context.device_id() == ctx._device[]._core[].id:
        ctx._stream[].copy_intra_device(dst, src)
    else:
        ctx._stream[].copy_inter_device(dst, src, src_context._core[]._handle)


def use_legacy_backend() -> Bool:
    """Returns whether this build executes through the legacy backend.

    A build uses exactly one of the two device context implementations, so every
    wrapper's `A if use_legacy_backend() else B` shares this one condition. Keep
    it a plain call, not an alias or `@always_inline`: the compiler refines such
    a type to an arm inside a matching `comptime if` only while the condition
    stays unevaluated.

    Returns:
        True when the build uses the legacy device context.
    """
    return not HAL_DEVICE_CONTEXT


@fieldwise_init
struct _HALDeviceContext[target: CompilationTarget](
    ImplicitlyCopyable, RegisterPassable
):
    """The state of a `DeviceContext` on the HAL backend."""

    comptime Unknown = _HALDeviceContext[CompilationTarget._unknown()]
    """DeviceContext type whose compilation target is not statically known."""

    var _driver: ArcPointer[Driver]
    var _device: _HALDevice[Self.target]
    var _context: Context[Self.target]
    var _stream: ArcPointer[Stream[Self.target]]


struct DeviceContext[target: CompilationTarget = default_accelerator()](
    ImplicitlyCopyable, RegisterPassable
):
    """Represents a single stream of execution on a particular accelerator
    (GPU).

    A `DeviceContext` serves as the low-level interface to the accelerator
    inside a MAX [custom operation](/max/develop/custom-ops/) and provides
    methods for allocating buffers on the device, copying data between host and
    device, and for compiling and running functions (also known as kernels) on
    the device.

    Parameters:
        target: The accelerator targeted by this device context.

    The device context can be used as a
    [context manager](https://mojolang.org/docs/manual/errors/context-managers/).
    For example:

    ```mojo
    from max.gpu.host import DeviceContext
    from max.gpu import thread_idx

    def kernel():
        print("hello from thread:", thread_idx.x, thread_idx.y, thread_idx.z)

    with DeviceContext() as ctx:
        ctx.enqueue_function[kernel](grid_dim=1, block_dim=(2, 2, 2))
        ctx.synchronize()
    ```
    """

    # ===-------------------------------------------------------------------===#
    # Backend selection
    # ===-------------------------------------------------------------------===#

    comptime _Legacy = LegacyDeviceContext[Self.target]
    comptime _HAL = _HALDeviceContext[Self.target]
    comptime _Impl = Self._Legacy if use_legacy_backend() else Self._HAL

    comptime MaxPlugin = MaxPluginForTarget[Self.target]
    """The MAX plugin selected for this context's target."""

    # ===-------------------------------------------------------------------===#
    # Aliases
    # ===-------------------------------------------------------------------===#

    # DeviceContext is only usable on hosts so `current()` will always be a CPU.
    comptime CPU = DeviceContext[CompilationTarget.current()]
    """DeviceContext type for the current CPU target."""

    comptime Unknown = DeviceContext[CompilationTarget._unknown()]
    """DeviceContext type whose compilation target is not statically known."""

    comptime Optional[
        target: CompilationTarget = default_accelerator()
    ] = Optional[DeviceContext[target]]
    """Convenience type alias for an `Optional[DeviceContext[_]]` type parameter.

    This associated type worksaround Mojo's missing support for nested
    auto-parameterization. Mojo does not currently support argument types like:

    ```mojo
    ctx: Optional[DeviceContext[_]],
    ```

    because `_` unbound parameters can only be used in the top-level type of a
    argument type annotation.

    However, using this alias, auto-parameterization works:

    ```mojo
    ctx: DeviceContext.Optional,

    # equivalent, also works:
    ctx: DeviceContext.Optional,
    ```

    This alias may be removed once Mojo supports nested auto-parameterization.
    """

    comptime NoneValue = Optional[DeviceContext.CPU]()
    """Convenience helper for constructing a default value for
    `DeviceContext.Optional` parameters. This guides type inference to the CPU
    `target` when the default argument value is used, so omitting the context
    means "run on the CPU".

    Intended to be used like:

    ```mojo
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ```
    """

    comptime default_device_info = Self.target.gpu_info()
    """`GPUInfo` object for the default accelerator."""

    comptime _PluginExecutionConfigType: ExecutionConfig = (
        Self.MaxPlugin.ExecutionConfigType
    )
    comptime _plugin_has_clusters = conforms_to(
        Self._PluginExecutionConfigType, ClusterExecutionConfig
    )
    comptime _plugin_has_attributes = conforms_to(
        Self._PluginExecutionConfigType, LaunchAttributeHolderExecutionConfig
    )

    comptime ContextExecutionConfigType: ExecutionConfig = (
        GPUExecutionConfiguration[
            has_cluster_dim=_supports_cluster_launch[Self.target](),
            has_launch_attributes=Self.target.is_nvidia_gpu(),
        ]
    ) if use_legacy_backend() else (
        Self._PluginExecutionConfigType if not conforms_to(
            Self._PluginExecutionConfigType, GridBlockExecutionConfig
        ) else GPUExecutionConfiguration[
            has_cluster_dim=Self._plugin_has_clusters,
            has_launch_attributes=Self._plugin_has_attributes,
        ]
    )
    """The launch configuration type with every launch capability this target
    supports.

    On NVIDIA targets it carries launch attributes, and from sm_90 on also
    thread block clusters. When the plugin's own configuration isn't
    grid/block shaped, it's that configuration.

    Generic code checks for a capability with `conforms_to`, for example
    `conforms_to(DeviceContext[].ContextExecutionConfigType,
    ClusterExecutionConfig)`.
    """

    comptime ExecutionConfigWithDumps[
        *,
        asm_dump: _DumpPath = False,
        vendor_ir_dump: _DumpPath = False,
        llvm_dump: _DumpPath = False,
        print_ptxas_info: Bool = False,
    ] = GPUExecutionConfiguration[
        has_cluster_dim=conforms_to(
            Self.ContextExecutionConfigType, ClusterExecutionConfig
        ),
        has_launch_attributes=conforms_to(
            Self.ContextExecutionConfigType,
            LaunchAttributeHolderExecutionConfig,
        ),
        has_asm=not use_legacy_backend()
        and conforms_to(
            Self._PluginExecutionConfigType, AsmDumpableExecutionConfig
        ),
        has_vendor_ir=not use_legacy_backend()
        and conforms_to(
            Self._PluginExecutionConfigType, VendorIRDumpableExecutionConfig
        ),
        has_ptxas_info=not use_legacy_backend()
        and conforms_to(
            Self._PluginExecutionConfigType, PtxasInfoExecutionConfig
        ),
        dumps=_KernelDumps(
            asm=asm_dump,
            vendor_ir=vendor_ir_dump,
            llvm=llvm_dump,
            ptxas_info_verbose=print_ptxas_info,
        ),
    ]
    """A grid/block `ContextExecutionConfigType` that also names where a
    launch dumps its kernel.

    It has the launch capabilities of `ContextExecutionConfigType` and the
    dump forms this target's plugin has: `asm_dump` for the assembly,
    `vendor_ir_dump` for the vendor IR and `llvm_dump` for the optimized LLVM
    IR. Each takes `True` to print the form, or a path or a function
    returning one, and a `%` in a path is replaced with the module name.
    Asking for a form the target lacks fails to compile. On NVIDIA targets,
    `print_ptxas_info` also prints the `ptxas -v` resource usage. Only the
    HAL `DeviceContext` reads dumps from a configuration; with the legacy
    one, call `dump_kernel` instead.

    The paths are compile-time values, so a launch can keep a dump that a
    define of your own turns on, and it costs nothing while the define is
    unset:

    ```mojo
    from std.sys import get_defined_bool

    ctx.enqueue_function[kernel](
        execution_config=DeviceContext[].ExecutionConfigWithDumps[
            asm_dump=get_defined_bool["DUMP_MY_KERNELS"]()
        ](grid_dim=1, block_dim=1)
    )
    ```
    """

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _impl: Self._Impl

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @staticmethod
    @inline(.always)
    def _default_api() -> String:
        """Returns the device API that matches this context's target.

        Resolving the API from `Self.target` keeps CPU targets from looking up
        GPU device info, which only exists for accelerator targets.

        Returns:
            `"cpu"` for a CPU target, otherwise the API of the target
            accelerator.
        """
        comptime if Self.target.is_cpu():
            return "cpu"
        else:
            return String(Self.default_device_info.api)

    @staticmethod
    def _api_matches_target(api: String) -> Bool:
        """Checks that a requested device API is one this target can run on.

        Args:
            api: Requested device API, such as "cpu", "gpu", "cuda" or "hip".

        Returns:
            `True` if a CPU target is paired with "cpu", or any other target
            is paired with a non-CPU API.
        """
        comptime if use_legacy_backend():
            return LegacyDeviceContext[Self.target]._api_matches_target(api)
        else:
            return (api.lower() == "cpu") == Self.target.is_cpu()

    @inline(.always)
    def __init__(
        out self,
        device_id: Int = 0,
        *,
        var api: String = Self._default_api(),
    ) raises:
        """Constructs a `DeviceContext` for the specified device.

        This initializer creates a new device context for the specified accelerator device.
        The device context provides an interface for interacting with the GPU, including
        memory allocation, data transfer, and kernel execution.

        Args:
            device_id: ID of the accelerator device. If not specified, uses
                the default accelerator (device 0).
            api: Requested device API (for example, "cuda" or "hip"). Defaults
                to the device API of this context's target, which is "cpu" for
                a CPU target.

        Raises:
            If `api` does not match this context's target (a CPU target
            requires "cpu" and any other target requires a non-CPU API), if
            device initialization fails, or if the specified device is not
            available.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        # Create a context for the default GPU
        var ctx = DeviceContext()

        # Create a context for a specific GPU (device 1)
        var ctx2 = DeviceContext(1)
        ```
        """
        comptime if use_legacy_backend():
            self._impl = Self._Legacy(device_id=device_id, api=api^)
        else:
            if not Self._api_matches_target(api):
                raise Error(
                    String(
                        t"DeviceContext with target"
                        t" {StaticString(Self.target.__triple())} cannot be"
                        t" created with api '{api}'"
                    )
                )

            var hal_driver, hal_device_core = _open_driver_and_device_core[
                Self.target.is_cpu()
            ](api, device_id)

            self = Self(unchecked_from_core=hal_device_core, driver=hal_driver^)

    @doc_hidden
    def __init__(
        out self,
        *,
        unchecked_from_core: ArcPointer[_DeviceCore],
        var driver: ArcPointer[Driver],
    ) raises where not use_legacy_backend():
        """Constructs a HAL `DeviceContext` from a device core, without
        checking its target or API.

        The runtime device behind the core must exactly match the static
        `target`.

        Args:
            unchecked_from_core: The target-independent state of the device.
            driver: The driver the device belongs to.
        """
        var hal_device = _HALDevice[Self.target](
            unchecked_from_core=unchecked_from_core
        )
        var hal_context = _shared_context(driver, hal_device)
        var hal_stream = ArcPointer(hal_context[].create_stream())
        self._impl = Self._HAL(driver^, hal_device^, hal_context^, hal_stream^)

    @doc_hidden
    def __init__(
        out self, *, try_cast_target: DeviceContext.Unknown
    ) raises where not use_legacy_backend():
        """Recovers the static target of a context with an unknown target.

        Finds the extension set of `target` for the context's driver, and
        builds it on first use.

        Args:
            try_cast_target: The context to recover the target of.

        Raises:
            If the context's API does not match `target`.
        """
        var api = try_cast_target.api()
        if api != Self._default_api():
            raise Error(
                String(
                    t"casting a DeviceContext with api '{api}' to target"
                    t" {StaticString(Self.target.__triple())} is not supported"
                )
            )
        var hal = try_cast_target.unwrap_hal()
        var hal_device = _HALDevice[Self.target](
            unchecked_from_core=hal._device._core
        )
        var hal_context = Context[Self.target](hal._context._core)
        # FIXME: Avoid a fragile rebind by moving to storing reference counted
        #   non-generic stream core data.
        # A `Stream` stores no extension set, so `Stream[A]` and `Stream[B]`
        # have the same layout. The shared pointer has to be retyped, because
        # its payload cannot move out of the `ArcPointer`.
        var hal_stream = rebind_var[ArcPointer[Stream[Self.target]]](
            hal._stream.copy()
        )
        self._impl = Self._HAL(
            hal._driver.copy(), hal_device^, hal_context^, hal_stream^
        )

    # ===-------------------------------------------------------------------===#
    # Factory methods
    # ===-------------------------------------------------------------------===#

    @staticmethod
    def cpu() -> DeviceContext.CPU:
        """Creates a CPU `DeviceContext`.

        Returns:
            A new CPU `DeviceContext`.
        """
        try:
            return DeviceContext.CPU(api="cpu")
        except e:
            abort(t"unable to create CPU DeviceContext: {e}")

    @inline(.always)
    def assert_cpu_target(var self) -> DeviceContext.CPU:
        """Temporary function to assert and cast this DeviceContext to the CPU
        target.

        This method will be removed once all uses have migrated to static CPU
        DeviceContext target types.

        The check is performed at runtime on the context's API, since the
        static `target` of a plain `DeviceContext` is always the default
        accelerator, even for contexts created with `api="cpu"`.

        Returns:
            This device context cast to the CPU target.
        """
        if self.api() != "cpu":
            abort(
                String(
                    t"using DeviceContext with non-CPU target is not supported"
                    t" from: {call_location()}"
                )
            )
        return rebind_var[DeviceContext.CPU](self^)

    # FIXME: The more obvious spelling of this currently crashes the compiler:
    #    context.map(DeviceContext.assert_cpu_target)
    @staticmethod
    def _map_assert_cpu_target(
        ctx: DeviceContext.Optional,
    ) -> Optional[DeviceContext.CPU]:
        var cpu_ctx = Optional[DeviceContext.CPU]()
        if case .some(gpu_ctx) = ctx:
            cpu_ctx = gpu_ctx.assert_cpu_target()
        return cpu_ctx^

    # TODO(MSTDL-3258): Remove once all APIs fully support generic DeviceContext
    @inline(.always)
    def assert_default_target(self) -> DeviceContext[]:
        """Temporary function to assert and cast this DeviceContext to the
        default target.

        This method will be removed once all APIs fully support generic target
        parameters.

        Constraints:
            This DeviceContext must be using the default target, else a compile
            time assertion will fail.

        Returns:
            This device context cast to the default target.
        """
        comptime if use_legacy_backend():
            return DeviceContext[](_impl=self._impl.assert_default_target())
        else:
            comptime assert Self.target._eq_triple_and_arch[
                default_accelerator()
            ](), String(
                t"using DeviceContext with non-default target is not supported"
                t" from: {call_location()}"
            )
            return DeviceContext[](
                _impl=rebind_var[DeviceContext[]._Impl](self._impl.copy())
            )

    @inline(.always)
    def into_unknown_target(deinit self) -> DeviceContext.Unknown:
        """Consumes this DeviceContext and erases its static target.

        For code that only uses the context's handle, so it neither needs nor
        should assume a target. Copy the context first to keep using the
        original.

        Returns:
            This device context with an unknown target.
        """
        return DeviceContext.Unknown(
            _impl=rebind_var[DeviceContext.Unknown._Impl](self._impl^)
        )

    # ===-------------------------------------------------------------------===#
    # Escape hatches
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    def __init__(out self, *, var _impl: Self._Impl):
        """Wraps an already-constructed backend context.

        Args:
            _impl: The backend context to take ownership of.
        """
        self._impl = _impl^

    @doc_hidden
    def __init__(out self, *, _legacy: Self._Legacy) where use_legacy_backend():
        """Wraps a legacy context.

        Only available in a build whose backend is the legacy one.

        Args:
            _legacy: The legacy device context to wrap.
        """
        self._impl = _legacy

    @doc_hidden
    def __init__(out self, ctx_ptr: _DeviceContextPtr[mut=True]):
        """Wraps the runtime's native context handle.

        Args:
            ctx_ptr: The native handle of the context.
        """
        comptime if use_legacy_backend():
            self._impl = Self._Legacy(ctx_ptr)
        else:
            self._impl = (
                ctx_ptr.unsafe_value()
                .unsafe_bitcast[NoneType]()
                .unsafe_bitcast[Self._HAL]()[]
            )
            # The runtime built this context for an unknown target, so the
            # driver has no extension set for `Self.target` yet.
            try:
                ref raw = self._impl._context._core[]._raw[]
                _ = raw._unsafe_mut_extension_cache().get_or_build[
                    Context[Self.target].HALExtensions
                ](raw._raw._lib, raw._raw.so_path)
            except e:
                abort(t"DeviceContext: failed to build the extension set: {e}")

    @doc_hidden
    def __init__(out self, handle: OpaquePointer[MutUnsafeUntrackedOrigin]):
        """Wraps an opaque pointer to the runtime's native context.

        Args:
            handle: The opaque pointer to the native context.
        """
        comptime if use_legacy_backend():
            self._impl = Self._Legacy(
                rebind[OpaquePointer[UnsafeUntrackedOrigin[mut=True]]](handle)
            )
        else:
            self._impl = handle.unsafe_bitcast[Self._HAL]()[]

    def unwrap_legacy(self) -> Self._Legacy:
        """Returns the underlying legacy context.

        For code that needs a legacy-only member. Only valid in a build whose
        backend is the legacy one.

        Returns:
            The legacy device context this wrapper holds.
        """
        comptime assert (
            use_legacy_backend()
        ), "unwrap_legacy is only available in a legacy DeviceContext build"
        return self._impl

    def unwrap_hal(self) -> Self._HAL:
        """Returns the underlying HAL context.

        For code that needs a HAL-only member. Only valid in a build whose
        backend is the HAL one.

        Returns:
            The HAL device context this wrapper holds.
        """
        comptime assert (
            not use_legacy_backend()
        ), "unwrap_hal is only available in a HAL DeviceContext build"
        return self._impl

    @doc_hidden
    def _hal_stream(
        ref self,
    ) -> ref[self] ArcPointer[
        Stream[Self.target]
    ] where not use_legacy_backend():
        """Returns the HAL stream this context copies and launches on.

        Unlike `unwrap_hal()`, this returns a reference, so it copies no
        `ArcPointer`.

        Constraints:
            The build must use the HAL backend.

        Returns:
            A reference to the context's HAL stream.
        """
        return self._impl._stream

    @doc_hidden
    def _handle_ptr(self) -> _DeviceContextPtr[mut=True]:
        """Returns the backend's native context handle.

        For the AsyncRT calls that the shared kernel-load and capture helpers
        make on the context directly.

        Legacy backend only: a HAL build that calls it does not compile.

        Returns:
            The handle of the backend context this wrapper holds.
        """
        comptime if use_legacy_backend():
            return self._impl._handle
        else:
            # The HAL backend has no native context handle. An AsyncRT call
            # given null fails far from its cause, or reads freed state.
            comptime assert use_legacy_backend(), (
                "DeviceContext._handle_ptr: the HAL backend has no native"
                " context handle; use a HAL API instead"
            )
            return None

    @doc_hidden
    def _identity(self) -> Int:
        """Returns a value that identifies this context.

        Copies of a context share its identity. Use it to key per-context
        state.

        Returns:
            On the HAL backend, the id the context's stream got when it was
            created, which the process never reuses. On the legacy backend,
            the native handle's address, which a later context can reuse.
        """
        comptime if use_legacy_backend():
            return Int(self._impl._handle.value())
        else:
            return self._impl._stream[]._id

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    def __enter__(var self) -> Self:
        """Enables the use of DeviceContext in a 'with' statement context manager.

        This method allows DeviceContext to be used with Python-style context managers,
        which ensures proper resource management and cleanup when the context exits.

        Returns:
            The DeviceContext instance to be used within the context manager block.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        # Using DeviceContext as a context manager
        with DeviceContext() as ctx:
            # Perform GPU operations
            # Resources are automatically released when exiting the block
            pass
        ```
        """
        return self^

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    def synchronize(self) raises:
        """Synchronizes the device context, waiting for all enqueued operations
        to complete.

        This method blocks until all previously enqueued work on the context's
        stream has finished.

        Raises:
            If the synchronization operation fails.
        """
        comptime if use_legacy_backend():
            self._impl.synchronize()
        else:
            self._impl._stream[].synchronize()

    @deprecated("Use `DeviceContext.device().id` instead.")
    def id(self) raises -> Int64:
        """Returns the ID of the device this context is associated with.

        Returns:
            The device ID.

        Raises:
            If querying the device ID fails.
        """
        return self.device().id

    def get_memory_info(self) raises -> Tuple[c_size_t, c_size_t]:
        """Returns the free and total memory size for this device.

        This method queries the current state of device memory, providing
        information about how much memory is available and the total memory
        capacity of the device. This is useful for memory management and
        determining if there's enough space for planned operations.

        Returns:
            A tuple of (free memory, total memory) in bytes.

        Raises:
            If there's an error retrieving the memory information, or the
            device can't measure its free memory.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        var ctx = DeviceContext()
        try:
            (free, total) = ctx.get_memory_info()
            print("Free memory:", free / (1024*1024), "MB")
            print("Total memory:", total / (1024*1024), "MB")
        except:
            print("Failed to get memory information")
        ```
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.get_memory_info()

        var info = self._impl._context[].get_memory_info()
        if info[0] == MEMORY_UNKNOWN:
            raise Error("free memory could not be measured on this device")
        return (c_size_t(info[0]), c_size_t(info[1]))

    @deprecated("Use `DeviceContext.device().get_attribute()` instead.")
    def get_attribute(self, attr: DeviceAttribute) raises -> Int:
        """Returns the value of a device attribute.

        Args:
            attr: The device attribute to query.

        Returns:
            The attribute's value.

        Raises:
            If querying the attribute fails.
        """
        return self.device().get_attribute(attr)

    def compute_capability(self) raises -> Int:
        """Returns the compute capability of this device.

        Returns:
            The device's compute capability.

        Raises:
            If querying the compute capability fails.
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.compute_capability()

        var major = self.device().get_attribute(
            DeviceAttribute.COMPUTE_CAPABILITY_MAJOR
        )
        # TODO: Apple GPUs report the chip generation (M1-M5) directly as the
        # compute capability, matching the native MetalDeviceContext
        # (`MetalDevice::computeCapability` returns the MAJOR only). The
        # major/minor split in device attributes is not portable and should be
        # changed.
        if self.api() == "metal":
            return major
        var minor = self.device().get_attribute(
            DeviceAttribute.COMPUTE_CAPABILITY_MINOR
        )
        return major * 10 + minor

    def set_as_current(self) raises:
        """For use with libraries that require a specific GPU context to be
        active. Sets the current device to the one associated with this
        DeviceContext.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext
        var ctx = DeviceContext(device_id=1)
        ctx.set_as_current()
        ```

        Raises:
            If there's an error setting the current device.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.set_as_current()
            return

        self._impl._context[].set_current()

    def api(self) -> String:
        """Returns the name of the API used to program the device.

        This method queries the underlying device context to determine which GPU programming
        API is being used for the current device. This information is useful for writing
        code that can adapt to different GPU architectures and programming models.

        Possible values are:

        - `"cuda"`: NVIDIA GPUs using CUDA.
        - `"hip"`: AMD GPUs using HIP.
        - `"metal"`: Apple GPUs using Metal.
        - `"cpu"`: CPU.
        - `""`: No accelerator available.

        Returns:
            The name of the API.
        """
        comptime if use_legacy_backend():
            return self._impl.api()
        else:
            # The HAL plugin names are "CUDA"/"HIP"/"Metal"; AsyncRT exposes
            # them lowercased so dispatchers can match `ctx.api() == "cuda"`.
            return String(self._impl._driver[].name()).lower()

    @deprecated("Use `DeviceContext.device().get_name()` instead.")
    def name(self) -> String:
        """Returns the device name, defined by the native device API.

        Returns:
            A string containing the device name.
        """
        try:
            return self.device().get_name()
        except e:
            abort(String(e))

    def get_api_version(self) raises -> Int:
        """Returns the API version associated with this device.

        This method retrieves the version number of the GPU driver currently
        installed on the system for the device associated with this context.
        The version is returned as an integer that can be used to check
        compatibility with specific features or to troubleshoot driver-related
        issues.

        Returns:
            An integer representing the driver version.

        Raises:
            If the driver version cannot be retrieved or if the device context
            is invalid.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        with DeviceContext() as ctx:
            # Get the API version
            var api_version = ctx.get_api_version()
            print("GPU API version:", api_version)
        ```
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.get_api_version()

        # TODO: HAL stub - returns 0. Plumb plugin-side `cuDriverGetVersion`
        # / `hipDriverGetVersion` when callers actually need to gate on
        # driver version.
        return 0

    @deprecated("Use `DeviceContext.device().get_arch()` instead.")
    def arch_name(self) raises -> String:
        """Returns the architecture name of this device.

        Returns:
            The device architecture name.

        Raises:
            If querying the architecture fails.
        """
        return self.device().get_arch()

    def is_compatible(self) -> Bool:
        """Returns True if this device is compatible with MAX.

        This method checks whether the current device is compatible with the
        Modular Accelerated Execution (MAX) runtime. It's useful for validating
        that the device can execute the compiled code before attempting operations.

        Returns:
            True if the device is compatible with MAX, False otherwise.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        var ctx = DeviceContext()
        print("Device is compatible with MAX:", ctx.is_compatible())
        ```
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.is_compatible()

        # TODO: HAL stub - always returns True. Hook this up to a plugin-side
        # compute-capability + driver-version check when real semantics
        # are needed.
        return True

    @deprecated("Use `DeviceContext.device().is_host_unified()` instead.")
    def is_host_unified(self) raises -> Bool:
        """Returns whether this device shares memory with the host.

        Returns:
            True when device and host memory are unified.

        Raises:
            If the query fails.
        """
        return self.device().is_host_unified()

    def is_graph_capturing(self) raises -> Bool:
        """Returns whether work enqueued on this context is only recorded.

        Returns:
            True while a graph capture is in progress. Always False on the HAL
            backend, which has no stream capture.

        Raises:
            If the query fails. The HAL backend never raises.
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.is_graph_capturing()

        # TODO(DRIV-687): answer from the queue once the HAL has stream capture.
        return False

    @staticmethod
    def number_of_devices(*, var api: String = Self._default_api()) -> Int:
        """Returns the number of devices available that support the specified
        API.

        Args:
            api: Requested device API (for example, "cuda" or "hip"). Defaults
                to the device API specified by the current target accelerator.

        Returns:
            The number of devices, or 0 if no driver plugin is available or the
            loaded plugin does not support the requested API.
        """
        comptime guard not use_legacy_backend() else:
            return LegacyDeviceContext[Self.target].number_of_devices(api=api^)

        # The built-in host (CPU) backend always provides a single device and
        # needs no plugin spec.
        if api.lower() == "cpu":
            return 1
        try:
            if not getenv("MODULAR_DRIVER_PLUGINS"):
                return 0
            # Reuse the process-global accelerator driver (loaded once).
            var maybe_driver = _GPU_DRIVER.get_or_create_ptr()
            if case .some(driver) = maybe_driver[]:
                if _driver_satisfies_api(driver[].name(), api):
                    return Int(driver[].device_count())
            return 0
        except:
            return 0

    # ===-------------------------------------------------------------------===#
    # Streams, events and completion flags
    # ===-------------------------------------------------------------------===#

    def stream(self) raises -> DeviceStream[Self.target]:
        """Returns the context's default stream.

        Returns:
            The default `DeviceStream`.

        Raises:
            If the stream cannot be created.
        """
        comptime if use_legacy_backend():
            return DeviceStream[Self.target](_impl=self._impl.stream())
        else:
            return DeviceStream[Self.target](
                _impl=_HALDeviceStream(self, self._impl._stream)
            )

    def create_stream(
        self, *, priority: Int = 0
    ) raises -> DeviceStream[Self.target]:
        """Creates a new stream on this context's device.

        Args:
            priority: Requested stream priority (0 for default). A backend
                without stream priorities ignores it and creates a default
                stream; `stream_priority_range()` then reports `(0, 0)`.

        Returns:
            The new `DeviceStream`.

        Raises:
            If the stream cannot be created.
        """
        comptime if use_legacy_backend():
            return DeviceStream[Self.target](
                _impl=self._impl.create_stream(priority=priority)
            )
        else:
            return DeviceStream[Self.target](
                _impl=_HALDeviceStream(
                    self,
                    ArcPointer(
                        self._impl._context[].create_stream(
                            priority_hint=Int32(priority)
                        )
                    ),
                )
            )

    def create_event(self) raises -> DeviceEvent:
        """Creates a new event for synchronization between streams.

        Returns:
            A `DeviceEvent` that can be used for synchronization.

        Raises:
            If the event cannot be created.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        var ctx = DeviceContext()

        var default_stream = ctx.stream()
        var new_stream = ctx.create_stream()

        # Create an event
        var event = ctx.create_event()

        # Record the event in the default stream
        default_stream.record_event(event)

        # new_stream waits for the event, then continues
        new_stream.enqueue_wait_for(event)
        default_stream.synchronize()
        ```
        """
        comptime guard not use_legacy_backend() else:
            return DeviceEvent(_impl=self._impl.create_event())

        # The HAL uses logical events where creation and recording happen in
        # one step. To work around this, create a `DeviceEvent` without a
        # backing HAL event and let the first `record_event` fill it in.
        return DeviceEvent(
            _impl=DeviceEvent._HAL(
                self.copy().into_unknown_target(),
                ArcPointer(Optional[Event[EVENT_FLAG_CPU_VISIBLE]](None)),
            )
        )

    def allocate_completion_flag(self) raises -> CompletionFlag:
        """Allocates a `CompletionFlag`, initialized to 0, on this device.

        Returns:
            The new flag.

        Raises:
            If the allocation fails, or if the device's plugin has no
            completion flags.
        """
        comptime guard not use_legacy_backend() else:
            return CompletionFlag(_impl=self._impl.allocate_completion_flag())

        return CompletionFlag(
            _impl=CompletionFlag._HAL(
                ArcPointer(_CompletionFlagBox(self.assert_default_target()))
            )
        )

    def supports_flag_wait(self) -> Bool:
        """Returns whether this device supports waiting on a completion flag.

        Returns:
            True when flag waits are supported.
        """
        _comptime_assert_known_static_target[Self.target]()
        comptime if use_legacy_backend():
            return self._impl.supports_flag_wait()
        else:
            # A context boxed under another target's type, such as a CPU
            # context in the accelerator's `DeviceContext[]`, would read the
            # wrong extension struct, so check the runtime API first.
            if self.api() != Self._default_api():
                return False
            comptime Ext = type_of(self._impl._context[].extensions())
            comptime if (
                Ext.has[RawPluginCompletionFlag]()
                and Ext.has[RawPluginCompletionFlagReset]()
            ):
                ref ext = self._impl._context[].extensions()
                return Bool(
                    try_extension[RawPluginCompletionFlag](ext)
                ) and Bool(try_extension[RawPluginCompletionFlagReset](ext))
            return False

    def num_streams(self) -> Int:
        """Returns the number of streams available on this device context.

        Returns:
            The number of streams available on this device context.
        """
        comptime assert (
            use_legacy_backend()
        ), "num_streams is only available on the legacy DeviceContext"
        return self._impl.num_streams()

    def select_stream(
        self, stream_id: Int
    ) raises -> DeviceContext[Self.target]:
        """Selects the stream that this context's work runs on.

        Args:
            stream_id: The index of the stream to select.

        Returns:
            A context bound to the selected stream.

        Raises:
            If the stream cannot be selected.
        """
        comptime assert (
            use_legacy_backend()
        ), "select_stream is only available on the legacy DeviceContext"
        return DeviceContext[Self.target](
            _impl=self._impl.select_stream(stream_id)
        )

    def create_external_stream(
        self, external_stream: Optional[MutPointer[NoneType, _]]
    ) raises -> DeviceStream[Self.target]:
        """Wraps a stream created outside of MAX.

        Args:
            external_stream: The native stream to wrap.

        Returns:
            A device stream backed by `external_stream`.

        Raises:
            If the stream cannot be wrapped.
        """
        comptime assert use_legacy_backend(), (
            "create_external_stream is only available on the legacy"
            " DeviceContext"
        )
        return DeviceStream[Self.target](
            _impl=self._impl.create_external_stream(external_stream)
        )

    def stream_priority_range(self) raises -> _OverlayStreamPriorityRange:
        """Returns the range of stream priorities supported by this device
        context.

        Returns:
            A `StreamPriorityRange` containing the minimum and maximum stream
            priorities. It is `(0, 0)` when the backend has no stream
            priorities, in which case `create_stream` ignores `priority`.

        Raises:
            If the query fails.
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.stream_priority_range()

        var lo: Int32
        var hi: Int32
        lo, hi = self._impl._context[].stream_priority_range()
        return _OverlayStreamPriorityRange(Int(lo), Int(hi))

    def push_context(self) raises -> _DeviceContextScope[Self.target]:
        """Returns a context manager that makes this device's driver context
        current for the duration of a `with` block.

        Returns:
            A context manager that manages the driver context stack.

        Raises:
            If the driver contexts cannot be switched.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        var ctx = DeviceContext(device_id=1)
        # Ensure GPU 1's context is active for these operations.
        with ctx.push_context():
            # All GPU operations here will use GPU 1's context.
            ...  # call external stateful APIs, such as cudnn.
        # Previous context is automatically restored
        ```
        """
        return _DeviceContextScope[Self.target](self)

    def __eq__(self, other: Self) -> Bool:
        """Compares two contexts for identity.

        Args:
            other: The context to compare with.

        Returns:
            Whether both contexts are the same.
        """
        comptime assert (
            use_legacy_backend()
        ), "== is only available on the legacy DeviceContext"
        return self._impl == other._impl

    def __ne__(self, other: Self) -> Bool:
        """Compares two contexts for identity.

        Args:
            other: The context to compare with.

        Returns:
            Whether the contexts differ.
        """
        comptime assert (
            use_legacy_backend()
        ), "!= is only available on the legacy DeviceContext"
        return self._impl != other._impl

    # ===-------------------------------------------------------------------===#
    # Device views
    # ===-------------------------------------------------------------------===#

    def device(ref self) -> Device[Self.target, ImmOrigin(origin_of(self))]:
        """Returns a view of the device this context runs on.

        Returns:
            A `Device` that borrows this context.
        """
        comptime guard not use_legacy_backend() else:
            return Device[Self.target, ImmOrigin(origin_of(self))](
                _impl=rebind_var[
                    Device[Self.target, ImmOrigin(origin_of(self))]._Impl
                ](self._impl.device())
            )

        return Device[Self.target, ImmOrigin(origin_of(self))](
            _impl=Device[Self.target, ImmOrigin(origin_of(self))]._HAL(
                Pointer(to=self._impl)
                .as_imm()
                .unsafe_origin_cast[ImmOrigin(origin_of(self))](),
                self._impl._device[]._core[].id,
            )
        )

    # ===-------------------------------------------------------------------===#
    # Buffer allocation
    # ===-------------------------------------------------------------------===#

    def enqueue_create_buffer[
        dtype: DType
    ](self, size: Int) raises -> DeviceBuffer[dtype]:
        """Enqueues a buffer creation using the `DeviceBuffer` constructor.

        For GPU devices, the space is allocated in the device's global memory.

        Parameters:
            dtype: The data type to be stored in the allocated memory.

        Args:
            size: The number of elements of `type` to allocate memory for.

        Returns:
            The allocated buffer.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            return DeviceBuffer[dtype](
                _impl=self._impl.enqueue_create_buffer[dtype](size)
            )

        # NOTE: The HAL supports doing this asynchronously, but to match
        # existing DeviceContext semantics we create a buffer immediately.
        return DeviceBuffer[dtype](self, size)

    def create_buffer_sync[
        dtype: DType
    ](self, size: Int) raises -> DeviceBuffer[dtype]:
        """Allocates a device buffer and waits for the allocation to complete.

        Parameters:
            dtype: The element dtype of the buffer.

        Args:
            size: Number of elements to allocate.

        Returns:
            The allocated device buffer.

        Raises:
            If the allocation fails.
        """
        comptime guard not use_legacy_backend() else:
            return DeviceBuffer[dtype](
                _impl=self._impl.create_buffer_sync[dtype](size)
            )

        return DeviceBuffer[dtype](self, size)

    def enqueue_create_host_buffer[
        dtype: DType
    ](self, size: Int) raises -> HostBuffer[dtype]:
        """Enqueues the creation of a HostBuffer.

        This function allocates memory on the host that is accessible by the
        device. The memory is page-locked (pinned) for efficient data transfer
        between host and device.

        Pinned memory is guaranteed to remain resident in the host's RAM, not be
        paged/swapped out to disk. Memory allocated normally (for example, using
        [`alloc()`](https://mojolang.org/docs/std/memory/alloc/alloc/))
        is pageable—individual pages of memory can be moved to secondary storage
        (disk/SSD) when main memory fills up.

        Using pinned memory allows devices to make fast transfers
        between host memory and device memory, because they can use direct
        memory access (DMA) to transfer data without relying on the CPU.

        Allocating too much pinned memory can cause performance issues, since it
        reduces the amount of memory available for other processes.

        Parameters:
            dtype: The data type to be stored in the allocated memory.

        Args:
            size: The number of elements of `type` to allocate memory for.

        Returns:
            A `HostBuffer` object that wraps the allocated host memory.

        Raises:
            If memory allocation fails or if the device context is invalid.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        with DeviceContext() as ctx:
            # Allocate host memory accessible by the device
            var host_buffer = ctx.enqueue_create_host_buffer[.float32](1024)

            # Use the host buffer for device operations
            # ...
        ```
        """
        comptime guard not use_legacy_backend() else:
            return HostBuffer[dtype](
                _impl=self._impl.enqueue_create_host_buffer[dtype](size)
            )

        return HostBuffer[dtype](self, size)

    def wrap_host_memory[
        origin: MutOrigin, //, dtype: DType
    ](
        self,
        host_ptr: Pointer[Scalar[dtype], origin],
        size: Int,
        *,
        flags: HostRegisterFlags = HostRegisterFlags.NONE,
    ) raises -> DeviceBuffer[dtype]:
        """Makes a range of the caller's host memory accessible to this device.

        The returned buffer grants access, not ownership. `host_ptr` stays the
        caller's to keep mapped and to free, and dropping the buffer undoes
        only the access.

        Address the range through the returned buffer, not through `host_ptr`:
        on any backend the two can be different addresses.

        For I/O memory, use the device address only for kernel loads and
        stores. Copies are undefined and the driver does not check for them.

        The range stays registered until the last view of the buffer drops.
        Before that drop, finish and synchronize all work that uses the
        buffer on other contexts and streams; the driver does not wait for
        it. On the HAL backend, dropping the last view waits for the work
        queued on this context, then unregisters. If that wait fails, the
        error is reported only as a printed warning and the unregister still
        runs; a refused unregister is also only a printed warning. On the
        legacy backend the unregister runs at the next `synchronize()` after
        the drop, so call `synchronize()` once more after the drop, before you
        unmap or register the pages again.

        Parameters:
            origin: The origin of `host_ptr`.
            dtype: The element dtype of the range.

        Args:
            host_ptr: The host memory to make accessible.
            size: Number of elements in the range.
            flags: Use `HostRegisterFlags.IO_MEMORY` for a peer device's PCIe
                BAR on CUDA or HIP with platform support for peer mappings.

        Returns:
            A device buffer addressing the same memory.

        Raises:
            If the range cannot be registered with the driver.
        """
        comptime guard not use_legacy_backend() else:
            return DeviceBuffer[dtype](
                _impl=self._impl.wrap_host_memory(host_ptr, size, flags=flags)
            )

        if size < 0:
            raise Error("wrap_host_memory: size is negative")
        if size == 0:
            raise Error("wrap_host_memory: size is zero")
        if flags._value & ~HostRegisterFlags.IO_MEMORY._value:
            raise Error("wrap_host_memory: unsupported host registration flags")
        ref hal_ctx = self._impl._context
        comptime Ext = type_of(hal_ctx.extensions())
        if flags._value & ~Ext.HostRegisterFlags:
            raise Error("registration flags are not supported on this device")
        comptime if Ext.has[RawPluginHostRegister]():
            if case .some(group) = try_extension[RawPluginHostRegister](
                hal_ctx.extensions()
            ):
                ref raw = hal_ctx._core[]._raw[]
                var registration = HostRegistration(
                    group,
                    hal_ctx._core,
                    group.register(
                        raw,
                        hal_ctx._core[]._handle,
                        host_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ](),
                        UInt64(size * size_of[dtype]()),
                        flags._value,
                    ),
                )
                # The device may address the range at its own address.
                var address = raw.get_memory_property["address", UInt64](
                    registration.memory()
                )
                var buffer = DeviceBuffer[dtype](
                    self,
                    DeviceBuffer[dtype]._DevicePtr(
                        unsafe_from_address=Int(address)
                    ),
                    size,
                    owning=False,
                )
                # Views share the parent, so the last view drops the
                # registration.
                buffer._impl._inner[]._parent = _HALBufferInner.Parent(
                    ArcPointer(
                        _HostRegisterHold(
                            registration^, self.copy().into_unknown_target()
                        )
                    )
                )
                return buffer^
        raise Error("wrap_host_memory is not supported on this device")

    # ===-------------------------------------------------------------------===#
    # Copies and fills
    # ===-------------------------------------------------------------------===#

    def enqueue_copy[
        dtype: DType
    ](
        self,
        dst_ptr: Pointer[mut=True, Scalar[dtype], _],
        src_ptr: Pointer[mut=False, Scalar[dtype], _],
        size: Int,
    ) raises:
        """Enqueues an async copy of `size` elements from a device pointer to
        another device pointer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_ptr: Host pointer to copy to.
            src_ptr: Device pointer to copy from.
            size: Number of elements (of the specified `DType`) to copy.

        Raises:
            If the operation fails.
        """
        self.enqueue_copy(
            DeviceBuffer[dtype](self, dst_ptr, size, owning=False),
            DeviceBuffer[dtype](self, src_ptr, size, owning=False),
        )

    def enqueue_copy[
        dtype: DType
    ](
        self,
        dst_buf: DeviceBuffer[dtype],
        src_ptr: Pointer[mut=False, Scalar[dtype], _],
    ) raises:
        """Enqueues an async copy from the host to the provided device
        buffer. The number of bytes copied is determined by the size of the
        device buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_ptr: Host pointer to copy from.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_buf._impl, src_ptr)
            return

        self._impl._stream[].copy_to_device(
            dst_buf._impl._inner[]._buffer.view(),
            src_ptr.unsafe_bitcast[UInt8](),
        )

    def enqueue_copy[
        dtype: DType
    ](
        self,
        dst_buf: HostBuffer[dtype],
        src_ptr: Pointer[mut=False, Scalar[dtype], _],
    ) raises:
        """Enqueues an async copy from the host to the provided device
        buffer. The number of bytes copied is determined by the size of the
        device buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_ptr: Host pointer to copy from.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_buf._impl, src_ptr)
            return

        self._impl._stream[].copy_to_device(
            dst_buf._impl._inner[]._buffer.view(),
            src_ptr.unsafe_bitcast[UInt8](),
        )

    def enqueue_copy[
        dtype: DType
    ](
        self,
        dst_ptr: Pointer[mut=True, Scalar[dtype], _],
        src_buf: DeviceBuffer[dtype],
    ) raises:
        """Enqueues an async copy from the device to the host. The
        number of bytes copied is determined by the size of the device buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_ptr: Host pointer to copy to.
            src_buf: Device buffer to copy from.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_ptr, src_buf._impl)
            return

        self._impl._stream[].copy_from_device(
            dst_ptr.unsafe_bitcast[UInt8](),
            src_buf._impl._inner[]._buffer.view(),
        )

    def enqueue_copy[
        dtype: DType
    ](self, dst_buf: DeviceBuffer[dtype], src_buf: DeviceBuffer[dtype]) raises:
        """Enqueues an async copy from one device buffer to another. The amount
        of data transferred is determined by the size of the destination buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_buf: Device buffer to copy from. Must be at least as large as
                `dst`.

        Raises:
            If the operation fails, or if `dst_buf` is not on this context's
            device.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_buf._impl, src_buf._impl)
            return

        # As in legacy: the copy waits for `src_buf`'s writes, and `src_buf`'s
        # stream can't overwrite or free it until the copy has read it.
        _check_device_to_device_copy(self._impl, dst_buf._impl, src_buf._impl)
        var src_ctx = src_buf._impl._ctx
        var sync = not _is_same_stream(
            src_ctx._impl._stream, self._impl._stream
        )
        if sync:
            self.enqueue_wait_for(src_ctx)
        _enqueue_copy_device_to_device(self._impl, dst_buf._impl, src_buf._impl)
        if sync:
            src_ctx.enqueue_wait_for(self)

    def enqueue_copy[
        dtype: DType
    ](self, dst_buf: DeviceBuffer[dtype], src_buf: HostBuffer[dtype]) raises:
        """Enqueues an async copy from one device buffer to another. The amount
        of data transferred is determined by the size of the destination buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_buf: Device buffer to copy from. Must be at least as large as
                `dst`.

        Raises:
            If the operation fails, or if `src_buf` is smaller than `dst_buf`.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_buf._impl, src_buf._impl)
            return

        _check_copy_src_size(
            dst_buf._impl._inner[]._buffer, src_buf._impl._inner[]._buffer
        )
        self._impl._stream[].copy_to_device(
            dst_buf._impl._inner[]._buffer.view(),
            src_buf.unsafe_ptr().unsafe_bitcast[UInt8](),
        )

    def enqueue_copy[
        dtype: DType
    ](self, dst_buf: HostBuffer[dtype], src_buf: DeviceBuffer[dtype]) raises:
        """Enqueues an async copy from one device buffer to another. The amount
        of data transferred is determined by the size of the destination buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_buf: Device buffer to copy from. Must be at least as large as
                `dst`.

        Raises:
            If the operation fails, or if `src_buf` is smaller than `dst_buf`.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_buf._impl, src_buf._impl)
            return

        ref dst_mem = dst_buf._impl._inner[]._buffer
        ref src_mem = src_buf._impl._inner[]._buffer
        _check_copy_src_size(dst_mem, src_mem)
        # `copy_from_device` copies the whole source view, so narrow it to the
        # destination's size.
        self._impl._stream[].copy_from_device(
            dst_buf._untracked_ptr().unsafe_bitcast[UInt8](),
            src_mem.view(byte_offset=0, byte_size=dst_mem._core.byte_size),
        )

    def enqueue_copy[
        dtype: DType
    ](self, dst_buf: HostBuffer[dtype], src_buf: HostBuffer[dtype]) raises:
        """Enqueues an async copy from one device buffer to another. The amount
        of data transferred is determined by the size of the destination buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_buf: Device buffer to copy from. Must be at least as large as
                `dst`.

        Raises:
            If the operation fails, or if `src_buf` is smaller than `dst_buf`.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_buf._impl, src_buf._impl)
            return

        _check_copy_src_size(
            dst_buf._impl._inner[]._buffer, src_buf._impl._inner[]._buffer
        )
        self._impl._stream[].copy_intra_device(
            dst_buf._impl._inner[]._buffer.view(),
            src_buf._impl._inner[]._buffer.view(),
        )

    def enqueue_copy[
        dtype: DType
    ](
        self,
        dst_ptr: Pointer[mut=True, Scalar[dtype], _],
        src_buf: HostBuffer[dtype],
    ) raises:
        """Enqueues an async copy from the device to the host. The
        number of bytes copied is determined by the size of the device buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_ptr: Host pointer to copy to.
            src_buf: Device buffer to copy from.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy(dst_ptr, src_buf._impl)
            return

        self._impl._stream[].copy_from_device(
            dst_ptr.unsafe_bitcast[UInt8](),
            src_buf._impl._inner[]._buffer.view(),
        )

    def enqueue_copy[
        dtype: DType
    ](
        self,
        dst_buf: DeviceBuffer[dtype],
        src: Span[mut=False, Scalar[dtype], _],
    ) raises:
        """Enqueues an async copy from a host `Span` to a device buffer.

        The number of bytes copied is determined by the size of the device
        buffer. The span must contain at least as many elements as the
        destination buffer; this invariant is checked via `debug_assert`.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src: Host span to copy from.

        Raises:
            If the operation fails.
        """
        debug_assert(
            len(src) >= len(dst_buf),
            "source span length must be >= destination buffer length",
        )
        self.enqueue_copy(dst_buf, src.unsafe_ptr())

    def enqueue_copy[
        dtype: DType
    ](
        self, dst_buf: HostBuffer[dtype], src: Span[mut=False, Scalar[dtype], _]
    ) raises:
        """Enqueues an async copy from a host `Span` to a pinned host buffer.

        The number of bytes copied is determined by the size of the device
        buffer. The span must contain at least as many elements as the
        destination buffer; this invariant is checked via `debug_assert`.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src: Host span to copy from.

        Raises:
            If the operation fails.
        """
        debug_assert(
            len(src) >= len(dst_buf),
            "source span length must be >= destination buffer length",
        )
        self.enqueue_copy(dst_buf, src.unsafe_ptr())

    def enqueue_copy[
        dtype: DType
    ](
        self,
        dst: Span[mut=True, Scalar[dtype], _],
        src_buf: DeviceBuffer[dtype],
    ) raises:
        """Enqueues an async copy from a device buffer to a host `Span`.

        The number of bytes copied is determined by the size of the device
        buffer. The span must contain at least as many elements as the source
        buffer; this invariant is checked via `debug_assert` (debug builds
        only).

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst: Host span to copy to.
            src_buf: Device buffer to copy from.

        Raises:
            If the operation fails.
        """
        debug_assert(
            len(dst) >= len(src_buf),
            "destination span length must be >= source buffer length",
        )
        self.enqueue_copy(dst.unsafe_ptr(), src_buf)

    def enqueue_copy[
        dtype: DType
    ](
        self, dst: Span[mut=True, Scalar[dtype], _], src_buf: HostBuffer[dtype]
    ) raises:
        """Enqueues an async copy from a host buffer to a host `Span`.

        The number of bytes copied is determined by the size of the source
        buffer. The span must contain at least as many elements as the source
        buffer; this invariant is checked via `debug_assert` (debug builds
        only).

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst: Host span to copy to.
            src_buf: Host buffer to copy from.

        Raises:
            If the operation fails.
        """
        debug_assert(
            len(dst) >= len(src_buf),
            "destination span length must be >= source buffer length",
        )
        self.enqueue_copy(dst.unsafe_ptr(), src_buf)

    def enqueue_copy_no_cross_stream_sync[
        dtype: DType
    ](self, dst_buf: DeviceBuffer[dtype], src_buf: DeviceBuffer[dtype]) raises:
        """Enqueues a device-to-device copy without cross-stream synchronization.

        This behaves like `enqueue_copy` for two device buffers, except that
        when the source and destination are on different streams the driver does
        not insert its own cross-stream synchronization; the caller is
        responsible for ordering (for example via explicit device-wait ops).

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Destination device buffer.
            src_buf: Source device buffer.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_copy_no_cross_stream_sync(
                dst_buf._impl, src_buf._impl
            )
            return

        _check_device_to_device_copy(self._impl, dst_buf._impl, src_buf._impl)
        _enqueue_copy_device_to_device(self._impl, dst_buf._impl, src_buf._impl)

    def enqueue_memset[
        dtype: DType
    ](self, dst: DeviceBuffer[dtype], val: Scalar[dtype]) raises:
        """Enqueues an async memset operation, setting all of the elements in
        the destination device buffer to the specified value.

        Parameters:
            dtype: Type of the data stored in the buffer.

        Args:
            dst: Destination buffer.
            val: Value to set all elements of `dst` to.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_memset(dst._impl, val)
            return

        self._impl._stream[].fill(
            dst._impl._inner[]._buffer.view(),
            _memset_value_as_u64[dtype](val),
            UInt64(size_of[dtype]()),
        )

    def enqueue_memset[
        dtype: DType
    ](self, dst: HostBuffer[dtype], val: Scalar[dtype]) raises:
        """Enqueues an async memset operation, setting all of the elements in
        the destination host buffer to the specified value.

        Parameters:
            dtype: Type of the data stored in the buffer.

        Args:
            dst: Destination buffer.
            val: Value to set all elements of `dst` to.

        Raises:
            If the operation fails.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_memset(dst._impl, val)
            return

        self._impl._stream[].fill(
            dst._impl._inner[]._buffer.view(),
            _memset_value_as_u64[dtype](val),
            UInt64(size_of[dtype]()),
        )

    def enqueue_cpu_range[
        FuncType: ImplicitlyCopyable & Deinitable & def(Int) -> None,
    ](self, func: FuncType, count: Int) raises:
        """Runs a function closure over a 1D range on a CPU `DeviceContext`.

        The function is called as `func(i)` for each `i` in `range(count)`.
        Instances run in parallel on the AsyncRT worker threads, but it is not
        guaranteed that all instances run at the same time.

        The HAL backend has no host-function enqueue plugin entry, so the range
        runs synchronously there: it returns when every instance is done, and
        `synchronize()` is then a no-op for this work.

        Parameters:
            FuncType: The type of function to execute.

        Args:
            func: The function closure to execute.
            count: The number of instances of the function to run.

        Raises:
            If self is not a CPU DeviceContext.
        """
        comptime guard not use_legacy_backend() else:
            self._impl.enqueue_cpu_range(func, count)
            return

        if self.api() != "cpu":
            raise Error(
                "enqueue_cpu_range is only supported on CPU DeviceContexts"
            )
        if count <= 0:
            return
        if count == 1:
            func(0)
            return

        # Spread instances over the workers the way the legacy CPU context
        # does. Running one on this thread instead measured slower: a worker
        # that waits here leaves its own queued instance to be stolen late.
        var num_workers = max(parallelism_level(), 1)
        var group = ForkJoin(count, func)
        for i in range(count):
            group.start(i, desired_worker_id=i % num_workers)
        group.wait()

    def enqueue_cpu_function[
        FuncType: ImplicitlyCopyable & Deinitable & def() -> None,
    ](self, func: FuncType) raises:
        """Enqueues a function for execution on CPU.

        Parameters:
            FuncType: The function type.

        Args:
            func: The function to execute.

        Raises:
            If the operation fails.
            If self is not a CPU DeviceContext.
        """
        comptime assert (
            use_legacy_backend()
        ), "enqueue_cpu_function is only available on the legacy DeviceContext"
        self._impl.enqueue_cpu_function(func)

    # ===-------------------------------------------------------------------===#
    # Compiling and launching functions
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def compile_function[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        //,
        func: def(*args: *declared_arg_types) thin -> None,
        *,
        compile_options: StaticString = (Self.target.default_compile_options()),
        link_options: StaticString = "",
    ](
        self,
        *,
        func_attribute: OptionalReg[FuncAttribute] = None,
        out result: DeviceFunction[
            func,
            Self.MaxPlugin.FunctionWrapper,
            target=Self.target,
            compile_options=compile_options,
            link_options=link_options,
        ],
    ) raises:
        """Compiles the provided function for execution on this device.

        Parameters:
            declared_arg_types: Types of the arguments of the kernel.
            func: The function to compile.
            compile_options: Change the compile options to different options
                than the ones associated with this `DeviceContext`.
            link_options: Additional linker flags and options as a string.

        Args:
            func_attribute: An attribute to use when compiling the code (such
                as maximum shared memory size).

        Returns:
            A compiled `DeviceFunction` parameterized over the
            (possibly wrapped) kernel, ready to be enqueued via
            `enqueue_function`.

        Raises:
            If the operation fails.
        """
        comptime if use_legacy_backend():
            if case .some(attr) = func_attribute:
                assert (
                    attr.attribute != Attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES
                    or attr.value
                    <= Int32(
                        Self.default_device_info.shared_memory_per_multiprocessor
                    )
                ), "Requested more than available shared memory."

            comptime if Self.MaxPlugin.FunctionWrapper != _IdentityWrapper:
                # Surface the user kernel's name (not the wrapper name) as the
                # dispatch printName for device-level profiling.
                comptime user_name = get_linkage_name[
                    func, target=Self.target
                ]()
                result = type_of(result)(
                    _impl=type_of(result)._Legacy(
                        self._impl,
                        func_attribute=func_attribute,
                        name=user_name,
                    )
                )
            else:
                result = type_of(result)(
                    _impl=type_of(result)._Legacy(
                        self._impl, func_attribute=func_attribute
                    )
                )
        else:
            result = type_of(result)(self, func_attribute=func_attribute)

        result._dump[_KernelDumps()]()

    def compile_closure[
        ClosureType: RegisterPassable & def() -> None,
    ](self) raises -> Self.MaxPlugin.ClosureKernel[ClosureType, Self.target]:
        """Compiles a closure as a kernel that takes no arguments.

        Launch the result with `enqueue_closure(kernel, closure, ...)`, which
        passes the closure's captures. Only targets whose MAX plugin handles
        closure kernels support this. The HAL backend takes
        `enqueue_closure(closure, ...)` instead, which compiles and launches
        the closure in one call.

        ```mojo
        var kernel = ctx.compile_closure[type_of(closure)]()
        ctx.enqueue_closure(kernel, closure, grid_dim=1, block_dim=1)
        ```

        Parameters:
            ClosureType: The closure's type, such as `type_of(closure)`.

        Returns:
            The compiled kernel.

        Raises:
            If compilation or loading fails.
        """
        comptime assert (
            Self.MaxPlugin._handles_closure_kernels
        ), "compile_closure is not supported on this target"
        return Self.MaxPlugin.compile_closure_fn[ClosureType](self)

    def load_function[
        ret_type: AnyType,
        declared_arg_types: TypeList[Trait=AnyType, ...],
        //,
        func: def(*args: *declared_arg_types) thin -> ret_type,
    ](
        self,
        *,
        var function_name: String,
        var asm: String,
        func_attribute: OptionalReg[FuncAttribute] = None,
        out result: DeviceExternalFunction[target=Self.target],
    ) raises:
        """Loads a function from precompiled assembly.

        This loads an external GPU function from the provided assembly code
        (PTX/SASS) rather than compiling it from Mojo source. This is useful
        for integrating with existing CUDA/HIP code or for using specialized
        assembly optimizations.

        Parameters:
            ret_type: The return type of the function.
            declared_arg_types: Types of the arguments of the function.
            func: The function signature.

        Args:
            function_name: The name of the function in the assembly.
            asm: The assembly containing the function.
            func_attribute: An attribute to use when loading the function.
                The HAL backend ignores it.

        Returns:
            The loaded function.

        Raises:
            If the load fails.
        """
        comptime guard not use_legacy_backend() else:
            result = type_of(result)(
                _impl=self._impl.load_function[func](
                    function_name=function_name^,
                    asm=asm^,
                    func_attribute=func_attribute,
                )
            )
            return

        result = type_of(result)(self, function_name=function_name^, asm=asm^)

    @inline(.always)
    def enqueue_function[
        *Ts: AnyType
    ](
        self,
        f: DeviceExternalFunction[target=Self.target, ...],
        *args: *Ts,
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        location: Optional[SourceLocation] = None,
    ) raises:
        """Enqueues a loaded external function for execution on this device.

        This overload accepts a `DeviceExternalFunction` that was loaded from
        assembly code (PTX/SASS). External functions are pre-compiled GPU
        kernels that can be integrated with Mojo code.

        Parameters:
            Ts: The types of the arguments.

        Args:
            f: The loaded function to launch.
            args: The arguments to pass to the function.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            cluster_dim: The cluster dimensions.
            shared_mem_bytes: The dynamic shared memory in bytes.
            attributes: The launch attributes.
            constant_memory: The constant memory mappings.
            location: The source location of the call.

        Example:

        ```text
        from max.gpu.host import DeviceContext

        def vec_add_sig(
            in0: Pointer[Float32],
            in1: Pointer[Float32],
            out: Pointer[Float32],
            len: Int,
        ):
            pass

        with DeviceContext() as ctx:
            var func = ctx.load_function[vec_add_sig](
                function_name="vectorAdd",
                asm=ptx_code,
            )
            ctx.enqueue_function(
                func,
                in0_buf,
                in1_buf,
                out_buf,
                1024,
                grid_dim=Dim(32),
                block_dim=Dim(32),
            )
            ctx.synchronize()
        ```

        Raises:
            If the launch fails.
        """
        comptime guard not use_legacy_backend() else:
            _check_dim_in_range["DeviceContext.enqueue_function", "grid_dim"](
                grid_dim, location=call_location()
            )
            _check_dim_in_range["DeviceContext.enqueue_function", "block_dim"](
                block_dim, location=call_location()
            )
            f._impl._call_with_pack(
                self._impl,
                *args,
                grid_dim=grid_dim,
                block_dim=block_dim,
                cluster_dim=cluster_dim,
                shared_mem_bytes=shared_mem_bytes,
                attributes=attributes^,
                constant_memory=constant_memory^,
                location=location.or_else(call_location()),
            )
            return

        _hal_enqueue_external["DeviceContext.enqueue_function"](
            self._impl._stream[],
            f,
            *args,
            grid_dim=grid_dim,
            block_dim=block_dim,
            cluster_dim=cluster_dim,
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes^,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )

    @inline(.always)
    def enqueue_function[
        *Ts: DevicePassable
    ](
        self,
        f: DeviceFunction[target=Self.target, ...],
        *args: *Ts,
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        location: Optional[SourceLocation] = None,
    ) raises:
        """Enqueues a compiled function for execution on this device.

        The function must have been compiled with type checking enabled (via
        `compile_function`), which verifies at compile time that the argument
        types match the declared types. When the MAX plugin for `f`'s target
        handles launches, the plugin's `enqueue_function_fn` launches it
        instead.

        ```mojo
        from max.gpu.host import DeviceContext

        def kernel(x: Int):
            print("Value:", x)

        with DeviceContext() as ctx:
            var compiled_func = ctx.compile_function[kernel]()
            ctx.enqueue_function(compiled_func, 42, grid_dim=1, block_dim=1)
            ctx.synchronize()
        ```

        Parameters:
            Ts: The types of the arguments.

        Args:
            f: The compiled function to launch.
            args: The arguments to pass to the function.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            cluster_dim: The cluster dimensions.
            shared_mem_bytes: The dynamic shared memory in bytes.
            attributes: The launch attributes.
            constant_memory: The constant memory mappings.
            location: The source location of the call.

        Raises:
            If the launch fails.
        """
        comptime guard not use_legacy_backend() else:
            comptime if Self.MaxPlugin._handles_enqueue_function:
                Self.MaxPlugin.enqueue_function_fn(
                    self,
                    f,
                    *args,
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    cluster_dim=cluster_dim,
                    shared_mem_bytes=shared_mem_bytes,
                    attributes=attributes^,
                    constant_memory=constant_memory^,
                    location=location.or_else(call_location()),
                )
            else:
                _check_dim_in_range[
                    "DeviceContext.enqueue_function", "grid_dim"
                ](grid_dim, location=call_location())
                _check_dim_in_range[
                    "DeviceContext.enqueue_function", "block_dim"
                ](block_dim, location=call_location())
                f._impl._call_with_pack_checked(
                    self._impl,
                    *args,
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    cluster_dim=cluster_dim,
                    shared_mem_bytes=shared_mem_bytes,
                    attributes=attributes^,
                    constant_memory=constant_memory^,
                    location=location.or_else(call_location()),
                )
            return

        f._call_with_pack_checked_hal(
            self._impl._stream[],
            *args,
            grid_dim=grid_dim,
            block_dim=block_dim,
            cluster_dim=cluster_dim,
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes^,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )

    @inline(.always)
    def enqueue_function[
        ExecutionConfigType: ExecutionConfig,
        //,
        *Ts: DevicePassable,
    ](
        self,
        execution_config: ExecutionConfigType,
        f: DeviceFunction[target=Self.target, ...],
        *args: *Ts,
        location: Optional[SourceLocation] = None,
    ) raises:
        """Enqueues a pre-compiled checked function for execution on this device.

        Only available on the HAL `DeviceContext`.

        This overload requires a `DeviceFunction` that was compiled with
        type checking enabled (via `compile_function`). The function
        will verify that the argument types match the declared types at
        compile time.

        Parameters:
            ExecutionConfigType: The type of the execution configuration.
            Ts: Argument dtypes.

        Args:
            execution_config: The execution configuration specifying device specific kernel launch arguments.
            f: The compiled function to execute.
            args: Arguments to pass to the function.
            location: Source location for the function call.

        ```mojo
        from max.gpu.host import DeviceContext

        def kernel(x: Int):
            print("Value:", x)

        with DeviceContext() as ctx:
            var compiled_func = ctx.compile_function[kernel]()
            var cfg = GPUExecutionConfiguration(grid_dim=Dim(1, 1, 1), block_dim=Dim(1, 1, 1))
            ctx.enqueue_function(cfg, compiled_func, 42)
            ctx.synchronize()
        ```

        Raises:
            If the operation fails.
        """
        comptime assert not use_legacy_backend(), (
            "enqueue_function with an execution config is only available on a"
            " HAL DeviceContext"
        )
        f._do_call_with_pack_checked(
            self._impl._stream[],
            execution_config,
            *args,
            location=location.or_else(call_location()),
        )

    @inline(.always)
    def enqueue_function[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        HostArgs: TypeList[Trait=RegisterPassable, ...],
        //,
        func: def(*args: *declared_arg_types) thin -> None,
        *encoded_types: DevicePassable,
        link_options: StaticString = "",
    ](
        self,
        *encoded_args: *encoded_types,
        host_args: Tuple[*HostArgs] = (),
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        func_attribute: OptionalReg[FuncAttribute] = None,
        location: Optional[SourceLocation] = None,
    ) raises:
        """Compiles and enqueues a kernel for execution on this device.

        Put capturing closures in `host_args`. The named kernel is compiled
        against those host callables; encoding them would rewrite captures to a
        synthesized `device_type` the kernel cannot read. Kernel parameters
        must be encoded args first, then the host arguments.

        Build `host_args` inline in the call with a tuple:

        ```mojo
        ctx.enqueue_function[kernel](
            buffer,
            host_args=(epilogue_fn,),
            grid_dim=1,
            block_dim=1,
        )
        ```

        Parameters:
            declared_arg_types: Types of the arguments of the kernel.
            HostArgs: Types of the host-only arguments.
            func: The function to compile and launch.
            encoded_types: The types of the device arguments.
            link_options: The link options for the function.

        Args:
            encoded_args: The device arguments to pass to the kernel.
            host_args: The host-only arguments to pass to the kernel.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            cluster_dim: The cluster dimensions.
            shared_mem_bytes: The dynamic shared memory in bytes.
            attributes: The launch attributes.
            constant_memory: The constant memory mappings.
            func_attribute: An attribute to use when compiling the function.
            location: The source location of the call.

        Raises:
            If the compilation or the launch fails.
        """
        comptime guard not use_legacy_backend() else:
            _check_dim_in_range["DeviceContext.enqueue_function", "grid_dim"](
                grid_dim, location=call_location()
            )
            _check_dim_in_range["DeviceContext.enqueue_function", "block_dim"](
                block_dim, location=call_location()
            )
            var gpu_kernel = self.compile_function[
                func, link_options=link_options
            ](func_attribute=func_attribute)
            comptime if Self.MaxPlugin._handles_enqueue_function:
                comptime assert (
                    HostArgs.length == 0
                ), "host_args is not supported on this target"
                Self.MaxPlugin.enqueue_function_fn(
                    self,
                    gpu_kernel,
                    *encoded_args,
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    cluster_dim=cluster_dim,
                    shared_mem_bytes=shared_mem_bytes,
                    attributes=attributes^,
                    constant_memory=constant_memory^,
                    location=location.or_else(call_location()),
                )
            else:
                gpu_kernel._call_with_pack_checked(
                    self,
                    *encoded_args,
                    host_args=host_args,
                    grid_dim=grid_dim,
                    block_dim=block_dim,
                    cluster_dim=cluster_dim,
                    shared_mem_bytes=shared_mem_bytes,
                    attributes=attributes^,
                    constant_memory=constant_memory^,
                    location=location.or_else(call_location()),
                )
            return

        var gpu_kernel = self.compile_function[func](
            func_attribute=func_attribute
        )
        gpu_kernel._call_with_pack_checked(
            self,
            *encoded_args,
            host_args=host_args,
            grid_dim=grid_dim,
            block_dim=block_dim,
            cluster_dim=cluster_dim,
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes^,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )

    @inline(.always)
    def enqueue_function[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        ConfigType: ExecutionConfig,
        HostArgs: TypeList[Trait=RegisterPassable, ...],
        //,
        func: def(*args: *declared_arg_types) thin -> None,
        *encoded_types: DevicePassable,
    ](
        self,
        *encoded_args: *encoded_types,
        execution_config: ConfigType,
        host_args: Tuple[*HostArgs] = (),
        location: Optional[SourceLocation] = None,
    ) raises:
        """Compiles and enqueues a kernel with an execution configuration.

        Put capturing closures in `host_args`, after the encoded arguments,
        as for the keyword overload.

        You can pass the function directly to `enqueue_function` without
        compiling it first:

        ```mojo
        from max.gpu.host import DeviceContext
        from max.driver._hal.execution_config import GPUExecutionConfiguration

        def kernel():
            print("hello from the GPU")

        with DeviceContext() as ctx:
            ctx.enqueue_function[kernel](GPUExecutionConfiguration(grid_dim=Dim(1, 1, 1), block_dim=Dim(1, 1, 1)))
            ctx.synchronize()
        ```

        Parameters:
            declared_arg_types: Types of the arguments of the kernel.
            ConfigType: The type of the execution configuration.
            HostArgs: Types of the host-only arguments.
            func: The function to compile and launch.
            encoded_types: The types of the device arguments.

        Args:
            encoded_args: The device arguments to pass to the kernel.
            execution_config: The execution configuration of the launch.
            host_args: The host-only arguments to pass to the kernel.
            location: The source location of the call.

        Raises:
            If the compilation or the launch fails.
        """
        comptime guard not use_legacy_backend() else:
            # The legacy backend doesn't support the full
            # `DeviceContext.ContextExecutionConfigType`, so the legacy
            # context's launch configurations are asserted here.
            comptime assert conforms_to(ConfigType, GridBlockExecutionConfig), (
                "the legacy DeviceContext launches only grid and block"
                " configurations"
            )
            comptime assert not _requests_any[_config_dumps[ConfigType]()](), (
                "the legacy DeviceContext reads no dumps from an execution"
                " config; call dump_kernel instead"
            )
            comptime assert (
                ConfigType == GridBlockLaunchConfig
                or ConfigType == ClusterLaunchConfig
                or ConfigType == GridBlockAttributeLaunchConfig
                or ConfigType == ClusterAttributeLaunchConfig
            ), (
                "this DeviceContext launches only a GridBlockLaunchConfig,"
                " ClusterLaunchConfig, GridBlockAttributeLaunchConfig, or"
                " ClusterAttributeLaunchConfig"
            )

            var cluster_dim = Optional[Dim](None)
            comptime if conforms_to(ConfigType, ClusterExecutionConfig):
                comptime assert conforms_to(
                    Self.ContextExecutionConfigType, ClusterExecutionConfig
                ), "this target does not support thread block cluster launch"
                cluster_dim = execution_config.get_cluster_dim()

            var shared_mem_bytes = OptionalReg[Int](None)
            comptime if conforms_to(
                ConfigType, NearComputeGeneralPurposeScratchpadExecutionConfig
            ):
                shared_mem_bytes = (
                    execution_config.get_near_compute_scratchpad_usage()
                )

            var attributes = List[LaunchAttribute]()
            comptime if conforms_to(
                ConfigType, LaunchAttributeHolderExecutionConfig
            ):
                comptime assert conforms_to(
                    Self.ContextExecutionConfigType,
                    LaunchAttributeHolderExecutionConfig,
                ), "this target does not support launch attributes"
                if _holds_cluster_dim_attribute(
                    execution_config.get_launch_attributes()
                ):
                    raise Error(_CLUSTER_DIM_ATTRIBUTE_ERROR)
                attributes = List(execution_config.get_launch_attributes())

            self.enqueue_function[func](
                *encoded_args,
                host_args=host_args,
                grid_dim=execution_config.get_grid_dim(),
                block_dim=execution_config.get_block_dim(),
                cluster_dim=cluster_dim,
                shared_mem_bytes=shared_mem_bytes,
                attributes=attributes^,
                location=location.or_else(call_location()),
            )
            return

        # Not `compile_function`, which would dump for the `DUMP_GPU_*` defines
        # a second time.
        var gpu_kernel = DeviceFunction[
            func, Self.MaxPlugin.FunctionWrapper, target=Self.target
        ](self)
        gpu_kernel._dump[_config_dumps[ConfigType]()]()
        comptime for idx in range(HostArgs.length):
            type_of(gpu_kernel)._check_trailing_host[
                HostArgs[idx], encoded_types.length + idx
            ]()
        gpu_kernel._do_call_with_pack_checked(
            self._impl._stream[],
            execution_config,
            *encoded_args,
            host_args=host_args,
            location=location.or_else(call_location()),
        )

    @inline(.always)
    def enqueue_closure[
        ClosureType: RegisterPassable & def() -> None,
    ](
        self,
        f: Self.MaxPlugin.ClosureKernel[ClosureType, Self.target],
        closure: ClosureType,
        *,
        grid_dim: Dim,
        block_dim: Dim,
        num_cores: OptionalReg[Int] = None,
        thread_mask: OptionalReg[Int] = None,
        location: Optional[SourceLocation] = None,
    ) raises:
        """Enqueues a closure kernel compiled by `compile_closure[ClosureType]`.

        The target's MAX plugin defines what `grid_dim` and `block_dim` mean
        for a closure kernel.

        Parameters:
            ClosureType: The closure's type.

        Args:
            f: The compiled kernel.
            closure: The closure whose captures to launch with.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            num_cores: A core count that only some targets support.
            thread_mask: A thread mask that only some targets support.
            location: Source location for the function call.

        Raises:
            If the launch fails.
        """
        Self.MaxPlugin.enqueue_closure_fn[ClosureType](
            self,
            f,
            closure,
            grid_dim=grid_dim,
            block_dim=block_dim,
            num_cores=num_cores,
            thread_mask=thread_mask,
            location=location.or_else(call_location()),
        )

    def enqueue_closure[
        FuncType: DevicePassable & def() -> None,
        //,
    ](
        self,
        func: FuncType,
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        func_attribute: OptionalReg[FuncAttribute] = None,
        location: Optional[SourceLocation] = None,
    ) raises:
        """Compiles and enqueues a capturing kernel whose captures are device
        passable.

        This overload is for kernels that capture variables from their
        enclosing scope. The closure is encoded through `DevicePassable` before
        launch so host handles such as `DevicePointer` become device addresses,
        matching explicit kernel arguments.

        Parameters:
            FuncType: The type of the capturing kernel.

        Args:
            func: The capturing kernel function to compile and launch.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            cluster_dim: The cluster dimensions.
            shared_mem_bytes: The dynamic shared memory in bytes.
            attributes: The launch attributes.
            constant_memory: The constant memory mappings.
            func_attribute: An attribute to use when compiling the function.
            location: The source location of the call.

        Most parameters are inferred automatically. This overload is selected
        when your kernel captures variables from its surrounding scope:

        ```text
        from max.gpu import global_idx
        from max.gpu.host import DeviceContext
        from layout import TileTensor, row_major


        def main() raises:
            with DeviceContext() as ctx:
                var scale_factor: Float32 = 2.0

                var data_buffer = ctx.enqueue_create_buffer[.float32](100)
                var data = TileTensor(data_buffer, row_major[100]())
                with data_buffer.map_to_host() as h:
                    for i in range(data.num_elements()):
                        h[i] = Float32(i)

                # This kernel captures 'scale_factor' from the enclosing scope
                def scale_kernel() {var}:
                    var i = global_idx.x
                    if i >= 100:
                        return
                    data[i] = data[i] * scale_factor

                ctx.enqueue_closure(scale_kernel, grid_dim=1, block_dim=256)
                ctx.synchronize()
                with data_buffer.map_to_host() as h:
                    for i in range(data.num_elements()):
                        print(h[i])
        ```

        Raises:
            If the compilation or the launch fails.
        """
        comptime if use_legacy_backend():
            _check_dim_in_range["DeviceContext.enqueue_function", "grid_dim"](
                grid_dim, location=call_location()
            )
            _check_dim_in_range["DeviceContext.enqueue_function", "block_dim"](
                block_dim, location=call_location()
            )

            var gpu_kernel = LegacyDeviceFunction[
                FuncType.__call__, target=Self.target
            ](
                self._impl,
                func_attribute=func_attribute,
            )
            gpu_kernel._dump[_KernelDumps()]()

            gpu_kernel._call_with_pack_checked(
                self._impl,
                func,
                grid_dim=grid_dim,
                block_dim=block_dim,
                cluster_dim=cluster_dim,
                shared_mem_bytes=shared_mem_bytes,
                attributes=attributes^,
                constant_memory=constant_memory^,
                location=location.or_else(call_location()),
            )
        else:
            comptime assert conforms_to(
                FuncType, ImplicitlyCopyable & RegisterPassable
            ), (
                "the HAL backend launches only copyable, register-passable"
                " closures"
            )
            self._enqueue_closure_hal(
                rebind[
                    downcast[FuncType, ImplicitlyCopyable & RegisterPassable]
                ](func),
                grid_dim=grid_dim,
                block_dim=block_dim,
                cluster_dim=cluster_dim,
                shared_mem_bytes=shared_mem_bytes,
                attributes=attributes^,
                constant_memory=constant_memory^,
                func_attribute=func_attribute,
                location=location,
            )

    def enqueue_closure[
        FuncType: ImplicitlyCopyable & RegisterPassable & def() -> None,
        //,
    ](
        self,
        func: FuncType,
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        func_attribute: OptionalReg[FuncAttribute] = None,
        location: Optional[SourceLocation] = None,
    ) raises where not conforms_to(FuncType, DevicePassable):
        """Compiles and enqueues a capturing kernel whose captures are plain
        register-passable values.

        Callable structs that store a capturing function value cannot implement
        `DevicePassable` (that generic bound makes every method `capturing
        thin`). This overload compiles `FuncType.__call__` and passes `func`
        by its host layout as the kernel's single argument. Capturing closures
        that do conform to `DevicePassable` use the encoding overload instead.

        Parameters:
            FuncType: The type of the capturing kernel.

        Args:
            func: The capturing kernel function to compile and launch.
            grid_dim: The grid dimensions.
            block_dim: The block dimensions.
            cluster_dim: The cluster dimensions.
            shared_mem_bytes: The dynamic shared memory in bytes.
            attributes: The launch attributes.
            constant_memory: The constant memory mappings.
            func_attribute: An attribute to use when compiling the function.
            location: The source location of the call.

        Raises:
            If the compilation or the launch fails.
        """
        comptime if use_legacy_backend():
            _check_dim_in_range["DeviceContext.enqueue_function", "grid_dim"](
                grid_dim, location=call_location()
            )
            _check_dim_in_range["DeviceContext.enqueue_function", "block_dim"](
                block_dim, location=call_location()
            )

            var gpu_kernel = LegacyDeviceFunction[
                FuncType.__call__, target=Self.target
            ](
                self._impl,
                func_attribute=func_attribute,
            )
            gpu_kernel._dump[_KernelDumps()]()

            gpu_kernel._call_with_pack_checked(
                self._impl,
                host_args=(func,),
                grid_dim=grid_dim,
                block_dim=block_dim,
                cluster_dim=cluster_dim,
                shared_mem_bytes=shared_mem_bytes,
                attributes=attributes^,
                constant_memory=constant_memory^,
                location=location.or_else(call_location()),
            )
        else:
            self._enqueue_closure_hal(
                func,
                grid_dim=grid_dim,
                block_dim=block_dim,
                cluster_dim=cluster_dim,
                shared_mem_bytes=shared_mem_bytes,
                attributes=attributes^,
                constant_memory=constant_memory^,
                func_attribute=func_attribute,
                location=location,
            )

    @inline(.always)
    def _enqueue_closure_hal[
        FuncType: ImplicitlyCopyable & RegisterPassable & def() -> None,
    ](
        self,
        func: FuncType,
        *,
        grid_dim: Dim,
        block_dim: Dim,
        cluster_dim: Optional[Dim],
        shared_mem_bytes: OptionalReg[Int],
        var attributes: List[LaunchAttribute],
        var constant_memory: List[ConstantMemoryMapping],
        func_attribute: OptionalReg[FuncAttribute],
        location: Optional[SourceLocation],
    ) raises where not use_legacy_backend():
        var gpu_kernel = DeviceFunction[FuncType.__call__, target=Self.target](
            self, func_attribute=func_attribute
        )
        gpu_kernel._dump[_KernelDumps()]()
        gpu_kernel._call_closure_checked(
            self._impl._stream[],
            func,
            grid_dim=grid_dim,
            block_dim=block_dim,
            cluster_dim=cluster_dim,
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes^,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )

    @inline(.always)
    def enqueue_closure[
        FuncType: ImplicitlyCopyable & RegisterPassable & def() -> None,
        ExecutionConfigType: ExecutionConfig,
        //,
    ](
        self,
        execution_config: ExecutionConfigType,
        func: FuncType,
        location: Optional[SourceLocation] = None,
    ) raises:
        """Compiles and enqueues a capturing kernel for execution on this device.

        Only available on the HAL `DeviceContext`.

        This overload is for kernels that capture variables from their enclosing scope.
        The `capturing` annotation on the signature function indicates that the kernel
        can access variables from the surrounding context.

        Parameters:
            FuncType: The type of the function to launch (usually inferred).

        Args:
            execution_config: The execution configuration specifying device specific kernel launch arguments.
            func: The capturing kernel function to compile and launch.
            location: Source location for the function call.

        Raises:
            If the operation fails.
        """
        comptime assert not use_legacy_backend(), (
            "enqueue_function with an execution config and a closure is only"
            " available on the HAL DeviceContext"
        )
        var gpu_kernel = DeviceFunction[FuncType.__call__, target=Self.target](
            self
        )
        gpu_kernel._dump[_config_dumps[ExecutionConfigType]()]()

        gpu_kernel._do_call_closure_checked(
            self._impl._stream[],
            execution_config,
            func,
            location=location.or_else(call_location()),
        )

    def execution_time[
        FuncType: def(Self) raises -> None,
    ](self, func: FuncType, num_iters: Int) raises -> Int:
        """Measures the execution time, in nanoseconds, of `func(self)` run
        `num_iters` times (host monotonic clock, bracketed by `synchronize()`).

        It runs the function for the specified number of iterations and
        returns the total elapsed time in nanoseconds.

        Parameters:
            FuncType: The body function type.

        Args:
            func: The closure carrying the captured state of the body function.
            num_iters: The number of iterations to run the function.

        Returns:
            The total elapsed time in nanoseconds for all iterations.

        Raises:
            If the timing fails.
        """
        comptime guard not use_legacy_backend() else:

            def run_legacy(inner: Self._Legacy) raises {imm}:
                func(Self(_impl=inner.copy()))

            return self._impl.execution_time(run_legacy, num_iters)

        self.synchronize()
        var start = monotonic()
        for _ in range(num_iters):
            func(self)
        self.synchronize()
        return Int(monotonic() - start)

    def execution_time[
        FuncType: def() raises -> None,
    ](self, func: FuncType, num_iters: Int) raises -> Int:
        """Measures the execution time of a function over multiple iterations.

        This overload is for a function that doesn't take the DeviceContext.

        Parameters:
            FuncType: The body function type.

        Args:
            func: The closure carrying the captured state of the body function.
            num_iters: The number of iterations to run the function.

        Returns:
            The total elapsed time in nanoseconds for all iterations.

        Raises:
            If the timing fails.
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.execution_time(func, num_iters)

        self.synchronize()
        var start = monotonic()
        for _ in range(num_iters):
            func()
        self.synchronize()
        return Int(monotonic() - start)

    def execution_time_iter[
        FuncType: def(Self, Int) raises -> None,
    ](self, func: FuncType, num_iters: Int) raises -> Int:
        """Measures the execution time, in nanoseconds, of `func(self, i)` for
        `i` in `range(num_iters)` (host monotonic clock, bracketed by
        `synchronize()`).

        Parameters:
            FuncType: The body function type.

        Args:
            func: The closure carrying the captured state of the body function.
            num_iters: The number of iterations to run the function.

        Returns:
            The total elapsed time in nanoseconds for all iterations.

        Raises:
            If the timing fails.
        """
        comptime guard not use_legacy_backend() else:

            def run_legacy(inner: Self._Legacy, i: Int) raises {imm}:
                func(Self(_impl=inner.copy()), i)

            return self._impl.execution_time_iter(run_legacy, num_iters)

        self.synchronize()
        var start = monotonic()
        for i in range(num_iters):
            func(self, i)
        self.synchronize()
        return Int(monotonic() - start)

    # ===-------------------------------------------------------------------===#
    # Peer access and waits
    # ===-------------------------------------------------------------------===#

    @deprecated(
        "Use `DeviceContext.device().can_access_peer(peer.device())` instead."
    )
    def can_access(self, peer: DeviceContext) raises -> Bool:
        """Returns whether this context can access `peer`'s memory.

        Args:
            peer: The peer context.

        Returns:
            True if peer access is available.

        Raises:
            If the query fails.
        """
        return self.device().can_access_peer(peer.device())

    def enable_peer_access(self, peer: DeviceContext) raises:
        """Enables direct memory access to the peer device.

        Args:
            peer: The peer device context whose memory becomes accessible.

        Raises:
            If enabling peer access fails: the build or `peer`'s driver lacks
            peer access, or the plugin refuses the pair.
        """
        _comptime_assert_known_static_target[Self.target]()
        comptime guard not use_legacy_backend() else:
            self._impl.enable_peer_access(peer._impl)
            return

        if not (self._impl._driver is peer._impl._driver):
            raise Error("Peer access not implemented")
        comptime Ext = type_of(self._impl._context[].extensions())
        comptime if Ext.has[RawPluginPeerAccess]():
            extension[RawPluginPeerAccess](
                self._impl._context[].extensions()
            ).enable_peer_access(
                self._impl._context[].raw_driver()[],
                self._impl._context[].handle(),
                peer._impl._context[].handle(),
            )
            var src = Int(self._impl._device[]._core[].id)
            var dst = Int(peer._impl._device[]._core[].id)
            var state = _PEER_STATE.get_or_create_ptr()
            with BlockingScopedLock(state[].lock):
                state[].record_enabled(
                    src, self._impl._context, dst, peer._impl._context
                )
        else:
            raise Error("Peer access not implemented")

    @staticmethod
    def enable_all_peer_access() raises:
        """Enables peer-to-peer access between all accelerators, both ways.

        A silent no-op without peer access or with one accelerator, as on the
        legacy backend; collective setup warns on a raise.

        Raises:
            On the first pair the plugin refuses.
        """
        comptime guard not use_legacy_backend() else:
            LegacyDeviceContext[Self.target].enable_all_peer_access()
            return

        comptime Ext = _HALDevice[Self.target].Extensions
        comptime if Ext.has[RawPluginPeerAccess]():
            var maybe_driver = _GPU_DRIVER.get_or_create_ptr()
            guard case .some(driver) = maybe_driver[] else:
                return
            var count = Int(driver[].device_count())
            if count <= 1:
                return
            var state = _PEER_STATE.get_or_create_ptr()
            if state[].all_enabled.load() != 0:
                return
            var contexts = List[Context[Self.target]]()
            for i in range(count):
                # Matches `__init__`'s lookup, so the contexts are shared.
                var device = driver[].get_device_dynamic[0, Self.target](
                    Int64(i)
                )
                # A non-vendor `.so` may lack the group; stay a no-op.
                if not try_extension[RawPluginPeerAccess](
                    device[].extensions()
                ):
                    return
                contexts.append(_shared_context(driver, device))
            # Concurrent callers may repeat a grant; the plugin treats an
            # already-enabled pair as success.
            for i in range(count):
                for j in range(count):
                    if i == j:
                        continue
                    extension[RawPluginPeerAccess](
                        contexts[i][].extensions()
                    ).enable_peer_access(
                        contexts[i][].raw_driver()[],
                        contexts[i][].handle(),
                        contexts[j][].handle(),
                    )
                    with BlockingScopedLock(state[].lock):
                        state[].record_enabled(i, contexts[i], j, contexts[j])

    @staticmethod
    def all_peer_access_enabled() raises -> Bool:
        """Returns whether peer access is enabled between every pair of devices.

        Returns:
            True when all peer-access pairs are enabled.

        Raises:
            If the query fails.
        """
        comptime guard not use_legacy_backend() else:
            return LegacyDeviceContext[Self.target].all_peer_access_enabled()

        return _PEER_STATE.get_or_create_ptr()[].all_enabled.load() != 0

    def supports_multicast(self) raises -> Bool:
        """Returns True if this device supports multicast memory mappings.

        Returns:
            True when multicast is available. Always False on the HAL backend,
            where multicast is not implemented.

        Raises:
            If the query fails. The HAL backend never raises.
        """
        comptime guard not use_legacy_backend() else:
            return self._impl.supports_multicast()

        return False

    def enqueue_wait_for(self, other: DeviceContext) raises:
        """Enqueues a wait for all work currently pending on `other`.

        This creates a dependency between two device contexts: operations in
        the current context will not begin execution until all previously
        enqueued operations in the other context have completed. This is
        useful for synchronizing work across multiple devices or streams.

        Args:
            other: The device context whose operations must complete before
                operations in this context can proceed.

        Raises:
            If there's an error enqueuing the wait operation or if the
            operation is not supported by the underlying device API.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext

        # Create two device contexts
        var ctx1 = DeviceContext(0)  # First GPU
        var ctx2 = DeviceContext(1)  # Second GPU

        # Enqueue operations on ctx1
        # ...

        # Make ctx2 wait for ctx1 to complete before proceeding
        ctx2.enqueue_wait_for(ctx1)

        # Enqueue operations on ctx2 that depend on ctx1's completion
        # ...
        ```
        """
        comptime if use_legacy_backend():
            self._impl.enqueue_wait_for(other._impl)
        else:
            # Compose existing primitives: record an event on `other`'s default
            # stream, then make this context's stream wait on it.
            var event = other._impl._stream[].record_event[
                EVENT_FLAG_CPU_VISIBLE
            ]()
            self._impl._stream[].wait_for_events(event)


@fieldwise_init
struct _HALDeviceContextScope[target: CompilationTarget](Movable):
    """The state of a `_DeviceContextScope` on the HAL backend."""

    var _device_context: DeviceContext[Self.target]
    # Driver-context handle to restore on exit; only meaningful when `_active`
    # (any value, including zero, can be a live handle).
    var _prev_driver_ctx: Int
    var _active: Bool


struct _DeviceContextScope[target: CompilationTarget]:
    """Makes a device's driver context current for a `with` block."""

    comptime _Legacy = _LegacyDeviceContextScope[Self.target]
    comptime _HAL = _HALDeviceContextScope[Self.target]
    comptime _Impl = Self._Legacy if use_legacy_backend() else Self._HAL

    var _impl: Self._Impl

    def __init__(out self, ctx: DeviceContext[Self.target]):
        """Creates a scope over `ctx`.

        Args:
            ctx: The device context whose driver context to make current.
        """
        comptime if use_legacy_backend():
            self._impl = Self._Legacy(ctx._impl)
        else:
            self._impl = Self._HAL(ctx.copy(), 0, False)

    def __enter__(mut self) raises -> DeviceContext[Self.target]:
        """Makes the driver context current.

        Returns:
            The device context of this scope.

        Raises:
            If the driver context cannot be made current.
        """
        comptime if use_legacy_backend():
            return DeviceContext[Self.target](_impl=self._impl.__enter__())
        else:
            # TODO(https://github.com/modular/modular/issues/7978): Use `ref`;
            # a plain `=` to a field of `self._impl` destroys its old value.
            ref impl = self._impl
            ref context = impl._device_context._impl._context
            impl._prev_driver_ctx = context.get_current_driver_context()
            context.set_current()
            impl._active = True
            return impl._device_context.copy()

    def __exit__(mut self) raises:
        """Restores the previous driver context.

        Raises:
            If the previous driver context cannot be restored.
        """
        comptime if use_legacy_backend():
            self._impl.__exit__()
        else:
            # See the TODO in `__enter__`.
            ref impl = self._impl
            if impl._active:
                impl._device_context._impl._context.set_current_driver_context(
                    impl._prev_driver_ctx
                )
                impl._active = False

    def __deinit__(deinit self):
        # Ensure restoration in all cases.
        comptime if not use_legacy_backend():
            ref impl = self._impl
            if impl._active:
                try:
                    impl._device_context._impl._context.set_current_driver_context(
                        impl._prev_driver_ctx
                    )
                except e:
                    print("warning: restoring driver context failed:", e)
