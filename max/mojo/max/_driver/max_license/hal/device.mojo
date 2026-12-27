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
"""HAL Device — a device retrieved from a Driver."""

from std.sys.info import CompilationTarget
from . import Context, Driver
from .plugin import (
    RawDriver,
    OutParam,
    DeviceHandle,
    M_driver_dlpack_device,
)
from max._plugin import MaxPluginForTarget
from .extensions.required_groups import check_plugin_groups
from .status import (
    STATUS_SUCCESS,
    STATUS_INVALID_ARG,
    STATUS_UNKNOWN_PROPERTY_NAME,
    HALError,
)

from std.atomic import Atomic
from std.collections import Array
from std.ffi import c_char

from std.memory import (
    ArcPointer,
    MaybeUninit,
)


# Buffer size for string-valued device properties; must match
# M_DRIVER_DEVICE_PROPERTY_MAX_LEN in SDK/include/HAL/M_driver_device.h.
comptime _DEVICE_PROPERTY_MAX_LEN = 256


@fieldwise_init
struct _DeviceCore(Movable):
    """The state of a `Device` that does not depend on a static
    `CompilationTarget`."""

    var _handle: DeviceHandle
    var _driver: ArcPointer[Driver]
    var _raw: ArcPointer[RawDriver]
    var id: Int64

    @doc_hidden
    def __init__(out self, driver: Driver, id: Int64) raises HALError:
        if id < 0 or id >= driver._device_count:
            raise HALError(
                STATUS_INVALID_ARG,
                message=String(
                    t"Invalid device ID {id} — range is [0,"
                    t" {driver._device_count})"
                ),
            )

        ref raw = driver._raw[]

        var device_handle = MaybeUninit[DeviceHandle]()
        var status = raw._raw.base.device_get.get()(
            raw._driver_handle,
            id,
            OutParam[DeviceHandle](to=device_handle),
        )
        if status != STATUS_SUCCESS:
            var err = raw.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to get device {id}: {err.message}"),
            )

        self._handle = device_handle.unsafe_assume_init()
        self._driver = driver._self_ref.try_upgrade().value()
        self._raw = driver._raw
        self.id = id


struct Device[target: CompilationTarget](
    Deinitable, ImplicitlyCopyable, RegisterPassable
):
    """A device retrieved from a Driver.

    Does not own the device handle — the plugin manages device lifetime
    internally. The Device is only valid while the parent Driver is alive.

    Copies of a `Device` share its state and its extension set.

    Parameters:
        target: The compilation target of this device.
    """

    # ===-------------------------------------------------------------------===#
    # Comptime members
    # ===-------------------------------------------------------------------===#

    comptime MaxPlugin = MaxPluginForTarget[Self.target]

    comptime Extensions = Self.MaxPlugin.extensions

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _core: ArcPointer[_DeviceCore]

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    def __init__(
        out self: Device[Self.target], driver: Driver, id: Int64
    ) raises HALError:
        self = Self(unchecked_from_core=ArcPointer(_DeviceCore(driver, id)))

    @doc_hidden
    def __init__(
        out self: Device[Self.target],
        *,
        unchecked_from_core: ArcPointer[_DeviceCore],
    ) raises HALError:
        """Constructs a device from `unchecked_from_core`, without checking
        its target.

        The runtime device behind the core must exactly match the static
        `target`.

        Args:
            unchecked_from_core: The target-independent state of the device.
        """
        ref raw = unchecked_from_core[]._raw[]
        ref extensions = raw._unsafe_mut_extension_cache().get_or_build[
            Self.Extensions
        ](raw._raw._lib, raw._raw.so_path)
        if not Atomic.load(Pointer(to=raw._groups_checked)):
            check_plugin_groups(extensions, raw._raw.name, raw._raw.so_path)
            Atomic.store(Pointer(to=raw._groups_checked), 1)
        self._core = unchecked_from_core

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    # TODO(DRIV-820): Remove once callers drop the `[]` they used when they
    # held an `ArcPointer[Device]`.
    def __getitem__(ref self) -> ref[self] Self:
        """Returns this device.

        Returns:
            A reference to `self`.
        """
        return self

    def extensions[
        origin: ImmOrigin, //
    ](ref[origin] self) -> ref[origin] Self.Extensions:
        """Returns a ref to the HAL extension carrier object of this
        `Device`'s driver.

        Returns:
            An immutable ref to the extension carrier.
        """
        comptime assert not Self.target._eq_triple_and_arch[
            CompilationTarget._unknown()
        ](), (
            "extensions() needs a static target, and this one is unknown;"
            " recover the target first"
        )

        return (
            self._core[]
            ._raw[]
            ._unsafe_mut_extension_cache()
            .get[Self.Extensions]()
        )

    def get_context(self) raises HALError -> Context[Self.target]:
        return Context[Self.target](self)

    def get_attribute(self, attribute: Int32) raises HALError -> Int32:
        """Queries a numeric device attribute by its CUDA-style ID."""
        return (
            self._core[]
            ._raw[]
            .get_device_attribute(self._core[]._handle, attribute)
        )

    def handle[
        origin: Origin, //
    ](ref[origin] self) -> Pointer[DeviceHandle.T, origin]:
        """Returns the raw device handle, tying its origin back to `self`.

        Accessing `self._core[]._handle` directly hands out a `DeviceHandle` whose
        origin is untracked, so it keeps nothing alive.

        Parameters:
            origin: The origin of the borrow of `self`, inferred at the call
                site.

        Returns:
            The device handle carrying `self`'s origin.
        """
        return (
            self._core[]
            ._handle.unsafe_mut_cast[origin.mut]()
            .unsafe_origin_cast[origin]()
        )

    def raw_driver(self) -> ArcPointer[RawDriver]:
        """Returns the raw driver backing this device, for extension calls."""
        return self._core[]._raw

    def get_dlpack_device(
        self, pinned: Bool
    ) raises HALError -> M_driver_dlpack_device:
        """Returns the DLPack `(device_type, device_id)` for this device."""
        if pinned:
            return (
                self._core[]
                ._raw[]
                .get_device_property[
                    "dlpack_device_pinned", M_driver_dlpack_device
                ](self._core[]._handle)
            )
        return (
            self._core[]
            ._raw[]
            .get_device_property["dlpack_device", M_driver_dlpack_device](
                self._core[]._handle
            )
        )

    def is_host_unified(self) raises HALError -> Bool:
        """Whether this device and the host draw from one physical memory pool.
        """
        return (
            self._core[]
            ._raw[]
            .get_device_property["host_unified", Int64](self._core[]._handle)
            != 0
        )

    def budgets_from_free_memory(self) raises HALError -> Bool:
        """Whether the runtime should budget this device's long-lived memory,
        such as a KV cache, from what is free once a model has loaded, instead
        of measuring warmup runs. False when the plugin omits the property."""
        var maybe_flag = (
            self._core[]
            ._raw[]
            .get_optional_device_property["budgets_from_free_memory", Int64](
                self._core[]._handle
            )
        )
        guard case .some(flag) = maybe_flag else:
            return False
        return flag != 0

    def max_queues_per_context(self) raises HALError -> Optional[Int]:
        """Returns the most queues one context on this device can hold at once,
        or `None` when the plugin sets no limit."""
        var maybe_limit = (
            self._core[]
            ._raw[]
            .get_optional_device_property["max_queues_per_context", Int64](
                self._core[]._handle
            )
        )
        guard case .some(limit) = maybe_limit else:
            return None
        return Int(limit)

    def max_contexts_per_device(self) raises HALError -> Optional[Int]:
        """Returns the most contexts this device can hold at once, or `None`
        when the plugin sets no limit."""
        var maybe_limit = (
            self._core[]
            ._raw[]
            .get_optional_device_property["max_contexts_per_device", Int64](
                self._core[]._handle
            )
        )
        guard case .some(limit) = maybe_limit else:
            return None
        return Int(limit)

    def runtime_suballocation(self) raises HALError -> Bool:
        """Returns whether the plugin asks the runtime to place its buffers
        inside larger plugin allocations.

        Returns:
            False when the plugin reports 0 or doesn't say.

        Raises:
            If the property query fails.
        """
        var value = (
            self._core[]
            ._raw[]
            .get_optional_device_property["runtime_suballocation", Int64](
                self._core[]._handle
            )
        )
        return value.or_else(0) != 0

    def allocation_alignment(self) raises HALError -> Int:
        """Returns the start alignment, in bytes, a sub-allocator gives every
        block on this device.

        Returns:
            The alignment, a power of two.

        Raises:
            If the plugin reports no alignment or one that is not a power of
            two, or the property query fails.
        """
        var value = (
            self._core[]
            ._raw[]
            .get_optional_device_property["allocation_alignment", UInt64](
                self._core[]._handle
            )
        )
        guard case .some(alignment) = value else:
            raise HALError(
                STATUS_UNKNOWN_PROPERTY_NAME,
                message="the plugin reports no allocation_alignment",
            )
        if alignment == 0 or (alignment & (alignment - 1)) != 0:
            raise HALError(
                STATUS_INVALID_ARG,
                message=String(
                    t"allocation_alignment {alignment} is not a power of two"
                ),
            )
        return Int(alignment)

    def name(self) raises HALError -> String:
        """Queries the device's human-readable name."""
        var buf = Array[c_char, _DEVICE_PROPERTY_MAX_LEN](fill=0)
        self._core[]._raw[].get_device_property_string["name"](
            self._core[]._handle, buf
        )
        return String(unsafe_from_utf8_ptr=buf.ptr())

    def arch(self) raises HALError -> String:
        """Queries the device's compile-target architecture name.

        For AMD GPUs this is the `gfx*` name (e.g. `gfx942`); vendors whose arch
        is derived host-side (e.g. CUDA `sm_<cc>`) need not implement this
        plugin property.
        """
        var buf = Array[c_char, _DEVICE_PROPERTY_MAX_LEN](fill=0)
        self._core[]._raw[].get_device_property_string["arch"](
            self._core[]._handle, buf
        )
        return String(unsafe_from_utf8_ptr=buf.ptr())
