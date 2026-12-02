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
from .status import STATUS_SUCCESS, STATUS_INVALID_ARG, HALError

from std.collections import Array
from std.ffi import c_char

from std.memory import (
    ArcPointer,
    MaybeUninit,
)

from max.gpu.host.info import default_accelerator


# Buffer size for string-valued device properties; must match
# M_DRIVER_DEVICE_PROPERTY_MAX_LEN in SDK/include/HAL/M_driver_device.h.
comptime _DEVICE_PROPERTY_MAX_LEN = 256


# TODO(Sawyer: Static Device Info, DRIV-4):
# Does not currently handle multiple accelerator architectures, but stubbed
# in anyway. This should pull from machine topo and actually use the `device_id`.
@doc_hidden
def get_device_spec[device_id: Int64]() -> type_of(default_accelerator()):
    # There isn't currently a way of telling the Mojo compiler
    # that multiple devices exist on the target machine.
    # To enable building out the stdlib constructs,
    # we map that down to assuming the device has an unbounded
    # number of accelerators with arch matching the value passed
    # to --target-accelerator.
    comptime assert device_id >= 0, "Negative device indices are not supported"

    return default_accelerator()


@fieldwise_init
struct _DeviceCore(Movable):
    """The state of a `Device` that does not depend on a static
    `CompilationTarget`."""

    var _handle: DeviceHandle
    var _driver: ArcPointer[Driver]
    var _raw: ArcPointer[RawDriver]
    var id: Int64


@fieldwise_init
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

    comptime Extensions = Self.MaxPlugin.HalHooks.extensions

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _core: ArcPointer[_DeviceCore]

    # SAFETY: this field is immutably shared across the HAL
    # object graph, and must not be mutated without
    # universal synchronization over an internally mutable
    # member or member set.
    var _extensions: ArcPointer[Self.Extensions]

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @doc_hidden
    def __init__(
        out self: Device[Self.target], driver: Driver, id: Int64
    ) raises HALError:
        if id < 0 or id >= driver._device_count:
            raise HALError(
                STATUS_INVALID_ARG,
                message=String(
                    t"Invalid device ID {id} — range is [0,"
                    t" {driver._device_count})"
                ),
            )

        ref raw = driver._raw[]

        self._extensions = ArcPointer(
            Self.Extensions(raw._raw._lib.borrow(), raw._raw.so_path)
        )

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

        self._core = ArcPointer(
            _DeviceCore(
                _handle=device_handle.unsafe_assume_init(),
                _driver=driver._self_ref.try_upgrade().value(),
                _raw=driver._raw,
                id=id,
            )
        )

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

    def extensions(
        imm self,
    ) -> ref[self._extensions] Self.Extensions:
        """Returns a ref to the HAL extension carrier object that
        lives on this `Device`.

        Returns:
            An immutable ref to the extension carrier.
        """
        return self._extensions[]

    def get_context(
        self,
    ) raises HALError -> ArcPointer[Context[Self.target]]:
        return Context[Self.target]._create(self)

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

    def name(self) raises HALError -> String:
        """Queries the device's human-readable name."""
        var buf = Array[Int8, _DEVICE_PROPERTY_MAX_LEN](fill=0)
        var buf_ptr: Pointer[Int8, origin_of(buf)] = buf.unsafe_ptr()
        self._core[]._raw[].get_device_property_string["name"](
            self._core[]._handle, buf_ptr
        )
        return String(unsafe_from_utf8_ptr=buf_ptr.unsafe_bitcast[c_char]())

    def arch(self) raises HALError -> String:
        """Queries the device's compile-target architecture name.

        For AMD GPUs this is the `gfx*` name (e.g. `gfx942`); vendors whose arch
        is derived host-side (e.g. CUDA `sm_<cc>`) need not implement this
        plugin property.
        """
        var buf = Array[Int8, _DEVICE_PROPERTY_MAX_LEN](fill=0)
        var buf_ptr: Pointer[Int8, origin_of(buf)] = buf.unsafe_ptr()
        self._core[]._raw[].get_device_property_string["arch"](
            self._core[]._handle, buf_ptr
        )
        return String(unsafe_from_utf8_ptr=buf_ptr.unsafe_bitcast[c_char]())
