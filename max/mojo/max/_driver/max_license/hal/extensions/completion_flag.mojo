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
from std.builtin.rebind import downcast
from std.collections import OptionalReg
from std.collections.string.string_span import get_static_string
from std.ffi import _DLHandle
from std.memory import MaybeUninit
from std.reflection import reflect

from ..plugin import RawDriver
from ..plugins import (
    ContextHandle,
    DeviceHandle,
    FlagHandle,
    HALFunction,
    HALSymbol,
    HALSymbolGroup,
    OutParam,
    PluginResultCode,
    QueueHandle,
    RawPluginComponent,
)
from ..status import (
    STATUS_INCOMPATIBLE,
    STATUS_SUCCESS,
    STATUS_UNKNOWN_SYMBOL,
    HALError,
)


__enum FlagCondition(Equatable, ImplicitlyCopyable):
    """A comparison a queue wait applies to a flag's value."""

    case geq
    """The flag holds at least the target."""
    case eq
    """The flag holds exactly the target."""
    case gt
    """The flag holds more than the target."""
    case lt
    """The flag holds less than the target."""
    case leq
    """The flag holds at most the target."""

    def bit(self) -> UInt32:
        """Returns the condition's bit in `M_driver_flag_condition_t`.

        Returns:
            The bit the C ABI uses for this condition.
        """
        match self:
            case .geq:
                return 1 << 0
            case .eq:
                return 1 << 1
            case .gt:
                return 1 << 2
            case .lt:
                return 1 << 3
            case .leq:
                return 1 << 4


@fieldwise_init
struct FlagConditionSet(Equatable, TrivialRegisterPassable):
    """A set of `FlagCondition`s, as `M_driver_flag_conditions` reports."""

    var mask: UInt32

    def __init__(out self, *conds: FlagCondition):
        """Creates a set holding `conds`.

        Args:
            conds: The conditions.
        """
        self.mask = 0
        for cond in conds:
            self.mask |= cond.bit()

    def __contains__(self, cond: FlagCondition) -> Bool:
        """Returns whether the set holds `cond`.

        Args:
            cond: The condition to look for.

        Returns:
            True if `cond` is in the set.
        """
        return (self.mask & cond.bit()) != 0


trait CompletionFlagV1(TrivialRegisterPassable):
    """A 64-bit flag the host signals and a queue waits on.

    A flag starts at 0 and never decreases without a reset. A wait with a
    condition the plugin doesn't report fails with `STATUS_UNIMPLEMENTED`.
    """

    # Status messages are driver-scoped, hence the `RawDriver` argument.
    def create(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> FlagHandle:
        ...

    def destroy(
        self, driver: RawDriver, context: ContextHandle, flag: FlagHandle
    ) raises HALError:
        ...

    def signal(
        self, driver: RawDriver, flag: FlagHandle, value: UInt64
    ) raises HALError:
        """Sets `flag` to `value` from the host, releasing satisfied waits.

        Args:
            driver: The driver, for status messages.
            flag: The flag to signal.
            value: The new value. Keep it below 2^63: HIP compares flag values
                as signed.

        Raises:
            If the plugin rejects the signal.
        """
        ...

    def load(
        self, driver: RawDriver, flag: FlagHandle
    ) raises HALError -> UInt64:
        ...

    def conditions(
        self, driver: RawDriver, device: DeviceHandle
    ) raises HALError -> FlagConditionSet:
        ...

    def wait(
        self,
        driver: RawDriver,
        queue: QueueHandle,
        flag: FlagHandle,
        value: UInt64,
        cond: FlagCondition,
    ) raises HALError:
        """Makes later work on `queue` wait until `flag` meets `cond`.

        Args:
            driver: The driver, for status messages.
            queue: The queue that waits.
            flag: The flag to test.
            value: The target. Keep it below 2^63: HIP compares flag values as
                signed.
            cond: The comparison, one the plugin reports.

        Raises:
            If the plugin refuses the wait.
        """
        ...


def _raise_on_error(
    driver: RawDriver, status: PluginResultCode, what: StaticString
) raises HALError:
    if status != STATUS_SUCCESS:
        var err = driver.get_status_message(status)
        raise HALError(
            err.status, message=String(t"failed to {what}: {err.message}")
        )


def load_optional[
    T: RawPluginComponent
](lib: _DLHandle, so_path: StringSpan) raises HALError -> OptionalReg[T]:
    """Resolves a capability group, or None when `lib` exports none of it.

    Parameters:
        T: The group.

    Args:
        lib: The plugin library.
        so_path: The plugin's path, for error messages.

    Returns:
        The group, or None.

    Raises:
        If `lib` exports only part of the group, or loading fails for a
        reason other than a missing symbol.
    """
    comptime if conforms_to(T, HALSymbolGroup):
        comptime assert not downcast[T, HALSymbolGroup].manifest_required, (
            "a required symbol group loads with the plugin, not through"
            " load_optional"
        )
    try:
        return T(lib, so_path)
    except e:
        if e.status != STATUS_UNKNOWN_SYMBOL:
            raise e^
    comptime if conforms_to(T, HALSymbolGroup):
        _require_group_absent[downcast[T, HALSymbolGroup]](lib, so_path)
    return None


def _require_group_absent[
    G: HALSymbolGroup
](lib: _DLHandle, so_path: StringSpan) raises HALError:
    """Raises if `lib` exports some symbols of `G`, after the caller found
    that it does not export all of them.

    A plugin exports all of an optional group or none of it, so part of one is
    a plugin bug. Treating it as absent would hide the bug as a missing
    capability.
    """
    var exported = String()
    var missing = String()
    comptime r = reflect[G]
    comptime for i in range(r.field_count()):
        comptime T = r.field_at[i].T
        comptime assert conforms_to(
            T, HALSymbol
        ), "every field of a symbol group binds one symbol"
        comptime name = downcast[T, HALSymbol].symbol
        var found = lib.get_symbol[NoneType](
            cstr_name=get_static_string[name]().as_c_string_span()
        )
        if found:
            exported += ", " if exported else ""
            exported += name
        else:
            missing += ", " if missing else ""
            missing += name
    if exported:
        raise HALError(
            STATUS_INCOMPATIBLE,
            message=String(
                t"plugin .so {so_path} exports {exported} of the"
                t" '{G.manifest_group}' group but not {missing}; a plugin"
                t" exports all of an optional group or none of it"
            ),
        )


struct RawPluginCompletionFlag(CompletionFlagV1, HALSymbolGroup):
    """Core entry points of `M_driver_flag.h`, shared by CUDA, HIP and Metal."""

    comptime manifest_group = "completion_flag"
    comptime manifest_required = False

    var flag_create: HALFunction[
        "M_driver_flag_create",
        def(
            context: ContextHandle, out_flag: OutParam[FlagHandle, _]
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var flag_destroy: HALFunction[
        "M_driver_flag_destroy",
        def(
            context: ContextHandle, flag: FlagHandle
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var flag_signal: HALFunction[
        "M_driver_flag_signal",
        def(flag: FlagHandle, value: UInt64) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var flag_load: HALFunction[
        "M_driver_flag_load",
        def(
            flag: FlagHandle, out_value: OutParam[UInt64, _]
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var flag_conditions: HALFunction[
        "M_driver_flag_conditions",
        def(
            device: DeviceHandle, out_mask: OutParam[UInt32, _]
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var queue_wait_flag: HALFunction[
        "M_driver_queue_wait_flag",
        def(
            queue: QueueHandle,
            flag: FlagHandle,
            value: UInt64,
            condition: UInt32,
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]

    def create(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> FlagHandle:
        var flag = MaybeUninit[FlagHandle]()
        _raise_on_error(
            driver,
            self.flag_create.get()(context, OutParam[FlagHandle](to=flag)),
            "create completion flag",
        )
        return flag.unsafe_assume_init()

    def destroy(
        self, driver: RawDriver, context: ContextHandle, flag: FlagHandle
    ) raises HALError:
        _raise_on_error(
            driver,
            self.flag_destroy.get()(context, flag),
            "destroy completion flag",
        )

    def signal(
        self, driver: RawDriver, flag: FlagHandle, value: UInt64
    ) raises HALError:
        _raise_on_error(
            driver,
            self.flag_signal.get()(flag, value),
            "signal completion flag",
        )

    def load(
        self, driver: RawDriver, flag: FlagHandle
    ) raises HALError -> UInt64:
        var value = MaybeUninit[UInt64]()
        _raise_on_error(
            driver,
            self.flag_load.get()(flag, OutParam[UInt64](to=value)),
            "load completion flag",
        )
        return value.unsafe_assume_init()

    def conditions(
        self, driver: RawDriver, device: DeviceHandle
    ) raises HALError -> FlagConditionSet:
        var mask = MaybeUninit[UInt32]()
        _raise_on_error(
            driver,
            self.flag_conditions.get()(device, OutParam[UInt32](to=mask)),
            "query completion flag conditions",
        )
        return FlagConditionSet(mask=mask.unsafe_assume_init())

    def wait(
        self,
        driver: RawDriver,
        queue: QueueHandle,
        flag: FlagHandle,
        value: UInt64,
        cond: FlagCondition,
    ) raises HALError:
        _raise_on_error(
            driver,
            self.queue_wait_flag.get()(queue, flag, value, cond.bit()),
            "wait on completion flag",
        )


trait CompletionFlagResetV1(TrivialRegisterPassable):
    """Resets a flag to 0 in place."""

    def reset(self, driver: RawDriver, flag: FlagHandle) raises HALError:
        """Sets `flag` back to 0, keeping its handle.

        Don't reset while a wait on the flag is pending; doing so is undefined
        behavior.

        Args:
            driver: The driver, for status messages.
            flag: The flag to reset.

        Raises:
            If the plugin fails.
        """
        ...


trait CompletionFlagAddressV1(TrivialRegisterPassable):
    """Exposes a flag's device-visible 64-bit slot."""

    def device_address(
        self, driver: RawDriver, flag: FlagHandle
    ) raises HALError -> UInt64:
        """Returns the device address of `flag`'s 64-bit slot.

        Args:
            driver: The driver, for status messages.
            flag: The flag.

        Returns:
            The address, valid while `flag` lives.

        Raises:
            If the plugin fails.
        """
        ...


struct RawPluginCompletionFlagReset(CompletionFlagResetV1, HALSymbolGroup):
    """`M_driver_flag_reset` (CUDA, HIP, Metal)."""

    comptime manifest_group = "completion_flag_reset"
    comptime manifest_required = False

    var flag_reset: HALFunction[
        "M_driver_flag_reset",
        def(flag: FlagHandle) thin abi("C") -> PluginResultCode,
        required=True,
    ]

    def reset(self, driver: RawDriver, flag: FlagHandle) raises HALError:
        _raise_on_error(
            driver, self.flag_reset.get()(flag), "reset completion flag"
        )


struct RawPluginCompletionFlagAddress(CompletionFlagAddressV1, HALSymbolGroup):
    """`M_driver_flag_device_address` (CUDA, HIP)."""

    comptime manifest_group = "completion_flag_address"
    comptime manifest_required = False

    var flag_device_address: HALFunction[
        "M_driver_flag_device_address",
        def(
            flag: FlagHandle, out_address: OutParam[UInt64, _]
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]

    def device_address(
        self, driver: RawDriver, flag: FlagHandle
    ) raises HALError -> UInt64:
        var address = MaybeUninit[UInt64]()
        _raise_on_error(
            driver,
            self.flag_device_address.get()(flag, OutParam[UInt64](to=address)),
            "get completion flag address",
        )
        return address.unsafe_assume_init()
