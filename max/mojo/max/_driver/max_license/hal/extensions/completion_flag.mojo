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
from std.memory import MaybeUninit

from ..plugin import RawDriver, raise_on_error
from ..plugins import (
    ContextHandle,
    DeviceHandle,
    FlagHandle,
    HALFunction,
    HALSymbolGroup,
    OutParam,
    PluginResultCode,
    QueueHandle,
)
from ..status import HALError


enum FlagCondition(Equatable, ImplicitlyCopyable):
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


struct RawPluginCompletionFlag(HALSymbolGroup):
    """The `completion_flag` group of `M_driver_flag.h` (CUDA, HIP, Metal).

    A flag is a 64-bit value that the host or one queue signals and a queue
    or the host reads. It starts at 0 and never decreases without a reset. A
    wait with a condition the plugin doesn't report fails with
    `STATUS_UNSUPPORTED`.

    A vendor set that lists this group also declares its comptime
    `FlagConditions` (GEQ at minimum) for `comptime assert` checks.
    `conditions()` reports the loaded plugin's fixed set, which can differ
    for an out-of-tree plugin.
    """

    comptime manifest_group = "completion_flag"
    comptime manifest_required = False

    var flag_create: HALFunction[
        "M_driver_flag_create",
        def(
            context: ContextHandle, out_flag: OutParam[FlagHandle, _]
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var flag_destroy: HALFunction[
        "M_driver_flag_destroy",
        def(
            context: ContextHandle, flag: FlagHandle
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var flag_signal: HALFunction[
        "M_driver_flag_signal",
        def(flag: FlagHandle, value: UInt64) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var flag_load: HALFunction[
        "M_driver_flag_load",
        def(
            flag: FlagHandle, out_value: OutParam[UInt64, _]
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var flag_conditions: HALFunction[
        "M_driver_flag_conditions",
        def(
            device: DeviceHandle, out_mask: OutParam[UInt32, _]
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var queue_wait_flag: HALFunction[
        "M_driver_queue_wait_flag",
        def(
            queue: QueueHandle,
            flag: FlagHandle,
            value: UInt64,
            condition: UInt32,
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var queue_signal_flag: HALFunction[
        "M_driver_queue_signal_flag",
        def(
            queue: QueueHandle, flag: FlagHandle, value: UInt64
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]

    # `create`, `destroy` and `conditions` take origin-carrying handles, so
    # the context or device they belong to stays alive across each call.
    # Status messages are driver-scoped, hence the `RawDriver` argument.
    def create[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
    ) raises HALError -> FlagHandle:
        """Creates a flag, initialized to 0, that `context` owns."""
        var flag = MaybeUninit[FlagHandle]()
        raise_on_error(
            driver,
            self.flag_create.get()(
                rebind[ContextHandle](context), OutParam[FlagHandle](to=flag)
            ),
            "create completion flag",
        )
        return flag.unsafe_assume_init()

    def destroy[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        flag: FlagHandle,
    ) raises HALError:
        """Destroys `flag`, which `context` created."""
        raise_on_error(
            driver,
            self.flag_destroy.get()(rebind[ContextHandle](context), flag),
            "destroy completion flag",
        )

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
        raise_on_error(
            driver,
            self.flag_signal.get()(flag, value),
            "signal completion flag",
        )

    def load(
        self, driver: RawDriver, flag: FlagHandle
    ) raises HALError -> UInt64:
        """Returns `flag`'s current value."""
        var value = MaybeUninit[UInt64]()
        raise_on_error(
            driver,
            self.flag_load.get()(flag, OutParam[UInt64](to=value)),
            "load completion flag",
        )
        return value.unsafe_assume_init()

    def conditions[
        device_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        device: Pointer[DeviceHandle.T, device_origin],
    ) raises HALError -> FlagConditionSet:
        """Returns the wait conditions the loaded plugin supports."""
        var mask = MaybeUninit[UInt32]()
        raise_on_error(
            driver,
            self.flag_conditions.get()(
                rebind[DeviceHandle](device), OutParam[UInt32](to=mask)
            ),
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
        raise_on_error(
            driver,
            self.queue_wait_flag.get()(queue, flag, value, cond.bit()),
            "wait on completion flag",
        )

    def queue_signal(
        self,
        driver: RawDriver,
        queue: QueueHandle,
        flag: FlagHandle,
        value: UInt64,
    ) raises HALError:
        """Makes `queue` set `flag` to `value` after its earlier work completes.

        A host load or queue wait that sees `value` also sees that work's
        writes. Don't capture the signal for replay: a replay writes the same
        value again, after the flag has moved past it.

        Args:
            driver: The driver, for status messages.
            queue: The queue that signals.
            flag: The flag to set. Only this queue signals it.
            value: The new value, not lower than an earlier one. Keep it below
                2^63: HIP compares flag values as signed.

        Raises:
            If the plugin refuses the signal.
        """
        raise_on_error(
            driver,
            self.queue_signal_flag.get()(queue, flag, value),
            "queue signal completion flag",
        )


struct RawPluginCompletionFlagReset(HALSymbolGroup):
    """The `completion_flag_reset` group: `M_driver_flag_reset` (CUDA, HIP,
    Metal)."""

    comptime manifest_group = "completion_flag_reset"
    comptime manifest_required = False

    var flag_reset: HALFunction[
        "M_driver_flag_reset",
        def(flag: FlagHandle) thin abi(.c) -> PluginResultCode,
        required=True,
    ]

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
        raise_on_error(
            driver, self.flag_reset.get()(flag), "reset completion flag"
        )


struct RawPluginCompletionFlagAddress(HALSymbolGroup):
    """The `completion_flag_address` group: `M_driver_flag_device_address`
    (CUDA, HIP)."""

    comptime manifest_group = "completion_flag_address"
    comptime manifest_required = False

    var flag_device_address: HALFunction[
        "M_driver_flag_device_address",
        def(
            flag: FlagHandle, out_address: OutParam[UInt64, _]
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]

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
        var address = MaybeUninit[UInt64]()
        raise_on_error(
            driver,
            self.flag_device_address.get()(flag, OutParam[UInt64](to=address)),
            "get completion flag address",
        )
        return address.unsafe_assume_init()
