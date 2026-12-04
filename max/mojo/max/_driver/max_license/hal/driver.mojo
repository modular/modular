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
"""HAL Driver — entry point for interacting with hardware via a plugin."""

from .plugin import RawDriver
from .plugin_spec import DriverPluginEntry
from .device import Device
from .status import HALError

from max.gpu.host.info import default_accelerator

from std.memory import ArcPointer
from std.memory.arc_pointer import WeakPointer
from std.sys import CompilationTarget


@fieldwise_init
struct Driver(Deinitable, Movable):
    """Top-level driver that owns a loaded plugin and the driver handle.

    Lifecycle: create via `Driver.create(plugin_spec)`, then call methods.
    The driver handle is destroyed when the Driver is destroyed.
    """

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var _raw: ArcPointer[RawDriver]
    var _self_ref: WeakPointer[Self]
    var _device_count: Int64

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @staticmethod
    def create(plugin_spec: String) raises HALError -> ArcPointer[Self]:
        """Create a Driver by loading a plugin and initialising the backend.

        Args:
            plugin_spec: One `MODULAR_DRIVER_PLUGINS` entry:
                'name@/path/to/plugin.so' or just the path.
        """
        return Self.create(DriverPluginEntry.parse(plugin_spec))

    @staticmethod
    def create(entry: DriverPluginEntry) raises HALError -> ArcPointer[Self]:
        """Create a Driver by loading a plugin and initialising the backend.

        Args:
            entry: The plugin, as `MODULAR_DRIVER_PLUGINS` names it.
        """
        var raw = RawDriver.load(entry)
        # If `device_count` raises, `raw`'s destructor cleans up the
        # loaded plugin and initialised driver handle.
        var device_count = raw.device_count()
        var arc = ArcPointer[Self](
            Driver(
                _raw=ArcPointer(raw^),
                _device_count=device_count,
                _self_ref=WeakPointer[Driver](),
            )
        )
        arc[]._self_ref = WeakPointer(downgrade=arc)
        return arc

    # ===-------------------------------------------------------------------===#
    # Queries
    # ===-------------------------------------------------------------------===#

    def name(self) -> String:
        return self._raw[]._raw.name

    def device_count(self) -> Int64:
        return self._device_count

    # TODO(Sawyer: Static Device Info, DRIV-4): Does not handle multiple
    # accelerator architectures yet: every device is typed by
    # `default_accelerator()`, whatever its ID. This should pull from the
    # machine topology and use the device ID.
    def get_device[
        id: Int64, target: CompilationTarget = default_accelerator()
    ](self) raises HALError -> Device[target]:
        """Retrieve a device by ID."""
        return self.get_device_dynamic[id, target](id)

    def get_device_dynamic[
        static_id: Int64, target: CompilationTarget = default_accelerator()
    ](self, dynamic_id: Int64) raises HALError -> Device[target]:
        """
        Allows type-erased contexts to retrieve devices by a dynamic ID by assuming
        their architecture is equal to (or dynamically compatible with) the ID in `static_id`.

        Parameters:
            static_id: The ID to assume for the device at compile time.
            target: The compilation target to assume for the device.

        Arguments:
            dynamic_id: The ID to assume for runtime execution, regardless of the value of static_id.
        """
        comptime assert (
            static_id >= 0
        ), "Negative device indices are not supported"

        # FIXME(DRIV-829): What checks that the runtime device matches the
        # static target?
        return Device[target](self, dynamic_id)

    def get_accelerator(
        self, id: Int64
    ) raises HALError -> Device[default_accelerator()]:
        """Returns the accelerator with the given ID.

        Args:
            id: The accelerator's index on this driver.

        Returns:
            The accelerator, typed by the default accelerator.

        Raises:
            If `id` is out of range, or the plugin fails to get the device.

        Constraints:
            The build must have an accelerator.
        """
        comptime assert (
            default_accelerator().is_accelerator()
        ), "No accelerator could be found"
        return self.get_device_dynamic[0](id)
