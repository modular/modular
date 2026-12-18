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
from std.ffi import CStringSpan
from std.memory import MaybeUninit

from ..plugin import RawDriver, raise_on_error
from ..plugins import (
    ContextHandle,
    DeviceHandle,
    HALFunction,
    HALSymbolGroup,
    OutParam,
    PluginResultCode,
)
from ..status import HALError


struct RawPluginPeerAccess(HALSymbolGroup):
    """Peer-access entry points of `M_driver_peer.h`, shared by CUDA and HIP.

    The plugin defines `can_access_peer`: CUDA needs access and native
    atomics, HIP needs access only. `peer_property` reports each fact.
    """

    comptime manifest_group = "peer_access"
    comptime manifest_required = False

    var device_can_access_peer: HALFunction[
        "M_driver_device_can_access_peer",
        def(
            device: DeviceHandle,
            peer: DeviceHandle,
            out_can_access: OutParam[Bool, _],
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var context_enable_peer_access: HALFunction[
        "M_driver_context_enable_peer_access",
        def(
            context: ContextHandle,
            peer: ContextHandle,
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]
    var device_peer_property: HALFunction[
        "M_driver_device_peer_property",
        def(
            device: DeviceHandle,
            peer: DeviceHandle,
            property_name: CStringSpan[_],
            value: OutParam[Int64, _],
        ) thin abi(.c) -> PluginResultCode,
        required=True,
    ]

    # Each handle carries its origin, so the device or context it belongs to
    # stays alive across the call.
    def can_access_peer[
        device_origin: ImmOrigin, peer_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        device: Pointer[DeviceHandle.T, device_origin],
        peer: Pointer[DeviceHandle.T, peer_origin],
    ) raises HALError -> Bool:
        """Reports whether `device` can read and write `peer`'s memory.

        Parameters:
            device_origin: The origin of the device handle.
            peer_origin: The origin of the peer handle.

        Args:
            driver: The driver, for status messages.
            device: The device that would access the memory.
            peer: The device that owns the memory.

        Returns:
            True if the pair supports peer access.

        Raises:
            If the plugin fails the query.
        """
        var value = MaybeUninit[Bool]()
        raise_on_error(
            driver,
            self.device_can_access_peer.get()(
                rebind[DeviceHandle](device),
                rebind[DeviceHandle](peer),
                OutParam[Bool](to=value),
            ),
            "query peer access",
        )
        return value.unsafe_assume_init()

    def enable_peer_access[
        context_origin: ImmOrigin, peer_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        peer: Pointer[ContextHandle.T, peer_origin],
    ) raises HALError:
        """Lets `context` read and write memory that `peer` allocated.

        Parameters:
            context_origin: The origin of the context handle.
            peer_origin: The origin of the peer handle.

        Args:
            driver: The driver, for status messages.
            context: The context that gains access.
            peer: The context that owns the memory.

        Raises:
            If the plugin refuses the pair.
        """
        raise_on_error(
            driver,
            self.context_enable_peer_access.get()(
                rebind[ContextHandle](context), rebind[ContextHandle](peer)
            ),
            "enable peer access",
        )

    def peer_property[
        device_origin: ImmOrigin,
        peer_origin: ImmOrigin,
        //,
        name: StaticString,
    ](
        self,
        driver: RawDriver,
        device: Pointer[DeviceHandle.T, device_origin],
        peer: Pointer[DeviceHandle.T, peer_origin],
    ) raises HALError -> Int64:
        """Returns the property `name` of the ordered pair (`device`, `peer`).

        Parameters:
            device_origin: The origin of the device handle.
            peer_origin: The origin of the peer handle.
            name: One of the C `M_DRIVER_PEER_PROPERTY_*` names.

        Args:
            driver: The driver, for status messages.
            device: The device that would access the memory.
            peer: The device that owns the memory.

        Returns:
            The property value.

        Raises:
            If `device` is `peer`, if the plugin does not know `name`, or if
            the plugin fails the query.
        """
        var value = MaybeUninit[Int64]()
        raise_on_error(
            driver,
            self.device_peer_property.get()(
                rebind[DeviceHandle](device),
                rebind[DeviceHandle](peer),
                name.as_c_string_span(),
                OutParam[Int64](to=value),
            ),
            "query peer property",
        )
        return value.unsafe_assume_init()
