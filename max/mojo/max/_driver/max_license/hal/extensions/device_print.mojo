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
    HALFunction,
    HALSymbolGroup,
    OutParam,
    PluginResultCode,
)
from ..status import HALError
from .traits import DevicePrintV1


struct RawPluginDevicePrint(DevicePrintV1, HALSymbolGroup):
    """Device-print entry points of `M_driver_device_print.h`."""

    comptime manifest_group = "device_print"
    comptime manifest_required = False

    var device_print_set_enabled: HALFunction[
        "M_driver_device_print_set_enabled",
        def(
            context: ContextHandle,
            enabled: Bool,
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var device_print_is_enabled: HALFunction[
        "M_driver_device_print_is_enabled",
        def(
            context: ContextHandle,
            out_enabled: OutParam[Bool, _],
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]

    def set_enabled(
        self, driver: RawDriver, context: ContextHandle, enabled: Bool
    ) raises HALError:
        raise_on_error(
            driver,
            self.device_print_set_enabled.get()(context, enabled),
            "set device print",
        )

    def is_enabled(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError -> Bool:
        var value = MaybeUninit[Bool]()
        raise_on_error(
            driver,
            self.device_print_is_enabled.get()(
                context, OutParam[Bool](to=value)
            ),
            "query device print",
        )
        return value.unsafe_assume_init()
