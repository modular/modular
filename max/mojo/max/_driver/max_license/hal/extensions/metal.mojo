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
from std.collections import OptionalReg
from std.ffi import OwnedDLHandle

from ..plugins import OptionalGroup, load_optional
from ..status import HALError
from .completion_flag import (
    FlagCondition,
    FlagConditionSet,
    RawPluginCompletionFlag,
    RawPluginCompletionFlagReset,
)
from .device_print import RawPluginDevicePrint
from .trace_capture import RawPluginTraceCapture
from .host_register import RawPluginHostRegister
from .traits import (
    HALExtensions,
    SupportsDevicePrintV1,
    SupportsHostPointerV1,
    SupportsHostRegisterV1,
)


struct MetalHALExtensions(
    HALExtensions,
    SupportsDevicePrintV1,
    SupportsHostPointerV1,
    SupportsHostRegisterV1,
):
    """`HALExtensions` implementation for Apple Metal backends."""

    comptime HostRegisterGroup = RawPluginHostRegister
    # An `MTLSharedEvent` wait only compares greater-or-equal.
    comptime FlagConditions = FlagConditionSet(FlagCondition.geq)
    comptime DevicePrintGroup = RawPluginDevicePrint
    var completion_flag: OptionalGroup[RawPluginCompletionFlag]
    var completion_flag_reset: OptionalGroup[RawPluginCompletionFlagReset]
    var _device_print: OptionalReg[RawPluginDevicePrint]
    var trace_capture: OptionalGroup[RawPluginTraceCapture]
    var _host_register: OptionalReg[RawPluginHostRegister]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self.completion_flag = OptionalGroup[RawPluginCompletionFlag](
            lib, so_path
        )
        self.completion_flag_reset = OptionalGroup[
            RawPluginCompletionFlagReset
        ](lib, so_path)
        self._device_print = load_optional[RawPluginDevicePrint](lib, so_path)
        self.trace_capture = OptionalGroup[RawPluginTraceCapture](lib, so_path)
        self._host_register = load_optional[RawPluginHostRegister](lib, so_path)

    def device_print_group(self) -> OptionalReg[Self.DevicePrintGroup]:
        return self._device_print

    def host_register(self) -> OptionalReg[Self.HostRegisterGroup]:
        return self._host_register
