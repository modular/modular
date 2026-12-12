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

from ..plugins import load_optional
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
    SupportsCompletionFlagResetV1,
    SupportsDevicePrintV1,
    SupportsHostPointerV1,
    SupportsTraceCaptureV1,
    SupportsHostRegisterV1,
)


struct MetalHALExtensions(
    HALExtensions,
    SupportsCompletionFlagResetV1,
    SupportsDevicePrintV1,
    SupportsHostPointerV1,
    SupportsHostRegisterV1,
    SupportsTraceCaptureV1,
):
    """`HALExtensions` implementation for Apple Metal backends."""

    comptime FlagGroup = RawPluginCompletionFlag
    comptime ResetGroup = RawPluginCompletionFlagReset
    comptime HostRegisterGroup = RawPluginHostRegister
    # An `MTLSharedEvent` wait only compares greater-or-equal.
    comptime FlagConditions = FlagConditionSet(FlagCondition.geq)
    comptime DevicePrintGroup = RawPluginDevicePrint
    comptime TraceCaptureGroup = RawPluginTraceCapture
    var _flag: OptionalReg[RawPluginCompletionFlag]
    var _flag_reset: OptionalReg[RawPluginCompletionFlagReset]
    var _device_print: OptionalReg[RawPluginDevicePrint]
    var _capture: OptionalReg[RawPluginTraceCapture]
    var _host_register: OptionalReg[RawPluginHostRegister]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._flag = load_optional[RawPluginCompletionFlag](lib, so_path)
        self._flag_reset = load_optional[RawPluginCompletionFlagReset](
            lib, so_path
        )
        self._device_print = load_optional[RawPluginDevicePrint](lib, so_path)
        self._capture = load_optional[RawPluginTraceCapture](lib, so_path)
        self._host_register = load_optional[RawPluginHostRegister](lib, so_path)

    def completion_flag(self) -> OptionalReg[Self.FlagGroup]:
        return self._flag

    def completion_flag_reset(self) -> OptionalReg[Self.ResetGroup]:
        return self._flag_reset

    def device_print_group(self) -> OptionalReg[Self.DevicePrintGroup]:
        return self._device_print

    def trace_capture_group(self) -> OptionalReg[Self.TraceCaptureGroup]:
        return self._capture

    def host_register(self) -> OptionalReg[Self.HostRegisterGroup]:
        return self._host_register
