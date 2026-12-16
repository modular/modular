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
from ..plugins import OptionalGroup
from .completion_flag import (
    FlagCondition,
    FlagConditionSet,
    RawPluginCompletionFlag,
    RawPluginCompletionFlagReset,
)
from .device_print import RawPluginDevicePrint
from .host_register import RawPluginHostRegister
from .trace_capture import RawPluginTraceCapture
from .traits import (
    HALExtensions,
    SupportsHostPointerV1,
)


struct MetalHALExtensions(
    HALExtensions,
    SupportsHostPointerV1,
):
    """`HALExtensions` implementation for Apple Metal backends."""

    # An `MTLSharedEvent` wait only compares greater-or-equal.
    comptime FlagConditions = FlagConditionSet(FlagCondition.geq)
    var completion_flag: OptionalGroup[RawPluginCompletionFlag]
    var completion_flag_reset: OptionalGroup[RawPluginCompletionFlagReset]
    var device_print: OptionalGroup[RawPluginDevicePrint]
    var trace_capture: OptionalGroup[RawPluginTraceCapture]
    var host_register: OptionalGroup[RawPluginHostRegister]
