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
    RawPluginCompletionFlagAddress,
    RawPluginCompletionFlagReset,
)
from .occupancy import RawPluginOccupancy
from .host_register import RawPluginHostRegister
from .peer_access import RawPluginPeerAccess
from .tensor_map import RawPluginTensorMap
from .traits import (
    HALExtensions,
    SupportsHostPointerV1,
    SupportsHostRegisterV1,
)


struct CUDAHALExtensions(
    HALExtensions,
    SupportsHostPointerV1,
    SupportsHostRegisterV1,
):
    """`HALExtensions` implementation for NVIDIA CUDA backends."""

    comptime HostRegisterGroup = RawPluginHostRegister
    comptime FlagConditions = FlagConditionSet(
        FlagCondition.geq, FlagCondition.eq
    )
    var peer_access: OptionalGroup[RawPluginPeerAccess]
    var completion_flag: OptionalGroup[RawPluginCompletionFlag]
    var completion_flag_reset: OptionalGroup[RawPluginCompletionFlagReset]
    var completion_flag_address: OptionalGroup[RawPluginCompletionFlagAddress]
    var occupancy: OptionalGroup[RawPluginOccupancy]
    var tensor_map: OptionalGroup[RawPluginTensorMap]
    var _host_register: OptionalReg[RawPluginHostRegister]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        # TODO(DRIV-4): require peer access once a `Device`'s spec follows its
        # loaded plugin.
        self.peer_access = OptionalGroup[RawPluginPeerAccess](lib, so_path)
        self.completion_flag = OptionalGroup[RawPluginCompletionFlag](
            lib, so_path
        )
        self.completion_flag_reset = OptionalGroup[
            RawPluginCompletionFlagReset
        ](lib, so_path)
        self.completion_flag_address = OptionalGroup[
            RawPluginCompletionFlagAddress
        ](lib, so_path)
        self.occupancy = OptionalGroup[RawPluginOccupancy](lib, so_path)
        self.tensor_map = OptionalGroup[RawPluginTensorMap](lib, so_path)
        self._host_register = load_optional[RawPluginHostRegister](lib, so_path)

    def host_register(self) -> OptionalReg[Self.HostRegisterGroup]:
        return self._host_register
