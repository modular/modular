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
    RawPluginCompletionFlagAddress,
    RawPluginCompletionFlagReset,
)
from .occupancy import RawPluginOccupancy
from .host_register import RawPluginHostRegister
from .peer_access import RawPluginPeerAccess
from .tensor_map import RawPluginTensorMap
from .traits import (
    HALExtensions,
    SupportsCompletionFlagAddressV1,
    SupportsCompletionFlagResetV1,
    SupportsHostPointerV1,
    SupportsOccupancyV1,
    SupportsHostRegisterV1,
    SupportsPeerAccessV1,
    SupportsTensorMapV1,
)


struct CUDAHALExtensions(
    HALExtensions,
    SupportsCompletionFlagAddressV1,
    SupportsCompletionFlagResetV1,
    SupportsHostPointerV1,
    SupportsHostRegisterV1,
    SupportsOccupancyV1,
    SupportsPeerAccessV1,
    SupportsTensorMapV1,
):
    """`HALExtensions` implementation for NVIDIA CUDA backends."""

    comptime OccupancyGroup = RawPluginOccupancy
    comptime PeerGroup = RawPluginPeerAccess
    comptime TensorMapGroup = RawPluginTensorMap
    comptime FlagGroup = RawPluginCompletionFlag
    comptime ResetGroup = RawPluginCompletionFlagReset
    comptime AddressGroup = RawPluginCompletionFlagAddress
    comptime HostRegisterGroup = RawPluginHostRegister
    comptime FlagConditions = FlagConditionSet(
        FlagCondition.geq, FlagCondition.eq
    )
    var _peer: OptionalReg[RawPluginPeerAccess]
    var _flag: OptionalReg[RawPluginCompletionFlag]
    var _flag_reset: OptionalReg[RawPluginCompletionFlagReset]
    var _flag_address: OptionalReg[RawPluginCompletionFlagAddress]
    var _occupancy: OptionalReg[RawPluginOccupancy]
    var _tensor_map: OptionalReg[RawPluginTensorMap]
    var _host_register: OptionalReg[RawPluginHostRegister]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        # TODO(DRIV-4): require peer access once a `Device`'s spec follows its
        # loaded plugin.
        self._peer = load_optional[RawPluginPeerAccess](lib, so_path)
        self._flag = load_optional[RawPluginCompletionFlag](lib, so_path)
        self._flag_reset = load_optional[RawPluginCompletionFlagReset](
            lib, so_path
        )
        self._flag_address = load_optional[RawPluginCompletionFlagAddress](
            lib, so_path
        )
        self._occupancy = load_optional[RawPluginOccupancy](lib, so_path)
        self._tensor_map = load_optional[RawPluginTensorMap](lib, so_path)
        self._host_register = load_optional[RawPluginHostRegister](lib, so_path)

    def peer_group(self) -> OptionalReg[Self.PeerGroup]:
        return self._peer

    def completion_flag(self) -> OptionalReg[Self.FlagGroup]:
        return self._flag

    def completion_flag_reset(self) -> OptionalReg[Self.ResetGroup]:
        return self._flag_reset

    def completion_flag_address(self) -> OptionalReg[Self.AddressGroup]:
        return self._flag_address

    def occupancy(self) -> OptionalReg[Self.OccupancyGroup]:
        return self._occupancy

    def tensor_map(self) -> OptionalReg[Self.TensorMapGroup]:
        return self._tensor_map

    def host_register(self) -> OptionalReg[Self.HostRegisterGroup]:
        return self._host_register
