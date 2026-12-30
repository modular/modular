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
from .allocation_range import RawPluginAllocationRange
from .completion_flag import (
    FlagCondition,
    FlagConditionSet,
    RawPluginCompletionFlag,
    RawPluginCompletionFlagAddress,
    RawPluginCompletionFlagReset,
)
from .dmabuf_export import RawPluginDmabufExport
from .host_register import RawPluginHostRegister
from .occupancy import RawPluginOccupancy
from .peer_access import RawPluginPeerAccess
from .tensor_map import RawPluginTensorMap
from .traits import (
    HALExtensions,
    SupportsHostPointerV1,
)


struct CUDAHALExtensions(
    HALExtensions,
    SupportsHostPointerV1,
):
    """`HALExtensions` implementation for NVIDIA CUDA backends."""

    comptime HostRegisterFlags = RawPluginHostRegister.IO_MEMORY
    comptime FlagConditions = FlagConditionSet(
        FlagCondition.geq, FlagCondition.eq
    )
    var peer_access: OptionalGroup[RawPluginPeerAccess]
    var completion_flag: OptionalGroup[RawPluginCompletionFlag]
    var completion_flag_reset: OptionalGroup[RawPluginCompletionFlagReset]
    var completion_flag_address: OptionalGroup[RawPluginCompletionFlagAddress]
    var occupancy: OptionalGroup[RawPluginOccupancy]
    var dmabuf_export: OptionalGroup[RawPluginDmabufExport]
    var tensor_map: OptionalGroup[RawPluginTensorMap]
    var host_register: OptionalGroup[RawPluginHostRegister]
    var allocation_range: OptionalGroup[RawPluginAllocationRange]
