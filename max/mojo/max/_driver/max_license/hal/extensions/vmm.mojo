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
"""Virtual memory (`M_driver_vmm.h`)."""

from ..plugins import (
    ContextHandle,
    HALFunction,
    HALSymbolGroup,
    MemoryHandle,
    OutParam,
    PhysicalHandle,
    PluginResultCode,
)


struct RawPluginVmm(HALSymbolGroup):
    """The `vmm` group, bound only for `test_hal_symbol_manifest`."""

    comptime manifest_group = "vmm"
    comptime manifest_required = False

    var memory_vmm_granularity: HALFunction[
        "M_driver_memory_vmm_granularity",
        def(
            context: ContextHandle,
            granularity: OutParam[UInt64, _],
        ) thin abi("C") -> PluginResultCode,
    ]
    var memory_reserve: HALFunction[
        "M_driver_memory_reserve",
        def(
            context: ContextHandle,
            size: UInt64,
            range: OutParam[MemoryHandle, _],
        ) thin abi("C") -> PluginResultCode,
    ]
    var memory_physical_create: HALFunction[
        "M_driver_memory_physical_create",
        def(
            context: ContextHandle,
            size: UInt64,
            physical: OutParam[PhysicalHandle, _],
        ) thin abi("C") -> PluginResultCode,
    ]
    var memory_physical_release: HALFunction[
        "M_driver_memory_physical_release",
        def(
            context: ContextHandle,
            physical: PhysicalHandle,
        ) thin abi("C") -> PluginResultCode,
    ]
    var memory_map: HALFunction[
        "M_driver_memory_map",
        def(
            context: ContextHandle,
            range: MemoryHandle,
            offset: UInt64,
            size: UInt64,
            physical: PhysicalHandle,
        ) thin abi("C") -> PluginResultCode,
    ]
    var memory_unmap: HALFunction[
        "M_driver_memory_unmap",
        def(
            context: ContextHandle,
            range: MemoryHandle,
            offset: UInt64,
            size: UInt64,
        ) thin abi("C") -> PluginResultCode,
    ]
    var memory_set_access: HALFunction[
        "M_driver_memory_set_access",
        def(
            context: ContextHandle,
            range: MemoryHandle,
            offset: UInt64,
            size: UInt64,
        ) thin abi("C") -> PluginResultCode,
    ]
