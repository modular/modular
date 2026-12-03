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
"""Queue-ordered allocation (`M_driver_memory.h`)."""

from ..plugins import (
    HALFunction,
    HALSymbolGroup,
    MemoryHandle,
    OutParam,
    PluginResultCode,
    QueueHandle,
)


struct RawPluginMemoryAsync(HALSymbolGroup):
    """The `memory_async` group of `M_driver_memory.h` (CPU, CUDA, Metal).

    No extension set loads it: nothing in the HAL allocates on a queue.
    """

    comptime manifest_group = "memory_async"
    comptime manifest_required = False

    var memory_alloc_async: HALFunction[
        "M_driver_memory_alloc_async",
        def(
            queue: QueueHandle,
            size: UInt64,
            memory: OutParam[MemoryHandle, _],
        ) thin abi("C") -> PluginResultCode,
    ]
    var memory_free_async: HALFunction[
        "M_driver_memory_free_async",
        def(
            queue: QueueHandle,
            memory: MemoryHandle,
        ) thin abi("C") -> PluginResultCode,
    ]
