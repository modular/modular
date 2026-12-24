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
"""Bytes to the end of a vendor allocation (`M_driver_allocation_range.h`)."""

from std.memory import MaybeUninit

from ..plugin import RawDriver, raise_on_error
from ..plugins import (
    ContextHandle,
    HALFunction,
    HALSymbolGroup,
    MemoryHandle,
    OutParam,
    PluginResultCode,
)
from ..status import HALError


struct RawPluginAllocationRange(HALSymbolGroup):
    """The `allocation_range` group (CUDA, HIP)."""

    comptime manifest_group = "allocation_range"
    comptime manifest_required = False

    var memory_bytes_to_allocation_end: HALFunction[
        "M_driver_memory_bytes_to_allocation_end",
        def(
            context: ContextHandle,
            memory: MemoryHandle,
            offset: UInt64,
            bytes: OutParam[UInt64, _],
        ) thin abi("C") -> PluginResultCode,
    ]

    def bytes_to_allocation_end[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        memory: MemoryHandle,
        offset: UInt64,
    ) raises HALError -> UInt64:
        """Returns the bytes from `offset` to the end of the vendor allocation.

        The allocation is the one that holds the byte at `offset` in `memory`.
        The count can pass the end of `memory` when `memory` is part of a
        larger allocation.

        Parameters:
            context_origin: The origin of the context handle.

        Args:
            driver: The driver, for status messages.
            context: A context of the device that owns `memory`.
            memory: Device memory.
            offset: A byte offset into `memory`.

        Returns:
            The byte count, at least 1.

        Raises:
            If `memory` is host memory or the plugin cannot resolve the byte.
        """
        var bytes = MaybeUninit[UInt64]()
        raise_on_error(
            driver,
            self.memory_bytes_to_allocation_end.get()(
                rebind[ContextHandle](context),
                memory,
                offset,
                OutParam[UInt64](to=bytes),
            ),
            "query the bytes to the allocation end",
        )
        return bytes.unsafe_assume_init()
