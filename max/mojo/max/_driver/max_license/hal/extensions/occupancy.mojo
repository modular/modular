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
"""Occupancy queries for block-scheduled kernels (`M_driver_function.h`)."""

from std.memory import MaybeUninit

from ..plugin import RawDriver
from ..plugins import (
    ContextHandle,
    FunctionHandle,
    HALFunction,
    HALSymbolGroup,
    OutParam,
    PluginResultCode,
)
from ..status import STATUS_SUCCESS, HALError


trait OccupancyV1(TrivialRegisterPassable):
    """Reports how many blocks of a kernel fit on one multiprocessor."""

    # Status messages are driver-scoped, hence the `RawDriver` argument.
    def max_active_blocks(
        self,
        driver: RawDriver,
        context: ContextHandle,
        function: FunctionHandle,
        block_size: Int32,
        dynamic_shared_memory_bytes: UInt64,
    ) raises HALError -> Int32:
        """Returns the max resident blocks per multiprocessor of `function` at
        `block_size` threads and `dynamic_shared_memory_bytes` of dynamic
        shared memory."""
        ...


struct RawPluginOccupancy(HALSymbolGroup, OccupancyV1):
    """The `occupancy` group of `M_driver_function.h` (CUDA, HIP)."""

    comptime manifest_group = "occupancy"
    comptime manifest_required = False

    var function_occupancy_max_active_blocks: HALFunction[
        "M_driver_function_occupancy_max_active_blocks",
        def(
            context: ContextHandle,
            function: FunctionHandle,
            block_size: Int32,
            dynamic_shared_memory_bytes: UInt64,
            num_blocks: OutParam[Int32, _],
        ) thin abi("C") -> PluginResultCode,
    ]

    def max_active_blocks(
        self,
        driver: RawDriver,
        context: ContextHandle,
        function: FunctionHandle,
        block_size: Int32,
        dynamic_shared_memory_bytes: UInt64,
    ) raises HALError -> Int32:
        var num_blocks = MaybeUninit[Int32]()
        var status = self.function_occupancy_max_active_blocks.get()(
            context,
            function,
            block_size,
            dynamic_shared_memory_bytes,
            OutParam[Int32](to=num_blocks),
        )
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to query function occupancy: {err.message}"
                ),
            )
        return num_blocks.unsafe_assume_init()
