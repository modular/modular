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

from ..plugin import RawDriver, raise_on_error
from ..plugins import (
    ContextHandle,
    FunctionHandle,
    HALFunction,
    HALSymbolGroup,
    OutParam,
    PluginResultCode,
)
from ..status import HALError


struct RawPluginOccupancy(HALSymbolGroup):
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

    def max_active_blocks[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        function: FunctionHandle,
        block_size: Int32,
        dynamic_shared_memory_bytes: UInt64,
    ) raises HALError -> Int32:
        """Returns how many blocks of a kernel fit on one multiprocessor.

        Parameters:
            context_origin: The origin of the context handle, which keeps the
                context alive across the call.

        Args:
            driver: The driver, for status messages.
            context: The context that loaded `function`.
            function: The kernel.
            block_size: The threads per block.
            dynamic_shared_memory_bytes: The dynamic shared memory per block.

        Returns:
            The max resident blocks per multiprocessor.

        Raises:
            If the plugin fails the query.
        """
        var num_blocks = MaybeUninit[Int32]()
        raise_on_error(
            driver,
            self.function_occupancy_max_active_blocks.get()(
                rebind[ContextHandle](context),
                function,
                block_size,
                dynamic_shared_memory_bytes,
                OutParam[Int32](to=num_blocks),
            ),
            "query function occupancy",
        )
        return num_blocks.unsafe_assume_init()
