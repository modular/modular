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
from std.memory import MaybeUninit, OpaquePointer

from ..plugin import RawDriver
from ..plugins import (
    ContextHandle,
    HALFunction,
    HALSymbolGroup,
    MemoryHandle,
    OutParam,
    PluginResultCode,
)
from ..status import STATUS_SUCCESS, HALError


trait HostRegisterV1(TrivialRegisterPassable):
    """Registers caller-owned host memory as a device copy endpoint."""

    def register(
        self,
        driver: RawDriver,
        context: ContextHandle,
        host_ptr: OpaquePointer[MutUntrackedOrigin],
        byte_size: UInt64,
    ) raises HALError -> MemoryHandle:
        """Registers a range whose pages stay mapped until `unregister`."""
        ...

    def unregister(
        self, driver: RawDriver, context: ContextHandle, memory: MemoryHandle
    ) raises HALError:
        """Unregisters `memory` and frees its handle; the pages stay mapped."""
        ...


struct RawPluginHostRegister(HALSymbolGroup, HostRegisterV1):
    """Entry points of `M_driver_host_register.h` (CUDA, HIP, Metal)."""

    comptime manifest_group = "host_register"
    comptime manifest_required = False

    var memory_host_register: HALFunction[
        "M_driver_memory_host_register",
        def(
            context: ContextHandle,
            host_pointer: OpaquePointer[MutUntrackedOrigin],
            size: UInt64,
            out_memory: OutParam[MemoryHandle, _],
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var memory_host_unregister: HALFunction[
        "M_driver_memory_host_unregister",
        def(
            context: ContextHandle, memory: MemoryHandle
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]

    def register(
        self,
        driver: RawDriver,
        context: ContextHandle,
        host_ptr: OpaquePointer[MutUntrackedOrigin],
        byte_size: UInt64,
    ) raises HALError -> MemoryHandle:
        var memory = MaybeUninit[MemoryHandle]()
        var status = self.memory_host_register.get()(
            context, host_ptr, byte_size, OutParam[MemoryHandle](to=memory)
        )
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to register host memory: {err.message}"
                ),
            )
        return memory.unsafe_assume_init()

    def unregister(
        self, driver: RawDriver, context: ContextHandle, memory: MemoryHandle
    ) raises HALError:
        var status = self.memory_host_unregister.get()(context, memory)
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to unregister host memory: {err.message}"
                ),
            )
