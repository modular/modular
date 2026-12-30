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
from std.memory import ArcPointer, MaybeUninit, OpaquePointer

from ..context import _ContextCore
from ..plugin import RawDriver, raise_on_error
from ..plugins import (
    ContextHandle,
    DeviceHandle,
    HALFunction,
    HALSymbolGroup,
    MemoryHandle,
    OutParam,
    PluginResultCode,
)
from ..status import STATUS_SUCCESS, HALError


struct RawPluginHostRegister(HALSymbolGroup):
    """Entry points of `M_driver_host_register.h` (CUDA, HIP, Metal).

    They register caller-owned host memory as a device copy endpoint. A
    registration flag the plugin doesn't report fails with
    `STATUS_UNSUPPORTED`. A vendor set that lists this group declares its
    comptime `HostRegisterFlags` for checks before the call.
    """

    comptime manifest_group = "host_register"
    comptime manifest_required = False

    comptime IO_MEMORY: UInt32 = 1 << 0
    """`M_DRIVER_HOST_REGISTER_FLAG_IO_MEMORY`: a peer device's PCIe BAR."""

    var memory_host_register: HALFunction[
        "M_driver_memory_host_register",
        def(
            context: ContextHandle,
            host_pointer: OpaquePointer[MutUnsafeUntrackedOrigin],
            size: UInt64,
            flags: UInt32,
            out_memory: OutParam[MemoryHandle, _],
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var memory_host_register_flags: HALFunction[
        "M_driver_memory_host_register_flags",
        def(
            device: DeviceHandle, out_mask: OutParam[UInt32, _]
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
        host_ptr: OpaquePointer[MutUnsafeUntrackedOrigin],
        byte_size: UInt64,
        flags: UInt32,
    ) raises HALError -> MemoryHandle:
        """Registers a range whose pages stay mapped until `unregister`."""
        var memory = MaybeUninit[MemoryHandle]()
        var status = self.memory_host_register.get()(
            context,
            host_ptr,
            byte_size,
            flags,
            OutParam[MemoryHandle](to=memory),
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

    def supported_flags[
        device_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        device: Pointer[DeviceHandle.T, device_origin],
    ) raises HALError -> UInt32:
        """Returns the registration flags the loaded plugin supports."""
        var mask = MaybeUninit[UInt32]()
        raise_on_error(
            driver,
            self.memory_host_register_flags.get()(
                rebind[DeviceHandle](device), OutParam[UInt32](to=mask)
            ),
            "query host registration flags",
        )
        return mask.unsafe_assume_init()

    def unregister(
        self, driver: RawDriver, context: ContextHandle, memory: MemoryHandle
    ) raises HALError:
        """Unregisters `memory` and frees its handle; the pages stay mapped."""
        var status = self.memory_host_unregister.get()(context, memory)
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to unregister host memory: {err.message}"
                ),
            )


@fieldwise_init
struct HostRegistration(Movable):
    """A registered host range. Dropping it unregisters the range at once,
    without waiting for queued work, and prints a warning if the plugin
    refuses."""

    var _group: RawPluginHostRegister
    var _context: ArcPointer[_ContextCore]
    var _memory: MemoryHandle

    def memory(self) -> MemoryHandle:
        """Returns the registration handle, still owned by `self`."""
        return self._memory

    def __deinit__(deinit self):
        try:
            self._group.unregister(
                self._context[]._raw[], self._context[]._handle, self._memory
            )
        except e:
            print("warning: failed to unregister host memory:", e)
