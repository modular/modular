# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Symmetric heap buffer type for OpenSHMEM-backed multi-GPU memory.

Provides `SHMEMBuffer`, a typed buffer allocated from the SHMEM symmetric heap
so that it is directly addressable by all GPUs in the job.
"""

from std.sys import CompilationTarget

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from .shmem_api import shmem_free, shmem_malloc
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer


struct SHMEMBuffer[dtype: DType](DevicePassable, Sized):
    """A typed buffer allocated from the OpenSHMEM symmetric heap.

    Provides a `DevicePassable` typed buffer backed by `shmem_malloc` so that
    every GPU in the SHMEM job can directly address the allocation. Use
    `SHMEMBuffer` as the storage backing for cross-node collective operations
    where `DeviceBuffer` cannot be used because the memory must be symmetric.

    Parameters:
        dtype: The element data type of the buffer.
    """

    var _data: MutPointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]
    var _ctx: DeviceContext.Unknown
    var _size: Int

    comptime device_type: AnyType = MutPointer[Scalar[Self.dtype], MutAnyOrigin]

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self._data, target)

    @staticmethod
    def get_type_name() -> String:
        return String(t"SHMEMBuffer[{Self.dtype}]")

    @doc_hidden
    @inline(.always)
    def __init__(
        out self,
        ctx: DeviceContext,
        size: Int,
    ) raises:
        comptime if ctx.target.is_nvidia_gpu() or ctx.target.is_amd_gpu():
            self._data = shmem_malloc[Self.dtype](size)
            self._ctx = ctx.into_unknown_target()
            self._size = size
        else:
            CompilationTarget.unsupported_target_error[
                operation="SHMEMBuffer.__init__",
            ]()

    @doc_hidden
    @inline(.always)
    def __init__(
        out self,
        ctx: DeviceContext,
        data: MutPointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin],
        size: Int,
    ):
        self._data = data
        self._ctx = ctx.into_unknown_target()
        self._size = size

    def __deinit__(deinit self):
        shmem_free(self._data)

    def __len__(self) -> Int:
        return self._size

    def unsafe_ptr(self) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        return self._data.as_unsafe_any_origin()

    def _device_view(self) raises -> DeviceBuffer[Self.dtype]:
        # The symmetric heap owns the memory, so the view must not free it.
        return DeviceBuffer[Self.dtype](
            self._ctx, self._data, self._size, owning=False
        )

    def enqueue_copy_to(
        self, dst_ptr: MutPointer[Scalar[Self.dtype], _]
    ) raises:
        """Enqueues an asynchronous copy from this buffer to host memory.

        This method schedules a memory copy operation from this device buffer to the
        specified host memory location. The operation is asynchronous and will be
        executed in the stream associated with this buffer's context.

        Args:
            dst_ptr: Pointer to the destination host memory location.

        Raises:
            If the copy operation fails.
        """
        self._ctx.enqueue_copy(dst_ptr, self._device_view())

    def enqueue_copy_to(self, dst: HostBuffer[Self.dtype]) raises:
        """Enqueues an asynchronous copy from this buffer to host memory.

        This method schedules a memory copy operation from this device buffer to the
        specified host memory location. The operation is asynchronous and will be
        executed in the stream associated with this buffer's context.

        Args:
            dst: Host buffer to copy to. The copy fills `dst`, so it must
                hold at most `len(self)` elements.

        Raises:
            If the copy operation fails, or if `dst` is larger than this
            buffer.
        """
        self._ctx.enqueue_copy(dst, self._device_view())

    def enqueue_copy_from(
        self, src_ptr: MutPointer[Scalar[Self.dtype], _]
    ) raises:
        """Enqueues an asynchronous copy from host memory to this buffer.

        This method schedules a memory copy operation from the specified host memory
        location to this device buffer. The operation is asynchronous and will be
        executed in the stream associated with this buffer's context.

        Args:
            src_ptr: Pointer to the source host memory location.

        Raises:
            If the copy operation fails.
        """
        self._ctx.enqueue_copy(self._device_view(), src_ptr)

    def enqueue_copy_from(self, src: HostBuffer[Self.dtype]) raises:
        """Enqueues an asynchronous copy from host memory to this buffer.

        This method schedules a memory copy operation from the specified host memory
        location to this device buffer. The operation is asynchronous and will be
        executed in the stream associated with this buffer's context.

        Args:
            src: Host buffer to copy from. Must hold at least `len(self)`
                elements.

        Raises:
            If the copy operation fails, or if `src` is smaller than this
            buffer.
        """
        self._ctx.enqueue_copy(self._device_view(), src)
