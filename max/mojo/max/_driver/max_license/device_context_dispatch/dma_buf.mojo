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
"""Linux dma-buf export of a `DeviceBuffer`."""

from std.ffi import c_int, external_call

from max._driver.max_license.hal.extensions.dmabuf_export import (
    RawPluginDmabufExport,
)
from max._driver.max_license.hal.extensions.traits import try_extension
from max._driver.max_license.hal.plugins import M_driver_memory_view
from max._driver.max_license.hal.status import STATUS_UNSUPPORTED
from max.gpu.host._driver_common import _checked
from max.gpu.host._driver_handles import _CString
from max.gpu.host.info import try_default_accelerator_succeeds

from .device_buffer import DeviceBuffer
from .device_context import DeviceContext, use_legacy_backend


def export_dma_buf(buf: DeviceBuffer[_]) raises -> Optional[c_int]:
    """Exports a buffer as a Linux dma-buf, for example to a NIC.

    Keep `buf` alive while an importer uses the dma-buf.

    Args:
        buf: A buffer that starts and ends on host page boundaries.

    Returns:
        A file descriptor that the caller must close, or `None` if the device
        cannot export dma-bufs.

    Raises:
        If the export fails. Some devices cannot export sub-buffers.
    """
    comptime guard case False = use_legacy_backend() else:
        comptime assert use_legacy_backend()  # TODO(MOCO-5393)
        var fd: c_int = -1
        _checked(
            external_call["AsyncRT_DeviceBuffer_exportDmaBuf", _CString[]](
                Pointer(to=fd), buf._impl._handle
            )
        )
        if fd < 0:
            return None
        return fd
    comptime assert not use_legacy_backend()  # TODO(MOCO-5393)

    comptime if try_default_accelerator_succeeds():
        # The buffer can be on the host CPU instead.
        if buf._impl._ctx.api() != DeviceContext[]._default_api():
            return None
        # `_ctx` has no extensions because its target is erased.
        var hal = DeviceContext[](try_cast_target=buf._impl._ctx).unwrap_hal()
        ref hal_ctx = hal._context[]
        comptime Ext = type_of(hal_ctx.extensions())
        comptime if Ext.has[RawPluginDmabufExport]():
            if case .some(group) = try_extension[RawPluginDmabufExport](
                hal_ctx.extensions()
            ):
                ref memory = buf._impl._inner[]._buffer._core
                try:
                    return group.export_dmabuf(
                        hal_ctx.raw_driver()[],
                        hal_ctx.handle(),
                        M_driver_memory_view(
                            memory._handle, 0, memory.byte_size
                        ),
                    )
                except e:
                    if e.status != STATUS_UNSUPPORTED:
                        raise Error(t"export_dma_buf: {e}")
    return None
