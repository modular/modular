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
"""Dma-buf export of device memory (`M_driver_dmabuf.h`)."""

from std.memory import MaybeUninit

from ..plugin import RawDriver, raise_on_error
from ..plugins import (
    ContextHandle,
    HALFunction,
    HALSymbolGroup,
    M_driver_memory_view,
    MemoryViewHandle,
    OutParam,
    PluginResultCode,
)
from ..status import HALError


struct RawPluginDmabufExport(HALSymbolGroup):
    """The `dmabuf_export` group of `M_driver_dmabuf.h` (CUDA, HIP)."""

    comptime manifest_group = "dmabuf_export"
    comptime manifest_required = False

    var memory_export_dmabuf: HALFunction[
        "M_driver_memory_export_dmabuf",
        def[
            span_origin: ImmOrigin
        ](
            context: ContextHandle,
            span: MemoryViewHandle[span_origin],
            out_fd: OutParam[Int32, _],
        ) thin abi("C") -> PluginResultCode,
    ]

    def export_dmabuf[
        context_origin: ImmOrigin, //
    ](
        self,
        driver: RawDriver,
        context: Pointer[ContextHandle.T, context_origin],
        span: M_driver_memory_view,
    ) raises HALError -> Int32:
        """Exports a span of device memory as a dma-buf.

        The dma-buf covers exactly `span`. Keep its memory allocated until
        every importer releases it.

        Parameters:
            context_origin: The origin of the context handle.

        Args:
            driver: The driver, for status messages.
            context: The context that owns the span's memory.
            span: The memory to export, page-aligned in address and size.

        Returns:
            The dma-buf's file descriptor, which the caller closes.

        Raises:
            `STATUS_UNSUPPORTED` if the device cannot export, or
            `STATUS_INVALID_ARG` for a span it cannot export exactly.
        """
        var fd = MaybeUninit[Int32]()
        raise_on_error(
            driver,
            self.memory_export_dmabuf.get()(
                rebind[ContextHandle](context),
                ImmPointer(to=span),
                OutParam[Int32](to=fd),
            ),
            "export a dma-buf",
        )
        return fd.unsafe_assume_init()
