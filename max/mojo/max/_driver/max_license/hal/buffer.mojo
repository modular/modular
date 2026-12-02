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
"""HAL Buffer — device allocations and non-owning views into them."""

from std.sys.info import CompilationTarget
from .plugin import M_driver_memory_view, MemoryHandle
from max._plugin import MaxPluginForTarget
from .context import Context
from .kernel_args import DeviceMemoryHandle
from .status import STATUS_INVALID_ARG, HALError

from std.memory import ArcPointer, Pointer


struct BufferView(Copyable, DeviceMemoryHandle, Movable):
    """A non-owning view over a (sub-range of a) device allocation."""

    var _view: M_driver_memory_view
    var _context_handle: Int
    """The handle of the context the viewed allocation belongs to."""

    def __init__(
        out self,
        handle: MemoryHandle,
        byte_offset: UInt64,
        byte_size: UInt64,
        *,
        context_handle: Int,
    ):
        self._view = M_driver_memory_view(handle, byte_offset, byte_size)
        self._context_handle = context_handle

    def byte_offset(self) -> UInt64:
        return self._view.offset

    def byte_size(self) -> UInt64:
        return self._view.size

    def memory_view[
        context_target: CompilationTarget
    ](
        self, context: Context[context_target]
    ) raises HALError -> M_driver_memory_view:
        """Returns the allocation and byte range this view covers.

        Parameters:
            context_target: The device the launch runs on.

        Args:
            context: The context of the queue the launch runs on, which must
                be the context the viewed allocation belongs to.

        Returns:
            This view's memory handle, offset and size.

        Raises:
            If the viewed allocation belongs to another context.
        """
        if self._context_handle != Int(context._core[]._handle):
            raise HALError(
                STATUS_INVALID_ARG,
                message=(
                    "a kernel argument's buffer view belongs to another context"
                    " than the launch's queue"
                ),
            )
        return self._view.copy()


@fieldwise_init
struct _BufferCore(Movable):
    """The state of a `Buffer` that does not depend on a static
    `CompilationTarget`."""

    var _handle: MemoryHandle
    var byte_size: UInt64
    var is_host_pinned: Bool


@fieldwise_init
struct Buffer[target: CompilationTarget](DeviceMemoryHandle, Movable):
    """A memory allocation tied to the context it was allocated from.

    Tracks the allocation handle, its byte size, its residency, and a strong
    reference to the owning `Context`.

    Holding the context `ArcPointer` keeps the context (and its driver) alive
    for the buffer's lifetime, and lets transport-dispatching APIs such as
    `copy` recover the buffer's residency (via the context's device) and
    obtain a queue for synchronous transfers.

    Parameters:
        target: The compilation target whose memory this buffer lives on.
    """

    # ===-------------------------------------------------------------------===#
    # Comptime members
    # ===-------------------------------------------------------------------===#

    comptime MaxPlugin = MaxPluginForTarget[Self.target]

    comptime HALExtensions = Self.MaxPlugin.HalHooks.extensions

    comptime Unknown = Buffer[CompilationTarget._unknown()]
    """`Buffer` type whose static target is erased."""

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    # TODO(Sawyer): decide Buffer ownership. Currently leaks unless the user
    # calls `Context.free_sync`; `_context` is carried for residency only, not
    # to drive an auto-freeing destructor. Either give Buffer a destructor or
    # document it as a non-owning view and remove `Movable`.
    var _core: _BufferCore
    var _context: Context[Self.target]

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    def into_unknown_target(deinit self) -> Self.Unknown:
        """Returns this buffer with its static target erased.

        Returns:
            This buffer, with an unknown target.
        """
        return Self.Unknown(
            _core=self._core^, _context=self._context.into_unknown_target()
        )

    def extensions(
        imm self,
    ) -> ref[
        ImmOrigin(origin_of(self._context[]._extensions))
    ] Self.HALExtensions:
        """Returns a ref to the HAL extension carrier object that
        lives on the `Device` this is peripherally derived from.

        Returns:
            An immutable ref to the extension carrier.
        """

        return self._context[].extensions()

    def view(self) -> BufferView:
        """Returns a view over the whole allocation."""
        return BufferView(
            self._core._handle,
            0,
            self._core.byte_size,
            context_handle=Int(self._context[]._core[]._handle),
        )

    def view(self, *, byte_offset: UInt64, byte_size: UInt64) -> BufferView:
        """Returns a view over a sub-range of the allocation."""
        debug_assert(
            byte_offset + byte_size <= self._core.byte_size,
            "BufferView range exceeds Buffer bounds",
        )
        return BufferView(
            self._core._handle,
            byte_offset,
            byte_size,
            context_handle=Int(self._context[]._core[]._handle),
        )

    def _device_id(self) -> Int64:
        """Returns the runtime id of the device this buffer resides on."""
        return self._context[]._core[]._device[].id

    def memory_view[
        context_target: CompilationTarget
    ](
        self, context: Context[context_target]
    ) raises HALError -> M_driver_memory_view:
        """Returns a view over the whole allocation.

        Parameters:
            context_target: The device the launch runs on.

        Args:
            context: The context of the queue the launch runs on, which must
                be the context this buffer was allocated from.

        Returns:
            This allocation's memory handle, offset 0 and byte size.

        Raises:
            If this buffer belongs to another context.
        """
        return self.view().memory_view(context)
