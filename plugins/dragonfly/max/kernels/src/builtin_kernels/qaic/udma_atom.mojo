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
"""The QAIC uDMA submit as a `layout.atoms` transfer atom.

`UDmaCopy` is one linear uDMA descriptor: the issuing thread copies a
contiguous run of bytes between DDR and VTCM. Descriptors complete out of
order unless one is an ordering point, which completes only after every
descriptor the thread submitted before it. The queue has no standalone
seal: a descriptor that asks for a handle seals, and `qshim_udma_wait`
waits on that handle. `hexagon_dm_wait` waits for all of the thread's
descriptors.

A copy of several descriptors issues every one but the last plain, and the
last through `UDmaCopy.sealing[ordered=True]()`, so its handle covers the
whole copy: `layout.tileops.copy_sealed`.
"""

from std.memory import AddressSpace
from std.sys import size_of

from layout import ImmTileTensor, MutTileTensor
from layout.atoms import (
    Counted,
    CounterWaitAtom,
    Handled,
    HandleValue,
    HandleWaitAtom,
    HasCount,
    HasHandles,
    SealingTransferAtom,
    SealsOnLastIssue,
    run_map,
)
from layout.tensor_engine import DefaultEngine, TensorEngine
from layout.layout import TensorLayout
from qaic_max.dma import DMAOps, UINT16_MAX_U32
from qaic_max.qshim import hexagon_dm_wait, qshim_udma_wait


struct UDmaHandle(HandleValue):
    """A sealing descriptor's handle. It is not `Deinitable`: `UDmaWait`
    consumes it, or `release` hands the raw handle to a caller that owns
    the wait, such as Moka."""

    var raw: UInt32
    """The handle `qshim_linear_udma_submit` returned."""

    @always_inline
    def __init__(out self, raw: UInt32):
        """Wraps a raw handle.

        Args:
            raw: The handle the submit returned.
        """
        self.raw = raw

    @always_inline
    def release(deinit self) -> UInt32:
        """Returns the raw handle; the caller must wait on it.

        Returns:
            The handle, for `qshim_udma_wait`.
        """
        return self.raw


@fieldwise_init
struct UDmaWait(HandleWaitAtom):
    """`qshim_udma_wait` on one handle."""

    comptime Handle = UDmaHandle
    """The handle the wait consumes."""

    @always_inline
    def __call__(self, var handle: UDmaHandle):
        """Blocks until the descriptors the handle covers complete.

        Args:
            handle: The handle.
        """
        _ = qshim_udma_wait(handle^.release())


@fieldwise_init
struct UDmaWaitAll(CounterWaitAtom):
    """`hexagon_dm_wait`: waits for all of this thread's descriptors."""

    comptime max_pending = 0
    """The wait covers every descriptor."""

    @always_inline
    def __call__[pending: Int = 0](self):
        """Blocks until all of this thread's descriptors complete.

        Parameters:
            pending: Must be 0.
        """
        comptime assert pending == 0, "hexagon_dm_wait waits for all"
        _ = hexagon_dm_wait()


struct UDmaHandles(Handled):
    """A sealing descriptor's handle, waited with `qshim_udma_wait`."""

    comptime Wait = UDmaWait
    """The wait."""


struct UDmaCount(Counted):
    """Every descriptor of the thread, waited with `hexagon_dm_wait`."""

    comptime Wait = UDmaWaitAll
    """The wait."""


struct UDmaEngine(HasCount, HasHandles):
    """The uDMA queue. Descriptors complete out of order unless one is an
    ordering point."""

    comptime in_order = False
    """Descriptors may complete in any order."""

    comptime Count = UDmaCount
    """Waits for all of the thread's descriptors."""

    comptime Handles = UDmaHandles
    """Waits for what a sealing descriptor's handle covers."""


@always_inline
def _submit[
    bytes: Int,
    T: DType,
    LD: TensorLayout,
    ED: TensorEngine,
    LS: TensorLayout,
    ES: TensorEngine,
](
    thread: UInt32,
    dst: MutTileTensor[T, LD, Engine=ED, ...],
    src: ImmTileTensor[T, LS, Engine=ES, ...],
    handle: Bool,
    ordered: Bool,
) -> UInt32:
    comptime assert bytes <= Int(
        UINT16_MAX_U32
    ), "UDmaCopy: one linear descriptor copies at most 65535 bytes"
    comptime assert (
        bytes % size_of[T]() == 0
    ), "UDmaCopy: bytes is not a whole number of elements"
    return DMAOps.submit_linear(
        thread,
        src.unsafe_ptr()
        .unsafe_bitcast[UInt8]()
        .unsafe_address_space_cast[AddressSpace.generic](),
        UInt32(bytes),
        dst.unsafe_ptr()
        .unsafe_bitcast[UInt8]()
        .unsafe_address_space_cast[AddressSpace.generic](),
        handle,
        UInt32(1) if ordered else UInt32(0),
    )


@fieldwise_init
struct UDmaCopy[dt: DType, bytes: Int](SealsOnLastIssue):
    """One linear uDMA descriptor of `bytes` contiguous bytes, with no
    handle and no ordering.

    Parameters:
        dt: The element type.
        bytes: The bytes the descriptor copies, at most 65535.
    """

    comptime shape_values = ParameterList.Of[
        Self.bytes // size_of[Self.dt]()
    ]().values
    """One issue moves a run of `bytes` bytes of elements."""
    comptime AsyncEngine = UDmaEngine
    """The uDMA queue."""
    comptime Sealing[ordered: Bool] = UDmaCopySealed[
        Self.dt, Self.bytes, ordered
    ]
    """The descriptor that asks for a handle."""
    comptime dtype = Self.dt
    """The element type the instruction moves."""
    comptime SrcEngine = DefaultEngine[element_width=1]
    """The engine of the memory the instruction reads."""
    comptime DstEngine = DefaultEngine[element_width=1]
    """The engine of the memory the instruction writes."""
    comptime src_map = run_map(
        Self.bytes // size_of[Self.dt](), size_of[Self.dt]()
    )
    """Where each index reads the source."""
    comptime dst_map = run_map(
        Self.bytes // size_of[Self.dt](), size_of[Self.dt]()
    )
    """Where each index writes the destination."""

    var thread: UInt32
    """The issuing thread."""

    @always_inline
    def sealing[
        ordered: Bool
    ](self) -> UDmaCopySealed[Self.dt, Self.bytes, ordered]:
        """Returns the descriptor that asks for a handle.

        Parameters:
            ordered: Whether the descriptor is an ordering point, so its
                handle covers this thread's earlier descriptors too.

        Returns:
            The sealing descriptor.
        """
        return {self.thread}

    @always_inline
    def __call__[
        T: DType,
        LD: TensorLayout,
        ED: TensorEngine,
        LS: TensorLayout,
        ES: TensorEngine,
    ](
        self,
        dst: MutTileTensor[T, LD, Engine=ED, ...],
        src: ImmTileTensor[T, LS, Engine=ES, ...],
    ):
        """Submits the descriptor.

        Parameters:
            T: The operands' element type.
            LD: The destination view's layout.
            ED: The destination view's engine.
            LS: The source view's layout.
            ES: The source view's engine.

        Args:
            dst: The memory written, from the run's first element.
            src: The memory read, from the run's first element.
        """
        comptime assert T == Self.dt, "UDmaCopy: operand dtype"
        _ = _submit[Self.bytes](self.thread, dst, src, False, False)


@fieldwise_init
struct UDmaCopySealed[dt: DType, bytes: Int, ordered: Bool](
    SealingTransferAtom
):
    """A `UDmaCopy` descriptor that asks for a handle.

    Parameters:
        dt: The element type.
        bytes: The bytes the descriptor copies, at most 65535.
        ordered: Whether the descriptor is an ordering point.
    """

    comptime Token = UDmaHandle
    """The descriptor's handle."""

    var thread: UInt32
    """The issuing thread."""

    @always_inline
    def __call__[
        T: DType,
        LD: TensorLayout,
        ED: TensorEngine,
        LS: TensorLayout,
        ES: TensorEngine,
    ](
        self,
        dst: MutTileTensor[T, LD, Engine=ED, ...],
        src: ImmTileTensor[T, LS, Engine=ES, ...],
    ) -> UDmaHandle:
        """Submits the descriptor and returns its handle.

        Parameters:
            T: The operands' element type.
            LD: The destination view's layout.
            ED: The destination view's engine.
            LS: The source view's layout.
            ES: The source view's engine.

        Args:
            dst: The memory written, from the run's first element.
            src: The memory read, from the run's first element.

        Returns:
            The handle, which covers this descriptor and, when `ordered`,
            the thread's earlier ones.
        """
        comptime assert T == Self.dt, "UDmaCopySealed: operand dtype"
        return UDmaHandle(
            _submit[Self.bytes](self.thread, dst, src, True, Self.ordered)
        )
