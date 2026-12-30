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
"""Host bindings for qshmem (collective shared-memory) in Mojo.

Wraps the JIT-level qshmem host API from the QAIC SDK (`QAicJitQshmem.h`):
group-ID generation, per-PE communicator init (a blocking collective), and
collective symmetric allocation (DATA/SIGNAL/TCM). Buffers returned by
`qshmem_malloc` are attached to command buffers with the existing
`qaic_push_jit_buffer_descriptor`, read and written with `qshmem_copy`, and
released with `qshmem_free`.

Required lifecycle (mirrors the vendor header):

1. One participant calls `qshmem_get_unique_id` and distributes the ID to
   every PE out-of-band.
2. Every PE calls `qshmem_comm_init_rank` with the same ID and `n_pes`, and a
   distinct `pe`.
3. Every PE calls `qshmem_malloc` in the same order, with matching `kind` and
   `size`.
4. The application attaches the returned buffers to its command buffers and
   dispatches kernels that use the device-side qshmem API (see
   `qaic_max.qshmem_device`).
5. The application releases every qshmem buffer, then calls
   `qshmem_finalize`.

The bindings call into the `AsyncRT_DeviceContext_qaic_qshmem*` C symbols
exported by the Dragonfly plugin shared library. Under DC-compat they call the dragonfly
plugin's qshmem extension instead. A communicator lives on its rank's plugin
context, and a buffer is plugin memory named by its device address.
"""

from std.ffi import _Global
from std.os import getenv
from std.sys.info import CompilationTarget

from max._driver.max_license.hal.extensions.traits import extension

from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host import (
    _CString,
    _checked,
    _DeviceContextPtr,
)
from .qaic import (
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
    QAicBuf,
    QAicDevice,
    _hal_buffer_length,
    qaic_copy_jit_buffer,
    qaic_get_jit_device,
    qaic_release_jit_buffer,
)
from qaic_sdk.host.qaic_runtime_types import (
    QSHMEM_ALLOC_DATA,
    QSHMEM_ALLOC_SIGNAL,
    QSHMEM_ALLOC_TCM,
    QSHMEM_UNIQUE_ID_BYTES,
    QAicQshmemComm,
    QAicQshmemUniqueId,
)
from qaic_max._qaic_dynload import _get_qaic_function
from qaic_max.hal.extensions import (
    DragonflyQshmem,
)
from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)


def _extension[
    target: CompilationTarget, //
](ctx: DeviceContext[target]) raises -> DragonflyQshmem:
    var hal = ctx.unwrap_hal()
    comptime Ext = type_of(hal._context[].extensions())
    comptime if Ext.has[DragonflyQshmem]():
        return extension[DragonflyQshmem](hal._context[].extensions())
    else:
        raise Error("qshmem needs the dragonfly HAL plugin")


# ===-----------------------------------------------------------------------===#
# Communicator lifecycle
# ===-----------------------------------------------------------------------===#


def qshmem_available(ctx: DeviceContext) raises -> Bool:
    """Whether the loaded runtime library carries the qshmem entry points.

    The stock SDK exports none of them; only qshmem-enabled overlay builds
    do. Collective routing consults this once per call to pick qshmem or
    QCCL — the answer is fixed for the process lifetime, so every rank
    agrees.

    Args:
        ctx: A DeviceContext of this process.

    Returns:
        True when the qshmem host API is callable in this process.
    """
    comptime if HAL_DEVICE_CONTEXT:
        var hal = ctx.unwrap_hal()
        return _extension(ctx).available(
            hal._context[]._core[]._raw[], hal._context[]._core[]._handle
        )
    else:
        return (
            _get_qaic_function[
                "AsyncRT_DeviceContext_qaic_qshmemAvailable",
                def() thin -> Int32,
            ]()()
            != 0
        )


def _qshmem_opted_out_once() -> Bool:
    return getenv("QAIC_ENABLE_QSHMEM") == "0"


# Read once, so every rank picks the same collectives.
comptime _QSHMEM_OPTED_OUT = _Global[
    "DRAGONFLY_QSHMEM_OPTED_OUT", _qshmem_opted_out_once
]


def qshmem_enabled(ctx: DeviceContext) raises -> Bool:
    """Whether collectives should route through qshmem in this process.

    On whenever the loaded library carries qshmem (`qshmem_available`),
    unless `QAIC_ENABLE_QSHMEM=0` forces QCCL.

    The answer is fixed for the process lifetime, so every rank agrees; the
    two stacks must not mix within one process.

    Args:
        ctx: A DeviceContext of this process.

    Returns:
        True when collectives should use qshmem rather than QCCL.
    """
    comptime if HAL_DEVICE_CONTEXT:
        if _QSHMEM_OPTED_OUT.get_or_create_ptr()[]:
            return False
        return qshmem_available(ctx)
    return (
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qshmemEnabled",
            def() thin -> Int32,
        ]()()
        != 0
    )


def qshmem_get_unique_id(ctx: DeviceContext) raises -> QAicQshmemUniqueId:
    """Generates a fresh qshmem group ID for communicator initialization.

    One PE calls this once per group and sends the ID to the other PEs
    before any of them calls `qshmem_comm_init_rank`. Each PE of a group
    must use the same ID.

    Args:
        ctx: A DeviceContext of this process.

    Returns:
        A populated `QAicQshmemUniqueId`.

    Raises:
        If the SDK call fails.
    """
    comptime if HAL_DEVICE_CONTEXT:
        var hal_id = QAicQshmemUniqueId(
            Array[UInt8, QSHMEM_UNIQUE_ID_BYTES](fill=0)
        )
        var hal = ctx.unwrap_hal()
        _extension(ctx).unique_id(
            hal._context[]._core[]._raw[],
            hal._context[]._core[]._handle,
            hal_id.data.ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        return hal_id^
    var result = QAicQshmemUniqueId(
        Array[UInt8, QSHMEM_UNIQUE_ID_BYTES](fill=0)
    )
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qshmemGetUniqueId",
            def(Pointer[QAicQshmemUniqueId, MutAnyOrigin]) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
        )
    )
    return result^


@inline(.always)
def qshmem_comm_init_rank(
    ctx: DeviceContext,
    unique_id: QAicQshmemUniqueId,
    pe: UInt32,
    n_pes: UInt32,
) raises -> QAicQshmemComm:
    """Collectively create this PE's qshmem communicator.

    Blocking collective: it returns on no PE until all `n_pes` PEs have
    called it with the same `unique_id` and `n_pes`, each with its own
    `pe` in `[0, n_pes)`. The devices of the group must be able to reach
    each other's memory.

    Args:
        ctx: The DeviceContext of this PE's device.
        unique_id: Shared group ID from `qshmem_get_unique_id`.
        pe: This PE's zero-based index in `[0, n_pes)`.
        n_pes: Total number of PEs in the group.

    Returns:
        A handle to the initialized communicator.

    Raises:
        If group formation fails or times out.
    """
    comptime if HAL_DEVICE_CONTEXT:
        var hal = ctx.unwrap_hal()
        var comm = _extension(ctx).comm_init(
            hal._context[]._core[]._raw[],
            hal._context[]._core[]._handle,
            unique_id.data.ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            Int(pe),
            Int(n_pes),
        )
        return QAicQshmemComm(unsafe_from_address=Int(comm))
    else:
        return _legacy_comm_init_rank(ctx, unique_id, pe, n_pes)


def _legacy_comm_init_rank(
    ctx: DeviceContext,
    unique_id: QAicQshmemUniqueId,
    pe: UInt32,
    n_pes: UInt32,
) raises -> QAicQshmemComm:
    var jit_device = qaic_get_jit_device(ctx)
    var result = Optional[QAicQshmemComm]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qshmemCommInitRank",
            def(
                Pointer[Optional[QAicQshmemComm], MutAnyOrigin],
                Pointer[QAicQshmemUniqueId, ImmAnyOrigin],
                QAicDevice,
                UInt32,
                UInt32,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            Pointer(to=unique_id).as_unsafe_any_origin(),
            jit_device,
            pe,
            n_pes,
        )
    )
    return result.unsafe_value()


@inline(.always)
def qshmem_finalize(ctx: DeviceContext, comm: QAicQshmemComm) raises:
    """Finalizes one PE's qshmem communicator.

    First release every buffer allocated from `comm` with `qshmem_free`, and
    destroy each command buffer that points into qshmem memory. A peer that
    waits in a collective when this runs can see that collective fail.

    Under DC-compat, finalizing frees the buffers still allocated from `comm`.

    Args:
        ctx: The DeviceContext `comm` was created on.
        comm: Communicator to finalize.

    Raises:
        If finalization fails, e.g. because owned buffers are still live.
    """
    comptime if HAL_DEVICE_CONTEXT:
        var hal = ctx.unwrap_hal()
        _extension(ctx).finalize(
            hal._context[]._core[]._raw[], comm.unsafe_bitcast[NoneType]()
        )
    else:
        _checked(
            _get_qaic_function[
                "AsyncRT_DeviceContext_qaic_qshmemFinalize",
                def(QAicQshmemComm) thin -> _CString[],
            ]()(
                comm,
            )
        )


# ===-----------------------------------------------------------------------===#
# Collective allocation
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshmem_malloc(
    ctx: DeviceContext,
    comm: QAicQshmemComm,
    pe: UInt32,
    size: UInt64,
    kind: UInt32,
) raises -> QAicBuf:
    """Collectively allocate one symmetric qshmem region.

    Every PE of the group makes the same allocations, in the same order,
    with the same `kind` and `size`. Each PE gets its own buffer, and an
    offset names the same place in every PE's buffer. A kernel can use a
    region only after `qaic_push_jit_buffer_descriptor` adds it to the
    command buffer of that PE; device calls fail on other pointers. Free
    the buffer with `qshmem_free`.

    Args:
        ctx: The DeviceContext.
        comm: Communicator created for this PE via `qshmem_comm_init_rank`.
        pe: Same PE passed to communicator initialization.
        size: Size in bytes. The runtime decides which sizes each `kind`
            accepts and raises on others.
        kind: `QSHMEM_ALLOC_DATA`, `QSHMEM_ALLOC_SIGNAL`, or
            `QSHMEM_ALLOC_TCM`.

    Note:
        A `QSHMEM_ALLOC_TCM` region is the device's TCM, not a separate
        buffer, so other TCM users see the same memory. Of the device
        operations in `qshmem_device.mojo`, only get, signal and wait are
        tested.

    Returns:
        A qshmem-owned buffer handle, usable like any other `QAicBuf`.

    Raises:
        If the allocation is invalid or mismatched across the group.
    """
    comptime if HAL_DEVICE_CONTEXT:
        # Frees only the handle and names the buffer by its address. The
        # plugin keeps the buffer until `qshmem_free` or finalize.
        var hal = ctx.unwrap_hal()
        ref context = hal._context[]
        ref raw = context._core[]._raw[]
        var mem = _extension(ctx).malloc(
            raw, comm.unsafe_bitcast[NoneType](), size, kind
        )
        try:
            return QAicBuf(
                unsafe_from_address=Int(
                    raw.unwrap_memory(context._core[]._handle, mem)
                )
            )
        finally:
            raw.free_sync(context._core[]._handle, mem)
    else:
        return _legacy_malloc(ctx, comm, pe, size, kind)


def _legacy_malloc(
    ctx: DeviceContext,
    comm: QAicQshmemComm,
    pe: UInt32,
    size: UInt64,
    kind: UInt32,
) raises -> QAicBuf:
    var jit_device = qaic_get_jit_device(ctx)
    var result = Optional[QAicBuf]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qshmemMalloc",
            def(
                Pointer[Optional[QAicBuf], MutAnyOrigin],
                _DeviceContextPtr[mut=True],
                QAicQshmemComm,
                QAicDevice,
                UInt32,
                UInt64,
                UInt32,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            ctx._handle_ptr(),
            comm,
            jit_device,
            pe,
            size,
            kind,
        )
    )
    return result.unsafe_value()


def qshmem_copy(
    ctx: DeviceContext,
    buffer: QAicBuf,
    data: MutPointer[UInt8, _],
    size: UInt64,
    direction: UInt32,
    offset: UInt64 = 0,
) raises:
    """Copies between host memory and a qshmem buffer.

    The copy lands before this returns. Under DC-compat it is an ordinary
    device copy, ordered after the queued work that uses the buffer.

    Args:
        ctx: The DeviceContext the buffer was allocated on.
        buffer: A buffer from `qshmem_malloc`.
        data: The host source for `QAIC_COPY_TO_DEVICE`, or the host
            destination for `QAIC_COPY_FROM_DEVICE`.
        size: Number of bytes to copy.
        direction: `QAIC_COPY_TO_DEVICE` or `QAIC_COPY_FROM_DEVICE`.
        offset: Byte offset into the buffer.

    Raises:
        If the copy fails.
    """
    comptime if HAL_DEVICE_CONTEXT:
        if (
            direction != QAIC_COPY_TO_DEVICE
            and direction != QAIC_COPY_FROM_DEVICE
        ):
            raise Error("qshmem_copy: copies only to or from the device")
        if size == 0:
            return
        # Checks the range here in order to raise where the buffer constructor
        # would abort.
        var available = _hal_buffer_length(ctx, UInt64(Int(buffer)))
        if offset + size > available:
            raise Error(
                "qshmem_copy: ",
                size,
                " bytes at offset ",
                offset,
                " run past the ",
                available,
                "-byte buffer",
            )
        var device = DeviceBuffer[DType.uint8](
            ctx,
            Pointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(buffer) + Int(offset)
            ),
            Int(size),
            owning=False,
        )
        if direction == QAIC_COPY_TO_DEVICE:
            ctx.enqueue_copy(device, data)
        else:
            ctx.enqueue_copy(data, device)
        ctx.synchronize()
    else:
        qaic_copy_jit_buffer(buffer, data, size, direction, offset)


def qshmem_free(ctx: DeviceContext, buffer: QAicBuf) raises:
    """Releases a buffer from `qshmem_malloc`.

    Args:
        ctx: The DeviceContext the buffer was allocated on.
        buffer: The buffer to release.

    Raises:
        If the release fails.
    """
    comptime if HAL_DEVICE_CONTEXT:
        var address = UInt64(Int(buffer))
        ref context = ctx.unwrap_hal()._context[]
        ref raw = context._core[]._raw[]
        var mem = raw.wrap_memory(
            context._core[]._handle,
            address,
            _hal_buffer_length(ctx, address),
            True,
        )
        raw.free_sync(context._core[]._handle, mem)
    else:
        qaic_release_jit_buffer(ctx, buffer)
