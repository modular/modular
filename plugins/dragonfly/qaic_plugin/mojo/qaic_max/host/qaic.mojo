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
"""QAIC (Qualcomm AI) device accessor functions for Mojo.

This module provides low-level access to QAIC JIT API for direct control
of Qualcomm AI accelerators.
"""

from std.ffi import c_char
from std.sys import size_of
from std.sys.info import CompilationTarget

from max.gpu.host import (
    DeviceContext,
    DeviceBuffer,
    DeviceFunction,
    LaunchAttribute,
)
from max.gpu.host._legacy.dim import Dim
from max.gpu.host import (
    _CString,
    _checked,
    _DeviceContextPtr,
    _DeviceFunctionPtr,
)
from qaic_max._qaic_dynload import _get_qaic_function
from qaic_max.mapping import DeferredBuffer
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max._driver.max_license.device_context_dispatch.device_function import (
    _check_exec_config_launch_support,
)
from qaic_max.hal.execution_config import (
    ExecutionConfigForTarget,
)
from max._driver.max_license.hal.extensions.traits import extension
from max._driver.max_license.hal.kernel_args import UntypedKernelArgsSpan
from qaic_max.hal.launch import (
    QAicBuf,
    QAicBufferDescriptor,
    Slot,
    default_core_count,
    dragonfly_execute,
)
from qaic_max.hal.extensions import (
    DragonflyArgKind,
    DragonflyDevice,
    DragonflyLaunch,
)
from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)

from qaic_max.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    _NpuWrappedKernelType,
    _is_npu_target,
    compile_info_npu,
    is_aic200,
    looks_like_dma_pointer,
)
from qaic_max._qaic_target_info import default_qaic_gpu_info
from qaic_sdk.host.qaic_api_jit import (
    QAIC_DEV_BUF_ADDR_MODE_HSV32,
    QAIC_DEV_BUF_ADDR_MODE_HSV39,
    QAIC_DEV_BUF_AUTO_MAP,
    QAIC_DEV_BUF_DEFERRED_MAP,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAIC_DEV_BUF_RESIDENT_KEEP,
    QAicJitScalarArg,
)
from qaic_sdk.host.qaic_runtime_types import (
    QAIC_BUFFER_TYPE_DEV_DDR,
    QAIC_BUFFER_TYPE_DEV_TCM,
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
    QAIC_DEV_ATTR_DDR_MAX_BW_KBPS,
    QAIC_DEV_ATTR_FREE_DDR_KB,
    QAIC_DEV_ATTR_HMX_THREAD_ID,
    QAIC_DEV_ATTR_NSP_ARCH,
    QAIC_DEV_ATTR_NSP_THREADS,
    QAIC_DEV_ATTR_NSP_VA_SPACE_KB,
    QAIC_DEV_ATTR_THREAD_BITMAP,
    QAIC_DEV_ATTR_TOTAL_DDR_KB,
    QAIC_DEV_ATTR_UDMA_MAX_BW_KBPS,
    QAIC_DEV_BUF_IO_RW,
    QAicCommandBuffer,
    QAicComputeUnitBitMap,
    QAicContext,
    QAicDescriptorIndex,
    QAicDevice,
    QAicJitFunction,
    QAicStream,
    QAicThreadBitmap,
)

comptime _LEGACY_ONLY = (
    "the JIT device, JIT buffers and JIT functions exist only under the legacy"
    " DeviceContext; under the HAL DeviceContext use DeviceBuffers and"
    " qaic_launch"
)


@inline(.always)
def _require_legacy_device_context():
    """Fails compilation under the HAL DeviceContext, keeping callers live."""
    comptime assert not HAL_DEVICE_CONTEXT, _LEGACY_ONLY


@inline(.always)
def qaic_context(ctx: DeviceContext) raises -> QAicContext:
    """Gets the underlying QAIC context from an abstract DeviceContext.

    Args:
        ctx: The DeviceContext to get the QAIC context from.

    Returns:
        The underlying QAicContext handle.

    Raises:
        If the DeviceContext is not a QAIC context.
    """
    var result = Optional[QAicContext]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_context",
            def(
                Pointer[Optional[QAicContext], MutUnsafeAnyOrigin],
                _DeviceContextPtr[mut=True],
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            ctx._handle_ptr(),
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_get_jit_device(ctx: DeviceContext) raises -> QAicDevice:
    """Gets the internal JIT device from a QAIC DeviceContext.

    This function initializes the JIT device if not already created.
    The internal JIT device is used by `qaic_load_jit_function` and
    `qaic_execute_jit_function`. Use this device handle to allocate
    buffers that can be used with JIT kernel execution.

    Args:
        ctx: The DeviceContext to get the JIT device from.

    Returns:
        The internal JIT device handle.

    Raises:
        If the DeviceContext is not a QAIC context or JIT initialization fails.

    Example:
        ```mojo
        var ctx = DeviceContext.qaic(device_id=0)

        # Get the internal JIT device
        var jit_device = qaic_get_jit_device(ctx)

        # Allocate buffers on this device
        var buffer = qaic_allocate_jit_buffer(
            ctx, jit_device, QAIC_BUFFER_TYPE_DEV_DDR, ...
        )
        ```
    """
    _require_legacy_device_context()
    var result = Optional[QAicDevice]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_getJitDevice",
            def(
                Pointer[Optional[QAicDevice], MutUnsafeAnyOrigin],
                _DeviceContextPtr[mut=True],
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            ctx._handle_ptr(),
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_create_jit_device(
    qaic_ctx: QAicContext,
    num_compute_units: UInt32,
    ddr_mem_in_mb: UInt32,
    qid: UInt32,
    sys_timeout_ms: UInt32,
    var device_name: String,
) raises -> QAicDevice:
    """Creates a QAIC JIT device for kernel execution.

    Args:
        qaic_ctx: The QAicContext handle (from `qaic_context()`).
        num_compute_units: Number of compute units to allocate.
        ddr_mem_in_mb: Amount of DDR memory in MB.
        qid: Physical device ID.
        sys_timeout_ms: System timeout in milliseconds (0 for default).
        device_name: Name for the device.

    Returns:
        A handle to the created JIT device.

    Raises:
        If device creation fails.
    """
    var result = Optional[QAicDevice]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_createJitDevice",
            def(
                Pointer[Optional[QAicDevice], MutUnsafeAnyOrigin],
                QAicContext,
                UInt32,
                UInt32,
                UInt32,
                UInt32,
                Pointer[c_char, ImmUnsafeAnyOrigin],
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            qaic_ctx,
            num_compute_units,
            ddr_mem_in_mb,
            qid,
            sys_timeout_ms,
            device_name.as_c_string_span().ptr().as_unsafe_any_origin(),
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_release_jit_device(device: QAicDevice) raises:
    """Releases a QAIC JIT device.

    Args:
        device: The JIT device to release.

    Raises:
        If release fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_releaseJitDevice",
            def(QAicDevice) thin -> _CString[],
        ]()(
            device,
        )
    )


@inline(.always)
def qaic_get_jit_device_attribute(
    device: QAicDevice, attr: UInt32
) raises -> Int64:
    """Query a JIT device attribute.

    Args:
        device: The JIT device to query.
        attr: The attribute to query (see QAIC_DEV_ATTR_* constants).

    Returns:
        The attribute value.

    Raises:
        If the query fails.
    """
    _require_legacy_device_context()
    var result: Int64 = 0
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_getJitDeviceAttribute",
            def(
                Pointer[Int64, MutUnsafeAnyOrigin],
                QAicDevice,
                UInt32,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            device,
            attr,
        )
    )
    return result


def _dragonfly_device[
    target: CompilationTarget, //
](ctx: DeviceContext[target]) raises -> DragonflyDevice:
    var hal = ctx.unwrap_hal()
    comptime Ext = type_of(hal._context[].extensions())
    comptime if Ext.has[DragonflyDevice]():
        return extension[DragonflyDevice](hal._context[].extensions())
    else:
        raise Error("QAIC JIT device attributes need the dragonfly HAL plugin")


def qaic_get_jit_device_attribute(
    ctx: DeviceContext, attr: UInt32
) raises -> Int64:
    """Query an attribute of the JIT device a QAIC DeviceContext runs on.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        attr: The attribute to query (see QAIC_DEV_ATTR_* constants).

    Returns:
        The attribute value.

    Raises:
        If the query fails.
    """
    comptime if HAL_DEVICE_CONTEXT:
        var hal = ctx.unwrap_hal()
        return _dragonfly_device(ctx).attribute(
            hal._context[]._core[]._raw[], hal._context[]._core[]._handle, attr
        )
    else:
        return qaic_get_jit_device_attribute(qaic_get_jit_device(ctx), attr)


@inline(.always)
def qaic_create_jit_stream(device: QAicDevice) raises -> QAicStream:
    """Creates a QAIC JIT stream for command submission.

    Args:
        device: The JIT device to create the stream on.

    Returns:
        A handle to the created JIT stream.

    Raises:
        If stream creation fails.
    """
    var result = Optional[QAicStream]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_createJitStream",
            def(
                Pointer[Optional[QAicStream], MutUnsafeAnyOrigin],
                QAicDevice,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            device,
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_release_jit_stream(stream: QAicStream) raises:
    """Releases a QAIC JIT stream.

    Args:
        stream: The JIT stream to release.

    Raises:
        If release fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_releaseJitStream",
            def(QAicStream) thin -> _CString[],
        ]()(
            stream,
        )
    )


@inline(.always)
def qaic_get_jit_buffer(
    ctx: DeviceContext, ptr: Pointer[NoneType, MutUnsafeAnyOrigin]
) raises -> Tuple[QAicBuf, UInt64, UInt64]:
    """Gets a JIT buffer from a fake device pointer.
    Returns the JIT buffer and the offset at which the pointer was in the buffer.

    Under DC-compat the buffer is the device address of the root allocation
    holding `ptr`, the offset is `ptr`'s from there, and the size is where
    `ptr`'s own allocation ends. The plugin resolves the device address a
    launch descriptor names. Every view of one root names the same buffer,
    as views of one SDK buffer do on the legacy DeviceContext, so a launch
    can map several of them with one descriptor.
    """
    comptime if HAL_DEVICE_CONTEXT:
        var root, offset, remaining = _hal_buffer_location(
            ctx, UInt64(Int(ptr))
        )
        return (
            QAicBuf(unsafe_from_address=Int(root)),
            offset,
            offset + remaining,
        )
    var result = Optional[QAicBuf]()
    var offset = UInt64(0)
    var size = UInt64(0)
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_getJitBuffer",
            def(
                _DeviceContextPtr[mut=True],
                Pointer[NoneType, MutUnsafeAnyOrigin],
                Pointer[Optional[QAicBuf], MutUnsafeAnyOrigin],
                Pointer[UInt64, MutUnsafeAnyOrigin],
                Pointer[UInt64, MutUnsafeAnyOrigin],
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            ptr,
            Pointer(to=result).as_unsafe_any_origin(),
            Pointer(to=offset).as_unsafe_any_origin(),
            Pointer(to=size).as_unsafe_any_origin(),
        )
    )
    return Tuple(result.unsafe_value(), offset, size)


def qaic_async_host_copies() raises -> Bool:
    """Returns whether host copies are stream-ordered.

    They are by default; `QAIC_ASYNC_D2H=0` turns it off.
    """
    var enabled = False
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_asyncHostCopies",
            def(Pointer[Bool, MutUnsafeAnyOrigin]) thin -> _CString[],
        ]()(Pointer(to=enabled).as_unsafe_any_origin())
    )
    return enabled


def qaic_deferred[
    dtype: DType
](buf: DeviceBuffer[dtype]) -> DeferredBuffer[dtype]:
    """Passes a buffer to a kernel unmapped.

    The kernel parameter must be a `DeferredBuffer[dtype]`; the kernel maps
    the regions it touches with `DeferredBuffer.map` or `core_map`.

    Parameters:
        dtype: The element type of the buffer.

    Args:
        buf: The buffer to pass.

    Returns:
        The kernel argument covering all of `buf`.
    """
    return DeferredBuffer[dtype](
        unsafe_device_ptr=buf.unsafe_ptr(), count=len(buf)
    )


def qaic_split(
    buf: DeviceBuffer, numCores: Int
) raises -> List[QAicBufferDescriptor]:
    """Splits a buffer into one equal-sized chunk per core.

    Args:
        buf: The buffer to split.
        numCores: The number of cores, which is also the number of chunks.

    Returns:
        One descriptor per core: descriptor `i` covers chunk `i` of `buf`.

    Raises:
        If the buffer's size is not a multiple of `numCores`, or if `buf` has
        no underlying JIT buffer.
    """
    var l = List[QAicBufferDescriptor](capacity=numCores)

    # Get the underlying JIT buffer
    var qbuf, offset, size = qaic_get_jit_buffer(
        buf.context_unknown(),
        buf.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
        .as_unsafe_any_origin(),
    )

    if size % UInt64(numCores) != 0:
        raise Error(
            "qaic_split: buffer size (",
            size,
            ") is not evenly divisible by numCores (",
            numCores,
            ")",
        )

    var chunk = size / UInt64(numCores)
    for i in range(numCores):
        l.append(
            QAicBufferDescriptor(
                qbuf,
                offset + UInt64(i) * chunk,
                chunk,
                QAIC_DEV_BUF_RESIDENT_KEEP,
                QAIC_DEV_BUF_AUTO_MAP,
                QAIC_DEV_BUF_ADDR_MODE_HSV32,
            )
        )

    return l^


@inline(.always)
def qaic_allocate_jit_buffer(
    ctx: DeviceContext,
    device: QAicDevice,
    buf_type: UInt32,
    io_type: UInt32,
    size: UInt64,
    align: UInt32,
    compute_unit_bitmap: UInt64,
) raises -> QAicBuf:
    """Allocates a QAIC JIT buffer.

    Args:
        ctx: The DeviceContext.
        device: The JIT device to allocate on.
        buf_type: Buffer type (QAIC_BUFFER_TYPE_*).
        io_type: IO type (QAIC_DEV_BUF_IO_*).
        size: Size in bytes.
        align: Alignment in bytes.
        compute_unit_bitmap: Bitmap of compute units that can access buffer.

    Returns:
        A handle to the allocated buffer.

    Raises:
        If allocation fails or ctx is not a QAIC context.
    """
    _require_legacy_device_context()
    var result = Optional[QAicBuf]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_allocateJitBuffer",
            def(
                Pointer[Optional[QAicBuf], MutUnsafeAnyOrigin],
                _DeviceContextPtr[mut=True],
                QAicDevice,
                UInt32,
                UInt32,
                UInt64,
                UInt32,
                UInt64,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            ctx._handle_ptr(),
            device,
            buf_type,
            io_type,
            size,
            align,
            compute_unit_bitmap,
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_release_jit_buffer(ctx: DeviceContext, buffer: QAicBuf) raises:
    """Releases a QAIC JIT buffer.

    Args:
        ctx: The DeviceContext.
        buffer: The buffer to release.

    Raises:
        If release fails or ctx is not a QAIC context.
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_releaseJitBuffer",
            def(_DeviceContextPtr[mut=True], QAicBuf) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            buffer,
        )
    )


@inline(.always)
def qaic_create_jit_command_buffer(
    device: QAicDevice, compute_unit_bitmap: UInt64
) raises -> QAicCommandBuffer:
    """Creates a QAIC JIT command buffer for recording commands.

    Args:
        device: The JIT device to create the command buffer on.
        compute_unit_bitmap: Bitmap of compute units for execution.

    Returns:
        A handle to the created command buffer.

    Raises:
        If creation fails.
    """
    var result = Optional[QAicCommandBuffer]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_createJitCommandBuffer",
            def(
                Pointer[Optional[QAicCommandBuffer], MutUnsafeAnyOrigin],
                QAicDevice,
                UInt64,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            device,
            compute_unit_bitmap,
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_release_jit_command_buffer(cmd_buffer: QAicCommandBuffer) raises:
    """Releases a QAIC JIT command buffer.

    Args:
        cmd_buffer: The command buffer to release.

    Raises:
        If release fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_releaseJitCommandBuffer",
            def(QAicCommandBuffer) thin -> _CString[],
        ]()(
            cmd_buffer,
        )
    )


@inline(.always)
def qaic_begin_jit_command_buffer(cmd_buffer: QAicCommandBuffer) raises:
    """Begins recording commands into a QAIC JIT command buffer.

    Args:
        cmd_buffer: The command buffer to begin recording.

    Raises:
        If begin fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_beginJitCommandBuffer",
            def(QAicCommandBuffer) thin -> _CString[],
        ]()(
            cmd_buffer,
        )
    )


@inline(.always)
def qaic_end_jit_command_buffer(cmd_buffer: QAicCommandBuffer) raises:
    """Ends recording commands into a QAIC JIT command buffer.

    Args:
        cmd_buffer: The command buffer to end recording.

    Raises:
        If end fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_endJitCommandBuffer",
            def(QAicCommandBuffer) thin -> _CString[],
        ]()(
            cmd_buffer,
        )
    )


@inline(.always)
def qaic_push_jit_buffer_descriptor(
    cmd_buffer: QAicCommandBuffer,
    buffer: QAicBuf,
    offset: UInt64,
    length: UInt64,
    residency: UInt32,
    map_rule: UInt32 = QAIC_DEV_BUF_AUTO_MAP,
    addr_mode: UInt32 = QAIC_DEV_BUF_ADDR_MODE_HSV32,
) raises -> QAicDescriptorIndex:
    """Pushes a buffer descriptor into a recording command buffer.

    Returns the descriptor index used later when dispatching the recorded
    command buffer.
    """
    var result: QAicDescriptorIndex = 0
    var desc = QAicBufferDescriptor(
        buffer, offset, length, residency, map_rule, addr_mode
    )
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_pushJitBufferDescriptor",
            def(
                Pointer[QAicDescriptorIndex, MutUnsafeAnyOrigin],
                QAicCommandBuffer,
                Pointer[QAicBufferDescriptor, MutUnsafeAnyOrigin],
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            cmd_buffer,
            Pointer(to=desc).as_unsafe_any_origin(),
        )
    )
    return result


@inline(.always)
def qaic_push_jit_local_storage(
    cmd_buffer: QAicCommandBuffer,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    size: UInt32,
) raises -> QAicDescriptorIndex:
    """Pushes an inline local-storage blob into a recording command buffer."""
    var result: QAicDescriptorIndex = 0
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_pushJitLocalStorage",
            def(
                Pointer[QAicDescriptorIndex, MutUnsafeAnyOrigin],
                QAicCommandBuffer,
                Pointer[UInt8, MutUnsafeAnyOrigin],
                UInt32,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            cmd_buffer,
            data,
            size,
        )
    )
    return result


@inline(.always)
def qaic_dispatch_jit_command_buffer(
    cmd_buffer: QAicCommandBuffer,
    func: QAicJitFunction,
    arg_list: Pointer[QAicDescriptorIndex, MutUnsafeAnyOrigin],
    arg_count: UInt32,
    thread_mask: QAicThreadBitmap = 0,
) raises:
    """Dispatches a previously recorded command buffer using a loaded JIT function.

    The kernel executable and function name are derived from `func`, so Mojo
    tests can reuse the same handle returned by `qaic_load_jit_function`.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_dispatchJitCommandBuffer",
            def(
                QAicCommandBuffer,
                QAicJitFunction,
                Pointer[QAicDescriptorIndex, MutUnsafeAnyOrigin],
                UInt32,
                QAicThreadBitmap,
            ) thin -> _CString[],
        ]()(
            cmd_buffer,
            func,
            arg_list,
            arg_count,
            thread_mask,
        )
    )


@inline(.always)
def qaic_submit_and_wait_jit_command_buffers(
    stream: QAicStream,
    cmd_buffers: Pointer[QAicCommandBuffer, MutUnsafeAnyOrigin],
    num_cmd_buffers: UInt32,
) raises:
    """Submits one or more recorded command buffers and blocks for completion.

    This helper creates and waits on an internal completion semaphore so tests
    can focus on command-buffer semantics without manual semaphore plumbing.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_submitAndWaitJitCommandBuffers",
            def(
                QAicStream,
                Pointer[QAicCommandBuffer, MutUnsafeAnyOrigin],
                UInt32,
            ) thin -> _CString[],
        ]()(
            stream,
            cmd_buffers,
            num_cmd_buffers,
        )
    )


@inline(.always)
def qaic_load_jit_function(
    ctx: DeviceContext,
    var function_name: String,
    elf_data: Pointer[UInt8, ImmUnsafeAnyOrigin],
    elf_size: UInt64,
    var user_name: String = "",
) raises -> QAicJitFunction:
    """Loads a JIT function from an ELF binary (compiled from Mojo).

    This function loads a Hexagon ELF shared object (compiled using
    `compile_info[..., target=default_qaic_accelerator()]`) into the QAIC device
    for execution.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        function_name: The name of the function in the ELF binary.
        elf_data: Pointer to the ELF binary data.
        elf_size: Size of the ELF binary in bytes.
        user_name: The name provided by the user for debugging/profiling.

    Returns:
        A handle to the loaded JIT function.

    Raises:
        If loading fails or ctx is not a QAIC context.

    Example:
        ```mojo

        # Compile kernel to ELF
        var elf = compile_info[my_kernel, emission_kind=.object, target=default_qaic_accelerator()]()

        # Load into device
        var func = qaic_load_jit_function(
            ctx,
            "my_kernel",
            elf.asm.unsafe_ptr().unsafe_bitcast[UInt8](),
            elf.asm.byte_length(),
        )
        ```
    """
    _require_legacy_device_context()
    # An empty literal is a zero-length static with no terminator of its own,
    # so the C side would read whatever follows it in the binary as the name.
    if not user_name:
        user_name = String()
    var result = Optional[QAicJitFunction]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_loadJitFunction",
            def(
                Pointer[Optional[QAicJitFunction], MutUnsafeAnyOrigin],
                _DeviceContextPtr[mut=True],
                Pointer[c_char, ImmUnsafeAnyOrigin],
                Pointer[UInt8, ImmUnsafeAnyOrigin],
                UInt64,
                Pointer[c_char, ImmUnsafeAnyOrigin],
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            ctx._handle_ptr(),
            function_name.as_c_string_span().ptr().as_unsafe_any_origin(),
            elf_data,
            elf_size,
            user_name.as_c_string_span().ptr().as_unsafe_any_origin(),
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_execute_jit_function(
    ctx: DeviceContext,
    func: QAicJitFunction,
    buffers: Pointer[QAicBuf, MutUnsafeAnyOrigin],
    num_buffers: UInt32,
    num_cores: UInt32,
    thread_mask: UInt32,
) raises:
    """Executes a JIT function with the given buffer arguments.

    This function executes a Mojo-compiled kernel on the QAIC device
    using the JIT command buffer dispatch mechanism.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        func: The JIT function handle from qaic_load_jit_function.
        buffers: Array of JIT buffer handles (input/output buffers).
        num_buffers: Number of buffers in the array.
        num_cores: Number of NSP cores to use (0 launches nothing, max 64).
        thread_mask: Thread mask for HVX threads (0 launches nothing,
            0x1F = 5 threads).

    Raises:
        If execution fails or ctx is not a QAIC context.

    Example:
        ```mojo
        # Allocate buffers
        var input_buf = qaic_allocate_jit_buffer(ctx, device, ...)
        var output_buf = qaic_allocate_jit_buffer(ctx, device, ...)

        # Create buffer array
        var buffers = List[QAicBuf](input_buf, output_buf)

        # Execute kernel
        qaic_execute_jit_function(
            ctx, func,
            buffers.unsafe_ptr(),
            len(buffers),
            num_cores=1,
            thread_mask=0x1F,  # 5 HVX threads
        )
        ```
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_executeJitFunction",
            def(
                _DeviceContextPtr[mut=True],
                QAicJitFunction,
                Pointer[QAicBuf, MutUnsafeAnyOrigin],
                UInt32,
                UInt32,
                UInt32,
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            func,
            buffers,
            num_buffers,
            num_cores,
            thread_mask,
        )
    )


@inline(.always)
def qaic_execute_jit_function(
    ctx: DeviceContext,
    func: QAicJitFunction,
    per_core_descs: Pointer[QAicBufferDescriptor, MutUnsafeAnyOrigin],
    num_descs_per_core: UInt32,
    num_cores: UInt32,
    thread_mask: UInt32,
) raises:
    """Executes a JIT function with explicit per-core buffer descriptors.

    Each NSP core receives its own buffer view (offset + length) into a shared
    DDR allocation.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        func: The JIT function handle from qaic_load_jit_function.
        per_core_descs: Flat array of buffer descriptors with num_descs_per_core * num_cores entries.
        num_descs_per_core: Number of buffer arguments the kernel takes.
        num_cores: Number of NSP cores to dispatch (0 launches nothing).
        thread_mask: HVX thread mask (0 launches nothing, 0x01 = 1 thread,
            0x1F = 5 threads).
            0 defaults to 0x1F (all 5 threads).

    Raises:
        If dispatch fails or ctx is not a QAIC context.

    Example:
        ```mojo
        comptime GIG_SIZE = 1024 * 1024 * 1024
        comptime NUM_CORES = 8
        var a_buf = qaic_allocate_jit_buffer(
            ctx, device, QAIC_BUFFER_TYPE_DEV_DDR, QAIC_DEV_BUF_IO_RW,
            UInt64(NUM_CORES * GIG_SIZE), 128, 0xFFFFFFFFFFFFFFFF,
        )

        var b_buf = qaic_allocate_jit_buffer(
            ctx, device, QAIC_BUFFER_TYPE_DEV_DDR, QAIC_DEV_BUF_IO_RW,
            UInt64(GIG_SIZE), 128, 0xFFFFFFFFFFFFFFFF,
        )

        # Two descriptors per core: [a_desc, b_desc] * NUM_CORES. Buffer b
        # is the same for every core, so it is the fill value.
        var descs = List(
            length=NUM_CORES * 2,
            fill=QAicBufferDescriptor(
                b_buf,
                0,                              # offset
                UInt64(GIG_SIZE),               # length
                QAIC_DEV_BUF_RESIDENT_KEEP,     # residency
                QAIC_DEV_BUF_AUTO_MAP,          # map_rule
                QAIC_DEV_BUF_ADDR_MODE_HSV32,   # addr_mode
            ),
        )
        for c in range(NUM_CORES):
            # Buffer a is sliced to 1 GiB per core
            descs[c * 2 + 0] = QAicBufferDescriptor(
                a_buf,
                UInt64(c) * UInt64(GIG_SIZE),   # offset
                UInt64(GIG_SIZE),               # length
                QAIC_DEV_BUF_RESIDENT_KEEP,     # residency
                QAIC_DEV_BUF_AUTO_MAP,          # map_rule
                QAIC_DEV_BUF_ADDR_MODE_HSV32,   # addr_mode
            )
        qaic_execute_jit_function(
            ctx, func, descs.unsafe_ptr(), 2, NUM_CORES, 0x01
        )
        ```
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_executeJitFunctionPerCore",
            def(
                _DeviceContextPtr[mut=True],
                QAicJitFunction,
                Pointer[QAicBufferDescriptor, MutUnsafeAnyOrigin],
                UInt32,
                UInt32,
                UInt32,
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            func,
            per_core_descs,
            num_descs_per_core,
            num_cores,
            thread_mask,
        )
    )


def qaic_enqueue_jit_function_async(
    ctx: DeviceContext,
    func: QAicJitFunction,
    per_core_descs: Pointer[QAicBufferDescriptor, MutUnsafeAnyOrigin],
    num_descs_per_core: UInt32,
    num_cores: UInt32,
    thread_mask: UInt32,
) raises:
    """Asynchronous variant of the descriptor-based `qaic_execute_jit_function`.

    Records and submits the command buffers and returns without waiting —
    the same async path compute kernels take via `enqueue_function`.
    Completion is observed by the device queue's FIFO order (later
    submissions on the same context run after it) or an explicit
    `ctx.synchronize()`.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        func: The JIT function handle from qaic_load_jit_function.
        per_core_descs: Flat array of buffer descriptors with
            num_descs_per_core * num_cores entries.
        num_descs_per_core: Number of buffer arguments the kernel takes.
        num_cores: Number of NSP cores to dispatch (0 launches nothing).
        thread_mask: HVX thread mask (0 launches nothing, 0x01 = 1 thread,
            0x1F = 5 threads).

    Raises:
        If dispatch fails or ctx is not a QAIC context.
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_enqueueJitFunctionAsync",
            def(
                _DeviceContextPtr[mut=True],
                QAicJitFunction,
                Pointer[QAicBufferDescriptor, MutUnsafeAnyOrigin],
                UInt32,
                UInt32,
                UInt32,
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            func,
            per_core_descs,
            num_descs_per_core,
            num_cores,
            thread_mask,
        )
    )


def qaic_enqueue_jit_function_async(
    ctx: DeviceContext,
    func: QAicJitFunction,
    per_core_descs: Pointer[QAicBufferDescriptor, MutUnsafeAnyOrigin],
    scalar_args: Pointer[QAicJitScalarArg, MutUnsafeAnyOrigin],
    num_descs_per_core: UInt32,
    num_cores: UInt32,
    thread_mask: UInt32,
) raises:
    """`qaic_enqueue_jit_function_async` with inline scalar arguments.

    Pointer arguments and scalars share one index space, in kernel-signature
    order. `scalar_args` has `num_descs_per_core` entries; a slot whose `data`
    is non-zero is pushed as local storage and its descriptor is skipped, so
    the descriptor at that index is a placeholder.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        func: The JIT function handle from qaic_load_jit_function.
        per_core_descs: Flat array of buffer descriptors with
            num_descs_per_core * num_cores entries.
        scalar_args: One entry per kernel argument.
        num_descs_per_core: Number of arguments the kernel takes.
        num_cores: Number of NSP cores to dispatch (0 launches nothing).
        thread_mask: HVX thread mask (0 launches nothing, 0x01 = 1 thread,
            0x1F = 5 threads).

    Raises:
        If dispatch fails or ctx is not a QAIC context.
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_enqueueJitFunctionAsyncScalars",
            def(
                _DeviceContextPtr[mut=True],
                QAicJitFunction,
                Pointer[QAicBufferDescriptor, MutUnsafeAnyOrigin],
                Pointer[QAicJitScalarArg, MutUnsafeAnyOrigin],
                UInt32,
                UInt32,
                UInt32,
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            func,
            per_core_descs,
            scalar_args,
            num_descs_per_core,
            num_cores,
            thread_mask,
        )
    )


@inline(.always)
def qaic_release_jit_function(func: QAicJitFunction) raises:
    """Releases a JIT function.

    Args:
        func: The JIT function handle to release.

    Raises:
        If release fails.
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_releaseJitFunction",
            def(QAicJitFunction) thin -> _CString[],
        ]()(
            func,
        )
    )


@inline(.always)
def qaic_copy_jit_buffer(
    buffer: QAicBuf,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    size: UInt64,
    direction: UInt32,
    offset: UInt64 = 0,
) raises:
    """Copies data to/from a QAIC JIT buffer.

    This function copies data between host memory and a device buffer.
    Use QAIC_COPY_TO_DEVICE to copy host data to the device buffer,
    and QAIC_COPY_FROM_DEVICE to copy device buffer data to host memory.

    Args:
        buffer: The JIT buffer handle.
        data: Pointer to host memory (source for TO_DEVICE, destination for FROM_DEVICE).
        size: Number of bytes to copy.
        direction: Copy direction (QAIC_COPY_TO_DEVICE or QAIC_COPY_FROM_DEVICE).
        offset: Offset in device buffer (default 0).

    Raises:
        If copy fails.

    Example:
        ```mojo
        # Initialize host data
        var host_data = Pointer[Float32].alloc(1024)
        for i in range(1024):
            host_data[i] = Float32(i)

        # Copy to device
        qaic_copy_jit_buffer(device_buffer,
            host_data.unsafe_bitcast[UInt8](),
            1024 * 4,  # size in bytes
            QAIC_COPY_TO_DEVICE,
        )

        # Execute kernel...

        # Copy results back
        qaic_copy_jit_buffer(output_buffer,
            result_data.unsafe_bitcast[UInt8](),
            1024 * 4,
            QAIC_COPY_FROM_DEVICE,
        )
        ```
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_copyJitBuffer",
            def(
                QAicBuf,
                Pointer[UInt8, MutUnsafeAnyOrigin],
                UInt64,
                UInt32,
                UInt64,
            ) thin -> _CString[],
        ]()(
            buffer,
            data,
            size,
            direction,
            offset,
        )
    )


@inline(.always)
def qaic_map_jit_buffer(
    buffer: QAicBuf,
    size: UInt64,
    direction: UInt32,
    offset: UInt64 = 0,
) raises -> QAicBuf:
    """Maps a DDR buffer for host access.

    Creates a mapped buffer from a DDR device buffer. The mapped buffer
    can be used with `qaic_get_jit_buffer_host_info` to get a host-accessible
    pointer for direct memory access.

    Args:
        buffer: The DDR buffer to map.
        size: Size of the mapping in bytes.
        direction: Access direction (QAIC_COPY_TO_DEVICE or QAIC_COPY_FROM_DEVICE).
        offset: Offset in the buffer (default 0).

    Returns:
        A mapped buffer handle.

    Raises:
        If mapping fails.
    """
    _require_legacy_device_context()
    var result = Optional[QAicBuf]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_mapJitBuffer",
            def(
                Pointer[Optional[QAicBuf], MutUnsafeAnyOrigin],
                QAicBuf,
                UInt64,
                UInt32,
                UInt64,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            buffer,
            size,
            direction,
            offset,
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_get_jit_buffer_host_info(
    buffer: QAicBuf,
) raises -> Tuple[Pointer[UInt8, MutUnsafeAnyOrigin], UInt64]:
    """Gets host pointer and size from a mapped or host buffer.

    Returns the host-accessible memory address and size for a mapped
    buffer (created via `qaic_map_jit_buffer`) or a HOST type buffer.

    Args:
        buffer: The mapped or host buffer.

    Returns:
        A tuple of (host_pointer, size_in_bytes).

    Raises:
        If getting host info fails.
    """
    _require_legacy_device_context()
    var data_ptr = Optional[Pointer[UInt8, MutUnsafeAnyOrigin]]()
    var data_size: UInt64 = 0
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_getJitBufferHostInfo",
            def(
                QAicBuf,
                Pointer[type_of(data_ptr), MutUnsafeAnyOrigin],
                Pointer[UInt64, MutUnsafeAnyOrigin],
            ) thin -> _CString[],
        ]()(
            buffer,
            Pointer(to=data_ptr).as_unsafe_any_origin(),
            Pointer(to=data_size).as_unsafe_any_origin(),
        )
    )
    return Tuple(data_ptr.unsafe_value(), data_size)


@inline(.always)
def qaic_sync_jit_buffer(
    mapped_buffer: QAicBuf,
) raises:
    """Synchronizes a mapped buffer to/from device.

    This function flushes any pending memory transfers for a mapped buffer.
    Call this after writing to a mapped buffer (to sync data TO the device)
    or before reading from a mapped buffer (to sync data FROM the device).

    The sync direction is determined by the direction used when the buffer
    was mapped via `qaic_map_jit_buffer`.

    Args:
        mapped_buffer: The mapped buffer to synchronize.

    Raises:
        If sync fails.
    """
    _require_legacy_device_context()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_syncJitBuffer",
            def(QAicBuf) thin -> _CString[],
        ]()(
            mapped_buffer,
        )
    )


# ===-----------------------------------------------------------------------===#
# Standard API Integration
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qaic_enqueue_function(
    ctx: DeviceContext,
    func: _DeviceFunctionPtr[mut=True],
    buffers: Pointer[QAicBuf, MutUnsafeAnyOrigin],
    num_buffers: Int,
    num_cores: UInt32,
    thread_mask: UInt32,
) raises:
    """Executes a compiled QAIC function with explicit core/thread control.

    This is the QAIC equivalent of `ctx.enqueue_function()` but with
    QAIC-specific execution parameters instead of grid/block dimensions.
    Use this function when you need explicit control over NSP cores and
    HVX threads.

    The function must be compiled with `compile_function` for a QAIC target.
    The buffers must be QAicBuf handles allocated via `qaic_allocate_jit_buffer`.

    Args:
        ctx: QAIC DeviceContext.
        func: Compiled DeviceFunction handle (from compile_function._handle).
        buffers: Array of QAicBuf buffer handles for kernel arguments.
        num_buffers: Number of buffers in the array.
        num_cores: Number of NSP cores to use (0 launches nothing).
        thread_mask: Bitmask of HVX threads to use per core
            (0 launches nothing, 0x01 = 1 thread, 0x1F = 5 threads).

    Raises:
        If execution fails or ctx is not a QAIC context.

    Example:
        ```mojo
        from max.gpu.host import DeviceContext
        from qaic_max.host.qaic import (
            qaic_enqueue_function,
            qaic_allocate_jit_buffer,
            qaic_get_jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
        )

        def my_kernel(...):
            ...

        def main() raises:
            var ctx = DeviceContext.qaic()
            var func = ctx.compile_function[my_kernel]()

            # Allocate JIT buffers
            var jit_device = qaic_get_jit_device(ctx)
            var buf_a = qaic_allocate_jit_buffer(ctx, jit_device, ...)
            var buf_b = qaic_allocate_jit_buffer(ctx, jit_device, ...)

            # Create buffer array
            var buffers = List[QAicBuf](buf_a, buf_b)

            # Execute with explicit QAIC control
            qaic_enqueue_function(
                ctx, func._handle,
                buffers.unsafe_ptr(), len(buffers),
                num_cores=1,      # Use 1 NSP core
                thread_mask=0x1F, # Use all 5 HVX threads
            )

            ctx.synchronize()
        ```

    Note:
        For the standard CUDA/HIP-style API without explicit core/thread control,
        use `ctx.enqueue_function()` directly. It will map grid/block dimensions
        to QAIC parameters: gridX → num_cores, blockX → thread_mask.
    """
    # Use the executeJitFunction binding which takes numBuffers explicitly
    # (avoids null terminator issues with enqueueFunctionDirect)
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_executeJitFunction",
            def(
                _DeviceContextPtr[mut=True],
                _DeviceFunctionPtr[mut=True],
                Pointer[QAicBuf, MutUnsafeAnyOrigin],
                UInt32,
                UInt32,
                UInt32,
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            func,
            buffers,
            UInt32(num_buffers),
            num_cores,
            thread_mask,
        )
    )


def _hal_buffer_length(ctx: DeviceContext, address: UInt64) raises -> UInt64:
    """Returns the bytes from device `address` to the end of its allocation."""
    ref context = ctx.unwrap_hal()._context[]
    ref raw = context._core[]._raw[]
    # An empty view registers nothing.
    var mem = raw.wrap_memory(context._core[]._handle, address, 0, False)
    try:
        return raw.get_memory_property["dragonfly.remaining", UInt64](mem)
    finally:
        raw.free_sync(context._core[]._handle, mem)


def _hal_buffer_location(
    ctx: DeviceContext, address: UInt64
) raises -> Tuple[UInt64, UInt64, UInt64]:
    """Returns the device address of the root allocation holding `address`,
    the offset of `address` from that root, and the bytes from `address` to
    the end of its allocation."""
    ref context = ctx.unwrap_hal()._context[]
    ref raw = context._core[]._raw[]
    # An empty view registers nothing.
    var mem = raw.wrap_memory(context._core[]._handle, address, 0, False)
    try:
        return (
            raw.get_memory_property["dragonfly.root", UInt64](mem),
            raw.get_memory_property["dragonfly.root_offset", UInt64](mem),
            raw.get_memory_property["dragonfly.remaining", UInt64](mem),
        )
    finally:
        raw.free_sync(context._core[]._handle, mem)


def _launch_descriptors(
    ctx: DeviceContext,
    asm: StaticString,
    name: StaticString,
    per_core_descs: Pointer[QAicBufferDescriptor, _],
    num_args: Int,
    num_cores: Int,
    thread_mask: UInt32,
    scalar_args: ImmSpan[QAicJitScalarArg, _],
    wait: Bool,
) raises:
    if num_cores == 0 or thread_mask == 0:
        return
    comptime if HAL_DEVICE_CONTEXT:
        var hal = ctx.unwrap_hal()
        var function = hal._context[].get_or_load_function(asm, name)
        var cores = min(num_cores, default_core_count(hal._stream[]))
        # The launch takes each argument's descriptors for all cores together.
        var by_arg = List[QAicBufferDescriptor](capacity=num_args * cores)
        for arg in range(num_args):
            for core in range(cores):
                by_arg.append(
                    per_core_descs.unsafe_offset(core * num_args + arg)[]
                )
        var slots = List[Slot](capacity=num_args)
        var sizes = List[UInt64](capacity=num_args)
        var kinds = List[DragonflyArgKind](capacity=num_args)
        for arg in range(num_args):
            var scalar = QAicJitScalarArg(0, 0)
            if len(scalar_args) != 0:
                scalar = scalar_args[arg]
            if scalar.data != 0:
                slots.append(Slot(unsafe_from_address=Int(scalar.data)))
                sizes.append(UInt64(scalar.size))
                kinds.append(DragonflyArgKind.INLINE)
            else:
                slots.append(
                    Slot(
                        unsafe_from_address=Int(by_arg.unsafe_ptr())
                        + arg * cores * size_of[QAicBufferDescriptor]()
                    )
                )
                sizes.append(UInt64(cores * size_of[QAicBufferDescriptor]()))
                kinds.append(DragonflyArgKind.DESCRIPTORS)
        var config = DragonflyLaunch[](
            num_cores=cores, thread_mask=thread_mask
        ).with_arg_kinds(kinds.unsafe_ptr())
        dragonfly_execute(
            hal._stream[],
            function,
            config,
            UntypedKernelArgsSpan(
                slots.unsafe_ptr(), sizes.unsafe_ptr(), UInt32(num_args)
            ),
        )
        _ = by_arg^
        if wait:
            ctx.synchronize()
    else:
        var func = qaic_load_jit_function(
            ctx,
            String(name),
            asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            UInt64(asm.byte_length()),
        )
        # Releases the handle once the launch is queued. The device's function
        # cache keeps the executable the launch runs.
        try:
            var descs = per_core_descs.unsafe_mut_cast[
                True
            ]().as_unsafe_any_origin()
            if len(scalar_args) != 0:
                # SAFETY: The C export takes `const JitScalarArg*` and only
                # reads the scalars. The cast only matches the binding's
                # mutable parameter type.
                var scalars = (
                    scalar_args.unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .as_unsafe_any_origin()
                )
                qaic_enqueue_jit_function_async(
                    ctx,
                    func,
                    descs,
                    scalars,
                    UInt32(num_args),
                    UInt32(num_cores),
                    thread_mask,
                )
                if wait:
                    ctx.synchronize()
            elif wait:
                qaic_execute_jit_function(
                    ctx,
                    func,
                    descs,
                    UInt32(num_args),
                    UInt32(num_cores),
                    thread_mask,
                )
            else:
                qaic_enqueue_jit_function_async(
                    ctx,
                    func,
                    descs,
                    UInt32(num_args),
                    UInt32(num_cores),
                    thread_mask,
                )
        finally:
            qaic_release_jit_function(func)


comptime _is_dma_pointer[T: AnyType] = looks_like_dma_pointer[T]()


def _has_dma_pointers[
    declared_arg_types: TypeList[Trait=AnyType, ...]
]() -> Bool:
    """Returns whether a kernel with these argument types declares at least
    one `DMAPointer`."""
    return declared_arg_types.any[_is_dma_pointer]()


def _with_dma_pointers_hsv39[
    declared_arg_types: TypeList[Trait=AnyType, ...]
](
    per_core_descs: Pointer[QAicBufferDescriptor, _],
    num_args: Int,
    num_cores: Int,
) -> List[QAicBufferDescriptor]:
    """Copies `per_core_descs`, mapping every argument the kernel declares as
    a `DMAPointer` as HSV39."""
    var descs = List(
        length=num_args * num_cores,
        fill_with=lambda (i: Int) {
            imm per_core_descs
        } -> QAicBufferDescriptor: per_core_descs.unsafe_offset(i)[],
    )
    comptime for arg in range(declared_arg_types.length):
        comptime if looks_like_dma_pointer[declared_arg_types[arg]]():
            for core in range(num_cores):
                descs[
                    core * num_args + arg
                ].addr_mode = QAIC_DEV_BUF_ADDR_MODE_HSV39
    return descs^


def qaic_launch[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
](
    ctx: DeviceContext,
    per_core_descs: Pointer[QAicBufferDescriptor, _],
    num_args: Int,
    num_cores: Int,
    thread_mask: UInt32,
    *,
    wait: Bool = False,
) raises:
    """Launches `kernel` with explicit buffer descriptors.

    `per_core_descs` holds `num_args` descriptors for each of the first
    `num_cores` cores, laid out core by core. A descriptor names its buffer
    as `qaic_get_jit_buffer` or `qshmem_malloc` returns it. Descriptors can
    keep a buffer mapped across launches (`QAIC_DEV_BUF_RESIDENT_KEEP`), which
    a launch through `enqueue_function` can't ask for. The launch runs after
    the work queued on `ctx` before it. With `wait`, it has also finished when
    this returns. 0 cores or 0 threads launches nothing.

    Parameters:
        declared_arg_types: The kernel's argument types (inferred).
        kernel: The kernel to launch.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        per_core_descs: `num_args * num_cores` descriptors, core by core.
        num_args: Number of arguments the kernel takes.
        num_cores: Number of NSP cores to launch on.
        thread_mask: HVX thread mask of each core.
        wait: Whether to wait for the launch to finish.

    Raises:
        If the launch fails.
    """
    qaic_launch[kernel](
        ctx,
        per_core_descs,
        num_args,
        num_cores,
        thread_mask,
        scalar_args=ImmSpan[QAicJitScalarArg, ImmStaticOrigin](),
        wait=wait,
    )


def qaic_launch[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
](
    ctx: DeviceContext,
    per_core_descs: Pointer[QAicBufferDescriptor, _],
    num_args: Int,
    num_cores: Int,
    thread_mask: UInt32,
    *,
    scalar_args: ImmSpan[QAicJitScalarArg, _],
    wait: Bool = False,
) raises:
    """Launches `kernel` with explicit buffer descriptors and inline scalar
    arguments.

    The overload without `scalar_args` describes the descriptors. An argument
    whose entry in `scalar_args` has data passes those bytes instead, and its
    descriptors are placeholders. The launch reads `scalar_args` and the bytes
    its entries point to before it returns. On a part that supports HSV39,
    the launch maps every argument the kernel declares as a `DMAPointer` as
    HSV39, whatever address mode its descriptors name.

    Parameters:
        declared_arg_types: The kernel's argument types (inferred).
        kernel: The kernel to launch.

    Args:
        ctx: The DeviceContext to launch on.
        per_core_descs: `num_args * num_cores` descriptors, core by core.
        num_args: Number of arguments the kernel takes.
        num_cores: Number of NSP cores to launch on.
        thread_mask: HVX thread mask of each core.
        scalar_args: Inline bytes, one entry per argument.
        wait: Whether to wait for the launch to finish.

    Raises:
        If the launch fails.
    """
    var elf = compile_info_npu[kernel]()
    # Only the v81 NSP arch (AI200) maps a DMA buffer as HSV39.
    comptime if is_aic200[
        default_qaic_gpu_info().arch_name
    ]() and _has_dma_pointers[declared_arg_types]():
        var descs = _with_dma_pointers_hsv39[declared_arg_types](
            per_core_descs, num_args, num_cores
        )
        _launch_descriptors(
            ctx,
            elf.asm,
            elf.function_name,
            descs.unsafe_ptr(),
            num_args,
            num_cores,
            thread_mask,
            scalar_args,
            wait,
        )
        _ = descs^
    else:
        _launch_descriptors(
            ctx,
            elf.asm,
            elf.function_name,
            per_core_descs,
            num_args,
            num_cores,
            thread_mask,
            scalar_args,
            wait,
        )


def qaic_launch[
    kernel: _NpuWrappedKernelType
](
    ctx: DeviceContext,
    per_core_descs: Pointer[QAicBufferDescriptor, _],
    num_args: Int,
    num_cores: Int,
    thread_mask: UInt32,
    *,
    wait: Bool = False,
) raises:
    """Launches a kernel that already has the raw QAIC entry point, which
    reads its arguments from the FAM array itself.

    Parameters:
        kernel: The kernel to launch.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        per_core_descs: `num_args * num_cores` descriptors, core by core.
        num_args: Number of arguments the kernel takes.
        num_cores: Number of NSP cores to launch on.
        thread_mask: HVX thread mask of each core.
        wait: Whether to wait for the launch to finish.

    Raises:
        If the launch fails.
    """
    var elf = compile_info_npu[kernel]()
    _launch_descriptors(
        ctx,
        elf.asm,
        elf.function_name,
        per_core_descs,
        num_args,
        num_cores,
        thread_mask,
        ImmSpan[QAicJitScalarArg, ImmStaticOrigin](),
        wait,
    )


def qaic_launch[
    kernel: _NpuWrappedKernelType
](
    ctx: DeviceContext,
    per_core_descs: Pointer[QAicBufferDescriptor, _],
    num_args: Int,
    num_cores: Int,
    thread_mask: UInt32,
    *,
    scalar_args: ImmSpan[QAicJitScalarArg, _],
    wait: Bool = False,
) raises:
    """Launches a kernel that already has its raw entry point, with inline
    scalar arguments.

    Parameters:
        kernel: The kernel to launch.

    Args:
        ctx: The DeviceContext to launch on.
        per_core_descs: `num_args * num_cores` descriptors, core by core.
        num_args: Number of arguments the kernel takes.
        num_cores: Number of NSP cores to launch on.
        thread_mask: HVX thread mask of each core.
        scalar_args: Inline bytes, one entry per argument.
        wait: Whether to wait for the launch to finish.

    Raises:
        If the launch fails.
    """
    var elf = compile_info_npu[kernel]()
    _launch_descriptors(
        ctx,
        elf.asm,
        elf.function_name,
        per_core_descs,
        num_args,
        num_cores,
        thread_mask,
        scalar_args,
        wait,
    )


def _buffer_descriptors(
    ctx: DeviceContext,
    buffers: Span[DeviceBuffer[DType.uint8], _],
    num_cores: Int,
) raises -> List[QAicBufferDescriptor]:
    var core_descs = List[QAicBufferDescriptor](capacity=len(buffers))
    for buf in buffers:
        var jit_buf, offset, size = qaic_get_jit_buffer(
            ctx,
            buf.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
            .as_unsafe_any_origin(),
        )
        # `size` is where the allocation ends within `jit_buf`.
        core_descs.append(
            QAicBufferDescriptor(
                jit_buf,
                offset,
                size - offset,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
                QAIC_DEV_BUF_AUTO_MAP,
                QAIC_DEV_BUF_ADDR_MODE_HSV32,
            )
        )
    var descs = List[QAicBufferDescriptor](capacity=num_cores * len(buffers))
    for _ in range(num_cores):
        descs.extend(Span(core_descs))
    return descs^


def qaic_launch_buffers[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
](
    ctx: DeviceContext,
    buffers: Span[DeviceBuffer[DType.uint8], _],
    num_cores: Int,
    thread_mask: UInt32,
) raises:
    """Launches `kernel` with device buffers as its arguments and waits for
    it.

    Every core sees the whole of each buffer, from its start to the end of its
    allocation.

    Parameters:
        declared_arg_types: The kernel's argument types (inferred).
        kernel: The kernel to launch.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        buffers: The kernel's arguments, in order.
        num_cores: Number of NSP cores to launch on.
        thread_mask: HVX thread mask of each core.

    Raises:
        If the launch fails.
    """
    var descs = _buffer_descriptors(ctx, buffers, num_cores)
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        len(buffers),
        num_cores,
        thread_mask,
        wait=True,
    )


def qaic_launch_buffers[
    kernel: _NpuWrappedKernelType
](
    ctx: DeviceContext,
    buffers: Span[DeviceBuffer[DType.uint8], _],
    num_cores: Int,
    thread_mask: UInt32,
) raises:
    """Launches a kernel that already has the raw QAIC entry point, which
    reads its arguments from the FAM array itself, with device buffers as its
    arguments, and waits for it.

    Parameters:
        kernel: The kernel to launch.

    Args:
        ctx: The DeviceContext (must be a QAIC context).
        buffers: The kernel's arguments, in order.
        num_cores: Number of NSP cores to launch on.
        thread_mask: HVX thread mask of each core.

    Raises:
        If the launch fails.
    """
    var descs = _buffer_descriptors(ctx, buffers, num_cores)
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        len(buffers),
        num_cores,
        thread_mask,
        wait=True,
    )


def _enqueue_function_non_device_passable[
    target: CompilationTarget, //, *Ts: AnyType
](
    ctx: DeviceContext[target],
    f: DeviceFunction[_, _, target=target],
    *args: *Ts,
    grid_dim: Dim,
    block_dim: Dim,
) raises:
    """Enqueues an NPU function with any host argument types.

    The `enqueue_function(DeviceFunction, ...)` overloads constrain arguments to
    `DevicePassable`, which excludes host types like
    `List[QAicBufferDescriptor]` and user structs, even though they map to
    declared kernel parameters on the NPU. Prefer `enqueue_function` whenever
    every argument is `DevicePassable`.

    Parameters:
        target: The context's target, a QAIC target.
        Ts: Argument dtypes (no trait constraint).

    Args:
        ctx: The context to launch on.
        f: NPU `DeviceFunction` (compiled for a QAIC target).
        args: Host arguments: pointers, scalars, dynamic TileTensors, structs,
            or `List[QAicBufferDescriptor]`.
        grid_dim: Hardware grid: NSP core count (0 launches nothing).
        block_dim: Hardware block: HVX thread mask (0 launches nothing).

    Raises:
        If the launch fails.
    """
    comptime assert (
        not use_legacy_backend()
    ), "NPU launches are not available on the legacy backend"
    var hal_f = f._impl
    var launch_config = ExecutionConfigForTarget[target](
        num_cores=grid_dim.x(), core_thread_mask=UInt32(block_dim.x())
    )
    _check_exec_config_launch_support[
        Caller=type_of(launch_config),
        Supported=DeviceContext[target].MaxPlugin.ExecutionConfigType,
        api_name="DeviceContext.enqueue_function",
    ]()
    var config = DeviceContext[target].MaxPlugin._normalize_config(
        launch_config, Span(List[LaunchAttribute]())
    )
    ctx._hal_stream()[]._pack_and_launch_chained[
        hal_f.Wrapper, hal_f.declared_arg_types
    ](hal_f._inner[]._func_handle, config, *args)


def _compile_function_npu_raw[
    target: CompilationTarget,
    //,
    kernel: def(
        Pointer[AicJitEntryPointConfig, MutAnyOrigin],
        Pointer[AicJitPointerArray, MutAnyOrigin],
    ) thin -> UInt32,
](
    ctx: DeviceContext[target],
    *,
    out result: DeviceFunction[kernel, target=target],
) raises:
    """Compiles a raw QAIC NPU kernel that already matches the
    `(entry_config, pointer_array) -> UInt32` entry-point shape.

    Use this for kernels that explicitly read the QAIC FAM array themselves
    (e.g. via `npu_get_buffer`); no `make_npu_wrapper` is generated. Argument
    packing is delegated to the unified `enqueue_function` / `DragonflyArgPacker`
    path, which falls back to "1 FAM slot per arg" for a function that is not
    wrapped. On the HAL backend, each argument to `enqueue_function` takes one
    address slot.

    Parameters:
        target: The context's target, a QAIC target.
        kernel: A kernel matching the raw QAIC entry-point shape.

    Args:
        ctx: The context to compile for.

    Returns:
        A `DeviceFunction` parameterized over the raw kernel, ready to be
        enqueued via `enqueue_function`.

    Raises:
        If compilation or loading fails.
    """
    comptime assert _is_npu_target[
        target
    ](), "_compile_function_npu_raw is NPU-only"
    result = type_of(result)(ctx)
