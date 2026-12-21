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
"""C-ABI exports for the HAL-backed `DeviceContext`.

This is the Mojo half of the HAL C++ compatibility layer: each `MojoHAL_*`
function is a C-ABI entry point the C++ `DeviceContext` shim forwards to. The
handle exchanged with C++ is a heap-boxed Mojo `DeviceContext` value; the box
carries no extra reference count of its own - the `DeviceContext`'s internal
`ArcPointer`s manage sharing, and `MojoHAL_DeviceContext_release` destroys the
box exactly once.

Error convention (mirrors `MojoBindings.cpp`, inverted): functions return a
heap-allocated null-terminated `const char *` error message, or null on
success — typed as the same `_CString` the legacy bindings use. The C++ side
frees it with `MojoHAL_strfree`.
"""

from std.ffi import c_char, CStringSpan, external_call
from std.sys import CompilationTarget
from std.sys.info import _accelerator_arch

# The backend-dispatching wrappers. This file is built only for the HAL
# backend, where each wrapper holds the HAL implementation.
from max._driver.max_license.device_context_dispatch.device_buffer import (
    DeviceBuffer,
    _HALBufferInner,
)
from max._driver.max_license.device_context_dispatch.device_context import (
    DeviceContext,
    _check_device_to_device_copy,
    _DeviceContextScope,
    _enqueue_copy_device_to_device,
    use_legacy_backend,
)
from max._driver.max_license.device_context_dispatch.host_buffer import (
    HostBuffer,
)
from max._driver.max_license.device_context_dispatch.host_types import (
    DeviceEvent,
    DeviceStream,
    _HALDeviceStream,
)
from max._driver.max_license.device_context_dispatch.host_types import (
    _CompletionFlagBox,
)
from max._driver.max_license.device_context_dispatch.device_context import (
    _accelerator_api_and_arch,
    _open_driver_and_device_core,
)
from max.gpu.host.info import try_default_accelerator_succeeds
from max._driver.max_license.hal.extensions.traits import try_extension
from max._driver.max_license.hal.extensions.allocation_range import (
    RawPluginAllocationRange,
)
from max._driver.max_license.hal.extensions.dmabuf_export import (
    RawPluginDmabufExport,
)
from max._driver.max_license.hal.extensions.host_register import (
    RawPluginHostRegister,
)
from max._driver.max_license.hal.plugins import (
    M_driver_memory_view,
    MemoryHandle,
)
from max._driver.max_license.hal.status import STATUS_UNSUPPORTED
from max.gpu.host import (
    _CString,
    DeviceAttribute,
)
from std.memory import (
    alloc,
    ArcPointer,
    dealloc,
    Layout,
    ThinAllocation,
    unsafe_memcpy,
    Pointer,
    OpaquePointer,
)


# ===---------------------------------------------------------------------=== #
# C-side handle types
# ===---------------------------------------------------------------------=== #
# Every handle the C++ shim exchanges with this file is a pointer to a
# heap-boxed Mojo value, so the handle types name their actual pointee (the
# analogue of the legacy `_DeviceContextCpp` marker structs, with the real type
# available). `MutUnsafeUntrackedOrigin` throughout: box lifetimes are managed
# by the create/release protocol across the ABI (Mojo allocates, the C++ shim's
# refcounted wrapper releases), not by Mojo's origin tracking.

comptime _DeviceContextBoxPtr = Pointer[
    DeviceContext.Unknown, MutUnsafeUntrackedOrigin
]
# Buffer handles are layout-punned: `_MmapBox` and `_PinnedBox` keep a
# `DeviceBuffer[DType.uint8]` as their leading field, so every buffer handle
# reads as a pointer to that view; the release entries bitcast back to the
# concrete box type.
comptime _DeviceBufferBoxPtr = Pointer[
    DeviceBuffer[.uint8], MutUnsafeUntrackedOrigin
]
comptime _DeviceStreamBoxPtr = Pointer[
    DeviceStream.Unknown, MutUnsafeUntrackedOrigin
]
comptime _DeviceEventBoxPtr = Pointer[DeviceEvent, MutUnsafeUntrackedOrigin]
comptime _DeviceContextScopeBoxPtr = Pointer[
    _DeviceContextScope[CompilationTarget._unknown()], MutUnsafeUntrackedOrigin
]
# The C++ flag holds one reference; Mojo `CompletionFlag`s share the rest.
comptime _CompletionFlagBoxPtr = Pointer[
    ArcPointer[_CompletionFlagBox], MutUnsafeUntrackedOrigin
]

# Raw device or host memory crossing the ABI as untyped bytes.
comptime _RawMemoryPtr = Pointer[Byte, MutUnsafeUntrackedOrigin]

# An out-parameter slot the export writes for the C++ caller.
comptime _OutPtr = Pointer[mut=True, _, MutUnsafeUntrackedOrigin]


def _alloc_cstr(msg: String) -> Pointer[c_char, MutUnsafeUntrackedOrigin]:
    """Copies `msg` into a heap-allocated null-terminated C string.

    Freed by the C++ caller via `MojoHAL_strfree`.
    """
    # `MojoHAL_strfree` rebuilds the layout from the string's length, so
    # stop at the first NUL, where a C reader stops anyway.
    var n = msg.find("\0").or_else(msg.byte_length())
    var p = alloc(Layout[UInt8](length=n + 1)).unsafe_leak()
    unsafe_memcpy(dest=p, src=msg.unsafe_ptr(), count=n)
    p.unsafe_offset(n)[] = 0
    return p.unsafe_bitcast[c_char]()


def _err_cstr(msg: String) -> _CString[]:
    return CStringSpan(unsafe_from_ptr=_alloc_cstr(msg).as_imm())


def _unsupported_cstr(operation: StaticString) -> _CString[]:
    return _err_cstr(
        String(
            operation,
            " is not supported for unknown default accelerator '",
            _accelerator_arch(),
            "'",
        )
    )


@export
def MojoHAL_strfree(s: _CString[]) abi(.c):
    if case .some(s) = s:
        # SAFETY: `_alloc_cstr` allocated `Layout[UInt8](length=n + 1)` and
        # cut `n` at the first NUL, where `len(s)` stops, so the layout
        # below matches it. The C++ caller hands each string back once.
        # `CStringSpan` holds an immutable pointer, so the owning pointer is
        # rebuilt from its address.
        var p = Pointer[UInt8, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(s.ptr())
        )
        dealloc(
            ThinAllocation(unsafe_owned_ptr=p).unsafe_with_layout(
                Layout[UInt8](length=len(s) + 1)
            )
        )


@export
def MojoHAL_Device_numberOfDevices(
    api: Pointer[mut=False, c_char, ImmUnsafeUntrackedOrigin],
) abi(.c) -> Int32:
    return Int32(
        DeviceContext.number_of_devices(api=String(unsafe_from_utf8_ptr=api))
    )


@export
def MojoHAL_DeviceContext_enableAllPeerAccess() abi(.c) -> _CString[]:
    comptime if try_default_accelerator_succeeds():
        try:
            DeviceContext.enable_all_peer_access()
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _err_cstr(
            String(
                (
                    "enable_all_peer_access is not supported for unknown"
                    " default accelerator '"
                ),
                _accelerator_arch(),
                "'",
            )
        )


@export
def MojoHAL_DeviceContext_allPeerAccessEnabled(
    out_enabled: _OutPtr[Bool],
) abi(.c) -> _CString[]:
    comptime if try_default_accelerator_succeeds():
        try:
            out_enabled[] = DeviceContext.all_peer_access_enabled()
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _err_cstr(
            String(
                (
                    "all_peer_access_enabled is not supported for unknown"
                    " default accelerator '"
                ),
                _accelerator_arch(),
                "'",
            )
        )


@export
def MojoHAL_DeviceContext_enablePeerAccess(
    ctx: _DeviceContextBoxPtr,
    peer: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    comptime if try_default_accelerator_succeeds():
        try:
            DeviceContext[](try_cast_target=ctx[]).enable_peer_access(
                DeviceContext[](try_cast_target=peer[])
            )
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _unsupported_cstr("enable_peer_access")


@export
def MojoHAL_Device_getApiAndArch(
    out_api: _OutPtr[Pointer[c_char, MutUnsafeUntrackedOrigin]],
    out_arch: _OutPtr[Pointer[c_char, MutUnsafeUntrackedOrigin]],
    device_id: Int32,
) abi(.c) -> _CString[]:
    try:
        var api_and_arch = _accelerator_api_and_arch(Int(device_id))
        out_api[] = _alloc_cstr(api_and_arch[0])
        out_arch[] = _alloc_cstr(api_and_arch[1])
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_create(
    out_ctx: _OutPtr[_DeviceContextBoxPtr],
    api: Pointer[mut=False, c_char, ImmUnsafeUntrackedOrigin],
    device_id: Int32,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    try:
        var requested_api = String(unsafe_from_utf8_ptr=api)
        var driver, device_core = _open_driver_and_device_core(
            requested_api, Int(device_id)
        )
        var ctx = DeviceContext.Unknown(
            unchecked_from_core=device_core, driver=driver^
        )
        var boxed = alloc(Layout[DeviceContext.Unknown].single())
        boxed.unsafe_ptr().unsafe_write(ctx^)
        out_ctx[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_copy(
    out_ctx: _OutPtr[_DeviceContextBoxPtr],
    ctx: _DeviceContextBoxPtr,
) abi(.c):
    # The copy shares `ctx`'s HAL context and default stream.
    var boxed = alloc(Layout[DeviceContext.Unknown].single())
    boxed.unsafe_ptr().unsafe_write(ctx[])
    out_ctx[] = boxed^.unsafe_leak()


@export
def MojoHAL_DeviceContext_release(ctx: _DeviceContextBoxPtr) abi(.c):
    var boxed = ctx
    boxed.unsafe_deinit_pointee()
    dealloc(
        ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
            Layout[DeviceContext.Unknown].single()
        )
    )


@export
def MojoHAL_DeviceContext_synchronize(
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        ctx[].synchronize()
        return None
    except e:
        return _err_cstr(String(e))


# ===---------------------------------------------------------------------=== #
# Buffers
# ===---------------------------------------------------------------------=== #


@export
def MojoHAL_DeviceContext_createBuffer(
    out_buf: _OutPtr[_DeviceBufferBoxPtr],
    out_ptr: _OutPtr[_RawMemoryPtr],
    ctx: _DeviceContextBoxPtr,
    byte_size: UInt64,
) abi(.c) -> _CString[]:
    try:
        var buf = DeviceBuffer[.uint8](ctx[], Int(byte_size))
        out_ptr[] = buf.unwrap_hal()._device_ptr
        var boxed = alloc(Layout[DeviceBuffer[.uint8]].single())
        boxed.unsafe_ptr().unsafe_write(buf^)
        out_buf[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_createBufferOwning(
    out_buf: _OutPtr[_DeviceBufferBoxPtr],
    ctx: _DeviceContextBoxPtr,
    ptr: _RawMemoryPtr,
    byte_size: UInt64,
    owning: Bool,
) abi(.c) -> _CString[]:
    try:
        var buf = DeviceBuffer[.uint8](
            ctx[], ptr, Int(byte_size), owning=owning
        )
        var boxed = alloc(Layout[DeviceBuffer[.uint8]].single())
        boxed.unsafe_ptr().unsafe_write(buf^)
        out_buf[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceBuffer_release(buf: _DeviceBufferBoxPtr) abi(.c):
    var boxed = buf
    boxed.unsafe_deinit_pointee()
    dealloc(
        ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
            Layout[DeviceBuffer[.uint8]].single()
        )
    )


@export
def MojoHAL_DeviceBuffer_relinquishOwnership(
    buf: _DeviceBufferBoxPtr,
) abi(.c) -> _CString[]:
    # Flips the plugin-side `owning` flag to false (the borrowing half of
    # `DeviceBuffer.take_ptr`): releasing the box later frees only the
    # wrapper, not the underlying allocation. Backs the C++
    # `DeviceBuffer::releasePtr` and `setDestructorFn` paths, where the caller
    # (or its custom destructor) takes over the allocation.
    try:
        var boxed = buf
        var hal_buf = boxed[].unwrap_hal()
        _ = (
            hal_buf._inner[]
            ._buffer._context[]
            .unwrap_memory(hal_buf._inner[]._buffer)
        )
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_createHostBuffer(
    out_buf: _OutPtr[_DeviceBufferBoxPtr],
    out_ptr: _OutPtr[_RawMemoryPtr],
    ctx: _DeviceContextBoxPtr,
    byte_size: UInt64,
) abi(.c) -> _CString[]:
    try:
        var buf = HostBuffer[.uint8](ctx[], Int(byte_size))
        # The box below owns the buffer after this call returns.
        out_ptr[] = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var boxed = alloc(Layout[HostBuffer[.uint8]].single())
        boxed.unsafe_ptr().unsafe_write(buf^)
        # Host-buffer boxes travel through the same buffer handle; the C++
        # side keys host/device by the entry that produced the handle.
        out_buf[] = boxed^.unsafe_leak().unsafe_bitcast[DeviceBuffer[.uint8]]()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_HostBuffer_release(buf: _DeviceBufferBoxPtr) abi(.c):
    var boxed = buf.unsafe_bitcast[HostBuffer[.uint8]]()
    boxed.unsafe_deinit_pointee()
    dealloc(
        ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
            Layout[HostBuffer[.uint8]].single()
        )
    )


# ===---------------------------------------------------------------------=== #
# Copies / memset
# ===---------------------------------------------------------------------=== #


@export
def MojoHAL_DeviceContext_enqueueCopyDeviceToDevice(
    ctx: _DeviceContextBoxPtr,
    dst: _DeviceBufferBoxPtr,
    src: _DeviceBufferBoxPtr,
    src_byte_offset: UInt64,
    byte_size: UInt64,
) abi(.c) -> _CString[]:
    # `src` keeps its own context, so a source on another device takes the
    # plugin's inter-device copy. The C++ shim orders the copy against the
    # source's stream unless its caller opted out; host<->device copies use
    # the entries below.
    # Zero-sized copies are no-ops (legacy semantics).
    if byte_size == 0:
        return None
    try:
        var hal_ctx = ctx[].unwrap_hal()
        var dst_buf = dst[].unwrap_hal()
        var src_buf = src[].unwrap_hal()
        _check_device_to_device_copy(hal_ctx, dst_buf, src_buf)
        ref src_hal = src_buf._inner[]._buffer
        _enqueue_copy_device_to_device(
            hal_ctx,
            dst_buf._inner[]._buffer.view(byte_offset=0, byte_size=byte_size),
            src_hal.view(byte_offset=src_byte_offset, byte_size=byte_size),
            src_hal._context[],
        )
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_enqueueCopyToDevice(
    ctx: _DeviceContextBoxPtr,
    dst: _RawMemoryPtr,
    src: _RawMemoryPtr,
    byte_size: UInt64,
) abi(.c) -> _CString[]:
    # Host-to-device copy (cuMemcpyHtoD): `dst` is a device address, `src` a
    # raw host pointer. Wrap the device address as a non-owning buffer so the
    # plugin's typed copy entry handles pageable host memory correctly.
    # Zero-sized copies are no-ops (legacy semantics).
    if byte_size == 0:
        return None
    try:
        var ctxref = ctx[]
        var dst_buf = DeviceBuffer[.uint8](
            ctxref, dst, Int(byte_size), owning=False
        )
        ctxref.enqueue_copy(dst_buf, src)
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_enqueueCopyFromDevice(
    ctx: _DeviceContextBoxPtr,
    dst: _RawMemoryPtr,
    src: _RawMemoryPtr,
    byte_size: UInt64,
) abi(.c) -> _CString[]:
    # Device-to-host copy: `dst` is a raw host pointer, `src` a  device
    # address. Zero-sized copies are no-ops (legacy semantics).
    if byte_size == 0:
        return None
    try:
        var ctxref = ctx[]
        var src_buf = DeviceBuffer[.uint8](
            ctxref, src, Int(byte_size), owning=False
        )
        ctxref.enqueue_copy(dst, src_buf)
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_enqueueSetMemory(
    ctx: _DeviceContextBoxPtr,
    dst: _RawMemoryPtr,
    byte_size: UInt64,
    value: UInt64,
    value_size: UInt64,
) abi(.c) -> _CString[]:
    # Zero-sized memsets are no-ops (legacy semantics).
    if byte_size == 0:
        return None
    try:
        ref device_ctx = ctx[]
        var view = DeviceBuffer[.uint8](
            device_ctx, dst, Int(byte_size), owning=False
        )
        device_ctx.unwrap_hal()._stream[].fill(
            view.unwrap_hal()._inner[]._buffer.view(), value, value_size
        )
        # `fill` receives a weak `BufferView` (a detached POD copy, not a
        # borrow of `view`), so ASAP-drop would otherwise release the plugin
        # memory wrapper before the queue op reads it.
        _ = view^
        return None
    except e:
        return _err_cstr(String(e))


# ===---------------------------------------------------------------------=== #
# Device info
# ===---------------------------------------------------------------------=== #


@export
def MojoHAL_DeviceContext_getArchName(
    out_name: _OutPtr[Pointer[c_char, MutUnsafeUntrackedOrigin]],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        out_name[] = _alloc_cstr(ctx[].device().get_arch())
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_isHostUnified(
    out_unified: _OutPtr[Bool],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        out_unified[] = ctx[].device().is_host_unified()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_maxAllocationSize(
    out_has_limit: _OutPtr[Bool],
    out_size: _OutPtr[UInt64],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        var hal_ctx = ctx[].unwrap_hal()
        ref device = hal_ctx._device[]
        var size = (
            device._core[]
            ._raw[]
            .get_optional_device_property["max_allocation_size", UInt64](
                device._core[]._handle
            )
        )
        out_has_limit[] = Bool(size)
        out_size[] = size.or_else(0)
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_uuid(
    out_has_uuid: _OutPtr[Bool],
    out_uuid: _OutPtr[UInt8],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        ref device = ctx[].unwrap_hal()._device[]
        var uuid = (
            device._core[]
            ._raw[]
            .get_optional_device_property["uuid", SIMD[DType.uint8, 16]](
                device._core[]._handle
            )
        )
        out_has_uuid[] = Bool(uuid)
        if case .some(bytes) = uuid:
            out_uuid.unsafe_store[16](bytes)
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_maxContextsPerDevice(
    out_has_limit: _OutPtr[Bool],
    out_limit: _OutPtr[Int64],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        var limit = ctx[].unwrap_hal()._device[].max_contexts_per_device()
        out_has_limit[] = Bool(limit)
        out_limit[] = Int64(limit.or_else(0))
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_isCompatible(
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> Bool:
    return ctx[].is_compatible()


@export
def MojoHAL_DeviceContext_getName(
    out_name: _OutPtr[Pointer[c_char, MutUnsafeUntrackedOrigin]],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        out_name[] = _alloc_cstr(ctx[].device().get_name())
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_getApi(
    out_api: _OutPtr[Pointer[c_char, MutUnsafeUntrackedOrigin]],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    # The concrete device API ("cuda"/"hip"/"metal"/"cpu"), as opposed to the
    # generic "gpu" a caller may have requested at creation time. `api()` does
    # not raise.
    out_api[] = _alloc_cstr(ctx[].api())
    return None


@export
def MojoHAL_DeviceContext_id(ctx: _DeviceContextBoxPtr) abi(.c) -> Int64:
    # Field read, bypassing `id()` (which raises only for signature parity).
    return ctx[].unwrap_hal()._device[]._core[].id


@export
def MojoHAL_DeviceContext_canAccess(
    ctx: _DeviceContextBoxPtr,
    peer: _DeviceContextBoxPtr,
) abi(.c) -> Bool:
    comptime assert not use_legacy_backend(), "HAL backend only"
    # The C++ signature has no error channel; a failed query is "no".
    comptime if try_default_accelerator_succeeds():
        try:
            return (
                DeviceContext[](try_cast_target=ctx[])
                .device()
                .can_access_peer(
                    DeviceContext[](try_cast_target=peer[]).device()
                )
            )
        except:
            return False
    else:
        return False


@export
def MojoHAL_DeviceContext_bytesToAllocationEnd(
    out_bytes: _OutPtr[UInt64],
    ctx: _DeviceContextBoxPtr,
    buf: _DeviceBufferBoxPtr,
    offset: UInt64,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    out_bytes[] = 0
    comptime if try_default_accelerator_succeeds():
        # Another target's device, such as the host CPU, cannot answer.
        if ctx[].api() != DeviceContext[]._default_api():
            return None
        var hal: DeviceContext[]._HAL
        try:
            hal = DeviceContext[](try_cast_target=ctx[]).unwrap_hal()
        except e:
            return _err_cstr(String(e))
        comptime Ext = type_of(hal._context[].extensions())
        comptime if Ext.has[RawPluginAllocationRange]():
            ref hal_ctx = hal._context[]
            if case .some(group) = try_extension[RawPluginAllocationRange](
                hal_ctx.extensions()
            ):
                var hal_buf = buf[].unwrap_hal()
                try:
                    out_bytes[] = group.bytes_to_allocation_end(
                        hal_ctx.raw_driver()[],
                        hal_ctx.handle(),
                        hal_buf._inner[]._buffer._core._handle,
                        offset,
                    )
                except e:
                    return _err_cstr(String(e))
                # Zero means "cannot answer" to the caller, so a plugin that
                # answers zero is broken, not unsupported.
                if out_bytes[] == 0:
                    return _err_cstr(
                        String(
                            "the plugin reported no bytes to the allocation end"
                        )
                    )
    return None


@export
def MojoHAL_DeviceContext_getMemoryInfo(
    out_free: _OutPtr[UInt64],
    out_total: _OutPtr[UInt64],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        # The raw HAL context, not `DeviceContext.get_memory_info`, which
        # raises on `M_DRIVER_MEMORY_UNKNOWN` instead of passing it to C++.
        var info = ctx[].unwrap_hal()._context[].get_memory_info()
        out_free[] = info[0]
        out_total[] = info[1]
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_getAttribute(
    out_value: _OutPtr[Int32],
    ctx: _DeviceContextBoxPtr,
    attr: Int32,
) abi(.c) -> _CString[]:
    # `attr` is a CUDA-style `CUdevice_attribute` code (the values of
    # `DeviceAttribute`); the plugin translates it to its native equivalent.
    try:
        out_value[] = Int32(ctx[].device().get_attribute(DeviceAttribute(attr)))
        return None
    except e:
        return _err_cstr(String(e))


# ===---------------------------------------------------------------------=== #
# Sub-buffers / ownership / memmap
# ===---------------------------------------------------------------------=== #


@export
def MojoHAL_HostBuffer_createSubBuffer(
    out_buf: _OutPtr[_DeviceBufferBoxPtr],
    parent: _DeviceBufferBoxPtr,
    byte_offset: UInt64,
    byte_size: UInt64,
) abi(.c) -> _CString[]:
    # Host boxes carry a `HostBuffer` (see MojoHAL_HostBuffer_release), but the
    # C++ side boxes every sub-buffer as a `DeviceBuffer`, so the view is a
    # plain `DeviceBuffer` over the pinned host region (host-pinned memory is
    # device-visible) rather than `HostBuffer.create_sub_buffer`'s `HostBuffer`.
    ref parent_buf = parent.unsafe_bitcast[HostBuffer[.uint8]]()[]
    var parent_size = UInt64(len(parent_buf))
    if byte_size > parent_size or parent_size - byte_size < byte_offset:
        return _err_cstr("offset, len and elem_size are out of range")
    try:
        var view = DeviceBuffer[.uint8](
            parent_buf.unwrap_hal()._ctx,
            parent_buf.unsafe_ptr().unsafe_offset(Int(byte_offset)),
            Int(byte_size),
            owning=False,
        )
        # The view's wrapper is non-owning; retaining the parent's inner keeps
        # the pinned allocation alive for the view's lifetime.
        view.unwrap_hal()._inner[]._parent = _HALBufferInner.Parent(
            parent_buf.unwrap_hal()._inner
        )
        var boxed = alloc(Layout[DeviceBuffer[.uint8]].single())
        boxed.unsafe_ptr().unsafe_write(view^)
        out_buf[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceBuffer_createSubBuffer(
    out_buf: _OutPtr[_DeviceBufferBoxPtr],
    out_ptr: _OutPtr[_RawMemoryPtr],
    parent: _DeviceBufferBoxPtr,
    byte_offset: UInt64,
    byte_size: UInt64,
) abi(.c) -> _CString[]:
    # The returned box is a non-owning view into the parent allocation; the
    # C++ DeviceBuffer holds a reference to its parent to keep it alive.
    ref parent_buf = parent[]
    var parent_size = UInt64(len(parent_buf))
    if byte_size > parent_size or parent_size - byte_size < byte_offset:
        return _err_cstr("offset, len and elem_size are out of range")
    try:
        var view = DeviceBuffer[.uint8](
            parent_buf.unwrap_hal()._ctx,
            parent_buf.unwrap_hal()._device_ptr.unsafe_offset(Int(byte_offset)),
            Int(byte_size),
            owning=False,
        )
        # The plugin may have given the view an address of its own.
        out_ptr[] = view.unwrap_hal()._device_ptr
        var boxed = alloc(Layout[DeviceBuffer[.uint8]].single())
        boxed.unsafe_ptr().unsafe_write(view^)
        out_buf[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_reassignWait(
    dst_ctx: _DeviceContextBoxPtr,
    src_ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    # Ordering half of DeviceBuffer::reassignOwnershipTo: the destination
    # context waits for all work enqueued on the source context, after which
    # the C++ shim rebinds the buffer's context reference.
    try:
        dst_ctx[].enqueue_wait_for(src_ctx[])
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_sameStream(
    a: _DeviceContextBoxPtr,
    b: _DeviceContextBoxPtr,
) abi(.c) -> Bool:
    # A `selectStream` view shares its context's stream: compare streams.
    return a[].unwrap_hal()._stream is b[].unwrap_hal()._stream


# A memmapped file wrapped as a host-visible buffer view; munmaps on release.
@fieldwise_init
struct _MmapBox(Movable):
    # `view` MUST stay the first field: MojoHAL_DeviceBuffer_createSubBuffer
    # bitcasts buffer boxes to `DeviceBuffer[DType.uint8]`, which reads the
    # leading view of an `_MmapBox` parent.
    var view: DeviceBuffer[.uint8]
    var base: _RawMemoryPtr
    var length: UInt64


@export
def MojoHAL_DeviceContext_memmapFile(
    out_buf: _OutPtr[_DeviceBufferBoxPtr],
    out_ptr: _OutPtr[_RawMemoryPtr],
    out_size: _OutPtr[UInt64],
    ctx: _DeviceContextBoxPtr,
    path: Pointer[mut=False, c_char, ImmUnsafeUntrackedOrigin],
) abi(.c) -> _CString[]:
    # Mirrors CpuDeviceContext::memmapFileImpl: read-only mapping of the whole
    # file; the mapping is released (munmap) when the buffer box is released.
    comptime O_RDONLY = Int32(0)
    comptime PROT_READ = Int32(1)
    comptime MAP_PRIVATE = Int32(2)
    comptime SEEK_END = Int32(2)

    var fd = external_call["open", Int32](path, O_RDONLY)
    if fd < 0:
        return _err_cstr(
            String("failed to open file: ", String(unsafe_from_utf8_ptr=path))
        )
    var size = external_call["lseek", Int64](fd, Int64(0), SEEK_END)
    if size < 0:
        _ = external_call["close", Int32](fd)
        return _err_cstr("failed to query file size")
    # NULL address hint, modeled as Optional's null niche.
    var no_hint = Optional[Pointer[NoneType, MutUnsafeUntrackedOrigin]](None)
    var base = external_call["mmap", _RawMemoryPtr](
        no_hint,
        UInt64(size),
        PROT_READ,
        MAP_PRIVATE,
        fd,
        Int64(0),
    )
    # The mapping holds its own reference to the file.
    _ = external_call["close", Int32](fd)
    if Int(base) == -1:  # MAP_FAILED
        return _err_cstr("failed to mmap file")

    try:
        var view = DeviceBuffer[.uint8](ctx[], base, Int(size), owning=False)
        var boxed = alloc(Layout[_MmapBox].single())
        boxed.unsafe_ptr().unsafe_write(_MmapBox(view^, base, UInt64(size)))
        out_buf[] = boxed^.unsafe_leak().unsafe_bitcast[DeviceBuffer[.uint8]]()
        out_ptr[] = base
        out_size[] = UInt64(size)
        return None
    except e:
        _ = external_call["munmap", Int32](base, UInt64(size))
        return _err_cstr(String(e))


@export
def MojoHAL_MmapBuffer_release(buf: _DeviceBufferBoxPtr) abi(.c):
    var boxed = buf.unsafe_bitcast[_MmapBox]()
    var base = boxed[].base
    var length = boxed[].length
    boxed.unsafe_deinit_pointee()
    dealloc(
        ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
            Layout[_MmapBox].single()
        )
    )
    _ = external_call["munmap", Int32](base, length)


@fieldwise_init
struct _HostRegisterBox(Movable):
    # `view` MUST stay the first field, for the same reason as `_MmapBox`'s.
    var view: DeviceBuffer[.uint8]
    var ctx: DeviceContext[]
    var memory: MemoryHandle

    def unregister(deinit self) raises:
        # The view wraps the registered address, so it goes first.
        _ = self.view^
        var hal = self.ctx.unwrap_hal()
        comptime Ext = type_of(hal._context[].extensions())
        comptime if Ext.has[RawPluginHostRegister]():
            ref hal_ctx = hal._context[]
            if case .some(group) = try_extension[RawPluginHostRegister](
                hal_ctx.extensions()
            ):
                group.unregister(
                    hal_ctx._core[]._raw[], hal_ctx._core[]._handle, self.memory
                )


@export
def MojoHAL_DeviceContext_wrapHostMemory(
    out_buf: _OutPtr[_DeviceBufferBoxPtr],
    out_ptr: _OutPtr[_RawMemoryPtr],
    ctx: _DeviceContextBoxPtr,
    host_ptr: _RawMemoryPtr,
    byte_size: UInt64,
    flags: UInt32,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    comptime if try_default_accelerator_succeeds():
        try:
            # Another target's context raises here instead of taking this
            # target's extensions.
            var device_ctx = DeviceContext[](try_cast_target=ctx[])
            var hal = device_ctx.unwrap_hal()
            comptime Ext = type_of(hal._context[].extensions())
            if flags & ~Ext.HostRegisterFlags:
                return _err_cstr(
                    "registration flags are not supported on this device"
                )
            comptime if Ext.has[RawPluginHostRegister]():
                ref hal_ctx = hal._context[]
                if case .some(group) = try_extension[RawPluginHostRegister](
                    hal_ctx.extensions()
                ):
                    var memory = group.register(
                        hal_ctx._core[]._raw[],
                        hal_ctx._core[]._handle,
                        host_ptr.unsafe_bitcast[NoneType](),
                        byte_size,
                        flags,
                    )
                    var view: DeviceBuffer[.uint8]
                    try:
                        var device_addr = (
                            hal_ctx._core[]
                            ._raw[]
                            .get_memory_property["address", UInt64](memory)
                        )
                        var device_ptr = _RawMemoryPtr(
                            unsafe_from_address=Int(device_addr)
                        )
                        view = DeviceBuffer[.uint8](
                            ctx[], device_ptr, Int(byte_size), owning=False
                        )
                        out_ptr[] = device_ptr
                    except e:
                        group.unregister(
                            hal_ctx._core[]._raw[],
                            hal_ctx._core[]._handle,
                            memory,
                        )
                        raise e^
                    var boxed = alloc(Layout[_HostRegisterBox].single())
                    boxed.unsafe_ptr().unsafe_write(
                        _HostRegisterBox(view^, device_ctx^, memory)
                    )
                    out_buf[] = (
                        boxed
                        ^.unsafe_leak().unsafe_bitcast[DeviceBuffer[.uint8]]()
                    )
                    return None
        except e:
            return _err_cstr(String(e))
    return _err_cstr("wrapHostMemory is not supported on this device")


@export
def MojoHAL_HostRegisterBuffer_release(
    buf: _DeviceBufferBoxPtr,
) abi(.c) -> _CString[]:
    comptime if try_default_accelerator_succeeds():
        var boxed = buf.unsafe_bitcast[_HostRegisterBox]()
        var registered = boxed.unsafe_take_pointee()
        dealloc(
            ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
                Layout[_HostRegisterBox].single()
            )
        )
        try:
            registered^.unregister()
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _unsupported_cstr("host_register_release")


@export
def MojoHAL_DeviceContext_exportDmaBuf(
    out_fd: _OutPtr[Int32],
    ctx: _DeviceContextBoxPtr,
    buf: _DeviceBufferBoxPtr,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    out_fd[] = -1
    comptime if try_default_accelerator_succeeds():
        # Another target's device, such as the host CPU, cannot export.
        if ctx[].api() != DeviceContext[]._default_api():
            return None
        var hal: DeviceContext[]._HAL
        try:
            hal = DeviceContext[](try_cast_target=ctx[]).unwrap_hal()
        except e:
            return _err_cstr(String(e))
        comptime Ext = type_of(hal._context[].extensions())
        comptime if Ext.has[RawPluginDmabufExport]():
            ref hal_ctx = hal._context[]
            if case .some(group) = try_extension[RawPluginDmabufExport](
                hal_ctx.extensions()
            ):
                var hal_buf = buf[].unwrap_hal()
                ref memory = hal_buf._inner[]._buffer
                try:
                    out_fd[] = group.export_dmabuf(
                        hal_ctx.raw_driver()[],
                        hal_ctx.handle(),
                        M_driver_memory_view(
                            memory._core._handle, 0, memory._core.byte_size
                        ),
                    )
                except e:
                    if e.status != STATUS_UNSUPPORTED:
                        return _err_cstr(String(e))
    return None


# ===---------------------------------------------------------------------=== #
# Streams / events / thread binding
# ===---------------------------------------------------------------------=== #


@export
def MojoHAL_DeviceContext_stream(
    out_stream: _OutPtr[_DeviceStreamBoxPtr],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    var hal_ctx = ctx[].unwrap_hal()
    var stream = DeviceStream.Unknown(
        _impl=_HALDeviceStream(ctx[], hal_ctx._stream)
    )
    var boxed = alloc(Layout[DeviceStream.Unknown].single())
    boxed.unsafe_ptr().unsafe_write(stream^)
    out_stream[] = boxed^.unsafe_leak()
    return None


@export
def MojoHAL_DeviceContext_streamPriorityRange(
    out_least: _OutPtr[Int32],
    out_greatest: _OutPtr[Int32],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        var r = ctx[].stream_priority_range()
        out_least[] = Int32(r.least)
        out_greatest[] = Int32(r.greatest)
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_createStream(
    out_stream: _OutPtr[_DeviceStreamBoxPtr],
    ctx: _DeviceContextBoxPtr,
    priority: Int32,
) abi(.c) -> _CString[]:
    try:
        var stream = ctx[].create_stream(priority=Int(priority))
        var boxed = alloc(Layout[DeviceStream.Unknown].single())
        boxed.unsafe_ptr().unsafe_write(stream^)
        out_stream[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_withStream(
    out_ctx: _OutPtr[_DeviceContextBoxPtr],
    ctx: _DeviceContextBoxPtr,
    stream: _DeviceStreamBoxPtr,
) abi(.c) -> _CString[]:
    # A copy of `ctx` whose current stream is `stream` — backs the
    # `DeviceContext::selectStream` view on the C++ side.
    var hal_view = ctx[].unwrap_hal()
    comptime assert not use_legacy_backend(), "HAL backend only"
    hal_view._stream = stream[].unwrap_hal()._stream
    var boxed = alloc(Layout[DeviceContext.Unknown].single())
    boxed.unsafe_ptr().unsafe_write(DeviceContext.Unknown(_impl=hal_view^))
    out_ctx[] = boxed^.unsafe_leak()
    return None


@export
def MojoHAL_DeviceStream_release(stream: _DeviceStreamBoxPtr) abi(.c):
    var boxed = stream
    boxed.unsafe_deinit_pointee()
    dealloc(
        ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
            Layout[DeviceStream.Unknown].single()
        )
    )


@export
def MojoHAL_DeviceStream_synchronize(
    stream: _DeviceStreamBoxPtr,
) abi(.c) -> _CString[]:
    try:
        stream[].synchronize()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceStream_waitForEvent(
    stream: _DeviceStreamBoxPtr,
    event: _DeviceEventBoxPtr,
) abi(.c) -> _CString[]:
    try:
        stream[].enqueue_wait_for(event[])
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceStream_nativeHandle(
    out_handle: _OutPtr[_RawMemoryPtr],
    stream: _DeviceStreamBoxPtr,
) abi(.c) -> _CString[]:
    try:
        out_handle[] = (
            stream[]
            ._native_stream()
            .unsafe_bitcast[Byte]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceEvent_isReady(
    out_ready: _OutPtr[Bool],
    event: _DeviceEventBoxPtr,
) abi(.c) -> _CString[]:
    try:
        var ev = event
        if not ev[].unwrap_hal()._event[]:
            # An unrecorded event reports ready, matching the legacy
            # backends (cuEventQuery on a fresh event succeeds).
            out_ready[] = True
        else:
            out_ready[] = ev[].unwrap_hal()._event[].value().is_ready()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_eventCreate(
    out_event: _OutPtr[_DeviceEventBoxPtr],
    ctx: _DeviceContextBoxPtr,
    record: Bool,
) abi(.c) -> _CString[]:
    # `record=True` creates an event already recorded on the context's stream
    # (DeviceContext::enqueueEvent); `record=False` creates an unrecorded event
    # (DeviceContext::eventCreate).
    try:
        var event: DeviceEvent
        if record:
            event = DeviceEvent(ctx[])
        else:
            event = ctx[].create_event()
        var boxed = alloc(Layout[DeviceEvent].single())
        boxed.unsafe_ptr().unsafe_write(event^)
        out_event[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceEvent_release(event: _DeviceEventBoxPtr) abi(.c):
    var boxed = event
    boxed.unsafe_deinit_pointee()
    dealloc(
        ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
            Layout[DeviceEvent].single()
        )
    )


@export
def MojoHAL_DeviceEvent_synchronize(
    event: _DeviceEventBoxPtr,
) abi(.c) -> _CString[]:
    try:
        event[].synchronize()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_enqueueEventRecord(
    ctx: _DeviceContextBoxPtr,
    event: _DeviceEventBoxPtr,
) abi(.c) -> _CString[]:
    try:
        ctx[].stream().record_event(event[])
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_enqueueWaitForEvent(
    ctx: _DeviceContextBoxPtr,
    event: _DeviceEventBoxPtr,
) abi(.c) -> _CString[]:
    try:
        ctx[].stream().enqueue_wait_for(event[])
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_bindToCurrentThread(
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    try:
        ctx[].unwrap_hal()._context[].set_current()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContext_pushContext(
    out_scope: _OutPtr[_DeviceContextScopeBoxPtr],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    # Saves the calling thread's current driver context and makes `ctx`'s
    # current; restored by MojoHAL_DeviceContextScope_pop.
    try:
        var pushed = ctx[].push_context()
        var boxed = alloc(
            Layout[_DeviceContextScope[CompilationTarget._unknown()]].single()
        )
        var ptr = boxed.unsafe_ptr()
        ptr.unsafe_write(pushed^)
        try:
            _ = ptr[].__enter__()
        except e:
            ptr.unsafe_deinit_pointee()
            dealloc(boxed^)
            return _err_cstr(String(e))
        out_scope[] = boxed^.unsafe_leak()
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceContextScope_pop(scope: _DeviceContextScopeBoxPtr) abi(.c):
    var boxed = scope
    try:
        boxed[].__exit__()
    except e:
        print("warning: restoring driver context failed:", e)
    boxed.unsafe_deinit_pointee()
    dealloc(
        ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
            Layout[_DeviceContextScope[CompilationTarget._unknown()]].single()
        )
    )


@export
def MojoHAL_DeviceContext_getDLPackStream(
    out_stream: _OutPtr[Int],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> Bool:
    # Returns False when the backend exposes no native stream handle (the C++
    # shim maps that to std::nullopt).
    try:
        # DLPack takes the stream as an integer. The context keeps the stream
        # alive, so the address outlives the temporary `DeviceStream`.
        out_stream[] = Int(ctx[].stream()._native_stream())
        return True
    except:
        return False


# ===---------------------------------------------------------------------=== #
# Completion flags / host-value waits
# ===---------------------------------------------------------------------=== #


@export
def MojoHAL_DeviceContext_allocateCompletionFlag(
    out_flag: _OutPtr[_CompletionFlagBoxPtr],
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    comptime if try_default_accelerator_succeeds():
        try:
            var flag = ArcPointer(
                _CompletionFlagBox(DeviceContext[](try_cast_target=ctx[]))
            )
            var boxed = alloc(Layout[ArcPointer[_CompletionFlagBox]].single())
            boxed.unsafe_ptr().unsafe_write(flag^)
            out_flag[] = boxed^.unsafe_leak()
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _unsupported_cstr("allocate_completion_flag")


@export
def MojoHAL_DeviceContext_supportsCompletionFlags(
    ctx: _DeviceContextBoxPtr,
) abi(.c) -> Bool:
    comptime assert not use_legacy_backend(), "HAL backend only"
    comptime if try_default_accelerator_succeeds():
        try:
            return DeviceContext[](try_cast_target=ctx[]).supports_flag_wait()
        except:
            return False
    else:
        return False


@export
def MojoHAL_CompletionFlag_release(flag: _CompletionFlagBoxPtr) abi(.c):
    comptime if try_default_accelerator_succeeds():
        var boxed = flag
        _ = boxed.unsafe_take_pointee()
        dealloc(
            ThinAllocation(unsafe_owned_ptr=boxed).unsafe_with_layout(
                Layout[ArcPointer[_CompletionFlagBox]].single()
            )
        )
    else:
        pass


@export
def MojoHAL_CompletionFlag_signal(
    flag: _CompletionFlagBoxPtr, value: UInt64
) abi(.c) -> _CString[]:
    comptime if try_default_accelerator_succeeds():
        try:
            flag[][].signal(value)
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _err_cstr(
            String(
                (
                    "CompletionFlag.signal is not supported for unknown"
                    " default accelerator '"
                ),
                _accelerator_arch(),
                "'",
            )
        )


@export
def MojoHAL_CompletionFlag_load(
    flag: _CompletionFlagBoxPtr, out_value: _OutPtr[UInt64]
) abi(.c) -> _CString[]:
    comptime if try_default_accelerator_succeeds():
        try:
            out_value[] = flag[][].load()
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _err_cstr(
            String(
                (
                    "CompletionFlag.load is not supported for unknown"
                    " default accelerator '"
                ),
                _accelerator_arch(),
                "'",
            )
        )


@export
def MojoHAL_CompletionFlag_reset(
    flag: _CompletionFlagBoxPtr,
) abi(.c) -> _CString[]:
    comptime if try_default_accelerator_succeeds():
        try:
            flag[][].reset()
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _err_cstr(
            String(
                (
                    "CompletionFlag.reset is not supported for unknown"
                    " default accelerator '"
                ),
                _accelerator_arch(),
                "'",
            )
        )


@export
def MojoHAL_DeviceStream_launchHostFunc(
    stream: _DeviceStreamBoxPtr,
    func: def(OpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None,
    user_data: OpaquePointer[MutUnsafeUntrackedOrigin],
) abi(.c) -> _CString[]:
    try:
        stream[].unwrap_hal()._stream[].enqueue_host_func(func, user_data)
        return None
    except e:
        return _err_cstr(String(e))


@export
def MojoHAL_DeviceStream_waitOnFlag(
    stream: _DeviceStreamBoxPtr,
    flag: _CompletionFlagBoxPtr,
    value: UInt64,
) abi(.c) -> _CString[]:
    comptime assert not use_legacy_backend(), "HAL backend only"
    comptime if try_default_accelerator_succeeds():
        try:
            flag[][].wait(
                DeviceStream[](try_cast_target=stream[]).unwrap_hal(), value
            )
            return None
        except e:
            return _err_cstr(String(e))
    else:
        return _unsupported_cstr("wait_on_flag")
