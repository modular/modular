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
"""QAIC QShim device runtime bindings for Mojo.

This module provides Mojo bindings for the Qualcomm AI Cloud (QAIC) QShim
device runtime API. These functions are available to device code running on
the Hexagon DSP within QAIC accelerators.

The QShim API provides low-level access to:
- Thread synchronization primitives
- DMA (Direct Memory Access) operations for efficient data movement
- VTCM (Vector Tightly Coupled Memory) management
- Hardware random number generation
- Profiling and logging utilities
- Execution context information (core/thread IDs)

IMPORTANT: These functions are only callable from device code compiled for
the QAIC target (hexagon-unknown-linux-musl). They will not work in host code.
"""

from std.ffi import external_call

from std.collections.string.string_span import _get_kgen_string
from std.sys.intrinsics import llvm_intrinsic

from qaic_sdk.device.jit_qshim_api import (
    AIC_JIT_UDMA_DESC_TYPE_2D,
    AIC_JIT_UDMA_DESC_TYPE_2D_EXT_VA,
    AIC_JIT_UDMA_DESC_TYPE_2D_WIDE,
    AIC_JIT_UDMA_DESC_TYPE_2D_WIDE_EXT_VA,
    AIC_JIT_UDMA_DESC_TYPE_CONST_FILL,
    AicJit2DUdmaDescParams,
    INVALID_UDMA_HANDLE,
    LOG_MASK_DEBUG,
    LOG_MASK_ERROR,
    LOG_MASK_FATAL,
    LOG_MASK_INFO,
    LOG_MASK_WARN,
    QSHIM_QUERY_HMX_THREAD_ID,
    QSHIM_QUERY_NUM_CORES,
    QSHIM_QUERY_NUM_HVX_UNITS,
    QSHIM_QUERY_NUM_THREADS,
    QSHIM_QUERY_VTCM_SIZE,
    QShim2DUdmaDescAttrs,
    QShimThreadSyncStruct,
    QShimUdmaDescCommonAttrs,
)


# ===-----------------------------------------------------------------------===#
# AicJitPtr ABI helper (SDK 1.23+)
# ===-----------------------------------------------------------------------===#


comptime AicJitPtr = UInt64
"""A device address as the qshim ABI passes it: `uint64_t`, so that AI 200
can use 64-bit addresses.

Build one from a pointer with `to_aic_jit_ptr`. Any `UInt64` type-checks,
but `UInt64(Int(p))` sign-extends a 32-bit NSP address at or above
`0x80000000`.
"""


@inline(.always)
def to_aic_jit_ptr(p: ImmPointer[UInt8, _]) -> AicJitPtr:
    """Widens a device pointer to the `AicJitPtr` (`uint64_t`) qshim ABI.

    SDK 1.23 changed every qshim pointer parameter from `void *` to
    `AicJitPtr`, which is a `uint64_t` (to support 64-bit AI 200 addressing).
    The NSP address space is 32-bit, so the address lives in the low 32 bits
    and the high 32 bits are zero: truncate to 32 bits, then zero-extend to
    64. Passing a bare 32-bit pointer instead of a 64-bit value would
    misalign the register pair the callee reads for the `uint64_t` argument.
    """
    return AicJitPtr(UInt32(Int(p)))


# ===-----------------------------------------------------------------------===#
# Thread Synchronization
# ===-----------------------------------------------------------------------===#


def qshim_create_thread_sync_point[
    thread_mask: Int32, name: StaticString = "_sync_point"
]() -> Pointer[QShimThreadSyncStruct, MutUnsafeUntrackedOrigin]:
    """Creates a `QShimThreadSyncStruct` in kernel global memory.

    Allocates the sync struct using `pop.global_alloc` with an initializer
    so `thread_mask` is placed in the `.data` section at compile time,
    eliminating the per-thread runtime store.

    Parameters:
        thread_mask: The threads to synchronize, one bit per thread ID;
            `0x1F` covers threads 0-4.
        name: Symbol name of the struct. Calls with the same name share one
            struct.

    Returns:
        Pointer to an initialized `QShimThreadSyncStruct` in global memory.

    Example:
        ```mojo
        var sync_ptr = qshim_create_thread_sync_point[thread_mask=0x1F]()
        _ = qshim_sync_threads(thread_id, sync_ptr)
        ```
    """
    return {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string[name, "._aic_syncpoint"](),
            count=Int(1).__mlir_index__(),
            _type=Pointer[
                QShimThreadSyncStruct, MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=Int(4).__mlir_index__(),
            initializer=QShimThreadSyncStruct(thread_mask=thread_mask, data=0),
        ]()
    }


@inline(.always)
def qshim_sync_threads(
    thread_id: UInt32,
    sync_point: MutPointer[QShimThreadSyncStruct, _],
) -> UInt32:
    """Synchronizes multiple HVX threads at a barrier.

    All threads specified in the sync_point's thread_mask must call this
    function. Threads block until all participating threads reach the barrier,
    then all are released simultaneously.

    Args:
        thread_id: The calling thread's ID (0-4 on hexagonv68).
        sync_point: Pointer to a shared QShimThreadSyncStruct in global memory.
            The thread_mask field specifies which threads participate.

    Returns:
        0 on success, non-zero on error (null pointer or zero thread_mask).

    Example:
        ```mojo
        def my_kernel(entry_config: ..., pointer_array: ...) -> UInt32:
            var tid = entry_config[].thread_id

            # Allocate sync point in kernel global memory
            var sync_ptr = qshim_create_thread_sync_point[thread_mask=0x1F]()

            # Phase 1: Each thread does independent work
            do_work_phase1()

            # Barrier: Wait for all threads
            _ = qshim_sync_threads(tid, sync_ptr)

            # Phase 2: All threads continue together
            do_work_phase2()
            return 0
        ```

    When to use:
        - Coordinating multi-phase algorithms where all threads must complete
          one phase before starting the next.
        - Ensuring data written by one thread is visible to others.
        - Implementing producer-consumer patterns within a kernel.

    Performance note:
        Thread synchronization has overhead. Minimize sync points when possible
        by restructuring algorithms to reduce inter-thread dependencies.
    """
    return external_call[
        "qshimSyncThreads",
        UInt32,
    ](thread_id, sync_point)


# ===-----------------------------------------------------------------------===#
# DMA Operations
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_linear_udma_submit[
    attrs_origin: MutOrigin
](
    thread_id: UInt32,
    src: AicJitPtr,
    size: UInt32,
    dst: AicJitPtr,
    udma_desc_attrs: Optional[
        MutPointer[QShimUdmaDescCommonAttrs, attrs_origin]
    ],
    require_handle: Bool,
    status: MutPointer[UInt32, _],
) -> UInt32:
    """Submits a linear (1D) DMA transfer request.

    Initiates an asynchronous memory copy from src to dst. The transfer runs
    in the background while the thread continues execution.

    Parameters:
        attrs_origin: The origin of `udma_desc_attrs`. Inferred from a
            pointer argument; name it explicitly when passing `None`.

    Args:
        thread_id: The calling thread's ID.
        src: Source memory address.
        size: Number of bytes to transfer.
        dst: Destination memory address.
        udma_desc_attrs: Optional ordering attributes for the transfer;
            `None` keeps the defaults.
        require_handle: If True, returns a handle that can be waited on with
            qshim_udma_wait(). If False, returns INVALID_UDMA_HANDLE.
        status: Output pointer for submission status (0 = success).

    Returns:
        UDMA handle if require_handle is True and submission succeeds,
        otherwise INVALID_UDMA_HANDLE.

    Example:
        ```mojo
        var status: UInt32 = 0

        # Start async DMA transfer
        var handle = qshim_linear_udma_submit[MutUnsafeUntrackedOrigin](
            thread_id,
            to_aic_jit_ptr(src_ptr),
            1024,  # Transfer 1KB
            to_aic_jit_ptr(dst_ptr),
            None,  # No special attrs
            True,  # We want to wait on this
            Pointer(to=status),
        )

        if status == 0:
            # Do other work while DMA runs...
            do_computation()

            # Wait for DMA to complete
            _ = qshim_udma_wait(handle)
        ```

    When to use:
        - Moving data between DDR and VTCM (fast on-chip memory).
        - Prefetching data for upcoming computations.
        - Double-buffering: process one buffer while loading the next.
        - Any large memory copy where you can overlap with computation.

    Performance tips:
        - Align src and dst to 128 bytes for best performance.
        - Use VTCM as destination for data that will be accessed repeatedly.
        - Start DMA early to hide latency behind computation.
    """
    return external_call[
        "qshimLinearUdmaSubmit",
        UInt32,
    ](
        thread_id,
        src,
        size,
        dst,
        udma_desc_attrs,
        require_handle,
        status,
    )


@inline(.always)
def qshim_2d_udma_submit[
    common_origin: MutOrigin, //
](
    thread_id: UInt32,
    src: AicJitPtr,
    dst: AicJitPtr,
    udma_desc_attrs: MutPointer[QShim2DUdmaDescAttrs[common_origin], _],
    require_handle: Bool,
    status: MutPointer[UInt32, _],
) -> UInt32:
    """Submits a 2D DMA transfer request.

    Transfers a rectangular region of memory with potentially different source
    and destination strides. Useful for matrix operations and image processing
    where data layouts differ between source and destination.

    Args:
        thread_id: The calling thread's ID.
        src: Source memory address (top-left corner of region).
        dst: Destination memory address (top-left corner).
        udma_desc_attrs: Pointer to 2D descriptor attributes specifying
            width, height, and stride values. Required (cannot be null).
        require_handle: If True, returns a waitable handle.
        status: Output pointer for submission status.

    Returns:
        UDMA handle if require_handle is True and submission succeeds,
        otherwise INVALID_UDMA_HANDLE.

    Example:
        ```mojo
        # Transfer a 64x32 tile from a larger matrix
        var attrs = QShim2DUdmaDescAttrs[](
            desc_type_reserved=0,
            height_width=(32 << 16) | (64 * 4),  # 32 rows, 64 floats = 256 bytes
            dest_stride_src_stride=(256 << 16) | 4096,  # dst packed, src has 1024-float stride
            reserved=0,
            common_attrs={},
        )

        var status: UInt32 = 0
        var handle = qshim_2d_udma_submit(
            thread_id, to_aic_jit_ptr(src_ptr), to_aic_jit_ptr(dst_ptr),
            Pointer(to=attrs), True, Pointer(to=status)
        )
        ```

    When to use:
        - Extracting tiles from larger matrices for tiled computation.
        - Converting between row-major and column-major layouts.
        - Copying image regions with padding/cropping.
        - Gathering scattered data into contiguous VTCM buffers.
    """
    return external_call[
        "qshim2DUdmaSubmit",
        UInt32,
    ](
        thread_id,
        src,
        dst,
        udma_desc_attrs,
        require_handle,
        status,
    )


@inline(.always)
def qshim_2d_udma_submit_typed[
    common_origin: MutOrigin, //
](
    thread_id: UInt32,
    src: AicJitPtr,
    dst: AicJitPtr,
    udma_desc_params: MutPointer[AicJit2DUdmaDescParams[common_origin], _],
    require_handle: Bool,
    status: MutPointer[UInt32, _],
) -> UInt32:
    """Submits a typed 2D DMA transfer request.

    Besides the standard 2D geometry of `qshim_2d_udma_submit()`, this API
    reaches the AI200-only descriptor types: EXT_VA, constant fill and wide
    geometry. `udma_desc_params.desc_type` takes one of the
    `AIC_JIT_UDMA_DESC_TYPE_*` constants. AI100 accepts only
    `AIC_JIT_UDMA_DESC_TYPE_2D` and rejects every other type with
    `JIT_DEV_QSHIM_ERROR_UDMA_SUBMIT_UNSUPPORTED_ON_DEVICE`. The SDK header
    `jit_qshim_api.h` lists which descriptor fields each type reads.

    Args:
        thread_id: The calling thread's ID.
        src: Source memory address. Pass 0 for a constant fill, which has no
            source buffer.
        dst: Destination memory address.
        udma_desc_params: Pointer to the descriptor parameters. Required
            (cannot be null).
        require_handle: If True, returns a handle that can be waited on with
            `qshim_udma_wait()`. If False, returns `INVALID_UDMA_HANDLE`.
        status: Output pointer for submission status (0 = success).

    Returns:
        UDMA handle if `require_handle` is True and submission succeeds,
        otherwise `INVALID_UDMA_HANDLE`.

    Example:
        ```mojo
        # Copy a 32x256-byte tile out of a source with a 4096-byte row stride
        var params = AicJit2DUdmaDescParams[](
            desc_type=AIC_JIT_UDMA_DESC_TYPE_2D,
            height=32,
            width=256,
            dest_stride=256,
            src_stride=4096,
            fill_value=0,
            common_attrs={},
        )
        var status: UInt32 = 0
        var handle = qshim_2d_udma_submit_typed(
            thread_id, to_aic_jit_ptr(src_ptr), to_aic_jit_ptr(dst_ptr),
            Pointer(to=params), True, Pointer(to=status)
        )
        ```
    """
    return external_call[
        "qshim2DUdmaSubmitTyped",
        UInt32,
    ](
        thread_id,
        src,
        dst,
        udma_desc_params,
        require_handle,
        status,
    )


@inline(.always)
def hexagon_dm_wait() -> UInt32:
    """Waits until the calling thread's user DMA engine is idle (`Rd=DMWait()`,
    v68+).

    Blocks, in low-power mode, until every DMA this thread issued has completed.
    A DMA that hits a page whose translation is not in the TLB stalls until its
    issuing thread executes a `DMWait` (or the non-blocking `DMPoll`); those
    instructions are where the exception is taken and handled. A thread that
    issues a DMA, such as `qshim_multicast_xfer`, and then only spins on a
    software barrier therefore never lets it finish, so it must wait here.
    Unlike `qshim_udma_wait` this takes no handle and covers all of the
    thread's DMAs.

    Returns:
        DM0, the DMA engine state; 0 when idle.
    """
    return UInt32(
        llvm_intrinsic["llvm.hexagon.Y6.dmwait", Int32, has_side_effect=True]()
    )


@inline(.always)
def qshim_udma_wait(handle: UInt32) -> UInt32:
    """Waits for a DMA transfer to complete.

    Blocks the calling thread until the DMA transfer associated with the
    given handle finishes.

    Args:
        handle: The UDMA handle returned from qshim_linear_udma_submit() or
            qshim_2d_udma_submit().

    Returns:
        0 on success, non-zero on error (including INVALID_UDMA_HANDLE).

    Example:
        ```mojo
        # Submit multiple DMAs
        var handle1 = qshim_linear_udma_submit(tid, src1, size1, dst1, ...)
        var handle2 = qshim_linear_udma_submit(tid, src2, size2, dst2, ...)

        # Do computation while DMAs run
        compute_something()

        # Wait for both to complete
        _ = qshim_udma_wait(handle1)
        _ = qshim_udma_wait(handle2)

        # Now safe to use dst1 and dst2
        ```

    Note:
        Only call this with handles obtained from DMA submit functions where
        require_handle=True. Waiting on INVALID_UDMA_HANDLE returns an error.
    """
    return external_call["qshimUDmaWait", UInt32](handle)


# ===-----------------------------------------------------------------------===#
# VTCM (Vector Tightly Coupled Memory) Management
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_get_base_vtcm_addr() -> Pointer[UInt8, MutAnyOrigin]:
    """Gets the base address of VTCM (Vector Tightly Coupled Memory).

    VTCM is fast on-chip memory accessible to HVX vector operations with
    single-cycle latency. Use it for frequently accessed data.

    Returns:
        Pointer to the start of VTCM memory.

    Example:
        ```mojo
        var vtcm_base = qshim_get_base_vtcm_addr()
        var vtcm_size = qshim_get_vtcm_size()

        # Allocate space in VTCM for a tile
        var tile_offset = 0
        var tile = vtcm_base.offset(tile_offset).unsafe_bitcast[Float32]()

        # DMA data into VTCM
        _ = qshim_linear_udma_submit(tid, ddr_ptr, tile_size, vtcm_base, ...)
        ```

    When to use:
        - Store working data for HVX vector operations.
        - Create scratch buffers for intermediate results.
        - Implement software-managed cache for hot data.

    Warning:
        VTCM is shared among all threads on a core. Coordinate usage to avoid
        conflicts. Use thread_id-based offsets to partition VTCM among threads.
    """
    return external_call["qshimGetBaseVtcmAddr", Pointer[UInt8, MutAnyOrigin]]()


@inline(.always)
def qshim_get_vtcm_size() -> UInt32:
    """Gets the size of VTCM in bytes.

    Returns:
        VTCM size in bytes (8 MiB on hexagonv68, 16 MiB on hexagonv81).

    Example:
        ```mojo
        var vtcm_size = qshim_get_vtcm_size()
        var num_threads = qshim_get_num_threads()

        # Partition VTCM among threads
        var per_thread_vtcm = vtcm_size // Int(num_threads)
        var my_vtcm_offset = Int(thread_id) * per_thread_vtcm
        ```
    """
    # SDK 1.22: individual getters removed from JIT runtime; use qshimQuery.
    var val: Int64 = 0
    _ = external_call[
        "qshimQuery",
        UInt32,
    ](
        UInt32(4), Pointer(to=val)
    )  # DEV_ATTR_QSHIM_VTCM_SIZE = 4
    return UInt32(val)


# ===-----------------------------------------------------------------------===#
# Memory Mapping
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_mmap(
    buf_handle: MutPointer[UInt8, _],
    offset: UInt64,
    size: UInt32,
    flag: UInt32,
    status: MutPointer[UInt32, _],
) -> Optional[Pointer[UInt8, MutAnyOrigin]]:
    """Maps a buffer region into the kernel's virtual address space.

    Maps part of a buffer, named by a handle from the kernel's
    `pointer_array`, and returns its address.

    Args:
        buf_handle: Buffer handle from the pointer_array.
        offset: Offset into the buffer to start mapping.
        size: Size of the region to map in bytes.
        flag: Mapping attributes (e.g., cacheable).
        status: Output pointer for status code (0 = success).

    Returns:
        Virtual address of the mapped region, or `None` on failure.

    Example:
        ```mojo
        var status: UInt32 = 0
        var mapped = qshim_mmap(buf_handle, 0, 4096, 0, Pointer(to=status))
        if case .some(mapped_ptr) = mapped:
            # Access buffer through mapped_ptr
            var data = mapped_ptr.unsafe_bitcast[Float32]()
            # ...

            # Unmap when done
            qshim_unmap(mapped_ptr)
        ```

    When to use:
        - Accessing buffers that weren't pre-mapped by the runtime.
        - Mapping specific regions of large buffers on demand.
        - Working with buffers that require specific caching behavior.

    Note:
        Always call qshim_unmap() when done to release the mapping.
    """
    var va_addr = external_call[
        "qshimMmap",
        UInt64,
    ](buf_handle, offset, size, flag, status)
    if va_addr == 0:
        return None
    return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(va_addr))


@inline(.always)
def qshim_unmap(va_addr: Pointer[UInt8, MutAnyOrigin]):
    """Unmaps a previously mapped buffer region.

    Releases a virtual memory mapping created by qshim_mmap().

    Args:
        va_addr: Virtual address returned by qshim_mmap().

    Example:
        ```mojo
        if case .some(mapped) = qshim_mmap(handle, 0, size, 0, status_ptr):
            # ... use mapped memory ...
            qshim_unmap(mapped)
        ```
    """
    external_call["qshimUnmap", NoneType](to_aic_jit_ptr(va_addr))


# ===-----------------------------------------------------------------------===#
# Profiling and Logging
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_profiling_entry_start(
    thread_id: UInt32, event_name: ImmPointer[UInt8, _]
):
    """Marks the start of a profiling event.

    Records a timestamp for the start of a named event, which appears in
    Chrome trace format profiling output.

    Args:
        thread_id: The calling thread's ID.
        event_name: Name of the profiling event (null-terminated string).

    Example:
        ```mojo
        # Profile a computation section
        qshim_profiling_entry_start(thread_id, "matmul_tile".unsafe_ptr())
        compute_matmul_tile()
        qshim_profiling_entry_end(thread_id, "matmul_tile".unsafe_ptr())
        ```

    When to use:
        - Identifying performance bottlenecks in kernels.
        - Measuring time spent in different algorithm phases.
        - Comparing optimization approaches.

    Note:
        Writing the timestamp has a fixed overhead, so use this sparingly in
        hot paths. Always pair with qshim_profiling_entry_end()
        using the same event name.
    """
    external_call[
        "qshimProfilingEntryStart",
        NoneType,
    ](thread_id, event_name)


@inline(.always)
def qshim_profiling_entry_end(
    thread_id: UInt32, event_name: ImmPointer[UInt8, _]
):
    """Marks the end of a profiling event.

    Records a timestamp for the end of a named event started with
    qshim_profiling_entry_start().

    Args:
        thread_id: The calling thread's ID.
        event_name: Name of the profiling event (must match start event).

    Note:
        Must be called after qshim_profiling_entry_start() with the same
        event_name, otherwise the trace output will be malformed.
    """
    external_call[
        "qshimProfilingEntryEnd",
        NoneType,
    ](thread_id, event_name)


# ===-----------------------------------------------------------------------===#
# Logging
# ===-----------------------------------------------------------------------===#
#
# The qshimLog C function has signature:
#   void qshimLog(uint32_t mask, uint32_t dataCount, const char *formatStr, ...)
#
# Since the Hexagon target doesn't support variadic kgen.pack passing, we provide
# fixed-argument overloads for common use cases (0-4 format arguments).


@inline(.always)
def qshim_log(mask: UInt32, message: ImmPointer[UInt8, _]):
    """Logs a simple message with no format arguments.

    Args:
        mask: Log level mask (e.g., LOG_MASK_ERROR, LOG_MASK_DEBUG).
        message: The message string (null-terminated).

    Note:
        This function is only available in device code on Qualcomm accelerators.
    """
    external_call[
        "qshimLog",
        NoneType,
    ](mask, UInt32(0), message)


@inline(.always)
def qshim_log(mask: UInt32, format_str: ImmPointer[UInt8, _], arg0: UInt32):
    """Logs a formatted message with 1 UInt32 argument.

    Args:
        mask: Log level mask (e.g., LOG_MASK_ERROR, LOG_MASK_DEBUG).
        format_str: C-style format string (null-terminated).
        arg0: First format argument.

    Note:
        This function is only available in device code on Qualcomm accelerators.
        Format specifiers follow C printf conventions (use %u for UInt32).
    """
    external_call[
        "qshimLog",
        NoneType,
    ](mask, UInt32(1), format_str, arg0)


@inline(.always)
def qshim_log(
    mask: UInt32, format_str: ImmPointer[UInt8, _], arg0: UInt32, arg1: UInt32
):
    """Logs a formatted message with 2 UInt32 arguments.

    Args:
        mask: Log level mask (e.g., LOG_MASK_ERROR, LOG_MASK_DEBUG).
        format_str: C-style format string (null-terminated).
        arg0: First format argument.
        arg1: Second format argument.

    Note:
        This function is only available in device code on Qualcomm accelerators.
        Format specifiers follow C printf conventions (use %u for UInt32).
    """
    external_call[
        "qshimLog",
        NoneType,
    ](mask, UInt32(2), format_str, arg0, arg1)


@inline(.always)
def qshim_log(
    mask: UInt32,
    format_str: ImmPointer[UInt8, _],
    arg0: UInt32,
    arg1: UInt32,
    arg2: UInt32,
):
    """Logs a formatted message with 3 UInt32 arguments.

    Args:
        mask: Log level mask (e.g., LOG_MASK_ERROR, LOG_MASK_DEBUG).
        format_str: C-style format string (null-terminated).
        arg0: First format argument.
        arg1: Second format argument.
        arg2: Third format argument.

    Note:
        This function is only available in device code on Qualcomm accelerators.
        Format specifiers follow C printf conventions (use %u for UInt32).
    """
    external_call[
        "qshimLog",
        NoneType,
    ](mask, UInt32(3), format_str, arg0, arg1, arg2)


@inline(.always)
def qshim_log(
    mask: UInt32,
    format_str: ImmPointer[UInt8, _],
    arg0: UInt32,
    arg1: UInt32,
    arg2: UInt32,
    arg3: UInt32,
):
    """Logs a formatted message with 4 UInt32 arguments.

    Args:
        mask: Log level mask (e.g., LOG_MASK_ERROR, LOG_MASK_DEBUG).
        format_str: C-style format string (null-terminated).
        arg0: First format argument.
        arg1: Second format argument.
        arg2: Third format argument.
        arg3: Fourth format argument.

    Note:
        This function is only available in device code on Qualcomm accelerators.
        Format specifiers follow C printf conventions (use %u for UInt32).
    """
    external_call[
        "qshimLog",
        NoneType,
    ](mask, UInt32(4), format_str, arg0, arg1, arg2, arg3)


# ===-----------------------------------------------------------------------===#
# Profiling with Integer Event IDs (PIC-compatible)
# ===-----------------------------------------------------------------------===#
#
# The string-based profiling functions (qshim_profiling_entry_start/end) require
# passing string literal pointers, which generates R_HEX_32_6_X relocations
# incompatible with position-independent code on Hexagon.
#
# These integer-based wrappers provide a PIC-compatible alternative by using
# predefined event ID constants instead of runtime string pointers.


@inline(.always)
def qshim_profiling_start_event(thread_id: UInt32, event_id: UInt32):
    """Marks the start of a profiling event using an integer ID.

    This is a PIC-compatible alternative to qshim_profiling_entry_start that
    avoids string literal relocations by using integer event IDs.

    Args:
        thread_id: The calling thread's ID.
        event_id: Numeric event identifier (user-defined, 0-255 recommended).

    Example:
        ```mojo
        # Define event IDs as constants
        comptime EVENT_LOAD: UInt32 = 0
        comptime EVENT_COMPUTE: UInt32 = 1
        comptime EVENT_STORE: UInt32 = 2

        def my_kernel(...) -> UInt32:
            var tid = entry_config[].thread_id

            qshim_profiling_start_event(tid, EVENT_COMPUTE)
            do_computation()
            qshim_profiling_end_event(tid, EVENT_COMPUTE)
            return 0
        ```

    Note:
        Event IDs appear as numeric values in trace output. Map them to
        meaningful names when analyzing profiling data.
    """
    # Use the underlying profiling API with a minimal static buffer
    # The event_id is encoded as a single-digit string to minimize overhead
    external_call["qshimProfilingEntryStart", NoneType](thread_id, event_id)


@inline(.always)
def qshim_profiling_end_event(thread_id: UInt32, event_id: UInt32):
    """Marks the end of a profiling event using an integer ID.

    This is a PIC-compatible alternative to qshim_profiling_entry_end.

    Args:
        thread_id: The calling thread's ID.
        event_id: Numeric event identifier (must match the start event).
    """
    external_call["qshimProfilingEntryEnd", NoneType](thread_id, event_id)


# ===-----------------------------------------------------------------------===#
# Execution Context Information
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _qshim_query_u8(query_type: UInt32) -> UInt8:
    """Internal helper: call qshimQuery and return result as UInt8."""
    var val: Int64 = 0
    _ = external_call[
        "qshimQuery",
        UInt32,
    ](query_type, Pointer(to=val))
    return UInt8(val)


@inline(.always)
def qshim_get_num_threads() -> UInt8:
    """Gets the number of HVX threads executing the kernel.

    Returns:
        Thread count: 1-5 on hexagonv68.

    Example:
        ```mojo
        var num_threads = Int(qshim_get_num_threads())
        var work_per_thread = total_work // num_threads
        ```

    Note:
        This returns the actual thread count, which may differ from the
        thread_mask used at dispatch time.
    """
    return _qshim_query_u8(1)  # DEV_ATTR_QSHIM_NUM_THREADS


@inline(.always)
def qshim_get_core_id() -> UInt8:
    """Gets the NSP core ID executing the current thread.

    Returns:
        Core ID: 0-15 on hexagonv68.

    Example:
        ```mojo
        var core_id = Int(qshim_get_core_id())
        var thread_id = Int(qshim_get_thread_id())
        var global_id = core_id * Int(qshim_get_num_threads()) + thread_id
        ```
    """
    return _qshim_query_u8(2)  # DEV_ATTR_QSHIM_CORE_ID


@inline(.always)
def qshim_get_thread_id() -> UInt8:
    """Gets the HVX thread ID within the current core.

    Returns:
        Thread ID: 0-4 on hexagonv68.

    Example:
        ```mojo
        var tid = Int(qshim_get_thread_id())
        # Use tid for thread-local work partitioning
        ```
    """
    return _qshim_query_u8(0)  # DEV_ATTR_QSHIM_THREAD_ID


@inline(.always)
def qshim_get_num_cores() -> UInt8:
    """Gets the number of NSP cores executing the kernel.

    Returns:
        Core count: 1-16 on hexagonv68.

    Example:
        ```mojo
        var num_cores = Int(qshim_get_num_cores())
        var num_threads = Int(qshim_get_num_threads())
        var total_workers = num_cores * num_threads
        ```

    Note:
        Use this with qshim_get_num_threads() to compute total parallelism.
    """
    return _qshim_query_u8(3)  # DEV_ATTR_QSHIM_NUM_CORES


@inline(.always)
def qshim_get_num_hvx_units() -> UInt8:
    """Gets the number of HVX units available.

    Returns:
        Number of HVX units on the device.

    Note:
        This indicates hardware capability, not currently active units.
    """
    return _qshim_query_u8(5)  # DEV_ATTR_QSHIM_NUM_HVX_UNITS


# ===-----------------------------------------------------------------------===#
# ECC Error Monitoring
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_get_ecc_error_count(
    mem_type: UInt32,
    ce_count: MutPointer[UInt32, _],
    ue_count: MutPointer[UInt32, _],
) -> UInt32:
    """Reads the ECC error counters of one memory.

    Args:
        mem_type: The memory to read, for example `ECC_MEM_VTCM`.
        ce_count: Receives the corrected error count.
        ue_count: Receives the uncorrected error count.

    Returns:
        0 on success; a nonzero status when the arguments are invalid, ECC
        is off, or the read fails.

    Example:
        ```mojo
        var ce: UInt32 = 0
        var ue: UInt32 = 0
        var status = qshim_get_ecc_error_count(
            ECC_MEM_VTCM, Pointer(to=ce), Pointer(to=ue)
        )
        if status == 0:
            if ue > 0:
                # Handle uncorrectable errors
                pass
        ```

    """
    return external_call[
        "qshimGetEccErrorCount",
        UInt32,
    ](mem_type, ce_count, ue_count)


# ===-----------------------------------------------------------------------===#
# Multicast Operations (SDK 1.22+)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_multicast_xfer(
    thread_id: UInt32,
    src: ImmPointer[UInt8, _],
    dst_offsets: MutPointer[Pointer[UInt32, MutAnyOrigin], _],
    dst_nsp_mask: UInt32,
    syncpoint: UInt32,
    size: UInt32,
) -> UInt32:
    """Copies `size` bytes from this NSP's VTCM to the VTCM of other NSPs.

    The receivers wait for the data with `qshim_wait_on_multicast()` on the
    same syncpoint.

    Args:
        thread_id: The calling thread's ID.
        src: The data in this NSP's VTCM.
        dst_offsets: One entry per NSP; entry `i` points to the VTCM offset
            the data lands at on NSP `i`. Only receivers' entries are read.
        dst_nsp_mask: The receiving NSPs, one bit per NSP ID.
        syncpoint: One of `MCSP_0` to `MCSP_15`. Keep it unused by any
            other transfer to the same NSPs until this one's waits finish.
        size: Bytes sent to each receiver.

    Returns:
        0 on success, non-zero on error.

    Example:
        ```mojo
        # On source NSP (e.g., NSP 0): broadcast 4KB to NSPs 1 and 2
        var vtcm = qshim_get_base_vtcm_addr()
        var src = vtcm  # source data at VTCM base

        # Build destination offset array (one entry per NSP in the system)
        var num_nsps = Int(qshim_get_num_cores())
        var offsets = Pointer[
            Pointer[UInt32, MutAnyOrigin], MutAnyOrigin].alloc(num_nsps)
        var dst_off_1: UInt32 = 0  # NSP 1 receives at VTCM offset 0
        var dst_off_2: UInt32 = 0  # NSP 2 receives at VTCM offset 0
        offsets[1] = Pointer(to=dst_off_1)
        offsets[2] = Pointer(to=dst_off_2)

        _ = qshim_multicast_xfer(tid, src, offsets, 0x6, MCSP_0, 4096)

        # On destination NSPs 1 and 2:
        _ = qshim_wait_on_multicast(MCSP_0)
        # Data is now available in VTCM at the specified offsets
        ```

    Warning:
        Leave the sending NSP out of `dst_nsp_mask`.
    """
    return external_call[
        "qshimMulticastXfer",
        UInt32,
    ](
        thread_id,
        to_aic_jit_ptr(src),
        dst_offsets,
        dst_nsp_mask,
        syncpoint,
        size,
    )


@inline(.always)
def qshim_wait_on_multicast(syncpoint: UInt32) -> UInt32:
    """Blocks a receiving NSP until the multicast on `syncpoint` lands.

    Args:
        syncpoint: The syncpoint the sender passed to `qshim_multicast_xfer`.

    Returns:
        0 on success, non-zero on failure.

    Example:
        ```mojo
        # On source NSP: initiate multicast
        _ = qshim_multicast_xfer(tid, src, dst_offsets, mask, MCSP_0, size)

        # On destination NSPs: wait for data arrival
        _ = qshim_wait_on_multicast(MCSP_0)
        ```
    """
    return external_call["qshimWaitOnMulticast", UInt32](syncpoint)


# ===-----------------------------------------------------------------------===#
# NSP Synchronization (recent SDK)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_sync_nsps(nsp_mask: UInt32) -> UInt32:
    """Synchronizes multiple NSP cores at a barrier.

    One thread on each NSP in `nsp_mask` calls it, and it returns once all
    of them have. Other threads are not waited for; for a barrier over every
    thread, use `qshim_sync_all_threads_all_nsps()`.

    Args:
        nsp_mask: The participating NSPs, one bit per NSP ID.

    Returns:
        0 on success, non-zero on failure.

    Example:
        ```mojo
        # Synchronize all threads across NSPs 0 and 1.
        var sync_ptr = qshim_create_thread_sync_point[thread_mask=0x1F]()
        _ = qshim_sync_all_threads_all_nsps(tid, 0x3, sync_ptr)
        ```

    Warning:
        Only ONE thread per NSP should call this function. Calling
        `qshim_sync_threads()` only after `qshim_sync_nsps()` is not enough to
        form a full cross-NSP stage barrier, because non-designated threads on
        another NSP may still be executing the previous stage.
    """
    return external_call["qshimSyncNSPs", UInt32](nsp_mask)


@inline(.always)
def qshim_sync_all_threads_all_nsps(
    thread_id: UInt32,
    nsp_mask: UInt32,
    sync_point: MutPointer[QShimThreadSyncStruct, _],
    leader_thread_id: UInt32 = 0,
) -> UInt32:
    """Synchronizes all participating threads across all participating NSPs.

    This helper implements the required hierarchical barrier:

    1. All local threads reach `qshim_sync_threads()` so the designated thread
       cannot enter `qshim_sync_nsps()` early.
    2. One designated thread per NSP calls `qshim_sync_nsps()`.
    3. All local threads synchronize again before starting the next stage.

    The same sync point is reused for both local barriers. This is safe because
    `qshim_sync_threads()` restores the original thread mask when a barrier
    completes, allowing sequential reuse of the sync struct.

    Args:
        thread_id: The calling thread's ID (0-4 on hexagonv68).
        nsp_mask: Bitmask of NSPs that participate in the cross-NSP barrier.
        sync_point: Shared local thread barrier used before and after the
            designated thread calls `qshim_sync_nsps()`.
        leader_thread_id: The local thread that participates in
            `qshim_sync_nsps()`. Defaults to thread 0.

    Returns:
        Status returned by `qshim_sync_nsps()` on the designated thread,
        otherwise 0.

    Example:
        ```mojo
        var sync_ptr = qshim_create_thread_sync_point[thread_mask=0x1F]()
        _ = qshim_sync_all_threads_all_nsps(tid, 0x3, sync_ptr)
        ```
    """
    _ = qshim_sync_threads(thread_id, sync_point)

    var status: UInt32 = 0
    if thread_id == leader_thread_id:
        status = qshim_sync_nsps(nsp_mask)

    _ = qshim_sync_threads(thread_id, sync_point)
    return status


# ===-----------------------------------------------------------------------===#
# Generic Hardware Query (SDK 1.22+)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qshim_query(
    query_type: UInt32,
    out_val: MutPointer[Int64, _],
) -> UInt32:
    """Query NSP hardware details using a generic query interface.

    This is a unified query API that can retrieve various hardware
    attributes. For common queries, prefer the dedicated functions
    (qshim_get_num_threads, qshim_get_core_id, etc.) which are simpler.

    Args:
        query_type: The attribute to query (QSHIM_QUERY_* constants).
        out_val: Output pointer for the queried value.

    Returns:
        0 on success, non-zero on failure (e.g., unsupported query type).

    Example:
        ```mojo
        var hmx_tid: Int64 = 0
        var status = qshim_query(QSHIM_QUERY_HMX_THREAD_ID, Pointer(to=hmx_tid))
        if status == 0:
            # Use hmx_tid for HMX-specific work partitioning
            pass
        ```
    """
    return external_call[
        "qshimQuery",
        UInt32,
    ](query_type, out_val)
