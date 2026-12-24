//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! The MAX driver C ABI the connector resolves at runtime, declared exactly
//! as `MLRT/include/MLRT/Driver/CAPI/DriverCAPI.h` declares it.
//!
//! Each entry point is a function pointer type rather than an `extern` block,
//! because the loader looks the symbols up with `dlsym` instead of linking
//! them. The names keep the C spelling so reviewing this file against the
//! header is a diff of two files. Only the entry points the device backend
//! calls are declared.
//!
//! Every entry point declared here is in version 2.0.0 of the interface, the
//! first without the device address copies, so the loader accepts 2.0 and
//! every later minor of major 2, whatever its patch.
//!
//! The header's rules apply to every call. A fallible entry point returns an
//! [`M_DriverStatus`] whose failure message stays readable through
//! `M_DriverLastErrorMessage` on the same thread until the next call, every
//! handle a create call returns is owned by the caller and released by the
//! matching destroy call, which returns a status of its own, and handles are
//! thread safe because the driver makes its own context current around each
//! operation. Addresses and foreign handles cross the ABI as `void *`, never
//! as integers.
#![allow(
    non_camel_case_types,
    reason = "the C ABI's own spelling, so this file diffs against the header by eye"
)]

use std::ffi::{c_char, c_int, c_void};

/// The status every fallible entry point returns. The header declares it as a
/// C enum, and although a C enum's underlying type is implementation defined,
/// every ABI the connector builds for passes one exactly as it passes an
/// `int`.
pub type M_DriverStatus = c_int;

/// The call succeeded.
pub const M_DRIVER_OK: M_DriverStatus = 0;

/// A null handle, a null out pointer, an out of range ordinal, or an unusable
/// size, which the header documents as permanent.
pub const M_DRIVER_INVALID_ARGUMENT: M_DriverStatus = 1;

/// The device, driver, or build does not support the operation, or the handle
/// was created in a mode that forbids it, which the header documents as
/// permanent.
pub const M_DRIVER_NOT_SUPPORTED: M_DriverStatus = 2;

/// The driver reported a failure or rejected the operation in its own state.
/// The header calls this possibly transient, but the driver also reports a
/// backend that lacks a capability this way.
pub const M_DRIVER_RUNTIME_ERROR: M_DriverStatus = 3;

/// The device is out of the requested memory, which may clear on a later
/// attempt.
pub const M_DRIVER_OUT_OF_MEMORY: M_DriverStatus = 4;

/// A device and the driver context that runs its work.
#[repr(C)]
pub struct M_DriverDevice {
    _private: [u8; 0],
}

/// An in order submission queue on a device's context.
#[repr(C)]
pub struct M_DriverStream {
    _private: [u8; 0],
}

/// A point in a stream's timeline that the host or another stream can wait
/// on.
#[repr(C)]
pub struct M_DriverEvent {
    _private: [u8; 0],
}

/// A host range made DMA accessible to a device.
#[repr(C)]
pub struct M_DriverMapping {
    _private: [u8; 0],
}

/// Memory on a device: the engine's KV buffers, which the engine hands over
/// as these handles, and the copy path warm up's scratch.
#[repr(C)]
pub struct M_DriverBuffer {
    _private: [u8; 0],
}

/// Allocates `byte_size` bytes on `device`, device memory when `pinned_host`
/// is false and pinned host memory when it is true.
pub type M_DriverBufferAllocate = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    byte_size: u64,
    pinned_host: bool,
    out: *mut *mut M_DriverBuffer,
) -> M_DriverStatus;

/// Wraps caller-owned memory (`is_host` = false for device memory) as a
/// borrowed buffer without copying or freeing it.
pub type M_DriverBufferFromPointer = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    pointer: *mut c_void,
    byte_size: u64,
    is_host: bool,
    out: *mut *mut M_DriverBuffer,
) -> M_DriverStatus;

/// Releases a buffer, freeing the memory once no copy still uses it, and
/// reports `M_DRIVER_INVALID_ARGUMENT` for null.
pub type M_DriverBufferDestroy =
    unsafe extern "C" fn(buffer: *mut M_DriverBuffer) -> M_DriverStatus;

/// Writes the buffer's address, which dKV needs only where something other
/// than the driver addresses the memory: NIXL registering it for RDMA, and
/// the CUDA backend's copies.
pub type M_DriverBufferPointer =
    unsafe extern "C" fn(buffer: *const M_DriverBuffer, out: *mut *mut c_void) -> M_DriverStatus;

/// Writes the buffer's size in bytes.
pub type M_DriverBufferByteSize =
    unsafe extern "C" fn(buffer: *const M_DriverBuffer, out: *mut u64) -> M_DriverStatus;

/// Writes the bytes from `offset` in the buffer to the end of the driver
/// allocation that holds that byte, which can pass the buffer's end. CUDA and
/// HIP answer it, and a backend without the query, such as the CPU device,
/// reports `M_DRIVER_NOT_SUPPORTED`.
pub(crate) type M_DriverBufferBytesToAllocationEnd = unsafe extern "C" fn(
    buffer: *const M_DriverBuffer,
    offset: u64,
    out_bytes: *mut u64,
) -> M_DriverStatus;

/// Writes the stream's vendor native queue handle, a `CUstream` or a
/// `hipStream_t`, which a test hands the connector as the engine's compute
/// stream. Only tests call it.
#[cfg(feature = "test-util")]
pub type M_DriverStreamNativeHandle =
    unsafe extern "C" fn(stream: *const M_DriverStream, out: *mut *mut c_void) -> M_DriverStatus;

/// Reports the C API version the library implements, packed as
/// `(major << 24) | (minor << 16) | patch`. It never fails, and a runtime
/// loader resolves it before anything else.
pub type M_DriverCApiVersion = unsafe extern "C" fn() -> u32;

/// Copies the calling thread's last failure message into `buffer` with a
/// terminating NUL and returns the size it needs including that NUL, or 0
/// when there is no message. Nothing is copied when `buffer` is null or
/// `capacity` is too small.
pub type M_DriverLastErrorMessage =
    unsafe extern "C" fn(buffer: *mut c_char, capacity: usize) -> usize;

/// The number of accelerators the driver can see, or 0 when there are none.
/// It never fails.
pub type M_DriverAcceleratorCount = unsafe extern "C" fn() -> i64;

/// Retains the accelerator at `ordinal` together with the process wide context
/// MAX also uses for it.
pub type M_DriverAcceleratorDeviceCreate =
    unsafe extern "C" fn(ordinal: i64, out: *mut *mut M_DriverDevice) -> M_DriverStatus;

/// Releases a device handle, reporting `M_DRIVER_INVALID_ARGUMENT` for null.
pub type M_DriverDeviceDestroy =
    unsafe extern "C" fn(device: *mut M_DriverDevice) -> M_DriverStatus;

/// Copies the device's API name into `buffer` with a terminating NUL and
/// returns the size it needs including that NUL. Nothing is copied when
/// `buffer` is null or `capacity` is too small. The name is `cuda`, `hip`,
/// `metal` or `cpu`, or `gpu` for an accelerator whose concrete API was not
/// resolved yet, which is how a caller tells the vendors apart.
pub type M_DriverDeviceApi = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    buffer: *mut c_char,
    capacity: usize,
) -> usize;

/// Copies the device's PCI bus id into `buffer` with a terminating NUL and
/// returns the size it needs including that NUL, or 0 when the backend cannot
/// report it, with the reason in `M_DriverLastErrorMessage`. Nothing is copied
/// when `buffer` is null or `capacity` is too small. The spelling is the
/// vendor's, a four digit lowercase domain on HIP and NVML's eight digit
/// uppercase one on NVIDIA.
pub type M_DriverDevicePciBusId = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    buffer: *mut c_char,
    capacity: usize,
) -> usize;

/// Writes the device's 16 UUID bytes to `out_uuid`, unformatted, which the
/// header declares as a `uint8_t[16]` parameter that C passes as a pointer to
/// its first byte. CUDA writes the binary UUID of `cuDeviceGetUuid_v2`, while
/// HIP writes 16 ASCII hex characters, so the bytes only render one way per
/// API. A backend without a UUID reports `M_DRIVER_NOT_SUPPORTED`.
pub type M_DriverDeviceUuid =
    unsafe extern "C" fn(device: *const M_DriverDevice, out_uuid: *mut u8) -> M_DriverStatus;

/// Writes whether `device` can access `peer`'s memory directly, without
/// enabling anything.
pub type M_DriverDeviceCanAccess = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    peer: *const M_DriverDevice,
    out: *mut bool,
) -> M_DriverStatus;

/// Enables `device`'s access to `peer`'s memory in one direction, and calling
/// it again is harmless.
pub type M_DriverDeviceEnablePeerAccess = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    peer: *const M_DriverDevice,
) -> M_DriverStatus;

/// Makes the device's context current on the calling thread until an unbind or
/// a bind of another device. No entry point needs it, so binding is optional
/// and exists for foreign code such as a transport registering device memory.
pub type M_DriverDeviceBindToCurrentThread =
    unsafe extern "C" fn(device: *const M_DriverDevice) -> M_DriverStatus;

/// Creates a stream with its own pooled queue on `device` that does not
/// synchronize with the vendor's legacy default stream, so copies on it only
/// wait for what the caller orders them after. A library built with the HAL
/// device context keeps no pool and hands out the context's base queue
/// instead, which may synchronize with the legacy default stream.
pub type M_DriverStreamCreate = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    out: *mut *mut M_DriverStream,
) -> M_DriverStatus;

/// Stream priority hint for `M_DriverStreamCreateWithPriority`.
pub type M_DriverStreamPriority = c_int;

pub const M_DRIVER_STREAM_PRIORITY_DEFAULT: M_DriverStreamPriority = 0;
pub const M_DRIVER_STREAM_PRIORITY_HIGH: M_DriverStreamPriority = 1;
pub const M_DRIVER_STREAM_PRIORITY_LOW: M_DriverStreamPriority = 2;

pub type M_DriverStreamCreateWithPriority = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    priority: M_DriverStreamPriority,
    out: *mut *mut M_DriverStream,
) -> M_DriverStatus;

/// Retains the device's shared queue, the one MAX enqueues the device's own
/// work on, as a stream. Every call returns a new handle on the same queue,
/// and destroying it leaves the queue to MAX. Accelerators only.
pub type M_DriverDeviceStream = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    out: *mut *mut M_DriverStream,
) -> M_DriverStatus;

/// Adopts a vendor native queue handle as a stream that supports ordering
/// only, so every copy through it fails with `M_DRIVER_NOT_SUPPORTED`. Each
/// call builds a new driver context with its own vendor stream, so a caller
/// adopts once and keeps the result.
pub type M_DriverStreamFromNativeHandle = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    native_handle: *mut c_void,
    out: *mut *mut M_DriverStream,
) -> M_DriverStatus;

/// Releases a stream handle, reporting `M_DRIVER_INVALID_ARGUMENT` for null.
/// Releasing the last reference to a stream's context synchronizes it first,
/// so this can block.
pub type M_DriverStreamDestroy =
    unsafe extern "C" fn(stream: *mut M_DriverStream) -> M_DriverStatus;

/// Blocks the host until all work enqueued on `stream` has completed.
pub type M_DriverStreamSynchronize =
    unsafe extern "C" fn(stream: *const M_DriverStream) -> M_DriverStatus;

/// Orders work enqueued on `stream` after this call to start once `event`
/// has fired, without blocking the host.
pub type M_DriverStreamWaitForEvent = unsafe extern "C" fn(
    stream: *const M_DriverStream,
    event: *const M_DriverEvent,
) -> M_DriverStatus;

/// Orders work enqueued on `stream` after this call to start once all work
/// enqueued so far on `device`'s context, which is MAX's own, has completed,
/// without blocking the host.
pub type M_DriverStreamWaitForDevice = unsafe extern "C" fn(
    stream: *const M_DriverStream,
    device: *const M_DriverDevice,
) -> M_DriverStatus;

/// Records `event` on `stream` so it fires once the work enqueued so far has
/// completed, without blocking the host.
pub type M_DriverStreamRecordEvent = unsafe extern "C" fn(
    stream: *const M_DriverStream,
    event: *const M_DriverEvent,
) -> M_DriverStatus;

/// Creates an event on `device`, where `enable_timing` is what makes
/// `M_DriverEventElapsedTimeMs` possible.
pub type M_DriverEventCreate = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    enable_timing: bool,
    out: *mut *mut M_DriverEvent,
) -> M_DriverStatus;

/// Releases an event handle, reporting `M_DRIVER_INVALID_ARGUMENT` for null.
pub type M_DriverEventDestroy = unsafe extern "C" fn(event: *mut M_DriverEvent) -> M_DriverStatus;

/// Blocks the host until `event` has fired.
pub type M_DriverEventSynchronize =
    unsafe extern "C" fn(event: *const M_DriverEvent) -> M_DriverStatus;

/// Writes the milliseconds between `start` and `end`, which both need timing
/// enabled and both need to have fired.
pub type M_DriverEventElapsedTimeMs = unsafe extern "C" fn(
    start: *const M_DriverEvent,
    end: *const M_DriverEvent,
    out_ms: *mut f64,
) -> M_DriverStatus;

/// Makes the host range `[pointer, pointer + byte_size)` DMA accessible to
/// `device` without allocating or copying it. It registers on a context the
/// interface owns for the device, so it leaves the pending error slot of the
/// context MAX shares alone.
pub type M_DriverMemoryRegister = unsafe extern "C" fn(
    device: *const M_DriverDevice,
    pointer: *mut c_void,
    byte_size: u64,
    out: *mut *mut M_DriverMapping,
) -> M_DriverStatus;

/// Queues the unregister of a range from `M_DriverMemoryRegister` on the
/// interface's own context for the device, where the next
/// `M_DriverDeviceSynchronize` runs it, and reports `M_DRIVER_INVALID_ARGUMENT`
/// for null. A refused unregister is reported by that synchronize, not here.
pub type M_DriverMappingDestroy =
    unsafe extern "C" fn(mapping: *mut M_DriverMapping) -> M_DriverStatus;

/// Unregisters a range from `M_DriverMemoryRegister` on the calling thread
/// and returns the vendor's answer, leaving an error MAX recorded on the
/// device's shared context in place. Unregisters `M_DriverMappingDestroy`
/// queued earlier for the device run first and share the status, and when one
/// of them fails this call's own unregister stays queued for the next
/// `M_DriverDeviceSynchronize`. It releases the handle whether or not the
/// unregister succeeded, and a null handle is `M_DRIVER_INVALID_ARGUMENT`.
/// Nothing orders it behind the streams that copied through the range.
pub type M_DriverMappingDestroySync =
    unsafe extern "C" fn(mapping: *mut M_DriverMapping) -> M_DriverStatus;

/// Writes the device accessible address of a registered range, which on HIP
/// differs from the host pointer that was registered.
pub type M_DriverMappingPointer =
    unsafe extern "C" fn(mapping: *const M_DriverMapping, out: *mut *mut c_void) -> M_DriverStatus;

/// `size` bytes of `buffer` starting `offset` bytes in, which is how a view
/// copy names its device side, so the caller hands the driver no device
/// address. The view does not keep the buffer alive past the call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M_DriverBufferView {
    pub buffer: *const M_DriverBuffer,
    pub offset: u64,
    pub size: u64,
}

/// Enqueues a copy from `src` to `dst` on different devices, on `stream`,
/// which runs on `dst`'s device, without recording on or waiting for the
/// source device's context. The caller orders `stream` after the producer of
/// `src` and keeps both buffers alive until the copy has run. The two views
/// have one size.
pub type M_DriverCopyBufferPeerUnordered = unsafe extern "C" fn(
    stream: *const M_DriverStream,
    dst: M_DriverBufferView,
    src: M_DriverBufferView,
) -> M_DriverStatus;

/// Enqueues `count` host-to-device copies, `dsts[i].size` bytes from
/// `srcs_host[i]` into `dsts[i]`, on `stream`, in one vendor submission where
/// the driver has a batched copy. Every piece is checked before any is
/// enqueued, a `count` of 0 succeeds, and nothing is recorded on or awaited on
/// another stream.
pub type M_DriverCopyHostToBufferBatch = unsafe extern "C" fn(
    stream: *const M_DriverStream,
    dsts: *const M_DriverBufferView,
    srcs_host: *const *const c_void,
    count: usize,
) -> M_DriverStatus;

/// `M_DriverCopyHostToBufferBatch` turned around: `srcs[i].size` bytes from
/// `srcs[i]` to `dsts_host[i]`.
pub type M_DriverCopyBufferToHostBatch = unsafe extern "C" fn(
    stream: *const M_DriverStream,
    dsts_host: *const *mut c_void,
    srcs: *const M_DriverBufferView,
    count: usize,
) -> M_DriverStatus;
