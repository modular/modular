//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Safe layer over the MAX driver C interface (`DriverCAPI.h`).
//!
//! The `Send`/`Sync` impls rely on `DriverCAPI.h`'s design rules: any thread
//! may use a handle, and the driver makes its context current around each call.

pub(crate) mod attn_dispatch;
mod error;
#[cfg(test)]
mod gpu_tests;
mod view;

use std::{
    ffi::c_void,
    ptr::{self, NonNull},
    sync::OnceLock,
};

use engine_core::{TensorHandle, memory_ledger::AllocStats};
use error::report_release;
pub(crate) use error::{DriverError, check};
use max_sys::{
    M_DRIVER_CAPI_VERSION_MAJOR, M_DRIVER_CAPI_VERSION_MINOR, M_DriverAcceleratorCount,
    M_DriverAcceleratorDeviceCreate, M_DriverAllPeerAccessEnabled, M_DriverBuffer,
    M_DriverBufferAllocate, M_DriverBufferByteSize, M_DriverBufferCommit,
    M_DriverBufferCommittedSize, M_DriverBufferCreateReserved, M_DriverBufferDestroy,
    M_DriverBufferFromPointer, M_DriverBufferPointer, M_DriverBufferView, M_DriverCApiVersion,
    M_DriverCPUDeviceCreate, M_DriverCompletionFlag, M_DriverCompletionFlagCreate,
    M_DriverCompletionFlagDestroy, M_DriverCompletionFlagGraphHandle, M_DriverCompletionFlagReset,
    M_DriverCompletionFlagSignal, M_DriverCopyBufferBatch, M_DriverCopyBufferPeer,
    M_DriverCopyBufferToBuffer, M_DriverCopyBufferToHost, M_DriverCopyBufferToHostBatch,
    M_DriverCopyHostToBuffer, M_DriverDevice, M_DriverDeviceAllocatorHeadroom,
    M_DriverDeviceAllocatorMemoryInfo, M_DriverDeviceAllocatorRequestSizes,
    M_DriverDeviceAllocatorStats, M_DriverDeviceApi, M_DriverDeviceArchitectureVersion,
    M_DriverDeviceAttribute, M_DriverDeviceCanAccess, M_DriverDeviceCommitGranularity,
    M_DriverDeviceContextHandle, M_DriverDeviceDestroy, M_DriverDeviceGetAttribute,
    M_DriverDeviceMaxSingleAllocationSize, M_DriverDevicePciBusId,
    M_DriverDeviceResetAllocatorPeaks, M_DriverDeviceStream, M_DriverDeviceSynchronize,
    M_DriverEnableAllPeerAccess, M_DriverEvent, M_DriverEventCreate, M_DriverEventDestroy,
    M_DriverEventElapsedTimeMs, M_DriverEventIsReady, M_DriverEventSynchronize, M_DriverFillBuffer,
    M_DriverHostRegion, M_DriverHostRegionChunkAddress, M_DriverHostRegionChunkBytes,
    M_DriverHostRegionChunkCount, M_DriverHostRegionCreate, M_DriverHostRegionDestroy,
    M_DriverStatus, M_DriverStream, M_DriverStreamCreate, M_DriverStreamDestroy,
    M_DriverStreamEnqueueHostFunction, M_DriverStreamIsCapturing, M_DriverStreamNativeHandle,
    M_DriverStreamRecordEvent, M_DriverStreamRecordNewEvent, M_DriverStreamSynchronize,
    M_DriverStreamWaitFor, M_DriverStreamWaitForDevice, M_getTensorDriverBuffer,
};
pub(crate) use view::{DriverView, tensor_view};

/// `M_DRIVER_MEMORY_UNKNOWN`, spelled here because the Bazel bindgen omits it
/// and the cargo bindgen emits it as an `i32` of -1.
const MEMORY_UNKNOWN: u64 = u64::MAX;

/// Checks once per process that libmax's C interface is one this build can
/// use. The version suffices: a libmax missing an `M_Driver*` symbol already
/// failed to load.
///
/// # Errors
/// [`DriverError::Incompatible`] when libmax reports a C interface major other
/// than this build's, or an older minor.
pub(crate) fn check_version() -> Result<(), DriverError> {
    static CHECKED: OnceLock<Result<(), DriverError>> = OnceLock::new();
    CHECKED
        // SAFETY: takes no arguments and never fails.
        .get_or_init(|| check_version_raw(unsafe { M_DriverCApiVersion() }))
        .clone()
}

/// Accepts a packed `(major << 24) | (minor << 16) | patch` version with this
/// build's major and at least its minor.
fn check_version_raw(raw: u32) -> Result<(), DriverError> {
    let (major, minor) = (raw >> 24, (raw >> 16) & 0xff);
    if major == M_DRIVER_CAPI_VERSION_MAJOR && minor >= M_DRIVER_CAPI_VERSION_MINOR {
        Ok(())
    } else {
        Err(DriverError::Incompatible { major, minor })
    }
}

fn known(bytes: u64) -> Option<u64> {
    (bytes != MEMORY_UNKNOWN).then_some(bytes)
}

/// Refuses a null handle, so every wrapper holds a live one.
fn created<T>(
    call: &'static str,
    status: M_DriverStatus,
    out: *mut T,
) -> Result<NonNull<T>, DriverError> {
    check(call, status)?;
    NonNull::new(out).ok_or(DriverError::Call {
        call,
        status: M_DriverStatus::M_DRIVER_OK.0.cast_signed(),
        message: "reported success but returned no handle".to_owned(),
    })
}

/// The API of the accelerator at `ordinal`, `None` on a host without it.
/// The device's context is the one MAX later serves on.
#[must_use]
pub fn accelerator_api(ordinal: usize) -> Option<String> {
    let ordinal = i64::try_from(ordinal).ok()?;
    // SAFETY: takes no arguments, and never fails or aborts.
    if ordinal >= unsafe { M_DriverAcceleratorCount() } {
        return None;
    }
    Device::accelerator(ordinal).ok()?.api()
}

/// Returns the architecture version and SM or compute unit count.
///
/// # Errors
/// Returns an error when the driver cannot read the selected accelerator,
/// or reports no architecture version for its API.
pub fn accelerator_geometry(ordinal: usize) -> Result<((u32, u32), usize), String> {
    let device = Device::accelerator(i64::try_from(ordinal).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let version = device.architecture_version().map_err(|e| e.to_string())?;
    let count = device.multiprocessor_count().map_err(|e| e.to_string())?;
    let count = usize::try_from(count)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("invalid multiprocessor count {count}"))?;
    Ok((version, count))
}

/// An accelerator and the process-wide driver context MAX also uses for it.
#[derive(Debug)]
pub struct Device(NonNull<M_DriverDevice>);

// SAFETY: any thread may use a driver handle (see module docs).
unsafe impl Send for Device {}
// SAFETY: as for `Send`; every call through `&Device` takes a const handle.
unsafe impl Sync for Device {}

impl Device {
    /// Retains the accelerator at `ordinal`, sharing MAX's context for it.
    pub fn accelerator(ordinal: i64) -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `out` is a valid out-pointer.
        let status = unsafe { M_DriverAcceleratorDeviceCreate(ordinal, &raw mut out) };
        created("M_DriverAcceleratorDeviceCreate", status, out).map(Self)
    }

    /// Retains the one CPU device. Its buffers are host memory and its queue
    /// runs work in submission order on the host.
    pub fn cpu() -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `out` is a valid out-pointer; 0 names the one CPU device.
        let status = unsafe { M_DriverCPUDeviceCreate(0, &raw mut out) };
        created("M_DriverCPUDeviceCreate", status, out).map(Self)
    }

    /// The queue MAX enqueues on, so work here is ordered with MAX's without
    /// a host synchronization.
    pub fn stream(&self) -> Result<Stream, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverDeviceStream(self.0.as_ptr(), &raw mut out) };
        created("M_DriverDeviceStream", status, out).map(Stream)
    }

    /// `(budget, allocatable)` bytes of the pool MAX allocates from, which a
    /// cache must be sized against; `allocatable` is `None` when the driver
    /// cannot measure it.
    pub fn allocator_memory_info(&self) -> Result<(u64, Option<u64>), DriverError> {
        let (mut budget, mut allocatable) = (0, 0);
        // SAFETY: `self.0` is live and both out-pointers are valid.
        let status = unsafe {
            M_DriverDeviceAllocatorMemoryInfo(
                self.0.as_ptr(),
                &raw mut budget,
                &raw mut allocatable,
            )
        };
        check("M_DriverDeviceAllocatorMemoryInfo", status)?;
        Ok((budget, known(allocatable)))
    }

    // TODO(DRIV-810): HAL device context builds report statistics once the
    // HAL plugin interface carries them.
    /// The memory manager's allocation statistics, request sizes included.
    ///
    /// # Errors
    /// A HAL device context build keeps none and reports it unsupported.
    pub fn allocator_stats(&self) -> Result<AllocStats, DriverError> {
        let mut out = AllocStats::default();
        // SAFETY: `self.0` is live and every out-pointer is valid.
        let status = unsafe {
            M_DriverDeviceAllocatorStats(
                self.0.as_ptr(),
                &raw mut out.live_bytes,
                &raw mut out.peak_live_bytes,
                &raw mut out.max_request_bytes,
                &raw mut out.driver_fallbacks,
                &raw mut out.driver_fallback_bytes,
            )
        };
        check("M_DriverDeviceAllocatorStats", status)?;
        let mut count = 0;
        // SAFETY: `self.0` is live; a null `sizes` only reports the count.
        let status = unsafe {
            M_DriverDeviceAllocatorRequestSizes(self.0.as_ptr(), ptr::null_mut(), 0, &raw mut count)
        };
        check("M_DriverDeviceAllocatorRequestSizes", status)?;
        out.request_sizes = vec![0; count];
        // SAFETY: `self.0` is live and `request_sizes` holds `len()` writable
        // values.
        let status = unsafe {
            M_DriverDeviceAllocatorRequestSizes(
                self.0.as_ptr(),
                out.request_sizes.as_mut_ptr(),
                out.request_sizes.len(),
                &raw mut count,
            )
        };
        check("M_DriverDeviceAllocatorRequestSizes", status)?;
        out.request_sizes.truncate(count);
        Ok(out)
    }

    /// Restarts the memory manager's peaks from its live bytes, and clears
    /// the request sizes and fallback counts.
    ///
    /// # Errors
    /// A HAL device context build keeps no statistics and reports it
    /// unsupported.
    pub fn reset_allocator_peaks(&self) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live.
        let status = unsafe { M_DriverDeviceResetAllocatorPeaks(self.0.as_ptr()) };
        check("M_DriverDeviceResetAllocatorPeaks", status)
    }

    /// The largest single contiguous allocation the device supports, in
    /// bytes.
    pub fn max_single_allocation_bytes(&self) -> Result<u64, DriverError> {
        let mut max = 0;
        // SAFETY: `self.0` is live and `max` is a valid out-pointer.
        let status =
            unsafe { M_DriverDeviceMaxSingleAllocationSize(self.0.as_ptr(), &raw mut max) };
        check("M_DriverDeviceMaxSingleAllocationSize", status)?;
        Ok(max)
    }

    fn architecture_version(&self) -> Result<(u32, u32), DriverError> {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: the device is live and the driver accepts a null stepping pointer.
        let status = unsafe {
            M_DriverDeviceArchitectureVersion(
                self.as_ptr(),
                &raw mut major,
                &raw mut minor,
                ptr::null_mut(),
            )
        };
        check("M_DriverDeviceArchitectureVersion", status)?;
        Ok((major, minor))
    }

    /// Streaming multiprocessors (NVIDIA) or compute units (AMD).
    pub fn multiprocessor_count(&self) -> Result<i64, DriverError> {
        let mut count = 0;
        // SAFETY: `self.0` is live and `count` is a valid out-pointer.
        let status = unsafe {
            M_DriverDeviceGetAttribute(
                self.0.as_ptr(),
                M_DriverDeviceAttribute::M_DRIVER_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                &raw mut count,
            )
        };
        check("M_DriverDeviceGetAttribute", status)?;
        Ok(count)
    }

    /// The API the device runs on, `"cuda"` or `"hip"`; `None` when the
    /// driver reports no name.
    #[must_use]
    pub fn api(&self) -> Option<String> {
        let mut name = [0_u8; 16];
        // SAFETY: `self.0` is live and `name` holds `name.len()` writable
        // bytes; the driver copies only when they fit.
        let needed =
            unsafe { M_DriverDeviceApi(self.as_ptr(), name.as_mut_ptr().cast(), name.len()) };
        let len = needed.checked_sub(1).filter(|_| needed <= name.len())?;
        Some(String::from_utf8_lossy(&name[..len]).into_owned())
    }

    /// The device's PCI address as its backend reports it; `None` when the
    /// backend cannot report it.
    #[must_use]
    pub fn pci_bus_id(&self) -> Option<String> {
        let mut id = [0_u8; 64];
        // SAFETY: `self.0` is live and `id` holds `id.len()` writable bytes;
        // the driver copies only when they fit.
        let needed =
            unsafe { M_DriverDevicePciBusId(self.as_ptr(), id.as_mut_ptr().cast(), id.len()) };
        let len = needed.checked_sub(1).filter(|_| needed <= id.len())?;
        Some(String::from_utf8_lossy(&id[..len]).into_owned())
    }

    /// The address of MAX's own context for the device, to hand back to a
    /// MAX entry that takes one. It stays valid while the device is retained.
    ///
    /// # Errors
    /// A driver whose context has no stable address reports it unsupported.
    pub fn context_handle(&self) -> Result<NonNull<c_void>, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverDeviceContextHandle(self.0.as_ptr(), &raw mut out) };
        created("M_DriverDeviceContextHandle", status, out)
    }

    /// Waits for MAX's shared queue on this device and runs the unregisters
    /// the C interface queued.
    ///
    /// # Errors
    /// Includes failures the queue's earlier work reported.
    pub fn synchronize(&self) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live.
        let status = unsafe { M_DriverDeviceSynchronize(self.0.as_ptr()) };
        check("M_DriverDeviceSynchronize", status)
    }

    /// Whether `peer`'s memory is addressable from this device once peer
    /// access is enabled.
    pub fn can_access(&self, peer: &Self) -> Result<bool, DriverError> {
        let mut reachable = false;
        // SAFETY: both handles are live and `reachable` is a valid
        // out-pointer.
        let status = unsafe {
            M_DriverDeviceCanAccess(self.0.as_ptr(), peer.0.as_ptr(), &raw mut reachable)
        };
        check("M_DriverDeviceCanAccess", status)?;
        Ok(reachable)
    }

    fn as_ptr(&self) -> *const M_DriverDevice {
        self.0.as_ptr()
    }
}

impl Device {
    /// The granularity reserved buffers commit in, in bytes. Fails with
    /// `M_DRIVER_NOT_SUPPORTED` without VMM on the device.
    pub fn commit_granularity(&self) -> Result<u64, DriverError> {
        let mut out = 0;
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverDeviceCommitGranularity(self.0.as_ptr(), &raw mut out) };
        check("M_DriverDeviceCommitGranularity", status)?;
        Ok(out)
    }

    /// A lower bound on how many bytes a reserved buffer could commit from the
    /// memory manager's budget now. Fails with `M_DRIVER_NOT_SUPPORTED` when
    /// the memory manager has no VMM arena to take them from.
    pub fn allocator_headroom(&self) -> Result<u64, DriverError> {
        let mut out = 0;
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverDeviceAllocatorHeadroom(self.0.as_ptr(), &raw mut out) };
        check("M_DriverDeviceAllocatorHeadroom", status)?;
        Ok(out)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the handle and destroys it exactly once.
        let status = unsafe { M_DriverDeviceDestroy(self.0.as_ptr()) };
        report_release("M_DriverDeviceDestroy", status);
    }
}

/// A device queue handle. Dropping it does not destroy a shared queue.
///
/// Device memory goes in as a [`BufferView`], host memory as an address.
/// Copies record nothing: keep both sides alive until an event recorded after
/// the copy fires, or the stream synchronizes.
#[derive(Debug)]
pub struct Stream(NonNull<M_DriverStream>);

// SAFETY: any thread may use a driver handle (see module docs).
unsafe impl Send for Stream {}
// SAFETY: as for `Send`; the header restricts concurrent use of events only.
unsafe impl Sync for Stream {}

impl Stream {
    /// Creates a private queue on `device`. It is not ordered after MAX's
    /// work: wait for [`Device::stream`] before reading what MAX wrote.
    pub fn create(device: &Device) -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `device` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverStreamCreate(device.as_ptr(), &raw mut out) };
        created("M_DriverStreamCreate", status, out).map(Self)
    }

    /// # Safety
    /// `src` must hold as many bytes of host memory as `dst` covers, and both
    /// must stay valid until the copy completes.
    pub unsafe fn copy_host_to_buffer(
        &self,
        dst: BufferView<'_>,
        src: *const c_void,
    ) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live; the driver checks the view, and the caller
        // vouches for `src` and both lifetimes.
        let status = unsafe { M_DriverCopyHostToBuffer(self.0.as_ptr(), dst.raw(), src) };
        check("M_DriverCopyHostToBuffer", status)
    }

    /// # Safety
    /// `dst` must hold as many bytes of pinned host memory as `src` covers,
    /// and both must stay valid until the copy completes.
    pub unsafe fn copy_buffer_to_host(
        &self,
        dst: *mut c_void,
        src: BufferView<'_>,
    ) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live; the driver checks the view, and the caller
        // vouches for `dst` and both lifetimes.
        let status = unsafe { M_DriverCopyBufferToHost(self.0.as_ptr(), dst, src.raw()) };
        check("M_DriverCopyBufferToHost", status)
    }

    /// # Safety
    /// The views must not overlap, and both buffers must stay alive until the
    /// copy completes: a view does not keep its buffer alive past the call.
    pub unsafe fn copy_buffer_to_buffer(
        &self,
        dst: BufferView<'_>,
        src: BufferView<'_>,
    ) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live; the driver checks both views, and the
        // caller vouches for their lifetimes.
        let status = unsafe { M_DriverCopyBufferToBuffer(self.0.as_ptr(), dst.raw(), src.raw()) };
        check("M_DriverCopyBufferToBuffer", status)
    }

    /// Copies from `src`'s device to `dst`'s, this stream's device. The
    /// driver orders it after `src`'s device's shared queue, and that queue
    /// after it.
    ///
    /// # Safety
    /// Both buffers must stay alive until the copy completes.
    pub unsafe fn copy_buffer_peer(
        &self,
        dst: BufferView<'_>,
        src: BufferView<'_>,
    ) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live; the driver checks both views, and the
        // caller vouches for their lifetimes.
        let status = unsafe { M_DriverCopyBufferPeer(self.0.as_ptr(), dst.raw(), src.raw()) };
        check("M_DriverCopyBufferPeer", status)
    }

    /// Device-to-device copies in one submission, `srcs[i]` into `dsts[i]`.
    /// Sources may be on a peer device, but nothing orders this stream after
    /// the peer's writes.
    ///
    /// # Safety
    /// No destination may overlap another piece, and every buffer must stay
    /// alive until the copies complete.
    // TODO(pprovins): the driver wraps every piece in two borrowed buffers,
    // because its batch takes whole buffers, not ranges, and checks each view:
    // about 315 ns a piece over the shim, 1.47x its side-stream submit at 256
    // pieces on B200 (see `max/mach/docs/design/peer-copy-driver-capi.md`).
    // Removing it needs a range batch in the driver; revisit if submit time
    // shows up in a step profile.
    pub unsafe fn copy_buffer_batch(
        &self,
        dsts: &[BufferView<'_>],
        srcs: &[BufferView<'_>],
    ) -> Result<(), DriverError> {
        assert_eq!(dsts.len(), srcs.len());
        let dsts: Vec<M_DriverBufferView> = dsts.iter().map(BufferView::raw).collect();
        let srcs: Vec<M_DriverBufferView> = srcs.iter().map(BufferView::raw).collect();
        // SAFETY: both arrays hold `dsts.len()` views the driver checks; the
        // caller vouches for their lifetimes.
        let status = unsafe {
            M_DriverCopyBufferBatch(self.0.as_ptr(), dsts.as_ptr(), srcs.as_ptr(), dsts.len())
        };
        check("M_DriverCopyBufferBatch", status)
    }

    /// Device-to-host copies in one submission, `srcs[i]` into `dsts[i]`.
    ///
    /// # Safety
    /// Each `dsts[i]` must hold `srcs[i]`'s bytes of pinned host memory, and
    /// both sides must stay valid until the copies complete.
    pub unsafe fn copy_buffer_to_host_batch(
        &self,
        dsts: &[*mut c_void],
        srcs: &[BufferView<'_>],
    ) -> Result<(), DriverError> {
        assert_eq!(dsts.len(), srcs.len());
        let srcs: Vec<M_DriverBufferView> = srcs.iter().map(BufferView::raw).collect();
        // SAFETY: both arrays hold `dsts.len()` entries; the driver checks the
        // views, and the caller vouches for the host side and the lifetimes.
        let status = unsafe {
            M_DriverCopyBufferToHostBatch(self.0.as_ptr(), dsts.as_ptr(), srcs.as_ptr(), dsts.len())
        };
        check("M_DriverCopyBufferToHostBatch", status)
    }

    /// # Safety
    /// `dst`'s buffer must stay alive until the fill completes.
    pub unsafe fn fill_buffer(&self, dst: BufferView<'_>, value: u8) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live; the driver checks the view, and the
        // caller vouches for its lifetime.
        let status = unsafe { M_DriverFillBuffer(self.0.as_ptr(), dst.raw(), value) };
        check("M_DriverFillBuffer", status)
    }

    /// Orders work enqueued here after this call behind `other`'s work so far.
    pub fn wait_for(&self, other: &Self) -> Result<(), DriverError> {
        // SAFETY: both handles are live.
        let status = unsafe { M_DriverStreamWaitFor(self.0.as_ptr(), other.0.as_ptr()) };
        check("M_DriverStreamWaitFor", status)
    }

    /// Orders work enqueued here after this call behind everything enqueued
    /// on `device`'s shared context so far.
    pub fn wait_for_device(&self, device: &Device) -> Result<(), DriverError> {
        // SAFETY: both handles are live.
        let status = unsafe { M_DriverStreamWaitForDevice(self.0.as_ptr(), device.as_ptr()) };
        check("M_DriverStreamWaitForDevice", status)
    }

    /// Orders work enqueued here after this call to start only once `flag`
    /// holds at least `value`. While it is pending, the thread that will
    /// signal `flag` must not wait for this stream or the device.
    #[cfg(test)]
    pub fn wait_flag(&self, flag: &CompletionFlag, value: u64) -> Result<(), DriverError> {
        // SAFETY: both handles are live.
        let status =
            unsafe { max_sys::M_DriverStreamWaitFlag(self.0.as_ptr(), flag.0.as_ptr(), value) };
        check("M_DriverStreamWaitFlag", status)
    }

    /// Runs `function(user_data)` once on a driver thread after the work
    /// enqueued here so far; later work waits until it returns. CUDA and HIP
    /// only. On failure `function` never runs.
    ///
    /// # Safety
    /// `function` must not unwind, block on this stream's work, or call into
    /// the driver except [`CompletionFlag::reset`], and `user_data` must
    /// stay valid until it runs.
    pub unsafe fn enqueue_host_function(
        &self,
        function: unsafe extern "C" fn(*mut c_void),
        user_data: *mut c_void,
    ) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live; the caller vouches for `function` and
        // `user_data`.
        let status = unsafe {
            M_DriverStreamEnqueueHostFunction(self.0.as_ptr(), Some(function), user_data)
        };
        check("M_DriverStreamEnqueueHostFunction", status)
    }

    /// Whether work enqueued here is recorded into a device graph instead of
    /// running now. A failed vendor query reads as false.
    pub fn is_capturing(&self) -> Result<bool, DriverError> {
        let mut capturing = false;
        // SAFETY: `self.0` is live and `capturing` is a valid out-pointer.
        let status = unsafe { M_DriverStreamIsCapturing(self.0.as_ptr(), &raw mut capturing) };
        check("M_DriverStreamIsCapturing", status)?;
        Ok(capturing)
    }

    /// An event that fires once the work enqueued here so far completes.
    pub fn record_new_event(&self) -> Result<Event, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverStreamRecordNewEvent(self.0.as_ptr(), &raw mut out) };
        created("M_DriverStreamRecordNewEvent", status, out).map(Event)
    }

    /// Fires `event` once the work enqueued here so far completes.
    pub fn record(&self, event: &Event) -> Result<(), DriverError> {
        // SAFETY: both handles are live.
        let status = unsafe { M_DriverStreamRecordEvent(self.0.as_ptr(), event.0.as_ptr()) };
        check("M_DriverStreamRecordEvent", status)
    }

    /// # Errors
    /// Includes failures the queue's earlier work reported.
    pub fn synchronize(&self) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live.
        let status = unsafe { M_DriverStreamSynchronize(self.0.as_ptr()) };
        check("M_DriverStreamSynchronize", status)
    }

    /// The `CUstream` or `hipStream_t`, for an API that takes a raw queue.
    /// Null when the backend has none.
    pub fn native_handle(&self) -> Result<*mut c_void, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverStreamNativeHandle(self.0.as_ptr(), &raw mut out) };
        check("M_DriverStreamNativeHandle", status)?;
        Ok(out)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the handle and destroys it exactly once.
        let status = unsafe { M_DriverStreamDestroy(self.0.as_ptr()) };
        report_release("M_DriverStreamDestroy", status);
    }
}

/// A point on a stream the host can wait for.
#[derive(Debug)]
pub struct Event(NonNull<M_DriverEvent>);

// SAFETY: any thread may use a driver handle (see module docs). Not `Sync`:
// the header forbids concurrent use of one event.
unsafe impl Send for Event {}

impl Event {
    /// An event without timing, recordable on any stream of `device`.
    pub fn new(device: &Device) -> Result<Self, DriverError> {
        Self::create(device, false)
    }

    /// An event with timing, so [`Self::elapsed_ms`] can measure between two
    /// of them. Timing is fixed at creation; both events of a measurement
    /// need it.
    pub fn new_timed(device: &Device) -> Result<Self, DriverError> {
        Self::create(device, true)
    }

    fn create(device: &Device, enable_timing: bool) -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `device` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverEventCreate(device.as_ptr(), enable_timing, &raw mut out) };
        created("M_DriverEventCreate", status, out).map(Self)
    }

    /// Blocks until the work recorded before the event completes.
    pub fn synchronize(&self) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live.
        let status = unsafe { M_DriverEventSynchronize(self.0.as_ptr()) };
        check("M_DriverEventSynchronize", status)
    }

    pub fn is_ready(&self) -> Result<bool, DriverError> {
        let mut ready = false;
        // SAFETY: `self.0` is live and `ready` is a valid out-pointer.
        let status = unsafe { M_DriverEventIsReady(self.0.as_ptr(), &raw mut ready) };
        check("M_DriverEventIsReady", status)?;
        Ok(ready)
    }

    /// The milliseconds between `start` and `end`, which both need timing
    /// and both need to have fired.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f64, DriverError> {
        let mut elapsed = 0.0;
        // SAFETY: both event handles are live and `elapsed` is a valid
        // out-pointer.
        let status = unsafe {
            M_DriverEventElapsedTimeMs(start.0.as_ptr(), end.0.as_ptr(), &raw mut elapsed)
        };
        check("M_DriverEventElapsedTimeMs", status)?;
        Ok(elapsed)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the handle and destroys it exactly once.
        let status = unsafe { M_DriverEventDestroy(self.0.as_ptr()) };
        report_release("M_DriverEventDestroy", status);
    }
}

/// A 64-bit value the host signals and a stream waits on. Dropping it while a
/// wait on it is pending is undefined behavior, and on CUDA and HIP the drop
/// frees pinned memory, which waits for the device.
#[derive(Debug)]
pub struct CompletionFlag(NonNull<M_DriverCompletionFlag>);

// SAFETY: any thread may use a driver handle (see module docs).
unsafe impl Send for CompletionFlag {}
// SAFETY: as for `Send`; signal and reset are single stores.
unsafe impl Sync for CompletionFlag {}

impl CompletionFlag {
    /// A flag on `device`, holding 0.
    pub fn new(device: &Device) -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `device` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverCompletionFlagCreate(device.as_ptr(), &raw mut out) };
        created("M_DriverCompletionFlagCreate", status, out).map(Self)
    }

    /// Stores `value` with release ordering. It must not be lower than the
    /// flag's value until a [`reset`](Self::reset).
    pub fn signal(&self, value: u64) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live.
        let status = unsafe { M_DriverCompletionFlagSignal(self.0.as_ptr(), value) };
        check("M_DriverCompletionFlagSignal", status)
    }

    /// Stores 0; returns whether it succeeded. Must not race a pending wait on
    /// the flag. Builds no error, because the one caller is a host-function
    /// callback, where the reset is the only driver call the header allows.
    pub fn reset(&self) -> bool {
        // SAFETY: `self.0` is live.
        unsafe { M_DriverCompletionFlagReset(self.0.as_ptr()) == M_DriverStatus::M_DRIVER_OK }
    }

    /// The value a graph's `wait_host_value` payload takes for this flag:
    /// the address of the driver's own flag object, valid while `self` is.
    pub fn graph_handle(&self) -> Result<u64, DriverError> {
        let mut out = 0;
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverCompletionFlagGraphHandle(self.0.as_ptr(), &raw mut out) };
        check("M_DriverCompletionFlagGraphHandle", status)?;
        Ok(out)
    }
}

impl Drop for CompletionFlag {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the handle and destroys it exactly once.
        let status = unsafe { M_DriverCompletionFlagDestroy(self.0.as_ptr()) };
        report_release("M_DriverCompletionFlagDestroy", status);
    }
}

/// One reference to driver memory, dropped on drop: driver-allocated memory
/// is freed with its last reference, so wait for every copy through it first.
#[derive(Debug)]
pub struct Buffer(NonNull<M_DriverBuffer>);

// SAFETY: any thread may use a driver handle (see module docs).
unsafe impl Send for Buffer {}
// SAFETY: `DriverCAPI.h`'s design rules let any thread use a handle and
// restrict concurrent use of events only; every call through `&Buffer` takes
// a const handle.
unsafe impl Sync for Buffer {}

impl Buffer {
    /// Allocates `bytes` of host memory `device` can DMA to and from.
    pub fn pinned_host(device: &Device, bytes: u64) -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `device` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverBufferAllocate(device.as_ptr(), bytes, true, &raw mut out) };
        created("M_DriverBufferAllocate", status, out).map(Self)
    }

    /// `capacity` bytes of address space on `device`, rounded up to its commit
    /// granularity, with nothing committed. Committing takes the bytes from
    /// the device memory manager's budget; they go back when the last
    /// reference to the buffer drops.
    pub fn create_reserved(device: &Device, capacity: u64) -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `device` is live and `out` is a valid out-pointer.
        let status =
            unsafe { M_DriverBufferCreateReserved(device.as_ptr(), capacity, &raw mut out) };
        created("M_DriverBufferCreateReserved", status, out).map(Self)
    }

    /// Commits `[offset, offset + size)` of a reserved buffer. Both must be
    /// multiples of the commit granularity; pages already committed stay.
    pub fn commit(&self, offset: u64, size: u64) -> Result<(), DriverError> {
        // SAFETY: `self.0` is live.
        let status = unsafe { M_DriverBufferCommit(self.0.as_ptr(), offset, size) };
        check("M_DriverBufferCommit", status)
    }

    /// The bytes committed: all of them for a buffer that is not reserved.
    pub fn committed_size(&self) -> Result<u64, DriverError> {
        let mut out = 0;
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverBufferCommittedSize(self.0.as_ptr(), &raw mut out) };
        check("M_DriverBufferCommittedSize", status)?;
        Ok(out)
    }

    /// The buffer's byte size: a reserved buffer's rounded capacity.
    pub fn byte_size(&self) -> Result<u64, DriverError> {
        let mut out = 0;
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverBufferByteSize(self.0.as_ptr(), &raw mut out) };
        check("M_DriverBufferByteSize", status)?;
        Ok(out)
    }

    /// `bytes` of device memory at `address` on `device`, without copying it.
    /// Dropping the buffer, or any tensor made from it, frees nothing.
    ///
    /// # Safety
    /// The range must be memory allocated on `device` that stays allocated
    /// past every use of the buffer and of any tensor made from it.
    ///
    /// # Errors
    /// The driver's refusal, or a buffer that holds no memory or another size.
    /// Under the HAL the driver reports success with an empty buffer when it
    /// cannot wrap the range, which only a size query exposes.
    pub unsafe fn wrap_device(
        device: &Device,
        address: *mut c_void,
        bytes: u64,
    ) -> Result<Self, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `device` is live and `out` is a valid out-pointer; the
        // caller keeps the range allocated.
        let status = unsafe {
            M_DriverBufferFromPointer(device.as_ptr(), address, bytes, false, &raw mut out)
        };
        let buffer = created("M_DriverBufferFromPointer", status, out).map(Self)?;
        // TODO(DRIV-895): drop the size check once the call reports a wrap
        // that holds no memory.
        let wrapped = buffer.byte_size().map_err(|err| DriverError::View {
            reason: format!("the driver wrapped no memory at {address:p}: {err}"),
        })?;
        if wrapped != bytes {
            return Err(DriverError::View {
                reason: format!("the driver wrapped {wrapped} bytes at {address:p}, not {bytes}"),
            });
        }
        Ok(buffer)
    }

    /// A reference to the memory behind `tensor`, which stays allocated while
    /// either holds it. Offsets into it are offsets into the tensor.
    pub fn from_tensor(tensor: &TensorHandle) -> Result<Self, DriverError> {
        if tensor.is_null() {
            return Err(DriverError::View {
                reason: "the tensor handle is null".to_owned(),
            });
        }
        // SAFETY: `tensor` is a live, non-null handle; the result is a new
        // reference this wrapper releases.
        let out = unsafe { M_getTensorDriverBuffer(tensor.as_ptr()) };
        NonNull::new(out)
            .map(Self)
            .ok_or_else(|| DriverError::View {
                reason: "the tensor has no storage, or none of it".to_owned(),
            })
    }

    /// Gives up ownership of the handle without releasing it, for a caller
    /// that hands the reference to another owner.
    pub fn into_raw(self) -> *mut M_DriverBuffer {
        std::mem::ManuallyDrop::new(self).0.as_ptr()
    }

    /// The host address of pinned host memory. Only host memory's address
    /// leaves this module; device memory goes through [`Self::view`].
    pub fn address(&self) -> Result<*mut c_void, DriverError> {
        let mut out = ptr::null_mut();
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverBufferPointer(self.0.as_ptr(), &raw mut out) };
        check("M_DriverBufferPointer", status)?;
        Ok(out)
    }

    /// The handle, for a C interface that takes driver buffers.
    pub(crate) fn as_raw(&self) -> *const M_DriverBuffer {
        self.0.as_ptr()
    }

    /// `size` bytes from `offset`. The driver refuses a range past the end
    /// when the view is used.
    #[must_use]
    pub fn view(&self, offset: u64, size: u64) -> BufferView<'_> {
        BufferView {
            buffer: self,
            offset,
            size,
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the reference and releases it exactly once.
        let status = unsafe { M_DriverBufferDestroy(self.0.as_ptr()) };
        report_release("M_DriverBufferDestroy", status);
    }
}

/// A byte range of a [`Buffer`]: how a copy names device memory.
#[derive(Debug, Clone, Copy)]
pub struct BufferView<'a> {
    buffer: &'a Buffer,
    offset: u64,
    size: u64,
}

impl BufferView<'_> {
    fn raw(&self) -> M_DriverBufferView {
        M_DriverBufferView {
            buffer: self.buffer.0.as_ptr(),
            offset: self.offset,
            size: self.size,
        }
    }
}

/// How [`HostRegion::create`] backs the region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostRegionAlloc {
    /// One anonymous mapping, registered with the device chunk by chunk.
    Registered { mlock: bool },
    /// One pinned driver allocation per chunk.
    Driver,
}

/// Pinned host staging the driver allocates in whole-row chunks, released on
/// drop. Dropping does not wait for copies: synchronize every queue that
/// copied through it first.
#[derive(Debug)]
pub struct HostRegion(NonNull<M_DriverHostRegion>);

// SAFETY: any thread may use a driver handle (see module docs).
unsafe impl Send for HostRegion {}
// SAFETY: as for `Send`; every call through `&HostRegion` only reads.
unsafe impl Sync for HostRegion {}

impl HostRegion {
    /// `chunk_bytes` and `touch_threads` of 0 take the driver's defaults.
    pub fn create(
        device: &Device,
        byte_size: u64,
        row_bytes: u64,
        chunk_bytes: u64,
        alloc: HostRegionAlloc,
        touch_threads: u32,
    ) -> Result<Self, DriverError> {
        let (driver_alloc, mlock) = match alloc {
            HostRegionAlloc::Registered { mlock } => (false, mlock),
            HostRegionAlloc::Driver => (true, false),
        };
        let mut out = ptr::null_mut();
        // SAFETY: `device` is live and `out` is a valid out-pointer.
        let status = unsafe {
            M_DriverHostRegionCreate(
                device.as_ptr(),
                byte_size,
                row_bytes,
                chunk_bytes,
                driver_alloc,
                mlock,
                touch_threads,
                &raw mut out,
            )
        };
        created("M_DriverHostRegionCreate", status, out).map(Self)
    }

    /// Bytes in every chunk but the last, which may be shorter.
    pub fn chunk_bytes(&self) -> Result<u64, DriverError> {
        let mut out = 0;
        // SAFETY: `self.0` is live and `out` is a valid out-pointer.
        let status = unsafe { M_DriverHostRegionChunkBytes(self.0.as_ptr(), &raw mut out) };
        check("M_DriverHostRegionChunkBytes", status)?;
        Ok(out)
    }

    /// Each chunk's host address, in order, valid while `self` is.
    pub fn chunk_addresses(&self) -> Result<Vec<*mut c_void>, DriverError> {
        let mut count = 0;
        // SAFETY: `self.0` is live and `count` is a valid out-pointer.
        let status = unsafe { M_DriverHostRegionChunkCount(self.0.as_ptr(), &raw mut count) };
        check("M_DriverHostRegionChunkCount", status)?;
        (0..count)
            .map(|index| {
                let mut out = ptr::null_mut();
                // SAFETY: `self.0` is live, `index` is below the count, and
                // `out` is a valid out-pointer.
                let status =
                    unsafe { M_DriverHostRegionChunkAddress(self.0.as_ptr(), index, &raw mut out) };
                check("M_DriverHostRegionChunkAddress", status).map(|()| out)
            })
            .collect()
    }
}

impl Drop for HostRegion {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the handle and destroys it exactly once.
        let status = unsafe { M_DriverHostRegionDestroy(self.0.as_ptr()) };
        report_release("M_DriverHostRegionDestroy", status);
    }
}

/// Enables bidirectional peer access between every pair of accelerators.
pub fn enable_all_peer_access() -> Result<(), DriverError> {
    // SAFETY: takes no arguments.
    check("M_DriverEnableAllPeerAccess", unsafe {
        M_DriverEnableAllPeerAccess()
    })
}

/// Whether every pair of accelerators can reach each other's memory by
/// address.
pub fn all_peer_access_enabled() -> Result<bool, DriverError> {
    let mut enabled = false;
    // SAFETY: `enabled` is a valid out-pointer.
    let status = unsafe { M_DriverAllPeerAccessEnabled(&raw mut enabled) };
    check("M_DriverAllPeerAccessEnabled", status)?;
    Ok(enabled)
}

/// One [`Device`] and its shared queue per accelerator, in registration order.
#[derive(Debug)]
pub struct DriverDevices {
    // Declared first so the streams drop before the devices they came from.
    streams: Vec<Stream>,
    devices: Vec<Device>,
}

impl DriverDevices {
    pub fn open(ordinals: &[usize]) -> Result<Self, DriverError> {
        let mut devices = Vec::with_capacity(ordinals.len());
        let mut streams = Vec::with_capacity(ordinals.len());
        for &ordinal in ordinals {
            let ordinal = i64::try_from(ordinal).map_err(|_| DriverError::Call {
                call: "M_DriverAcceleratorDeviceCreate",
                status: M_DriverStatus::M_DRIVER_INVALID_ARGUMENT.0.cast_signed(),
                message: format!("ordinal {ordinal} does not fit an i64"),
            })?;
            let device = Device::accelerator(ordinal)?;
            streams.push(device.stream()?);
            devices.push(device);
        }
        Ok(Self { streams, devices })
    }

    /// The CPU device and a queue of its own, as the one device of a host
    /// runtime. MAX runs no CPU work on a driver queue, so this one orders
    /// only the engine's own copies, which run later on a worker: the
    /// runtime bridge waits for each before it returns, since MAX's forward
    /// never waits for this queue.
    pub fn open_host() -> Result<Self, DriverError> {
        let device = Device::cpu()?;
        Ok(Self {
            streams: vec![Stream::create(&device)?],
            devices: vec![device],
        })
    }

    #[must_use]
    pub fn device(&self, index: usize) -> &Device {
        &self.devices[index]
    }

    #[must_use]
    pub fn stream(&self, index: usize) -> &Stream {
        &self.streams[index]
    }
}

#[cfg(test)]
mod tests {
    use max_sys::{M_DRIVER_CAPI_VERSION_MAJOR, M_DRIVER_CAPI_VERSION_MINOR, M_DriverStatus};

    use super::{DriverError, accelerator_geometry, check, check_version_raw, known};

    const MAJOR: u32 = M_DRIVER_CAPI_VERSION_MAJOR;
    const MINOR: u32 = M_DRIVER_CAPI_VERSION_MINOR;

    fn packed(major: u32, minor: u32) -> u32 {
        (major << 24) | (minor << 16)
    }

    #[test]
    fn memory_unknown_is_none() {
        assert_eq!(known(u64::MAX), None);
        assert_eq!(known(0), Some(0));
    }

    #[test]
    fn check_maps_ok_to_ok() {
        assert!(check("x", M_DriverStatus::M_DRIVER_OK).is_ok());
    }

    #[test]
    fn accelerator_geometry_refuses_an_ordinal_beyond_i64() {
        let err = accelerator_geometry(usize::MAX).expect_err("out of range");
        assert!(!err.is_empty());
    }

    #[test]
    fn unknown_status_is_an_error() {
        match check("x", M_DriverStatus(0x7fff)) {
            Err(DriverError::Call { call, status, .. }) => {
                assert_eq!(call, "x");
                assert_eq!(status, 0x7fff);
            }
            other => panic!("expected a call error, got {other:?}"),
        }
    }

    #[test]
    fn version_major_mismatch_is_incompatible() {
        assert_eq!(
            check_version_raw(packed(MAJOR + 1, MINOR + 1)),
            Err(DriverError::Incompatible {
                major: MAJOR + 1,
                minor: MINOR + 1,
            })
        );
    }

    #[test]
    fn version_older_major_is_incompatible() {
        assert_eq!(
            check_version_raw(packed(MAJOR - 1, 0xff)),
            Err(DriverError::Incompatible {
                major: MAJOR - 1,
                minor: 0xff,
            })
        );
    }

    /// A first minor of a major has no older minor to refuse.
    #[test]
    fn version_older_minor_is_incompatible() {
        let Some(older) = MINOR.checked_sub(1) else {
            return;
        };
        assert_eq!(
            check_version_raw(packed(MAJOR, older)),
            Err(DriverError::Incompatible {
                major: MAJOR,
                minor: older,
            })
        );
    }

    #[test]
    fn version_same_or_newer_minor_is_compatible() {
        assert_eq!(check_version_raw(packed(MAJOR, MINOR) | 7), Ok(()));
        assert_eq!(check_version_raw(packed(MAJOR, MINOR + 1)), Ok(()));
    }
}
