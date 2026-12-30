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
//! Owned wrappers over the MAX driver's opaque handles.
//!
//! Each wrapper releases its handle exactly once, when it drops or, for a
//! [`Mapping`], when [`Mapping::unregister`] consumes it, and turns a failing
//! status into a [`DriverError`] carrying the driver's message, read on the
//! same thread right after the call because the driver keeps that message per
//! thread. The wrappers stay mechanical on purpose, since the connector's
//! device interface decides how the backend combines them.
//!
//! Every handle is `Send` and `Sync` because the header declares the driver's
//! handles thread safe and has the driver make its own context current around
//! each operation, so no caller ever has to bind one first.

use std::{
    ffi::{CStr, c_char, c_void},
    mem::ManuallyDrop,
    ptr::{NonNull, null_mut},
};

use super::{
    error::{DriverError, Result, StatusKind},
    loader::Api,
    sys,
};

/// How many times a size then copy read starts over when the value grew
/// between asking for its size and copying it.
const READ_ATTEMPTS: usize = 4;

/// Turns an address the connector tracks as an integer back into the pointer
/// the C API takes.
fn address(value: u64) -> *mut c_void {
    value as usize as *mut c_void
}

/// Turns a pointer the C API hands back into the integer address the
/// connector tracks.
fn address_of(pointer: *mut c_void) -> u64 {
    pointer as usize as u64
}

/// What a size then copy read produced.
#[derive(Debug, PartialEq, Eq)]
enum SizedRead {
    /// The value, without its terminating NUL.
    Value(String),

    /// The driver reported no value, which for a query means it failed.
    Empty,

    /// The value grew between the size call and the copy on every attempt.
    KeptGrowing,
}

/// Reads a value the header reports with its size then copy convention.
///
/// `read` gets the buffer to fill, empty when only the size is wanted, and
/// returns the size the value needs including its NUL, copying it only when
/// the buffer is large enough. A value that grows between the two calls is
/// read again at its new size, a bounded number of times.
fn read_sized(mut read: impl FnMut(&mut [u8]) -> usize) -> SizedRead {
    let mut needed = read(&mut []);

    for _ in 0..READ_ATTEMPTS {
        if needed == 0 {
            return SizedRead::Empty;
        }

        let mut buffer = vec![0_u8; needed];
        let now_needed = read(&mut buffer);

        if now_needed == 0 {
            return SizedRead::Empty;
        }

        if now_needed <= buffer.len() {
            return SizedRead::Value(decode(&buffer));
        }

        // the value grew, so nothing was copied and the new size is the one to
        // allocate on the next attempt
        needed = now_needed;
    }

    SizedRead::KeptGrowing
}

fn decode(buffer: &[u8]) -> String {
    CStr::from_bytes_until_nul(buffer)
        .map(|text| text.to_string_lossy().into_owned())
        .unwrap_or_else(|_| String::from_utf8_lossy(buffer).into_owned())
}

/// Calls a size then copy entry point with `buffer`, passing a null pointer
/// when the buffer is empty so the call only reports the size.
fn call_sized(buffer: &mut [u8], entry: impl FnOnce(*mut c_char, usize) -> usize) -> usize {
    let pointer = if buffer.is_empty() {
        null_mut()
    } else {
        buffer.as_mut_ptr().cast()
    };

    entry(pointer, buffer.len())
}

/// Turns what a read of the driver's message produced into the text an error
/// carries.
///
/// The driver ends many messages with a second line that suggests a debug
/// setting, so the lines are joined with single spaces to keep each error on
/// one log line without dropping any of its text.
fn message_text(read: SizedRead) -> String {
    match read {
        SizedRead::Value(message) => one_line(&message),
        SizedRead::Empty => String::from("the driver recorded no message"),
        SizedRead::KeptGrowing => {
            String::from("the driver message kept changing while it was read")
        }
    }
}

/// Joins the lines of `text` with single spaces, trimming each line and
/// skipping the empty ones.
fn one_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Reads the message the driver recorded for this thread's last failed call.
#[expect(unsafe_code, reason = "calls the resolved M_DriverLastErrorMessage")]
fn last_error_message(api: &Api) -> String {
    let read = |buffer: &mut [u8]| {
        call_sized(buffer, |pointer, capacity| {
            // SAFETY: the pointer is null with no capacity, which only asks for
            // the size, or it is writable for `capacity` bytes
            unsafe { (api.last_error_message)(pointer, capacity) }
        })
    };

    message_text(read_sized(read))
}

/// Reads a value an entry point reports with the size then copy convention.
/// An empty answer is how such a query fails, so its reason is the message the
/// driver recorded for this thread, read before any other call can replace it.
fn read_value(
    api: &Api,
    call: &'static str,
    entry: impl Fn(*mut c_char, usize) -> usize,
) -> Result<String> {
    let read = |buffer: &mut [u8]| call_sized(buffer, &entry);

    match read_sized(read) {
        SizedRead::Value(value) => Ok(value),
        SizedRead::Empty => Err(DriverError::NoAnswer {
            call,
            reason: last_error_message(api),
        }),
        SizedRead::KeptGrowing => Err(DriverError::NoAnswer {
            call,
            reason: String::from("the value kept changing while it was read"),
        }),
    }
}

/// Converts a status into a result, reading the failure message right away so
/// no other driver call on this thread can replace it first.
fn check(api: &Api, call: &'static str, status: sys::M_DriverStatus) -> Result<()> {
    let Some(kind) = StatusKind::from_status(status) else {
        return Ok(());
    };

    Err(DriverError::Call {
        call,
        kind,
        message: last_error_message(api),
    })
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    /// The releases the driver refused on this thread, which tests read
    /// because the report itself goes to standard error.
    pub static REFUSED_RELEASES: std::cell::RefCell<Vec<&'static str>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Reports a release the driver refused, which the header documents only for
/// a null handle that no wrapper here holds.
///
/// A release runs in a destructor, which has no caller to hand the failure
/// to, and this crate takes no logging dependency because adding any
/// dependency to it edits mach's lockfile, so the report goes to standard
/// error, which MAX and Mach both capture into the process log. The write
/// ignores its own failure, because a panic from a closed or full stderr
/// inside a destructor would abort a process that is already unwinding.
fn report_release(api: &Api, call: &'static str, status: sys::M_DriverStatus) {
    use std::io::Write as _;

    let Err(error) = check(api, call, status) else {
        return;
    };

    #[cfg(any(test, feature = "test-util"))]
    REFUSED_RELEASES.with(|refused| refused.borrow_mut().push(call));

    writeln!(
        std::io::stderr(),
        "max-driver could not release a driver handle: {error}"
    )
    .ok();
}

/// Reports a priority hint that a library without
/// `M_DriverStreamCreateWithPriority` cannot honor. It writes to standard
/// error for the reason [`report_release`] gives.
fn report_dropped_priority(api: &Api, priority: StreamPriority) {
    use std::io::Write as _;

    let (major, minor, _) = api.version();

    writeln!(
        std::io::stderr(),
        "The MAX driver library {} implements C API {major}.{minor}, which has no \
         M_DriverStreamCreateWithPriority, so a stream asked for at {priority:?} \
         priority runs at the default priority",
        api.library()
    )
    .ok();
}

#[expect(unsafe_code, reason = "calls through the resolved C API entry points")]
impl Api {
    /// The number of accelerators the driver can see, which is 0 on a host
    /// without one.
    pub fn accelerator_count(&self) -> i64 {
        // SAFETY: the call takes no arguments and never fails
        unsafe { (self.accelerator_count)() }
    }
}

/// An accelerator and the process wide context MAX also uses for it.
pub struct Device {
    api: &'static Api,
    raw: NonNull<sys::M_DriverDevice>,
}

#[expect(unsafe_code, reason = "the header declares device handles thread safe")]
// SAFETY: the header declares device handles thread safe, so one may move to
// another thread
unsafe impl Send for Device {}

#[expect(unsafe_code, reason = "the header declares device handles thread safe")]
// SAFETY: the header declares device handles thread safe, so threads may share
// one
unsafe impl Sync for Device {}

#[expect(unsafe_code, reason = "calls through the resolved C API entry points")]
impl Device {
    /// Retains the accelerator at `ordinal`, which is the same ordinal MAX
    /// reports as the device's id.
    pub fn accelerator(api: &'static Api, ordinal: u64) -> Result<Self> {
        const CALL: &str = "M_DriverAcceleratorDeviceCreate";

        let ordinal = i64::try_from(ordinal).map_err(|_| DriverError::Rejected {
            call: CALL,
            reason: format!("ordinal {ordinal} does not fit the C API's signed 64 bit ordinal"),
        })?;

        let mut raw = null_mut();

        // SAFETY: `raw` is a valid out pointer for the duration of the call
        let status = unsafe { (api.accelerator_device_create)(ordinal, &mut raw) };
        check(api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        Ok(Self { api, raw })
    }

    /// The device's API name, which is `cuda` or `hip` for every GPU dKV
    /// drives.
    pub fn api_name(&self) -> Result<String> {
        read_value(self.api, "M_DriverDeviceApi", |pointer, capacity| {
            // SAFETY: the device handle is live, and the pointer is null with
            // no capacity, which only asks for the size, or it is writable for
            // `capacity` bytes
            unsafe { (self.api.device_api)(self.raw.as_ptr(), pointer, capacity) }
        })
    }

    /// The device's 16 UUID bytes exactly as the vendor reports them, which
    /// only render one way per API.
    pub fn uuid(&self) -> Result<[u8; 16]> {
        let mut bytes = [0_u8; 16];

        // SAFETY: the device handle is live and `bytes` is writable for the 16
        // bytes the call writes
        let status = unsafe { (self.api.device_uuid)(self.raw.as_ptr(), bytes.as_mut_ptr()) };
        check(self.api, "M_DriverDeviceUuid", status)?;

        Ok(bytes)
    }

    /// The device's PCI bus id in the vendor's own spelling, which a caller
    /// rewrites in the kernel's before it names a sysfs entry with it.
    pub fn pci_bus_id(&self) -> Result<String> {
        read_value(self.api, "M_DriverDevicePciBusId", |pointer, capacity| {
            // SAFETY: the device handle is live, and the pointer is null with
            // no capacity, which only asks for the size, or it is writable for
            // `capacity` bytes
            unsafe { (self.api.device_pci_bus_id)(self.raw.as_ptr(), pointer, capacity) }
        })
    }

    /// Whether this device can reach `peer`'s memory directly. This only asks,
    /// so access still has to be enabled before a peer copy.
    pub fn can_access(&self, peer: &Device) -> Result<bool> {
        let mut reachable = false;

        // SAFETY: both device handles are live and `reachable` is a valid out
        // pointer
        let status = unsafe {
            (self.api.device_can_access)(self.raw.as_ptr(), peer.raw.as_ptr(), &mut reachable)
        };
        check(self.api, "M_DriverDeviceCanAccess", status)?;

        Ok(reachable)
    }

    /// Enables this device's access to `peer`'s memory in one direction, which
    /// is harmless to repeat.
    pub fn enable_peer_access(&self, peer: &Device) -> Result<()> {
        // SAFETY: both device handles are live
        let status =
            unsafe { (self.api.device_enable_peer_access)(self.raw.as_ptr(), peer.raw.as_ptr()) };

        check(self.api, "M_DriverDeviceEnablePeerAccess", status)
    }

    /// Makes this device's context current on the calling thread.
    ///
    /// The driver's own calls never need this. It exists for foreign code on
    /// the same thread, such as a transport registering device memory, that
    /// expects a current context.
    pub fn bind_to_current_thread(&self) -> Result<()> {
        // SAFETY: the device handle is live
        let status = unsafe { (self.api.device_bind_to_current_thread)(self.raw.as_ptr()) };

        check(self.api, "M_DriverDeviceBindToCurrentThread", status)
    }
}

impl Drop for Device {
    #[expect(unsafe_code, reason = "releases the handle through the C API")]
    fn drop(&mut self) {
        // SAFETY: the handle came from a create call and is released only here
        let status = unsafe { (self.api.device_destroy)(self.raw.as_ptr()) };

        report_release(self.api, "M_DriverDeviceDestroy", status);
    }
}

/// Priority hint for [`Stream::create_with_priority`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamPriority {
    /// Backend default priority.
    Default,
    /// Greatest (highest) priority the device supports.
    High,
    /// Least (lowest) priority the device supports.
    Low,
}

/// An in order queue on a device.
///
/// A stream the connector creates owns its queue and can carry copies. A
/// stream adopted from a native handle only orders work, which is how the
/// connector waits on MAX's compute stream without owning it.
pub struct Stream {
    api: &'static Api,
    raw: NonNull<sys::M_DriverStream>,
}

#[expect(unsafe_code, reason = "the header declares stream handles thread safe")]
// SAFETY: the header declares stream handles thread safe, so one may move to
// another thread
unsafe impl Send for Stream {}

#[expect(unsafe_code, reason = "the header declares stream handles thread safe")]
// SAFETY: the header declares stream handles thread safe, so threads may share
// one
unsafe impl Sync for Stream {}

#[expect(
    unsafe_code,
    reason = "calls through the resolved C API entry points, and the copies are \
              unsafe because their callers guarantee the address ranges"
)]
impl Stream {
    /// Creates a stream with its own pooled queue on `device` that does not
    /// synchronize with the vendor's legacy default stream, so copies on it
    /// only wait for what the caller orders them after. Every stream the C
    /// API creates is made that way, except in a library built with the HAL
    /// device context, which hands out its base queue, and that queue may
    /// synchronize with the legacy default stream.
    pub fn create_non_blocking(device: &Device) -> Result<Self> {
        const CALL: &str = "M_DriverStreamCreate";

        let mut raw = null_mut();

        // SAFETY: the device handle is live and `raw` is a valid out pointer
        let status = unsafe { (device.api.stream_create)(device.raw.as_ptr(), &mut raw) };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        Ok(Self {
            api: device.api,
            raw,
        })
    }

    /// Like [`Stream::create_non_blocking`], with an explicit priority hint.
    ///
    /// A library that predates `M_DriverStreamCreateWithPriority` (C API
    /// before 2.4) gets a default priority stream from
    /// [`Stream::create_non_blocking`] instead, and a dropped `High` or `Low`
    /// hint is reported to standard error. A caller that has to know
    /// beforehand asks [`Api::supports_stream_priority`].
    pub fn create_with_priority(device: &Device, priority: StreamPriority) -> Result<Self> {
        let Some(create_fn) = device.api.stream_create_with_priority else {
            if priority != StreamPriority::Default {
                report_dropped_priority(device.api, priority);
            }

            return Self::create_non_blocking(device);
        };
        const CALL: &str = "M_DriverStreamCreateWithPriority";

        let mut raw = null_mut();
        let raw_priority = match priority {
            StreamPriority::Default => sys::M_DRIVER_STREAM_PRIORITY_DEFAULT,
            StreamPriority::High => sys::M_DRIVER_STREAM_PRIORITY_HIGH,
            StreamPriority::Low => sys::M_DRIVER_STREAM_PRIORITY_LOW,
        };

        // SAFETY: the device handle is live, `raw_priority` is a valid
        // `M_DriverStreamPriority` enumerator, and `raw` is a valid out pointer
        let status = unsafe { create_fn(device.raw.as_ptr(), raw_priority, &mut raw) };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        Ok(Self {
            api: device.api,
            raw,
        })
    }

    /// Retains the queue MAX enqueues `device`'s own work on, so event records
    /// and copies through it are ordered with MAX's work. Unlike
    /// [`Stream::adopt`], it needs no native handle, so it also works in a
    /// library built with the HAL device context.
    ///
    /// It shares the device's pending error slot, so an error a call through
    /// it returns may be one MAX recorded earlier, such as a deferred free that
    /// failed, rather than one this call caused. A caller that only orders
    /// against MAX's queue and can supply the native handle can use
    /// [`Stream::adopt`], whose context keeps an error slot of its own.
    ///
    /// The CPU device refuses it, because MAX runs CPU work on contexts of its
    /// own.
    pub fn device_queue(device: &Device) -> Result<Self> {
        const CALL: &str = "M_DriverDeviceStream";

        let mut raw = null_mut();

        // SAFETY: the device handle is live and `raw` is a valid out pointer
        let status = unsafe { (device.api.device_stream)(device.raw.as_ptr(), &mut raw) };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        Ok(Self {
            api: device.api,
            raw,
        })
    }

    /// Adopts a vendor native queue, such as the `hipStream_t` behind MAX's
    /// compute stream, as a stream that records and waits on events but
    /// carries no copies.
    ///
    /// Every adoption builds a new driver context with a vendor stream of its
    /// own, which took about 16 ms on MI355, so a caller adopts each native
    /// queue once per device and keeps the result rather than adopting per
    /// transfer.
    ///
    /// # Safety
    ///
    /// `native` has to be a live queue of `device`'s vendor that belongs to
    /// `device`, and it has to outlive the returned stream, which never
    /// destroys it.
    pub unsafe fn adopt(device: &Device, native: u64) -> Result<Self> {
        const CALL: &str = "M_DriverStreamFromNativeHandle";

        let mut raw = null_mut();

        // SAFETY: the device handle is live, `raw` is a valid out pointer, and
        // the caller guarantees `native` is a live queue of this device
        let status = unsafe {
            (device.api.stream_from_native_handle)(device.raw.as_ptr(), address(native), &mut raw)
        };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        Ok(Self {
            api: device.api,
            raw,
        })
    }

    /// Blocks the calling thread until everything enqueued so far has run.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the stream handle is live
        let status = unsafe { (self.api.stream_synchronize)(self.raw.as_ptr()) };

        check(self.api, "M_DriverStreamSynchronize", status)
    }

    /// Records `event` so it fires once everything enqueued so far has run.
    ///
    /// # Safety
    ///
    /// No other thread may hold `event` yet. The header forbids two threads
    /// acting on one event at once, because recording it on one thread while
    /// another queries or waits on it races inside the backends, so events
    /// are shared between threads on the promise that nothing records one
    /// once it is shared (see the `Sync` implementation on [`Event`]).
    pub unsafe fn record(&self, event: &Event) -> Result<()> {
        // SAFETY: both handles are live and the caller guarantees no other
        // thread holds the event
        let status =
            unsafe { (self.api.stream_record_event)(self.raw.as_ptr(), event.raw.as_ptr()) };

        check(self.api, "M_DriverStreamRecordEvent", status)
    }

    /// Holds back work enqueued after this call until `event` fires, without
    /// blocking the calling thread.
    pub fn wait(&self, event: &Event) -> Result<()> {
        // SAFETY: both handles are live
        let status =
            unsafe { (self.api.stream_wait_for_event)(self.raw.as_ptr(), event.raw.as_ptr()) };

        check(self.api, "M_DriverStreamWaitForEvent", status)
    }

    /// Holds back work enqueued after this call until everything enqueued so
    /// far on `device`'s context has run, without blocking the calling
    /// thread. That context is MAX's own, so this orders the stream after
    /// MAX's work on the device.
    pub fn wait_for_device(&self, device: &Device) -> Result<()> {
        // SAFETY: both handles are live
        let status =
            unsafe { (self.api.stream_wait_for_device)(self.raw.as_ptr(), device.raw.as_ptr()) };

        check(self.api, "M_DriverStreamWaitForDevice", status)
    }

    /// Enqueues one copy per piece from its host address into its view, as
    /// one driver call. The driver checks every piece before it enqueues any,
    /// and an empty batch enqueues nothing.
    ///
    /// # Safety
    ///
    /// Every piece's host address has to be `size` bytes of host memory the
    /// device can DMA from, no two pieces may overlap, and every host range
    /// and buffer has to stay alive until the copies have run.
    pub unsafe fn copy_host_to_buffer_batch(&self, pieces: &[HostPiece<'_>]) -> Result<()> {
        let views: Vec<_> = pieces.iter().map(HostPiece::view).collect();
        let hosts: Vec<*const c_void> = pieces
            .iter()
            .map(|p| address(p.host).cast_const())
            .collect();

        // SAFETY: the stream and every buffer handle are live, both arrays
        // hold `pieces.len()` entries and outlive the call, and the caller
        // guarantees the host ranges and lifetimes
        let status = unsafe {
            (self.api.copy_host_to_buffer_batch)(
                self.raw.as_ptr(),
                views.as_ptr(),
                hosts.as_ptr(),
                pieces.len(),
            )
        };

        check(self.api, "M_DriverCopyHostToBufferBatch", status)
    }

    /// Enqueues one copy per piece from its view to its host address, as one
    /// driver call, which the driver checks as it does for
    /// [`Stream::copy_host_to_buffer_batch`].
    ///
    /// # Safety
    ///
    /// Every piece's host address has to be `size` bytes of host memory the
    /// device can DMA to, no two pieces may overlap, and every host range and
    /// buffer has to stay alive until the copies have run.
    pub unsafe fn copy_buffer_to_host_batch(&self, pieces: &[HostPiece<'_>]) -> Result<()> {
        let views: Vec<_> = pieces.iter().map(HostPiece::view).collect();
        let hosts: Vec<*mut c_void> = pieces.iter().map(|p| address(p.host)).collect();

        // SAFETY: the stream and every buffer handle are live, both arrays
        // hold `pieces.len()` entries and outlive the call, and the caller
        // guarantees the host ranges and lifetimes
        let status = unsafe {
            (self.api.copy_buffer_to_host_batch)(
                self.raw.as_ptr(),
                hosts.as_ptr(),
                views.as_ptr(),
                pieces.len(),
            )
        };

        check(self.api, "M_DriverCopyBufferToHostBatch", status)
    }

    /// Enqueues a direct copy of `size` bytes from `src` at `src_offset` into
    /// `dst` at `dst_offset`, where `dst` is on the device this stream runs on
    /// and `src` on a peer.
    ///
    /// The driver records nothing on and waits for nothing on the source
    /// device's context, so a compute stream on that device never stalls
    /// behind the copy and the ordering is the caller's to provide.
    ///
    /// # Safety
    ///
    /// Peer access to the source device has to be enabled, this stream has to
    /// wait on an event recorded where `src` was produced, and both buffers
    /// have to stay alive until an event recorded on this stream after the
    /// call has fired.
    pub unsafe fn copy_buffer_peer_unordered(
        &self,
        dst: &Buffer,
        dst_offset: u64,
        src: &Buffer,
        src_offset: u64,
        size: u64,
    ) -> Result<()> {
        // SAFETY: the stream and both buffer handles are live and the caller
        // guarantees the ordering, peer access and lifetimes
        let status = unsafe {
            (self.api.copy_buffer_peer_unordered)(
                self.raw.as_ptr(),
                dst.view(dst_offset, size),
                src.view(src_offset, size),
            )
        };

        check(self.api, "M_DriverCopyBufferPeerUnordered", status)
    }
}

/// One piece of a batch between host memory and a buffer: `size` bytes of
/// `buffer` from `offset`, and the host address on the other side.
pub struct HostPiece<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
    pub host: u64,
    pub size: u64,
}

impl HostPiece<'_> {
    fn view(&self) -> sys::M_DriverBufferView {
        self.buffer.view(self.offset, self.size)
    }
}

impl Drop for Stream {
    /// Releases the stream. Releasing the last reference to a stream's
    /// context synchronizes it first, so this can block until its queue
    /// drains.
    #[expect(unsafe_code, reason = "releases the handle through the C API")]
    fn drop(&mut self) {
        // SAFETY: the handle came from a create call and is released only here
        let status = unsafe { (self.api.stream_destroy)(self.raw.as_ptr()) };

        report_release(self.api, "M_DriverStreamDestroy", status);
    }
}

/// A point in a stream's timeline that the host or another stream waits on.
pub struct Event {
    api: &'static Api,
    raw: NonNull<sys::M_DriverEvent>,
}

#[expect(unsafe_code, reason = "the header lets any thread use a handle")]
// SAFETY: the header lets any thread use a handle, and a moved event is held
// by one thread
unsafe impl Send for Event {}

#[expect(
    unsafe_code,
    reason = "each event is recorded once before it is shared and only waited on after"
)]
// SAFETY: the header forbids two threads acting on one event at once, because
// recording it on one thread while another queries or waits on it races
// inside the backends. this crate records each event exactly once, right
// after creating it and before handing it to anyone, so no record can race
// another use, and `Stream::record` is unsafe so every call site has to say
// so. every later use waits on the event, synchronizes on it or reads its
// timing, and DriverCAPI.cpp modifies the event for none of them, as it notes
// for the wait, while its synchronize and elapsed time only call the vendor's
// own.
//
// TODO(CLIN-1968): the header's rule covers waits too, yet the connector
// shares one gate event across the waits of several lanes, which run on
// threads of their own and may wait at once. that is sound only while
// DriverCAPI.cpp's wait leaves the event unmodified, which its comment
// promises and the header does not, so a library whose wait starts to modify
// the event would break it with nothing here noticing. resolve it when the
// header allows concurrent waits on one event, or by giving each lane a gate
// event of its own
unsafe impl Sync for Event {}

#[expect(unsafe_code, reason = "calls through the resolved C API entry points")]
impl Event {
    /// Creates an event on `device`. Only an event created with `timing` can
    /// take part in [`Event::elapsed_ms`], and leaving it off makes recording
    /// cheaper.
    pub fn create(device: &Device, timing: bool) -> Result<Self> {
        const CALL: &str = "M_DriverEventCreate";

        let mut raw = null_mut();

        // SAFETY: the device handle is live and `raw` is a valid out pointer
        let status = unsafe { (device.api.event_create)(device.raw.as_ptr(), timing, &mut raw) };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        Ok(Self {
            api: device.api,
            raw,
        })
    }

    /// Blocks the calling thread until the event fires.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the event handle is live
        let status = unsafe { (self.api.event_synchronize)(self.raw.as_ptr()) };

        check(self.api, "M_DriverEventSynchronize", status)
    }

    /// The milliseconds between `start` and `end`, which both need timing and
    /// both need to have fired.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f64> {
        let mut elapsed = 0.0;

        // SAFETY: both event handles are live and `elapsed` is a valid out
        // pointer
        let status = unsafe {
            (start.api.event_elapsed_time_ms)(start.raw.as_ptr(), end.raw.as_ptr(), &mut elapsed)
        };
        check(start.api, "M_DriverEventElapsedTimeMs", status)?;

        Ok(elapsed)
    }
}

impl Drop for Event {
    #[expect(unsafe_code, reason = "releases the handle through the C API")]
    fn drop(&mut self) {
        // SAFETY: the handle came from a create call and is released only here
        let status = unsafe { (self.api.event_destroy)(self.raw.as_ptr()) };

        report_release(self.api, "M_DriverEventDestroy", status);
    }
}

/// A host range registered for DMA with a device.
///
/// On HIP the device reaches the range through an alias the driver chooses,
/// which differs from the host address, so copies use
/// [`Mapping::device_base`] while the host keeps reading and writing through
/// the address it registered.
///
/// The C API registers and unregisters on a context of its own for each
/// device rather than on the context MAX shares, so an error MAX recorded on
/// that shared context stays there for MAX to report, however many ranges are
/// registered.
///
/// [`Mapping::unregister`] is how a range is released. It unregisters on the
/// calling thread and returns the vendor's answer, and once it succeeds the
/// pages can be unmapped or registered again. A refused unregister leaves the
/// range registered, and the handle is gone either way. Nothing orders the
/// unregister behind the streams that copied through the range, so every one
/// of them has to be synchronized first, or a copy still in flight can touch
/// pages that are no longer pinned.
///
/// Dropping a mapping is only the fallback for one that was never
/// unregistered. The drop queues the unregister on the interface's context
/// for the device. The next synchronous unregister on that device runs it
/// first and reports its failure as its own, and a device synchronize runs it
/// once the context MAX shares has synchronized cleanly, which an idle
/// process may never call, so nothing here reports the failure. The range
/// then has to stay mapped until it runs, which nothing in this crate forces.
pub struct Mapping {
    api: &'static Api,
    raw: NonNull<sys::M_DriverMapping>,
    device_base: u64,
}

#[expect(
    unsafe_code,
    reason = "the header declares mapping handles thread safe"
)]
// SAFETY: the header declares mapping handles thread safe, so one may move to
// another thread
unsafe impl Send for Mapping {}

#[expect(
    unsafe_code,
    reason = "the header declares mapping handles thread safe"
)]
// SAFETY: the header declares mapping handles thread safe, so threads may
// share one
unsafe impl Sync for Mapping {}

#[expect(
    unsafe_code,
    reason = "calls through the resolved C API entry points, and registering is \
              unsafe because its caller guarantees the host range"
)]
impl Mapping {
    /// Registers `[host_base, host_base + byte_size)` for DMA with `device`,
    /// on the interface's own context for the device, so an error MAX recorded
    /// on its shared context neither fails this call nor is cleared by it.
    ///
    /// # Safety
    ///
    /// The range has to be a live host mapping that stays mapped until
    /// [`Mapping::unregister`] has succeeded, and every stream that copies
    /// through the range has to be synchronized before that call. A refused
    /// unregister leaves the range registered, and a mapping dropped without
    /// that call leaves it registered until a later call runs the queued
    /// unregister, as the [`Mapping`] doc describes, so the range then has to
    /// stay mapped, which nothing in this crate forces.
    pub unsafe fn register(device: &Device, host_base: u64, byte_size: u64) -> Result<Self> {
        const CALL: &str = "M_DriverMemoryRegister";

        let mut raw = null_mut();

        // SAFETY: the device handle is live, `raw` is a valid out pointer, and
        // the caller guarantees the range stays mapped while registered
        let status = unsafe {
            (device.api.memory_register)(
                device.raw.as_ptr(),
                address(host_base),
                byte_size,
                &mut raw,
            )
        };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        // build the mapping before asking for its alias so a failed query can
        // still unregister the range
        let mut mapping = Self {
            api: device.api,
            raw,
            device_base: 0,
        };

        let device_base = match mapping.query_device_base() {
            Ok(device_base) => device_base,
            Err(err) => {
                // the failed query is the error to report, so a failed
                // unregister behind it has nowhere better to go
                drop(mapping.unregister());

                return Err(err);
            }
        };

        mapping.device_base = device_base;

        Ok(mapping)
    }

    fn query_device_base(&self) -> Result<u64> {
        let mut device_base = null_mut();

        // SAFETY: the mapping handle is live and `device_base` is a valid out
        // pointer
        let status = unsafe { (self.api.mapping_pointer)(self.raw.as_ptr(), &mut device_base) };
        check(self.api, "M_DriverMappingPointer", status)?;

        Ok(address_of(device_base))
    }

    /// The address the device reaches the range at, for copies.
    pub fn device_base(&self) -> u64 {
        self.device_base
    }

    /// Unregisters the range on the calling thread and releases the handle,
    /// returning the vendor's answer, so an error MAX recorded on the
    /// device's shared context stays there for MAX to report. The handle is
    /// released whether or not the unregister succeeded, so a failure leaves
    /// nothing to retry, and a refused unregister leaves the range registered.
    ///
    /// This is the call to make before unmapping the pages or registering the
    /// same address again, and only its success makes either safe. Nothing
    /// orders it behind the streams that copied through the range, so every
    /// one of them has to be synchronized first.
    pub fn unregister(self) -> Result<()> {
        let mapping = ManuallyDrop::new(self);

        // SAFETY: the handle came from the register call, and the wrapper
        // keeps the drop below from releasing it a second time
        let status = unsafe { (mapping.api.mapping_destroy_sync)(mapping.raw.as_ptr()) };

        check(mapping.api, "M_DriverMappingDestroySync", status)
    }
}

/// The fallback for a mapping that was never unregistered, which only queues
/// the unregister, as the [`Mapping`] doc describes. A mapping released
/// through [`Mapping::unregister`] never reaches this.
impl Drop for Mapping {
    #[expect(unsafe_code, reason = "queues the unregister through the C API")]
    fn drop(&mut self) {
        // SAFETY: the handle came from the register call, and a mapping that
        // reaches its drop was never released through the synchronous call
        let status = unsafe { (self.api.mapping_destroy)(self.raw.as_ptr()) };

        report_release(self.api, "M_DriverMappingDestroy", status);
    }
}

#[cfg(feature = "test-util")]
#[expect(unsafe_code, reason = "calls through the resolved C API entry points")]
impl Stream {
    /// The vendor native queue behind this stream, which a test hands the
    /// connector as the engine's compute stream.
    pub fn native_handle(&self) -> Result<u64> {
        let mut native = null_mut();

        // SAFETY: the stream handle is live and `native` is a valid out
        // pointer
        let status = unsafe { (self.api.stream_native_handle)(self.raw.as_ptr(), &mut native) };
        check(self.api, "M_DriverStreamNativeHandle", status)?;

        Ok(address_of(native))
    }
}

/// Device memory behind a driver buffer handle: the engine's KV memory, which
/// the engine hands over as a handle, or memory this crate allocated, such as
/// the copy path warm up's scratch.
pub struct Buffer {
    api: &'static Api,
    raw: NonNull<sys::M_DriverBuffer>,
    address: u64,
    byte_size: u64,
}

#[expect(unsafe_code, reason = "the header declares buffer handles thread safe")]
// SAFETY: the header declares buffer handles thread safe, so one may move to
// another thread
unsafe impl Send for Buffer {}

#[expect(unsafe_code, reason = "the header declares buffer handles thread safe")]
// SAFETY: the header declares buffer handles thread safe, so threads may share
// one
unsafe impl Sync for Buffer {}

#[expect(unsafe_code, reason = "calls through the resolved C API entry points")]
impl Buffer {
    /// Allocates `byte_size` bytes of uninitialized device memory on `device`.
    pub fn allocate_device(device: &Device, byte_size: u64) -> Result<Self> {
        const CALL: &str = "M_DriverBufferAllocate";

        let mut raw = null_mut();

        // SAFETY: the device handle is live and `raw` is a valid out pointer
        let status = unsafe {
            (device.api.buffer_allocate)(device.raw.as_ptr(), byte_size, false, &mut raw)
        };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        // SAFETY: the handle came from the allocate call above and nothing
        // else releases it
        unsafe { Self::adopt(device.api, raw) }
    }

    /// Wraps an existing device allocation `[ptr, ptr + byte_size)` on `device`
    /// as a borrowed buffer without taking ownership of the memory.
    ///
    /// # Safety
    ///
    /// `[ptr, ptr + byte_size)` must be a live device allocation on `device`
    /// that outlives the returned `Buffer` and any copies enqueued against it.
    pub unsafe fn from_device_pointer(device: &Device, ptr: u64, byte_size: u64) -> Result<Self> {
        const CALL: &str = "M_DriverBufferFromPointer";

        let mut raw = null_mut();

        // SAFETY: the device handle is live, the caller guarantees `[ptr, ptr +
        // byte_size)` is valid device memory on `device`, and `raw` is a valid
        // out pointer
        let status = unsafe {
            (device.api.buffer_from_pointer)(
                device.raw.as_ptr(),
                address(ptr),
                byte_size,
                false,
                &mut raw,
            )
        };
        check(device.api, CALL, status)?;

        let raw = NonNull::new(raw).ok_or(DriverError::NullHandle { call: CALL })?;

        // SAFETY: the handle came from `M_DriverBufferFromPointer` above and
        // nothing else releases it
        unsafe { Self::adopt(device.api, raw) }
    }

    /// Takes ownership of `raw`, so dropping the result releases it, and reads
    /// its address and size. A failed query still releases the handle.
    ///
    /// # Safety
    ///
    /// `raw` has to be a live handle of the library `api` was resolved from,
    /// and nothing else may release it.
    pub unsafe fn adopt(api: &'static Api, raw: NonNull<sys::M_DriverBuffer>) -> Result<Self> {
        // built before the queries so a failed query still releases the
        // handle when the buffer drops
        let mut buffer = Self {
            api,
            raw,
            address: 0,
            byte_size: 0,
        };

        let mut pointer = null_mut();

        // SAFETY: the buffer handle is live and `pointer` is a valid out
        // pointer
        let status = unsafe { (api.buffer_pointer)(raw.as_ptr(), &mut pointer) };
        check(api, "M_DriverBufferPointer", status)?;

        // SAFETY: the buffer handle is live and the out pointer is valid
        let status = unsafe { (api.buffer_byte_size)(raw.as_ptr(), &mut buffer.byte_size) };
        check(api, "M_DriverBufferByteSize", status)?;

        buffer.address = address_of(pointer);

        Ok(buffer)
    }

    /// The buffer's device address, for NIXL's registration and the CUDA
    /// backend's copies. The driver backend names the buffer through a view
    /// instead.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The buffer's size in bytes.
    pub fn byte_size(&self) -> u64 {
        self.byte_size
    }

    /// The bytes from `offset` in the buffer to the end of the driver
    /// allocation holding that byte, the extent a transport registers as one
    /// unit, which can pass the buffer's end.
    pub fn bytes_to_allocation_end(&self, offset: u64) -> Result<u64> {
        let mut bytes = 0;

        // SAFETY: the buffer handle is live and the out pointer is valid
        let status = unsafe {
            (self.api.buffer_bytes_to_allocation_end)(self.raw.as_ptr(), offset, &mut bytes)
        };
        check(self.api, "M_DriverBufferBytesToAllocationEnd", status)?;

        Ok(bytes)
    }

    /// `size` bytes of the buffer from `offset`, which the driver checks
    /// against the buffer's own extent before it enqueues a copy.
    fn view(&self, offset: u64, size: u64) -> sys::M_DriverBufferView {
        sys::M_DriverBufferView {
            buffer: self.raw.as_ptr(),
            offset,
            size,
        }
    }
}

#[cfg(feature = "stand-in")]
impl Buffer {
    /// A buffer at `address` that no driver allocated.
    pub fn stand_in(api: &'static Api, address: u64, byte_size: u64) -> Self {
        Self {
            api,
            raw: NonNull::dangling(),
            address,
            byte_size,
        }
    }
}

impl Drop for Buffer {
    #[expect(unsafe_code, reason = "releases the handle through the C API")]
    fn drop(&mut self) {
        // SAFETY: the handle came from the allocate call and is released only
        // here
        let status = unsafe { (self.api.buffer_destroy)(self.raw.as_ptr()) };

        report_release(self.api, "M_DriverBufferDestroy", status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_stops_at_the_terminating_nul() {
        assert_eq!(decode(b"hip\0"), "hip");
        assert_eq!(decode(b"0000:05:00.0\0trailing"), "0000:05:00.0");
    }

    #[test]
    fn decode_keeps_a_buffer_the_driver_left_unterminated() {
        assert_eq!(decode(b"cuda"), "cuda");
    }

    /// An address crosses the C API as a pointer and comes back as the same
    /// integer, including one past the low 32 bits.
    #[test]
    fn an_address_survives_the_round_trip_through_a_pointer() {
        for value in [0, 0x1000, 0x7f12_3456_7000, u64::MAX] {
            assert_eq!(address_of(address(value)), value);
        }
    }

    /// A fake size then copy entry point that serves `values` in turn, moving
    /// to the next value after every call, and repeating the last one once the
    /// list runs out. It follows the header's rule of reporting the size the
    /// value needs including its NUL and copying only into a large enough
    /// buffer, and an empty value reports nothing.
    fn fake_entry(values: &'static [&'static str]) -> impl FnMut(&mut [u8]) -> usize {
        let mut calls = 0;

        move |buffer: &mut [u8]| {
            let value = values[calls.min(values.len() - 1)];
            calls += 1;

            if value.is_empty() {
                return 0;
            }

            let needed = value.len() + 1;
            if buffer.len() >= needed {
                buffer[..value.len()].copy_from_slice(value.as_bytes());
                buffer[value.len()] = 0;
            }

            needed
        }
    }

    #[test]
    fn sized_read_returns_a_value_that_holds_still() {
        assert_eq!(
            read_sized(fake_entry(&["gfx950"])),
            SizedRead::Value(String::from("gfx950"))
        );
    }

    #[test]
    fn sized_read_reports_an_empty_answer() {
        assert_eq!(read_sized(fake_entry(&[""])), SizedRead::Empty);
    }

    #[test]
    fn sized_read_starts_over_when_the_value_grows_between_calls() {
        // the size call sees the short value, the first copy finds it grown and
        // copies nothing, and the second attempt reads the grown value
        let read = fake_entry(&["hip", "a longer message", "a longer message"]);

        assert_eq!(
            read_sized(read),
            SizedRead::Value(String::from("a longer message"))
        );
    }

    #[test]
    fn sized_read_gives_up_on_a_value_that_keeps_growing() {
        let mut calls = 0;

        // every call reports one byte more than the buffer it was given, so no
        // attempt ever holds the whole value
        let read = |buffer: &mut [u8]| {
            calls += 1;
            buffer.len() + 1
        };

        assert_eq!(read_sized(read), SizedRead::KeptGrowing);
        assert_eq!(calls, READ_ATTEMPTS + 1);
    }

    #[test]
    fn message_text_explains_every_outcome() {
        assert_eq!(
            message_text(SizedRead::Value(String::from("out of memory"))),
            "out of memory"
        );
        assert_eq!(
            message_text(SizedRead::Empty),
            "the driver recorded no message"
        );
        assert_eq!(
            message_text(SizedRead::KeptGrowing),
            "the driver message kept changing while it was read"
        );
    }

    #[test]
    fn message_text_keeps_a_two_line_driver_message_on_one_line() {
        let read = fake_entry(&[
            "allocation range queries are not supported on this device\nTo get more \
             accurate error information, set MODULAR_DEBUG=device-sync-mode.",
        ]);

        assert_eq!(
            message_text(read_sized(read)),
            "allocation range queries are not supported on this device To get more \
             accurate error information, set MODULAR_DEBUG=device-sync-mode."
        );
    }

    #[test]
    fn sized_call_passes_null_for_an_empty_buffer() {
        let mut empty: [u8; 0] = [];
        let mut filled = [0_u8; 8];

        let seen_empty = call_sized(&mut empty, |pointer, capacity| {
            usize::from(pointer.is_null() && capacity == 0)
        });
        let seen_filled = call_sized(&mut filled, |pointer, capacity| {
            usize::from(!pointer.is_null() && capacity == 8)
        });

        assert_eq!((seen_empty, seen_filled), (1, 1));
    }

    #[test]
    fn each_stream_priority_reaches_its_header_enumerator() {
        let device = Device::accelerator(fake::api(true), 0).expect("the fake device opens");

        // the values `M_DriverStreamPriority` declares in DriverCAPI.h
        for (priority, enumerator) in [
            (StreamPriority::Default, 0),
            (StreamPriority::High, 1),
            (StreamPriority::Low, 2),
        ] {
            drop(Stream::create_with_priority(&device, priority).expect("the stream opens"));

            assert_eq!(
                fake::take(),
                [fake::Call::StreamCreateWithPriority(enumerator)]
            );
        }
    }

    #[test]
    fn a_library_without_priorities_creates_a_default_stream() {
        let api = fake::api(false);
        let device = Device::accelerator(api, 0).expect("the fake device opens");

        assert!(!api.supports_stream_priority());
        assert!(fake::api(true).supports_stream_priority());

        drop(
            Stream::create_with_priority(&device, StreamPriority::High).expect("the stream opens"),
        );

        assert_eq!(fake::take(), [fake::Call::StreamCreate]);
    }

    #[test]
    fn the_device_queue_retains_the_shared_stream_rather_than_creating_one() {
        let device = Device::accelerator(fake::api(true), 0).expect("the fake device opens");

        drop(Stream::device_queue(&device).expect("the stream opens"));

        assert_eq!(fake::take(), [fake::Call::DeviceStream]);
    }

    #[test]
    #[expect(unsafe_code, reason = "wraps a fake device pointer")]
    fn a_device_pointer_becomes_a_device_buffer_of_its_size() {
        let device = Device::accelerator(fake::api(true), 0).expect("the fake device opens");

        // SAFETY: the fake driver never touches the memory
        let buffer =
            unsafe { Buffer::from_device_pointer(&device, fake::ADDRESS, fake::BYTE_SIZE) }
                .expect("the buffer wraps the pointer");

        assert_eq!(
            fake::take(),
            [fake::Call::BufferFromPointer {
                pointer: fake::ADDRESS,
                byte_size: fake::BYTE_SIZE,
                is_host: false,
            }]
        );
        assert_eq!(
            (buffer.address(), buffer.byte_size()),
            (fake::ADDRESS, fake::BYTE_SIZE)
        );
    }

    /// A driver that implements only the device, stream and buffer entry
    /// points the tests above reach, and records the calls that create a
    /// stream or wrap a pointer.
    #[expect(
        unsafe_code,
        reason = "builds the fake entry point table and writes its out pointers"
    )]
    mod fake {
        use std::{
            cell::RefCell,
            ffi::{CStr, c_void},
            ptr::NonNull,
        };

        use crate::{
            loader::{Api, fake_api},
            sys,
        };

        /// The address every wrapped buffer reports.
        pub(super) const ADDRESS: u64 = 0x7f12_3456_7000;

        /// The size every wrapped buffer reports.
        pub(super) const BYTE_SIZE: u64 = 4096;

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(super) enum Call {
            StreamCreate,
            StreamCreateWithPriority(sys::M_DriverStreamPriority),
            DeviceStream,
            BufferFromPointer {
                pointer: u64,
                byte_size: u64,
                is_host: bool,
            },
        }

        thread_local! {
            static CALLS: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) };
        }

        fn record(call: Call) {
            CALLS.with(|calls| calls.borrow_mut().push(call));
        }

        /// The calls recorded on this thread since the last take.
        pub(super) fn take() -> Vec<Call> {
            CALLS.take()
        }

        /// A table with `M_DriverStreamCreateWithPriority` when
        /// `with_priority` holds, and without it, as a C API 2.3 library has,
        /// otherwise.
        pub(super) fn api(with_priority: bool) -> &'static Api {
            let lookup = |name: &CStr| -> Result<*mut c_void, String> {
                let address = match name.to_bytes() {
                    b"M_DriverAcceleratorDeviceCreate" => device_create as *mut c_void,
                    b"M_DriverStreamCreate" => stream_create as *mut c_void,
                    b"M_DriverStreamCreateWithPriority" if with_priority => {
                        stream_create_with_priority as *mut c_void
                    }
                    b"M_DriverStreamCreateWithPriority" => {
                        return Err(String::from("undefined symbol"));
                    }
                    b"M_DriverDeviceStream" => device_stream as *mut c_void,
                    b"M_DriverBufferFromPointer" => buffer_from_pointer as *mut c_void,
                    b"M_DriverBufferPointer" => buffer_pointer as *mut c_void,
                    b"M_DriverBufferByteSize" => buffer_byte_size as *mut c_void,
                    b"M_DriverDeviceDestroy"
                    | b"M_DriverStreamDestroy"
                    | b"M_DriverBufferDestroy" => released as *mut c_void,
                    _ => never_called as *mut c_void,
                };

                Ok(address)
            };

            // SAFETY: each address is a fake below with the signature sys
            // declares for its name, or `never_called`, which no test reaches,
            // and every one is a function that lives for the whole process
            unsafe { fake_api(&lookup) }
        }

        /// Stands in for every entry point the tests never reach, aborting
        /// rather than letting a test read garbage as a status.
        extern "C" fn never_called() {
            std::process::abort();
        }

        extern "C" fn released(_handle: *mut c_void) -> sys::M_DriverStatus {
            sys::M_DRIVER_OK
        }

        extern "C" fn device_create(
            _ordinal: i64,
            out: *mut *mut sys::M_DriverDevice,
        ) -> sys::M_DriverStatus {
            // SAFETY: the handle code passes a valid out pointer
            unsafe { *out = NonNull::dangling().as_ptr() };

            sys::M_DRIVER_OK
        }

        extern "C" fn stream_create(
            _device: *const sys::M_DriverDevice,
            out: *mut *mut sys::M_DriverStream,
        ) -> sys::M_DriverStatus {
            record(Call::StreamCreate);

            // SAFETY: the handle code passes a valid out pointer
            unsafe { *out = NonNull::dangling().as_ptr() };

            sys::M_DRIVER_OK
        }

        extern "C" fn stream_create_with_priority(
            _device: *const sys::M_DriverDevice,
            priority: sys::M_DriverStreamPriority,
            out: *mut *mut sys::M_DriverStream,
        ) -> sys::M_DriverStatus {
            record(Call::StreamCreateWithPriority(priority));

            // SAFETY: the handle code passes a valid out pointer
            unsafe { *out = NonNull::dangling().as_ptr() };

            sys::M_DRIVER_OK
        }

        extern "C" fn device_stream(
            _device: *const sys::M_DriverDevice,
            out: *mut *mut sys::M_DriverStream,
        ) -> sys::M_DriverStatus {
            record(Call::DeviceStream);

            // SAFETY: the handle code passes a valid out pointer
            unsafe { *out = NonNull::dangling().as_ptr() };

            sys::M_DRIVER_OK
        }

        extern "C" fn buffer_from_pointer(
            _device: *const sys::M_DriverDevice,
            pointer: *mut c_void,
            byte_size: u64,
            is_host: bool,
            out: *mut *mut sys::M_DriverBuffer,
        ) -> sys::M_DriverStatus {
            record(Call::BufferFromPointer {
                pointer: pointer as usize as u64,
                byte_size,
                is_host,
            });

            // SAFETY: the handle code passes a valid out pointer
            unsafe { *out = NonNull::dangling().as_ptr() };

            sys::M_DRIVER_OK
        }

        extern "C" fn buffer_pointer(
            _buffer: *const sys::M_DriverBuffer,
            out: *mut *mut c_void,
        ) -> sys::M_DriverStatus {
            // SAFETY: the handle code passes a valid out pointer
            unsafe { *out = ADDRESS as usize as *mut c_void };

            sys::M_DRIVER_OK
        }

        extern "C" fn buffer_byte_size(
            _buffer: *const sys::M_DriverBuffer,
            out: *mut u64,
        ) -> sys::M_DriverStatus {
            // SAFETY: the handle code passes a valid out pointer
            unsafe { *out = BYTE_SIZE };

            sys::M_DRIVER_OK
        }
    }
}
