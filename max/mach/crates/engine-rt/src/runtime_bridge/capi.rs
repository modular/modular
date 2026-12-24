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
//! The driver C interface arms of the bridge's event, copy and pad methods.
//!
//! Each slice resolves once per process, so a token made by one arm is only
//! ever read by the same arm.

use std::{
    ffi::c_void,
    sync::{Mutex, PoisonError},
};

use engine_core::{
    DeviceEventToken, DeviceFence, FenceState, HostPadToken, HostRegionChunks, HostRegionToken,
    HostStagingAlloc, TensorHandle, TensorRangeCopy,
};
use tracing::error;

use crate::driver::{
    Buffer, Device, DriverDevices, DriverError, DriverView, Event, HostRegion, HostRegionAlloc,
    Stream, tensor_view,
};

mod flags;
mod side_copies;

pub(super) use flags::Flags;
pub(super) use side_copies::SideCopies;

/// A pinned host buffer and the events fencing its copies, one per device
/// queue that copied through it.
struct Pad {
    last_use: Mutex<Vec<(usize, Event)>>,
    // Held only so it is freed with the pad.
    #[expect(dead_code, reason = "owned for its drop")]
    buffer: Buffer,
}

impl Pad {
    /// Whether every fenced copy has finished. A failed query counts as
    /// finished: the fenced work may never run.
    fn landed(&mut self) -> bool {
        let fences = self
            .last_use
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        fences.retain(|(index, event)| match event.is_ready() {
            Ok(ready) => !ready,
            Err(err) => {
                error!(index, %err, "a host pad's last copy failed; freeing it anyway");
                false
            }
        });
        fences.is_empty()
    }
}

/// Pads freed while a fenced copy was in flight. The C interface frees at
/// once, so a copy still in flight would write freed memory; the shim's
/// release is deferred instead, and so is this one, without blocking the
/// freeing thread.
// TODO(pprovins): swept only when another pad is freed, so a pending pad's
// pinned memory outlives its copy until the next free, and leaks at exit.
// Move to a reaper if pads stop being freed every step.
static UNLANDED: Mutex<Vec<Pad>> = Mutex::new(Vec::new());

/// # Safety
/// `ptr` must come from [`alloc_pad`] and be freed once.
unsafe fn pad_free_thunk(ptr: *mut c_void) {
    // SAFETY: `alloc_pad` leaked this box.
    let mut pad = *unsafe { Box::from_raw(ptr.cast::<Pad>()) };
    let mut unlanded = UNLANDED.lock().unwrap_or_else(PoisonError::into_inner);
    unlanded.retain_mut(|pad| !pad.landed());
    if !pad.landed() {
        unlanded.push(pad);
    }
}

/// # Safety
/// `ptr` must come from [`new_event`] and be freed once.
unsafe fn event_free_thunk(ptr: *mut c_void) {
    // SAFETY: `new_event` leaked this box.
    drop(unsafe { Box::from_raw(ptr.cast::<Event>()) });
}

pub(super) fn alloc_pad(device: &Device, len: usize) -> Result<HostPadToken, DriverError> {
    let buffer = Buffer::pinned_host(device, len as u64)?;
    let host = buffer.address()?.cast::<u8>();
    let pad = Box::new(Pad {
        last_use: Mutex::new(Vec::new()),
        buffer,
    });
    // SAFETY: `host` is the buffer's base with `len` bytes, alive until the
    // thunk drops the box exactly once.
    Ok(unsafe { HostPadToken::new(Box::into_raw(pad).cast(), host, len, pad_free_thunk) })
}

/// A host region and its own handle on the device whose queue it drains.
struct Region {
    // Held only so it is released after `Drop` drains the device.
    #[expect(dead_code, reason = "owned for its drop")]
    region: HostRegion,
    device: Device,
}

impl Drop for Region {
    /// The C interface releases without waiting, so this drains MAX's queue
    /// on the device first, as the shim's release does.
    fn drop(&mut self) {
        if let Err(err) = self.device.synchronize() {
            error!(%err, "draining the device before freeing the host region failed; freeing it anyway");
        }
    }
}

/// # Safety
/// `ptr` must come from [`alloc_host_region`] and be freed once.
unsafe fn region_free_thunk(ptr: *mut c_void) {
    // SAFETY: `alloc_host_region` leaked this box.
    drop(unsafe { Box::from_raw(ptr.cast::<Region>()) });
}

/// `chunk_bytes` of 0 takes the driver's default.
pub(super) fn alloc_host_region(
    ordinal: usize,
    byte_size: usize,
    row_bytes: usize,
    chunk_bytes: usize,
    alloc: HostStagingAlloc,
    mlock: bool,
) -> Result<(HostRegionToken, HostRegionChunks), DriverError> {
    let device = Device::accelerator(
        i64::try_from(ordinal)
            .map_err(|_| invalid(format!("ordinal {ordinal} does not fit an i64")))?,
    )?;
    let alloc = match alloc {
        HostStagingAlloc::Registered => HostRegionAlloc::Registered { mlock },
        HostStagingAlloc::Driver => HostRegionAlloc::Driver,
    };
    // A touch thread count of 0 takes the driver's default, as the shim does.
    let region = HostRegion::create(
        &device,
        byte_size as u64,
        row_bytes as u64,
        chunk_bytes as u64,
        alloc,
        0,
    )?;
    let chunks = HostRegionChunks {
        bases: region
            .chunk_addresses()?
            .into_iter()
            .map(|base| base as usize)
            .collect(),
        chunk_bytes: usize::try_from(region.chunk_bytes()?)
            .map_err(|_| invalid("the chunk size does not fit a usize".to_owned()))?,
    };
    let region = Box::new(Region { region, device });
    // SAFETY: the box owns a region staging `byte_size` bytes until the thunk
    // drops it exactly once.
    let token =
        unsafe { HostRegionToken::new(Box::into_raw(region).cast(), byte_size, region_free_thunk) };
    Ok((token, chunks))
}

fn pad(token: &HostPadToken) -> &Pad {
    // SAFETY: under this arm every pad token comes from `alloc_pad` (see the
    // module docs), and the token keeps the box alive.
    unsafe { &*token.as_raw().cast::<Pad>() }
}

/// Fences the pad's copies on `view`'s queue so far with `event`, made before
/// the copy so that only the record can fail after it.
fn fence_pad(token: &HostPadToken, view: &DriverView<'_>, event: Event) -> Result<(), DriverError> {
    if let Err(err) = view.stream.record(&event) {
        // Nothing fences the enqueued copy, and the caller may free the pad.
        if let Err(sync) = view.stream.synchronize() {
            error!(%sync, "draining an unfenced host pad copy failed");
        }
        return Err(err);
    }
    let mut fences = pad(token)
        .last_use
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    // A later event on the same queue fences everything the earlier one did.
    fences.retain(|(index, _)| *index != view.index);
    fences.push((view.index, event));
    Ok(())
}

pub(super) fn new_event(device: &Device) -> Result<DeviceEventToken, DriverError> {
    let event = Box::new(Event::new(device)?);
    // SAFETY: the thunk drops the box exactly once.
    Ok(unsafe { DeviceEventToken::new(Box::into_raw(event).cast(), event_free_thunk) })
}

/// A timing-enabled event, for [`elapsed_ms`].
pub(super) fn new_event_timed(device: &Device) -> Result<DeviceEventToken, DriverError> {
    let event = Box::new(Event::new_timed(device)?);
    // SAFETY: the thunk drops the box exactly once.
    Ok(unsafe { DeviceEventToken::new(Box::into_raw(event).cast(), event_free_thunk) })
}

pub(super) fn event(token: &DeviceEventToken) -> &Event {
    // SAFETY: under this arm every event token comes from `new_event`.
    unsafe { &*token.as_raw().cast::<Event>() }
}

/// The milliseconds between two timed events; `None` on a failed query, so
/// the feed drops the sample rather than record a wrong time.
pub(super) fn elapsed_ms(start: &DeviceEventToken, end: &DeviceEventToken) -> Option<f64> {
    Event::elapsed_ms(event(start), event(end)).ok()
}

/// A recorded event polled without blocking.
pub(super) struct EventFence(pub(super) Event);

impl DeviceFence for EventFence {
    fn poll(&mut self) -> FenceState {
        fence_state(&self.0.is_ready())
    }
}

/// A failed query is a device fault: the fenced work may never run, so the
/// pins it holds must not wait for it forever.
fn fence_state(ready: &Result<bool, DriverError>) -> FenceState {
    match ready {
        Ok(true) => FenceState::Done,
        Ok(false) => FenceState::Pending,
        Err(_) => FenceState::Failed,
    }
}

/// The C interface handles and the ordinals they were opened from.
#[derive(Clone, Copy)]
pub(super) struct Handles<'a> {
    pub driver: &'a DriverDevices,
    pub ordinals: &'a [usize],
    /// The runtime computes on the host.
    pub host: bool,
}

impl<'a> Handles<'a> {
    fn view(self, tensor: &TensorHandle) -> Result<DriverView<'a>, DriverError> {
        tensor_view(Some(self.driver), self.ordinals, self.host, tensor)
    }

    /// On a host runtime, waits for the work just enqueued on `stream`. The
    /// CPU queue runs it later on a worker, reading a pageable source only
    /// then, and MAX runs a CPU forward on contexts of its own that never
    /// wait for this queue. Waiting here lands a fill or copy before the call
    /// returns, as the forward that reads it and the source's owner assume.
    fn settle(self, stream: &Stream) -> Result<(), DriverError> {
        if self.host {
            stream.synchronize()
        } else {
            Ok(())
        }
    }

    /// Enqueues a copy of all of `tensor` into the pad.
    pub(super) fn copy_tensor_to_pad(
        self,
        tensor: &TensorHandle,
        token: &HostPadToken,
    ) -> Result<(), DriverError> {
        let view = self.view(tensor)?;
        if view.bytes == 0 || view.bytes > token.len() {
            return Err(invalid(format!(
                "a {}-byte tensor does not fit a {}-byte pad",
                view.bytes,
                token.len()
            )));
        }
        let src = view
            .range(0, view.bytes)
            .ok_or_else(|| out_of_range("source", 0, view.bytes, view.bytes))?;
        let event = Event::new(view.device)?;
        // SAFETY: the pad holds at least `view.bytes`, the fence keeps it alive
        // past the copy, and the caller keeps the tensor until then.
        unsafe {
            view.stream
                .copy_buffer_to_host(token.host_ptr().cast(), src)?;
        }
        fence_pad(token, &view, event)?;
        self.settle(view.stream)
    }

    /// Enqueues `pad[src_offset..][..len]` into `dst[dst_offset..]`.
    pub(super) fn copy_pad_to_tensor(
        self,
        dst: &TensorHandle,
        dst_offset: usize,
        token: &HostPadToken,
        src_offset: usize,
        len: usize,
    ) -> Result<(), DriverError> {
        if len == 0 {
            return Ok(());
        }
        let view = self.view(dst)?;
        let Some(dst_view) = view.range(dst_offset, len) else {
            return Err(out_of_range("destination", dst_offset, len, view.bytes));
        };
        if src_offset > token.len() || len > token.len() - src_offset {
            return Err(out_of_range("pad", src_offset, len, token.len()));
        }
        let event = Event::new(view.device)?;
        // SAFETY: the pad range was checked above and the fence keeps the pad
        // alive past the copy; the caller keeps the tensor until then.
        unsafe {
            view.stream
                .copy_host_to_buffer(dst_view, token.host_ptr().add(src_offset).cast())?;
        }
        fence_pad(token, &view, event)?;
        self.settle(view.stream)
    }

    /// Enqueues pageable `src` into `dst[dst_offset..][..len]`. The caller may
    /// reuse `src` on return: every accelerator backend's pageable
    /// host-to-device copy snapshots it before returning (CUDA and HIP stage
    /// it, Metal copies it to a staging buffer), the same
    /// `enqueueCopyToDevice` the shim relies on, and a host runtime waits for
    /// the copy ([`Self::settle`]). `len` of `None` means all of `dst`.
    ///
    /// # Safety
    /// `src` must hold the copied bytes and stay valid for the call.
    pub(super) unsafe fn copy_host_to_tensor(
        self,
        dst: &TensorHandle,
        dst_offset: usize,
        src: *const u8,
        len: Option<usize>,
    ) -> Result<(), DriverError> {
        let view = self.view(dst)?;
        let len = len.unwrap_or(view.bytes);
        if len == 0 {
            return Ok(());
        }
        let Some(dst_view) = view.range(dst_offset, len) else {
            return Err(out_of_range("destination", dst_offset, len, view.bytes));
        };
        // SAFETY: the caller vouches for `src`, which the copy snapshots
        // before returning (or the host runtime waits for), and keeps the
        // tensor until the copy completes.
        unsafe { view.stream.copy_host_to_buffer(dst_view, src.cast())? };
        self.settle(view.stream)
    }

    pub(super) fn zero_range(
        self,
        tensor: &TensorHandle,
        offset: usize,
        len: usize,
    ) -> Result<(), DriverError> {
        if len == 0 {
            return Ok(());
        }
        let view = self.view(tensor)?;
        let Some(range) = view.range(offset, len) else {
            return Err(out_of_range("tensor", offset, len, view.bytes));
        };
        // SAFETY: the fill is ordered on the tensor's own queue, ahead of
        // anything that frees the tensor.
        unsafe { view.stream.fill_buffer(range, 0)? };
        self.settle(view.stream)
    }

    /// Enqueued on the destination's queue, as the shim does, so the forward
    /// reading the destination sees it. A source on another device goes
    /// through the peer copy, which orders it after that device's queue.
    pub(super) fn copy_range(
        self,
        dst: &TensorHandle,
        dst_offset: usize,
        src: &TensorHandle,
        src_offset: usize,
        len: usize,
    ) -> Result<(), DriverError> {
        if len == 0 {
            return Ok(());
        }
        let dst_view = self.view(dst)?;
        let src_view = self.view(src)?;
        let Some(dst_range) = dst_view.range(dst_offset, len) else {
            return Err(out_of_range("destination", dst_offset, len, dst_view.bytes));
        };
        let Some(src_range) = src_view.range(src_offset, len) else {
            return Err(out_of_range("source", src_offset, len, src_view.bytes));
        };
        // SAFETY: the copy is ordered on the destination's queue, and the
        // peer copy after the source's, ahead of anything that frees either
        // tensor.
        unsafe {
            if dst_view.index == src_view.index {
                dst_view
                    .stream
                    .copy_buffer_to_buffer(dst_range, src_range)?;
            } else {
                dst_view.stream.copy_buffer_peer(dst_range, src_range)?;
            }
        }
        self.settle(dst_view.stream)
    }

    /// One submission on the destinations' queue, ordered after every source
    /// device's queue, with each source queue then ordered after it, as the
    /// shim's batch is. Zero-length pieces are skipped, as the shim does.
    ///
    /// # Errors
    /// [`CopiesError::Input`] with nothing enqueued, or
    /// [`CopiesError::Driver`] after which part of the batch may have run.
    pub(super) fn copy_ranges(self, copies: &[TensorRangeCopy<'_>]) -> Result<(), CopiesError> {
        let mut views = ViewCache::default();
        let mut pieces = Vec::with_capacity(copies.len());
        for copy in copies.iter().filter(|copy| copy.byte_len > 0) {
            pieces.push(Piece {
                dst: views.get(self, copy.dst).map_err(CopiesError::Input)?,
                dst_offset: copy.dst_offset,
                src: views.get(self, copy.src).map_err(CopiesError::Input)?,
                src_offset: copy.src_offset,
                len: copy.byte_len,
            });
        }
        let views = views.views;
        let mut dsts = Vec::with_capacity(pieces.len());
        let mut srcs = Vec::with_capacity(pieces.len());
        let mut dst_index = None;
        let mut sources = Vec::new();
        for &Piece {
            dst,
            dst_offset,
            src,
            src_offset,
            len,
        } in &pieces
        {
            let (dst, src) = (&views[dst].1, &views[src].1);
            let dst_range = dst.range(dst_offset, len).ok_or_else(|| {
                CopiesError::Input(out_of_range("destination", dst_offset, len, dst.bytes))
            })?;
            let src_range = src.range(src_offset, len).ok_or_else(|| {
                CopiesError::Input(out_of_range("source", src_offset, len, src.bytes))
            })?;
            if *dst_index.get_or_insert(dst.index) != dst.index {
                return Err(CopiesError::Input(invalid(
                    "the destinations are on more than one device".to_owned(),
                )));
            }
            if src.index != dst.index && !sources.contains(&src.index) {
                sources.push(src.index);
            }
            dsts.push(dst_range);
            srcs.push(src_range);
        }
        let Some(dst_index) = dst_index else {
            return Ok(());
        };
        let stream = self.driver.stream(dst_index);
        for &source in &sources {
            stream
                .wait_for_device(self.driver.device(source))
                .map_err(CopiesError::Driver)?;
        }
        // SAFETY: the sources' queues wait for this one before any later
        // write to them, and the tensors outlive work on their own queues.
        unsafe { stream.copy_buffer_batch(&dsts, &srcs) }.map_err(CopiesError::Driver)?;
        for &source in &sources {
            self.driver
                .stream(source)
                .wait_for(stream)
                .map_err(CopiesError::Driver)?;
        }
        self.settle(stream).map_err(CopiesError::Driver)
    }
}

pub(super) enum CopiesError {
    Input(DriverError),
    Driver(DriverError),
}

/// One range copy of a batch; `dst` and `src` index the batch's [`ViewCache`].
#[derive(Clone, Copy)]
struct Piece {
    dst: usize,
    dst_offset: usize,
    src: usize,
    src_offset: usize,
    len: usize,
}

/// Views each distinct tensor once: a batch usually reads one or two arenas.
#[derive(Default)]
struct ViewCache<'a> {
    views: Vec<(*const max_sys::M_AsyncTensor, DriverView<'a>)>,
}

impl<'a> ViewCache<'a> {
    /// The index of `tensor`'s view in `views`.
    fn get(&mut self, handles: Handles<'a>, tensor: &TensorHandle) -> Result<usize, DriverError> {
        let key = tensor.as_ptr().cast_const();
        if let Some(index) = self.views.iter().position(|(seen, _)| *seen == key) {
            return Ok(index);
        }
        self.views.push((key, handles.view(tensor)?));
        Ok(self.views.len() - 1)
    }
}

fn invalid(reason: String) -> DriverError {
    DriverError::View { reason }
}

fn out_of_range(side: &str, offset: usize, len: usize, bytes: usize) -> DriverError {
    invalid(format!(
        "{len} bytes at {side} offset {offset} overrun its {bytes} bytes"
    ))
}
