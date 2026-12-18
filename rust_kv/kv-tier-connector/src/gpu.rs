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
//! Thin GPU driver shim for pinned-host <-> device copies, cross-stream
//! ordering, and peer (p2p) copies, backed by the MAX driver C API
//! (`max-driver`).
//!
//! The handles are reference counted, so a device's streams and a gate's
//! events can be shared across lane threads and handed back to a pool; each
//! releases its driver handle when the last reference drops.
#![allow(
    unsafe_code,
    reason = "delegates to max-driver's unsafe copy/event/buffer FFI over caller-guaranteed device and pinned-host ranges"
)]

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use max_driver::{
    error::{DriverError, StatusKind},
    handles::{
        Buffer, Device, Event as DriverEvent, HostPiece, Stream as DriverStream, StreamPriority,
    },
    loader,
};

use crate::error::{ConnectorError, Result, fatal};

/// A retained MAX driver device handle.
#[derive(Clone)]
pub struct DeviceCtx {
    device: Arc<Device>,
    /// Whether the device runs on ROCm, which orders copies after compute
    /// with a host wait (see [`order_after_event`]) and copies on
    /// least-priority streams (see [`new_copy_stream`]).
    hip: bool,
}

/// A MAX driver stream handle.
#[derive(Clone)]
pub struct Stream {
    stream: Arc<DriverStream>,
    /// Copied from the owning [`DeviceCtx`].
    hip: bool,
}

/// A MAX driver event handle. A clone shares the one driver event.
#[derive(Clone)]
pub struct Event(Arc<DriverEvent>);

/// A borrowed device buffer wrapping a live GPU allocation (released
/// automatically on drop without freeing the underlying allocation).
pub struct DeviceBuffer(Buffer);

/// Retains the accelerator at `device_id` through the MAX driver C API.
pub fn retain_primary_context(device_id: u64) -> Result<DeviceCtx> {
    let api = loader::api().map_err(|e| {
        ConnectorError::Config(format!(
            "no MAX driver C API available for device {device_id}: {e}"
        ))
    })?;
    let device = Device::accelerator(api, device_id).map_err(|e| {
        ConnectorError::Config(format!("open MAX driver device {device_id} failed: {e}"))
    })?;
    let api_name = device.api_name().map_err(|e| {
        ConnectorError::Config(format!("read the API of device {device_id} failed: {e}"))
    })?;
    Ok(DeviceCtx {
        device: Arc::new(device),
        hip: api_name == "hip",
    })
}

/// Creates a non-blocking auxiliary copy stream on `ctx`.
///
/// On ROCm the stream takes the least priority. ROCm multiplexes streams onto
/// a few hardware queues per priority level (`GPU_MAX_HW_QUEUES`, default 4),
/// and a queue runs in order, so a normal-priority copy stream can land on the
/// queue that holds MAX's compute stream and wait for the compute work queued
/// ahead of it. Under overlap that queue never drains and offloads fall a step
/// behind per block. The least priority draws from a separate pool that
/// nothing else in MAX uses. Not the greatest priority: the driver applies
/// stream priority to the hardware queue, and a high-priority queue waiting on
/// lower-priority work is a priority inversion that can hang the device.
pub fn new_copy_stream(ctx: &DeviceCtx) -> Result<Stream> {
    let priority = if ctx.hip {
        StreamPriority::Low
    } else {
        StreamPriority::Default
    };
    let stream = DriverStream::create_with_priority(&ctx.device, priority)
        .map_err(|e| ConnectorError::Config(format!("create copy stream failed: {e}")))?;
    Ok(Stream {
        stream: Arc::new(stream),
        hip: ctx.hip,
    })
}

/// Adopts MAX's compute stream on `ctx`'s device, whose vendor handle is
/// `native`, for recording the events copies wait on. Adopt once per device at
/// setup.
///
/// An adopted stream has a driver context of its own, so recording on it never
/// reports an error MAX left in the device's pending error slot, such as a
/// deferred free that failed. A library built with the HAL device context
/// cannot adopt a native handle, so there the engine retains the device's
/// shared queue instead, whose event record does not check that slot.
pub fn compute_stream(ctx: &DeviceCtx, native: u64) -> Result<Stream> {
    // SAFETY: `native` is MAX's compute stream on this device, which outlives
    // `CopyEngine`.
    let stream = match unsafe { DriverStream::adopt(&ctx.device, native) } {
        Err(DriverError::Call {
            kind: StatusKind::NotSupported,
            ..
        }) => DriverStream::device_queue(&ctx.device),
        adopted => adopted,
    }
    .map_err(|e| ConnectorError::Config(format!("retain compute stream failed: {e}")))?;
    Ok(Stream {
        stream: Arc::new(stream),
        hip: ctx.hip,
    })
}

/// Wraps a live device allocation `[ptr, ptr + byte_size)` as a borrowed
/// [`DeviceBuffer`].
pub fn wrap_device_buffer(ctx: &DeviceCtx, ptr: u64, byte_size: u64) -> Result<DeviceBuffer> {
    // SAFETY: `ptr` and `byte_size` describe a live KV cache device allocation
    // owned by MAX that outlives `CopyEngine`.
    let buf = unsafe { Buffer::from_device_pointer(&ctx.device, ptr, byte_size) }.map_err(|e| {
        ConnectorError::Config(format!(
            "wrap device buffer ({ptr:#x}, len={byte_size}) failed: {e}"
        ))
    })?;
    Ok(DeviceBuffer(buf))
}

/// The bytes from `offset` in `buf` to the end of the driver allocation that
/// holds that byte, which can pass the end of `buf`, or `None` when the driver
/// cannot answer.
///
/// This is what a copy must not run past. A driver refuses a copy that reaches
/// outside the allocation, whatever the arena's layout says.
#[must_use]
pub fn bytes_to_allocation_end(buf: &DeviceBuffer, offset: u64) -> Option<usize> {
    usize::try_from(buf.0.bytes_to_allocation_end(offset).ok()?).ok()
}

// The helpers below run on the transfer critical path; a GPU failure there is
// unrecoverable, so they `fatal` (abort) rather than return `Result`.

/// [`record_compute_event`], with how long its parts took: the event's
/// creation (zero for a `borrowed` one) and its record.
pub fn record_compute_event_parts(
    ctx: &DeviceCtx,
    compute_stream: &Stream,
    borrowed: Option<Event>,
) -> (Event, (Duration, Duration)) {
    let created = Instant::now();
    let event = borrowed.unwrap_or_else(|| {
        let event = DriverEvent::create(&ctx.device, false)
            .unwrap_or_else(|e| fatal(format!("create event failed: {e}")));
        Event(Arc::new(event))
    });
    let create = created.elapsed();
    let recorded = Instant::now();
    // SAFETY: a fresh event is not shared yet, and a borrowed one came back to
    // the pool only once the gate that held it dropped, so no other thread
    // waits on it while it is recorded again.
    unsafe { compute_stream.stream.record(&event.0) }
        .unwrap_or_else(|e| fatal(format!("record event on compute stream failed: {e}")));
    (event, (create, recorded.elapsed()))
}

/// Records a timing-disabled event on MAX's compute stream (`compute_stream`)
/// at its current point, for an aux stream to wait on. MUST be called on the
/// thread that enqueues the compute stream. Aborts on failure.
///
/// On CUDA, a thread with no current context keeps this device's primary
/// context current after the call, because the C API restores only a non-null
/// previous context. MAX's own driver calls leave the same primary context
/// current on the thread that enqueues the compute stream, so this changes
/// nothing there.
pub fn record_compute_event(ctx: &DeviceCtx, compute_stream: &Stream) -> Event {
    record_compute_event_parts(ctx, compute_stream, None).0
}

/// Orders `aux`'s later work after `event`. Aborts on failure.
///
/// On CUDA this enqueues a wait on `aux`. On ROCm it blocks the calling lane
/// thread until `event` completes and enqueues nothing: a stream wait there
/// makes the copy queue wait on the compute queue, which can hang the device.
/// The lane blocks on its copies right after this anyway, so the host wait
/// costs one wakeup.
pub fn order_after_event(aux: &Stream, event: &Event) {
    let waited = if aux.hip {
        event.0.synchronize()
    } else {
        aux.stream.wait(&event.0)
    };
    waited.unwrap_or_else(|e| fatal(format!("order after compute event failed: {e}")));
}

/// Async host-to-device copy of `len` bytes on `aux`. Aborts on failure.
pub fn memcpy_htod_async(
    aux: &Stream,
    dst_buf: &DeviceBuffer,
    dst_offset: u64,
    src_host: usize,
    len: usize,
) {
    let piece = HostPiece {
        buffer: &dst_buf.0,
        offset: dst_offset,
        host: src_host as u64,
        size: len as u64,
    };
    // SAFETY: `dst_buf` has `>= dst_offset + len` bytes; `src_host` is a pinned
    // host region of `>= len` bytes; ordered on `aux` and awaited before use.
    unsafe { aux.stream.copy_host_to_buffer_batch(&[piece]) }.unwrap_or_else(|e| {
        fatal(format!(
            "memcpy H2D(offset={dst_offset:#x}, len={len}) failed: {e}"
        ))
    });
}

/// Async device-to-host copy of `len` bytes on `aux`. Aborts on failure.
pub fn memcpy_dtoh_async(
    aux: &Stream,
    dst_host: usize,
    src_buf: &DeviceBuffer,
    src_offset: u64,
    len: usize,
) {
    let piece = HostPiece {
        buffer: &src_buf.0,
        offset: src_offset,
        host: dst_host as u64,
        size: len as u64,
    };
    // SAFETY: `src_buf` has `>= src_offset + len` bytes; `dst_host` is a pinned
    // host region of `>= len` bytes; ordered after the main stream so writes
    // are visible.
    unsafe { aux.stream.copy_buffer_to_host_batch(&[piece]) }.unwrap_or_else(|e| {
        fatal(format!(
            "memcpy D2H(offset={src_offset:#x}, len={len}) failed: {e}"
        ))
    });
}

/// Blocks until all work queued on `aux` completes. Aborts on failure.
pub fn sync_stream(aux: &Stream) {
    aux.stream
        .synchronize()
        .unwrap_or_else(|e| fatal(format!("stream synchronize failed: {e}")));
}

/// Whether `from` can peer-access `to` (NVLink / xGMI / p2p).
pub fn can_access_peer(from: &DeviceCtx, to: &DeviceCtx) -> Result<bool> {
    from.device
        .can_access(&to.device)
        .map_err(|e| ConnectorError::Config(format!("can access peer failed: {e}")))
}

/// Enables `target` to peer-access `peer`'s memory (idempotent).
pub fn enable_peer_access(target: &DeviceCtx, peer: &DeviceCtx) -> Result<()> {
    target
        .device
        .enable_peer_access(&peer.device)
        .map_err(|e| ConnectorError::Config(format!("enable peer access failed: {e}")))
}

/// Async p2p copy of `len` bytes `src_buf` + `src_offset` -> `dst_buf` +
/// `dst_offset` on `stream` (which belongs to `dst`'s device). Used for the
/// MLA-replicated fan-out. Aborts on failure.
pub fn memcpy_peer_async(
    stream: &Stream,
    dst_buf: &DeviceBuffer,
    dst_offset: u64,
    src_buf: &DeviceBuffer,
    src_offset: u64,
    len: usize,
) {
    // SAFETY: both device buffers have `>= offset + len` bytes in their owning
    // contexts; peer access is enabled; ordered on `stream` and drained before
    // use.
    unsafe {
        stream
            .stream
            .copy_buffer_peer_unordered(&dst_buf.0, dst_offset, &src_buf.0, src_offset, len as u64)
    }
    .unwrap_or_else(|e| {
        fatal(format!(
            "memcpy peer(dst_offset={dst_offset:#x}, src_offset={src_offset:#x}, len={len}) failed: {e}"
        ))
    });
}
