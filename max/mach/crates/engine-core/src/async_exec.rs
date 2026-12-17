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
//! FFI-agnostic opaque handles for the overlap async-execution primitives.
//!
//! The concrete async/event handles are owned by `engine-rt` (their `Drop`
//! frees a `max-sys-internal` shim allocation). But the
//! [`crate::traits::RuntimeBridge`] trait and [`crate::overlap::LaunchedBatch`]
//! live in `engine-core`, which must NOT link the shim (its test binary can't
//! resolve the shim symbols). These tokens bridge the gap: each carries a raw
//! pointer plus a `free` **function pointer injected by engine-rt** at
//! construction, and `Drop` calls *through* the pointer — so engine-core
//! references no shim symbol, yet ownership/RAII still works across the trait
//! boundary. Move-once: `into_raw` transfers the pointer out to a consuming FFI
//! call so `Drop` does not double-free.

use std::ffi::c_void;

/// Opaque owner of an in-flight async forward/sampler pass (the shim's
/// `MExtAsyncExec`). Returned by `RuntimeBridge::execute_model_async` and the
/// chained launches, consumed by `await_async_results`. Dropped without
/// awaiting → freed via the injected `free` thunk (queued GPU work still
/// completes under MLRT's async runtime).
pub struct AsyncExecToken {
    ptr: *mut c_void,
    free: unsafe fn(*mut c_void),
}

// Unique owner; moved (never shared by-ref) across the launch→retire boundary.
unsafe impl Send for AsyncExecToken {}

impl AsyncExecToken {
    /// # Safety
    /// `ptr` is an owned shim handle; `free` must release exactly that handle
    /// and must be safe to call once on it. Ownership transfers to the token.
    #[must_use]
    pub unsafe fn new(ptr: *mut c_void, free: unsafe fn(*mut c_void)) -> Self {
        Self { ptr, free }
    }

    /// Take the raw pointer, leaving `Drop` a no-op. The caller is then
    /// responsible for freeing it (e.g. by passing it to a consuming FFI call
    /// such as the chained-await).
    #[must_use]
    pub fn into_raw(mut self) -> *mut c_void {
        let ptr = self.ptr;
        self.ptr = std::ptr::null_mut();
        ptr
    }

    /// Borrow the raw pointer for a NON-consuming FFI call (e.g. the
    /// keep-variant chain that reads this handle's output without freeing it).
    /// The token retains ownership and its `Drop` still runs.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for AsyncExecToken {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: live, not-yet-consumed handle; `free` is the matching
            // engine-rt-injected destructor; called once.
            unsafe { (self.free)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Where a [`DeviceFence`] stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceState {
    /// The fenced work has not finished.
    Pending,
    /// Every operation enqueued before the fence has executed.
    Done,
    /// The device reported an error: the fenced work may never have run.
    Failed,
}

/// A point in a device's compute stream: it is done once every operation
/// enqueued on that stream before it has completed. The KV cache fences
/// cross-replica page copies with it
/// ([`RuntimeBridge::record_fence`](crate::RuntimeBridge::record_fence)).
pub trait DeviceFence: Send {
    /// Non-blocking.
    fn poll(&mut self) -> FenceState;
}

/// One device-to-device copy between KV arenas: `len` bytes from
/// `src_offset` in device `src_device`'s arena to `dst_offset` in the arena of
/// the device the batch is submitted for. Offsets, not addresses, because some
/// backends have no device address to hand out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaCopy {
    pub dst_offset: u64,
    pub src_device: usize,
    pub src_offset: u64,
    pub len: usize,
}

/// One device-to-host copy: `len` bytes from `src_offset` in the arena of
/// the device the batch is submitted for to the host address `dst_host`.
/// Host memory has a real address on every backend, so it stays one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostCopy {
    pub dst_host: u64,
    pub src_offset: u64,
    pub len: usize,
}

/// Copies on one side stream per device, off every compute stream: the KV
/// cache's cross-replica peer copies
/// ([`RuntimeBridge::peer_copy_engine`](crate::RuntimeBridge::peer_copy_engine)).
/// Every [`ArenaCopy`] is relative to the arenas the engine was opened on.
pub trait PeerCopyEngine: Send {
    /// Enqueue `copies` on `dst_device`'s copy stream, ordered after the work
    /// enqueued so far on `dst_device`'s compute stream (which may still use a
    /// destination page before its reuse). Nothing waits on the copies: the
    /// fence is the only way to know they ran. A driver that refuses the
    /// submit stops the process (a part of it may already be enqueued).
    fn submit(&mut self, dst_device: usize, copies: &[ArenaCopy]) -> Box<dyn DeviceFence>;

    /// Enqueue `copies` from `device`'s arena to host memory on `device`'s
    /// copy stream, without waiting on its compute stream. Only for sources
    /// whose producer has retired and which stay pinned until the fence, into
    /// host memory no device work touches, as the sparse host mirror's pages
    /// are.
    fn submit_to_host(&mut self, device: usize, copies: &[HostCopy]) -> Box<dyn DeviceFence>;
}

/// Opaque owner of a device event (the shim's `MExtEvent`) for one-step-behind
/// overlap ordering (the `copy_event` mechanism). Borrow [`Self::as_raw`] for
/// non-consuming record/synchronize/poll calls; `Drop` frees via the injected
/// thunk.
pub struct DeviceEventToken {
    ptr: *mut c_void,
    free: unsafe fn(*mut c_void),
}

unsafe impl Send for DeviceEventToken {}

impl DeviceEventToken {
    /// # Safety
    /// `ptr` is an owned event handle; `free` must release exactly it, once.
    #[must_use]
    pub unsafe fn new(ptr: *mut c_void, free: unsafe fn(*mut c_void)) -> Self {
        Self { ptr, free }
    }

    /// Borrow the raw pointer for a non-consuming shim call (record / sync /
    /// is-ready). The token retains ownership.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for DeviceEventToken {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: live event handle; freed once via the injected thunk.
            unsafe { (self.free)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Opaque owner of a driver-allocated page-locked host buffer (the shim's
/// `MExtHostPad`), used as an async device-to-host readback destination or as
/// the source of a host-to-device copy that must not block the host.
///
/// For copies through the pad handle, in either direction
/// (`copy_tensor_to_host_pad_async`, `copy_host_pad_to_tensor_range`), the
/// driver records each destination's or source's context on the pad and defers
/// release until those copies complete, so dropping the token while they are
/// in flight is safe. A copy that receives only the raw [`Self::host_ptr`]
/// records nothing: its caller must retain the token until every such copy
/// completes, and must not overwrite its bytes before then.
pub struct HostPadToken {
    ptr: *mut c_void,
    host: *mut u8,
    len: usize,
    free: unsafe fn(*mut c_void),
}

unsafe impl Send for HostPadToken {}

impl HostPadToken {
    /// # Safety
    /// `ptr` is an owned pad handle; `host` must be its host-addressable base
    /// with `len` live bytes for as long as `ptr` is alive; `free` must release
    /// exactly `ptr`, once.
    #[must_use]
    pub unsafe fn new(
        ptr: *mut c_void,
        host: *mut u8,
        len: usize,
        free: unsafe fn(*mut c_void),
    ) -> Self {
        Self {
            ptr,
            host,
            len,
            free,
        }
    }

    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The pad's host base, for filling it before a host-to-device copy reads
    /// it. A copy from page-locked memory is asynchronous, so the caller must
    /// retain the token and not write the pad again until every copy that reads
    /// it has completed.
    #[must_use]
    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }

    /// Only meaningful once the copy filling the pad has been event-waited.
    /// Prefer [`Self::len`] when only the capacity is wanted: this materializes
    /// a reference to memory a device-to-host copy may still be writing.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the driver owns `len` live bytes at `host` until this token
        // drops. The only writer is a device-to-host copy the caller has
        // already event-waited before reading, so there is no aliasing write.
        unsafe { std::slice::from_raw_parts(self.host, self.len) }
    }
}

impl Drop for HostPadToken {
    fn drop(&mut self) {
        // SAFETY: `ptr` is the owned handle from `new`, freed exactly once.
        unsafe { (self.free)(self.ptr) };
    }
}

/// Owner of a pinned host staging region from
/// `RuntimeBridge::alloc_host_region`, freed on drop. Unlike [`HostPadToken`]
/// it has no raw handle, so it cannot reach the pad-only copy paths.
pub struct HostRegionToken {
    ptr: *mut c_void,
    len: usize,
    free: unsafe fn(*mut c_void),
}

unsafe impl Send for HostRegionToken {}

impl HostRegionToken {
    /// # Safety
    /// `ptr` is an owned region handle mapping `len` bytes for as long as it
    /// is alive; `free` must release exactly `ptr`, once.
    #[must_use]
    pub unsafe fn new(ptr: *mut c_void, len: usize, free: unsafe fn(*mut c_void)) -> Self {
        Self { ptr, len, free }
    }

    /// Bytes the region stages.
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.len
    }
}

/// Each chunk's host base, in order, and the bytes per chunk (the last may be
/// shorter).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostRegionChunks {
    pub bases: Vec<usize>,
    pub chunk_bytes: usize,
}

impl Drop for HostRegionToken {
    fn drop(&mut self) {
        // SAFETY: `ptr` is the owned handle from `new`, freed exactly once.
        unsafe { (self.free)(self.ptr) };
    }
}
