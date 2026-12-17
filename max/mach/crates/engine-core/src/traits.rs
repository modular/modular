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
//! The engine's trait seam: every boundary a component can be swapped across.
//!
//! Each trait exists to keep something out of somewhere. Read the "keeps out"
//! column first — it is why the boundary is where it is.
//!
//! Each entry is what the trait owns, then what it keeps out.
//!
//! - [`RuntimeBridge`] — every call into MAX. Keeps out the MAX C-API
//!   handles, so nothing else has to know they exist or how they are freed.
//! - [`Sampler`] — turning logits into tokens. Keeps out the forward pass.
//! - [`Executor`] — running one batch: build inputs, forward, sample. Keeps
//!   out the scheduler: it is handed a finished [`ReadyBatch`] and never
//!   asks what else is queued.
//!
//! Every trait object is `Send + Sync`. The engine runs one loop thread, but
//! these are constructed on the caller's thread and moved onto it, and engine
//! accessors and shutdown reach them from wherever they are called.
//!
//! Test doubles implement these traits directly, which is why most of the engine
//! is testable with no GPU: see `FakeOverlapExecutor` and the fake bridges in
//! `engine-driver/tests`.

use smallvec::SmallVec;

use crate::{
    async_exec::{AsyncExecToken, DeviceEventToken, DeviceFence, HostPadToken, HostRegionToken},
    capi_handle::{CompiledModelHandle, ModelHandle, TensorHandle, TensorMapHandle},
    dtype::Dtype,
    overlap::{LaunchedBatch, OverlapError, RetireResult},
    ready_batch::{ExecutionResult, ReadyBatch},
    token::SampledToken,
};

/// Claims `bytes` on `device` from the memory manager's budget. A request the
/// manager misses falls back to the device driver past that budget, which
/// proves no room the eager forwards can use, so it counts as refused.
#[must_use]
pub fn claim_device_headroom(
    rt: &mut dyn RuntimeBridge,
    bytes: usize,
    device: usize,
) -> Option<TensorHandle> {
    let spilled = |rt: &dyn RuntimeBridge| {
        rt.alloc_stats_on(device)
            .map(|stats| stats.driver_fallback_bytes)
    };
    let before = spilled(rt);
    let held = rt.try_reserve_device_bytes(bytes, device)?;
    (spilled(rt) == before).then_some(held)
}

/// One range of a [`RuntimeBridge::copy_tensor_ranges`] batch.
#[derive(Clone, Copy)]
pub struct TensorRangeCopy<'a> {
    pub dst: &'a TensorHandle,
    pub dst_offset: usize,
    pub src: &'a TensorHandle,
    pub src_offset: usize,
    pub byte_len: usize,
}

/// Host work that runs off the engine loop, on a runtime worker thread.
pub type HostTask = Box<dyn FnOnce() + Send>;

/// Read-only speculative-decoding counters exposed through [`Executor`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpecMetricsSnapshot {
    pub decode_batches: u64,
    pub attempted_batches: u64,
    pub committed_batches: u64,
    pub committed_rows: u64,
    pub accepted_draft_tokens: u64,
    pub mixed_verify_batches: u64,
}

impl SpecMetricsSnapshot {
    #[must_use]
    pub fn fallback_count(&self) -> u64 {
        self.attempted_batches
            .saturating_sub(self.committed_batches)
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)] // counts are far below 2^52
    pub fn fallback_rate(&self) -> f64 {
        if self.attempted_batches == 0 {
            0.0
        } else {
            self.fallback_count() as f64 / self.attempted_batches as f64
        }
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)] // counts are far below 2^52
    pub fn avg_accepted_len(&self) -> f64 {
        if self.committed_rows == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f64 / self.committed_rows as f64
        }
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)] // counts are far below 2^52
    pub fn engagement_rate(&self) -> f64 {
        if self.decode_batches == 0 {
            0.0
        } else {
            self.attempted_batches as f64 / self.decode_batches as f64
        }
    }
}

/// One captured verify graph's boot timing: the width it verifies, the
/// widest replica rows its claim held, the claim's KV length, and the
/// median replay time the warmup measured. `None` when the replay was
/// refused: an untimed graph is never a choice candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapturedVerifyCost {
    pub width: usize,
    pub rows: usize,
    pub cache_length: usize,
    pub step_time_s: Option<f64>,
}

/// Where a compiled submodel declares a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeclaredDevice {
    Cpu,
    /// A GPU, by the id the export compiled it as.
    Gpu(u64),
}

/// Which side of a compiled submodel's signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorSide {
    Inputs,
    Outputs,
}

/// One input or output a compiled submodel declares
/// ([`RuntimeBridge::submodel_tensors`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredTensor {
    /// [`Dtype::Unknown`] for an element type the engine does not model.
    pub dtype: Dtype,
    /// Each dim, `None` where it is symbolic. `None` as a whole when the
    /// rank is dynamic or deeper than the runtime reports.
    pub shape: Option<Vec<Option<u64>>>,
    /// `None` when the MEF records no CPU or GPU device for the tensor.
    pub device: Option<DeclaredDevice>,
}

/// Bridge to the GPU runtime. The only component that talks to the MAX
/// C API.
///
/// Owned by `Engine`; passed by reference to every other GPU-aware
/// component.
pub trait RuntimeBridge: Send + Sync {
    // Tensor allocation

    fn alloc_gpu_tensor(&mut self, name: &str, shape: &[i64], dtype: Dtype) -> TensorHandle;

    /// Allocate a GPU tensor on accelerator `device_index` (registration
    /// order, `0` = primary). Per-device graph inputs (TP signal buffers,
    /// per-device image placeholders) MUST live on their own device: the
    /// execution shim rejects a dispatch whose input tensor's device does not
    /// match the MEF-declared input device (`shim.cpp` `validateInputSpec` +
    /// device-ref check). The default places on the primary device so
    /// single-device impls and simple fakes need no change.
    fn alloc_gpu_tensor_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        _device_index: usize,
    ) -> TensorHandle {
        self.alloc_gpu_tensor(name, shape, dtype)
    }

    /// Allocates a zeroed GPU tensor on accelerator `device_index` without
    /// synchronizing the host: the zeros land by a device memset on the
    /// execution stream, ordered before any later forward. [`alloc_gpu_tensor_on`]
    /// uploads host zeros instead, and an upload from pageable memory first
    /// waits for the stream, so allocating while a forward is in flight stalls
    /// until it finishes.
    ///
    /// [`alloc_gpu_tensor_on`]: Self::alloc_gpu_tensor_on
    fn alloc_gpu_tensor_zeroed_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        self.alloc_gpu_tensor_on(name, shape, dtype, device_index)
    }

    /// [`alloc_gpu_tensor_zeroed_on`] without the memset, for a caller that
    /// writes every byte the graph reads before the forward that reads it. The
    /// default zeroes, which bridges without device memory need.
    ///
    /// [`alloc_gpu_tensor_zeroed_on`]: Self::alloc_gpu_tensor_zeroed_on
    fn alloc_gpu_tensor_uninitialized_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        self.alloc_gpu_tensor_zeroed_on(name, shape, dtype, device_index)
    }

    /// Claims `bytes` of uninitialized device memory on `device_index` from the
    /// ordinary allocator, or `None` when it cannot. The claim is held until the
    /// handle drops, so the memory cannot go to anything else meanwhile. The
    /// default claims nothing, which bridges without device memory need.
    fn try_reserve_device_bytes(
        &mut self,
        bytes: usize,
        device_index: usize,
    ) -> Option<TensorHandle> {
        let _ = (bytes, device_index);
        None
    }

    /// Allocates a TP signal buffer; MAX-backed bridges must initialize its Lamport sentinel.
    fn alloc_signal_buffer_on(
        &mut self,
        name: &str,
        bytes: i64,
        device_index: usize,
    ) -> TensorHandle {
        self.alloc_gpu_tensor_on(name, &[bytes], Dtype::Uint8, device_index)
    }

    /// Wraps `bytes` of memory at `address` on accelerator `device_index` as a
    /// 1-D `uint8` tensor, without copying it. The tensor never frees the
    /// memory.
    ///
    /// # Safety
    /// `address..address + bytes` must be memory allocated on accelerator
    /// `device_index`, by something other than the runtime, that stays
    /// allocated past every use of the tensor.
    ///
    /// # Errors
    /// When the runtime cannot wrap device memory, or the driver refuses the
    /// range.
    unsafe fn wrap_device_memory_on(
        &mut self,
        name: &str,
        address: u64,
        bytes: u64,
        device_index: usize,
    ) -> Result<TensorHandle, String> {
        let _ = (name, address, bytes, device_index);
        Err("this runtime cannot wrap device memory".to_owned())
    }

    /// Allocate a zero-filled GPU tensor on `device_index`. The EP atomic
    /// sync counters need defined-zero contents before the ep-init handshake
    /// runs (`max/mach/docs/expert-parallelism.md`, contract 2) — unlike the signal
    /// buffer's Lamport sentinel, a plain zero fill. The default composes
    /// existing primitives (alloc + in-place H2D of zeros), so bridges and
    /// fakes need no override.
    fn alloc_zeroed_gpu_tensor_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let tensor = self.alloc_gpu_tensor_on(name, shape, dtype, device_index);
        // Checked throughout: a negative dim or an overflowing product would
        // otherwise size `zeros` too small and hand copy_to_tensor a short
        // buffer (OOB read/UB). EP counter buffers are tiny, so a failure here
        // is a malformed shape, not a real allocation limit.
        let bytes = shape
            .iter()
            .map(|&d| usize::try_from(d).expect("tensor dim is non-negative"))
            .try_fold(dtype.size_bytes(), usize::checked_mul)
            .expect("tensor byte size overflows usize");
        let zeros = vec![0u8; bytes];
        self.copy_to_tensor(&tensor, &zeros);
        tensor
    }

    /// Upload CPU data to a new GPU tensor. `bytes` must hold at least
    /// `shape.iter().product() * dtype.size_bytes()` bytes; the data is copied
    /// before the call returns.
    fn upload_to_gpu(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle;

    /// Device-aware [`upload_to_gpu`](Self::upload_to_gpu): place the new tensor
    /// on accelerator `device_index`. Per-device graph inputs (TP KV metadata)
    /// MUST live on their own device — the shim rejects a device-mismatched
    /// input. The default ignores the device and delegates to `upload_to_gpu`,
    /// so single-device impls and fakes need no change.
    fn upload_to_gpu_on(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
        _device_index: usize,
    ) -> TensorHandle {
        self.upload_to_gpu(name, bytes, shape, dtype)
    }

    fn create_view(&self, src: &TensorHandle, new_shape: &[i64], dtype: Dtype) -> TensorHandle;

    /// Like [`create_view`](Self::create_view), but the view starts
    /// `byte_offset` bytes into `src`'s buffer: one leaf of a shared arena
    /// addressed as its own paged tensor. Panics if the view does not lie
    /// inside the buffer.
    ///
    /// Required: a bridge that never sees an arena must say so (`unimplemented!`)
    /// rather than return a view at the wrong address.
    fn create_view_at(
        &self,
        src: &TensorHandle,
        byte_offset: usize,
        new_shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle;

    /// Zero-fill `[byte_offset, byte_offset + byte_len)` of `tensor`, leaving
    /// the rest untouched.
    ///
    /// Wipes ONE slot of a slot-major recurrent-state pool without disturbing
    /// the slots live requests still hold — something `copy_to_tensor` (whole
    /// buffer) cannot express. Required rather than defaulted: a bridge that
    /// silently no-ops here hands a recycled slot back dirty and its claimant
    /// resumes another request's recurrence.
    ///
    /// Callers issue this on the execution stream immediately before the
    /// forward that first reads the slot, so it is ordered behind any
    /// previously launched forward that may still be writing it.
    fn zero_tensor_range(&mut self, tensor: &TensorHandle, byte_offset: usize, byte_len: usize);

    /// Copy `byte_len` bytes from `src[src_offset..]` into `dst[dst_offset..]`,
    /// leaving the rest of `dst` untouched.
    ///
    /// Moves ONE slot of a slot-major recurrent-state pool between the live
    /// pool and a checkpoint buffer, so a hybrid model can prefix-match. Required rather than defaulted for the
    /// same reason as [`zero_tensor_range`](Self::zero_tensor_range): a bridge
    /// that silently no-ops hands a restored request state it never wrote.
    ///
    /// Issued on the execution stream like the wipe, so a snapshot lands after
    /// the forward that produced the state and a restore lands before the
    /// forward that reads it.
    fn copy_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        src: &TensorHandle,
        src_offset: usize,
        byte_len: usize,
    );

    /// [`copy_tensor_range`](Self::copy_tensor_range) for a batch of ranges in
    /// one submit (`DeviceContext::enqueueBatchCopy`): the cross-replica prefix
    /// copies of one step onto one device, whose sources live on other
    /// devices. Every destination must be on one device. The default is the
    /// scalar loop, which a bridge without a batched primitive keeps.
    fn copy_tensor_ranges(&mut self, copies: &[TensorRangeCopy<'_>]) {
        for c in copies {
            self.copy_tensor_range(c.dst, c.dst_offset, c.src, c.src_offset, c.byte_len);
        }
    }

    /// Opaque handle of the compute stream `device_index` enqueues on, or `0`
    /// when there is none (CPU/virtual device, or a fake).
    ///
    /// Exposed only so a caller can assert that two operations it needs
    /// ordered are enqueued on the SAME stream. Not for scheduling.
    fn compute_stream_handle(&self, _device_index: usize) -> u64 {
        0
    }

    /// Copy new data into an existing GPU tensor (in-place H2D). `src` must
    /// hold at least `tensor.num_elements() * tensor.dtype.size_bytes()`
    /// bytes, and may be reused once the call returns.
    fn copy_to_tensor(&mut self, tensor: &TensorHandle, src: &[u8]);

    /// Copy `byte_len` host bytes into `tensor[byte_offset..]` (in-place H2D),
    /// leaving the rest of `tensor` untouched.
    ///
    /// # Safety
    /// `src_data` must point to at least `byte_len` initialized bytes and stay
    /// valid for the duration of the call.
    unsafe fn copy_to_tensor_range(
        &mut self,
        _tensor: &TensorHandle,
        _byte_offset: usize,
        _src_data: *const u8,
        _byte_len: usize,
    ) {
        unimplemented!("copy_to_tensor_range: only the engine-rt RuntimeBridge copies a host range")
    }

    /// Enqueue a host-to-device copy of `pad[src_offset..src_offset +
    /// byte_len]` into `[dst_offset, dst_offset + byte_len)` of `dst` on the
    /// destination's stream, without waiting.
    ///
    /// Takes the pad rather than a raw pointer, like
    /// [`copy_tensor_to_host_pad_async`](Self::copy_tensor_to_host_pad_async):
    /// the copy records `dst`'s context on the pad, so the driver defers the
    /// pad's release behind it and the token may be dropped as soon as this
    /// returns, even when `dst` lives on another device. Returns false when
    /// the backend cannot enqueue it.
    ///
    /// The default copies from the pad's host bytes through
    /// [`copy_to_tensor_range`](Self::copy_to_tensor_range), which is only
    /// sound for a backend whose pads are not page-locked: a fake, or a bridge
    /// that never returns a pad.
    fn copy_host_pad_to_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        pad: &HostPadToken,
        src_offset: usize,
        byte_len: usize,
    ) -> bool {
        assert!(
            src_offset <= pad.len() && byte_len <= pad.len() - src_offset,
            "pad copy [{src_offset}, {src_offset}+{byte_len}) is outside the {}-byte pad",
            pad.len(),
        );
        // SAFETY: the range was checked against the pad's live bytes above.
        unsafe {
            self.copy_to_tensor_range(dst, dst_offset, pad.host_ptr().add(src_offset), byte_len);
        }
        true
    }

    /// Allocate a device-mapped `CompletionFlag` (8-byte pinned host value)
    /// for the fused-spec host-wait gate, returning the flag OBJECT pointer
    /// (the address the graph's `wait_host_value` op holds), or null if the
    /// backend doesn't support it. Default: null (non-spec / mock bridges).
    fn alloc_completion_flag(&mut self) -> *mut core::ffi::c_void {
        core::ptr::null_mut()
    }

    /// Set a `CompletionFlag` (from [`alloc_completion_flag`](Self::alloc_completion_flag))
    /// to `value`, releasing the graph's host-wait. Default: no-op.
    fn signal_completion_flag(&mut self, _flag: *mut core::ffi::c_void, _value: u64) {}

    /// Runs `task` on a host worker once device 0's stream has finished the
    /// work enqueued on it so far, holding `flag` at 0 from then until `task`
    /// returns, then signalling it with `value`. A graph's `wait_host_value`
    /// for `value` later on that stream so waits for `task`, without the
    /// engine loop waiting for anything. Hands `task` back unrun when the
    /// backend cannot enqueue host work. Default: unsupported.
    ///
    /// `task` must not panic: it runs where nothing can catch the unwind.
    fn enqueue_gated_host_task(
        &mut self,
        _flag: *mut core::ffi::c_void,
        _value: u64,
        task: HostTask,
    ) -> Result<(), HostTask> {
        Err(task)
    }

    // Input-map building

    fn create_input_map(&mut self, num_slots: usize) -> TensorMapHandle;

    fn wire_slot(&mut self, map: &mut TensorMapHandle, slot_idx: usize, tensor: &TensorHandle);

    /// Borrow a CPU pointer into a map slot with no copy.
    ///
    /// # Safety
    /// `ptr` must remain valid until the slot is rewired or the map is
    /// dropped, and the buffer size must match
    /// `shape × dtype.size_bytes()`. The caller may continue to write
    /// to the pointed-to memory between dispatches (that is the whole
    /// point — it lets the input set mutate CPU scalars in
    /// place without rewiring), but must not let any other reader
    /// touch it concurrently with a runtime dispatch that reads the
    /// slot.
    unsafe fn wire_scalar_slot(
        &mut self,
        map: &mut TensorMapHandle,
        slot_idx: usize,
        ptr: *mut u8,
        shape: &[i64],
        dtype: Dtype,
    );

    // Model execution
    //
    // `batch_id` is `ReadyBatch::batch_id` of the batch being dispatched —
    // every caller already has `batch: &ReadyBatch` in scope at its call
    // site. Threading it down to this trait boundary is what lets the
    // concrete MAX-backed bridge eventually bracket the actual
    // `M_executeModelSync`/`M_captureModelSync`/`M_replayModelSync` calls
    // with the CUPTI user-correlation push/pop and a dynamic NVTX name —
    // the value is only threaded here, not yet consumed.

    fn execute_model_with(
        &mut self,
        batch_id: u64,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle;

    // Graph capture / replay

    /// Capture a device graph of `model` — the fused spec graph or a
    /// pipeline artifact's decoder. Default panics; only the real MAX-backed
    /// bridge implements it.
    fn capture_graph_with(
        &mut self,
        _batch_id: u64,
        _model: &ModelHandle,
        _key: u64,
        _input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        unimplemented!("capture_graph_with is only implemented by the MAX RuntimeBridge")
    }

    /// Sets what a capture that runs out of device memory reports until the
    /// next call: the shape being captured and the flag values that stop the
    /// warmup before it, from the artifact boot's capture runner. `None`
    /// leaves the generic advice.
    fn set_capture_hint(&mut self, hint: Option<String>) {
        let _ = hint;
    }

    /// Replay a device graph against an explicit (secondary) model handle.
    /// Default panics; only the real MAX-backed bridge implements it.
    fn replay_graph_with(
        &mut self,
        _batch_id: u64,
        _model: &ModelHandle,
        _key: u64,
        _input_map: &mut TensorMapHandle,
    ) {
        unimplemented!("replay_graph_with is only implemented by the MAX RuntimeBridge")
    }

    // Output tensor access

    /// Both this and [`copy_tensor_to_host`](Self::copy_tensor_to_host)
    /// take `&mut self`: the underlying MAX C calls allocate fresh
    /// status objects and own a write-path through the runtime
    /// context, so `&self` plus the `Send + Sync` trait bound would
    /// allow racing C calls from multiple threads.
    fn get_tensor_from_map(&mut self, map: &mut TensorMapHandle, name: &str) -> TensorHandle;
    fn copy_tensor_to_host(&mut self, tensor: &TensorHandle) -> TensorHandle;

    /// A copy of the device tensor `tensor` in a buffer of its own on the
    /// same device, enqueued on that device's stream behind the work that
    /// writes `tensor`, without waiting. An eager forward's outputs are views
    /// into the one block its transients came from, so a held output keeps
    /// that whole block; its copy keeps only its own bytes. `None` when the
    /// bridge has no device memory to copy into, which leaves the caller
    /// holding the view.
    fn copy_tensor_owned(&mut self, _tensor: &TensorHandle) -> Option<TensorHandle> {
        None
    }

    /// Allocate `len` bytes of page-locked host memory on accelerator
    /// `device_index` to serve as an async device-to-host readback destination.
    ///
    /// Page-locked because `cuMemcpyDtoHAsync` into pageable memory is
    /// synchronous with respect to the host, which would drain the stream. The
    /// driver owns the pages and defers their release behind every stream that
    /// copied into them, so the token can be dropped under in-flight copies.
    ///
    /// `None` when the backend cannot allocate pinned host memory, so a bridge
    /// without the capability degrades to the blocking read rather than
    /// silently dropping the copy.
    fn alloc_host_pad(&mut self, _len: usize, _device_index: usize) -> Option<HostPadToken> {
        None
    }

    /// Pinned host staging of `byte_size` bytes (whole `row_bytes` rows) for
    /// a long-lived DMA consumer: MLRT's `ChunkedStagingRegion`, in chunks of
    /// `chunk_bytes` (0 takes MLRT's default) that never split a row. Unlike
    /// [`Self::alloc_host_pad`] it bypasses the runtime's pinned-memory pool.
    ///
    /// # Errors
    /// The backend cannot stage host memory, or the region could not be
    /// built.
    fn alloc_host_region(
        &mut self,
        _byte_size: usize,
        _row_bytes: usize,
        _chunk_bytes: usize,
        _device_index: usize,
        _alloc: crate::HostStagingAlloc,
        _mlock: bool,
    ) -> Result<(HostRegionToken, crate::HostRegionChunks), String> {
        Err("this runtime cannot register host memory".to_owned())
    }

    /// Enqueue a device-to-host copy of `tensor` into `pad` on the tensor's own
    /// stream, without waiting; the copy completes at the point a following
    /// [`event_record`](Self::event_record) captures.
    ///
    /// Takes the pad rather than a raw pointer because passing a buffer
    /// destination is what records the tensor's context on the pad, ordering
    /// the pad's release against that stream. Returns false when the backend
    /// cannot enqueue it.
    fn copy_tensor_to_host_pad_async(
        &mut self,
        _tensor: &TensorHandle,
        _pad: &HostPadToken,
    ) -> bool {
        false
    }
    #[must_use]
    fn tensor_dtype(&self, tensor: &TensorHandle) -> Dtype;
    #[must_use]
    fn tensor_num_elements(&self, tensor: &TensorHandle) -> usize;

    /// Returns concrete tensor dimensions when the bridge exposes them.
    fn tensor_shape(&self, _tensor: &TensorHandle) -> Option<Vec<i64>> {
        None
    }

    /// Returns a raw read-only pointer into tensor storage.
    ///
    /// # Safety
    /// The returned pointer is valid only until the tensor is dropped or
    /// mutated through any other call on this `RuntimeBridge`. Callers
    /// must not dereference it after either event.
    unsafe fn tensor_data(&self, tensor: &TensorHandle) -> *const u8;

    // Secondary-model loading. Two-step API so callers can manage compiled /
    // model handle lifetimes independently.

    fn load_mef(&mut self, mef_path: &str) -> CompiledModelHandle;
    fn init_mef(&mut self, compiled: &CompiledModelHandle) -> ModelHandle;
    /// [`Self::load_mef`] for a MEF the caller can serve without: one that
    /// does not load is returned as an error rather than ending the process.
    fn try_load_mef(&mut self, mef_path: &str) -> Result<CompiledModelHandle, String> {
        Ok(self.load_mef(mef_path))
    }
    /// [`Self::init_mef`], returning a failed initialization as an error.
    fn try_init_mef(&mut self, compiled: &CompiledModelHandle) -> Result<ModelHandle, String> {
        Ok(self.init_mef(compiled))
    }
    /// Initialize a compiled secondary MEF with a borrowed weights registry.
    ///
    /// # Safety
    /// Each pointer in `weight_data` must point at the raw bytes for the
    /// corresponding `weight_names` entry and remain valid for the returned
    /// model's entire lifetime. Host-resident constants can keep borrowing
    /// their original buffers during execution; initialization does not
    /// guarantee that every host-origin weight has been copied. For a weight
    /// the MEF declares as a device-resident external constant, supply a DEVICE
    /// pointer that the model borrows in place. The caller must retain both
    /// host and device buffer owners until after the model is dropped.
    unsafe fn init_mef_with_weights(
        &mut self,
        compiled: &CompiledModelHandle,
        weight_names: &[&str],
        weight_data: &[*const u8],
    ) -> ModelHandle;

    /// Number of declared inputs in a compiled MEF, or `None` if the count
    /// can't be introspected. Used to detect a grammar-capable sampler MEF:
    /// the bitmask variant carries an extra `bool` token-mask input.
    /// Defaults to `None` so fake bridges need no update; the
    /// real bridge reads it from the MEF's input specs.
    #[must_use]
    fn model_input_count(&self, _compiled: &CompiledModelHandle) -> Option<usize> {
        None
    }

    /// Declared inputs or outputs of the submodel named `model_name` inside
    /// `compiled`, or of its first submodel when `None`, in MEF order. `None`
    /// when introspection is unavailable, fails, or no submodel matches the
    /// name. A graph that copies its result to every device declares one
    /// output per device, so this is what tells an N-device export from a
    /// one-device one when both take the same inputs (the MiniMax-M3 vision
    /// graph). Defaults to `None` so fakes opt in explicitly.
    fn submodel_tensors(
        &self,
        _compiled: &CompiledModelHandle,
        _model_name: Option<&str>,
        _side: TensorSide,
    ) -> Option<Vec<DeclaredTensor>> {
        None
    }

    // Device info

    #[must_use]
    fn gpu_sm_count(&self) -> usize;
    /// Free GPU bytes on the accelerator at registration index `index`.
    #[must_use]
    fn free_gpu_memory_bytes_on(&self, index: usize) -> usize;

    /// Total GPU bytes on the accelerator at registration index `index`;
    /// 0 = unknown.
    #[must_use]
    fn total_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let _ = index;
        0
    }

    /// The MLRT memory manager's allocation statistics on the device at
    /// registration index `index` (the memory ledger's measurement), or
    /// `None` when the runtime cannot report them.
    #[must_use]
    fn alloc_stats_on(&self, index: usize) -> Option<crate::memory_ledger::AllocStats> {
        let _ = index;
        None
    }

    /// Restarts the allocation peaks on the device at `index` from its live
    /// bytes. No-op where [`Self::alloc_stats_on`] reports nothing.
    fn reset_alloc_peaks_on(&self, index: usize) {
        let _ = index;
    }

    /// The bytes the memory manager on the device at `index` could hand
    /// back now: its budget less what something uses or a free list owns,
    /// graph capture's included. A lower bound, since frees a stream has not
    /// drained yet count as held. `None` without a VMM arena.
    #[must_use]
    fn allocator_headroom_on(&self, index: usize) -> Option<u64> {
        let _ = index;
        None
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Holds `resident_bytes` as every device's resident figure, so the
    /// free reading reports `total - resident` in place of the driver's.
    /// The default ignores it, as bridges without device memory do.
    fn set_device_resident_bytes(&mut self, resident_bytes: u64) {
        let _ = resident_bytes;
    }

    /// The largest single contiguous allocation, in bytes, the device at
    /// registration index `index` supports, or `None` when the runtime
    /// cannot report it.
    #[must_use]
    fn max_single_allocation_bytes_on(&self, index: usize) -> Option<u64> {
        let _ = index;
        None
    }

    /// Whether the device at registration index `index` can allocate a
    /// growable tensor ([`Self::alloc_gpu_tensor_growable_on`]). Without it
    /// the KV arena is sized by reallocating
    /// (`engine_core::kv_arena::KvArenaBacking`).
    #[must_use]
    fn supports_growable_on(&self, index: usize) -> bool {
        let _ = index;
        false
    }

    /// Allocates a 1-D `uint8` tensor on accelerator `device_index` whose
    /// address is fixed for `capacity_bytes` but whose memory backs only its
    /// first `size_bytes`, zeroed. Bytes past the backed size must not be
    /// touched until [`Self::grow_tensor`] backs them; since the address never
    /// moves, a graph captured against the tensor stays valid as it grows.
    /// Only backed bytes count against the device's memory.
    ///
    /// # Errors
    /// When the device cannot grow tensors ([`Self::supports_growable_on`])
    /// or the memory manager cannot hand over the budget for `size_bytes`.
    fn alloc_gpu_tensor_growable_on(
        &mut self,
        name: &str,
        capacity_bytes: u64,
        size_bytes: u64,
        device_index: usize,
    ) -> Result<TensorHandle, String> {
        let _ = (name, capacity_bytes, size_bytes, device_index);
        Err("this runtime has no growable device tensors".to_owned())
    }

    /// Backs `tensor`, from [`Self::alloc_gpu_tensor_growable_on`], through its
    /// first `size_bytes` (capped at its capacity) and zeroes
    /// `[from_bytes, size_bytes)`: `from_bytes` is the size the caller grew
    /// it to before, which keeps its contents. Grows only.
    ///
    /// # Errors
    /// When the memory manager cannot hand over the budget for that much; the
    /// tensor keeps what it had.
    fn grow_tensor(
        &mut self,
        tensor: &TensorHandle,
        from_bytes: u64,
        size_bytes: u64,
    ) -> Result<(), String> {
        let _ = (tensor, from_bytes, size_bytes);
        Err("this runtime has no growable device tensors".to_owned())
    }

    // ---- Async (dispatch-before-commit) execution + device events ----------
    //
    // The overlap path (DISTINF-138) drives these via `&mut dyn RuntimeBridge`.
    // Default impls `unimplemented!()`: only the engine-rt bridge supports
    // overlap, and it is the only impl the overlap executor ever runs them on;
    // fake/test bridges that never enable overlap inherit the defaults.

    /// Launch a forward pass of `model` without blocking; returns an opaque
    /// in-flight handle (await later via [`Self::await_async_results`]) — the
    /// async head of the overlap chain.
    fn execute_model_async_with(
        &mut self,
        _model: &ModelHandle,
        _input_map: &mut TensorMapHandle,
    ) -> AsyncExecToken {
        unimplemented!("execute_model_async_with: overlap requires the engine-rt RuntimeBridge")
    }

    /// [`Self::execute_model_async_with`] behind `after`, an in-flight pass
    /// that writes in place to buffers `model` reads: every input waits for
    /// `after`'s submission, so `model`'s kernels reach the stream after all
    /// of `after`'s, with no host wait between. Consumes `after`.
    fn execute_model_async_after(
        &mut self,
        _model: &ModelHandle,
        _input_map: &mut TensorMapHandle,
        _after: AsyncExecToken,
    ) -> AsyncExecToken {
        unimplemented!("execute_model_async_after: overlap requires the engine-rt RuntimeBridge")
    }

    /// Non-consuming chain: feed `prev`'s un-awaited output (named
    /// `prev_output_name`) into `model`'s `input_name` slot and enqueue `model`
    /// async, WITHOUT consuming `prev` — the caller keeps it awaitable. The
    /// chained output is refcount-copied, so `prev`'s output survives
    /// independently. This is the overlap dual-consumer keystone: the previous
    /// step's sampler output feeds BOTH the next step's realize (this chain) AND
    /// the current step's retire await.
    fn execute_chained_async_keep(
        &mut self,
        _prev: &AsyncExecToken,
        _model: &ModelHandle,
        _inputs: &mut TensorMapHandle,
        _prev_output_name: &str,
        _input_name: &str,
    ) -> AsyncExecToken {
        unimplemented!("execute_chained_async_keep: overlap requires the engine-rt RuntimeBridge")
    }

    /// Block until an in-flight pass completes, returning its output map.
    /// Consumes the token.
    fn await_async_results(&mut self, _handle: AsyncExecToken) -> TensorMapHandle {
        unimplemented!("await_async_results: overlap requires the engine-rt RuntimeBridge")
    }

    /// Waits for device work and polls deferred releases at a synchronous boundary.
    /// Bridges without device work require no cleanup.
    fn synchronize_devices(&mut self) {}

    /// Create a device event (the one-step-behind `copy_event`).
    fn event_create(&mut self) -> DeviceEventToken {
        unimplemented!("event_create: overlap requires the engine-rt RuntimeBridge")
    }
    /// Record `event` on the compute stream (fires when prior work completes).
    fn event_record(&mut self, _event: &DeviceEventToken) {
        unimplemented!("event_record: overlap requires the engine-rt RuntimeBridge")
    }
    /// Block the host until `event` fires.
    fn event_synchronize(&mut self, _event: &DeviceEventToken) {
        unimplemented!("event_synchronize: overlap requires the engine-rt RuntimeBridge")
    }
    /// Non-blocking poll: `true` if `event` has fired.
    #[must_use]
    fn event_is_ready(&mut self, _event: &DeviceEventToken) -> bool {
        unimplemented!("event_is_ready: overlap requires the engine-rt RuntimeBridge")
    }
    /// Create a device event with timing enabled, for
    /// [`Self::event_elapsed_ms`]. A bridge without timing hands out a plain
    /// event, whose elapsed query then yields no sample, so a timing window
    /// falls back to host wall time. `None` when the device refuses one,
    /// which leaves the optional live feed disarmed.
    fn event_create_timed(&mut self) -> Option<DeviceEventToken> {
        Some(self.event_create())
    }
    /// The milliseconds between two timed events that both fired; `None` on
    /// a failed query or a bridge without timing, so the feed drops the sample.
    #[must_use]
    fn event_elapsed_ms(
        &mut self,
        _start: &DeviceEventToken,
        _end: &DeviceEventToken,
    ) -> Option<f64> {
        None
    }

    /// Record a fence on accelerator `device_index`'s compute stream: it is
    /// done once everything enqueued there so far (the cross-replica page
    /// copies the KV cache just enqueued) has executed. The default panics: a
    /// fence that is done at once would end the copies' pins before the copies
    /// ran, so a bridge that can run them must say what its fence is.
    fn record_fence(&mut self, _device_index: usize) -> Box<dyn DeviceFence> {
        unimplemented!(
            "record_fence: cross-replica prefix copy requires the engine-rt RuntimeBridge"
        )
    }

    /// Whether the accelerators can reach each other's memory. Cross-replica
    /// prefix copies need it.
    fn peer_access_available(&self) -> bool {
        true
    }

    /// A copy engine with one side stream per accelerator, for the KV cache's
    /// cross-replica peer copies, or `None` when this bridge cannot run copies
    /// off the compute stream (no peer access, a backend without side queues,
    /// a fake): the copies then stay on the compute stream.
    ///
    /// `arenas[d]` is accelerator `d`'s KV arena, which every
    /// [`ArenaCopy`](crate::ArenaCopy) offset indexes. The engine keeps its own
    /// reference to each arena's memory.
    fn peer_copy_engine(
        &mut self,
        _arenas: &[&TensorHandle],
    ) -> Option<Box<dyn crate::PeerCopyEngine>> {
        None
    }
}

/// Token sampler. Picks the next token per sequence from the model
/// output.
///
/// `rt` is passed to `sample()` rather than stored as a member: a
/// `&mut dyn RuntimeBridge` field alongside `Send + Sync` is hostile to
/// Rust's borrow rules, and the owning `Executor` already holds the bridge,
/// so threading it through the call site is free.
///
/// The `Send + Sync` bound exists so the executor can move a
/// `Box<dyn Sampler>` across the construct-then-spawn boundary; it
/// is **not** a license to share sampler references across worker
/// threads. Concrete impls (e.g. `GPUSampler`) carry single-thread-
/// of-ownership invariants — the executor that owns the sampler is
/// the only caller of `sample()` at runtime.
pub trait Sampler: Send + Sync {
    /// Sample one token per sequence from the model output. Returned
    /// vector is parallel to `batch.sequences`.
    /// A row it cannot answer reports [`SampledToken::unusable`].
    fn sample(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]>;

    /// Overlap: enqueue the sampler asynchronously against an output map the
    /// forward is writing on the compute stream, and return its in-flight
    /// handle for `retire` to await.
    ///
    /// The forward was launched, eagerly or as a captured replay, and its
    /// outputs live where the forward writes them, so the sampler wires its
    /// logits slot from `output_map` and relies on same-stream ordering.
    /// Applies the same per-batch parameter and grammar refresh `sample()` does.
    ///
    /// Returns `None` for samplers with no device dispatch (fakes, a host-placed
    /// `GPUSampler`) or when the logits tensor is not in
    /// `output_map`. Default `None`.
    fn dispatch_async_from(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _output_map: &mut TensorMapHandle,
        _batch: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        None
    }

    /// Overlap: [`Self::dispatch_async_from`] for an eager forward still in
    /// flight, its logits wired from `forward`'s un-awaited output
    /// ([`RuntimeBridge::execute_chained_async_keep`]), so the sampler is
    /// enqueued before the launch waits on the forward's submission, which
    /// `forward` stays awaitable for.
    ///
    /// Returns `None`, having refreshed nothing, when the sampler does not
    /// know the forward's logits output by name yet or has no device
    /// dispatch; the caller then awaits the forward and dispatches from its
    /// output map. Default `None`.
    fn dispatch_chained(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _forward: &AsyncExecToken,
        _batch: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        None
    }

    /// Scores each row carrying [`SequenceInfo::label_scoring`] from this
    /// step's logits and publishes the outcome on its handle. Called only when
    /// [`ReadyBatch::has_label_scoring`], before `sample` or any dispatch of
    /// the sampler MEF: penalty processors edit logits in place, and a row is
    /// scored on the logits the model produced. A sampler that does not
    /// override this leaves the handle unpublished, which the service reports
    /// as a failed request rather than as scores. Default: no-op.
    ///
    /// [`SequenceInfo::label_scoring`]: crate::ready_batch::SequenceInfo::label_scoring
    fn score_labels(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _output_map: &mut TensorMapHandle,
        _batch: &ReadyBatch,
    ) {
    }

    /// The logits [`Self::score_labels`] reads from `output_map`, with the
    /// width of a row and the sampleable prefix of it that a row is scored
    /// over, for an overlap chain that copies them to the host behind the
    /// forward and scores at retire instead of waiting for the forward.
    /// `None` keeps the chain on [`Self::score_labels`]. Default: `None`.
    fn label_logits(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _output_map: &mut TensorMapHandle,
    ) -> Option<LabelLogits> {
        None
    }

    /// Defaults to none so a sampler opts in rather than inheriting a claim.
    #[must_use]
    fn capabilities(&self) -> SamplerCapabilities {
        SamplerCapabilities::none()
    }
}

/// A step's `[rows, vocab_size]` next-token logits on the device
/// ([`Sampler::label_logits`]): ids at or past `sampleable_vocab` are
/// `lm_head` padding, which takes no probability mass.
pub struct LabelLogits {
    pub logits: TensorHandle,
    pub vocab_size: usize,
    pub sampleable_vocab: usize,
}

/// Per-request features a sampler can honor. One value so a new capability
/// costs a field, not a forwarding method at every layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplerCapabilities {
    /// `SequenceInfo.token_mask`. Reported as `supports_grammar` over
    /// `GetModelInfo`, which the orchestrator routes grammar requests by.
    pub grammar_masks: bool,
    /// `SequenceInfo::sampling`.
    pub sampling_params: bool,
    /// `SequenceInfo::blocks_eos`, through MAX's `min_tokens_mask` input.
    pub min_tokens_mask: bool,
}

impl SamplerCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            grammar_masks: false,
            sampling_params: false,
            min_tokens_mask: false,
        }
    }
}

/// What an executor serves, fixed at init ([`Executor::facts`]).
#[derive(Clone)]
pub struct ExecutorFacts {
    /// How many device graphs the boot captured; 0 with capture off.
    pub graph_captured_count: usize,
    /// Each captured verify graph the boot minted: its width, the widest
    /// replica rows its claim held, the claim's KV length, and the replay
    /// time the warmup measured. Empty when no width was captured.
    pub captured_verify_costs: Vec<CapturedVerifyCost>,
    /// What the sampler serves: none until the boot builds it; on a
    /// spec-only boot, what the fused graph's rows support.
    pub sampler: SamplerCapabilities,
    /// Whether every path this executor runs a prompt on calls
    /// [`Sampler::score_labels`] before sampling, so a request carrying
    /// [`SequenceInfo::label_scoring`](crate::ready_batch::SequenceInfo::label_scoring)
    /// is answered rather than silently generated. Reported as
    /// `supports_label_scoring` over `GetModelInfo`.
    pub label_scoring: bool,
    /// How a keyframe request's prompt presents its images, or why an
    /// audio-video request may carry no keyframe conditions
    /// ([`DiffusionJob::conditions`](crate::diffusion::DiffusionJob::conditions)).
    pub keyframe_presentation:
        Result<crate::diffusion::ImagePresentation, crate::diffusion_condition::ConditionError>,
    /// The shared vision embedding cache of an in-engine vision path, which
    /// admission pins entries in while the executor encodes into them.
    pub vision_cache: Option<std::sync::Arc<std::sync::Mutex<crate::VisionEmbeddingCache>>>,
    /// The KV arena embedding leaf's layout, when the loaded vision encoder
    /// writes its misses there; `None` serves images from the host only.
    pub device_images: Option<crate::kv_manager::KvImageLayout>,
    /// The finished-image store of the image-generation path, which
    /// `take_generated_image` reads while the executor inserts into it.
    pub diffusion_outputs: Option<std::sync::Arc<crate::diffusion::DiffusionOutputStore>>,
    /// The finished audio-video store of a schema v2 diffusion executor.
    pub audio_video_outputs: Option<std::sync::Arc<crate::diffusion::AudioVideoOutputStore>>,
}

impl Default for ExecutorFacts {
    fn default() -> Self {
        Self {
            graph_captured_count: 0,
            captured_verify_costs: Vec::new(),
            sampler: SamplerCapabilities::none(),
            label_scoring: false,
            keyframe_presentation: Err(
                crate::diffusion_condition::ConditionError::KeyframesUnsupported,
            ),
            vision_cache: None,
            device_images: None,
            diffusion_outputs: None,
            audio_video_outputs: None,
        }
    }
}

/// Forward-pass executor. Takes a [`ReadyBatch`], runs one forward pass,
/// samples tokens, returns results. Stateless w.r.t. requests.
///
/// The runtime bridge and KV manager are threaded through every method that
/// touches GPU state instead of being stored as members, which keeps lifetime
/// params out of every consumer of `Box<dyn Executor>`.
pub trait Executor: Send + Sync {
    /// Run one forward pass on the batch. Returns sampled tokens. The batch
    /// carries its KV step inputs; the executor reads the unified cache's
    /// leaf views it was attached to.
    ///
    /// An implementation MAY take a speculative fast path that returns
    /// committed tokens directly (multiple tokens per row in
    /// `ExecutionResult`) before building inputs, running the model,
    /// or sampling — when speculative decode is enabled, a spec
    /// executor is wired, and the `ReadyBatch` is spec-eligible (decode-
    /// only with `spec_draft_tokens` present). Otherwise the normal
    /// forward-pass + sample path runs and each row of `ExecutionResult`
    /// contains exactly one token.
    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult;

    /// Run one inert forward for a cross-node EP rendezvous. The batch belongs
    /// to no request and must not reach the scheduler. Returns whether the
    /// forward ran. The default is for executors without a unified KV cache.
    fn idle_step(&mut self, _rt: &mut dyn RuntimeBridge) -> bool {
        false
    }

    // ---- Overlap scheduling (two-phase API) ---------------------------------

    /// Launch a forward pass without blocking for completion.
    ///
    /// **Error contract** (see [`crate::overlap`]): an `Err` is fatal; the
    /// driver exits the process. Return one only for a broken invariant, never
    /// to ask the driver to undo the step.
    ///
    /// `prev` is the still-un-retired previous launch (the driver holds it
    /// across the dispatch-before-commit boundary and passes it here BEFORE
    /// calling `retire(prev)`). The overlap device feedback reads the previous
    /// step's sampler output from it (via a non-consuming chain) to realize this
    /// step's decode-token input on-device. `None` on the first step / after a
    /// gap — the implementation bootstraps from host tokens then.
    ///
    /// The default refuses: only an executor that overlaps overrides it, and
    /// the loop launches only when overlap is on.
    fn launch(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _batch: ReadyBatch,
        _prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        // Default: not implemented. An executor that overlaps overrides
        // this; the driver loop only calls launch()/retire() when overlap is
        // active, so this default is unreachable in production.
        Err(OverlapError(
            "Executor::launch() not overridden; run without overlap or override launch()"
                .to_owned(),
        ))
    }

    /// Finishes the sampling of `launched`, every step the loop launches:
    /// its grammar masks ([`ReadyBatch::grammar_mask_gate`]), if any, are
    /// now final, published or abandoned by the scheduler. How the step
    /// samples is the executor's: a plain chain dispatches the sampler a
    /// gated launch held back, and a speculative graph accepts on the
    /// device behind the masks' gated fill and has nothing left to do. `retire`
    /// finishes a step it is handed unfinished, without masks, so the driver
    /// calls this after the pipelined retire and before the next launch, to
    /// keep the masks and to commit the step before without waiting.
    /// Default: no-op.
    fn sample_after_masks(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _launched: &mut LaunchedBatch,
    ) -> Result<(), OverlapError> {
        Ok(())
    }

    /// Block until the launched batch's results are host-visible, then
    /// return the `ExecutionResult`.
    ///
    /// Consumes the `LaunchedBatch`. The default refuses, as [`Self::launch`]
    /// does.
    fn retire(&mut self, _rt: &mut dyn RuntimeBridge, _launched: LaunchedBatch) -> RetireResult {
        Err(OverlapError(
            "Executor::retire() not overridden; run without overlap or override retire()"
                .to_owned(),
        ))
    }

    /// Release GPU resources. Pure local drop — `rt` is not
    /// needed because the owned components clean up via their own
    /// `CAPIHandle` drops.
    fn shutdown(&mut self);

    /// Speculative-decoding counters, if the executor implements a spec path.
    #[must_use]
    fn spec_metrics_snapshot(&self) -> Option<SpecMetricsSnapshot> {
        None
    }

    /// What this executor serves, fixed once its boot has run. The engine reads it once, when it adopts the
    /// executor, so the request path never waits on the executor, which a
    /// forward holds for its whole duration.
    #[must_use]
    fn facts(&self) -> ExecutorFacts {
        ExecutorFacts::default()
    }
}
