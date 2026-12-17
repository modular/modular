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

/// Claims `floor[d]` bytes of ordinary memory on each device `d`, for a graph
/// capture to hold after input staging.
///
/// The graph free list never returns what a capture takes to eager
/// allocations, and VMM's free figure counts its blocks as free, so only a
/// claim held across the capture keeps the capture out of that room. A
/// refused claim skips capture and releases any partial claims.
#[must_use]
pub fn claim_capture_headroom(
    rt: &mut dyn RuntimeBridge,
    floor: &[usize],
) -> Option<Vec<TensorHandle>> {
    floor
        .iter()
        .enumerate()
        .filter(|&(_, &bytes)| bytes > 0)
        .map(|(device, &bytes)| claim_device_headroom(rt, bytes, device))
        .collect()
}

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

/// What a load captured of a MEF's weight-registry contract — the state
/// the dKV identity terms (target and vision) key or refuse on
/// (DISTINF-815).
///
/// The tier never blocks serving, so a contract that disagrees with the
/// bytes the engine serves is a [`Self::Refused`] the driver answers by
/// skipping the tier with the reason named — never an exit, which would
/// crashloop every pod over a share only the tier reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum CheckpointIdentity {
    /// The MEF ships no contract sidecar (or the adapter's load verifies
    /// none): the identity term folds the unrecorded marker and the tier
    /// attaches as before — old MEFs keep serving.
    #[default]
    Unrecorded,
    /// The binding identity the load captured: the contract's recorded
    /// registry and shard digests plus the MEF's own binding hash.
    /// `verified_shards` is the recorded shard map a gated load hashed
    /// the checkpoint against — the map to compare a manifest's record
    /// with, never a re-read of a sidecar that may have been republished
    /// since; empty when the record is empty or the boot is ungated.
    Verified {
        identity: String,
        verified_shards: std::collections::BTreeMap<String, String>,
    },
    /// The contract disagrees with the bytes the engine serves — a
    /// republished MEF, a moved checkpoint, an unusable sidecar — so no
    /// identity may key the share: the driver skips the tier and warns
    /// `reason` (the load already named it).
    Refused(String),
}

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

/// Registry boot only: how a model-registry executor launches a step behind
/// the step in flight ([`ExecutorFacts::step_overlap`]), decided once at boot. The
/// pipeline artifact's executor takes every step on one chain
/// ([`ExecutorFacts::overlaps_every_step`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepOverlap {
    /// Every step runs synchronously.
    #[default]
    Off,
    /// A step launches behind the step in flight on the plain chains; a spec
    /// engine runs every step synchronously.
    Plain {
        /// The chain's sampler takes a launched step's grammar masks once
        /// they are published ([`ReadyBatch::grammar_mask_gate`],
        /// [`Executor::sample_after_masks`]).
        grammar_mask_gate: bool,
    },
    /// A spec engine's context steps launch behind the step in flight; its
    /// verify steps run synchronously.
    ContextStepsOnly,
    /// A spec engine's verify steps launch behind the step in flight: the
    /// realize helpers are wired. Spec decode batches take the overlap path
    /// automatically; there is no separate opt-in.
    Spec {
        context_steps: ContextStepMode,
        /// A mixed verify step (one carrying prompt rows) rides the chain;
        /// otherwise it runs synchronously.
        mixed_batches: bool,
        /// A captured spec graph waits on the bitmask gate only before
        /// acceptance, so a launched step takes its grammar masks after launch
        /// ([`ReadyBatch::grammar_mask_gate`]).
        grammar_mask_gate: bool,
    },
}

impl StepOverlap {
    /// Whether a launched step can take its grammar masks after launch.
    #[must_use]
    pub fn grammar_mask_gate(self) -> bool {
        match self {
            Self::Plain { grammar_mask_gate }
            | Self::Spec {
                grammar_mask_gate, ..
            } => grammar_mask_gate,
            Self::Off | Self::ContextStepsOnly => false,
        }
    }

    /// Whether a mixed verify step rides the chain.
    #[must_use]
    pub fn mixed_batches(self) -> bool {
        matches!(
            self,
            Self::Spec {
                mixed_batches: true,
                ..
            }
        )
    }

    /// How a spec engine's context steps run: [`ContextStepMode::Sync`] unless
    /// they launch behind the step in flight.
    #[must_use]
    pub fn context_steps(self) -> ContextStepMode {
        match self {
            Self::Spec { context_steps, .. } => context_steps,
            Self::ContextStepsOnly => ContextStepMode::Async,
            Self::Off | Self::Plain { .. } => ContextStepMode::Sync,
        }
    }
}

/// Registry boot only: how a spec engine runs its context steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextStepMode {
    /// A context step commits before the next step is built.
    Sync,
    /// A context step launches behind the step in flight and retires after
    /// it, so a verify step can launch behind it in turn; the rows whose
    /// prompt it finishes wait for its commit.
    Async,
    /// As [`Self::Async`], and a verify step launched behind it is fed, on
    /// the device, the token and drafts it sampled for the rows whose prompt
    /// it finishes. Those rows join that verify step instead of waiting for
    /// the commit, as Python MAX's `update_with_future_token` does.
    FeedsVerify,
    /// As [`Self::FeedsVerify`], and the feed also serves a mixed context
    /// step's decode rows: each advances its cache length by the one token
    /// the context step commits, so a mixed context step rides the chain like
    /// a prompt step.
    FeedsVerifyMixed,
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
    /// A GPU, by the id the export compiled it as (a `gen_mef --device-ids`
    /// value).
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
/// component. Methods are direct ports of `RuntimeBridge.h`.
pub trait RuntimeBridge: Send + Sync {
    /// What the main-model load captured of the resident MEF's
    /// weight-registry contract — the verified identity the dKV target
    /// term folds, or the state that refuses it ([`CheckpointIdentity`]):
    /// never a re-read at identity time. Required so a bridge that
    /// forgets to report its load's capture cannot silently fold the
    /// unrecorded marker; a test fake that loads nothing answers
    /// [`CheckpointIdentity::Unrecorded`].
    #[must_use]
    fn target_checkpoint_identity(&self) -> CheckpointIdentity;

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

    /// Number of input slots wired into `map`. Used as a structural guard
    /// before graph capture (the count must match the graph's declared input
    /// arity). Default returns 0; the MAX-backed bridge reports the real count.
    #[must_use]
    fn input_map_slot_count(&self, _map: &TensorMapHandle) -> usize {
        0
    }

    fn wire_slot(&mut self, map: &mut TensorMapHandle, slot_idx: usize, tensor: &TensorHandle);

    /// Borrow a CPU pointer into a map slot with no copy.
    ///
    /// # Safety
    /// `ptr` must remain valid until the slot is rewired or the map is
    /// dropped, and the buffer size must match
    /// `shape × dtype.size_bytes()`. The caller may continue to write
    /// to the pointed-to memory between dispatches (that is the whole
    /// point — it lets `PersistentInputMap` mutate CPU scalars in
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

    fn execute_model(&mut self, batch_id: u64, input_map: &mut TensorMapHandle) -> TensorMapHandle;
    fn execute_model_with(
        &mut self,
        batch_id: u64,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle;

    // Graph capture / replay

    fn capture_graph(
        &mut self,
        batch_id: u64,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle;
    fn replay_graph(&mut self, batch_id: u64, key: u64, input_map: &mut TensorMapHandle);

    /// Capture a device graph against an explicit (secondary) model handle —
    /// used for the fused spec graph and a pipeline artifact's decoder, each
    /// driven through a secondary `ModelHandle` rather than the bridge's main
    /// model. Default panics; only the real MAX-backed bridge implements it.
    fn capture_graph_with(
        &mut self,
        _batch_id: u64,
        _model: &ModelHandle,
        _key: u64,
        _input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        unimplemented!("capture_graph_with is only implemented by the MAX RuntimeBridge")
    }

    /// Sets the ordinary memory every graph capture holds free, per device:
    /// the eager room the KV sizing kept. Each capture claims it after input
    /// staging ([`claim_capture_headroom`]); a refused claim returns an empty
    /// output map without capturing, and a capture that needs more than what
    /// is left above it fails. Empty holds nothing.
    fn set_capture_headroom(&mut self, floor: &[usize]) {
        let _ = floor;
    }

    /// Sets what a capture that runs out of device memory reports until the
    /// next call: the shape being captured and the flag values that stop the
    /// warmup before it, from the artifact boot's capture runner. `None`
    /// leaves the generic advice.
    fn set_capture_hint(&mut self, hint: Option<String>) {
        let _ = hint;
    }

    /// The floor [`Self::set_capture_headroom`] set; empty when none was.
    fn capture_headroom(&self) -> &[usize] {
        &[]
    }

    /// Whether the last capture attempt returned no graph because a device
    /// could not hold the floor. Such a refusal reaches no device and frees
    /// nothing: evicting graphs gives no eager room back, so its shape runs
    /// eager. The real bridge returns no graph for nothing else: a capture
    /// that fails inside the record ends the process.
    fn capture_refused(&self) -> bool {
        false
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
    /// allow racing C calls from multiple threads. C++ marks both
    /// methods non-const for the same reason
    /// (`RuntimeBridge.h:95-98`).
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

    /// Like [`init_mef_with_weights`](Self::init_mef_with_weights), but
    /// initializes the submodel named `model_name` rather than submodel 0.
    /// Needed for MEFs bundling multiple submodels (e.g. gemma-4's fused MTP
    /// MEF, which puts a vision submodel ahead of the one MTP needs) — the
    /// public `M_initModel` always initializes submodel 0. Default falls back
    /// to submodel 0, correct for single-submodel MEFs and fake bridges.
    ///
    /// # Safety
    /// Same contract as [`init_mef_with_weights`](Self::init_mef_with_weights).
    unsafe fn init_mef_with_weights_named(
        &mut self,
        compiled: &CompiledModelHandle,
        _model_name: &str,
        weight_names: &[&str],
        weight_data: &[*const u8],
    ) -> ModelHandle {
        unsafe { self.init_mef_with_weights(compiled, weight_names, weight_data) }
    }

    /// Drop the resident pages of the checkpoint mappings the base model's
    /// registry borrows, keeping the mappings, and return the bytes they cover.
    /// Initialization has copied the device weights out by then, and the few
    /// host-side scalars a step still reads fault back in from the file.
    /// Default `0`: a fake bridge maps no checkpoint.
    fn release_weight_pages(&self) -> usize {
        0
    }

    /// Number of declared inputs in a compiled MEF, or `None` if the count
    /// can't be introspected. Used to detect a grammar-capable sampler MEF:
    /// the bitmask variant carries an extra `bool` token-mask input.
    /// Defaults to `None` so fake bridges need no update; the
    /// real bridge reads it from the MEF's input specs.
    #[must_use]
    fn model_input_count(&self, _compiled: &CompiledModelHandle) -> Option<usize> {
        None
    }

    /// Byte size of the loaded main model's input slot `slot_idx`, as declared by
    /// the compiled MEF. `None` when introspection is unavailable (test fakes),
    /// fails, or `slot_idx` is out of range. Lets callers size the
    /// signal/comm-scratch buffer from the MEF instead of hardcoding it.
    fn input_size_bytes(&self, _slot_idx: usize) -> Option<u64> {
        None
    }

    /// Declared input count of the submodel named `model_name` inside
    /// `compiled`, plus the byte size of its input `size_slot`. `None` when
    /// introspection is unavailable, fails, or no submodel matches the name.
    /// `size_slot` must name a fixed-shape input — MLRT's size query aborts
    /// on symbolic dimensions — which is exactly the signal-buffer inputs
    /// this exists to size (e.g. the Qwen3.5 vision graph's weights-dependent
    /// last input). Defaults to `None` so fakes opt in explicitly.
    fn named_submodel_input_info(
        &self,
        _compiled: &CompiledModelHandle,
        _model_name: &str,
        _size_slot: usize,
    ) -> Option<(usize, u64)> {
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
    #[must_use]
    fn free_gpu_memory_bytes(&self) -> usize;

    /// Total GPU bytes on the primary accelerator; 0 = unknown.
    #[must_use]
    fn total_gpu_memory_bytes(&self) -> usize {
        0
    }

    /// Per-device queries; default to the primary device's answer.
    #[must_use]
    fn free_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let _ = index;
        self.free_gpu_memory_bytes()
    }

    #[must_use]
    fn total_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let _ = index;
        self.total_gpu_memory_bytes()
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

    /// Launch a forward pass without blocking; returns an opaque in-flight
    /// handle (await later via [`Self::await_async_results`]).
    fn execute_model_async(&mut self, _input_map: &mut TensorMapHandle) -> AsyncExecToken {
        unimplemented!("execute_model_async: overlap requires the engine-rt RuntimeBridge")
    }

    /// Launch a secondary MEF (e.g. an overlap feed helper)
    /// without blocking. Like [`Self::execute_model_async`] but for an explicit
    /// model handle rather than the main forward — the async head of the
    /// overlap chain.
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

    /// Multi-input chained exec (spec-overlap keystone, DISTINF-134 / eng-p39.7).
    /// Thread `priors[i]`'s un-awaited output `prior_output_names[i]` into
    /// `model`'s `input_names[i]` slot (all parallel, one entry per thread), with
    /// other `model` inputs marshaled from `inputs`; enqueue `model` async and
    /// CONSUME every distinct prior. Unlike the single-input
    /// [`Self::execute_chained_async_keep`], this feeds the fused spec graph's three
    /// device-resident inputs (realized tokens + drafts + `cache_lengths`) from the
    /// realize helper graphs in one launch.
    fn execute_chained_async_multi(
        &mut self,
        _model: &ModelHandle,
        _inputs: &mut TensorMapHandle,
        _priors: Vec<AsyncExecToken>,
        _prior_output_names: &[&str],
        _input_names: &[&str],
    ) -> AsyncExecToken {
        unimplemented!("execute_chained_async_multi: overlap requires the engine-rt RuntimeBridge")
    }

    /// Block until an in-flight pass completes, returning its output map.
    /// Consumes the token.
    fn await_async_results(&mut self, _handle: AsyncExecToken) -> TensorMapHandle {
        unimplemented!("await_async_results: overlap requires the engine-rt RuntimeBridge")
    }

    /// Releases one model's retained capture; live replays keep their graph alive.
    fn release_captured_graph(&mut self, _model: &ModelHandle, _key: u64) {
        unimplemented!("release_captured_graph requires a capture-capable runtime bridge")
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
/// Direct port of the `Sampler` base class in `Sampler.h`. The C++
/// shape stores `RuntimeBridge&` as a member; the Rust port passes
/// `rt` to `sample()` instead, since storing `&mut dyn RuntimeBridge`
/// alongside `Send + Sync` is hostile to Rust's borrow rules. The
/// owning `Executor` already holds the bridge, so threading it
/// through the call site is free.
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
    /// Returns `None` for samplers with no device dispatch (CPU
    /// `ArgmaxSampler`, fakes) or when the logits tensor is not in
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
    /// `SequenceInfo::sampling`. Host argmax reads none of it.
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
    /// Whether `launch` takes every step the scheduler plans behind the step
    /// in flight, on one chain: the pipeline artifact's executor with overlap
    /// on. A capability, not an active mode: `Engine::run` takes its
    /// launch/retire branch only when overlap was requested too, and gates
    /// the scheduler's overlap bookkeeping on that same decision.
    pub overlaps_every_step: bool,
    /// Registry boot only: how a model-registry executor's chains launch a
    /// step behind the step in flight.
    pub step_overlap: StepOverlap,
    /// Registry boot only: whether `launch` takes a prompt's next chunk
    /// behind its chunk in flight, so the scheduler puts a continuing prompt
    /// back in the queue right after its launch rather than holding it out
    /// for the step's commit.
    pub takes_prompt_continuations: bool,
    /// What the sampler serves: none until `initialize` builds it; on a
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
            overlaps_every_step: false,
            step_overlap: StepOverlap::Off,
            takes_prompt_continuations: false,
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
/// Direct port of `Executor.h`. C++ stores `RuntimeBridge&` /
/// `KVCacheManager&` as members; the Rust trait threads them through
/// every method that touches GPU state instead — matches the
/// pass-at-use-time pattern already adopted by `PersistentInputMap`,
/// `Sampler`, and `GraphCaptureManager`, and avoids lifetime params
/// leaking into every consumer of `Box<dyn Executor>`.
pub trait Executor: Send + Sync {
    /// Hand over the unified KV cache the engine built after sizing, as the
    /// executor's own handle type behind `dyn Any` (`engine_rt::UnifiedKv`),
    /// for an executor created before sizing. Returns whether it was taken;
    /// the default ignores it, which is right for an executor with no KV.
    fn attach_unified_kv(&mut self, kv: &dyn std::any::Any) -> bool {
        let _ = kv;
        false
    }

    /// Allocate KV cache buffers, persistent GPU buffers, sampler, and
    /// graph-capture manager. Must be called after construction.
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge);

    /// Load and initialize the fused spec MEF before the KV pool exists. The
    /// driver calls it once, after the runtime bridge initializes and before
    /// it sizes the pool from free device memory, so the spec MEF's
    /// device-resident weights are measured as resident rather than spent
    /// from the headroom the pool leaves; `initialize` binds only what needs
    /// the pool or the EP handshake. The default loads nothing.
    fn load_spec_model(&mut self, rt: &mut dyn RuntimeBridge) {
        let _ = rt;
    }

    /// Load the vision encoder MEF and bind its weights, before the KV pool
    /// exists. The driver calls it once, beside [`Self::load_spec_model`], so
    /// the encoder's device-0 weights are measured as resident when the pool
    /// is sized rather than spent from its headroom; `initialize` then skips
    /// the load. The default loads nothing, and an executor that serves vision
    /// loads it in `initialize`.
    fn load_vision_model(&mut self, rt: &mut dyn RuntimeBridge) {
        let _ = rt;
    }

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
    /// The default implementation wraps the synchronous `execute()` path
    /// so the driver compiles without a full overlap implementation.
    fn launch(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _batch: ReadyBatch,
        _prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        // Default: not implemented.  engine-rt::Executor overrides this
        // when `config.overlap_enabled = true`.  The driver loop only calls
        // launch()/retire() when overlap is enabled, so this default is
        // unreachable in production.
        Err(OverlapError(
            "Executor::launch() not overridden; set overlap_enabled = false or override launch()"
                .to_owned(),
        ))
    }

    /// Finishes the sampling of `launched`, every step the loop launches:
    /// its grammar masks ([`ReadyBatch::grammar_mask_gate`]), if any, are
    /// now final, published or abandoned by the scheduler. How the step
    /// samples is the executor's: a plain chain dispatches the sampler a
    /// gated launch held back, a speculative graph accepts on the
    /// device behind the masks' gated fill and has nothing left to do, and a
    /// registry spec context step settles its submission here. `retire`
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
    /// Consumes the `LaunchedBatch`. An `Err` when it holds no launched
    /// step.
    fn retire(&mut self, _rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        launched
            .__take_retire_result()
            .ok_or_else(|| OverlapError("retire: nothing launched to retire".into()))
    }

    // ---- Graph capture -------------------------------------------------------

    /// Exercise the scheduler's largest possible prefill forward before decode
    /// capture pins memory. Runs after `initialize`, before any request is
    /// admitted. `prefill_cap` mirrors the scheduling policy's
    /// `max_prefill_tokens_per_forward`: `Some(n)` bounds
    /// every forward's prefill token count, `None` means a whole-prompt prefill
    /// can reach `max_seq_len` tokens. Returns whether the full requested width
    /// ran, qualifying a subsequent transient profile.
    fn warmup_prefill(&mut self, _rt: &mut dyn RuntimeBridge, _prefill_cap: Option<usize>) -> bool {
        false
    }

    /// Runs one eager decode step at the widest batch, every row at the
    /// longest context, so the memory ledger measures the decode transients
    /// that graph capture later holds in its own pool. Only a stand-in KV
    /// cache, whose rows read and write the null page, can hold such a batch.
    /// When that batch is wider than one row per replica, a second eager step
    /// of one row per replica follows: a graph that branches on its rows runs
    /// other kernels below the widest batch, and capture refuses a kernel's
    /// first launch. Returns whether the widest step ran.
    fn warmup_decode(&mut self, _rt: &mut dyn RuntimeBridge) -> bool {
        false
    }

    /// Runs one eager multimodal prefill step carrying the most of `image`
    /// a step can hold: `image` is the largest item of one kind the served
    /// profile lays out (a still image, or a whole clip), and the step at the
    /// widest prefill chunk, at the tail of the longest sequence, carries as
    /// many copies as fill [`crate::Config::max_image_embedding_rows`], or,
    /// for an item past it, one copy spanning the chunk's end, encoded whole
    /// as the chunk that first reaches a served one encodes it. The vision
    /// encoder and the text forward run in the one step, as serving runs
    /// them, so the memory ledger measures their transients together. Only a
    /// stand-in KV cache can hold the step.
    /// `prefill_cap` is as for [`Self::warmup_prefill`]. Returns whether the
    /// step ran; the default (no vision path) runs nothing.
    fn warmup_vision(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _prefill_cap: Option<usize>,
        _image: &crate::request::RequestImage,
    ) -> bool {
        false
    }

    /// Rewires every input slot that holds a KV view after the engine sized
    /// the stand-in KV cache it attached ([`Self::attach_unified_kv`]): the
    /// attached handle now reads the sized cache, whose views live in a new
    /// arena, so every input wired from the stand-in's views is wired again
    /// from the sized cache's. The engine releases the stand-in's arena only
    /// after this returns, and captures graphs only after that. Nothing may
    /// be in flight. An executor that wires no KV view (the default) has
    /// nothing to rewire.
    ///
    /// # Errors
    /// When an input cannot be rewired; the boot must not go on serving
    /// from the stand-in's arena.
    fn rewire_kv(&mut self, _rt: &mut dyn RuntimeBridge) -> Result<(), String> {
        Ok(())
    }

    /// Warm up graph capture for decode batches (if enabled in config).
    /// Must be called after `initialize`.
    fn warmup_graph_capture(&mut self, rt: &mut dyn RuntimeBridge);

    /// Release GPU resources. Pure local drop — `rt` is not
    /// needed because the owned components clean up via their own
    /// `CAPIHandle` drops.
    fn shutdown(&mut self);

    /// Number of CUDA graphs captured during warmup. 0 if graph capture
    /// is disabled or `warmup_graph_capture` has not been called.
    #[must_use]
    fn graph_captured_count(&self) -> usize;

    /// Each captured verify graph a boot minted: its width, the widest
    /// replica rows its claim held, the claim's KV length, and the replay
    /// time the warmup measured. Empty when no width was captured or the
    /// executor does not track it.
    #[must_use]
    fn captured_verify_costs(&self) -> Vec<CapturedVerifyCost> {
        Vec::new()
    }

    /// Pre-pay the sampler's one-time device init. Runs after `initialize`.
    fn warmup_sampler(&mut self, _rt: &mut dyn RuntimeBridge) {}

    /// Pre-allocates the page-locked token pads the overlap readback draws
    /// from, sized to the widest decode batch the executor can serve. Runs
    /// after `initialize`, before the first launch. Keeping the default
    /// no-op means executors without a pinned readback pool are unaffected.
    fn warmup_token_pads(&mut self, _rt: &mut dyn RuntimeBridge) {}

    /// Registry boot only: measures what the widest eager speculative launch
    /// allocates, for the gate that decides whether such a launch behind a
    /// step in flight synchronizes the devices first
    /// (`engine_rt::registry_launch_gate`). Runs once warmup and graph
    /// capture are done and the memory ledger has checked them, so its
    /// forward is in neither measurement. `prefill_cap` is
    /// [`Self::warmup_prefill`]'s. The default does nothing: the artifact
    /// executor has no gate, and an executor that launches no eager spec step
    /// behind another has nothing to gate.
    fn warmup_launch_gate(&mut self, _rt: &mut dyn RuntimeBridge, _prefill_cap: Option<usize>) {}

    /// Speculative-decoding counters, if the executor implements a spec path.
    #[must_use]
    fn spec_metrics_snapshot(&self) -> Option<SpecMetricsSnapshot> {
        None
    }

    /// Registry boot only: whether `launch()` runs this prefill or mixed
    /// batch asynchronously, returning once its kernels are submitted rather
    /// than once it has run. The overlap loop then launches it behind the
    /// step in flight and retires that step while it runs, instead of
    /// draining it first. Default `false`.
    #[must_use]
    fn launches_prefill_async(&self, _batch: &ReadyBatch) -> bool {
        false
    }

    /// Registry boot only: enqueues `batch`'s KV step ops (page zeros and
    /// copies) before the driver drains the step in flight ahead of a
    /// synchronous launch, and removes them from the batch. The ops run on
    /// the forward's stream behind that step either way, so issuing them
    /// early only moves their host cost under its GPU time. Default: nothing,
    /// and the launch applies them.
    fn prestage_kv_ops(&mut self, _rt: &mut dyn RuntimeBridge, _batch: &mut ReadyBatch) {}

    /// The encoder identity of the vision encoder this executor loaded:
    /// what its load captured of the vision MEF's weight-registry contract
    /// ([`CheckpointIdentity`]) — the verified digest the dKV vision term
    /// folds, or the state that refuses the tier. The driver folds it into
    /// the dKV store hash's identity, so the share rekeys when a revised
    /// encoder export — a third producer of KV content, whose embeddings
    /// feed media prefix caching's image-token pages — is swapped in, at an
    /// unchanged registry included; a pure recompile rekeys too. Default
    /// [`CheckpointIdentity::Unrecorded`] (no vision path).
    #[must_use]
    fn vision_checkpoint_identity(&self) -> CheckpointIdentity {
        CheckpointIdentity::Unrecorded
    }

    /// What a spec adapter's load captured of the resident spec MEF's
    /// weight-registry contract ([`CheckpointIdentity`]): the verified
    /// identity the dKV target term folds, or the state that refuses the
    /// tier — `Unrecorded` on a base boot (the runtime bridge's load owns
    /// the identity there) or an adapter that verifies no contract.
    /// Default `Unrecorded` (nothing verified).
    #[must_use]
    fn target_checkpoint_identity(&self) -> CheckpointIdentity {
        CheckpointIdentity::Unrecorded
    }

    /// What this executor serves, fixed once `initialize` (and any vision
    /// or spec load) has run. The engine reads it once, when it adopts the
    /// executor, so the request path never waits on the executor, which a
    /// forward holds for its whole duration.
    #[must_use]
    fn facts(&self) -> ExecutorFacts {
        ExecutorFacts::default()
    }
}
