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
//! Value types that cross the thread boundary between the scheduler
//! and the executor.
//!
//! [`ReadyBatch`] is the scheduler-to-executor handoff, [`ExecutionResult`] the
//! answer, and [`KVCacheInputs`] the per-step KV metadata the batch carries so
//! the executor never reads the cache manager at run time.

use std::{borrow::Cow, sync::Arc, time::Duration};

pub use engine_batch::LogitRows;
use smallvec::SmallVec;

use crate::{
    config::SamplerConfig,
    diffusion::DiffusionJob,
    kv_manager::{DispatchFields, KvImageHold, KvStepInputs},
    label_scoring::LabelScoring,
    mrope::{MROPE_AXES, MRopePositions, position_at},
    request::{EmbeddingSource, RequestId, RequestImage},
    token::SampledToken,
    vision_embedding_cache::VisionCacheLease,
};

/// The device rows a step owns for its forward alone, which its
/// [`DeviceRegion::Owned`](crate::device_rows::DeviceRegion::Owned) spans
/// copy from.
pub struct DeviceVisionEmbeddings {
    pub rows: Arc<crate::device_rows::OwnedRows>,
}

impl std::fmt::Debug for DeviceVisionEmbeddings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceVisionEmbeddings")
            .finish_non_exhaustive()
    }
}

/// Vision inputs for one forward pass: the concatenated precomputed
/// image-embedding rows to scatter into the text-embedding buffer plus their
/// scatter destinations.
///
/// `None` on [`ReadyBatch::vision`] for a text-only batch (the byte-identical
/// text path — the executor wires the existing zero-length placeholders). When
/// `Some`, `image_token_indices` are the active-window-relative scatter indices
/// from
/// [`compute_multimodal_merge_indices`](crate::compute_multimodal_merge_indices)
/// after selecting only active image rows; the executor H2D-copies `embeddings`
/// and wires both into the model's vision input slots so the already-compiled
/// scatter fires.
#[derive(Debug, Default)]
pub struct VisionBatchInputs {
    /// Row-major `[rows, hidden]` bf16 embedding bytes, concatenated in batch
    /// order (sequence, then per-image order).
    pub embeddings: Vec<u8>,
    /// Number of embedding rows. Invariant: equals `image_token_indices.len()`.
    pub rows: u32,
    /// Hidden size of each row; must match the model's hidden size.
    pub hidden: u32,
    /// Active-window-relative scatter destinations, one per row, concatenated in
    /// the same order as `embeddings`.
    pub image_token_indices: SmallVec<[i32; 64]>,
    /// The device rows only this step reads, owned until the executor
    /// releases them after its forward. The scheduler leaves this `None`;
    /// `engine-rt` fills it with the step's other vision inputs.
    pub device_embeddings: Option<DeviceVisionEmbeddings>,
    /// Pins full image entries through execution and pending cache insertion,
    /// even if the scheduler releases the originating request's refs.
    pub cache_lease: Option<Arc<VisionCacheLease>>,
    /// Rows whose source is GPU memory: `embeddings` leaves them zeroed and
    /// the executor copies them in device to device after its host copy.
    pub device_rows: Vec<crate::device_rows::DeviceRowsCopy>,
    /// Rows whose source is already in host memory (pulled rows): `embeddings`
    /// leaves them unwritten, and input maps copy them from their source, so a
    /// batch never stages them through a fresh buffer.
    pub host_rows: Vec<HostRowsCopy>,
}

/// One host-resident image's rows a batch needs: `len` bytes of `source`'s
/// rows from `src_offset`, for the batch's image embeddings at `dst_offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct HostRowsCopy {
    /// Byte offset into the batch's `[rows, hidden]` embeddings.
    pub dst_offset: usize,
    /// Byte offset into the source's rows.
    pub src_offset: usize,
    /// Byte length.
    pub len: usize,
    /// A host-resident source ([`EmbeddingSource::host_rows`] is `Some`).
    pub source: EmbeddingSource,
}

impl HostRowsCopy {
    /// The bytes this copy moves.
    ///
    /// # Panics
    ///
    /// When `source` is not host-resident.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        let rows = self.source.host_rows().expect("a host-resident source");
        &rows[self.src_offset..self.src_offset + self.len]
    }
}

impl VisionBatchInputs {
    /// The batch's `[rows, hidden]` bytes with every host-resident image's
    /// rows in place, for input maps that upload one contiguous buffer. Rows a
    /// pull landed on the GPU stay zeroed. Borrowed when no rows were left out
    /// of `embeddings`.
    #[must_use]
    pub fn host_embeddings(&self) -> Cow<'_, [u8]> {
        if self.host_rows.is_empty() {
            return Cow::Borrowed(&self.embeddings);
        }
        let mut bytes = self.embeddings.clone();
        for copy in &self.host_rows {
            bytes[copy.dst_offset..copy.dst_offset + copy.len].copy_from_slice(copy.bytes());
        }
        Cow::Owned(bytes)
    }
}

impl Clone for VisionBatchInputs {
    fn clone(&self) -> Self {
        Self {
            embeddings: self.embeddings.clone(),
            rows: self.rows,
            hidden: self.hidden,
            image_token_indices: self.image_token_indices.clone(),
            device_embeddings: None,
            cache_lease: self.cache_lease.clone(),
            device_rows: self.device_rows.clone(),
            host_rows: self.host_rows.clone(),
        }
    }
}

impl PartialEq for VisionBatchInputs {
    fn eq(&self, other: &Self) -> bool {
        self.embeddings == other.embeddings
            && self.rows == other.rows
            && self.hidden == other.hidden
            && self.image_token_indices == other.image_token_indices
            && self.device_rows == other.device_rows
            && self.host_rows == other.host_rows
    }
}

impl Eq for VisionBatchInputs {}

/// One allocation class's per-step KV metadata arrays.
///
/// Every KV cache group in a class shares these (one page-ID space →
/// one lookup table). A hybrid model (e.g. Gemma-4: sliding-window +
/// global attention) has one entry per class; a uniform-attention model
/// (e.g. `LLaMA`) has a single class, read via [`KVCacheInputs::class0`].
#[derive(Clone, Debug, Default)]
pub struct KVClassInputs {
    /// Number of valid KV tokens already cached for each sequence in the
    /// batch.
    pub cache_lengths: SmallVec<[u32; 16]>,
    /// Lookup table: maps each `(sequence, page_slot)` pair to the
    /// physical KV page index. Layout is `[batch_size × lut_width]` in
    /// row-major order. The kernel uses this to scatter/gather KV blocks
    /// during attention.
    pub lookup_table: LookupTable,
    /// Maximum KV length per sequence, rounded up to a page boundary.
    pub max_lengths: SmallVec<[u32; 16]>,
    /// Number of columns in `lookup_table` (= max pages any sequence
    /// needs). Fixed to `effective_lut_width()` for graph-captured
    /// decode batches so the tensor shape matches the captured graph;
    /// dynamic otherwise.
    pub lut_width: usize,
}

/// A [`KVClassInputs::lookup_table`]: a `Vec<u32>` behind a reference count.
///
/// At a long `--max-length` a table is megabytes. Sharing it lets a batch
/// clone without copying the tables, and lets the KV manager write the next
/// step's tables over the ones a dropped batch released, touching only the
/// columns that change
/// (`UnifiedKvCache::build_steps`).
/// A write through a shared table copies it first, so every holder keeps
/// value semantics.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct LookupTable(Arc<Vec<u32>>);

impl LookupTable {
    /// The table to write in place, when no clone shares it.
    pub fn unshared_mut(&mut self) -> Option<&mut Vec<u32>> {
        Arc::get_mut(&mut self.0)
    }
}

impl std::ops::Deref for LookupTable {
    type Target = Vec<u32>;

    fn deref(&self) -> &Vec<u32> {
        &self.0
    }
}

impl std::ops::DerefMut for LookupTable {
    fn deref_mut(&mut self) -> &mut Vec<u32> {
        Arc::make_mut(&mut self.0)
    }
}

impl std::fmt::Debug for LookupTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl From<Vec<u32>> for LookupTable {
    fn from(v: Vec<u32>) -> Self {
        Self(Arc::new(v))
    }
}

impl<A: smallvec::Array<Item = u32>> From<SmallVec<A>> for LookupTable {
    fn from(v: SmallVec<A>) -> Self {
        Self::from(v.into_vec())
    }
}

impl PartialEq<Vec<u32>> for LookupTable {
    fn eq(&self, other: &Vec<u32>) -> bool {
        *self.0 == *other
    }
}

/// CPU-side metadata arrays needed by the model for KV cache access:
/// a typed tree of one [`KVClassInputs`] per allocation class plus the
/// per-group dispatch records. Deliberately typed rather than a
/// positional flat list — the positional flatten/unflatten of graph
/// inputs is the fragility MAX Serve is trying to escape.
#[derive(Clone, Debug)]
pub struct KVCacheInputs {
    /// Per-class metadata, indexed by allocation class id. Always at
    /// least one entry.
    pub classes: SmallVec<[KVClassInputs; 1]>,
    /// Per-KV-cache-group dispatch metadata. Each group may have a
    /// different `num_partitions` (different KV head counts → different
    /// split-K heuristic).
    pub per_group_dispatch_metadata: SmallVec<[DispatchFields; 2]>,
}

impl Default for KVCacheInputs {
    fn default() -> Self {
        Self {
            classes: smallvec::smallvec![KVClassInputs::default()],
            per_group_dispatch_metadata: SmallVec::new(),
        }
    }
}

impl KVCacheInputs {
    /// Class 0's metadata. The executor wires `lookup_table` /
    /// `cache_lengths` per class (each group reads its own class), so a
    /// multi-class model must NOT use this to read a windowed group's
    /// lookup table — use the group's own class. It stays valid for
    /// class-invariant scalars (`cache_lengths` / `max_lengths` are
    /// per-sequence, hence identical across classes) and for
    /// uniform-attention models, which have only class 0.
    #[must_use]
    pub fn class0(&self) -> &KVClassInputs {
        &self.classes[0]
    }

    #[must_use]
    pub fn class0_mut(&mut self) -> &mut KVClassInputs {
        &mut self.classes[0]
    }
}

/// Whether a batch contains only prefill sequences, only decode
/// sequences, or a mix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchType {
    PrefillOnly,
    DecodeOnly,
    Mixed,
}

/// Map the scheduler's batch classification onto the telemetry crate's
/// dependency-free [`engine_telemetry::metrics::BatchKind`], so metric
/// emission (which lives in
/// engine-telemetry) can own the wire labels without depending on engine-core.
impl From<BatchType> for engine_telemetry::metrics::BatchKind {
    fn from(batch_type: BatchType) -> Self {
        match batch_type {
            BatchType::PrefillOnly => Self::Prefill,
            BatchType::DecodeOnly => Self::Decode,
            BatchType::Mixed => Self::Mixed,
        }
    }
}

/// Reason a [`ReadyBatch::set_spec_draft_tokens`] call was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecDraftShapeError {
    /// `tokens.len()` does not equal the batch size.
    BatchSizeMismatch { expected: usize, got: usize },
    /// Row `row` has a length different from the declared `k`.
    KMismatch {
        row: usize,
        expected_k: usize,
        got: usize,
    },
}

impl std::fmt::Display for SpecDraftShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BatchSizeMismatch { expected, got } => {
                write!(f, "batch size mismatch: expected {expected}, got {got}")
            }
            Self::KMismatch {
                row,
                expected_k,
                got,
            } => write!(f, "row {row} has length {got}, expected {expected_k}"),
        }
    }
}

impl std::error::Error for SpecDraftShapeError {}

/// The cached predecessors [`SequenceInfo`] keeps per row: the deepest
/// lookback a decoder can declare.
pub const LOOKBACK_DEPTH: usize = 3;

/// Per-row, per-draft confidence scores: `rows[i][j]` scores row `i`'s
/// draft `j`.
pub use engine_spec_step::DraftScoreRows;
pub use engine_spec_step::PerRowVerify as SpecPerRowVerify;

/// Immutable snapshot of one request's state for a single forward pass.
///
/// Built by the scheduler from a [`crate::request::Request`] and sent to
/// the executor across the thread boundary. Linked to the originating
/// request by the same `id` field. The executor does not touch
/// `RequestManager`; it reads from `SequenceInfo` and writes sampled
/// tokens back via [`ExecutionResult`], which the scheduler then uses to
/// update the request.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct SequenceInfo {
    pub id: RequestId,
    /// The seat the request holds on its replica, numbered from 1, until it is
    /// released or preempted: its row in the pools of a graph that keeps
    /// request state. 0, which no request holds, for a padding row.
    pub seat: u32,
    /// Whether this is the request's first step in its seat, which its row of
    /// every pool starts as zeros.
    pub first_in_seat: bool,
    /// Inline capacity covers a decode row and its drafts; a prefill chunk
    /// spills to the heap. `ReadyBatch` holds 32 of these inline and is moved
    /// by value through every construct, so a larger inline buffer here
    /// multiplies into tens of KB per copy and overflows a debug test
    /// thread's stack.
    pub active_tokens: SmallVec<[i64; 8]>,
    pub cached_token_count: usize,
    /// The [`LOOKBACK_DEPTH`] newest cached predecessors, newest first; -1
    /// before the sequence starts.
    pub lookback: [i32; LOOKBACK_DEPTH],
    /// Which of [`Self::lookback`] are image placeholders, which a lookback
    /// graph masks out.
    pub lookback_dead: [u8; LOOKBACK_DEPTH],
    /// Lower bound of this row's sliding window after a prefix hit, in
    /// absolute tokens; 0 for a cold or decode row.
    pub swa_begin: i32,
    /// Tokens below this are cached in shared compressed pages and a replaying
    /// row must not rewrite them; 0 for a cold or decode row.
    pub global_write_floor: i32,
    /// Last cached token before a prefill fragment. Next-token-conditioned
    /// draft caches replay it with the known next token to repair the boundary.
    pub prefill_replay_token: Option<i64>,
    /// The forward recomputes the last cached token ahead of the active ones
    /// (a successor-replay drafter's boundary replay, as GLM-5.x MTP exports
    /// declare), so it consumes that position's image row too.
    pub replays_boundary: bool,
    pub page_ids: SmallVec<[usize; 16]>,
    pub is_prefilling: bool,
    /// A prompt row whose chunk is the last of its prompt. False on a decode
    /// row and on every earlier chunk.
    pub ends_prompt: bool,
    /// Packed allowlist for grammar-constrained sampling, one bit per vocab
    /// token, LSB-first: token `t`'s bit is word `t >> 5`, bit `t & 31`. A set
    /// bit means token `t` may be sampled next. This is
    /// `formatspec_engine::TokenMask`'s layout verbatim. `None` means
    /// unconstrained.
    pub token_mask: Option<Vec<u32>>,
    /// An inert replica-padding row, rather than a request's decode or prefill.
    /// The executor sets this when it expands a batch for a uniform graph.
    pub is_padding: bool,
    /// Images carried by this sequence (precomputed embeddings + placeholder
    /// positions), copied from [`crate::request::Request::images`]. Empty for
    /// text-only sequences; the scheduler gathers these across the batch's
    /// prefilling rows to build [`ReadyBatch::vision`].
    pub images: SmallVec<[RequestImage; 2]>,
    /// One entry per entry of `images`: the image's rows in the KV arena's
    /// embedding leaf, or `None` when the image takes the host path. Empty
    /// when the engine has no embedding leaf.
    pub device_images: Vec<Option<KvImageHold>>,
    /// Concrete per-row sampling parameters for this forward step, copied from
    /// the originating [`Request::sampling`](crate::request::Request::sampling)
    /// by the scheduler. The `seed` is the request's base seed advanced by the
    /// logical context token count (prompt + generated) so successive steps do
    /// not reuse one RNG seed. The eager GPU sampler builds its per-row
    /// `temperature`/`top_k`/`top_p`/`seed` tensors from these. Defaults to the
    /// engine's greedy [`SamplerConfig::default`].
    pub sampling: SamplerConfig,
    /// This step's penalties, prompt set and generated-token counts, shared
    /// with every copy of this row in the batch. `None` for an unpenalized
    /// row. The `Arc` keeps [`SequenceInfo`] small enough that a full
    /// [`ReadyBatch`] stays under its inline-size bound.
    pub penalty: Option<Arc<crate::penalty::RowPenalty>>,
    /// This step must not sample an EOS id: the request has generated fewer
    /// than its `min_new_tokens`.
    pub blocks_eos: bool,
    /// Denoise parameters for an image-generation sequence, copied from
    /// [`Request::diffusion`](crate::request::Request::diffusion) on every step
    /// (prefill = text encode + latents init, each decode = one denoise step).
    /// `None` for token sequences — the token path is untouched.
    pub diffusion: Option<Arc<DiffusionJob>>,
    /// Whole-prompt M-RoPE positions, copied (`Arc` bump) from
    /// [`Request::mrope`](crate::request::Request::mrope). `None` for
    /// text-only sequences and on models without the position input, where
    /// [`ReadyBatch::fill_decoder_position_ids`] falls back to the flat
    /// `cached + local index` positions.
    pub mrope: Option<Arc<MRopePositions>>,
    /// The scoring request's handle, only on the step whose last token is the
    /// prompt's last: the one row a scorer reads. Earlier prefill chunks and
    /// every decode row, including a resumed recompute, carry `None`.
    pub label_scoring: Option<Arc<LabelScoring>>,
    /// What the host builds of the request's state, on the step that starts it:
    /// the engine writes it to the request's pool rows before the step reads
    /// them. `None` on every other step, and for a state that starts as zeros.
    pub initial_state: Option<Arc<[StateSegment]>>,
}

/// Part of a request's row in the pools of `state` that the host builds:
/// `bytes` at byte `offset` of the row.
#[derive(Clone, PartialEq, Eq)]
pub struct StateSegment {
    pub state: &'static str,
    pub offset: usize,
    pub bytes: Box<[u8]>,
}

impl std::fmt::Debug for StateSegment {
    // The bytes can hold a key.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateSegment")
            .field("state", &self.state)
            .field("offset", &self.offset)
            .field("len", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

impl SequenceInfo {
    /// Prompt positions whose image rows this step's forward consumes. Every
    /// vision path (row budgets, scatter indices, embedding gather and the
    /// replay remap) slices images over this one window so their row counts
    /// agree.
    #[must_use]
    pub fn vision_window(&self) -> std::ops::Range<usize> {
        let end = self.cached_token_count + self.active_tokens.len();
        let start = if self.replays_boundary {
            self.cached_token_count.saturating_sub(1)
        } else {
            self.cached_token_count
        };
        start..end
    }

    /// The row's KV `(query_len, cache_len)` in a step of `plan`: the
    /// scheduler's KV row and the replay staging read them.
    #[must_use]
    pub fn verify_row_dims(&self, plan: SpecStepPlan) -> (u32, u32) {
        let k = plan.verify_width();
        let to_u32 = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        (
            to_u32(self.active_tokens.len() + k),
            to_u32(self.cached_token_count),
        )
    }
}

impl Default for SequenceInfo {
    fn default() -> Self {
        Self {
            id: RequestId::default(),
            seat: 0,
            first_in_seat: false,
            active_tokens: SmallVec::new(),
            cached_token_count: 0,
            lookback: [-1; LOOKBACK_DEPTH],
            lookback_dead: [0; LOOKBACK_DEPTH],
            swa_begin: 0,
            global_write_floor: 0,
            prefill_replay_token: None,
            replays_boundary: false,
            page_ids: SmallVec::new(),
            is_prefilling: false,
            ends_prompt: false,
            token_mask: None,
            is_padding: false,
            images: SmallVec::new(),
            device_images: Vec::new(),
            sampling: SamplerConfig::default(),
            penalty: None,
            blocks_eos: false,
            diffusion: None,
            mrope: None,
            label_scoring: None,
            initial_state: None,
        }
    }
}

/// What one replica's forward runs in a step: the terms a step-time model
/// prices. The engine's step log records them and the scheduler simulator
/// predicts from them, so both read this one definition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplicaLoad {
    pub rows: usize,
    /// Tokens fed, with the drafts a verify step checks.
    pub tokens: usize,
    /// Token-context pairs causal attention computes: a row that feeds `n`
    /// tokens over `ctx` cached ones adds `n * ctx + n * (n + 1) / 2`.
    pub pairs: u64,
}

/// Draft a prompt row carries in a mixed verify step; the graph accepts none of these.
/// Must match `MAGIC_DRAFT_TOKEN_ID` in `max/python/max/pipelines/speculative/config.py`.
pub const MAGIC_DRAFT_TOKEN_ID: i64 = 42;

/// The scheduler's choice of forward and draft verification for one batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecStepPlan {
    #[default]
    Plain,
    Verify {
        k: usize,
    },
    Context,
}

impl SpecStepPlan {
    /// The drafts this plan verifies, 0 on a step that verifies none.
    #[must_use]
    pub fn verify_width(&self) -> usize {
        match self {
            Self::Verify { k } => *k,
            Self::Plain | Self::Context => 0,
        }
    }
}

/// A batch of sequences ready to execute in a single forward pass.
#[derive(Clone, Debug)]
pub struct ReadyBatch {
    /// Monotonic identity for this constructed batch, minted once per
    /// successful `construct_batch` call. `0` (the `default()` value) means
    /// no id was assigned — real batches always get `>= 1`.
    ///
    /// This is the profiling/tracing join key, and the forward number the
    /// scheduler stamps the batch's KV step and in-flight record with.
    /// `batch_id` is threaded into
    /// `execute_model_with`/`replay_graph_with` and NVTX/CUPTI correlation IDs so a
    /// kernel-level capture can be attributed back to the batch (and, via
    /// span links, to member requests).
    pub batch_id: u64,
    /// True iff the batch's effective kernel-trace level is on — some member
    /// request's trace is head-sampled or asked for tracing via the
    /// `x-mach-trace-level` header — computed by the scheduler in
    /// `emit_batch_span`. Gates the executor's on-demand profiler correlation
    /// push, so kernel capture is scoped to traced requests. `false` on
    /// `default()` and test batches.
    pub sampled: bool,
    /// A null probe's step (an idle engine's forward, a capture's staging
    /// batch): it serves no request, so the step-timing feed skips it
    /// entirely and leaves the pending real pair for the next real step.
    pub inert: bool,
    pub sequences: SmallVec<[SequenceInfo; 32]>,
    /// Pre-computed by the scheduler before dispatch. The executor reads
    /// these directly — it never touches `KVCacheManager` at runtime.
    pub tokens: SmallVec<[i64; 128]>,
    /// Ragged row-offset array for the token tensor. The scheduler fills
    /// this to `batch_size + 1` (CSR-style: `row_offsets[i]..row_offsets[i+1]`
    /// is the token range for sequence `i`) before dispatch. Left empty
    /// by `default()` and by test helpers that exercise the channel without
    /// needing batch contents. Inline capacity 32 matches `sequences`; the +1
    /// sentinel spills to the heap at full batch size.
    pub row_offsets: SmallVec<[u32; 32]>,
    /// Cumulative replica row counts, including zero and the global batch size.
    /// Empty for the ordinary DP1 runtime contract.
    pub data_parallel_splits: SmallVec<[usize; 3]>,
    pub kv_inputs: KVCacheInputs,
    /// The unified KV manager's step inputs, one per DP replica (index =
    /// replica; one entry on every other run): per-leaf lookup tables, the
    /// conv/state/ring row tables and the step ops. Empty only for a
    /// batch no scheduler built (tests). When set, [`Self::kv_inputs`] is the
    /// per-GROUP view of the same step (one entry per paged leaf, never one
    /// shared per allocation class), derived by
    /// [`Self::attach_kv_steps`]; the row tables and ops are read from here.
    pub kv_steps: SmallVec<[Arc<KvStepInputs>; 1]>,
    /// Optional per-row speculative draft tokens to verify this step,
    /// shape `[batch_size, K]`. `None` for normal (non-speculative) decode.
    /// Populated by the scheduler (`construct_batch`) for spec-eligible
    /// decode batches; the executor reads it to build the spec-step inputs.
    pub spec_draft_tokens: Option<SmallVec<[SmallVec<[i64; 4]>; 32]>>,
    /// The per-row verify data of a step whose graph picks each row's
    /// verified prefix on the device. `None` on every other step. Boxed:
    /// inline, the carrier would overflow the 32 KiB size bound.
    pub spec_per_row: Option<Box<SpecPerRowVerify>>,
    /// Rows whose drafts are placeholders, not the drafter's proposals: they
    /// carry no acceptance to measure. Empty unless adaptive width is on.
    pub spec_placeholder_rows: SmallVec<[bool; 32]>,
    /// Set on a spec step launched before its predecessor committed: the
    /// scheduler publishes the masks once that commit has advanced the
    /// matchers, and the graph's bitmask gate waits for them (see
    /// [`crate::GrammarMaskGate`]).
    pub grammar_mask_gate: Option<Arc<crate::GrammarMaskGate>>,
    /// The scheduler's final route, including context-only forwards.
    pub spec_plan: SpecStepPlan,
    /// Vision inputs for this forward pass (precomputed image-embedding rows +
    /// their scatter destinations), or `None` for a text-only batch, for which
    /// the executor wires the existing zero-length image placeholders. Populated
    /// by the scheduler only when a prefilling row carries images.
    pub vision: Option<VisionBatchInputs>,
    /// Row-major `[3, tokens.len()]` M-RoPE positions (rows: temporal,
    /// height, width; columns concatenated in row order like `tokens`).
    /// Filled by [`Self::fill_decoder_position_ids`] only when the served
    /// decoder takes the M-RoPE position input; empty everywhere else,
    /// keeping other models' batches byte-identical.
    pub decoder_position_ids: Vec<i64>,
}

impl Default for ReadyBatch {
    fn default() -> Self {
        Self {
            batch_id: 0,
            sampled: false,
            inert: false,
            sequences: SmallVec::new(),
            tokens: SmallVec::new(),
            row_offsets: SmallVec::new(),
            data_parallel_splits: SmallVec::new(),
            kv_inputs: KVCacheInputs::default(),
            kv_steps: SmallVec::new(),
            spec_draft_tokens: None,
            spec_per_row: None,
            spec_placeholder_rows: SmallVec::new(),
            grammar_mask_gate: None,
            spec_plan: SpecStepPlan::Plain,
            vision: None,
            decoder_position_ids: Vec::new(),
        }
    }
}

impl ReadyBatch {
    /// Populates [`Self::vision`] when any row carries images this step.
    /// Only prefilling rows ever do (a row carries the images whose
    /// placeholder run intersects its vision window; decode rows carry none),
    /// so decode and text-only batches keep `vision = None`, the
    /// byte-identical text path.
    ///
    /// The scatter indices come from
    /// [`compute_multimodal_merge_indices`](crate::compute_multimodal_merge_indices)
    /// over each row's image placeholder positions, cached token count, and
    /// the batch's final `row_offsets`, so this runs once those are set. Only
    /// active rows are gathered, matching the executor's embedding slices.
    /// `embeddings` and `hidden` stay empty: the executor fills them (encode
    /// or cache hit) before the forward.
    ///
    /// # Panics
    /// Panics when a cached token count or the row count exceeds `u32`.
    pub fn build_vision(&mut self) {
        if self.sequences.iter().all(|s| s.images.is_empty()) {
            return;
        }
        let per_seq: Vec<SmallVec<[i32; 64]>> = self
            .sequences
            .iter()
            .map(|s| {
                let window = s.vision_window();
                s.images
                    .iter()
                    .flat_map(|img| {
                        let rows = img.active_rows(window.start, window.end);
                        img.image_token_indices[rows].iter().copied()
                    })
                    .collect()
            })
            .collect();
        let per_seq_refs: Vec<&[i32]> = per_seq.iter().map(SmallVec::as_slice).collect();
        let cached: Vec<u32> = self
            .sequences
            .iter()
            .map(|s| u32::try_from(s.cached_token_count).expect("cached token count fits in u32"))
            .collect();
        let indices =
            crate::compute_multimodal_merge_indices(&per_seq_refs, &cached, &self.row_offsets);
        let rows = u32::try_from(indices.len()).expect("vision rows fit in u32");
        self.vision = Some(VisionBatchInputs {
            embeddings: Vec::new(),
            rows,
            hidden: 0,
            image_token_indices: indices,
            device_embeddings: None,
            cache_lease: None,
            device_rows: Vec::new(),
            host_rows: Vec::new(),
        });
    }

    /// Sets each scheduled row's `token_mask` from the masks published on
    /// [`Self::grammar_mask_gate`], once they are final: a sampled step
    /// samples with them. Pad rows take none; an abandoned gate leaves every
    /// row unmasked, and the commit then drops its grammar rows' tokens.
    pub fn take_published_token_masks(&mut self) {
        let Some(gate) = self.grammar_mask_gate.as_ref() else {
            return;
        };
        // A zero-timeout take abandons a gate that is still pending.
        debug_assert!(gate.decided(), "masks are taken before publication");
        let Some(masks) = gate.take(Duration::ZERO) else {
            return;
        };
        let rows = (self.sequences.iter_mut()).filter(|seq| !seq.is_padding);
        for (seq, row) in rows.zip(masks) {
            seq.token_mask = row.into_iter().next().flatten();
        }
    }

    #[must_use]
    pub fn batch_size(&self) -> usize {
        self.sequences.len()
    }

    /// Rows the widest DP replica carries, from `data_parallel_splits`;
    /// the batch's rows when no splits are stamped.
    #[must_use]
    pub fn widest_replica_row_count(&self) -> usize {
        self.data_parallel_splits
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .max()
            .unwrap_or(self.batch_size())
    }

    /// Batch type derived from the sequences. No stored field that can
    /// drift out of sync with the actual sequence composition.
    ///
    /// Always performs a full linear scan over `sequences` to produce the
    /// complete classification. Prefer the predicate methods
    /// ([`Self::is_prefill`], [`Self::is_decode`], [`Self::is_mixed`],
    /// [`Self::has_prefill`]) in hot-path scheduler code — they return
    /// early as soon as the answer is known, avoiding the full scan.
    /// Use `batch_type()` when the exact [`BatchType`] variant is needed
    /// (e.g. kernel dispatch that switches on all three cases).
    #[must_use]
    pub fn batch_type(&self) -> BatchType {
        let mut has_prefill_seq = false;
        let mut has_decode_seq = false;
        for seq in &self.sequences {
            if seq.is_prefilling {
                has_prefill_seq = true;
            } else {
                has_decode_seq = true;
            }
        }
        if has_prefill_seq && has_decode_seq {
            BatchType::Mixed
        } else if has_prefill_seq {
            BatchType::PrefillOnly
        } else {
            BatchType::DecodeOnly
        }
    }

    /// What each data-parallel replica's forward runs, in replica order; one
    /// entry without data parallelism.
    #[must_use]
    pub fn replica_loads(&self) -> SmallVec<[ReplicaLoad; 2]> {
        let drafts = match self.spec_plan {
            SpecStepPlan::Verify { k } => k,
            SpecStepPlan::Plain | SpecStepPlan::Context => 0,
        };
        let load = |rows: &[SequenceInfo]| {
            let mut load = ReplicaLoad {
                rows: rows.len(),
                ..ReplicaLoad::default()
            };
            for row in rows {
                let fed = row.active_tokens.len() + drafts;
                load.tokens += fed;
                load.pairs += (fed * row.cached_token_count + fed * (fed + 1) / 2) as u64;
            }
            load
        };
        if self.data_parallel_splits.is_empty() {
            return SmallVec::from_elem(load(&self.sequences), 1);
        }
        (self.data_parallel_splits.windows(2))
            .map(|replica| load(&self.sequences[replica[0]..replica[1]]))
            .collect()
    }

    /// Each row's `(context_after_step_zero, active_tokens)` from graph inputs.
    /// Prefill buffer sizing must use KV metadata rather than scheduler counts,
    /// which can lag device state.
    ///
    /// # Panics
    /// If the metadata and row offsets name different rows, or an offset runs
    /// backwards.
    pub fn row_contexts(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let cache_lengths = &self.kv_inputs.class0().cache_lengths;
        assert_eq!(
            cache_lengths.len() + 1,
            self.row_offsets.len(),
            "KV cache lengths and row offsets must name the same sequences",
        );
        cache_lengths
            .iter()
            .zip(self.row_offsets.windows(2))
            .map(|(&cached, offsets)| {
                let active = offsets[1]
                    .checked_sub(offsets[0])
                    .and_then(|a| usize::try_from(a).ok())
                    .expect("row offsets must not decrease");
                let cached = usize::try_from(cached).expect("cache length fits in usize");
                (cached + active, active)
            })
    }

    /// The summed context length of `rows`, every row or one data-parallel
    /// replica's, mirroring MAX's sum of `cache_valid_length_for_context`. The
    /// sparse-attention prefill plan sizes its CSR buffers from it with no
    /// bounds check, so it must cover every position any step of this launch
    /// writes: each row's [`Self::row_contexts`] value, plus any draft tokens
    /// a decode row verifies.
    ///
    /// # Panics
    /// If the sum does not fit the graph's `uint32`.
    #[must_use]
    pub fn total_context_length(&self, rows: std::ops::Range<usize>) -> u32 {
        assert_eq!(
            self.sequences.len() + 1,
            self.row_offsets.len(),
            "Sequences and row offsets must name the same rows",
        );
        let total: usize = self
            .row_contexts()
            .zip(&self.sequences)
            .enumerate()
            .skip(rows.start)
            .take(rows.len())
            .map(|(i, ((context, _), seq))| {
                if seq.is_prefilling {
                    return context;
                }
                let drafts = self
                    .spec_draft_tokens
                    .as_ref()
                    .and_then(|d| d.get(i))
                    .map_or(0, SmallVec::len);
                context + drafts
            })
            .sum();
        u32::try_from(total).expect("summed context length fits in u32")
    }

    /// Mirrors `DeepseekV3BatchProcessor._update_batch_context_lengths`: the
    /// cached plus active tokens of each of `rows`, every row or one
    /// data-parallel replica's, each rounded up to a page, summed. MAX's sum
    /// is the one at `extra_per_row` 0; a fused spec graph's eager verify
    /// passes the drafts each row verifies past its active tokens.
    ///
    /// # Panics
    /// If the sum does not fit the graph's `int32`.
    #[must_use]
    pub fn summed_page_aligned_context_length(
        &self,
        rows: std::ops::Range<usize>,
        page_size: usize,
        extra_per_row: usize,
    ) -> i32 {
        let total = self
            .row_contexts()
            .skip(rows.start)
            .take(rows.len())
            .try_fold(0usize, |total, (context, _)| {
                let context = context.checked_add(extra_per_row)?;
                let aligned =
                    context.checked_add(page_size.checked_sub(1)?)? / page_size * page_size;
                total.checked_add(aligned)
            })
            .expect("page-aligned context lengths overflow");
        i32::try_from(total).expect("summed page-aligned context fits the graph's int32")
    }

    /// The value the forward's `return_n_logits` input takes for this batch:
    /// 1 on a prefill, else the batch size.
    #[must_use]
    pub fn return_n_logits(&self) -> i64 {
        if self.is_prefill() {
            1
        } else {
            i64::try_from(self.batch_size()).expect("batch size fits in i64")
        }
    }

    /// One request's token rows, its `row_offsets` range.
    ///
    /// # Panics
    /// If the batch has no offset for the request.
    fn request_rows(&self, i: usize) -> (usize, usize) {
        let offset = |at: usize| {
            let offset = self.row_offsets.get(at).copied();
            usize::try_from(offset.expect("the scheduler offsets every request's rows"))
                .expect("row offset fits usize")
        };
        (offset(i), offset(i + 1))
    }

    /// Each replica's request range, or the whole batch's without data
    /// parallelism.
    fn frames(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let splits = &self.data_parallel_splits;
        let whole = splits.is_empty().then(|| 0..self.sequences.len());
        whole
            .into_iter()
            .chain(splits.windows(2).map(|w| w[0]..w[1]))
    }

    /// Appends one frame's rows, each request's last `count`, in the frame's
    /// local row space.
    fn push_frame_rows(&self, rows: &mut Vec<i32>, frame: &std::ops::Range<usize>, count: usize) {
        if frame.is_empty() {
            return;
        }
        let base = self.request_rows(frame.start).0;
        for (first, end) in frame.clone().map(|i| self.request_rows(i)) {
            // A request shorter than the width repeats its own last row, not
            // the previous request's.
            let at = |back: usize| end.checked_sub(back).filter(|&at| at >= first);
            rows.extend((1..=count).rev().map(|back| {
                i32::try_from(at(back).unwrap_or(end - 1) - base).expect("row index fits i32")
            }));
        }
    }

    /// Fills `rows` with the forward's `logit_rows` input for `kind`: each
    /// request's last row, or its last `count` rows, in each replica frame's
    /// local row space, every frame padded to the widest by repeating its
    /// last index, `-1` when it is empty. Refilling the caller's buffer lets
    /// a step reuse one allocation.
    fn logit_rows_into(&self, kind: StagedRows, count: usize, rows: &mut Vec<i32>) {
        let count = match kind {
            StagedRows::Last => 1,
            StagedRows::Verify => count,
        };
        rows.clear();
        let width = (self.frames())
            .map(|frame| frame.len() * count)
            .max()
            .unwrap_or(0);
        for frame in self.frames() {
            let start = rows.len();
            self.push_frame_rows(rows, &frame, count);
            let fill = rows[start..].last().copied().unwrap_or(-1);
            rows.resize(start + width, fill);
        }
    }

    /// True iff every request feeds one token row. Every request feeds at
    /// least one, so the offsets' span alone says so.
    fn one_row_per_request(&self) -> bool {
        let offset = |at: usize| self.row_offsets.get(at).copied();
        let span = offset(self.batch_size()).zip(offset(0));
        span.and_then(|(end, start)| end.checked_sub(start))
            .and_then(|rows| usize::try_from(rows).ok())
            == Some(self.batch_size())
    }

    /// True iff every sequence in the batch is prefilling and the batch
    /// is non-empty. Single-pass with early exit, unlike
    /// [`Self::batch_type`].
    #[must_use]
    pub fn is_prefill(&self) -> bool {
        if self.sequences.is_empty() {
            return false;
        }
        self.sequences.iter().all(|s| s.is_prefilling)
    }

    /// True iff no sequence is prefilling. Empty batch or all-decode —
    /// matches `batch_type() == BatchType::DecodeOnly`.
    #[must_use]
    pub fn is_decode(&self) -> bool {
        self.sequences.iter().all(|s| !s.is_prefilling)
    }

    /// True iff a decode row feeds more than one token: the uncomputed tail of
    /// a block-diffusion canvas.
    #[must_use]
    pub fn has_widened_decode_row(&self) -> bool {
        self.sequences
            .iter()
            .any(|s| !s.is_prefilling && s.active_tokens.len() > 1)
    }

    /// True iff every row feeds exactly one decode token: the shape the
    /// captured decode graphs and the fused speculative graph are recorded at.
    #[must_use]
    pub fn is_width_one_decode(&self) -> bool {
        self.sequences
            .iter()
            .all(|s| !s.is_prefilling && s.active_tokens.len() == 1)
    }

    /// Where the overlap feed writes each previous-step row's sampled token in
    /// this batch's flat token input: for `rows[i]`, this batch's row of
    /// previous row `i`, that row's `row_offsets` entry, or `tokens.len()`
    /// (the skip sentinel) for a row this batch does not carry.
    ///
    /// A token offset, not a row index: the two agree only while every row
    /// ahead feeds one token, and a prompt chunk shifts every row after it.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn token_offsets(&self, rows: &[i64]) -> Vec<i64> {
        let skip = self.tokens.len() as i64;
        rows.iter()
            .map(|&row| {
                usize::try_from(row)
                    .ok()
                    .filter(|&row| row < self.sequences.len())
                    .map_or(skip, |row| {
                        debug_assert!(
                            !self.sequences[row].is_prefilling,
                            "the row map landed a launched step's bonus token on a \
                             prefilling row, which would overwrite its prompt chunk"
                        );
                        i64::from(self.row_offsets[row])
                    })
            })
            .collect()
    }

    /// True iff the batch contains both prefilling and decode sequences.
    #[must_use]
    pub fn is_mixed(&self) -> bool {
        let mut has_prefill_seq = false;
        let mut has_decode_seq = false;
        for seq in &self.sequences {
            if seq.is_prefilling {
                has_prefill_seq = true;
            } else {
                has_decode_seq = true;
            }
            if has_prefill_seq && has_decode_seq {
                return true;
            }
        }
        false
    }

    /// True iff at least one sequence is prefilling.
    #[must_use]
    pub fn has_prefill(&self) -> bool {
        self.sequences.iter().any(|s| s.is_prefilling)
    }

    /// True iff a request this batch runs is also one `other` runs.
    #[must_use]
    pub fn shares_a_row_with(&self, other: &ReadyBatch) -> bool {
        (self.sequences.iter()).any(|s| other.sequences.iter().any(|o| o.id == s.id))
    }

    /// [`Self::shares_a_row_with`], less the prompt rows that continue
    /// `other`'s chunk of the same prompt: such a row reads only the KV that
    /// chunk writes, which a forward launched behind it on the same stream
    /// sees, and nothing that step samples.
    #[must_use]
    pub fn shares_a_fed_row_with(&self, other: &ReadyBatch) -> bool {
        (self.sequences.iter()).any(|s| {
            other.sequences.iter().any(|o| {
                o.id == s.id
                    && !(s.is_prefilling
                        && o.is_prefilling
                        && s.cached_token_count == o.cached_token_count + o.active_tokens.len())
            })
        })
    }

    /// Total active tokens processed by this forward step across all
    /// sequences: the prompt-chunk tokens for prefill rows, and for decode rows
    /// the whole uncached tail — one resumed token ordinarily, but a widened
    /// row feeds every token it never ran. This is the
    /// "input token" view of the batch's work, used for the
    /// `max.batch.input_tokens` metric, so that metric counts tokens fed rather
    /// than rows decoded.
    #[must_use]
    pub fn input_token_count(&self) -> usize {
        self.sequences.iter().map(|s| s.active_tokens.len()).sum()
    }

    /// Accumulated KV-cache context already resident for the batch's
    /// sequences (tokens cached before this step): the KV-footprint view,
    /// used for the `max.batch.context_tokens` metric.
    #[must_use]
    pub fn context_token_count(&self) -> usize {
        self.sequences.iter().map(|s| s.cached_token_count).sum()
    }

    /// Active tokens belonging to prefilling sequences only — the prompt
    /// work in this (possibly mixed) batch. Drives `max.batch.prompt_throughput`.
    #[must_use]
    pub fn prefill_token_count(&self) -> usize {
        self.sequences
            .iter()
            .filter(|s| s.is_prefilling)
            .map(|s| s.active_tokens.len())
            .sum()
    }

    /// Decode tokens scheduled by this batch: one per decode (non-prefilling)
    /// row, plus whatever a widened row's tail adds. Drives
    /// `max.batch.generation_throughput`. Speculative decode may *sample* more
    /// per row; this counts scheduled work, the batch's view before execution.
    #[must_use]
    pub fn decode_token_count(&self) -> usize {
        self.sequences
            .iter()
            .filter(|s| !s.is_prefilling)
            .map(|s| s.active_tokens.len().max(1))
            .sum()
    }

    /// Fills [`Self::decoder_position_ids`] with this step's `[3,
    /// tokens.len()]` M-RoPE positions, one column per active token in row
    /// order (matching `tokens`). Mirrors MAX's
    /// `Qwen3_5BatchProcessor._decoder_position_ids`: a row's token at
    /// logical index `i = cached_token_count + j` takes the request's
    /// precomputed prompt position when `i` is inside the prompt, and the
    /// flat continuation `i + rope_delta` past it — for a text-only row
    /// (`mrope` `None`) that is exactly `cached + j`.
    ///
    /// Callers invoke this only for a decoder whose graph declares the input;
    /// other models' batches keep the field empty.
    pub fn fill_decoder_position_ids(&mut self) {
        let n_tokens: usize = self.sequences.iter().map(|s| s.active_tokens.len()).sum();
        self.decoder_position_ids.clear();
        self.decoder_position_ids.reserve(MROPE_AXES * n_tokens);
        for axis in 0..MROPE_AXES {
            for seq in &self.sequences {
                let start = seq.cached_token_count;
                for j in 0..seq.active_tokens.len() {
                    self.decoder_position_ids.push(position_at(
                        seq.mrope.as_ref(),
                        axis,
                        start + j,
                    ));
                }
            }
        }
    }

    /// Attach per-row draft tokens for a speculative step. Validates the
    /// shape is `[batch_size, k]` before storing. `k == 0` is allowed;
    /// in MAX's fused graph this maps to the `[B, 0]` prefill-shape
    /// convention, while in the scheduler's spec path (which is decode-only)
    /// it represents a degenerate one-token decode with no draft candidates.
    pub fn set_spec_draft_tokens(
        &mut self,
        tokens: SmallVec<[SmallVec<[i64; 4]>; 32]>,
        k: usize,
    ) -> Result<(), SpecDraftShapeError> {
        // A rejected shape must not leave drafts or scores behind: the caller's
        // fallback would run a batch against a mismatched pair.
        self.spec_draft_tokens = None;
        self.spec_per_row = None;
        self.spec_placeholder_rows.clear();
        let batch_size = self.batch_size();
        if tokens.len() != batch_size {
            return Err(SpecDraftShapeError::BatchSizeMismatch {
                expected: batch_size,
                got: tokens.len(),
            });
        }
        for (i, row) in tokens.iter().enumerate() {
            if row.len() != k {
                return Err(SpecDraftShapeError::KMismatch {
                    row: i,
                    expected_k: k,
                    got: row.len(),
                });
            }
        }
        self.spec_draft_tokens = Some(tokens);
        Ok(())
    }

    /// Attach the per-row verify data of a step whose graph picks each row's
    /// verified prefix on the device. The score rows must match the batch
    /// size and the draft rows' length, so the graph ranks the same
    /// proposals it binds.
    pub fn set_spec_per_row_verify(
        &mut self,
        scores: DraftScoreRows,
        k: usize,
        coeffs: SmallVec<[f32; 8]>,
    ) -> Result<(), SpecDraftShapeError> {
        // The drafts' own rule: a rejected shape must not leave an earlier
        // carrier behind.
        self.spec_per_row = None;
        let batch_size = self.batch_size();
        if scores.len() != batch_size {
            return Err(SpecDraftShapeError::BatchSizeMismatch {
                expected: batch_size,
                got: scores.len(),
            });
        }
        for (i, row) in scores.iter().enumerate() {
            if row.len() != k {
                return Err(SpecDraftShapeError::KMismatch {
                    row: i,
                    expected_k: k,
                    got: row.len(),
                });
            }
        }
        self.spec_per_row = Some(Box::new(SpecPerRowVerify {
            draft_scores: scores,
            score_coeffs: coeffs,
        }));
        Ok(())
    }
}

/// Result of one executor step: the batch that was executed plus the
/// tokens sampled for each sequence.
#[derive(Clone, Debug, Default)]
pub struct ExecutionResult {
    pub batch: ReadyBatch,
    /// Request-local failures after the executor has retired their device
    /// work. The scheduler fails these rows with the given error and releases
    /// their resources instead of publishing their sampled tokens.
    pub request_errors: Vec<(RequestId, crate::async_token_stream::StreamError)>,
    /// `sampled_tokens[i]` corresponds to `batch.sequences[i]`
    /// positionally. Each inner vector contains one or more tokens
    /// (multiple for speculative decoding; exactly one for standard
    /// decode), or none for a row of a label-scoring step, which samples
    /// no token.
    pub sampled_tokens: SmallVec<[SmallVec<[SampledToken; 4]>; 32]>,
    /// Per-row next-round draft tokens produced by a speculative step
    /// (shape `[batch_size, k]`), for the scheduler to store into
    /// `SpecState` for the next step. `None` for normal (non-speculative)
    /// decode.
    pub spec_next_draft_tokens: Option<SmallVec<[SmallVec<[i64; 4]>; 32]>>,
    /// Per-row confidence scores for the next round's drafts, row-aligned
    /// with `spec_next_draft_tokens`: a score-emitting speculative
    /// step's drafter output, for the scheduler to store beside the
    /// drafts. `None` when the graph emits no scores and on normal
    /// (non-speculative) decode. Boxed: the rows are over a kilobyte and
    /// the result moves by value through the retire chain.
    pub spec_next_draft_scores: Option<Box<DraftScoreRows>>,
    /// The per-row verified lengths a `per_row_verify` step's graph chose
    /// on the device, one per row. `None` when the boot's export returns
    /// no lengths and on normal (non-speculative) decode.
    pub spec_verify_lengths: Option<SmallVec<[u32; 32]>>,
    /// The live device timing of a captured verify step the feed resolved
    /// by polling: the previous step's on the synchronous routes, this
    /// step's own on the overlap routes; `None` when the feed is unarmed,
    /// the step was not a captured decode verify step, or the timed
    /// pair's events had not fired at the poll.
    pub step_timing: Option<crate::verify_cost::StepTiming>,
}

/// Why no path serves an `all` head.
pub const UNSERVED_ALL_ROWS: &str =
    "every logit row (echo), which needs each request's last-row slice";

/// The row kinds Mach stages a `logit_rows` input for. `all` is no member:
/// its head returns every row, which no path serves, so the conversion
/// refuses it where the plan is built and the staging path cannot meet it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StagedRows {
    Last,
    Verify,
}

impl TryFrom<LogitRows> for StagedRows {
    type Error = &'static str;

    fn try_from(kind: LogitRows) -> Result<Self, Self::Error> {
        match kind {
            LogitRows::Last => Ok(Self::Last),
            LogitRows::Verify => Ok(Self::Verify),
            LogitRows::All => Err(UNSERVED_ALL_ROWS),
        }
    }
}

/// The forward's `logit_rows` input, kept across steps. While every request
/// feeds one row, the rows depend only on the batch size and the replica
/// splits, so a decode step that keeps both reuses the last step's rows.
#[derive(Debug, Default)]
pub struct LogitRowsBuffer {
    rows: Vec<i32>,
    /// Whether `rows` holds one row per request for `batch_size` requests
    /// split at `splits`.
    one_row: bool,
    batch_size: usize,
    splits: SmallVec<[usize; 3]>,
}

impl LogitRowsBuffer {
    /// An empty buffer that holds `rows` indices without reallocating.
    #[must_use]
    pub fn with_capacity(rows: usize) -> Self {
        Self {
            rows: Vec::with_capacity(rows),
            ..Self::default()
        }
    }

    /// `batch`'s rows for `kind`, as [`ReadyBatch::logit_rows_into`] builds
    /// them, rebuilt only when they can differ from the last step's.
    pub fn fill(&mut self, batch: &ReadyBatch, kind: StagedRows, count: usize) -> &[i32] {
        let one_row = (kind == StagedRows::Last || count == 1) && batch.one_row_per_request();
        let unchanged = one_row
            && self.one_row
            && self.batch_size == batch.batch_size()
            && self.splits == batch.data_parallel_splits;
        if !unchanged {
            batch.logit_rows_into(kind, count, &mut self.rows);
            self.one_row = one_row;
            self.batch_size = batch.batch_size();
            self.splits.clear();
            self.splits.extend_from_slice(&batch.data_parallel_splits);
        }
        &self.rows
    }

    /// The indices the buffer holds without reallocating.
    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.rows.capacity()
    }
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;
    use crate::request::RequestId;

    impl ReadyBatch {
        /// [`Self::logit_rows_into`] in a fresh buffer.
        fn logit_rows(&self, kind: StagedRows, count: usize) -> Vec<i32> {
            let mut rows = Vec::new();
            self.logit_rows_into(kind, count, &mut rows);
            rows
        }
    }

    /// `ReadyBatch` is moved by value through every construct and a debug
    /// build keeps a copy per `Option`/`Result` wrapper, so its size bounds a
    /// caller's stack frame.
    #[test]
    fn ready_batch_stays_small_enough_to_move_by_value() {
        let size = std::mem::size_of::<ReadyBatch>();
        assert!(size <= 33 * 1024, "ReadyBatch is {size} bytes");
    }

    #[test]
    fn default_sequence_has_unknown_engram_predecessors() {
        let seq = SequenceInfo::default();
        assert_eq!(seq.lookback, [-1; 3]);
        assert_eq!(seq.lookback_dead, [0; 3]);
    }

    #[test]
    fn widest_replica_row_count_reads_the_splits() {
        let mut batch = batch_of(4);
        batch.data_parallel_splits = smallvec![0, 0, 3, 4];
        assert_eq!(batch.widest_replica_row_count(), 3);
        batch.data_parallel_splits.clear();
        assert_eq!(batch.widest_replica_row_count(), 4);
    }

    fn make_seq(id: u64) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            active_tokens: smallvec![1],
            cached_token_count: 0,
            page_ids: smallvec![],
            is_prefilling: false,
            token_mask: None,
            images: smallvec![],
            ..Default::default()
        }
    }

    fn batch_of(n: usize) -> ReadyBatch {
        let mut b = ReadyBatch::default();
        for i in 0..n {
            b.sequences.push(make_seq(i as u64 + 1));
        }
        b
    }

    /// In a mixed batch a prompt chunk ahead of a continuing row moves where
    /// the feed writes that row's token; a row of the previous step this
    /// batch does not carry gets the skip sentinel.
    #[test]
    fn token_offsets_follow_a_prompt_chunk_ahead() {
        let mut prompt = make_seq(3);
        prompt.is_prefilling = true;
        prompt.active_tokens = smallvec![7, 8, 9];
        let mut batch = ReadyBatch::default();
        batch.sequences.push(prompt);
        batch.sequences.push(make_seq(2));
        batch.tokens = smallvec![7, 8, 9, 1];
        batch.row_offsets = smallvec![0, 3, 4];
        assert!(batch.is_mixed());
        assert_eq!(batch.token_offsets(&[-1, 1]), [4, 3]);
    }

    /// A prompt's next chunk launched behind its chunk in flight is not fed
    /// that step's token and is no fed row; a prompt restarting from scratch
    /// beside its old chunk still shares a row.
    #[test]
    fn a_prompts_next_chunk_is_not_a_fed_row() {
        let chunk = |cached: usize| {
            let mut seq = make_seq(5);
            seq.is_prefilling = true;
            seq.cached_token_count = cached;
            seq.active_tokens = smallvec![1, 2, 3, 4];
            seq
        };
        let mut prev = batch_of(1);
        prev.sequences.push(chunk(0));
        let mut next = ReadyBatch::default();
        next.sequences.push(chunk(4));
        next.sequences.push(make_seq(1));
        next.tokens = smallvec![1, 2, 3, 4, 9];
        next.row_offsets = smallvec![0, 4, 5];
        assert!(next.shares_a_row_with(&prev));
        assert!(next.shares_a_fed_row_with(&prev), "the decode row is fed");
        next.sequences.pop();
        next.tokens.truncate(4);
        next.row_offsets.truncate(2);
        assert!(!next.shares_a_fed_row_with(&prev));
        let mut restart = ReadyBatch::default();
        restart.sequences.push(chunk(0));
        assert!(restart.shares_a_fed_row_with(&prev));
    }

    /// `0` is the reserved "unassigned" sentinel; a `ReadyBatch` that was
    /// never minted a real id by
    /// the scheduler must read as `0`, not some other default.
    #[test]
    fn default_batch_id_is_unassigned_sentinel() {
        assert_eq!(ReadyBatch::default().batch_id, 0);
    }

    /// Build a sequence with an explicit active-token count, cached context,
    /// and prefill/decode role — the inputs the batch token-count helpers read.
    fn seq_with(id: u64, active: usize, cached: usize, prefilling: bool) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            active_tokens: (0..i64::try_from(active).expect("token count fits i64")).collect(),
            cached_token_count: cached,
            page_ids: smallvec![],
            is_prefilling: prefilling,
            token_mask: None,
            images: smallvec![],
            ..Default::default()
        }
    }

    #[test]
    fn token_counts_split_prefill_and_decode() {
        let mut b = ReadyBatch::default();
        // Two prefill rows (100 + 50 prompt tokens, no prior context) and one
        // decode row (1 active token resuming after 200 cached tokens).
        b.sequences.push(seq_with(1, 100, 0, true));
        b.sequences.push(seq_with(2, 50, 0, true));
        b.sequences.push(seq_with(3, 1, 200, false));

        assert_eq!(b.input_token_count(), 151, "all active tokens");
        assert_eq!(b.prefill_token_count(), 150, "prefill rows only");
        assert_eq!(b.context_token_count(), 200, "summed cached context");
        assert_eq!(b.decode_token_count(), 1, "one decode row");
    }

    #[test]
    fn a_widened_decode_row_counts_every_token_it_feeds() {
        let mut b = ReadyBatch::default();
        b.sequences.push(seq_with(1, 4, 10, false));
        b.sequences.push(seq_with(2, 1, 20, false));

        assert_eq!(b.decode_token_count(), 5, "the widened row feeds four");
    }

    #[test]
    fn token_counts_of_empty_batch_are_zero() {
        let b = ReadyBatch::default();
        assert_eq!(b.input_token_count(), 0);
        assert_eq!(b.prefill_token_count(), 0);
        assert_eq!(b.context_token_count(), 0);
        assert_eq!(b.decode_token_count(), 0);
    }

    #[test]
    fn default_has_no_draft_tokens() {
        let b = ReadyBatch::default();
        assert!(b.spec_draft_tokens.is_none());
    }

    /// A default batch carries no vision inputs, and its sequences no images.
    #[test]
    fn default_batch_has_no_vision() {
        let b = ReadyBatch::default();
        assert!(
            b.vision.is_none(),
            "text-only batch carries no vision inputs"
        );
        let seq = make_seq(1);
        assert!(
            seq.images.is_empty(),
            "text-only sequence carries no images"
        );
    }

    /// `VisionBatchInputs::default()` is the empty (all-zero-length) shape, so
    /// `..Default::default()` construction and the None→empty executor path
    /// agree on what "no rows" means.
    #[test]
    fn vision_batch_inputs_default_is_empty() {
        let v = VisionBatchInputs::default();
        assert!(v.embeddings.is_empty());
        assert_eq!(v.rows, 0);
        assert_eq!(v.hidden, 0);
        assert!(v.image_token_indices.is_empty());
    }

    #[test]
    fn set_correct_shape_stores_tokens() {
        let mut b = batch_of(3);
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            smallvec![smallvec![10, 11], smallvec![20, 21], smallvec![30, 31]];
        assert!(b.set_spec_draft_tokens(tokens.clone(), 2).is_ok());
        assert_eq!(b.spec_draft_tokens, Some(tokens));
    }

    #[test]
    fn batch_size_mismatch_is_rejected() {
        let mut b = batch_of(2);
        // Supply 3 rows for a batch of 2.
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            smallvec![smallvec![1], smallvec![2], smallvec![3]];
        let err = b.set_spec_draft_tokens(tokens, 1).unwrap_err();
        assert_eq!(
            err,
            SpecDraftShapeError::BatchSizeMismatch {
                expected: 2,
                got: 3
            }
        );
    }

    #[test]
    fn k_mismatch_in_row_is_rejected() {
        let mut b = batch_of(2);
        // Row 1 has 1 token instead of the declared k=2.
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            smallvec![smallvec![10, 11], smallvec![20]];
        let err = b.set_spec_draft_tokens(tokens, 2).unwrap_err();
        assert_eq!(
            err,
            SpecDraftShapeError::KMismatch {
                row: 1,
                expected_k: 2,
                got: 1,
            }
        );
    }

    /// A rejected set clears whatever was stored: the scheduler's shape-error
    /// path abandons the spec attempt and must not dispatch the batch against
    /// a carrier sized for an earlier, wider one.
    #[test]
    fn a_rejected_shape_clears_the_previous_carrier() {
        let mut b = batch_of(2);
        let wide: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![smallvec![1, 2], smallvec![3, 4]];
        b.set_spec_draft_tokens(wide, 2).expect("valid shape");

        let bad: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![smallvec![5]];
        assert!(b.set_spec_draft_tokens(bad, 1).is_err());
        assert_eq!(b.spec_draft_tokens, None, "the stale carrier must be gone");
    }

    #[test]
    fn k_zero_empty_batch_is_ok() {
        let mut b = batch_of(0);
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![];
        assert!(b.set_spec_draft_tokens(tokens, 0).is_ok());
    }

    /// Score rows for `rows` rows of `k` scores, distinct per row and
    /// position so a wrong row or stride fails on values.
    fn score_rows(rows: usize, k: usize) -> SmallVec<[SmallVec<[f32; 4]>; 32]> {
        (0..rows)
            .map(|row| {
                (0..k)
                    .map(|pos| f32::from(u16::try_from(row * 10 + pos).expect("score fits")) * 0.5)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn set_spec_per_row_verify_stores_matching_shape() {
        let mut b = batch_of(3);
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![
            smallvec![10, 11, 12],
            smallvec![20, 21, 22],
            smallvec![30, 31, 32]
        ];
        b.set_spec_draft_tokens(tokens, 3).expect("drafts");
        let scores = score_rows(3, 3);
        let coeffs: SmallVec<[f32; 8]> = smallvec![0.25, 0.5, 0.75, 1.0];
        assert!(
            b.set_spec_per_row_verify(scores.clone(), 3, coeffs.clone())
                .is_ok()
        );
        assert_eq!(
            b.spec_per_row,
            Some(Box::new(SpecPerRowVerify {
                draft_scores: scores,
                score_coeffs: coeffs,
            }))
        );
    }

    #[test]
    fn set_spec_per_row_verify_rejects_wrong_row_count() {
        let mut b = batch_of(3);
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            smallvec![smallvec![10, 11], smallvec![20, 21], smallvec![30, 31]];
        b.set_spec_draft_tokens(tokens, 2).expect("drafts");
        let err = b
            .set_spec_per_row_verify(score_rows(2, 2), 2, smallvec![0.5; 3])
            .unwrap_err();
        assert_eq!(
            err,
            SpecDraftShapeError::BatchSizeMismatch {
                expected: 3,
                got: 2
            }
        );
        assert_eq!(b.spec_per_row, None, "a rejected shape stores nothing");
    }

    #[test]
    fn set_spec_per_row_verify_rejects_wrong_row_length() {
        let mut b = batch_of(2);
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            smallvec![smallvec![1, 2], smallvec![3, 4]];
        b.set_spec_draft_tokens(tokens, 2).expect("drafts");
        let err = b
            .set_spec_per_row_verify(score_rows(2, 1), 2, smallvec![0.5; 3])
            .unwrap_err();
        assert_eq!(
            err,
            SpecDraftShapeError::KMismatch {
                row: 0,
                expected_k: 2,
                got: 1
            }
        );
        assert_eq!(b.spec_per_row, None, "a rejected shape stores nothing");
    }

    /// The caller's `k` is the authority, not the stored drafts' first row:
    /// a batch with no drafts yet still accepts score rows of the width the
    /// caller names.
    #[test]
    fn set_spec_per_row_verify_takes_k_from_the_caller() {
        let mut b = batch_of(2);
        b.set_spec_per_row_verify(score_rows(2, 2), 2, smallvec![0.5; 3])
            .expect("the caller's k admits the rows with no drafts stored");
        assert!(b.spec_per_row.is_some());
    }

    /// A rejected set clears an earlier carrier, the drafts' own rule: the
    /// fallback path must not run a batch against scores sized for a
    /// different step.
    #[test]
    fn a_rejected_per_row_shape_clears_the_previous_carrier() {
        let mut b = batch_of(2);
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            smallvec![smallvec![1, 2], smallvec![3, 4]];
        b.set_spec_draft_tokens(tokens, 2).expect("drafts");
        b.set_spec_per_row_verify(score_rows(2, 2), 2, smallvec![0.5; 3])
            .expect("valid shape");
        assert!(
            b.set_spec_per_row_verify(score_rows(2, 1), 2, smallvec![0.5; 3])
                .is_err()
        );
        assert_eq!(b.spec_per_row, None, "the stale carrier must be gone");
    }

    /// A default batch carries no carrier; new drafts — accepted or rejected —
    /// drop the scores of the step they replace.
    #[test]
    fn a_new_draft_set_clears_the_carrier() {
        assert!(ReadyBatch::default().spec_per_row.is_none());
        let mut b = batch_of(2);
        let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            smallvec![smallvec![1, 2], smallvec![3, 4]];
        b.set_spec_draft_tokens(tokens, 2).expect("drafts");
        b.set_spec_per_row_verify(score_rows(2, 2), 2, smallvec![0.5; 3])
            .expect("valid shape");

        // A rejected draft shape clears the carrier with the drafts.
        let bad: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![smallvec![5]];
        assert!(b.set_spec_draft_tokens(bad, 1).is_err());
        assert_eq!(b.spec_draft_tokens, None);
        assert_eq!(b.spec_per_row, None, "the scores went with the drafts");

        // An accepted new draft set clears it too: the old scores are sized
        // for the previous step.
        b.set_spec_draft_tokens(smallvec![smallvec![1, 2], smallvec![3, 4]], 2)
            .expect("drafts");
        b.set_spec_per_row_verify(score_rows(2, 2), 2, smallvec![0.5; 3])
            .expect("valid shape");
        b.set_spec_draft_tokens(smallvec![smallvec![7, 8], smallvec![9, 0]], 2)
            .expect("new drafts");
        assert_eq!(b.spec_per_row, None, "new drafts drop the old scores");
    }

    /// A default batch carries no position tensor — models without the
    /// M-RoPE input never see the field populated.
    #[test]
    fn default_batch_has_no_decoder_position_ids() {
        assert!(ReadyBatch::default().decoder_position_ids.is_empty());
    }

    /// Text-only rows produce flat positions equal to `cached_token_count +
    /// local index` on all three axes.
    #[test]
    fn text_only_positions_are_flat_from_cached_count() {
        let mut b = ReadyBatch::default();
        b.sequences.push(seq_with(1, 3, 10, true)); // prefill chunk at 10
        b.sequences.push(seq_with(2, 1, 7, false)); // decode row at 7
        b.fill_decoder_position_ids();
        // Row-major [3, 4]: each axis row is [10, 11, 12, 7].
        assert_eq!(
            b.decoder_position_ids,
            vec![10, 11, 12, 7, 10, 11, 12, 7, 10, 11, 12, 7],
        );
    }

    /// LAST and VERIFY rows (a short request repeats its own last row), one
    /// padded frame per replica in the frame's local row space.
    #[test]
    fn logit_rows_match_the_host_builders_rows() {
        let batch = |lens: &[usize], offsets: &[u32], splits: &[usize]| {
            let mut b = ReadyBatch::default();
            for (id, len) in lens.iter().enumerate() {
                b.sequences.push(seq_with(id as u64 + 1, *len, 0, true));
            }
            b.row_offsets = offsets.iter().copied().collect();
            b.data_parallel_splits = splits.iter().copied().collect();
            b
        };
        let b = batch(&[1, 2, 1], &[0, 1, 3, 4], &[0, 1, 3]);
        assert_eq!(b.logit_rows(StagedRows::Last, 1), [0, 0, 1, 2]);
        let mut b = batch(&[2, 3, 1], &[0, 2, 5, 6], &[0, 1, 3]);
        assert_eq!(b.logit_rows(StagedRows::Last, 1), [1, 1, 2, 3]);
        assert_eq!(
            b.logit_rows(StagedRows::Verify, 2),
            [0, 1, 1, 1, 1, 2, 3, 3]
        );
        b.data_parallel_splits.clear();
        assert_eq!(b.logit_rows(StagedRows::Last, 1), [1, 4, 5]);
        assert_eq!(b.logit_rows(StagedRows::Verify, 2), [0, 1, 3, 4, 5, 5]);
        assert_eq!(
            b.logit_rows(StagedRows::Verify, 3),
            [1, 0, 1, 2, 3, 4, 5, 5, 5]
        );
        // A later short request repeats its own last row, not the previous
        // request's.
        let b = batch(&[3, 1], &[0, 3, 4], &[]);
        assert_eq!(b.logit_rows(StagedRows::Verify, 2), [1, 2, 3, 3]);
    }

    /// An empty replica's frame pads with `-1` placeholders, which the graph
    /// drops before it gathers.
    #[test]
    fn logit_rows_pad_an_empty_replica_frame_with_placeholders() {
        let mut b = ReadyBatch::default();
        b.sequences.push(seq_with(1, 2, 0, true));
        b.row_offsets = smallvec![0, 2];
        b.data_parallel_splits = smallvec![0, 0, 1];
        assert_eq!(b.logit_rows(StagedRows::Last, 1), [-1, 1]);
        assert_eq!(b.logit_rows(StagedRows::Verify, 2), [-1, -1, 0, 1]);
    }

    /// While every request feeds one row, a step with the last step's batch
    /// size and splits reuses its rows; any other step rebuilds them.
    #[test]
    fn the_row_buffer_rebuilds_only_rows_a_step_can_change() {
        let batch = |lens: &[u32], splits: &[usize]| {
            let mut b = ReadyBatch::default();
            b.row_offsets.push(0);
            for (id, len) in lens.iter().enumerate() {
                b.sequences
                    .push(seq_with(id as u64 + 1, *len as usize, 0, false));
                b.row_offsets.push(b.row_offsets[id] + len);
            }
            b.data_parallel_splits = splits.iter().copied().collect();
            b
        };
        let mut buffer = LogitRowsBuffer::default();
        let decode = batch(&[1, 1, 1], &[0, 1, 3]);
        assert_eq!(buffer.fill(&decode, StagedRows::Last, 1), [0, 0, 0, 1]);
        buffer.rows[0] = 9;
        assert_eq!(buffer.fill(&decode, StagedRows::Last, 1), [9, 0, 0, 1]);
        assert_eq!(
            buffer.fill(&decode, StagedRows::Verify, 2),
            [0, 0, 0, 0, 0, 0, 1, 1]
        );
        let moved = batch(&[1, 1, 1], &[0, 2, 3]);
        assert_eq!(buffer.fill(&moved, StagedRows::Last, 1), [0, 1, 0, 0]);
        assert_eq!(
            buffer.fill(&batch(&[1, 1], &[]), StagedRows::Last, 1),
            [0, 1]
        );
        assert_eq!(
            buffer.fill(&batch(&[2, 1], &[]), StagedRows::Last, 1),
            [1, 2]
        );
        assert_eq!(
            buffer.fill(&batch(&[1, 1], &[]), StagedRows::Last, 1),
            [0, 1]
        );
    }

    /// A vision row slices its precomputed prompt positions by
    /// `cached_token_count` (chunked prefill), and a decode row past the
    /// prompt continues flat at `index + rope_delta`.
    #[test]
    fn vision_positions_slice_prefill_and_continue_decode_with_delta() {
        use crate::mrope::{PlacedRun, RunPositions, compute_mrope_positions};
        // Prompt: 1 text token, 2x2 merged grid (4 placeholders), 1 text
        // token. Grid occupies positions 1 (h: 1,1,2,2; w: 1,2,1,2); tail
        // text at 3; delta = 3 + 1 - 6 = -2.
        let mrope = Arc::new(
            compute_mrope_positions(
                6,
                &[PlacedRun {
                    start: 1,
                    positions: RunPositions::grid(2, 2),
                }],
            )
            .unwrap(),
        );

        // Chunked prefill: second chunk covers prompt indices [2, 6).
        let mut b = ReadyBatch::default();
        let mut seq = seq_with(1, 4, 2, true);
        seq.mrope = Some(Arc::clone(&mrope));
        b.sequences.push(seq);
        b.fill_decoder_position_ids();
        assert_eq!(
            b.decoder_position_ids,
            vec![
                1, 1, 1, 3, // temporal: grid constant 1, tail text 3
                1, 2, 2, 3, // height rows
                2, 1, 2, 3, // width columns
            ],
        );

        // Decode continuation: the token at logical index 7 (prompt 6 + one
        // generated already cached) sits at 7 + (-2) = 5 on every axis.
        let mut b = ReadyBatch::default();
        let mut seq = seq_with(1, 1, 7, false);
        seq.mrope = Some(mrope);
        b.sequences.push(seq);
        b.fill_decoder_position_ids();
        assert_eq!(b.decoder_position_ids, vec![5, 5, 5]);
    }
}
