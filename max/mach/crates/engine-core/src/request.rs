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
//! Mutable per-request state owned by the scheduler.
//!
//! [`Request`] is the engine's owned copy of a client generation call, and
//! [`RequestId`] the handle every other subsystem refers to it by.

use std::{
    borrow::Cow,
    ops::Range,
    sync::Arc,
    time::{Duration, Instant},
};

use engine_telemetry::timing::RequestTracker;
use page_hash::{MediaHashSpan, PageKey};
use sha2::{Digest, Sha256};
use smallvec::SmallVec;

use crate::{
    async_token_stream::AsyncTokenStream, config::SamplerConfig, disagg::Disaggregation,
    label_scoring::LabelScoring, ready_batch::LOOKBACK_DEPTH,
};

/// Opaque request identifier. Mirrors C++ `using RequestID = uint64_t`,
/// but as a newtype so that an arbitrary `u64` cannot be silently
/// confused with a request ID.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(pub u64);

/// Eviction priority a request's pages get when nothing is specified —
/// every page at this value reproduces plain LRU eviction (matches
/// TRT-LLM's default retention priority).
pub const DEFAULT_KV_PRIORITY: u8 = 35;

/// Per-request KV retention policy: how strongly the request's pages
/// resist prefix-cache eviction after the request finishes, with
/// optional time decay. All-default preserves plain LRU exactly.
///
/// Priorities are `0..=100`: 0 evicts first, 100 last. The split lets
/// a shared system prompt stay hot ("pin at 90 for 5 minutes") while
/// the request's generated tail decays normally — no separate unpin
/// call, mirroring TRT-LLM's `KvCacheRetentionConfig`.
///
/// The sliding-window band ranking may
/// only lower a page, never raise one: a slot priced ABOVE the default is
/// exempt from it, a slot priced below is not. Each priority is read for its
/// own slots, so pinning the prompt does not exempt decode pages.
///
/// No request surface sets a policy today -- every page is at the default,
/// which is plain LRU plus that ranking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KVRetention {
    /// Eviction priority for the request's prompt pages.
    pub prompt_priority: u8,
    /// How long `prompt_priority` holds after the pages are freed;
    /// on expiry they demote to [`DEFAULT_KV_PRIORITY`]. `None` means
    /// the priority never decays.
    pub prompt_ttl: Option<Duration>,
    /// Eviction priority for generated-token pages.
    pub decode_priority: u8,
}

impl Default for KVRetention {
    fn default() -> Self {
        Self {
            prompt_priority: DEFAULT_KV_PRIORITY,
            prompt_ttl: None,
            decode_priority: DEFAULT_KV_PRIORITY,
        }
    }
}

/// Whether a request's KV pages may flow through the shared prefix cache.
///
/// A named enum, not a bare bool: a miswired bool would silently share KV
/// across requests. Media shares safely via [`Request::media_hash_spans`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PrefixCachePolicy {
    /// Claims may reuse committed prefix pages, and the request's completed
    /// pages are registered for future reuse. The default for every request;
    /// media-bearing claims carry their media hash spans.
    #[default]
    Shared,
    /// Claims allocate fresh pages only and nothing this request computes is
    /// registered in the prefix cache. The scheduler stamps it on a media
    /// request whose items lack hash spans.
    Bypass,
}

/// The grammar constraint as carried on the submit path, decoded from the proto
/// `StructuredOutput` message.
///
/// The frame carries when enforcement begins as well as what it enforces, so
/// there is nothing beside it to keep in step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GrammarSpec {
    /// The `FormatSpec` wire frame the client folded its request into.
    pub grammar: String,
}

/// Content-addressed handle to a precomputed image embedding held outside
/// the engine (embedding cache / transport). Resolved lazily by the executor
/// when an image's [`EmbeddingSource`] is [`EmbeddingSource::Pull`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingHandle {
    /// Stable content key of the source image bytes (shared with the encoder's
    /// content cache — the same key the embedding was produced under).
    pub content_key: i64,
    /// Number of embedding rows (image placeholder tokens) this image expands
    /// to.
    pub rows: u32,
    /// Hidden size of each embedding row; must match the model's hidden size.
    pub hidden: u32,
}

/// Where an image's embedding rows come from.
///
/// Vision phase 1 supersedes the original external-encoder-only contract:
/// [`Self::Patches`] carries preprocessed pixel patches the engine's own
/// vision submodel encodes at prefill. [`Self::HostBytes`] (raw `[rows,
/// hidden]` bf16 bytes inline, co-located / IPC path) and [`Self::Pull`] (an
/// [`EmbeddingHandle`] resolved lazily against the embedding cache,
/// disaggregated / RDMA path) remain the seams for embeddings produced by an
/// external encoder.
// `QwenPatches` carries f32 tensors, so `Eq` cannot be derived; the fields
// are `pub` and constructible outside `QwenPreprocessor`'s finiteness check
// (see `max/mach/crates/engine-rt/tests/vision_executor_fake_bridge_test.rs`),
// so an `impl Eq` asserting they're always finite would not be sound.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, Debug, PartialEq)]
pub enum EmbeddingSource {
    /// Raw row-major `[rows, hidden]` bf16 embedding bytes, ready to H2D-copy.
    /// Also retains early cache hits across eviction before admission.
    /// `Arc<[u8]>` so cloning a `Request`/`SequenceInfo` per scheduler step is
    /// a refcount bump, not a buffer copy.
    HostBytes(Arc<[u8]>),
    /// A handle the executor resolves against the embedding cache / transport
    /// on a cache miss, filling the rows lazily. NOT implemented: the
    /// scheduler rejects a `Pull`-sourced image at prefill admission with a
    /// typed `EmbeddingPullUnsupported` error until the disaggregated pull
    /// path lands.
    Pull(EmbeddingHandle),
    /// Decoded, patchified pixel inputs for the engine's in-process vision
    /// encoder, which produces the embedding rows at prefill. `Arc` for the
    /// same clone-cheapness as [`Self::HostBytes`].
    Patches(Arc<vision_preprocess::PreprocessedImage>),
    /// Qwen3.5-family encoder inputs: one image's single-launch
    /// `qwen3_5_vision` host tensors, packed at ingest. A separate variant
    /// from [`Self::Patches`] because the two towers' graph contracts share
    /// nothing (see `vision_preprocess::QwenVisionInputs`); the executor's
    /// encoder family must match the variant ingest produced.
    QwenPatches(Arc<vision_preprocess::QwenVisionInputs>),
    /// MiniMax-M3 encoder inputs: one image's bf16 patch rows, rotary
    /// positions and attention segments, built at ingest. The encoder packs
    /// a batch's items into one ragged `minimax_m3_vision` launch.
    MiniMaxPatches(Arc<vision_preprocess::M3VisionInputs>),
    /// One media item's inputs to the encoder planned from a pipeline
    /// artifact's vision tree, keyed by the graph's field names. The planned
    /// encoder also takes the family variants above, converting them.
    Inputs(Arc<crate::vision_plan::VisionInputs>),
    /// Rows an external encoder's pull landed in GPU memory, copied into the
    /// batch device to device.
    DeviceRows(crate::device_rows::DeviceRows),
}

impl EmbeddingSource {
    /// Whether the executor must run a vision tower to turn this source into
    /// rows: every encoder-input form. Rows (host, landed, device) and pull
    /// handles need none.
    #[must_use]
    pub fn needs_encoder(&self) -> bool {
        match self {
            Self::Patches(_) | Self::QwenPatches(_) | Self::MiniMaxPatches(_) | Self::Inputs(_) => {
                true
            }
            Self::HostBytes(_) | Self::Pull(_) | Self::DeviceRows(_) => false,
        }
    }

    /// The row bytes of a host-resident source ([`Self::HostBytes`]); `None`
    /// for sources the executor encodes, pulls or copies device to device.
    #[must_use]
    pub fn host_rows(&self) -> Option<&[u8]> {
        match self {
            Self::HostBytes(bytes) => Some(bytes),
            _ => None,
        }
    }
}

/// Spatial extent of one media item's soft tokens, for M-RoPE position
/// computation ([`crate::mrope`]). Kept a three-way enum rather than an
/// `Option<(u32, u32)>`: a video frame HAS a per-frame grid, but treating it
/// as a still would silently mis-position every token after it (the temporal
/// axis must advance per frame, which is unimplemented), so the frame case
/// must stay distinguishable from "grid unknown".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MediaGrid {
    /// No pixel grid known — external embedding rows
    /// ([`EmbeddingSource::HostBytes`] / [`EmbeddingSource::Pull`]), whose
    /// producers declare only a row count. An M-RoPE model rejects such an
    /// image at prefill admission; models without M-RoPE never read this.
    #[default]
    Unknown,
    /// A still image's grid in MERGED units (raw patch grid /
    /// `spatial_merge_size`), so `h * w == num_tokens`. Merged, not raw:
    /// mixing the two is a silent factor-of-`merge` position error.
    Image { h: u32, w: u32 },
    /// One sampled frame of a video clip, laid out under a per-frame video
    /// config (gemma4). Carries no grid: an M-RoPE model rejects it, since
    /// gemma4 has no M-RoPE and nothing else lays such a frame out.
    VideoFrame,
    /// A whole clip under a per-clip video config (`qwen3_5`), which is ONE
    /// vision item even though the prompt splices `t` separate placeholder
    /// runs for it.
    ///
    /// One item, not `t` items, because the tower's `cu_seqlens` multiply `t`
    /// into the sequence length: a clip is a single attention window across
    /// every temporal patch, so presenting the patches as `t` independent
    /// images would silently drop cross-frame attention.
    ///
    /// `h` and `w` are MERGED units and describe ONE temporal patch, so the
    /// clip's placeholder total is `t * h * w`. Position layout splits the
    /// runs back apart ([`crate::mrope::image_runs`]): under the reference's
    /// timestamp semantics each run is positionally an image of `h * w`.
    VideoClip { t: u32, h: u32, w: u32 },
}

/// One image attached to a request: its precomputed embedding rows (or a pull
/// handle) plus the prompt-relative positions of its placeholder tokens.
// No `Eq`: `source` is an `EmbeddingSource`, which cannot derive it either
// (see the comment there).
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, Debug, PartialEq)]
pub struct RequestImage {
    /// Stable content key of the source image bytes.
    pub content_key: i64,
    /// Ordered, non-negative prompt-relative positions of this image's
    /// placeholder tokens (Python `ctx.image_token_indices`). Marshaled into
    /// [`compute_multimodal_merge_indices`](crate::compute_multimodal_merge_indices)
    /// to compute the active-window-relative scatter destinations.
    pub image_token_indices: SmallVec<[i32; 32]>,
    /// Number of placeholder tokens (embedding rows) this image expands to.
    /// Invariant: equals `image_token_indices.len()`.
    pub num_tokens: u32,
    /// Where the embedding rows come from (inline host bytes or a pull handle).
    pub source: EmbeddingSource,
    /// Merged-unit grid for M-RoPE positions; [`MediaGrid::Unknown`] for
    /// sources with no pixel grid. Populated by
    /// [`prepare_request_media`](crate::media_ingest::prepare_request_media).
    pub grid: MediaGrid,
    /// Each placeholder run's M-RoPE positions, from the item's preprocessing
    /// graph; `None` lays the runs out from `grid`.
    pub positions: Option<Arc<[crate::mrope::RunPositions]>>,
}

/// One [`MediaHashSpan`] per image with a placeholder run: its first
/// placeholder position plus its content key, which salt the page hash chain
/// so pages over different images never share a key.
///
/// # Panics
/// Panics on a negative placeholder position.
#[must_use]
pub fn media_hash_spans(images: &[RequestImage]) -> SmallVec<[MediaHashSpan; 4]> {
    images
        .iter()
        .filter_map(|img| {
            img.image_token_indices.first().map(|&first| MediaHashSpan {
                start: usize::try_from(first).expect("placeholder token indices are non-negative"),
                content_key: img.content_key,
            })
        })
        .collect()
}

/// The key a client's cache salt keys pages by: the first eight bytes of its
/// SHA-256. An empty salt is no salt, as on the Python engine.
#[must_use]
pub fn cache_salt_key(salt: &str) -> Option<i64> {
    if salt.is_empty() {
        return None;
    }
    let digest = Sha256::digest(salt.as_bytes());
    let mut head = [0; 8];
    head.copy_from_slice(&digest[..8]);
    Some(i64::from_le_bytes(head))
}

impl RequestImage {
    /// Returns the embedding rows whose placeholder positions lie in the
    /// half-open prompt window `[start, end)`. Positions may have gaps, as
    /// with video frames separated by timestamps and delimiters.
    #[must_use]
    pub fn active_rows(&self, start: usize, end: usize) -> Range<usize> {
        let before = |position: i32, bound: usize| {
            usize::try_from(position).is_ok_and(|position| position < bound)
        };
        let lo = self
            .image_token_indices
            .partition_point(|&p| before(p, start));
        let hi = self
            .image_token_indices
            .partition_point(|&p| before(p, end));
        lo..hi
    }
}

/// How many trailing `Request::generated_tokens` still need their KV computed.
/// Opaque so only the methods that move the tokens can set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UncachedTail(usize);

impl Default for UncachedTail {
    fn default() -> Self {
        Self(1)
    }
}

/// Mutable request state owned by the scheduler (via `Requests`).
///
/// Tracks the full lifetime of a request from enqueue to completion.
/// When a request is selected for execution, the scheduler copies the
/// fields needed for one forward pass into a `SequenceInfo` (see
/// `ReadyBatch.h`) and sends it to the executor. `Request` and
/// `SequenceInfo` are linked by the same `id` field; they are never
/// concurrent owners of the same data.
// Request state legitimately carries several independent lifecycle bool flags
// (recompute, cancelled, has_started_prefill, ...); grouping them would not aid
// readers.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct Request {
    pub id: RequestId,
    /// Arrival time retained independently of optional telemetry.
    pub received_at: Instant,
    pub prompt_tokens: SmallVec<[i64; 128]>,
    /// Extend only through [`Request::append_sampled`] and
    /// [`Request::append_jumped`], which keep `uncached_generated` in step. A
    /// push behind them leaves a token counted as cached whose KV was never
    /// written, and nothing inside `Request` can detect it.
    ///
    /// TODO(deep.dhillon): make this private behind a read accessor, so the
    /// pairing is enforced by the type rather than by this comment.
    pub generated_tokens: SmallVec<[i64; 128]>,
    pub processed_prompt_tokens: usize,
    pub uncached_generated: UncachedTail,
    /// For chunked prefill; `0` means "feed the full prompt this step".
    pub active_end: usize,
    pub max_new_tokens: usize,
    /// The fewest tokens to generate before an EOS id may be sampled.
    pub min_new_tokens: usize,
    pub eos_token_ids: SmallVec<[i64; 4]>,
    pub ignore_eos: bool,
    pub is_done: bool,

    /// Set when the request has been cancelled (client disconnect or the
    /// service closed the stream at its output cap — DISTINF-199). The
    /// scheduler treats it as a termination condition rather than eagerly
    /// tearing the request down. An already-active (in-flight or idle) request
    /// takes at most one more controlled forward and then terminates at
    /// retirement, discarding its landing token; its GPU resources are freed
    /// only through that normal release path — never early — so no allocation
    /// an in-flight batch still references is reclaimed underneath it. A
    /// waiting prefill-queued request has no forward in flight, so
    /// `cancel_prefill_queued` drops it synchronously and releases any KV /
    /// overlap slot it holds immediately. Its stream is failed with
    /// [`StreamError::Cancelled`](crate::async_token_stream::StreamError) at
    /// cancel time.
    pub cancelled: bool,

    /// High-water mark of how many tokens have been *successfully delivered* to
    /// `stream` (a count, not the token values). Advanced only after the token's
    /// `push_token` succeeds, so a full or closed ring never counts as delivered
    /// (DISTINF-200). Not reset by preemption, so the stream is never pushed a
    /// token twice and never exceeds `max_new_tokens`. It is load-bearing for a
    /// restart preemption, which regenerates the already-delivered prefix and
    /// would otherwise re-stream it; under a recompute preemption — which is
    /// what a grammar-constrained request gets — it is a no-op safety net, since
    /// `generated_tokens` is preserved and replayed through prefill.
    pub streamed_count: usize,

    /// Set when the request was preempted under KV-cache pressure and must be
    /// *recomputed* (resumed), not restarted: `generated_tokens` is kept, and
    /// the next prefill rebuilds KV for `prompt + generated` in one pass before
    /// decoding continues — instead of regenerating the already-produced tokens
    /// one step at a time. Cleared when that resume prefill completes
    /// (`mark_prefill_complete`). Widens the prefill target to
    /// `prefill_target_len()`.
    pub recompute: bool,

    /// Times the request lost its KV to a preemption, from either the decode
    /// set or the prefill queue. Never reset, unlike `recompute`, which the
    /// resume prefill clears; extend-OOM telemetry reads it to label a row
    /// that has already recomputed once.
    pub kv_preemptions: u32,

    /// When a preemption last sent the row back for recompute, until its KV
    /// claim succeeds or it leaves the queue. Bookkeeping for
    /// `max.cache.recompute_wait`; no admission decision reads it. A stamped
    /// row owns no pages.
    pub preempted_at: Option<Instant>,

    /// Priced at the flat output budget of
    /// [`ImportOutputReserve::Incremental`](crate::disagg::ImportOutputReserve)
    /// rather than at its cap. Fixed when the row reaches the scheduler, or by
    /// the grant it consumes, so a later downgrade does not reprice it.
    pub incremental_output: bool,

    /// Token stream for delivering generated tokens to the caller.
    ///
    /// Set by `Engine::submit`, read by `Scheduler::advance` on the
    /// engine loop. `None` for non-streaming requests.
    pub stream: Option<Arc<AsyncTokenStream>>,

    /// The `FormatSpec` wire frame constraining decoding, as the client sent
    /// it. `None` means unconstrained sampling.
    pub grammar: Option<Arc<str>>,

    /// Concrete per-request sampling parameters, resolved once at admission
    /// from the caller's [`SamplerOverrides`](crate::config::SamplerOverrides)
    /// against the engine's configured
    /// [`SamplerConfig`] defaults (see
    /// [`SamplerOverrides::resolve`](crate::config::SamplerOverrides::resolve)).
    /// Copied into each step's `SequenceInfo` by the scheduler. Defaults to the
    /// engine's greedy [`SamplerConfig::default`] so an internal/test request
    /// built via `..Request::default()` samples exactly as before.
    pub sampling: SamplerConfig,

    /// Presence/frequency penalties and the generated-token counts they read.
    /// `None` unless the request asked for a non-zero penalty.
    pub penalty: Option<crate::penalty::PenaltyState>,

    /// The tokens that open and close a reasoning span. `None` unless the
    /// request has a thinking temperature and the model names the tokens.
    pub reasoning_token_ids: Option<[i64; 2]>,
    /// Whether the generated text is inside a reasoning span. The last
    /// delimiter in the prompt sets it, and a prompt with none starts inside,
    /// as MAX does, so a span the template opens counts.
    pub in_reasoning: bool,

    /// Next logical sampling stream offset already reserved by dispatch.
    ///
    /// Normally this tracks `prompt_tokens.len() + generated_tokens.len()`.
    /// Overlap can dispatch the next decode step before the previous step
    /// retires and extends `generated_tokens`; reserving an offset at dispatch
    /// time prevents those two in-flight steps from reusing the same seed.
    pub sampling_seed_offset: u64,

    /// Per-request timing/metrics tracker, created at the service boundary
    /// and shared (`Arc`) so the scheduler can record producer-side
    /// timestamps (first token, finish) that are immune to gRPC
    /// stream backpressure. `None` for internal/test submissions.
    pub tracker: Option<Arc<RequestTracker>>,

    /// KV retention policy applied when this request's pages are freed
    /// into the prefix cache. Default = plain LRU.
    pub kv_retention: KVRetention,

    /// Images attached to this request, each carrying its embedding rows (or
    /// a pull handle, or pixel patches for the in-engine encoder — see
    /// [`EmbeddingSource`]) and the prompt-relative positions of its
    /// placeholder tokens. Empty for text-only requests — the text path stays
    /// byte-identical to before vision support.
    ///
    /// Inline `SmallVec` capacity means an empty (text-only) `images` adds no
    /// heap allocation and near-zero cost to the per-step `Request` clone.
    pub images: SmallVec<[RequestImage; 2]>,

    /// Content keys of all media (image/video) attached to this request, in
    /// attachment order. Used for prefix-cache keying / routing; empty for
    /// text-only requests.
    pub media_content_keys: SmallVec<[i64; 4]>,

    /// The key of the client's cache salt ([`cache_salt_key`]), which keys
    /// this request's pages apart from every other salt's. `None` for an
    /// unsalted request.
    pub cache_salt: Option<i64>,

    /// Whole-prompt M-RoPE positions for an image-bearing request on a model
    /// whose graph consumes them
    /// ([`ModelParams::decoder_position_ids_active`](crate::config::ModelParams::decoder_position_ids_active)).
    /// Computed once by the scheduler at prefill admission (mirroring MAX's
    /// tokenizer-time precompute) and sliced per step; `None` for text-only
    /// requests and on every other model, where positions are the flat
    /// `cached + local index` the graph computed implicitly before. `Arc` so
    /// the per-step copy into `SequenceInfo` is a refcount bump.
    pub mrope: Option<Arc<crate::mrope::MRopePositions>>,

    /// Resolved denoise parameters for an image-generation request
    /// (`Engine::submit_image`), read by the diffusion executor at every step.
    /// `None` for every token request — the token path stays byte-identical to
    /// before image-generation support. `Arc` so the per-step copy into
    /// `SequenceInfo` is a refcount bump.
    pub diffusion: Option<Arc<crate::diffusion::DiffusionJob>>,

    /// A block-diffusion request's canvas seed is not carried here: it
    /// derives from the request id (`BlockDiffusionJob::from_request`),
    /// which every step's `SequenceInfo` already holds, so the executor
    /// recomputes it where it denoises. A request's `sampling.seed` does
    /// not reach the canvas — the denoise schedule owns sampling, exactly
    /// as it owns temperature.

    /// Whether this request's KV pages may flow through the shared prefix
    /// cache. Request-level, so it survives preemption/resume and chunking.
    pub prefix_cache_policy: PrefixCachePolicy,

    /// Chained page keys of the prompt's complete pages, computed once by the
    /// scheduler for prefix-aware prefill admission. Empty (not `None`) once
    /// computed for a request that cannot share the prefix cache.
    pub prefix_keys: Option<Arc<[PageKey]>>,

    /// Scheduling steps on which prefix-aware admission held this request back
    /// to let an earlier request commit its shared prefix. Read at first claim
    /// to attribute the resulting cache hit.
    pub prefix_deferrals: u32,

    /// Whether the prefix-cache metrics (`max.cache.hits`, `misses` and
    /// `hit_rate`) have recorded this request, hit or miss. Set by the unified
    /// scheduler in `engine-sched`. Request-level, so a readmission after
    /// preemption adds nothing, as MAX's `_cache_metrics_emitted` does.
    pub prefix_metrics_emitted: bool,

    /// Replay bounds of a request whose prefix hit rewound
    /// `processed_prompt_tokens` by up to a window (see [`crate::config::ModelParams::prefix_replay_window`]): the sliding
    /// window's lower bound and the floor below which shared compressed entries
    /// stay untouched. Both 0 for a cold request. Set at every first claim, so a
    /// re-claim after preemption recomputes them.
    pub swa_begin: usize,
    pub global_write_floor: usize,

    /// The request's `dkv_cache_hint` bytes, naming the instances that already
    /// hold parts of its KV prefix. Handed to the external KV tier at
    /// admission so a reused-prefix lookup can lease from one of them rather
    /// than the co-located dKV. `None` for a request that carried none, which
    /// is every request until the orchestrator emits them.
    ///
    /// Opaque here: the engine never parses these bytes, so a hint schema
    /// change reaches only the dKV connector. `Arc` because the tier stores
    /// the handle for the request's whole life and a hint runs to tens of
    /// kilobytes at long context.
    pub dkv_cache_hint: Option<Arc<[u8]>>,

    /// The request's part in a prefill/decode hand-off: an export computes and
    /// holds its prompt's KV for a reader, an import reads it instead of
    /// computing it. `None` for a colocated request, which takes the unchanged
    /// path. Cleared when an import falls back to computing the prompt locally.
    pub disaggregation: Option<Disaggregation>,

    /// Set on a request that scores candidate tokens at the end of its prompt
    /// instead of generating. `None` for every other request, which takes the
    /// unchanged path.
    pub label_scoring: Option<Arc<LabelScoring>>,

    /// Set while an imported request decodes its last prompt token. The import
    /// delivered KV for every prompt token but the last, so with nothing
    /// generated the row feeds `prompt[L-1]` over a cache of `L-1` tokens: the
    /// same step a colocated prefill's last token runs, as a decode row. The
    /// first sampled token clears it.
    pub pending_prompt_tail: bool,
}

impl Request {
    /// The import half of [`Self::disaggregation`], if this request imports.
    #[must_use]
    pub fn kv_import(&self) -> Option<&Arc<crate::disagg::KvImport>> {
        self.disaggregation
            .as_ref()
            .and_then(Disaggregation::import)
    }

    /// The export half of [`Self::disaggregation`], if this request exports.
    #[must_use]
    pub fn kv_export(&self) -> Option<&Arc<crate::disagg::KvExport>> {
        self.disaggregation
            .as_ref()
            .and_then(Disaggregation::export)
    }

    /// Whether the row's next input is the last prompt token rather than a
    /// generated one. See [`Self::pending_prompt_tail`].
    #[must_use]
    pub fn feeds_prompt_tail(&self) -> bool {
        self.pending_prompt_tail && self.generated_tokens.is_empty()
    }

    /// True if this request still has unprocessed prompt tokens.
    #[must_use]
    pub fn needs_prefill(&self) -> bool {
        self.processed_prompt_tokens < self.prefill_target_len()
    }

    /// Number of tokens this request's prefill must cover before it enters
    /// decode. Normally the prompt length; for a `recompute` resume it also
    /// includes the already-generated tokens, which are re-prefilled in one
    /// pass to rebuild their KV (mirrors vLLM's `num_tokens` vs
    /// `num_prompt_tokens`).
    #[must_use]
    pub fn prefill_target_len(&self) -> usize {
        if self.recompute {
            self.prompt_tokens.len() + self.generated_tokens.len()
        } else {
            self.prompt_tokens.len()
        }
    }

    /// The logical prefill sequence `prompt + generated`, for KV-page claiming
    /// and prefix-cache keying/committing. For a normal prefill `generated` is
    /// empty, so this is just the prompt; for a recompute resume it includes the
    /// replayed tokens, so enough pages are claimed for them (claiming only the
    /// prompt would let the executor write generated KV into unclaimed pages)
    /// and the prefix cache can partial-hit the surviving blocks.
    #[must_use]
    pub fn logical_prefill_tokens(&self) -> Cow<'_, [i64]> {
        if self.generated_tokens.is_empty() {
            Cow::Borrowed(&self.prompt_tokens)
        } else {
            let mut v = Vec::with_capacity(self.prompt_tokens.len() + self.generated_tokens.len());
            v.extend_from_slice(&self.prompt_tokens);
            v.extend_from_slice(&self.generated_tokens);
            Cow::Owned(v)
        }
    }

    /// Returns a token from `prompt ++ generated` without materializing the history.
    #[must_use]
    pub fn logical_token_at(&self, position: usize) -> Option<i64> {
        if position < self.prompt_tokens.len() {
            self.prompt_tokens.get(position).copied()
        } else {
            self.generated_tokens
                .get(position - self.prompt_tokens.len())
                .copied()
        }
    }

    /// The newest-first predecessors at this step's KV boundary, and which
    /// of them are image placeholders.
    #[must_use]
    pub fn lookback(
        &self,
        cached_token_count: usize,
    ) -> ([i32; LOOKBACK_DEPTH], [u8; LOOKBACK_DEPTH]) {
        let mut tokens = [-1; LOOKBACK_DEPTH];
        let mut dead = [0; LOOKBACK_DEPTH];
        for (j, token) in tokens.iter_mut().enumerate() {
            let Some(position) = cached_token_count.checked_sub(j + 1) else {
                continue;
            };
            let Some(id) = self.logical_token_at(position) else {
                continue;
            };
            *token = i32::try_from(id).unwrap_or(if id < 0 { i32::MIN } else { i32::MAX });
            dead[j] = u8::from(i32::try_from(position).is_ok_and(|index| {
                self.images
                    .iter()
                    .any(|image| image.image_token_indices.binary_search(&index).is_ok())
            }));
        }
        (tokens, dead)
    }

    /// The spans that key this request's pages: one [`MediaHashSpan`] per
    /// attached media item (per-frame for video), the item's first placeholder
    /// position plus its content key, and the cache salt's span.
    #[must_use]
    pub fn media_hash_spans(&self) -> SmallVec<[MediaHashSpan; 4]> {
        let mut spans = media_hash_spans(&self.images);
        spans.extend(self.cache_salt.map(MediaHashSpan::cache_salt));
        spans
    }

    /// How many spans [`Self::media_hash_spans`] must return for this
    /// request to share the prefix cache: one per media item, and one for the
    /// cache salt. Fewer means an item has no span and would share unsalted
    /// pages.
    #[must_use]
    pub fn hash_spans_needed(&self) -> usize {
        self.images.len().max(self.media_content_keys.len())
            + usize::from(self.cache_salt.is_some())
    }

    /// Compute [`Self::prefix_keys`] unless already set.
    ///
    /// Mirrors the claim's own gate: a request the claim would downgrade to
    /// bypass (not shared, or media items without a hash span) gets an empty
    /// run, so it is never matched against another request's pages and is not
    /// re-hashed.
    pub fn fill_prefix_keys(&mut self, page_size: usize) {
        if self.prefix_keys.is_some() {
            return;
        }
        let media = self.media_hash_spans();
        let keys = if self.prefix_cache_policy == PrefixCachePolicy::Shared
            && media.len() >= self.hash_spans_needed()
        {
            page_hash::hash_pages_with_media(&self.prompt_tokens, page_size, &media)
        } else {
            Vec::new()
        };
        self.prefix_keys = Some(keys.into());
    }

    /// Tokens that should be fed to the model this step.
    ///
    /// For prefill: the unprocessed prompt tokens (or a chunk via
    /// `active_end`). For decode: the generated tail whose KV is not
    /// computed yet, which is the last token alone unless something
    /// appended tokens the model never ran (see `uncached_generated`).
    /// Decode shares the same invariant as `cached_token_count`:
    /// `generated_tokens.len() >= 1` once prefill has completed,
    /// because the executor produces the first generated token in the
    /// same step. Hitting an empty `generated_tokens` in decode mode
    /// is a scheduler bug, caught in debug builds.
    #[must_use]
    pub fn active_tokens(&self) -> Cow<'_, [i64]> {
        if self.needs_prefill() {
            let end = if self.active_end > 0 {
                self.active_end
            } else {
                self.prefill_target_len()
            };
            let start = self.processed_prompt_tokens;
            let plen = self.prompt_tokens.len();
            if !self.recompute {
                // Common path: the prefill window lies entirely in the prompt.
                return Cow::Borrowed(&self.prompt_tokens[start..end]);
            }
            // Recompute resume: the [start..end) window spans the logical
            // `prompt ++ generated` sequence. Materialize just that window
            // (rare path — only after a KV-pressure preemption).
            let mut out: Vec<i64> = Vec::with_capacity(end - start);
            let p_end = end.min(plen);
            if start < p_end {
                out.extend_from_slice(&self.prompt_tokens[start..p_end]);
            }
            if end > plen {
                let g_start = start.saturating_sub(plen);
                out.extend_from_slice(&self.generated_tokens[g_start..end - plen]);
            }
            return Cow::Owned(out);
        }
        if self.feeds_prompt_tail() {
            let last = self.prompt_tokens.len().saturating_sub(1);
            return Cow::Borrowed(&self.prompt_tokens[last..]);
        }
        debug_assert!(
            !self.generated_tokens.is_empty(),
            "active_tokens called in decode mode before first token was generated"
        );
        if self.generated_tokens.is_empty() {
            return Cow::Borrowed(&[]);
        }
        Cow::Borrowed(&self.generated_tokens[self.generated_tokens.len() - self.uncached_len()..])
    }

    /// Clamped to what exists, so a stale count cannot index past the tail.
    #[must_use]
    pub fn uncached_len(&self) -> usize {
        if self.feeds_prompt_tail() {
            return 1;
        }
        debug_assert!(
            self.generated_tokens.is_empty()
                || self.uncached_generated.0 <= self.generated_tokens.len(),
            "uncached tail ({}) outgrew the generated tokens ({})",
            self.uncached_generated.0,
            self.generated_tokens.len(),
        );
        self.uncached_generated.0.min(self.generated_tokens.len())
    }

    /// Number of tokens already in the KV cache for this request.
    ///
    /// During prefill: only the already-processed prompt tokens.
    /// During decode: all prompt tokens + every generated token except
    /// the trailing ones that have not been fed back to the model yet,
    /// which is the most recent one alone unless `uncached_generated`
    /// says a run was appended without running.
    ///
    /// # Panics
    /// Panics in debug when decoding with no generated tokens. Explicit because
    /// `uncached_len()` clamps, so the subtraction below no longer underflows on
    /// its own: it would quietly return `prompt_tokens.len()`.
    #[must_use]
    pub fn cached_token_count(&self) -> usize {
        if self.needs_prefill() {
            return self.processed_prompt_tokens;
        }
        if self.feeds_prompt_tail() {
            return self.prompt_tokens.len().saturating_sub(1);
        }
        debug_assert!(
            !self.generated_tokens.is_empty(),
            "decode row with no generated tokens: cached count would read as \
             the prompt length rather than underflowing",
        );
        self.prompt_tokens.len() + self.generated_tokens.len() - self.uncached_len()
    }

    /// Capture the admitted prompt for the repetition penalty. Call once after
    /// `prompt_tokens` is complete. A no-op unless the request carries a
    /// non-default repetition penalty, so an unpenalized request pays nothing.
    pub fn seed_penalty_prompt(&mut self) {
        if let Some(penalty) = &mut self.penalty {
            penalty.seed_prompt(&self.prompt_tokens);
        }
    }

    /// Append a token the model just produced. Everything ahead of it was fed
    /// in that step, speculative windows included, so the tail is this alone.
    pub fn append_sampled(&mut self, token: i64) {
        self.generated_tokens.push(token);
        if let Some(p) = &mut self.penalty {
            p.add(token);
        }
        self.observe_reasoning(token);
        self.uncached_generated = UncachedTail(1);
        self.pending_prompt_tail = false;
    }

    /// Append a token the model never ran, extending the tail to feed next.
    ///
    /// The tail is derived from the clamped length rather than incremented: the
    /// default is already 1, so a bare increment would claim two uncomputed
    /// tokens on a request holding one.
    pub fn append_jumped(&mut self, token: i64) {
        let tail = self.uncached_len();
        self.generated_tokens.push(token);
        if let Some(p) = &mut self.penalty {
            p.add(token);
        }
        self.observe_reasoning(token);
        self.uncached_generated = UncachedTail(tail + 1);
        self.pending_prompt_tail = false;
    }

    /// Append a whole accepted canvas the model has not run yet, extending
    /// the uncomputed tail to the canvas so the next step's encoder forward
    /// commits exactly it (block diffusion: the denoiser produced the
    /// tokens, but only the causal encoder writes their committed K/V).
    ///
    /// The tail is set to the canvas's length rather than derived: the
    /// previous tail was fully consumed by the commit this step ran, so
    /// nothing ahead of the canvas is uncomputed.
    pub fn append_canvas(&mut self, tokens: &[i64]) {
        for &token in tokens {
            self.generated_tokens.push(token);
            if let Some(p) = &mut self.penalty {
                p.add(token);
            }
            self.observe_reasoning(token);
        }
        self.uncached_generated = UncachedTail(tokens.len().max(1));
        self.pending_prompt_tail = false;
    }

    /// Drop an undelivered token so it does not count as output.
    pub fn undo_last_generated(&mut self) -> Option<i64> {
        let token = self.generated_tokens.pop()?;
        if let Some(p) = &mut self.penalty {
            p.clear();
            for &t in &self.generated_tokens {
                p.add(t);
            }
        }
        self.replay_reasoning();
        // The row still owes the token now at the back.
        self.uncached_generated.0 = self.uncached_generated.0.saturating_sub(1).max(1);
        // An imported row that gave back its only token owes the last prompt
        // token again: nothing else of its prompt was computed here.
        if self.generated_tokens.is_empty()
            && self.kv_import().is_some()
            && self.processed_prompt_tokens == self.prompt_tokens.len()
        {
            self.pending_prompt_tail = true;
        }
        Some(token)
    }

    /// Drop the generated prefix and the tail that described it, for a restart
    /// preemption that will re-prefill the prompt alone.
    pub fn clear_generated(&mut self) {
        self.generated_tokens.clear();
        if let Some(p) = &mut self.penalty {
            p.clear();
        }
        self.replay_reasoning();
        self.uncached_generated = UncachedTail::default();
    }

    /// Moves [`Self::in_reasoning`] past `token`.
    fn observe_reasoning(&mut self, token: i64) {
        match self.reasoning_token_ids {
            Some([start, _]) if token == start => self.in_reasoning = true,
            Some([_, end]) if token == end => self.in_reasoning = false,
            _ => {}
        }
    }

    /// Recomputes [`Self::in_reasoning`] from the prompt and the generated
    /// tokens.
    pub fn replay_reasoning(&mut self) {
        self.in_reasoning = self.reasoning_token_ids.is_some();
        if !self.in_reasoning {
            return;
        }
        for i in 0..self.prompt_tokens.len() {
            self.observe_reasoning(self.prompt_tokens[i]);
        }
        for i in 0..self.generated_tokens.len() {
            self.observe_reasoning(self.generated_tokens[i]);
        }
    }

    /// Back to one token, so a widened tail cannot outlive its step.
    pub fn clear_uncached_generated(&mut self) {
        self.uncached_generated = UncachedTail(1);
    }

    /// A step ran the first `n` tokens of the uncomputed tail but its sampled
    /// token was dropped, so only the rest is fed next. At least one token
    /// stays uncomputed, as a decode row always feeds one.
    pub fn mark_tail_computed(&mut self, n: usize) {
        self.uncached_generated = UncachedTail(self.uncached_len().saturating_sub(n).max(1));
    }
}

impl Default for Request {
    fn default() -> Self {
        Self {
            id: RequestId::default(),
            received_at: Instant::now(),
            prompt_tokens: SmallVec::new(),
            generated_tokens: SmallVec::new(),
            processed_prompt_tokens: 0,
            uncached_generated: UncachedTail::default(),
            active_end: 0,
            max_new_tokens: 0,
            min_new_tokens: 0,
            eos_token_ids: SmallVec::new(),
            ignore_eos: false,
            is_done: false,
            cancelled: false,
            streamed_count: 0,
            recompute: false,
            kv_preemptions: 0,
            preempted_at: None,
            incremental_output: false,
            stream: None,
            grammar: None,
            tracker: None,
            kv_retention: KVRetention::default(),
            images: SmallVec::new(),
            media_content_keys: SmallVec::new(),
            cache_salt: None,
            mrope: None,
            diffusion: None,
            prefix_cache_policy: PrefixCachePolicy::default(),
            prefix_keys: None,
            prefix_deferrals: 0,
            prefix_metrics_emitted: false,
            swa_begin: 0,
            global_write_floor: 0,
            dkv_cache_hint: None,
            disaggregation: None,
            label_scoring: None,
            pending_prompt_tail: false,
            sampling: SamplerConfig::default(),
            penalty: None,
            reasoning_token_ids: None,
            in_reasoning: false,
            sampling_seed_offset: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use smallvec::smallvec;

    use super::*;

    #[test]
    fn logical_token_at_crosses_prompt_generated_boundary() {
        let req = Request {
            prompt_tokens: smallvec![7, 11],
            generated_tokens: smallvec![13, 17],
            ..Request::default()
        };
        assert_eq!(req.logical_token_at(0), Some(7));
        assert_eq!(req.logical_token_at(1), Some(11));
        assert_eq!(req.logical_token_at(2), Some(13));
        assert_eq!(req.logical_token_at(3), Some(17));
        assert_eq!(req.logical_token_at(4), None);
        assert_eq!(req.logical_token_at(usize::MAX), None);
    }

    #[test]
    fn engram_lookback_saturates_out_of_range_token_ids() {
        let req = Request {
            prompt_tokens: smallvec![i64::MIN, i64::MAX, 17],
            ..Request::default()
        };
        assert_eq!(req.lookback(3), ([17, i32::MAX, i32::MIN], [0; 3]));
    }

    #[test]
    fn engram_lookback_marks_only_image_predecessors_dead() {
        let req = Request {
            prompt_tokens: smallvec![7, 11, 13, 17],
            generated_tokens: smallvec![19],
            images: smallvec![RequestImage {
                content_key: 1,
                image_token_indices: smallvec![1, 2],
                num_tokens: 2,
                source: EmbeddingSource::HostBytes(Arc::from([0_u8; 4])),
                grid: MediaGrid::Unknown,
                positions: None,
            }],
            ..Request::default()
        };
        assert_eq!(req.lookback(0), ([-1; 3], [0; 3]));
        assert_eq!(req.lookback(1), ([7, -1, -1], [0; 3]));
        assert_eq!(req.lookback(3), ([13, 11, 7], [1, 1, 0]));
        assert_eq!(req.lookback(4), ([17, 13, 11], [0, 1, 1]));
        assert_eq!(req.lookback(5), ([19, 17, 13], [0, 0, 1]));
    }

    /// The last delimiter in the prompt sets the starting phase, a prompt with
    /// none starts inside the span, and an undo or a restart keeps that seed.
    #[test]
    fn in_reasoning_starts_from_the_prompt() {
        let phase = |prompt: &[i64]| {
            let mut req = Request {
                reasoning_token_ids: Some([100, 101]),
                ..Request::default()
            };
            req.prompt_tokens.extend_from_slice(prompt);
            req.replay_reasoning();
            req
        };
        let mut closed = phase(&[1, 100, 2, 2, 101, 2, 2]);
        assert!(!closed.in_reasoning);
        assert!(phase(&[1, 100]).in_reasoning);
        assert!(phase(&[1, 2]).in_reasoning);
        assert!(phase(&[1, 101, 2, 100, 3]).in_reasoning);

        closed.append_sampled(100);
        assert!(closed.in_reasoning);
        assert_eq!(closed.undo_last_generated(), Some(100));
        assert!(!closed.in_reasoning);
        closed.append_sampled(100);
        closed.clear_generated();
        assert!(!closed.in_reasoning);

        let mut untracked = Request::default();
        untracked.prompt_tokens.push(100);
        untracked.replay_reasoning();
        assert!(!untracked.in_reasoning);
    }

    /// The reasoning span closes and opens on the generated delimiters, jumped
    /// and canvas tokens included, and an undo or a restart replays it.
    #[test]
    fn in_reasoning_follows_the_generated_delimiters() {
        let mut req = Request {
            reasoning_token_ids: Some([100, 101]),
            in_reasoning: true,
            ..Request::default()
        };
        req.append_sampled(5);
        assert!(req.in_reasoning);
        req.append_sampled(101);
        assert!(!req.in_reasoning);
        assert_eq!(req.undo_last_generated(), Some(101));
        assert!(req.in_reasoning);
        req.append_jumped(101);
        req.append_canvas(&[7, 100]);
        assert!(req.in_reasoning);
        req.append_sampled(101);
        req.clear_generated();
        assert!(req.in_reasoning);

        let mut untracked = Request::default();
        untracked.append_sampled(100);
        assert!(!untracked.in_reasoning);
    }

    /// A penalized request counts every generated token, jumped ones
    /// included, and forgets what an undo or a restart drops. The repetition
    /// penalty keeps its prompt set through both.
    #[test]
    fn penalty_counts_follow_the_generated_tokens() {
        let mut req = Request {
            penalty: Some(crate::penalty::PenaltyState::new(
                crate::penalty::Penalties {
                    presence: 1.0,
                    frequency: 0.0,
                    repetition: 1.05,
                },
            )),
            ..Request::default()
        };
        req.prompt_tokens.extend_from_slice(&[9, 9, 11]);
        req.seed_penalty_prompt();
        req.append_sampled(5);
        req.append_jumped(6);
        req.append_sampled(5);
        let counts = |r: &Request| r.penalty.as_ref().unwrap().counts.entries().to_vec();
        let prompt = |r: &Request| r.penalty.as_ref().unwrap().prompt.ids().to_vec();
        assert_eq!(counts(&req), [[5, 2], [6, 1]]);
        assert_eq!(prompt(&req), [9, 11]);
        req.undo_last_generated();
        assert_eq!(counts(&req), [[5, 1], [6, 1]]);
        assert_eq!(prompt(&req), [9, 11], "undo keeps the prompt set");
        req.clear_generated();
        assert!(counts(&req).is_empty());
        assert_eq!(prompt(&req), [9, 11], "restart keeps the prompt set");
    }

    /// A default (text-only) request carries no images and no media content
    /// keys, keeping the text path byte-identical to before vision support.
    #[test]
    fn default_request_has_no_images() {
        let req = Request::default();
        assert!(req.images.is_empty());
        assert!(req.media_content_keys.is_empty());
    }

    #[test]
    fn an_empty_cache_salt_is_no_salt() {
        assert_eq!(cache_salt_key(""), None);
        assert_ne!(cache_salt_key("tenant-a"), cache_salt_key("tenant-b"));
        assert_eq!(cache_salt_key("tenant-a"), cache_salt_key("tenant-a"));
    }

    /// Requests share prefix keys only under one salt.
    #[test]
    fn a_cache_salt_keys_the_prefix_apart() {
        let keys = |salt: Option<&str>| {
            let mut req = Request {
                cache_salt: salt.and_then(cache_salt_key),
                ..Request::default()
            };
            req.prompt_tokens.extend(0..16);
            req.fill_prefix_keys(4);
            req.prefix_keys.expect("filled").to_vec()
        };
        let plain = keys(None);
        assert_eq!(plain.len(), 4);
        assert_eq!(keys(Some("")), plain);
        assert_eq!(keys(Some("tenant-a")), keys(Some("tenant-a")));
        assert_ne!(keys(Some("tenant-a"))[0], plain[0]);
        assert_ne!(keys(Some("tenant-a"))[0], keys(Some("tenant-b"))[0]);
    }

    /// The salt's span counts toward the spans a shared request needs, so it
    /// cannot stand in for a media item's missing one.
    #[test]
    fn a_cache_salt_needs_its_own_span() {
        let req = Request {
            cache_salt: cache_salt_key("tenant-a"),
            media_content_keys: smallvec![42],
            ..Request::default()
        };
        assert_eq!(req.hash_spans_needed(), 2);
        assert_eq!(req.media_hash_spans().len(), 1);
    }

    /// A default request carries no cache hint, so every request built before
    /// the orchestrator emits them looks to the external KV tier exactly as it
    /// did before the field existed.
    #[test]
    fn default_request_has_no_cache_hint() {
        assert!(Request::default().dkv_cache_hint.is_none());
    }

    /// A default request carries no diffusion job, keeping the token path
    /// untouched by image-generation support.
    #[test]
    fn default_request_has_no_diffusion_job() {
        assert!(Request::default().diffusion.is_none());
    }

    /// A `HostBytes`-sourced image round-trips its fields and reports a row
    /// count equal to its placeholder-index count.
    #[test]
    fn request_image_host_bytes_fields() {
        let bytes: Arc<[u8]> = Arc::from(vec![0u8; 4 * 8].into_boxed_slice());
        let img = RequestImage {
            content_key: 0x1234_5678_9abc_def0,
            image_token_indices: smallvec![5, 6, 7, 8],
            num_tokens: 4,
            source: EmbeddingSource::HostBytes(Arc::clone(&bytes)),
            grid: MediaGrid::Unknown,
            positions: None,
        };
        assert_eq!(img.num_tokens as usize, img.image_token_indices.len());
        match &img.source {
            EmbeddingSource::HostBytes(b) => assert_eq!(b.len(), 32),
            other => panic!("expected HostBytes, got {other:?}"),
        }
    }

    #[test]
    fn active_image_rows_follow_positions_with_gaps_and_exclusive_end() {
        let image = RequestImage {
            content_key: 7,
            image_token_indices: smallvec![3, 4, 8, 9],
            num_tokens: 4,
            source: EmbeddingSource::HostBytes(Arc::from([])),
            grid: MediaGrid::Unknown,
            positions: None,
        };
        assert_eq!(image.active_rows(0, 3), 0..0);
        assert_eq!(image.active_rows(0, 4), 0..1);
        assert_eq!(image.active_rows(4, 9), 1..3);
        assert_eq!(image.active_rows(5, 8), 2..2);
        assert_eq!(image.active_rows(8, 10), 2..4);
        assert_eq!(image.active_rows(10, 20), 4..4);
        assert_eq!(image.active_rows(0, 20), 0..4);
    }

    /// A `Patches`-sourced image shares its preprocessed pixels by refcount
    /// (per-step `Request` clones must not copy patch buffers) and compares
    /// by value like the other sources.
    #[test]
    fn request_image_patches_fields() {
        let pre = Arc::new(vision_preprocess::PreprocessedImage {
            patches: vec![0u8; 9 * 768 * 2],
            num_patches: 9,
            patch_dim: 768,
            pixel_position_ids: vec![0; 9 * 2],
            cu_seqlens: vec![0, 9],
            pool_gather_index: vec![0; 9],
            num_soft_tokens: 1,
            max_pool_patches: 9,
            max_seq_len: 9,
            merged_grid_w: 1,
            merged_grid_h: 1,
        });
        let img = RequestImage {
            content_key: 7,
            image_token_indices: smallvec![3],
            num_tokens: 1,
            source: EmbeddingSource::Patches(Arc::clone(&pre)),
            grid: MediaGrid::Image { h: 1, w: 1 },
            positions: None,
        };
        let clone = img.clone();
        assert_eq!(clone, img);
        match &clone.source {
            EmbeddingSource::Patches(p) => {
                assert!(Arc::ptr_eq(p, &pre), "clone must share, not copy");
                assert_eq!(p.num_soft_tokens, 1);
            }
            other => panic!("expected Patches, got {other:?}"),
        }
    }

    /// A `Pull`-sourced image carries only a handle; equality is by value so
    /// tests and the scheduler can compare marshaled pulls.
    #[test]
    fn request_image_pull_handle_fields() {
        let handle = EmbeddingHandle {
            content_key: 42,
            rows: 16,
            hidden: 5376,
        };
        let img = RequestImage {
            content_key: 42,
            image_token_indices: (0..16).collect(),
            num_tokens: 16,
            source: EmbeddingSource::Pull(handle),
            grid: MediaGrid::Unknown,
            positions: None,
        };
        assert_eq!(img.source, EmbeddingSource::Pull(handle));
    }

    fn imported(prompt: &[i64]) -> Request {
        Request {
            prompt_tokens: prompt.iter().copied().collect(),
            processed_prompt_tokens: prompt.len(),
            pending_prompt_tail: true,
            disaggregation: Some(Disaggregation::Import(Arc::new(
                crate::disagg::KvImport::new(Arc::from(&b"h"[..])),
            ))),
            max_new_tokens: 8,
            ..Request::default()
        }
    }

    /// An imported row decodes the last prompt token over the `L-1` tokens the
    /// import delivered: the step a colocated prefill's last token runs.
    #[test]
    fn an_imported_row_feeds_its_last_prompt_token() {
        let req = imported(&[10, 11, 12, 13]);
        assert!(!req.needs_prefill());
        assert_eq!(&*req.active_tokens(), &[13]);
        assert_eq!(req.cached_token_count(), 3);
        assert_eq!(req.uncached_len(), 1);
    }

    #[test]
    fn the_first_sampled_token_ends_the_prompt_tail() {
        let mut req = imported(&[10, 11, 12, 13]);
        req.append_sampled(99);
        assert!(!req.pending_prompt_tail);
        assert_eq!(&*req.active_tokens(), &[99]);
        assert_eq!(req.cached_token_count(), 4);
    }

    /// Undoing the only token puts the row back where the import left it: the
    /// last prompt token's KV is about to be rewritten by the same step.
    #[test]
    fn undoing_the_first_token_owes_the_prompt_tail_again() {
        let mut req = imported(&[10, 11, 12, 13]);
        req.append_sampled(99);
        assert_eq!(req.undo_last_generated(), Some(99));
        assert!(req.feeds_prompt_tail());
        assert_eq!(&*req.active_tokens(), &[13]);
        assert_eq!(req.cached_token_count(), 3);
    }

    #[test]
    fn undo_on_a_colocated_row_never_invents_a_prompt_tail() {
        let mut req = Request {
            prompt_tokens: smallvec![1, 2],
            processed_prompt_tokens: 2,
            ..Request::default()
        };
        req.append_sampled(5);
        req.undo_last_generated();
        assert!(!req.pending_prompt_tail);
    }

    /// A preempted import re-prefills its whole prompt; the stale flag must not
    /// change what that prefill feeds or counts.
    #[test]
    fn a_re_prefilling_import_ignores_its_prompt_tail_flag() {
        let mut req = imported(&[10, 11, 12, 13]);
        req.processed_prompt_tokens = 0;
        assert!(req.needs_prefill());
        assert_eq!(&*req.active_tokens(), &[10, 11, 12, 13]);
        assert_eq!(req.cached_token_count(), 0);
    }
}
