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
//! `HuggingFace` model ID → [`ModelParams`] lookup.
//!
//! Direct port of `InferenceEngine/ModelRegistry.{h,cpp}` from the C++
//! prototype. Single place where model-specific parameters live; neither
//! [`crate::config`] nor CLI tools embed per-model knowledge.

use std::num::NonZeroUsize;

use smallvec::{SmallVec, smallvec};
use tracing::error;

use crate::{
    config::{
        DispatchMetadataSchema, ExtraInputKind, ExtraInputSpec, IndexerScratchGeometry,
        InputSlotMap, KVCacheConfig, KvAttn, KvQuant, KvStorage, ModelParams, PartitionPolicy,
        RingKernels, RingPoolConfig, SpecAlgorithm, StatePoolConfig, StatePoolSlots,
        TailRingConfig, VisionDevicePolicy, VisionFamily, WeightAdaptation,
    },
    dtype::Dtype,
};

type BuilderFn = fn(&str) -> ModelParams;

/// Token metadata and the stable preprocessing profile key for served images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionDescriptor {
    pub tokens: MultimodalTokens,
    pub profile: &'static str,
}

/// Special token ids one modality's tokenized prompt spans are built from: an
/// optional begin marker, one soft-token placeholder per embedding row, and
/// an optional end marker. The engine scans `soft_token_id` runs to locate
/// where the modality's embeddings land; the markers delimit the run but are
/// ordinary prompt tokens to the language model.
///
/// Values must match the checkpoint's `config.json` and the `multimodal`
/// crate's span constants — the router builds spans from the same ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModalityTokens {
    /// Placeholder id repeated once per embedding row.
    pub soft_token_id: i64,
    /// Begin marker preceding each placeholder run, when present.
    pub begin_token_id: Option<i64>,
    /// End marker following each placeholder run, when present.
    pub end_token_id: Option<i64>,
}

/// Per-modality special-token metadata for a multimodal model. Each served
/// modality carries its own full id triple rather than sharing one marker
/// pair, so a family may give a modality its own markers. Gemma-4, Qwen3.5 and
/// MiniMax-M3 all wrap video runs in the image begin/end markers (M3's
/// vocabulary has begin/end-of-video tokens, but MAX never emits them). Audio
/// slots in later as a third field. The soft-token ids are always distinct
/// across modalities (a video frame's pooled budget differs from a still
/// image's), so a run of one is never mistaken for a run of the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultimodalTokens {
    /// Still-image token ids.
    pub image: ModalityTokens,
    /// Video-frame token ids, when the family serves video. `None` makes
    /// "video requested against an image-only model" a typed rejection
    /// rather than a silent mis-scan.
    pub video: Option<ModalityTokens>,
    /// The markers that open and close a whole clip, around its frame runs,
    /// for a family whose frames carry the image soft-token id
    /// ([`Self::video_runs_share_image_token`]). `None` for every family with
    /// a soft-token id of its own for video.
    pub video_span: Option<ClipSpanTokens>,
}

/// The tokens that delimit one video clip in the prompt, apart from the
/// begin/end markers around each frame run ([`ModalityTokens`]): GLM-5.3-Flash's
/// `<|begin_of_video|>` and `<|end_of_video|>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipSpanTokens {
    /// Opens a clip.
    pub begin_token_id: i64,
    /// Closes a clip.
    pub end_token_id: i64,
}

impl MultimodalTokens {
    /// Whether video frame runs carry the image soft-token id, rather than
    /// having a soft-token id of their own, as GLM-5.3-Flash's frames reuse
    /// `<|image|>`. A pipeline artifact declares the clip span for such a
    /// model in `vision_config.json`'s `video_clip_markers`.
    #[must_use]
    pub fn video_runs_share_image_token(&self) -> bool {
        self.video
            .is_some_and(|video| video.soft_token_id == self.image.soft_token_id)
    }

    /// The clip span the prompt scan tracks, when frames share the image id and
    /// the family declares the span. Without the span a shared id cannot be
    /// told apart, so the scan stays id-only: an image run is an image run, and
    /// a clip is refused as a run-kind mismatch rather than every image.
    #[must_use]
    pub fn video_scan_span(&self) -> Option<ClipSpanTokens> {
        self.video_span
            .filter(|_| self.video_runs_share_image_token())
    }
}

/// The runtime adapter selected by the drafter's registered ABI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecBackend {
    #[default]
    Standard,
    Block,
    MiniMaxM3Dspark,
}

impl SpecBackend {
    /// Whether the adapter captures its own steps under EP whatever
    /// `ep_graph_capture_supported` says. M3.1's is qualified through that
    /// flag for its spec layout instead.
    #[must_use]
    pub fn captures_under_ep(self) -> bool {
        matches!(self, Self::Block)
    }

    /// Whether the adapter runs every overlapped launch through the in-place
    /// feed, with no eager feed chain, so overlap needs that helper at any
    /// tensor-parallel degree. Mirrors the adapters' own
    /// `feeds_in_place_only` in `engine-rt`.
    #[must_use]
    pub fn feeds_in_place_only(self) -> bool {
        matches!(self, Self::Block)
    }

    /// Whether the adapter's fused graph is a block draft: the drafter
    /// proposes a whole block per step, and its sampled arm emits no
    /// per-draft confidence scores.
    #[must_use]
    pub fn is_block_draft(self) -> bool {
        matches!(self, Self::Block | Self::MiniMaxM3Dspark)
    }

    /// Whether the adapter's fused graph keeps per-row penalty state.
    ///
    /// A backend-level answer, and a coarse one: every block- and
    /// `DSpark`-family graph built on MAX's block driver takes no penalty
    /// inputs (its `logit_penalties` switch raises for a block draft —
    /// `max/python/max/pipelines/speculative/config.py`), yet the block
    /// backends report `true` here because their entries admitted penalized
    /// requests before the question was asked, and an entry's admission is not
    /// this method's to change.
    #[must_use]
    pub fn takes_penalties(self) -> bool {
        !matches!(self, Self::MiniMaxM3Dspark)
    }

    /// Whether `engine-rt` drives this backend at all. A drafter that is
    /// registry-advertised but not yet served marks its backend here, so a
    /// spec boot that resolves to it is refused
    /// ([`crate::config::Config::validate_spec_compatibility`]) rather than
    /// silently serving without speculation. No backend is pending today, so
    /// this is the guard the next advertised-but-unserved backend lands in.
    #[must_use]
    pub const fn runtime_pending(self) -> bool {
        false
    }
}

/// The source a drafter's graph fills the per-position draft scores
/// member from: a mounted checkpoint confidence head, or its own biased
/// sampling logits head-free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftScoreSource {
    Head,
    HeadFree,
}

impl DraftScoreSource {
    /// Every source, for parsing and refusal messages.
    pub const ALL: [Self; 2] = [Self::Head, Self::HeadFree];

    /// The sidecar's and the export flag's spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Head => "head",
            Self::HeadFree => "head_free",
        }
    }
}

/// Where an entry's `--spec-algorithm mtp` drafter comes from. The MTP
/// adapter choice and prompt-boundary replay read it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MtpDrafter {
    /// The entry has no MTP drafter, so config refuses `mtp`. The default, so
    /// params built outside the registry must name the drafter they test.
    #[default]
    None,
    /// The generic MTP adapter on the export's own fused graph.
    Generic,
    /// GLM-5.3-Flash's fused graph (`glm5_next_with_mtp_graph`): the MTP layer
    /// is one more layer of the target's MLA, indexer and tail-ring caches,
    /// and the KDA state rolls back through the verify ring. Its head reads
    /// each position's successor as a `NextN` head does, but a prompt
    /// boundary is not replayed: the replay would feed the recurrence its
    /// boundary token twice. The draft's cache row at a chunk boundary then
    /// holds the step's bonus token, as MAX's does, which costs acceptance
    /// and not correctness.
    GlmNext,
}

/// Whether a drafter's fused graph takes the step's image rows, which its
/// adapter then feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecGraphVision {
    /// The graph takes no image rows.
    No,
    /// Every export of the graph takes them.
    Always,
    /// An export takes them when its sidecar declares the image inputs
    /// ([`crate::config::sidecar_declares_image_inputs`]): an export of a
    /// checkpoint without a vision tower declares none.
    WhenExported,
}

impl SpecGraphVision {
    /// Whether an export takes the image rows, given whether its sidecar
    /// declares the image inputs.
    #[must_use]
    pub fn takes_images(self, declared: bool) -> bool {
        match self {
            Self::No => false,
            Self::Always => true,
            Self::WhenExported => declared,
        }
    }
}

/// Registry declaration for a block drafter, independent of weight adaptation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent per-drafter capabilities
pub struct DrafterDescriptor {
    pub backend: SpecBackend,
    pub spec_graph_vision: SpecGraphVision,
    /// Whether non-greedy rows may ride the fused spec path.
    pub supports_nongreedy: bool,
    /// The block width this drafter was trained to draft (anchor included
    /// when it does not sample from its anchor slot).
    pub block_size: usize,
    /// Whether this drafter supports exports with a smaller block width.
    /// The export's tensors and sidecar must match the requested width;
    /// support does not imply identical proposals across different widths.
    pub supports_block_truncation: bool,
    /// Whether a decode step may verify fewer than K of the block's proposals
    /// (`--num-speculative-tokens-per-batch-size`) while the drafter still
    /// proposes K for the next step; declared only where checked end to end.
    pub supports_narrow_verify: bool,
    /// Whether a verify step may check a per-row prefix of the K proposals that
    /// the graph chooses from draft scores; declared only where checked end to end.
    pub supports_per_row_verify: bool,
    /// The score sources this drafter's graph can fill the per-position
    /// draft scores member from. The spec MEF sidecar's
    /// `draft_score_source` key pairs against this capability
    /// (`crate::config::spec_confidence_outputs`): an export declaring a
    /// source is admitted only when its graph computes it.
    pub score_sources: &'static [DraftScoreSource],
    /// Whether the drafter samples a token from its anchor slot too, so its
    /// block holds K proposals rather than K - 1.
    pub samples_from_anchor: bool,
    pub kv_layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Whether the drafter's cache is pinned to bf16 whatever
    /// `--kv-cache-dtype` says: true for a drafter whose own projections fill
    /// it, false for one that caches the target's latent in the target's
    /// dtype.
    pub kv_dtype_pinned: bool,
    /// Whether K must equal the drafter's trained block width: the block
    /// slots draft at fixed positions, anchor included, so a step at any
    /// other width drafts and verifies positions the drafter never saw.
    pub pins_k_to_block: bool,
    pub sliding_window: Option<usize>,
    /// The `--spec-algorithm` names this drafter serves under, in registry
    /// data rather than model-name checks: `--spec-algorithm` selects one
    /// of them, and the MEF sidecar's `speculative_method` must name one of
    /// them too. More than one name means the SAME fused graph ships under
    /// both — the algorithm names a graph family, and aliases name one
    /// family (M3.1's `DSpark` graph was first exported as `dflash`, while
    /// MAX's production method name for it is `dspark`). A single name pins
    /// the drafter to it.
    pub methods: &'static [SpecAlgorithm],
    /// The drafter files an export records and boot re-hashes
    /// ([`crate::drafter_provenance`]); empty for the backends whose exports
    /// record none.
    pub drafter_files: &'static [&'static str],
}

impl DrafterDescriptor {
    fn kv_group(self) -> KVCacheConfig {
        // A K+V group with the default split-K record. Whether
        // `--kv-cache-dtype` rewrites the cache dtype is the descriptor's
        // `kv_dtype_pinned`: a drafter whose own projections fill the cache
        // pins bf16 whatever the target's dtype.
        KVCacheConfig {
            num_layers: self.kv_layers,
            num_kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            dtype: Dtype::Bfloat16,
            dtype_pinned: self.kv_dtype_pinned,
            storage: KvStorage::paged(self.sliding_window),
            ..KVCacheConfig::default()
        }
    }

    /// Whether `algorithm` is one of this drafter's [`Self::methods`], the
    /// one question [`spec_drafter`] answers for the CLI selection.
    fn serves_method(self, algorithm: SpecAlgorithm) -> bool {
        self.methods.contains(&algorithm)
    }
}

/// The verify-width capabilities of an entry's `mtp` drafter, the same
/// meaning as the [`DrafterDescriptor`] fields of the same names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyWidthCaps {
    pub supports_narrow_verify: bool,
    pub supports_per_row_verify: bool,
    /// The score sources the drafter's graph can fill the
    /// per-position draft scores member from, the same meaning as
    /// [`DrafterDescriptor::score_sources`].
    pub score_sources: &'static [DraftScoreSource],
}

impl VerifyWidthCaps {
    /// The declaration of an entry whose `mtp` drafter was not checked.
    pub const NONE: Self = Self {
        supports_narrow_verify: false,
        supports_per_row_verify: false,
        score_sources: &[],
    };
}
/// The names M3.1's `DSpark` graph ships under: `dspark` is MAX's and
/// production's method name for the pairing (mammoth's `minimax-m31-dspark`
/// launches it with `--speculative-method dspark`), and `dflash` is the name
/// the first exports, benchmark scripts and parity harnesses used.
const M3_DSPARK_METHODS: &[SpecAlgorithm] = &[SpecAlgorithm::Dspark, SpecAlgorithm::Dflash];

/// The M3 `DSpark` drafter's attention window (`dspark/config.json`
/// `sliding_window`).
const M3_DRAFTER_WINDOW: usize = 4096;

/// The strict sibling of [`M3_DRAFTER`] for the EP8/DP2 entry: the
/// same `dspark` graph and geometry, served under `dspark` alone and
/// serves matching exports at any positive width up to the trained block
/// while retaining the EP entry's canonical `dspark` name.
const M3_EP8_DP2_METHODS: &[SpecAlgorithm] = &[SpecAlgorithm::Dspark];

/// Narrow and per-row verify are declared: the adaptive-width exports were
/// checked serving ladders below the trained block with per-row acceptance,
/// and the graph fills its per-position draft scores from the head-free
/// source alone.
const M3_EP8_DP2_DRAFTER: DrafterDescriptor = DrafterDescriptor {
    backend: SpecBackend::MiniMaxM3Dspark,
    spec_graph_vision: SpecGraphVision::Always,
    supports_nongreedy: true,
    block_size: 7,
    supports_block_truncation: true,
    supports_narrow_verify: true,
    supports_per_row_verify: true,
    samples_from_anchor: true,
    score_sources: &[DraftScoreSource::HeadFree],
    kv_layers: 5,
    kv_heads: 4,
    head_dim: 128,
    kv_dtype_pinned: true,
    pins_k_to_block: false,
    sliding_window: Some(M3_DRAFTER_WINDOW),
    methods: M3_EP8_DP2_METHODS,
    drafter_files: crate::drafter_provenance::MINIMAX_M3_DSPARK_DRAFTER_FILES,
};

/// MiniMax-M3.1's `DSpark` drafter (`dspark/config.json`): five M3 blocks,
/// 4 KV heads at head dim 128, sliding window 4096, in the target's absolute
/// positions and page size. Pinned bf16: MAX allocates the drafter's leaf in
/// bf16 whatever the target's `--kv-cache-dtype`. The graph masks attention
/// to the last 4096 positions, so the drafter's leaf is a 4096-token window:
/// slid-out pages go back to the shared pool as evictable cache, where they
/// still serve prefix restores until memory pressure reclaims them.
///
/// Narrow and per-row verify are declared: the adaptive-width exports were
/// checked serving ladders below the trained block with per-row acceptance,
/// and the graph fills its per-position draft scores from the head-free
/// source alone.
const M3_DRAFTER: DrafterDescriptor = DrafterDescriptor {
    backend: SpecBackend::MiniMaxM3Dspark,
    spec_graph_vision: SpecGraphVision::No,
    supports_nongreedy: true,
    block_size: 7,
    supports_block_truncation: true,
    supports_narrow_verify: true,
    supports_per_row_verify: true,
    samples_from_anchor: true,
    score_sources: &[DraftScoreSource::HeadFree],
    kv_layers: 5,
    kv_heads: 4,
    head_dim: 128,
    kv_dtype_pinned: true,
    pins_k_to_block: false,
    sliding_window: Some(M3_DRAFTER_WINDOW),
    methods: M3_DSPARK_METHODS,
    drafter_files: crate::drafter_provenance::MINIMAX_M3_DSPARK_DRAFTER_FILES,
};

/// `DSpark` alone: the graph family's only name.
const DSPARK_ONLY: &[SpecAlgorithm] = &[SpecAlgorithm::Dspark];

/// MiniMax-M3 multimodal token ids (`added_tokens.json`: `]<]image[>[`
/// 200025, `]<]video[>[` 200026, `]<]start of image[>[` 200029,
/// `]<]end of image[>[` 200030; the same in every M3 and M3.1 checkpoint).
/// MAX's tokenizer wraps image runs and video frame-group runs alike in the
/// image markers. Video runs scan on the video soft-token id, so a clip's
/// runs can never be consumed as image runs.
const MINIMAX_M3_MULTIMODAL_TOKENS: MultimodalTokens = MultimodalTokens {
    image: ModalityTokens {
        soft_token_id: 200_025,
        begin_token_id: Some(200_029),
        end_token_id: Some(200_030),
    },
    video: Some(ModalityTokens {
        soft_token_id: 200_026,
        begin_token_id: Some(200_029),
        end_token_id: Some(200_030),
    }),
    video_span: None,
};

#[allow(clippy::struct_excessive_bools)] // independent per-model capabilities
struct RegistryEntry {
    id: &'static str,
    make: BuilderFn,
    /// Whether this model's tensor-parallel ABI is verified for multi-device serving.
    tp_servable: bool,
    /// Whether this model may serve under expert parallelism (`--ep`): its
    /// graph declares the EP extra-input tail and its EP ABI is the bring-up
    /// target of `max/mach/docs/expert-parallelism.md`. Entries whose `input_slots` declare
    /// EP extras MUST set this; the EP gate rejects everything else.
    ep_servable: bool,
    /// The device counts this entry is verified to serve at, TP or EP;
    /// [`ANY_DEVICE_COUNT`] leaves the count to the TP and EP gates alone.
    /// A model whose weights or kernels only fit or dispatch at some counts
    /// lists them, so boot refuses the rest before it loads anything rather
    /// than failing mid-load or serving a layout nobody measured.
    verified_device_counts: &'static [usize],
    /// Whether a state-pool model's fused spec graph carries the recurrent
    /// state pool and rewinds it after verify. Only consulted for entries that
    /// declare a [`StatePoolConfig`](crate::config::StatePoolConfig); a purely
    /// attention model rolls back by moving a KV length pointer and needs
    /// nothing here. Setting it asserts three things about the model's spec
    /// MEF and the executor path that drives it: the state-pool inputs are in
    /// the spec slot layout, a newly claimed slot is zeroed before the spec
    /// path returns, and a partial acceptance restores the state to the
    /// accepted length.
    spec_state_rollback: bool,
    /// Whether [`StatePoolConfig`](crate::config::StatePoolConfig) describes
    /// the model's WHOLE recurrent state, so copying those buffers is a
    /// complete, resumable checkpoint of the recurrence at a token boundary.
    /// That is what lets prefix caching apply to a pooled model at all (see
    /// the old checkpoint table); without it a hit would resume from a
    /// state missing whatever the graph keeps elsewhere, and produce fluent,
    /// wrong output. Only consulted for entries that declare a pool — a purely
    /// attention model prefix-matches on content-addressed pages alone.
    state_prefix_match: bool,
    /// Whether the model's speculative draft head ships INSIDE the target
    /// checkpoint (GLM-5.2's `NextN` layer) rather than in a
    /// separate repository. The spec adapter for such a model loads its draft
    /// weights from `--weights` and never reads `--spec-model-path`, so that
    /// flag stops being a precondition for spec. Independent of
    /// [`Self::spec_state_rollback`]: where the draft lives and whether the
    /// fused graph rewinds a state pool are different questions.
    ///
    /// It answers "does a spec boot skip `--spec-model-path`", not "are the
    /// drafter's tensors in the target checkpoint", and the two come apart:
    /// an entry whose binder reads the draft path to verify the drafter keeps
    /// it required. An entry sets it only when nothing reads the draft path.
    spec_self_draft: bool,
    /// Speculative algorithms this model may be served with
    /// (`--spec-algorithm`). Identity, not capability: which fused-graph
    /// family and runtime adapter the model has an ABI for, checked at
    /// startup against the CLI selection and the spec MEF's sidecar. Every
    /// entry lists [`SpecAlgorithm::Mtp`] — whether a fused MTP MEF actually
    /// exists for the model is an artifact question the adapter's arity
    /// validation answers, not a registry axis — and an entry adds another
    /// algorithm only once its adapter is wired and validated.
    spec_algorithms: &'static [SpecAlgorithm],
    drafter: Option<&'static DrafterDescriptor>,
    /// Where the `mtp` drafter comes from, copied to
    /// [`ModelParams::mtp_drafter`].
    mtp_drafter: MtpDrafter,
    /// Whether boot refuses, rather than warns about, anything short of a
    /// proven load: an unconsumed quantization scale or a missing
    /// weight-registry contract, a sampler MEF that cannot carry the
    /// padding-row bound, and a spec MEF that does not declare
    /// `bitmask_acceptance`. `false` for every entry that predates it.
    strict_load: bool,
    /// Whether the plain decode graph captures under expert parallelism at
    /// one data-parallel replica, where the EP gates otherwise refuse (or
    /// relax a defaulted) capture. Overlap with that capture is qualified only
    /// for [`EP_DECODE_CAPTURE_OVERLAP_ENTRIES`]. See
    /// [`crate::config::captures_ep_decode_at_dp1`].
    ep_decode_capture_at_dp1: bool,
    /// The algorithms whose mixed batches may verify drafts
    /// (`--enable-spec-decode-mixed-batches`): the graph commits per row and
    /// accepts none of a prompt row's MAGIC drafts. Config refuses one the
    /// entry does not serve.
    spec_mixed_verify: &'static [SpecAlgorithm],
    /// Image tokens and preprocessing profile; None means the entry serves text only.
    vision: Option<VisionDescriptor>,
    /// Vision execution modes and device counts admitted at startup.
    vision_device_policy: VisionDevicePolicy,
}

/// Every device count the TP and EP gates admit: the default for entries
/// that predate [`RegistryEntry::verified_device_counts`].
const ANY_DEVICE_COUNT: &[usize] = &[];
const DEFAULT_VISION_DEVICE_POLICY: VisionDevicePolicy = VisionDevicePolicy {
    ep_base: false,
    ep_spec: &[],
    verified_counts: &[],
};

/// The legacy default every entry starts from: MTP was the only algorithm
/// before the identity existed, so listing it everywhere keeps existing
/// recipes booting unchanged.
const MTP_ONLY: &[SpecAlgorithm] = &[SpecAlgorithm::Mtp];

/// MiniMax-M3.1's set: `dspark` is the method name MAX's production configs
/// launch the pairing with (mammoth's `minimax-m31-dspark`), `dflash` is the
/// name its first exports and the benchmark/parity scripts used, and both
/// name the SAME fused graph — one [`DrafterDescriptor`] whose
/// [`DrafterDescriptor::methods`] lists the pair.
const MTP_DSPARK_AND_DFLASH: &[SpecAlgorithm] = &[
    SpecAlgorithm::Mtp,
    SpecAlgorithm::Dspark,
    SpecAlgorithm::Dflash,
];

/// MiniMax-M3.1's TP entry, the only one whose layers the `DSpark` drafter's
/// taps (target layers 3, 17, 31, 45, 59) exist in.
const MINIMAX_M3_1_TP: &str = "modular/MiniMax-M3.1-preview-tp";

/// M3.1's EP8/DP8 preview export, the M3 family's eight-replica layout.
pub(crate) const M3_EP8_DP8_ENTRY: &str = "modular/MiniMax-M3.1-preview-ep8-dp8";

/// The entries whose plain decode capture under expert parallelism at DP1
/// also runs under `--overlap`: the in-place realize helper feeds each step's
/// tokens on the device, and greedy output matches sync token for token.
/// A spec boot of a listed entry is not covered.
pub(crate) const EP_DECODE_CAPTURE_OVERLAP_ENTRIES: &[&str] = &[];

// Base and instruction-tuned (`-it` / `-Instruct`) checkpoints of a model
// share architecture, tokenizer, and EOS tokens; only the weight *values*
// differ (loaded separately via `--weights`). So each pair aliases the same
// per-architecture builder — the registry only encodes shape, never weights.

const REGISTRY: &[RegistryEntry] = &[
    RegistryEntry {
        // TODO(MXSERV-985): GLM-5.3-Flash's pipeline-stage prefill stays on this
        // entry until Mach can boot pipeline stages from an artifact. It is
        // the base each stage cuts down (`pipeline/startup.rs`), not a served
        // model: Flash serves from its `max export` artifact. NVIDIA's NVFP4
        // checkpoint, TP4 attention and EP4 experts at DP1.
        id: GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
        make: make_glm_5_3_flash_nvfp4,
        tp_servable: false,
        ep_servable: true,
        verified_device_counts: &[4],
        // The fused MTP graph's verify records each KDA token's update in the
        // ring leaf and folds the accepted prefix into the live pools, and
        // defers the indexers' tail seeds to the accepted prefix too
        // (`glm5_next/spec_state.py`).
        spec_state_rollback: true,
        // The graph keeps nothing across steps outside the paged caches and the
        // three coupled leaves. The KDA conv window and recurrent state are the
        // whole recurrence, and the tail ring holds only an incomplete 4-token
        // pool, which a 128-token page boundary never has.
        state_prefix_match: true,
        // The MTP head is the checkpoint's own layer 45, exported with the
        // target as one graph (`glm5_next_with_mtp_graph`).
        spec_self_draft: true,
        spec_algorithms: MTP_ONLY,
        drafter: None,
        mtp_drafter: MtpDrafter::GlmNext,
        strict_load: false,
        ep_decode_capture_at_dp1: true,
        spec_mixed_verify: &[],
        vision: None,
        vision_device_policy: DEFAULT_VISION_DEVICE_POLICY,
    },
    RegistryEntry {
        // M3.1 with eight expert ranks and eight TP1 attention replicas, one
        // per device, exported with `--data-parallel-degree 8`.
        id: "modular/MiniMax-M3.1-preview-ep8-dp8",
        make: make_minimax_m3_1_ep8_dp8,
        tp_servable: false,
        ep_servable: true,
        verified_device_counts: &[8],
        spec_state_rollback: false,
        state_prefix_match: false,
        spec_self_draft: false,
        spec_algorithms: &[SpecAlgorithm::Dspark],
        drafter: Some(&M3_EP8_DP2_DRAFTER),
        mtp_drafter: MtpDrafter::None,
        strict_load: false,
        ep_decode_capture_at_dp1: false,
        spec_mixed_verify: DSPARK_ONLY,
        vision: Some(VisionDescriptor {
            tokens: MINIMAX_M3_MULTIMODAL_TOKENS,
            profile: "minimax-m3",
        }),
        vision_device_policy: VisionDevicePolicy {
            ep_spec: &[SpecAlgorithm::Dspark],
            ..DEFAULT_VISION_DEVICE_POLICY
        },
    },
    RegistryEntry {
        // MiniMax-M3.1 (compressed-tensors NVFP4 experts), text-only tensor parallelism with
        // replicated experts, validated on GPU against MAX Serve at this
        // layout. Without EP MAX applies M3.1's per-token NVFP4 activation
        // globals only on its EP path, so TP2 quantizes against the
        // checkpoint's 1.0 placeholders. See docs/models/minimax-m3.md.
        id: MINIMAX_M3_1_TP,
        make: make_minimax_m3_1_tp,
        // `DSpark` is admitted under both of its names: the fused M3 graph
        // (`minimax_m3_dspark_contract`) is served by
        // `MiniMaxM3DsparkSpecStepExecutor`, with greedy parity measured on
        // the c16 fixture at TP2. `dspark` is MAX's and production's method
        // name for the pairing (what gen_mef records in the sidecar);
        // `dflash` keeps the first exports and the parity scripts booting.
        // One graph, two names: `M3_DRAFTER.methods` holds both.
        tp_servable: true,
        ep_servable: false,
        verified_device_counts: ANY_DEVICE_COUNT,
        spec_state_rollback: false,
        state_prefix_match: false,
        spec_self_draft: false,
        spec_algorithms: MTP_DSPARK_AND_DFLASH,
        drafter: Some(&M3_DRAFTER),
        mtp_drafter: MtpDrafter::None,
        strict_load: false,
        ep_decode_capture_at_dp1: false,
        spec_mixed_verify: M3_DSPARK_METHODS,
        vision: None,
        vision_device_policy: DEFAULT_VISION_DEVICE_POLICY,
    },
    RegistryEntry {
        // M3.1's first 6 layers on one device: the dense-MLP layers 0-2 run
        // MSA and the indexer too, which no M3 slice exercises.
        id: "modular/MiniMax-M3.1-preview-6L",
        make: make_minimax_m3_1_6l,
        tp_servable: false,
        ep_servable: false,
        verified_device_counts: ANY_DEVICE_COUNT,
        spec_state_rollback: false,
        state_prefix_match: false,
        spec_self_draft: false,
        spec_algorithms: MTP_ONLY,
        drafter: None,
        mtp_drafter: MtpDrafter::None,
        strict_load: false,
        ep_decode_capture_at_dp1: false,
        spec_mixed_verify: &[],
        vision: Some(VisionDescriptor {
            tokens: MINIMAX_M3_MULTIMODAL_TOKENS,
            profile: "minimax-m3",
        }),
        vision_device_policy: VisionDevicePolicy {
            verified_counts: &[1],
            ..DEFAULT_VISION_DEVICE_POLICY
        },
    },
];

/// Whether the model's speculative draft ships inside the target checkpoint,
/// so spec needs no separate draft-weights path. See
/// [`RegistryEntry::spec_self_draft`]. Unknown ids are `false`: an unregistered
/// model has no adapter that could load a draft from the target.
#[must_use]
pub fn spec_draft_is_in_checkpoint(hf_model_id: &str) -> bool {
    REGISTRY
        .iter()
        .find(|e| e.id == hf_model_id)
        .is_some_and(|e| e.spec_self_draft)
}

/// Return [`ModelParams`] for the given `HuggingFace` model ID, or `None`
/// if the ID is not in the registry. Logs the list of known IDs on a
/// miss so callers can surface a useful error message.
///
/// Supported IDs (each accepts the base and instruction-tuned checkpoint):
/// - `modular/MiniMax-M3.1-preview-tp` (MiniMax-M3.1: MSA on every layer,
///   compressed-tensors NVFP4 experts; tensor-parallel without EP,
///   GPU-validated at TP2, with capture replay parity against eager
///   execution) and its 6-layer slice `modular/MiniMax-M3.1-preview-6L`,
///   GPU-validated on one device, whose vision tower the M3.1 pipeline
///   stages serve
/// - `modular/MiniMax-M3.1-preview-ep8-dp8` (eight expert ranks over eight
///   one-device attention replicas), the decoder of the M3.1 encoder-pull
///   deployment, which a pipeline artifact cannot serve yet
///
/// Deliberately absent:
/// - Gemma 4, which boots from a `max export` pipeline artifact
#[must_use]
pub fn params_for_id(hf_model_id: &str) -> Option<ModelParams> {
    for entry in REGISTRY {
        if entry.id == hf_model_id {
            let mut params = (entry.make)(hf_model_id);
            params.vision = entry.vision;
            params.vision_device_policy = entry.vision_device_policy;
            params.tp_servable = entry.tp_servable;
            params.ep_servable = entry.ep_servable;
            params.mtp_drafter = entry.mtp_drafter;
            params.spec_mixed_verify = entry.spec_mixed_verify;
            // Registry entries are programmer-authored constants; a
            // duplicate/overlapping slot here is a build-time bug, not
            // a runtime input. Validate once at lookup so the typed
            // error fires before the executor wires the bad map.
            params.input_slots.validate().unwrap_or_else(|err| {
                panic!("model registry entry {hf_model_id:?} has invalid input_slots: {err}")
            });
            if let Some(sampleable) = params.sampleable_vocab_size {
                assert!(
                    sampleable > 0 && sampleable <= params.vocab_size,
                    "model registry entry {hf_model_id:?} declares \
                     sampleable_vocab_size {sampleable} outside 1..={}",
                    params.vocab_size,
                );
                let eos_beyond = params
                    .eos_token_ids
                    .iter()
                    .find(|&&id| !crate::token::in_vocab(id, sampleable));
                assert!(
                    eos_beyond.is_none(),
                    "model registry entry {hf_model_id:?}: EOS token {eos_beyond:?} \
                     is not within the sampleable range 0..{sampleable}, so the \
                     model could never stop",
                );
            }
            for (g, kv) in params.kv_cache_configs.iter().enumerate() {
                kv.validate().unwrap_or_else(|err| {
                    panic!("model registry entry {hf_model_id:?} KV group {g} is invalid: {err}")
                });
                // The record's shape and the slots reserved for it are
                // declared separately, so they can drift. A map one slot
                // short of an MLA record does not fail loudly: it wires
                // every later input one position early. A group with no
                // record of its own — an indexer's scales, a spec
                // drafter's appended group — has nothing reserved that can
                // drift.
                if g < params.input_slots.kv_cache_group_start.len() {
                    let declared = kv.dispatch_metadata.kv_group_width();
                    assert_eq!(
                        params.input_slots.kv_group_width, declared,
                        "model registry entry {hf_model_id:?} KV group {g} declares a \
                         {declared}-slot record but the input map reserves {}",
                        params.input_slots.kv_group_width,
                    );
                }
                kv.validate_for_page_size(params.page_size)
                    .unwrap_or_else(|err| {
                        panic!(
                            "model registry entry {hf_model_id:?} KV group {g} is invalid \
                         at page size {}: {err}",
                            params.page_size,
                        )
                    });
            }
            if let Some(pool) = &params.state_pool {
                pool.validate().unwrap_or_else(|err| {
                    panic!("model registry entry {hf_model_id:?} state pool is invalid: {err}")
                });
                // A pool without recurrence and a run without a recurrent
                // pool are one fact declared twice; one alone wires a
                // recurrent pool the graph does not declare, or the reverse.
                let declared_state = params.input_slots.state_pool.map(|s| s.has_state());
                assert_eq!(
                    declared_state,
                    Some(pool.has_recurrence()),
                    "model registry entry {hf_model_id:?}: the state pool's recurrence \
                     and its input slots' layout disagree",
                );
                let declared = params.input_slots.state_pool.map(|s| s.num_layers);
                assert_eq!(
                    declared,
                    Some(pool.num_layers),
                    "model registry entry {hf_model_id:?}: the state pool declares \
                     {} layers but its input slots declare {declared:?}; the executor \
                     wires one buffer pair per layer, so a mismatch runs off the map",
                    pool.num_layers,
                );
            }
            return Some(params);
        }
    }

    let known: Vec<&str> = REGISTRY.iter().map(|e| e.id).collect();
    error!(model_id = hf_model_id, ?known, "unknown model ID");
    None
}

/// Every registered model id, in registry order.
pub fn registered_ids() -> impl Iterator<Item = &'static str> {
    REGISTRY.iter().map(|e| e.id)
}

/// The running list of registry ids whose graph declares no signal buffer on
/// one device and, under tensor parallelism, appends one per device after
/// every declared input. [`ModelParams::expanded_input_slots`] places their
/// signal run at the expanded map's tail; every other model keeps the
/// [`InputSlotMap::device_major`] layout, signal run in template order.
///
/// Add an entry when a new export lays its signal buffers out this way (today,
/// the GLM-5.3-Flash base builds of MAX's `ModuleV3` pipeline). Its template must
/// leave `signal_buffer`
/// unused. Its extra inputs, if any, stay ahead of the signals, as the graph
/// declares them. A `ModuleV3` export whose template declares its own signals
/// in tree order is not one: its graph keeps the declared layout at every
/// device count.
pub const SIGNAL_BUFFERS_AFTER_INPUTS: &[&str] = &[GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY];

/// Whether `model_id` is on [`SIGNAL_BUFFERS_AFTER_INPUTS`].
#[must_use]
pub fn signal_buffers_after_inputs(model_id: &str) -> bool {
    SIGNAL_BUFFERS_AFTER_INPUTS.contains(&model_id)
}

/// The device counts a registered model is verified to serve at; empty for
/// any count (and for unknown ids). See
/// [`RegistryEntry::verified_device_counts`].
#[must_use]
pub fn verified_device_counts(hf_model_id: &str) -> &'static [usize] {
    REGISTRY
        .iter()
        .find(|e| e.id == hf_model_id)
        .map_or(ANY_DEVICE_COUNT, |e| e.verified_device_counts)
}

/// Whether boot refuses anything short of a proven load for this model. See
/// [`RegistryEntry::strict_load`]. Unknown ids are `false`.
#[must_use]
pub fn requires_strict_load(hf_model_id: &str) -> bool {
    REGISTRY
        .iter()
        .any(|e| e.id == hf_model_id && e.strict_load)
}

/// Whether decode captures under expert parallelism at one data-parallel
/// replica. See [`RegistryEntry::ep_decode_capture_at_dp1`]. Unknown ids are
/// `false`.
#[must_use]
pub fn ep_decode_capture_at_dp1(hf_model_id: &str) -> bool {
    REGISTRY
        .iter()
        .any(|e| e.id == hf_model_id && e.ep_decode_capture_at_dp1)
}

/// Configurations that serve slower with overlap scheduling, which is
/// otherwise on by default, and why. Overlap stays off for them unless
/// `--overlap` asks for it. Keyed by `--model-id`, which names the registry
/// entry or, for a pipeline artifact, the served model, and by the
/// speculative algorithm the slowdown was measured under (`None`: any boot).
const OVERLAP_OPT_OUTS: &[(&str, Option<SpecAlgorithm>, &str)] = &[(
    "modular/MiniMax-M3.1-preview-ep8-dp8",
    Some(SpecAlgorithm::Dspark),
    M3_1_OVERLAP_SLOWER,
)];

const M3_1_OVERLAP_SLOWER: &str = "measured slower with overlap: its \
     data-parallel speculative mixed steps drain the overlap chain";

/// Why overlap scheduling is off by default for `model_id` served with
/// `spec` (`None` without speculative decoding), if it opts out.
#[must_use]
pub fn overlap_opt_out(model_id: &str, spec: Option<SpecAlgorithm>) -> Option<&'static str> {
    OVERLAP_OPT_OUTS
        .iter()
        .find(|(id, algorithm, _)| *id == model_id && (algorithm.is_none() || *algorithm == spec))
        .map(|(_, _, why)| *why)
}

/// Returns whether a registered model's tensor-parallel ABI is verified.
#[must_use]
pub fn is_tp_servable(hf_model_id: &str) -> bool {
    REGISTRY
        .iter()
        .any(|e| e.id == hf_model_id && e.tp_servable)
}

/// Returns whether a registered model may serve under expert parallelism
/// (`--ep`): its graph declares the EP extra-input tail
/// (`max/mach/docs/expert-parallelism.md`).
#[must_use]
pub fn is_ep_servable(hf_model_id: &str) -> bool {
    REGISTRY
        .iter()
        .any(|e| e.id == hf_model_id && e.ep_servable)
}

/// Returns whether a model may be served with `--spec-algorithm
/// <algorithm>`. See [`RegistryEntry::spec_algorithms`]. An unregistered
/// id allows only MTP.
#[must_use]
pub fn model_supports_spec_algorithm(hf_model_id: &str, algorithm: SpecAlgorithm) -> bool {
    REGISTRY
        .iter()
        .find(|e| e.id == hf_model_id)
        .map_or(algorithm == SpecAlgorithm::Mtp, |e| {
            e.spec_algorithms.contains(&algorithm)
        })
}

/// Returns whether a registered state-pool model's spec path can roll its
/// recurrent state back after a partial acceptance. Always `false` for a model
/// with no state pool, where the question does not arise.
#[must_use]
pub fn supports_spec_state_rollback(hf_model_id: &str) -> bool {
    REGISTRY
        .iter()
        .any(|e| e.id == hf_model_id && e.spec_state_rollback)
}

/// Entries whose fused graph masks a mixed verify step's prompt rows at their
/// first sampled position, so a grammar row may ride a mixed verify step.
///
/// For MiniMax-M3.1, the scheduler stages all masks before
/// launch when a batch has a prefilling grammar row, after any grammar
/// predecessor commits; other grammar steps can keep gated masks. The adapter
/// currently refuses mixed overlap launches, so mixed verify runs synchronously.
const SPEC_MIXED_GRAMMAR: &[&str] = &["modular/MiniMax-M3.1-preview-ep8-dp8"];

/// Whether a mixed verify step on `hf_model_id` may carry grammar rows. The
/// scheduler masks a prompt row's first sampled position with its live grammar
/// state and walks no drafts for it; an entry lists itself only once its
/// adapter stages that mask and its graph samples a prompt row's token there.
#[must_use]
pub fn supports_spec_mixed_grammar(hf_model_id: &str) -> bool {
    SPEC_MIXED_GRAMMAR.contains(&hf_model_id)
}

/// Returns the extra KV group a registered model's fused spec MEF declares
/// beyond the base graph's groups, or `None` when the two agree. The draft
/// cache is a property of the algorithm's drafter, so the group is keyed on
/// `(model, algorithm)`.
///
/// The caller appends this group to [`ModelParams::kv_cache_configs`] when —
/// and only when — spec decode is enabled, so the base configuration keeps
/// its exported shape.
#[must_use]
pub fn spec_draft_kv_group(hf_model_id: &str, algorithm: SpecAlgorithm) -> Option<KVCacheConfig> {
    if let Some(drafter) = spec_drafter(hf_model_id, algorithm) {
        // A drafter with no layers of its own shares the target's banks.
        return (drafter.kv_layers > 0).then(|| drafter.kv_group());
    }
    None
}

/// The trained block of a block drafter whose verify width K is decoupled
/// from it, so `--num-speculative-tokens` does not imply the block. `None`
/// for every other `(model, algorithm)`: MTP has no block, and `DFlash2`'s
/// block is `K + 1` by construction. The scheduler reserves KV for the
/// drafter's writes past the verify from this block.
///
/// MiniMax-M3.1's `DSpark` drafter drafts a 7-wide block from its anchor, so
/// K = 7 verifies eight rows ([`spec_draft_samples_from_anchor`]).
#[must_use]
pub fn spec_draft_block_size(hf_model_id: &str, algorithm: SpecAlgorithm) -> Option<usize> {
    spec_drafter(hf_model_id, algorithm).map(|d| d.block_size)
}

/// Whether the drafter samples a token from its anchor slot too, so its block
/// holds K proposals rather than K - 1 and K verifies `K + 1 <= block + 1`
/// rows: the `DSpark` drafters (MiniMax-M3.1's with block 7 = K).
/// Such an export is checked by `check_anchor_block_spec_mef_sidecar`, since
/// the `K + 1 <= block` rule of [`spec_draft_block_size`]'s other drafters
/// would refuse it.
#[must_use]
pub fn spec_draft_samples_from_anchor(hf_model_id: &str, algorithm: SpecAlgorithm) -> bool {
    spec_drafter(hf_model_id, algorithm).is_some_and(|d| d.samples_from_anchor)
}

/// Whether matching smaller-block exports are supported by this drafter.
#[must_use]
pub fn spec_draft_supports_block_truncation(hf_model_id: &str, algorithm: SpecAlgorithm) -> bool {
    spec_drafter(hf_model_id, algorithm).is_some_and(|d| d.supports_block_truncation)
}

/// Whether a decode step may verify fewer of this drafter's K proposals than
/// it carries. See [`DrafterDescriptor::supports_narrow_verify`].
#[must_use]
pub fn spec_draft_supports_narrow_verify(hf_model_id: &str, algorithm: SpecAlgorithm) -> bool {
    verify_width_caps(hf_model_id, algorithm).supports_narrow_verify
}

/// Whether a verify step may check a per-row prefix of this drafter's K proposals.
/// See [`DrafterDescriptor::supports_per_row_verify`].
#[must_use]
pub fn spec_draft_supports_per_row_verify(hf_model_id: &str, algorithm: SpecAlgorithm) -> bool {
    verify_width_caps(hf_model_id, algorithm).supports_per_row_verify
}

/// The score sources the registered drafter's graph can emit beside its
/// drafts. The sidecar pairing
/// ([`crate::config::spec_confidence_outputs`]) refuses an export whose
/// declared source is outside this set.
#[must_use]
pub fn spec_draft_score_sources(
    hf_model_id: &str,
    algorithm: SpecAlgorithm,
) -> &'static [DraftScoreSource] {
    verify_width_caps(hf_model_id, algorithm).score_sources
}

/// The verify-width capabilities that serve `algorithm`: the drafter
/// descriptor's when one serves it, else none.
fn verify_width_caps(hf_model_id: &str, algorithm: SpecAlgorithm) -> VerifyWidthCaps {
    spec_drafter(hf_model_id, algorithm).map_or(VerifyWidthCaps::NONE, |drafter| VerifyWidthCaps {
        supports_narrow_verify: drafter.supports_narrow_verify,
        supports_per_row_verify: drafter.supports_per_row_verify,
        score_sources: drafter.score_sources,
    })
}

/// Returns the registered declaration for the selected drafter algorithm.
#[must_use]
pub fn spec_drafter(hf_model_id: &str, algorithm: SpecAlgorithm) -> Option<DrafterDescriptor> {
    // The drafter's own `methods` decides whether `algorithm` serves it, in
    // registry data rather than a per-model if-else: M3.1's DSpark graph
    // answers to both its names, and a single-name drafter only to its own.
    REGISTRY
        .iter()
        .find(|e| e.id == hf_model_id)
        .and_then(|e| e.drafter)
        .copied()
        .filter(|d| d.serves_method(algorithm))
}

/// KV groups the fused speculative graph adds after the target's groups.
#[must_use]
pub fn spec_draft_kv_groups(
    hf_model_id: &str,
    algorithm: SpecAlgorithm,
) -> SmallVec<[KVCacheConfig; 2]> {
    spec_draft_kv_group(hf_model_id, algorithm)
        .into_iter()
        .collect()
}

/// Trailing groups of `model`'s `kv_cache_configs` that belong to the fused
/// speculative graph's drafter: its [`spec_draft_kv_groups`], plus the scales
/// group each one that packs brings once the cache is packed NVFP4
/// ([`ModelParams::pack_kv_cache_fp4`] appends them after the drafts).
#[must_use]
pub fn spec_draft_group_count(model: &ModelParams, algorithm: SpecAlgorithm) -> usize {
    let drafts = spec_draft_kv_groups(&model.name, algorithm);
    let companions = if model
        .kv_cache_configs
        .iter()
        .any(KVCacheConfig::is_packed_fp4)
    {
        drafts
            .iter()
            .filter(|g| matches!(g.quant, KvQuant::Fp4 { .. }))
            .count()
    } else {
        0
    };
    drafts.len() + companions
}

/// KV groups a registered model's `kv_cache_configs` must hold under
/// MAX-backed spec: the base graph's groups plus the appended
/// [`spec_draft_kv_groups`], when the algorithm adds them. `None` for an
/// unregistered id, whose base group count is unknown.
#[must_use]
pub fn expected_spec_kv_groups(hf_model_id: &str, algorithm: SpecAlgorithm) -> Option<usize> {
    let entry = REGISTRY.iter().find(|e| e.id == hf_model_id)?;
    let base = (entry.make)(hf_model_id).kv_cache_configs.len();
    Some(base + spec_draft_kv_groups(hf_model_id, algorithm).len())
}

/// Whether the model's declared state pool is its whole recurrence, so a
/// checkpoint copy is resumable and prefix caching is sound for it. See
/// [`RegistryEntry::state_prefix_match`]. Unknown ids are `false`.
#[must_use]
pub fn supports_state_prefix_match(hf_model_id: &str) -> bool {
    REGISTRY
        .iter()
        .find(|e| e.id == hf_model_id)
        .is_some_and(|e| e.state_prefix_match)
}

pub(crate) fn debug_assert_admission_declarations(model: &ModelParams) {
    debug_assert!(
        REGISTRY
            .iter()
            .find(|entry| entry.id == model.name)
            .is_none_or(|entry| {
                (
                    model.tp_servable,
                    model.ep_servable,
                    model.vision_device_policy,
                ) == (
                    entry.tp_servable,
                    entry.ep_servable,
                    entry.vision_device_policy,
                )
            }),
        "registered model admission declarations differ from the registry: {}",
        model.name,
    );
}

/// Returns a registered model's per-modality special-token metadata, or
/// `None` when the model is unknown or served text-only.
#[must_use]
pub fn multimodal_tokens_for_id(hf_model_id: &str) -> Option<MultimodalTokens> {
    REGISTRY
        .iter()
        .find(|e| e.id == hf_model_id)
        .and_then(|e| e.vision.map(|vision| vision.tokens))
}

/// The registry entry GLM-5.3-Flash's pipeline stages start from: the NVFP4
/// checkpoint's caches and inputs, which each stage cuts to its own layers.
pub const GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY: &str =
    "modular/GLM-5.3-Flash-NVFP4-modulev3-pipeline-stage";

/// The name a GLM-5.3-Flash pipeline stage serves under: the `ModuleV3`
/// decoder's graph cut to one stage's layers, over
/// [`GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY`]'s paged groups and state pool sized
/// to the stage's slots. Its weights keep the decoder's `language_model.`
/// names.
pub const GLM_5_3_FLASH_PIPELINE_STAGE: &str = "glm-5.3-flash-pipeline-stage";

/// The graph's spellings for what the GLM-5.3-Flash checkpoint names
/// differently. Every weight, `lm_head` included, sits under
/// `language_model.`; quantized projections keep their checkpoint names.
fn glm_5_3_flash_weight_renames() -> SmallVec<[(String, String); 4]> {
    smallvec![
        // The checkpoint's only weight outside `model.language_model.`.
        (
            "lm_head.weight".to_string(),
            "language_model.lm_head.weight".to_string()
        ),
        (".hc_attn_".to_string(), ".hc_attn.hc_".to_string()),
        (".hc_ffn_".to_string(), ".hc_ffn.hc_".to_string()),
        ("_conv1d.weight".to_string(), "_conv1d".to_string()),
        (
            ".mlp.gate.weight".to_string(),
            ".mlp.gate.gate_score.weight".to_string()
        ),
        (
            ".self_attn.kv_a_layernorm.weight".to_string(),
            ".self_attn.kv_a_proj_layernorm".to_string()
        ),
        (
            ".self_attn.kv_b_proj.weight".to_string(),
            ".self_attn.kv_b_proj".to_string()
        ),
        (
            ".indexer.index_kpool_compress_gate".to_string(),
            ".indexer.index_kpool_compress_gate.weight".to_string()
        ),
    ]
}

/// GLM-5.3-Flash's single-device input slot template. A decoder built with the
/// vision tower declares the image embeddings and their token indices, one of
/// each per device, right after the tokens, which moves every later slot by
/// two; an older text-only export takes the registered decoder's
/// `DecoderInputs` order (`tokens`, `row_offsets`, `return_n_logits`).
fn glm_5_3_flash_input_slots(with_images: bool) -> InputSlotMap {
    const SPARSE_LAYERS: usize = 11;
    const KDA_LAYERS: usize = 34;
    // Two input tensors per template device: the embeddings and the indices.
    let shift = if with_images { 2 } else { 0 };
    let mut slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1 + shift,
        return_n_logits: 2 + shift,
        kv_cache_group_start: smallvec![3 + shift, 11 + shift],
        kv_group_width: InputSlotMap::MLA_KV_GROUP_WIDTH,
        kv_group_scales: smallvec![None, Some(2)],
        // Past the MLA record (8) and the scaled indexer record (11).
        state_pool: Some(StatePoolSlots::pooled_with_tail_from_devices(
            22 + shift,
            KDA_LAYERS,
            SPARSE_LAYERS,
            1,
        )),
        // Past the state run: conv, recurrent and tail pools with their row
        // ids.
        batch_context_length: 28 + shift,
        extra_inputs: smallvec![
            ExtraInputSpec {
                name: "ep_atomic_counters",
                kind: ExtraInputKind::EpAtomicCounters,
            },
            ExtraInputSpec {
                name: "ep_pointer_tensors",
                kind: ExtraInputKind::EpPointerTensors,
            },
        ],
        ..InputSlotMap::default()
    };
    if with_images {
        slots.image_embeddings = 1;
        slots.image_token_indices = 2;
    }
    slots
}

/// The axis the sidecar names the image embeddings' row count with.
const VISION_ROWS_AXIS: &str = "vision_merged_seq_len";

/// Whether an export's input-spec sidecar declares the decoder's image inputs:
/// slot 1 is the first device's image embeddings, a two-dimensional bfloat16
/// tensor as wide as the hidden state whose rows the sidecar names
/// `vision_merged_seq_len`, where a text-only export has `row_offsets` (a
/// `uint32` vector). A sidecar that records no axis names (an older export) is
/// judged by the dtype and width alone.
#[must_use]
pub fn sidecar_declares_image_inputs(sidecar: &serde_json::Value, hidden_size: usize) -> bool {
    let Some(input) = sidecar
        .get("inputs")
        .and_then(serde_json::Value::as_array)
        .and_then(|inputs| inputs.get(1))
    else {
        return false;
    };
    let named_as_vision = input
        .get("symbolic_shape")
        .and_then(serde_json::Value::as_array)
        .is_none_or(|axes| {
            axes.first().and_then(serde_json::Value::as_str) == Some(VISION_ROWS_AXIS)
        });
    named_as_vision
        && input.get("dtype").and_then(serde_json::Value::as_str) == Some("DType.bfloat16")
        && input
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|shape| {
                shape.len() == 2 && shape[1].as_u64() == u64::try_from(hidden_size).ok()
            })
}

/// GLM-5.3-Flash's caches and inputs, as `zai-org/GLM-5.3-Flash` (blockwise
/// FP8) from MAX's `ModuleV3` `Glm5NextForConditionalGeneration_ModuleV3`:
/// 45 layers, 34 KDA and 11 DSA sparse-MLA, under a four-stream mHC residual;
/// three dense MLPs, then `MoE` layers of 288 routed experts and one shared
/// expert. Text only: the vision tower's weights are left unloaded, and the
/// decoder's image inputs take the empty placeholders.
///
/// The cache tree has three children (`glm5_next/state_cache.py`):
/// the MLA latent, the k-pooled indexer (one FP8 key of
/// `index_head_dim / index_kpool` = 32 bytes per pool slot, one `float32`
/// scale per key, carried on the indexer's record as GLM-5.3's are), and the
/// recurrent state: the KDA conv and recurrent pools plus the k-pool tail ring
/// over the sparse layers.
/// The batch inputs take the registered decoder's `DecoderInputs` order:
/// `tokens`, then the image embeddings and their token indices, one of each
/// per device (the checkpoint ships a vision tower, so the decoder always
/// declares them), then `row_offsets` and `return_n_logits`. The context
/// length follows the cache tree, state included. The template is the
/// single-device run; verified slot for slot against a TP2/EP2 sidecar of 70
/// inputs (images 1..5, MLA 7..23, indexer 23..45, state 45..57, context
/// length 57, EP tail 58..68, signal buffers after the inputs).
fn make_glm_5_3_flash_fp8(id: &str) -> ModelParams {
    const SPARSE_LAYERS: usize = 11;
    const KDA_LAYERS: usize = 34;
    const Q_HEADS: usize = 64;
    let mla = KVCacheConfig {
        num_layers: SPARSE_LAYERS,
        num_kv_heads: 1,
        head_dim: 576,
        arity: 1,
        // Follows `--kv-cache-dtype`. An FP8 latent is unit-scale with no
        // scales group: MAX's sparse MLA op pairs it with the checkpoint's
        // BF16 `kv_b_proj`.
        dtype: Dtype::Bfloat16,
        // AMD sparse MLA sizes its own split; see [`PartitionPolicy::SelfSized`].
        dispatch_metadata: DispatchMetadataSchema {
            partition_policy: PartitionPolicy::SelfSized,
            ..DispatchMetadataSchema::mla()
        },
        attn: KvAttn::mla(Q_HEADS),
        ..Default::default()
    };
    let indexer = KVCacheConfig {
        // `index_head_dim` 128 pooled over `index_kpool` 4.
        head_dim: 32,
        dtype: Dtype::Float8E4M3fn,
        dtype_pinned: true,
        ..mla.clone()
    };
    let indexer_scales = KVCacheConfig {
        head_dim: 1,
        dtype: Dtype::Float32,
        dtype_pinned: true,
        quant: KvQuant::Scales,
        ..indexer.clone()
    };
    ModelParams {
        name: id.to_string(),
        kv_cache_configs: smallvec![mla, indexer, indexer_scales],
        page_size: 128,
        vocab_size: 154_880,
        // tokenizer.json has 154,856 ids. MAX's Flash build does not mask the
        // 24 padded `lm_head` rows, so the samplers' bound is the only guard.
        sampleable_vocab_size: Some(154_856),
        hidden_size: 4_096,
        // generation_config.json.
        eos_token_ids: smallvec![154_820, 154_827, 154_829],
        weight_name_prefixes: smallvec!["model.".to_string()],
        weight_name_replacements: glm_5_3_flash_weight_renames(),
        input_slots: glm_5_3_flash_input_slots(true),
        weight_adaptation: WeightAdaptation::Standard,
        state_pool: Some(StatePoolConfig {
            num_layers: KDA_LAYERS,
            // 3 * linear num_heads (64) * head_dim (128), split under TP.
            conv_dim: 24_576,
            // short_conv_kernel_size (4) - 1.
            conv_span: 3,
            num_heads: 64,
            head_dim: 128,
            state_dim: 128,
            // MAX's Flash state dtype: both KDA pools are float32.
            dtype: Dtype::Float32,
            // The verify ring of the fused MTP graph, declared only on a spec
            // boot whose sidecar resolves the ring rollback: one record per
            // KDA value head and verify position, padded so the ring's page
            // divides the live leaves' (`with_verify_ring`); K = 3 fits the
            // compiled ring length 4. The spec input check reads both back
            // from the sidecar.
            ring: Some(RingPoolConfig {
                num_key_heads: 64,
                kernels: RingKernels::Kda,
                ring_len: 4,
                record_stride: 384,
            }),
            tail: Some(TailRingConfig {
                num_layers: SPARSE_LAYERS,
                kpool: 4,
                head_dim: 128,
                dtype: Dtype::Bfloat16,
            }),
        }),
        vision_family: VisionFamily::default(),
        vision: None,
        served_model_id: Some("zai-org/GLM-5.3-Flash"),
        indexer_scratch_geometry: None,
        ..ModelParams::default()
    }
}

/// [`GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY`] — `nvidia/GLM-5.3-Flash-NVFP4`
/// (modelopt NVFP4 W4A4 on the dense MLPs and the routed experts) from the
/// same MAX build as [`make_glm_5_3_flash_fp8`], with the same caches and
/// inputs. Its attention, shared experts and MTP layer are BF16, so every
/// sparse-MLA projection loads as a bare tensor, where the FP8 checkpoint
/// leaves only `kv_b_proj` bare.
fn make_glm_5_3_flash_nvfp4(id: &str) -> ModelParams {
    let mut model = make_glm_5_3_flash_fp8(id);
    model
        .weight_name_replacements
        .extend(
            ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa"].map(|projection| {
                (
                    format!(".self_attn.{projection}.weight"),
                    format!(".self_attn.{projection}"),
                )
            }),
        );
    model.served_model_id = Some("nvidia/GLM-5.3-Flash-NVFP4");
    model
}

/// The layers the MTP layer adds to the target's own caches under `--spec`,
/// for an entry whose fused graph keeps its drafter there rather than in
/// appended draft groups ([`spec_draft_kv_groups`]). GLM-5.3-Flash's MTP layer
/// is a sparse-MLA layer: one more layer of the MLA latent, the indexer keys
/// and scales, and the k-pool tail ring (`cache_layer_idx` 11).
#[must_use]
pub fn spec_target_draft_layers(hf_model_id: &str, algorithm: SpecAlgorithm) -> usize {
    usize::from(
        matches!(hf_model_id, GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY)
            && algorithm == SpecAlgorithm::Mtp,
    )
}

/// Grows `model`'s caches by [`spec_target_draft_layers`], the in-tree half of
/// a spec boot's geometry; [`spec_draft_kv_groups`] is the appended half.
/// Every target KV group and the tail ring take the layer. The KDA pools do
/// not: the MTP layer has no recurrence.
pub fn grow_spec_target_layers(model: &mut ModelParams, algorithm: SpecAlgorithm) {
    let extra = spec_target_draft_layers(&model.name, algorithm);
    if extra == 0 {
        return;
    }
    for group in &mut model.kv_cache_configs {
        group.num_layers += extra;
    }
    if let Some(tail) = model.state_pool.as_mut().and_then(|p| p.tail.as_mut()) {
        tail.num_layers += extra;
    }
}

/// M3's three-dense, 57-MSA layout with the EP8 inputs: the data-parallel
/// splits and host row offsets ahead of the image inputs, and the EP buffers
/// last. M3.1's EP8 graph keeps these input slots.
fn minimax_m3_ep8_inputs(id: &str) -> ModelParams {
    let mut model = minimax_m3_with(id, 3, 57);
    model.vision_family = VisionFamily::MiniMaxM3;
    let slots = &mut model.input_slots;
    slots.data_parallel_splits = 4;
    slots.host_row_offsets = 5;
    slots.image_embeddings += 2;
    slots.image_token_indices += 2;
    slots.signal_buffer += 2;
    for start in &mut slots.kv_cache_group_start {
        *start += 2;
    }
    slots.extra_inputs.extend([
        ExtraInputSpec {
            name: "ep_atomic_counters",
            kind: ExtraInputKind::EpAtomicCounters,
        },
        ExtraInputSpec {
            name: "ep_pointer_tensors",
            kind: ExtraInputKind::EpPointerTensors,
        },
    ]);
    model
}

/// MiniMax-M3.1 at EP8/DP8: MSA and the indexer on all 60 layers, so no
/// dense group (config.json `sparse_attention_freq` is all ones), over eight
/// one-device attention replicas.
fn make_minimax_m3_1_ep8_dp8(id: &str) -> ModelParams {
    let mut model = minimax_m3_ep8_inputs(id);
    model.kv_cache_configs = make_minimax_m3_1_tp(id).kv_cache_configs;
    model.input_slots.kv_cache_group_start.pop();
    model.data_parallel = 8;
    model
}

/// MiniMax-M3.1's language graph at TP. KV groups follow `MultiKVCacheParams`
/// order. The indexer is K-only, replicated per device and pinned to BF16 to
/// match index-Q. MSA's local block is a forced selection, not a window:
/// sliding out pages would free keys the indexer still scores. Each 128-token
/// block must be one KV page.
///
/// Input slots come from the recorded graph (`tests/testdata/
/// m31_contract.json`): scratch, tokens/row offsets/logit count, empty image
/// inputs, signals, one seven-slot group per KV group, then per-device host
/// context lengths.
fn make_minimax_m3_1_tp(id: &str) -> ModelParams {
    minimax_m3_with(id, 0, 60)
}

/// M3.1's six-layer slice: six MSA layers, three of them over a dense MLP.
fn make_minimax_m3_1_6l(id: &str) -> ModelParams {
    ModelParams {
        vision_family: VisionFamily::MiniMaxM3,
        ..minimax_m3_with(id, 0, 6)
    }
}

/// An M3-family build of `dense_layers` GQA layers then `sparse_layers` MSA
/// layers, at `ep_size` 1. MAX allocates no zero-layer cache, so a release
/// with no dense layer has no `dense` group and its later groups and inputs
/// move up one group.
pub(crate) fn minimax_m3_with(id: &str, dense_layers: usize, sparse_layers: usize) -> ModelParams {
    let gqa = |num_layers| KVCacheConfig {
        num_layers,
        num_kv_heads: 4,
        head_dim: 128,
        ..Default::default()
    };
    // MAX packs the sparse layers' K/V and the indexer's keys as NVFP4 under
    // `kv_cache_format float4_e2m1fn` (16 elements per E4M3 scale); the dense
    // GQA group falls back to FP8 (`pack_kv_cache_fp4`).
    let sparse = KVCacheConfig {
        dispatch_metadata: DispatchMetadataSchema::device_batch_cache_length(),
        quant: KvQuant::Fp4 {
            block: NonZeroUsize::new(16).expect("nonzero"),
            fp8_tail: 0,
            prefill_convert_top_k: None,
        },
        ..gqa(sparse_layers)
    };
    let indexer = KVCacheConfig {
        num_kv_heads: 1,
        arity: 1,
        dtype: Dtype::Bfloat16,
        dtype_pinned: true,
        attn: KvAttn::MsaIndex,
        ..sparse.clone()
    };
    let mut kv_cache_configs = SmallVec::new();
    if dense_layers > 0 {
        kv_cache_configs.push(gqa(dense_layers));
    }
    kv_cache_configs.extend([sparse, indexer]);
    // Seven slots per group: each group's per-device record, in
    // `MultiKVCacheParams` order after the signal buffers.
    let kv_cache_group_start = (0..kv_cache_configs.len()).map(|g| 7 + 7 * g).collect();
    ModelParams {
        name: id.to_string(),
        kv_cache_configs,
        page_size: 128,
        vocab_size: 200_064,
        // The tokenizer defines 200,061 ids; the last three `lm_head` rows are
        // padding, which MAX masks the same way (`unpadded_vocab_size`).
        sampleable_vocab_size: Some(200_061),
        hidden_size: 6_144,
        // generation_config.json: `[e~[` ends every turn.
        eos_token_ids: smallvec![200_020],
        weight_name_prefixes: smallvec![],
        weight_name_replacements: smallvec![],
        input_slots: InputSlotMap {
            indexer_score_scratch: 0,
            tokens: 1,
            row_offsets: 2,
            return_n_logits: 3,
            image_embeddings: 4,
            image_token_indices: 5,
            signal_buffer: 6,
            kv_cache_group_start,
            extra_inputs: smallvec![ExtraInputSpec {
                name: "batch_context_lengths",
                kind: ExtraInputKind::TotalContextLength,
            }],
            ..InputSlotMap::default()
        },
        weight_adaptation: WeightAdaptation::MiniMaxM3 {
            num_hidden_layers: dense_layers + sparse_layers,
        },
        state_pool: None,
        vision_family: VisionFamily::default(),
        vision: None,
        // config.json: `index_n_heads` 4, `index_block_size` 128.
        served_model_id: None,
        indexer_scratch_geometry: Some(IndexerScratchGeometry {
            index_heads: 4,
            block_size: 128,
        }),
        ..ModelParams::default()
    }
}

/// The declared preprocessing profile, shared by the engine and encoder.
#[must_use]
pub fn multimodal_profile_for_id(model_id: &str) -> Option<&'static str> {
    REGISTRY
        .iter()
        .find(|entry| entry.id == model_id)
        .and_then(|entry| entry.vision.map(|vision| vision.profile))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_profiles_match_encoder_families() {
        for entry in REGISTRY {
            let Some(vision) = entry.vision else {
                continue;
            };
            let model = params_for_id(entry.id).unwrap();
            let expected_profile = match model.vision_family {
                VisionFamily::MiniMaxM3 => "minimax-m3",
                VisionFamily::Gemma4 => "gemma4",
                VisionFamily::Qwen3_5 => "qwen3_5",
            };
            assert_eq!(vision.profile, expected_profile, "{}", entry.id);
        }
    }

    /// The span-aware video scan is opt-in: no registry entry declares a video
    /// soft-token id equal to its image one yet, so every family keeps the
    /// id-only scan.
    #[test]
    fn no_registry_entry_scans_video_by_span_yet() {
        for entry in REGISTRY {
            if let Some(vision) = entry.vision {
                assert!(
                    !vision.tokens.video_runs_share_image_token(),
                    "{}",
                    entry.id
                );
            }
        }
    }

    /// Every entry's vision metadata agrees with the per-id lookups, and a
    /// vision entry has a decoder or drafter that takes the image rows.
    #[test]
    fn vision_metadata_per_entry() {
        for id in registered_ids().chain(["custom/unknown"]) {
            let model = params_for_id(id).unwrap_or_default();
            assert_eq!(
                model.vision.map(|vision| vision.tokens),
                multimodal_tokens_for_id(id)
            );
            assert_eq!(
                model.vision.map(|vision| vision.profile),
                multimodal_profile_for_id(id)
            );
            // A vision entry whose decoder declares no image input serves
            // the rows through a fused speculative graph that takes them.
            if let Some(vision) = model.vision {
                assert!(!vision.profile.is_empty());
                let decoder_takes_images = model.declares(engine_batch::Field::ImageEmbeddings)
                    && model.declares(engine_batch::Field::ImageTokenIndices);
                let drafted = [SpecAlgorithm::Mtp, SpecAlgorithm::Dspark]
                    .into_iter()
                    .filter_map(|algorithm| spec_drafter(id, algorithm))
                    .any(|drafter| drafter.spec_graph_vision != SpecGraphVision::No);
                assert!(decoder_takes_images || drafted, "{id}");
            }
            let mut renamed = model.clone();
            renamed.name = "custom/renamed".into();
            assert_eq!(renamed.vision, model.vision);
        }
        assert_eq!(ModelParams::default().vision, None);
    }

    /// Every listed id is registered with a template the tail step can serve
    /// (no declared signal slot), its extras stay ahead of the signal run, and
    /// the tail layout applies to exactly the listed entries: every other
    /// model's expansion is `device_major` unchanged.
    #[test]
    fn only_listed_entries_take_the_tail_signal_layout() {
        for &id in SIGNAL_BUFFERS_AFTER_INPUTS {
            let params = params_for_id(id).unwrap_or_else(|| panic!("{id} is not registered"));
            assert!(
                !params
                    .input_slots
                    .has_slot(params.input_slots.signal_buffer),
                "{id}"
            );
            for n in [2usize, 8] {
                let Ok(slots) = params.expanded_input_slots(n) else {
                    continue;
                };
                let total = slots.total_slots(n).expect("non-empty");
                assert_eq!(slots.signal_buffer, total - n, "{id} at {n}");
                for index in 0..slots.extra_inputs.len() {
                    let kind = slots.extra_inputs[index].kind;
                    assert!(
                        slots.extra_input_slot(index, n) + kind.width(n) <= slots.signal_buffer,
                        "{id} at {n}: extra {index} overlaps the signal run"
                    );
                }
            }
        }
        for id in registered_ids() {
            let params = params_for_id(id).expect("registered");
            for n in [1usize, 2, 4] {
                let Ok(plain) = params.input_slots.device_major(n) else {
                    continue;
                };
                let expanded = params.expanded_input_slots(n).expect("expands");
                if signal_buffers_after_inputs(id) && n > 1 {
                    assert_eq!(
                        expanded.signal_buffer,
                        plain.total_slots(n).expect("non-empty"),
                        "{id} at {n}"
                    );
                    assert!(expanded.trailing_signal_buffer, "{id} at {n}");
                } else {
                    assert_eq!(expanded, plain, "{id} at {n}");
                }
            }
        }
    }

    /// Only the entries naming a build of a checkpoint serve under another
    /// id, and that id is the checkpoint's.
    #[test]
    fn only_build_entries_carry_a_served_model_id() {
        for id in registered_ids() {
            let expected = match id {
                GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY => Some("nvidia/GLM-5.3-Flash-NVFP4"),
                _ => None,
            };
            let params = params_for_id(id).expect("registered");
            assert_eq!(params.served_model_id, expected, "{id}");
            // GLM-5.3-Flash's checkpoint has no entry of its own here: only
            // its pipeline-stage build serves it.
            if let Some(served) = expected
                && id != GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY
            {
                assert!(params_for_id(served).is_some(), "{served}");
            }
        }
    }

    /// The vision entries carry their family's verified token ids; text-only
    /// entries carry none.
    #[test]
    fn vision_tokens_only_on_vision_capable_entries() {
        for id in [
            "modular/MiniMax-M3.1-preview-ep8-dp8",
            "modular/MiniMax-M3.1-preview-6L",
        ] {
            assert_eq!(
                multimodal_tokens_for_id(id),
                Some(MINIMAX_M3_MULTIMODAL_TOKENS),
                "{id}"
            );
            let params = params_for_id(id).expect("registered");
            assert_eq!(params.vision_family, VisionFamily::MiniMaxM3, "{id}");
        }
        // The M3.1 pipeline base remains text-only.
        let params = params_for_id(MINIMAX_M3_1_TP).expect("registered");
        assert_eq!(params.vision_family, VisionFamily::default());
        for id in [MINIMAX_M3_1_TP, "not/registered"] {
            assert_eq!(multimodal_tokens_for_id(id), None, "{id}");
        }
    }

    /// The vision device-count table only narrows entries that serve vision;
    /// a stale row would gate nothing.
    #[test]
    fn vision_device_counts_name_vision_entries_only() {
        for entry in REGISTRY {
            let counts = entry.vision_device_policy.verified_counts;
            if !counts.is_empty() {
                assert!(entry.vision.is_some(), "{}", entry.id);
                assert_eq!(
                    params_for_id(entry.id)
                        .unwrap()
                        .vision_device_policy
                        .verified_counts,
                    counts,
                    "{}",
                    entry.id
                );
            }
        }
        let dp8 = params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8").unwrap();
        assert!(dp8.vision_device_policy.verified_counts.is_empty());
        assert!(
            ModelParams::default()
                .vision_device_policy
                .verified_counts
                .is_empty()
        );
    }

    /// Pins the MiniMax-M3 ids to the multimodal profile's prompt span, which
    /// carries MAX's tokenizer ids, so ingest scans the runs the router
    /// splices.
    #[test]
    fn minimax_m3_multimodal_token_ids_match_the_profile_span() {
        use multimodal::minimax_m3::{IMAGE_SPAN, VIDEO_SPAN};

        let t = MINIMAX_M3_MULTIMODAL_TOKENS;
        let ids = |m: ModalityTokens| {
            (
                m.soft_token_id,
                m.begin_token_id.unwrap(),
                m.end_token_id.unwrap(),
            )
        };
        let span = |s: multimodal::SpanSpec| {
            (
                i64::from(s.image_token_id),
                s.begin_marker.map(i64::from),
                s.end_marker.map(i64::from),
            )
        };
        let (soft, begin, end) = span(IMAGE_SPAN);
        assert_eq!(ids(t.image), (soft, begin.unwrap(), end.unwrap()));
        let (soft, begin, end) = span(VIDEO_SPAN);
        let video = t.video.expect("video ids are checkpoint facts");
        assert_eq!(ids(video), (soft, begin.unwrap(), end.unwrap()));
        assert_eq!(ids(t.image), (200_025, 200_029, 200_030));
        assert_eq!(ids(video), (200_026, 200_029, 200_030));
    }

    /// `Executor::initialize` runs `base_slot_expectations` against whatever
    /// model it is loading and exits on a disagreement, so an expectation that
    /// is wrong for one entry takes that model out of production. Two
    /// properties keep it from refusing a legitimate export, and neither is
    /// visible from the one model that has a committed sidecar fixture: every
    /// slot it names is inside the map's own arity, and none of them is a slot
    /// whose dtype the checkpoint chooses rather than the graph — `kv_blocks`
    /// (fp8 on one export of a model and bf16 on the next) and the image
    /// inputs.
    #[test]
    fn slot_expectations_stay_in_range_and_off_checkpoint_owned_slots() {
        for entry in REGISTRY {
            let compact = params_for_id(entry.id).expect("a registry id resolves");
            for n_devices in [1usize, 2] {
                let Ok(expanded) = compact.expanded_input_slots(n_devices) else {
                    continue;
                };
                let mut params = compact.clone();
                params.input_slots = expanded;
                let s = &params.input_slots;
                // Bound and expectations both read the expanded map, which is
                // what `Executor::initialize` holds by the time it checks.
                let total = s.total_slots(n_devices);
                let checkpoint_owned: Vec<usize> = (0..s.kv_cache_group_start.len())
                    .flat_map(|g| (0..n_devices).map(move |d| (g, d)))
                    .map(|(g, d)| s.kv_blocks(g, d))
                    .chain([s.image_embeddings, s.image_token_indices])
                    .collect();

                for e in crate::slot_map_check::base_slot_expectations(&params, n_devices) {
                    if let Some(total) = total {
                        assert!(
                            e.slot < total,
                            "{}: {} at slot {} is past the map's {total} inputs at \
                             {n_devices} device(s)",
                            entry.id,
                            e.field,
                            e.slot,
                        );
                    }
                    assert!(
                        !checkpoint_owned.contains(&e.slot),
                        "{}: {} at slot {} is a checkpoint-owned dtype; checking it \
                         would refuse a legitimate re-export",
                        entry.id,
                        e.field,
                        e.slot,
                    );
                }
            }
        }
    }

    /// The EP8/DP8 entry carries the M3.1 `DSpark` drafter: the runtime
    /// predicates the EP and spec gates read (`is_minimax_m3_dspark` and
    /// friends) resolve through the registry declaration.
    #[test]
    fn ep8_dp8_entry_carries_the_dspark_drafter() {
        assert!(
            spec_drafter(
                "modular/MiniMax-M3.1-preview-ep8-dp8",
                SpecAlgorithm::Dspark
            )
            .is_some(),
            "the EP8/DP8 entry must carry the M3.1 DSpark drafter"
        );
        // The TP2 entry is the other M3.1 entry with the drafter,
        // serving the DSpark graph under both of its method names.
        for algorithm in [SpecAlgorithm::Dspark, SpecAlgorithm::Dflash] {
            assert!(
                spec_drafter(MINIMAX_M3_1_TP, algorithm).is_some(),
                "the TP2 entry serves {algorithm:?}"
            );
        }
    }

    /// Whether `algorithm` selects an adapter for `entry` that has a drafter: the entry's
    /// drafter, or a fused or generic MTP adapter of its own.
    fn selects_a_spec_adapter_with_a_drafter(
        entry: &RegistryEntry,
        algorithm: SpecAlgorithm,
    ) -> bool {
        let model = params_for_id(entry.id).expect("registered");
        let mut config = crate::Config::default();
        config.spec.enabled = true;
        config.spec.algorithm = algorithm;
        entry.drafter.is_some_and(|d| d.serves_method(algorithm)) || config.loads_gemma_mtp(&model)
    }

    /// An opt-out names a registered entry, or a renamed entry would quietly
    /// turn overlap back on for its model.
    #[test]
    fn every_overlap_opt_out_names_a_registered_entry() {
        for (id, algorithm, why) in OVERLAP_OPT_OUTS {
            assert!(
                REGISTRY.iter().any(|e| e.id == *id),
                "{id} is not registered"
            );
            assert_eq!(overlap_opt_out(id, *algorithm), Some(*why));
        }
        let m31 = "modular/MiniMax-M3.1-preview-ep8-dp8";
        assert_eq!(
            overlap_opt_out(m31, None),
            None,
            "measured with DSpark only"
        );
        assert_eq!(
            overlap_opt_out(
                "modular/MiniMax-M3.1-preview-tp",
                Some(SpecAlgorithm::Dspark)
            ),
            None
        );
    }

    /// Mixed verify needs a drafter, so an entry lists an algorithm for it only when it serves
    /// the algorithm and the algorithm selects an adapter with one.
    #[test]
    fn every_mixed_verify_algorithm_selects_a_spec_adapter_with_a_drafter() {
        for entry in REGISTRY {
            for &algorithm in entry.spec_mixed_verify {
                assert!(
                    entry.spec_algorithms.contains(&algorithm),
                    "{} lists {algorithm} for mixed verify but does not serve it",
                    entry.id
                );
                assert!(
                    selects_a_spec_adapter_with_a_drafter(entry, algorithm),
                    "{} {algorithm}",
                    entry.id
                );
            }
        }
    }

    /// What each adapter's graph can take, which the strict-load, EP-capture
    /// and admission gates read instead of naming backends.
    #[test]
    fn spec_backend_capabilities_are_pinned() {
        use SpecBackend::{Block, MiniMaxM3Dspark, Standard};
        for (backend, captures, penalties, block_draft) in [
            (Standard, false, true, false),
            (Block, true, true, true),
            (MiniMaxM3Dspark, false, false, true),
        ] {
            assert_eq!(backend.captures_under_ep(), captures, "{backend:?}");
            assert_eq!(backend.takes_penalties(), penalties, "{backend:?}");
            assert_eq!(backend.is_block_draft(), block_draft, "{backend:?}");
            assert!(!backend.runtime_pending(), "{backend:?}");
        }
    }

    /// The score sources each drafter's graph can emit, as a census over
    /// the whole registry against an explicit expected table keyed by
    /// backend: the sidecar pairing refuses any source outside the set,
    /// so a drafter gaining a source flips its row here, the one place
    /// the pairing reads.
    #[test]
    fn every_drafter_serves_exactly_its_declared_score_sources() {
        use SpecAlgorithm::Dspark;
        let expected = [
            (SpecBackend::Block, &[][..]),
            (SpecBackend::MiniMaxM3Dspark, &[DraftScoreSource::HeadFree]),
        ];
        for entry in REGISTRY {
            let Some(drafter) = entry.drafter else {
                continue;
            };
            let want = expected
                .iter()
                .find(|(backend, _)| *backend == drafter.backend)
                .unwrap_or_else(|| panic!("{}: no expected row", entry.id))
                .1;
            assert_eq!(
                drafter.score_sources, want,
                "{}: the score sources track the backend's graph",
                entry.id
            );
        }
        // The MiniMax M3.1 DSpark drafter serves the head-free source its
        // per-row verify reads too.
        assert_eq!(
            spec_draft_score_sources(MINIMAX_M3_1_TP, Dspark),
            &[DraftScoreSource::HeadFree]
        );
    }
}
