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
//! The only per-input knowledge in the engine: the fields each group kind
//! holds, and how each one is fed.

use std::fmt;

use serde::Deserialize;

/// A feature a model's inputs come from, whatever model it appears in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    RaggedBatch,
    TpSignals,
    /// Each device's regions of the collective group the `collective_init`
    /// graph set up, which the engine wraps once at boot.
    CollectiveRegions,
    VisionMerge,
    MropePositions,
    PagedKv,
    RecurrentState,
    BatchContext,
    /// A decoder's workspace buffers, each allocated once at its declared
    /// size.
    DecoderScratch,
    /// Named host constants a `static_init` graph fills once at load, then
    /// every serving graph reads.
    StaticBuffers,
    /// Hybrid `HiSparse`: the per-step host and hot page tables of a sparse
    /// latent cache, one per device, and the pinned host mirror they index.
    HiSparse,
    EpPayload,
    Logits,
    HiddenStates,
    ConvStates,
    SparseIndices,
    VisionRows,
    VisionSegments,
    VisionRowIndex,
    /// A speculative-decoding step's drafts and each row's sampling
    /// parameters.
    SpecDecode,
    /// The structured-output bitmask a speculative step's acceptance reads,
    /// and the handshake it arrives by.
    TokenBitmask,
    /// A speculative step's accepted counts, next tokens and next drafts.
    SpecDecodeOutputs,
    /// Tensors a debug export returns for a tool to read from a dump. The
    /// engine knows nothing else about them.
    DebugOutputs,
    /// Graph inputs declared by a text watermark profile.
    Watermark,
    VisionSelfIndex,
    VisionHostMax,
    VisionEmbeddings,
    /// One media item's decoder positions, which its preprocessing graph
    /// returns relative to the item's first placeholder token.
    ItemPositions,
    /// A block-diffusion denoiser's canvas fields: the canvases' tokens,
    /// their row offsets, the self-conditioning signal, and the step's
    /// temperature. The denoiser's paged-KV inputs sit beside this group,
    /// planned by their own kind.
    BlockDiffusionInputs,
    /// What the previous pipeline stage returned, on a later stage: the
    /// tensors it hands on, which the stage receives from that stage and
    /// copies into these inputs each step. The group holds the tree that
    /// stage returned, so its fields take any name and its leaves are the
    /// tensors in order.
    StageBoundary,
}

impl Kind {
    const ALL: [Self; 30] = [
        Self::RaggedBatch,
        Self::TpSignals,
        Self::CollectiveRegions,
        Self::VisionMerge,
        Self::MropePositions,
        Self::PagedKv,
        Self::RecurrentState,
        Self::BatchContext,
        Self::DecoderScratch,
        Self::StaticBuffers,
        Self::HiSparse,
        Self::EpPayload,
        Self::Logits,
        Self::HiddenStates,
        Self::ConvStates,
        Self::SparseIndices,
        Self::VisionRows,
        Self::VisionSegments,
        Self::VisionRowIndex,
        Self::VisionSelfIndex,
        Self::VisionHostMax,
        Self::VisionEmbeddings,
        Self::ItemPositions,
        Self::SpecDecode,
        Self::TokenBitmask,
        Self::SpecDecodeOutputs,
        Self::DebugOutputs,
        Self::Watermark,
        Self::BlockDiffusionInputs,
        Self::StageBoundary,
    ];

    /// The kind's name in `artifact.json`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RaggedBatch => "ragged_batch",
            Self::TpSignals => "tp_signals",
            Self::CollectiveRegions => "collective_regions",
            Self::VisionMerge => "vision_merge",
            Self::MropePositions => "mrope_positions",
            Self::PagedKv => "paged_kv",
            Self::RecurrentState => "recurrent_state",
            Self::BatchContext => "batch_context",
            Self::DecoderScratch => "decoder_scratch",
            Self::StaticBuffers => "static_buffers",
            Self::HiSparse => "hisparse",
            Self::EpPayload => "ep_payload",
            Self::Logits => "logits",
            Self::HiddenStates => "hidden_states",
            Self::ConvStates => "conv_states",
            Self::SparseIndices => "sparse_indices",
            Self::VisionRows => "vision_rows",
            Self::VisionSegments => "vision_segments",
            Self::VisionRowIndex => "vision_row_index",
            Self::VisionSelfIndex => "vision_self_index",
            Self::VisionHostMax => "vision_host_max",
            Self::VisionEmbeddings => "vision_embeddings",
            Self::ItemPositions => "item_positions",
            Self::SpecDecode => "spec_decode",
            Self::TokenBitmask => "token_bitmask",
            Self::SpecDecodeOutputs => "spec_decode_outputs",
            Self::DebugOutputs => "debug_outputs",
            Self::Watermark => "watermark",
            Self::BlockDiffusionInputs => "block_diffusion_inputs",
            Self::StageBoundary => "stage_boundary",
        }
    }

    /// Whether the kind groups graph outputs rather than inputs.
    #[must_use]
    pub fn is_output(self) -> bool {
        matches!(
            self,
            Self::Logits
                | Self::HiddenStates
                | Self::ConvStates
                | Self::SparseIndices
                | Self::VisionEmbeddings
                | Self::SpecDecodeOutputs
                | Self::DebugOutputs
        )
    }

    /// Whether the kind takes fields of any name. A vision encoder's inputs
    /// come from its own preprocessing, and a static buffer is whatever the
    /// `static_init` graph wrote under that name, so the engine knows only
    /// how to bind each group, not what its fields are.
    #[must_use]
    pub fn is_open(self) -> bool {
        matches!(
            self,
            Self::StaticBuffers
                | Self::DebugOutputs
                | Self::Watermark
                | Self::VisionRows
                | Self::VisionSegments
                | Self::VisionRowIndex
                | Self::VisionSelfIndex
                | Self::VisionHostMax
                | Self::StageBoundary
        )
    }

    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.as_str() == name)
    }

    /// The fields of this kind, in table order.
    pub fn fields(self) -> impl Iterator<Item = Field> {
        FIELDS
            .iter()
            .filter(move |row| row.kind == self)
            .map(|row| row.field)
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One input a group can hold, named as the Python tree names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Field {
    Tokens,
    RowOffsets,
    HostRowOffsets,
    /// The int64 count of logits rows a fused spec graph's head returns.
    ReturnNLogits,
    /// The host-built row indices a `ModuleV3` decoder's head gathers.
    LogitRows,
    DataParallelSplits,
    Signal,
    /// One device's data, signal and on-chip regions of the collective
    /// group, bytes the group owns for the process's life.
    CollectiveRegionData,
    CollectiveRegionSignal,
    CollectiveRegionTcm,
    ImageEmbeddings,
    ImageTokenIndices,
    PositionIds,
    KvBlocks,
    CacheLengths,
    LookupTable,
    MaxPromptLength,
    MaxCacheLength,
    PageStride,
    /// A quantized cache's scales, paged apart from its values, then their
    /// page stride and page table.
    KvScales,
    ScalesPageStride,
    ScalesLookupTable,
    AttentionDispatchMetadata,
    /// The dispatch record resolved for a speculative draft forward's query
    /// width.
    DraftAttentionDispatchMetadata,
    /// The split-K partitions MLA decode's grid aligns with, which its
    /// dispatch record also holds.
    MlaNumPartitions,
    DraftMlaNumPartitions,
    /// The batch's mixed-step split record, last in a paged leaf.
    MixedStepSplit,
    Pool,
    LiveRowIds,
    /// The rows a recurrent leaf's forward writes each row's state into at
    /// the step's in-forward checkpoint offsets.
    CheckpointRowIds,
    /// The step's in-forward checkpoint offsets, one recurrent cache's.
    CheckpointTokens,
    /// A replica's rows' context, each rounded up to a page, summed.
    Length,
    /// A bound on the KV positions a replica's step writes: its rows' context
    /// summed, plus each decode row's drafts and later steps.
    TotalLength,
    /// Per row: the first absolute position the row's sliding-window reads
    /// may see. No request resumes below a window restart, so it is 0, as
    /// MAX Serve stages it.
    WindowStart,
    /// Per row: positions below this are a cached prefix the row must not
    /// write again. No request recomputes a cached prefix, so it is 0, as
    /// MAX Serve stages it.
    WriteFloor,
    /// A shape-only extent: the sum over rows of the row's active tokens
    /// capped at the window every windowed cache shares. The graph reads
    /// only its length.
    WindowRows,
    /// Per row: the `n` tokens before the row's first active token, newest
    /// first, `-1` before the sequence start.
    LookbackTokens,
    /// Per row and lookback slot: 1 when that predecessor must not feed
    /// token-history features (an image placeholder), else 0.
    LookbackMask,
    /// Per row: where the row's token history lives. `-1` reads
    /// [`Field::LookbackTokens`]; a nonnegative value is the row the request
    /// sat at in the step still in flight, whose history the graph recorded
    /// there, for a row whose accepted tokens only the device knows yet.
    LookbackSource,
    /// One byte per merged row (each row's active tokens, then its verify
    /// drafts): 1 when the token sits in an image span.
    ImageTokenMask,
    /// A shape-only extent: the step's merged rows, each row's active
    /// tokens then its verify drafts. The graph reads only its length:
    /// the block driver's per-row width read parses `merged_seq_len`
    /// off it, so a step's adaptive verify width flows through the
    /// extent the engine stages.
    MergedRows,
    /// Bounded context replay: per row, the merged rows dropped from the
    /// front of the row before the layers that only need the row's tail.
    ReplaySkip,
    /// Bounded context replay, one per replica on its device: each of the
    /// replica's kept rows' merged row, counted from the replica's first
    /// merged row.
    ReplayRowIndices,
    /// Bounded context replay, one per replica on its device: the cumulative
    /// kept rows over the replica's rows, from 0, one more than its rows.
    ReplayOffsets,
    /// Bounded context replay, one per replica on its device, extent only:
    /// as many zero bytes as the replica's longest kept span. The graph reads
    /// the extent as the kept rows' exact launch bound.
    ReplayLongest,
    /// One of a decoder's workspace buffers, which no step reads from the
    /// one before.
    ScratchBuffer,
    /// A named host constant, written once by the `static_init` graph.
    StaticBuffer,
    /// Per row, per logical page of the sparse leaf: the page's host mirror
    /// page, or -1 when it has none.
    HiSparseHostTable,
    /// Per row: the request's hot pages, then its state page.
    HiSparseHotTable,
    /// The pinned host mirror's bytes, bound once at boot.
    HiSparseHostMirror,
    AtomicCounters,
    SendBufPtrs,
    RecvBufPtrs,
    RecvCountPtrs,
    /// The EPLB expert-load tally, one running `[layers, local slots]` count
    /// per GPU.
    EplbExpertLoad,
    /// A legacy decoder's last-token logits, which the sampler reads in place
    /// of `Logits` when a graph returns both.
    NextTokenLogits,
    /// The decoder's logits. A graph whose device cannot cut them to the
    /// step's rows returns them on the host.
    Logits,
    /// Where each sequence's rows start in a legacy decoder's `Logits`.
    LogitOffsets,
    /// A legacy decoder's hidden states, one field per `ReturnHiddenStates`
    /// mode.
    LastHiddenState,
    LastHiddenStatePerDevice,
    AllHiddenStates,
    AllNormalizedHiddenStates,
    SelectedLayerHiddenStates,
    /// One hidden-state tap, named by the declaration its export wrote.
    HiddenStateTap,
    /// On a pipeline stage before the last, the tensors the stage hands the
    /// next stage, in the order that stage takes them.
    StageBoundaryOutputs,
    /// On a pipeline stage after the first, the tensors the previous stage
    /// handed on, in its order.
    StageBoundaryInputs,
    /// A short-convolution decoder's next conv states, one per device.
    ConvStates,
    /// The rows a sparse-attention indexer selected, one per device.
    SparseIndexRows,
    /// A field of an open vision kind, packed by its kind's rule; the slot's
    /// `name` says which.
    VisionRow,
    VisionSegment,
    VisionRowIndex,
    VisionSelfIndex,
    VisionHostMax,
    /// A vision encoder's output rows, one per device.
    VisionEmbeddings,
    /// An item's `[axes, tokens]` positions, which the engine offsets by the
    /// running position its first placeholder token starts at, and how far
    /// the item moves that position.
    ItemPositionIds,
    PositionAdvance,
    /// Each row's drafts to verify, `[rows, drafts]`.
    DraftTokens,
    /// The distributions a sampled draft proposal drew its drafts from.
    DraftProbs,
    Seed,
    Temperature,
    TopK,
    /// The batch's largest `top_k`, a host scalar.
    MaxK,
    TopP,
    /// The batch's smallest `top_p`, a host scalar.
    MinTopP,
    /// Rows whose drafts are accepted under the relaxed thinking rule.
    InThinkingPhase,
    /// The previous step's per-draft scores, which a per-row verify chooses
    /// each row's verified prefix from.
    DraftScores,
    /// The host-fitted calibrator coefficients over the draft positions,
    /// paired with [`Field::DraftScores`].
    DraftScoreCoeffs,
    /// The packed allowed-token words of each row's verified positions.
    PinnedBitmask,
    /// `[flag pointer, value]`, which the graph waits on before it reads
    /// the bitmask.
    WaitPayload,
    /// The device buffer the graph copies the bitmask into.
    DeviceBitmaskScratch,
    NumAccepted,
    NextTokens,
    NextDraftTokens,
    /// The next step's drafts' per-position head-free scores, the per-row
    /// verify's confidence output.
    NextDraftScores,
    /// The artifact's watermark profile defines the field and its binding.
    WatermarkInput,
    /// Each row's verified draft count, from a per-row verify.
    VerifyLengths,
    NextDraftProbs,
    /// Each row's watermark state after the step, which the executor feeds
    /// back as the request's state on its next step.
    NextWatermarkState,
    /// A tensor of a debug export, which only the debug dump reads.
    DebugOutput,
    /// The canvases' token ids a block-diffusion denoiser step reads.
    BlockDiffusionTokens,
    /// Each canvas's start in the canvases' tokens.
    BlockDiffusionRowOffsets,
    /// The previous step's processed logits, the self-conditioning signal.
    BlockDiffusionScLogits,
    /// Whether the self-conditioning signal holds a previous step.
    BlockDiffusionScEnabled,
    /// The denoise step's sampling temperature.
    BlockDiffusionTemperature,
}

/// Where a field's tensor lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    Host,
    Device,
    /// The input's own device decides: MLA decode reads its dispatch record on
    /// the accelerator, every other cache on the host. For an output, the
    /// graph's declared device decides, as for logits a device cannot cut to
    /// the step's rows.
    Either,
}

struct Row {
    kind: Kind,
    field: Field,
    name: &'static str,
    residency: Residency,
    /// Wired once from a resource the engine owns for the model's lifetime.
    persistent: bool,
    required: bool,
}

const fn row(
    kind: Kind,
    field: Field,
    name: &'static str,
    residency: Residency,
    persistent: bool,
    required: bool,
) -> Row {
    Row {
        kind,
        field,
        name,
        residency,
        persistent,
        required,
    }
}

/// The name of an open kind's one field, which matches a leaf of any name.
const OPEN: &str = "*";

// One row per line keeps the table scannable.
#[rustfmt::skip]
const FIELDS: &[Row] = {
    use Field as F;
    use Kind as K;
    use Residency::{Device, Either, Host};
    &[
        row(K::RaggedBatch, F::Tokens, "tokens", Either, false, true),
        row(K::RaggedBatch, F::RowOffsets, "row_offsets", Either, false, true),
        row(K::RaggedBatch, F::HostRowOffsets, "host_row_offsets", Host, false, false),
        row(K::RaggedBatch, F::ReturnNLogits, "return_n_logits", Host, false, false),
        row(K::RaggedBatch, F::LogitRows, "logit_rows", Either, false, false),
        row(K::RaggedBatch, F::DataParallelSplits, "data_parallel_splits", Host, false, false),
        row(K::TpSignals, F::Signal, "signal", Device, true, true),
        row(K::CollectiveRegions, F::CollectiveRegionData, "data", Device, true, true),
        row(K::CollectiveRegions, F::CollectiveRegionSignal, "signal", Device, true, true),
        row(K::CollectiveRegions, F::CollectiveRegionTcm, "tcm", Device, true, true),
        row(K::VisionMerge, F::ImageEmbeddings, "image_embeddings", Device, false, true),
        row(K::VisionMerge, F::ImageTokenIndices, "image_token_indices", Device, false, true),
        row(K::MropePositions, F::PositionIds, "position_ids", Device, false, true),
        row(K::PagedKv, F::KvBlocks, "kv_blocks", Device, true, true),
        row(K::PagedKv, F::CacheLengths, "cache_lengths", Either, false, true),
        row(K::PagedKv, F::LookupTable, "lookup_table", Either, false, true),
        row(K::PagedKv, F::MaxPromptLength, "max_prompt_length", Host, false, true),
        row(K::PagedKv, F::MaxCacheLength, "max_cache_length", Host, false, true),
        row(K::PagedKv, F::PageStride, "page_stride", Host, false, true),
        row(K::PagedKv, F::KvScales, "kv_scales", Device, true, false),
        row(K::PagedKv, F::ScalesPageStride, "scales_page_stride", Host, false, false),
        row(K::PagedKv, F::ScalesLookupTable, "scales_lookup_table", Either, false, false),
        row(K::PagedKv, F::AttentionDispatchMetadata, "attention_dispatch_metadata", Either, false, false),
        row(K::PagedKv, F::DraftAttentionDispatchMetadata, "draft_attention_dispatch_metadata", Either, false, false),
        row(K::PagedKv, F::MlaNumPartitions, "mla_num_partitions", Host, false, false),
        row(K::PagedKv, F::DraftMlaNumPartitions, "draft_mla_num_partitions", Host, false, false),
        row(K::PagedKv, F::MixedStepSplit, "mixed_step_split", Host, false, false),
        row(K::RecurrentState, F::Pool, "pool", Device, true, true),
        row(K::RecurrentState, F::LiveRowIds, "live_row_ids", Device, false, true),
        row(K::RecurrentState, F::CheckpointRowIds, "checkpoint_row_ids", Device, false, false),
        row(K::RecurrentState, F::CheckpointTokens, "checkpoint_tokens", Device, false, false),
        row(K::BatchContext, F::Length, "length", Host, false, false),
        row(K::BatchContext, F::TotalLength, "total_length", Host, false, false),
        row(K::BatchContext, F::WindowStart, "window_start", Device, false, false),
        row(K::BatchContext, F::WriteFloor, "write_floor", Device, false, false),
        row(K::BatchContext, F::WindowRows, "window_rows", Device, false, false),
        row(K::BatchContext, F::LookbackTokens, "lookback_tokens", Device, false, false),
        row(K::BatchContext, F::LookbackMask, "lookback_mask", Device, false, false),
        row(K::BatchContext, F::LookbackSource, "lookback_source", Device, false, false),
        row(K::BatchContext, F::ImageTokenMask, "image_token_mask", Device, false, false),
        row(K::BatchContext, F::MergedRows, "merged_rows", Device, false, false),
        row(K::BatchContext, F::ReplaySkip, "replay_skip", Device, false, false),
        row(K::BatchContext, F::ReplayRowIndices, "replay_row_indices", Device, false, false),
        row(K::BatchContext, F::ReplayOffsets, "replay_offsets", Device, false, false),
        row(K::BatchContext, F::ReplayLongest, "replay_longest", Device, false, false),
        row(K::DecoderScratch, F::ScratchBuffer, "buffers", Device, true, true),
        row(K::StaticBuffers, F::StaticBuffer, OPEN, Host, true, true),
        row(K::HiSparse, F::HiSparseHostTable, "host_table", Device, false, true),
        row(K::HiSparse, F::HiSparseHotTable, "hot_table", Device, false, true),
        row(K::HiSparse, F::HiSparseHostMirror, "host_mirror", Host, true, true),
        row(K::EpPayload, F::AtomicCounters, "atomic_counters", Device, true, true),
        row(K::EpPayload, F::SendBufPtrs, "send_buf_ptrs", Host, true, true),
        row(K::EpPayload, F::RecvBufPtrs, "recv_buf_ptrs", Host, true, true),
        row(K::EpPayload, F::RecvCountPtrs, "recv_count_ptrs", Host, true, true),
        row(K::EpPayload, F::EplbExpertLoad, "eplb_expert_load", Device, true, false),
        row(K::Logits, F::NextTokenLogits, "next_token_logits", Either, false, false),
        row(K::Logits, F::Logits, "logits", Either, false, false),
        row(K::Logits, F::LogitOffsets, "logit_offsets", Device, false, false),
        row(K::HiddenStates, F::LastHiddenState, "last", Device, false, false),
        row(K::HiddenStates, F::LastHiddenStatePerDevice, "last_per_device", Device, false, false),
        row(K::HiddenStates, F::AllHiddenStates, "all", Device, false, false),
        row(K::HiddenStates, F::AllNormalizedHiddenStates, "all_normalized", Device, false, false),
        row(K::HiddenStates, F::SelectedLayerHiddenStates, "selected_layers", Device, false, false),
        row(K::HiddenStates, F::StageBoundaryOutputs, "stage_boundary", Device, false, false),
        row(K::HiddenStates, F::HiddenStateTap, "tap", Device, false, false),
        row(K::StageBoundary, F::StageBoundaryInputs, OPEN, Device, false, true),
        row(K::ConvStates, F::ConvStates, "states", Device, false, false),
        row(K::SparseIndices, F::SparseIndexRows, "rows", Device, false, false),
        row(K::VisionRows, F::VisionRow, OPEN, Either, false, false),
        row(K::VisionSegments, F::VisionSegment, OPEN, Either, false, false),
        row(K::VisionRowIndex, F::VisionRowIndex, OPEN, Either, false, false),
        row(K::VisionSelfIndex, F::VisionSelfIndex, OPEN, Either, false, false),
        row(K::VisionHostMax, F::VisionHostMax, OPEN, Host, false, false),
        row(K::VisionEmbeddings, F::VisionEmbeddings, "image_embeddings", Device, false, false),
        row(K::ItemPositions, F::ItemPositionIds, "position_ids", Host, false, true),
        row(K::ItemPositions, F::PositionAdvance, "position_advance", Host, false, true),
        row(K::SpecDecode, F::DraftTokens, "draft_tokens", Either, false, true),
        row(K::SpecDecode, F::DraftProbs, "draft_probs_full", Device, false, false),
        row(K::SpecDecode, F::Seed, "seed", Either, false, true),
        row(K::SpecDecode, F::Temperature, "temperature", Either, false, true),
        row(K::SpecDecode, F::TopK, "top_k", Either, false, true),
        row(K::SpecDecode, F::MaxK, "max_k", Host, false, true),
        row(K::SpecDecode, F::TopP, "top_p", Either, false, true),
        row(K::SpecDecode, F::MinTopP, "min_top_p", Host, false, true),
        row(K::SpecDecode, F::InThinkingPhase, "in_thinking_phase", Either, false, false),
        row(K::SpecDecode, F::DraftScores, "draft_scores", Device, false, false),
        row(K::SpecDecode, F::DraftScoreCoeffs, "draft_score_coeffs", Device, false, false),
        row(K::TokenBitmask, F::PinnedBitmask, "pinned_bitmask", Host, false, true),
        row(K::TokenBitmask, F::WaitPayload, "wait_payload", Host, true, true),
        row(K::TokenBitmask, F::DeviceBitmaskScratch, "device_bitmask_scratch", Device, false, true),
        // The selected profile promotes its per-step inputs to device views.
        row(K::Watermark, F::WatermarkInput, OPEN, Device, true, true),
        row(K::SpecDecodeOutputs, F::NumAccepted, "num_accepted", Either, false, true),
        row(K::SpecDecodeOutputs, F::NextTokens, "next_tokens", Either, false, true),
        row(K::SpecDecodeOutputs, F::NextDraftTokens, "next_draft_tokens", Either, false, true),
        row(K::SpecDecodeOutputs, F::NextDraftScores, "next_draft_scores", Device, false, false),
        row(K::SpecDecodeOutputs, F::VerifyLengths, "verify_lengths", Device, false, false),
        // Device only, as the carry copies it into accelerator storage and the
        // C API copy path reads device sources only.
        row(K::SpecDecodeOutputs, F::NextDraftProbs, "next_draft_probs", Device, false, false),
        // Device only, carried as the draft distributions are.
        row(K::SpecDecodeOutputs, F::NextWatermarkState, "next_watermark_state", Device, false, false),
        row(K::DebugOutputs, F::DebugOutput, OPEN, Either, false, true),
        row(K::BlockDiffusionInputs, F::BlockDiffusionTokens, "tokens", Device, false, true),
        row(K::BlockDiffusionInputs, F::BlockDiffusionRowOffsets, "input_row_offsets", Device, false, true),
        row(K::BlockDiffusionInputs, F::BlockDiffusionScLogits, "sc_logits", Device, false, true),
        row(K::BlockDiffusionInputs, F::BlockDiffusionScEnabled, "sc_enabled", Device, false, true),
        row(K::BlockDiffusionInputs, F::BlockDiffusionTemperature, "temperature", Device, false, true),
    ]
};

/// Other names a field goes by. MAX's `DecoderInputs` contract names the row
/// offsets `input_row_offsets` and their host copy `host_input_row_offsets`,
/// where a `ragged_batch` group names them `row_offsets` and
/// `host_row_offsets`.
const ALIASES: &[(Kind, &str, Field)] = &[
    (Kind::RaggedBatch, "input_row_offsets", Field::RowOffsets),
    (
        Kind::RaggedBatch,
        "host_input_row_offsets",
        Field::HostRowOffsets,
    ),
];

/// Which rows of a batch a decoder's head gathers or a tap carries, as the
/// export declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogitRows {
    /// Each request's last row, one slot per request.
    Last,
    /// Each request's last `count` rows, from a verify step.
    Verify,
    /// Every row of the batch.
    All,
}

/// Whether `name` is a hidden-state tap's declaration, in the one form the
/// export writes: `tap:layers=2,3:final_norm=1:rows=last:per_device=0`.
fn is_tap_declaration(name: &str) -> bool {
    let flag = |value: &str| matches!(value, "0" | "1");
    let mut fields = name.split(':');
    let mut field = |key: &str| fields.next().and_then(|field| field.strip_prefix(key));
    field("tap").is_some_and(str::is_empty)
        && field("layers=")
            .is_some_and(|layers| layers.split(',').all(|layer| layer.parse::<i64>().is_ok()))
        && field("final_norm=").is_some_and(flag)
        && field("rows=").is_some_and(|rows| matches!(rows, "last" | "verify" | "all"))
        && field("per_device=").is_some_and(flag)
        && fields.next().is_none()
}

impl Field {
    fn row(self) -> &'static Row {
        FIELDS
            .iter()
            .find(|row| row.field == self)
            .expect("every field has a row")
    }

    /// The field of `kind` named `name`, if the engine can feed one.
    #[must_use]
    pub fn parse(kind: Kind, name: &str) -> Option<Self> {
        // A tap is named by its declaration, never by its row's placeholder.
        if kind == Kind::HiddenStates && is_tap_declaration(name) {
            return Some(Self::HiddenStateTap);
        }
        FIELDS
            .iter()
            .filter(|row| row.field != Self::HiddenStateTap)
            .find(|row| row.kind == kind && (row.name == name || kind.is_open()))
            .map(|row| row.field)
            .or_else(|| {
                ALIASES
                    .iter()
                    .find(|(k, alias, _)| *k == kind && *alias == name)
                    .map(|(.., field)| *field)
            })
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        self.row().name
    }

    #[must_use]
    pub fn residency(self) -> Residency {
        self.row().residency
    }

    #[must_use]
    pub fn is_persistent(self) -> bool {
        self.row().persistent
    }

    #[must_use]
    pub fn is_required(self) -> bool {
        self.row().required
    }
}

impl fmt::Display for Field {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
