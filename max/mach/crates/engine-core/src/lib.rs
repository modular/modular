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
//! Shared types and trait surfaces for the engine: pure-CPU value
//! types (`Config`, `ModelParams`, `KVCacheConfig`, `InputSlotMap`,
//! `SamplerConfig`), the GPU-facing component traits (`RuntimeBridge`,
//! `Sampler`, `Executor`), the unified KV value types, and the MAX
//! C-API RAII handle aliases (`TensorHandle`, etc.).

pub mod async_exec;
pub mod async_token_stream;
pub mod block_diffusion;
pub mod capi_handle;
pub mod config;
pub mod device_refs;
pub mod device_rows;
pub mod diffusion;
pub mod diffusion_condition;
pub mod diffusion_schedule;
pub mod disagg;
pub mod drafter_provenance;
pub mod dtype;
pub mod engine_handle;
pub mod eplb;
pub mod generation_config;
pub mod grammar_mask_gate;
pub mod image_program;
pub mod kv_arena;
pub mod kv_manager;
pub mod kv_sizing;
pub mod kv_step_adapt;
pub mod label_scoring;
pub mod media_ingest;
pub mod mef_hash;
pub mod memory_ledger;
pub mod minimax_h3_packing;
pub mod minimax_h3_rope;
pub mod minimax_h3_video_vae;
pub mod minimax_h3_video_vae_config;
pub mod minimax_m3_dspark_contract;
pub mod minimax_m3_vision_config;
pub mod mixed_step_split;
pub mod model_registry;
pub mod mrope;
pub mod multimodal_merge;
pub mod nvtx;
pub mod overlap;
pub mod overlap_helpers;
pub mod penalty;
pub mod phase;
pub mod pipeline_artifact;
pub mod process_exit;
pub mod ready_batch;
pub mod request;
pub mod sampled_proposals;
pub mod scheduling_types;
pub mod slot_map_check;
pub mod strict_json;
pub mod tensor_program;
#[cfg(any(test, feature = "test-util"))]
pub mod test_logs;
#[cfg(any(test, feature = "test-util"))]
pub mod test_models;
#[cfg(any(test, feature = "test-util"))]
pub mod test_spec_boot;
#[cfg(feature = "test-util")]
pub mod test_util;
pub mod token;
pub mod traits;
pub mod tree_signature;
pub mod verify_cost;
pub mod verify_width;
pub mod vision_compat;
pub mod vision_embedding_cache;
pub mod vision_plan;

pub use async_exec::{
    ArenaCopy, AsyncExecToken, DeviceEventToken, DeviceFence, FenceState, HostCopy, HostPadToken,
    HostRegionChunks, HostRegionToken, PeerCopyEngine,
};
pub use async_token_stream::{AsyncTokenStream, PushTokenError, StreamError};
pub use capi_handle::{
    CAPIHandle, CompileConfigHandle, CompiledModelHandle, Deleter, DeviceHandle, ModelHandle,
    RuntimeConfigHandle, RuntimeContextHandle, StatusHandle, TensorHandle, TensorMapHandle,
    TensorSpecHandle, WeightsRegistryHandle,
};
pub use config::{
    Cardinality, Config, DCP_POSITION_INTERLEAVE, Dcp, DcpSlot, DispatchMetadataField,
    DispatchMetadataSchema, DkvLoadBounds, DkvTierSkip, EP_NUM_GROUPS, EpCompatibilityError,
    ExecutableLoad, ExtraInputKind, ExtraInputSpec, FieldCardinality, HostStagingAlloc,
    HostTierConfig, IndexerScratchGeometry, InputSlotMap, InputSlotValidationError, KVCacheConfig,
    KVCacheConfigError, KvAttn, KvQuant, KvStorage, MetadataResidency, ModelParams, PageCaching,
    PartitionPolicy, PipelineDraftWeights, RecurrentLeafConfig, RingPoolConfig,
    SamplerCompatibilityError, SamplerConfig, SamplerConfigError, SamplerOverrides, SamplerSource,
    SamplerUnspecified, SpecAlgorithm, SpecCompatibilityError, SpecCompatibilityOptions,
    SpecDecodeConfig, StatePoolConfig, StatePoolConfigError, StatePoolSlots, TailRingConfig,
    VisionDevicePolicy, VisionFamily, WeightAdaptation,
};
pub use diffusion::{
    AudioOut, AudioSampleFormat, AudioVideoGeometry, AudioVideoOutputStore, AudioVideoStream,
    AvOutput, BundleDeviceApi, BundleDevices, BundleEncoding, BundleGeometry, BundleManifest,
    BundleSchedule, ContainerFormat, DiffusionJob, DiffusionOutputStore, DiffusionParams,
    DiffusionRequestBounds, DiffusionRequestError, GeneratedAudioVideo, GeneratedImage,
    ImagePreprocess, ImagePresentation, LatentStream, OutputRef, ShiftStream, StageInput,
    StageInputKind, StageManifest, StagePlacement, StageWall, VideoFrameFormat, VideoOut,
};
pub use diffusion_condition::{
    AdmittedPrompt, ConditionError, ConditionKind, ConditionRole, DiffusionCondition,
    admit_keyframes,
};
pub use dtype::{Dtype, FP4_KV_CACHE_FORMAT};
pub use engine_handle::{
    CancelSpyEngine, CapacitySnapshot, EngineError, EngineHandle, FakeEngine, PrefillRefusal,
    PrefillRefusalReason, Submission, SubmitKind, TextSubmit, check_queue_depth,
};
pub use engine_telemetry::{metrics::RequestFinishReason, probe, timing::RequestTracker};
pub use generation_config::{
    Comparability, ParameterProvenance, PublishedConfig, PublishedConfigState, PublishedSampling,
    SamplingProvenance, SamplingSource, describe_sampling, load_published_sampling,
    spec_sampling_note,
};
pub use grammar_mask_gate::{
    GRAMMAR_MASK_GATE_TIMEOUT, GrammarMaskGate, SpecBitmaskRows, mask_gate_closed_at_launch,
    mask_gate_timeouts,
};
pub use kv_manager::{
    Admitted, BatchRow, BatchView, BuiltKvSteps, CommitPhase, DECODE_RESERVE_PAGES, DispatchRecord,
    DpPrefixHits, ImportOp, ImportPlacement, ImportResult, KvAdmit, KvAdmitCtx, KvDemand,
    KvDemandQuery, KvError, KvEvents, KvEvictionStat, KvExport, KvGrowError, KvGrowReach,
    KvImageHold, KvImageLayout, KvLeafPages, KvLeafStats, KvLease, KvLeaseHandle, KvLoad,
    KvLoadItem, KvMemoryBudget, KvOom, KvOp, KvRefusal, KvRelease, KvRetypeStat, KvSparseReclaim,
    KvSparseStats, KvSpecWidth, KvStats, KvStepInputs, KvTierPresence, LeafDecl, LeafDeclCtx,
    LeafDeclKind, LeafDeviceBinding, LeafGraph, LeafId, LeafLut, LeafRole, LeafRows, LeafShape,
    LeafSource, ReplicaPages, ScratchInit, SparseLuts, SpecScratch, StepPhase, TransferPoll,
    leaf_decls,
};
pub use kv_step_adapt::{paged_group_leaves, paged_leaf_of_group};
pub use label_scoring::{LabelScoring, LabelScoringError};
pub use media_ingest::{
    ClipItemPreprocessor, ExternalEmbedding, FrameItemPreprocessor, ImageItemPreprocessor,
    MediaIngestError, MediaInput, MediaModality, PreparedClipItem, PreparedImageItem,
    PreparedMedia, QwenClipPreprocessor, QwenImagePreprocessor, SegmentedClipPreprocessor,
    VideoItemPreprocessor, VideoPipeline, prepare_request_media, scan_placeholder_runs,
    video_contract,
};
pub use model_registry::{ClipSpanTokens, ModalityTokens, MultimodalTokens, VisionDescriptor};
pub use multimodal_merge::{MM_OOB_INDEX, compute_multimodal_merge_indices};
pub use overlap::{LaunchedBatch, OverlapError, RetireResult};
// Re-exported so KV implementors and callers name the media hash span and the
// page key type without depending on `page-hash` directly.
pub use page_hash::{MediaHashSpan, PageKey};
pub use process_exit::exit_now;
pub use ready_batch::{
    BatchType, DeviceVisionEmbeddings, ExecutionResult, KVCacheInputs, LOOKBACK_DEPTH,
    MAGIC_DRAFT_TOKEN_ID, PendingPull, ReadyBatch, SequenceInfo, SpecDraftShapeError,
    SpecPerRowVerify, VisionBatchInputs,
};
pub use request::{
    EmbeddingHandle, EmbeddingSource, GrammarSpec, PrefixCachePolicy, Request, RequestId,
    RequestImage, cache_salt_key,
};
pub use scheduling_types::{PrefillEntry, RequestView, SchedulingDecision, SchedulingState};
pub use token::SampledToken;
pub use traits::{
    CapturedVerifyCost, CheckpointIdentity, ContextStepMode, DeclaredDevice, DeclaredTensor,
    Executor, ExecutorFacts, HostTask, RuntimeBridge, Sampler, SamplerCapabilities,
    SpecMetricsSnapshot, StepOverlap, TensorRangeCopy, TensorSide,
};
pub use verify_cost::{
    COST_REPLAYS, EventWindow, SharedCostLength, StepTiming, StepTimingFeed, WidthRun, cost_length,
    has_timed_cost, log_captured_verify_costs, record_captured_width, replay_median, replay_needed,
    shared_cost_length, time_by_events, usable_step_time, warn_mixed_cost_lengths,
    warn_short_cost_lengths,
};
pub use vision_embedding_cache::{CachedEmbedding, VisionCacheLease, VisionEmbeddingCache};
