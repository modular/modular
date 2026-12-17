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
//! Top-level engine driver.
//!
//! `Engine` owns the runtime bridge, KV cache, executor, scheduler, and worker
//! lifecycle. [`Engine::run`] drives all of them from one loop thread;
//! [`Engine::step`] runs a single iteration of that loop on the caller's thread.
//!
//! One thread is enough; [`Engine::run`] says why.

// This module aggregates timing/telemetry: elapsed durations (u128 micros) and
// event counters are converted to u64/f64 for metric reporting where the
// precision loss and truncation are irrelevant, inline timing helpers bind
// `_t`, and the step loop is long by nature.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::used_underscore_binding,
    clippy::too_many_lines
)]
// The registry boot runs on the types `clippy.toml` refuses; `artifact.rs`
// turns the lint back on. The `[lints]` table also allows it, but Bazel applies
// that table only to CI builds.
#![allow(clippy::disallowed_types, reason = "the registry boot")]

pub mod artifact;
mod engine_loop;
pub mod memory_probe;
pub mod pipeline;
mod startup_memory;
mod step_log;
pub mod unified_boot;

pub use unified_boot::{
    disagg_refusal, disagg_refusal_with_env, unified_kv_refusal, unified_kv_refusal_with_env,
};

/// The geometry the unified KV pool settled on, for result files and logs
/// (design 3.4): what replaces the old per-class page counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPoolSummary {
    /// Pool bytes per device (`N + M * H`), the workspace not included.
    pub pool_bytes: u64,
    /// The huge page `H`, the LCM of the leaf pages.
    pub huge_page_bytes: u64,
    /// Huge pages `M`.
    pub huge_pages: u64,
    /// Little pages per huge page, by leaf name.
    pub leaf_ratios: Vec<(String, u32)>,
}

use std::{
    env,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, Config, DiffusionJob, DiffusionRequestError, EngineError, GeneratedImage,
    KvQuant, ModelParams, Request, RequestId, RuntimeBridge, SamplerConfig, SamplerOverrides,
    SpecCompatibilityOptions, SpecMetricsSnapshot, Submission, SubmitKind, TextSubmit,
    config::Speculation, phase::Phase, scope,
};
use engine_sched::{DefaultSchedulingPolicy, RequestManager, Scheduler};
use smallvec::SmallVec;
use tokio::sync::Notify;
use tracing::{error, info, warn};

// ===== The unified cache's KV tier =========================================

/// The KV tier attached to the unified cache: dKV's connector tier over an
/// external store, or the in-process host/disk tier. Both are `LeafTier`s over
/// their own `LeafStore`, kept distinct here rather than erased behind
/// `dyn TierBackend` so shutdown can drain them through the concrete tier's
/// `in_flight`.
enum UnifiedTier {
    #[cfg(feature = "dkv")]
    Dkv(Arc<engine_dkv::LeafTier<engine_dkv::ConnectorStore>>),
    Host(Arc<engine_kv::LeafTier<engine_host_tier::HostTierStore>>),
}

impl UnifiedTier {
    /// Loads and saves still tracked (posted or staged), for the shutdown
    /// drain.
    fn in_flight(&self) -> (usize, usize) {
        match self {
            #[cfg(feature = "dkv")]
            Self::Dkv(tier) => tier.in_flight(),
            Self::Host(tier) => tier.in_flight(),
        }
    }
}

// ===== Engine lifecycle state ==============================================

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum EngineState {
    Uninitialized = 0,
    Initialized = 1,
    Running = 2,
    Shutdown = 3,
}

impl From<u8> for EngineState {
    fn from(v: u8) -> Self {
        match v {
            0 => Self::Uninitialized,
            1 => Self::Initialized,
            2 => Self::Running,
            _ => Self::Shutdown,
        }
    }
}

impl EngineState {
    /// Shared by admission and the readiness probe so the two cannot drift.
    const fn accepts_work(self) -> bool {
        matches!(self, Self::Initialized | Self::Running)
    }
}

/// The identity the dKV store hash (`kv_config_hash` v5) folds beside the
/// layout: what computed the blocks, so a restart on a revised drafter,
/// target or vision encoder rekeys (purges) the share instead of restoring
/// stale KV.
///
/// The target term is `target_identity`: the binding identity of the
/// resident executable's weight-registry contract — its recorded
/// registry, its recorded checkpoint shard digests, and the MEF's own
/// binding hash — captured at the LOAD, never a re-read here. A base
/// boot's bridge load checked the contract against the bytes it read,
/// and a spec-only boot's adapter load did the same against the spec
/// MEF's contract; `Engine::initialize` captured what each verified. The
/// shard verification itself — the recorded digests hashed against the
/// checkpoint bytes, and its refusal — runs only on a boot whose dKV
/// tier attaches (the stale-KV hazard the digests protect exists only
/// there), and it refuses the TIER, never the boot: a refused capture
/// returns no identity here and `bring_up_dkv_unified` skips the tier
/// with the reason the load already warned, so a checkpoint that moved
/// under its MEF costs the share, not the serving pod. A non-dKV boot
/// keeps main's exact behavior, no hash pass and no refusal, and its
/// captured identity keys the recorded (unverified) digests, which no
/// fold reads on such a boot. So a re-exported target
/// MEF whose bytes moved — a graph change, a compiler or toolchain bump,
/// a pure recompile with them — rekeys at an unchanged registry (a
/// recompile republishes the share each time, and a recompile is what
/// every engine-image bump performs), and a fine-tune rekeys through
/// the digests its re-export records, the exact revision class the
/// registry-plus-binding fold kept silent on (DISTINF-815). The
/// captured-at-load discipline narrows the in-place-republish race a
/// re-read carried — a MEF replaced between the load and the tier's
/// handshake can no longer key the share — but the load itself still
/// reads the published MEF twice (compile, then contract), so a
/// republish inside the load window remains, as does the shard check's
/// own re-open window; both are confined to gated boots. An export
/// without the sidecar folds the `unrecorded-contract` marker; one whose
/// sidecar records no shards folds the `unrecorded-shards` line in their
/// place — the boot does not refuse either; an adapter that verifies no
/// contract captures nothing and folds the marker too. The drafter term
/// is the spec MEF sidecar's drafter record, resolved in the one
/// capability snapshot. Both were verified before the tier attaches:
/// the load read the target contract, and `validate_spec_drafter_files`
/// re-hashed the drafter's files — a dKV boot of a drafter whose export
/// records one, without the record, never gets that far.
///
/// The vision term is the vision MEF's weight-registry contract plus the
/// MEF's own binding hash — the same composite, recorded shard digests
/// included — for the encoder whose embeddings feed media prefix caching's
/// image-token pages, the third producer of KV content. `vision_checkpoint`
/// is the identity the encoder's load verified (`Engine::initialize`
/// captured it right after `load_vision_model`, which refuses the boot on
/// a registry disagreement and the tier on a shard one), so the identity
/// folds what the engine actually serves
/// rather than re-reading — and re-hashing — the vision MEF here. A revised
/// encoder export rekeys when its MEF bytes moved — a graph-only fix does —
/// and a pure recompile rekeys with it; a fine-tuned encoder rekeys through
/// the digests its re-export records, like the target. A text boot folds the
/// `no-vision` marker; a vision export without a sidecar folds the
/// unrecorded marker, like the target term.
/// `None` means the tier must not attach: a `Refused` capture on either
/// term — the load already warned the reason — answers with the skip
/// main's snapshot check performed, so the boot keeps serving without
/// dKV (`bring_up_dkv_unified` is best-effort: the tier never blocks
/// serving, and a fine-tune swapped in without a re-export costs the
/// share, not the boot).
#[cfg(feature = "dkv")]
fn dkv_identity(
    config: &engine_core::Config,
    model: &engine_core::ModelParams,
    target_identity: &engine_core::CheckpointIdentity,
    vision_checkpoint: &engine_core::CheckpointIdentity,
) -> Option<engine_dkv::IdentityHashInput> {
    let target = match target_identity {
        engine_core::CheckpointIdentity::Unrecorded => {
            engine_dkv::IdentityHashInput::UNRECORDED_TARGET.to_owned()
        }
        engine_core::CheckpointIdentity::Verified { identity, .. } => identity.clone(),
        engine_core::CheckpointIdentity::Refused(_) => return None,
    };
    let drafter = config
        .spec_mef_capabilities()
        .drafter_digest
        .clone()
        .unwrap_or_else(|| engine_dkv::IdentityHashInput::NO_DRAFTER.to_owned());
    let vision_checkpoint = if config.vision_mef_path.is_empty() {
        engine_dkv::IdentityHashInput::NO_VISION.to_owned()
    } else {
        vision_term(vision_checkpoint).ok()?
    };
    Some(engine_dkv::IdentityHashInput {
        model: model.name.clone(),
        target_checkpoint: target,
        drafter,
        vision_checkpoint,
    })
}

/// The dKV identity's vision term for the encoder whose contract read gave
/// `identity`: its digest, or the unrecorded marker for an export without a
/// sidecar. A complete engine and a pipeline's stages both fold it.
///
/// # Errors
/// The reason a `Refused` capture names. No term may key the share then,
/// so the boot serves without its tier.
#[cfg(feature = "dkv")]
pub fn vision_term(identity: &engine_core::CheckpointIdentity) -> Result<String, String> {
    match identity {
        engine_core::CheckpointIdentity::Unrecorded => {
            Ok(engine_dkv::IdentityHashInput::UNRECORDED_VISION.to_owned())
        }
        engine_core::CheckpointIdentity::Verified { identity, .. } => Ok(identity.clone()),
        engine_core::CheckpointIdentity::Refused(reason) => Err(reason.clone()),
    }
}

/// Why a dKV tier on an engine from parts does not attach, by the rule
/// [`Config::attached_dkv_endpoint`] applies on the legacy boot.
#[cfg(any(feature = "dkv", test))]
fn parts_dkv_skip(prefix_caching: bool) -> Option<engine_core::DkvTierSkip> {
    (!prefix_caching).then_some(engine_core::DkvTierSkip::PrefixCachingOff)
}

/// The telemetry reason for a tier the config refused, or `None` for one the
/// boot never asked for — that arm returns before this is reached, but the
/// mapping stays total so a new skip variant has to choose.
#[cfg(feature = "dkv")]
fn dkv_tier_refusal(
    skip: engine_core::DkvTierSkip,
) -> Option<engine_telemetry::metrics::DkvTierRefusal> {
    use engine_core::DkvTierSkip;
    use engine_telemetry::metrics::DkvTierRefusal;

    match skip {
        DkvTierSkip::NoEndpoint => None,
        DkvTierSkip::PrefixCachingOff => Some(DkvTierRefusal::PrefixCachingOff),
    }
}

/// Records how the dKV tier bring-up ended. Best-effort: the tier is not
/// required to serve, so an attach that never happened is invisible in every
/// other series — the engine just misses cache — and this is what a monitor
/// reads to tell a share that lost its tier from one that never asked.
#[cfg(feature = "dkv")]
fn record_dkv_tier_bring_up(outcome: engine_telemetry::metrics::DkvTierOutcome) {
    engine_telemetry::metrics::record_dkv_tier_bring_up(outcome);
}

/// The step of the dKV attach that gave up and the error it gave up on, so
/// each boot logs and records the failure once.
#[cfg(feature = "dkv")]
struct DkvAttachError {
    failure: engine_telemetry::metrics::DkvTierFailure,
    message: String,
}

#[cfg(feature = "dkv")]
impl DkvAttachError {
    fn new(
        failure: engine_telemetry::metrics::DkvTierFailure,
        error: impl std::fmt::Display,
    ) -> Self {
        Self {
            failure,
            message: error.to_string(),
        }
    }

    /// Logs the failure and records its step. The tier is best-effort, so
    /// the engine serves without it.
    fn report(self) {
        warn!(
            error = %self.message,
            "dKV bring-up failed; continuing without the external KV tier"
        );
        record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Failed(
            self.failure,
        ));
    }
}

// ===== Engine ==============================================================

/// What the request path and the step loop read, resolved by the boot.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)] // independent capability and mode flags
pub struct EngineSettings {
    /// The most requests one step batches.
    pub max_batch_size: usize,
    /// The most tokens one request holds, prompt and generated together.
    pub max_seq_len: usize,
    /// The most requests waiting to be scheduled; a submit past it is shed.
    pub max_queue_size: usize,
    /// The sampling a request gets for each parameter it leaves unset.
    pub sampler: SamplerConfig,
    /// The `min_new_tokens` a request gets when it sets none.
    pub min_new_tokens: usize,
    /// Whether the engine encodes the images a request carries.
    pub media: bool,
    /// Whether overlap was asked for; it runs only where the executor can.
    pub overlap: bool,
    /// Whether an idle EP engine keeps joining cross-node forwards.
    pub ep_idle_step: bool,
    /// Whether the engine serves block-diffusion text generation: the
    /// executor's denoise loop runs inside the step's sample phase, and
    /// admission refuses sampling parameters the schedule owns.
    pub block_diffusion: bool,
    /// The block-diffusion canvas length, when [`Self::block_diffusion`]:
    /// a request's stream ring holds two of them, so a client keeping
    /// pace is not failed at a canvas burst. `0` on a token engine.
    pub block_diffusion_canvas_length: usize,
    /// The tokens that open and close the model's reasoning span, from the
    /// artifact. A thinking temperature applies only where they are known.
    pub reasoning_token_ids: Option<[i64; 2]>,
}

impl EngineSettings {
    fn from_config(config: &Config) -> Self {
        Self {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            max_queue_size: config.max_queue_size,
            sampler: config.sampler.clone(),
            min_new_tokens: 0,
            media: !config.vision_mef_path.is_empty(),
            overlap: config.overlap_enabled,
            ep_idle_step: config.ep_idle_step,
            block_diffusion: config.block_diffusion.is_some(),
            block_diffusion_canvas_length: config
                .block_diffusion
                .as_ref()
                .map_or(0, |p| p.contract.canvas_length as usize),
            reasoning_token_ids: None,
        }
    }
}

/// What [`Engine::from_parts`] takes: everything a boot built and warmed
/// without [`Engine::initialize`].
pub struct EngineParts {
    pub settings: EngineSettings,
    /// An opened runtime, holding every model the executor runs.
    pub rt: Box<dyn RuntimeBridge>,
    /// Allocated and warmed.
    pub executor: Box<dyn engine_core::Executor>,
    pub scheduler: Scheduler,
    /// Allocated, the cache the executor and the scheduler were built over.
    pub kv: Arc<engine_kv::UnifiedKvCache>,
    /// The ids every token request stops on.
    pub eos_token_ids: SmallVec<[i64; 4]>,
    /// Width of the decoder's logits, the bound on a request's token ids.
    pub vocab_size: usize,
    pub speculation: Speculation,
    /// The ordinal of each device `rt` opened, in device-index order.
    pub device_ordinals: Vec<usize>,
    /// The host/disk tier to attach to `kv`, if any.
    pub host_tier: Option<engine_core::HostTierConfig>,
    /// What a P/D role keys its hand-off on. The role itself is the
    /// scheduler's, so the two cannot disagree; a role without these fails.
    pub transfer: Option<TransferParts>,
    /// The dKV tier to attach to `kv`, if any. Best effort, as on the legacy
    /// boot: a tier that cannot come up is logged and the engine serves
    /// without it.
    pub dkv: Option<DkvParts>,
}

/// The artifact's records a P/D role on an engine from parts is keyed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferParts {
    /// The artifact's model id, from `PipelineArtifact::transfer_model_id`.
    pub model_id: String,
    /// Scheduler tokens per page, as the artifact recorded it.
    pub page_size: usize,
    /// The decode context parallelism `(size, interleave)` the artifact's
    /// pages are laid out under.
    pub dcp: (usize, usize),
    /// What an import from a PP prefill checks the decoder by, or `None`
    /// without a pipeline import.
    pub pipeline: Option<PipelineDecode>,
}

/// A decoder booted from an artifact, as a PP prefill checks it: the KV
/// groups its pages hold and the checkpoint it loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineDecode {
    /// The decoder's attention groups on one device of a replica, in group
    /// order, as the artifact's KV records derive them.
    pub groups: Vec<engine_core::KVCacheConfig>,
    /// The checkpoint directory the decoder's weights load from.
    pub weights_path: String,
    /// The drafter's checkpoint directory (`--spec-model-path`), if any.
    pub draft_weights_path: Option<String>,
}

/// What a P/D hand-off is keyed on, which either boot fills from its own
/// records. Two legs pair only when their compat digests agree, and the
/// digest folds in the model id, the KV layout these shape and its windows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferFacts {
    /// The served model's id, folded into the compatibility digest.
    pub model_id: String,
    /// Scheduler tokens per page.
    pub page_size: usize,
    /// Decode context parallel size and interleave.
    pub dcp: (usize, usize),
}

/// The `--dkv-*` flags, resolved: each `None` keeps the connector's
/// built-in bound.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent `--dkv-*` switches
pub struct DkvSettings {
    /// The dKV control-plane endpoint.
    pub endpoint: String,
    /// The round budget and the load breaker's policy.
    pub load_bounds: engine_core::DkvLoadBounds,
    /// How long a load plan stays valid between planning and transfer.
    pub plan_ttl_ms: Option<u64>,
    /// Ask a hinted request's first peer while the co-located dKV answers.
    pub overlap_peer_lookups: bool,
    /// Write the pages a hinted peer filled back to the co-located dKV.
    pub offload_peer_loads: bool,
    /// Place each saved block by its placement key, one region per key.
    pub sequence_major_striping: bool,
    /// Give dKV a unit for each recurrent leaf, so it holds rungs.
    pub recurrent_state: bool,
}

/// What a dKV tier on an engine from parts is keyed on beside its KV layout:
/// the store hash folds both, so two engines share blocks only when they
/// computed them from the same model, export and checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DkvParts {
    pub settings: DkvSettings,
    /// The served model's id.
    pub model_id: String,
    /// A digest of what computed the blocks that the layout does not say:
    /// the graphs and the checkpoint revisions they were exported from.
    /// Folded as the target term, so a re-export rekeys (purges) the share.
    pub export_digest: String,
    /// Whether the engine encodes images, whose embeddings fill the
    /// image-token pages media prefix caching shares.
    pub images: bool,
}

/// Reads the PP manifest a decoder imports from.
fn read_pipeline_manifest(path: &str) -> Result<engine_pp::manifest::PipelineManifest, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
        .map_err(|e| e.to_string())
}

/// The connector a decoder whose KV groups are `configs`, over
/// `page_size`-token pages, imports a PP prefill's hand-off through:
/// complete engines' handles go through `ordinary`, a pipeline's through the
/// complete model's class geometry, which the per-stage scatter splits by
/// layer. The caller has checked the decoder against `manifest`.
///
/// Every stage is TP1, so the decoder is TP1, or `dcp` `(size, interleave)`
/// ranks that each own whole stage pages: the hand-off is digested over one
/// rank's geometry, and rank `r`'s logical page `k` reads stage page
/// `k * size + r`.
///
/// `leaf_groups` is the decoder group each pipeline leaf lands in
/// ([`engine_disagg::pipeline::leaf_groups`]); `None` when the decoder's
/// groups are in the pipeline's leaf order, as a registry decoder's are.
/// `draft_window` is the window of a manifest's `DSpark` draft leaf, which
/// the stages hand off alone.
#[allow(clippy::too_many_arguments)]
fn pipeline_connector(
    contract: engine_disagg::pipeline::PipelineContract,
    draft_window: Option<usize>,
    configs: &[engine_core::KVCacheConfig],
    page_size: usize,
    dcp: (usize, usize),
    ordinary: engine_disagg::ConnectorSetup,
    leaf: &engine_disagg::LeafLayout,
    transport: &Arc<dyn engine_disagg::KvTransport>,
    leaf_groups: Option<Vec<usize>>,
) -> Result<Arc<dyn engine_kv::KvTransferConnector>, String> {
    let rows = contract.row_leaves.iter().filter(|&&row| row).count();
    let (mut setup, ranks) = pipeline_import_setup(
        &ordinary,
        configs,
        page_size,
        dcp,
        leaf,
        contract.leaves.len(),
        rows,
    )?;
    let leaf_groups = leaf_groups.unwrap_or_else(|| (0..contract.leaves.len()).collect());
    // The pipeline ships a DSpark draft's window alone: its group lands
    // that range here, though the decoder keeps every page of it.
    if let (Some(draft), Some(draft_window)) = (contract.draft_leaf, draft_window) {
        let window = setup
            .windows
            .get_mut(leaf_groups[draft])
            .ok_or("the decoder has no group for the pipeline's DSpark draft")?;
        *window = Some(draft_window);
    }
    Ok(Arc::new(
        engine_disagg::pipeline::PipelineImportConnector::with_layout(
            ordinary,
            setup,
            Arc::clone(transport),
            contract,
            Arc::new(engine_disagg::SystemClock),
            leaf_groups,
            ranks,
        )?,
    ))
}

/// [`pipeline_connector`] for a decoder that imports from a pipeline
/// artifact's stages, whose hand-offs carry their split: every one of
/// `configs` is a pipeline leaf, in leaf order, and so is each per-request
/// row its leaf layout holds after them (its KV groups' rings, then a
/// recurrent decoder's state rows), which the stages hand off too.
fn carried_pipeline_connector(
    configs: &[engine_core::KVCacheConfig],
    page_size: usize,
    dcp: (usize, usize),
    ordinary: engine_disagg::ConnectorSetup,
    leaf: &engine_disagg::LeafLayout,
    transport: &Arc<dyn engine_disagg::KvTransport>,
) -> Result<Arc<dyn engine_kv::KvTransferConnector>, String> {
    let rows =
        pipeline::export::ring_groups(configs) + pipeline::export::row_class_groups(leaf).len();
    let (setup, ranks) = pipeline_import_setup(
        &ordinary,
        configs,
        page_size,
        dcp,
        leaf,
        configs.len(),
        rows,
    )?;
    Ok(Arc::new(
        engine_disagg::pipeline::PipelineImportConnector::with_carried_contract(
            ordinary,
            setup,
            Arc::clone(transport),
            Arc::new(engine_disagg::SystemClock),
            ranks,
            rows,
        )?,
    ))
}

/// The complete model's class geometry a pipeline import scatters stage
/// pages into, whose first `exported` groups the stages hand off (`rows` of
/// them per-request rows), and the decoder's ranks.
fn pipeline_import_setup(
    ordinary: &engine_disagg::ConnectorSetup,
    configs: &[engine_core::KVCacheConfig],
    page_size: usize,
    dcp: (usize, usize),
    leaf: &engine_disagg::LeafLayout,
    exported: usize,
    rows: usize,
) -> Result<
    (
        engine_disagg::ConnectorSetup,
        engine_disagg::pipeline::DecoderRanks,
    ),
    String,
> {
    use engine_disagg::pipeline::DecoderRanks;

    let (dcp_size, interleave) = dcp;
    let ranks = if dcp_size > 1 {
        DecoderRanks::Dcp {
            size: dcp_size,
            interleave,
        }
    } else {
        DecoderRanks::Tp1
    };
    if leaf.kv_layout.n_devices != dcp_size.max(1) {
        return Err(if dcp_size > 1 {
            format!(
                "a DCP{dcp_size} pipeline decoder holds one rank per device, not {} devices \
                 per replica",
                leaf.kv_layout.n_devices
            )
        } else {
            "pipeline imports require a TP1 or a page-aligned DCP decoder, as every stage is TP1"
                .into()
        });
    }
    // A group of another DCP degree holds other rows per device page, so a
    // stage's page would not land on one rank's.
    if configs
        .iter()
        .take(exported)
        .any(|kv| kv.dcp().size().max(1) != dcp_size.max(1))
    {
        return Err("every KV group a pipeline hands off must share the decoder's DCP".into());
    }
    // A DCP rank owns whole stage pages, so it imports through one rank's
    // TP1 view of its configs.
    let (rank_configs, rank_page) = pipeline::export::rank_view(configs, page_size, dcp_size);
    let (kv_layout, windows) =
        pipeline::export::import_class_layout(&rank_configs, rank_page, leaf, rows)?;
    let mut setup = ordinary.clone();
    setup.kv_layout = kv_layout;
    setup.windows = windows[..setup.kv_layout.groups.len().min(windows.len())].to_vec();
    Ok((setup, ranks))
}

/// The ordinary connector's setup for `role` over `leaf`, keyed on `facts`.
fn connector_setup(
    role: engine_core::disagg::DisaggRole,
    config: engine_core::disagg::DisaggConfig,
    facts: &TransferFacts,
    leaf: &engine_disagg::LeafLayout,
) -> engine_disagg::ConnectorSetup {
    engine_disagg::ConnectorSetup {
        role,
        config,
        model_id: facts.model_id.clone(),
        kv_layout: leaf.kv_layout.clone(),
        windows: leaf.windows.clone(),
        transfer: leaf.transfer.clone(),
    }
}

const LEGACY_ONLY: &str = "only the legacy boot holds a Config and a ModelParams";

/// The legacy boot's config and model.
struct Legacy {
    config: Config,
    model: ModelParams,
}

/// Top-level driver. Owns every engine subsystem and exposes the
/// public API.
///
/// Lifecycle: [`new`](Self::new) → [`initialize`](Self::initialize) →
/// either [`step`](Self::step) (one iteration on the caller's thread) or
/// [`run`](Self::run) (the loop thread) → [`shutdown`](Self::shutdown).
#[allow(clippy::struct_excessive_bools)] // independent capability and mode flags
pub struct Engine {
    /// What the request path and the loop read.
    settings: EngineSettings,
    /// The legacy boot's config and model, which only it and the KV tiers and
    /// disaggregation it brings up read; `None` on an engine built from parts.
    legacy: Option<Legacy>,
    /// The ids every token request stops on, from the tokenizer side.
    eos_token_ids: SmallVec<[i64; 4]>,
    /// Width of the decoder's logits, the bound on a request's token ids.
    vocab_size: usize,
    /// The speculative settings `initialize` resolves, which bound what a
    /// request may ask of the spec graph.
    speculation: Speculation,

    state: AtomicU8, // EngineState
    running: Arc<AtomicBool>,
    next_id: AtomicU64,
    /// Default seeds for requests that omit one; its own counter so a
    /// reservation never races `next_id`'s.
    next_seed: AtomicU64,

    // Shared mutable state — `rt` is behind a mutex because the runtime bridge
    // holds GPU-context state that init and shutdown reach from outside the
    // loop; once the loop starts, the mutex is uncontended. A trait object so
    // tests can inject a fake without touching real MAX / GPU.
    rt: Arc<Mutex<Box<dyn RuntimeBridge>>>,
    /// `rt` is the real bridge [`Engine::new`] built, which
    /// [`initialize`](Self::initialize) opens and loads.
    real_runtime: bool,

    // The unified KV cache (design 3.12): the engine builds it in
    // `initialize`, once device memory is known, or is handed one.
    /// A cache handed in by [`Engine::with_components`]: not sized, not allocated.
    inject_kv: bool,
    unified_kv: Option<Arc<engine_kv::UnifiedKvCache>>,
    unified_rt_kv: Option<engine_rt::kv_leaves::UnifiedKv>,
    /// The KV tier attached to the unified cache: dKV's connector tier, or the
    /// in-process host/disk tier.
    kv_tier: Option<UnifiedTier>,
    /// The single-device dKV share a pipeline's stages could read, kept from
    /// the tier's bring-up until a pipeline import supplies its hand-off
    /// digest and logs it (`--dkv-decoder-share`).
    #[cfg(feature = "dkv")]
    decoder_share: Option<pipeline::stage_tier::DecoderShare>,
    /// The host tier's pinned staging, dropped after the tier.
    host_tier_region: Mutex<Option<engine_core::HostRegionToken>>,
    /// The host tier's disk directory, deleted after the tier.
    host_tier_offload_dir: Mutex<Option<engine_host_tier::OffloadDir>>,

    // Executor stays accessible after `run()` so engine accessors
    // (e.g. `graph_captured_count`) can query it and `shutdown()` can
    // release sub-components. The loop thread holds an `Arc` clone.
    executor: Arc<Mutex<Option<Box<dyn engine_core::Executor>>>>,
    // Scheduler is consumed by `run()` (moved into the loop thread) so
    // it's `Option`. Re-instated to `None` after `shutdown`.
    scheduler: Option<Scheduler>,

    /// What the adopted executor serves. Read once at adoption: the request
    /// path and the loop read it without the executor lock, which a forward
    /// holds for its whole duration. `overlaps_every_step` and
    /// `step_overlap` are capabilities, not an active mode: the loop decides
    /// whether overlap is active and tells the scheduler, so an un-wired
    /// overlap request stays on the synchronous path.
    facts: engine_core::ExecutorFacts,

    // Submit-side shared state. Cloned from the scheduler during
    // `initialize` so submit/poll work without going through the loop.
    request_mgr: Option<Arc<RequestManager>>,

    // Wake the loop when it is parked (tokio `Notify` because the loop parks
    // through a `block_on`).
    loop_wake: Arc<Notify>,

    // Prefix-cache resets for the running loop, and the scheduler's lease
    // window that says whether a reset needs the loop; `None` before `run`.
    prefix_resets: Option<(
        tokio::sync::mpsc::UnboundedSender<tokio::sync::oneshot::Sender<usize>>,
        Arc<AtomicBool>,
    )>,

    // The loop thread, joined during `shutdown`. A blocking GPU thread
    // (`std::thread`): MAX forward passes block, so this must not be a tokio
    // task on a shared worker pool.
    loop_thread: Option<JoinHandle<()>>,
    // Optional periodic spec metrics logger, enabled by env var.
    spec_metrics_thread: Option<JoinHandle<()>>,
    spec_metrics_stop_tx: Option<mpsc::Sender<()>>,
    /// Device-0 free memory the vision encoder's load took, measured across
    /// [`engine_core::Executor::load_vision_model`]; `None` on a text engine.
    vision_resident_bytes: Option<usize>,
    /// What the vision MEF's load captured of its weight-registry contract
    /// — the registry digest plus the MEF's own binding hash, right after
    /// [`engine_core::Executor::load_vision_model`] verified it — or
    /// `Unrecorded` on a text engine or a sidecar-less export.
    /// `bring_up_dkv_unified` folds it into the store hash's identity so
    /// the share keys on what the load verified, never a re-read of the
    /// vision MEF.
    #[cfg(feature = "dkv")]
    vision_checkpoint_identity: engine_core::CheckpointIdentity,
    /// What the resident executable's load captured of its
    /// weight-registry contract — registry, recorded checkpoint shard
    /// digests checked against the bytes read, MEF binding hash — right
    /// after the base load (`RuntimeBridge::initialize`) or the spec
    /// adapter's load filled it. `Unrecorded` when the resident MEF ships
    /// no sidecar. `bring_up_dkv_unified` folds it into the store hash's
    /// identity, which must key on the contract the load verified rather
    /// than a re-read at identity time; a `Refused` capture skips the
    /// tier (the load already warned the reason).
    #[cfg(feature = "dkv")]
    target_checkpoint_identity: engine_core::CheckpointIdentity,
    /// Whether unified sizing paid the vision encoder's reserve: device 0
    /// bounded the pool once the reserve was held free there.
    vision_reserve_charged: bool,
    /// The largest items of each kind the served profile lays out (a still
    /// image, and a whole clip for a per-clip video family), each of which
    /// a measuring boot's vision warmup runs as its own eager prefill shape
    /// ([`Self::set_vision_warmup_image`], [`Self::set_vision_warmup_clip`]),
    /// with the ledger log's shape name. Empty runs no vision warmup.
    vision_warmups: Vec<(&'static str, engine_core::RequestImage)>,
    /// Whether every vision warmup ran on the stand-in cache, so the ledger's
    /// eager claim holds the encoder's measured peak and no fixed reserve
    /// is claimed for it.
    vision_measured: bool,
    /// The fixed encoder reserve the ledger claimed on device 0: the
    /// unmeasured figure, or zero once the vision warmup measured it.
    vision_reserve_claimed: u64,
    /// Per device, the eager room every graph capture holds free: the
    /// ledger's claims less capture's share (`memory_probe::capture_floor`).
    /// Empty until the pool is sized, and on a boot that sizes none.
    capture_floor: Vec<usize>,
    /// The floor captures on demand hold once serving starts
    /// (`memory_probe::serving_capture_floor`): `capture_floor` less the
    /// margin the bring-up spends.
    serving_capture_floor: Vec<usize>,
    /// A measuring boot's device memory when its eager warmups' mark was
    /// taken: the stand-in arena allocated, the persistent inputs not yet.
    /// The pool is sized against these resident bytes, since the measured
    /// shapes already hold the persistent inputs and what the warmups kept.
    memory_at_arena: Option<Vec<engine_core::kv_sizing::DeviceMemory>>,
    /// Each device's safe KV pool budget paired with its ordinal,
    /// registration order; the pool is its minimum. `None` on a cache this
    /// engine did not size. Retained from the sizing pass so the
    /// post-allocation record logs what each device was budgeted without
    /// recomputing it.
    kv_device_safe_bytes: Option<Vec<(usize, u64)>>,

    /// The transfer connector attached to the KV manager, when a role is on.
    disagg: Option<Arc<dyn engine_kv::KvTransferConnector>>,
    /// The device ordinals a transfer registers, on an engine with no legacy
    /// config to read them from.
    transfer_ordinals: Option<Vec<usize>>,
    /// How long shutdown waits on exports and reads, on an engine with no
    /// legacy config to read it from.
    disagg_shutdown_drain: Duration,
    /// The transport encoder reads go through: the P/D role's when one came
    /// up, else a read-only one on the shared fabric, built on first ask.
    /// Dropped with the P/D transport, before the fabric.
    media_transport: Option<Arc<dyn engine_disagg::KvTransport>>,
    /// The process's NIXL fabric: one agent per device, built for a P/D role,
    /// dKV or encoder pulls, whichever asks first, and shared by them.
    /// Dropped after all of them let go, while the device is still up.
    #[cfg(feature = "dkv")]
    fabric: Option<Arc<engine_disagg::nixl::Fabric>>,
}

/// Whether kernel compaction may migrate mlocked pages; `None` when the
/// sysctl cannot be read (not Linux, or no procfs).
pub(crate) fn compact_unevictable_allowed() -> Option<bool> {
    std::fs::read_to_string("/proc/sys/vm/compact_unevictable_allowed")
        .ok()
        .map(|v| v.trim() != "0")
}

#[allow(clippy::cast_precision_loss)]
fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1_usize << 30) as f64
}

/// Whether `exec` can launch a step behind the step in flight.
fn overlap_capable(exec: &dyn engine_core::Executor) -> bool {
    let facts = exec.facts();
    facts.overlaps_every_step || facts.step_overlap != engine_core::StepOverlap::Off
}

/// Loads the vision encoder through `exec` and returns the device-0 free
/// memory the load took; `None` on a text engine. The bracket holds this load
/// alone, so nothing else that allocates or frees on device 0 is read as the
/// encoder's.
fn load_vision_measured(
    config: &Config,
    exec: &mut dyn engine_core::Executor,
    rt: &mut dyn engine_core::RuntimeBridge,
) -> Option<usize> {
    if config.vision_mef_path.is_empty() {
        exec.load_vision_model(rt);
        return None;
    }
    let free_before = rt.free_gpu_memory_bytes_on(0);
    exec.load_vision_model(rt);
    let resident = free_before.saturating_sub(rt.free_gpu_memory_bytes_on(0));
    info!(
        target: "max.engine.memory",
        device_index = 0,
        vision_resident_gib = gib(resident),
        "vision encoder loaded before KV sizing",
    );
    Some(resident)
}

/// Whether this run serves a diffusion bundle that registers more than one
/// device: `bundle.json`'s `devices.ordinals`, which the CLI derives the
/// config's device list from, so the two cannot disagree here.
fn serves_multi_device_diffusion(config: &Config) -> bool {
    config
        .diffusion
        .as_ref()
        .is_some_and(|params| params.manifest.devices.ordinals.len() > 1)
}

/// Every startup check that needs only the config and the model registry, so
/// a refusal lands before any weight or MEF loads.
///
/// `engine-cli` runs it to exit cleanly and [`Engine::initialize`] runs it
/// for embedders that skip the CLI, so the two cannot drift. What stays out
/// needs the scheduling policy (its spec attestation, diffusion attestation
/// and windowed prefill cap) or the loaded runtime (KV budget, MEF input
/// slots, spec MEF capabilities).
///
/// The MEF-sidecar checks (`validate_resident_mef`,
/// `validate_spec_drafter_files`) hash each MEF or drafter file, so only
/// `Engine::initialize` runs them, once per boot.
///
/// # Errors
/// The first refusal, described for the operator.
pub fn startup_validate(config: &Config, model: &ModelParams) -> Result<(), String> {
    config.validate()?;
    config.sampler.validate().map_err(|e| e.to_string())?;

    // Reject unverified TP layouts. Under --ep the EP registry axis governs
    // multi-device serving (attention TP=N + experts EP=N);
    // validate_ep_compatibility below rejects a non-ep_servable model.
    //
    // A diffusion bundle is the exception, and the only one: it names its own
    // devices (`devices.ordinals`, echoed into the config by the CLI) and every
    // stage declares whether its graph spans them (`placement: mesh`), so the
    // multi-device contract it has to meet is the bundle's own declaration —
    // checked by [`engine_core::diffusion::DiffusionParams::validate`] and
    // honored by the AV executor — not a tensor-parallel registry entry.
    if let Some(n) = config.multi_device_unsupported()
        && !engine_core::model_registry::is_tp_servable(&model.name)
        && !config.ep_enabled
        && !serves_multi_device_diffusion(config)
    {
        return Err(format!(
            "multi-device serving (--devices with {n} ordinals) is not supported for \
             model '{}'; its tensor-parallel ABI is not verified",
            model.name
        ));
    }
    config
        .validate_ep_compatibility(model)
        .map_err(|e| format!("expert-parallel configuration rejected: {e}"))?;
    config.validate_for_model(model)?;

    // Embedders may bypass registry validation with hand-built model parameters.
    for (g, kv) in model.kv_cache_configs.iter().enumerate() {
        kv.validate()
            .map_err(|e| format!("invalid KV cache config for '{}': {e}", model.name))?;
        // The same invariant `params_for_id` asserts for registry entries.
        // A hand-built MLA schema left on the default MHA-width map would
        // otherwise initialize cleanly and wire every input after the KV
        // group one position early -- wrong output, no crash.
        // A group with no record of its own has nothing reserved that can drift.
        if g < model.input_slots.kv_cache_group_start.len() {
            let declared = kv.dispatch_metadata.kv_group_width();
            if model.input_slots.kv_group_width != declared {
                return Err(format!(
                    "model '{}' KV group {g} declares a {declared}-slot group but its \
                     input map reserves {}",
                    model.name, model.input_slots.kv_group_width,
                ));
            }
        }
        kv.validate_for_page_size(model.page_size).map_err(|e| {
            format!(
                "invalid KV cache config for '{}': page size {}: {e}",
                model.name, model.page_size,
            )
        })?;
        // A scales group holds a quantized record's scales, not attention
        // values, and a packed NVFP4 group stores `uint8` bytes of two
        // elements each. Message text is golden-pinned
        // (registry_contract.jsonl gates@1): it documents the refusal an
        // fp32 checkpoint gets today. fp32 on a dtype-pinned group is
        // servable (`is_dtype_servable` above) and so never reaches this
        // message.
        if kv.quant != KvQuant::Scales && !kv.is_packed_fp4() && !kv.is_dtype_servable() {
            return Err(format!(
                "model '{}' KV group {g} has unsupported dtype {:?}; only bf16, \
                 float16 and float8_e4m3fn are valid KV cache dtypes. The KV dtype \
                 follows the checkpoint's, so an fp32 checkpoint yields a MEF this \
                 engine cannot load at all -- rebuild the model at bf16 rather than \
                 adjusting flags.",
                model.name, kv.dtype,
            ));
        }
    }
    // The port covers one head group, and `mla_num_partitions` asserts
    // it -- but only once a request arrives. `validate_for_model` has
    // already refused a count that does not shard, so this checks what
    // is left: a per-device count too large for the heuristic, on a group
    // that reads it. A self-sized record (`PartitionPolicy::SelfSized`,
    // K3.1's DCP8 build at 96 heads) never asks the heuristic.
    let n_devices = config.effective_device_ordinals().len().max(1);
    if let Some(why) = engine_kv::dispatch::mla_dispatch_unsupported(model, n_devices) {
        return Err(why);
    }

    config
        .validate_sampler_compatibility()
        .map_err(|e| e.to_string())?;
    config
        .validate_spec_compatibility(
            model,
            SpecCompatibilityOptions {
                spec_overlap_support: engine_rt::spec_runtime::dflash_overlap_support(
                    config.spec_declared_backend(model),
                ),
                ..SpecCompatibilityOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
    // After the spec checks, which name the missing artifact or bad K.
    config.validate_executable_load(model)?;

    // Windowed KV cannot reconstruct an over-window prefix hit without a
    // full-attention group to anchor it.
    if !model.kv_cache_configs.is_empty()
        && model
            .kv_cache_configs
            .iter()
            .all(|kv| kv.sliding_window().is_some())
    {
        return Err(
            "a windowed KV model needs at least one linear (full-length) group: \
             over-window prefix-cache reuse currently has a defined-safe restore \
             endpoint only when a full-attention group anchors the joint prefix hit \
             (PageDirectory::claim restore_class), so an all-windowed model is \
             rejected until that path is specified and tested"
                .to_owned(),
        );
    }
    if let Some(diffusion) = &config.diffusion {
        diffusion.validate(config)?;
    }

    Ok(())
}

impl Engine {
    /// Construct an uninitialized engine over an [`engine_rt::RuntimeBridge`].
    /// No GPU memory is touched until [`initialize`](Self::initialize), which
    /// builds the unified KV cache.
    ///
    /// For tests that need to swap the runtime bridge or KV cache
    /// impl, use [`with_components`](Self::with_components).
    #[must_use]
    pub fn new(config: Config, model: ModelParams) -> Self {
        let rt: Box<dyn RuntimeBridge> = Box::new(engine_rt::RuntimeBridge::default());
        let mut engine = Self::with_unified_runtime(config, model, rt);
        engine.real_runtime = true;
        engine
    }

    /// Construct an engine over the unified KV cache with a caller-provided
    /// runtime bridge (tests run a whole boot on a fake bridge). The cache is
    /// built in [`initialize`](Self::initialize) from the device memory the
    /// bridge reports.
    #[must_use]
    pub fn with_unified_runtime(
        config: Config,
        model: ModelParams,
        rt: Box<dyn RuntimeBridge>,
    ) -> Self {
        Self::base(
            EngineSettings::from_config(&config),
            model.eos_token_ids.clone(),
            model.vocab_size,
            Some(Legacy { config, model }),
            Arc::new(Mutex::new(rt)),
        )
    }

    /// An engine over `parts`, ready to [`run`](Self::run): the boot built,
    /// allocated and warmed each part itself, so
    /// [`initialize`](Self::initialize) has nothing left to do and must not be
    /// called.
    ///
    /// # Errors
    /// A host tier `parts` asks for that cannot come up, a P/D role the
    /// scheduler was configured with that cannot attach, or a dKV tier on a
    /// build without the `dkv` feature.
    pub fn from_parts(parts: EngineParts) -> Result<Self, String> {
        let EngineParts {
            settings,
            rt,
            executor,
            mut scheduler,
            kv,
            eos_token_ids,
            vocab_size,
            speculation,
            device_ordinals,
            host_tier,
            transfer,
            dkv,
        } = parts;
        let disagg = scheduler.config().disagg.clone();
        #[cfg(not(feature = "dkv"))]
        if dkv.is_some() {
            return Err(
                "a dKV tier was asked for, but this binary was built without the \
                 `dkv` feature"
                    .to_owned(),
            );
        }
        if let Some(thinking) = settings.sampler.thinking_temperature.filter(|&t| t > 0.0) {
            if settings.reasoning_token_ids.is_none() {
                return Err(format!(
                    "--thinking-temperature {thinking} needs a model that names its reasoning \
                     tokens, and this artifact names none. Drop --thinking-temperature"
                ));
            }
            let (samples, what) = if speculation.enabled {
                (speculation.capabilities.sampled_rows, "speculative graph")
            } else {
                (executor.facts().sampler.sampling_params, "sampler")
            };
            if !samples {
                return Err(format!(
                    "--thinking-temperature {thinking} needs a {what} that samples: this \
                     model names its reasoning tokens, and this boot's {what} takes the \
                     argmax, so every request would be refused. Serve a {what} that \
                     samples, or drop --thinking-temperature"
                ));
            }
        }
        let mut engine = Self::base(
            settings,
            eos_token_ids,
            vocab_size,
            None,
            Arc::new(Mutex::new(rt)),
        );
        engine.transfer_ordinals = Some(device_ordinals.clone());
        engine.disagg_shutdown_drain = disagg.shutdown_drain;
        #[cfg(feature = "dkv")]
        let prefix_caching = scheduler.config().enable_prefix_caching;
        engine.speculation = speculation;
        engine.unified_kv = Some(kv.clone());
        engine.inject_kv = true;
        engine.adopt_executor(executor);
        engine.wire_scheduler(&mut scheduler);
        engine.scheduler = Some(scheduler);
        // Initialized first, so a tier that fails drops the engine through
        // the full shutdown, executor before runtime.
        engine
            .state
            .store(EngineState::Initialized as u8, Ordering::Release);
        let before_bring_up = engine.raw_device_memory();
        #[cfg(feature = "dkv")]
        if let Some(dkv) = &dkv {
            engine.bring_up_dkv_from_parts(&kv, dkv, prefix_caching);
        }
        if let Some(tier) = &host_tier {
            engine
                .attach_host_tier(&kv, tier, &device_ordinals)
                .map_err(|e| format!("the host tier cannot be brought up: {e}"))?;
        }
        if let Some(role) = disagg.role {
            engine
                .attach_disagg_from_parts(&kv, role, disagg, transfer.as_ref())
                .map_err(|e| format!("the {role:?} P/D role cannot be brought up: {e}"))?;
        }
        memory_probe::check_after_sizing(
            "the dKV, host tier and P/D bring-up",
            &memory_probe::grown_bytes(&before_bring_up, &engine.raw_device_memory()),
            engine_core::memory_ledger::margin_bytes(),
        );
        Ok(engine)
    }

    /// Construct an engine with a caller-provided runtime bridge and a ready
    /// unified KV cache (a test fake bridge; the cache may have no leaves). The
    /// cache is neither sized nor allocated by [`initialize`](Self::initialize).
    #[must_use]
    pub fn with_components(
        config: Config,
        model: ModelParams,
        rt: Box<dyn RuntimeBridge>,
        kv: Arc<engine_kv::UnifiedKvCache>,
    ) -> Self {
        let mut engine = Self::with_unified_runtime(config, model, rt);
        engine.unified_rt_kv = Some(engine_rt::kv_leaves::UnifiedKv::new(kv.as_ref().clone()));
        engine.unified_kv = Some(kv);
        engine.inject_kv = true;
        engine
    }

    /// The single struct-literal site every constructor funnels through.
    fn base(
        settings: EngineSettings,
        eos_token_ids: SmallVec<[i64; 4]>,
        vocab_size: usize,
        legacy: Option<Legacy>,
        rt: Arc<Mutex<Box<dyn RuntimeBridge>>>,
    ) -> Self {
        // Engine ranges were historically live whenever a profiler tool
        // could see them; the shim behind engine_core::nvtx is runtime-gated,
        // so opt in unconditionally (a no-op when the shim or vendor
        // annotation library is absent). Warn when unresolved — that is the
        // breadcrumb for an empty NVTX row in a profile.
        engine_core::nvtx::set_enabled(true);
        match engine_core::nvtx::backend() {
            engine_core::nvtx::Backend::Resolved => {
                tracing::info!("profiler ranges via max-profiler shim");
            }
            engine_core::nvtx::Backend::Unresolved => {
                tracing::warn!(
                    "profiler ranges disabled: libmax_profiler_shim.so not \
                     found (set MODULAR_PROFILER_SHIM to its path); engine \
                     NVTX/roctx ranges are no-ops"
                );
            }
        }
        Self {
            next_seed: AtomicU64::new(settings.sampler.seed),
            settings,
            legacy,
            eos_token_ids,
            vocab_size,
            speculation: Speculation::default(),
            state: AtomicU8::new(EngineState::Uninitialized as u8),
            running: Arc::new(AtomicBool::new(false)),
            next_id: AtomicU64::new(1),
            rt,
            real_runtime: false,
            inject_kv: false,
            unified_kv: None,
            unified_rt_kv: None,
            kv_tier: None,
            #[cfg(feature = "dkv")]
            decoder_share: None,
            host_tier_region: Mutex::new(None),
            host_tier_offload_dir: Mutex::new(None),
            executor: Arc::new(Mutex::new(None)),
            scheduler: None,
            facts: engine_core::ExecutorFacts::default(),
            request_mgr: None,
            loop_wake: Arc::new(Notify::new()),
            prefix_resets: None,
            loop_thread: None,
            spec_metrics_thread: None,
            spec_metrics_stop_tx: None,
            vision_resident_bytes: None,
            #[cfg(feature = "dkv")]
            vision_checkpoint_identity: engine_core::CheckpointIdentity::Unrecorded,
            #[cfg(feature = "dkv")]
            target_checkpoint_identity: engine_core::CheckpointIdentity::Unrecorded,
            vision_reserve_charged: false,
            vision_warmups: Vec::new(),
            vision_measured: false,
            vision_reserve_claimed: 0,
            capture_floor: Vec::new(),
            serving_capture_floor: Vec::new(),
            memory_at_arena: None,
            kv_device_safe_bytes: None,
            media_transport: None,
            disagg: None,
            transfer_ordinals: None,
            disagg_shutdown_drain: Duration::ZERO,
            #[cfg(feature = "dkv")]
            fabric: None,
        }
    }

    fn spec_metrics_log_interval() -> Option<Duration> {
        let raw = env::var("MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS").ok()?;
        let secs: f64 = raw.parse().ok()?;
        if secs <= 0.0 || !secs.is_finite() {
            return None;
        }
        Some(Duration::from_secs_f64(secs))
    }

    fn start_spec_metrics_logger(&mut self) {
        if self.spec_metrics_thread.is_some() {
            return;
        }
        let Some(interval) = Self::spec_metrics_log_interval() else {
            return;
        };
        let running = Arc::clone(&self.running);
        let executor = Arc::clone(&self.executor);
        let (stop_tx, stop_rx) = mpsc::channel();
        self.spec_metrics_stop_tx = Some(stop_tx);
        self.spec_metrics_thread = Some(
            thread::Builder::new()
                .name("engine:spec-metrics".into())
                .spawn(move || {
                    while running.load(Ordering::Acquire) {
                        match stop_rx.recv_timeout(interval) {
                            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                        }
                        if !running.load(Ordering::Acquire) {
                            break;
                        }
                        let metrics = executor
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .as_ref()
                            .and_then(|exec| exec.spec_metrics_snapshot());
                        let Some(metrics) = metrics else {
                            continue;
                        };
                        if metrics.decode_batches == 0 && metrics.attempted_batches == 0 {
                            continue;
                        }
                        info!(
                            decode_batches = metrics.decode_batches,
                            attempted_batches = metrics.attempted_batches,
                            committed_batches = metrics.committed_batches,
                            fallback_batches = metrics.fallback_count(),
                            engagement_rate = metrics.engagement_rate(),
                            fallback_rate = metrics.fallback_rate(),
                            committed_rows = metrics.committed_rows,
                            accepted_draft_tokens = metrics.accepted_draft_tokens,
                            mixed_verify_batches = metrics.mixed_verify_batches,
                            avg_accepted_len = metrics.avg_accepted_len(),
                            "spec metrics periodic",
                        );
                    }
                })
                .expect("spawn spec metrics thread"),
        );
    }

    /// Hand in the image the vision warmup fills a prefill step with: the
    /// largest still image the served profile lays out, preprocessed by the
    /// pipeline that serves requests (its pixels may be anything; zeros do). Call
    /// before [`initialize`](Self::initialize). A measuring boot then runs the
    /// encoder and the text forward together on the stand-in cache and claims
    /// their peak instead of the family's fixed encoder reserve; without an
    /// image, a vision boot keeps the reserve.
    pub fn set_vision_warmup_image(&mut self, image: engine_core::RequestImage) {
        self.vision_warmups.push(("vision prefill", image));
    }

    /// Hand in the clip the vision warmup encodes in a prefill step of its
    /// own, for a family that lays a clip out as one item (`qwen3_5`, whose
    /// largest clip passes its largest image): the largest clip its video
    /// config lays out, preprocessed by the serving clip pipeline. Call
    /// before [`initialize`](Self::initialize), beside
    /// [`Self::set_vision_warmup_image`]; the ledger claims the larger of the
    /// two steps' peaks.
    pub fn set_vision_warmup_clip(&mut self, clip: engine_core::RequestImage) {
        self.vision_warmups.push(("video prefill", clip));
    }

    /// The process's NIXL fabric, built on first use: one agent per device,
    /// shared by P/D disaggregation and, on the same engine, dKV's connectors,
    /// so each KV tensor registers once and the transport is resolved once.
    #[cfg(feature = "dkv")]
    fn ensure_fabric(&mut self) -> Result<Arc<engine_disagg::nixl::Fabric>, String> {
        if let Some(fabric) = &self.fabric {
            return Ok(Arc::clone(fabric));
        }
        let fabric = self.new_fabric("mach")?;
        self.fabric = Some(Arc::clone(&fabric));
        Ok(fabric)
    }

    /// Builds dKV's fabric before the KV pool is sized, so its device
    /// memory is resident when the ledger measures. Only when dKV is
    /// attached: P/D builds a fabric of its own when none exists, and an
    /// early fabric would change that choice for a P/D-only boot.
    #[cfg(feature = "dkv")]
    fn build_fabric_before_sizing(&mut self) {
        if self.config().attached_dkv_endpoint().is_err() {
            return;
        }
        if let Err(e) = self.ensure_fabric() {
            warn!(
                error = %e,
                "building the NIXL fabric before KV sizing failed; dKV's bring-up will retry, \
                 and what it takes then is not in the memory ledger"
            );
        }
    }

    /// The transport a disaggregated encoder's rows are read through. The
    /// P/D role's when one came up, even on a fabric of its own, so encoder
    /// reads add no agents and no post workers; otherwise a read-only
    /// transport on the process's shared fabric, built on first ask, one
    /// agent per device, when neither P/D nor dKV built that fabric. Call
    /// after [`initialize`](Self::initialize), which brings the P/D role up,
    /// and let go of it before [`shutdown`](Self::shutdown), which drops it
    /// and the fabric while the device is up.
    ///
    /// # Errors
    ///
    /// Returns why the fabric or the transport could not be built.
    #[cfg(feature = "dkv")]
    pub fn media_transport(&mut self) -> Result<Arc<dyn engine_disagg::KvTransport>, String> {
        if let Some(transport) = &self.media_transport {
            return Ok(Arc::clone(transport));
        }
        let fabric = self.ensure_fabric()?;
        let transport: Arc<dyn engine_disagg::KvTransport> =
            Arc::new(engine_disagg::NixlTransport::importer(fabric)?);
        self.media_transport = Some(Arc::clone(&transport));
        Ok(transport)
    }

    /// A NIXL fabric of its own: one agent per device, named `prefix`. Its
    /// libfabric post queues hold [`NIXL_POST_QUEUE_ENTRIES`].
    #[cfg(feature = "dkv")]
    fn new_fabric(&self, prefix: &str) -> Result<Arc<engine_disagg::nixl::Fabric>, String> {
        use engine_disagg::nixl::{Fabric, FabricConfig, Topology};
        let devices = self
            .ordinals()
            .iter()
            .map(|&ordinal| u32::try_from(ordinal).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        Fabric::new(FabricConfig {
            name_prefix: prefix.to_owned(),
            backend: None,
            devices,
            topology: Topology::PerDevice,
            listen: false,
            libfabric_post_queue_size: Some(NIXL_POST_QUEUE_ENTRIES),
        })
        .map_err(|err| format!("building the NIXL fabric: {err}"))
    }

    /// The NIXL transport over this engine's fabric. Over MLRT's VMM arena
    /// after dKV built the shared fabric the transport gets one of its own: dKV registered
    /// the arena as one region on the shared fabric, while a GPU-to-GPU read
    /// needs one region per CUDA allocation, and one fabric cannot hold both.
    #[cfg(feature = "dkv")]
    fn build_nixl_transport(
        &mut self,
        transfer: &engine_disagg::TransferLayout,
    ) -> Result<Arc<dyn engine_disagg::KvTransport>, String> {
        // dKV built the shared fabric first even when its bring-up then failed,
        // so the fabric's existence, not the tier's, says the arena is taken.
        let own = unified_boot::disagg_needs_own_fabric(
            self.fabric.is_some(),
            unified_boot::arena_single_allocation(),
        );
        let fabric = if own {
            self.new_fabric("mach-pd")?
        } else {
            self.ensure_fabric()?
        };
        let transport = engine_disagg::NixlTransport::new(fabric, transfer)?;
        Ok(Arc::new(transport))
    }

    #[cfg(not(feature = "dkv"))]
    #[allow(clippy::unused_self)] // Mirrors the `dkv` build's method.
    fn build_nixl_transport(
        &mut self,
        transfer: &engine_disagg::TransferLayout,
    ) -> Result<Arc<dyn engine_disagg::KvTransport>, String> {
        let _ = transfer;
        Err("this binary was built without the `dkv` feature, which carries NIXL".to_owned())
    }

    /// Whether a [`SubmitKind::LabelScoring`] request is answered: the
    /// executor scores before it samples on every path it runs, and no
    /// speculation or hand-off role routes the prompt elsewhere.
    #[must_use]
    pub fn supports_label_scoring(&self) -> bool {
        self.facts.label_scoring
            && !self.speculation.enabled
            && self.transfer_capabilities().is_none()
    }

    /// Release the export `handle` names, for the router's backstop RPC.
    #[must_use]
    pub fn release_kv_export(&self, handle: &[u8]) -> bool {
        let released = self
            .unified_kv
            .as_ref()
            .is_some_and(|cache| engine_kv::UnifiedKvCache::release_export(cache.as_ref(), handle));
        if released {
            // An idle engine holding exports polls on a retry; waking it returns
            // the pages now.
            self.loop_wake.notify_one();
        }
        released
    }

    /// The transfer connector's capabilities.
    fn transfer_capabilities(&self) -> Option<engine_core::disagg::DisaggCapabilities> {
        self.unified_kv
            .as_ref()
            .and_then(|cache| engine_kv::UnifiedKvCache::transfer_capabilities(cache.as_ref()))
            .map(|mut caps| {
                caps.media = self.media_handoff();
                caps
            })
    }

    /// Whether a hand-off can carry media.
    fn media_handoff(&self) -> bool {
        self.settings.media
    }

    /// Wait, bounded, for held exports to be released and in-flight reads,
    /// leaked ones included, to settle, then detach the transfer connector,
    /// so no NIC still reads or writes KV memory when the device context
    /// goes. Runs after the loop stopped.
    fn drain_disagg(&mut self) {
        // Ours too, connector or not: as a field it would drop after `rt`.
        let _media = self.media_transport.take();
        if let Some(cache) = self.unified_kv.clone()
            && (self.legacy.is_some() || self.disagg.is_some())
        {
            let drain = self
                .legacy
                .as_ref()
                .map_or(self.disagg_shutdown_drain, |legacy| {
                    legacy.config.disagg.shutdown_drain
                });
            let deadline = Instant::now() + drain;
            // Leaked reads are not pending, so an idle engine parks over
            // them, but a NIC may still write their pages.
            let outstanding = || cache.transfers_pending() || cache.transfers_settling();
            while outstanding() && Instant::now() < deadline {
                let _ = cache.poll_transfers();
                std::thread::sleep(Duration::from_millis(10));
            }
            if outstanding() {
                warn!(
                    "disaggregation: exports or reads still outstanding at the shutdown drain's \
                     deadline; tearing down anyway"
                );
            }
            cache.detach_transfer();
            drop(self.disagg.take());
        }
    }

    /// Drops a default-on device graph capture this model cannot take, as the
    /// CLI does for a capture not asked for by name: an embedder has no
    /// `--device-graph-capture` to pass. The log below fires only when it did.
    ///
    /// Skipping this seam keeps `enable_graph_capture` on for a model that cannot
    /// capture, and the startup validators refuse the combinations they enumerate
    /// — the EP layouts they know. They do not consult `Config::graph_capture_blocker` for every
    /// reason it gives, and a capture that then fails ends the process.
    pub fn relax_default_graph_capture(&mut self) {
        let Legacy { config, model } = self.legacy.as_mut().expect(LEGACY_ONLY);
        if let Some(reason) =
            config.relax_default_graph_capture(model, /*requested_by_name=*/ false)
        {
            info!("device graph capture disabled: {reason} cannot capture");
        }
    }

    /// The legacy boot's config.
    fn config(&self) -> &Config {
        &self.legacy.as_ref().expect(LEGACY_ONLY).config
    }

    /// The legacy boot's model.
    fn model(&self) -> &ModelParams {
        &self.legacy.as_ref().expect(LEGACY_ONLY).model
    }

    /// The ordinal of each device this engine runs on, in device-index order.
    fn ordinals(&self) -> Vec<usize> {
        match &self.legacy {
            Some(legacy) => legacy.config.effective_device_ordinals(),
            None => self.transfer_ordinals.clone().unwrap_or_default(),
        }
    }

    /// Allocate all subsystems: runtime bridge initialization, KV cache
    /// allocation, executor, scheduler. Optionally inject a custom executor or
    /// scheduling policy (the defaults use [`engine_rt::Executor`] and
    /// [`DefaultSchedulingPolicy`]).
    ///
    /// Must run before any of [`submit`](Self::submit) /
    /// [`step`](Self::step) / [`run`](Self::run).
    pub fn initialize(
        &mut self,
        mut executor: Option<Box<dyn engine_core::Executor>>,
        policy: Option<DefaultSchedulingPolicy>,
    ) {
        self.speculation = self.config().speculation(self.model());
        assert_eq!(
            EngineState::from(self.state.load(Ordering::Acquire)),
            EngineState::Uninitialized,
            "initialize() called on already-initialized engine",
        );

        // Enforce shared config invariants here so every embedder benefits, not just the CLI.
        startup_validate(self.config(), self.model()).unwrap_or_else(|e| panic!("{e}"));

        let sched_policy = policy.unwrap_or_default();
        let batching = sched_policy.spec_compatibility_options();
        self.config()
            .validate_spec_compatibility(
                self.model(),
                SpecCompatibilityOptions {
                    spec_overlap_support: engine_rt::spec_runtime::dflash_overlap_support(
                        self.config().spec_declared_backend(self.model()),
                    ),
                    ..batching
                },
            )
            .expect("invalid speculative-decoding scheduler config");
        // Hashing each MEF is expensive, so run it once, here, after the cheap validators.
        self.config()
            .validate_resident_mef()
            .unwrap_or_else(|e| panic!("{e}"));
        self.config()
            .validate_spec_drafter_files(self.model())
            .unwrap_or_else(|e| panic!("{e}"));

        // Diffusion mode: the bundle's own invariants are in `startup_validate`,
        // whose batch size of 1 keeps one request per step. The
        // step-per-denoise mapping additionally needs whole-prompt prefills and
        // unmixed batches.
        if self.config().diffusion.is_some() {
            assert!(
                !batching.enable_chunked_prefill && !batching.enable_in_flight_batching,
                "diffusion serving requires a scheduling policy without chunked prefill \
                 or in-flight batching: a denoise request's prompt must prefill whole \
                 and its steps must not share a batch",
            );
        }

        // Block diffusion: a row's commit (its prompt, then each accepted
        // canvas) must prefill whole — a chunked commit would split the
        // encoder forward the denoise loop's uncommitted writes assume.
        if self.config().block_diffusion.is_some() {
            assert!(
                !batching.enable_chunked_prefill,
                "block-diffusion serving requires a scheduling policy without \
                 chunked prefill: a row's commit must prefill whole",
            );
        }

        // Windowed KV requires a bounded forward. The linear-group anchor it also
        // needs is checked in `startup_validate`.
        let windowed = self
            .model()
            .kv_cache_configs
            .iter()
            .any(|kv| kv.sliding_window().is_some());
        if windowed {
            if self.config().block_diffusion.is_some() {
                // Block diffusion prefills whole, and the boot's guard
                // already requires the ring to cover --max-length, which
                // bounds every admitted prompt below the ring width — the
                // invariant the per-request cap exists to enforce.
            } else {
                // Prefix caching is safe with a windowed class: the directory claims
                // every class at the joint-min prefix hit, so no class keeps extra
                // committed pages that prefill could rewrite under another owner.
                let prefill_cap = sched_policy.max_prefill_tokens_per_sequence().expect(
                    "a windowed KV model requires a scheduling policy with a per-request prefill \
                         cap (chunked prefill on and a nonzero prefill budget)",
                );
                assert!(
                    prefill_cap <= self.config().ring_prefill_width,
                    "scheduling policy prefill cap ({prefill_cap}) exceeds ring_prefill_width ({}); \
                     a single forward could overrun the windowed ring",
                    self.config().ring_prefill_width,
                );
            }
        }

        // Root span for the one-time engine bring-up.
        let init_span = tracing::info_span!(
            "max.engine.initialize",
            model = %self.config().model_path,
            // `--devices` supersedes `gpu_ordinal`, which may name an unused one.
            devices = ?self.config().effective_device_ordinals(),
            max_batch_size = self.config().max_batch_size,
            max_seq_len = self.config().max_seq_len,
        );
        let _init_guard = init_span.enter();

        let executable_load = self.config().executable_load();
        info!(?executable_load, "resolved serving executable load");
        // Pre-sizing loads need an executor before the pool exists. Unified
        // sizing leaves the config as it was, so this executor serves as built.
        let mut exec = executor
            .take()
            .unwrap_or_else(|| Box::new(engine_rt::Executor::new(self.config(), self.model())));

        // Runtime bridge: walk through the C++ init sequence on the real
        // bridge `new` asked for. Tests pass a fake, which needs none.
        {
            let mut rt = self.rt.lock().expect("rt mutex poisoned");
            if self.real_runtime {
                let mut bridge = engine_rt::RuntimeBridge::new();
                bridge.initialize(self.config(), self.model());
                *rt = Box::new(bridge);
            }
            // Before sizing, so the vision encoder's and the spec MEF's weights
            // are resident when free memory is read rather than taken from the
            // pool's headroom.
            self.vision_resident_bytes =
                load_vision_measured(self.config(), exec.as_mut(), &mut **rt);
            // The encoder load above verified the vision MEF's weight
            // contract (registry disagreements still refuse the boot; a
            // shard-record one refuses the tier), so retain what the load
            // captured — the registry plus the MEF binding — here: the dKV
            // identity must fold what the engine serves, not re-read — and
            // re-hash — the vision MEF at tier
            // bring-up.
            #[cfg(feature = "dkv")]
            {
                self.target_checkpoint_identity = rt.target_checkpoint_identity();
                self.vision_checkpoint_identity = exec.vision_checkpoint_identity();
            }
            exec.load_spec_model(&mut **rt);
            #[cfg(feature = "dkv")]
            if matches!(
                self.target_checkpoint_identity,
                engine_core::CheckpointIdentity::Unrecorded
            ) {
                self.target_checkpoint_identity = exec.target_checkpoint_identity();
            }
        }

        // The one point where device memory is real and the pool is still
        // resizable: models resident, KV tensors not yet created.
        let resident_memory = {
            let rt = self.rt.lock().expect("rt mutex poisoned");
            startup_memory::snapshot(
                &**rt,
                self.config().effective_device_ordinals().len().max(1),
            )
        };
        startup_memory::log(
            "weights_resident",
            self.config(),
            &resident_memory,
            &resident_memory,
            None,
            0,
            // The executor is not initialized yet: overlap capability is
            // unresolved at this phase, not false.
            None,
        );
        // Every boot that stores KV measures its warmups on a stand-in cache
        // and sizes the pool from them; a runtime that reports no allocation
        // statistics cannot, and is refused. A model with no KV sizes no pool.
        let n_devices = self.config().effective_device_ordinals().len().max(1);
        let measuring = !self.inject_kv
            && unified_boot::unified_kv_refusal(self.config(), self.model()).is_ok()
            && (!self.model().kv_cache_configs.is_empty() || self.model().has_recurrent_state());
        if measuring
            && let Some(why) =
                memory_probe::unmeasurable(&**self.rt.lock().expect("rt mutex poisoned"), n_devices)
        {
            error!("{why}");
            panic!("{why}");
        }
        // One tier serves a cache: refused before dKV builds its fabric or
        // dials the endpoint.
        assert!(
            self.config().host_tier.is_none() || self.config().dkv_endpoint.is_none(),
            "--host-offload-max-gb is set but the host tier cannot be brought up: a dKV \
             endpoint is configured, and one tier serves a cache"
        );
        // dKV's NIXL fabric registers its agents and UCX's device buffers
        // with the CUDA driver, outside MLRT. Built before the stand-in
        // arena, that memory is resident when the ledger snapshots the
        // device and the pool is sized around it.
        #[cfg(feature = "dkv")]
        if measuring {
            self.build_fabric_before_sizing();
        }
        if measuring {
            self.build_stand_in_kv();
        } else if !self.inject_kv {
            self.build_kv_without_leaves();
        }

        // Both consumers inherit the same post-sizing capabilities snapshot.
        let _ = self.config().spec_mef_capabilities();

        // Allocate KV blocks and build the persistent inputs, samplers, and
        // graph capture using the sized config.
        if let Some(kv) = &self.unified_rt_kv {
            // Taken or not: a fake executor owns no KV, an `engine_rt` one wires
            // its leaves from the cache.
            let _ = exec.attach_unified_kv(kv);
        }
        {
            let mut rt = self.rt.lock().expect("rt mutex poisoned");
            // The arena first, before the executor wires the persistent input
            // map: one allocation per device, then every consumer reads leaf
            // views of it (dKV and disaggregation register it whole, below).
            let device_memory = |rt: &dyn RuntimeBridge| -> Vec<_> {
                (0..n_devices)
                    .map(|i| engine_core::kv_sizing::DeviceMemory {
                        free_bytes: rt.free_gpu_memory_bytes_on(i),
                        total_bytes: rt.total_gpu_memory_bytes_on(i),
                    })
                    .collect()
            };
            let at_load = device_memory(&**rt);
            if let Some(cache) = self
                .unified_kv
                .as_ref()
                .filter(|cache| !self.inject_kv && !cache.plan().leaves.is_empty())
            {
                cache
                    .allocate(&mut **rt)
                    .unwrap_or_else(|e| panic!("unified KV arena allocation failed: {e}"));
                let plan = cache.plan();
                info!(
                    kv_device_safe_bytes = ?self.kv_device_safe_bytes,
                    arena_bytes = cache.arena_layout().total_bytes,
                    device_arena_bytes = ?self
                        .config()
                        .effective_device_ordinals()
                        .into_iter()
                        .map(|ordinal| (ordinal, cache.arena_layout().total_bytes))
                        .collect::<Vec<_>>(),
                    devices = cache.derived().n_devices,
                    total_pages = plan.huge_pages,
                    leaf_pages = ?plan
                        .leaves
                        .iter()
                        .map(|l| {
                            format!(
                                "{}={}",
                                l.name,
                                u64::from(plan.huge_pages) * u64::from(l.ratio)
                            )
                        })
                        .collect::<Vec<_>>(),
                    "unified KV arena allocated"
                );
            }
            // Everything allocated from here on, on the stand-in arena, is
            // what the ledger measures: the persistent inputs and each eager
            // warmup shape's transients.
            let at_arena = if measuring {
                let memory = device_memory(&**rt);
                // A reserved stand-in's backed pages become part of the pool
                // when it is sized in place, so the pool is not sized beside
                // them.
                let backed = self
                    .unified_kv
                    .as_ref()
                    .filter(|cache| cache.is_growable() && cache.is_allocated())
                    .map(|cache| cache.arena_layout().pool_bytes);
                self.memory_at_arena = Some(match backed {
                    Some(backed) => {
                        engine_core::kv_sizing::without_backed_pages(&at_load, &memory, backed)
                    }
                    None => memory,
                });
                memory_probe::mark(&**rt, n_devices)
            } else {
                Vec::new()
            };
            exec.initialize(&mut **rt);
            self.config()
                .validate_spec_overlap_capability({
                    let facts = exec.facts();
                    facts.overlaps_every_step
                        || matches!(facts.step_overlap, engine_core::StepOverlap::Spec { .. })
                })
                .expect("invalid speculative-decoding overlap config");
            startup_memory::log(
                "executor_allocated",
                self.config(),
                &startup_memory::snapshot(&**rt, resident_memory.len()),
                &resident_memory,
                self.kv_pool_bytes(),
                exec.graph_captured_count(),
                Some(overlap_capable(&*exec)),
            );

            // One eager shape at a time, each from its own peak reset; each
            // is measured from the stand-in arena, so the persistent inputs
            // count in every shape, and from its own reset, for what capture
            // later keeps of it.
            let mut shapes: Vec<Vec<engine_core::memory_ledger::DeviceProbe>> = Vec::new();
            let mut capture_estimates: Vec<Vec<engine_core::memory_ledger::DeviceProbe>> =
                Vec::new();
            let at_prefill = memory_probe::mark(&**rt, at_arena.len());
            let prefill_ran =
                exec.warmup_prefill(&mut **rt, sched_policy.max_prefill_tokens_per_forward());
            // Whether any eager forward ran: without one the forward's
            // transients went unmeasured, and the boot is refused below.
            let mut forward_measured = prefill_ran;
            if measuring {
                // From the arena: the persistent inputs, and the prefill's
                // transients when it ran.
                shapes.push(memory_probe::measure(&**rt, &at_arena));
                if prefill_ran {
                    capture_estimates.push(memory_probe::measure(&**rt, &at_prefill));
                    memory_probe::log_shape("prefill", shapes.last().expect("pushed"));
                } else {
                    memory_probe::log_shape("persistent inputs", shapes.last().expect("pushed"));
                }
                let at_decode = memory_probe::mark(&**rt, n_devices);
                if exec.warmup_decode(&mut **rt) {
                    forward_measured = true;
                    shapes.push(memory_probe::measure(&**rt, &at_arena));
                    capture_estimates.push(memory_probe::measure(&**rt, &at_decode));
                    memory_probe::log_shape("decode", shapes.last().expect("pushed"));
                    // A mixed verify step runs the prefill chunk and the
                    // verify rows in one eager forward, which no warmup runs:
                    // claim the two measured peaks together. The prefill
                    // shape is `shapes[0]` (from the arena), the decode's
                    // transients the estimate just pushed.
                    if prefill_ran && self.config().mixed_verify_in_effect(self.model()) {
                        let mixed = engine_core::memory_ledger::mixed_verify_bound(
                            &shapes[0],
                            capture_estimates.last().expect("pushed"),
                        );
                        memory_probe::log_shape(
                            "mixed verify (prefill + decode transients)",
                            &mixed,
                        );
                        // Before the decode shape, which stays the last
                        // forward: the persistent inputs are read from it.
                        shapes.insert(shapes.len() - 1, mixed);
                    }
                }
                if let Some(why) = memory_probe::unmeasured_forward(forward_measured) {
                    error!("{why}");
                    panic!("{why}");
                }
                // The vision encoder and the text forward in one step, as
                // serving runs an image or video prefill: eager shapes like
                // the others, never captured, so they claim no capture share.
                // The encoder is measured only when every kind ran.
                self.vision_measured = !self.vision_warmups.is_empty();
                for (shape, item) in &self.vision_warmups {
                    let _ = memory_probe::mark(&**rt, n_devices);
                    if exec.warmup_vision(
                        &mut **rt,
                        sched_policy.max_prefill_tokens_per_forward(),
                        item,
                    ) {
                        shapes.push(memory_probe::measure(&**rt, &at_arena));
                        memory_probe::log_shape(shape, shapes.last().expect("pushed"));
                    } else {
                        self.vision_measured = false;
                        warn!(
                            shape,
                            "memory ledger: a vision warmup did not run, so the KV pool keeps \
                             the encoder's unmeasured reserve free on device 0"
                        );
                    }
                }
            }
            startup_memory::log(
                "prefill_warmup_complete",
                self.config(),
                &startup_memory::snapshot(&**rt, resident_memory.len()),
                &resident_memory,
                self.kv_pool_bytes(),
                exec.graph_captured_count(),
                Some(overlap_capable(&*exec)),
            );
            drop(rt);

            // Size the pool from the measurement, rewire every input the
            // executor wired from the stand-in's views to the sized arena's,
            // and free the stand-in's, before anything is captured.
            // Captured graphs keep their workspaces in a pool of their own, so
            // with capture on the ledger claims the decode shape again (the
            // widest prefill's when no eager decode ran, e.g. a spec boot).
            let capture = self.config().enable_graph_capture;
            let measurement = measuring.then(|| {
                let share = capture_estimates.last().filter(|_| capture);
                let measurement =
                    engine_core::memory_ledger::Measurement::new(&shapes, share.map(Vec::as_slice));
                self.size_unified_kv(&measurement, exec.as_mut());
                measurement
            });
            let mut rt = self.rt.lock().expect("rt mutex poisoned");
            let at_sized = if measuring && !capture {
                memory_probe::mark(&**rt, n_devices)
            } else {
                Vec::new()
            };

            // Every capture from here on, at boot or on demand, holds the
            // eager room the ledger kept free on each device.
            rt.set_capture_headroom(&self.capture_floor);
            // Graph-capture warmup runs once, before the scheduler
            // ever dispatches a batch.
            if capture {
                exec.warmup_graph_capture(&mut **rt);
            }
            exec.warmup_sampler(&mut **rt);
            // Pre-size the overlap token pads before the first launch, so
            // serving never pays the pinned-host allocation on the launch
            // path. No-op without overlap + pinned copy.
            exec.warmup_token_pads(&mut **rt);
            // After the warmups that allocate past capture, so the floor's
            // claim shows whether the eager room is still free for serving.
            if capture {
                memory_probe::log_capture(
                    &mut **rt,
                    exec.graph_captured_count(),
                    &self.capture_floor,
                    measuring,
                );
            }
            startup_memory::log(
                "warmup_complete",
                self.config(),
                &startup_memory::snapshot(&**rt, resident_memory.len()),
                &resident_memory,
                self.kv_pool_bytes(),
                exec.graph_captured_count(),
                Some(overlap_capable(&*exec)),
            );
            // With capture on, every capture held the eager room above. With
            // it off the ledger claimed no capture share: the sampler warmup's
            // eager forward is held to the eager claim, and only warned about
            // past it.
            if let Some(measurement) = measurement.as_ref().filter(|_| !capture) {
                memory_probe::check_without_capture(
                    &memory_probe::measure(&**rt, &at_sized),
                    measurement,
                );
            }
            exec.warmup_launch_gate(&mut **rt, sched_policy.max_prefill_tokens_per_forward());
        }
        self.adopt_executor(exec);
        assert!(
            self.config().diffusion.is_none()
                || self.facts.diffusion_outputs.is_some()
                || self.facts.audio_video_outputs.is_some(),
            "diffusion mode requires an executor that exposes a diffusion output store; \
             without one no finished image or clip could ever be collected",
        );

        // External dKV cache tier: establish the control plane now that the KV
        // buffers are allocated (geometry is valid). No-op unless configured and
        // built with the `dkv` feature.
        // What these take comes after the pool was sized, so it is checked
        // against the ledger's margin.
        let before_bring_up = self.raw_device_memory();
        #[cfg(feature = "dkv")]
        self.bring_up_dkv_unified();
        // The in-process host/disk tier: same preconditions, no external store,
        // and a hybrid's recurrent state served. No-op unless its byte budget
        // is configured.
        self.bring_up_host_tier_unified();
        // Prefill/decode disaggregation: after dKV, so both share the KV
        // tensors' final addresses and dKV's choices show in the capabilities.
        self.bring_up_disagg_unified();
        memory_probe::check_after_sizing(
            "the dKV, host tier and P/D bring-up",
            &memory_probe::grown_bytes(&before_bring_up, &self.raw_device_memory()),
            engine_core::memory_ledger::margin_bytes(),
        );
        self.rt
            .lock()
            .expect("rt mutex poisoned")
            .set_capture_headroom(&self.serving_capture_floor);

        let device = self
            .unified_kv
            .clone()
            .expect("the unified KV cache is built before the scheduler");
        let mut sched = Scheduler::new(
            self.config().clone(),
            self.model(),
            device,
            Some(sched_policy),
        );
        self.wire_scheduler(&mut sched);
        self.scheduler = Some(sched);

        self.log_vision_headroom();
        self.state
            .store(EngineState::Initialized as u8, Ordering::Release);
    }

    /// Takes `exec` and the capabilities the request path and the loop read
    /// without its lock.
    fn adopt_executor(&mut self, exec: Box<dyn engine_core::Executor>) {
        // Whether the executor is *capable* of overlap (helper MEFs loaded). The
        // raw `config.overlap_enabled` is only a request; capability is whether
        // the executor could run launch/retire. Whether overlap is *active* is
        // decided when `run` starts the loop and pushed to the scheduler
        // there — not here — so capability flipping on cannot re-arm the
        // optimistic `cached_token_count += 1` under a still-synchronous loop.
        self.facts = exec.facts();
        if self.settings.overlap && !self.overlap_active() {
            if self.config().overlap_defaulted {
                tracing::info!(
                    spec = self.speculation.enabled,
                    "overlap scheduling is on by default, but this configuration cannot run \
                     it; running every step synchronously"
                );
            } else {
                tracing::warn!(
                    spec = self.speculation.enabled,
                    "overlap requested but not operational (helper MEFs not loaded, or \
                     the spec adapter cannot overlap in this configuration); running \
                     every step synchronously. See DISTINF-146."
                );
            }
        }
        *self.executor.lock().expect("executor mutex poisoned") = Some(exec);
    }

    /// Hands `sched` what it takes from the adopted executor, and keeps its
    /// request manager for the request path.
    fn wire_scheduler(&mut self, sched: &mut Scheduler) {
        // Hand the executor's vision embedding cache to the scheduler so
        // admission can pin entries per request while the executor encodes
        // into them. `None` (text-only engine) is a no-op.
        sched.set_vision_cache(self.facts.vision_cache.clone());
        sched.set_device_images(self.facts.device_images.is_some());
        if let Some(layout) = self.facts.device_images {
            info!(
                rows_per_device = layout.rows_per_device,
                devices = layout.devices,
                "GPU vision cache on: image rows held in the KV arena's embedding leaf"
            );
        } else if self
            .unified_kv
            .as_deref()
            .is_some_and(|kv| engine_kv::UnifiedKvCache::image_layout(kv).is_some())
        {
            // The plan declares the leaf only when the flag asks for it.
            tracing::warn!(
                "--enable-device-vision-cache is set, but this model's vision encoder cannot \
                 write its output into the KV arena; every image takes the host vision cache"
            );
        }
        {
            let exec = self.executor.lock().expect("executor mutex poisoned");
            // Registry boot only: its chains take fewer steps than the
            // artifact's one chain, and the scheduler plans around that.
            if !self.facts.overlaps_every_step {
                sched.set_registry_overlap(engine_sched::RegistryOverlap {
                    step: self.facts.step_overlap,
                    takes_prompt_continuations: self.facts.takes_prompt_continuations,
                });
            }
            // The boot's capture sweep filled the executor's captured-cost
            // storage; `from_parts` adopts it, so hand the timings to the scheduler.
            sched.set_captured_verify_costs(
                &exec
                    .as_ref()
                    .map_or(Vec::new(), |exec| exec.captured_verify_costs()),
            );
        }
        let (gated, reason) = sched.grammar_mask_gate_mode();
        info!(enabled = gated, reason, "gated grammar masks");
        self.request_mgr = Some(sched.request_manager());
        // Do NOT set overlap-active here — it is loop-specific and set at the
        // start of the loop by `run`. The scheduler defaults to
        // inactive, which is correct for `step()` and any loop that runs
        // synchronous `execute()`.
        // Wake the run loop when an off-thread grammar compile finishes, so a
        // request parked only on compilation is reconsidered without waiting
        // for the next submit.
        let wake = Arc::clone(&self.loop_wake);
        sched.set_grammar_compile_wake(Arc::new(move || wake.notify_one()));
    }

    /// The cache of a boot that sizes no pool: a model that stores no KV
    /// (diffusion serving) gets a cache with no leaves and no arena.
    ///
    /// # Panics
    /// On a refusal (design 3.4: an unplannable geometry, an unsupported run),
    /// or for a model that stores KV, whose pool is sized only from a
    /// measurement ([`Self::build_stand_in_kv`]).
    fn build_kv_without_leaves(&mut self) {
        if let Err(why) = unified_boot::unified_kv_refusal(self.config(), self.model()) {
            error!("{why}");
            panic!("{why}");
        }
        assert!(
            self.model().kv_cache_configs.is_empty() && !self.model().has_recurrent_state(),
            "a model that stores KV sizes its pool from a measurement"
        );
        // The device's count, read after the bridge initialized: the cache
        // sizes its split-K dispatch for it.
        let sm_count = self.rt.lock().expect("rt mutex poisoned").gpu_sm_count();
        let cache = engine_kv::UnifiedKvCache::new(self.config(), self.model(), 0, sm_count)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            cache.plan().leaves.is_empty(),
            "a model with no KV groups derived KV leaves"
        );
        info!("no KV leaves: the model stores no KV, so no pool is sized");
        self.unified_rt_kv = Some(engine_rt::kv_leaves::UnifiedKv::new(cache.clone()));
        self.unified_kv = Some(Arc::new(cache));
    }

    /// The stand-in cache a measuring boot runs its eager warmups on
    /// (`UnifiedKvCache::stand_in`): the geometry the devices' whole offer
    /// plans, cut to the leaves' pinned huge pages. [`Self::size_unified_kv`]
    /// replaces it.
    ///
    /// # Panics
    /// When the planner refuses, or one maximum-length request cannot fit
    /// the whole offer.
    fn build_stand_in_kv(&mut self) {
        let sm_count = self.rt.lock().expect("rt mutex poisoned").gpu_sm_count();
        // The offer before any measured claim: what the stand-in plans its
        // geometry for. The sized pool keeps that geometry.
        let n_devices = self.config().effective_device_ordinals().len().max(1);
        // A boot that will measure the encoder plans for the offer without
        // its fixed reserve, as its ledger will claim none.
        let vision_reserve = if self.vision_warmups.is_empty() {
            self.config().unmeasured_vision_reserve_bytes() as u64
        } else {
            0
        };
        let mut offer = engine_core::memory_ledger::Ledger::new(n_devices);
        if vision_reserve > 0 {
            offer.claim(
                "vision encoder activations (--vision-encoder-reserve-bytes)",
                Some(0),
                vision_reserve,
                engine_core::memory_ledger::ClaimSource::Engine,
            );
        }
        let reference = offer
            .budget(
                &self.device_memory(),
                self.config().device_memory_utilization,
            )
            .unwrap_or_else(|e| {
                error!("{e}");
                panic!("{e}")
            });
        // What the devices offer decides the backing, as on the artifact boot
        // (`engine_core::kv_arena`): a reservation the sized pool is backed
        // under where every device grows tensors in place, else one
        // allocation the sized arena replaces.
        let backing = {
            use engine_core::kv_arena::{BackingFacts, KvArenaBacking, OVERRIDE_ENV};
            let facts = BackingFacts {
                growable: {
                    let rt = self.rt.lock().expect("rt mutex poisoned");
                    (0..n_devices).map(|d| rt.supports_growable_on(d)).collect()
                },
                measuring: true,
            };
            let choice = facts
                .choose(std::env::var(OVERRIDE_ENV).ok().as_deref())
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(
                choice.backing != KvArenaBacking::StaticallySized,
                "{OVERRIDE_ENV}=statically_sized: the registry boot measures its warmups, so \
                 it backs the KV arena with vmm_grow or reallocate"
            );
            info!(
                target: "max.engine.memory",
                backing = %choice.backing,
                reason = %choice.reason,
                growable = ?facts.growable,
                "KV arena backing"
            );
            choice.backing
        };
        let cache = if backing == engine_core::kv_arena::KvArenaBacking::VmmGrow {
            engine_kv::UnifiedKvCache::growable_stand_in(
                self.config(),
                self.model(),
                reference.pool_bytes,
                sm_count,
            )
        } else {
            engine_kv::UnifiedKvCache::stand_in(
                self.config(),
                self.model(),
                reference.pool_bytes,
                sm_count,
            )
        }
        .unwrap_or_else(|e| panic!("{e}"));
        info!(
            target: "max.engine.memory",
            reference_pool_gib = gib(usize::try_from(reference.pool_bytes).unwrap_or(usize::MAX)),
            huge_page_bytes = cache.plan().layout.as_ref().map(|l| l.huge_bytes),
            arena_bytes = cache.arena_layout().total_bytes,
            backed_bytes = cache.arena_layout().pool_bytes,
            backing = %backing,
            "memory ledger: measuring the warmups on a stand-in KV cache of each leaf's pinned \
             huge page; every row reads and writes its leaf's null page"
        );
        self.unified_rt_kv = Some(engine_rt::kv_leaves::UnifiedKv::new(cache.clone()));
        self.unified_kv = Some(Arc::new(cache));
    }

    /// Sizes the pool from `measurement`. A reserved stand-in's arena is
    /// backed in place under its views (`UnifiedKv::size_in_place`). Any
    /// other allocates the sized arena next to the stand-in's
    /// (`UnifiedKv::size`), has `exec` rewire every input it wired from the
    /// stand-in's views (`Executor::rewire_kv`), and then frees the
    /// stand-in's arena, so nothing captured later holds a stand-in address.
    ///
    /// # Panics
    /// When the ledger leaves no room, the boot check fails at the sized
    /// pool, or an input cannot be rewired.
    fn size_unified_kv(
        &mut self,
        measurement: &engine_core::memory_ledger::Measurement,
        exec: &mut dyn engine_core::Executor,
    ) {
        let stand_in = self
            .unified_rt_kv
            .clone()
            .expect("the stand-in KV cache is built before it is sized");
        let (ledger, budget) = self.kv_budget(measurement);
        if stand_in.cache().is_growable() {
            let peer_copy = self.config().enable_dp_cross_replica_prefix_copy;
            let mut rt = self.rt.lock().expect("rt mutex poisoned");
            // Nothing may still read the arena while its pages are backed.
            rt.synchronize_devices();
            let sized = stand_in
                .size_in_place(&mut **rt, budget.pool_bytes, peer_copy)
                .unwrap_or_else(|e| panic!("memory ledger: {e}"));
            // The views keep their addresses; what the executor installed on
            // the stand-in cache itself moves to the sized one.
            exec.rewire_kv(&mut **rt)
                .unwrap_or_else(|e| panic!("memory ledger: rewiring the sized KV cache: {e}"));
            drop(rt);
            self.unified_kv = Some(Arc::new(sized.clone()));
            self.adopt_sized_kv(&ledger, &budget, &sized);
            return;
        }
        let sized = stand_in
            .cache()
            .sized(self.config(), budget.pool_bytes)
            .unwrap_or_else(|e| panic!("{e}"));
        let mut rt = self.rt.lock().expect("rt mutex poisoned");
        // Nothing may still read the stand-in's arena while its inputs move.
        rt.synchronize_devices();
        stand_in
            .size(&mut **rt, sized.clone())
            .unwrap_or_else(|e| panic!("memory ledger: {e}"));
        exec.rewire_kv(&mut **rt)
            .unwrap_or_else(|e| panic!("memory ledger: rewiring the sized KV cache: {e}"));
        // The engine's own handle to the stand-in goes before its arena does.
        self.unified_kv = Some(Arc::new(sized.clone()));
        // SAFETY: the devices are idle, `exec` rewired every input it wired
        // from a stand-in view, nothing has been captured yet, and no view
        // borrowed before sizing outlives this call; the stand-in cache's
        // remaining holders (every `UnifiedKv` clone) read the sized cache.
        unsafe { stand_in.release_stand_in() }.unwrap_or_else(|e| panic!("memory ledger: {e}"));
        drop(rt);
        self.adopt_sized_kv(&ledger, &budget, &sized);
    }

    /// Every device's total and free memory, as the runtime reports it,
    /// unchecked: a fake runtime reports zeros.
    fn raw_device_memory(&self) -> Vec<engine_core::kv_sizing::DeviceMemory> {
        let n_devices = self.ordinals().len().max(1);
        let rt = self.rt.lock().expect("rt mutex poisoned");
        (0..n_devices)
            .map(|i| engine_core::kv_sizing::DeviceMemory {
                free_bytes: rt.free_gpu_memory_bytes_on(i),
                total_bytes: rt.total_gpu_memory_bytes_on(i),
            })
            .collect()
    }

    /// Every device's total and free memory, as the runtime reports it.
    ///
    /// # Panics
    /// When the runtime reports no device memory, or the utilization is not
    /// positive.
    fn device_memory(&self) -> Vec<engine_core::kv_sizing::DeviceMemory> {
        let devices = self.raw_device_memory();
        assert!(
            devices.iter().all(|d| d.total_bytes > 0),
            "the runtime reports no device memory, so the unified KV pool cannot be sized from \
             --device-memory-utilization"
        );
        assert!(
            self.config().device_memory_utilization > 0.0,
            "--device-memory-utilization must be positive: it is the one knob that sizes the KV \
             pool"
        );
        devices
    }

    /// The ledger of this boot (its measured claims) and the pool it leaves.
    /// Every byte the boot needs beyond the resident model is a claim; the
    /// pool is what is left.
    ///
    /// # Panics
    /// When the ledger leaves no room on some device.
    fn kv_budget(
        &mut self,
        measurement: &engine_core::memory_ledger::Measurement,
    ) -> (
        engine_core::memory_ledger::Ledger,
        engine_core::KvMemoryBudget,
    ) {
        let n_devices = self.config().effective_device_ordinals().len().max(1);
        // The vision warmup's peak is an eager shape of `measurement`; only a
        // boot that did not measure the encoder holds its fixed reserve.
        let encoder_measured = self.vision_measured;
        let vision_reserve = if encoder_measured {
            0
        } else {
            self.config().unmeasured_vision_reserve_bytes() as u64
        };
        self.vision_reserve_claimed = vision_reserve;
        self.capture_floor = memory_probe::capture_floor(
            measurement,
            n_devices,
            vision_reserve,
            memory_probe::unmeasured_encoder_capture_bytes(self.config(), encoder_measured),
        );
        self.serving_capture_floor = memory_probe::serving_capture_floor(&self.capture_floor);
        let ledger = memory_probe::ledger(measurement, n_devices, vision_reserve);
        // Sized against what was resident at the warmups' mark: the
        // persistent inputs allocated since are in the eager claim.
        let devices = self
            .memory_at_arena
            .clone()
            .unwrap_or_else(|| self.device_memory());
        let budget = ledger
            .budget(&devices, self.config().device_memory_utilization)
            .unwrap_or_else(|e| {
                error!("{e}");
                panic!("{e}")
            });
        self.vision_reserve_charged = vision_reserve > 0 && budget.limiting_device == 0;
        (ledger, budget)
    }

    /// Records what the pool was sized from and logs it with the ledger.
    fn adopt_sized_kv(
        &mut self,
        ledger: &engine_core::memory_ledger::Ledger,
        budget: &engine_core::KvMemoryBudget,
        cache: &engine_kv::UnifiedKvCache,
    ) {
        if cache.pads() {
            for mef in [&self.config().model_path, &self.config().spec.spec_mef_path] {
                if !mef.is_empty() {
                    engine_core::config::require_page_stride_honored(mef)
                        .unwrap_or_else(|e| panic!("{e}"));
                }
            }
        }
        // Same budget pass, retained per device with identity for the
        // allocation record: no second computation to disagree with sizing.
        self.kv_device_safe_bytes = Some(
            self.config()
                .effective_device_ordinals()
                .into_iter()
                .zip(&budget.device_safe_bytes)
                .map(|(ordinal, &bytes)| (ordinal, bytes))
                .collect(),
        );
        let plan = cache.plan();
        info!(
            target: "max.engine.memory",
            utilization = self.config().device_memory_utilization,
            limiting_device = budget.limiting_device,
            kv_device_safe_bytes = ?self.kv_device_safe_bytes,
            pool_gib = gib(usize::try_from(budget.pool_bytes).unwrap_or(usize::MAX)),
            vision_reserve_charged = self.vision_reserve_charged,
            huge_pages = plan.huge_pages,
            huge_page_bytes = plan.layout.as_ref().map(|l| l.huge_bytes),
            arena_pool_bytes = cache.arena_layout().pool_bytes,
            leaves = ?plan.stride_summary(),
            "unified KV pool sized from the memory ledger:\n{}",
            ledger.table(),
        );
    }

    /// Establish the dKV tier over the unified cache (design 4.3) from the
    /// legacy boot's config and model. Best-effort like the old path: a
    /// precondition or a handshake failure is logged and the engine
    /// continues without dKV.
    #[cfg(feature = "dkv")]
    fn bring_up_dkv_unified(&mut self) {
        // One attach predicate with the record-required gate
        // (`Config::attached_dkv_endpoint`), so the two cannot drift.
        let endpoint = match self.config().attached_dkv_endpoint() {
            Ok(endpoint) => endpoint.to_owned(),
            // No endpoint: the tier was not asked for; bring-up stays quiet.
            Err(engine_core::DkvTierSkip::NoEndpoint) => return,
            Err(skip) => {
                if let Some(line) = skip.boot_log_line() {
                    warn!("{line}");
                }
                if let Some(refusal) = dkv_tier_refusal(skip) {
                    record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Refused(
                        refusal,
                    ));
                }
                return;
            }
        };
        let Some(cache) = self.unified_kv.clone() else {
            // a bug, not a configuration, but recorded so every give-up has an outcome
            warn!("dKV tier not attached: the unified KV pool was never sized");
            record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Refused(
                engine_telemetry::metrics::DkvTierRefusal::NoUnifiedCache,
            ));
            return;
        };
        // v5 folds identity beside the layout: what computed the blocks, so
        // a restart on a revised drafter, target or vision encoder rekeys
        // (purges) the share instead of restoring stale KV. The target term
        // is the binding identity the load captured — the resident
        // executable's weight-registry contract (registry, recorded
        // checkpoint shard digests, MEF binding hash). The shard digests
        // verified against the checkpoint bytes during the load, since
        // this bring-up only runs on a boot whose tier attached — the
        // gate the load's own verification ran under — so a re-exported
        // target MEF whose bytes moved rekeys at an unchanged registry,
        // and a fine-tune at identical shapes rekeys through the digests
        // its re-export records (DISTINF-815). The drafter term is the
        // spec MEF sidecar's drafter record, resolved in the one
        // capability snapshot. The vision term is the vision MEF's
        // contract plus the MEF's own binding hash, captured from the
        // encoder load that verified it (media prefix caching publishes
        // image-token pages computed from its embeddings), so a revised
        // encoder export rekeys at an unchanged registry and a pure
        // recompile rekeys too. All were verified before this point: the
        // load read and checked the target contract,
        // validate_spec_drafter_files re-hashed the drafter's files, and
        // the encoder load verified the vision contract — a dKV boot of a
        // drafter whose export records one, without the record, never
        // gets this far.
        // The load's capture decides, and a refusal (None) skips the tier
        // with the reason the load already warned — main's snapshot-check
        // skip, the best-effort contract this bring-up runs under.
        let Some(identity) = dkv_identity(
            self.config(),
            self.model(),
            &self.target_checkpoint_identity,
            &self.vision_checkpoint_identity,
        ) else {
            warn!(
                "dKV endpoint configured but this boot's checkpoint record could not be \
                 keyed; continuing without the external KV tier"
            );
            record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Refused(
                engine_telemetry::metrics::DkvTierRefusal::UnkeyedIdentity,
            ));
            return;
        };
        let config = self.config();
        let settings = DkvSettings {
            endpoint,
            load_bounds: config.dkv_load_bounds,
            plan_ttl_ms: config.dkv_plan_ttl_ms,
            overlap_peer_lookups: config.dkv_overlap_peer_lookups,
            offload_peer_loads: config.dkv_offload_peer_loads,
            sequence_major_striping: config.dkv_sequence_major_striping,
            recurrent_state: config.dkv_recurrent_state,
        };
        let dcp = (self.model().dcp_size(), self.model().dcp_interleave());
        if let Err(e) = self.attach_dkv(&cache, &settings, &identity, dcp) {
            e.report();
        }
    }

    /// Establish the dKV tier over the cache of an engine built from parts,
    /// keyed on what the boot that built them says computed its blocks.
    /// Best effort, as on the legacy boot.
    #[cfg(feature = "dkv")]
    fn bring_up_dkv_from_parts(
        &mut self,
        cache: &Arc<engine_kv::UnifiedKvCache>,
        parts: &DkvParts,
        prefix_caching: bool,
    ) {
        if let Some(skip) = parts_dkv_skip(prefix_caching) {
            if let Some(line) = skip.boot_log_line() {
                warn!("{line}");
            }
            if let Some(refusal) = dkv_tier_refusal(skip) {
                record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Refused(
                    refusal,
                ));
            }
            return;
        }
        // No artifact records decode context parallelism. The live cache
        // still supplies the exact padded block sizes for the page choice.
        if let Err(e) = self.attach_dkv(
            cache,
            &parts.settings,
            &engine_dkv::fabric_glue::artifact_identity(
                &parts.model_id,
                &parts.export_digest,
                parts.images,
            ),
            (1, 1),
        ) {
            e.report();
        }
    }

    /// Every replica's whole arenas are registered on the shared fabric
    /// first, then one connector per cacheable leaf is built and handshaken
    /// over that leaf's sub-range, and the tier is attached to `cache`. A
    /// replica dKV does not admit yet serves without the tier and attaches in
    /// the background, so a full node never waits out the admission budget.
    /// `dcp` is the decode context parallel size and interleave, and
    /// `page_manager_page_bytes` is computed from the live cache's advertised
    /// padded block sizes.
    #[cfg(feature = "dkv")]
    fn attach_dkv(
        &mut self,
        cache: &Arc<engine_kv::UnifiedKvCache>,
        settings: &DkvSettings,
        identity: &engine_dkv::IdentityHashInput,
        (dcp, dcp_interleave): (usize, usize),
    ) -> Result<(), DkvAttachError> {
        use std::collections::HashMap;

        use engine_telemetry::metrics::DkvTierFailure;

        // Under decode context parallelism a load fills the other DCP groups
        // by mirroring position-sharded units, but recurrent state splits by
        // head, so a mirrored rung would land another rank's heads.
        let rungs = settings.recurrent_state && dcp == 1;
        if settings.recurrent_state && !rungs {
            warn!(
                dcp,
                "--dkv-recurrent-state is ignored under decode context parallelism: dKV keeps \
                 no rungs for this engine"
            );
        }
        let layout = if rungs {
            cache.fabric_layout_with_rungs()
        } else {
            cache.fabric_layout()
        };
        let ordinals = self.ordinals();
        let streams: Vec<u64> = {
            let rt = self.rt.lock().expect("rt mutex poisoned");
            (0..ordinals.len())
                .map(|d| rt.compute_stream_handle(d))
                .collect()
        };
        // Each arena crosses to dKV as the engine's driver buffer, never as
        // an address, so dKV copies through views of it.
        let arenas = {
            let rt = self.rt.lock().expect("rt mutex poisoned");
            (0..ordinals.len())
                .map(|d| dkv_arena_memory(&cache.backed_arena_tensor(&**rt, d)))
                .collect::<Result<Vec<_>, String>>()
        }
        .map_err(|e| DkvAttachError::new(DkvTierFailure::ArenaMemory, e))?;
        let single = unified_boot::arena_single_allocation();
        let tenant_id = std::env::var("MODULAR_DKV_TENANT_ID").unwrap_or_default();
        if tenant_id.is_empty() {
            warn!(
                "dKV endpoint configured but MODULAR_DKV_TENANT_ID is unset; the server requires \
                 a non-empty tenant_id and will reject the handshake, so dKV will stay off"
            );
        }
        let page_manager_page_bytes = if tenant_id.is_empty() {
            None
        } else {
            engine_dkv::fabric_glue::page_manager_page_bytes_for_layout(&layout)
        };
        // Under decode context parallelism the store holds one DCP group's
        // device pages per logical page: every rank's slice of the first
        // group of each replica. A group smaller than TP leaves the other
        // groups as mirrors, which a load fills device to device from the
        // first group (MODELS-1720).
        let replica_ranges: Vec<_> = (0..cache.replicas())
            .map(|r| cache.replica_devices(u32::try_from(r).expect("replica index")))
            .collect();
        let shards = replica_ranges
            .iter()
            .map(|range| engine_dkv::fabric_glue::store_shards(range.len(), dcp))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| DkvAttachError::new(DkvTierFailure::StoreShards, e))?;
        let tenant_gpu_device_ids = dkv_tenant_gpu_device_ids(&ordinals, &replica_ranges, &shards);
        let mut replicas = Vec::with_capacity(cache.replicas());
        let mut mirrors = Vec::with_capacity(cache.replicas());
        for (replica, (range, &shards)) in replica_ranges.iter().zip(&shards).enumerate() {
            let replica_index = u32::try_from(replica).expect("replica index");
            let store_devices = range.start..range.start + shards;
            let devices: Vec<(u64, engine_dkv::ArenaMemory)> = store_devices
                .clone()
                .map(|d| (ordinals[d] as u64, arenas[d].clone()))
                .collect();
            let buffers = engine_dkv::fabric_glue::replica_buffers(&layout, &devices, single)
                .map_err(|e| {
                    DkvAttachError::new(
                        DkvTierFailure::ReplicaBuffers {
                            replica: replica_index,
                        },
                        e,
                    )
                })?;
            let replica_mirrors = engine_dkv::fabric_glue::replica_mirrors(
                &layout,
                &range.clone().collect::<Vec<_>>(),
                dcp,
            )
            .map_err(|e| {
                DkvAttachError::new(
                    DkvTierFailure::ReplicaMirrors {
                        replica: replica_index,
                    },
                    e,
                )
            })?;
            mirrors.push(replica_mirrors);
            // The connector's same-host CUDA fast path is gated on a non-zero
            // handle for the SOURCE shard, so a zero silently demotes every
            // transfer to NIXL.
            let compute_streams: HashMap<u64, u64> = store_devices
                .clone()
                .filter(|&d| streams[d] != 0)
                .map(|d| (ordinals[d] as u64, streams[d]))
                .collect();
            let mut control_plane = engine_dkv::fabric_glue::control_plane(
                &layout,
                dkv_replica_control_plane(
                    &settings.endpoint,
                    tenant_id.clone(),
                    compute_streams,
                    shards,
                    tenant_gpu_device_ids.clone(),
                    settings.sequence_major_striping,
                ),
            );
            control_plane.load_guard = dkv_load_guard(settings.load_bounds);
            control_plane.plan_ttl = settings.plan_ttl_ms.map(std::time::Duration::from_millis);
            control_plane.under_overlap = self.overlap_active();
            control_plane.overlap_peer_lookups = settings.overlap_peer_lookups;
            control_plane.page_manager_page_bytes = page_manager_page_bytes;
            control_plane.kv_config_hash = engine_dkv::kv_config_hash(
                &engine_dkv::fabric_glue::hash_input(&layout, range.len(), None, Some(identity))
                    .with_dcp(engine_dkv::fabric_glue::dcp_hash_input(dcp, dcp_interleave)),
            );
            replicas.push((buffers, control_plane));
        }
        let mirrored = mirrors.iter().flatten().any(|m| !m.is_empty());
        // An arena layout needs the shared fabric whenever dKV is on.
        let fabric = self
            .ensure_fabric()
            .map_err(|e| DkvAttachError::new(DkvTierFailure::Fabric, e))?;
        let store = engine_dkv::ConnectorStore::bring_up_deferring(
            &replicas,
            cache.plan().leaves.len(),
            Some(&fabric),
        )
        .map_err(|e| DkvAttachError::new(DkvTierFailure::Handshake, e))?;
        let store = if mirrored {
            let arenas: Vec<&engine_core::TensorHandle> =
                (0..ordinals.len()).map(|d| cache.arena_tensor(d)).collect();
            let copier = self
                .rt
                .lock()
                .expect("rt mutex poisoned")
                .peer_copy_engine(&arenas)
                .ok_or_else(|| {
                    DkvAttachError::new(
                        DkvTierFailure::MirrorCopier,
                        "a decode context parallel group smaller than TP fills its other \
                         groups device to device, which needs a side-stream copy engine (a \
                         CUDA driver with peer access)",
                    )
                })?;
            store
                .with_mirrors(mirrors, copier)
                .map_err(|e| DkvAttachError::new(DkvTierFailure::Mirrors, e))?
        } else {
            store
        };
        let tier = Arc::new(engine_dkv::LeafTier::new(
            store,
            engine_dkv::fabric_glue::cacheable_mask(&layout),
        ));
        let holds_recurrent = engine_kv::TierBackend::rung_saves(&*tier).holds();
        cache.set_peer_writeback(settings.offload_peer_loads);
        cache.attach_tier(tier.clone());
        self.kv_tier = Some(UnifiedTier::Dkv(Arc::clone(&tier)));
        if let Some(page) = page_manager_page_bytes {
            engine_dkv::fabric_glue::log_page_manager_page_choice(&layout, page);
        }
        let deferred = tier.store().deferred_replicas();
        if deferred.is_empty() {
            record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Attached);
            info!(
                replicas = cache.replicas(),
                leaves = layout.cacheable().count(),
                single_allocation = single,
                dcp,
                store_shards = ?shards,
                mirrored,
                holds_recurrent,
                "dKV tier attached: one connector per cacheable leaf"
            );
        } else {
            for &replica in deferred {
                record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Deferred {
                    replica,
                });
            }
            info!(
                replicas = cache.replicas(),
                ?deferred,
                leaves = layout.cacheable().count(),
                single_allocation = single,
                dcp,
                store_shards = ?shards,
                mirrored,
                holds_recurrent,
                "dKV tier deferred: the deferred replicas serve without it and attach once dKV admits them"
            );
            // armed after the deferral is recorded, so a late attach never
            // records before it
            tier.store().watch_deferred_attach();
        }
        // A pipeline stage reads a single-device decoder's share by layer,
        // and can derive neither the hash, which folds this executable, nor
        // the padded blocks. A pipeline import logs the share with its
        // hand-off digest.
        if shards.iter().all(|&shards| shards == 1)
            && let Some((buffers, plane)) = replicas.first()
        {
            self.decoder_share = Some(pipeline::stage_tier::DecoderShare {
                endpoint: settings.endpoint.clone(),
                tenant: Some(plane.tenant_id.clone()),
                kv_config_hash: plane.kv_config_hash,
                groups: (engine_dkv::share_groups(buffers, plane).into_iter())
                    .map(|group| pipeline::stage_tier::DecoderGroup {
                        id: group.id,
                        block_bytes: group.block_bytes,
                        recency: group.recency,
                    })
                    .collect(),
                handoff_digest: String::new(),
            });
        }
        Ok(())
    }

    /// Bring up the in-process host/disk tier over the unified cache when
    /// `--host-offload-max-gb` asks for one. Unlike dKV it is not best
    /// effort: a tier the operator asked for that cannot come up fails the
    /// boot, because under connector-only hits a silent fallback would serve
    /// no prefix hit at all.
    fn bring_up_host_tier_unified(&mut self) {
        let Some(tier) = self.config().host_tier.clone() else {
            return;
        };
        let Some(cache) = self.unified_kv.clone() else {
            return;
        };
        let attached = if !self.config().enable_prefix_caching {
            Err("prefix caching is disabled, and the tier keys on the prefix hash chain".to_owned())
        } else if self.config().dkv_endpoint.is_some() {
            Err("a dKV endpoint is configured, and one tier serves a cache".to_owned())
        } else {
            let ordinals = self.config().effective_device_ordinals();
            self.attach_host_tier(&cache, &tier, &ordinals)
        };
        if let Err(e) = attached {
            panic!("--host-offload-max-gb is set but the host tier cannot be brought up: {e}");
        }
    }

    /// One tiered connector over every replica's arenas, built from the same
    /// fabric layout, arena bases and compute streams as dKV's, plus the
    /// pinned host staging the runtime page-locks for it and this engine owns
    /// for the tier's life. It serves a hybrid's recurrent state, every rung,
    /// so a hybrid can offload and reload without an external store.
    fn attach_host_tier(
        &mut self,
        cache: &Arc<engine_kv::UnifiedKvCache>,
        tier: &engine_core::HostTierConfig,
        ordinals: &[usize],
    ) -> Result<(), String> {
        use std::path::Path;

        use engine_host_tier::HostDevice;

        let host_bytes = tier.host_bytes;
        let layout = cache.fabric_layout();
        // The disk level is on unless its cap is 0; an unset cap is twice the
        // device page pool.
        let disk_bytes = match tier.disk_max_bytes {
            Some(0) => None,
            Some(bytes) => Some(bytes),
            None => Some(2 * engine_host_tier::device_pool_bytes(&layout)),
        };
        let direct_io = tier.disk_direct_io;
        if direct_io && disk_bytes.is_none() {
            return Err("disk direct I/O is set with no disk level to apply it to".to_owned());
        }
        let offload_dir = disk_bytes
            .map(|_| engine_host_tier::OffloadDir::acquire(tier.disk_dir.as_deref().map(Path::new)))
            .transpose()?;
        let disk = offload_dir
            .as_ref()
            .zip(disk_bytes)
            .map(|(dir, bytes)| (dir.path(), bytes));
        let alloc = tier.staging_alloc;
        engine_host_tier::check_capacity(
            host_bytes,
            disk,
            alloc == engine_core::HostStagingAlloc::Driver,
        )?;
        let n_devices = ordinals.len();
        let devices_per_replica = n_devices / cache.replicas().max(1);
        // Under decode context parallelism the tier keeps one copy of each
        // page, a DCP rank's slice per rank, however many groups the replica
        // splits into.
        let replica = engine_host_tier::ReplicaShape {
            devices: devices_per_replica,
            dcp_size: (cache.attention().into_iter())
                .flat_map(|attention| &attention.groups)
                .map(|kv| kv.dcp().size())
                .max()
                .unwrap_or(1),
        };
        // Same inputs as dKV's bring-up: each device's arena base and MAX
        // compute stream, which the connector's copies order themselves after.
        let devices: Vec<HostDevice> = {
            let rt = self.rt.lock().expect("rt mutex poisoned");
            (0..n_devices)
                .map(|d| HostDevice {
                    ordinal: ordinals[d] as u64,
                    // SAFETY: a read-only address query, stored as an integer.
                    arena_base: unsafe { rt.tensor_data(cache.arena_tensor(d)) } as usize,
                    compute_stream: rt.compute_stream_handle(d),
                })
                .collect()
        };
        let geometry =
            engine_host_tier::staging_geometry(&layout, &devices, replica, host_bytes, direct_io)?;
        // Not the runtime's pinned pool: its 256-byte-aligned suballocations
        // cannot take O_DIRECT.
        let mlock = tier.staging_mlock;
        if mlock && compact_unevictable_allowed() == Some(true) {
            warn!(
                "--host-staging-mlock locks the staging pages, but with \
                 vm.compact_unevictable_allowed=1 (the kernel default) compaction \
                 still migrates them; set it to 0 on the node for the lock to \
                 protect the region"
            );
        }
        let staged = geometry.bytes();
        info!(
            staged_bytes = staged,
            ?alloc,
            mlock,
            "allocating the host KV cache staging region"
        );
        let started = Instant::now();
        let chunk_bytes = match alloc {
            engine_core::HostStagingAlloc::Registered => 0,
            engine_core::HostStagingAlloc::Driver => engine_host_tier::DRIVER_STAGING_CHUNK_BYTES,
        };
        let (region, placed) = self
            .rt
            .lock()
            .expect("rt mutex poisoned")
            .alloc_host_region(
                staged,
                geometry.huge_block_bytes,
                chunk_bytes,
                0,
                alloc,
                mlock,
            )
            .map_err(|e| format!("the runtime cannot allocate pinned host memory: {e}"))?;
        let chunks = engine_host_tier::staging_chunks(
            geometry,
            &placed.bases,
            placed.chunk_bytes,
            alloc == engine_core::HostStagingAlloc::Registered,
        );
        let elapsed = started.elapsed().as_secs_f64();
        info!(
            staged_bytes = staged,
            chunks = placed.bases.len(),
            chunk_bytes = placed.chunk_bytes,
            elapsed_s = format!("{elapsed:.1}"),
            gib_per_s = format!("{:.2}", gib(staged) / elapsed.max(1e-9)),
            "allocated the host KV cache staging region"
        );
        // Connector-only mode reads every hit from the last level, as MAX Serve
        // does, which is the disk when there is one. Without one the host is
        // the last level and keeps serving.
        let only_tier_hits = engine_kv::pool::EngineConfig::from_env().only_tier_hits;
        if only_tier_hits && disk.is_none() {
            info!("connector-only prefix hits with no disk level: the host tier serves them");
        }
        let store = engine_host_tier::HostTierStore::bring_up(
            &layout,
            &devices,
            replica,
            &chunks,
            disk,
            engine_host_tier::TierOptions {
                direct_io,
                only_last_level: only_tier_hits && disk.is_some(),
                onload_lanes: tier
                    .onload_lanes
                    .unwrap_or(engine_host_tier::DEFAULT_ONLOAD_LANES),
                disk_workers: tier
                    .disk_workers
                    .unwrap_or(engine_host_tier::DEFAULT_DISK_WORKERS),
            },
        )
        .map_err(|e| {
            if direct_io && alloc == engine_core::HostStagingAlloc::Driver {
                format!(
                    "{e} (driver-allocated staging is GTT memory on AMD, which refuses \
                     O_DIRECT; use --host-staging-alloc=registered to keep direct I/O)"
                )
            } else {
                e
            }
        })?;
        store.report_transfer_bytes(Duration::from_secs(5), |(h2d, d2h, read, write)| {
            engine_telemetry::metrics::record_host_tier_transfer_bytes(h2d, d2h, read, write);
        });
        let served = engine_host_tier::served_mask(&layout);
        let leaves = served.iter().filter(|s| **s).count();
        let leaf_tier = Arc::new(engine_kv::LeafTier::new(store, served));
        cache.attach_tier(leaf_tier.clone());
        self.kv_tier = Some(UnifiedTier::Host(leaf_tier));
        *self
            .host_tier_region
            .lock()
            .expect("host tier region poisoned") = Some(region);
        info!(
            replicas = cache.replicas(),
            leaves,
            host_bytes = staged,
            disk_dir = ?disk.map(|(dir, _)| dir.display().to_string()),
            disk_bytes = ?disk.map(|(_, bytes)| bytes),
            direct_io,
            onload_lanes = tier.onload_lanes,
            disk_workers = tier.disk_workers,
            "host/disk tier attached: one connector over the cache's leaves"
        );
        *self
            .host_tier_offload_dir
            .lock()
            .expect("host tier offload dir poisoned") = offload_dir;
        Ok(())
    }

    /// Attach the transfer connector for the configured role over the unified
    /// cache (design 3.14, 4.3). Best effort like dKV: anything missing leaves
    /// disaggregation off with a warning, and its requests are then refused
    /// with `FAILED_PRECONDITION` rather than served wrong.
    fn bring_up_disagg_unified(&mut self) {
        let Some(role) = self.config().disagg.role else {
            return;
        };
        let Some(cache) = self.unified_kv.clone() else {
            return;
        };
        if !self.config().enable_prefix_caching {
            warn!(
                ?role,
                "disaggregation needs prefix caching; the role stays off"
            );
            return;
        }
        if let Err(why) = unified_boot::disagg_refusal(self.config(), self.model()) {
            warn!(?role, "{why}; the role stays off");
            return;
        }
        let leaf = self.disagg_leaf(&cache);
        let transport = match self.build_nixl_transport(&leaf.transfer) {
            Ok(transport) => transport,
            Err(why) => {
                warn!(
                    ?role,
                    "disaggregation: no KV transport ({why}); the role stays off"
                );
                return;
            }
        };
        let config = self.config().disagg.clone();
        let facts = TransferFacts {
            model_id: self.model().name.clone(),
            page_size: self.model().page_size,
            dcp: (self.model().dcp_size(), self.model().dcp_interleave()),
        };
        let connector = if let Some(import) = &self.config().disagg.pipeline {
            let setup = connector_setup(role, config.clone(), &facts, &leaf);
            let connector = match import {
                engine_core::disagg::PipelineImport::Manifest(path) => {
                    self.pipeline_import_connector(path, setup, &leaf, &transport)
                }
                engine_core::disagg::PipelineImport::Artifact => Err(
                    "a registry decoder imports only from a pipeline manifest, not from a \
                     pipeline artifact's stages"
                        .to_owned(),
                ),
            };
            match connector {
                Ok(connector) => {
                    #[cfg(feature = "dkv")]
                    self.log_decoder_share(&connector.capabilities().compat_digest);
                    Some(connector)
                }
                Err(error) => {
                    warn!(%error, "pipeline import contract refused; disaggregation stays off");
                    return;
                }
            }
        } else {
            None
        };
        self.install_disagg(&cache, role, config, &facts, &leaf, transport, connector);
    }

    /// Where each device's KV leaves sit in its arena, for a transfer.
    fn disagg_leaf(&self, cache: &engine_kv::UnifiedKvCache) -> engine_disagg::LeafLayout {
        let layout = cache.fabric_layout();
        let n_devices = self.ordinals().len().max(1);
        let bases: Vec<usize> = {
            let rt = self.rt.lock().expect("rt mutex poisoned");
            (0..n_devices)
                // SAFETY: a read-only address query, stored as an integer.
                .map(|d| unsafe { rt.tensor_data(cache.arena_tensor(d)) } as usize)
                .collect()
        };
        engine_disagg::LeafLayout::from_fabric(
            &layout,
            &bases,
            n_devices / cache.replicas().max(1),
            unified_boot::arena_single_allocation(),
        )
    }

    /// Attaches `role`'s transfer connector over `cache`: `connector` when the
    /// caller built one, else the ordinary one keyed on `facts`.
    #[allow(clippy::too_many_arguments)]
    fn install_disagg(
        &mut self,
        cache: &engine_kv::UnifiedKvCache,
        role: engine_core::disagg::DisaggRole,
        config: engine_core::disagg::DisaggConfig,
        facts: &TransferFacts,
        leaf: &engine_disagg::LeafLayout,
        transport: Arc<dyn engine_disagg::KvTransport>,
        connector: Option<Arc<dyn engine_kv::KvTransferConnector>>,
    ) {
        let connector = connector.unwrap_or_else(|| {
            let setup = connector_setup(role, config, facts, leaf);
            Arc::new(
                engine_disagg::DisaggConnector::new(setup, Arc::clone(&transport))
                    .with_dcp(facts.dcp.0, facts.dcp.1),
            )
        });
        let exports = engine_disagg::LeafExports::new(
            leaf.leaves.clone(),
            leaf.rows.clone(),
            leaf.windows.clone(),
            facts.page_size,
        );
        cache.attach_transfer(Arc::new(engine_disagg::LeafConnector::new(
            connector.clone(),
            exports,
        )));
        let mut compat_digest = String::new();
        for b in connector.capabilities().compat_digest {
            use std::fmt::Write as _;
            let _ = write!(compat_digest, "{b:02x}");
        }
        info!(
            ?role,
            backend = %transport.backend(),
            groups = leaf.leaves.len(),
            compat_digest = %compat_digest,
            "prefill/decode disaggregation enabled over the unified KV cache"
        );
        self.media_transport = Some(transport);
        self.disagg = Some(connector);
    }

    /// Attaches `role` over `cache`, keyed on the artifact's `transfer`
    /// records. Unlike the legacy front, a role that cannot attach is an
    /// error: the boot asked for it by name and has no warn-and-off contract
    /// to keep.
    fn attach_disagg_from_parts(
        &mut self,
        cache: &engine_kv::UnifiedKvCache,
        role: engine_core::disagg::DisaggRole,
        config: engine_core::disagg::DisaggConfig,
        transfer: Option<&TransferParts>,
    ) -> Result<(), String> {
        let transfer = transfer.ok_or(
            "the boot passed no transfer identity to key the hand-off on, \
             and an engine from parts has no registry to fall back to",
        )?;
        // LeafExports takes the scheduler's page apart from the layout's, so
        // a mismatch would hand off pages the other leg reads at another size.
        let fabric_page = cache.fabric_layout().page_size as usize;
        if transfer.page_size != fabric_page {
            return Err(format!(
                "the artifact's page size {} is not the KV fabric's {fabric_page}",
                transfer.page_size
            ));
        }
        let cache_devices = cache.replica_devices(0).len() * cache.replicas();
        let ordinals = self.ordinals().len();
        if ordinals != cache_devices {
            return Err(format!(
                "{ordinals} device ordinals for a KV cache over {cache_devices} devices"
            ));
        }
        let leaf = self.disagg_leaf(cache);
        let transport = self.build_nixl_transport(&leaf.transfer)?;
        let facts = TransferFacts {
            model_id: transfer.model_id.clone(),
            page_size: transfer.page_size,
            dcp: transfer.dcp,
        };
        let decode = || {
            transfer.pipeline.as_ref().ok_or(
                "a pipeline import was asked for, but the boot passed no decoder records to \
                 check against it",
            )
        };
        let connector = match &config.pipeline {
            Some(engine_core::disagg::PipelineImport::Manifest(path)) => {
                let decode = decode()?;
                let manifest = read_pipeline_manifest(path)?;
                pipeline::export::validate_decode_kv_configs(&manifest, &decode.groups)?;
                pipeline::export::validate_artifact_decoder(
                    &manifest,
                    std::path::Path::new(path),
                    &decode.weights_path,
                    decode.draft_weights_path.as_deref(),
                )?;
                let ordinary = connector_setup(role, config.clone(), &facts, &leaf);
                let leaf_groups =
                    engine_disagg::pipeline::artifact_leaf_groups(&manifest, &decode.groups)?;
                Some(pipeline_connector(
                    engine_disagg::pipeline::PipelineContract::from_manifest(&manifest)?,
                    manifest.dspark_draft.as_ref().map(|draft| draft.window),
                    &decode.groups,
                    transfer.page_size,
                    transfer.dcp,
                    ordinary,
                    &leaf,
                    &transport,
                    Some(leaf_groups),
                )?)
            }
            Some(engine_core::disagg::PipelineImport::Artifact) => {
                let decode = decode()?;
                let ordinary = connector_setup(role, config.clone(), &facts, &leaf);
                Some(carried_pipeline_connector(
                    &decode.groups,
                    transfer.page_size,
                    transfer.dcp,
                    ordinary,
                    &leaf,
                    &transport,
                )?)
            }
            None => None,
        };
        #[cfg(feature = "dkv")]
        if let Some(connector) = &connector {
            self.log_decoder_share(&connector.capabilities().compat_digest);
        }
        self.install_disagg(cache, role, config, &facts, &leaf, transport, connector);
        Ok(())
    }

    /// Attaches `role` over `cache` through the transport `make` builds, so a
    /// CPU test can hand in a loopback one in place of NIXL.
    #[cfg(any(test, feature = "test-util"))]
    pub fn attach_disagg_with_transport(
        &mut self,
        cache: &Arc<engine_kv::UnifiedKvCache>,
        role: engine_core::disagg::DisaggRole,
        config: engine_core::disagg::DisaggConfig,
        facts: &TransferFacts,
        make: impl FnOnce(&engine_disagg::TransferLayout) -> Arc<dyn engine_disagg::KvTransport>,
    ) {
        let leaf = self.disagg_leaf(cache);
        let transport = make(&leaf.transfer);
        self.install_disagg(cache, role, config, facts, &leaf, transport, None);
    }

    /// Log the dKV share a pipeline's stages read with
    /// `--dkv-decoder-share`, now that the pipeline import has the hand-off
    /// digest the pipeline checks the share by. The value is one string, so a
    /// log tool that reads JSON numbers as doubles cannot round the hash.
    #[cfg(feature = "dkv")]
    fn log_decoder_share(&self, handoff_digest: &[u8]) {
        let Some(mut share) = self.decoder_share.clone() else {
            return;
        };
        share.handoff_digest = pipeline::stage_tier::handoff_hex(handoff_digest);
        match serde_json::to_string(&share) {
            Ok(share) => info!(
                decoder_share = %share,
                "dKV share a pipeline stage reads with --dkv-decoder-share"
            ),
            Err(error) => warn!(%error, "the dKV share a pipeline stage reads did not encode"),
        }
    }

    /// A decoder's connector for `--disagg-pipeline-manifest` (PP-only path,
    /// design 3.15): complete engines' handles go through the ordinary leaf
    /// setup, a pipeline hand-off through the complete model's class geometry,
    /// which the per-stage scatter splits by layer.
    fn pipeline_import_connector(
        &self,
        path: &str,
        ordinary: engine_disagg::ConnectorSetup,
        leaf: &engine_disagg::LeafLayout,
        transport: &Arc<dyn engine_disagg::KvTransport>,
    ) -> Result<Arc<dyn engine_kv::KvTransferConnector>, String> {
        let manifest = read_pipeline_manifest(path)?;
        pipeline::export::validate_decode_kv_dtype(&manifest, self.model())?;
        // A dKV decoder boot's load already hashed this checkpoint against
        // its own sidecar's record (the shard gate opens only with the
        // tier). The PP manifest records the same digests the export
        // wrote into both, so the import's own re-hash would read the
        // same bytes twice in one boot; skip it when the map the LOAD
        // hashed equals the manifest's record — the capture the load
        // verified, never a re-read of a sidecar that may have been
        // republished in place since. A boot without the tier keeps the
        // import's own verification, exactly as before.
        #[cfg(feature = "dkv")]
        let shards_verified_this_boot = pipeline::export::decoder_shards_already_verified(
            self.config().attached_dkv_endpoint().is_ok(),
            &self.target_checkpoint_identity,
            &manifest.checkpoint_weights_sha256,
        );
        #[cfg(not(feature = "dkv"))]
        let shards_verified_this_boot = false;
        pipeline::export::validate_decode_artifact(
            &manifest,
            self.config().forward_mef_path(),
            &self.config().weights_path,
            shards_verified_this_boot,
        )?;
        pipeline::export::validate_decode_draft(&manifest, &self.config().spec.spec_model_path)?;
        let model = self.model();
        pipeline_connector(
            engine_disagg::pipeline::PipelineContract::from_manifest(&manifest)?,
            manifest.dspark_draft.as_ref().map(|draft| draft.window),
            &model.kv_cache_configs,
            model.page_size,
            (model.dcp_size(), model.dcp_interleave()),
            ordinary,
            leaf,
            transport,
            None,
        )
    }

    /// Report whether device 0, where the vision encoder runs, kept the free
    /// memory its largest launch needs once warmup is done. Sizing left the
    /// reserve free, but the forward's own transients and graph capture spend
    /// from the same pool, so this is the first point the answer is known. A
    /// boot whose vision warmup measured the encoder claimed no fixed
    /// reserve: its eager claim holds the encoder's peak, and capture was
    /// checked against its own share.
    fn log_vision_headroom(&self) {
        let Some(vision_resident) = self.vision_resident_bytes else {
            return;
        };
        let (total, free) = {
            let rt = self.rt.lock().expect("rt mutex poisoned");
            (
                rt.total_gpu_memory_bytes_on(0),
                rt.free_gpu_memory_bytes_on(0),
            )
        };
        if total == 0 {
            return;
        }
        let reserve = usize::try_from(self.vision_reserve_claimed).unwrap_or(usize::MAX);
        let reserve_charged_to_kv = self.vision_reserve_charged;
        #[allow(clippy::cast_precision_loss)]
        let headroom_gib = (free as f64 - reserve as f64) / (1_usize << 30) as f64;
        info!(
            target: "max.engine.memory",
            device_index = 0,
            free_gib = gib(free),
            vision_resident_gib = gib(vision_resident),
            encoder_reserve_gib = gib(reserve),
            encoder_measured = self.vision_measured,
            reserve_charged_to_kv,
            kv_gib = gib(self.kv_pool_bytes().unwrap_or(0)),
            headroom_gib,
            "vision encoder headroom on device 0 after initialization",
        );
        if free < reserve {
            tracing::warn!(
                target: "max.engine.memory",
                free_gib = gib(free),
                encoder_reserve_gib = gib(reserve),
                "device 0 ended initialization with less free memory than the \
                 vision encoder's reserve; its largest launch can spill past the \
                 memory manager's budget or fail. Lower \
                 --device-memory-utilization by the shortfall.",
            );
        }
    }

    /// Remove and return the finished image for `id`. `None` until the final
    /// denoise step lands it, or if it was already taken (or reclaimed with
    /// its request slot).
    #[must_use]
    pub fn take_generated_image(&self, id: RequestId) -> Option<GeneratedImage> {
        self.facts.diffusion_outputs.as_ref()?.take(id)
    }

    /// Remove and return the finished clip for `id`. `None` until the final
    /// denoise step lands it, or if it was already taken (or reclaimed with
    /// its request slot).
    #[must_use]
    pub fn take_generated_audio_video(
        &self,
        id: RequestId,
    ) -> Option<engine_core::GeneratedAudioVideo> {
        self.facts.audio_video_outputs.as_ref()?.take(id)
    }

    /// Submit a request and return the [`AsyncTokenStream`] that yields its
    /// output; [`EngineHandle::submit`](engine_core::EngineHandle::submit) on
    /// an engine. Thread-safe; callable from initialized or running state.
    ///
    /// # Errors
    /// See [`EngineError`] for the exhaustive list.
    ///
    /// # Panics
    /// Panics if called before [`initialize`](Self::initialize).
    pub fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let (_, stream) = self.enqueue(request, true)?;
        Ok(stream.expect("streaming submit always creates a stream"))
    }

    /// Submit a request whose output is retrieved via [`poll`](Self::poll)
    /// instead of a token stream, and return its id. The request carries no
    /// stream, so its generated tokens are retained in the result map for
    /// `poll` (a streaming request delivers through its stream and retains
    /// nothing, DISTINF-198). Used by tests; the gRPC path and the offline
    /// benchmark submit through [`EngineHandle::submit`].
    ///
    /// # Errors
    /// See [`EngineError`].
    ///
    /// # Panics
    /// Panics if called before [`initialize`](Self::initialize).
    pub fn submit_polling(&self, request: Submission<'_>) -> Result<RequestId, EngineError> {
        self.enqueue(request, false).map(|(id, _)| id)
    }

    /// Shared submission body for [`EngineHandle::submit`] (streaming) and
    /// [`submit_polling`](Self::submit_polling): checks the request against
    /// what this replica serves, builds and enqueues it, wakes the scheduler,
    /// and returns the id plus the stream when `streaming`.
    ///
    /// # Panics
    /// Panics if called before [`initialize`](Self::initialize). The
    /// "uninitialized engine" failure mode is a programmer bug, not a runtime
    /// input, so it stays a panic rather than an `Err` variant.
    fn enqueue(
        &self,
        request: Submission<'_>,
        streaming: bool,
    ) -> Result<(RequestId, Option<Arc<AsyncTokenStream>>), EngineError> {
        let Submission {
            tokens,
            tracker,
            kind,
        } = request;
        let mut built_prompt = None;
        let mut diffusion = None;
        let mut label_scoring = None;
        let text = match kind {
            SubmitKind::Text(text) => {
                let has_media =
                    !text.media.images.is_empty() || !text.media.content_keys.is_empty();
                match &text.disaggregation {
                    None if has_media && !self.settings.media => {
                        return Err(EngineError::MediaNotSupported);
                    }
                    None => {}
                    Some(disaggregation) => {
                        if has_media && !self.media_handoff() {
                            return Err(EngineError::MediaNotSupported);
                        }
                        let capabilities = self.transfer_capabilities();
                        let supported = match disaggregation {
                            engine_core::disagg::Disaggregation::Export(_) => {
                                capabilities.as_ref().is_some_and(|c| c.kv_export)
                            }
                            engine_core::disagg::Disaggregation::Import(_) => {
                                capabilities.as_ref().is_some_and(|c| c.kv_import)
                            }
                        };
                        if !supported {
                            return Err(EngineError::DisaggregationNotSupported);
                        }
                        if disaggregation.export().is_some() {
                            let capacity = self.unified_kv.as_ref().map_or(Ok(()), |cache| {
                                engine_kv::UnifiedKvCache::export_admission(cache.as_ref())
                            });
                            if capacity == Err(engine_core::disagg::KvTransferError::NoCapacity) {
                                return Err(EngineError::ExportCapacityExhausted);
                            }
                        }
                    }
                }
                text
            }
            SubmitKind::Image {
                width,
                height,
                num_denoise_steps,
                seed,
                guidance,
                conditioning_images,
            } => {
                if !conditioning_images.is_empty() {
                    return Err(EngineError::FeatureNotSupported(
                        "image conditioning is unavailable".into(),
                    ));
                }
                let Some(params) = self
                    .legacy
                    .as_ref()
                    .and_then(|legacy| legacy.config.diffusion.as_ref())
                    .filter(|p| {
                        p.manifest.schema_version == engine_core::diffusion::BUNDLE_SCHEMA_V1
                    })
                else {
                    return Err(EngineError::DiffusionNotSupported);
                };
                params
                    .check_request(width, height, num_denoise_steps, tokens.len())
                    .map_err(EngineError::InvalidDiffusion)?;
                // A protobuf float admits NaN/inf, which would feed the denoise
                // guidance scalar directly and render garbage under a green status.
                if guidance.is_some_and(|g| !g.is_finite()) {
                    return Err(EngineError::InvalidDiffusion(
                        DiffusionRequestError::NonFiniteGuidance,
                    ));
                }
                diffusion = Some(Arc::new(DiffusionJob {
                    num_denoise_steps,
                    // fetch_add, not a read of the id counter: concurrent submits
                    // must never share a default seed (identical prompts would
                    // silently render identical images).
                    seed: seed.unwrap_or_else(|| self.next_seed.fetch_add(1, Ordering::Relaxed)),
                    guidance: guidance.unwrap_or(params.manifest.schedule.default_guidance),
                    duration_s: None,
                    skip_video: false,
                    conditions: Vec::new(),
                    conditioning_images: Arc::default(),
                    video: None,
                }));
                // One denoise step per decode iteration: `num_denoise_steps` is the
                // request's whole `Length` countdown, with no stop token to cut
                // it short.
                TextSubmit {
                    max_new_tokens: num_denoise_steps as usize,
                    ignore_eos: true,
                    ..TextSubmit::default()
                }
            }
            SubmitKind::AudioVideo {
                duration_s,
                num_denoise_steps,
                seed,
                conditions,
                skip_video,
            } => {
                let Some(params) = self
                    .legacy
                    .as_ref()
                    .and_then(|legacy| legacy.config.diffusion.as_ref())
                else {
                    return Err(EngineError::AudioVideoNotSupported);
                };
                // The built prompt is never empty once a keyframe adds its block.
                if tokens.is_empty() {
                    return Err(EngineError::InvalidDiffusion(
                        DiffusionRequestError::EmptyPrompt,
                    ));
                }
                // The keyframes are admitted in keyframe order, each building
                // one image block ahead of the plain prompt; the prompt cap
                // applies to the built prompt, which is what the executor
                // receives.
                let admitted = engine_core::admit_keyframes(
                    conditions,
                    tokens,
                    self.facts.keyframe_presentation.as_ref(),
                )
                .map_err(EngineError::InvalidCondition)?;
                tracing::debug!(
                    plain_tokens = tokens.len(),
                    built_tokens = admitted.tokens.len(),
                    keyframes = admitted.conditions.len(),
                    "audio-video submit: prompt admitted"
                );
                let image_block_rows = admitted.tokens.len() - tokens.len();
                params
                    .check_av_request(duration_s, num_denoise_steps, &admitted.tokens)
                    .map_err(
                        |error| match error.with_image_block_rows(image_block_rows) {
                            DiffusionRequestError::NotAudioVideo => {
                                EngineError::AudioVideoNotSupported
                            }
                            error @ (DiffusionRequestError::GeometryMismatch { .. }
                            | DiffusionRequestError::StepsOutOfBounds { .. }
                            | DiffusionRequestError::PromptTooLong { .. }
                            | DiffusionRequestError::EmptyPrompt
                            | DiffusionRequestError::TokenOutOfVocab { .. }
                            | DiffusionRequestError::NonFiniteGuidance
                            | DiffusionRequestError::DurationOutOfBounds { .. }) => {
                                EngineError::InvalidDiffusion(error)
                            }
                        },
                    )?;
                if !skip_video && !params.serves_full_video() {
                    return Err(EngineError::FeatureNotSupported(
                        "the served bundle's video decode is a placeholder; submit with skip_video"
                            .to_string(),
                    ));
                }
                diffusion = Some(Arc::new(DiffusionJob {
                    num_denoise_steps,
                    seed: seed.unwrap_or_else(|| self.next_seed.fetch_add(1, Ordering::Relaxed)),
                    guidance: params.manifest.schedule.default_guidance,
                    duration_s: Some(duration_s),
                    skip_video,
                    conditions: admitted.conditions,
                    conditioning_images: Arc::default(),
                    video: None,
                }));
                built_prompt = Some(admitted.tokens);
                TextSubmit {
                    max_new_tokens: num_denoise_steps as usize,
                    ignore_eos: true,
                    ..TextSubmit::default()
                }
            }
            kind @ SubmitKind::Video(_) => return Err(kind.unsupported()),
            SubmitKind::LabelScoring(scoring) => {
                if !self.supports_label_scoring() {
                    return Err(EngineError::FeatureNotSupported(
                        "label scoring on this executor, speculation or disaggregation setup"
                            .into(),
                    ));
                }
                if let Some(&bad) = scoring
                    .token_ids()
                    .iter()
                    .find(|&&id| !engine_core::token::in_vocab(id, self.vocab_size))
                {
                    return Err(EngineError::RequestNotSupported(format!(
                        "label token {bad} out of range [0, {})",
                        self.vocab_size
                    )));
                }
                label_scoring = Some(scoring);
                // One greedy prefill step whose token the caller discards.
                TextSubmit {
                    max_new_tokens: 1,
                    sampling: SamplerOverrides {
                        temperature: Some(0.0),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }
            }
        };
        let tokens = built_prompt.as_deref().unwrap_or(tokens);
        let TextSubmit {
            max_new_tokens,
            min_new_tokens,
            ignore_eos,
            grammar,
            sampling: mut overrides,
            media,
            cache_salt,
            dkv_cache_hint,
            disaggregation,
        } = text;
        // The KV export leg pins `thinking_temperature` to 0 on every model.
        if overrides.thinking_temperature.is_some()
            && self.settings.reasoning_token_ids.is_none()
            && disaggregation.as_ref().is_none_or(|d| d.export().is_none())
        {
            return Err(EngineError::RequestNotSupported(
                "thinking_temperature on a model that names no reasoning tokens".into(),
            ));
        }
        let state = EngineState::from(self.state.load(Ordering::Acquire));
        assert!(
            state != EngineState::Uninitialized,
            "submit() requires an initialized engine"
        );
        if !state.accepts_work() {
            return Err(EngineError::EngineShuttingDown);
        }
        if let Some(err) = self.replica_failure() {
            return Err(err);
        }

        if self
            .legacy
            .as_ref()
            .and_then(|legacy| legacy.config.diffusion.as_ref())
            .is_some_and(|p| p.manifest.schema_version == engine_core::diffusion::BUNDLE_SCHEMA_V2)
            && diffusion
                .as_ref()
                .is_none_or(|job| job.duration_s.is_none())
        {
            return Err(EngineError::DiffusionNotSupported);
        }

        // Resolve the per-request overrides against the engine's configured
        // sampler defaults once, at admission. An out-of-bounds resolution is a
        // typed client error, not a deeper sampler fault.
        if diffusion.is_none() {
            overrides
                .seed
                .get_or_insert_with(|| random_seed(self.next_seed.fetch_add(1, Ordering::Relaxed)));
        }
        let sampling = overrides
            .resolve(&self.settings.sampler)
            .map_err(EngineError::InvalidSampling)?;
        let reasoning_token_ids = (self.settings.reasoning_token_ids)
            .filter(|_| sampling.thinking_temperature.is_some() && diffusion.is_none());
        let sampled = sampling.temperature > 0.0
            || (reasoning_token_ids.is_some()
                && sampling.thinking_temperature.is_some_and(|t| t > 0.0));
        // A spec boot's fused graphs carry no penalty inputs, so the artifact
        // default is not resolved into them. Admission below still refuses a
        // graph that cannot take a penalty the request itself asked for.
        let repetition = if self.speculation.enabled {
            overrides.repetition_penalty.unwrap_or(1.0)
        } else {
            sampling.repetition_penalty
        };
        let min_new_tokens = min_new_tokens.unwrap_or(self.settings.min_new_tokens);
        // `temperature == 0` is argmax whatever else was asked for, so the
        // temperatures alone decide whether this sampler can serve the request.
        // A spec boot has no sampler, so its refusal below names the graph.
        if sampled && !self.speculation.enabled && !self.facts.sampler.sampling_params {
            return Err(EngineError::SamplingUnsupported);
        }
        // A boot whose sampler reads no sampling parameter ignores every
        // penalty, including an engine default. Say so once, and skip the
        // per-request state: a long prompt would build a prompt set nothing
        // reads. The refusal above already answered a sampled request.
        let penalties_unreadable = !self.facts.sampler.sampling_params && !self.speculation.enabled;
        let penalty = if penalties_unreadable {
            if overrides.requests_penalty() || default_penalty_active(sampling.repetition_penalty) {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        "penalties ignored: this boot's sampler reads no sampling parameters"
                    );
                });
            }
            None
        } else {
            overrides
                .penalties(repetition)
                .map_err(EngineError::InvalidSampling)?
                .map(engine_core::penalty::PenaltyState::new)
        };
        if self.speculation.enabled {
            let spec_caps = self.speculation.capabilities;
            if (!media.images.is_empty() || !media.content_keys.is_empty())
                && !spec_caps.vision_rows
            {
                return Err(EngineError::RequestNotSupported(
                    "vision requests on a speculative graph that takes no image embeddings".into(),
                ));
            }
            if sampled && !spec_caps.sampled_rows {
                return Err(EngineError::RequestNotSupported(
                    "sampled requests on this speculative graph; use temperature=0 or a \
                     qualified per-row stochastic export, such as a pipeline artifact \
                     re-exported with speculative.acceptance_mode stochastic"
                        .into(),
                ));
            }
            if grammar.is_some() && !spec_caps.grammar_rows {
                return Err(EngineError::RequestNotSupported(
                    "structured output on this speculative graph; use a qualified \
                     bitmask-acceptance export"
                        .into(),
                ));
            }
            // The backend's answer and the entry's own: a drafter whose graph
            // has no penalty path and whose entry refuses says so on its
            // descriptor, which keeps the block family's historical admission
            // for everyone else. Only the request's own penalties count here:
            // an engine default that a spec graph cannot apply is warned about
            // at boot, not turned into a refusal of every request.
            if !spec_caps.admits_penalties() && overrides.requests_penalty() {
                return Err(EngineError::RequestNotSupported(
                    "nonzero presence_penalty or frequency_penalty, or a \
                     repetition_penalty other than 1, on this speculative graph; disable \
                     speculative decoding to use penalties"
                        .into(),
                ));
            }
            // No speculative graph takes a min_p input. Argmax keeps the top
            // token whatever the threshold, so only a sampled row is refused.
            if sampling.min_p > 0.0 && sampled {
                return Err(EngineError::RequestNotSupported(
                    "a nonzero min_p on a speculative graph; disable speculative decoding \
                     to use min_p"
                        .into(),
                ));
            }
            if min_new_tokens > 0 {
                return Err(EngineError::RequestNotSupported(
                    "min_new_tokens on a speculative graph; disable speculative decoding to \
                     use min_new_tokens"
                        .into(),
                ));
            }
        }
        if min_new_tokens > 0 && self.settings.block_diffusion {
            return Err(EngineError::RequestNotSupported(
                "min_new_tokens on block diffusion, whose denoiser does not apply it".into(),
            ));
        }
        if min_new_tokens > 0 && !self.facts.sampler.min_tokens_mask {
            return Err(EngineError::RequestNotSupported(
                "min_new_tokens on a sampler exported without enable_min_tokens; re-export \
                 the artifact with --enable-min-tokens"
                    .into(),
            ));
        }

        let manager = self
            .request_mgr
            .as_ref()
            .expect("submit() before initialize()");
        let reserved = disaggregation
            .as_ref()
            .and_then(|d| d.import())
            .filter(|import| !import.reservation.is_empty());
        let id = if let Some(import) = reserved {
            if import.reservation.len() != 24
                || import
                    .admission
                    .lock()
                    .expect("import admission lock")
                    .is_none()
            {
                return Err(EngineError::FeatureNotSupported(
                    "reserved import requires a scheduler admission reply".into(),
                ));
            }
            RequestId(u64::from_le_bytes(
                import.reservation[..8]
                    .try_into()
                    .expect("checked reservation length"),
            ))
        } else {
            RequestId(self.next_id.fetch_add(1, Ordering::Relaxed))
        };
        // The bounded default ring is the backpressure watermark: a consumer
        // that lets it fill is terminated with SlowConsumer rather than silently
        // dropped (DISTINF-200). A budget-sized ring is deliberately NOT used —
        // it would buffer the whole output and make backpressure unreachable.
        // A block-diffusion request lands a whole canvas at once, so its ring
        // holds two: the one the client is still reading and the one the next
        // step commits, or a consumer keeping pace is failed at the burst.
        let stream = streaming.then(|| {
            Arc::new(if self.settings.block_diffusion_canvas_length > 0 {
                AsyncTokenStream::with_capacity(id, 2 * self.settings.block_diffusion_canvas_length)
            } else {
                AsyncTokenStream::new(id)
            })
        });

        let grammar = grammar.map(|g| Arc::from(g.grammar));
        // Media requests share too: media-aware page hashes prevent
        // cross-image aliasing.
        let prefix_cache_policy = engine_core::PrefixCachePolicy::Shared;
        let mut req = Request {
            id,
            max_new_tokens,
            min_new_tokens,
            ignore_eos,
            stream: stream.clone(),
            grammar,
            tracker,
            sampling,
            penalty,
            reasoning_token_ids,
            images: media.images,
            media_content_keys: media.content_keys,
            cache_salt: cache_salt.as_deref().and_then(engine_core::cache_salt_key),
            diffusion,
            prefix_cache_policy,
            dkv_cache_hint,
            disaggregation,
            label_scoring,
            ..Request::default()
        };
        req.prompt_tokens.extend_from_slice(tokens);
        req.seed_penalty_prompt();
        req.replay_reasoning();
        // A denoise countdown has no stop token; the model's EOS list applies
        // to token requests only.
        if req.diffusion.is_none() {
            req.eos_token_ids.extend_from_slice(&self.eos_token_ids);
        }

        let admission = req
            .kv_import()
            .filter(|import| !import.reservation.is_empty())
            .map(|import| {
                (
                    import.reservation.clone(),
                    import
                        .admission
                        .lock()
                        .expect("import admission lock")
                        .take()
                        .expect("reserved import reply"),
                )
            });
        if let Some((token, reply)) = admission {
            manager.consume_kv_import(req, token, reply);
        } else if let Err(full) = manager.try_enqueue(req, self.settings.max_queue_size) {
            // After validation, so a malformed request still gets its typed
            // error under load. The stream never reaches the caller, so a
            // router can retry the request elsewhere.
            tracing::debug!(%full, "submit: shedding request");
            return Err(full);
        }
        self.loop_wake.notify_one();
        Ok((id, stream))
    }

    /// Run one scheduler→executor cycle synchronously on the calling
    /// thread. Returns `false` if no work is available.
    ///
    /// For tests only — production use [`run`](Self::run). Must be
    /// called from the `Initialized` state (not running).
    pub fn step(&mut self) -> bool {
        assert_eq!(
            EngineState::from(self.state.load(Ordering::Acquire)),
            EngineState::Initialized,
            "step() requires initialized engine (not running — use run() to start the loop)",
        );

        scope!(Phase::EngineStep);
        let exec = self.shared_executor();
        let sched = self.scheduler.as_mut().expect("scheduler missing");
        // step() always runs synchronous execute(); overlap is never active here.
        // Set it explicitly (not just via the scheduler default) so the invariant
        // is self-documenting and survives a future capability flip.
        sched.set_overlap_active(false);
        engine_loop::plain_step(&exec, sched)
    }

    /// Per-device bytes of the KV pool, when a cache with an arena exists.
    fn kv_pool_bytes(&self) -> Option<usize> {
        let cache = self.unified_kv.as_ref()?;
        (!cache.plan().leaves.is_empty())
            .then(|| usize::try_from(cache.arena_layout().pool_bytes).ok())
            .flatten()
    }

    /// The executor and the handles its calls need, bundled with their lock
    /// order. Three `Arc` clones, so cheap enough to build per `step()`.
    fn shared_executor(&self) -> engine_loop::SharedExecutor {
        engine_loop::SharedExecutor::new(Arc::clone(&self.executor), Arc::clone(&self.rt))
    }

    fn overlap_active(&self) -> bool {
        self.settings.overlap
            && (self.facts.overlaps_every_step
                || engine_sched::RegistryOverlap::runs(
                    self.facts.step_overlap,
                    self.speculation.enabled,
                ))
    }

    /// Start the engine loop on its own `std::thread` and return immediately.
    /// Call [`shutdown`](Self::shutdown) to stop and join it. The loop consumes
    /// the scheduler, so after [`shutdown`](Self::shutdown) you must construct a
    /// fresh [`Engine`] for further work.
    ///
    /// A `std::thread`, not a tokio task: MAX forward passes block, and blocking
    /// work must not sit on a shared worker pool.
    ///
    /// Two shapes run under here, chosen by executor *capability* and not by a
    /// mode flag:
    ///
    /// - **Overlap** (device-feedback helper MEFs wired): dispatch-before-commit,
    ///   `construct(N) → launch(N) → retire(N-1) → advance(N-1)`. One batch is
    ///   held un-retired, so the depth is 2 by construction, not by config.
    /// - **Plain**: `construct → execute → advance`, serial by necessity — see
    ///   [`engine_loop::plain_step`].
    ///
    /// Neither shape needs a second thread to overlap host with device work.
    /// When `construct(N)` runs, batch N-1 was launched on the previous iteration
    /// and has not been retired, so it is still on the device. Handing construct
    /// to another thread hides the same work and charges two cross-thread wakeups
    /// per step for it, each landing on a consumer that had parked for a whole
    /// forward pass.
    /// The scheduler, between [`initialize`](Self::initialize) and
    /// [`run`](Self::run), which moves it to the loop thread.
    #[cfg(any(test, feature = "test-util"))]
    pub fn scheduler_mut(&mut self) -> Option<&mut Scheduler> {
        self.scheduler.as_mut()
    }

    /// The loop's running flag, so a test can observe that `shutdown()` has
    /// already signalled the loop before it releases a gated launch.
    /// `EngineState` flips to `Shutdown` first and is not that proof.
    #[cfg(any(test, feature = "test-util"))]
    pub fn loop_running_for_test(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.running)
    }

    /// Whether [`run`](Self::run) has started the loop and no shutdown has
    /// stopped it.
    #[must_use]
    pub fn is_running(&self) -> bool {
        EngineState::from(self.state.load(Ordering::Acquire)) == EngineState::Running
    }

    pub fn run(&mut self) {
        assert_eq!(
            EngineState::from(self.state.load(Ordering::Acquire)),
            EngineState::Initialized,
            "run() requires initialized engine (not already running)",
        );

        self.running.store(true, Ordering::Release);
        self.state
            .store(EngineState::Running as u8, Ordering::Release);
        self.start_spec_metrics_logger();

        // Overlap is active iff it was requested and the executor is capable.
        let overlap_active = self.overlap_active();
        let sched = self.scheduler.take().expect("scheduler missing");
        let (resets, reset_rx) = tokio::sync::mpsc::unbounded_channel();
        self.prefix_resets = Some((resets, sched.prefix_lease_window()));

        let settings = engine_loop::Settings {
            overlap_active,
            spec: self.speculation.enabled,
            registry_sync: !self.facts.overlaps_every_step,
            ep_idle_step: self.settings.ep_idle_step,
        };
        self.loop_thread = Some(engine_loop::EngineLoop::spawn(
            self.shared_executor(),
            sched,
            settings,
            Arc::clone(&self.loop_wake),
            Arc::clone(&self.running),
            reset_rx,
        ));
    }

    /// Check whether a request has completed. `Ok(Some(tokens))` once
    /// the request finishes; `Ok(None)` while it's still running.
    /// Returns [`EngineError::EngineShuttingDown`] when the engine is
    /// shutting down — callers must stop polling and treat any
    /// in-flight stream as terminally drained.
    ///
    /// Note: the production gRPC service path and the offline benchmark both
    /// consume tokens via [`AsyncTokenStream::pop`], not `poll`, so this
    /// method (and the polling result map it drains) is currently exercised
    /// only by tests. Behavior of in-flight `AsyncTokenStream`s across engine
    /// shutdown is out of scope for this method.
    ///
    /// # Errors
    /// See [`EngineError`] for the exhaustive list.
    ///
    /// # Panics
    /// Panics if called before [`initialize`](Self::initialize).
    pub fn poll(&self, id: RequestId) -> Result<Option<Vec<i64>>, EngineError> {
        match EngineState::from(self.state.load(Ordering::Acquire)) {
            EngineState::Initialized | EngineState::Running => {}
            EngineState::Shutdown => return Err(EngineError::EngineShuttingDown),
            s @ EngineState::Uninitialized => {
                panic!("poll() requires initialized or running engine; got {s:?}")
            }
        }
        Ok(self
            .request_mgr
            .as_ref()
            .expect("poll() before initialize()")
            .poll_result(id))
    }

    /// Replica-level only; per-request refusals stay in `enqueue`.
    /// Callers gate on [`EngineState::accepts_work`] first, so a clean shutdown
    /// is not a failure.
    fn replica_failure(&self) -> Option<EngineError> {
        // A `None` handle means the loop was never started, not that it died.
        let stopped = self
            .loop_thread
            .as_ref()
            .is_some_and(JoinHandle::is_finished);
        stopped.then_some(EngineError::EngineLoopStopped)
    }

    /// Signal shutdown. Flips `running` to false, wakes the loop if it is
    /// parked, joins its thread, and releases the executor's GPU
    /// sub-components. Safe to call multiple times — second call is a no-op.
    ///
    /// **Terminal**: an engine that has been shut down cannot be
    /// re-initialized or re-run. `run()` and `initialize()` assert on
    /// the engine state and will panic. Construct a fresh [`Engine`]
    /// for further work.
    pub fn shutdown(&mut self) {
        let prev = self
            .state
            .swap(EngineState::Shutdown as u8, Ordering::AcqRel);
        if matches!(
            EngineState::from(prev),
            EngineState::Shutdown | EngineState::Uninitialized
        ) {
            return;
        }

        if self.running.swap(false, Ordering::AcqRel) {
            // Wake the loop. `notify_one` stores a permit if nothing is
            // currently awaiting `notified()`, so the next `notified().await`
            // returns immediately — closes the race window where the loop
            // passes the `running` check and then registers as a waiter after
            // we'd already signaled. `notify_waiters` would be lost in that
            // case.
            //
            // Caveat: a truly hung forward pass still blocks the join below,
            // same as the C++ shutdown. Nothing engine-side can preempt a
            // wedged GPU.
            self.loop_wake.notify_one();

            if let Some(h) = self.loop_thread.take()
                && let Err(payload) = h.join()
            {
                error!(?payload, "engine loop thread panicked");
            }
            if let Some(tx) = self.spec_metrics_stop_tx.take() {
                let _ = tx.send(());
            }
            if let Some(h) = self.spec_metrics_thread.take()
                && let Err(payload) = h.join()
            {
                error!(?payload, "spec metrics thread panicked");
            }
        }

        // Exports and reads first: dKV and the transfer connector may share
        // registrations, and both must be gone before the device context.
        self.drain_disagg();

        // Tear down the unified cache's tier BEFORE the executor and (on `Drop`)
        // the runtime bridge: dKV's connector holds NIXL VRAM registrations and
        // heartbeat pollers, and the host tier's copy engine holds retained
        // device contexts and DMAs against this engine's pinned host pads, all
        // of which must be released while the device context is still alive.
        // Detach the cache's tier and drop our own handle so the store goes
        // here, not at `Engine` drop after `rt` (and, for the host tier, before
        // the pads it DMAs against). The sparse mirror drains first: its side
        // streams write the pinned host region the executor still owns.
        if let Some(cache) = self.unified_kv.as_ref() {
            cache.detach_sparse_mirror();
        }
        if let (Some(cache), Some(tier)) = (self.unified_kv.as_ref(), self.kv_tier.take()) {
            let deadline = Instant::now() + Duration::from_secs(2);
            while tier.in_flight() != (0, 0) && Instant::now() < deadline {
                cache.flush_saves();
                let _ = cache.poll();
                std::thread::sleep(Duration::from_millis(10));
            }
            cache.detach_tier();
        }
        // Staging, then the disk directory, once the tier is gone.
        drop(
            self.host_tier_region
                .lock()
                .expect("host tier region poisoned")
                .take(),
        );
        drop(
            self.host_tier_offload_dir
                .lock()
                .expect("host tier offload dir poisoned")
                .take(),
        );
        #[cfg(feature = "dkv")]
        {
            // Last of the NIXL users: its registrations go while the device
            // context is still alive.
            drop(self.fabric.take());
        }

        // Release the executor's GPU sub-components. Mirrors C++
        // `if (executor_) executor_->shutdown()`.
        //
        // Recover from a poisoned mutex by reclaiming the inner guard:
        // if a worker thread panicked mid-`execute(...)` while holding
        // the lock, propagating the poison would skip
        // `exec.shutdown()` and leak the GPU sub-components. The
        // shutdown path is precisely where we want cleanup to proceed
        // regardless of prior worker state.
        let mut exec_guard = self
            .executor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = exec_guard.as_mut() {
            exec.shutdown();
        }
    }

    /// Number of CUDA graphs captured during warmup.
    #[must_use]
    pub fn graph_captured_count(&self) -> usize {
        self.executor
            .lock()
            .expect("executor mutex poisoned")
            .as_ref()
            .map_or(0, |e| e.graph_captured_count())
    }

    /// Reported as `supports_grammar` over `GetModelInfo`. `false` before
    /// `initialize`.
    #[must_use]
    pub fn sampler_supports_grammar(&self) -> bool {
        self.facts.sampler.grammar_masks
    }

    /// Whether the scheduler built a grammar backend from the tokenizer beside
    /// the weights. Read after `initialize` and before `run`, which moves the
    /// scheduler onto the loop thread; `false` once it has.
    #[must_use]
    pub fn grammar_backend_loaded(&self) -> bool {
        debug_assert!(
            self.scheduler.is_some(),
            "grammar_backend_loaded answers only between initialize and run"
        );
        self.scheduler
            .as_ref()
            .is_some_and(Scheduler::grammar_backend_loaded)
    }

    /// Fingerprint of the vocabulary the scheduler read for grammar enforcement,
    /// under the same lifetime as [`Self::grammar_backend_loaded`].
    #[must_use]
    pub fn grammar_vocab_fingerprint(&self) -> Option<Vec<u8>> {
        debug_assert!(
            self.scheduler.is_some(),
            "grammar_vocab_fingerprint answers only between initialize and run"
        );
        self.scheduler
            .as_ref()
            .and_then(Scheduler::grammar_vocab_fingerprint)
            .map(<[u8]>::to_vec)
    }

    /// Speculative-decoding counters from the executor, if it implements a spec
    /// path.
    #[must_use]
    pub fn spec_metrics_snapshot(&self) -> Option<SpecMetricsSnapshot> {
        self.executor
            .lock()
            .expect("executor mutex poisoned")
            .as_ref()
            .and_then(|e| e.spec_metrics_snapshot())
    }

    /// The unified pool's geometry; `None` before [`initialize`](Self::initialize)
    /// and on a cache whose plan carries no byte layout.
    #[must_use]
    pub fn kv_pool_summary(&self) -> Option<KvPoolSummary> {
        let cache = self.unified_kv.as_ref()?;
        let plan = cache.plan();
        let layout = plan.layout.as_ref()?;
        Some(KvPoolSummary {
            pool_bytes: cache.arena_layout().pool_bytes,
            huge_page_bytes: layout.huge_bytes,
            huge_pages: u64::from(plan.huge_pages),
            leaf_ratios: plan
                .leaves
                .iter()
                .map(|l| (l.name.to_owned(), l.ratio))
                .collect(),
        })
    }

    /// Number of free KV cache pages (on the unified cache: huge pages that
    /// are pristine or evictable). Mirrors C++ `Engine::freeKVPages`
    /// — returns 0 if the engine hasn't been initialized yet (C++'s
    /// `unique_ptr` is null in that state; Rust always has a `kv_cache`
    /// instance, so we gate on the engine state instead).
    #[must_use]
    pub fn free_kv_pages(&self) -> usize {
        if matches!(
            EngineState::from(self.state.load(Ordering::Acquire)),
            EngineState::Uninitialized
        ) {
            return 0;
        }
        if let Some(cache) = &self.unified_kv {
            // The unified pool has no one page size: report the huge pages a
            // request could still be given (pristine or evictable), which any
            // leaf can retype.
            let stats = engine_kv::UnifiedKvCache::stats(cache.as_ref());
            return usize::try_from(stats.pristine + stats.evictable).unwrap_or(usize::MAX);
        }
        0
    }

    /// Free GPU memory in bytes. Mirrors C++
    /// `Engine::freeGpuMemoryBytes`.
    #[must_use]
    pub fn free_gpu_memory_bytes(&self) -> usize {
        self.rt
            .lock()
            .expect("rt mutex poisoned")
            .free_gpu_memory_bytes()
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ===== EngineHandle impl =====================================================

/// Allow [`Engine`] to be used anywhere an [`engine_core::EngineHandle`] is
/// expected (e.g., `engine-server`'s `InferenceServiceImpl`).
///
/// Submission delegates to [`Engine::submit`]; `cancel` enqueues a
/// cross-thread cancellation the scheduler drains each tick. All are
/// thread-safe.
impl engine_core::EngineHandle for Engine {
    fn vision_embedding_cache(&self) -> Option<Arc<Mutex<engine_core::VisionEmbeddingCache>>> {
        self.facts.vision_cache.clone()
    }

    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        Engine::submit(self, request)
    }

    fn take_generated_image(&self, id: engine_core::RequestId) -> Option<GeneratedImage> {
        Engine::take_generated_image(self, id)
    }

    fn keyframe_presentation(
        &self,
    ) -> Result<engine_core::ImagePresentation, engine_core::ConditionError> {
        self.facts.keyframe_presentation.clone()
    }

    fn audio_video_bounds(&self) -> Option<engine_core::diffusion::AudioVideoRequestBounds> {
        self.legacy
            .as_ref()
            .and_then(|legacy| legacy.config.diffusion.as_ref())
            .and_then(engine_core::diffusion::DiffusionParams::audio_video_request_bounds)
    }

    fn serves_diffusion(&self) -> bool {
        self.legacy
            .as_ref()
            .is_some_and(|legacy| legacy.config.diffusion.is_some())
    }

    fn take_generated_audio_video(
        &self,
        id: engine_core::RequestId,
    ) -> Option<engine_core::GeneratedAudioVideo> {
        Engine::take_generated_audio_video(self, id)
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_seq_len(&self) -> usize {
        // A speculative step writes up to the tail past a row's committed
        // length, and a fused graph compiled for `max_seq_len` positions may
        // refuse a step that reaches past it, with no other forward to fall
        // back to.
        self.settings
            .max_seq_len
            .saturating_sub(self.speculation.tail())
    }

    fn is_serving(&self) -> bool {
        EngineState::from(self.state.load(Ordering::Acquire)).accepts_work()
            && self.replica_failure().is_none()
    }

    fn supports_label_scoring(&self) -> bool {
        Engine::supports_label_scoring(self)
    }

    fn disagg_capabilities(&self) -> Option<engine_core::disagg::DisaggCapabilities> {
        self.transfer_capabilities()
    }

    fn reserve_kv_import(
        &self,
        tokens: Vec<i64>,
        max_new_tokens: usize,
        lease: Duration,
        grammar: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<Result<engine_core::disagg::ImportReservation, EngineError>>
    {
        let id = RequestId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let reply = self
            .request_mgr
            .as_ref()
            .expect("reserve before initialize")
            .reserve_kv_import(id, tokens, max_new_tokens, lease, grammar);
        self.loop_wake.notify_one();
        reply
    }

    fn decode_occupancy(&self) -> Option<engine_core::disagg::DecodeOccupancy> {
        self.request_mgr
            .as_ref()
            .and_then(|manager| manager.decode_occupancy())
    }

    fn refuse_kv_import_for_seats(&self) -> Option<engine_core::disagg::DecodeOccupancy> {
        self.request_mgr
            .as_ref()
            .and_then(|manager| manager.refuse_kv_import_for_seats())
    }

    fn release_kv_import(&self, token: Vec<u8>) {
        if let Some(manager) = &self.request_mgr {
            manager.release_kv_import(token);
            self.loop_wake.notify_one();
        }
    }

    fn retire_kv_import(&self, token: Vec<u8>) -> tokio::sync::oneshot::Receiver<bool> {
        let reply = self
            .request_mgr
            .as_ref()
            .expect("retire before initialize")
            .retire_kv_import(token);
        self.loop_wake.notify_one();
        reply
    }

    fn release_kv_export(&self, handle: &[u8]) -> bool {
        Engine::release_kv_export(self, handle)
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        let cache = self.unified_kv.as_ref()?;
        // The pool also serves with prefix caching off, and then keeps no cache.
        if !cache.plan().prefix_caching {
            return None;
        }
        let (reply, dropped) = tokio::sync::oneshot::channel();
        match &self.prefix_resets {
            // Only the loop can wait for the step that still reads the pages.
            Some((resets, lease_window)) if lease_window.load(Ordering::Acquire) => {
                // A stopped loop drops the reply, which closes the receiver.
                let _ = resets.send(reply);
                self.loop_wake.notify_one();
            }
            _ => {
                let _ = reply.send(engine_kv::UnifiedKvCache::reset_prefix_cache(
                    cache.as_ref(),
                ));
                // Freed pages can unblock a queued request; not a submit, so no
                // epoch bump.
                self.loop_wake.notify_one();
            }
        }
        Some(dropped)
    }

    fn downgrade_import_output_reserve(&self) {
        if let Some(manager) = &self.request_mgr {
            manager.request_output_reserve_downgrade();
            // An idle loop parks without a deadline; the wake's construct
            // applies the downgrade. Not a submit, so no epoch bump.
            self.loop_wake.notify_one();
        }
    }

    fn cancel(&self, id: engine_core::RequestId) {
        // After shutdown no scheduler remains to drain the cancel queue, so
        // dropping the request here avoids retaining ids forever.
        if matches!(
            EngineState::from(self.state.load(Ordering::Acquire)),
            EngineState::Shutdown
        ) {
            return;
        }
        let Some(rm) = self.request_mgr.as_ref() else {
            return;
        };
        rm.enqueue_cancel(id);
        self.loop_wake.notify_one();
    }
}

/// Entries in each libfabric rail's NIXL post queue on the engine's fabric.
/// A post waits while the queue is full, and NIXL's default of 32K is far
/// below one long import: a 1M-token MiniMax-M3.1 prompt from a PP8 prefill
/// is about 364K read descriptors on one decoder NIC, and posting it held the
/// engine loop for 600 ms at wire speed. 1M entries hold that import and the
/// next ones queued behind it, for about 100 MB of host memory per rail.
#[cfg(feature = "dkv")]
const NIXL_POST_QUEUE_ENTRIES: usize = 1 << 20;

/// The engine's driver buffer for `arena`, which dKV takes ownership of in
/// place of the arena's address.
#[cfg(feature = "dkv")]
pub(crate) fn dkv_arena_memory(
    arena: &engine_core::TensorHandle,
) -> Result<engine_dkv::ArenaMemory, String> {
    let handle = engine_rt::tensor_driver_buffer_handle(arena)?;
    // SAFETY: the handle was just created for this call from the libmax this
    // process links, and only the returned buffer releases it.
    unsafe { engine_dkv::fabric_glue::arena_memory(handle) }
}

/// The CUDA ordinals of every device that holds a store shard, replica by
/// replica: the first `shards[r]` devices of replica `r`'s range. Without
/// DCP that is every device. Under a DCP group smaller than TP the other
/// groups only mirror the first, so they contribute no store region: dKV
/// sizes the tenant's store as `per_gpu_slice * tenant_gpu_count` and lands
/// each shard's blocks in its own GPU's region, so naming a mirror would
/// size a region no block is ever placed in.
#[cfg(feature = "dkv")]
fn dkv_tenant_gpu_device_ids(
    ordinals: &[usize],
    replicas: &[std::ops::Range<usize>],
    shards: &[usize],
) -> Vec<u64> {
    replicas
        .iter()
        .zip(shards)
        .flat_map(|(range, &n)| range.clone().take(n))
        .map(|d| ordinals[d] as u64)
        .collect()
}

#[cfg(feature = "dkv")]
fn dkv_replica_control_plane(
    endpoint: &str,
    tenant_id: String,
    compute_streams: std::collections::HashMap<u64, u64>,
    tp_degree: usize,
    tenant_gpu_device_ids: Vec<u64>,
    sequence_major_striping: bool,
) -> engine_dkv::DkvControlPlane {
    // All DP replicas must name the same engine store and its full store-GPU
    // footprint; only the transfer buffers and compute streams are
    // replica-local.
    let mut control_plane = engine_dkv::DkvControlPlane::new_with(
        endpoint.to_owned(),
        tenant_id,
        compute_streams,
        tenant_gpu_device_ids,
    );
    control_plane.tp_degree = tp_degree;
    control_plane.sequence_major_striping = sequence_major_striping;
    control_plane
}

/// Mach's bounds on the dKV load path for the configured `bounds`; each unset
/// one keeps engine-dkv's default. A `0` timeout keeps the default budget
/// rather than removing it.
#[cfg(feature = "dkv")]
pub(crate) fn dkv_load_guard(bounds: engine_core::DkvLoadBounds) -> engine_dkv::DkvLoadGuard {
    let mut guard = engine_dkv::DkvLoadGuard::default();
    if let Some(ms) = bounds.timeout_ms.filter(|&ms| ms > 0) {
        guard.timeout = std::time::Duration::from_millis(ms);
    }
    if let Some(ms) = bounds.breaker_cooldown_ms {
        guard.cooldown = std::time::Duration::from_millis(ms);
    }
    if let Some(threshold) = bounds.breaker_failure_threshold {
        guard.failure_threshold = threshold;
    }
    guard
}

/// An engine over a fake bridge with a ready unified KV cache sized for the
/// config and model (the cache is neither sized nor allocated by `initialize`).
#[cfg(test)]
fn test_engine_with(config: Config, model: ModelParams, rt: Box<dyn RuntimeBridge>) -> Engine {
    let kv = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    Engine::with_components(config, model, rt, kv)
}

/// True when a repetition penalty differs from its exact no-op value.
#[allow(clippy::float_cmp)] // `1` is the API's no-op sentinel.
fn default_penalty_active(repetition: f32) -> bool {
    repetition != 1.0
}

/// Scrambles a request counter value into a seed (splitmix64). Seeds look random,
/// as MAX Serve's per-request random seeds do, yet stay unique and replay with `--seed`.
const fn random_seed(counter: u64) -> u64 {
    let mut z = counter.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod request_seed_tests {
    use engine_core::{
        Config, ModelParams, SamplerCapabilities, SamplerOverrides, test_util::FakeBridge,
    };

    use super::{
        Arc, Engine, EngineState, Ordering, RequestManager, Submission, SubmitKind, TextSubmit,
        test_engine_with,
    };

    fn engine(seed: Option<u64>) -> Engine {
        let mut config = Config::default();
        config.sampler.temperature = 0.8;
        if let Some(seed) = seed {
            config.sampler.seed = seed;
        }
        let mut engine =
            test_engine_with(config, ModelParams::default(), Box::new(FakeBridge::new()));
        engine
            .state
            .store(EngineState::Initialized as u8, Ordering::Release);
        engine.request_mgr = Some(Arc::new(RequestManager::new()));
        engine.facts.sampler = SamplerCapabilities {
            sampling_params: true,
            grammar_masks: false,
            min_tokens_mask: false,
        };
        engine
    }

    fn submit_seed(engine: &Engine, seed: Option<u64>) -> u64 {
        let id = engine
            .submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    sampling: SamplerOverrides {
                        seed,
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
            .unwrap();
        engine
            .request_mgr
            .as_ref()
            .unwrap()
            .remove_from_incoming(id)
            .unwrap()
            .sampling
            .seed
    }

    /// Admission sets the reasoning phase from the prompt's last delimiter.
    #[test]
    fn admission_starts_the_reasoning_phase_from_the_prompt() {
        let mut engine = engine(None);
        engine.settings.reasoning_token_ids = Some([100, 101]);
        let in_reasoning = |tokens: &[i64]| {
            let id = engine
                .submit_polling(Submission {
                    tokens,
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        sampling: SamplerOverrides {
                            thinking_temperature: Some(0.6),
                            ..SamplerOverrides::default()
                        },
                        ..TextSubmit::default()
                    }),
                })
                .unwrap();
            let req = (engine.request_mgr.as_ref().unwrap())
                .remove_from_incoming(id)
                .unwrap();
            req.in_reasoning
        };
        assert!(!in_reasoning(&[7, 100, 8, 101, 9]));
        assert!(in_reasoning(&[7, 100]));
        assert!(in_reasoning(&[7, 8]));
    }

    /// A model that names no reasoning tokens has no span for a thinking
    /// temperature to apply to, so a request that sets one is refused.
    #[test]
    fn admission_refuses_a_thinking_temperature_without_reasoning_tokens() {
        let engine = engine(None);
        for thinking_temperature in [0.0, 0.6] {
            let err = engine
                .submit_polling(Submission {
                    tokens: &[7],
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        sampling: SamplerOverrides {
                            thinking_temperature: Some(thinking_temperature),
                            ..SamplerOverrides::default()
                        },
                        ..TextSubmit::default()
                    }),
                })
                .expect_err("no reasoning span");
            assert!(
                matches!(&err, crate::EngineError::RequestNotSupported(feature)
                    if feature == "thinking_temperature on a model that names no reasoning tokens"),
                "{err:?}"
            );
        }
        assert_eq!(engine.next_id.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn unseeded_requests_get_distinct_seeds() {
        let engine = engine(None);
        let seeds: std::collections::HashSet<u64> =
            (0..64).map(|_| submit_seed(&engine, None)).collect();
        assert_eq!(seeds.len(), 64);
    }

    #[test]
    fn configured_seed_starts_sequence_and_explicit_seeds_do_not_advance_it() {
        for start in [0, 42, u64::MAX] {
            let engine = engine(Some(start));
            assert_eq!(submit_seed(&engine, Some(1234)), 1234);
            assert_eq!(submit_seed(&engine, None), super::random_seed(start));
            assert_eq!(submit_seed(&engine, Some(0)), 0);
            assert_eq!(
                submit_seed(&engine, None),
                super::random_seed(start.wrapping_add(1))
            );
        }
    }

    /// `min_new_tokens` reaches the request when the sampler takes MAX's
    /// `min_tokens_mask`, and is refused when it does not. A speculative
    /// graph refuses it whatever the sampler.
    #[test]
    fn min_new_tokens_needs_the_samplers_mask() {
        let submit = |engine: &Engine, min_new_tokens| {
            engine.submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    min_new_tokens,
                    sampling: SamplerOverrides {
                        temperature: Some(0.0),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
        };
        let mut engine = engine(None);
        let err = submit(&engine, Some(2)).expect_err("the sampler takes no mask");
        assert!(err.to_string().contains("enable_min_tokens"), "{err}");
        submit(&engine, Some(0)).expect("no minimum needs no mask");

        engine.facts.sampler.min_tokens_mask = true;
        let id = submit(&engine, Some(2)).expect("the mask applies it");
        let request = engine
            .request_mgr
            .as_ref()
            .unwrap()
            .remove_from_incoming(id)
            .unwrap();
        assert_eq!(request.min_new_tokens, 2);

        engine.speculation.enabled = true;
        let err = submit(&engine, Some(2)).expect_err("no speculative graph takes the mask");
        assert!(err.to_string().contains("speculative graph"), "{err}");
    }

    /// A request that sets no `min_new_tokens` gets the engine's default, and
    /// an explicit value, 0 included, overrides it. Boot refuses a default
    /// that the sampler, a speculative graph or a block-diffusion denoiser
    /// cannot apply, so a minimum that reaches admission there is refused,
    /// not dropped.
    #[test]
    fn an_unset_min_new_tokens_takes_the_engine_default() {
        let submit = |engine: &Engine, min_new_tokens| {
            let id = engine.submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 8,
                    min_new_tokens,
                    sampling: SamplerOverrides {
                        temperature: Some(0.0),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })?;
            Ok::<_, engine_core::EngineError>(
                engine
                    .request_mgr
                    .as_ref()
                    .unwrap()
                    .remove_from_incoming(id)
                    .unwrap()
                    .min_new_tokens,
            )
        };
        let mut engine = engine(None);
        engine.settings.min_new_tokens = 4;
        let err = submit(&engine, None).expect_err("the sampler takes no mask");
        assert!(err.to_string().contains("enable_min_tokens"), "{err}");
        assert_eq!(submit(&engine, Some(0)).unwrap(), 0);

        engine.facts.sampler.min_tokens_mask = true;
        assert_eq!(submit(&engine, None).unwrap(), 4);
        assert_eq!(submit(&engine, Some(0)).unwrap(), 0);
        assert_eq!(submit(&engine, Some(6)).unwrap(), 6);

        engine.speculation.enabled = true;
        let err = submit(&engine, None).expect_err("no speculative graph takes the mask");
        assert!(err.to_string().contains("speculative graph"), "{err}");
        assert_eq!(submit(&engine, Some(0)).unwrap(), 0);

        engine.speculation.enabled = false;
        engine.settings.block_diffusion = true;
        let err = submit(&engine, Some(4)).expect_err("no denoiser applies the minimum");
        assert!(err.to_string().contains("block diffusion"), "{err}");
        assert_eq!(submit(&engine, Some(0)).unwrap(), 0);
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, reason = "registry fixtures")]
mod spec_admission_tests {
    use engine_core::{
        Config, EngineError, GrammarSpec, ModelParams, SamplerCapabilities, SamplerOverrides,
        SpecAlgorithm, SpecDecodeConfig, test_util::FakeBridge,
    };

    use super::{
        Arc, Engine, EngineState, Ordering, RequestManager, Submission, SubmitKind, TextSubmit,
    };

    fn engine(model: &str, spec: bool, stochastic: bool, bitmask: bool) -> Engine {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mach-spec-admission-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mef = dir.join("spec.mef");
        std::fs::write(&mef, b"ADMISSION-CAPS").unwrap();
        let sha = engine_core::mef_hash::mef_sha256(&mef.to_string_lossy()).unwrap();
        let mode = if stochastic { "stochastic" } else { "greedy" };
        std::fs::write(
            mef.with_extension("input-spec.json"),
            format!(
                r#"{{"mef_sha256":"{sha}","acceptance_mode":"{mode}",
                    "per_row_sampling_acceptance":{stochastic},"bitmask_acceptance":{bitmask}}}"#
            ),
        )
        .unwrap();
        // The algorithm the entry actually serves, so a spec boot's capabilities
        // resolve: the `DFlash` drafters, then any `dspark`-only drafter, then
        // MTP.
        let algorithm = if engine_core::model_registry::spec_drafter(model, SpecAlgorithm::Dflash)
            .is_some()
        {
            SpecAlgorithm::Dflash
        } else if engine_core::model_registry::spec_drafter(model, SpecAlgorithm::Dspark).is_some()
        {
            SpecAlgorithm::Dspark
        } else {
            SpecAlgorithm::Mtp
        };
        let config = Config {
            spec: SpecDecodeConfig {
                enabled: spec,
                algorithm,
                k: 7,
                spec_mef_path: mef.to_string_lossy().into_owned(),
                ..SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let _ = config.spec_mef_capabilities();
        let model = ModelParams {
            name: model.into(),
            ..ModelParams::default()
        };
        let speculation = config.speculation(&model);
        std::fs::remove_dir_all(dir).unwrap();
        let mut engine = crate::test_engine_with(config, model, Box::new(FakeBridge::new()));
        engine.speculation = speculation;
        // Admission can be tested before the investigational adapters qualify
        // for startup; the capability snapshot is resolved as it is at boot.
        engine
            .state
            .store(EngineState::Initialized as u8, Ordering::Release);
        engine.request_mgr = Some(Arc::new(RequestManager::new()));
        engine.facts.sampler = SamplerCapabilities {
            sampling_params: true,
            grammar_masks: true,
            min_tokens_mask: false,
        };
        engine
    }

    #[test]
    fn spec_admission_refuses_vision_the_fused_graph_cannot_take() {
        let mut engine = engine("modular/MiniMax-M3.1-preview-tp", true, true, true);
        // A vision boot, so the request reaches the speculative graph's check.
        engine.settings.media = true;
        let mut media = engine_core::PreparedMedia::default();
        media.content_keys.push(42);
        let err = engine
            .submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    media,
                    ..TextSubmit::default()
                }),
            })
            .expect_err("the fused graph takes no image embeddings");
        assert!(matches!(err, EngineError::RequestNotSupported(ref feature)
            if feature.contains("vision requests")));
        assert_eq!(engine.next_id.load(Ordering::Relaxed), 1);
    }

    /// A verify step writes past a row's committed length, so a spec boot's
    /// ingress limit leaves that tail free below `max_seq_len`.
    #[test]
    fn a_spec_boot_admits_requests_short_of_the_speculative_tail() {
        let engine = engine("test/dense", true, false, false);
        let tail = engine.speculation.tail();
        assert_eq!(tail, 16, "two verify spans of K + 1 = 8");
        assert_eq!(
            engine_core::EngineHandle::max_seq_len(&engine),
            engine.settings.max_seq_len - tail
        );
    }

    #[test]
    fn m3_admission_refuses_nonzero_penalties() {
        let engine = engine("modular/MiniMax-M3.1-preview-tp", true, true, true);
        for overrides in [
            SamplerOverrides {
                presence_penalty: Some(0.5),
                ..SamplerOverrides::default()
            },
            SamplerOverrides {
                frequency_penalty: Some(-0.5),
                ..SamplerOverrides::default()
            },
        ] {
            let err = engine
                .submit_polling(Submission {
                    tokens: &[7],
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        ignore_eos: false,
                        sampling: overrides,
                        ..TextSubmit::default()
                    }),
                })
                .expect_err("M3 speculative sampling must not ignore penalties");
            assert!(matches!(err, EngineError::RequestNotSupported(ref feature)
                if feature.contains("presence_penalty") && feature.contains("frequency_penalty")));
        }
        assert_eq!(engine.next_id.load(Ordering::Relaxed), 1);
    }

    /// A pipeline artifact's `DSpark` spec graph resolves `penalty_rows:
    /// false`, so admission refuses a penalized request with a 400 instead of
    /// serving it unpenalized. Zero penalties stay admitted, as does a penalty
    /// on any other spec graph (`penalty_rows: true`) and on a
    /// non-speculative boot, whose sampler handles it.
    #[test]
    fn artifact_spec_admission_refuses_penalties_the_graph_cannot_apply() {
        use engine_core::config::{SpecCapabilities, Speculation};

        let with = |speculation: Speculation| {
            let mut engine = engine("test/dense", false, false, false);
            engine.speculation = speculation;
            engine
        };
        let spec = |penalty_rows: bool| Speculation {
            enabled: true,
            k: 3,
            mixed_width: 3,
            capabilities: SpecCapabilities {
                penalty_rows,
                ..SpecCapabilities::default()
            },
            ..Speculation::default()
        };
        let penalized = [
            SamplerOverrides {
                presence_penalty: Some(0.5),
                ..SamplerOverrides::default()
            },
            SamplerOverrides {
                frequency_penalty: Some(-0.5),
                ..SamplerOverrides::default()
            },
        ];

        let artifact = with(spec(false));
        for overrides in penalized.clone() {
            let err = artifact
                .submit_polling(Submission {
                    tokens: &[7],
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        ignore_eos: false,
                        sampling: overrides,
                        ..TextSubmit::default()
                    }),
                })
                .expect_err("the DSpark graph refuses penalties");
            assert!(
                matches!(err, EngineError::RequestNotSupported(_)),
                "{err:?}"
            );
            assert_eq!(
                err.to_string(),
                "execution path does not support nonzero presence_penalty or \
                 frequency_penalty, or a repetition_penalty other than 1, on this \
                 speculative graph; disable speculative decoding to use penalties"
            );
        }
        assert_eq!(artifact.next_id.load(Ordering::Relaxed), 1);
        artifact
            .submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    ignore_eos: false,
                    sampling: SamplerOverrides {
                        presence_penalty: Some(0.0),
                        frequency_penalty: Some(0.0),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
            .expect("zero penalties are admitted");
        artifact
            .submit(Submission::text(&[7], 4, false))
            .expect("a plain request is admitted");

        for (what, speculation) in [
            ("a graph that admits penalties", spec(true)),
            ("a non-speculative boot", Speculation::default()),
        ] {
            let engine = with(speculation);
            for overrides in penalized.clone() {
                engine
                    .submit_polling(Submission {
                        tokens: &[7],
                        tracker: None,
                        kind: SubmitKind::Text(TextSubmit {
                            max_new_tokens: 4,
                            ignore_eos: false,
                            sampling: overrides,
                            ..TextSubmit::default()
                        }),
                    })
                    .unwrap_or_else(|err| panic!("{what} admits penalties: {err:?}"));
            }
        }
    }

    /// No speculative graph applies `min_p`, so a sampled request that sets one
    /// is refused instead of served unfiltered. A greedy row, a zero `min_p` and
    /// a non-speculative boot are admitted.
    #[test]
    fn spec_admission_refuses_a_sampled_min_p() {
        use engine_core::config::{SpecCapabilities, Speculation};

        let with = |speculation: Speculation| {
            let mut engine = engine("test/dense", false, false, false);
            engine.speculation = speculation;
            engine.facts.sampler.sampling_params = true;
            engine
        };
        let submit = |engine: &Engine, temperature: f32, min_p: f32| {
            engine.submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    sampling: SamplerOverrides {
                        temperature: Some(temperature),
                        min_p: Some(min_p),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
        };
        let spec = with(Speculation {
            enabled: true,
            k: 3,
            mixed_width: 3,
            capabilities: SpecCapabilities {
                sampled_rows: true,
                ..SpecCapabilities::default()
            },
            ..Speculation::default()
        });

        let err = submit(&spec, 1.0, 0.1).expect_err("a spec graph cannot apply min_p");
        assert_eq!(
            err.to_string(),
            "execution path does not support a nonzero min_p on a speculative graph; \
             disable speculative decoding to use min_p"
        );
        assert_eq!(spec.next_id.load(Ordering::Relaxed), 1);
        submit(&spec, 0.0, 0.1).expect("argmax ignores min_p");
        submit(&spec, 1.0, 0.0).expect("a zero min_p is admitted");

        let plain = with(Speculation::default());
        submit(&plain, 1.0, 0.1).expect("the sampler applies min_p");

        let mut reasoning = spec;
        reasoning.settings.reasoning_token_ids = Some([100, 101]);
        let thinking = |thinking_temperature: f32| {
            reasoning.submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    sampling: SamplerOverrides {
                        temperature: Some(0.0),
                        thinking_temperature: Some(thinking_temperature),
                        min_p: Some(0.1),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
        };
        thinking(0.6).expect_err("a reasoning span samples, so min_p applies");
        thinking(0.0).expect("a greedy reasoning span ignores min_p");
    }

    #[test]
    fn spec_graph_admission_refuses_sampled_rows_on_greedy_exports() {
        {
            let mut engine = engine("modular/MiniMax-M3.1-preview-tp", true, false, false);
            engine.settings.sampler.temperature = 0.7;
            let err = engine
                .submit(Submission::text(&[7], 4, false))
                .expect_err("inherited sampling");
            assert!(matches!(err, EngineError::RequestNotSupported(ref feature)
                if feature.contains("sampled requests")));
            let err = engine
                .submit_polling(Submission {
                    tokens: &[7],
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        ignore_eos: false,
                        sampling: SamplerOverrides {
                            temperature: Some(0.7),
                            ..SamplerOverrides::default()
                        },
                        ..TextSubmit::default()
                    }),
                })
                .expect_err("explicit sampling");
            assert!(matches!(err, EngineError::RequestNotSupported(_)));
            assert_eq!(engine.next_id.load(Ordering::Relaxed), 1);
            engine
                .submit_polling(Submission {
                    tokens: &[7],
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        ignore_eos: false,
                        sampling: SamplerOverrides {
                            temperature: Some(0.0),
                            ..SamplerOverrides::default()
                        },
                        ..TextSubmit::default()
                    }),
                })
                .expect("greedy override is admitted");
        }
    }

    /// A positive thinking temperature samples inside the reasoning span, so a
    /// greedy graph refuses it where the model names its reasoning tokens. A
    /// zero thinking temperature stays greedy.
    #[test]
    fn spec_graph_admission_refuses_a_sampled_thinking_temperature() {
        let submit = |engine: &Engine, thinking_temperature: f32| {
            engine.submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    sampling: SamplerOverrides {
                        temperature: Some(0.0),
                        thinking_temperature: Some(thinking_temperature),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
        };
        let mut engine = engine("HuggingFaceTB/SmolLM-135M-Instruct", true, false, false);
        engine.settings.reasoning_token_ids = Some([100, 101]);
        let err = submit(&engine, 0.6).expect_err("a sampled reasoning span");
        assert!(matches!(err, EngineError::RequestNotSupported(ref feature)
            if feature.contains("sampled requests")));
        submit(&engine, 0.0).expect("a zero thinking temperature is greedy");
    }

    #[test]
    fn spec_graph_admission_refuses_unsupported_grammar() {
        {
            let engine = engine("modular/MiniMax-M3.1-preview-tp", true, true, false);
            let err = engine
                .submit(Submission {
                    tokens: &[7],
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        ignore_eos: false,
                        grammar: Some(GrammarSpec::default()),
                        ..TextSubmit::default()
                    }),
                })
                .expect_err("unqualified speculative grammar must be rejected");
            assert!(matches!(err, EngineError::RequestNotSupported(ref feature)
                if feature.contains("structured output")));
            assert_eq!(engine.next_id.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn m3_admission_accepts_supported_sampling_grammar_and_zero_penalties() {
        let engine = engine("modular/MiniMax-M3.1-preview-tp", true, true, true);
        engine
            .submit(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    ignore_eos: true,
                    grammar: Some(GrammarSpec::default()),
                    sampling: SamplerOverrides {
                        repetition_penalty: None,
                        temperature: Some(0.7),
                        top_k: Some(20),
                        top_p: Some(0.9),
                        min_p: None,
                        seed: Some(0),
                        presence_penalty: Some(0.0),
                        frequency_penalty: Some(0.0),
                        thinking_temperature: None,
                    },
                    ..TextSubmit::default()
                }),
            })
            .expect("per-row stochastic exports honor transported controls");
        engine
            .submit(Submission::text(&[7], 4, false))
            .expect("defaults are admitted");
    }

    #[test]
    fn spec_admission_preserves_plain_and_other_drafter_penalties() {
        // GLM-5.3-Flash's grammar rows ride its MTP spec graph, as its
        // export's bitmask acceptance declares.
        for (model, spec, bitmask, temperature, grammar) in [
            (
                "modular/MiniMax-M3.1-preview-tp",
                false,
                false,
                0.7,
                Some(GrammarSpec::default()),
            ),
            (
                engine_core::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
                true,
                true,
                0.7,
                Some(GrammarSpec::default()),
            ),
        ] {
            let engine = engine(model, spec, true, bitmask);
            engine
                .submit_polling(Submission {
                    tokens: &[7],
                    tracker: None,
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: 4,
                        ignore_eos: false,
                        grammar,
                        sampling: SamplerOverrides {
                            temperature: Some(temperature),
                            presence_penalty: Some(0.5),
                            frequency_penalty: Some(-0.5),
                            ..SamplerOverrides::default()
                        },
                        ..TextSubmit::default()
                    }),
                })
                .expect("only M3 speculative penalties gain a refusal");
        }
    }

    /// A checkpoint default penalty must not turn into a refusal of every
    /// request on a spec graph that cannot apply it. Only a penalty the
    /// request itself asks for is refused.
    #[test]
    fn a_checkpoint_penalty_default_is_not_a_spec_refusal() {
        let mut engine = engine("modular/MiniMax-M3.1-preview-tp", true, false, false);
        engine.settings.sampler.repetition_penalty = 1.05;
        engine
            .submit(Submission::text(&[7], 4, false))
            .expect("a default is not a request penalty");
        let err = engine
            .submit(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    ignore_eos: false,
                    sampling: SamplerOverrides {
                        repetition_penalty: Some(1.1),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
            .expect_err("a request penalty is refused on this graph");
        assert!(matches!(&err, EngineError::RequestNotSupported(feature)
            if feature.contains("repetition_penalty")));
    }

    /// Sources the sampler capabilities the way the integration does (the
    /// executor's own report, not a hand-set bit — `initialize` stores
    /// the executor's `facts()` in the engine) and drives the
    /// REAL `enqueue` gates: spec-only startup resolves
    /// `executable_load == SpecOnly`, so a stochastic export must admit a
    /// `temperature > 0` request, a greedy one must refuse it as a sampled
    /// request on this speculative graph, and a bitmask-false export must
    /// refuse grammar as "structured output". On the pre-fix code the
    /// stochastic case fails: the executor reported the `ArgmaxSampler`'s
    /// caps (`sampling_params` false), and every sampled request was rejected
    /// at the lib.rs sampler gate.
    #[test]
    fn spec_only_admission_uses_the_fused_graphs_reported_sampling() {
        let model = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
            .expect("registered M3 target layout");

        // The engine's snapshot is sourced the way `initialize` sources it
        // (`self.facts = exec.facts()`), from
        // the real spec-only executor resolved over the same config and MEF
        // sidecar -- never a hand-set bit. Pre-initialize is enough: the
        // spec-only branch reads the config's capability snapshot, not the
        // sampler `initialize` would build.
        let mut started = engine("modular/MiniMax-M3.1-preview-tp", true, true, true);
        let exec = engine_rt::Executor::new(started.config(), &model);
        let caps = engine_core::Executor::facts(&exec).sampler;
        assert_eq!(
            caps,
            SamplerCapabilities {
                sampling_params: true,
                grammar_masks: true,
                min_tokens_mask: false,
            }
        );
        started.facts.sampler = caps;
        // The same snapshot GetModelInfo advertises as `supports_grammar`:
        // a bitmask export must now report it truthfully from spec-only
        // startup, and the unmasked engine below must report it false.
        assert!(started.sampler_supports_grammar());

        // Admitted: the fused graph's stochastic export carries the
        // temperature to its per-row RNG slots.
        started
            .submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    ignore_eos: false,
                    sampling: SamplerOverrides {
                        temperature: Some(0.7),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
            .expect("stochastic spec-only export admits sampled request");
        assert_eq!(started.next_id.load(Ordering::Relaxed), 2);

        // A greedy export must keep refusing at the same gate: fused-graph
        // sampling depends on the export, not on the ArgmaxSampler.
        let mut greedy_engine = engine("modular/MiniMax-M3.1-preview-tp", true, false, true);
        let exec = engine_rt::Executor::new(greedy_engine.config(), &model);
        let caps = engine_core::Executor::facts(&exec).sampler;
        assert!(!caps.sampling_params);
        greedy_engine.facts.sampler = caps;
        let err = greedy_engine
            .submit_polling(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    ignore_eos: false,
                    sampling: SamplerOverrides {
                        temperature: Some(0.7),
                        ..SamplerOverrides::default()
                    },
                    ..TextSubmit::default()
                }),
            })
            .expect_err("greedy export must refuse sampled requests");
        assert!(matches!(&err, EngineError::RequestNotSupported(feature)
            if feature.contains("sampled requests on this speculative graph")
                && feature.contains("speculative.acceptance_mode stochastic")));
        assert_eq!(greedy_engine.next_id.load(Ordering::Relaxed), 1);

        // A bitmask-false export cannot mask grammar rows, so the executor
        // reports no grammar support and admission keeps refusing grammar.
        let mut unmasked_engine = engine("modular/MiniMax-M3.1-preview-tp", true, true, false);
        let exec = engine_rt::Executor::new(unmasked_engine.config(), &model);
        let caps = engine_core::Executor::facts(&exec).sampler;
        assert!(!caps.grammar_masks);
        unmasked_engine.facts.sampler = caps;
        assert!(!unmasked_engine.sampler_supports_grammar());
        let err = unmasked_engine
            .submit(Submission {
                tokens: &[7],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 4,
                    ignore_eos: false,
                    grammar: Some(GrammarSpec::default()),
                    ..TextSubmit::default()
                }),
            })
            .expect_err("unmasked export must refuse grammar");
        assert!(matches!(&err, EngineError::RequestNotSupported(feature)
            if feature.contains("structured output")));
        assert_eq!(unmasked_engine.next_id.load(Ordering::Relaxed), 1);
    }
}

#[cfg(test)]
mod overlap_tests {
    use engine_core::{Config, ContextStepMode, ModelParams, StepOverlap, test_util::FakeBridge};

    use super::Engine;

    const SPEC_OVERLAP: StepOverlap = StepOverlap::Spec {
        context_steps: ContextStepMode::Sync,
        mixed_batches: false,
        grammar_mask_gate: false,
    };

    fn engine() -> Engine {
        crate::test_engine_with(
            Config {
                overlap_enabled: true,
                ..Config::default()
            },
            ModelParams::default(),
            Box::new(FakeBridge::new()),
        )
    }

    #[test]
    fn an_overlap_request_without_helpers_stays_synchronous() {
        let mut engine = engine();
        assert!(!engine.overlap_active());

        engine.facts.step_overlap = StepOverlap::Plain {
            grammar_mask_gate: false,
        };
        assert!(engine.overlap_active());

        engine.settings.overlap = false;
        assert!(!engine.overlap_active());
    }

    #[test]
    fn dflash_overlap_admission_uses_the_loaded_executor_capability() {
        let mut engine = engine();
        engine.speculation.enabled = true;
        let config = &mut engine.legacy.as_mut().expect("a legacy boot").config;
        config.spec.enabled = true;
        config.spec.algorithm = engine_core::SpecAlgorithm::Dflash;
        engine.facts.step_overlap = StepOverlap::Plain {
            grammar_mask_gate: false,
        };
        assert_eq!(
            engine.config().validate_spec_overlap_capability(false),
            Err(engine_core::config::SpecCompatibilityError::DflashOverlapHelpersMissing),
        );
        assert!(!engine.overlap_active());
        engine.facts.step_overlap = SPEC_OVERLAP;
        assert_eq!(
            engine.config().validate_spec_overlap_capability(true),
            Ok(())
        );
        assert!(engine.overlap_active());
    }

    #[test]
    fn spec_overlap_requires_spec_helpers() {
        let mut engine = engine();
        engine.speculation.enabled = true;
        engine.facts.step_overlap = StepOverlap::Plain {
            grammar_mask_gate: false,
        };
        assert!(!engine.overlap_active());

        engine.facts.step_overlap = SPEC_OVERLAP;
        assert!(engine.overlap_active());

        engine.settings.overlap = false;
        assert!(!engine.overlap_active());
    }
}

#[cfg(test)]
mod resident_mef_tests {
    use std::panic::AssertUnwindSafe;

    use engine_core::Config;

    fn mef_with_test_mutation(tag: &str) -> String {
        use sha2::{Digest, Sha256};
        let dir = std::env::temp_dir().join(format!("mach-driver-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let mef = dir.join("model.mef");
        let content = format!("MEF-DRIVER-{tag}");
        std::fs::write(&mef, content.as_bytes()).expect("write mef");
        std::fs::write(
            mef.with_extension("input-spec.json"),
            format!(
                r#"{{"mef_sha256": "{:x}", "test_mutation": "accept_one_extra"}}"#,
                Sha256::digest(content.as_bytes())
            ),
        )
        .expect("write sidecar");
        mef.to_str().expect("utf8 temp path").to_owned()
    }

    /// Guards embedders that bypass CLI validation.
    #[test]
    fn initialize_aborts_before_bridge_on_a_test_only_mef() {
        let mef = mef_with_test_mutation("init-test-mutation");
        let temp_dir = std::path::Path::new(&mef)
            .parent()
            .expect("MEF has a parent")
            .to_owned();
        let config = Config {
            model_path: mef,
            ..Config::default()
        };
        let model = engine_core::ModelParams::default();

        let rt: Box<dyn engine_core::RuntimeBridge> =
            Box::new(engine_core::test_util::FakeBridge::new());

        let mut engine = crate::test_engine_with(config, model, rt);

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            engine.initialize(None, None);
        }));

        let error = result.expect_err("initialize must panic on a test-only MEF");
        let message = error.downcast_ref::<String>().map_or("", String::as_str);
        std::fs::remove_dir_all(temp_dir).expect("remove temp dir");
        assert!(
            message.contains("test-only export"),
            "panic must come from the resident-MEF check, got: {message}",
        );
    }
}

#[cfg(test)]
mod parts_dkv_tests {
    use super::parts_dkv_skip;

    /// An engine from parts skips its dKV tier exactly where the legacy
    /// boot's `Config::attached_dkv_endpoint` does, overlap or not.
    #[test]
    fn an_engine_from_parts_skips_dkv_where_the_legacy_boot_does() {
        for prefix_caching in [false, true] {
            for overlap in [false, true] {
                let config = engine_core::Config {
                    dkv_endpoint: Some("dkv:1".to_owned()),
                    enable_prefix_caching: prefix_caching,
                    overlap_enabled: overlap,
                    ..engine_core::Config::default()
                };
                assert_eq!(
                    parts_dkv_skip(prefix_caching),
                    config.attached_dkv_endpoint().err(),
                    "prefix caching {prefix_caching}, overlap {overlap}"
                );
            }
        }
    }
}

#[cfg(test)]
mod pipeline_dcp_tests {
    use std::sync::Arc;

    use engine_core::{
        Dcp, KVCacheConfig, LeafId,
        disagg::{DisaggConfig, DisaggRole},
    };
    use engine_disagg::{
        ConnectorSetup, GroupTransferLayout, LeafLayout, LoopbackFabric, LoopbackTransport,
        TransferLayout, pipeline::PipelineContract,
    };
    use engine_pp::manifest::PipelineManifest;

    use super::{pipeline::export, pipeline_connector};

    /// MiniMax-M3.1 cut into eight stages.
    fn manifest() -> PipelineManifest {
        engine_pp::testing::minimax_m3_manifest(&engine_pp::testing::M31_STAGE_LAYERS, 128)
    }

    /// The decoder's KV groups for `manifest`: the complete model's, each
    /// holding the layers every stage hands off of its leaf.
    fn decoder_groups(manifest: &PipelineManifest) -> Vec<KVCacheConfig> {
        let contract = PipelineContract::from_manifest(manifest).unwrap();
        let mut groups = export::complete_model(manifest).unwrap().kv_cache_configs;
        for (leaf, group) in groups.iter_mut().enumerate().take(contract.leaves.len()) {
            group.num_layers = contract.layers.iter().map(|stage| stage[leaf].len()).sum();
        }
        groups.to_vec()
    }

    /// A leaf layout over `devices` devices of `groups`, whose device page
    /// holds `page / dcp` positions; no byte of it is read.
    fn leaf(groups: &[KVCacheConfig], page: usize, dcp: usize, devices: usize) -> LeafLayout {
        let (rank_groups, rank_page) = export::rank_view(groups, page, dcp);
        let (mut kv_layout, windows) =
            export::class_layout_of(&rank_groups, rank_page, 1, &[16; 8]);
        let transfer = TransferLayout {
            groups: kv_layout
                .groups
                .iter()
                .enumerate()
                .map(|(g, group)| GroupTransferLayout {
                    page_bytes: group.bytes_per_page_per_device,
                    data_bytes: group.bytes_per_page_per_device,
                    tensor_bytes: 17 * group.bytes_per_page_per_device,
                    bases: (0..devices)
                        .map(|d| (1 + d) << 32 | (1 + g) << 24)
                        .collect(),
                })
                .collect(),
            arenas: Vec::new(),
        };
        for group in &mut kv_layout.groups {
            group.page_size = page;
        }
        kv_layout.n_devices = devices;
        let n = kv_layout.groups.len();
        LeafLayout {
            transfer,
            kv_layout,
            windows,
            leaves: (0..n).map(|l| LeafId(u16::try_from(l).unwrap())).collect(),
            rows: vec![false; n],
            scratch: vec![false; n],
        }
    }

    /// The pipeline connector's capabilities over `groups`, or why the boot
    /// refuses the decoder.
    fn connector(
        groups: &[KVCacheConfig],
        page: usize,
        dcp: (usize, usize),
        devices: usize,
    ) -> Result<engine_core::disagg::DisaggCapabilities, String> {
        let manifest = manifest();
        let leaf = leaf(groups, page, dcp.0, devices);
        // SAFETY: nothing is read.
        let transport: Arc<dyn engine_disagg::KvTransport> =
            Arc::new(unsafe { LoopbackTransport::new(LoopbackFabric::new(), devices) });
        let ordinary = ConnectorSetup {
            role: DisaggRole::Import,
            config: DisaggConfig::default(),
            model_id: "decoder".into(),
            kv_layout: leaf.kv_layout.clone(),
            windows: leaf.windows.clone(),
            transfer: leaf.transfer.clone(),
        };
        pipeline_connector(
            engine_disagg::pipeline::PipelineContract::from_manifest(&manifest)
                .expect("the test manifest"),
            manifest.dspark_draft.as_ref().map(|draft| draft.window),
            groups,
            page,
            dcp,
            ordinary,
            &leaf,
            &transport,
            None,
        )
        .map(|connector| connector.capabilities())
    }

    /// DCP8 with an interleave of 128, every group sharded by position: a
    /// 1024-token scheduler page of 128-row device pages.
    fn dcp8(groups: &[KVCacheConfig]) -> Vec<KVCacheConfig> {
        groups
            .iter()
            .map(|kv| KVCacheConfig {
                storage: kv.storage.with_dcp(Dcp::new(8, 128).expect("a DCP layout")),
                ..kv.clone()
            })
            .collect()
    }

    /// A DCP8 decoder of 128-token device pages advertises the hand-off
    /// digest the stages' coordinator does, and a TP1 decoder's, so the
    /// orchestrator pairs it with the pipeline unchanged.
    #[test]
    fn a_dcp8_decoder_advertises_the_coordinators_handoff_digest() {
        let manifest = manifest();
        let (layout, windows) =
            export::class_layout(&export::complete_model(&manifest).unwrap(), 1, &[]);
        let (_, coordinator) = export::handoff_digest(&manifest, layout, &windows).unwrap();

        let groups = decoder_groups(&manifest);
        let tp1 = connector(&groups, 128, (1, 1), 1).expect("a TP1 decoder");
        let dcp = connector(&dcp8(&groups), 1024, (8, 128), 8).expect("a DCP8 decoder");
        assert_eq!(tp1.compat_digest, coordinator);
        assert_eq!(dcp.compat_digest, coordinator);
        assert_eq!((dcp.dcp_size, dcp.dcp_interleave), (8, 128));
    }

    #[test]
    fn a_dcp_decoder_that_cannot_take_stage_pages_is_refused() {
        let groups = dcp8(&decoder_groups(&manifest()));
        // Interleave 1 stripes every device page across all eight ranks.
        let error = connector(&groups, 1024, (8, 1), 8).unwrap_err();
        assert!(error.contains("interleave"), "{error}");
        // A replica of four devices is not one rank per device.
        let error = connector(&groups, 1024, (8, 128), 4).unwrap_err();
        assert!(error.contains("one rank per device"), "{error}");
        // A group the decoder keeps whole cannot take a stage's page.
        let mut mixed = groups;
        mixed[1].storage = mixed[1].storage.with_dcp(Dcp::Off);
        let error = connector(&mixed, 1024, (8, 128), 8).unwrap_err();
        assert!(error.contains("share the decoder's DCP"), "{error}");
    }
}

#[cfg(test)]
mod startup_sampler_tests {
    use engine_core::{Config, ModelParams, SamplerConfig};

    use super::startup_validate;

    #[test]
    fn a_default_sampler_outside_its_bounds_fails_startup() {
        let model = ModelParams::default();
        startup_validate(&Config::default(), &model).expect("the default sampler is valid");
        let config = Config {
            sampler: SamplerConfig {
                temperature: -0.5,
                ..SamplerConfig::default()
            },
            ..Config::default()
        };
        let err = startup_validate(&config, &model).expect_err("negative temperature");
        assert!(err.contains("temperature"), "{err}");
    }
}

#[cfg(all(test, feature = "dkv"))]
#[allow(clippy::disallowed_methods, reason = "registry fixtures")]
mod tests {
    use super::{
        dkv_identity, dkv_load_guard, dkv_replica_control_plane, dkv_tenant_gpu_device_ids,
        test_engine_with,
    };

    /// The vision term: a boot whose encoder's recorded contract was revised
    /// must rekey the share, a text boot folds the `no-vision` marker —
    /// stably, and never aliasing a vision boot's share — and a vision
    /// export without a contract sidecar folds the unrecorded marker, like
    /// the target term does.
    #[test]
    fn the_dkv_identity_keys_the_vision_encoder() {
        use std::collections::BTreeMap;

        use engine_core::{CheckpointIdentity, Config};
        use engine_dkv::{DkvLeafKind, IdentityHashInput, KvConfigHashInput, LeafHashInput};

        let model = engine_core::test_models::windowed_full_hybrid();
        // A vision boot and a text boot over one layout: only the vision
        // term may differ. The digests stand in for what the encoder load
        // verified; `dkv_identity` never reads the vision MEF itself.
        let nothing = CheckpointIdentity::Unrecorded;
        let verified = |identity: &str| CheckpointIdentity::Verified {
            identity: identity.to_owned(),
            verified_shards: BTreeMap::new(),
        };
        let vision_boot = Config {
            vision_mef_path: "/mefs/vision.mef".to_owned(),
            ..Config::default()
        };
        let text_boot = Config::default();
        let id_of = |config: &Config, encoder: &CheckpointIdentity| {
            dkv_identity(config, &model, &nothing, encoder).expect("identity resolves")
        };

        let encoder_a = id_of(&vision_boot, &verified("e5ca7e1a"));
        let encoder_b = id_of(&vision_boot, &verified("b1a7e5ba"));
        assert_ne!(encoder_a, encoder_b, "a revised encoder must rekey");
        assert_eq!(
            encoder_a,
            id_of(&vision_boot, &verified("e5ca7e1a")),
            "the same encoder keys the same share"
        );
        assert_eq!(
            encoder_a.vision_checkpoint, "e5ca7e1a",
            "the term folds the verified contract's digest"
        );

        // A vision export with no contract sidecar folds the unrecorded
        // marker; it rekeys against a recorded export without refusing dKV.
        let unrecorded = id_of(&vision_boot, &nothing);
        assert_eq!(
            unrecorded.vision_checkpoint,
            IdentityHashInput::UNRECORDED_VISION,
            "a sidecar-less vision export folds the unrecorded marker"
        );
        assert_ne!(unrecorded, encoder_a);

        // A text boot folds the `no-vision` marker, deterministically, and
        // never aliases a vision boot's share.
        let text = id_of(&text_boot, &nothing);
        assert_eq!(text.vision_checkpoint, IdentityHashInput::NO_VISION);
        assert_eq!(
            text,
            id_of(&text_boot, &nothing),
            "vision-off boots are stable"
        );
        assert_ne!(text, encoder_a, "a vision boot never keys a text share");

        // A REFUSED encoder capture — its record disagrees with the bytes
        // the engine serves — keys nothing: the driver skips the tier.
        assert!(
            dkv_identity(
                &vision_boot,
                &model,
                &nothing,
                &CheckpointIdentity::Refused("the vision checkpoint moved".to_owned())
            )
            .is_none(),
            "a refused encoder capture skips the tier"
        );

        // End to end over the store hash: one layout, three encoder
        // identities — three shares.
        let layout = KvConfigHashInput {
            page_size: 128,
            tp_degree: 2,
            pipeline_layers: None,
            leaves: vec![LeafHashInput {
                leaf: 1,
                kind: DkvLeafKind::Full,
                window_tokens: 0,
                page_bytes: 1 << 20,
                ratio: 4,
                row_bytes: 2048,
                rows_per_page: 48,
                dtype: "bfloat16".to_owned(),
                replicated_across_tp: false,
            }],
            identity: None,
            dcp: None,
        };
        let hash_of = |identity: Option<IdentityHashInput>| {
            let mut layout = layout.clone();
            layout.identity = identity;
            engine_dkv::kv_config_hash(&layout)
        };
        let base = hash_of(Some(encoder_a));
        assert_ne!(base, hash_of(Some(encoder_b)), "a revised encoder rekeys");
        assert_ne!(
            base,
            hash_of(Some(unrecorded)),
            "an unrecorded export rekeys"
        );
        assert_ne!(base, hash_of(Some(text)), "a text boot rekeys");
    }

    /// The seam between the executor's retention and the identity fold: a
    /// capture dropped, moved above the encoder load, or compiled out by a
    /// broken `cfg` gate keys every vision boot to the unrecorded marker,
    /// and no test fails because each side still passes in isolation. The
    /// executor reports an identity only once its load ran, so this pins
    /// the capture's order too.
    #[test]
    fn initialize_stores_the_identity_the_encoder_load_verified() {
        use engine_core::{
            Config, ModelParams, SamplerCapabilities,
            ready_batch::{ExecutionResult, ReadyBatch},
            test_util::FakeBridge,
            traits::{Executor, RuntimeBridge},
        };

        struct LoadReportingExecutor {
            identity: Option<String>,
        }

        impl Executor for LoadReportingExecutor {
            fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

            fn load_vision_model(&mut self, _: &mut dyn RuntimeBridge) {
                self.identity = Some("5ca1ab1e".to_owned());
            }

            fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
                ExecutionResult {
                    batch,
                    ..Default::default()
                }
            }

            fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

            fn shutdown(&mut self) {}

            fn graph_captured_count(&self) -> usize {
                0
            }

            fn vision_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
                self.identity.as_deref().map_or(
                    engine_core::CheckpointIdentity::Unrecorded,
                    |identity| engine_core::CheckpointIdentity::Verified {
                        identity: identity.to_owned(),
                        verified_shards: std::collections::BTreeMap::new(),
                    },
                )
            }

            fn facts(&self) -> engine_core::ExecutorFacts {
                engine_core::ExecutorFacts {
                    sampler: SamplerCapabilities {
                        grammar_masks: true,
                        sampling_params: true,
                        min_tokens_mask: false,
                    },
                    ..engine_core::ExecutorFacts::default()
                }
            }
        }

        let config = Config {
            vision_mef_path: "/mefs/vision.mef".to_owned(),
            max_image_embedding_rows: 4096,
            ..Config::default()
        };
        // Boot refuses a vision MEF on a decoder that takes no image rows.
        let model = ModelParams {
            input_slots: engine_core::InputSlotMap {
                image_embeddings: 3,
                image_token_indices: 4,
                ..engine_core::InputSlotMap::default()
            },
            ..ModelParams::default()
        };
        let mut engine = test_engine_with(config, model, Box::new(FakeBridge::new()));
        engine.initialize(
            Some(Box::new(LoadReportingExecutor { identity: None })),
            None,
        );

        assert_eq!(
            engine.vision_checkpoint_identity,
            engine_core::CheckpointIdentity::Verified {
                identity: "5ca1ab1e".to_owned(),
                verified_shards: std::collections::BTreeMap::new(),
            },
            "initialize must store the identity the executor's load reported",
        );
        let identity = dkv_identity(
            engine.config(),
            engine.model(),
            &engine.target_checkpoint_identity,
            &engine.vision_checkpoint_identity,
        )
        .expect("an unrefused capture keys an identity");
        assert_eq!(
            identity.vision_checkpoint, "5ca1ab1e",
            "the stored identity is what the fold keys on",
        );
        assert_ne!(
            identity.vision_checkpoint,
            engine_dkv::IdentityHashInput::UNRECORDED_VISION,
            "a dropped capture would silently key every vision boot to the \
             unrecorded marker",
        );
    }

    /// The `0 == keep the default` sentinel: an operator passing 0 expecting
    /// "no bound" must not get a 0 ms budget, which degrades every round.
    #[test]
    fn a_zero_load_timeout_keeps_the_default_budget() {
        let default = engine_dkv::DkvLoadGuard::default();
        let timeout = |ms| engine_core::DkvLoadBounds {
            timeout_ms: ms,
            ..Default::default()
        };
        assert_eq!(dkv_load_guard(timeout(None)), default);
        assert_eq!(dkv_load_guard(timeout(Some(0))), default);
        assert_eq!(
            dkv_load_guard(timeout(Some(50))).timeout,
            std::time::Duration::from_millis(50)
        );
    }

    /// The breaker's flags replace its defaults one by one; a 0 cooldown is
    /// honored, not read as unset.
    #[test]
    fn the_breaker_flags_set_the_guard_and_unset_ones_keep_the_defaults() {
        let default = engine_dkv::DkvLoadGuard::default();
        let guard = dkv_load_guard(engine_core::DkvLoadBounds {
            timeout_ms: Some(1_000),
            breaker_cooldown_ms: Some(1_500),
            breaker_failure_threshold: Some(5),
        });
        assert_eq!(
            guard,
            engine_dkv::DkvLoadGuard {
                timeout: std::time::Duration::from_millis(1_000),
                failure_threshold: 5,
                cooldown: std::time::Duration::from_millis(1_500),
                retry_shed_presence: false,
            }
        );
        let cooldown_only = dkv_load_guard(engine_core::DkvLoadBounds {
            breaker_cooldown_ms: Some(0),
            ..Default::default()
        });
        assert_eq!(cooldown_only.cooldown, std::time::Duration::ZERO);
        assert_eq!(
            (cooldown_only.timeout, cooldown_only.failure_threshold),
            (default.timeout, default.failure_threshold)
        );
        let threshold_only = dkv_load_guard(engine_core::DkvLoadBounds {
            breaker_failure_threshold: Some(1),
            ..Default::default()
        });
        assert_eq!(threshold_only.failure_threshold, 1);
        assert_eq!(
            (threshold_only.timeout, threshold_only.cooldown),
            (default.timeout, default.cooldown)
        );
    }

    #[test]
    fn dp2_control_planes_share_all_gpu_ids_with_replica_local_shards() {
        let config = engine_core::Config {
            device_ordinals: vec![7, 5, 3, 1, 6, 4, 2, 0],
            ..Default::default()
        };
        let all = config.effective_device_ordinals();
        let tenant = dkv_tenant_gpu_device_ids(&all, &[0..4, 4..8], &[4, 4]);
        for ordinals in config.device_ordinals.chunks(4) {
            let streams = ordinals
                .iter()
                .map(|&ordinal| (ordinal as u64, 100 + ordinal as u64))
                .collect();
            let control_plane = dkv_replica_control_plane(
                "http://localhost:50051",
                "test-tenant".into(),
                streams,
                ordinals.len(),
                tenant.clone(),
                false,
            );
            assert_eq!(
                control_plane.tenant_gpu_device_ids,
                [7, 5, 3, 1, 6, 4, 2, 0]
            );
            assert_eq!(control_plane.tenant_gpu_count, 8);
            assert_eq!(control_plane.tp_degree, 4);
            assert_eq!(control_plane.compute_streams.len(), 4);
            for &ordinal in ordinals {
                assert_eq!(
                    control_plane.compute_streams[&(ordinal as u64)],
                    100 + ordinal as u64,
                );
            }
        }
    }

    /// Every DP replica's control plane carries the striping flag the engine
    /// was configured with, so each replica's connector advertises one bit.
    #[test]
    fn the_striping_flag_reaches_every_dp_replicas_control_plane() {
        let tenant: Vec<u64> = vec![0, 1, 2, 3];
        for striping in [true, false] {
            for ordinal in 0..4_u64 {
                let control_plane = dkv_replica_control_plane(
                    "ipc:///tmp/dkv.sock",
                    "test-tenant".into(),
                    std::collections::HashMap::from([(ordinal, 100)]),
                    1,
                    tenant.clone(),
                    striping,
                );
                assert_eq!(control_plane.tenant_gpu_count, 4);
                assert_eq!(
                    control_plane.sequence_major_striping, striping,
                    "replica {ordinal}"
                );
            }
        }
    }

    /// The tenant's store GPUs are the devices that hold a store shard: every
    /// device without DCP or at DCP = TP (TP8 x DCP8, and DP2 x TP4 x DCP4,
    /// whose groups are its replicas), only the first group under a DCP
    /// group smaller than TP (TP8 x DCP4: four, TP8 x DCP2: two). A mirror
    /// would size a store region no block lands in.
    #[test]
    fn dkv_tenant_gpus_are_the_store_shards_of_every_replica() {
        let ordinals: Vec<usize> = vec![7, 5, 3, 1, 6, 4, 2, 0];
        let replica = 0..8;
        let tp8 = std::slice::from_ref(&replica);
        let shards = |devices: usize, dcp: usize| {
            engine_dkv::fabric_glue::store_shards(devices, dcp).expect("tiles")
        };
        // TP8, TP8 x DCP8
        for dcp in [1, 8] {
            assert_eq!(
                dkv_tenant_gpu_device_ids(&ordinals, tp8, &[shards(8, dcp)]),
                [7, 5, 3, 1, 6, 4, 2, 0]
            );
        }
        // TP8 x DCP4 / DCP2: the first group only
        assert_eq!(
            dkv_tenant_gpu_device_ids(&ordinals, tp8, &[shards(8, 4)]),
            [7, 5, 3, 1]
        );
        assert_eq!(
            dkv_tenant_gpu_device_ids(&ordinals, tp8, &[shards(8, 2)]),
            [7, 5]
        );
        // DP2 x TP4 x DCP4: each replica is one group
        assert_eq!(
            dkv_tenant_gpu_device_ids(&ordinals, &[0..4, 4..8], &[shards(4, 4), shards(4, 4)]),
            [7, 5, 3, 1, 6, 4, 2, 0]
        );
        assert!(engine_dkv::fabric_glue::store_shards(8, 3).is_err());
    }
}
