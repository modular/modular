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

// Casts to u64/f64/usize feed memory logs and metrics, where the precision loss
// and truncation are irrelevant. Timing helpers bind `_t`, and the boot's
// assembly is long by nature.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::used_underscore_binding,
    clippy::too_many_lines
)]

pub mod artifact;
mod engine_loop;
pub use engine_loop::{EngineLoop, Turn};
pub mod memory_probe;
pub mod pipeline;
mod step_log;
pub mod unified_boot;

/// The geometry the unified KV pool settled on, for result files and logs.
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
    AsyncTokenStream, DiffusionJob, DiffusionRequestError, EngineError, GeneratedImage, Request,
    RequestId, RuntimeBridge, SamplerConfig, SamplerOverrides, SpecMetricsSnapshot, Submission,
    SubmitKind, TextSubmit, config::Speculation, phase::Phase, scope,
};
use engine_sched::{DefaultSchedulingPolicy, RequestManager, Scheduler, SchedulerConfig};
use smallvec::SmallVec;
use tokio::sync::Notify;
use tracing::{error, info, warn};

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
    /// Whether the loop overlaps steps. Set only where the executor runs
    /// every step on its overlap chain: a boot that cannot refuses instead.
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
    /// The diffusion bundle the engine serves, whose bounds admission
    /// checks; `None` on a token engine.
    pub diffusion: Option<engine_core::diffusion::DiffusionParams>,
    /// The deployment's text watermark; `None` watermarks nothing.
    pub watermark: Option<engine_core::WatermarkProfile>,
}

/// What [`Engine::from_parts`] takes: everything a boot built and warmed.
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
    /// The dKV tier to attach to `kv`, if any. Best effort: a tier that cannot come up is logged and the engine serves
    /// without it.
    pub dkv: Option<DkvParts>,
}

impl EngineParts {
    /// The parts of an engine serving the diffusion bundle `params`: one
    /// request per step on a sequential FIFO schedule over a cache with no
    /// KV leaves. `rt` is open on the bundle's devices and `executor` loaded
    /// on it.
    ///
    /// # Errors
    /// A bundle its own checks refuse, or an executor that exposes no
    /// diffusion output store.
    pub fn diffusion(
        params: engine_core::diffusion::DiffusionParams,
        rt: Box<dyn RuntimeBridge>,
        executor: Box<dyn engine_core::Executor>,
    ) -> Result<Self, String> {
        params.validate()?;
        let facts = executor.facts();
        if facts.diffusion_outputs.is_none() && facts.audio_video_outputs.is_none() {
            return Err(
                "diffusion serving requires an executor that exposes a diffusion \
                 output store; without one no finished image or clip could ever be collected"
                    .to_owned(),
            );
        }
        let device_ordinals = params.device_ordinals();
        let max_seq_len = params.max_seq_len();
        let vocab_size = params.manifest.geometry.vocab_size as usize;
        let layout = engine_core::pipeline_artifact::KVCacheLayout {
            page_size: 128,
            caches: Vec::new(),
        };
        let bounds = engine_kv::LayoutBounds {
            n_devices: device_ordinals.len().max(1),
            data_parallel_degree: 1,
            max_seq_len,
            max_batch_size: 1,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let kv = Arc::new(
            engine_kv::UnifiedKvCache::from_layout(&layout, &bounds, 0, rt.gpu_sm_count())
                .map_err(|e| e.to_string())?,
        );
        info!("no KV leaves: the model stores no KV, so no pool is sized");
        // Sequential FIFO: a denoise request's prompt prefills whole and its
        // steps never share a batch.
        let policy = DefaultSchedulingPolicy::new(engine_sched::DefaultSchedulingConfig {
            enable_chunked_prefill: false,
            enable_in_flight_batching: false,
            ring_prefill_width: 0,
            ..engine_sched::DefaultSchedulingConfig::default()
        });
        let scheduler = Scheduler::serving(
            SchedulerConfig {
                max_batch_size: 1,
                max_seq_len,
                max_batch_total_tokens: None,
                max_image_embedding_rows: 0,
                encoder_pulls_required: false,
                enable_prefix_caching: false,
                prefix_replay_window: None,
                dp_prefill_max_hold_us: 0,
                dp_prefill_balance_threshold:
                    engine_core::config::DEFAULT_DP_PREFILL_BALANCE_THRESHOLD,
                decode_priority_kv_pct: engine_core::config::DEFAULT_DECODE_PRIORITY_KV_PCT,
                grammar_park_timeout_secs: 30,
                decode_stall_timeout_secs: 300,
                disagg: engine_core::disagg::DisaggConfig::default(),
                speculation: Speculation::default(),
                decode_verify_widths: None,
                adaptive_verify_widths: None,
                adaptive_verify_min_batch_size: 1,
                data_parallel_degree: 1,
                block_diffusion: None,
            },
            Arc::clone(&kv),
            engine_sched::Grammar::none(),
            engine_sched::Decoder {
                position_ids: false,
                lookback: false,
                successor_replay: false,
                sampleable_vocab: vocab_size,
            },
            Some(policy),
            Arc::new(engine_sched::SystemClock),
        );
        let settings = EngineSettings {
            max_batch_size: 1,
            max_seq_len,
            max_queue_size: 0,
            sampler: SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap: false,
            ep_idle_step: false,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
            diffusion: Some(params),
            watermark: None,
        };
        Ok(Self {
            settings,
            rt,
            executor,
            scheduler,
            kv,
            eos_token_ids: SmallVec::new(),
            vocab_size,
            speculation: Speculation::default(),
            device_ordinals,
            host_tier: None,
            transfer: None,
            dkv: None,
        })
    }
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
}

/// What a P/D hand-off is keyed on, which either boot fills from its own
/// records. Two legs pair only when their compat digests agree, and the
/// digest folds in the model id, the KV layout these shape and its windows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferFacts {
    /// The served model's id, folded into the compatibility digest.
    pub model_id: String,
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
    /// On a pipeline decoder, reload what it did not save from its stages'
    /// shares (`--dkv-stage-shares`).
    pub stage_shares: bool,
}

/// Whether a decoder's dKV tier reads its pipeline stages' shares, as far as
/// its boot can tell before the tier comes up.
#[cfg(feature = "dkv")]
#[derive(Clone, Debug, PartialEq, Eq)]
enum StageGatherAsk {
    /// `--dkv-stage-shares` is not set.
    Off,
    /// Set, but this decoder cannot gather; the reason is logged.
    Refused(String),
    /// Set on a decoder of a pipeline artifact's stages, whose groups are
    /// the leaves in order.
    Eligible,
}

#[cfg(feature = "dkv")]
impl StageGatherAsk {
    /// The ask of a decoder with `stage_shares` set or not, importing a
    /// pipeline artifact's stages or not. The decoder learns each
    /// hand-off's split, and so its stages' slices, from the hand-off.
    fn new(stage_shares: bool, pipeline_import: bool) -> Self {
        if !stage_shares {
            Self::Off
        } else if pipeline_import {
            Self::Eligible
        } else {
            Self::Refused("the decoder imports no pipeline, so no stage names a share".to_owned())
        }
    }
}

/// What a dKV tier on an engine from parts is keyed on beside its KV layout:
/// the store hash folds both, so two engines share blocks only when they
/// computed them from the same model, checkpoint and engine build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DkvParts {
    pub settings: DkvSettings,
    pub model_id: String,
    /// A digest of what computed the blocks that the layout does not say:
    /// the engine build, the checkpoint revisions, the MAX build, the export
    /// settings and the KV cache records (`PipelineArtifact::kv_share_digest`),
    /// or the export digest of an engine whose image names no commit or an
    /// export that names no checkpoint. Folded as the target term. It names
    /// no graph, so expert parallel nodes, whose graphs hold different
    /// experts, share blocks.
    pub kv_share_digest: String,
    /// Whether the engine encodes images, whose embeddings fill the
    /// image-token pages media prefix caching shares.
    pub images: bool,
}

/// The connector a decoder whose KV groups are `configs`, over
/// `page_size`-token pages, imports a pipeline artifact's stages' hand-offs
/// through, which carry their split: complete engines' handles go through
/// `ordinary`. Each stage hands off one device's layout. The decoder is
/// TP1 or uses `dcp` with `(size, interleave)` such that each rank owns
/// whole stage pages. Rank `r`'s logical page `k` reads stage page
/// `k * size + r`. Every one of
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
) -> Result<Arc<engine_disagg::pipeline::PipelineImportConnector>, String> {
    let rows =
        pipeline::export::ring_groups(configs) + pipeline::export::row_class_groups(leaf).len();
    let (setup, ranks) = pipeline_import_setup(&ordinary, configs, page_size, dcp, leaf, rows)?;
    Ok(Arc::new(
        engine_disagg::pipeline::PipelineImportConnector::new(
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
/// pages into, every group of which the stages hand off (the last `rows`
/// per-request rows), and the decoder's ranks.
fn pipeline_import_setup(
    ordinary: &engine_disagg::ConnectorSetup,
    configs: &[engine_core::KVCacheConfig],
    page_size: usize,
    dcp: (usize, usize),
    leaf: &engine_disagg::LeafLayout,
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
            "pipeline imports require a TP1 or a page-aligned DCP decoder".into()
        });
    }
    // A group of another DCP degree holds other rows per device page, so a
    // stage's page would not land on one rank's.
    if configs
        .iter()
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

/// Top-level driver. Owns every engine subsystem and exposes the
/// public API.
///
/// Lifecycle: [`from_parts`](Self::from_parts) → either
/// [`step`](Self::step) (one iteration on the caller's thread) or
/// [`run`](Self::run) (the loop thread) → [`shutdown`](Self::shutdown).
#[allow(clippy::struct_excessive_bools)] // independent capability and mode flags
pub struct Engine {
    /// What the request path and the loop read.
    settings: EngineSettings,
    /// The ids every token request stops on, from the tokenizer side.
    eos_token_ids: SmallVec<[i64; 4]>,
    /// Width of the decoder's logits, the bound on a request's token ids.
    vocab_size: usize,
    /// The speculative settings the boot resolved, which bound what a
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

    // The unified KV cache the boot built and handed in.
    unified_kv: Option<Arc<engine_kv::UnifiedKvCache>>,
    /// The KV tier attached to the unified cache: dKV's connector tier, or the
    /// in-process host/disk tier.
    kv_tier: Option<Arc<engine_kv::LeafTier>>,
    /// The single-device dKV share a pipeline's stages could read, kept from
    /// the tier's bring-up until a pipeline import supplies its hand-off
    /// digest and logs it (`--dkv-decoder-share`).
    #[cfg(feature = "dkv")]
    decoder_share: Option<pipeline::stage_tier::DecoderShare>,
    /// With `--dkv-stage-shares` on a pipeline decoder: how it brings up
    /// readers of its stages' shares once a hand-off names them.
    #[cfg(feature = "dkv")]
    stage_gather: Option<Arc<pipeline::stage_gather::StageGather>>,
    /// The host tier's pinned staging, dropped after the tier.
    host_tier_region: Mutex<Option<engine_core::HostRegionToken>>,
    /// The host tier's disk directory, deleted after the tier.
    host_tier_offload_dir: Mutex<Option<engine_host_tier::OffloadDir>>,

    // Executor stays accessible after `run()` so engine accessors
    // (e.g. `spec_metrics_snapshot`) can query it and `shutdown()` can
    // release sub-components. The loop thread holds an `Arc` clone.
    executor: Arc<Mutex<Option<Box<dyn engine_core::Executor>>>>,
    // Scheduler is consumed by `run()` (moved into the loop thread) so
    // it's `Option`. Re-instated to `None` after `shutdown`.
    scheduler: Option<Scheduler>,

    /// What the adopted executor serves. Read once at adoption: the request
    /// path and the loop read it without the executor lock, which a forward
    /// holds for its whole duration.
    facts: engine_core::ExecutorFacts,

    // Submit-side shared state. Cloned from the scheduler at boot so submit
    // works without going through the loop.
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
    /// The ordinal of each device the engine runs on, in device-index order.
    ordinals: Vec<usize>,
    /// How long shutdown waits on exports and reads.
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

impl Engine {
    /// An engine over `parts`, ready to [`run`](Self::run): the boot built,
    /// allocated and warmed each part itself.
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
            Arc::new(Mutex::new(rt)),
        );
        engine.ordinals.clone_from(&device_ordinals);
        engine.disagg_shutdown_drain = disagg.shutdown_drain;
        #[cfg(feature = "dkv")]
        let prefix_caching = scheduler.config().enable_prefix_caching;
        engine.speculation = speculation;
        engine.unified_kv = Some(kv.clone());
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
            let gather = StageGatherAsk::new(dkv.settings.stage_shares, disagg.pipeline_import);
            engine.bring_up_dkv_from_parts(&kv, dkv, prefix_caching, &gather);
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

    /// The single struct-literal site every constructor funnels through.
    fn base(
        settings: EngineSettings,
        eos_token_ids: SmallVec<[i64; 4]>,
        vocab_size: usize,
        rt: Arc<Mutex<Box<dyn RuntimeBridge>>>,
    ) -> Self {
        // The shim behind engine_core::nvtx is runtime-gated, so opt in
        // unconditionally (a no-op when the shim or vendor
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
            eos_token_ids,
            vocab_size,
            speculation: Speculation::default(),
            state: AtomicU8::new(EngineState::Uninitialized as u8),
            running: Arc::new(AtomicBool::new(false)),
            next_id: AtomicU64::new(1),
            rt,
            unified_kv: None,
            kv_tier: None,
            #[cfg(feature = "dkv")]
            decoder_share: None,
            #[cfg(feature = "dkv")]
            stage_gather: None,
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
            media_transport: None,
            ordinals: Vec::new(),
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

    /// The transport a disaggregated encoder's rows are read through. The
    /// P/D role's when one came up, even on a fabric of its own, so encoder
    /// reads add no agents and no post workers; otherwise a read-only
    /// transport on the process's shared fabric, built on first ask, one
    /// agent per device, when neither P/D nor dKV built that fabric. Let go
    /// of it before [`shutdown`](Self::shutdown), which drops it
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
            .ordinals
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
    /// artifact's sampler scores labels, and no speculation or hand-off role
    /// routes the prompt elsewhere.
    #[must_use]
    pub fn supports_label_scoring(&self) -> bool {
        self.facts.label_scoring
            && !self.speculation.enabled
            && self.transfer_capabilities().is_none()
    }

    /// The watermark profile this engine applies; `None` when it watermarks
    /// nothing, as an export-only engine does.
    #[must_use]
    pub fn watermark_profile(&self) -> Option<engine_core::WatermarkProfileId> {
        self.settings
            .watermark
            .as_ref()
            .map(engine_core::WatermarkProfile::id)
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

    fn transfer_capabilities(&self) -> Option<engine_core::disagg::DisaggCapabilities> {
        self.unified_kv
            .as_ref()
            .and_then(|cache| engine_kv::UnifiedKvCache::transfer_capabilities(cache.as_ref()))
            .map(|mut caps| {
                caps.media = self.media_handoff();
                caps
            })
    }

    /// Attaches `transfer` as the KV cache's transfer connector, as a
    /// disaggregation role attaches its own: an offline harness lands the KV
    /// imports it fakes through it. Returns whether the engine has a unified
    /// cache to attach to. It replaces no connector: an engine that already
    /// has one, such as a disaggregation role's, is a caller bug.
    pub fn attach_kv_transfer(&self, transfer: Arc<dyn engine_kv::KvTransferConnector>) -> bool {
        debug_assert!(
            self.transfer_capabilities().is_none(),
            "attach_kv_transfer: a transfer connector is already attached"
        );
        self.unified_kv
            .as_ref()
            .map(|cache| cache.attach_transfer(transfer))
            .is_some()
    }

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
            && cache.transfer_capabilities().is_some()
        {
            let deadline = Instant::now() + self.disagg_shutdown_drain;
            // Leaked reads are not pending, so an idle engine parks over
            // them, but a NIC may still write their pages.
            let outstanding = || cache.transfers_pending() || cache.transfers_settling();
            while outstanding() && Instant::now() < deadline {
                // An import that loads part of its prefix from the tier
                // stays pending until that load settled too, and only the
                // tier's poll settles it.
                let _ = cache.poll();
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
        }
    }

    /// Takes `exec` and the capabilities the request path and the loop read
    /// without its lock.
    fn adopt_executor(&mut self, exec: Box<dyn engine_core::Executor>) {
        self.facts = exec.facts();
        *self.executor.lock().expect("executor mutex poisoned") = Some(exec);
    }

    /// Hands `sched` what it takes from the adopted executor, and keeps its
    /// request manager for the request path.
    fn wire_scheduler(&mut self, sched: &mut Scheduler) {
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
        // Wake the run loop when an off-thread grammar compile finishes, so a
        // request parked only on compilation is reconsidered without waiting
        // for the next submit.
        let wake = Arc::clone(&self.loop_wake);
        sched.wire_executor(engine_sched::ExecutorWiring {
            // Admission pins the executor's vision cache entries per request
            // while the executor encodes into them.
            vision_cache: self.facts.vision_cache.clone(),
            device_images: self.facts.device_images.is_some(),
            captured_verify_costs: self.facts.captured_verify_costs.clone(),
            grammar_compile_wake: Some(Arc::new(move || wake.notify_one())),
        });
        self.request_mgr = Some(sched.request_manager());
        // Do NOT set overlap-active here — it is loop-specific and set at the
        // start of the loop by `run`. The scheduler defaults to
        // inactive, which is correct for `step()` and any loop that runs
        // synchronous `execute()`.
    }

    /// Every device's total and free memory, as the runtime reports it,
    /// unchecked: a fake runtime reports zeros.
    fn raw_device_memory(&self) -> Vec<engine_core::kv_sizing::DeviceMemory> {
        let n_devices = self.ordinals.len().max(1);
        let rt = self.rt.lock().expect("rt mutex poisoned");
        (0..n_devices)
            .map(|i| engine_core::kv_sizing::DeviceMemory {
                free_bytes: rt.free_gpu_memory_bytes_on(i),
                total_bytes: rt.total_gpu_memory_bytes_on(i),
            })
            .collect()
    }

    /// Establish the dKV tier over the cache of an engine built from parts,
    /// keyed on what the boot that built them says computed its blocks.
    /// Best effort: a tier that cannot come up is logged and skipped.
    #[cfg(feature = "dkv")]
    fn bring_up_dkv_from_parts(
        &mut self,
        cache: &Arc<engine_kv::UnifiedKvCache>,
        parts: &DkvParts,
        prefix_caching: bool,
        gather: &StageGatherAsk,
    ) {
        if !prefix_caching {
            warn!(
                "dKV endpoint configured but prefix caching is disabled; skipping dKV \
                 (the connector keys on the prefix hash chain)"
            );
            record_dkv_tier_bring_up(engine_telemetry::metrics::DkvTierOutcome::Refused(
                engine_telemetry::metrics::DkvTierRefusal::PrefixCachingOff,
            ));
            return;
        }
        // `DkvParts` carries no decode context parallelism, so the tier keys as
        // DCP 1. The live cache still supplies the exact padded block sizes for
        // the page choice.
        if let Err(e) = self.attach_dkv(
            cache,
            &parts.settings,
            &engine_dkv::fabric_glue::artifact_identity(
                &parts.model_id,
                &parts.kv_share_digest,
                parts.images,
            ),
            (1, 1),
            gather,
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
        gather: &StageGatherAsk,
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
        let ordinals = self.ordinals.clone();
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
        let mask = engine_dkv::fabric_glue::cacheable_mask(&layout);
        cache.set_peer_writeback(settings.offload_peer_loads);
        let stage_gather = Self::gathers_stage_shares(gather, &shards, mirrored)
            .then(|| {
                let store = engine_dkv::GatherStore::default();
                let readers = Arc::new(pipeline::stage_gather::DkvStageReaders::new(
                    replicas.clone(),
                    &layout,
                    cache.plan().leaves.len(),
                    Arc::clone(&fabric),
                ));
                match pipeline::stage_gather::StageGather::start(
                    store.clone(),
                    readers,
                    pipeline::stage_gather::Backoff::default(),
                ) {
                    Ok(stage_gather) => Some((store, stage_gather)),
                    Err(error) => {
                        warn!(%error, "--dkv-stage-shares has no effect");
                        None
                    }
                }
            })
            .flatten();
        let (holds_recurrent, deferred, watch_deferred) =
            if let Some((gather, stage_gather)) = stage_gather {
                let (tier, attached) = attach_leaf_tier(
                    cache,
                    engine_dkv::ChainedStore::new(store, gather),
                    mask,
                    engine_dkv::ChainedStore::own,
                );
                self.kv_tier = Some(tier);
                self.stage_gather = Some(stage_gather);
                attached
            } else {
                let (tier, attached) = attach_leaf_tier(cache, store, mask, |store| store);
                self.kv_tier = Some(tier);
                attached
            };
        if let Some(page) = page_manager_page_bytes {
            engine_dkv::fabric_glue::log_page_manager_page_choice(&layout, page);
        }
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
            for &replica in &deferred {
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
            watch_deferred();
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
                    .map(pipeline::stage_tier::DecoderGroup::from)
                    .collect(),
                handoff_digest: String::new(),
            });
        }
        Ok(())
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
        let chunks = engine_host_tier::staging_chunks(geometry, &placed.bases, placed.chunk_bytes);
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
                encrypt: tier.disk_encryption,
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
        self.kv_tier = Some(leaf_tier);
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

    /// Where each device's KV leaves sit in its arena, for a transfer.
    fn disagg_leaf(&self, cache: &engine_kv::UnifiedKvCache) -> engine_disagg::LeafLayout {
        let layout = cache.fabric_layout();
        let n_devices = self.ordinals.len().max(1);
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
        cache.attach_transfer(connector);
    }

    /// Attaches `role` over `cache`, keyed on the artifact's `transfer`
    /// records. A role that cannot attach is an
    /// error: the boot asked for it by name and has no warn-and-off contract
    /// to keep.
    fn attach_disagg_from_parts(
        &mut self,
        cache: &engine_kv::UnifiedKvCache,
        role: engine_core::disagg::DisaggRole,
        config: engine_core::disagg::DisaggConfig,
        transfer: Option<&TransferParts>,
    ) -> Result<(), String> {
        let transfer =
            transfer.ok_or("the boot passed no transfer identity to key the hand-off on")?;
        // The artifact's page size keys the hand-off and the cache cuts its
        // exports at its own, so a mismatch would hand off pages the other
        // leg reads at another size.
        let fabric_page = cache.fabric_layout().page_size as usize;
        if transfer.page_size != fabric_page {
            return Err(format!(
                "the artifact's page size {} is not the KV fabric's {fabric_page}",
                transfer.page_size
            ));
        }
        let cache_devices = cache.replica_devices(0).len() * cache.replicas();
        let ordinals = self.ordinals.len();
        if ordinals != cache_devices {
            return Err(format!(
                "{ordinals} device ordinals for a KV cache over {cache_devices} devices"
            ));
        }
        let leaf = self.disagg_leaf(cache);
        let transport = self.build_nixl_transport(&leaf.transfer)?;
        let facts = TransferFacts {
            model_id: transfer.model_id.clone(),
            dcp: transfer.dcp,
        };
        let decode = || {
            transfer.pipeline.as_ref().ok_or(
                "a pipeline import was asked for, but the boot passed no decoder records to \
                 check against it",
            )
        };
        let connector = if config.pipeline_import {
            let decode = decode()?;
            let ordinary = connector_setup(role, config.clone(), &facts, &leaf);
            let connector = carried_pipeline_connector(
                &decode.groups,
                transfer.page_size,
                transfer.dcp,
                ordinary,
                &leaf,
                &transport,
            )?;
            #[cfg(feature = "dkv")]
            self.listen_for_stage_shares(&connector);
            Some(connector as Arc<dyn engine_kv::KvTransferConnector>)
        } else {
            None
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

    /// Whether this decoder's tier reloads its pipeline stages' pages from
    /// their shares (`--dkv-stage-shares`), logging why not when the flag is
    /// set. A stage's reader fills one device's pages, so a decoder whose
    /// store spans devices, or mirrors a DCP group, keeps its own share only.
    #[cfg(feature = "dkv")]
    fn gathers_stage_shares(gather: &StageGatherAsk, shards: &[usize], mirrored: bool) -> bool {
        let refusal = match gather {
            StageGatherAsk::Off => return false,
            StageGatherAsk::Refused(refusal) => refusal.as_str(),
            StageGatherAsk::Eligible if mirrored || shards.iter().any(|&shards| shards != 1) => {
                "a stage's reader fills one device's pages"
            }
            StageGatherAsk::Eligible => return true,
        };
        warn!("--dkv-stage-shares has no effect: {refusal}");
        false
    }

    /// Has `connector` tell the decoder each set of stage shares a hand-off
    /// names, so it reads them past its own share.
    #[cfg(feature = "dkv")]
    fn listen_for_stage_shares(
        &self,
        connector: &engine_disagg::pipeline::PipelineImportConnector,
    ) {
        if let Some(gather) = &self.stage_gather {
            connector.on_stage_shares(gather.listener());
            info!("the decoder reads its pipeline stages' dKV shares once a hand-off names them");
        }
    }

    /// Log the dKV share a pipeline's stages read with
    /// `--dkv-decoder-share`, keyed by the hand-off digest the pipeline
    /// checks the share by. The value is one string, so a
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
    pub fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        self.enqueue(request)
    }

    /// Submission body for [`Self::submit`]: checks the request against what
    /// this replica serves, builds and enqueues it, wakes the scheduler, and
    /// returns the stream.
    ///
    /// # Panics
    /// Panics on an unbooted engine. That failure mode is a programmer bug,
    /// not a runtime input, so it stays a panic rather than an `Err` variant.
    fn enqueue(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let Submission {
            tokens,
            tracker,
            kind,
        } = request;
        let mut built_prompt = None;
        let mut diffusion = None;
        let mut label_scoring = None;
        let text = match kind {
            SubmitKind::Text(_) if self.facts.label_scoring => {
                return Err(EngineError::FeatureNotSupported(
                    "text generation on an artifact whose sampler scores labels".into(),
                ));
            }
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
                let Some(params) = self.settings.diffusion.as_ref().filter(|p| {
                    p.manifest.schema_version == engine_core::diffusion::BUNDLE_SCHEMA_V1
                }) else {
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
                let Some(params) = self.settings.diffusion.as_ref() else {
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
                // The step that ends the prompt scores it and ends the
                // request, sampling no token. A one-token budget keeps the
                // row out of a decode step built behind that step, and a
                // greedy row asks the scorer for no sampling parameter.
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
            watermark,
        } = text;
        let exporting = disaggregation
            .as_ref()
            .is_some_and(|d| d.export().is_some());
        // The KV export leg pins `thinking_temperature` to 0 on every model.
        if overrides.thinking_temperature.is_some()
            && self.settings.reasoning_token_ids.is_none()
            && !exporting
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
            .settings
            .diffusion
            .as_ref()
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
        let watermark = if exporting {
            None
        } else {
            engine_core::watermark::admit(
                self.settings.watermark.as_ref(),
                watermark.as_ref(),
                &sampling,
                self.settings.reasoning_token_ids,
                tokens,
            )?
        };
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
            .expect("submit() on a booted engine");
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
        let stream = Arc::new(if self.settings.block_diffusion_canvas_length > 0 {
            AsyncTokenStream::with_capacity(id, 2 * self.settings.block_diffusion_canvas_length)
        } else {
            AsyncTokenStream::new(id)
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
            stream: Some(Arc::clone(&stream)),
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
        if let Some(decision) = watermark {
            if let Some(t) = &req.tracker {
                t.record_watermark(decision.status);
            }
            req.watermark = decision.session;
        }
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
        Ok(stream)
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
        engine_loop::plain_step(&exec, sched, &engine_sched::SystemClock)
    }

    /// The executor and the handles its calls need, bundled with their lock
    /// order. Two `Arc` clones, so cheap enough to build per `step()`.
    fn shared_executor(&self) -> engine_loop::SharedExecutor {
        engine_loop::SharedExecutor::new(Arc::clone(&self.executor), Arc::clone(&self.rt))
    }

    /// Whether the engine loop overlaps steps: the boot installed the
    /// executor's overlap chain ([`EngineSettings::overlap`]).
    pub fn overlap_active(&self) -> bool {
        self.settings.overlap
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
    /// - **Overlap** (the artifact's overlap feed loaded): dispatch-before-commit,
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
    /// The scheduler, until [`run`](Self::run) moves it to the loop thread.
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

        let overlap_active = self.overlap_active();
        let sched = self.scheduler.take().expect("scheduler missing");
        let (resets, reset_rx) = tokio::sync::mpsc::unbounded_channel();
        self.prefix_resets = Some((resets, sched.prefix_lease_window()));

        let settings = engine_loop::Settings {
            overlap_active,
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

    /// Replica-level only; per-request refusals stay in `enqueue`. Callers gate
    /// on [`EngineState::accepts_work`] first, so a clean shutdown is not a
    /// failure.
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
    /// **Terminal**: an engine that has been shut down cannot be re-run.
    /// `run()` asserts on the engine state and will panic. Construct a fresh
    /// [`Engine`] for further work.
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
            // Caveat: a truly hung forward pass still blocks the join below.
            // Nothing engine-side can preempt a wedged GPU.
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
        // The stage share readers install nothing more and leave the store
        // before the drain; they stop once the tier is gone, below.
        #[cfg(feature = "dkv")]
        let stage_gather = self.stage_gather.take();
        #[cfg(feature = "dkv")]
        if let Some(stage_gather) = &stage_gather {
            stage_gather.stop();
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
            // The stage share readers, with the buffers and the fabric handle
            // they were brought up on, before the fabric itself.
            if let Some(stage_gather) = stage_gather {
                stage_gather.release();
            }
            // Last of the NIXL users: its registrations go while the device
            // context is still alive.
            drop(self.fabric.take());
        }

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

    /// Number of device graphs the boot captured.
    #[must_use]
    pub fn graph_captured_count(&self) -> usize {
        self.facts.graph_captured_count
    }

    /// Reported as `supports_grammar` over `GetModelInfo`.
    #[must_use]
    pub fn sampler_supports_grammar(&self) -> bool {
        self.facts.sampler.grammar_masks
    }

    /// Whether the scheduler built a grammar backend from the tokenizer beside
    /// the weights. Read before `run`, which moves the
    /// scheduler onto the loop thread; `false` once it has.
    #[must_use]
    pub fn grammar_backend_loaded(&self) -> bool {
        debug_assert!(
            self.scheduler.is_some(),
            "grammar_backend_loaded answers only before run"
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
            "grammar_vocab_fingerprint answers only before run"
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

    /// The unified pool's geometry; `None` on a cache whose plan carries no
    /// byte layout.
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
    /// are pristine or evictable). Returns 0 before the engine is
    /// initialized.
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
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Engine {
    /// The KV hand-off roles this engine serves, for the service; `None`
    /// without a transfer connector.
    #[must_use]
    pub fn disagg_roles(self: &Arc<Self>) -> Option<engine_core::engine_handle::DisaggRoles> {
        self.transfer_capabilities()
            .map(|caps| engine_core::engine_handle::DisaggRoles::of(self, caps))
    }

    /// Downgrade the import output reserve to `full` at the engine loop's
    /// next scheduling pass, waking an idle loop for it. Not queued behind
    /// other controls. A no-op before `initialize`.
    pub fn downgrade_import_output_reserve(&self) {
        if let Some(manager) = &self.request_mgr {
            manager.request_output_reserve_downgrade();
            // An idle loop parks without a deadline; the wake's construct
            // applies the downgrade. Not a submit, so no epoch bump.
            self.loop_wake.notify_one();
        }
    }

    /// The in-engine vision cache, shared with media ingestion, if enabled.
    #[must_use]
    pub fn vision_embedding_cache(&self) -> Option<Arc<Mutex<engine_core::VisionEmbeddingCache>>> {
        self.facts.vision_cache.clone()
    }
}

// ===== EngineHandle impl =====================================================

/// Allow [`Engine`] to be used anywhere an [`engine_core::EngineHandle`] is
/// expected (e.g., `engine-server`'s `InferenceServiceImpl`), and as the
/// diffusion and KV hand-off handles of a replica that serves them.
///
/// Submission delegates to [`Engine::submit`]; `cancel` enqueues a
/// cross-thread cancellation the scheduler drains each tick. All are
/// thread-safe.
impl engine_core::EngineHandle for Engine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        Engine::submit(self, request)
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

impl engine_core::engine_handle::ImageGenerationHandle for Engine {
    fn take_generated_image(&self, id: engine_core::RequestId) -> Option<GeneratedImage> {
        Engine::take_generated_image(self, id)
    }
}

impl engine_core::engine_handle::AudioVideoHandle for Engine {
    fn audio_video_bounds(&self) -> Option<engine_core::diffusion::AudioVideoRequestBounds> {
        self.settings
            .diffusion
            .as_ref()
            .and_then(engine_core::diffusion::DiffusionParams::audio_video_request_bounds)
    }

    fn keyframe_presentation(
        &self,
    ) -> Result<engine_core::ImagePresentation, engine_core::ConditionError> {
        self.facts.keyframe_presentation.clone()
    }

    fn take_generated_audio_video(
        &self,
        id: engine_core::RequestId,
    ) -> Option<engine_core::GeneratedAudioVideo> {
        Engine::take_generated_audio_video(self, id)
    }
}

impl engine_core::engine_handle::KvExportHandle for Engine {
    fn release_kv_export(&self, release: engine_core::engine_handle::ExportRelease<'_>) -> bool {
        use engine_core::engine_handle::ExportRelease;
        match release {
            ExportRelease::Sent(handle) | ExportRelease::Unsent(handle) => {
                Engine::release_kv_export(self, handle)
            }
            // Only a pipeline export is named by its decoder reservation.
            ExportRelease::UnsentReservation(_) => false,
        }
    }

    fn capacity_snapshot(&self) -> Option<engine_core::CapacitySnapshot> {
        None
    }
}

impl engine_core::engine_handle::KvImportHandle for Engine {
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
            .expect("reserve on a booted engine")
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
            .expect("retire on a booted engine")
            .retire_kv_import(token);
        self.loop_wake.notify_one();
        reply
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
    if let Some(n) = bounds.max_pending_lookups {
        guard.max_pending_lookups = n;
    }
    guard
}

/// An unbooted engine over `rt` and a leafless scheduler-test cache: 32
/// rows of 2048 tokens sampling by `sampler`, stopping on the Llama 3 EOS
/// ids, for tests of admission internals.
#[cfg(test)]
fn test_engine_with(sampler: SamplerConfig, rt: Box<dyn RuntimeBridge>) -> Engine {
    let settings = EngineSettings {
        max_batch_size: 32,
        max_seq_len: 2048,
        max_queue_size: 0,
        sampler,
        min_new_tokens: 0,
        media: false,
        overlap: false,
        ep_idle_step: false,
        block_diffusion: false,
        block_diffusion_canvas_length: 0,
        reasoning_token_ids: None,
        diffusion: None,
        watermark: None,
    };
    let mut engine = Engine::base(
        settings,
        SmallVec::from_slice(&[128_001, 128_008, 128_009]),
        128_256,
        Arc::new(Mutex::new(rt)),
    );
    let layout = engine_core::pipeline_artifact::KVCacheLayout {
        page_size: 128,
        caches: Vec::new(),
    };
    engine.unified_kv = Some(Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &layout,
        &engine_kv::LayoutBounds::for_test(2048, 32),
        64,
    )));
    engine
}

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

/// Attaches a dKV tier over `store` to `cache`, `own` naming the connector
/// store whose replicas defer admission: a decoder that gathers its stages'
/// shares defers and watches its own store only. Returns the tier, whether
/// it saves a recurrent rung, the replicas deferred, and a call that arms the
/// watch for their attach.
#[cfg(feature = "dkv")]
#[allow(clippy::type_complexity)]
fn attach_leaf_tier<S: engine_dkv::LeafStore + 'static>(
    cache: &engine_kv::UnifiedKvCache,
    store: S,
    mask: Vec<bool>,
    own: fn(&S) -> &engine_dkv::ConnectorStore,
) -> (
    Arc<engine_dkv::LeafTier<S>>,
    (bool, Vec<u32>, Box<dyn Fn()>),
) {
    let tier = Arc::new(engine_dkv::LeafTier::new(store, mask));
    let holds_recurrent = tier.rung_saves().holds();
    cache.attach_tier(tier.clone());
    let deferred = own(tier.store()).deferred_replicas().to_vec();
    let watched = Arc::clone(&tier);
    let watch: Box<dyn Fn()> = Box::new(move || own(watched.store()).watch_deferred_attach());
    (tier, (holds_recurrent, deferred, watch))
}

#[cfg(test)]
mod request_seed_tests {
    use engine_core::{
        SamplerCapabilities, SamplerConfig, SamplerOverrides, test_util::FakeBridge,
    };

    use super::{
        Arc, Engine, EngineState, Ordering, RequestManager, Submission, SubmitKind, TextSubmit,
        test_engine_with,
    };

    fn engine(seed: Option<u64>) -> Engine {
        let mut sampler = SamplerConfig {
            temperature: 0.8,
            ..SamplerConfig::default()
        };
        if let Some(seed) = seed {
            sampler.seed = seed;
        }
        let mut engine = test_engine_with(sampler, Box::new(FakeBridge::new()));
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
            .submit(Submission {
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
            .unwrap()
            .id();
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
                .submit(Submission {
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
                .unwrap()
                .id();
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
                .submit(Submission {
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
            engine.submit(Submission {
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
        let id = submit(&engine, Some(2)).expect("the mask applies it").id();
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
            let id = engine
                .submit(Submission {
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
                })?
                .id();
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
mod spec_admission_tests {
    use engine_core::{
        EngineError, SamplerCapabilities, SamplerConfig, SamplerOverrides,
        config::{SpecCapabilities, Speculation},
        test_util::FakeBridge,
    };

    use super::{
        Arc, Engine, EngineState, Ordering, RequestManager, Submission, SubmitKind, TextSubmit,
    };

    fn engine(spec: bool, stochastic: bool, bitmask: bool) -> Engine {
        let speculation = Speculation {
            enabled: spec,
            k: 7,
            mixed_width: 7,
            capabilities: SpecCapabilities {
                sampled_rows: spec && stochastic,
                grammar_rows: spec && bitmask,
                penalty_rows: true,
                ..SpecCapabilities::default()
            },
            ..Speculation::default()
        };
        let mut engine =
            crate::test_engine_with(SamplerConfig::default(), Box::new(FakeBridge::new()));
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

    /// A verify step writes past a row's committed length, so a spec boot's
    /// ingress limit leaves that tail free below `max_seq_len`.
    #[test]
    fn a_spec_boot_admits_requests_short_of_the_speculative_tail() {
        let engine = engine(true, false, false);
        let tail = engine.speculation.tail();
        assert_eq!(tail, 16, "two verify spans of K + 1 = 8");
        assert_eq!(
            engine_core::EngineHandle::max_seq_len(&engine),
            engine.settings.max_seq_len - tail
        );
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
            let mut engine = engine(false, false, false);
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
                .submit(Submission {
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
            .submit(Submission {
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
                    .submit(Submission {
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
            let mut engine = engine(false, false, false);
            engine.speculation = speculation;
            engine.facts.sampler.sampling_params = true;
            engine
        };
        let submit = |engine: &Engine, temperature: f32, min_p: f32| {
            engine.submit(Submission {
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
            reasoning.submit(Submission {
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

    /// A positive thinking temperature samples inside the reasoning span, so a
    /// greedy graph refuses it where the model names its reasoning tokens. A
    /// zero thinking temperature stays greedy.
    #[test]
    fn spec_graph_admission_refuses_a_sampled_thinking_temperature() {
        let submit = |engine: &Engine, thinking_temperature: f32| {
            engine.submit(Submission {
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
        let mut engine = engine(true, false, false);
        engine.settings.reasoning_token_ids = Some([100, 101]);
        let err = submit(&engine, 0.6).expect_err("a sampled reasoning span");
        assert!(matches!(err, EngineError::RequestNotSupported(ref feature)
            if feature.contains("sampled requests")));
        submit(&engine, 0.0).expect("a zero thinking temperature is greedy");
    }
}

#[cfg(all(test, feature = "dkv"))]
mod tests {
    use super::{dkv_load_guard, dkv_replica_control_plane, dkv_tenant_gpu_device_ids};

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
            max_pending_lookups: Some(4),
        });
        assert_eq!(
            guard,
            engine_dkv::DkvLoadGuard {
                timeout: std::time::Duration::from_millis(1_000),
                failure_threshold: 5,
                cooldown: std::time::Duration::from_millis(1_500),
                retry_shed_presence: false,
                max_pending_lookups: 4,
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
        let all: Vec<usize> = vec![7, 5, 3, 1, 6, 4, 2, 0];
        let tenant = dkv_tenant_gpu_device_ids(&all, &[0..4, 4..8], &[4, 4]);
        for ordinals in all.chunks(4) {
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

#[cfg(all(test, feature = "dkv"))]
mod stage_gather_ask_tests {
    use super::*;

    #[test]
    fn the_ask_is_off_unless_the_flag_is_set() {
        assert_eq!(StageGatherAsk::new(false, true), StageGatherAsk::Off);
    }

    #[test]
    fn a_decoder_of_no_pipeline_cannot_gather_but_an_artifact_decoder_can() {
        let StageGatherAsk::Refused(refusal) = StageGatherAsk::new(true, false) else {
            panic!("refused");
        };
        assert!(refusal.contains("imports no pipeline"), "{refusal}");
        assert_eq!(StageGatherAsk::new(true, true), StageGatherAsk::Eligible);
    }

    #[test]
    fn only_a_single_device_store_without_mirrors_gathers() {
        let eligible = StageGatherAsk::Eligible;
        assert!(Engine::gathers_stage_shares(&eligible, &[1, 1], false));
        assert!(!Engine::gathers_stage_shares(&eligible, &[2], false));
        assert!(!Engine::gathers_stage_shares(&eligible, &[1], true));
        assert!(!Engine::gathers_stage_shares(
            &StageGatherAsk::Off,
            &[1],
            false
        ));
        assert!(!Engine::gathers_stage_shares(
            &StageGatherAsk::Refused("why".into()),
            &[1],
            false
        ));
    }
}
