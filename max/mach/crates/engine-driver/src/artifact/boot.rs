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
//! Builds the engine that serves a pipeline artifact. What the graphs were
//! compiled for comes from the artifact, what ends a turn and bounds a token
//! id from the checkpoint, and the deployment's choices from [`Settings`].

use std::{path::Path, sync::Arc};

use engine_batch::Field;
use engine_core::{
    HostTierConfig, KvAttn, KvQuant, SamplerConfig, WatermarkConfig,
    config::{
        DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH, RoutedExpertRowBudget, SpecCapabilities, Speculation,
        SyntheticAcceptance, check_synthetic_acceptance, routed_expert_rows_charged,
    },
    disagg::{
        CLOSE_REPLICA_AFTER, DisaggConfig, DisaggRole, ImportOutputReserve,
        prepare_runtime_state_dir,
    },
    kv_arena::{self, KvArenaBacking},
    kv_sizing::{self, DeviceMemory},
    memory_ledger::{AllocStats, DeviceProbe, Ledger, Measurement},
    pipeline_artifact::{
        ArtifactDecoder, CompiledGraph, EngineConfig, EngineSpeculativeConfig, FixedKv, GraphRole,
        KVCache, KVCacheLayout, KVPoolGroup, PipelineArtifact, StepLimits,
    },
    ready_batch::{LogitRows, UNSERVED_ALL_ROWS},
    traits::CapturedVerifyCost,
    verify_width::VerifyWidthSchedule,
    vision_plan::VisionPlan,
    watermark::WatermarkLayout,
};
use engine_kv::{LayoutBounds, UnifiedKvCache};
use engine_rt::{
    RuntimeBridge,
    collective_init::{CollectiveRegions, run_collective_init},
    ep_init::{EpHandshake, run_ep_init},
    hisparse::HiSparseMirror,
    kv_leaves::UnifiedKv,
    sampler::SamplerPlacement,
    spec_feed::{FeedLayout, FeedModel, SpecFeed},
};
use engine_sched::{
    Clock, Decoder, DefaultSchedulingConfig, DefaultSchedulingPolicy, Grammar, PrefillStrategy,
    Scheduler, SchedulerConfig,
};
use tracing::{info, warn};

use crate::{
    DkvParts, DkvSettings, Engine, EngineParts, EngineSettings, PipelineDecode, TransferParts,
    artifact::{
        ModelExecutor,
        checkpoint::{self, Checkpoint},
        decoder_plan::{DecoderPlan, Resources},
        ep_ready,
        model::{Load, Model, sampler_placement},
        planned_input_set::PlannedInputSet,
        spec_decode::{CarriedLayout, Carry, carried_layouts},
        vision::Vision,
    },
    memory_probe,
};

/// The deployment's choices, which the flags make.
#[allow(clippy::struct_excessive_bools)] // independent flags
#[derive(Clone, Debug)]
pub struct Settings {
    /// The checkpoint the artifact's weight entries name.
    pub weights_path: String,
    /// The speculative-decoding draft model's own checkpoint; `None` reads
    /// the draft from the target's.
    pub draft_weights_path: Option<String>,
    /// Keys the grammar backend's tokenizer table, and the family an
    /// artifact's tokenizer tables install for when it names none.
    pub model_id: String,
    /// The fraction of each device's memory the engine may hold.
    pub device_memory_utilization: f64,
    /// Per-device eager peak, in bytes, the KV ledger claims in place of
    /// the measured one when the runtime reports no allocation statistics:
    /// the eager room graph capture holds free, with the persistent inputs
    /// and captured graphs in the utilization headroom. `None` takes the
    /// default.
    pub fallback_eager_peak_bytes: Option<u64>,
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Per-device bytes held resident, overriding the driver's free-memory
    /// reading for every device figure the engine reads. `None` trusts the
    /// driver.
    pub device_resident_bytes: Option<u64>,
    pub enable_prefix_caching: bool,
    /// The sampling a request gets for each parameter it leaves unset.
    pub sampler: SamplerConfig,
    pub max_queue_size: usize,
    /// `--ep-idle-step`: an idle engine runs an inert forward so it joins
    /// the cross-node expert-parallel collectives another node's work starts.
    pub ep_idle_step: bool,
    /// `--dp-prefill-max-hold-us`: the data-parallel prefill hold's ceiling,
    /// `0` off.
    pub dp_prefill_max_hold_us: u64,
    /// `--dp-prefill-balance-threshold`: how even the replicas' prompt work
    /// must be for a held prefill to run before its deadline.
    pub dp_prefill_balance_threshold: f64,
    /// Copy a prefix page a peer replica holds GPU to GPU instead of
    /// recomputing it (`--enable-dp-cross-replica-prefix-copy`). No effect
    /// with one replica or without prefix caching.
    pub enable_dp_cross_replica_prefix_copy: bool,
    pub grammar_park_timeout_secs: u64,
    pub grammar_cache_max_bytes: usize,
    pub decode_stall_timeout_secs: u64,
    /// The scheduling policy's flags. The boot sets what the artifact
    /// decides (the per-step token budgets) and overwrites
    /// `enable_in_flight_batching` from [`Self::enable_in_flight_batching`].
    pub scheduling: DefaultSchedulingConfig,
    /// Mixed CE+TG batching as the deployment asks for it (default `false`).
    /// The boot resolves the effective state in [`Replicas::new`]; on a
    /// speculative boot, mixed verify follows it.
    pub enable_in_flight_batching: bool,
    /// Keep the checkpoint's pages resident once the weights are on the
    /// devices.
    pub keep_weight_pages: bool,
    /// How the engine serves images; `None` serves text only.
    pub images: Option<Images>,
    /// The KV tier to attach beneath the device cache; it needs
    /// `enable_prefix_caching`. `None` attaches none.
    pub kv_tier: Option<KvTier>,
    /// Capture decode into device graphs at boot; without it every step runs
    /// eagerly. With it, a decoder that cannot capture, or any key whose
    /// capture fails, fails the boot: there is no eager fallback.
    pub capture_decode: bool,
    /// Overlap scheduling, fed by the artifact's own feed graph; off runs
    /// every step synchronously.
    pub overlap: bool,
    /// Optional override for how many drafts a mixed verify step verifies,
    /// in `1..=K`. `None` uses the export's `mixed_verify_width` (or `K` if
    /// unset). Applies only when `enable_in_flight_batching` is true on a
    /// speculative boot.
    pub mixed_verify_width: Option<usize>,
    /// The drafts a decode step verifies, by decode batch size; widths above
    /// the drafts the artifact makes are capped to them. `None` verifies all
    /// of them.
    pub verify_widths: Option<VerifyWidthSchedule>,
    /// The cache length, in tokens, every row holds when the boot's timing
    /// sweep replays each adaptive width's captured graph, before each
    /// clamps it to its own capture length; `None` keeps the default
    /// 8192. Set by `--adaptive-speculative-cost-context-length`, and read
    /// only when the sidecar records an adaptive ladder.
    pub cost_context_length: Option<usize>,
    /// `--synthetic-acceptance-length`: the operator's acknowledgement of the
    /// synthetic verdict the artifact's fused graph records, which must
    /// match it.
    pub synthetic_acceptance_length: Option<f32>,
    /// The pinned host mirror's size for Hybrid `HiSparse`
    /// (`--hisparse-host-gb`). An artifact whose sparse latent cache
    /// offloads to a mirror needs it, and every other artifact refuses it.
    pub hisparse_host_bytes: Option<usize>,
    /// The P/D role and its knobs; a role without what the artifact can hand
    /// off under refuses the boot.
    pub disagg: DisaggConfig,
    /// Settings for the watermark profile the artifact records.
    pub watermark: WatermarkConfig,
}

/// The KV tier beneath the device cache; one tier serves a cache.
#[derive(Clone, Debug)]
pub enum KvTier {
    /// The in-process host/disk tier.
    Host(HostTierConfig),
    /// The out-of-process dKV tier.
    Dkv(DkvSettings),
}

/// A flag-less `Settings`, for sibling test modules that derive sweep knobs
/// the way the boot does: every knob at its default, exactly the settings a
/// boot with no flags serves.
#[cfg(test)]
pub(crate) fn default_test_settings() -> Settings {
    Settings {
        weights_path: String::new(),
        draft_weights_path: None,
        model_id: String::new(),
        device_memory_utilization: 0.9,
        fallback_eager_peak_bytes: None,
        device_resident_bytes: None,
        enable_prefix_caching: true,
        max_queue_size: 0,
        sampler: SamplerConfig::default(),
        ep_idle_step: false,
        dp_prefill_max_hold_us: 0,
        dp_prefill_balance_threshold: engine_core::config::DEFAULT_DP_PREFILL_BALANCE_THRESHOLD,
        enable_dp_cross_replica_prefix_copy: false,
        grammar_park_timeout_secs: 0,
        grammar_cache_max_bytes: 0,
        decode_stall_timeout_secs: 0,
        scheduling: DefaultSchedulingConfig::default(),
        enable_in_flight_batching: false,
        keep_weight_pages: false,
        images: None,
        kv_tier: None,
        capture_decode: false,
        overlap: false,
        mixed_verify_width: None,
        verify_widths: None,
        cost_context_length: None,
        synthetic_acceptance_length: None,
        hisparse_host_bytes: None,
        disagg: DisaggConfig::default(),
        watermark: WatermarkConfig::default(),
    }
}

/// Overlap with the feed the artifact carries as a role, which is hash-bound
/// like every other graph.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedOverlap {
    /// `overlap_feed`, which feeds each step's rows continuing
    /// from the step in flight: a sampled decoder's tokens, or a speculative
    /// graph's tokens, drafts and cache lengths.
    feed_mef: String,
}

impl ResolvedOverlap {
    /// Overlap over `artifact`'s feed role.
    ///
    /// # Errors
    /// The artifact carries no feed.
    fn of(artifact: &PipelineArtifact) -> Result<Self, String> {
        let feed_mef = (artifact.graph(GraphRole::OverlapFeed))
            .map(CompiledGraph::path)
            .transpose()?
            .ok_or_else(|| {
                format!(
                    "it carries no {} graph, which overlap feeds each step from the step in \
                     flight through; re-export it with the current `max export`",
                    GraphRole::OverlapFeed.as_str()
                )
            })?;
        Ok(Self { feed_mef })
    }
}

/// How the engine serves a model's images.
#[derive(Clone, Debug)]
pub struct Images {
    /// The plan of the artifact's vision graph, whose inputs the media
    /// preprocessor's graphs fill.
    pub plan: Arc<VisionPlan>,
    /// The most embedding rows one step takes.
    pub rows: usize,
    /// The host bytes the embedding cache may hold.
    pub cache_bytes: usize,
    /// Hold image rows in the KV arena's embedding leaf, which the scheduler
    /// claims a request's pages in, rather than only in the host cache.
    pub device_cache: bool,
    /// The largest image the media preprocessor lays out, which the boot
    /// fills the widest prefill with to measure the vision encoder and the
    /// image rows; `None` leaves them unmeasured.
    pub warmup_image: Option<engine_core::RequestImage>,
    /// Every image is pulled from a disaggregated encoder
    /// (`--encoder-pull-mode required`): the scheduler refuses a request
    /// whose images it would have to encode.
    pub pulls_required: bool,
    /// GPU memory on the first device that encoder pulls READ rows into
    /// (`--encoder-pull-gpu-landing-bytes`); `0` lands them in host memory.
    pub landing_bytes: usize,
}

/// Builds the engine that serves `artifact`, ready to run.
///
/// # Errors
/// An artifact or checkpoint this path does not serve, a checkpoint that
/// drifted from the one the artifact was exported from, a P/D role it cannot
/// hand off under, or devices that cannot hold the model and a KV cache.
#[allow(clippy::too_many_lines)] // the composition root: one linear build
pub fn boot(artifact: &PipelineArtifact, settings: &Settings) -> Result<Engine, String> {
    let settings = &served_settings(&artifact.engine_config, settings);
    preflight(artifact, settings)?;
    // Before any weight loads: a decoder that cannot persist a downgrade
    // fails here, not after minutes of loading.
    prepare_runtime_state(&settings.disagg)?;
    let refuse = |e: String| format!("pipeline artifact {}: {e}", artifact.dir.display());
    let engine = &artifact.engine_config;
    let decoder = artifact.decoder();
    // A CPU export computes on the host, which stands in for the one device.
    let host = engine.on_host();
    let ordinals = if host {
        Vec::new()
    } else {
        engine.gpu_ordinals().map_err(refuse)?
    };
    let devices = ordinals.len().max(1);
    let replicas = engine.replicas();
    // Rows and prefill tokens across every attention replica. The denoiser
    // loop serves one canvas per row: its dispatch stages batch-wide KV
    // records (attention geometry, mixed-step splits) that a multi-row
    // step would misdescribe, so a block-diffusion engine never batches
    // rows. v2 slices those records per row and lifts this to the
    // artifact's canvas batch.
    let max_batch_size = engine
        .total_max_batch_size()
        .min(artifact.block_diffusion.as_ref().map_or(usize::MAX, |_| 1));
    let max_seq_len = engine.max_length;
    let input_tokens = engine.total_max_batch_input_tokens();
    // Every decode row feeds its whole canvas to the encoder in one forward,
    // so the per-step token budget must cover a step's rows at canvas width.
    if let Some(params) = &artifact.block_diffusion {
        let canvas = params.contract.canvas_length as usize;
        if input_tokens < max_batch_size * canvas {
            return Err(refuse(format!(
                "its per-step token budget ({input_tokens}) cannot hold a \
                 block-diffusion step of {max_batch_size} rows at canvas width \
                 {canvas}; re-export with a larger max_batch_input_tokens"
            )));
        }
    }

    let checkpoint = match &artifact.tokenizer {
        Some(tokenizer) => Checkpoint {
            eos_token_ids: tokenizer.eos_token_ids.iter().copied().collect(),
            vocab_size: tokenizer.vocab_size,
            sampleable_vocab: tokenizer.sampleable_vocab_size,
        },
        None => checkpoint::read(&checkpoint::dir(&settings.weights_path))?,
    };
    // A family registered at run time must exist before its tables install.
    if let Some(tokenizer) = &artifact.tokenizer
        && let Some(descriptor) = &tokenizer.descriptor
    {
        let path = artifact.dir.join(descriptor);
        engine_sched::formatspec_vocab::register_artifact_family(&path)
            .map_err(|e| refuse(format!("tokenizer family {}: {e}", path.display())))?;
    }
    // Before the grammar loads its vocabulary, so the family serves the
    // tables export compiled rather than the ones it would otherwise load.
    if let Some(tokenizer) = &artifact.tokenizer
        && let Some(tables) = &tokenizer.tables
    {
        let path = artifact.dir.join(tables);
        engine_sched::formatspec_vocab::install_artifact_tables(
            &settings.model_id,
            tokenizer.family.as_deref(),
            tokenizer.flavor.as_deref(),
            &path,
        )
        .map_err(|e| refuse(format!("tokenizer tables {}: {e}", path.display())))?;
    }
    let scheduling = scheduling(
        settings.scheduling,
        decoder.kv_cache(),
        engine.total_prefill_token_budget(),
        Replicas::new(
            replicas,
            decoder.speculative(),
            decoder.kv_cache(),
            settings,
            engine.step_limits.as_ref(),
        )
        .map_err(refuse)?,
        artifact.block_diffusion.is_some(),
        max_seq_len,
        engine.step_limits.as_ref(),
    )
    .map_err(refuse)?;

    let plan = plan_decoder(decoder, &scheduling).map_err(refuse)?;
    check_watermark_flags(&settings.watermark, plan.watermark.as_ref()).map_err(refuse)?;
    // An export-only engine discards the token it samples: it watermarks
    // nothing, holds no keys and binds its graph's watermark inputs empty.
    let exports_only = settings.disagg.role.is_some_and(|role| !role.imports());
    let watermark = match &plan.watermark {
        Some(layout) if !exports_only => Some(
            layout
                .activate(settings.watermark)
                .map_err(|why| refuse(format!("watermark: {why}")))?,
        ),
        _ => None,
    };
    let hisparse = hisparse_shape(artifact, &plan, settings).map_err(refuse)?;
    // Overlap on, by name or by default, runs every step on its chain, so
    // an artifact that cannot run it is a boot refusal, not a quiet
    // synchronous engine.
    let resolved = (settings.overlap)
        .then(|| ResolvedOverlap::of(artifact))
        .transpose()
        .map_err(|why| refuse(format!("overlap is on, but {why}")))?;
    let overlap = resolved.as_ref();
    if let Some(why) = overlap_refusal(overlap.is_some(), decoder.speculative(), &plan) {
        return Err(refuse(why));
    }
    if let Some(why) = host_sampler_overlap_refusal(overlap.is_some(), artifact) {
        return Err(refuse(why));
    }
    let speculation = speculation(
        decoder.speculative(),
        decoder.kv_cache(),
        &plan,
        settings,
        scheduling.enable_in_flight_batching,
    )
    .map_err(refuse)?;
    check_artifact_synthetic_acceptance(
        decoder.speculative(),
        &speculation,
        &artifact.dir,
        settings,
    )
    .map_err(refuse)?;
    let successor_replay =
        successor_replay(decoder.speculative(), &speculation, &plan).map_err(refuse)?;
    // The pool's per-request bound covers the canvas a block-diffusion
    // row's denoiser writes past its committed context: the last accepted
    // canvas writes K/V at `cache_len .. cache_len + canvas_length` before
    // the advance truncates tokens at `max_seq_len`, so the alone-fit
    // promise and the windowed ring must span the write, not just the
    // tokens that survive it.
    let pool_max_seq_len = max_seq_len
        + artifact
            .block_diffusion
            .as_ref()
            .map_or(0, |p| p.contract.canvas_length as usize);
    let bounds = LayoutBounds {
        n_devices: devices,
        data_parallel_degree: replicas,
        max_seq_len: pool_max_seq_len,
        max_batch_size,
        prefix_caching: settings.enable_prefix_caching,
        image_row_bytes: None,
        draft_query_len: decoder.speculative().map_or(0, |spec| spec.draft_query_len),
    };
    // Before the weights load, so an export with no identity fails fast.
    let transfer = transfer(decoder, settings, &bounds)?;
    // Every reason capture refuses is read off the decoder's inputs, so it
    // is settled before the weights load. On CUDA/HIP with capture on it
    // refuses the artifact: decode never falls back to eager there. A
    // device with no graph builder, such as Metal, decodes eagerly instead
    // ([`capture_serves_on`]).
    let capture =
        capture_asked(settings.capture_decode, engine) && capture_serves_on(host, &ordinals);
    if capture && let Some(why) = capture_refusal(engine, decoder.speculative(), &plan) {
        return Err(refuse(format!(
            "device graph capture does not serve it: {why}; serve with \
             --no-device-graph-capture to decode eagerly"
        )));
    }
    let mut rt = if host {
        RuntimeBridge::open_host()?
    } else {
        RuntimeBridge::open(&ordinals)?
    };
    let only_tier_hits = engine_kv::pool::EngineConfig::from_env().only_tier_hits;
    if let Some(why) = peer_copy_refusal(settings, replicas, only_tier_hits, &rt) {
        return Err(refuse(why.into()));
    }
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    hold_resident(&mut rt, settings);
    let model = Model::load(
        &mut rt,
        decoder,
        &plan,
        &Load {
            weights_path: &settings.weights_path,
            draft_weights_path: settings.draft_weights_path.as_deref(),
            sampler: &settings.sampler,
            token_bound: checkpoint.sampleable_vocab,
            eos_token_ids: &checkpoint.eos_token_ids,
            max_batch_size,
            release_weight_pages: !settings.keep_weight_pages,
        },
    )
    .map_err(refuse)?;
    // The host constants every serving graph reads, filled once, on the
    // NUMA nodes of the GPUs that read them.
    let bus_ids = rt.device_pci_bus_ids();
    let static_buffers = crate::artifact::static_buffers::initialize(
        &mut rt,
        artifact,
        &plan,
        &settings.weights_path,
        engine_rt::runtime_bridge::available_host_bytes,
        |bytes| engine_rt::numa::placement_for_pci_devices(bus_ids, bytes),
    )
    .map_err(refuse)?;
    // Loaded before the KV pool is sized, so its weights count as resident.
    let vision = (settings.images.as_ref())
        .map(|images| Vision::load(&mut rt, artifact, &plan, images, &settings.weights_path))
        .transpose()
        .map_err(refuse)?;
    // Before the KV pool is sized, so the landing counts as resident (unless
    // `--device-resident-bytes` overrides the reading).
    if let Some(images) = settings.images.as_ref().filter(|i| i.landing_bytes > 0) {
        let Some(&ordinal) = ordinals.first() else {
            return Err(refuse("a CPU export serves no images".into()));
        };
        let ordinal = u32::try_from(ordinal).map_err(|e| refuse(e.to_string()))?;
        engine_rt::vision_landing::init(&mut rt, images.landing_bytes, ordinal);
    }
    let image_rows = settings.images.as_ref().map_or(0, |images| images.rows);
    // The arena holds image rows only when the engine encodes them.
    let bounds = LayoutBounds {
        image_row_bytes: (vision.as_ref())
            .filter(|_| {
                settings
                    .images
                    .as_ref()
                    .is_some_and(|images| images.device_cache)
            })
            .map(Vision::row_bytes),
        ..bounds
    };
    // Before the KV pool is sized, so the buffers it allocates count as
    // resident.
    let ep = ep_handshake(&mut rt, decoder, &plan, devices).map_err(refuse)?;
    let collective = collective_regions(&mut rt, artifact, &plan, devices).map_err(refuse)?;

    // A graph that pins every KV dim fixes the pool's size, so nothing is
    // measured and the arena is statically sized. Otherwise the pool is sized
    // from a measurement: the persistent inputs and the widest prefill and
    // decode, run on a stand-in cache of each leaf's pinned huge page whose
    // rows read and write the leaf's null page; or, when the runtime reports
    // no allocation statistics, from a fallback eager peak. How the arena is
    // backed meanwhile is the devices' call (`engine_core::kv_arena`).
    let fixed = fixed_kv(decoder).map_err(refuse)?;
    // What the pool leaves room for beyond the measured forwards, before the
    // stand-in, since a `statically_sized` pool is sized there. The denoiser
    // loads after the pool is sized (below), so its second copy of the text
    // weights is claimed here, before the pool takes the utilization
    // headroom.
    let denoiser_weight_bytes = if artifact.graph(GraphRole::BlockDiffusion).is_some() {
        model.0.weight_bytes()
    } else {
        0
    };
    // A step keeps what the steps before it carried to its rows past its own
    // forward's output (the draft distributions of the step that drafted for
    // them, the watermark state of the step that last ran them), whether that
    // step is in flight or its input points at them, which the measured
    // forwards never hold. An engine that watermarks nothing keeps no state.
    let held_carried = decoder
        .speculative()
        .map(|spec| carried_layouts(&plan, spec.num_speculative_tokens))
        .transpose()
        .map_err(refuse)?
        .unwrap_or_default()
        .into_iter()
        .filter(|layout| layout.carry != Carry::Watermark || watermark.is_some())
        .collect();
    let static_host_bytes = (static_buffers.as_ref()).map_or(0, |buffers| {
        buffers.lock().expect("static buffers lock").bytes()
    });
    let mut claims = Claims {
        denoiser_weight_bytes,
        held_carried,
        seats: engine.total_max_batch_size() / engine.replicas().max(1),
        static_host_bytes,
        hisparse_host_bytes: 0,
    };
    let (kv, at_arena, mark, fallback_eager_peak, backing, unmeasured_peak) = if let Some(fixed) =
        &fixed
    {
        let kv = fixed_pool(
            &mut rt,
            decoder.kv_cache(),
            &bounds,
            fixed,
            settings.enable_dp_cross_replica_prefix_copy,
            kernel_dispatch,
        )
        .map_err(refuse)?;
        (
            kv,
            Vec::new(),
            Vec::new(),
            None,
            KvArenaBacking::StaticallySized,
            None,
        )
    } else {
        let fallback_eager_peak = fallback_eager_peak(&rt, devices, settings);
        let backing = arena_backing(&rt, devices, fallback_eager_peak.is_some()).map_err(refuse)?;
        // A statically sized pool measures nothing: it is sized up front,
        // from the eager peak the eager room then holds.
        let unmeasured_peak = unmeasured_eager_peak(fallback_eager_peak, backing, settings);
        let (kv, at_arena) = stand_in(
            &mut rt,
            decoder,
            &bounds,
            settings.device_memory_utilization,
            settings.device_resident_bytes.is_some(),
            StandIn {
                backing,
                fallback_eager_peak: unmeasured_peak.unwrap_or(0),
                claims: claims.clone(),
            },
            kernel_dispatch,
        )
        .map_err(refuse)?;
        let mark = memory_probe::mark(&rt, devices);
        (
            kv,
            at_arena,
            mark,
            fallback_eager_peak,
            backing,
            unmeasured_peak,
        )
    };
    // Once the pool exists, which the mirror's pages are cut to, and before
    // anything stages a step.
    let hisparse = hisparse
        .map(|(host_bytes, hot_pages)| {
            HiSparseMirror::allocate(&mut rt, &kv, host_bytes, hot_pages)
        })
        .transpose()
        .map_err(|e| refuse(format!("cannot serve its HiSparse cache: {e}")))?;
    if let Some(mirror) = &hisparse {
        claims.hisparse_host_bytes = mirror.mirror().1 as u64;
    }
    let measurable = fixed.is_none() && unmeasured_peak.is_none();
    let inputs = PlannedInputSet::new(
        max_batch_size,
        image_rows,
        &plan,
        &mut rt,
        &kv,
        ep.as_ref(),
        vision.is_some(),
    )
    .map_err(|e| refuse(format!("cannot bind its decoder's inputs: {e}")))?
    .with_token_bound(checkpoint.vocab_size)
    .with_cache_window(cache_window(decoder.kv_cache()))
    .map_err(|e| refuse(format!("cannot bind its decoder's inputs: {e}")))?;
    let inputs = match static_buffers {
        Some(buffers) => inputs
            .with_static_buffers(&mut rt, &plan, buffers)
            .map_err(|e| refuse(format!("cannot bind its static buffers: {e}")))?,
        None => inputs,
    };
    let inputs = match hisparse {
        Some(mirror) => inputs
            .with_hisparse_mirror(&mut rt, &plan, mirror)
            .map_err(|e| refuse(format!("cannot bind its HiSparse host mirror: {e}")))?,
        None => inputs,
    };
    let inputs = match collective {
        Some(regions) => inputs
            .with_collective_regions(&mut rt, &plan, regions)
            .map_err(|e| refuse(format!("cannot bind its collective regions: {e}")))?,
        None => inputs,
    };
    let inputs = if let Some(layout) = &plan.watermark {
        inputs.with_watermark(&mut rt, &plan, layout.bindings(watermark.as_ref()))
    } else {
        inputs
    };
    let media = vision.is_some();
    let mut executor = ModelExecutor::new(model, vision, inputs, ep, kv.clone(), successor_replay)
        .with_prefill_context_parallel(engine.prefill_context_parallel)
        .with_prefill_rows(engine.step_limits.as_ref().map(|_| 1));
    let policy = DefaultSchedulingPolicy::new(scheduling);
    let measurement = if fixed.is_some() {
        warm_fixed(
            &mut rt,
            &mut executor,
            &kv,
            policy.max_prefill_tokens_per_forward(),
        )
        .map_err(refuse)?;
        Measurement::new(&[], None)
    } else {
        // Only a boot that captures after sizing claims the eager decode's
        // transients again as capture's share; `vmm_grow` measures capture.
        measure(
            &mut rt,
            &mut executor,
            &mark,
            policy.max_prefill_tokens_per_forward(),
            capture && backing == KvArenaBacking::Reallocate,
            measurable,
            speculation.capabilities.mixed_verify,
        )
        .map_err(refuse)?
    };
    // The eager room every capture leaves free, measured on the stand-in.
    let eager_room = eager_room(&measurement, devices, unmeasured_peak);
    let overlap_spec = |rt: &mut RuntimeBridge, executor: &mut ModelExecutor| {
        let Some(overlap) = overlap.filter(|_| decoder.speculative().is_some()) else {
            return Ok(());
        };
        overlap_speculative(
            rt,
            executor,
            overlap,
            artifact,
            &plan,
            &speculation,
            speculation.per_row_verify,
            OverlapShape {
                devices,
                max_batch_size,
            },
        )
    };
    let capture_now =
        |rt: &mut RuntimeBridge, executor: &mut ModelExecutor, cache: &UnifiedKvCache| {
            capture_graphs(
                rt,
                executor,
                decoder,
                settings,
                &plan,
                cache,
                &speculation,
                &eager_room,
                unmeasured_peak.is_some(),
                // `vmm_grow` measures capture's allocations around it, so
                // the room is checked once the pool is backed instead.
                backing != KvArenaBacking::VmmGrow,
                &ordinals,
            )
        };
    // The block-diffusion denoiser and the image rows held in the arena:
    // after `reallocate` sizes the pool, since the denoiser's input map wires
    // views into the cache's buffers, which sizing moves (only the decoder's
    // input set is rewired); before `vmm_grow` captures, since its views stay
    // put. The denoiser's weights are claimed in the ledger either way, so
    // the pool leaves them room. The load refuses a section without its
    // graph, and the reverse.
    let load_arena_users = |rt: &mut RuntimeBridge, executor: &mut ModelExecutor| {
        if artifact.block_diffusion.is_some() || artifact.graph(GraphRole::BlockDiffusion).is_some()
        {
            let denoiser = crate::artifact::block_diffusion::BlockDiffusion::load(
                rt,
                artifact,
                &kv,
                &settings.weights_path,
                max_batch_size,
                u32::try_from(checkpoint.vocab_size).unwrap_or(u32::MAX),
            )?;
            executor.serve_block_diffusion(Box::new(denoiser));
        }
        if let Some(layout) = executor.hold_images_in_arena(rt) {
            info!(
                rows_per_device = layout.rows_per_device,
                stride_bytes = layout.stride_bytes,
                "image rows held in the KV arena's embedding leaf"
            );
        }
        Ok::<(), String>(())
    };
    // Each device's widest single eager request (a step's arena), which one
    // free block must hold while serving.
    let widest_request = measurement.widest_request_bytes.clone();
    // The pool, and the eager room serving starts with free on each device.
    let (cache, serving_room) = match backing {
        KvArenaBacking::VmmGrow => {
            load_arena_users(&mut rt, &mut executor).map_err(refuse)?;
            // The warmups' frees are stream-ordered: until their work has run,
            // the memory manager counts them in use, and capture, which cannot
            // map pages, would find no room. `reallocate` gets this from
            // sizing's synchronize before it captures.
            engine_core::RuntimeBridge::synchronize_devices(&mut rt);
            // As in MAX Serve, no eager forward runs between the warmups and
            // capture. Capture records against the reserved arena's final
            // addresses, on null pages, and is measured from here: the spec
            // feed helpers it records against count with it.
            let at_capture = memory_probe::mark(&rt, devices);
            let headroom_at_capture = memory_probe::headroom(&rt, devices);
            overlap_spec(&mut rt, &mut executor).map_err(refuse)?;
            if capture {
                capture_now(&mut rt, &mut executor, kv.cache()).map_err(refuse)?;
            }
            let captured = memory_probe::measure_capture(&rt, &at_capture, &headroom_at_capture);
            memory_probe::log_shape("graph capture (before sizing)", &captured);
            let mut measurement = measurement.with_capture(&captured);
            // Capture's pool sits on a free list eager allocations never draw
            // from, so run the eager shapes again beside it, still on null
            // pages, and claim what they need now.
            if capture && measurable {
                let after_capture = memory_probe::mark(&rt, devices);
                let eager = measure(
                    &mut rt,
                    &mut executor,
                    &after_capture,
                    policy.max_prefill_tokens_per_forward(),
                    false,
                    true,
                    speculation.capabilities.mixed_verify,
                )
                .map_err(refuse)?;
                let peaks: Vec<DeviceProbe> = (eager.eager_peak_bytes.iter())
                    .map(|&bytes| DeviceProbe {
                        after_arena_peak_bytes: bytes,
                        ..DeviceProbe::default()
                    })
                    .collect();
                memory_probe::log_shape("eager shapes after capture", &peaks);
                measurement = measurement.with_eager_after_capture(&peaks);
            }
            let cache = Arc::new(
                size_in_place(&mut rt, &kv, &measurement, &at_arena, settings, claims)
                    .map_err(refuse)?,
            );
            // Sizing in place builds new pool engines under the same views,
            // so nothing is rewired, but the mirror is installed again.
            executor.install_hisparse(&mut rt);
            // The eager room is the eager claim the shapes run after capture
            // may have raised. Capture did not check it, so that the check's
            // allocation stayed out of capture's measured peak: the boot
            // checks it once warmup is done.
            let room = self::eager_room(&measurement, devices, unmeasured_peak);
            (cache, room)
        }
        KvArenaBacking::Reallocate | KvArenaBacking::StaticallySized => {
            let cache = if backing == KvArenaBacking::Reallocate {
                Arc::new(
                    size(
                        &mut rt,
                        &kv,
                        &mut executor,
                        &measurement,
                        &at_arena,
                        settings.device_memory_utilization,
                        settings.enable_dp_cross_replica_prefix_copy,
                        fallback_eager_peak,
                        settings.device_resident_bytes.is_some(),
                        claims,
                    )
                    .map_err(refuse)?,
                )
            } else {
                Arc::new(kv.cache().clone())
            };
            load_arena_users(&mut rt, &mut executor).map_err(refuse)?;
            // Capture holds the eager room free, so that, as in MAX Serve, no
            // eager forward runs between sizing the pool and capture.
            overlap_spec(&mut rt, &mut executor).map_err(refuse)?;
            if capture {
                capture_now(&mut rt, &mut executor, &cache).map_err(refuse)?;
            }
            (cache, eager_room.clone())
        }
    };
    // Sizing cuts the pool's context bound when one maximum-length request
    // does not fit it. What was built at the artifact's bound before (input
    // buffers, lookup-table width, capture keys) only overestimates it.
    let canvas = pool_max_seq_len - max_seq_len;
    let pool_len = (cache.plan().max_seq_len as usize).saturating_sub(canvas);
    if pool_len == 0 {
        return Err(refuse(format!(
            "its sized KV pool holds no request past the {canvas}-token canvas"
        )));
    }
    if pool_len < max_seq_len {
        warn!(
            target: "max.engine.memory",
            "Clamping max_length from {max_seq_len} to {pool_len}: the sized KV pool ({} huge \
             pages) holds no longer request",
            cache.plan().huge_pages,
        );
    }
    let max_seq_len = max_seq_len.min(pool_len);
    // Measured, sized, allocated: now verify the widest eager steps on the
    // allocator state serving starts from. A shape that does not fit fails
    // the boot rather than the first request that runs it.
    if measurable {
        verify_widest(
            &mut rt,
            &mut executor,
            &kv,
            &widest_request,
            &VerifyShapes {
                prefill_cap: policy.max_prefill_tokens_per_forward(),
                mixed_verify: speculation.capabilities.mixed_verify,
                utilization: settings.device_memory_utilization,
            },
        )
        .map_err(refuse)?;
    }
    if capture {
        // The timing sweep runs at the end of warmup: after capture, before
        // boot returns, on the one path the boot and its tests share.
        run_verify_cost_sweep(
            engine,
            &speculation,
            &cache,
            max_seq_len,
            settings,
            &mut executor,
            &mut rt,
        );
    } else if engine
        .speculative
        .as_ref()
        .is_some_and(|spec| spec.adaptive_verify_widths.is_some())
    {
        // No replay can time an adaptive width without capture, so the
        // choice keeps the widest width. Name that, instead of serving a
        // silently degraded ladder.
        warn!(
            "the export records an adaptive verify ladder, but this boot captures no \
             graph to replay its widths against; the choice keeps the widest width"
        );
    }
    if checks_eager_room(
        backing,
        overlap.is_some() && decoder.speculative().is_some(),
    ) {
        check_eager_room(&mut rt, &serving_room).map_err(refuse)?;
    }
    if let Some(requested) = overlap
        && decoder.speculative().is_none()
    {
        let max_tokens = max_batch_size;
        let feed = SpecFeed::artifact_plain();
        // The token feed writes the staged token input alone, which the
        // count finds on device 0.
        let destinations = executor.feed_destination_count(false).map(|_| 1);
        let feed =
            feed_model(&mut rt, requested, artifact, &feed, destinations).map_err(|why| {
                refuse(format!(
                    "overlap is on, but its {} graph cannot feed this decoder's steps: {why}",
                    GraphRole::OverlapFeed.as_str()
                ))
            })?;
        executor.overlap(&mut rt, feed, max_tokens);
    }

    let scheduler = scheduler(
        settings,
        decoder.speculative(),
        &cache,
        &checkpoint,
        &plan,
        policy,
        speculation,
        successor_replay,
        max_batch_size,
        max_seq_len,
        artifact.engine_config.max_batch_total_tokens,
        artifact.block_diffusion.clone(),
    );
    let served = Engine::from_parts(EngineParts {
        settings: EngineSettings {
            max_batch_size,
            max_seq_len,
            max_queue_size: settings.max_queue_size,
            sampler: settings.sampler.clone(),
            min_new_tokens: artifact.sampling_defaults.min_new_tokens as usize,
            media,
            overlap: overlap.is_some(),
            ep_idle_step: settings.ep_idle_step,
            // The artifact carries the block-diffusion denoiser as a
            // `block_diffusion` graph; the executor's denoise loop serves
            // every token request's canvas inside the step.
            block_diffusion: artifact.graph(GraphRole::BlockDiffusion).is_some(),
            block_diffusion_canvas_length: artifact
                .block_diffusion
                .as_ref()
                .map_or(0, |p| p.contract.canvas_length as usize),
            reasoning_token_ids: (artifact.tokenizer.as_ref())
                .and_then(|tokenizer| tokenizer.reasoning_token_ids),
            diffusion: None,
            watermark,
        },
        rt: Box::new(rt),
        executor: Box::new(executor),
        scheduler,
        kv: cache,
        eos_token_ids: checkpoint.eos_token_ids,
        vocab_size: checkpoint.vocab_size,
        speculation,
        device_ordinals: ordinals,
        host_tier: match &settings.kv_tier {
            Some(KvTier::Host(tier)) => Some(tier.clone()),
            Some(KvTier::Dkv(_)) | None => None,
        },
        transfer,
        dkv: dkv(
            artifact,
            settings,
            std::env::var(ENGINE_COMMIT_ENV)
                .ok()
                .filter(|commit| !commit.is_empty())
                .as_deref(),
        ),
    })?;
    // Last, after every part a node boots on its own: the first step runs
    // the experts' collectives, which abort on a node that is still booting.
    if engine.parallel.ep > devices {
        ep_ready::wait_for_ep_nodes(engine.parallel.ep / devices).map_err(refuse)?;
    }
    Ok(served)
}

/// The KV arena backing this boot gets (`engine_core::kv_arena`): what every
/// device offers, unless [`kv_arena::OVERRIDE_ENV`] asks for one. Logged
/// with the reason.
///
/// # Errors
/// An override the devices cannot give.
fn arena_backing(
    rt: &dyn engine_core::RuntimeBridge,
    devices: usize,
    unmeasured: bool,
) -> Result<KvArenaBacking, String> {
    let facts = kv_arena::BackingFacts {
        growable: (0..devices).map(|d| rt.supports_growable_on(d)).collect(),
        measuring: !unmeasured,
    };
    let requested = std::env::var(kv_arena::OVERRIDE_ENV).ok();
    let choice = facts.choose(requested.as_deref())?;
    info!(
        target: "max.engine.memory",
        backing = %choice.backing,
        reason = %choice.reason,
        growable = ?facts.growable,
        "KV arena backing"
    );
    Ok(choice.backing)
}

/// Sets up the chain and its verify steps' feeds,
/// so capture records its decode steps against the inputs the feed writes.
#[allow(clippy::too_many_arguments)]
fn overlap_speculative(
    rt: &mut dyn engine_core::RuntimeBridge,
    executor: &mut ModelExecutor,
    overlap: &ResolvedOverlap,
    artifact: &PipelineArtifact,
    plan: &DecoderPlan,
    speculation: &Speculation,
    per_row_verify: bool,
    shape: OverlapShape,
) -> Result<(), String> {
    let OverlapShape {
        devices,
        max_batch_size,
    } = shape;
    // The offered count the gate checks: the plan's staged destinations
    // plus the per-row flag's scores view.
    let destinations = executor.feed_destination_count(per_row_verify);
    // Every verify step rides the chain, padded to its captured shape
    // when its replicas fall short, so the feed is a boot requirement.
    let feed = spec_feed_geometry(&artifact.engine_config, plan, devices)
        .and_then(|feed| feed_model(rt, overlap, artifact, &feed, destinations))
        .map_err(|why| {
            format!(
                "overlap is on, but its {} graph cannot feed this decoder's steps: {why}",
                GraphRole::OverlapFeed.as_str()
            )
        })?;
    // The sidecar's per-row flag arms the feed's `_scores` build, whose
    // launches read the confidence pads back.
    executor.overlap_speculative(
        rt,
        feed,
        max_batch_size,
        speculation.capabilities.mixed_verify,
    );
    Ok(())
}

/// The devices and widest batch [`overlap_speculative`] sizes the chain for.
#[derive(Clone, Copy)]
struct OverlapShape {
    devices: usize,
    max_batch_size: usize,
}

/// Captures decode against `cache`'s views. Capture must leave the eager room
/// free, so a captured decode never takes an eager forward's room; `check_room`
/// says whether to check that here (`ModelExecutor::capture_decode`). A capture
/// that fails ends the process, as MAX's warmup raises: decode never falls back
/// to eager.
#[allow(clippy::too_many_arguments)]
fn capture_graphs(
    rt: &mut dyn engine_core::RuntimeBridge,
    executor: &mut ModelExecutor,
    decoder: ArtifactDecoder<'_>,
    settings: &Settings,
    plan: &DecoderPlan,
    cache: &UnifiedKvCache,
    speculation: &Speculation,
    eager_room: &[usize],
    unmeasured: bool,
    check_room: bool,
    ordinals: &[usize],
) -> Result<(), String> {
    let runner = capture_runner(
        decoder,
        settings.verify_widths.as_ref(),
        cache,
        ordinals,
        speculation,
    )?;
    executor.pin_host_inputs(plan, &decoder.artifact().engine_config.capture)?;
    match executor.capture_decode(rt, runner, eager_room, unmeasured, check_room) {
        Ok(floor) => {
            memory_probe::log_capture(rt, executor.graph_captured_count(), &floor, false);
            Ok(())
        }
        Err(why) => Err(format!("device graph capture does not serve it: {why}")),
    }
}

/// The widest eager steps [`verify_widest`] runs again.
struct VerifyShapes {
    prefill_cap: Option<usize>,
    mixed_verify: bool,
    /// `--device-memory-utilization`, for the failure's advice.
    utilization: f64,
}

/// Runs the widest eager steps again once the KV pool is allocated and decode
/// is captured, on the allocator state serving starts from, their rows on the
/// null page (`UnifiedKv::rewarm`): the widest prefill, mixed verify with the
/// prompt at the start and at the tail, the widest decode, and the widest
/// prefill filled with images. Overlap needs no second arena: a step's
/// transients are freed, ordered on the one compute stream, once the host has
/// enqueued it, before the next step allocates.
/// After each, no allocation may have fallen back to the driver past the
/// memory manager's budget. Logs the free bytes after.
///
/// # Errors
/// The first step that does not fit: the measurement missed memory it
/// needs, so the boot fails rather than the first request that runs it.
fn verify_widest(
    rt: &mut dyn engine_core::RuntimeBridge,
    executor: &mut ModelExecutor,
    kv: &UnifiedKv,
    widest_request: &[u64],
    shapes: &VerifyShapes,
) -> Result<(), String> {
    let devices = widest_request.len();
    let cap = shapes.prefill_cap;
    rt.synchronize_devices();
    kv.rewarm();
    let verify = |rt: &mut dyn engine_core::RuntimeBridge,
                  executor: &mut ModelExecutor|
     -> Result<(), String> {
        let step = |rt: &mut dyn engine_core::RuntimeBridge,
                    executor: &mut ModelExecutor,
                    name: &str,
                    run: &mut dyn FnMut(
            &mut dyn engine_core::RuntimeBridge,
            &mut ModelExecutor,
        ) -> bool| {
            verify_step(rt, executor, widest_request, shapes.utilization, name, run)
        };
        step(rt, executor, "prefill (widest)", &mut |rt, ex| {
            ex.warmup_prefill(rt, cap)
        })?;
        if shapes.mixed_verify {
            for (at, prompt_cache_len) in [("start", 0), ("tail", usize::MAX)] {
                step(
                    rt,
                    executor,
                    &format!("mixed verify (prompt at the {at})"),
                    &mut |rt, ex| ex.warmup_mixed(rt, cap, prompt_cache_len),
                )?;
            }
        }
        step(rt, executor, "decode (widest)", &mut |rt, ex| {
            ex.warmup_decode(rt)
        })?;
        step(
            rt,
            executor,
            "vision (images filling the widest prefill)",
            &mut |rt, ex| ex.warmup_vision(rt, cap),
        )?;
        Ok(())
    };
    let result = verify(rt, executor);
    kv.settle();
    rt.synchronize_devices();
    let free: Vec<usize> = (0..devices)
        .map(|d| rt.free_gpu_memory_bytes_on(d))
        .collect();
    info!(
        target: "max.engine.memory",
        verified = result.is_ok(),
        ?widest_request,
        ?free,
        "memory verify: the widest eager steps on the allocated KV pool"
    );
    result
}

/// Runs one step of [`verify_widest`]: fails when an allocation fell back to
/// the driver, past the memory manager's budget.
fn verify_step(
    rt: &mut dyn engine_core::RuntimeBridge,
    executor: &mut ModelExecutor,
    widest_request: &[u64],
    utilization: f64,
    name: &str,
    run: &mut dyn FnMut(&mut dyn engine_core::RuntimeBridge, &mut ModelExecutor) -> bool,
) -> Result<(), String> {
    rt.synchronize_devices();
    let spilled = |rt: &dyn engine_core::RuntimeBridge| -> Vec<Option<u64>> {
        (0..widest_request.len())
            .map(|d| rt.alloc_stats_on(d).map(|s| s.driver_fallback_bytes))
            .collect()
    };
    let before = spilled(&*rt);
    let ran = run(rt, executor);
    rt.synchronize_devices();
    let after = spilled(&*rt);
    for (device, (before, after)) in before.iter().zip(&after).enumerate() {
        if let (Some(before), Some(after)) = (before, after)
            && after > before
        {
            let need = widest_request.get(device).copied().unwrap_or(0) + (after - before);
            return Err(verify_failure(
                rt,
                name,
                device,
                usize::try_from(need).unwrap_or(usize::MAX),
                utilization,
            ));
        }
    }
    info!(target: "max.engine.memory", shape = name, ran, "memory verify: the step fits");
    Ok(())
}

/// The boot failure for a widest step that does not fit the allocated pool.
#[allow(clippy::cast_precision_loss)] // GiB, for the message
fn verify_failure(
    rt: &dyn engine_core::RuntimeBridge,
    name: &str,
    device: usize,
    requested: usize,
    utilization: f64,
) -> String {
    let gib = |bytes: usize| bytes as f64 / f64::from(1_u32 << 30);
    let free = rt.free_gpu_memory_bytes_on(device);
    format!(
        "memory verify failed: the {name} step needs {requested} bytes ({:.2} GiB) on \
         device {device}, but with the KV pool allocated it has {free} bytes ({:.2} GiB) \
         free. Lower \
         --device-memory-utilization (now {utilization}) to serve, and please report this as \
         a memory-estimation bug: the memory ledger sized the KV pool without room for this \
         step",
        gib(requested),
        gib(free),
    )
}

/// Whether serving must start with each device's eager room free
/// ([`check_eager_room`]): a `vmm_grow` boot, whose capture did not check it,
/// and every boot on the speculative chain (`spec_chain`), whose eager steps
/// launch behind a step in flight without a sync.
fn checks_eager_room(backing: KvArenaBacking, spec_chain: bool) -> bool {
    backing == KvArenaBacking::VmmGrow || spec_chain
}

/// Fails when a device cannot hold `eager_room` free once warmup is done:
/// the widest eager step's transients and the memory ledger's margin
/// ([`eager_room`]), which serving starts with free.
///
/// A `vmm_grow` boot backs its pool in place after capture, so the room
/// capture held must still be there. On the speculative chain an eager step
/// launches behind the step in flight without a sync, so this room is all it
/// has: its own transients reuse the ones the step in flight freed, ordered on
/// the one compute stream once the host enqueued that step, and what the step
/// in flight still holds (its outputs until it retires, the feed's few
/// tensors) comes from the margin. One room, not two, so the KV pool pays
/// nothing more. This check is the whole guarantee: a launch reads no memory
/// figure.
fn check_eager_room(
    rt: &mut dyn engine_core::RuntimeBridge,
    eager_room: &[usize],
) -> Result<(), String> {
    for (device, &bytes) in eager_room.iter().enumerate() {
        if bytes > 0
            && crate::artifact::forward::claim_device_headroom_chunked(rt, bytes, device).is_none()
        {
            return Err(format!(
                "once warmup is done, device {device} cannot hold the {} MiB eager room free \
                 (the widest eager step plus the memory ledger's margin); lower \
                 --device-memory-utilization or raise {}",
                bytes >> 20,
                engine_core::memory_ledger::MARGIN_ENV
            ));
        }
    }
    Ok(())
}

/// The environment variable that names the commit the engine image was built
/// from, which the Mach image build sets (`max/mach/docker/Dockerfile`).
const ENGINE_COMMIT_ENV: &str = "MACH_ENGINE_SHA";

/// The dKV tier `settings` ask for, keyed on the served model, the engine
/// build `engine_commit` names, and the export's checkpoint, MAX build,
/// settings and KV caches, or `None` without one. An engine whose image names
/// no commit, or an export that names no checkpoint, keys on the export
/// files, with a warning.
fn dkv(
    artifact: &PipelineArtifact,
    settings: &Settings,
    engine_commit: Option<&str>,
) -> Option<DkvParts> {
    let Some(KvTier::Dkv(dkv)) = &settings.kv_tier else {
        return None;
    };
    // The export digest is a correct key, only a narrower one, so the boot
    // goes on. A P/D hand-off has no key without a checkpoint and refuses.
    let digest = engine_commit
        .ok_or_else(|| {
            format!(
                "{ENGINE_COMMIT_ENV} is unset, so the engine cannot tell its build from another \
                 of the same MAX version"
            )
        })
        .and_then(|commit| artifact.kv_share_digest(commit));
    let kv_share_digest = digest.unwrap_or_else(|why| {
        warn!(
            "{why}. Its dKV share keys on the export files instead, so engines whose exports \
             differ, such as the expert parallel nodes of one deployment, do not read each \
             other's blocks. Peer reads across those nodes need an image that sets it"
        );
        artifact.export_digest()
    });
    Some(DkvParts {
        settings: dkv.clone(),
        model_id: settings.model_id.clone(),
        kv_share_digest,
        images: settings.images.is_some(),
    })
}

/// What a P/D role keys its hand-off on, or `None` without a role, so a
/// plain boot builds nothing for one.
fn transfer(
    decoder: ArtifactDecoder<'_>,
    settings: &Settings,
    bounds: &LayoutBounds,
) -> Result<Option<TransferParts>, String> {
    if settings.disagg.role.is_none() {
        return Ok(None);
    }
    let pipeline = if settings.disagg.pipeline_import {
        let (_, attention) = engine_kv::artifact::derive_layout(decoder.kv_cache(), bounds)
            .map_err(|e| e.to_string())?;
        Some(PipelineDecode {
            groups: attention.groups,
        })
    } else {
        None
    };
    let artifact = decoder.artifact();
    Ok(Some(TransferParts {
        model_id: artifact.transfer_model_id()?,
        page_size: decoder.kv_cache().page_size,
        dcp: artifact.transfer_dcp(),
        pipeline,
    }))
}

/// How the scheduler plans the steps of `artifact`, whose fused
/// speculative-decoding graph runs every forward when it has one, as MAX
/// Serve's does. A step with a prompt row verifies no drafts unless
/// `settings` asks for mixed verify, which verifies all of them. A step
/// reserves what MAX's KV reserve covers past what it verifies.
///
/// # Errors
/// Mixed verify or narrower verify widths for an artifact that cannot serve
/// them.
fn speculation(
    spec: Option<&EngineSpeculativeConfig>,
    kv: &KVCacheLayout,
    plan: &DecoderPlan,
    settings: &Settings,
    in_flight: bool,
) -> Result<Speculation, String> {
    if let Some(spec) = spec {
        check_spec_plan(spec, plan)?;
    }
    speculation_of(
        spec,
        kv,
        settings,
        in_flight,
        plan.input(Field::PinnedBitmask).is_some(),
        plan.input(Field::ImageEmbeddings).is_some(),
    )
}

/// [`speculation`] for a boot whose in-flight batching is on exactly where
/// `settings` asks for it (no step limits).
#[cfg(test)]
fn speculation_asked(
    spec: Option<&EngineSpeculativeConfig>,
    kv: &KVCacheLayout,
    plan: &DecoderPlan,
    settings: &Settings,
) -> Result<Speculation, String> {
    speculation(spec, kv, plan, settings, settings.enable_in_flight_batching)
}

/// Refuses a spec decoder whose graph and speculative section disagree.
fn check_spec_plan(spec: &EngineSpeculativeConfig, plan: &DecoderPlan) -> Result<(), String> {
    let k = spec.num_speculative_tokens;
    // The feed follows the section's flag but the staged views follow the plan, so the two must
    // agree.
    if plan.input(Field::DraftScores).is_some() != spec.per_row_verify {
        return Err(if spec.per_row_verify {
            "its speculative section records per_row_verify, but its spec_decoder graph takes \
             no draft_scores input for the verify feed to stage scores into; re-export the \
             artifact"
        } else {
            "its spec_decoder graph takes draft_scores, but its speculative section does not \
             record per_row_verify, the flag the verify feed stages scores under; re-export \
             the artifact"
        }
        .into());
    }
    // The score width the graph declares must be the K the section drafts:
    // a disagreement would boot and panic at the first verify step.
    if let Some(slot) = plan.input(Field::DraftScores)
        && let Some(width) =
            crate::artifact::planned_input_set::static_score_width(&plan.shapes[slot], 2)
        && width != k
    {
        return Err(format!(
            "its draft_scores input declares a static width of {width}, but its speculative \
             section drafts {k} tokens a row, which the score carrier a verify step stages \
             holds; re-export the artifact"
        ));
    }
    // Per-row verify serves only over a graph that names its confidence
    // outputs; without them every row ranks last, silently uncalibrated.
    if spec.per_row_verify
        && (plan.output_name(Field::NextDraftScores).is_none()
            || plan.output_name(Field::VerifyLengths).is_none())
    {
        return Err(
            "its speculative section records per_row_verify, but its spec_decoder graph names \
             no next_draft_scores or verify_lengths output, so no step could read the \
             confidence a per-row verify returns; re-export it with the confidence \
             outputs a per-row verify returns"
                .into(),
        );
    }
    Ok(())
}

/// Error message for `--num-speculative-tokens-mixed-batch 0`, shared
/// between [`Replicas::new`] and [`speculation_of`].
fn mixed_verify_zero_width_err(k: usize) -> String {
    format!(
        "--num-speculative-tokens-mixed-batch 0 is outside 1..={k}: a mixed step verifies \
         at least one draft"
    )
}

/// [`speculation`] for a decoder that takes a grammar bitmask when
/// `grammar_rows` and image embeddings when `vision_rows`.
fn speculation_of(
    spec: Option<&EngineSpeculativeConfig>,
    kv: &KVCacheLayout,
    settings: &Settings,
    in_flight: bool,
    grammar_rows: bool,
    vision_rows: bool,
) -> Result<Speculation, String> {
    let Some(spec) = spec else {
        if settings.mixed_verify_width.is_some() || settings.verify_widths.is_some() {
            return Err("verify widths and mixed verify need a speculative-decoding export".into());
        }
        return Ok(Speculation::default());
    };
    let k = spec.num_speculative_tokens;
    // No Mach drafter skips its forward, so an active mixed step verifies at
    // least one draft.
    if in_flight && settings.mixed_verify_width == Some(0) {
        return Err(mixed_verify_zero_width_err(k));
    }
    let mixed_width = settings.mixed_verify_width.or(spec.mixed_verify_width);
    let mixed_verify = serves_mixed_verify_with(spec, kv, settings, in_flight);
    if !mixed_verify && !settings.enable_in_flight_batching && settings.mixed_verify_width.is_some()
    {
        warn!(
            "--num-speculative-tokens-mixed-batch applies only with --enable-in-flight-batching; \
             ignoring it"
        );
    }
    let (block_reach, k_draft_reach) = spec.reach();
    Ok(Speculation {
        enabled: true,
        k,
        mixed_width: mixed_width.map_or(k, |width| width.min(k)),
        mixed_follows_schedule: mixed_width.is_none(),
        capabilities: SpecCapabilities {
            sampled_rows: spec.samples_rows(),
            grammar_rows,
            vision_rows,
            mixed_verify,
            // A graph that masks acceptance with the bitmask masks a mixed
            // step's rows with it too, prompt rows' first sampled position
            // included.
            mixed_verify_grammar: mixed_verify && grammar_rows,
            // No field of the decoder plan is a penalty input (a graph that
            // declared MAX's `LogitPenalties` would not plan), so no graph
            // applies one. A `DSpark` drafter refuses a penalized row at
            // admission; every other spec graph serves it unpenalized.
            penalty_rows: admits_unapplied_penalties(spec),
        },
        block_reach,
        k_draft_reach,
        // The sidecar's key: a per-row export's verify picks each row's
        // accepted prefix on the device, from the staged score carrier.
        per_row_verify: spec.per_row_verify,
    })
}

/// Checks `--synthetic-acceptance-length` against the length the fused graph
/// of the artifact at `artifact_dir` records ([`check_synthetic_acceptance`]),
/// `speculative` being the sidecar its decoder runs and `speculation` what
/// the boot serves of it. A step narrows the verify when its decode widths,
/// the sidecar's adaptive ladder or its mixed width verify fewer than all the
/// drafts.
///
/// # Errors
/// The flag without a speculative export, or a refusal of the shared check.
fn check_artifact_synthetic_acceptance(
    speculative: Option<&EngineSpeculativeConfig>,
    speculation: &Speculation,
    artifact_dir: &Path,
    settings: &Settings,
) -> Result<(), String> {
    let Some(spec) = speculative else {
        return match settings.synthetic_acceptance_length {
            Some(_) => {
                Err("--synthetic-acceptance-length needs a speculative-decoding export".into())
            }
            None => Ok(()),
        };
    };
    let k = speculation.k;
    let narrows_verify = narrows_decode_verify(settings, spec.adaptive_verify_widths.as_deref(), k)
        || (speculation.capabilities.mixed_verify && speculation.mixed_width < k);
    check_synthetic_acceptance(
        SyntheticAcceptance {
            requested: settings.synthetic_acceptance_length,
            recorded: spec.synthetic_acceptance_length,
            k,
            narrows_verify,
        },
        &artifact_dir.display().to_string(),
    )
}

/// Whether `spec`'s graph admits a penalized row and serves it unpenalized,
/// as MAX Serve's does. Its `DSpark` drafter refuses one instead. The method
/// name is the only drafter kind the artifact records.
fn admits_unapplied_penalties(spec: &EngineSpeculativeConfig) -> bool {
    spec.speculative_method != "dspark"
}

/// The decode verify widths, capped at the drafts the artifact makes as MAX
/// Serve's `build_depth_lookup` caps them.
fn verify_widths(settings: &Settings, k: usize) -> Option<VerifyWidthSchedule> {
    settings
        .verify_widths
        .as_ref()
        .map(|widths| widths.capped(k))
}

/// Whether any decode width source ever verifies fewer than the `k` drafts
/// a step proposes — the capped `verify_widths` schedule, or the sidecar's
/// adaptive ladder. Only such a width narrows a fed step.
fn narrows_decode_verify(settings: &Settings, ladder: Option<&[usize]>, k: usize) -> bool {
    engine_core::verify_width::narrows_below_k(verify_widths(settings, k).as_ref(), ladder, k)
}

/// Why `spec`'s verify cannot take a prefill row over `kv`, `None` when it
/// can.
fn mixed_verify_blocker(
    spec: &EngineSpeculativeConfig,
    kv: &KVCacheLayout,
) -> Option<&'static str> {
    if !spec.verify_takes_prefill_rows {
        return Some("does not take a prefill row (`verify_takes_prefill_rows`)");
    }
    let recurrent = (kv.caches.iter()).any(|cache| matches!(cache, KVCache::Recurrent(_)));
    (recurrent && !spec.verify_commits_long_rows)
        .then_some("does not commit a long row in its recurrent cache (`verify_commits_long_rows`)")
}

/// Whether a boot with `in_flight` batching serves mixed verify on `spec`
/// over `kv`: the verify supports it ([`supports_mixed_verify`]). Mixed
/// verify is never on where in-flight batching is off, so an unmixed boot
/// pays none of its costs.
fn serves_mixed_verify_with(
    spec: &EngineSpeculativeConfig,
    kv: &KVCacheLayout,
    settings: &Settings,
    in_flight: bool,
) -> bool {
    in_flight && supports_mixed_verify(spec, kv, settings)
}

/// Whether `spec` over `kv` can verify drafts on a mixed step under
/// `settings`: its verify takes the prompt rows ([`mixed_verify_blocker`]),
/// and the mixed width is not zero.
fn supports_mixed_verify(
    spec: &EngineSpeculativeConfig,
    kv: &KVCacheLayout,
    settings: &Settings,
) -> bool {
    mixed_verify_blocker(spec, kv).is_none()
        && settings.mixed_verify_width.or(spec.mixed_verify_width) != Some(0)
}

/// Whether the executor replays each cached prompt row's boundary token,
/// which mixed verify and the export's fact both gate.
///
/// # Errors
/// A decoder that takes M-RoPE position ids or a token lookback, which the
/// replay does not rebuild: it moves a row's boundary back one token, and
/// the lookback the scheduler built ends at the original boundary.
fn successor_replay(
    spec: Option<&EngineSpeculativeConfig>,
    speculation: &Speculation,
    plan: &DecoderPlan,
) -> Result<bool, String> {
    if !speculation.capabilities.mixed_verify || !spec.is_some_and(|spec| spec.successor_replay) {
        return Ok(false);
    }
    if plan.input(Field::PositionIds).is_some() {
        return Err(
            "its decoder takes M-RoPE position ids, which a boundary replay does not rebuild; \
             drop --enable-in-flight-batching"
                .into(),
        );
    }
    if plan.input(Field::LookbackTokens).is_some() {
        return Err(format!(
            "its decoder takes {}, which a boundary replay does not rebuild; drop \
             --enable-in-flight-batching",
            Field::LookbackTokens
        ));
    }
    Ok(true)
}

/// The attention replicas a boot serves and whether its steps mix prompts
/// into decode, for [`scheduling`].
#[derive(Clone, Copy)]
struct Replicas {
    count: usize,
    /// Whether a step carries prompt rows beside decode rows. Mixed verify
    /// follows it ([`serves_mixed_verify_with`]).
    in_flight: bool,
}

impl Replicas {
    /// `count` replicas of a boot that speculates with `spec` over `kv`, or
    /// does not, under `settings` and the graph's step `limits`. In-flight
    /// batching is off by default on every boot, regardless of replica count
    /// or speculation; when requested on a speculative boot, mixed verify
    /// follows it wherever the verify supports it. Step limits rule mixed
    /// steps out, so in-flight batching is off under them.
    ///
    /// # Errors
    /// In-flight batching asked for on a speculative boot whose verify cannot
    /// serve mixed verify (regardless of overlap).
    fn new(
        count: usize,
        spec: Option<&EngineSpeculativeConfig>,
        kv: &KVCacheLayout,
        settings: &Settings,
        limits: Option<&StepLimits>,
    ) -> Result<Self, String> {
        let requested = settings.enable_in_flight_batching;
        if requested && limits.is_some() {
            warn!(
                "the graphs declare step limits, which hold no prompt beside decode rows; \
                 in-flight batching is off"
            );
            return Ok(Self {
                count,
                in_flight: false,
            });
        }
        if let Some(spec) = spec
            && requested
            && !supports_mixed_verify(spec, kv, settings)
        {
            if settings.mixed_verify_width == Some(0) {
                return Err(mixed_verify_zero_width_err(spec.num_speculative_tokens));
            }
            let why = match mixed_verify_blocker(spec, kv) {
                Some(why) => format!("its {} verify {why}", spec.speculative_method),
                None => "the artifact records a mixed verify width of 0; re-export it without \
                     --num-speculative-tokens-mixed-batch 0, or pass \
                     --num-speculative-tokens-mixed-batch"
                    .into(),
            };
            return Err(format!(
                "--enable-in-flight-batching is set on a speculative boot, \
                 which mixes a prompt into decode rows only on a mixed verify step, but no \
                 mixed verify is in effect ({why}); drop --enable-in-flight-batching, or \
                 serve an artifact whose verify takes prompt rows"
            ));
        }
        Ok(Self {
            count,
            in_flight: requested,
        })
    }
}

/// The scheduling policy's settings: the flags', with the per-step token
/// budget the artifact was compiled for across its `replicas`, kept within
/// the steps its graph declares it runs.
fn scheduling(
    mut scheduling: DefaultSchedulingConfig,
    layout: &KVCacheLayout,
    input_tokens: usize,
    replicas: Replicas,
    block_diffusion: bool,
    max_seq_len: usize,
    limits: Option<&StepLimits>,
) -> Result<DefaultSchedulingConfig, String> {
    let Replicas {
        count: replicas,
        in_flight,
    } = replicas;
    scheduling.enable_in_flight_batching = in_flight;
    let mut budget = input_tokens;
    if let Some(limits) = limits {
        // One batch size cannot bound steps of two row widths.
        if limits.rows_by_row_tokens.len() > 1 {
            return Err(
                "its graph declares step limits with more than one tokens-per-row width, \
                 which one batch size cannot bound"
                    .into(),
            );
        }
        // No step the graph runs holds rows of unequal length, so a step
        // takes one prompt and no decode rows beside it, and a prompt
        // chunks to the one-row bound. The budget counts every replica's
        // tokens, a chunk one replica's.
        let chunk = limits
            .prompt_chunk()
            .ok_or("its graph declares step limits that hold no prompt chunk of one row")?;
        budget = budget.min(chunk.saturating_mul(replicas));
        scheduling.enable_in_flight_batching = false;
        scheduling.enable_chunked_prefill = true;
        scheduling.max_prefill_rows = Some(1);
        // One prompt a step leaves no order to choose among prompts.
        scheduling.prefill_strategy = PrefillStrategy::Fcfs;
    }
    let windowed = (layout.caches.iter().flat_map(KVCache::leaves))
        .any(|leaf| leaf.group == KVPoolGroup::SlidingWindow);
    // MAX also encodes whole prompts over a windowed cache and across data
    // parallel replicas, but the engine bounds every forward over a windowed
    // cache at the prefill budget, and splits that budget across replicas.
    if !scheduling.enable_chunked_prefill {
        if windowed && !block_diffusion {
            return Err(
                "it has a sliding-window cache, which the engine serves only with chunked \
                 prefill"
                    .into(),
            );
        }
        if replicas > 1 {
            return Err(
                "it is data parallel, which the engine serves only with chunked prefill".into(),
            );
        }
    }
    // A block-diffusion row commits its whole prompt in one encoder forward
    // (the denoise loop's uncommitted canvas writes assume it), so the
    // artifact's per-step token budget must cover the longest prompt the
    // engine admits.
    if block_diffusion && input_tokens < max_seq_len {
        return Err(format!(
            "it serves block diffusion, whose whole-prompt prefills need the \
             per-step token budget to cover --max-length: the artifact's \
             max_batch_input_tokens is {input_tokens}, below {max_seq_len}"
        ));
    }
    // The budget bounds every row's chunk, so no row needs a cap of its own.
    scheduling.ring_prefill_width = usize::MAX;
    scheduling.prefill_token_budget = budget;
    Ok(scheduling)
}

/// The handshake `decoder`'s expert dispatch reads, from running its
/// `ep_init` graph once, or `None` when the decoder takes no EP counters: it
/// dispatches no experts across devices, or reduces their outputs with an
/// allreduce instead.
pub(crate) fn ep_handshake(
    rt: &mut RuntimeBridge,
    decoder: ArtifactDecoder<'_>,
    plan: &DecoderPlan,
    devices: usize,
) -> Result<Option<EpHandshake>, String> {
    let Some(counters) = plan.input(Field::AtomicCounters) else {
        return Ok(None);
    };
    let init = decoder
        .graph(GraphRole::EpInit)
        .ok_or("its decoder dispatches experts across devices, but it records no ep_init graph")?;
    // int32 counters, whose size the decoder declares.
    let counter_elems = plan
        .static_bytes(counters)
        .filter(|bytes| *bytes > 0 && bytes % 4 == 0)
        .and_then(|bytes| usize::try_from(bytes / 4).ok())
        .ok_or("its decoder takes no static int32 EP counters")?;
    run_ep_init(rt, &init.path()?, devices, counter_elems)
        .map(Some)
        .map_err(|e| format!("its EP init handshake failed: {e}"))
}

/// The regions of the collective group the decoder's collectives read, from
/// running the artifact's `collective_init` graph once, or `None` when the
/// decoder declares no `collective_regions` inputs.
fn collective_regions(
    rt: &mut dyn engine_core::RuntimeBridge,
    artifact: &PipelineArtifact,
    plan: &DecoderPlan,
    devices: usize,
) -> Result<Option<CollectiveRegions>, String> {
    if plan.input(Field::CollectiveRegionData).is_none() {
        return Ok(None);
    }
    let init = artifact
        .graph(GraphRole::CollectiveInit)
        .ok_or("its decoder reads collective regions, but it records no collective_init graph")?;
    run_collective_init(rt, &init.path()?, devices)
        .map(Some)
        .map_err(|e| format!("its collective init failed: {e}"))
}

/// Whether the boot captures decode when `asked`: never for graphs that
/// declare step limits ([`EngineConfig::captures`]), which decode eagerly
/// whatever the flags ask, as a no-op with a log line.
pub(crate) fn capture_asked(asked: bool, engine: &EngineConfig) -> bool {
    if asked && !engine.captures() {
        info!(
            "the graphs declare step limits, which pad each step on the host; device graph \
             capture is off and decode runs eagerly"
        );
        return false;
    }
    asked
}

/// Whether the serving devices can capture at all: only CUDA and HIP have a
/// graph builder, so a Metal or host boot decodes eagerly whatever the flags
/// ask, as a no-op with a log line. A device the driver cannot name is left
/// to the later paths that open it.
fn capture_serves_on(host: bool, ordinals: &[usize]) -> bool {
    if host {
        info!(
            "the graphs run on the CPU, which has no device graph builder; device graph \
             capture is off and decode runs eagerly"
        );
        return false;
    }
    for &ordinal in ordinals {
        let Some(api) = engine_rt::accelerator_api(ordinal) else {
            continue;
        };
        if api != "cuda" && api != "hip" {
            info!(
                "accelerator {ordinal} runs {api}, which has no device graph builder; \
                 device graph capture is off and decode runs eagerly"
            );
            return false;
        }
    }
    true
}

/// Why a captured verify step could take the prefill context parallel path,
/// if it could: a captured graph replays the decode context parallel path,
/// so no captured verify row may be wider than the rows per request that
/// keep a step off PCP.
fn pcp_capture_blocker(
    engine: &EngineConfig,
    speculative: Option<&EngineSpeculativeConfig>,
) -> Option<&'static str> {
    let (Some(pcp), Some(spec)) = (&engine.prefill_context_parallel, speculative) else {
        return None;
    };
    (spec.num_speculative_tokens + 1 > pcp.min_rows_per_request).then_some(
        "its verify rows are wider than the rows per request that keep a step off \
         prefill context parallelism, which a captured verify step cannot take",
    )
}

/// Why the decode of a decoder that runs `speculative` does not capture, if
/// it does not: its decoder reads a host input the shape does not determine
/// ([`crate::artifact::capture::capture_blocker`]).
pub(crate) fn capture_refusal(
    engine: &EngineConfig,
    speculative: Option<&EngineSpeculativeConfig>,
    plan: &DecoderPlan,
) -> Option<String> {
    if let Some(why) = crate::artifact::capture::capture_blocker(plan, &engine.capture) {
        return Some(why);
    }
    pcp_capture_blocker(engine, speculative).map(Into::into)
}

/// The timing sweep's knobs, derived as the boot runs it: the ladder's
/// presence and floor from the artifact, the cost context length from the
/// settings' knob (the default 8192 without a flag — the artifact records
/// none), the engine's and the pool's max sequence lengths, and the write
/// room a timing replay leaves — the drafts it verifies plus the reach of
/// the drafter past them.
pub(crate) fn verify_cost_sweep(
    engine: &EngineConfig,
    speculation: &Speculation,
    cache: &UnifiedKvCache,
    max_seq_len: usize,
    settings: &Settings,
) -> crate::artifact::verify_cost_sweep::VerifyCostSweep {
    crate::artifact::verify_cost_sweep::VerifyCostSweep {
        adaptive: engine
            .speculative
            .as_ref()
            .is_some_and(|spec| spec.adaptive_verify_widths.is_some()),
        floor: engine
            .speculative
            .as_ref()
            .and_then(|spec| spec.adaptive_verify_min_batch_size)
            .unwrap_or(1),
        cost_context_length: settings
            .cost_context_length
            .unwrap_or(DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH),
        max_seq_len,
        plan_max_seq_len: cache.plan().max_seq_len as usize,
        timing_reserve: speculation.k + speculation.draft_reach(),
    }
}

/// The boot's timing sweep, the one path the boot and its tests run: the
/// knobs the boot derives ([`verify_cost_sweep`]), the sweep over them,
/// and the costs it leaves in the executor's `captured_verify_costs`
/// storage — the table the driver's seam hands the scheduler's width
/// choice — with the table and any width it left untimed logged.
pub(crate) fn run_verify_cost_sweep(
    engine: &EngineConfig,
    speculation: &Speculation,
    cache: &UnifiedKvCache,
    max_seq_len: usize,
    settings: &Settings,
    executor: &mut ModelExecutor,
    rt: &mut dyn engine_core::RuntimeBridge,
) -> Vec<CapturedVerifyCost> {
    let sweep = verify_cost_sweep(engine, speculation, cache, max_seq_len, settings);
    let costs = executor.sweep_verify_costs(rt, &sweep);
    log_captured_verify_costs(engine, &costs);
    engine_core::warn_short_cost_lengths(
        &costs,
        sweep.cost_context_length,
        sweep.max_seq_len,
        sweep.plan_max_seq_len,
        sweep.timing_reserve,
    );
    engine_core::warn_mixed_cost_lengths(&costs);
    log_untimed_verify_widths(engine, &costs);
    costs
}

/// Names the widths the sweep left untimed, at the boot log the operator
/// reads first: the ladder's candidates below its widest that no replay
/// timed. An untimed width is never chosen — the controller drops it — so
/// the gap is named, not silent; the scheduler names it again when the
/// driver's seam hands it the table.
pub(crate) fn log_untimed_verify_widths(engine: &EngineConfig, costs: &[CapturedVerifyCost]) {
    let Some(widths) = engine
        .speculative
        .as_ref()
        .and_then(|spec| spec.adaptive_verify_widths.as_deref())
    else {
        return;
    };
    let Some(&widest) = widths.last() else {
        return;
    };
    let untimed: Vec<usize> = widths
        .iter()
        .copied()
        .filter(|&width| {
            width < widest
                && !costs
                    .iter()
                    .any(|cost| cost.width == width && cost.step_time_s.is_some())
        })
        .collect();
    if !untimed.is_empty() {
        warn!(
            ?untimed,
            "no boot replay timed these adaptive widths; the choice drops them"
        );
    }
}

/// Logs the captured-cost table the sweep left in the executor's storage —
/// the table the driver's seam hands the scheduler's width choice. A ladderless
/// boot sweeps nothing and logs no table.
pub(crate) fn log_captured_verify_costs(engine: &EngineConfig, costs: &[CapturedVerifyCost]) {
    if engine
        .speculative
        .as_ref()
        .is_none_or(|spec| spec.adaptive_verify_widths.is_none())
        || costs.is_empty()
    {
        return;
    }
    engine_core::log_captured_verify_costs(costs);
}

/// The capture runner over `cache`'s KV tree: every row count up to the
/// export's capture cap, at every verify width the export records and the
/// operator's `schedule` picks (plain decode's 0 without speculative
/// decoding), up to the furthest a served step reaches (`capture::top_probe`,
/// with the fed margin the chain set).
///
/// Under the sidecar's adaptive ladder the plan is floor-aware, keyed on
/// per-replica rows: at the ladder's floor and above it captures the union's
/// widths plus the mixed width a mixed step runs at, and below it only K —
/// the controller has no costs to compare, so it never narrows — and the
/// mixed width, which a mixed step runs at any batch size. Without a ladder
/// the plan is the union at every row count.
pub(crate) fn capture_runner(
    decoder: ArtifactDecoder<'_>,
    schedule: Option<&VerifyWidthSchedule>,
    cache: &UnifiedKvCache,
    ordinals: &[usize],
    speculation: &Speculation,
) -> Result<crate::artifact::capture::CaptureRunner, String> {
    let engine = &decoder.artifact().engine_config;
    let attention = cache
        .attention()
        .ok_or("device graph capture needs an attention cache")?;
    let qualified = attention.groups.iter().any(|g| {
        g.quant != KvQuant::Scales
            && matches!(
                g.attn,
                KvAttn::Mha {
                    q_heads: Some(_),
                    ..
                }
            )
    }) && supports_d64_capture(ordinals, cache.sm_count())?;
    let tree = engine_kv::KvTree::new(decoder.kv_cache(), attention, cache.sm_count(), qualified)
        .map_err(|e| format!("device graph capture does not serve it: {e}"))?;
    let (mut widths, draft_q) = match decoder.speculative() {
        Some(spec) => {
            let mut widths = spec.verify_widths.clone();
            if let Some(schedule) =
                schedule.map(|schedule| schedule.capped(spec.num_speculative_tokens))
            {
                widths.extend((1..=engine.total_max_batch_size()).map(|b| schedule.width_for(b)));
            }
            widths.sort_unstable();
            widths.dedup();
            (widths, Some(spec.draft_query_len))
        }
        None => (vec![0], None),
    };
    // The ladder floors the plan on per-replica rows: below the floor the
    // controller keeps K, so only the union's widths plus the mixed width capture.
    let (floor, below) = match decoder.speculative() {
        Some(spec) if spec.adaptive_verify_widths.is_some() => {
            let mut below = vec![speculation.k];
            if speculation.capabilities.mixed_verify {
                widths.push(speculation.mixed_width);
                below.push(speculation.mixed_width);
                widths.sort_unstable();
                widths.dedup();
                below.sort_unstable();
                below.dedup();
            }
            (spec.adaptive_verify_min_batch_size.unwrap_or(1), below)
        }
        _ => (1, Vec::new()),
    };
    let top = crate::artifact::capture::top_probe(
        engine.max_length,
        widths
            .iter()
            .chain(below.iter())
            .copied()
            .max()
            .unwrap_or(0),
        attention
            .drafts
            .map_or(0, |drafts| drafts.num_draft_tokens as usize),
        cache.fed_margin() as usize,
    );
    // A per-row export's graph gives a verify row up to K + 1 query rows,
    // so its capture bounds the verify shapes' query there.
    let per_row_query = speculation.per_row_verify.then(|| speculation.k + 1);
    Ok(crate::artifact::capture::CaptureRunner::new(
        tree,
        engine.replicas(),
        engine.max_batch_size,
        widths,
        draft_q,
        top,
    )
    .with_per_row_query(per_row_query)
    .with_floor(floor, below))
}

fn supports_d64_capture(ordinals: &[usize], cache_sm_count: usize) -> Result<bool, String> {
    let mut common = D64Seen::None;
    for &ordinal in ordinals {
        let api = engine_rt::accelerator_api(ordinal)
            .ok_or_else(|| format!("accelerator {ordinal} cannot be opened or reports no API"))?;
        let facts = d64_capture_geometry(
            &api,
            || engine_rt::accelerator_geometry(ordinal),
            cache_sm_count,
            common,
        )
        .map_err(|e| format!("accelerator {ordinal} {e}"))?;
        common = common.saw(facts);
    }
    Ok(common.geometry().is_some())
}

type D64Geometry = ((u32, u32), usize);

/// What the ordinals seen so far agree on: none seen, none qualified, or
/// the one qualified geometry they share.
#[derive(Clone, Copy, Debug, PartialEq)]
enum D64Seen {
    None,
    Unqualified,
    One(D64Geometry),
}

impl D64Seen {
    fn saw(self, facts: Option<D64Geometry>) -> Self {
        match (self, facts) {
            (_, Some(facts)) => Self::One(facts),
            (Self::None | Self::Unqualified | Self::One(_), None) => Self::Unqualified,
        }
    }

    fn agrees(self, facts: Option<D64Geometry>) -> bool {
        match (self, facts) {
            (Self::None, _) | (Self::Unqualified, None) => true,
            (Self::One(previous), Some(facts)) => previous == facts,
            (Self::Unqualified, Some(_)) | (Self::One(_), None) => false,
        }
    }

    fn geometry(self) -> Option<D64Geometry> {
        match self {
            Self::One(facts) => Some(facts),
            Self::None | Self::Unqualified => None,
        }
    }
}

/// The device's depth-64 capture geometry, `None` when the split model does
/// not cover it. `read` runs only on the modeled API, because a driver may
/// report no architecture version for another.
fn d64_capture_geometry(
    api: &str,
    read: impl FnOnce() -> Result<((u32, u32), usize), String>,
    cache_sm_count: usize,
    common: D64Seen,
) -> Result<Option<D64Geometry>, String> {
    let facts = if api == engine_kv::dispatch::WS_D64_API {
        let (version, count) = read().map_err(|e| format!("cannot report its geometry: {e}"))?;
        let qualified = engine_kv::dispatch::ws_d64_models_chip(version, count);
        if qualified && count != cache_sm_count {
            return Err(format!("has {count} SMs, cache uses {cache_sm_count}"));
        }
        qualified.then_some((version, count))
    } else {
        None
    };
    if !common.agrees(facts) {
        return Err("has inconsistent depth-64 capture geometry".into());
    }
    Ok(facts)
}

/// Why overlap cannot serve the decoder `plan` lays out, if it cannot.
///
/// A speculative-decoding graph overlaps its context steps on the context
/// chain, which feeds nothing, and its verify steps there too once
/// [`feed_model`] loads the helper that feeds them. A draft that samples its
/// proposals overlaps too: each step's distributions stay in its own output,
/// which the step that verifies them reads while it is in flight, and the KV
/// sizing counts the one a step holds past its forward, one per replica for a
/// graph that keeps them per data-parallel replica.
///
/// Otherwise the chain feeds a sampled token per row, and the feed
/// writes one token input, so a decoder that takes a copy per device or
/// replica is out. Either way the feed writes int64 token and draft ids, so
/// a decoder that takes narrower ones is out.
///
/// A decoder that reads a host token lookback overlaps only as a speculative
/// graph that takes a lookback source: a verify step's row still in flight
/// then reads the history its previous step recorded. The plain chain stages
/// no source, so its rows in flight would read a host lookback that misses
/// the tokens only the device knows.
fn overlap_blocker(
    speculative: Option<&EngineSpeculativeConfig>,
    plan: &DecoderPlan,
) -> Option<String> {
    if plan.input(Field::LookbackTokens).is_some() {
        if speculative.is_none() {
            return Some(format!(
                "its decoder reads a host {}, which the plain chain cannot stage for a row \
                 still in flight",
                Field::LookbackTokens
            ));
        }
        if plan.input(Field::LookbackSource).is_none() {
            return Some(format!(
                "its decoder reads a host {} without a {}, so a verify row still in flight \
                 would read a stale one",
                Field::LookbackTokens,
                Field::LookbackSource
            ));
        }
    }
    if let Some(slot) = (plan.inputs.iter()).find(|slot| {
        matches!(slot.field, Field::Tokens | Field::DraftTokens) && slot.dtype != "int64"
    }) {
        return Some(format!(
            "its decoder takes {} {}; the realize writes int64",
            slot.dtype, slot.field
        ));
    }
    if speculative.is_some() {
        return None;
    }
    let tokens = (plan.inputs.iter())
        .filter(|slot| slot.field == Field::Tokens)
        .count();
    (tokens != 1).then(|| format!("its decoder takes {tokens} token inputs; overlap feeds one"))
}

/// Why an overlapped boot refuses a decoder overlap cannot feed
/// ([`overlap_blocker`]), whether overlap was named or defaulted on: there is
/// no synchronous engine to step aside to.
fn overlap_refusal(
    overlapped: bool,
    speculative: Option<&EngineSpeculativeConfig>,
    plan: &DecoderPlan,
) -> Option<String> {
    let why = overlap_blocker(speculative, plan).filter(|_| overlapped)?;
    Some(format!(
        "overlap is on, but {why}; serve it with --no-overlap"
    ))
}

/// Why an overlapped boot refuses a sampler its graph places on the host.
/// Overlap chains the sampler onto the forward's device logits, which a host
/// sampler cannot read.
fn host_sampler_overlap_refusal(overlapped: bool, artifact: &PipelineArtifact) -> Option<String> {
    let sampler = artifact.sampler().ok().filter(|_| overlapped)?;
    (sampler_placement(sampler) == SamplerPlacement::Host).then(|| {
        "overlap is on, but its sampler graph runs on the host and cannot chain onto the \
         forward's device logits; serve it with --no-overlap"
            .to_owned()
    })
}

/// The overlap feed, loaded and checked as the build `feed` lays out for this
/// decoder.
///
/// # Errors
/// Why the feed does not serve this decoder: the decoder does not stage the
/// inputs it writes, or the graph does not load or is not the one this
/// decoder needs.
fn feed_model(
    rt: &mut dyn engine_core::RuntimeBridge,
    overlap: &ResolvedOverlap,
    artifact: &PipelineArtifact,
    feed: &SpecFeed,
    destinations: Option<usize>,
) -> Result<FeedModel, String> {
    check_destinations(feed, destinations)?;
    let path = &overlap.feed_mef;
    if !std::path::Path::new(path).is_file() {
        return Err(format!("{path} is not a file"));
    }
    let declared = (artifact.graph(GraphRole::OverlapFeed)).map(|graph| graph.inputs.len());
    check_feed(feed, |submodel| {
        declared.filter(|_| submodel == feed.submodel)
    })?;
    let model = FeedModel::try_load(rt, path, FeedLayout::from(feed))?;
    info!(path, submodel = %feed.submodel, "overlap: in-place feed MEF loaded");
    Ok(model)
}

/// Whether the helper `count_of` reads is `feed`'s.
fn check_feed(feed: &SpecFeed, count_of: impl Fn(&str) -> Option<usize>) -> Result<(), String> {
    feed.check(count_of)
}

/// Whether the staged inputs the feed writes exist: `destinations` is how
/// many views the input set offers it, `None` when a token or draft input is
/// not staged on device 0, or a cache-length input is staged nowhere or in no
/// KV group. The helper writes one view per input it declares ahead of the
/// previous step's outputs.
fn check_destinations(feed: &SpecFeed, destinations: Option<usize>) -> Result<(), String> {
    let wanted = feed.destinations();
    match destinations {
        None => Err(
            "its decoder does not stage the token input (and any draft and position inputs) \
             on device 0 and a cache-length input in a KV group on every device"
                .into(),
        ),
        Some(views) if views != wanted => Err(format!(
            "its decoder offers the feed {views} staged inputs, not the {wanted} the helper \
             writes"
        )),
        Some(_) => Ok(()),
    }
}

/// The feed `plan`'s speculative decoder needs: the artifact's
/// `overlap_feed` role, and the arity its graph declares.
///
/// A context length or total length the host sums is a bound, which the
/// staging widens by the fed margin on every row, as MAX Serve's overlap
/// counts every in-flight draft as accepted
/// (`in_flight_draft_placeholders`) and a captured replay stages it at the
/// shape's cache bound.
///
/// The helper always slices its rows by the replica bounds, which bump each
/// device's lengths by its own replica's rows ([`check_replicas`]).
///
/// # Errors
/// A decoder the feed cannot write: it takes item positions the host
/// computes from lengths a step behind, lacks the staged token, draft and
/// cache-length inputs the feed's destinations are, splits its rows other
/// than the DP build does, or emits outputs the feed cannot read.
fn spec_feed_geometry(
    engine: &EngineConfig,
    plan: &DecoderPlan,
    devices: usize,
) -> Result<SpecFeed, String> {
    if plan.input(Field::ItemPositionIds).is_some() {
        return Err(
            "its decoder takes item position ids, which the host computes from lengths a step \
             behind"
                .into(),
        );
    }
    let count = |field| {
        plan.inputs
            .iter()
            .filter(|slot| slot.field == field)
            .count()
    };
    if count(Field::Tokens) != 1 || count(Field::DraftTokens) != 1 {
        return Err("its decoder does not take one token and one draft input".into());
    }
    let lengths = count(Field::CacheLengths);
    if lengths == 0 || lengths % devices != 0 {
        return Err(format!(
            "its decoder takes {lengths} cache-length inputs over {devices} devices"
        ));
    }
    let replicas = engine.replicas();
    check_feed_sources(plan)?;
    if replicas > 1 {
        check_replicas(plan, devices, replicas)?;
    }
    // 3-axis positions, which the host computes from the same lengths a step
    // behind as the cache lengths, advance with them.
    let positions = usize::from(plan.input(Field::PositionIds).is_some());
    // A per-row export's realize helpers are the `_scores` builds, so the
    // count the load-time gate checks carries the scatter's two inputs.
    let per_row = engine
        .speculative
        .as_ref()
        .is_some_and(|spec| spec.per_row_verify);
    // The artifact's `destinations` parameter is the base count: the flag
    // lands the scores view itself, so the count asks for no scores view.
    Ok(SpecFeed::artifact(
        crate::artifact::planned_input_set::feed_destination_count(true, lengths, positions, false),
        replicas,
        per_row,
    ))
}

/// Whether a data-parallel decoder splits its rows the way the DP build
/// bumps them: `replicas` replicas over equal runs of `devices`, the run a
/// device's cache lengths are staged for, and the replica row bounds as an
/// input the step stages. That input is what orders a batch's rows by
/// replica, and the feed slices them by the same bounds; the plan already
/// sized it for `replicas`.
fn check_replicas(plan: &DecoderPlan, devices: usize, replicas: usize) -> Result<(), String> {
    if !devices.is_multiple_of(replicas) {
        return Err(format!(
            "its {replicas} data-parallel replicas do not split its {devices} devices evenly"
        ));
    }
    if plan.input(Field::DataParallelSplits).is_none() {
        return Err(
            "its data-parallel decoder takes no replica row bounds, which the feed slices each \
             replica's rows by"
                .into(),
        );
    }
    Ok(())
}

/// Whether the outputs the feed reads from the step in flight are the ones
/// the helper declares: on device 0, an int64 value per row for the accepted
/// counts, an int32 value per row for the next tokens, and int32 drafts, a row
/// of them per row. The runtime rejects any other input, and a spec boot exits
/// on a failed step.
fn check_feed_sources(plan: &DecoderPlan) -> Result<(), String> {
    for (field, rank, expected) in [
        (Field::NumAccepted, 1, "int64"),
        (Field::NextTokens, 1, "int32"),
        (Field::NextDraftTokens, 2, "int32"),
    ] {
        let dtype = plan.output(field).and_then(|slot| {
            let slot = &plan.outputs[slot];
            (slot.device == engine_batch::Device::Gpu(0)).then_some(slot.dtype.as_str())
        });
        if dtype != Some(expected) || plan.output_rank(field) != Some(rank) {
            return Err(format!(
                "its {field} output is not the rank-{rank} {expected} tensor on gpu:0 the feed reads"
            ));
        }
    }
    Ok(())
}

/// The refusals and the unrecorded-mode warning that need only the artifact
/// and the settings, so they land before any weight or MEF loads.
fn preflight(artifact: &PipelineArtifact, settings: &Settings) -> Result<(), String> {
    let refuse = |e: String| format!("pipeline artifact {}: {e}", artifact.dir.display());
    settings
        .sampler
        .validate()
        .map_err(|e| refuse(e.to_string()))?;
    let engine = &artifact.engine_config;
    if let Some(why) = refusal(
        engine,
        settings,
        artifact.block_diffusion.is_some(),
        artifact.logit_row_kind,
    ) {
        return Err(refuse(why));
    }
    if let Some(why) = disagg_refusal(artifact, settings) {
        return Err(refuse(why));
    }
    if let Some(why) = sparse_offload_refusal(artifact, settings) {
        return Err(refuse(why));
    }
    let speculative = artifact.decoder().speculative();
    if let Some(why) = drafter_checkpoint_refusal(speculative, settings) {
        return Err(refuse(why));
    }
    if let Some(refusal) = unserved_sampling(speculative, settings.sampler.temperature) {
        return Err(refuse(refusal));
    }
    if speculative.is_some() && settings.sampler.min_p > 0.0 {
        return Err(refuse(format!(
            "no speculative graph applies min_p, so --min-p {} would refuse every sampled \
             request that keeps the default: drop --min-p or disable speculative decoding",
            settings.sampler.min_p
        )));
    }
    if let Some(refusal) = repetition_penalty_refusal(artifact) {
        return Err(refuse(refusal));
    }
    #[allow(clippy::float_cmp)] // `1` is the API's exact no-op sentinel.
    let spec_ignores_default =
        artifact.sampling_defaults.repetition_penalty != 1.0 && speculative.is_some();
    if spec_ignores_default {
        warn!(
            repetition_penalty = artifact.sampling_defaults.repetition_penalty,
            "pipeline artifact: the default repetition penalty is not applied on a \
             speculative graph, whose fused graphs take no penalty inputs"
        );
    }
    let min_tokens = artifact.sampling_defaults.min_new_tokens;
    if min_tokens > 0 && speculative.is_some() {
        return Err(refuse(format!(
            "its sampling_defaults.min_new_tokens is {min_tokens}, which a speculative graph \
             does not apply: re-export without speculative decoding, or without \
             min_new_tokens in the checkpoint's generation_config.json"
        )));
    }
    if min_tokens > 0 && artifact.block_diffusion.is_some() {
        return Err(refuse(format!(
            "its sampling_defaults.min_new_tokens is {min_tokens}, which a block-diffusion \
             denoiser does not apply: re-export without min_new_tokens in the checkpoint's \
             generation_config.json"
        )));
    }
    if min_tokens > 0 && !artifact.engine_config.sampling.enable_min_tokens {
        return Err(refuse(format!(
            "its sampling_defaults.min_new_tokens is {min_tokens}, but the sampler was \
             exported without enable_min_tokens: re-export the artifact"
        )));
    }
    // Synthetic weights are generated from the census itself, so there is
    // no checkpoint to hold against it.
    if let Some(seed) = crate::artifact::weights::synthetic_seed()? {
        // An engine left with the variable set serves random weights.
        warn!(
            seed,
            "MACH_SYNTHETIC_WEIGHTS is set: serving random weights, not the checkpoint"
        );
        return Ok(());
    }
    // Last: the only check that reads the checkpoint, and only its headers.
    crate::artifact::weight_census::check(
        artifact.weight_census.as_ref(),
        &settings.weights_path,
        settings.draft_weights_path.as_deref(),
    )
    .map_err(refuse)
}

/// Why Hybrid `HiSparse` cannot serve this artifact with these settings, if it
/// cannot, read off the artifact. A cache MAX exported for a host mirror needs
/// one, and no other cache can take one.
fn sparse_offload_refusal(artifact: &PipelineArtifact, settings: &Settings) -> Option<String> {
    let sparse = (artifact.kv_cache.caches.iter())
        .find(|cache| cache.leaves().iter().any(|leaf| leaf.sparse_offload));
    if let Some(cache) = sparse
        && artifact.engine_config.on_host()
    {
        return Some(format!(
            "its {} cache was exported for a Hybrid HiSparse host mirror, which a CPU export \
             does not serve; re-export it without --hisparse-offload",
            cache.name()
        ));
    }
    let cache = match (sparse, settings.hisparse_host_bytes) {
        (None, None) => return None,
        (Some(cache), None) => {
            return Some(format!(
                "its {} cache was exported for a Hybrid HiSparse host mirror \
                 (max export --hisparse-offload); serve it with --hisparse-host-gb",
                cache.name()
            ));
        }
        (None, Some(_)) => {
            return Some(
                "--hisparse-host-gb is set, but no cache of it offloads to a host mirror; \
                 drop the flag or export with max export --hisparse-offload"
                    .to_owned(),
            );
        }
        (Some(cache), Some(_)) => cache,
    };
    if artifact.engine_config.parallel.dcp > 1 || matches!(cache.context_parallel(), Some(Some(_)))
    {
        return Some(
            "HiSparse does not serve decode context parallelism yet: per-rank host mirrors \
             and hot buffers are a follow-up"
                .to_owned(),
        );
    }
    if let KVCache::Mla(mla) = cache
        && mla.dtype == "float4_e2m1fn"
    {
        return Some(
            "HiSparse does not serve a packed NVFP4 latent: its per-row scales have no host \
             mirror yet"
                .to_owned(),
        );
    }
    None
}

/// The host mirror's bytes and each request's hot pages, when the artifact
/// serves Hybrid `HiSparse`: the hot pages are the hot table's static width
/// less the state page. `None` without a mirror ([`sparse_offload_refusal`]
/// settled that the flag and the cache agree).
///
/// # Errors
/// A decoder that takes no `HiSparse` tables beside a cache that offloads, the
/// reverse, or hot tables of no single static width.
fn hisparse_shape(
    artifact: &PipelineArtifact,
    plan: &DecoderPlan,
    settings: &Settings,
) -> Result<Option<(usize, u32)>, String> {
    let mut widths = (plan.inputs.iter().zip(&plan.shapes))
        .filter(|(slot, _)| slot.field == Field::HiSparseHotTable)
        .map(|(slot, shape)| match shape.last() {
            Some(engine_batch::Dim::Static(width)) if *width > 1 => Ok(*width),
            _ => Err(format!(
                "{} is not [rows, hot_pages + 1] at a static width",
                slot.path
            )),
        });
    let hot_width = widths.next().transpose()?;
    for width in widths {
        if Some(width?) != hot_width {
            return Err("its HiSparse hot tables disagree on their width".to_owned());
        }
    }
    let offloads = (artifact.kv_cache.caches.iter())
        .any(|cache| cache.leaves().iter().any(|leaf| leaf.sparse_offload));
    match (hot_width, offloads, settings.hisparse_host_bytes) {
        (None, false, _) => Ok(None),
        (Some(_), false, _) => Err(
            "its decoder takes HiSparse tables, but no cache offloads to a host mirror".to_owned(),
        ),
        (None, true, _) => Err(
            "a cache offloads to a HiSparse host mirror, but its decoder takes no HiSparse \
             tables"
                .to_owned(),
        ),
        (Some(width), true, Some(host_bytes)) => {
            let hot_pages = u32::try_from(width - 1)
                .map_err(|_| format!("its HiSparse hot tables are {width} wide, past u32"))?;
            Ok(Some((host_bytes, hot_pages)))
        }
        (Some(_), true, None) => Err("a HiSparse export needs --hisparse-host-gb".to_owned()),
    }
}

/// Why this artifact's drafter cannot load, if it cannot: a drafter it does
/// not ship reads a checkpoint of its own, never the target's.
fn drafter_checkpoint_refusal(
    speculative: Option<&EngineSpeculativeConfig>,
    settings: &Settings,
) -> Option<String> {
    let spec = speculative?;
    (spec.drafter_checkpoint && settings.draft_weights_path.is_none()).then(|| {
        format!(
            "its speculative method {:?} loads its drafter from a checkpoint of its own; \
             pass --spec-model-path naming that checkpoint",
            spec.speculative_method
        )
    })
}

/// Why a CPU export cannot serve with `settings`, if it cannot. The host
/// runtime opens one CPU device, so an export that plans for more devices or
/// replicas would plan over devices it does not have. A KV tier and a P/D
/// hand-off move blocks between host memory and GPU arenas, and a
/// `HiSparse` mirror pages a host cache into GPU hot buffers; a CPU boot opens
/// no GPU: its device ordinals are empty.
fn host_refusal(engine: &EngineConfig, settings: &Settings) -> Option<&'static str> {
    if !engine.on_host() {
        return None;
    }
    if engine.devices.len() != 1 || engine.replicas() > 1 {
        return Some(
            "a CPU export serves on the one host device; re-export it for a single CPU device \
             at data_parallel_degree 1",
        );
    }
    if settings.kv_tier.is_some() {
        return Some(
            "a CPU export keeps its KV in host memory already and has no GPU arena for a KV \
             tier to back; serve it without --host-offload-max-gb and --dkv-endpoint",
        );
    }
    if settings.hisparse_host_bytes.is_some() {
        return Some(
            "a CPU export keeps its KV in host memory already and has no GPU hot buffers for \
             a HiSparse mirror to page into; re-export it without --hisparse-offload and \
             serve it without --hisparse-host-gb",
        );
    }
    settings.disagg.role.map(|_| {
        "a CPU export has no GPU KV for a P/D hand-off to move; serve it without \
         --disagg-role"
    })
}

/// Why this path does not serve `engine` with `settings`, if it does not.
fn refusal(
    engine: &EngineConfig,
    settings: &Settings,
    block_diffusion: bool,
    logit_row_kind: Option<LogitRows>,
) -> Option<String> {
    if let Some(feature) = unserved(engine, logit_row_kind) {
        return Some(format!(
            "it was exported with {feature}, which this path does not serve yet"
        ));
    }
    if let Some(why) = host_refusal(engine, settings) {
        return Some(why.into());
    }
    // A per-row export without a narrowing width would stage a zero
    // carrier into the score inputs.
    if let Some(spec) = &engine.speculative
        && spec.per_row_verify
        && !narrows_decode_verify(
            settings,
            spec.adaptive_verify_widths.as_deref(),
            spec.num_speculative_tokens,
        )
    {
        return Some(
            "it was exported with per-row verify, but no width below its drafts \
             is in effect, so its per-row graph would run at full budget on \
             every step; re-export it without per-row verify, or pass \
             --num-speculative-tokens-per-batch-size a width list that narrows"
                .into(),
        );
    }
    if let Some(why) = step_limits_conflict(engine, settings.overlap) {
        return Some(why.into());
    }
    // The denoise loop stages one replica's KV step and reads its rows by
    // batch position; a multi-replica export would mis-stage every row
    // past the first replica's. v2 slices the step per replica.
    let multi_device = engine.gpu_ordinals().is_ok_and(|o| o.len() > 1);
    // The denoise loop runs inside one engine step and its canvas writes are
    // uncommitted, so no step of it launches behind another.
    if block_diffusion && settings.overlap {
        return Some(
            "block diffusion runs its denoise loop inside one step, which overlap scheduling \
             cannot launch behind another; engine-cli serves it with overlap off"
                .into(),
        );
    }
    if block_diffusion && (engine.replicas() > 1 || multi_device) {
        return Some(
            "block diffusion serves one replica on one device; re-export it at \
             data_parallel_degree 1 on a single device"
                .into(),
        );
    }
    if settings.ep_idle_step && engine.parallel.ep <= 1 {
        return Some("--ep-idle-step needs an artifact exported with expert parallelism".into());
    }
    if let Some(why) = adaptive_refusal(
        engine
            .speculative
            .as_ref()
            .and_then(|spec| spec.adaptive_verify_widths.as_deref()),
        engine.speculative.is_some(),
        engine,
        settings,
    ) {
        return Some(why);
    }
    let tier = settings.kv_tier.as_ref()?;
    (!settings.enable_prefix_caching).then(|| {
        match tier {
            KvTier::Host(_) => {
                "a host tier needs prefix caching: the tier keys on the prefix hash chain"
            }
            KvTier::Dkv(_) => {
                "dKV needs prefix caching: the connector keys on the prefix hash chain"
            }
        }
        .into()
    })
}

/// Why `--enable-dp-cross-replica-prefix-copy` cannot serve on `rt`, if it
/// would copy and the devices have no peer access to copy over.
fn peer_copy_refusal(
    settings: &Settings,
    replicas: usize,
    only_tier_hits: bool,
    rt: &dyn engine_core::RuntimeBridge,
) -> Option<&'static str> {
    let copies = engine_kv::manager::peer_copy_off_reason(
        settings.enable_dp_cross_replica_prefix_copy,
        replicas,
        settings.enable_prefix_caching,
        only_tier_hits,
    )
    .is_none();
    (copies && !rt.peer_access_available()).then_some(
        "--enable-dp-cross-replica-prefix-copy needs peer access between the replicas' \
         devices, and the driver reports none",
    )
}

/// Why a graph that declares step limits cannot run under overlap, if it is
/// asked to: overlap feeds tokens on the device, and no test shows it serves
/// a graph that takes them on the host.
fn step_limits_conflict(engine: &EngineConfig, overlap: bool) -> Option<&'static str> {
    engine.step_limits.as_ref()?;
    overlap.then_some(
        "its graph declares step limits and takes its inputs on the host, \
         which overlap does not feed",
    )
}

/// Why the artifact's adaptive verify ladder cannot serve with `settings`:
/// the four combinations the boot refuses by name, fail-closed. `ladder` is
/// the sidecar's `adaptive_verify_widths`; `speculative` is whether the boot
/// serves the export's speculative decoding; `engine` says whether the
/// graphs capture. The scheduler silently prefers
/// the adaptive choice on decode, so a combination it cannot serve is a
/// config error the boot names, not a quiet no-op.
///
/// The ladder rides the sidecar's `speculative` section, so a ladder on an
/// export the boot serves without speculative decoding cannot arrive through
/// the sidecar; the boot refuses the wired pair anyway, so a future ladder
/// source that lands one on a plain export fails closed. A ladder under
/// overlap serves: the load-time pairing gate checks the artifact's
/// `overlap_feed` role by name and input count, and a fed step verifies the
/// prefix of the previous step's drafts its narrowed width keeps
/// (`feed_verified_drafts`).
fn adaptive_refusal(
    ladder: Option<&[usize]>,
    speculative: bool,
    engine: &EngineConfig,
    settings: &Settings,
) -> Option<String> {
    ladder?;
    if !speculative {
        return Some(
            "the artifact records an adaptive verify ladder on an export that serves no \
             speculative decoding; re-export it without adaptive_verify_widths"
                .into(),
        );
    }
    if settings.verify_widths.is_some() {
        return Some(
            "the artifact records an adaptive verify ladder and \
             --num-speculative-tokens-per-batch-size names a schedule; both choose the \
             decode width, so pass only one"
                .into(),
        );
    }
    if !settings.capture_decode {
        return Some(
            "the artifact records an adaptive verify ladder, but device graph capture is \
             off, so no replay is timed and the choice never narrows; keep \
             --device-graph-capture on, or re-export without adaptive_verify_widths"
                .into(),
        );
    }
    // Graphs under step limits decode eagerly whatever the flags ask, so a
    // ladder never sweeps.
    if !engine.captures() {
        return Some(
            "the artifact records an adaptive verify ladder, but its graphs declare step \
             limits and decode eagerly, so no replay is timed and the choice never narrows; \
             re-export it without adaptive_verify_widths"
                .into(),
        );
    }
    None
}

/// Why `artifact` cannot take the P/D role in `settings`, if it has one
/// it cannot take, or why the import output reserve the flags ask for cannot
/// serve.
fn disagg_refusal(artifact: &PipelineArtifact, settings: &Settings) -> Option<String> {
    if let Some(why) = output_reserve_refusal(&settings.disagg) {
        return Some(why);
    }
    let role = settings.disagg.role?;
    role_refusal(artifact, settings)
        .map(|why| format!("the {role:?} P/D role is not served: {why}"))
}

/// Why `artifact` cannot take a P/D role with `settings`, if it cannot. The
/// hand-off is keyed only on what the artifact records, so a role that
/// needs facts the artifact lacks is refused here.
fn role_refusal(artifact: &PipelineArtifact, settings: &Settings) -> Option<&'static str> {
    if !settings.enable_prefix_caching {
        return Some("it needs prefix caching");
    }
    // A pipeline prefill hands a decoder its stages' leaves: a decoder of a
    // family whose stages hold its state rows receives them whole, and its
    // drafter's caches are the ones the self-drafting last stage wrote. So
    // under a pipeline import the import role takes what it refuses on its
    // own.
    let pipeline_import = settings.disagg.pipeline_import
        && settings.disagg.role == Some(engine_core::disagg::DisaggRole::Import);
    if !pipeline_import && (artifact.kv_cache.caches.iter()).any(holds_state_checkpoint) {
        return Some(
            "the artifact has recurrent state, and records nothing that says its state pool \
             is a complete prefix checkpoint",
        );
    }
    if artifact.block_diffusion.is_some() {
        return Some("the artifact serves block diffusion, which commits a canvas per step");
    }
    if settings.disagg.pipeline_import
        && settings.disagg.role != Some(engine_core::disagg::DisaggRole::Import)
    {
        return Some("a pipeline import serves only the Import role");
    }
    None
}

/// Why the import output reserve `disagg` asks for cannot serve, if it
/// cannot: `incremental` leans on a decoder's grants and imports, a recompute
/// wait that outlasts the replica closing, and a state dir for a runtime
/// downgrade, which [`prepare_runtime_state`] creates and probes once per
/// boot.
fn output_reserve_refusal(disagg: &DisaggConfig) -> Option<String> {
    const FLAG: &str = "--disagg-import-output-reserve=incremental";
    if disagg.output_reserve != ImportOutputReserve::Incremental {
        return None;
    }
    if !disagg.role.is_some_and(DisaggRole::imports) {
        return Some(format!(
            "{FLAG} needs --disagg-role import or both: it changes how a decoder holds \
             an import's output"
        ));
    }
    // The deadline is checked first, so a wait of exactly CLOSE_REPLICA_AFTER
    // fails the waiter on the tick its replica would have closed.
    if disagg.recompute_wait_max <= CLOSE_REPLICA_AFTER {
        return Some(format!(
            "{FLAG} needs --kv-recompute-wait-max-ms above {} (got {}): a recompute \
             waiter closes its replica to new work after that long, so a wait no longer \
             fails it before its replica ever makes room",
            CLOSE_REPLICA_AFTER.as_millis(),
            disagg.recompute_wait_max.as_millis(),
        ));
    }
    if disagg.runtime_state_dir.is_none() {
        return Some(format!(
            "{FLAG} needs --runtime-state-dir, where a runtime downgrade is persisted"
        ));
    }
    None
}

/// Creates and probes the directory an `incremental` decoder persists a
/// runtime downgrade in; nothing under `full`. A downgrade recorded there by
/// an earlier container already started this one in `full`.
///
/// # Errors
/// A state directory that cannot be created or written.
fn prepare_runtime_state(disagg: &DisaggConfig) -> Result<(), String> {
    if disagg.output_reserve != ImportOutputReserve::Incremental {
        return Ok(());
    }
    let Some(dir) = &disagg.runtime_state_dir else {
        return Ok(());
    };
    prepare_runtime_state_dir(dir).map_err(|err| {
        format!(
            "--disagg-import-output-reserve=incremental needs a writable \
             --runtime-state-dir, and {} is not: {err}",
            dir.display()
        )
    })
}

/// Whether `cache` holds state a prefix resumes from, which a hand-off would
/// need to be a complete checkpoint. A scratch region is per-request state
/// the engine sends whole as a hand-off row, and a decoder reads none of it
/// before its own steps write it (DeepSeek-V4.1's lookback history), so a
/// cache of scratch regions alone holds none.
fn holds_state_checkpoint(cache: &KVCache) -> bool {
    match cache {
        KVCache::Recurrent(state) => {
            state.regions.is_empty() || state.regions.iter().any(|region| !region.scratch)
        }
        _ => false,
    }
}

/// The feature `engine` was exported with that this path does not serve yet.
fn unserved(engine: &EngineConfig, logit_row_kind: Option<LogitRows>) -> Option<String> {
    if engine.sampling.enable_variable_logits {
        return Some("variable logits per request".into());
    }
    unserved_rows(logit_row_kind).map(Into::into)
}

/// The logit rows an export declares that no artifact path, a pipeline
/// stage's included, serves yet: the sampler takes each request's last row,
/// and an `all` head returns every row with no per-request slice.
pub(crate) fn unserved_rows(logit_row_kind: Option<LogitRows>) -> Option<&'static str> {
    (logit_row_kind == Some(LogitRows::All)).then_some(UNSERVED_ALL_ROWS)
}

/// The refusal for a sampled default on a graph that samples no rows.
pub(crate) fn unserved_sampling(
    speculative: Option<&EngineSpeculativeConfig>,
    temperature: f32,
) -> Option<String> {
    let reason = speculative?.unsampled_reason()?;
    (temperature > 0.0).then(|| {
        format!(
            "{reason}, so its graph serves no sampled rows: re-export it with stochastic \
             acceptance to serve --temperature {temperature}, or keep --temperature 0"
        )
    })
}

/// The refusal for a checkpoint default repetition penalty the export cannot
/// apply.
///
/// `max export` turns penalties on whenever the generation config publishes a
/// non-default repetition penalty, so a non-default default on a sampler
/// exported without penalty inputs is a self-contradictory export. Speculative
/// decoding is the exception: it disables penalties by design, so the boot
/// warns and serves without the default, as MAX does.
#[allow(clippy::float_cmp)] // `1` is the API's exact no-op sentinel.
fn repetition_penalty_refusal(artifact: &PipelineArtifact) -> Option<String> {
    let repetition = artifact.sampling_defaults.repetition_penalty;
    if repetition == 1.0
        || artifact.decoder().speculative().is_some()
        || artifact.block_diffusion.is_some()
        || artifact.engine_config.sampling.enable_penalties
    {
        return None;
    }
    Some(format!(
        "its sampling_defaults.repetition_penalty is {repetition}, but the sampler was \
         exported without penalty inputs: re-export the artifact"
    ))
}

/// The scheduler over `cache` for the decoder `plan` lays out.
#[allow(clippy::too_many_arguments)]
fn scheduler(
    settings: &Settings,
    spec: Option<&EngineSpeculativeConfig>,
    cache: &Arc<UnifiedKvCache>,
    checkpoint: &Checkpoint,
    plan: &DecoderPlan,
    policy: DefaultSchedulingPolicy,
    speculation: Speculation,
    successor_replay: bool,
    max_batch_size: usize,
    max_seq_len: usize,
    max_batch_total_tokens: Option<usize>,
    block_diffusion: Option<engine_core::block_diffusion::BlockDiffusionParams>,
) -> Scheduler {
    artifact_scheduler(
        scheduler_config(
            settings,
            spec,
            cache.derived().replicas,
            cache.prefix_replay_window(),
            speculation,
            max_batch_size,
            max_seq_len,
            max_batch_total_tokens,
            block_diffusion,
        ),
        Arc::clone(cache),
        Grammar::load(
            &settings.model_id,
            &settings.weights_path,
            &checkpoint.eos_token_ids,
            settings.grammar_cache_max_bytes,
        ),
        decoder(plan, checkpoint, successor_replay),
        policy,
        Arc::new(engine_sched::SystemClock),
    )
}

/// The scheduler every artifact engine runs, and the scheduler simulator
/// replays: the policy over `kv`, deciding on `clock`.
fn artifact_scheduler(
    config: SchedulerConfig,
    kv: Arc<UnifiedKvCache>,
    grammar: Grammar,
    decoder: Decoder,
    policy: DefaultSchedulingPolicy,
    clock: Arc<dyn Clock>,
) -> Scheduler {
    Scheduler::serving(config, kv, grammar, decoder, Some(policy), clock)
}

/// The scheduler and KV pool an engine booted from an artifact of
/// `engine_config` and `kv_cache` runs, without its graphs, weights or
/// devices, over a pool of `pool_bytes` on each device and deciding on
/// `clock`: what the scheduler simulator (`sched-sim`) replays a trace
/// through. The scheduling settings resolve as [`boot`] resolves them, and
/// a speculative artifact's verify steps as its boot plans them; the rows
/// carry no media or grammar, so the speculation admits neither.
///
/// # Errors
/// Settings the artifact boot refuses, or a pool the layout cannot plan.
pub fn simulated_scheduler(
    engine_config: &EngineConfig,
    kv_cache: &KVCacheLayout,
    settings: &Settings,
    pool_bytes: u64,
    sampleable_vocab: usize,
    clock: Arc<dyn Clock>,
) -> Result<(Scheduler, Arc<UnifiedKvCache>), String> {
    let replicas = engine_config.replicas();
    let max_batch_size = engine_config.total_max_batch_size();
    let max_seq_len = engine_config.max_length;
    let settings = served_settings(engine_config, settings);
    if let Some(why) = refusal(engine_config, &settings, false, None) {
        return Err(why);
    }
    let scheduling = scheduling(
        settings.scheduling,
        kv_cache,
        engine_config.total_prefill_token_budget(),
        Replicas::new(
            replicas,
            engine_config.speculative.as_ref(),
            kv_cache,
            &settings,
            engine_config.step_limits.as_ref(),
        )?,
        false,
        max_seq_len,
        engine_config.step_limits.as_ref(),
    )?;
    let bounds = LayoutBounds {
        n_devices: engine_config.devices.len(),
        data_parallel_degree: replicas,
        max_seq_len,
        max_batch_size,
        prefix_caching: settings.enable_prefix_caching,
        image_row_bytes: None,
        draft_query_len: (engine_config.speculative.as_ref())
            .map_or(0, |spec| spec.draft_query_len),
    };
    let speculation = speculation_of(
        engine_config.speculative.as_ref(),
        kv_cache,
        &settings,
        scheduling.enable_in_flight_batching,
        false,
        false,
    )?;
    let cache = Arc::new(
        UnifiedKvCache::from_layout(kv_cache, &bounds, pool_bytes, SIMULATED_SM_COUNT)
            .map_err(|e| format!("kv_cache: {e}"))?,
    );
    cache.set_cross_replica_prefix_copy(settings.enable_dp_cross_replica_prefix_copy);
    let scheduler = artifact_scheduler(
        scheduler_config(
            &settings,
            engine_config.speculative.as_ref(),
            replicas,
            cache.prefix_replay_window(),
            speculation,
            max_batch_size,
            max_seq_len,
            engine_config.max_batch_total_tokens,
            None,
        ),
        Arc::clone(&cache),
        Grammar::none(),
        Decoder {
            position_ids: false,
            lookback: false,
            successor_replay: false,
            sampleable_vocab,
        },
        DefaultSchedulingPolicy::new(scheduling),
        clock,
    );
    Ok((scheduler, cache))
}

/// Multiprocessors of a B200. A simulated pool sizes its attention dispatch
/// records for the count; no scheduling decision reads them.
const SIMULATED_SM_COUNT: usize = 148;

/// The scheduler's settings over `replicas` attention replicas. A prefix hit
/// rewinds `prefix_replay_window` tokens to rebuild the cache's
/// request-private windows. The sidecar's `spec` fills the adaptive verify
/// ladder and its floor; without one every step verifies K at every batch
/// size.
#[allow(clippy::too_many_arguments)]
fn scheduler_config(
    settings: &Settings,
    spec: Option<&EngineSpeculativeConfig>,
    replicas: usize,
    prefix_replay_window: Option<usize>,
    speculation: Speculation,
    max_batch_size: usize,
    max_seq_len: usize,
    max_batch_total_tokens: Option<usize>,
    block_diffusion: Option<engine_core::block_diffusion::BlockDiffusionParams>,
) -> SchedulerConfig {
    SchedulerConfig {
        max_batch_size,
        max_seq_len,
        max_batch_total_tokens,
        max_image_embedding_rows: settings.images.as_ref().map_or(0, |images| images.rows),
        encoder_pulls_required: (settings.images.as_ref())
            .is_some_and(|images| images.pulls_required),
        enable_prefix_caching: settings.enable_prefix_caching,
        prefix_replay_window,
        dp_prefill_max_hold_us: settings.dp_prefill_max_hold_us,
        dp_prefill_balance_threshold: settings.dp_prefill_balance_threshold,
        decode_priority_kv_pct: settings.scheduling.decode_priority_kv_pct,
        grammar_park_timeout_secs: settings.grammar_park_timeout_secs,
        decode_stall_timeout_secs: settings.decode_stall_timeout_secs,
        disagg: settings.disagg.clone(),
        decode_verify_widths: (speculation.enabled)
            .then(|| verify_widths(settings, speculation.k))
            .flatten(),
        speculation,
        adaptive_verify_widths: spec.and_then(|spec| spec.adaptive_verify_widths.clone()),
        adaptive_verify_min_batch_size: spec
            .and_then(|spec| spec.adaptive_verify_min_batch_size)
            .unwrap_or(1),
        data_parallel_degree: replicas,
        block_diffusion,
    }
}

/// The window every windowed cache of `layout` shares, which a decoder's
/// [`Field::WindowRows`] extent caps each row at; `None` without a windowed
/// cache, or when two windows differ.
pub(crate) fn cache_window(layout: &KVCacheLayout) -> Option<usize> {
    let mut windows = (layout.caches.iter()).filter_map(|cache| match cache {
        KVCache::Mha(cache) | KVCache::Msa(cache) | KVCache::MsaIndex(cache) => cache.window_size,
        KVCache::Mla(cache) => cache.window_size,
        KVCache::Recurrent(_) => None,
    });
    let window = windows.next()?;
    windows.all(|other| other == window).then_some(window)
}

/// `settings` as an artifact of `engine` serves them: prefix caching off
/// when the architecture does not serve it, which MAX Serve turns off for it
/// too. A host tier, dKV or P/D role that needs it is then refused by name.
fn served_settings(engine: &EngineConfig, settings: &Settings) -> Settings {
    let mut served = settings.clone();
    if served.enable_prefix_caching && !engine.prefix_caching {
        info!("the architecture does not serve prefix caching, as on MAX Serve; it is off");
        served.enable_prefix_caching = false;
    }
    served
}

/// The scheduler's decoder over `plan`, its replay flag the boot's decision.
fn decoder(plan: &DecoderPlan, checkpoint: &Checkpoint, successor_replay: bool) -> Decoder {
    Decoder {
        position_ids: plan.input(Field::PositionIds).is_some(),
        // The lookback the scheduler builds from tokens it must already
        // know, so a prompt's first decode waits for its commit.
        lookback: plan.input(Field::LookbackTokens).is_some(),
        successor_replay,
        sampleable_vocab: checkpoint.sampleable_vocab,
    }
}

/// Refuses a watermark flag the artifact's profile would ignore, so a
/// deployment that asks for a watermark the export cannot apply fails at boot
/// rather than serving every request unmarked.
fn check_watermark_flags(
    config: &WatermarkConfig,
    layout: Option<&WatermarkLayout>,
) -> Result<(), String> {
    if config.thinking_enabled && layout.is_none() {
        return Err(
            "--watermark-thinking-enabled needs an artifact that records a watermark profile, \
             and this one records none. Drop --watermark-thinking-enabled"
                .into(),
        );
    }
    if config.binomial.sets_request_defaults()
        && !matches!(layout, Some(WatermarkLayout::Binomial(_)))
    {
        return Err(
            "--watermark-mode and --watermark-delta apply to the binomial watermark profile, \
             and this artifact does not record it. Drop them"
                .into(),
        );
    }
    Ok(())
}

/// The graph `decoder` runs every forward with.
pub(crate) fn decoder_graph(decoder: ArtifactDecoder<'_>) -> Result<&CompiledGraph, String> {
    let role = decoder.role();
    decoder
        .graph(role)
        .ok_or_else(|| format!("it has no {} graph", role.as_str()))
}

/// The plan of the graph `decoder` runs every forward with, at the
/// artifact's bound of each per-step dim.
pub(crate) fn decoder_plan(decoder: ArtifactDecoder<'_>) -> Result<DecoderPlan, String> {
    let engine = &decoder.artifact().engine_config;
    let graph = decoder_graph(decoder)?;
    let inputs = graph.input_tree()?.ok_or_else(|| {
        format!(
            "its {} graph does not name its inputs",
            decoder.role().as_str()
        )
    })?;
    let plan = DecoderPlan::plan(
        &inputs,
        graph.output_tree()?.as_ref(),
        &decoder.artifact().dims,
        &Resources {
            data_parallel_degree: engine.replicas(),
            n_devices: engine.devices.len(),
            compute: engine.compute(),
        },
        decoder.artifact().logit_row_kind,
        engine.watermark.map(|record| record.profile),
    )?;
    // Without a verify-width input the graph returns one row per request,
    // so the verify would read the wrong rows instead of failing here.
    let verify_rows =
        plan.input(Field::LogitRows).is_some() && plan.row_kind == Some(LogitRows::Verify);
    if decoder.speculative().is_some() && plan.input(Field::ReturnNLogits).is_none() && !verify_rows
    {
        return Err(
            "its speculative graph takes neither return_n_logits nor verify-kind \
                    logit_rows, so it cannot return the rows a verify reads: re-export it"
                .into(),
        );
    }
    Ok(plan)
}

/// The plan of the graph `decoder` runs every forward with, its token inputs
/// sized for the most tokens a step under `scheduling` takes.
fn plan_decoder(
    decoder: ArtifactDecoder<'_>,
    scheduling: &DefaultSchedulingConfig,
) -> Result<DecoderPlan, String> {
    let artifact = decoder.artifact();
    let engine = &artifact.engine_config;
    let per_row_verify = engine
        .speculative
        .as_ref()
        .is_some_and(|spec| spec.per_row_verify);
    let step_tokens = routed_expert_rows_charged(
        &RoutedExpertRowBudget {
            enable_chunked_prefill: scheduling.enable_chunked_prefill,
            max_batch_input_tokens: engine.total_max_batch_input_tokens(),
            spec_enabled: decoder.speculative().is_some(),
            num_speculative_tokens: (decoder.speculative())
                .map_or(0, |spec| spec.num_speculative_tokens),
            // A per-row MEF the boot serves adds each request's logits slot.
            per_row_verify,
        },
        engine.max_length,
        engine.total_max_batch_size(),
    );
    let mut plan = decoder_plan(decoder)?;
    let bound = plan.max_step_tokens();
    if plan.widen_step_tokens(step_tokens, per_row_verify) {
        info!(
            artifact_token_bound = ?bound,
            engine_bound = step_tokens,
            "sized the decoder step inputs for the scheduler's row bound"
        );
    }
    Ok(plan)
}

/// Sizes `cache`'s attention dispatch from the kernels, so the engine keys
/// its captures and stages its records on the launch the kernels pick. An
/// artifact boot has no other source for it.
///
/// # Errors
/// A cache's record describes no dispatch, the driver fails or hands out no
/// context address, or the kernels refuse a record.
pub(crate) fn kernel_dispatch(
    rt: &RuntimeBridge,
    cache: &mut UnifiedKvCache,
) -> Result<(), String> {
    let Some(attention) = cache.attention() else {
        return Ok(());
    };
    if let Some(group) = attention.kernel.undescribed_group() {
        return Err(format!(
            "the artifact records no dispatch for attention group {group}; re-export it"
        ));
    }
    let resolver = rt
        .attn_dispatch_resolver()?
        .ok_or("the driver hands the engine no device context to ask the attention kernels with")?;
    cache
        .set_attn_dispatch_resolver(Arc::new(resolver))
        .map_err(|e| format!("the attention kernels refuse the artifact's dispatch: {e}"))
}

// TODO(HWB-1202): remove once the runtime's free-memory reading
// reflects its allocations.
/// Holds `--device-resident-bytes` as every device's resident figure, before
/// anything reads device memory.
fn hold_resident(rt: &mut dyn engine_core::RuntimeBridge, settings: &Settings) {
    if let Some(resident) = settings.device_resident_bytes {
        rt.set_device_resident_bytes(resident);
    }
}

/// The eager peak the ledger claims in place of a measurement when a device
/// reports no allocation statistics, or `None` when every device reports
/// them.
fn fallback_eager_peak(
    rt: &dyn engine_core::RuntimeBridge,
    devices: usize,
    settings: &Settings,
) -> Option<u64> {
    memory_probe::unmeasurable(rt, devices)?;
    let eager_peak = settings
        .fallback_eager_peak_bytes
        .unwrap_or(engine_core::memory_ledger::DEFAULT_FALLBACK_EAGER_PEAK_BYTES);
    warn!(
        eager_peak_bytes = eager_peak,
        "memory ledger: the runtime reports no allocation statistics, so the warmups run \
         unmeasured and the KV pool is sized from --fallback-eager-peak-bytes; either MLRT's \
         device memory manager is off (MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE or \
         MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT is 0), or libmax was built with \
         the HAL device context, which keeps no allocation statistics"
    );
    Some(eager_peak)
}

/// The eager room the ledger kept free on each device: the widest eager
/// forward's transients, measured on the stand-in, and the margin; or the
/// fallback eager peak and the margin.
fn eager_room(
    measurement: &Measurement,
    devices: usize,
    fallback_eager_peak: Option<u64>,
) -> Vec<usize> {
    match fallback_eager_peak {
        Some(eager_peak) => memory_probe::fallback_capture_floor(devices, eager_peak),
        None => memory_probe::capture_floor(measurement, devices),
    }
}

/// The eager peak a boot claims in place of a measurement: the fallback eager
/// peak on a runtime that reports no allocation statistics, and on a
/// `statically_sized` boot, which measures nothing, the peak [`stand_in`]
/// sized its pool from (`--fallback-eager-peak-bytes` or its default).
/// `None` on a boot that measures.
fn unmeasured_eager_peak(
    fallback_eager_peak: Option<u64>,
    backing: KvArenaBacking,
    settings: &Settings,
) -> Option<u64> {
    fallback_eager_peak.or_else(|| {
        (backing == KvArenaBacking::StaticallySized).then(|| {
            settings
                .fallback_eager_peak_bytes
                .unwrap_or(engine_core::memory_ledger::DEFAULT_FALLBACK_EAGER_PEAK_BYTES)
        })
    })
}

/// How [`stand_in`] backs the arena it allocates.
struct StandIn {
    backing: KvArenaBacking,
    /// The eager peak a `statically_sized` boot claims in place of a
    /// measurement.
    fallback_eager_peak: u64,
    /// What a `statically_sized` pool leaves room for beside that peak: the
    /// claims a measured boot's ledger makes too ([`sizing_ledger`]).
    claims: Claims,
}

/// The stand-in cache the boot measures on (`UnifiedKvCache::stand_in`): the
/// geometry the devices' whole offer plans for the artifact's layout, cut to
/// the leaves' pinned huge pages and allocated. Returns it with each device's memory
/// right after its arena, what the pool is sized against. `resident_set`
/// says whether `--device-resident-bytes` is set. `dispatch` sets the
/// cache's attention dispatch before the arena is allocated.
///
/// Under `vmm_grow` the arena is a reservation of the whole reference
/// geometry with only the stand-in's pages backed, viewed at that extent from
/// the start (`UnifiedKvCache::growable_stand_in_from_layout`). The memory
/// returned counts those pages free (`kv_sizing::without_backed_pages`): the sized
/// pool is backed over them. Under
/// `statically_sized` there is no stand-in: the cache is the sized one,
/// planned for what the fallback ledger leaves and allocated once.
fn stand_in<R: engine_core::RuntimeBridge>(
    rt: &mut R,
    decoder: ArtifactDecoder<'_>,
    bounds: &LayoutBounds,
    utilization: f64,
    resident_set: bool,
    how: StandIn,
    dispatch: impl FnOnce(&R, &mut UnifiedKvCache) -> Result<(), String>,
) -> Result<(UnifiedKv, Vec<DeviceMemory>), String> {
    let at_load = device_memory(rt, bounds.n_devices);
    if how.backing == KvArenaBacking::StaticallySized {
        let ledger = sizing_ledger(
            &Measurement::default(),
            bounds.n_devices,
            Some(how.fallback_eager_peak),
            resident_set,
            how.claims,
        );
        let budget = ledger
            .budget(&at_load, utilization)
            .map_err(|e| e.to_string())?;
        let pool_bytes = memory_probe::cap_pool_bytes(rt, bounds.n_devices, budget.pool_bytes);
        let mut cache =
            UnifiedKvCache::from_layout(decoder.kv_cache(), bounds, pool_bytes, rt.gpu_sm_count())
                .map_err(|e| e.to_string())?;
        dispatch(rt, &mut cache)?;
        cache
            .allocate(rt)
            .map_err(|e| format!("cannot allocate the KV arena: {e}"))?;
        info!(
            target: "max.engine.memory",
            utilization,
            pool_bytes,
            huge_pages = cache.plan().huge_pages,
            "KV pool sized up front from the fallback ledger and allocated once \
             (statically_sized):\n{}",
            ledger.table(),
        );
        return Ok((UnifiedKv::new(cache), device_memory(rt, bounds.n_devices)));
    }
    let offer = Ledger::new(bounds.n_devices)
        .with_resident_override(resident_set)
        .budget(&at_load, utilization)
        .map_err(|e| e.to_string())?;
    // The geometry is planned for the capped pool, so the huge page search
    // and the stand-in's arena see the same figure the sized pool will. A
    // reservation is no single allocation, so no cap binds it.
    let reserved = how.backing == KvArenaBacking::VmmGrow;
    let reference_pool_bytes = if reserved {
        offer.pool_bytes
    } else {
        memory_probe::cap_pool_bytes_silently(rt, bounds.n_devices, offer.pool_bytes)
    };
    let sm_count = rt.gpu_sm_count();
    let mut cache = if reserved {
        UnifiedKvCache::growable_stand_in_from_layout(
            decoder.kv_cache(),
            bounds,
            reference_pool_bytes,
            sm_count,
        )
    } else {
        UnifiedKvCache::stand_in_from_layout(
            decoder.kv_cache(),
            bounds,
            reference_pool_bytes,
            sm_count,
        )
    }
    .map_err(|e| e.to_string())?;
    dispatch(rt, &mut cache)?;
    cache
        .allocate(rt)
        .map_err(|e| format!("cannot allocate the stand-in KV arena: {e}"))?;
    info!(
        target: "max.engine.memory",
        reference_pool_bytes,
        arena_bytes = cache.arena_layout().total_bytes,
        backed_bytes = cache.arena_layout().pool_bytes,
        backing = %how.backing,
        "memory ledger: measuring the warmups on a stand-in KV cache of each leaf's pinned huge \
         page; every row reads and writes its leaf's null page"
    );
    let at_arena = device_memory(rt, bounds.n_devices);
    let at_arena = if reserved {
        kv_sizing::without_backed_pages(&at_load, &at_arena, cache.arena_layout().pool_bytes)
    } else {
        at_arena
    };
    Ok((UnifiedKv::new(cache), at_arena))
}

/// The KV dims the decoder's layouts pin, or `None` when they stay symbolic.
///
/// # Errors
/// When its caches pin their KV dims inconsistently, or some pin them and
/// others do not.
fn fixed_kv(decoder: ArtifactDecoder<'_>) -> Result<Option<FixedKv>, String> {
    let role = decoder.role();
    (decoder.graph(role))
        .map_or(Ok(None), CompiledGraph::fixed_kv)
        .map_err(|e| format!("its {} graph cannot fix its KV pool: {e}", role.as_str()))
}

/// The pool a graph fixes, allocated once at that size. Its warmups
/// read and write the null page until [`warm_fixed`] settles it.
/// `peer_copy` is `--enable-dp-cross-replica-prefix-copy`, and `dispatch`
/// sets the cache's attention dispatch, both before the arena is allocated.
///
/// # Errors
/// When the fixed counts disagree with the layout, `dispatch` refuses, a
/// device that reports its free memory has less than the pool, or the arena
/// cannot be allocated.
fn fixed_pool<R: engine_core::RuntimeBridge>(
    rt: &mut R,
    layout: &KVCacheLayout,
    bounds: &LayoutBounds,
    fixed: &FixedKv,
    peer_copy: bool,
    dispatch: impl FnOnce(&R, &mut UnifiedKvCache) -> Result<(), String>,
) -> Result<UnifiedKv, String> {
    let mut cache = UnifiedKvCache::from_layout_fixed(layout, bounds, fixed, rt.gpu_sm_count())
        .map_err(|e| e.to_string())?;
    dispatch(rt, &mut cache)?;
    // Before the arena is allocated, which takes a side-stream copy engine
    // only while copies are on.
    cache.configure_cross_replica_prefix_copy(peer_copy);
    let arena_bytes = cache.arena_layout().total_bytes;
    for device in 0..bounds.n_devices {
        // A runtime that cannot report free memory reports zero.
        let free = rt.free_gpu_memory_bytes_on(device) as u64;
        if free > 0 && free < arena_bytes {
            return Err(format!(
                "its graph pins a KV pool of {arena_bytes} bytes, but device {device} has \
                 {free} bytes free"
            ));
        }
    }
    cache
        .allocate(rt)
        .map_err(|e| format!("cannot allocate the fixed KV arena: {e}"))?;
    info!(
        target: "max.engine.memory",
        arena_bytes,
        huge_pages = cache.plan().huge_pages,
        lut_width = ?cache.plan().lut_width,
        "KV pool allocated at the sizes its graph pins. Nothing is measured"
    );
    Ok(UnifiedKv::warming(cache))
}

/// Runs the eager warmups on a fixed pool's null page, which load every
/// compiled graph, then settles the pool for serving.
///
/// # Errors
/// When no forward ran.
fn warm_fixed(
    rt: &mut RuntimeBridge,
    executor: &mut ModelExecutor,
    kv: &UnifiedKv,
    prefill_cap: Option<usize>,
) -> Result<(), String> {
    let prefill = executor.warmup_prefill(rt, prefill_cap);
    let decode = executor.warmup_decode(rt);
    kv.settle();
    if prefill || decode {
        Ok(())
    } else {
        Err(
            "no eager forward warmup ran on the fixed KV pool. The warmup log above \
             names the step that failed"
                .to_owned(),
        )
    }
}

/// Every device's total and free memory, as the runtime reports it.
pub(crate) fn device_memory(
    rt: &dyn engine_core::RuntimeBridge,
    devices: usize,
) -> Vec<DeviceMemory> {
    (0..devices)
        .map(|index| DeviceMemory {
            free_bytes: rt.free_gpu_memory_bytes_on(index),
            total_bytes: rt.total_gpu_memory_bytes_on(index),
        })
        .collect()
}

/// Measures what `executor` allocates on the stand-in from `mark`, taken
/// before its persistent inputs: the widest prefills a step of
/// `prefill_cap` tokens runs, then one decode at the widest batch with every
/// row at the longest context. With capture on, the ledger also claims the
/// decode's transients again as capture's share. With `measurable` false the
/// warmups run unmeasured and the measurement is empty.
///
/// # Errors
/// When no forward ran, so nothing measured the forward's transients.
fn measure(
    rt: &mut dyn engine_core::RuntimeBridge,
    executor: &mut ModelExecutor,
    mark: &[AllocStats],
    prefill_cap: Option<usize>,
    capture: bool,
    measurable: bool,
    mixed_verify: bool,
) -> Result<Measurement, String> {
    let devices = mark.len();
    let mut shapes: Vec<Vec<DeviceProbe>> = Vec::new();
    let mut transients: Vec<Vec<DeviceProbe>> = Vec::new();
    let at_prefill = memory_probe::mark(&*rt, devices);
    let prefill = executor.warmup_prefill(rt, prefill_cap);
    if prefill && measurable {
        shapes.push(memory_probe::measure(&*rt, mark));
        transients.push(memory_probe::measure(&*rt, &at_prefill));
        memory_probe::log_shape("prefill", shapes.last().expect("pushed"));
    }
    let at_decode = memory_probe::mark(&*rt, devices);
    let decode = executor.warmup_decode(rt);
    if decode && measurable {
        shapes.push(memory_probe::measure(&*rt, mark));
        transients.push(memory_probe::measure(&*rt, &at_decode));
        memory_probe::log_shape("decode", shapes.last().expect("pushed"));
        // A mixed verify step runs a replica's prompt chunk and its verify
        // rows in one eager forward, which neither warmup above runs: run it,
        // with the chunk at the start and at the tail of the longest
        // sequence, and claim each as an eager shape. Before the decode
        // shape, which stays last: the persistent inputs are read from it.
        // Should none run, claim the two measured peaks together instead.
        if prefill && mixed_verify {
            let mut mixed_ran = false;
            for (at, prompt_cache_len) in [("start", 0), ("tail", usize::MAX)] {
                if executor.warmup_mixed(rt, prefill_cap, prompt_cache_len) {
                    mixed_ran = true;
                    let probes = memory_probe::measure(&*rt, mark);
                    memory_probe::log_shape(&format!("mixed verify (prompt at the {at})"), &probes);
                    shapes.insert(shapes.len() - 1, probes);
                }
            }
            if !mixed_ran {
                let bound = engine_core::memory_ledger::mixed_verify_bound(
                    &shapes[0],
                    transients.last().expect("pushed"),
                );
                memory_probe::log_shape("mixed verify (prefill + decode transients)", &bound);
                shapes.insert(shapes.len() - 1, bound);
            }
        }
    }
    // The widest prefill filled with the largest image as many times as a
    // step's embedding rows take: the vision encoder's transients and the
    // image rows ride beside the prefill's own, which no text shape runs.
    // Before the decode shape, which stays last.
    if prefill && measurable && executor.warmup_vision(rt, prefill_cap) {
        let probes = memory_probe::measure(&*rt, mark);
        memory_probe::log_shape("vision (images filling the widest prefill)", &probes);
        let at = if decode {
            shapes.len() - 1
        } else {
            shapes.len()
        };
        shapes.insert(at, probes);
    }
    if let Some(why) = memory_probe::unmeasured_forward(prefill || decode) {
        return Err(why);
    }
    // The decode's own transients when it ran, the prefill's otherwise.
    let share = transients.last().filter(|_| capture);
    Ok(Measurement::new(&shapes, share.map(Vec::as_slice)))
}

/// What the pool leaves room for beyond the measured forwards.
#[derive(Clone, Default)]
struct Claims {
    /// The text weights the block-diffusion denoiser uploads again.
    denoiser_weight_bytes: usize,
    /// What a speculative step holds beside its own output: the draft
    /// distributions of a graph that samples its proposals and a watermark's
    /// state, one per input, a per-replica graph's on each replica's device.
    held_carried: Vec<CarriedLayout>,
    /// The most requests one replica seats at once.
    seats: usize,
    /// The pinned host buffers `static_init` filled, which the ledger
    /// reports apart from every device's claims.
    static_host_bytes: u64,
    /// The pinned Hybrid `HiSparse` host mirror, reported apart too.
    hisparse_host_bytes: u64,
}

/// Sizes the pool from `measurement` against `at_arena`, the devices' memory
/// right after the stand-in's arena, allocates the sized arena beside the
/// stand-in's (`UnifiedKv::size`), has `executor` rewire every input it wired
/// from the stand-in's views, and frees the stand-in's arena. Returns the
/// sized cache. `fallback_eager_peak`, when set, replaces `measurement` in the
/// ledger; `resident_set` says whether `--device-resident-bytes` is set.
///
/// # Errors
/// When the ledger leaves no room, or the sized pool holds not even one page
/// per leaf. A pool too small for one
/// maximum-length request cuts the context bound instead.
#[allow(clippy::too_many_arguments)]
fn size(
    rt: &mut dyn engine_core::RuntimeBridge,
    kv: &UnifiedKv,
    executor: &mut ModelExecutor,
    measurement: &Measurement,
    at_arena: &[DeviceMemory],
    utilization: f64,
    peer_copy: bool,
    fallback_eager_peak: Option<u64>,
    resident_set: bool,
    claims: Claims,
) -> Result<UnifiedKvCache, String> {
    let ledger = sizing_ledger(
        measurement,
        at_arena.len(),
        fallback_eager_peak,
        resident_set,
        claims,
    );
    let budget = ledger
        .budget(at_arena, utilization)
        .map_err(|e| e.to_string())?;
    // The arena is one allocation per device.
    let pool_bytes = memory_probe::cap_pool_bytes(rt, at_arena.len(), budget.pool_bytes);
    let sized = kv
        .cache()
        .sized_for(pool_bytes)
        .map_err(|e| e.to_string())?;
    // Before the arena is allocated, which takes a side-stream copy engine
    // only while copies are on.
    sized.configure_cross_replica_prefix_copy(peer_copy);
    // Nothing may still read the stand-in's arena while its inputs move.
    rt.synchronize_devices();
    kv.size(rt, sized)?;
    executor.rewire_kv(rt);
    // SAFETY: the devices are idle, the executor rewired every input it wired
    // from a stand-in view, nothing has been captured yet, and no view
    // borrowed before sizing is still held: every clone of `kv` reads the
    // sized cache from here on.
    unsafe { kv.release_stand_in() }?;
    let cache = kv.cache().clone();
    let plan = cache.plan();
    info!(
        target: "max.engine.memory",
        utilization,
        limiting_device = budget.limiting_device,
        pool_bytes,
        huge_pages = plan.huge_pages,
        leaves = ?plan.stride_summary(),
        "KV pool sized from the memory ledger and allocated:\n{}",
        ledger.table(),
    );
    Ok(cache)
}

/// The ledger a pool is sized from: `measurement` on `devices` (or the
/// fallback eager peak in its place) and `claims`.
fn sizing_ledger(
    measurement: &Measurement,
    devices: usize,
    fallback_eager_peak: Option<u64>,
    resident_set: bool,
    claims: Claims,
) -> Ledger {
    let Claims {
        denoiser_weight_bytes,
        held_carried,
        seats,
        static_host_bytes,
        hisparse_host_bytes,
    } = claims;
    let mut ledger = match fallback_eager_peak {
        Some(eager_peak) => memory_probe::fallback_ledger(devices, eager_peak),
        None => Ledger::from_measurement(measurement, devices),
    }
    .with_resident_override(resident_set);
    if static_host_bytes > 0 {
        ledger.claim_host(
            "static buffers (static_init), pinned once for every replica and graph",
            static_host_bytes,
            engine_core::memory_ledger::ClaimSource::Engine,
        );
    }
    if hisparse_host_bytes > 0 {
        ledger.claim_host(
            "HiSparse host mirror (--hisparse-host-gb), pinned once for every replica",
            hisparse_host_bytes,
            engine_core::memory_ledger::ClaimSource::Engine,
        );
    }
    claim_held_carried(&mut ledger, &held_carried, seats);
    // The block-diffusion denoiser loads after the stand-in's memory is read
    // (its input map wires views into the arena), uploading the text weights
    // a second time: claim them so the pool leaves the denoiser room.
    if denoiser_weight_bytes > 0 {
        ledger.claim(
            "block-diffusion denoiser weights",
            None,
            denoiser_weight_bytes as u64,
            engine_core::memory_ledger::ClaimSource::Engine,
        );
    }
    ledger
}

/// Claims in `ledger` what a speculative step keeps past its forward, for
/// each input in `held`: one widest step's draft distributions, and `seats`
/// widest copies of a watermark's state, since each seated request can hold
/// the copy of a different step, the last one that ran it.
pub(crate) fn claim_held_carried(ledger: &mut Ledger, held: &[CarriedLayout], seats: usize) {
    for layout in held {
        let (what, bytes) = match layout.carry {
            Carry::DraftProbs => (
                "draft distributions held past the forward (one widest step's)",
                layout.max_bytes(),
            ),
            Carry::Watermark => (
                "watermark state held past the forward (each seated request's last step)",
                layout.max_bytes().saturating_mul(seats),
            ),
        };
        ledger.claim(
            what,
            Some(layout.device),
            bytes as u64,
            engine_core::memory_ledger::ClaimSource::Engine,
        );
    }
}

/// Sizes a `vmm_grow` boot's pool from `measurement` (graph capture's
/// measured pool included) against `at_arena`, the devices' memory right
/// after the reserved stand-in with its backed pages counted free
/// (`kv_sizing::without_backed_pages`), and backs it in place under the stand-in's
/// views (`UnifiedKv::size_in_place`): nothing is rewired, and every graph
/// captured against the stand-in replays against the sized pool. Returns the
/// sized cache.
///
/// # Errors
/// When the ledger leaves no room, one maximum-length request cannot fit the
/// sized pool, or the devices cannot back it.
fn size_in_place(
    rt: &mut dyn engine_core::RuntimeBridge,
    kv: &UnifiedKv,
    measurement: &Measurement,
    at_arena: &[DeviceMemory],
    settings: &Settings,
    claims: Claims,
) -> Result<UnifiedKvCache, String> {
    let utilization = settings.device_memory_utilization;
    let ledger = sizing_ledger(
        measurement,
        at_arena.len(),
        None,
        settings.device_resident_bytes.is_some(),
        claims,
    );
    let budget = ledger
        .budget(at_arena, utilization)
        .map_err(|e| e.to_string())?;
    // A reservation is no single allocation: no cap binds the pool.
    let pool_bytes = budget.pool_bytes;
    // Nothing may still read the arena while its pages are backed.
    engine_core::RuntimeBridge::synchronize_devices(rt);
    let cache = kv.size_in_place(rt, pool_bytes, settings.enable_dp_cross_replica_prefix_copy)?;
    let plan = cache.plan();
    info!(
        target: "max.engine.memory",
        utilization,
        limiting_device = budget.limiting_device,
        pool_bytes,
        backed_bytes = cache.arena_layout().pool_bytes,
        reserved_bytes = cache.arena_layout().total_bytes,
        huge_pages = plan.huge_pages,
        leaves = ?plan.stride_summary(),
        "KV pool sized from the memory ledger and backed in place (vmm_grow):\n{}",
        ledger.table(),
    );
    Ok(cache)
}

#[cfg(test)]
#[path = "boot_tests.rs"]
mod tests;

#[cfg(test)]
mod acceptance_tests {
    use std::{collections::HashSet, path::PathBuf, sync::Arc};

    use engine_batch::{Field, Node};
    use engine_core::{
        AsyncTokenStream, SamplerConfig,
        pipeline_artifact::{
            EngineConfig, EngineSpeculativeConfig, GraphRole, PipelineArtifact, Proposer,
            test_support,
        },
        ready_batch::{ExecutionResult, LogitRows, ReadyBatch, SequenceInfo, SpecStepPlan},
        request::{Request, RequestId},
        test_util::FakeBridge,
        token::SampledToken,
        verify_width::{VerifyWidthRange, VerifyWidthSchedule},
    };
    use engine_kv::{LayoutBounds, UnifiedKvCache};
    use engine_rt::kv_leaves::UnifiedKv;
    use engine_sched::{DefaultSchedulingPolicy, Grammar, Scheduler};
    use smallvec::{SmallVec, smallvec};

    use super::{
        DefaultSchedulingConfig, KVCacheLayout, Replicas, Settings, adaptive_refusal,
        capture_runner, decoder, narrows_decode_verify, preflight, refusal,
        repetition_penalty_refusal, scheduler, scheduler_config, scheduling, speculation_asked,
        unserved, unserved_sampling,
    };
    use crate::artifact::{
        checkpoint::Checkpoint,
        decoder_plan::{DecoderPlan, Resources},
        executor::tests::script_per_row_outputs,
        planned_input_set::PlannedInputSet,
        spec_decode::SpecDecoder,
    };

    fn plan(artifact: &PipelineArtifact) -> DecoderPlan {
        let graph = artifact
            .graph(GraphRole::SpecDecoder)
            .expect("the artifact has a spec_decoder graph");
        let inputs = graph
            .input_tree()
            .expect("read the input tree")
            .expect("the graph names its inputs");
        DecoderPlan::new(
            &inputs,
            graph.output_tree().expect("read the output tree").as_ref(),
            &artifact.dims,
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("plan the spec graph")
    }

    fn artifact(acceptance: &str, proposal: &str) -> (PathBuf, PipelineArtifact) {
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = test_support::speculative(acceptance, proposal);
        write_spec_artifact(&format!("boot-{acceptance}-{proposal}"), &engine_config)
    }

    /// An artifact whose `engine_config` section `write_artifact` records,
    /// with the graphs a speculative export carries.
    fn write_spec_artifact(
        test: &str,
        engine_config: &serde_json::Value,
    ) -> (PathBuf, PipelineArtifact) {
        let dir = test_support::write_artifact(
            &test_support::temp_artifact(test),
            &[
                ("decoder", b"decoder mef" as &[u8]),
                ("spec_decoder", b"spec mef"),
            ],
            &serde_json::json!({
                "engine_config": engine_config,
                "batch_processor": {"dims": {"d0": 16}},
            }),
        );
        test_support::set_in_tree(&dir, "spec_decoder", &named_inputs());
        test_support::set_in_layouts(&dir, "spec_decoder", &named_layouts());
        let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
        (dir, artifact)
    }

    /// A speculative export recording the adaptive ladder `[1, 3]` over the
    /// captured widths `[1, 3]` at K = 3, floored at `floor` per-replica
    /// rows, and `mixed` as its mixed verify width (which a mixed step runs
    /// at any batch size, so its graphs belong to the plan at every row
    /// count).
    fn ladder_artifact(
        test: &str,
        floor: usize,
        mixed: Option<usize>,
    ) -> (PathBuf, PipelineArtifact) {
        let mut engine_config = test_support::engine_config();
        let mut spec = test_support::speculative("greedy", "argmax");
        spec["verify_widths"] = serde_json::json!([1, 3]);
        spec["adaptive_verify_widths"] = serde_json::json!([1, 3]);
        spec["adaptive_verify_min_batch_size"] = floor.into();
        if let Some(mixed) = mixed {
            spec["mixed_verify_width"] = mixed.into();
            spec["verify_takes_prefill_rows"] = true.into();
        }
        engine_config["speculative"] = spec;
        write_spec_artifact(test, &engine_config)
    }

    /// A per-row ladder's fixture: the ladder artifact's sidecar with
    /// `per_row_verify` on — the composed export whose pairing the flip
    /// serves, both width sources on one artifact.
    fn per_row_ladder_artifact(test: &str, floor: usize) -> (PathBuf, PipelineArtifact) {
        let mut engine_config = test_support::engine_config();
        let mut spec = test_support::speculative("greedy", "argmax");
        spec["verify_widths"] = serde_json::json!([1, 3]);
        spec["adaptive_verify_widths"] = serde_json::json!([1, 3]);
        spec["adaptive_verify_min_batch_size"] = floor.into();
        spec["per_row_verify"] = true.into();
        engine_config["speculative"] = spec;
        write_spec_artifact(test, &engine_config)
    }

    fn named_inputs() -> serde_json::Value {
        serde_json::json!({
            "kind": "tuple",
            "children": [
                {"kind": "tuple", "children": [
                    {"kind": "ordered_dict", "keys": ["batch"], "children": [
                        {"kind": "node", "type": "ragged_batch",
                         "keys": ["tokens", "row_offsets", "return_n_logits"],
                         "children": [
                             {"kind": "leaf"},
                             {"kind": "leaf"},
                             {"kind": "leaf"},
                         ]},
                    ]},
                ]},
                {"kind": "dict", "keys": [], "children": []},
            ],
        })
    }

    fn named_layouts() -> Vec<serde_json::Value> {
        // tokens int64, row_offsets uint32, return_n_logits int64 rank-1 on
        // the host.
        let mut count = test_support::layout("int64", 1, false);
        count["mesh"]["devices"] = serde_json::json!([{"type": "cpu", "id": 0}]);
        vec![
            test_support::layout("int64", 1, false),
            test_support::layout("uint32", 1, false),
            count,
        ]
    }

    #[test]
    fn only_per_row_verify_widens_the_merged_step_inputs() {
        let (dir, _) = artifact("greedy", "argmax");
        let mut tree = named_inputs();
        let groups = &mut tree["children"][0]["children"][0];
        groups["keys"]
            .as_array_mut()
            .expect("keys")
            .extend(["context".into(), "mrope".into()]);
        groups["children"].as_array_mut().expect("groups").extend([
            serde_json::json!({
                "kind": "node", "type": "batch_context",
                "keys": [
                    "merged_rows",
                    "image_token_mask",
                    "replay_row_indices",
                    "replay_longest",
                ],
                "children": [
                    {"kind": "leaf"},
                    {"kind": "leaf"},
                    {"kind": "leaf"},
                    {"kind": "leaf"},
                ],
            }),
            serde_json::json!({
                "kind": "node", "type": "mrope_positions",
                "keys": ["position_ids"],
                "children": [{"kind": "leaf"}],
            }),
        ]);
        let mut layouts = named_layouts();
        layouts[1]["shape"] = serde_json::json!(["offsets"]);
        for (dtype, dim) in [
            ("uint8", "merged_seq_len"),
            ("uint8", "merged_seq_len"),
            ("int32", "replay_kept_rows_0"),
            ("uint8", "replay_longest_0"),
        ] {
            let mut layout = test_support::layout(dtype, 1, false);
            layout["shape"] = serde_json::json!([dim]);
            layouts.push(layout);
        }
        let mut position_ids = test_support::layout("int64", 2, false);
        position_ids["shape"] = serde_json::json!([3, "merged_total_seq_len"]);
        layouts.push(position_ids);
        test_support::set_in_tree(&dir, "spec_decoder", &tree);
        test_support::set_in_layouts(&dir, "spec_decoder", &layouts);
        let mut artifact = PipelineArtifact::load(&dir).expect("load the merged input tree");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        artifact.dims.extend([
            ("merged_seq_len".into(), 76),
            ("merged_total_seq_len".into(), 76),
            ("replay_kept_rows_0".into(), 76),
            ("replay_longest_0".into(), 67),
            ("offsets".into(), 5),
        ]);
        let engine = &mut artifact.engine_config;
        engine.max_batch_size = 4;
        engine.max_batch_input_tokens = 64;
        engine.prefill_token_budget = Some(64);
        let scheduling = DefaultSchedulingConfig {
            enable_chunked_prefill: true,
            ..DefaultSchedulingConfig::default()
        };

        for (per_row, tokens, merged) in [(false, 76, 76), (true, 80, 80)] {
            artifact
                .engine_config
                .speculative
                .as_mut()
                .expect("speculative")
                .per_row_verify = per_row;
            let plan =
                super::plan_decoder(artifact.decoder(), &scheduling).expect("plan the spec graph");
            assert_eq!(plan.max_step_tokens(), Some(tokens));
            let positions = &plan.inputs[plan.input(Field::PositionIds).expect("positions")];
            assert_eq!(positions.max_shape.as_deref(), Some(&[3, merged][..]));
            for (field, expected) in [
                (Field::MergedRows, merged),
                (Field::ImageTokenMask, merged),
                (Field::ReplayRowIndices, merged),
                (Field::ReplayLongest, if per_row { merged } else { 67 }),
                (Field::RowOffsets, 5),
            ] {
                let slot = &plan.inputs[plan.input(field).expect("input slot")];
                assert_eq!(
                    slot.max_shape.as_deref(),
                    Some(&[expected][..]),
                    "{field:?}"
                );
            }
        }
    }

    #[test]
    fn sampled_rows_follow_the_artifacts_acceptance() {
        for (recorded, sampled_rows) in [("stochastic", true), ("greedy", false)] {
            let (dir, artifact) = artifact(recorded, "argmax");
            let speculation = speculation_asked(
                artifact.engine_config.speculative.as_ref(),
                &artifact.kv_cache,
                &plan(&artifact),
                &crate::artifact::boot::tests::settings(),
            )
            .expect("serves");
            assert!(speculation.enabled);
            assert_eq!(speculation.capabilities.sampled_rows, sampled_rows);
            std::fs::remove_dir_all(&dir).expect("remove artifact");
        }
    }

    #[test]
    fn a_default_that_needs_sampled_rows_is_refused() {
        let config = |acceptance: &str| -> EngineConfig {
            let mut engine_config = test_support::engine_config();
            engine_config["speculative"] = test_support::speculative(acceptance, "argmax");
            serde_json::from_value(engine_config).expect("parse the engine_config section")
        };
        let unserved = |acceptance, temperature| {
            unserved_sampling(config(acceptance).speculative.as_ref(), temperature)
        };
        assert_eq!(unserved("stochastic", 0.7), None);
        assert_eq!(unserved("greedy", 0.0), None);
        let refusal = unserved("greedy", 0.7).expect("a greedy export refuses a sampled default");
        assert!(
            refusal.contains("re-export it with stochastic acceptance"),
            "{refusal}"
        );
    }

    fn settings(temperature: f32) -> Settings {
        Settings {
            sampler: SamplerConfig {
                temperature,
                ..SamplerConfig::default()
            },
            ..crate::artifact::boot::tests::settings()
        }
    }

    #[test]
    fn preflight_refuses_a_sampled_default_on_a_greedy_artifact() {
        let (dir, artifact) = artifact("greedy", "argmax");
        preflight(&artifact, &settings(0.0)).expect("greedy default on a greedy export");
        let refusal = preflight(&artifact, &settings(0.7)).expect_err("sampled default");
        assert!(refusal.contains("--temperature 0.7"), "{refusal}");
        let refusal = preflight(&artifact, &settings(-1.0)).expect_err("negative temperature");
        assert!(refusal.contains("temperature must be"), "{refusal}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// An echo export records `all` rows. The sampler takes each request's
    /// last row, through a slice this path does not have, so the boot refuses
    /// it rather than sample the batch's first rows.
    #[test]
    fn preflight_refuses_an_all_rows_artifact() {
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("boot-all-rows"),
            &[
                ("decoder", b"decoder mef" as &[u8]),
                ("spec_decoder", b"spec mef"),
            ],
            &serde_json::json!({
                "engine_config": test_support::engine_config(),
                "batch_processor": {"dims": {"d0": 16}, "logit_row_kind": "all"},
            }),
        );
        test_support::set_in_tree(&dir, "spec_decoder", &named_inputs());
        test_support::set_in_layouts(&dir, "spec_decoder", &named_layouts());
        let artifact = PipelineArtifact::load(&dir).expect("load the all-rows artifact");
        let refusal = preflight(&artifact, &settings(0.0))
            .expect_err("an all-rows artifact needs the last-row slice");
        assert!(
            refusal.contains("every logit row") && refusal.contains("last-row slice"),
            "{refusal}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A graph that gathers logit rows stages them by the kind its export
    /// records, so the plan refuses an artifact that records none before any
    /// weight loads.
    #[test]
    fn a_rows_graph_needs_its_recorded_row_kind() {
        let (dir, _) = artifact("greedy", "argmax");
        let mut tree = named_inputs();
        let batch = &mut tree["children"][0]["children"][0]["children"][0];
        batch["keys"][2] = "logit_rows".into();
        let mut layouts = named_layouts();
        layouts[2]["dtype"] = "int32".into();
        test_support::set_in_tree(&dir, "spec_decoder", &tree);
        test_support::set_in_layouts(&dir, "spec_decoder", &layouts);
        let mut artifact = PipelineArtifact::load(&dir).expect("load the rows graph");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        let refusal = super::decoder_plan(artifact.decoder()).expect_err("no recorded kind");
        assert!(refusal.contains("records no logit_row_kind"), "{refusal}");
        artifact.logit_row_kind = Some(LogitRows::Verify);
        let plan = super::decoder_plan(artifact.decoder()).expect("a recorded kind plans");
        assert_eq!(plan.row_kind, Some(LogitRows::Verify));
        artifact.logit_row_kind = Some(LogitRows::Last);
        let refusal = super::decoder_plan(artifact.decoder()).expect_err("a last-row spec graph");
        assert!(refusal.contains("neither return_n_logits"), "{refusal}");
    }

    /// A spec graph takes no `min_p` input, so a `min_p` default would make
    /// admission refuse every sampled request. A plain export applies it.
    #[test]
    fn preflight_refuses_a_min_p_default_on_a_speculative_artifact() {
        let with_min_p = |temperature| Settings {
            sampler: SamplerConfig {
                min_p: 0.1,
                ..settings(temperature).sampler
            },
            ..settings(temperature)
        };
        let (dir, mut artifact) = artifact("stochastic", "sampled");
        let refusal = preflight(&artifact, &with_min_p(0.7)).expect_err("spec min_p default");
        assert!(refusal.contains("--min-p 0.1"), "{refusal}");
        artifact.engine_config.speculative = None;
        preflight(&artifact, &with_min_p(0.7)).expect("the sampler applies min_p");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A checkpoint default repetition penalty with the sampler's penalty
    /// inputs compiled out is a self-contradictory export.
    #[test]
    fn a_repetition_default_without_penalty_inputs_is_refused() {
        let (dir, mut artifact) = artifact("greedy", "argmax");
        artifact.engine_config.speculative = None;
        artifact.sampling_defaults.repetition_penalty = 1.05;
        artifact.engine_config.sampling.enable_penalties = false;
        let refusal = preflight(&artifact, &settings(0.7)).expect_err("contradictory export");
        assert!(refusal.contains("re-export the artifact"), "{refusal}");
        artifact.engine_config.sampling.enable_penalties = true;
        preflight(&artifact, &settings(0.7)).expect("penalty inputs compiled in");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A checkpoint default `min_new_tokens` that the boot cannot apply, on a
    /// speculative graph, a block-diffusion denoiser, or with the sampler's
    /// mask input compiled out, is refused.
    #[test]
    fn a_min_tokens_default_without_the_mask_is_refused() {
        let (spec_dir, mut spec) = artifact("stochastic", "sampled");
        spec.sampling_defaults.min_new_tokens = 4;
        let refusal = preflight(&spec, &settings(0.7)).expect_err("no spec graph takes the mask");
        assert!(
            refusal.contains("sampling_defaults.min_new_tokens is 4"),
            "{refusal}"
        );
        assert!(refusal.contains("speculative"), "{refusal}");
        spec.sampling_defaults.min_new_tokens = 0;
        preflight(&spec, &settings(0.7)).expect("no default to apply");
        std::fs::remove_dir_all(&spec_dir).expect("remove artifact");

        let (dir, mut artifact) = artifact("greedy", "argmax");
        artifact.engine_config.speculative = None;
        artifact.sampling_defaults.min_new_tokens = 4;
        artifact.engine_config.sampling.enable_min_tokens = false;
        let refusal = preflight(&artifact, &settings(0.7)).expect_err("contradictory export");
        assert!(refusal.contains("enable_min_tokens"), "{refusal}");
        artifact.engine_config.sampling.enable_min_tokens = true;
        preflight(&artifact, &settings(0.7)).expect("mask compiled in");

        artifact.block_diffusion = Some(
            engine_core::block_diffusion::BlockDiffusionParams::parse(serde_json::json!({
                "canvas_length": 8,
                "max_denoising_steps": 4,
                "t_min": 0.4, "t_max": 0.8,
                "entropy_bound": 0.1,
                "stability_threshold": 1,
                "confidence_threshold": 0.005,
                "pad_token_id": 0,
                "vocab_size": 1000,
                "top_k": 64,
                "max_canvas_batch": 16,
            }))
            .expect("a well-formed contract"),
        );
        let no_overlap = Settings {
            overlap: false,
            ..settings(0.7)
        };
        let refusal = preflight(&artifact, &no_overlap).expect_err("no denoiser takes the mask");
        assert!(refusal.contains("block-diffusion"), "{refusal}");
        artifact.sampling_defaults.min_new_tokens = 0;
        preflight(&artifact, &no_overlap).expect("no default to apply");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A speculative export disables penalties by design, so its repetition
    /// default is warned about at boot, not refused: MAX does the same.
    #[test]
    fn a_speculative_export_serves_without_the_repetition_default() {
        let (dir, mut artifact) = artifact("stochastic", "sampled");
        artifact.sampling_defaults.repetition_penalty = 1.05;
        artifact.engine_config.sampling.enable_penalties = false;
        assert_eq!(repetition_penalty_refusal(&artifact), None);
        preflight(&artifact, &settings(0.7)).expect("a spec export keeps serving");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn a_sampled_proposal_without_its_distributions_is_refused() {
        let (dir, artifact) = artifact("stochastic", "sampled");
        let refusal = SpecDecoder::new(artifact.decoder(), &plan(&artifact))
            .err()
            .expect("a sampled proposal without distributions refuses");
        assert!(
            refusal.contains("takes no draft distributions"),
            "{refusal}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A drafter the artifact does not carry cannot read the target's
    /// checkpoint; in-checkpoint drafters keep the target fallback.
    #[test]
    fn a_drafter_outside_the_artifact_needs_its_checkpoint() {
        fn speculative(artifact: &mut PipelineArtifact) -> &mut EngineSpeculativeConfig {
            artifact
                .engine_config
                .speculative
                .as_mut()
                .expect("the artifact records a speculative method")
        }

        let (dir, mut artifact) = artifact("stochastic", "argmax");
        for method in ["mtp", "dspark"] {
            let spec = speculative(&mut artifact);
            spec.speculative_method = method.into();
            if method == "dspark" {
                spec.proposer = Proposer::Block;
            }
            preflight(&artifact, &settings(0.0))
                .expect("an in-checkpoint drafter reads the target's checkpoint");
        }
        let spec = speculative(&mut artifact);
        spec.drafter_checkpoint = true;
        let refusal = preflight(&artifact, &settings(0.0))
            .expect_err("a drafter outside the artifact needs its own checkpoint");
        assert!(refusal.contains("--spec-model-path"), "{refusal}");
        assert!(refusal.contains("\"dspark\""), "{refusal}");
        let draft = Settings {
            draft_weights_path: Some("/draft/checkpoint".into()),
            ..settings(0.0)
        };
        preflight(&artifact, &draft).expect("the drafter's own checkpoint serves");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    // The per-row serving flip: the sidecar's `per_row_verify` pairs an export whose verify
    // picks each row's accepted prefix on device. The tests exercise that chain.

    /// The `spec_decode` group a per-row verify's graph declares at the
    /// sidecar's width: the drafts and each row's sampling inputs, then the
    /// score pair its rows rank by — the 3.1 fixture's group, at `k`.
    fn per_row_spec_group(k: usize) -> serde_json::Value {
        let coeffs = k + 1;
        serde_json::json!({"name": "spec", "kind": "spec_decode", "children": [
            {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", k], "device": "gpu:0"},
            {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "temperature", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
            {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"},
            {"name": "draft_scores", "dtype": "float32", "shape": ["batch_size", k], "device": "gpu:0"},
            {"name": "draft_score_coeffs", "dtype": "float32", "shape": [coeffs], "device": "gpu:0"},
        ]})
    }

    /// The `spec_decode_outputs` tree a per-row verify's graph returns at
    /// the same width: the three every fused graph returns, beside the
    /// confidence outputs — the next drafts' scores and each row's verified
    /// length.
    fn per_row_output_tree(k: usize) -> serde_json::Value {
        serde_json::json!([
            {"name": "spec", "kind": "spec_decode_outputs", "children": [
                {"name": "num_accepted", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "next_tokens", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "next_draft_tokens", "dtype": "int64", "shape": ["batch_size", k], "device": "gpu:0"},
                {"name": "next_draft_scores", "dtype": "float32", "shape": ["batch_size", k], "device": "gpu:0"},
                {"name": "verify_lengths", "dtype": "int32", "shape": ["batch_size"], "device": "gpu:0"},
            ]},
        ])
    }

    /// The plan of a per-row verify's `spec_decoder` graph: the 3.1
    /// fixture's spec group and output tree at the sidecar's width `k`.
    fn per_row_plan(k: usize) -> DecoderPlan {
        let inputs: Node = serde_json::from_value(serde_json::json!([per_row_spec_group(k)]))
            .expect("the per-row input tree");
        let outputs: Node =
            serde_json::from_value(per_row_output_tree(k)).expect("the per-row output tree");
        let dims = [("batch_size".to_owned(), 16_i64)].into();
        DecoderPlan::new(
            &inputs,
            Some(&outputs),
            &dims,
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("plan the per-row decoder")
    }

    /// The plan of a per-row sidecar over a graph that names no confidence
    /// outputs — the mis-export R3 refuses: the three outputs every fused
    /// graph returns, none of the per-row readback set.
    fn per_row_plan_without_confidence_outputs() -> DecoderPlan {
        let inputs: Node = serde_json::from_value(serde_json::json!([per_row_spec_group(3)]))
            .expect("the per-row input tree");
        let stripped = serde_json::json!([
            {"name": "spec", "kind": "spec_decode_outputs", "children": [
                {"name": "num_accepted", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "next_tokens", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "next_draft_tokens", "dtype": "int64", "shape": ["batch_size", 3], "device": "gpu:0"},
            ]},
        ]);
        let outputs: Node = serde_json::from_value(stripped).expect("the stripped output tree");
        let dims = [("batch_size".to_owned(), 16_i64)].into();
        DecoderPlan::new(
            &inputs,
            Some(&outputs),
            &dims,
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("plan the stripped per-row decoder")
    }

    /// The artifact-route capabilities check (8.1's R3): a per-row
    /// sidecar over a graph that names no confidence outputs would serve
    /// silently uncalibrated — the calibrator's observation never fires,
    /// the tap falls back to the plan width, and every row ranks last.
    /// The boot refuses the pairing by name. Export-side guarantees
    /// well-formed artifacts today; this is defense-in-depth.
    #[test]
    fn a_per_row_sidecar_over_a_graph_without_confidence_outputs_is_refused() {
        let (dir, artifact, _) = per_row_artifact(false);
        let plan = per_row_plan_without_confidence_outputs();
        let refusal = speculation_asked(
            artifact.engine_config.speculative.as_ref(),
            &artifact.kv_cache,
            &plan,
            &narrowed(0.0),
        )
        .expect_err("a per-row sidecar without confidence outputs must refuse");
        assert!(
            refusal.contains("names no next_draft_scores or verify_lengths output"),
            "{refusal}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A score width the sidecar's K disagrees with refuses the boot: the
    /// scheduler fills the score carrier at the sidecar's K, a step's
    /// staging asserts the carrier's rows hold the graph's declared
    /// width, and a regressed or hand-edited export would otherwise boot
    /// and panic at the first verify step. The boot names the mismatch as
    /// it names every other plan disagreement, fail-closed.
    #[test]
    fn a_score_width_the_sidecar_s_k_disagrees_with_is_refused() {
        let (dir, artifact, _) = per_row_artifact(false);
        // The golden per-row graph with the score input's last dim edited:
        // the same export re-exported at another width.
        let mut group = per_row_spec_group(3);
        let scores = group["children"]
            .as_array_mut()
            .expect("the group's children")
            .iter_mut()
            .find(|leaf| leaf["name"] == "draft_scores")
            .expect("the per-row group declares its scores");
        scores["shape"] = serde_json::json!(["batch_size", 4]);
        let inputs: Node =
            serde_json::from_value(serde_json::json!([group])).expect("the mismatched input tree");
        let outputs: Node =
            serde_json::from_value(per_row_output_tree(3)).expect("the per-row output tree");
        let dims = [("batch_size".to_owned(), 16_i64)].into();
        let plan = DecoderPlan::new(
            &inputs,
            Some(&outputs),
            &dims,
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("plan the mismatched decoder");
        let refusal = speculation_asked(
            artifact.engine_config.speculative.as_ref(),
            &artifact.kv_cache,
            &plan,
            &settings(0.0),
        )
        .expect_err("a score width the sidecar's K disagrees with must refuse");
        assert!(
            refusal.contains("its draft_scores input declares a static width of 4"),
            "{refusal}"
        );
        assert!(refusal.contains("drafts 3 tokens a row"), "{refusal}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A per-row verify's fixture: an artifact whose sidecar records
    /// `per_row_verify` — and, when `mixed`, that its verify takes a
    /// prefill row — over an mha cache, with the plan of the per-row graph
    /// its `spec_decoder` serves.
    fn per_row_artifact(mixed: bool) -> (PathBuf, PipelineArtifact, DecoderPlan) {
        let mut engine_config = test_support::engine_config();
        let mut spec = test_support::speculative("greedy", "argmax");
        spec["per_row_verify"] = true.into();
        spec["verify_takes_prefill_rows"] = mixed.into();
        engine_config["speculative"] = spec;
        let dir = test_support::write_artifact(
            &test_support::temp_artifact(if mixed {
                "boot-per-row-mixed"
            } else {
                "boot-per-row"
            }),
            &[
                ("decoder", b"decoder mef" as &[u8]),
                ("spec_decoder", b"spec mef"),
            ],
            &serde_json::json!({
                "engine_config": engine_config,
                "kv_cache": {"page_size": 128, "caches": [test_support::mha_cache("", 1)]},
            }),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load the per-row artifact");
        (dir, artifact, per_row_plan(3))
    }

    /// Settings that narrow the verify: the CLI schedule the scheduler's
    /// calibrator needs before it carries a per-row carrier.
    fn narrowed(temperature: f32) -> Settings {
        Settings {
            verify_widths: Some(
                VerifyWidthSchedule::new(vec![VerifyWidthRange {
                    batch_start: 1,
                    batch_end: 16,
                    num_tokens: 2,
                }])
                .expect("the schedule validates"),
            ),
            ..settings(temperature)
        }
    }

    /// A request whose prompt prefills in one chunk, as the boot's
    /// scheduler tests enqueue one.
    fn request(id: u64) -> Request {
        Request {
            id: RequestId(id),
            prompt_tokens: (100..164).collect(),
            max_new_tokens: 8,
            eos_token_ids: smallvec![2],
            stream: Some(Arc::new(AsyncTokenStream::new(RequestId(id)))),
            ..Request::default()
        }
    }

    /// A step's result: one committed token per row, with the drafts and
    /// the score row its rows flow back.
    fn flowed_back(batch: ReadyBatch, row: &[f32]) -> ExecutionResult {
        let rows = batch.sequences.len();
        let mut result = ExecutionResult {
            batch,
            ..ExecutionResult::default()
        };
        for _ in 0..rows {
            result.sampled_tokens.push(smallvec![SampledToken::new(7)]);
        }
        result.spec_next_draft_tokens = Some((0..rows).map(|_| smallvec![10, 11, 12]).collect());
        result.spec_next_draft_scores = Some(Box::new(
            (0..rows).map(|_| SmallVec::from_slice(row)).collect(),
        ));
        result
    }

    /// The boot's scheduler over a per-row artifact: the cache the boot
    /// lays out, its scheduling, and the scheduler the boot builds from
    /// `speculation`.
    fn per_row_scheduler(
        artifact: &PipelineArtifact,
        settings: &Settings,
        plan: &DecoderPlan,
        speculation: super::Speculation,
    ) -> Scheduler {
        let engine = &artifact.engine_config;
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: engine.max_length,
            max_batch_size: engine.total_max_batch_size(),
            prefix_caching: settings.enable_prefix_caching,
            image_row_bytes: None,
            draft_query_len: engine
                .speculative
                .as_ref()
                .map_or(0, |spec| spec.draft_query_len),
        };
        let cache = UnifiedKvCache::from_layout(
            &artifact.kv_cache,
            &bounds,
            256 << 20,
            FakeBridge::SM_COUNT,
        )
        .expect("layout");
        cache.allocate(&mut FakeBridge::new()).expect("arena");
        let scheduling = scheduling(
            settings.scheduling,
            &artifact.kv_cache,
            engine.total_prefill_token_budget(),
            Replicas::new(
                1,
                engine.speculative.as_ref(),
                &artifact.kv_cache,
                settings,
                engine.step_limits.as_ref(),
            )
            .expect("replicas"),
            false,
            engine.max_length,
            engine.step_limits.as_ref(),
        )
        .expect("scheduling");
        let checkpoint = Checkpoint {
            eos_token_ids: smallvec![2],
            vocab_size: 1000,
            sampleable_vocab: 1000,
        };
        scheduler(
            settings,
            engine.speculative.as_ref(),
            &Arc::new(cache),
            &checkpoint,
            plan,
            DefaultSchedulingPolicy::new(scheduling),
            speculation,
            false,
            engine.total_max_batch_size(),
            engine.max_length,
            None,
            None,
        )
    }

    /// A verify batch of `rows` rows at width `width`, as the crafted
    /// readback tests drive one.
    fn verify_batch(rows: usize, width: usize) -> ReadyBatch {
        let mut batch = ReadyBatch {
            sequences: (1..=rows)
                .map(|i| SequenceInfo {
                    id: RequestId(u64::try_from(i).expect("id fits")),
                    ..SequenceInfo::default()
                })
                .collect(),
            ..ReadyBatch::default()
        };
        batch.spec_plan = SpecStepPlan::Verify { k: width };
        batch.spec_draft_tokens = Some(
            (0..rows)
                .map(|row| {
                    (0..width)
                        .map(|pos| i64::try_from(row * 10 + pos).expect("token fits"))
                        .collect()
                })
                .collect(),
        );
        batch
    }

    /// The per-row serving matrix: a per-row export serves under a
    /// narrowing verify-width schedule, with overlap too — 4.3's flip
    /// pairs the boot with the `_scores` realize builds at load — and
    /// refuses without one (the carrier exists only under the calibrator a
    /// narrowing schedule pays for), while an export without the sidecar
    /// key keeps every refusal it had: the flip is invisible to what does
    /// not opt in.
    #[test]
    fn the_per_row_serving_refusal_matrix() {
        // Per-row under a narrowing schedule serves: the schedule's width
        // choice is what the carrier's calibrator calibrates.
        let (dir, per_row, _) = per_row_artifact(false);
        preflight(&per_row, &narrowed(0.0))
            .expect("a per-row export serves under a narrowing schedule");
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        // Per-row without a narrowing schedule refuses: the carrier needs a calibrator,
        // which needs a step that can narrow.
        let (dir, per_row, _) = per_row_artifact(false);
        let refused = preflight(&per_row, &settings(0.0))
            .expect_err("a per-row boot without a narrowing schedule refuses");
        assert!(
            refused.contains("per-row verify")
                && refused.contains("--num-speculative-tokens-per-batch-size"),
            "the refusal names what it refuses and the way out: {refused}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        // Per-row with overlap and no narrowing schedule refuses on the narrowing
        // clause's message; the load-time pairing gate owns the overlap pairing.
        let (dir, per_row, _) = per_row_artifact(false);
        let overlapped = Settings {
            overlap: true,
            ..settings(0.0)
        };
        let refused = preflight(&per_row, &overlapped)
            .expect_err("an overlapped boot without a narrowing schedule refuses");
        assert!(
            refused.contains("per-row verify")
                && refused.contains("no width below its drafts")
                && refused.contains("--num-speculative-tokens-per-batch-size"),
            "the narrowing clause keeps its own message: {refused}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        // Per-row with overlap under a narrowing schedule serves: the pairing gate pairs
        // the `_scores` builds at load.
        let (dir, per_row, _) = per_row_artifact(false);
        let overlapped_narrowed = Settings {
            overlap: true,
            ..narrowed(0.0)
        };
        preflight(&per_row, &overlapped_narrowed)
            .expect("an overlapped boot pairs a narrowed per-row export");
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        // A sidecar-less export keeps its refusals: overlap alone still passes the
        // preflight matrix, and the feature `unserved` refuses by name still refuses.
        let (dir, artifact) = artifact("greedy", "argmax");
        assert_eq!(
            refusal(&artifact.engine_config, &overlapped, false, None),
            None,
            "the per-row clause refuses nothing a sidecar-less export asks for"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        let mut engine = test_support::engine_config();
        engine["sampling"]["enable_variable_logits"] = true.into();
        let engine: EngineConfig =
            serde_json::from_value(engine).expect("parse the engine_config section");
        assert_eq!(
            unserved(&engine, None),
            Some("variable logits per request".into())
        );
    }

    /// The sidecar's `per_row_verify` drives the flag, not inference: the
    /// same export without the key serves per-row off.
    #[test]
    fn speculation_reads_per_row_verify_from_the_sidecar() {
        let (dir, per_row, row_plan) = per_row_artifact(false);
        let resolved = speculation_asked(
            per_row.engine_config.speculative.as_ref(),
            &per_row.kv_cache,
            &row_plan,
            &settings(0.0),
        )
        .expect("a per-row export serves");
        assert!(resolved.per_row_verify, "the sidecar key turns it on");
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        let (dir, plain) = artifact("greedy", "argmax");
        let resolved = speculation_asked(
            plain.engine_config.speculative.as_ref(),
            &plain.kv_cache,
            &plan(&plain),
            &settings(0.0),
        )
        .expect("a plain export serves");
        assert!(!resolved.per_row_verify, "the absent key leaves it off");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// An export without the per-row sidecar keys boots with per-row verify
    /// off and resolves its plain speculation.
    #[test]
    fn a_sidecar_less_export_serves_the_speculation_it_always_did() {
        let (dir, plain) = artifact("greedy", "argmax");
        preflight(&plain, &settings(0.0)).expect("a plain export boots");
        let resolved = speculation_asked(
            plain.engine_config.speculative.as_ref(),
            &plain.kv_cache,
            &plan(&plain),
            &settings(0.0),
        )
        .expect("serves");
        assert!(resolved.enabled);
        assert_eq!(resolved.k, 3);
        assert_eq!(resolved.mixed_width, 3);
        assert!(resolved.mixed_follows_schedule);
        assert_eq!(resolved.block_reach, 0);
        assert_eq!(resolved.k_draft_reach, 2);
        assert!(!resolved.per_row_verify);
        assert!(!resolved.capabilities.mixed_verify);
        assert!(!resolved.capabilities.grammar_rows);
        assert!(!resolved.capabilities.vision_rows);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The whole per-row chain: a per-row
    /// artifact boots (the sidecar's schema), its speculation turns the
    /// flag on, its scheduler carries the per-row carrier, the boot's
    /// staging lays the carrier into the score inputs the graph declares,
    /// and the step's readback flows back through the confidence outputs.
    ///
    /// The missing-carrier decision is pinned here too: the same set that
    /// stages a served batch's carrier also stages a capture warmup's
    /// carrier-less verify batch as zeros — the boot's null probes carry
    /// the same `Verify { k }` plan with no carrier, so no point on the
    /// shared staging path can tell a served batch from a warmed one and
    /// none may assert; the carrier is pinned by the served step's staging
    /// instead.
    #[test]
    fn a_per_row_artifact_boots_and_serves_its_readback() {
        let (dir, artifact, plan) = per_row_artifact(false);
        let engine = &artifact.engine_config;

        // The boot's gate: a per-row export serves under a narrowing
        // schedule — the width choice its carrier's calibrator calibrates.
        preflight(&artifact, &narrowed(0.0)).expect("a per-row export boots");

        // The boot's flag: the sidecar's key turns per-row on.
        let speculation = speculation_asked(
            engine.speculative.as_ref(),
            &artifact.kv_cache,
            &plan,
            &narrowed(0.0),
        )
        .expect("serves");
        assert!(speculation.per_row_verify);

        // The boot's scheduler: the narrowed schedule carries the
        // calibrator, so the verify step carries its per-row carrier.
        let mut scheduler = per_row_scheduler(&artifact, &narrowed(0.0), &plan, speculation);

        // One prompt prefills, its context step flows drafts and scores
        // back, and the next step verifies with the carrier.
        scheduler.request_manager().enqueue(request(1));
        let prefill = (0..8)
            .find_map(|_| scheduler.construct_batch())
            .expect("the prompt prefills");
        assert!(prefill.sequences.iter().all(|row| row.is_prefilling));
        scheduler.advance(&flowed_back(prefill, &[0.25, 0.5, 0.75]));

        let verify = (0..8)
            .find_map(|_| scheduler.construct_batch())
            .expect("the decode step verifies");
        assert!(
            matches!(verify.spec_plan, SpecStepPlan::Verify { .. }),
            "a decode step verifies its drafts"
        );
        let carrier = verify
            .spec_per_row
            .as_ref()
            .expect("the scheduler carries the per-row carrier");
        assert_eq!(carrier.draft_scores[0].as_slice(), &[0.25, 0.5, 0.75]);
        assert_eq!(
            carrier.score_coeffs.len(),
            4,
            "the calibrator's coefficients"
        );

        // The boot's staging lays the carrier into the graph's score inputs; the kv group
        // is the empty layout, as the executor attaches `kv_steps` later.
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: engine.max_length,
            max_batch_size: engine.total_max_batch_size(),
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let cache = UnifiedKvCache::from_layout(
            &KVCacheLayout {
                page_size: 128,
                caches: Vec::new(),
            },
            &bounds,
            256 << 20,
            FakeBridge::SM_COUNT,
        )
        .expect("layout");
        cache.allocate(&mut FakeBridge::new()).expect("arena");
        let mut rt = FakeBridge::new();
        let kv = UnifiedKv::new(cache);
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false)
            .expect("the per-row set builds");
        set.update(&mut rt, &verify);
        let f32s = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
        };
        let scores = set
            .score_input_id(&mut rt, Field::DraftScores, 0)
            .expect("the graph declares the scores");
        assert_eq!(rt.device_bytes_id(scores), f32s(&[0.25, 0.5, 0.75]));
        let coeffs = set
            .score_input_id(&mut rt, Field::DraftScoreCoeffs, 0)
            .expect("the graph declares the coefficients");
        assert_eq!(rt.device_bytes_id(coeffs), f32s(&carrier.score_coeffs));

        // The missing-carrier pin: a capture warmup's carrier-less verify batch stages as
        // zeros, not a panic, as the boot's null probes carry the same plan.
        let mut warmup = verify;
        warmup.spec_per_row = None;
        set.update(&mut rt, &warmup);
        let scores = set
            .score_input_id(&mut rt, Field::DraftScores, 0)
            .expect("the graph declares the scores");
        assert_eq!(rt.device_bytes_id(scores), f32s(&[0.0; 3]));

        // The readback: the confidence outputs a per-row step returns flow
        // into its result — the scores the next step's carrier stages.
        let mut decoder =
            SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row plan builds");
        script_per_row_outputs(&mut rt, 1, 3);
        let mut output = engine_core::TensorMapHandle::default();
        let result = decoder.finish(&mut rt, &mut output, verify_batch(1, 3));
        let scores = result
            .spec_next_draft_scores
            .expect("the graph names the scores");
        assert_eq!(scores[0].as_slice(), &[0.0, 0.1, 0.2]);
        assert_eq!(
            result.spec_verify_lengths.as_deref(),
            Some(&[1_u32][..]),
            "the lengths read one value per row"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The settings a ladder serves under: capture on, no schedule, no
    /// overlap, greedy.
    fn ladder_settings() -> Settings {
        Settings {
            capture_decode: true,
            ..settings(0.0)
        }
    }

    /// `artifact`'s KV pool, budgeted for its pages: a spec artifact's 16MB
    /// pages need 32 of them for one maximum-length request, past the 256MB
    /// pool the capture fixtures' small-page artifacts fit in.
    fn spec_pool(artifact: &PipelineArtifact, rt: &mut FakeBridge) -> UnifiedKvCache {
        let engine = &artifact.engine_config;
        let bounds = LayoutBounds {
            n_devices: engine.devices.len(),
            data_parallel_degree: engine.replicas(),
            max_seq_len: engine.max_length,
            max_batch_size: engine.total_max_batch_size(),
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: engine
                .speculative
                .as_ref()
                .map_or(0, |spec| spec.draft_query_len),
        };
        let cache =
            UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 1 << 30, 148).expect("layout");
        cache.allocate(rt).expect("arena");
        cache
    }

    /// The capture-off hole (8.1's R2a): a ladder artifact whose graphs
    /// declare step limits passes the flag check — `capture_decode` is on —
    /// but `capture_asked` silently flips capture off, so the ladder never
    /// sweeps and serves K with only a scheduler warn. The boot refuses the
    /// combination by name.
    #[test]
    fn preflight_refuses_a_ladder_on_graphs_under_step_limits() {
        let (dir, mut artifact) = ladder_artifact("boot-ladder-step-limits", 4, None);
        artifact.engine_config.step_limits = Some(
            serde_json::from_value(serde_json::json!({
                "one_row_tokens": 128,
                "rows_by_row_tokens": {"1": 4},
                "max_batch_size": 4,
                "max_batch_input_tokens": 128,
            }))
            .expect("step limits"),
        );
        let refusal = preflight(&artifact, &ladder_settings())
            .expect_err("a ladder under step limits must refuse");
        assert!(refusal.contains("declare step"), "{refusal}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The composed refusal matrix (3.4's merge-point obligation): the
    /// ladder's refusals × per-row, both directions, every message its
    /// own. The ladder's refusing combinations fire unchanged on a
    /// per-row ladder — the narrowing clause does not shadow them,
    /// because the narrows predicate reads the sidecar ladder too — and
    /// the two lifted combinations (ladder+overlap, per-row+overlap)
    /// serve: the load-time pairing gate owns those pairings now, and a
    /// per-row ladder serves alone, its ladder the narrowing its carrier
    /// needs (the adaptive-width-source carry's closure).
    #[test]
    fn the_composed_refusal_matrix_pairs_per_row_with_the_ladder() {
        let schedule = || {
            VerifyWidthSchedule::new(vec![VerifyWidthRange {
                batch_start: 1,
                batch_end: 16,
                num_tokens: 2,
            }])
            .expect("a schedule")
        };
        let overlapped = Settings {
            overlap: true,
            ..ladder_settings()
        };
        let (plain_dir, plain) = ladder_artifact("boot-composed-plain-ladder", 4, None);
        let (per_row_dir, per_row) = per_row_ladder_artifact("boot-composed-per-row-ladder", 4);
        for artifact in [&plain, &per_row] {
            let ladder = artifact
                .engine_config
                .speculative
                .as_ref()
                .and_then(|spec| spec.adaptive_verify_widths.clone())
                .expect("the artifact records a ladder");
            assert_eq!(ladder, vec![1, 3]);

            // A CLI schedule refuses, by its own name: both choose the
            // decode width.
            let refused = preflight(
                artifact,
                &Settings {
                    verify_widths: Some(schedule()),
                    ..ladder_settings()
                },
            )
            .expect_err("a schedule refuses the ladder");
            assert!(
                refused.contains("--num-speculative-tokens-per-batch-size names a schedule"),
                "{refused}"
            );

            // Capture off refuses by its own name on the per-row ladder too: the narrowing
            // clause passes and does not shadow it.
            let refused = preflight(
                artifact,
                &Settings {
                    capture_decode: false,
                    ..ladder_settings()
                },
            )
            .expect_err("capture off refuses the ladder");
            assert!(refused.contains("device graph capture is off"), "{refused}");

            // 1.2's combo-3 guard, pinned directly (the sidecar cannot
            // craft a ladder on a plain export): unweakened by the flip.
            let refusal = adaptive_refusal(
                Some(&ladder),
                false,
                &artifact.engine_config,
                &ladder_settings(),
            )
            .expect("refused");
            assert!(
                refusal.contains("serves no speculative decoding"),
                "{refusal}"
            );

            // The lifts: the ladder alone serves, and so does the ladder
            // under overlap — plain or per-row.
            preflight(artifact, &ladder_settings()).expect("the ladder alone serves");
            preflight(artifact, &overlapped).expect("the ladder serves under overlap");
        }
        std::fs::remove_dir_all(&plain_dir).expect("remove artifact");
        std::fs::remove_dir_all(&per_row_dir).expect("remove artifact");

        // The sidecar ladder narrows a fed step with no schedule.
        assert!(narrows_decode_verify(&ladder_settings(), Some(&[1, 3]), 3));
        assert!(!narrows_decode_verify(&ladder_settings(), Some(&[3]), 3));
        assert!(!narrows_decode_verify(&ladder_settings(), None, 3));

        // Per-row-only arms without a ladder: under overlap the narrowing clause keeps its
        // message, and a narrowing schedule serves.
        let (dir, per_row, _) = per_row_artifact(false);
        let overlapped_plain = Settings {
            overlap: true,
            ..settings(0.0)
        };
        let refused = preflight(&per_row, &overlapped_plain)
            .expect_err("per-row under overlap still needs a narrowing width");
        assert!(
            refused.contains("no width below its drafts"),
            "the narrowing clause keeps its own message: {refused}"
        );
        let overlapped_narrowed = Settings {
            overlap: true,
            ..narrowed(0.0)
        };
        preflight(&per_row, &overlapped_narrowed)
            .expect("a narrowed per-row export serves under overlap");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// `batch` as a speculative forward returns it: one sampled token and
    /// K next drafts per row, as the fused graph would.
    fn advance_a_spec_step(scheduler: &mut Scheduler, batch: engine_core::ready_batch::ReadyBatch) {
        let k = 3;
        let rows = batch.batch_size();
        let result = ExecutionResult {
            sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
            spec_next_draft_tokens: Some(
                (0..rows)
                    .map(|row| {
                        (0..k)
                            .map(|draft| i64::try_from(row * k + draft).unwrap())
                            .collect()
                    })
                    .collect(),
            ),
            batch,
            ..ExecutionResult::default()
        };
        scheduler.advance(&result);
    }

    /// A ladder the boot wires without cost timing is choice-inert: every
    /// decode step verifies K, exactly as the adaptive-off serving beside it,
    /// and the placeholder-row marking the adaptive path adds is a no-op
    /// while the choice stays K.
    #[test]
    fn a_ladder_without_costs_serves_the_full_width() {
        let (dir, artifact) = ladder_artifact("boot-ladder-inert", 4, None);
        let engine = &artifact.engine_config;
        let spec = engine.speculative.as_ref().expect("speculative");
        let settings = ladder_settings();
        let scheduling = scheduling(
            settings.scheduling,
            &artifact.kv_cache,
            engine.total_prefill_token_budget(),
            Replicas::new(
                engine.replicas(),
                Some(spec),
                &artifact.kv_cache,
                &settings,
                engine.step_limits.as_ref(),
            )
            .expect("replicas"),
            false,
            engine.max_length,
            engine.step_limits.as_ref(),
        )
        .expect("scheduling");
        let plan = plan(&artifact);
        let speculation = speculation_asked(Some(spec), &artifact.kv_cache, &plan, &settings)
            .expect("the ladder serves");
        let checkpoint = Checkpoint {
            eos_token_ids: [2].into_iter().collect(),
            vocab_size: 32_000,
            sampleable_vocab: 32_000,
        };
        let bounds = LayoutBounds {
            n_devices: engine.devices.len(),
            data_parallel_degree: engine.replicas(),
            max_seq_len: engine.max_length,
            max_batch_size: engine.total_max_batch_size(),
            prefix_caching: settings.enable_prefix_caching,
            image_row_bytes: None,
            draft_query_len: spec.draft_query_len,
        };
        // A fresh pool per scheduler, as every boot's is: the spec artifact's 16MB pages
        // need 32 of them for one maximum-length request.
        let served = |adaptive: bool| -> Scheduler {
            let cache = UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 1 << 30, 148)
                .expect("layout");
            cache.allocate(&mut FakeBridge::new()).expect("arena");
            let config = scheduler_config(
                &settings,
                adaptive.then_some(spec),
                engine.replicas(),
                None,
                speculation,
                engine.total_max_batch_size(),
                engine.max_length,
                None,
                None,
            );
            Scheduler::serving(
                config,
                Arc::new(cache),
                Grammar::load("", "", &checkpoint.eos_token_ids, 0),
                decoder(&plan, &checkpoint, false),
                Some(DefaultSchedulingPolicy::new(scheduling)),
                Arc::new(engine_sched::SystemClock),
            )
        };
        let mut on = served(true);
        let mut off = served(false);
        let request = |id| Request {
            id: RequestId(id),
            prompt_tokens: (100..164).collect(),
            max_new_tokens: 8,
            eos_token_ids: smallvec![2],
            stream: Some(Arc::new(AsyncTokenStream::new(RequestId(id)))),
            ..Request::default()
        };
        for scheduler in [&mut on, &mut off] {
            scheduler.request_manager().enqueue(request(1));
            let prefill = scheduler
                .construct_batch()
                .expect("the prompt prefills as a context step");
            assert_eq!(prefill.spec_plan, SpecStepPlan::Context);
            advance_a_spec_step(scheduler, prefill);
        }
        for _ in 0..2 {
            let adaptive = on
                .construct_batch()
                .expect("the ladder serves a decode step");
            let fixed = off
                .construct_batch()
                .expect("adaptive-off serves the same step");
            // The controller has no costs to compare, so it keeps K: the
            // ladder serves identically to the adaptive-off scheduler.
            assert_eq!(adaptive.spec_plan, SpecStepPlan::Verify { k: 3 });
            assert_eq!(fixed.spec_plan, adaptive.spec_plan);
            // The adaptive path marks each row's placeholder drafts; with the choice always
            // K nothing reads the marking.
            assert!(!adaptive.spec_placeholder_rows.is_empty());
            assert!(fixed.spec_placeholder_rows.is_empty());
            advance_a_spec_step(&mut on, adaptive);
            advance_a_spec_step(&mut off, fixed);
        }
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The capture plan unions the sidecar's `verify_widths` with the CLI
    /// schedule, and under a ladder it is floor-aware, keyed on per-replica
    /// rows: every ladder width is captured at or above the floor, and below
    /// it K and, with mixed verify on, the mixed width (mixed steps run at
    /// `width.min(mixed_width)` at any batch size: dropping their graphs
    /// below the floor would silently fall back to eager).
    #[test]
    fn the_capture_plan_unions_the_widths_and_is_floor_aware() {
        let settings = ladder_settings();
        // Without a ladder the plan is the union at every row count.
        let mut engine_config = test_support::engine_config();
        let mut spec = test_support::speculative("greedy", "argmax");
        spec["verify_widths"] = serde_json::json!([1, 3]);
        engine_config["speculative"] = spec;
        let (union_dir, union_artifact) = write_spec_artifact("boot-capture-union", &engine_config);
        let mut rt = FakeBridge::new();
        let kv = spec_pool(&union_artifact, &mut rt);
        let union_plan = plan(&union_artifact);
        let union_spec = union_artifact
            .engine_config
            .speculative
            .as_ref()
            .expect("speculative");
        let with_schedule = Settings {
            verify_widths: Some(
                VerifyWidthSchedule::new(vec![VerifyWidthRange {
                    batch_start: 1,
                    batch_end: 16,
                    num_tokens: 2,
                }])
                .expect("a schedule"),
            ),
            ..settings.clone()
        };
        let union_speculation = speculation_asked(
            Some(union_spec),
            &union_artifact.kv_cache,
            &union_plan,
            &with_schedule,
        )
        .expect("serves");
        let runner = capture_runner(
            union_artifact.decoder(),
            with_schedule.verify_widths.as_ref(),
            &kv,
            &[],
            &union_speculation,
        )
        .expect("a runner");
        let shapes: HashSet<(usize, usize)> = (runner.decode_plan().iter())
            .map(|shape| (shape.rows, shape.q))
            .collect();
        // The exact union: every row count at every width the sidecar {1, 3} and the
        // schedule (2) name, each plus the committed token, and nothing else.
        let expected: HashSet<(usize, usize)> = (1..=16)
            .flat_map(|rows| [2, 3, 4].map(move |q| (rows, q)))
            .collect();
        assert_eq!(shapes, expected, "the union at every row count");
        std::fs::remove_dir_all(&union_dir).expect("remove artifact");

        // Under a ladder with a mixed width the plan is floor-aware.
        let (dir, artifact) = ladder_artifact("boot-capture-floor", 4, Some(2));
        let engine = &artifact.engine_config;
        let spec = engine.speculative.as_ref().expect("speculative");
        let mut rt = FakeBridge::new();
        let kv = spec_pool(&artifact, &mut rt);
        let mixed_plan = plan(&artifact);
        let with_mixed = Settings {
            enable_in_flight_batching: true,
            ..settings
        };
        let mixed_speculation =
            speculation_asked(Some(spec), &artifact.kv_cache, &mixed_plan, &with_mixed)
                .expect("mixed verify serves");
        assert!(mixed_speculation.capabilities.mixed_verify);
        assert_eq!(mixed_speculation.mixed_width, 2);
        let runner = capture_runner(
            artifact.decoder(),
            with_mixed.verify_widths.as_ref(),
            &kv,
            &[],
            &mixed_speculation,
        )
        .expect("a runner");
        let shapes: HashSet<(usize, usize)> = (runner.decode_plan().iter())
            .map(|shape| (shape.rows, shape.q))
            .collect();
        // Every ladder width, and the mixed width a mixed step runs at, at
        // or above the floor.
        for rows in [4, 8, 16] {
            for q in [2, 3, 4] {
                assert!(
                    shapes.contains(&(rows, q)),
                    "rows {rows} q {q} at the floor"
                );
            }
        }
        // Below the floor: K and the mixed width, and no ladder width.
        for rows in [1, 2, 3] {
            assert!(
                shapes.contains(&(rows, 4)),
                "rows {rows} verify K below the floor"
            );
            assert!(
                shapes.contains(&(rows, 3)),
                "rows {rows} keep the mixed width below the floor"
            );
            assert!(
                !shapes.contains(&(rows, 2)),
                "rows {rows} capture no ladder width below the floor"
            );
        }
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A per-row export's boot bounds its capture runner's query at the
    /// export's `K + 1`: the runner `capture_runner` builds replays a
    /// narrowed step with records that cover every query row the graph
    /// gives a row, not just the plan width's `w + 1`.
    #[test]
    fn a_per_row_boot_bounds_the_capture_query_at_the_export_width() {
        let (dir, artifact, plan) = per_row_artifact(false);
        let engine = &artifact.engine_config;
        let k = engine
            .speculative
            .as_ref()
            .expect("speculative")
            .num_speculative_tokens;
        // The schedule narrows a step below K.
        let w = 2;
        assert!(w < k, "the schedule narrows below the export's K");
        let mut rt = FakeBridge::new();
        let cache = spec_pool(&artifact, &mut rt);
        let speculation = speculation_asked(
            engine.speculative.as_ref(),
            &artifact.kv_cache,
            &plan,
            &narrowed(0.0),
        )
        .expect("serves");
        assert!(speculation.per_row_verify);
        let mut runner = capture_runner(
            artifact.decoder(),
            narrowed(0.0).verify_widths.as_ref(),
            &cache,
            &[],
            &speculation,
        )
        .expect("a runner");
        let kv = UnifiedKv::new(cache);
        let plan_shapes = runner.decode_plan();
        runner.warmup(&mut rt, &mut NoopTarget, &kv, &plan_shapes);
        // A narrowed per-row step: its steps stamped at the export's K + 1,
        // as the scheduler's per-row stamp widens them.
        let step = engine_rt::unified_warmup::null_probe_at_query(&kv, &[2], 32, w, true, k + 1);
        let records = runner
            .replay_records(&step)
            .expect("a captured graph serves the narrowed step");
        assert_eq!(
            records.max_lengths[0] as usize,
            k + 1,
            "the boot's runner bounds the replay's query at the export's K + 1"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A capture target that stages nothing and records no graph, for a
    /// boot test that warms a runner to read its replay records.
    struct NoopTarget;

    impl crate::artifact::capture::ShapeTarget for NoopTarget {
        fn stage_at_shape(&mut self, _: Option<crate::artifact::planned_input_set::ShapeRecords>) {}
    }

    impl engine_rt::capture_target::CaptureTarget for NoopTarget {
        fn stage(&mut self, _: &mut dyn engine_core::RuntimeBridge, _: &ReadyBatch) {}

        fn capture(
            &mut self,
            _: &mut dyn engine_core::RuntimeBridge,
            _: u64,
            key: u64,
        ) -> engine_core::TensorMapHandle {
            engine_core::TensorMapHandle::test_sentinel(u32::try_from(key).expect("a small key"))
        }

        fn replay(&mut self, _: &mut dyn engine_core::RuntimeBridge, _: u64, _: u64) {}
    }

    /// The same ladder with mixed verify off: no mixed step runs, so the
    /// mixed width captures nowhere, and below the floor the set holds
    /// K alone.
    #[test]
    fn the_capture_plan_holds_k_alone_below_the_floor_with_mixed_verify_off() {
        let (dir, artifact) = ladder_artifact("boot-capture-floor-unmixed", 4, Some(2));
        let engine = &artifact.engine_config;
        let spec = engine.speculative.as_ref().expect("speculative");
        let mut rt = FakeBridge::new();
        let kv = spec_pool(&artifact, &mut rt);
        let unmixed_plan = plan(&artifact);
        let without_mixed = Settings {
            enable_in_flight_batching: false,
            ..ladder_settings()
        };
        let unmixed_speculation = speculation_asked(
            Some(spec),
            &artifact.kv_cache,
            &unmixed_plan,
            &without_mixed,
        )
        .expect("the ladder serves");
        assert!(!unmixed_speculation.capabilities.mixed_verify);
        let runner = capture_runner(
            artifact.decoder(),
            without_mixed.verify_widths.as_ref(),
            &kv,
            &[],
            &unmixed_speculation,
        )
        .expect("a runner");
        let shapes: HashSet<(usize, usize)> = (runner.decode_plan().iter())
            .map(|shape| (shape.rows, shape.q))
            .collect();
        // Below the floor: K alone, neither the mixed width nor a ladder
        // rung.
        for rows in [1, 2, 3] {
            assert!(
                shapes.contains(&(rows, 4)),
                "rows {rows} verify K below the floor"
            );
            assert!(
                !shapes.contains(&(rows, 3)),
                "rows {rows} capture no mixed width below the floor"
            );
            assert!(
                !shapes.contains(&(rows, 2)),
                "rows {rows} capture no ladder width below the floor"
            );
        }
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The D5 mixed combination serves: a per-row step carries the rows a
    /// mixed batch holds — a decode row's stored scores beside a prefill
    /// row's lowest-bound fill — in one carrier.
    #[test]
    fn a_mixed_batch_serves_per_row_and_plain_rows_together() {
        // The scheduler's fill for an unscored row: its lowest bound, past which the
        // logistic saturates (engine-sched's SCORE_LIMIT).
        const SCORE_LIMIT: f32 = 64.0;

        let (dir, artifact, plan) = per_row_artifact(true);
        let mixed = Settings {
            enable_in_flight_batching: true,
            scheduling: DefaultSchedulingConfig {
                enable_chunked_prefill: true,
                prefill_token_budget: 8192,
                enable_in_flight_batching: true,
                ..DefaultSchedulingConfig::default()
            },
            ..narrowed(0.0)
        };
        let speculation = speculation_asked(
            artifact.engine_config.speculative.as_ref(),
            &artifact.kv_cache,
            &plan,
            &mixed,
        )
        .expect("serves");
        assert!(speculation.per_row_verify);
        assert!(speculation.capabilities.mixed_verify);

        let mut scheduler = per_row_scheduler(&artifact, &mixed, &plan, speculation);
        scheduler.request_manager().enqueue(request(1));
        let prefill = (0..8)
            .find_map(|_| scheduler.construct_batch())
            .expect("the first prompt prefills");
        assert!(prefill.sequences.iter().all(|row| row.is_prefilling));
        scheduler.advance(&flowed_back(prefill, &[0.25, 0.5, 0.75]));
        scheduler.request_manager().enqueue(request(2));

        // The step that joins the queued prompt to the decoding row: a
        // mixed verify step, one carrier over both rows.
        let mut mixed_step = None;
        for _ in 0..8 {
            let batch = scheduler.construct_batch().expect("a step");
            let joins = batch.sequences.iter().any(|row| row.is_prefilling)
                && batch.sequences.iter().any(|row| !row.is_prefilling);
            if joins {
                mixed_step = Some(batch);
                break;
            }
            scheduler.advance(&flowed_back(batch, &[0.25, 0.5, 0.75]));
        }
        let mixed_step =
            mixed_step.expect("a mixed step joins the prefill row to the decoding row");
        assert!(
            matches!(mixed_step.spec_plan, SpecStepPlan::Verify { .. }),
            "a mixed step verifies its decode rows' drafts"
        );
        let carrier = mixed_step
            .spec_per_row
            .as_ref()
            .expect("the mixed step carries the per-row carrier");
        for (seq, scores) in mixed_step.sequences.iter().zip(&carrier.draft_scores) {
            if seq.is_prefilling {
                assert_eq!(
                    scores.as_slice(),
                    &[-SCORE_LIMIT; 3],
                    "a row the previous step scored none carries the lowest bound"
                );
            } else {
                assert_eq!(
                    scores.as_slice(),
                    &[0.25, 0.5, 0.75],
                    "a row the previous step scored carries its scores"
                );
            }
        }
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }
}

#[cfg(test)]
mod memory_tests {
    use std::path::PathBuf;

    use engine_core::{
        memory_ledger::{self, DEFAULT_FALLBACK_EAGER_PEAK_BYTES, Measurement},
        pipeline_artifact::{
            PipelineArtifact,
            test_support::{graphs, mha_cache, temp_artifact, write_artifact},
        },
        test_util::{FakeAllocStats, FakeBridge},
    };
    use engine_kv::{LayoutBounds, UnifiedKvCache};

    use super::{
        Claims, DecoderPlan, DeviceMemory, KvArenaBacking, ModelExecutor, Settings, Speculation,
        StandIn, UnifiedKv, capture_graphs, capture_runner, default_test_settings, eager_room,
        fallback_eager_peak, hold_resident, measure, memory_probe, run_verify_cost_sweep, size,
        size_in_place, stand_in, unmeasured_eager_peak,
    };
    use crate::artifact::executor::tests::{
        plain_decoder_plan, plain_executor_on, script_per_row_outputs, test_artifact, test_bounds,
    };

    const GIB: u64 = 1 << 30;

    /// One device of `total` bytes with `free` free that runs the warmups,
    /// reporting allocation statistics when `measured`.
    fn device(total: u64, free: u64, measured: bool) -> FakeBridge {
        let rt = FakeBridge::new()
            .with_execute_recording()
            .with_graph_recording();
        rt.set_device_memory(vec![(
            usize::try_from(total).unwrap(),
            usize::try_from(free).unwrap(),
        )]);
        if measured {
            rt.set_alloc_stats(FakeAllocStats::new(&[GIB]));
        }
        rt
    }

    /// The pool [`super::boot`] sizes for the test artifact's decoder on
    /// `rt`, in its order: the resident override, the fallback decision, the
    /// stand-in, the warmups and the sized arena.
    fn sized(
        test: &str,
        rt: &mut FakeBridge,
        settings: &Settings,
    ) -> Result<UnifiedKvCache, String> {
        let (artifact, bounds) = test_artifact(test);
        let devices = bounds.n_devices;
        let resident_set = settings.device_resident_bytes.is_some();
        hold_resident(rt, settings);
        let fallback = fallback_eager_peak(&*rt, devices, settings);
        let (kv, at_arena) = stand_in(
            rt,
            artifact.decoder(),
            &bounds,
            settings.device_memory_utilization,
            resident_set,
            StandIn {
                backing: KvArenaBacking::Reallocate,
                fallback_eager_peak: fallback.unwrap_or(0),
                claims: Claims::default(),
            },
            |_, _| Ok(()),
        )?;
        let mark = memory_probe::mark(&*rt, devices);
        let mut executor = plain_executor_on(test, rt, kv.clone());
        let measurement = measure(
            rt,
            &mut executor,
            &mark,
            Some(64),
            false,
            fallback.is_none(),
            false,
        )?;
        size(
            rt,
            &kv,
            &mut executor,
            &measurement,
            &at_arena,
            settings.device_memory_utilization,
            false,
            fallback,
            resident_set,
            Claims::default(),
        )
    }

    fn huge_bytes(cache: &UnifiedKvCache) -> u64 {
        cache.arena_layout().huge_bytes
    }

    /// What a 180 GiB device with 150 GiB free offers at 0.9 utilization,
    /// less `claims`.
    fn offer_less(claims: u64) -> u64 {
        (162 - 30) * GIB - claims
    }

    fn assert_pool(cache: &UnifiedKvCache, expected: u64) {
        let pool = cache.arena_layout().pool_bytes;
        let huge = huge_bytes(cache);
        assert!(
            pool.abs_diff(expected) <= huge,
            "the pool {pool} is {expected} to within {huge}"
        );
    }

    /// A runtime that reports no allocation statistics sizes the pool from
    /// the default fallback eager peak: the offer less that peak and the
    /// margin, which capture holds as its eager room.
    #[test]
    fn a_runtime_with_no_statistics_sizes_on_a_fallback_claim() {
        let settings = crate::artifact::boot::tests::settings();
        let mut rt = device(180 * GIB, 150 * GIB, false);
        let claims = DEFAULT_FALLBACK_EAGER_PEAK_BYTES + memory_ledger::margin_bytes();
        assert_eq!(
            fallback_eager_peak(&rt, 1, &settings),
            Some(DEFAULT_FALLBACK_EAGER_PEAK_BYTES)
        );
        let cache = sized("unmeasured-pool", &mut rt, &settings).expect("a sized pool");
        assert_pool(&cache, offer_less(claims));
        assert_eq!(
            eager_room(
                &Measurement::default(),
                1,
                Some(DEFAULT_FALLBACK_EAGER_PEAK_BYTES)
            ),
            vec![usize::try_from(claims).unwrap()]
        );
    }

    /// A `statically_sized` boot measures nothing even on a runtime that
    /// reports statistics: its eager room is the eager peak its pool was
    /// sized from and the margin, not the margin alone.
    #[test]
    fn a_statically_sized_boot_holds_the_eager_peak_it_was_sized_from() {
        let settings = Settings {
            fallback_eager_peak_bytes: Some(2 * GIB),
            ..crate::artifact::boot::tests::settings()
        };
        let margin = memory_ledger::margin_bytes();
        let peak = unmeasured_eager_peak(None, KvArenaBacking::StaticallySized, &settings);
        assert_eq!(peak, Some(2 * GIB));
        assert_eq!(
            eager_room(&Measurement::default(), 1, peak),
            vec![usize::try_from(2 * GIB + margin).unwrap()]
        );
        // A measuring boot claims no fallback; one with no statistics, its own.
        for backing in [KvArenaBacking::VmmGrow, KvArenaBacking::Reallocate] {
            assert_eq!(unmeasured_eager_peak(None, backing, &settings), None);
            assert_eq!(
                unmeasured_eager_peak(Some(3 * GIB), backing, &settings),
                Some(3 * GIB)
            );
        }
    }

    /// A `statically_sized` pool, sized before any warmup, still leaves room
    /// for the engine's claims a measured boot's ledger makes: the
    /// block-diffusion denoiser's second copy of the weights.
    #[test]
    fn a_statically_sized_pool_leaves_room_for_the_engine_claims() {
        let (artifact, bounds) = test_artifact("statically-sized-claims");
        let margin = memory_ledger::margin_bytes();
        let pool = |claims: Claims| {
            let mut rt = device(180 * GIB, 150 * GIB, true);
            let (kv, _) = stand_in(
                &mut rt,
                artifact.decoder(),
                &bounds,
                0.9,
                false,
                StandIn {
                    backing: KvArenaBacking::StaticallySized,
                    fallback_eager_peak: 2 * GIB,
                    claims,
                },
                |_, _| Ok(()),
            )
            .expect("the statically sized pool");
            kv.cache().clone()
        };
        assert_pool(&pool(Claims::default()), offer_less(2 * GIB + margin));
        let denoiser = Claims {
            denoiser_weight_bytes: usize::try_from(4 * GIB).unwrap(),
            ..Claims::default()
        };
        assert_pool(&pool(denoiser), offer_less(6 * GIB + margin));
    }

    /// `--fallback-eager-peak-bytes` sizes only a boot on a runtime that
    /// reports no statistics: a measuring boot's pool is unchanged by it.
    #[test]
    fn the_fallback_eager_peak_flag_sizes_only_an_unmeasured_boot() {
        let settings = Settings {
            fallback_eager_peak_bytes: Some(2 * GIB),
            ..crate::artifact::boot::tests::settings()
        };
        let margin = memory_ledger::margin_bytes();
        let mut rt = device(180 * GIB, 150 * GIB, false);
        let cache = sized("fallback-flag-unmeasured", &mut rt, &settings).expect("a sized pool");
        assert_pool(&cache, offer_less(2 * GIB + margin));
        // A measuring boot ignores the flag: its claims are its measured peaks.
        let mut rt = device(180 * GIB, 150 * GIB, true);
        assert_eq!(fallback_eager_peak(&rt, 1, &settings), None);
        let cache = sized("fallback-flag-measured", &mut rt, &settings).expect("a sized pool");
        assert_pool(&cache, offer_less(margin));
    }

    /// A fallback eager peak the offer cannot hold refuses the boot by the
    /// flag that sets it: the batch flags do not change that claim.
    #[test]
    fn a_fallback_eager_peak_past_the_offer_is_refused_by_name() {
        let settings = Settings {
            fallback_eager_peak_bytes: Some(200 * GIB),
            ..crate::artifact::boot::tests::settings()
        };
        let mut rt = device(180 * GIB, 150 * GIB, false);
        let Err(why) = sized("fallback-past-offer", &mut rt, &settings) else {
            panic!("a fallback eager peak past the offer sized a pool");
        };
        assert!(why.contains("Lower --fallback-eager-peak-bytes"), "{why}");
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// A device that reports no free memory (a backend whose free-memory
    /// query reads 0) leaves the ledger no offer: resident = total, so the
    /// boot is refused and the refusal names `--device-resident-bytes`. With
    /// the flag set, the pool is `total * utilization - flag - claims`.
    #[test]
    fn a_device_that_reports_no_free_memory_sizes_a_pool_only_with_the_flag() {
        // Without the flag: refused at the stand-in's offer, naming it.
        let mut rt = device(180 * GIB, 0, true);
        let Err(why) = sized(
            "no-free-memory",
            &mut rt,
            &crate::artifact::boot::tests::settings(),
        ) else {
            panic!("a device that reports no free memory sized a pool");
        };
        assert!(why.contains("pass --device-resident-bytes"), "{why}");

        // With the flag: resident is the flag's figure, so the pool is
        // `total * utilization - flag - claims`.
        let settings = Settings {
            device_resident_bytes: Some(30 * GIB),
            ..crate::artifact::boot::tests::settings()
        };
        let mut rt = device(180 * GIB, 0, true);
        let cache = sized("no-free-memory-resident", &mut rt, &settings).expect("a sized pool");
        assert_pool(&cache, offer_less(memory_ledger::margin_bytes()));
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// A resident figure at or above the device's total leaves no free memory:
    /// the refusal blames the flag instead of asking for it.
    #[test]
    fn a_resident_figure_past_the_device_total_is_refused_by_the_flag() {
        let settings = Settings {
            device_resident_bytes: Some(200 * GIB),
            ..crate::artifact::boot::tests::settings()
        };
        let mut rt = device(180 * GIB, 150 * GIB, true);
        let Err(why) = sized("resident-past-total", &mut rt, &settings) else {
            panic!("a resident figure past the device total sized a pool");
        };
        assert!(
            why.contains("--device-resident-bytes leaves the device no free memory"),
            "{why}"
        );
        assert!(!why.contains("pass --device-resident-bytes"), "{why}");
    }

    /// The KV arena is clamped to the smallest max single allocation the
    /// devices report: a cap below the pool binds, one above it does not.
    #[test]
    fn the_arena_cap_binds_only_below_the_pool() {
        let boot = |test: &str, cap: Option<u64>| {
            let mut rt = device(180 * GIB, 150 * GIB, true);
            if let Some(cap) = cap {
                rt.set_max_single_allocation_bytes(&[cap]);
            }
            let cache = sized(test, &mut rt, &crate::artifact::boot::tests::settings())
                .expect("a sized pool");
            (cache.arena_layout().total_bytes, huge_bytes(&cache))
        };
        let uncapped = boot("cap-none", None);
        // A cap above the pool leaves it alone.
        assert_eq!(boot("cap-above", Some(200 * GIB)), uncapped);
        // A cap below the pool binds: the arena fits inside it, to within the
        // huge page the planner cannot split.
        let cap = 20 * GIB;
        let (arena, huge) = boot("cap-below", Some(cap));
        assert!(arena <= cap, "the arena {arena} exceeds the cap {cap}");
        assert!(
            arena + huge > cap,
            "the arena {arena} stopped more than a huge page below the cap {cap}"
        );
    }

    /// The stand-in's geometry is planned for the capped offer: with the cap
    /// below two huge pages of the exact LCM, the padding search picks a huge
    /// page the cap holds, where the uncapped offer picks the exact LCM.
    #[test]
    fn the_stand_in_geometry_is_planned_for_the_capped_offer() {
        // Pages of 5.5 MiB and 6 MiB: exact LCM 66 MiB, and the smaller page
        // pads to 6 MiB within the declared padding fraction.
        let cache = |name: &str, layers: usize| {
            let mut cache = mha_cache(name, layers);
            cache["leaves"][0]["stride_alignment"] = serde_json::json!(512 << 10);
            cache
        };
        let kv_cache =
            serde_json::json!({"page_size": 128, "caches": [cache("a", 11), cache("b", 12)]});
        let dir = write_artifact(
            &temp_artifact("capped-stand-in-geometry"),
            &graphs(),
            &serde_json::json!({ "kv_cache": kv_cache }),
        );
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let planned = |cap: Option<u64>, backing: KvArenaBacking| {
            let mut rt = device(180 * GIB, 150 * GIB, true);
            if let Some(cap) = cap {
                rt.set_max_single_allocation_bytes(&[cap]);
            }
            rt.set_growable_page_bytes(&[2 << 20]);
            let (kv, _) = stand_in(
                &mut rt,
                artifact.decoder(),
                &test_bounds(),
                0.9,
                false,
                StandIn {
                    backing,
                    fallback_eager_peak: 0,
                    claims: Claims::default(),
                },
                |_, _| Ok(()),
            )
            .expect("the stand-in");
            (huge_bytes(kv.cache()), kv.cache().is_growable())
        };
        let huge = |cap| planned(cap, KvArenaBacking::Reallocate).0;
        assert_eq!(
            huge(None),
            66 << 20,
            "the exact LCM when nothing caps the offer"
        );
        assert_eq!(
            huge(Some(120 << 20)),
            6 << 20,
            "the padding search picks a page the cap holds"
        );
        // A reservation is not one allocation, so the cap does not shape it.
        assert_eq!(
            planned(Some(120 << 20), KvArenaBacking::VmmGrow),
            (66 << 20, true),
            "vmm_grow plans the uncapped offer on a reservation"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A `vmm_grow` boot's stand-in, executor and measured room: the state
    /// [`capture_graphs`] runs in.
    fn vmm_grow_boot(
        test: &str,
        rt: &mut FakeBridge,
        settings: &Settings,
    ) -> (
        UnifiedKv,
        ModelExecutor,
        DecoderPlan,
        Measurement,
        Vec<DeviceMemory>,
    ) {
        let (artifact, bounds) = test_artifact(test);
        rt.set_growable_page_bytes(&[2 << 20]);
        let (kv, at_arena) = stand_in(
            rt,
            artifact.decoder(),
            &bounds,
            settings.device_memory_utilization,
            false,
            StandIn {
                backing: KvArenaBacking::VmmGrow,
                fallback_eager_peak: 0,
                claims: Claims::default(),
            },
            |_, _| Ok(()),
        )
        .expect("the growable stand-in");
        assert!(kv.cache().is_growable(), "the arena is a reservation");
        let mut executor = plain_executor_on(test, rt, kv.clone());
        let plan = plain_decoder_plan();
        let mark = memory_probe::mark(&*rt, bounds.n_devices);
        let measurement = measure(rt, &mut executor, &mark, Some(64), true, true, false)
            .expect("the warmups measure");
        (kv, executor, plan, measurement, at_arena)
    }

    /// A `vmm_grow` boot captures its graphs before it sizes the pool: the
    /// default artifact's headless cache never asks the ordinals, so
    /// capture runs while the pool is still a stand-in.
    #[test]
    fn vmm_grow_captures_before_sizing() {
        let settings = crate::artifact::boot::tests::settings();
        let mut rt = device(180 * GIB, 150 * GIB, true);
        let (kv, mut executor, plan, measurement, at_arena) =
            vmm_grow_boot("vmm-grow-capture-default", &mut rt, &settings);
        let (artifact, bounds) = test_artifact("vmm-grow-capture-default");
        let room = eager_room(&measurement, bounds.n_devices, None);
        capture_graphs(
            &mut rt,
            &mut executor,
            artifact.decoder(),
            &settings,
            &plan,
            kv.cache(),
            &Speculation::default(),
            &room,
            false,
            false,
            &[usize::MAX],
        )
        .expect("capture runs before the pool is sized");
        assert!(executor.graph_captured_count() > 0);
        assert!(kv.cache().is_stand_in(), "the pool is not sized yet");
        size_in_place(
            &mut rt,
            &kv,
            &measurement,
            &at_arena,
            &settings,
            Claims::default(),
        )
        .expect("the pool sizes in place after capture");
    }

    /// The depth-64 gate reads the boot's ordinals: a cache with query
    /// heads and an ordinal the driver cannot open refuses capture
    /// instead of capturing ungated.
    #[test]
    fn depth_64_capture_gate_reads_the_boot_ordinals() {
        let settings = crate::artifact::boot::tests::settings();
        let mut cache = mha_cache("", 32);
        cache["num_q_heads"] = serde_json::json!(64);
        cache["head_dim"] = serde_json::json!(64);
        cache["leaves"][0]["bytes_per_page"] = serde_json::json!(2 * 32 * 128 * 8 * 64 * 2);
        let dir = write_artifact(
            &temp_artifact("vmm-grow-capture-heads"),
            &graphs(),
            &serde_json::json!({"kv_cache": {"page_size": 128, "caches": [cache]}}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        std::fs::remove_dir_all(&dir).expect("remove the artifact dir");
        let mut rt = device(180 * GIB, 150 * GIB, true);
        rt.set_growable_page_bytes(&[2 << 20]);
        let bounds = test_bounds();
        let (kv, _) = stand_in(
            &mut rt,
            artifact.decoder(),
            &bounds,
            settings.device_memory_utilization,
            false,
            StandIn {
                backing: KvArenaBacking::VmmGrow,
                fallback_eager_peak: 0,
                claims: Claims::default(),
            },
            |_, _| Ok(()),
        )
        .expect("the growable stand-in");
        let mut executor = plain_executor_on("vmm-grow-capture-heads", &mut rt, kv.clone());
        let plan = plain_decoder_plan();
        let why = capture_graphs(
            &mut rt,
            &mut executor,
            artifact.decoder(),
            &settings,
            &plan,
            kv.cache(),
            &Speculation::default(),
            &[],
            false,
            false,
            &[usize::MAX],
        )
        .expect_err("the depth-64 gate reads the boot's ordinals");
        assert!(
            why.contains("accelerator 18446744073709551615 cannot be opened"),
            "{why}"
        );
    }

    /// The ladder artifact and its two-row bounds: the sweep's engine
    /// config, with the adaptive ladder and its floor recorded.
    fn ladder_artifact_and_bounds(test: &str) -> (PathBuf, PipelineArtifact, LayoutBounds) {
        let mut engine_config = engine_core::pipeline_artifact::test_support::engine_config();
        let mut spec =
            engine_core::pipeline_artifact::test_support::speculative("greedy", "argmax");
        spec["verify_widths"] = serde_json::json!([1, 3]);
        spec["adaptive_verify_widths"] = serde_json::json!([1, 3]);
        spec["adaptive_verify_min_batch_size"] = serde_json::json!(2);
        engine_config["speculative"] = spec;
        engine_config["max_batch_size"] = 2.into();
        engine_config["max_length"] = 128.into();
        engine_config["max_batch_input_tokens"] = 64.into();
        engine_config["prefill_token_budget"] = 64.into();
        let dir = write_artifact(
            &temp_artifact(test),
            &graphs(),
            &serde_json::json!({
                "engine_config": engine_config,
                "kv_cache": {"page_size": 128, "caches": [mha_cache("", 1)]},
            }),
        );
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let bounds = LayoutBounds {
            max_batch_size: 2,
            max_seq_len: 128,
            ..test_bounds()
        };
        (dir, artifact, bounds)
    }

    /// The reserved stand-in a `vmm_grow` boot captures against, with the
    /// bridge it stands on.
    fn growable_stand_in(
        rt: &mut FakeBridge,
        artifact: &PipelineArtifact,
        bounds: &LayoutBounds,
    ) -> UnifiedKv {
        rt.set_growable_page_bytes(&[2 << 20]);
        let (kv, _) = stand_in(
            rt,
            artifact.decoder(),
            bounds,
            0.9,
            false,
            StandIn {
                backing: KvArenaBacking::VmmGrow,
                fallback_eager_peak: 0,
                claims: Claims::default(),
            },
            |_, _| Ok(()),
        )
        .expect("the stand-in");
        assert!(
            kv.is_stand_in(),
            "the reserved stand-in holds the null page"
        );
        kv
    }

    /// The speculative executor over `kv`, its grid captured as the boot
    /// captures it: before sizing, on the reserved arena.
    fn captured_spec_executor(
        test: &str,
        rt: &mut FakeBridge,
        artifact: &PipelineArtifact,
        kv: &UnifiedKv,
        speculation: &Speculation,
    ) -> ModelExecutor {
        use engine_core::{ModelHandle, safetensors::WeightLoader};

        use crate::artifact::{
            model::Model, planned_input_set::PlannedInputSet, spec_decode::SpecDecoder,
        };

        let tree: engine_batch::Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
            ]},
            {"name": "kv", "kind": "paged_kv", "children": [[
                {"name": "kv_blocks", "dtype": "bfloat16",
                 "shape": ["pages", 2, 1, 128, 8, 128], "device": "gpu:0", "buffer": true},
                {"name": "cache_lengths", "dtype": "uint32", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "lookup_table", "dtype": "uint32", "shape": ["batch_size", "max_pages"],
                 "device": "gpu:0"},
                {"name": "max_prompt_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
                {"name": "max_cache_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
                {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"},
                {"name": "attention_dispatch_metadata", "dtype": "int64", "shape": [4],
                 "device": "cpu:0"},
                {"name": "mixed_step_split", "dtype": "uint32", "shape": [7], "device": "cpu:0"}
            ]]},
            {"name": "spec", "kind": "spec_decode", "children": [
                {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", "k"],
                 "device": "gpu:0"},
                {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "temperature", "dtype": "float32", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
                {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"}
            ]}
        ]))
        .expect("the decoder's inputs");
        let dims = (engine_batch::tree::leaves(&tree).into_iter())
            .flat_map(|(_, tensor)| tensor.shape.iter())
            .filter_map(|dim| match dim {
                engine_batch::Dim::Symbolic(name) => Some((name.clone(), 4096)),
                engine_batch::Dim::Static(_) => None,
            })
            .collect();
        let plan = DecoderPlan::new(
            &tree,
            None,
            &dims,
            &crate::artifact::decoder_plan::Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("the plan");
        let inputs =
            PlannedInputSet::new(2, 0, &plan, rt, kv, None, false).expect("bound from the plan");
        let weights_dir = temp_artifact(&format!("{test}-weights"));
        std::fs::create_dir_all(&weights_dir).expect("create the checkpoint dir");
        let header = b"{}";
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header);
        std::fs::write(weights_dir.join("model.safetensors"), file).expect("write the checkpoint");
        let weights =
            WeightLoader::load(&weights_dir, str::to_owned).expect("an empty checkpoint loads");
        let (model, tokens) =
            Model::fake_spec(ModelHandle::test_sentinel(3), SpecDecoder::fake(3), weights);
        let mut executor =
            ModelExecutor::new((model, tokens), None, inputs, None, kv.clone(), false);
        let runner = capture_runner(artifact.decoder(), None, kv.cache(), &[], speculation)
            .expect("a runner");
        executor
            .capture_decode(rt, runner, &[], false, false)
            .expect("the grid captures on the stand-in");
        executor
    }

    /// The timing sweep needs the sized pool: a `vmm_grow` boot captures
    /// before it sizes, so a sweep run against the reserved stand-in
    /// records no timing — every entry untimed, never a null-page timing
    /// read as real memory. Once the pool is sized in place the same
    /// sweep times its entries.
    #[test]
    fn the_sweep_times_the_sized_pool_not_the_stand_in() {
        let (dir, artifact, bounds) = ladder_artifact_and_bounds("sweep-stand-in");
        let engine = &artifact.engine_config;
        let mut rt = device(32 << 20, 32 << 20, false);
        let kv = growable_stand_in(&mut rt, &artifact, &bounds);
        let speculation = Speculation {
            enabled: true,
            k: 3,
            ..Speculation::default()
        };
        let mut executor =
            captured_spec_executor("sweep-stand-in", &mut rt, &artifact, &kv, &speculation);

        // The sized pool's sweep replays and reads the graph's outputs
        // back, so the fake map must answer to them.
        script_per_row_outputs(&mut rt, 2, 3);

        // The sweep against the stand-in: every entry untimed, the
        // stand-in refusal the boot's placement depends on.
        let settings = default_test_settings();
        let costs = run_verify_cost_sweep(
            engine,
            &speculation,
            kv.cache(),
            engine.max_length,
            &settings,
            &mut executor,
            &mut rt,
        );
        assert!(!costs.is_empty(), "the ladder records its entries");
        assert!(
            costs.iter().all(|cost| cost.step_time_s.is_none()),
            "a stand-in pool times nothing: {costs:?}"
        );

        // The pool sized in place: the same sweep times its entries.
        let pool =
            kv.cache().min_pool_bytes().expect("a stand-in") + kv.cache().arena_layout().huge_bytes;
        kv.size_in_place(&mut rt, pool, false)
            .expect("the pool sizes in place");
        assert!(!kv.is_stand_in(), "the sized pool holds real pages");
        let costs = run_verify_cost_sweep(
            engine,
            &speculation,
            kv.cache(),
            engine.max_length,
            &settings,
            &mut executor,
            &mut rt,
        );
        assert!(
            costs.iter().any(|cost| cost.step_time_s.is_some()),
            "the sized pool times its entries: {costs:?}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }
}
