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
//! The boot of a pipeline artifact, which `engine-executor` serves. The flags
//! it honors become [`engine_driver::artifact::Settings`]; any other flag set on the
//! command line is refused by name, so a deployment never runs without
//! something it asked for.

use std::sync::Arc;

use clap::{ArgMatches, CommandFactory as _, parser::ValueSource};
use engine_core::{
    RequestImage, SamplerConfig,
    disagg::DisaggConfig,
    pipeline_artifact::{EngineConfig, PipelineArtifact, VisionMetadata},
    vision_plan::VisionPlan,
};
use engine_driver::artifact::{KvTier, MixedVerify};
use engine_rt::vision_preprocess_graph::{GraphImagePreprocessor, GraphVideoPreprocessor};
use engine_sched::DefaultSchedulingConfig;
use engine_server::media::MediaPreprocessor;
use tracing::{error, info, warn};

use crate::{
    Booted, BootedEngine, Cli, block_diffusion_conflicting_flags, disagg_config_from_cli,
    dkv_settings_from_cli, dp_cross_replica_prefix_copy, host_tier_from_cli,
    in_flight_batching_requested, resolve_max_image_embedding_rows, resolve_served_model_name,
    scheduling_flags, start_telemetry, warn_inert_shortest_first,
};

/// The flags this boot honors, by clap id.
const HONORED: &[&str] = &[
    "model_id",
    "served_model_name",
    "model_version",
    "model_mef_path",
    "weights_path",
    "spec_model_path",
    "device_memory_utilization",
    "fallback_eager_peak_bytes",
    "device_resident_bytes",
    "max_new_tokens",
    "enable_in_flight_batching",
    "no_enable_in_flight_batching",
    "enable_spec_decode_mixed_batches",
    "num_speculative_tokens_per_batch_size",
    "num_speculative_tokens_mixed_batch",
    "adaptive_speculative_cost_context_length",
    "synthetic_acceptance_length",
    "scheduling_strategy",
    "sjf_prefill_head_share",
    "enable_chunked_prefill",
    "no_enable_chunked_prefill",
    "max_queue_size",
    "ep_idle_step",
    "dp_prefill_max_hold_us",
    "dp_prefill_balance_threshold",
    "decode_priority_kv_pct",
    "max_pending_tier_lookups",
    "enable_dp_cross_replica_prefix_copy",
    "no_enable_dp_cross_replica_prefix_copy",
    "grammar_park_timeout_secs",
    "grammar_cache_max_bytes",
    "decode_stall_timeout_secs",
    "device_graph_capture",
    "no_device_graph_capture",
    "overlap",
    "no_overlap",
    "enable_prefix_caching",
    "no_enable_prefix_caching",
    "keep_weight_pages",
    "max_vision_cache_bytes",
    "enable_device_vision_cache",
    "max_image_embedding_rows",
    "host_offload_max_gb",
    "disk_offload_dir",
    "disk_offload_max_gb",
    "disk_offload_direct_io",
    "host_staging_mlock",
    "host_staging_alloc",
    "num_h2d_onload_lanes",
    "num_disk_workers",
    "hisparse_host_gb",
    "dkv_endpoint",
    "dkv_load_timeout_ms",
    "dkv_load_breaker_cooldown_ms",
    "dkv_load_breaker_failure_threshold",
    "dkv_plan_ttl_ms",
    "dkv_overlap_peer_lookups",
    "dkv_offload_peer_loads",
    "dkv_recurrent_state",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "thinking_temperature",
    "seed",
    "address",
    "metrics_address",
    "kernel_trace_level",
    "kernel_sample_stride",
    "kernel_trace_headers",
    "otlp_max_kernel_spans",
    "kernel_trace_disarm_linger_ms",
    "shutdown_timeout",
    "disagg_role",
    "disagg_lease_ms",
    "disagg_max_lease_ms",
    "disagg_renew_every_ms",
    "disagg_renew_for_ms",
    "disagg_post_margin_ms",
    "disagg_landing_margin_ms",
    "disagg_read_deadline_ms",
    "disagg_admission_wait_ms",
    "disagg_import_shed",
    "disagg_import_reuse",
    "disagg_whole_prefill_budget_tokens",
    "disagg_reserve_fast_refusal",
    "disagg_quarantine_ms",
    "disagg_shutdown_drain_ms",
    "disagg_pipeline_manifest",
    "disagg_pipeline_artifact",
    "disagg_import_output_reserve",
    "kv_output_budget_tokens",
    "kv_recompute_wait_max_ms",
    "runtime_state_dir",
    "config_file",
    "print_config",
];

/// The flags set on the command line or in `--config-file` that this boot does
/// not honor, as spelled there.
pub(crate) fn refused_flags(flags: &ArgMatches) -> Vec<String> {
    Cli::command()
        .get_arguments()
        .filter(|arg| {
            let id = arg.get_id().as_str();
            !HONORED.contains(&id) && flags.value_source(id) == Some(ValueSource::CommandLine)
        })
        .map(|arg| {
            arg.get_long()
                .map_or_else(|| arg.get_id().to_string(), |long| format!("--{long}"))
        })
        .collect()
}

/// Boots the engine that serves `artifact` from `cli`'s flags.
///
/// # Errors
/// A flag this boot does not honor, an artifact or checkpoint
/// `engine-executor` refuses, or telemetry that cannot start.
pub(crate) async fn boot(
    cli: &Cli,
    flags: &ArgMatches,
    artifact: &PipelineArtifact,
) -> Result<Booted, String> {
    let refused = refused_flags(flags);
    if !refused.is_empty() {
        return Err(format!(
            "engine-cli: {} not served from a pipeline artifact yet; drop {}",
            refused.join(", "),
            if refused.len() == 1 { "it" } else { "them" }
        ));
    }
    let mut settings = artifact_settings(cli, artifact)?;
    let decoder = artifact.decoder();
    let model_id = settings.model_id.clone();
    // Before the media preprocessor, whose instruments bind to the meter
    // provider installed here.
    let addr = start_telemetry(cli, &model_id).await?;
    let images = images(cli, artifact, settings.scheduling.enable_chunked_prefill)?;
    settings.images = images.as_ref().map(|(images, _)| images.clone());
    info!(
        artifact = %artifact.dir.display(),
        max_version = %artifact.metadata.max_version,
        graphs = ?artifact.graphs.keys().collect::<Vec<_>>(),
        engine_config = ?artifact.engine_config,
        "engine-cli: serving the pipeline artifact through engine-executor"
    );
    info!(
        temperature = settings.sampler.temperature,
        top_k = settings.sampler.top_k,
        top_p = settings.sampler.top_p,
        min_p = settings.sampler.min_p,
        thinking_temperature = ?settings.sampler.thinking_temperature,
        repetition_penalty = settings.sampler.repetition_penalty,
        "engine-cli: default sampling, from the flags set, then the artifact's \
         sampling_defaults"
    );
    let mut engine = engine_driver::artifact::boot(artifact, &settings)
        .map_err(|e| format!("engine-cli: {e}"))?;
    let graphs = engine.graph_captured_count();
    if graphs > 0 {
        info!(
            graphs,
            "engine-cli: decode replays device graphs captured at boot"
        );
    } else {
        info!("engine-cli: decoding eagerly");
    }
    let sampler_applies_masks = engine.sampler_supports_grammar();
    let grammar_backend_loaded = engine.grammar_backend_loaded();
    let vocab_fingerprint = engine.grammar_vocab_fingerprint();
    engine.run();
    let vision_config = (artifact.vision.as_ref())
        .filter(|_| images.is_some())
        .map(|vision| (vision.bytes.clone(), vision.sha256.clone()));
    Ok(Booted::Engine(Box::new(BootedEngine {
        engine: Arc::new(engine),
        default_max_new_tokens: cli.max_new_tokens.unwrap_or(usize::MAX),
        disagg: settings.disagg,
        spec: decoder.speculative().is_some(),
        served_model_name: resolve_served_model_name(cli.served_model_name.as_deref(), &model_id),
        model_id,
        addr,
        media_preprocessor: images.map(|(_, preprocessor)| Arc::new(preprocessor)),
        vision_config,
        sampler_applies_masks,
        grammar_backend_loaded,
        vocab_fingerprint,
    })))
}

/// The scheduling flags' settings. Asking for mixed verify implies in-flight
/// batching even where the artifact's verify can't serve it, as in MAX
/// Serve.
fn artifact_scheduling(cli: &Cli, chunked_prefill: bool) -> DefaultSchedulingConfig {
    let mixed_verify = cli.enable_spec_decode_mixed_batches;
    let in_flight = in_flight_batching_requested(cli, mixed_verify);
    warn_inert_shortest_first(cli, chunked_prefill);
    scheduling_flags(cli, in_flight, chunked_prefill)
}

/// The engine's default sampling: each sampling flag set on the command line,
/// else the artifact's `sampling_defaults`. The repetition penalty has no
/// command-line flag: the checkpoint's value is the default, and a request
/// that sets none gets it. MAX records no `min_p` or thinking temperature
/// default, so `--min-p` or 0, and `--thinking-temperature` or none.
fn sampling_defaults(cli: &Cli, artifact: &PipelineArtifact) -> SamplerConfig {
    let sampler = artifact.sampling_defaults.sampler(
        cli.temperature,
        cli.top_k,
        cli.top_p,
        cli.seed.unwrap_or_else(engine_core::config::entropy_seed),
    );
    SamplerConfig {
        min_p: cli.min_p.unwrap_or(sampler.min_p),
        thinking_temperature: cli.thinking_temperature,
        ..sampler
    }
}

/// The engine's settings from `cli`'s flags, without images: the media
/// preprocessor that sizes them needs telemetry, which starts after these
/// refusals.
///
/// # Errors
/// A missing `--model-id` or `--weights-path`, a flag a block-diffusion
/// artifact cannot serve, a host tier, dKV tier or overlap the flags cannot
/// make, or a P/D role on a build without its transport.
fn artifact_settings(
    cli: &Cli,
    artifact: &PipelineArtifact,
) -> Result<engine_driver::artifact::Settings, String> {
    let decoder = artifact.decoder();
    let Some(model_id) = cli.model_id.clone() else {
        return Err("engine-cli: --model-id is required for token serving".to_string());
    };
    let Some(weights_path) = cli.weights_path.clone() else {
        return Err("engine-cli: --weights-path is required for token serving".to_string());
    };
    // A block-diffusion artifact serves whole-prompt prefills only: a row's
    // commit (its prompt, then each accepted canvas) must land in one
    // encoder forward, since the denoise loop's uncommitted canvas writes
    // assume it. The legacy boot's guards never run here — `served()` routes
    // these artifacts in before them — so the refusals live in this boot.
    let block_diffusion = artifact.block_diffusion.is_some();
    let chunked_prefill = if block_diffusion {
        if !cli.no_enable_chunked_prefill {
            return Err(
                "block-diffusion serving requires whole-prompt prefills: a row's \
                 commit must land in one encoder forward; pass \
                 --no-enable-chunked-prefill"
                    .to_string(),
            );
        }
        false
    } else {
        !cli.no_enable_chunked_prefill
    };
    if block_diffusion {
        let conflicting = block_diffusion_conflicting_flags(cli);
        if !conflicting.is_empty() {
            return Err(format!(
                "engine-cli: this artifact serves block diffusion, whose canvas \
                 loop owns sampling and writes uncommitted KV; these flags cannot \
                 apply: {}",
                conflicting.join(", ")
            ));
        }
        // Prefix caching is on by default; the arch requires it off (canvas
        // K/V reuse across requests is not audited against the denoiser's
        // uncommitted writes).
        if !cli.no_enable_prefix_caching {
            return Err(
                "block-diffusion serving cannot share prefix-cache blocks with the \
                 denoiser's uncommitted canvas writes; pass --no-enable-prefix-caching"
                    .to_string(),
            );
        }
    }
    // The registry route refuses the same range: a stand-in cache times
    // no width, and no row's cache holds past the artifact's max length.
    if let Some(length) = cli.adaptive_speculative_cost_context_length
        && !(1..=artifact.engine_config.max_length).contains(&length)
    {
        return Err(format!(
            "engine-cli: --adaptive-speculative-cost-context-length {length} must be in \
             1..={} (the artifact's max length): a zero length times each width at no cached \
             context, and a longer one no row's cache can hold; leave the flag absent for the \
             8192 default",
            artifact.engine_config.max_length,
        ));
    }
    let disagg = with_recorded_downgrade(disagg_config_from_cli(cli));
    #[cfg(not(feature = "dkv"))]
    if disagg.role.is_some() {
        return Err(format!("engine-cli: {}", crate::ROLE_WITHOUT_TRANSPORT));
    }
    let kv_tier = match (
        host_tier_from_cli(cli).map_err(|e| format!("engine-cli: {e}"))?,
        dkv(cli)?,
    ) {
        (Some(_), Some(_)) => {
            return Err(
                "engine-cli: --host-offload-max-gb and --dkv-endpoint are mutually \
                        exclusive: one tier serves a cache"
                    .to_string(),
            );
        }
        (Some(host), None) => Some(KvTier::Host(host)),
        (None, Some(dkv)) => Some(KvTier::Dkv(dkv)),
        (None, None) => None,
    };
    let mixed_verify = match (
        cli.enable_spec_decode_mixed_batches,
        cli.num_speculative_tokens_mixed_batch,
    ) {
        (true, Some(width)) => MixedVerify::Width(width),
        (true, None) => MixedVerify::ExportWidth,
        (false, None) => MixedVerify::Off,
        (false, Some(_)) if decoder.speculative().is_none() => {
            return Err(
                "engine-cli: verify widths and mixed verify need a speculative-decoding \
                        export"
                    .to_string(),
            );
        }
        (false, Some(_)) => {
            warn!("the mixed-batch verify width applies only with mixed verify; ignoring it");
            MixedVerify::Off
        }
    };
    let overlap = overlap(cli, &artifact.engine_config, block_diffusion)?;
    Ok(engine_driver::artifact::Settings {
        weights_path,
        draft_weights_path: (!cli.spec_model_path.is_empty()).then(|| cli.spec_model_path.clone()),
        model_id,
        device_memory_utilization: cli.device_memory_utilization,
        fallback_eager_peak_bytes: cli.fallback_eager_peak_bytes,
        device_resident_bytes: cli.device_resident_bytes,
        // MAX Serve turns prefix caching off for some architectures, and
        // the export records it; the flag cannot turn it back on.
        enable_prefix_caching: !cli.no_enable_prefix_caching
            && artifact.engine_config.prefix_caching,
        sampler: {
            let mut sampler = sampling_defaults(cli, artifact);
            // A block-diffusion denoiser owns its temperature: the denoise
            // schedule scales the logits, and the request's sampling
            // parameters would be ignored. Serve greedy by default, so a
            // request that sets none is honest, and one that sets a
            // temperature is refused rather than silently ignored.
            if artifact.block_diffusion.is_some() {
                sampler.temperature = 0.0;
            }
            sampler
        },
        max_queue_size: cli.max_queue_size,
        ep_idle_step: cli.ep_idle_step,
        dp_prefill_max_hold_us: cli.dp_prefill_max_hold_us,
        dp_prefill_balance_threshold: crate::dp_prefill_balance_threshold(cli),
        enable_dp_cross_replica_prefix_copy: dp_cross_replica_prefix_copy(cli),
        grammar_park_timeout_secs: cli.grammar_park_timeout_secs,
        grammar_cache_max_bytes: cli.grammar_cache_max_bytes,
        decode_stall_timeout_secs: cli.decode_stall_timeout_secs,
        scheduling: artifact_scheduling(cli, chunked_prefill),
        dp_in_flight_batching: !cli.no_enable_in_flight_batching,
        keep_weight_pages: cli.keep_weight_pages,
        images: None,
        kv_tier,
        capture_decode: captures_decode(cli),
        per_input_staging: cli.per_input_staging,
        overlap,
        mixed_verify,
        verify_widths: cli.num_speculative_tokens_per_batch_size.clone(),
        cost_context_length: cli.adaptive_speculative_cost_context_length,
        synthetic_acceptance_length: cli.synthetic_acceptance_length,
        hisparse_host_bytes: crate::hisparse_host_bytes(cli),
        disagg,
    })
}

/// `disagg` with a downgrade an earlier container of this pod recorded under
/// `--runtime-state-dir` applied: the engine runs, and is checked at
/// startup, as `full`, and reports the flag as its startup mode. The record
/// overrides the flag for the pod's lifetime; a state file that cannot be
/// read starts the engine in `full` too, since only a downgrade ever writes
/// one.
fn with_recorded_downgrade(mut disagg: DisaggConfig) -> DisaggConfig {
    use engine_core::disagg::{
        ImportOutputReserve, OUTPUT_RESERVE_STATE_FILE, OutputReserveState,
        read_output_reserve_state,
    };
    let Some(dir) = &disagg.runtime_state_dir else {
        return disagg;
    };
    let file = dir.join(OUTPUT_RESERVE_STATE_FILE);
    let flag = disagg.output_reserve.label();
    match read_output_reserve_state(dir) {
        OutputReserveState::Absent => return disagg,
        OutputReserveState::Full => info!(
            file = %file.display(),
            startup_mode = flag,
            "engine-cli: a runtime downgrade recorded for this pod overrides \
             --disagg-import-output-reserve; starting in full"
        ),
        OutputReserveState::Invalid(why) => error!(
            file = %file.display(),
            startup_mode = flag,
            %why,
            "engine-cli: unreadable import output reserve state file; starting in full"
        ),
    }
    disagg.overridden_output_reserve = Some(disagg.output_reserve);
    disagg.output_reserve = ImportOutputReserve::Full;
    disagg
}

/// The dKV tier the flags ask for, or `None` without `--dkv-endpoint`. A
/// P/D role beside it keys its hand-off on the artifact's transfer records
/// and the tier keys its share on the export, so neither reads the other's
/// key; the engine brings the tier up first, as the registry boot does.
///
/// # Errors
/// An endpoint on a build without the `dkv` feature, which would serve
/// without the tier.
fn dkv(cli: &Cli) -> Result<Option<engine_driver::DkvSettings>, String> {
    let Some(dkv) = dkv_settings_from_cli(cli) else {
        return Ok(None);
    };
    if !cfg!(feature = "dkv") {
        return Err(
            "engine-cli: --dkv-endpoint was set but this binary was built without the `dkv` \
             feature; rebuild with `--features dkv` or omit the endpoint"
                .to_owned(),
        );
    }
    Ok(Some(dkv))
}

/// Decode captures unless `--no-device-graph-capture`, as on the registry
/// boot.
fn captures_decode(cli: &Cli) -> bool {
    !cli.no_device_graph_capture
}

/// Whether the flags ask for overlap scheduling.
/// Its helper graphs are roles of the artifact, which the boot reads; an
/// artifact without the ones it needs refuses the boot, whether overlap was
/// named or defaulted. The default stays off only on a CPU export, as MAX
/// turns overlap on by default only on an accelerator.
///
/// # Errors
/// `--overlap` on a CPU export, which ships no helpers. Refused here rather
/// than by the boot, which would first upload the weights.
fn overlap(cli: &Cli, engine: &EngineConfig, block_diffusion: bool) -> Result<bool, String> {
    if !cli.overlap {
        return Ok(false);
    }
    // A denoiser runs its whole loop inside one step, which cannot launch
    // behind another: the default steps aside, and `--overlap` by name is
    // refused with the other conflicting flags.
    if block_diffusion {
        info!(
            "engine-cli: this artifact serves block diffusion, which does not overlap; overlap \
             scheduling is off"
        );
        return Ok(false);
    }
    if let Err(why) = engine.gpu_ordinals() {
        if cli.overlap_defaulted {
            warn!(
                %why,
                "engine-cli: overlap scheduling is on by default but this artifact cannot run \
                 it; every step runs synchronously"
            );
            return Ok(false);
        }
        return Err(format!("engine-cli: --overlap: {why}"));
    }
    if cli.overlap_defaulted {
        info!("engine-cli: overlap scheduling is on by default; --no-overlap turns it off");
    }
    Ok(true)
}

/// How the engine serves the artifact's images, and the preprocessor that
/// readies a request's, when it records a vision graph. The artifact alone
/// says how: the vision graph's trees bind the encoder, its
/// `vision_preprocess` graphs ready each item, and its `vision_config.json`
/// lays items out in the prompt.
fn images(
    cli: &Cli,
    artifact: &PipelineArtifact,
    chunked_prefill: bool,
) -> Result<Option<(engine_driver::artifact::Images, MediaPreprocessor)>, String> {
    let refuse = |e: String| format!("engine-cli: cannot serve the artifact's images: {e}");
    let Some(VisionMedia {
        plan,
        preprocessor,
        serves_video,
        metadata,
    }) = vision_media(artifact).map_err(refuse)?
    else {
        return Ok(None);
    };
    let rows = resolve_max_image_embedding_rows(
        cli.max_image_embedding_rows,
        artifact.engine_config.max_batch_input_tokens,
        chunked_prefill,
        preprocessor.max_item_rows().map(|rows| rows as usize),
    )
    .map_err(|e| format!("engine-cli: {e}"))?;
    // The boot fills the widest prefill with it, so the encoder's and the
    // image rows' memory is measured and the pool leaves it room.
    let warmup_image = warmup_image(&preprocessor);
    info!(
        vision_config_sha256 = %metadata.sha256,
        video = serves_video,
        max_image_embedding_rows = rows,
        "engine-cli: serving the artifact's images"
    );
    Ok(Some((
        engine_driver::artifact::Images {
            plan: Arc::new(plan),
            rows,
            cache_bytes: crate::vision_cache_bytes(cli),
            device_cache: cli.enable_device_vision_cache,
            warmup_image,
        },
        preprocessor,
    )))
}

/// How an artifact's vision graph serves a request's media.
pub(crate) struct VisionMedia<'a> {
    /// The plan of the vision graph, whose inputs the preprocessor's graphs
    /// fill.
    pub plan: VisionPlan,
    /// What readies a request's media: the artifact's `vision_preprocess`
    /// graphs.
    pub preprocessor: MediaPreprocessor,
    /// Whether the preprocessor readies video.
    pub serves_video: bool,
    /// The artifact's `vision_config.json`, which lays items out in the
    /// prompt.
    pub metadata: &'a VisionMetadata,
}

/// How `artifact` serves a request's media, when it records a vision graph a
/// request may use.
///
/// # Errors
/// A vision graph without its vision config, its named inputs or its image
/// preprocessing graph.
pub(crate) fn vision_media(artifact: &PipelineArtifact) -> Result<Option<VisionMedia<'_>>, String> {
    if !artifact.serves_images() {
        return Ok(None);
    }
    let metadata = (artifact.vision.as_ref())
        .ok_or_else(|| "it has no vision_config.json; re-export it".to_string())?;
    let plan = VisionPlan::for_artifact(artifact)?
        .ok_or_else(|| "its vision graph names no inputs; re-export it".to_string())?;
    let image = GraphImagePreprocessor::for_artifact(artifact, &plan)?
        .ok_or_else(|| "it has no vision_preprocess graph; re-export it".to_string())?;
    let video = GraphVideoPreprocessor::for_artifact(artifact, &plan, Some(&image))?;
    let serves_video = video.is_some();
    let preprocessor = MediaPreprocessor::new(
        metadata.config.profile,
        metadata.tokens()?,
        Arc::new(image),
        video.map(|video| Arc::new(video) as _),
    );
    Ok(Some(VisionMedia {
        plan,
        preprocessor,
        serves_video,
        metadata,
    }))
}

/// The largest image `preprocessor` lays out, which a boot fills the widest
/// prefill with to measure the vision encoder; `None`, with a warning, when
/// it builds none.
pub(crate) fn warmup_image(preprocessor: &MediaPreprocessor) -> Option<RequestImage> {
    match preprocessor.warmup_image() {
        Ok(Some(image)) => {
            info!(rows = image.num_tokens, grid = ?image.grid, "engine-cli: vision warmup image ready");
            Some(image)
        }
        Ok(None) => {
            warn!(
                "engine-cli: the profile lays out no image, so the vision encoder is not measured"
            );
            None
        }
        Err(error) => {
            warn!(%error, "engine-cli: the vision warmup image could not be built, so the vision encoder is not measured");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;
    use engine_core::{pipeline_artifact::test_support, test_logs::captured_logs};
    use engine_sched::PrefillStrategy;

    use super::*;

    fn engine_with(devices: serde_json::Value) -> EngineConfig {
        let mut engine_config = engine_core::pipeline_artifact::test_support::engine_config();
        engine_config["devices"] = devices;
        serde_json::from_value(engine_config).expect("parse")
    }

    fn gpu_engine() -> EngineConfig {
        engine_with(serde_json::json!([{"type": "gpu", "id": 0}]))
    }

    /// A CPU export ships no overlap helpers, so `--overlap` on one is
    /// refused for its devices, not for a helper it was never meant to have.
    #[test]
    fn overlap_on_a_cpu_export_is_refused_for_its_devices() {
        let cli = Cli::try_parse_from([
            "engine-cli",
            "--model",
            "x.m",
            "--model-id",
            "m",
            "--weights",
            "w",
            "--overlap",
        ])
        .expect("the flags parse");
        let cpu = engine_with(serde_json::json!([{"type": "cpu", "id": -1}]));
        let err = overlap(&cli, &cpu, false).expect_err("a CPU export cannot overlap");
        assert!(err.contains("exported for the CPU"), "{err}");
        let defaulted = Cli::try_parse_from([
            "engine-cli",
            "--model",
            "x.m",
            "--model-id",
            "m",
            "--weights",
            "w",
        ])
        .expect("the flags parse");
        assert!(
            !overlap(&crate::with_overlap_default(defaulted), &cpu, false)
                .expect("a defaulted overlap never refuses")
        );
    }

    /// An artifact whose `sampling_defaults` section is `defaults`.
    fn with_sampling_defaults(test: &str, defaults: &serde_json::Value) -> PipelineArtifact {
        let dir = test_support::write_artifact(
            &test_support::temp_artifact(test),
            &test_support::graphs(),
            &serde_json::json!({"sampling_defaults": defaults}),
        );
        PipelineArtifact::load(&dir).expect("the artifact loads")
    }

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(
            [
                "engine-cli",
                "--model",
                "x.m",
                "--model-id",
                "m",
                "--weights",
                "w",
            ]
            .iter()
            .chain(args),
        )
        .expect("the flags parse")
    }

    /// The engine samples as the artifact's `sampling_defaults` say, unless a
    /// sampling flag on the command line says otherwise.
    #[test]
    fn sampling_follows_the_flags_then_the_artifacts_defaults() {
        let artifact = with_sampling_defaults(
            "sampling-defaults",
            &serde_json::json!({
                "temperature": 1.0,
                "top_k": 64,
                "top_p": 0.95,
                "repetition_penalty": 1.0,
            }),
        );
        let sampler = |args: &[&str]| {
            let s = sampling_defaults(&parse(args), &artifact);
            (s.temperature, s.top_k, s.top_p)
        };
        let logs = captured_logs(tracing::Level::WARN, || {
            assert_eq!(sampler(&[]), (1.0, 64, 0.95));
        });
        assert!(!logs.contains("repetition penalty"), "{logs}");
        assert_eq!(sampler(&["--temperature", "0"]), (0.0, 64, 0.95));
        assert_eq!(sampler(&["--top-k", "20", "--top-p", "1"]), (1.0, 20, 1.0));
        std::fs::remove_dir_all(&artifact.dir).expect("remove the artifact");
    }

    /// The artifact's default repetition penalty is the engine default; a
    /// request that sets none gets it.
    #[test]
    fn the_artifact_repetition_penalty_is_the_engine_default() {
        let artifact = with_sampling_defaults(
            "repetition-penalty",
            &serde_json::json!({
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.8,
                "repetition_penalty": 1.05,
            }),
        );
        let sampler = sampling_defaults(&parse(&[]), &artifact);
        assert_eq!(sampler.repetition_penalty, 1.05);
        assert_eq!(sampler.temperature, 0.7);
        std::fs::remove_dir_all(&artifact.dir).expect("remove the artifact");
    }

    #[test]
    fn a_flag_the_artifact_boot_does_not_honor_is_refused_by_name() {
        let flags = |args: &[&str]| {
            Cli::command()
                .try_get_matches_from(
                    [
                        "engine-cli",
                        "--model",
                        "x.m",
                        "--model-id",
                        "m",
                        "--weights",
                        "w",
                    ]
                    .iter()
                    .chain(args),
                )
                .expect("the flags parse")
        };
        assert!(
            refused_flags(&flags(&["--temperature", "0.7", "--max-queue-size", "8"])).is_empty()
        );
        assert!(
            refused_flags(&flags(&["--scheduling-strategy", "sjf"])).is_empty(),
            "the scheduling strategy is served"
        );
        assert!(refused_flags(&flags(&["--print-config"])).is_empty());
        assert!(
            refused_flags(&flags(&[
                "--scheduling-strategy",
                "sjf",
                "--sjf-prefill-head-share",
                "0.5",
            ]))
            .is_empty(),
            "shortest-first prefill is served"
        );
        assert!(
            refused_flags(&flags(&["--device-graph-capture"])).is_empty(),
            "decode capture is served"
        );
        assert_eq!(
            refused_flags(&flags(&["--adaptive-speculative-min-batch-size", "8"])),
            ["--adaptive-speculative-min-batch-size"],
            "the floor comes from the artifact's sidecar, so a serve-time floor is refused"
        );
        assert!(
            refused_flags(&flags(&["--dp-prefill-max-hold-us", "1500000"])).is_empty(),
            "the data-parallel prefill hold is served"
        );
        assert!(
            refused_flags(&flags(&[
                "--decode-priority-kv-pct",
                "90",
                "--max-pending-tier-lookups",
                "4",
            ]))
            .is_empty(),
            "the KV-pressure relief valve and the tier lookup bound are served"
        );
        for flag in [
            "--enable-dp-cross-replica-prefix-copy",
            "--no-enable-dp-cross-replica-prefix-copy",
        ] {
            assert!(
                refused_flags(&flags(&[flag])).is_empty(),
                "cross-replica prefix copies are served: {flag}"
            );
        }
        assert!(
            refused_flags(&flags(&["--enable-device-vision-cache"])).is_empty(),
            "the GPU vision cache is served"
        );
        assert_eq!(
            refused_flags(&flags(&["--no-sampler"])),
            ["--no-sampler"],
            "the artifact's own sampler is not optional"
        );
        assert!(
            refused_flags(&flags(&["--fallback-eager-peak-bytes", "42"])).is_empty(),
            "the fallback eager peak is served"
        );
        assert!(
            refused_flags(&flags(&["--device-resident-bytes", "42"])).is_empty(),
            "the resident override is served"
        );
        assert!(
            refused_flags(&flags(&["--hisparse-host-gb", "64"])).is_empty(),
            "a HiSparse export's host mirror is served"
        );
        assert!(
            refused_flags(&flags(&[
                "--host-offload-max-gb",
                "50",
                "--disk-offload-dir",
                "/mnt/tier",
                "--disk-offload-max-gb",
                "50",
            ]))
            .is_empty(),
            "the host/disk tier is served"
        );
        assert!(
            refused_flags(&flags(&["--overlap"])).is_empty(),
            "overlap is served"
        );
        assert_eq!(
            refused_flags(&flags(&[
                "--overlap-realize-inplace-mef",
                "r.mef",
                "--overlap-spec-realize-inplace-mef",
                "s.mef",
            ])),
            [
                "--overlap-realize-inplace-mef",
                "--overlap-spec-realize-inplace-mef",
            ],
            "the helpers are the artifact's graphs, not flags"
        );
        assert_eq!(
            refused_flags(&flags(&[
                "--overlap-update-cache-lengths-mef",
                "u.mef",
                "--overlap-mixed-batches",
            ])),
            [
                "--overlap-update-cache-lengths-mef",
                "--overlap-mixed-batches",
            ],
            "speculative overlap is not"
        );
        assert!(
            refused_flags(&flags(&[
                "--dkv-endpoint",
                "ipc:///var/run/dkv/api.sock",
                "--dkv-load-timeout-ms",
                "250",
                "--dkv-plan-ttl-ms",
                "45000",
                "--dkv-overlap-peer-lookups",
                "--dkv-recurrent-state",
            ]))
            .is_empty(),
            "every dKV flag is served"
        );
        assert!(
            refused_flags(&flags(&[
                "--enable-spec-decode-mixed-batches",
                "--num-speculative-tokens-mixed-batch",
                "1",
                "--num-speculative-tokens-per-batch-size",
                r#"[{"batch_start": 1, "batch_end": 8, "num_tokens": 2}]"#,
            ]))
            .is_empty(),
            "verify widths and mixed verify are served"
        );
        assert!(
            refused_flags(&flags(&[
                "--disagg-role",
                "import",
                "--disagg-admission-wait-ms",
                "1500",
                "--disagg-reserve-fast-refusal=false",
            ]))
            .is_empty(),
            "a P/D role is served"
        );
        assert!(
            refused_flags(&flags(&[
                "--disagg-role",
                "import",
                "--disagg-pipeline-manifest",
                "pp.json",
                "--disagg-import-output-reserve",
                "incremental",
                "--kv-output-budget-tokens",
                "4096",
                "--kv-recompute-wait-max-ms",
                "30000",
                "--runtime-state-dir",
                "/dev/shm/mach-state",
                "--disagg-import-reuse",
            ]))
            .is_empty(),
            "a pipeline import, import reuse and the incremental output reserve are served"
        );
    }

    /// Every `--disagg-*` flag this boot honors, each set off its default.
    #[cfg(feature = "dkv")]
    const DISAGG_FLAGS: &[&str] = &[
        "--disagg-role",
        "import",
        "--disagg-lease-ms",
        "9000",
        "--disagg-max-lease-ms",
        "90000",
        "--disagg-renew-every-ms",
        "4000",
        "--disagg-renew-for-ms",
        "15000",
        "--disagg-post-margin-ms",
        "4500",
        "--disagg-landing-margin-ms",
        "1500",
        "--disagg-read-deadline-ms",
        "8000",
        "--disagg-admission-wait-ms",
        "1500",
        "--disagg-import-shed",
        "--disagg-import-reuse",
        "--disagg-whole-prefill-budget-tokens",
        "65536",
        "--disagg-reserve-fast-refusal=false",
        "--disagg-quarantine-ms",
        "45000",
        "--disagg-shutdown-drain-ms",
        "20000",
    ];

    fn settings(test: &str, args: &[&str]) -> Result<engine_driver::artifact::Settings, String> {
        settings_with(test, args, &serde_json::json!({}))
    }

    fn settings_with(
        test: &str,
        args: &[&str],
        sections: &serde_json::Value,
    ) -> Result<engine_driver::artifact::Settings, String> {
        let cli = Cli::try_parse_from(
            [
                "engine-cli",
                "--model",
                "x.m",
                "--model-id",
                "m",
                "--weights",
                "w",
            ]
            .iter()
            .chain(args),
        )
        .expect("the flags parse");
        assert!(
            refused_flags(
                &Cli::command()
                    .get_matches_from(["engine-cli", "--model", "x.m"].iter().chain(args))
            )
            .is_empty()
        );
        let dir =
            std::env::temp_dir().join(format!("engine-cli-artifact-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let artifact = engine_core::pipeline_artifact::test_support::write_artifact(
            &dir.join("model.m"),
            &[("decoder", b"decoder")],
            sections,
        );
        let artifact = PipelineArtifact::load(&artifact).expect("load artifact");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        artifact_settings(&cli, &artifact)
    }

    /// An export whose architecture MAX Serve serves without prefix caching
    /// is served without it, as its `engine_config` says.
    #[test]
    fn an_export_without_prefix_caching_is_served_without_it() {
        assert!(
            settings("prefix-on", &[])
                .expect("serves")
                .enable_prefix_caching
        );
        let mut engine_config = engine_core::pipeline_artifact::test_support::engine_config();
        engine_config["prefix_caching"] = serde_json::json!(false);
        let off = settings_with(
            "prefix-off",
            &[],
            &serde_json::json!({"engine_config": engine_config}),
        )
        .expect("serves");
        assert!(!off.enable_prefix_caching);
    }

    /// `--scheduling-strategy sjf` and its head share reach the scheduling
    /// policy, as on the registry boot, and turn off the arrival-order holds.
    #[test]
    fn shortest_first_prefill_reaches_the_scheduling_policy() {
        let plain = settings("shortest-first-off", &[]).expect("serves");
        assert_eq!(plain.scheduling.prefill_strategy, PrefillStrategy::Fcfs);
        assert!((plain.scheduling.prefill_head_share - 0.25).abs() < f64::EPSILON);
        let on = settings(
            "shortest-first-on",
            &[
                "--scheduling-strategy",
                "sjf",
                "--sjf-prefill-head-share",
                "0.5",
            ],
        )
        .expect("serves");
        assert_eq!(on.scheduling.prefill_strategy, PrefillStrategy::Sjf);
        assert!((on.scheduling.prefill_head_share - 0.5).abs() < f64::EPSILON);
        assert!(
            !engine_sched::DefaultSchedulingPolicy::new(on.scheduling)
                .fills_prefill_in_arrival_order(),
            "shortest-first drops the arrival order"
        );
    }

    /// Without chunked prefill shortest-first changes nothing, and the boot
    /// says so, as the registry boot does.
    #[test]
    fn inert_shortest_first_prefill_warns() {
        let logs = captured_logs(tracing::Level::WARN, || {
            let _ = settings(
                "shortest-first-whole",
                &[
                    "--scheduling-strategy",
                    "sjf",
                    "--no-enable-chunked-prefill",
                ],
            );
        });
        assert!(
            logs.contains("--scheduling-strategy sjf has no effect"),
            "{logs}"
        );
        let logs = captured_logs(tracing::Level::WARN, || {
            settings("shortest-first-served", &["--scheduling-strategy", "sjf"]).expect("serves");
        });
        assert!(!logs.contains("--scheduling-strategy"), "{logs}");
    }

    /// `--disagg-import-reuse` reaches the role's config as the registry
    /// boot builds it, off unless named.
    #[test]
    fn import_reuse_reaches_the_disagg_config() {
        assert!(
            !settings("import-reuse-off", &[])
                .expect("serves")
                .disagg
                .import_reuse
        );
        assert!(
            settings("import-reuse-on", &["--disagg-import-reuse"])
                .expect("serves")
                .disagg
                .import_reuse
        );
    }

    /// The cost-context knob threads from the flag into the settings: the
    /// flag's value when set, the default `None` when not, and a value
    /// outside the artifact's `1..=max_length` refused.
    #[test]
    fn the_cost_context_length_flag_reaches_the_settings() {
        assert_eq!(
            settings("cost-context-default", &[])
                .expect("serves")
                .cost_context_length,
            None,
            "a flag-less boot keeps the default"
        );
        assert_eq!(
            settings(
                "cost-context-flag",
                &["--adaptive-speculative-cost-context-length", "400"],
            )
            .expect("serves")
            .cost_context_length,
            Some(400),
            "the flag's value reaches the settings"
        );
        for length in ["0", "4097"] {
            let err = settings(
                "cost-context-out-of-range",
                &["--adaptive-speculative-cost-context-length", length],
            )
            .expect_err("a cost context outside 1..=max_length refuses");
            assert!(err.contains("must be in 1..=4096"), "{length}: {err}");
        }
    }

    /// The incremental import output reserve's flags reach the role's
    /// config, and a downgrade an earlier container of the pod recorded under
    /// `--runtime-state-dir` starts the engine in `full`, the flag still
    /// reported as the startup mode.
    #[test]
    #[cfg(feature = "dkv")]
    fn a_recorded_downgrade_overrides_the_incremental_reserve() {
        use engine_core::disagg::{ImportOutputReserve, persist_output_reserve_downgrade};
        let dir = std::env::temp_dir().join(format!(
            "engine-cli-artifact-reserve-state-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let args: Vec<&str> = DISAGG_FLAGS
            .iter()
            .copied()
            .chain([
                "--disagg-import-output-reserve",
                "incremental",
                "--kv-output-budget-tokens",
                "4096",
                "--kv-recompute-wait-max-ms",
                "30000",
                "--runtime-state-dir",
                dir.to_str().unwrap(),
            ])
            .collect();
        let disagg = settings("reserve-incremental", &args)
            .expect("the incremental reserve is served")
            .disagg;
        assert_eq!(disagg.output_reserve, ImportOutputReserve::Incremental);
        assert_eq!(disagg.overridden_output_reserve, None);
        assert_eq!(disagg.output_budget_tokens, 4096);
        assert_eq!(
            disagg.recompute_wait_max,
            std::time::Duration::from_secs(30)
        );
        assert_eq!(disagg.runtime_state_dir.as_deref(), Some(dir.as_path()));

        std::fs::create_dir_all(&dir).unwrap();
        persist_output_reserve_downgrade(&dir).unwrap();
        let downgraded = settings("reserve-downgraded", &args)
            .expect("a downgraded reserve is served")
            .disagg;
        assert_eq!(downgraded.output_reserve, ImportOutputReserve::Full);
        assert_eq!(
            downgraded.startup_output_reserve(),
            ImportOutputReserve::Incremental,
            "a restart keeps the downgrade"
        );
        std::fs::write(
            dir.join(engine_core::disagg::OUTPUT_RESERVE_STATE_FILE),
            "garbage",
        )
        .unwrap();
        let unreadable = settings("reserve-unreadable", &args)
            .expect("an unreadable state file serves")
            .disagg;
        assert_eq!(
            unreadable.output_reserve,
            ImportOutputReserve::Full,
            "unparseable starts in full"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The role the engine serves and the one the admin service reports
    /// are one config, built as the registry boot builds its own.
    #[test]
    #[cfg(feature = "dkv")]
    fn a_role_reaches_settings_as_the_registry_boot_builds_it() {
        use engine_core::disagg::DisaggRole;
        let ms = std::time::Duration::from_millis;
        let disagg = settings("knobs", DISAGG_FLAGS)
            .expect("a role is served")
            .disagg;
        assert_eq!(
            disagg,
            disagg_config_from_cli(&Cli::parse_from(
                ["engine-cli", "--model", "x.m"].iter().chain(DISAGG_FLAGS)
            ))
        );
        assert_eq!(disagg.role, Some(DisaggRole::Import));
        assert_eq!(
            (
                disagg.default_lease,
                disagg.max_lease,
                disagg.renew_every,
                disagg.renew_for,
                disagg.post_margin,
                disagg.landing_margin,
                disagg.read_deadline,
                disagg.admission_wait,
                disagg.quarantine,
                disagg.shutdown_drain,
            ),
            (
                ms(9000),
                ms(90_000),
                ms(4000),
                ms(15_000),
                ms(4500),
                ms(1500),
                ms(8000),
                ms(1500),
                ms(45_000),
                ms(20_000),
            )
        );
        assert!(disagg.import_shed);
        assert!(disagg.import_reuse);
        assert_eq!(disagg.whole_prefill_budget_tokens, 65_536);
        assert_eq!(disagg.pipeline, None);
        assert_eq!(
            disagg.output_reserve,
            engine_core::disagg::ImportOutputReserve::Full
        );
    }

    /// A dKV tier beside a P/D role reaches the settings whole, as on the
    /// registry boot: the role's config is the one it builds, and the tier is
    /// the one `--dkv-endpoint` asks for.
    #[test]
    #[cfg(feature = "dkv")]
    fn a_dkv_tier_beside_a_role_reaches_settings() {
        let args: Vec<&str> = DISAGG_FLAGS
            .iter()
            .copied()
            .chain(["--dkv-endpoint", "ipc:///var/run/dkv/api.sock"])
            .collect();
        let served = settings("dkv-role", &args).expect("dKV beside a role is served");
        let Some(KvTier::Dkv(dkv)) = &served.kv_tier else {
            panic!("a dKV tier");
        };
        assert_eq!(dkv.endpoint, "ipc:///var/run/dkv/api.sock");
        assert_eq!(
            served.disagg,
            disagg_config_from_cli(&Cli::parse_from(
                ["engine-cli", "--model", "x.m"].iter().chain(&args)
            ))
        );
        assert!(served.disagg.role.is_some());
    }

    /// `--fallback-eager-peak-bytes` reaches the artifact boot's settings,
    /// so the boot honors it instead of refusing it by name.
    #[test]
    fn the_fallback_eager_peak_flag_reaches_the_artifact_settings() {
        assert_eq!(
            settings("fallback-peak", &["--fallback-eager-peak-bytes", "42"])
                .expect("settings")
                .fallback_eager_peak_bytes,
            Some(42)
        );
    }

    /// `--device-resident-bytes` reaches the artifact boot's settings, so
    /// the boot honors it instead of refusing it by name.
    #[test]
    fn the_device_resident_flag_reaches_the_artifact_settings() {
        assert_eq!(
            settings("resident", &["--device-resident-bytes", "42"])
                .expect("settings")
                .device_resident_bytes,
            Some(42)
        );
    }

    /// Without a role the boot serves the default config, which attaches
    /// nothing.
    #[test]
    fn no_role_serves_no_disaggregation() {
        let disagg = settings("off", &[]).expect("settings").disagg;
        assert_eq!(disagg, engine_core::disagg::DisaggConfig::default());
    }

    #[test]
    #[cfg(not(feature = "dkv"))]
    fn a_role_without_the_nixl_transport_is_refused_before_the_boot() {
        let err = settings("no-transport", &["--disagg-role", "export"])
            .expect_err("no transport in this build");
        assert!(err.contains("without the `dkv` feature"), "{err}");
    }

    /// The artifact twin of the registry boot's test of the same name: the
    /// production dKV flags reach the settings the engine is built from as
    /// they reach the registry boot's config, sentinels resolved the same way.
    #[test]
    fn dkv_endpoint_and_timeout_reach_the_engine_config() {
        let argv = [
            "--dkv-endpoint",
            "ipc:///var/run/dkv/api.sock",
            "--dkv-load-timeout-ms",
            "250",
            "--dkv-plan-ttl-ms",
            "45000",
            "--dkv-overlap-peer-lookups",
            "--dkv-offload-peer-loads=false",
            "--dkv-recurrent-state",
        ];
        let served = dkv(&parse(&argv));
        if !cfg!(feature = "dkv") {
            let err = served.expect_err("no tier in this build");
            assert!(err.contains("without the `dkv` feature"), "{err}");
            return;
        }
        let served = served.expect("served").expect("a tier");
        let mut legacy = engine_core::Config::default();
        crate::apply_dkv_settings(&parse(&argv), &mut legacy);
        assert_eq!(
            served,
            engine_driver::DkvSettings {
                endpoint: "ipc:///var/run/dkv/api.sock".into(),
                load_bounds: engine_core::DkvLoadBounds {
                    timeout_ms: Some(250),
                    ..Default::default()
                },
                plan_ttl_ms: Some(45_000),
                overlap_peer_lookups: true,
                offload_peer_loads: false,
                sequence_major_striping: false,
                recurrent_state: true,
            }
        );
        assert_eq!(legacy.dkv_endpoint.as_deref(), Some(&*served.endpoint));
        assert_eq!(
            (
                legacy.dkv_load_bounds,
                legacy.dkv_plan_ttl_ms,
                legacy.dkv_overlap_peer_lookups,
                legacy.dkv_offload_peer_loads,
                legacy.dkv_recurrent_state,
            ),
            (
                served.load_bounds,
                served.plan_ttl_ms,
                served.overlap_peer_lookups,
                served.offload_peer_loads,
                served.recurrent_state,
            )
        );
        let bare = dkv(&parse(&["--dkv-endpoint", "dkv:1"]))
            .expect("served")
            .expect("a tier");
        assert_eq!(
            (bare.load_bounds, bare.plan_ttl_ms),
            (engine_core::DkvLoadBounds::default(), None),
            "0 keeps the connector's built-in bounds"
        );
        assert!(!bare.overlap_peer_lookups);
        assert!(bare.offload_peer_loads);
        assert!(!bare.recurrent_state, "rungs reach dKV only when asked");
    }

    #[test]
    fn no_endpoint_asks_for_no_dkv_tier() {
        assert_eq!(dkv(&parse(&[])), Ok(None));
        assert_eq!(
            dkv(&parse(&["--dkv-load-timeout-ms", "250"])),
            Ok(None),
            "a bound without an endpoint attaches nothing"
        );
    }

    /// A P/D role keys its hand-off on the artifact's transfer records and
    /// the tier its share on the export, so the two together are served.
    #[test]
    #[cfg(feature = "dkv")]
    fn dkv_beside_a_disagg_role_is_served() {
        for role in ["export", "import"] {
            let dkv = dkv(&parse(&["--dkv-endpoint", "dkv:1", "--disagg-role", role]))
                .expect("served")
                .expect("a tier");
            assert_eq!(dkv.endpoint, "dkv:1", "{role}");
        }
    }

    /// Asking for mixed verify turns on in-flight batching, as in MAX Serve,
    /// and leaves the prefill strategy to its flag.
    #[test]
    fn mixed_verify_schedules_in_flight_and_keeps_the_strategy() {
        let cli = Cli::parse_from([
            "engine-cli",
            "--model",
            "x.m",
            "--model-id",
            "m",
            "--weights",
            "w",
            "--enable-spec-decode-mixed-batches",
        ]);
        let scheduling = artifact_scheduling(&cli, true);
        assert!(scheduling.enable_in_flight_batching);
        assert_eq!(scheduling.prefill_strategy, PrefillStrategy::Fcfs);
    }

    /// `--scheduling-strategy` reaches the policy, first come, first served
    /// unless set, by its short or full name.
    #[test]
    fn scheduling_strategy_reaches_the_policy() {
        let base = [
            "engine-cli",
            "--model",
            "x.m",
            "--model-id",
            "m",
            "--weights",
            "w",
        ];
        let parse = |args: &[&str]| Cli::parse_from(base.iter().chain(args));
        for (args, strategy) in [
            (&[][..], PrefillStrategy::Fcfs),
            (
                &["--scheduling-strategy", "fcfs"][..],
                PrefillStrategy::Fcfs,
            ),
            (
                &["--scheduling-strategy", "first-come-first-serve"][..],
                PrefillStrategy::Fcfs,
            ),
            (&["--scheduling-strategy", "sjf"][..], PrefillStrategy::Sjf),
            (
                &["--scheduling-strategy", "shortest-job-first"][..],
                PrefillStrategy::Sjf,
            ),
            (
                &[
                    "--scheduling-strategy",
                    "sjf",
                    "--enable-spec-decode-mixed-batches",
                ][..],
                PrefillStrategy::Sjf,
            ),
        ] {
            assert_eq!(
                artifact_scheduling(&parse(args), true).prefill_strategy,
                strategy,
                "{args:?}"
            );
        }
    }

    /// The scheduler simulator schedules a run that sets no policy or engine
    /// flag under the policy and engine flags this boot resolves from a
    /// command line that passes none, so its tests pin the defaults a
    /// deployment runs.
    #[test]
    fn the_simulators_default_policy_is_the_artifact_boots() {
        let cli = Cli::parse_from([
            "engine-cli",
            "--model",
            "x.m",
            "--model-id",
            "m",
            "--weights",
            "w",
        ]);
        assert_eq!(
            format!("{:?}", artifact_scheduling(&cli, true)),
            format!("{:?}", sched_sim::config::default_policy()),
        );
        assert_eq!(
            sched_sim::config::Engine {
                enable_prefix_caching: !cli.no_enable_prefix_caching,
                max_queue_size: cli.max_queue_size,
                dp_prefill_max_hold_us: cli.dp_prefill_max_hold_us,
                dp_prefill_balance_threshold: cli.dp_prefill_balance_threshold,
                enable_dp_cross_replica_prefix_copy: dp_cross_replica_prefix_copy(&cli),
                no_enable_in_flight_batching: cli.no_enable_in_flight_batching,
                host_offload_max_gb: cli.host_offload_max_gb,
                disk_offload_max_gb: cli.disk_offload_max_gb,
            },
            sched_sim::config::Engine::default(),
        );
    }

    /// Decode captures by default, and with `--device-graph-capture` named; a
    /// decode that cannot capture is then a startup error either way.
    /// `--no-device-graph-capture` decodes eagerly.
    #[test]
    fn artifact_decode_captures_by_default() {
        let cli = |args: &[&str]| {
            Cli::try_parse_from(
                [
                    "engine-cli",
                    "--model",
                    "x.m",
                    "--model-id",
                    "m",
                    "--weights",
                    "w",
                ]
                .iter()
                .chain(args),
            )
            .expect("the flags parse")
        };
        let bare = cli(&[]);
        assert!(captures_decode(&bare));
        let named = cli(&["--device-graph-capture"]);
        assert!(captures_decode(&named));
        let off = cli(&["--no-device-graph-capture"]);
        assert!(!captures_decode(&off));
    }

    /// `--overlap` and the default turn the same overlap on; its helpers are
    /// the artifact's.
    #[test]
    fn overlap_is_asked_for_by_name_or_defaulted() {
        let overlap = |args: &[&str], defaulted: bool| {
            let cli = Cli::try_parse_from(
                [
                    "engine-cli",
                    "--model",
                    "x.m",
                    "--model-id",
                    "m",
                    "--weights",
                    "w",
                ]
                .iter()
                .chain(args),
            )
            .expect("the flags parse");
            let cli = if defaulted {
                crate::with_overlap_default(cli)
            } else {
                cli
            };
            overlap(&cli, &gpu_engine(), false)
        };
        // A block-diffusion artifact boots with overlap off by default.
        let defaulted = crate::with_overlap_default(
            Cli::try_parse_from([
                "engine-cli",
                "--model",
                "x.m",
                "--model-id",
                "m",
                "--weights",
                "w",
            ])
            .expect("the flags parse"),
        );
        assert!(defaulted.overlap && defaulted.overlap_defaulted);
        assert!(!super::overlap(&defaulted, &gpu_engine(), true).expect("a default boot"));
        assert!(!overlap(&[], false).expect("no overlap"));
        assert!(overlap(&["--overlap"], false).expect("named"));
        assert!(overlap(&[], true).expect("overlap on by default"));
        assert!(!overlap(&["--no-overlap"], true).expect("off"));
    }
}
