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
//! `engine-cli`, the Mach engine binary.
//!
//! Parses all CLI flags, builds a real [`Engine`], starts the engine
//! run loop, then serves a tonic gRPC endpoint until SIGTERM / SIGINT.
//!
//! The binary, `src/bin/engine-cli.rs`, calls [`main`].

// `run` wires the whole CLI in one place, and throughput reporting converts
// token counts to/from f64; these are intentional for the entrypoint.
#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::{
    net::ToSocketAddrs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use clap::{ArgMatches, CommandFactory, FromArgMatches, Parser, parser::ValueSource};
use engine_core::{
    Config, DiffusionParams, EngineHandle, ModelParams, SamplerConfig, SamplerSource,
    SpecAlgorithm, SpecCompatibilityOptions, SpecDecodeConfig, eplb::EplbConfig, model_registry,
    overlap_helpers, pipeline_artifact::PipelineArtifact,
};
use engine_driver::Engine;
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, PrefillStrategy};
use engine_server::{
    admin::EngineAdminImpl,
    health::{ENGINE_WATCH_PERIOD, HealthHandle},
    media::MediaPreprocessor,
    server::InferenceServer,
    service::{DiffusionInfo, InferenceServiceImpl, ModelInfo},
};
use engine_telemetry::kernel_export::KernelTraceLevel;
use tokio::signal::unix::{Signal, SignalKind, signal};
use tonic::metadata::{Ascii, MetadataValue};
use tracing::{error, info, warn};

use crate::config_origin::ConfigOrigins;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

/// `--scheduling-strategy`: how a step's prefill budget is split across the
/// queued prompts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
enum SchedulingStrategy {
    /// First come, first served.
    #[default]
    #[value(alias = "first-come-first-serve")]
    Fcfs,
    /// Shortest job first.
    #[value(alias = "shortest-job-first")]
    Sjf,
}

/// Whether `--encoder-pull-mode` lets the engine encode an image itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum EncoderPullMode {
    /// An image whose pull fails is encoded on this engine's tower.
    Preferred,
    /// Every image is pulled from the encoder pool, and one that cannot be
    /// is refused: this engine never runs its tower.
    Required,
}

impl From<EncoderPullMode> for engine_server::media::PullMode {
    fn from(mode: EncoderPullMode) -> Self {
        match mode {
            EncoderPullMode::Preferred => Self::Preferred,
            EncoderPullMode::Required => Self::Required,
        }
    }
}

/// The host landing encoder-pull READs use when `--encoder-pull-rdma-landing-bytes`
/// is not given, on an engine and on a pipeline's stage 0 alike.
// Holds `--encoder-pull-concurrency` (16) READs of the largest M3.1 image
// rows (about 64 MB at 2048 px) at once; copy-out frees each span as it lands.
pub(crate) const ENCODER_PULL_RDMA_LANDING_BYTES: usize = 1 << 30;

#[derive(Parser, Debug)]
#[command(
    name = "engine-cli",
    about = "Mach Inference Engine — loads a real engine and serves gRPC",
    after_help = "Pipeline mode: with --pipeline-manifest <path>, serves the PP2 pipeline \
                  (see `engine-cli pipeline --help`) and accepts only the flags in \
                  docs/pipeline-parallelism.md; other engine flags are an error."
)]
#[allow(clippy::struct_excessive_bools)]
struct Cli {
    /// YAML file of flags: a mapping from a flag's long name (without `--`) to
    /// its value. The command line wins over a flag's environment variable,
    /// which wins over the file.
    #[arg(long, value_name = "YAML")]
    config_file: Option<PathBuf>,

    /// Print every setting with its value and where it came from (the
    /// command line, an environment variable, the config file, or the
    /// default) to stderr at startup, then serve as usual.
    #[arg(long)]
    print_config: bool,

    // ---- Model identity --------------------------------------------------
    /// `HuggingFace` model ID, e.g. `google/gemma-4-31B`. Required for
    /// token serving; a diffusion bundle carries its identity in the
    /// manifest, so passing both is rejected.
    #[arg(long)]
    model_id: Option<String>,

    /// Client-facing model id reported by the engine. Defaults to `--model-id`
    /// (or the bundle manifest's model id); set it to advertise a name that
    /// differs from the real weights.
    #[arg(long)]
    served_model_name: Option<String>,

    /// The model build this replica serves, for example
    /// `org/model-1209-nvfp4`. Every `Generate` answer carries it, and the
    /// orchestrator sends it to API clients in the `X-Model-Version` response
    /// header. Unset sends nothing. Never derived from `--model-id` or
    /// `--weights-path`: set it only to a value clients may see, and change
    /// it with the weights.
    #[arg(long, value_parser = parse_model_version)]
    model_version: Option<MetadataValue<Ascii>>,

    // ---- Paths -------------------------------------------------------------
    /// The served model artifact: a compiled MEF file for token serving, a
    /// `.m` pipeline artifact exported by MAX Pipelines (its graphs,
    /// `engine_config` and `kv_cache` take the place of the MEF path, sizing,
    /// device and KV cache flags, which are refused beside it), or a
    /// diffusion bundle — a directory holding `bundle.json` (or a path to the
    /// `bundle.json` itself) — for text-to-image serving. Detection is
    /// manifest-driven: the hash-verified manifest load refuses anything
    /// malformed. With `--spec` it names the fused spec MEF, which serves
    /// every forward.
    #[arg(long, visible_alias = "model")]
    model_mef_path: String,

    /// Path to the model weights file. Required for token serving; a
    /// diffusion bundle carries its weights beside the manifest, so passing
    /// both is rejected.
    #[arg(long, visible_alias = "weights")]
    weights_path: Option<String>,

    // ---- Optional paths ----------------------------------------------------
    /// Path to the sampler MEF. Required unless `--no-sampler`, and refused
    /// with `--spec`, whose fused graph samples every row. It is never
    /// inferred, because a sampler MEF built at other shapes loads and runs
    /// undetected.
    #[arg(long, visible_alias = "sampler", default_value = "")]
    sampler_mef_path: String,

    /// Run the host argmax fallback, which refuses sampled and
    /// structured-output requests.
    #[arg(long, conflicts_with = "sampler_mef_path")]
    no_sampler: bool,

    /// GPU device ordinal (0 = first GPU). Must match the ordinal used when
    /// the MEF was exported with `DeviceSpec.accelerator(N)`. The primary
    /// device when `--devices` is unset.
    #[arg(long, default_value = "0")]
    device: usize,

    /// Comma-separated accelerator ordinals to register, e.g. `--devices 0,1,2,3`.
    /// Empty (default) = single device at `--device`, preserving single-GPU
    /// behavior. Multiple entries enable tensor parallelism across those GPUs
    /// (the count must match the TP degree the MEF was compiled for). Supersedes
    /// `--device`, so passing both is rejected.
    #[arg(long, value_delimiter = ',', conflicts_with = "device")]
    devices: Vec<usize>,

    // ---- Runtime sizing ----------------------------------------------------
    /// Compiled maximum sequences per batch; must match the model MEF.
    #[arg(long, default_value = "32")]
    max_batch_size: usize,

    /// Maximum sequence length in tokens.
    #[arg(long, visible_alias = "max-seq-len", default_value = "2048")]
    max_length: usize,

    /// Fraction of each device's TOTAL memory the process may occupy
    /// (vLLM-compatible: the denominator is total device memory, not what is
    /// free after the weights load). The one knob that sizes the unified KV
    /// pool: `util*total - resident - the memory ledger's measured claims`. One
    /// fraction per process; it must be positive.
    #[arg(long, default_value_t = Config::default().device_memory_utilization)]
    device_memory_utilization: f64,

    /// Per-device eager peak, in bytes, the KV ledger claims in place of
    /// the measured one when the runtime reports no allocation statistics.
    /// It is the eager room graph capture holds free; the persistent inputs
    /// and captured graphs fit in the utilization headroom. Defaults to
    /// 6 GiB; ignored when the runtime reports them. Artifact serving only:
    /// any other boot refuses it.
    #[arg(long)]
    fallback_eager_peak_bytes: Option<u64>,

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Per-device bytes held resident, overriding the driver's free-memory
    /// reading for every device figure the engine reads. One value for
    /// every device. Temporary; removed under HWB-1202. Artifact serving
    /// only: any other boot refuses it.
    #[arg(long)]
    device_resident_bytes: Option<u64>,

    /// Most of a KV page a leaf may spend on pad bytes so the KV leaves tile a
    /// smaller huge page (MAX's Jenga padding). `0` plans the exact LCM, as
    /// before; `0.1` enables padding. Every pipeline stage must use the same
    /// value.
    #[arg(
        long,
        env = "MODULAR_KV_JENGA_MAX_PADDING_FRACTION",
        default_value_t = 0.0
    )]
    kv_jenga_max_padding_fraction: f64,

    /// KV cache storage dtype override. Must match the MEF's compiled
    /// `kv_cache_format` (`gen_mef --kv-cache-dtype`); `float8_e4m3fn`
    /// selects the native pure-fp8 attention path (NVIDIA SM100 only)
    /// and halves KV bytes per page; `float16` stores K/V as IEEE halves;
    /// `float4_e2m1fn` stores packed NVFP4 K/V with E4M3 scales in
    /// companion groups (MiniMax-M3.1 on SM100).
    #[arg(
        long,
        value_parser = ["bfloat16", "float16", "float8_e4m3fn", "float4_e2m1fn"]
    )]
    kv_cache_dtype: Option<String>,
    /// KV page size compiled into the MEF; omitted uses the model default.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    kv_cache_page_size: Option<u32>,

    /// GiB of pinned host memory for a Hybrid `HiSparse` latent mirror. Unset
    /// leaves `HiSparse` off. A pipeline artifact exported with
    /// `max export --hisparse-offload` requires it; every other model refuses
    /// it.
    #[arg(long, value_parser = parse_gigabytes)]
    hisparse_host_gb: Option<f64>,

    /// Recurrent state-pool storage dtype override for hybrid (SSM) models.
    /// Must match the MEF's physical state inputs. Overrides every floating
    /// pool.
    #[arg(long, value_parser = ["bfloat16", "float32"])]
    state_pool_dtype: Option<String>,

    /// Cap on tokens generated for a request that sends no `max_tokens`.
    /// Unset, such a request may generate up to the remaining context, as in
    /// MAX Serve.
    #[arg(long)]
    max_new_tokens: Option<usize>,

    // ---- Scheduling --------------------------------------------------------
    /// Enable in-flight batching (prefill + decode in the same batch). A
    /// data-parallel boot mixes them without it, except a speculative boot
    /// that does not serve mixed verify. There
    /// `--no-enable-in-flight-batching` turns mixed verify off; a
    /// data-parallel boot without speculation still mixes.
    #[arg(long, default_value = "false")]
    enable_in_flight_batching: bool,

    /// Disable in-flight batching (hidden legacy flag).
    #[arg(long, hide = true)]
    no_enable_in_flight_batching: bool,

    /// Verify drafts on mixed prefill+decode batches, with --spec on a model that declares it.
    /// Implies --enable-in-flight-batching; elsewhere it warns and changes nothing.
    #[arg(long, default_value = "false")]
    enable_spec_decode_mixed_batches: bool,

    /// Drafts a mixed verify step verifies, in 1..=--num-speculative-tokens (default: all).
    /// Without mixed verify it warns and changes nothing.
    #[arg(long)]
    num_speculative_tokens_mixed_batch: Option<usize>,

    /// Drafts a decode verify step verifies, by per-replica decode batch size, as JSON
    /// inclusive ranges, e.g.
    /// `[{"batch_start":1,"batch_end":16,"num_tokens":5},{"batch_start":17,"batch_end":64,"num_tokens":3}]`.
    /// Every step still drafts --num-speculative-tokens; this narrows how many the target checks.
    /// Gaps and the tail carry the previous width. Unset verifies all of them.
    #[arg(long)]
    num_speculative_tokens_per_batch_size: Option<engine_core::verify_width::VerifyWidthSchedule>,

    /// How the prefill budget is split across queued prompts. `fcfs` (first
    /// come, first served) fills the oldest prompt first, each whole except
    /// the last that fits. `sjf` (shortest job first) gives the oldest prompt
    /// --sjf-prefill-head-share of the budget, then fills the shortest remaining
    /// prompts that fit whole, so short prompts finish in the step that
    /// schedules them instead of queueing behind a long prompt's chunks. Needs
    /// chunked prefill.
    #[arg(long, value_enum, default_value_t = SchedulingStrategy::Fcfs)]
    scheduling_strategy: SchedulingStrategy,

    /// Fraction of the prefill budget, in (0, 1], the oldest queued prompt
    /// takes before `--scheduling-strategy sjf` fills the rest, so a long prompt
    /// still progresses every step.
    #[arg(long, default_value_t = 0.25, value_parser = parse_share)]
    sjf_prefill_head_share: f64,

    /// Enable chunked prefill (split over-budget prefills). A spec boot, a
    /// windowed KV cache, or a MEF compiled for one prefill budget per step
    /// turns it on without the flag.
    #[arg(long, default_value = "false")]
    enable_chunked_prefill: bool,

    /// Disable chunked prefill (hidden legacy flag).
    #[arg(long, hide = true)]
    no_enable_chunked_prefill: bool,

    /// Maximum total tokens allowed in a prefill batch.
    ///
    /// Unset uses the binary default of 8192; an explicit value overrides it.
    /// In-process users retain `Config::default`'s 2048-token default.
    #[arg(long, visible_alias = "prefill-token-budget")]
    max_batch_input_tokens: Option<usize>,

    /// Maximum requests waiting for admission to a batch (accepted, or in the
    /// prefill queue, but not yet running). A request arriving at the cap is
    /// refused with `RESOURCE_EXHAUSTED`, which the orchestrator answers with
    /// HTTP 429, instead of being queued. The single Mach counterpart of MAX
    /// Serve's `--max-queue-size` plus `--max-pending-requests`. `0` =
    /// unlimited.
    #[arg(long, default_value = "0")]
    max_queue_size: usize,

    // ---- Boolean flags -----------------------------------------------------
    /// Ceiling of the data-parallel prefill hold, in microseconds; `0`, the
    /// default, turns the hold off. Under data parallelism a prefill on one
    /// replica stalls every other replica's decoders for its step, so the
    /// scheduler holds it for prompts on the other replicas to join it, never
    /// longer than this after a held prompt arrived.
    #[arg(long, default_value = "0")]
    dp_prefill_max_hold_us: u64,

    /// How even the data-parallel replicas' prompt work must be for a held
    /// prefill to run before its ceiling: the step runs once the replicas'
    /// mean prompt tokens reach this share of the busiest replica's, in
    /// `[0, 1]`. A lone prompt reads `1 / degree`; `1` waits until every
    /// replica carries as much as the busiest. Unset, `0.75`. Ignored while
    /// `--dp-prefill-max-hold-us` is `0`.
    #[arg(long)]
    dp_prefill_balance_threshold: Option<f64>,

    /// Optional KV-pressure threshold in percent. Unset keeps the 90% rule
    /// on the data-parallel step, with no valve on a one-replica engine.
    /// When set, uses joint pressure on every step: only prefills already
    /// holding KV continue above the threshold. `0` or `>= 100` disables
    /// both rules.
    #[arg(long, value_parser = parse_kv_pct)]
    decode_priority_kv_pct: Option<f64>,

    /// How many tier (dKV connector) lookups may be unanswered at once, per
    /// DP replica as MAX counts them: an instance with D replicas allows up
    /// to D times this many. Past the bound a queued request is not asked until
    /// a lookup answers, and a request whose lookup has not answered waits
    /// rather than holding the engine thread. `0` (the default) is
    /// unbounded.
    #[arg(long, default_value = "0")]
    max_pending_tier_lookups: usize,

    /// Copy a prefix page a request's data-parallel replica lacks and a peer
    /// replica holds GPU to GPU at admission, instead of recomputing it (or
    /// loading it from dKV). Pages move over the device interconnect, so a hit
    /// on any replica counts for every replica, and DP placement prices it
    /// that way. Off by default; no effect with one replica or without prefix
    /// caching. Turn it on with `--enable-dp-cross-replica-prefix-copy`. The
    /// connector-only hit mode (`MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE`)
    /// keeps it off, as it serves every hit through the tier.
    /// Of this flag and `--no-enable-dp-cross-replica-prefix-copy`, the last
    /// one passed wins.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_value_t = false,
        default_missing_value = "true",
        overrides_with = "no_enable_dp_cross_replica_prefix_copy"
    )]
    enable_dp_cross_replica_prefix_copy: bool,

    /// Keep each data-parallel replica's prefix cache private: see
    /// `--enable-dp-cross-replica-prefix-copy`.
    #[arg(long, overrides_with = "enable_dp_cross_replica_prefix_copy")]
    no_enable_dp_cross_replica_prefix_copy: bool,

    /// Seconds a request may wait for its grammar to compile before failing
    /// with `RESOURCE_EXHAUSTED`. `0` waits indefinitely.
    #[arg(long, default_value = "30")]
    grammar_park_timeout_secs: u64,

    /// Host bytes the compiled-grammar template cache may hold before it evicts
    /// the least recently used. Each distinct tool schema is one template, and a
    /// large one compiles to GBs of token masks (2-3 GB for 80 tools), so the
    /// 128-template count alone lets the cache outgrow the process. `0` bounds by
    /// count only.
    #[arg(long, default_value_t = engine_core::config::DEFAULT_GRAMMAR_CACHE_MAX_BYTES)]
    grammar_cache_max_bytes: usize,

    /// Seconds an actively decoding request may produce no token before failing
    /// with `INTERNAL`. Bounds the gap between tokens, not the request
    /// lifetime. `0` waits indefinitely.
    #[arg(long, default_value = "300")]
    decode_stall_timeout_secs: u64,

    /// Enable CUDA graph capture. On by default, for a registry boot and a
    /// pipeline artifact alike; pass it explicitly to make a config that
    /// cannot capture fail instead of falling back to eager.
    #[arg(long, visible_alias = "enable-graph-capture", default_value = "false")]
    device_graph_capture: bool,

    /// Disable CUDA graph capture.
    #[arg(long)]
    no_device_graph_capture: bool,

    /// Stage every graph input in its own device buffer, so every input view
    /// is made at offset 0 instead of at an offset of a shared arena. For
    /// devices whose views at a nonzero offset of a buffer that holds data do
    /// not alias the base.
    #[arg(long, default_value = "false")]
    per_input_staging: bool,

    /// Enable KV page prefix caching (on by default; kept for explicitness).
    #[arg(long, default_value = "false")]
    enable_prefix_caching: bool,

    /// Disable KV page prefix caching.
    #[arg(long)]
    no_enable_prefix_caching: bool,

    /// Keep the checkpoint's pages resident after initialization instead of
    /// dropping them; the mappings stay either way. For measuring what the
    /// release costs in page faults.
    #[arg(long)]
    keep_weight_pages: bool,

    /// Serve under expert parallelism (max/mach/docs/expert-parallelism.md): the model MEF
    /// was compiled with `gen_mef --ep-size N` (N == `--devices` count) and
    /// carries the EP input tail. Requires `--ep-init-mef`. Spec decode is
    /// supported by the native M3 EP8/DP2 MTP entry and the MiniMax-M3.1
    /// `DSpark` entry. Native M3 EP8/DP2 supports graph capture and overlap;
    /// overlap requires a shared token input.
    #[arg(long, default_value = "false")]
    ep: bool,

    /// Path to the one-time `ep_init` handshake MEF exported by
    /// `gen_mef --ep-size` alongside the transformer MEF. MANDATORY with `--ep`.
    #[arg(long, default_value = "")]
    ep_init_mef: String,

    /// Keep an idle engine stepping for cross-node expert parallelism. Each
    /// node must join every EP forward, including forwards triggered by work
    /// on another node. Requires `--ep`.
    #[arg(long, default_value = "false")]
    ep_idle_step: bool,

    /// Enable expert-parallel load balancing (max/mach/docs/expert-parallelism.md).
    /// Requires `--ep` and a MEF exported with `gen_mef --eplb-config`.
    #[arg(long)]
    eplb: bool,

    /// EPLB levers as inline JSON or a path to a JSON file, the shape
    /// `gen_mef --eplb-config` takes; omitted fields take their defaults.
    /// Requires `--eplb`.
    #[arg(long, value_name = "JSON|PATH")]
    eplb_config: Option<String>,

    // ---- Vision -------------------------------------------------------------
    /// Path to the compiled vision encoder MEF (`gen_mef --vision-output`).
    /// Non-empty enables the vision path end to end: the media ingestion
    /// pipeline (bounded image decode/preprocess pool), the in-engine vision
    /// encoder, and `supports_multimodal=true` over `GetModelInfo`. Requires
    /// the model's registry entry to carry vision metadata and the config
    /// file its vision family reads beside the weights
    /// (`processor_config.json`, or `config.json`'s `vision_config`);
    /// `--devices` with more than one ordinal additionally requires a
    /// `tp_servable` model or an expert-parallel vision mode the registry
    /// declares (the vision MEF stays the single-device `--device-ids 0`
    /// export — the inject path fans its output out to every rank). Empty
    /// (the default) keeps the engine text-only.
    #[arg(long, visible_alias = "vision", default_value = "")]
    vision_mef_path: String,

    /// Byte budget of the vision embedding cache (total host bytes of
    /// resident encoder output, so a repeated image encodes once). A byte
    /// budget rather than an entry count because entries vary ~4x in size
    /// (still image vs pooled video frame). `0` disables caching. Ignored
    /// without `--vision-mef-path`. Default 768 MiB, the old 256-entry
    /// default at the worst-case gemma4-31B image entry size, and 0 under
    /// `--encoder-pull-mode required`, which never inserts an entry.
    #[arg(long)]
    max_vision_cache_bytes: Option<usize>,

    /// Keep the vision encoder's output for repeated images on the GPU, as
    /// pages of the KV arena's embedding leaf, so a repeated image skips its
    /// encode and its rows never pass through host memory. The pages compete
    /// with KV for the arena, so there is no size to set. Ignored without
    /// `--vision-mef-path`, or a pipeline artifact that records a vision
    /// graph.
    #[arg(long, default_value_t = false)]
    enable_device_vision_cache: bool,

    /// Row capacity of the persistent image-embedding inject buffers (a
    /// `[rows, hidden]` bf16 tensor plus a `[rows]` i32 scatter tensor per
    /// device, ~10.5 KiB/row on gemma4-31B). Unset derives
    /// `max(16384, max_batch_input_tokens)` with bounded chunked prefill.
    /// Unchunked or unlimited prefill retains the larger legacy default,
    /// adding twice the model's maximum media-item rows to the token budget.
    /// An explicit value below the mode's minimum is rejected at boot (see
    /// `resolve_max_image_embedding_rows`). Ignored
    /// without `--vision-mef-path`.
    #[arg(long)]
    max_image_embedding_rows: Option<usize>,

    /// Device-0 bytes KV sizing leaves free for the vision encoder's
    /// activations when the boot's vision warmup does not run, so its largest
    /// launch fits the memory manager's budget. A boot whose vision warmup
    /// runs ignores it: the warmup runs the encoder on the largest image a
    /// prefill step holds and the memory ledger claims the measured peak.
    /// Unset reserves nothing: an unmeasured encoder runs inside the ledger's
    /// margin and the utilization headroom. Main graph
    /// capture also stops at this much free memory on device 0 unless the
    /// encoder was measured. Ignored without `--vision-mef-path`.
    #[arg(long)]
    vision_encoder_reserve_bytes: Option<usize>,

    /// Deadline for one pull of an image's embeddings from the disaggregated
    /// encoder the router named on it, from when the pull takes its slot and
    /// including the encoder's wait for its own encode. A pull that misses it
    /// encodes locally instead. `0` ignores named encoders and always encodes
    /// locally. Ignored without `--vision-mef-path`.
    #[arg(long, default_value_t = 5000)]
    encoder_pull_timeout_ms: u64,

    /// Embedding pulls in flight at once across all requests. A pull past
    /// this encodes locally instead of waiting, unless its image came without
    /// its bytes or the engine never encodes: those wait for a slot up to one
    /// `--encoder-pull-timeout-ms` per wave of the request's waiting images
    /// over this many slots. The pulls never hold the media decode
    /// permits. `0` disables pulls.
    #[arg(long, default_value_t = 16)]
    encoder_pull_concurrency: usize,

    /// Connections one embedding pull is striped across. One TCP flow is
    /// capped well below the NIC between cloud hosts, so a large image's rows
    /// arrive several times faster over several. Each stripe is at least
    /// 1 MiB, so small images use fewer. An encoder that predates striping
    /// is pulled over one connection.
    #[arg(long, default_value_t = 8)]
    encoder_pull_stripes: usize,

    /// Registered host memory that media handle reads land in over NIXL; `0`,
    /// or `--encoder-handles=false`, keeps every pull on TCP. A read's rows
    /// are copied out as it completes, so it holds the landing only while in
    /// flight: size it for `--encoder-pull-concurrency` of the largest image
    /// rows, plus a chunk per encoder warming up and room for failed and
    /// stuck reads, whose spans are never reused. A pull that finds no free
    /// run long enough goes over TCP. Needs a `dkv` build and
    /// `MODULAR_NIXL_TRANSFER_BACKEND`; without them pulls stay on TCP.
    #[arg(long, default_value_t = ENCODER_PULL_RDMA_LANDING_BYTES)]
    encoder_pull_rdma_landing_bytes: usize,

    /// GPU memory on the primary device that embedding pulls READ rows into
    /// when an encoder serves them from GPU memory (its
    /// `--rdma-gpu-arena-bytes`); `0` lands them in host memory. Needs a
    /// `dkv` build.
    #[arg(long, default_value_t = 0)]
    encoder_pull_gpu_landing_bytes: usize,

    /// Read an image's rows through the media handle the router puts beside
    /// its encoder endpoint, with a one-sided NIXL read under the encoder's
    /// lease, instead of pulling them; anything wrong with the handle pulls
    /// by endpoint. Advertised as `encoder_import` once encoder pulls READ
    /// through the engine's transport. Needs a `dkv` build. On by default;
    /// `--encoder-handles=false` turns it off.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true"
    )]
    encoder_handles: Option<bool>,

    /// `preferred` encodes an image locally when its pull fails. `required`
    /// never runs the vision tower: an image the engine cannot pull is
    /// refused with `FAILED_PRECONDITION`, and the router re-ensures it and
    /// retries, so images wait at the encoder pool and never on this
    /// engine's GPU. A disaggregated decoder pulls the images of its imports
    /// too. Needs `--vision-mef-path` and a positive
    /// `--encoder-pull-timeout-ms` and `--encoder-pull-concurrency`.
    #[arg(long, value_enum, default_value_t = EncoderPullMode::Preferred)]
    encoder_pull_mode: EncoderPullMode,

    // ---- Sampler -----------------------------------------------------------
    /// Sampling temperature (0.0 = greedy). Defaults to the value in the
    /// pipeline artifact's `sampling_defaults` or 0.0.
    #[arg(long)]
    temperature: Option<f32>,

    /// Top-k sampling parameter. Defaults to the pipeline artifact's
    /// `sampling_defaults.top_k` or 50000.
    #[arg(long)]
    top_k: Option<i64>,

    /// Top-p (nucleus) sampling parameter. Defaults to the pipeline
    /// artifact's `sampling_defaults.top_p` or 1.0.
    #[arg(long)]
    top_p: Option<f32>,

    /// Min-p threshold, in [0, 1]: drops every token whose probability is
    /// below this fraction of the most likely token's. Defaults to 0 (off).
    #[arg(long)]
    min_p: Option<f32>,
    /// Temperature inside a reasoning span, on a model whose pipeline artifact
    /// names its reasoning tokens. Unset, the span samples at the request's
    /// temperature.
    #[arg(long)]
    thinking_temperature: Option<f32>,

    /// Makes the seeds given to unseeded requests reproducible. Unset, each
    /// unseeded request gets a random seed. Explicit per-request seeds take precedence.
    #[arg(long)]
    seed: Option<u64>,

    // ---- Speculative decoding ---------------------------------------------
    /// Enable speculative decoding. When not set, the normal decode path is
    /// used and all other --spec-* flags are ignored.
    #[arg(long, default_value = "false")]
    spec: bool,

    /// Draft tokens proposed per speculative step (K): one value, or a
    /// comma-separated list of values and inclusive `a-b` ranges. A list
    /// turns adaptive verify width on; K is the largest value.
    #[arg(long, default_value = "2")]
    num_speculative_tokens: engine_core::verify_width::VerifyWidthList,

    /// Smallest decode batch, as the widest DP replica's rows, that may
    /// verify fewer than K drafts. Below it every step verifies K. Needs
    /// --num-speculative-tokens to name more than one width.
    #[arg(long)]
    adaptive_speculative_min_batch_size: Option<usize>,

    /// Cache length, in tokens, every row holds when boot times each
    /// adaptive width's graph replay (default 8192, clamped to each graph's
    /// capture length). Read only when --num-speculative-tokens names a list.
    #[arg(long)]
    adaptive_speculative_cost_context_length: Option<usize>,

    /// Speculative algorithm the fused spec MEF encodes: `mtp` (multi-token
    /// prediction, the default), `dflash2`, `dflash`, `dspark` or `dspine`
    /// (block drafting). Must match the model's registry declaration and the
    /// MEF sidecar's `speculative_method`; a mismatch is a startup error.
    #[arg(
        long,
        default_value = "mtp",
        value_parser = ["mtp", "dflash2", "dflash", "dspark", "dspine"]
    )]
    spec_algorithm: String,

    /// Path to the assistant/draft model for MAX-backed spec decode.
    /// Required with `--spec` unless the draft head ships in the target
    /// checkpoint.
    #[arg(long, default_value = "")]
    spec_model_path: String,

    /// Benchmarking only: acknowledges a fused spec MEF exported with
    /// `gen_mef --synthetic-acceptance-length`, or a pipeline artifact
    /// exported with `max export --synthetic-acceptance-rate`. Its graph
    /// accepts drafts by a fixed schedule, not by the logits, so output text
    /// is not a faithful decode. The value is the mean accepted length, bonus
    /// token included. Needs `--spec` or a speculative artifact, must lie in
    /// `[1, K + 1]`, and must equal the length the export records. An export
    /// that records a length does not boot without it.
    #[arg(long)]
    synthetic_acceptance_length: Option<f32>,

    // ---- Overlap scheduling ------------------------------------------------
    /// Ask for overlap scheduling (dispatch-before-commit) by name. Overlap is
    /// on by default for every model the registry does not opt out; this flag
    /// also turns it on for an opted-out model, and makes a boot that cannot
    /// run it refuse rather than run synchronously. Each helper MEF below that
    /// the boot needs and no flag names is found beside `--model`, where
    /// `gen_mef` writes them; a needed helper found nowhere fails startup.
    /// Spec-overlap engages automatically when `--spec` is also set.
    #[arg(long, default_value = "false")]
    overlap: bool,

    /// Turn off the overlap scheduling the engine otherwise turns on.
    #[arg(long, conflicts_with = "overlap")]
    no_overlap: bool,

    /// Overlap is on by default rather than by `--overlap`
    /// ([`with_overlap_default`]).
    #[arg(skip)]
    overlap_defaulted: bool,

    /// `realize_future_tokens_inplace` overlap helper MEF. Needed with
    /// `--overlap` unless `--spec` is set: it feeds every plain step, eager
    /// or captured. Found beside `--model` when unset.
    #[arg(long, default_value = "")]
    overlap_realize_inplace_mef: String,

    /// `update_cache_lengths` spec-overlap helper MEF. Needed with
    /// `--overlap` AND `--spec`; ignored for plain-decode overlap. Found
    /// beside `--model` when unset.
    #[arg(long, default_value = "")]
    overlap_update_cache_lengths_mef: String,

    /// `realize_draft_tokens` spec-overlap helper MEF. Needed with
    /// `--overlap` AND `--spec`; ignored for plain-decode overlap. Found
    /// beside `--model` when unset.
    #[arg(long, default_value = "")]
    overlap_realize_drafts_mef: String,

    /// `realize_spec_next_tokens` spec-overlap helper MEF. Needed with
    /// `--overlap` AND `--spec`; ignored for plain-decode overlap. Found
    /// beside `--model` when unset.
    #[arg(long, default_value = "")]
    overlap_realize_spec_tokens_mef: String,

    /// `spec_realize_inplace` helper MEF (`GenOverlapHelpers.py --tp --kv-groups`;
    /// a data-parallel export takes `--dp --tp --kv-groups`). Needed with
    /// `--overlap` AND `--spec` AND graph capture or tensor parallelism: a
    /// captured spec replay can only be fed in place, through the buffers it
    /// was captured with. Found beside `--model`, as
    /// `<model stem>.overlap-spec-realize-inplace.mef`, when unset.
    #[arg(long, default_value = "")]
    overlap_spec_realize_inplace_mef: String,

    /// Chain a spec verify step that carries prompt rows (a mixed step) behind
    /// the step in flight instead of draining the chain for it. Inert unless
    /// `--overlap`, `--device-graph-capture`, `--spec`, mixed verify and a
    /// data-parallel export are all in place; where it takes effect
    /// `--overlap-spec-realize-mixed-inplace-mef` is required and an unset path
    /// fails the boot. The boot log line `spec overlap mode selected` reports
    /// `mixed_batches`.
    #[arg(long, default_value = "false")]
    overlap_mixed_batches: bool,

    /// `spec_realize_mixed_inplace` helper MEF (`GenOverlapHelpers.py --dp N
    /// --tp M --kv-groups G --next-draft-dtype int32`). Required wherever
    /// `--overlap-mixed-batches` takes effect; ignored elsewhere. Found beside
    /// `--model`, as `<model stem>.overlap-spec-realize-mixed-inplace.mef`,
    /// when unset.
    #[arg(long, default_value = "")]
    overlap_spec_realize_mixed_inplace_mef: String,

    // ---- Server transport --------------------------------------------------
    /// gRPC server bind address. Accepts `host:port` (e.g. `localhost:50051`)
    /// or `ip:port` (e.g. `0.0.0.0:50051`); hostnames are resolved via DNS.
    #[arg(long, default_value = "0.0.0.0:50051")]
    address: String,

    /// HTTP bind address for the Prometheus `/metrics` endpoint. Empty
    /// string disables the endpoint.
    #[arg(long, default_value = "0.0.0.0:9090")]
    metrics_address: String,

    // ---- OTLP kernel-trace export (Datadog) -------------------------------
    /// Default detail for replaying each on-demand kernel capture (Mechanism B)
    /// into OTLP spans (joined to the request trace by `max.batch.id`). One of:
    /// `off` (disabled), `batch` (per-batch execute bar), `op` (per-op
    /// aggregates), `kernel-sampled` (per-kernel for 1-in-N forward passes),
    /// `kernel` (per-kernel for every pass), `full` (per-kernel + registers /
    /// occupancy / shared-mem). Requires the `otel` feature + a reachable
    /// `OTEL_EXPORTER_OTLP_ENDPOINT`.
    #[arg(long, default_value = "off")]
    kernel_trace_level: String,

    /// Stride for `kernel-sampled`: emit full per-kernel spans for one in every N
    /// batches (forward passes); the rest get only their execute bar.
    #[arg(long, default_value_t = engine_telemetry::kernel_export::DEFAULT_KERNEL_SAMPLE_STRIDE)]
    kernel_sample_stride: usize,

    /// Honor per-request `x-mach-trace-level` / `x-mach-trace` headers, which set
    /// a request's kernel-trace detail and auto-arm the capture for its lifetime
    /// — the sole way capture is armed. Actual recording still requires
    /// `MODULAR_MACH_ENABLE_KINETO=1`. Set false to disable the header path (and
    /// hence request-driven capture entirely).
    #[arg(long, default_value = "true")]
    kernel_trace_headers: bool,

    /// Ceiling on per-kernel spans emitted per capture. Aggregates are never
    /// capped.
    #[arg(long, default_value_t = engine_telemetry::kernel_export::DEFAULT_MAX_KERNEL_SPANS)]
    otlp_max_kernel_spans: usize,

    /// Keep the capture armed this many milliseconds past the last
    /// trace-requesting request, instead of disarming as it finishes.
    ///
    /// Disarming serializes the whole accumulated trace inline on the executor
    /// thread, so sampled tracing otherwise pays one full serialize per sampled
    /// request. A linger longer than the gap between sampled requests collapses
    /// those flushes into one, at the cost of recording the idle gap between
    /// them. 0 keeps the immediate-disarm behavior.
    #[arg(long, default_value_t = 0)]
    kernel_trace_disarm_linger_ms: u64,

    /// Graceful shutdown timeout in seconds.
    #[arg(long, default_value = "30")]
    shutdown_timeout: u64,

    /// dKV block-store control-plane endpoint. Only has effect in a build compiled
    /// with the `dkv` feature and with prefix caching enabled.
    #[arg(long, default_value = "")]
    dkv_endpoint: String,

    /// How long to wait for a whole round's dKV lookups before serving it as a
    /// cache miss. 0 keeps engine-dkv's built-in bound of 500 ms. Per round,
    /// not per request. A tier lookup gives up sooner, at the dKV connector's
    /// 250 ms presence bound, so this governs the load's lease rather than
    /// the lookup. Only has effect in a build compiled with the `dkv` feature.
    #[arg(long, default_value_t = 0)]
    dkv_load_timeout_ms: u64,

    /// How long Mach's dKV load breaker, once open, serves every round as a
    /// miss before one round probes dKV again. Unset keeps engine-dkv's 10 s,
    /// sized for a dKV pod replacement; 0 probes on the next round. Rounds
    /// that arrive while the probe waits for its answer, for up to
    /// `--dkv-load-timeout-ms`, still miss. Only has effect in a build
    /// compiled with the `dkv` feature.
    #[arg(long)]
    dkv_load_breaker_cooldown_ms: Option<u64>,

    /// Degraded dKV rounds that open Mach's load breaker. A degraded round
    /// (timed out or unanswered) adds 2 to a score and a healthy one takes 1
    /// back; the breaker opens at twice this value. Unset keeps engine-dkv's
    /// 3; 1 opens it on the first degraded round. Only has effect in a build
    /// compiled with the `dkv` feature.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    dkv_load_breaker_failure_threshold: Option<u32>,

    /// How long a dKV load plan stays valid between planning and transfer. 0
    /// keeps the connector's built-in 10 s. This is the authoritative bound on
    /// a reader lease, so it has to cover the worst-case hold between claiming
    /// a plan and the allocation that consumes it; a longer hold turns the
    /// affected rounds into silent misses. dKV's own advertised deadline can
    /// only shorten this, so raising it server-side does nothing on its own.
    /// Only has effect in a build compiled with the `dkv` feature.
    #[arg(long, default_value_t = 0)]
    dkv_plan_ttl_ms: u64,

    /// Ask a hinted request's first peer for its blocks while the co-located
    /// dKV is still answering, rather than once it has. Shortens a hinted
    /// lookup by one round trip, at the cost of a second peer lookup for an
    /// entry whose co-located run falls short of what the hint credited it
    /// with. Only has effect in a build compiled with the `dkv` feature.
    #[arg(long, default_value = "false")]
    dkv_overlap_peer_lookups: bool,
    /// Place new blocks with the same first-publisher request key in one dKV
    /// G1 region per TP shard. Shared prefixes retain their original key, so
    /// a conversation can span regions. Colocation does not guarantee
    /// tail-first eviction. Advertises the placement preference to dKV. Only
    /// has effect in a build compiled with the `dkv` feature.
    #[arg(
        long,
        env = "MACH_DKV_SEQUENCE_MAJOR_STRIPING",
        default_value = "false",
        value_parser = parse_switch
    )]
    dkv_sequence_major_striping: bool,

    /// Save and load a hybrid model's recurrent-state rungs through dKV, so a
    /// dKV hit restores the whole prefix. Changes the share's
    /// `kv_config_hash`, and needs a dKV that pages this tenant with
    /// `--group-reserve-floor-pages 0` (see max/mach/docs/dkv.md). Ignored
    /// under decode context parallelism. Only has effect in a build compiled
    /// with the `dkv` feature.
    #[arg(
        long,
        env = "MACH_DKV_RECURRENT_STATE",
        default_value = "false",
        value_parser = parse_switch
    )]
    dkv_recurrent_state: bool,

    /// Write the pages a hinted dKV peer filled back to the co-located dKV as
    /// their load lands, so a later request on this node loads them locally
    /// rather than from the peer again. On by default;
    /// `--dkv-offload-peer-loads=false` keeps them out of the co-located dKV.
    /// Only has effect in a build compiled with the `dkv` feature.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_value_t = true,
        default_missing_value = "true"
    )]
    dkv_offload_peer_loads: bool,

    // ---- In-process host/disk KV tier ---------------------------------------
    /// GiB of pinned host memory for the in-process host/disk KV tier, which
    /// offloads and reloads cache pages — a hybrid's recurrent state included
    /// — without an external dKV store. Unset leaves the tier off. Needs
    /// prefix caching and never `--dkv-endpoint`: one tier serves a cache.
    /// Rounds down to whole huge blocks, so the tier keeps what fits.
    #[arg(long, value_parser = parse_gigabytes)]
    host_offload_max_gb: Option<f64>,

    /// Directory of the host tier's disk last level, deleted at shutdown.
    /// Unset auto-creates one under the system temp dir.
    #[arg(long)]
    disk_offload_dir: Option<String>,

    /// GiB cap of the host tier's disk last level. Unset is twice the device
    /// page pool; 0 turns the disk level off.
    #[arg(long, value_parser = parse_disk_gigabytes)]
    disk_offload_max_gb: Option<f64>,

    /// Open the disk level with `O_DIRECT`, padding each leaf's host row and
    /// disk slot to a multiple of 4096 bytes. No buffered fallback: the boot
    /// fails if direct I/O does not work. Needs a disk level; refused with
    /// `--dkv-endpoint`.
    #[arg(long)]
    disk_offload_direct_io: bool,

    /// `mlock` the host tier's registered staging. Only protects it from
    /// compaction when the node sets `vm.compact_unevictable_allowed=0`.
    #[arg(long)]
    host_staging_mlock: bool,

    /// How the host tier allocates its pinned staging: `registered` (default)
    /// or `driver`, which compaction cannot migrate. On AMD, `driver` needs
    /// `HSA_USERPTR_FOR_PAGED_MEM=0` and refuses `O_DIRECT`.
    #[arg(long, value_parser = parse_host_staging_alloc)]
    host_staging_alloc: Option<engine_core::HostStagingAlloc>,

    /// Concurrent host-to-device onload copies for the host tier. Unset is 1.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    num_h2d_onload_lanes: Option<u32>,

    /// Disk I/O worker threads for the host tier's disk level. Unset is 32.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    num_disk_workers: Option<u32>,

    // ---- Prefill/decode disaggregation --------------------------------------
    /// Prefill/decode disaggregation role. `export` serves prefill legs: it
    /// computes a prompt's KV and holds it for a decode engine to read.
    /// `import` serves decode legs: it reads that KV, then decodes. `both`
    /// serves either. Unset serves neither. Needs prefix caching and a build
    /// with the NIXL transport (the `dkv` feature); see docs/disaggregation.md.
    #[arg(long, value_parser = parse_disagg_role)]
    disagg_role: Option<engine_core::disagg::DisaggRole>,
    /// Validated PP artifact contract for a complete Gemma decode replica.
    #[arg(long, conflicts_with = "disagg_pipeline_artifact")]
    disagg_pipeline_manifest: Option<String>,
    /// Imports from a pipeline prefill that `engine-cli pipeline --model`
    /// serves from a pipeline artifact. Each hand-off carries the stages'
    /// split, so the decode replica needs only its own artifact. Needs an
    /// artifact boot.
    #[arg(long)]
    disagg_pipeline_artifact: bool,

    /// How long an export holds its pages for a reader when the request names
    /// no lease, in milliseconds.
    #[arg(long, default_value_t = 30_000)]
    disagg_lease_ms: u64,

    /// The longest lease a request may ask for, in milliseconds.
    #[arg(long, default_value_t = 120_000)]
    disagg_max_lease_ms: u64,

    /// How often an importer renews the exporter's lease while it waits or
    /// reads, in milliseconds.
    #[arg(long, default_value_t = 5_000)]
    disagg_renew_every_ms: u64,

    /// How far ahead each lease renewal reaches, in milliseconds.
    #[arg(long, default_value_t = 20_000)]
    disagg_renew_for_ms: u64,

    /// An importer posts no read with less lease than this left, in
    /// milliseconds.
    #[arg(long, default_value_t = 5_000)]
    disagg_post_margin_ms: u64,

    /// A read landing later than the lease deadline minus this fails: the
    /// engines' clocks may disagree by up to it. Milliseconds.
    #[arg(long, default_value_t = 2_000)]
    disagg_landing_margin_ms: u64,

    /// How long a posted read may take before its import computes the prompt
    /// locally instead, in milliseconds.
    #[arg(long, default_value_t = 10_000)]
    disagg_read_deadline_ms: u64,

    /// How long an import may wait for pages before it computes the prompt
    /// locally instead, in milliseconds.
    #[arg(long, default_value_t = 5_000)]
    disagg_admission_wait_ms: u64,

    /// End an import that found no pages within --disagg-admission-wait-ms
    /// with `RESOURCE_EXHAUSTED`, which the orchestrator answers 429, instead of
    /// computing its prompt locally on a decoder that has no room. A streamed
    /// request reaches the client as a 429 only while the orchestrator's SSE
    /// keep-alive interval exceeds the admission wait (it is off by default);
    /// otherwise it ends as an error event on an open stream.
    #[arg(long, default_value_t = false)]
    disagg_import_shed: bool,

    /// The most prompt tokens an import-role engine queues for whole
    /// prefills: requests the orchestrator serves whole (media, refused
    /// grants, requests out of the split's scope) and imports falling back to
    /// a local prefill. One that would pass it ends with `RESOURCE_EXHAUSTED`,
    /// which the orchestrator answers 429, unless none are queued. 0 (the
    /// default) leaves it unbounded.
    #[arg(long, default_value_t = 0)]
    disagg_whole_prefill_budget_tokens: usize,

    /// Refuse a decoder reservation `no_seat` on the RPC thread when the seat
    /// count the scheduler published is full, before the prompt is validated
    /// or queued. On by default; `--disagg-reserve-fast-refusal=false` sends
    /// every ask to the scheduler, which refuses it there instead. See
    /// docs/disaggregation.md.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_value_t = true,
        default_missing_value = "true"
    )]
    disagg_reserve_fast_refusal: bool,

    /// How long a failed read that never settles keeps its pages out of the
    /// pool before they are leaked for good, in milliseconds.
    #[arg(long, default_value_t = 60_000)]
    disagg_quarantine_ms: u64,

    /// How long shutdown waits for held exports and in-flight reads, in
    /// milliseconds. Keep it within --shutdown-timeout.
    #[arg(long, default_value_t = 30_000)]
    disagg_shutdown_drain_ms: u64,

    /// How a decode engine holds KV for an import's output. `full` admits a
    /// grant only if the prompt, the client's whole `max_new_tokens` and the
    /// speculative tail fit. `incremental` prices the grant at the prompt and
    /// the expected output (--kv-output-budget-tokens), takes extend-OOM
    /// victims cheapest to recompute first, and bounds recompute waits; rows
    /// grow past their price through ordinary growth. `incremental` needs
    /// --disagg-role import or both, --kv-recompute-wait-max-ms above 2000 and
    /// a writable --runtime-state-dir; see docs/disaggregation.md.
    #[arg(long, value_parser = engine_core::disagg::ImportOutputReserve::parse, default_value = "full")]
    disagg_import_output_reserve: engine_core::disagg::ImportOutputReserve,

    /// Reuse resident decode prefix pages on an import (off by default).
    #[arg(long, default_value_t = false)]
    disagg_import_reuse: bool,

    /// The output each row is priced at under
    /// --disagg-import-output-reserve=incremental. Values below 512 price
    /// like 512: a row always keeps 512 tokens of protection past what it has
    /// generated, up to its cap. Pricing only: it never stops generation.
    #[arg(long, default_value_t = 8192)]
    kv_output_budget_tokens: usize,

    /// How long a recompute waiter may wait for KV under
    /// --disagg-import-output-reserve=incremental before it fails, in
    /// milliseconds.
    #[arg(long, default_value_t = 120_000)]
    kv_recompute_wait_max_ms: u64,

    /// A directory that lives as long as the pod, where a runtime downgrade of
    /// --disagg-import-output-reserve is persisted. Required by `incremental`.
    #[arg(long)]
    runtime_state_dir: Option<std::path::PathBuf>,
}

fn parse_host_staging_alloc(value: &str) -> Result<engine_core::HostStagingAlloc, String> {
    use engine_core::HostStagingAlloc;
    match value {
        "registered" => Ok(HostStagingAlloc::Registered),
        "driver" => Ok(HostStagingAlloc::Driver),
        other => Err(format!("expected registered or driver, got {other:?}")),
    }
}

fn parse_disagg_role(value: &str) -> Result<engine_core::disagg::DisaggRole, String> {
    use engine_core::disagg::DisaggRole;
    match value {
        "export" => Ok(DisaggRole::Export),
        "import" => Ok(DisaggRole::Import),
        "both" => Ok(DisaggRole::Both),
        other => Err(format!("expected export, import or both, got {other:?}")),
    }
}

/// `--disk-offload-max-gb`: a finite GiB count; 0 turns the disk level off.
fn parse_disk_gigabytes(value: &str) -> Result<f64, String> {
    let gb: f64 = value
        .parse()
        .map_err(|_| format!("expected a GiB count, got {value:?}"))?;
    if !gb.is_finite() || gb < 0.0 {
        return Err(format!(
            "expected a positive or zero GiB count, got {value:?}"
        ));
    }
    Ok(gb)
}

/// A boolean switch as a values file writes it: `BoolishValueParser`'s
/// spellings, case-insensitively, plus an empty value. A template renders an
/// unset switch as empty, and that means off rather than a failed boot.
pub(crate) fn parse_switch(value: &str) -> Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "" | "n" | "no" | "f" | "false" | "off" | "0" => Ok(false),
        "y" | "yes" | "t" | "true" | "on" | "1" => Ok(true),
        _ => Err(format!(
            "expected a boolean such as true, false, 1, 0, yes or no, got {value:?}"
        )),
    }
}

/// `--model-version`: a value an HTTP header carries unchanged.
pub(crate) fn parse_model_version(value: &str) -> Result<MetadataValue<Ascii>, String> {
    if value.is_empty() {
        return Err("expected a model version; leave the flag out to send none".to_owned());
    }
    if value.trim() != value {
        return Err(format!(
            "expected no whitespace at either end of the model version, got {value:?}"
        ));
    }
    let not_visible = || format!("expected visible ASCII in the model version, got {value:?}");
    // `try_from` also takes bytes past ASCII, which HTTP clients decode
    // differently.
    if !value.bytes().all(|b| b == b' ' || b.is_ascii_graphic()) {
        return Err(not_visible());
    }
    MetadataValue::try_from(value).map_err(|_| not_visible())
}

/// A `--*-gb` byte budget: a finite positive GiB count. Leaving the flag out
/// is how a tier is turned off, so 0 is a bad value, not an empty tier.
fn parse_gigabytes(value: &str) -> Result<f64, String> {
    let gb: f64 = value
        .parse()
        .map_err(|_| format!("expected a GiB count, got {value:?}"))?;
    if !gb.is_finite() || gb <= 0.0 {
        return Err(format!("expected a positive GiB count, got {value:?}"));
    }
    Ok(gb)
}

/// A finite, nonnegative KV-pressure percentage; values at least 100 disable it.
fn parse_kv_pct(value: &str) -> Result<f64, String> {
    let pct: f64 = value
        .parse()
        .map_err(|_| format!("expected a finite nonnegative number, got {value:?}"))?;
    if !pct.is_finite() || pct < 0.0 {
        return Err(format!(
            "expected a finite nonnegative number, got {value:?}"
        ));
    }
    Ok(pct)
}

/// A share of a budget that must leave its holder something: a number in
/// (0, 1].
fn parse_share(value: &str) -> Result<f64, String> {
    let share: f64 = value
        .parse()
        .map_err(|_| format!("expected a number in (0, 1], got {value:?}"))?;
    if !(share > 0.0 && share <= 1.0) {
        return Err(format!("expected a number in (0, 1], got {value:?}"));
    }
    Ok(share)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Snapshot the serving configuration for the profile digest, so a reader knows
/// which engine produced the numbers. `graph_capture`, `prefix_caching` and
/// `chunked_prefill` are passed in already resolved rather than re-derived from
/// `cli`, or the digest would report a flag the engine is not actually running
/// with. `config` holds the settings the graphs were built for
/// ([`config_from_mef_flags`]).
fn digest_run_info(
    cli: &Cli,
    config: &Config,
    model: &ModelParams,
    graph_capture: bool,
    prefix_caching: bool,
    chunked_prefill: bool,
) -> engine_telemetry::digest::RunInfo {
    use engine_telemetry::digest::schema::{BuildInfo, HwInfo, RunFlags, RunInfo};

    RunInfo {
        model_id: cli.model_id.clone(),
        build: BuildInfo {
            profile: if cfg!(debug_assertions) {
                "debug".to_string()
            } else {
                "release".to_string()
            },
            features: if cfg!(feature = "otel") {
                vec!["otel".to_string()]
            } else {
                Vec::new()
            },
            engine_sha: option_env!("MACH_ENGINE_SHA").map(ToString::to_string),
        },
        hw: HwInfo {
            gpu: None,
            device_count: config.effective_device_ordinals().len(),
            // Clock state needs a vendor query the engine does not make; the
            // driving script fills this in rather than the engine guessing.
            sm_clock_locked: None,
        },
        flags: RunFlags {
            device_graph_capture: graph_capture,
            overlap: cli.overlap,
            // Resolved from the flags, as the scheduler config is from
            // `Config::mixed_verify_in_effect`: no full `Config` exists yet.
            in_flight_batching: in_flight_batching_requested(
                cli,
                config.spec.enabled
                    && cli.enable_spec_decode_mixed_batches
                    && model.spec_mixed_verify.contains(&config.spec.algorithm),
            ),
            chunked_prefill,
            prefix_caching,
            expert_parallel: config.ep_enabled,
            spec: config
                .spec
                .enabled
                .then(|| config.spec.algorithm.as_str().to_owned()),
            max_batch_size: config.max_batch_size,
            max_length: config.max_seq_len,
            dkv_endpoint_configured: !cli.dkv_endpoint.is_empty(),
        },
    }
}

impl Cli {
    /// The fused spec MEF a `--spec` boot serves every forward from: its
    /// `--model-mef-path`. Empty without `--spec`.
    fn spec_mef_path(&self) -> &str {
        if self.spec { &self.model_mef_path } else { "" }
    }
}

/// Resolve `SpecDecodeConfig` from the spec-related CLI flags.
///
/// An empty `--spec-model-path` is accepted at parse time;
/// `Engine::initialize` then rejects the config at startup
/// (`validate_spec_compatibility`), so the engine fails fast rather than
/// silently serving without spec decode.
///
/// # Panics
/// Panics if `algorithm` is not a [`SpecAlgorithm`] name (clap's
/// `value_parser` restricts the algorithm before this runs).
#[must_use]
fn resolve_spec(
    spec: bool,
    widths: &engine_core::verify_width::VerifyWidthList,
    algorithm: &str,
    spec_model_path: &str,
    spec_mef_path: &str,
    ring_rollback: bool,
) -> SpecDecodeConfig {
    let algorithm = SpecAlgorithm::parse(algorithm).unwrap_or_else(|| {
        panic!("--spec-algorithm must name a spec method the engine serves, got '{algorithm}'")
    });
    SpecDecodeConfig {
        enabled: spec,
        k: widths.k(),
        algorithm,
        spec_model_path: spec_model_path.to_owned(),
        spec_mef_path: spec_mef_path.to_owned(),
        ring_rollback,
        adaptive_widths: widths.adaptive_for(spec).map(<[usize]>::to_vec),
    }
}

/// Turns overlap scheduling on for a boot that neither asks for it nor turns
/// it off, as MAX does for every architecture that supports it, unless the
/// registry opts the model out or the GPU is not NVIDIA's. A boot that then
/// cannot run it runs every step synchronously ([`Config::overlap_defaulted`]).
fn with_overlap_default(cli: Cli) -> Cli {
    overlap_default(cli, |cli| {
        // Unit tests resolve the same default on any test host's GPU.
        if cfg!(test) {
            return None;
        }
        engine_rt::accelerator_api(cli.devices.first().copied().unwrap_or(cli.device))
    })
}

/// [`with_overlap_default`] on a host whose GPU runs `gpu_api`, asked only
/// once every other condition has turned overlap on.
fn overlap_default(mut cli: Cli, gpu_api: impl FnOnce(&Cli) -> Option<String>) -> Cli {
    if cli.overlap || cli.no_overlap {
        return cli;
    }
    let model = cli.model_id.as_deref().unwrap_or_default();
    let spec = SpecAlgorithm::parse(&cli.spec_algorithm).filter(|_| cli.spec);
    if let Some(why) = model_registry::overlap_opt_out(model, spec) {
        info!(
            model,
            why,
            "engine-cli: overlap scheduling is off by default for this model; --overlap turns \
             it on"
        );
        return cli;
    }
    // Overlap has not run on AMD GPUs yet.
    if let Some(api) = gpu_api(&cli).filter(|api| api != "cuda") {
        info!(
            %api,
            "engine-cli: overlap scheduling is off by default on this GPU; --overlap turns it on"
        );
        return cli;
    }
    cli.overlap = true;
    cli.overlap_defaulted = true;
    cli
}

/// Resolves `(enable_graph_capture, enable_prefix_caching)` from the CLI and
/// the model. Both are on unless refused via the `--no-*` flags; the positive
/// flags exist only for explicitness (`--device-graph-capture` additionally
/// means "fail if this config cannot capture" rather than falling back).
/// Resolved exactly once so the telemetry digest and the `Config` cannot
/// disagree.
///
/// A model whose recurrent state pool cannot carry prefix caching has
/// `Config::validate_for_model` refuse it, so that DEFAULT is dropped here
/// with a log line rather than panicking `Engine::initialize`; asked for by
/// name, it keeps the refusal. Prefix caching survives a state pool when the
/// model asserts its pool is the whole recurrence, since checkpoints can then
/// carry the state across a hit boundary.
fn resolve_capture_and_prefix(cli: &Cli, model: &ModelParams) -> (bool, bool) {
    let capture = !cli.no_device_graph_capture;
    let prefix = !cli.no_enable_prefix_caching
        && (cli.enable_prefix_caching || !Config::prefix_caching_blocked_by(model));
    for (name, on) in [
        (
            "device graph capture",
            !cli.no_device_graph_capture && !capture,
        ),
        ("prefix caching", !cli.no_enable_prefix_caching && !prefix),
    ] {
        if on {
            info!(
                "engine-cli: {name} disabled by default: '{}' declares a \
                 recurrent state pool, replay inputs or no prefix-cached KV group, \
                 which the feature cannot carry",
                model.name
            );
        }
    }
    (capture, prefix)
}

/// CLI prefill budget; in-process callers retain the Config default.
const UNSET_MAX_BATCH_INPUT_TOKENS: usize = 8_192;

/// `--hisparse-host-gb` in bytes.
fn hisparse_host_bytes(cli: &Cli) -> Option<usize> {
    cli.hisparse_host_gb
        .map(|gb| (gb * 1024.0 * 1024.0 * 1024.0).round() as usize)
}

/// The vision cache budget: the flag, else the default, or nothing on an
/// encoder-only engine, which only ever holds pulled rows outside the cache.
fn vision_cache_bytes(cli: &Cli) -> usize {
    cli.max_vision_cache_bytes
        .unwrap_or(match cli.encoder_pull_mode {
            EncoderPullMode::Preferred => engine_core::config::DEFAULT_VISION_CACHE_BYTES,
            EncoderPullMode::Required => 0,
        })
}

/// The encoder activation reserve: the flag, and nothing on an encoder-only
/// engine, whose backstops guarantee the tower never launches.
fn vision_reserve_bytes(cli: &Cli) -> Option<usize> {
    cli.vision_encoder_reserve_bytes
        .or((cli.encoder_pull_mode == EncoderPullMode::Required).then_some(0))
}

/// Why `--encoder-pull-mode required` cannot serve with the other flags, if
/// it cannot: an engine that never encodes must pull every image.
fn encoder_pull_mode_refusal(cli: &Cli, vision_mef_path: &str) -> Option<String> {
    if cli.encoder_pull_mode != EncoderPullMode::Required {
        return None;
    }
    if vision_mef_path.is_empty() {
        return Some("--encoder-pull-mode required needs --vision-mef-path".into());
    }
    if cli.encoder_pull_timeout_ms == 0 || cli.encoder_pull_concurrency == 0 {
        return Some(
            "--encoder-pull-mode required needs a positive --encoder-pull-timeout-ms and \
             --encoder-pull-concurrency: an engine that never encodes must pull every image"
                .into(),
        );
    }
    None
}

/// `--encoder-pull-gpu-landing-bytes`, or 0 on a build without RDMA pulls,
/// where nothing would ever READ into the landing.
fn gpu_landing_bytes(cli: &Cli) -> usize {
    if cfg!(feature = "dkv") {
        return cli.encoder_pull_gpu_landing_bytes;
    }
    if cli.encoder_pull_gpu_landing_bytes > 0 {
        warn!("--encoder-pull-gpu-landing-bytes needs a dkv build; ignoring it");
    }
    0
}

/// The config of a boot from a compiled MEF: the MEF paths, batch size,
/// length, input-token budget, devices, expert parallelism and speculative
/// decoding its graphs were built for, from the flags naming them.
/// [`config_from_cli`] adds the rest.
fn config_from_mef_flags(cli: &Cli) -> Result<Config, String> {
    if let Some(thinking) = cli.thinking_temperature.filter(|&t| t > 0.0) {
        return Err(format!(
            "--thinking-temperature {thinking} needs a model that names its reasoning tokens, \
             and a boot from MEF flags names none. Drop --thinking-temperature"
        ));
    }
    Ok(Config {
        // A spec boot loads no base executable: its --model is the fused spec
        // MEF.
        model_path: if cli.spec {
            String::new()
        } else {
            cli.model_mef_path.clone()
        },
        sampler_source: SamplerSource::resolve(
            Some(&cli.sampler_mef_path),
            cli.no_sampler,
            cli.spec,
        )
        .map_err(|e| e.to_string())?,
        max_batch_size: cli.max_batch_size,
        max_seq_len: cli.max_length,
        // Static per-row ceiling only: the windowed pool does not grow with
        // this, so the policy also caps chunks by the class's live free pages.
        ring_prefill_width: cli
            .max_batch_input_tokens
            .unwrap_or(UNSET_MAX_BATCH_INPUT_TOKENS),
        gpu_ordinal: cli.device,
        device_ordinals: cli.devices.clone(),
        ep_enabled: cli.ep,
        vision_mef_path: cli.vision_mef_path.clone(),
        ep_init_mef_path: cli.ep_init_mef.clone(),
        ep_idle_step: cli.ep_idle_step,
        enable_spec_decode_mixed_batches: cli.enable_spec_decode_mixed_batches,
        spec: resolve_spec(
            cli.spec,
            &cli.num_speculative_tokens,
            &cli.spec_algorithm,
            &cli.spec_model_path,
            cli.spec_mef_path(),
            false,
        ),
        sampler: flag_sampler(cli),
        adaptive_speculative_min_batch_size: cli.adaptive_speculative_min_batch_size,
        adaptive_speculative_cost_context_length: cli.adaptive_speculative_cost_context_length,
        synthetic_acceptance_length: cli.synthetic_acceptance_length,
        ..Config::default()
    })
}

/// The engine's default sampling for a boot from a compiled MEF: each sampling
/// flag set on the command line, else the built-in default.
fn flag_sampler(cli: &Cli) -> SamplerConfig {
    let default = SamplerConfig::default();
    SamplerConfig {
        repetition_penalty: 1.0,
        temperature: cli.temperature.unwrap_or(default.temperature),
        top_k: cli.top_k.unwrap_or(default.top_k),
        top_p: cli.top_p.unwrap_or(default.top_p),
        min_p: cli.min_p.unwrap_or(default.min_p),
        seed: cli.seed.unwrap_or_else(engine_core::config::entropy_seed),
        thinking_temperature: cli.thinking_temperature,
    }
}

/// Builds the engine config from `config`, the settings the graphs were built
/// for, and the runtime flags, with resolved capture, prefix, and spec
/// rollback. The caller fills the weights path and image embedding rows.
fn config_from_cli(
    cli: &Cli,
    mut config: Config,
    enable_graph_capture: bool,
    enable_prefix_caching: bool,
    spec_ring_rollback: bool,
) -> Config {
    config.spec.ring_rollback = spec_ring_rollback;
    Config {
        encoder_pulls_required: cli.encoder_pull_mode == EncoderPullMode::Required,
        device_memory_utilization: cli.device_memory_utilization,
        kv_jenga_max_padding_fraction: cli.kv_jenga_max_padding_fraction,
        hisparse_host_bytes: hisparse_host_bytes(cli),
        max_vision_cache_bytes: vision_cache_bytes(cli),
        device_vision_cache: cli.enable_device_vision_cache,
        vision_landing_bytes: gpu_landing_bytes(cli),
        vision_encoder_reserve_bytes: vision_reserve_bytes(cli),
        // Admission clamps an unset limit to the remaining context.
        default_max_new_tokens: cli.max_new_tokens.unwrap_or(usize::MAX),
        dp_prefill_max_hold_us: cli.dp_prefill_max_hold_us,
        dp_prefill_balance_threshold: dp_prefill_balance_threshold(cli),
        enable_dp_cross_replica_prefix_copy: dp_cross_replica_prefix_copy(cli),
        decode_priority_kv_pct: cli.decode_priority_kv_pct,
        max_pending_tier_lookups: cli.max_pending_tier_lookups,
        grammar_park_timeout_secs: cli.grammar_park_timeout_secs,
        grammar_cache_max_bytes: cli.grammar_cache_max_bytes,
        decode_stall_timeout_secs: cli.decode_stall_timeout_secs,
        max_queue_size: cli.max_queue_size,
        enable_graph_capture,
        enable_prefix_caching,
        per_input_staging: cli.per_input_staging,
        release_weight_pages: !cli.keep_weight_pages,
        enable_spec_decode_mixed_batches: cli.enable_spec_decode_mixed_batches,
        num_speculative_tokens_mixed_batch: cli.num_speculative_tokens_mixed_batch,
        num_speculative_tokens_per_batch_size: cli.num_speculative_tokens_per_batch_size.clone(),
        // Overlap is requested here; the executor decides actual capability from
        // whether the helper MEFs load. Spec-overlap engages when spec is also on.
        overlap_enabled: cli.overlap,
        overlap_defaulted: cli.overlap_defaulted,
        overlap_realize_inplace_mef_path: cli.overlap_realize_inplace_mef.clone(),
        overlap_update_cache_lengths_mef_path: cli.overlap_update_cache_lengths_mef.clone(),
        overlap_realize_drafts_mef_path: cli.overlap_realize_drafts_mef.clone(),
        overlap_realize_spec_tokens_mef_path: cli.overlap_realize_spec_tokens_mef.clone(),
        overlap_spec_realize_inplace_mef_path: cli.overlap_spec_realize_inplace_mef.clone(),
        overlap_spec_realize_mixed_inplace_mef_path: cli
            .overlap_spec_realize_mixed_inplace_mef
            .clone(),
        overlap_mixed_batches: cli.overlap_mixed_batches,
        ep_graph_capture_supported: cli
            .model_id
            .as_deref()
            .and_then(model_registry::params_for_id)
            .is_some_and(|model| {
                engine_core::config::ep_graph_capture_supported(
                    &model,
                    config.spec.enabled && config.spec.algorithm == SpecAlgorithm::Dspark,
                )
            }),
        ..config
    }
}

/// Sizes the EPLB expert-load tally from the export sidecar and declares it
/// on a base decoder. A counting graph takes its tallies whether or not
/// `--eplb` reads them back, so this runs before `--eplb` is resolved and
/// reads only the sidecar. A spec-only load runs no base decoder; its fused
/// graph's adapter checks the tally it declares.
fn bind_expert_load(cli: &Cli, config: &mut Config, model: &mut ModelParams) -> Result<(), String> {
    config.eplb_expert_load =
        engine_core::eplb::expert_load_from_sidecar(config.eplb_mef_path(), cli.eplb)
            .map_err(|e| format!("engine-cli: {e}"))?;
    if config.executable_load().loads_base() {
        model
            .bind_expert_load_tally(config.eplb_expert_load)
            .map_err(|e| format!("engine-cli: {e}"))?;
    }
    Ok(())
}

/// `--eplb` and `--eplb-config` as [`Config::eplb`].
fn eplb_from_cli(cli: &Cli) -> Result<Option<EplbConfig>, String> {
    match (cli.eplb, cli.eplb_config.as_deref()) {
        (false, None) => Ok(None),
        (false, Some(_)) => Err("--eplb-config requires --eplb".to_owned()),
        (true, None) => Ok(Some(engine_core::eplb::EplbConfig::default())),
        (true, Some(arg)) => EplbConfig::load(arg)
            .map(Some)
            .map_err(|e| format!("--eplb-config: {e}")),
    }
}

/// Write the whole dKV slice of the served [`Config`] from the parsed flags,
/// resolving the "unset" sentinels the endpoint and timeout carry. Apart from
/// `run`'s own call this is the only place the mapping exists, so a test can
/// hold argv against the config the engine is handed rather than against a
/// second reading of it.
fn apply_dkv_settings(cli: &Cli, config: &mut Config) {
    config.dkv_endpoint = (!cli.dkv_endpoint.is_empty()).then(|| cli.dkv_endpoint.clone());
    config.dkv_load_bounds = dkv_load_bounds_from_cli(cli);
    config.dkv_plan_ttl_ms = (cli.dkv_plan_ttl_ms > 0).then_some(cli.dkv_plan_ttl_ms);
    config.dkv_overlap_peer_lookups = cli.dkv_overlap_peer_lookups;
    config.dkv_offload_peer_loads = cli.dkv_offload_peer_loads;
    config.dkv_sequence_major_striping = cli.dkv_sequence_major_striping;
    config.dkv_recurrent_state = cli.dkv_recurrent_state;
}

/// The dKV load bounds the flags set, with a 0 timeout read as unset.
fn dkv_load_bounds_from_cli(cli: &Cli) -> engine_core::DkvLoadBounds {
    engine_core::DkvLoadBounds {
        timeout_ms: (cli.dkv_load_timeout_ms > 0).then_some(cli.dkv_load_timeout_ms),
        breaker_cooldown_ms: cli.dkv_load_breaker_cooldown_ms,
        breaker_failure_threshold: cli.dkv_load_breaker_failure_threshold,
    }
}

/// The dKV flags as the pipeline artifact boot serves them, with the same
/// "unset" sentinels [`apply_dkv_settings`] resolves; `None` without
/// `--dkv-endpoint`.
fn dkv_settings_from_cli(cli: &Cli) -> Option<engine_driver::DkvSettings> {
    (!cli.dkv_endpoint.is_empty()).then(|| engine_driver::DkvSettings {
        endpoint: cli.dkv_endpoint.clone(),
        load_bounds: dkv_load_bounds_from_cli(cli),
        plan_ttl_ms: (cli.dkv_plan_ttl_ms > 0).then_some(cli.dkv_plan_ttl_ms),
        overlap_peer_lookups: cli.dkv_overlap_peer_lookups,
        offload_peer_loads: cli.dkv_offload_peer_loads,
        sequence_major_striping: cli.dkv_sequence_major_striping,
        recurrent_state: cli.dkv_recurrent_state,
    })
}

/// The in-process host/disk tier the flags ask for, or `None` without
/// `--host-offload-max-gb`; both boots serve it. A GiB count rounds to whole
/// bytes before the tier rounds it down to whole huge blocks.
///
/// # Errors
/// A tier flag without `--host-offload-max-gb`, or tier flags that contradict
/// each other or the dKV tier.
fn host_tier_from_cli(cli: &Cli) -> Result<Option<engine_core::HostTierConfig>, String> {
    // dKV's disk tier is out of process; the flag would do nothing there.
    if cli.disk_offload_direct_io && !cli.dkv_endpoint.is_empty() {
        return Err(
            "--disk-offload-direct-io and --dkv-endpoint are mutually exclusive: direct \
             I/O applies to the in-process host tier's disk level, not to dKV"
                .to_owned(),
        );
    }
    let Some(host_gb) = cli.host_offload_max_gb else {
        let tuned = [
            ("--disk-offload-dir", cli.disk_offload_dir.is_some()),
            ("--disk-offload-max-gb", cli.disk_offload_max_gb.is_some()),
            ("--disk-offload-direct-io", cli.disk_offload_direct_io),
            ("--host-staging-mlock", cli.host_staging_mlock),
            ("--host-staging-alloc", cli.host_staging_alloc.is_some()),
            ("--num-h2d-onload-lanes", cli.num_h2d_onload_lanes.is_some()),
            ("--num-disk-workers", cli.num_disk_workers.is_some()),
        ];
        return match tuned.iter().find(|(_, set)| *set) {
            Some((flag, _)) => Err(format!(
                "{flag} belongs to the host tier: set --host-offload-max-gb to serve one"
            )),
            None => Ok(None),
        };
    };
    let to_bytes = |gb: f64| (gb * 1024.0 * 1024.0 * 1024.0).round() as usize;
    let tier = engine_core::HostTierConfig {
        host_bytes: to_bytes(host_gb),
        disk_dir: cli.disk_offload_dir.clone(),
        disk_max_bytes: cli.disk_offload_max_gb.map(to_bytes),
        disk_direct_io: cli.disk_offload_direct_io,
        staging_mlock: cli.host_staging_mlock,
        staging_alloc: cli.host_staging_alloc.unwrap_or_default(),
        onload_lanes: cli.num_h2d_onload_lanes.map(|n| n as usize),
        disk_workers: cli.num_disk_workers.map(|n| n as usize),
    };
    if tier.staging_mlock && tier.staging_alloc == engine_core::HostStagingAlloc::Driver {
        return Err(
            "--host-staging-mlock applies to --host-staging-alloc=registered; \
             driver-allocated staging is already owned by the driver"
                .to_owned(),
        );
    }
    if tier.disk_max_bytes == Some(0) {
        if tier.disk_workers.is_some() {
            return Err("--num-disk-workers sets the disk level's I/O threads, and \
                 --disk-offload-max-gb 0 turns the disk level off"
                .to_owned());
        }
        if tier.disk_direct_io {
            return Err(
                "--disk-offload-direct-io needs a disk level, and --disk-offload-max-gb 0 \
                 turns it off"
                    .to_owned(),
            );
        }
    }
    Ok(Some(tier))
}

/// The `--disagg-*` flags as the config both boots serve them under.
pub(crate) fn disagg_config_from_cli(cli: &Cli) -> engine_core::disagg::DisaggConfig {
    let ms = std::time::Duration::from_millis;
    engine_core::disagg::DisaggConfig {
        import_reuse: cli.disagg_import_reuse,
        pipeline: match (&cli.disagg_pipeline_manifest, cli.disagg_pipeline_artifact) {
            (Some(path), _) => Some(engine_core::disagg::PipelineImport::Manifest(path.clone())),
            (None, true) => Some(engine_core::disagg::PipelineImport::Artifact),
            (None, false) => None,
        },
        role: cli.disagg_role,
        default_lease: ms(cli.disagg_lease_ms),
        max_lease: ms(cli.disagg_max_lease_ms),
        renew_every: ms(cli.disagg_renew_every_ms),
        renew_for: ms(cli.disagg_renew_for_ms),
        post_margin: ms(cli.disagg_post_margin_ms),
        landing_margin: ms(cli.disagg_landing_margin_ms),
        read_deadline: ms(cli.disagg_read_deadline_ms),
        admission_wait: ms(cli.disagg_admission_wait_ms),
        import_shed: cli.disagg_import_shed,
        whole_prefill_budget_tokens: cli.disagg_whole_prefill_budget_tokens,
        quarantine: ms(cli.disagg_quarantine_ms),
        shutdown_drain: ms(cli.disagg_shutdown_drain_ms),
        output_reserve: cli.disagg_import_output_reserve,
        output_budget_tokens: cli.kv_output_budget_tokens,
        recompute_wait_max: ms(cli.kv_recompute_wait_max_ms),
        runtime_state_dir: cli.runtime_state_dir.clone(),
        overridden_output_reserve: None,
    }
}

/// Map the `--disagg-*` flags onto the config, with the role's defaults: no
/// graph capture on an export engine, whose prefill-only batches never replay
/// one.
fn apply_disagg_settings(cli: &Cli, config: &mut Config) {
    config.disagg = disagg_config_from_cli(cli);
    let Some(role) = cli.disagg_role else {
        return;
    };
    if role == engine_core::disagg::DisaggRole::Export {
        if config.enable_graph_capture && !cli.device_graph_capture {
            info!("engine-cli: an export engine runs no decode; device graph capture off");
            config.enable_graph_capture = false;
        }
        if cli.overlap && !cli.overlap_defaulted {
            info!(
                "engine-cli: an export engine never decodes, so --overlap overlaps its prefills \
                 alone; a spec engine does so only when its adapter takes context steps, and \
                 otherwise runs every step synchronously"
            );
        }
    }
}

/// Returns `--served-model-name` if non-empty, else `model_name` (the entry's
/// served id, else the real `--model-id`). An empty value is treated as unset
/// so the reported identity is never blank.
fn resolve_served_model_name(served: Option<&str>, model_name: &str) -> String {
    served
        .filter(|s| !s.is_empty())
        .map_or_else(|| model_name.to_string(), ToString::to_string)
}

#[cfg(not(feature = "dkv"))]
pub(crate) const ROLE_WITHOUT_TRANSPORT: &str = "--disagg-role was set but this binary was \
     built without the `dkv` feature, which carries the NIXL transport; rebuild with \
     `--features dkv`";

fn validate_runtime_guards(
    config: &Config,
    model_params: &ModelParams,
    sched_config: &DefaultSchedulingConfig,
) -> Result<(), String> {
    validate_runtime_guards_with_env(config, model_params, sched_config, &|key| {
        std::env::var(key).ok()
    })
}

/// [`validate_runtime_guards`] with the environment read through `env`, which
/// the unified cache's refusals consult (tests).
fn validate_runtime_guards_with_env(
    config: &Config,
    model_params: &ModelParams,
    sched_config: &DefaultSchedulingConfig,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    // A default build compiles out dKV bring-up entirely, so a configured
    // endpoint would silently run local-only. Reject it rather than accept a
    // tier this binary cannot provide.
    #[cfg(not(feature = "dkv"))]
    if config.dkv_endpoint.is_some() {
        return Err(
            "--dkv-endpoint was set but this binary was built without the `dkv` \
             feature; rebuild with `--features dkv` or omit the endpoint"
                .to_owned(),
        );
    }
    // The KV transport rides the `dkv` feature's NIXL stack.
    #[cfg(not(feature = "dkv"))]
    if config.disagg.role.is_some() {
        return Err(ROLE_WITHOUT_TRANSPORT.to_owned());
    }
    if config.disagg.role.is_some() && !config.enable_prefix_caching {
        return Err(
            "--disagg-role needs prefix caching: an import commits the KV it reads to \
             the prefix cache, and an export returns its pages there"
                .to_owned(),
        );
    }
    // The in-process host/disk tier keys on the prefix hash chain and shares
    // the cache with no other tier; the boot would fail later with the
    // driver's words, so the flags are refused here where the ask is named.
    if config.host_tier.is_some() && !config.enable_prefix_caching {
        return Err(
            "--host-offload-max-gb needs prefix caching: the tier keys on the prefix \
             hash chain"
                .to_owned(),
        );
    }
    if config.host_tier.is_some() && config.dkv_endpoint.is_some() {
        return Err(
            "--host-offload-max-gb and --dkv-endpoint are mutually exclusive: one tier \
             serves a cache"
                .to_owned(),
        );
    }
    // What the unified KV cache refuses beyond the checks below: a hand-off
    // of a hybrid model or over a pipeline (the handle carries the paged
    // leaves only), or out of a VMM arena (a GPU-to-GPU read needs one CUDA
    // allocation).
    engine_driver::unified_kv_refusal_with_env(config, model_params, env)?;
    if config.device_memory_utilization <= 0.0 || config.device_memory_utilization.is_nan() {
        return Err(
            "--device-memory-utilization must be positive: it is the one knob that sizes the KV \
             pool (a fraction of each device's total memory)"
                .to_owned(),
        );
    }
    // The config-and-registry checks `Engine::initialize` also runs, so a
    // refusal here exits cleanly instead of panicking mid-init.
    engine_driver::startup_validate(config, model_params)?;
    // Reject windowed prefill caps that cannot fit the ring buffer before initialization.
    if model_params
        .kv_cache_configs
        .iter()
        .any(|kv| kv.sliding_window().is_some())
    {
        if !sched_config.enable_chunked_prefill {
            return Err("windowed KV model requires chunked prefill".to_string());
        }
        let budget = sched_config.prefill_token_budget;
        if budget == 0 || budget > config.ring_prefill_width {
            return Err(format!(
                "windowed KV model needs --max-batch-input-tokens in 1..={} (got {budget}); \
                 a zero or larger budget would overrun the windowed ring",
                config.ring_prefill_width
            ));
        }
    }
    config
        .validate_spec_compatibility(
            model_params,
            SpecCompatibilityOptions {
                spec_overlap_support: engine_rt::spec_runtime::dflash_overlap_support(
                    config.spec_declared_backend(model_params),
                ),
                enable_chunked_prefill: sched_config.enable_chunked_prefill,
                enable_in_flight_batching: sched_config.enable_in_flight_batching,
            },
        )
        .map_err(|err| err.to_string())?;
    // Last, because a feature the checks above reject needs no artifacts.
    config
        .validate_artifact_paths()
        .map_err(|err| err.to_string())
}

/// Record what the engine will sample, and where those values came from.
///
/// A boot from flags alone keeps their greedy default whatever the checkpoint
/// publishes, so a run against a checkpoint that publishes `do_sample: true`
/// produces numbers nobody can compare to the published ones unless the log
/// says so.
fn log_sampling_provenance(config: &Config, model_params: &ModelParams) {
    let published = engine_core::load_published_sampling(&config.weights_path);
    if let Some(reason) = published.unavailable_reason() {
        // Carried into the record rather than folded into "absent": a boot
        // whose provenance could not be read must not log as comparable.
        warn!(
            reason,
            "engine-cli: the checkpoint's published sampling is unreadable",
        );
    }
    let record =
        engine_core::describe_sampling(&published, &config.sampler, &model_params.eos_token_ids);
    info!(
        temperature = config.sampler.temperature,
        top_k = config.sampler.top_k,
        top_p = config.sampler.top_p,
        min_p = config.sampler.min_p,
        thinking_temperature = ?config.sampler.thinking_temperature,
        repetition_penalty = config.sampler.repetition_penalty,
        initial_request_seed = config.sampler.seed,
        published_config = ?record.published_config,
        comparability = ?record.comparability(),
        "engine-cli: effective sampling",
    );
    for divergence in &record.divergences {
        warn!("engine-cli: sampling provenance: {divergence}");
    }
    let refuses_sampled =
        config.spec.enabled && !config.spec_capabilities(model_params).sampled_rows;
    if let Some(note) = engine_core::spec_sampling_note(refuses_sampled, &published) {
        warn!("engine-cli: {note}");
    }
}

/// Report whether speculation actually ran, once the run is over.
///
/// A spec boot can finish a run without committing one verify step, every
/// batch a K = 0 context step (no decode batch that qualifies), and still
/// report plausible numbers with no speculation in them. The counters exist;
/// nothing on the serving path was printing them.
fn log_spec_engagement(spec_enabled: bool, metrics: Option<engine_core::SpecMetricsSnapshot>) {
    if !spec_enabled {
        return;
    }
    let Some(m) = metrics else {
        warn!(
            "engine-cli: speculation was configured but the executor exposed no spec \
             counters, so nothing in this run can confirm it engaged",
        );
        return;
    };
    let engagement_rate = m.engagement_rate();
    if m.committed_batches == 0 {
        warn!(
            counters = ?m,
            engagement_rate,
            "engine-cli: speculation was configured but committed no speculative batch; \
             every number from this run is an unspeculated number",
        );
        return;
    }
    info!(
        engagement_rate,
        fallback_rate = m.fallback_rate(),
        avg_accepted_len = m.avg_accepted_len(),
        decode_batches = m.decode_batches,
        attempted_batches = m.attempted_batches,
        committed_batches = m.committed_batches,
        mixed_verify_batches = m.mixed_verify_batches,
        "engine-cli: speculation engagement",
    );
}

/// Resolves chunked prefill, which windowed KV models require and a spec-only
/// load defaults on.
///
/// Returns an error when a windowed model explicitly disables chunking.
fn resolve_chunked_prefill_for_model(
    model_params: &ModelParams,
    enabled: bool,
    explicitly_disabled: bool,
    spec_only: bool,
) -> Result<bool, String> {
    let windowed = model_params
        .kv_cache_configs
        .iter()
        .any(|kv| kv.sliding_window().is_some());
    // Indexer scratch graphs have a compiled prefill budget per step.
    let bounded_prefill = model_params.uses_indexer_scratch();
    if (windowed || bounded_prefill) && !enabled {
        if explicitly_disabled {
            let why = if windowed {
                "this model uses a windowed KV cache"
            } else {
                "this model's MEF is compiled for one prefill token budget per step"
            };
            return Err(format!(
                "{why}, which requires chunked prefill; remove --no-enable-chunked-prefill"
            ));
        }
        return Ok(true);
    }
    // A spec-only load prefills through the fused spec graph, whose transient
    // grows with the step's tokens. The memory ledger measures the widest
    // step and claims room for it, so chunking keeps that room at the prefill
    // budget rather than at a whole prompt.
    Ok(enabled || spec_only && !explicitly_disabled)
}

/// What `run()` resolves from the flags and the registry before it touches an
/// artifact.
struct Startup {
    config: Config,
    sched: DefaultSchedulingConfig,
    /// Chunked prefill as the flags asked, before any windowed-model auto-enable.
    raw_chunked_prefill: bool,
    /// Why a defaulted device graph capture was dropped, if it was.
    relaxed_capture: Option<&'static str>,
}

/// The one sequence from parsed flags to a validated [`Config`] and scheduler
/// config, shared by `run()` and the registry contract test so the test pins
/// the verdict `run()` reaches. `config` holds the settings the graphs were
/// built for ([`config_from_mef_flags`]), and `fill` fills what only `run()`
/// knows: the weights path and the image embedding rows.
fn resolve_startup(
    cli: &Cli,
    config: Config,
    model: &ModelParams,
    spec_ring_rollback: bool,
    fill: impl FnOnce(&mut Config),
) -> Result<Startup, String> {
    let (enable_graph_capture, enable_prefix_caching) = resolve_capture_and_prefix(cli, model);
    let mut config = config_from_cli(
        cli,
        config,
        enable_graph_capture,
        enable_prefix_caching,
        spec_ring_rollback,
    );
    fill(&mut config);
    config.eplb = eplb_from_cli(cli)?;
    apply_dkv_settings(cli, &mut config);
    config.host_tier = host_tier_from_cli(cli)?;
    apply_disagg_settings(cli, &mut config);
    if !config.overlap_defaulted {
        return finish_startup(cli, config, model);
    }
    // Plain-decode overlap chains a GPU sampler off the forward, which the
    // executor checks only once the weights are up.
    if !config.spec.enabled && config.sampler_source == SamplerSource::HostArgmax {
        info!("engine-cli: overlap scheduling is off by default with host argmax sampling");
        config.overlap_enabled = false;
        config.overlap_defaulted = false;
        return finish_startup(cli, config, model);
    }
    let synchronous = Config {
        overlap_enabled: false,
        overlap_defaulted: false,
        ..config.clone()
    };
    match finish_startup(cli, config, model) {
        // Some EP entries capture decode only without overlap, and a default
        // must not cost a boot its graph capture.
        Ok(overlapped)
            if !overlapped.config.enable_graph_capture && synchronous.enable_graph_capture =>
        {
            match finish_startup(cli, synchronous, model) {
                Ok(startup) if startup.config.enable_graph_capture => {
                    info!(
                        "engine-cli: overlap scheduling is off by default where it would turn \
                         off device graph capture; --overlap turns it on"
                    );
                    Ok(startup)
                }
                _ => {
                    info!(
                        "engine-cli: overlap scheduling is on by default; --no-overlap turns it off"
                    );
                    Ok(overlapped)
                }
            }
        }
        Ok(startup) => {
            info!("engine-cli: overlap scheduling is on by default; --no-overlap turns it off");
            Ok(startup)
        }
        // Whatever refused the defaulted overlap, the same boot without it is
        // the engine's answer; its own refusal, if any, is the one to report.
        Err(why) => {
            let startup = finish_startup(cli, synchronous, model)?;
            warn!(
                %why,
                "engine-cli: overlap scheduling is on by default but this boot cannot run it; \
                 every step runs synchronously"
            );
            Ok(startup)
        }
    }
}

/// [`resolve_startup`] from the point where every flag is applied: settles
/// capture and the overlap helpers, then validates.
fn finish_startup(cli: &Cli, mut config: Config, model: &ModelParams) -> Result<Startup, String> {
    let relaxed_capture = config.relax_default_graph_capture(model, cli.device_graph_capture);
    // After capture is settled: which helpers a boot loads depends on it.
    overlap_helpers::fill(&mut config, Path::new(&cli.model_mef_path), model);
    engine_rt::overlap_executor::drop_foreign_auto_feed(&mut config, model);
    // A defaulted capture steps aside above; one asked for by name is an
    // error, since the boot would fail later with an unrelated message. EP and
    // spec have validators of their own for the same blockers.
    if cli.device_graph_capture
        && !config.ep_enabled
        && !config.spec.enabled
        && let Some(reason) = config.graph_capture_blocker(model)
    {
        return Err(format!(
            "--device-graph-capture is unsupported for {}: {reason}. \
             Serve with --no-device-graph-capture.",
            model.name
        ));
    }
    config
        .validate_eplb_compatibility(model)
        .map_err(|e| e.to_string())?;
    let (mut sched, raw_chunked_prefill) = build_sched_config(cli, &config, model)?;
    resolve_dp_prefill_defaults(cli, &mut config, &mut sched, model);
    validate_runtime_guards(&config, model, &sched).map_err(|err| {
        overlap_helpers::explain_missing(err, &config, Path::new(&cli.model_mef_path))
    })?;
    Ok(Startup {
        config,
        sched,
        raw_chunked_prefill,
        relaxed_capture,
    })
}

/// The data-parallel defaults: every step mixes where a step can (no
/// speculation, or mixed verify), and the prefill hold's ceiling is the
/// flag's, off unless set.
fn resolve_dp_prefill_defaults(
    cli: &Cli,
    config: &mut Config,
    sched: &mut DefaultSchedulingConfig,
    model: &ModelParams,
) {
    let can_mix = !config.spec.enabled || config.mixed_verify_in_effect(model);
    let dp = model.data_parallel_degree() > 1;
    // As on the artifact boot, every data-parallel step mixes where a step
    // can, without `--enable-in-flight-batching`.
    if dp && can_mix && !cli.no_enable_in_flight_batching {
        sched.enable_in_flight_batching = true;
    }
    config.dp_prefill_max_hold_us = cli.dp_prefill_max_hold_us;
    config.dp_prefill_balance_threshold = dp_prefill_balance_threshold(cli);
}

/// `--dp-prefill-balance-threshold`, or its default when unset.
fn dp_prefill_balance_threshold(cli: &Cli) -> f64 {
    cli.dp_prefill_balance_threshold
        .unwrap_or(engine_core::config::DEFAULT_DP_PREFILL_BALANCE_THRESHOLD)
}

/// Whether `--enable-dp-cross-replica-prefix-copy` is in effect: of it and
/// `--no-enable-dp-cross-replica-prefix-copy`, the last one passed wins.
fn dp_cross_replica_prefix_copy(cli: &Cli) -> bool {
    cli.enable_dp_cross_replica_prefix_copy && !cli.no_enable_dp_cross_replica_prefix_copy
}

/// Mixed verify needs mixed batches, so where it is in effect it implies
/// in-flight batching.
fn in_flight_batching_requested(cli: &Cli, mixed_verify: bool) -> bool {
    (cli.enable_in_flight_batching || mixed_verify) && !cli.no_enable_in_flight_batching
}

/// Build the `DefaultSchedulingConfig` `main()` hands to
/// `DefaultSchedulingPolicy::new()` -- the whole CLI-to-scheduler wiring for
/// every scheduling flag. Extracted so a
/// test can exercise the REAL wiring (`Cli::parse_from` -> this function ->
/// `DefaultSchedulingPolicy::new` -> a real `Scheduler`) instead of only ever
/// constructing `DefaultSchedulingConfig` by hand, which proves the scheduler
/// logic works but not that a CLI flag actually produces the config it needs.
///
/// Returns the config plus whether chunked prefill was already on before any
/// windowed-model auto-enable, purely for the caller's own log line.
fn build_sched_config(
    cli: &Cli,
    config: &Config,
    model_params: &ModelParams,
) -> Result<(DefaultSchedulingConfig, bool), String> {
    let mixed_verify = config.mixed_verify_in_effect(model_params);
    let enable_in_flight_batching = in_flight_batching_requested(cli, mixed_verify);
    if cli.enable_spec_decode_mixed_batches && !(mixed_verify && enable_in_flight_batching) {
        warn!(
            model = %model_params.name,
            spec = config.spec.enabled,
            in_flight = enable_in_flight_batching,
            "engine-cli: --enable-spec-decode-mixed-batches has no effect: mixed verify \
             needs --spec, a model whose registry entry lists the selected --spec-algorithm, \
             and in-flight batching"
        );
    }
    if cli.num_speculative_tokens_mixed_batch.is_some() && !mixed_verify {
        warn!(
            "engine-cli: --num-speculative-tokens-mixed-batch has no effect without \
             mixed verify"
        );
    }
    // Windowed KV requires chunking; other models retain the safer CLI default.
    let raw_chunked_prefill = cli.enable_chunked_prefill && !cli.no_enable_chunked_prefill;
    let enable_chunked_prefill = resolve_chunked_prefill_for_model(
        model_params,
        raw_chunked_prefill,
        cli.no_enable_chunked_prefill,
        config.executable_load() == engine_core::config::ExecutableLoad::SpecOnly,
    )?;
    warn_inert_shortest_first(cli, enable_chunked_prefill);
    // The per-row prefill cap bounds a windowed ring; non-windowed models have no
    // ring, so their rows stay uncapped (`usize::MAX` → the policy's unbounded
    // `ring_cap`).
    let windowed = model_params
        .kv_cache_configs
        .iter()
        .any(|kv| kv.sliding_window().is_some());
    let prefill_token_budget = config.ring_prefill_width;
    let sched_config = DefaultSchedulingConfig {
        ring_prefill_width: if windowed {
            config.ring_prefill_width
        } else {
            usize::MAX
        },
        prefill_token_budget,
        ..scheduling_flags(cli, enable_in_flight_batching, enable_chunked_prefill)
    };
    Ok((sched_config, raw_chunked_prefill))
}

/// The prefill strategy `--scheduling-strategy` asks for.
fn prefill_strategy(cli: &Cli) -> PrefillStrategy {
    match cli.scheduling_strategy {
        SchedulingStrategy::Fcfs => PrefillStrategy::Fcfs,
        SchedulingStrategy::Sjf => PrefillStrategy::Sjf,
    }
}

/// Warns that `--scheduling-strategy sjf` changes nothing on a boot that
/// prefills whole prompts, as both boots do.
fn warn_inert_shortest_first(cli: &Cli, enable_chunked_prefill: bool) {
    if prefill_strategy(cli) == PrefillStrategy::Sjf && !enable_chunked_prefill {
        warn!("engine-cli: --scheduling-strategy sjf has no effect: it needs chunked prefill");
    }
}

/// The scheduling policy's settings the flags set, over its defaults.
fn scheduling_flags(
    cli: &Cli,
    enable_in_flight_batching: bool,
    enable_chunked_prefill: bool,
) -> DefaultSchedulingConfig {
    DefaultSchedulingConfig {
        enable_in_flight_batching,
        enable_chunked_prefill,
        prefill_strategy: prefill_strategy(cli),
        prefill_head_share: cli.sjf_prefill_head_share,
        decode_priority_kv_pct: cli.decode_priority_kv_pct,
        max_pending_tier_lookups: cli.max_pending_tier_lookups,
        ..DefaultSchedulingConfig::default()
    }
}

/// Default floor of the derived inject capacity: headroom to claim several
/// media-dense requests' vision rows into one step (multi-request overflow
/// only defers to the next tick), ~168 MiB/device at gemma4-31B geometry.
const MAX_IMAGE_EMBEDDING_ROWS_FLOOR: usize = 16_384;

/// Hard ceiling on the row capacity: 16Mi rows is ~176 GiB per device at
/// gemma4-31B geometry, far past any bootable configuration, and it keeps the
/// downstream byte sizing (`rows * (hidden * 2 + 4)`) and the i64 tensor-shape
/// cast clear of overflow for any hidden size.
const MAX_IMAGE_EMBEDDING_ROWS_CAP: usize = 1 << 24;

/// Resolves inject capacity from the hard chunk budget when one exists.
/// Unchunked or unlimited prefill retains the legacy capacity, since its
/// token budget does not bound the size of an admitted request.
fn resolve_max_image_embedding_rows(
    configured: Option<usize>,
    max_batch_input_tokens: usize,
    enable_chunked_prefill: bool,
    max_item_rows: Option<usize>,
) -> Result<usize, String> {
    let capacity_error = || {
        format!(
            "--max-batch-input-tokens {max_batch_input_tokens} and this prefill mode \
         need a vision inject buffer above the {MAX_IMAGE_EMBEDDING_ROWS_CAP}-row \
         hard cap; lower --max-batch-input-tokens"
        )
    };
    let minimum = if enable_chunked_prefill && max_batch_input_tokens > 0 {
        max_batch_input_tokens
    } else {
        let max_item_rows = max_item_rows.ok_or_else(|| {
            "the media profile declares no per-item row ceiling; bounded \
             chunked prefill is required to size the vision inject buffer"
                .to_owned()
        })?;
        max_item_rows
            .checked_mul(2)
            .and_then(|rows| rows.checked_add(max_batch_input_tokens))
            .ok_or_else(capacity_error)?
    };
    if minimum > MAX_IMAGE_EMBEDDING_ROWS_CAP {
        return Err(capacity_error());
    }
    match configured {
        None => Ok(minimum.max(MAX_IMAGE_EMBEDDING_ROWS_FLOOR)),
        Some(rows) if rows > MAX_IMAGE_EMBEDDING_ROWS_CAP => Err(format!(
            "--max-image-embedding-rows {rows} is above the hard cap \
             {MAX_IMAGE_EMBEDDING_ROWS_CAP}: the inject buffer's byte size \
             would overflow downstream sizing arithmetic"
        )),
        Some(rows) if rows >= minimum => Ok(rows),
        Some(rows) => Err(format!(
            "--max-image-embedding-rows {rows} is below the minimum \
             {minimum} for the configured prefill mode. Raise the value or \
             enable bounded chunked prefill with a smaller --max-batch-input-tokens"
        )),
    }
}

/// Shed readiness, then signal graceful shutdown, with no await point between
/// the two. The readiness change reaches `Watch` streams opened before the
/// drain; `drain_tx` stops the accept loop. `InferenceServer` repeats the
/// `set_draining` once `drain_tx` reaches it, which then changes nothing.
/// Lame-duck delay, where wanted, is a `preStop` sleep, which runs before
/// SIGTERM and so before this call.
async fn begin_drain(health: &HealthHandle, drain_tx: &tokio::sync::watch::Sender<bool>) {
    health.set_draining().await;
    let _ = drain_tx.send(true);
}

// ---------------------------------------------------------------------------
// Entry-point
// ---------------------------------------------------------------------------

mod artifact;
mod config_file;
mod config_origin;
mod pipeline_args;
mod pipeline_main;
#[cfg(test)]
mod registry_contract;

#[must_use]
pub fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("pipeline") {
        return pipeline_main::main(args[1..].to_vec(), &[]);
    }
    // `--pipeline-manifest` lets a launcher that can only run `engine-cli`
    // with the regular flag set (the mammoth operator) start the PP2 server.
    match pipeline_args::translate(&args) {
        Ok(Some(launch)) => return pipeline_main::main(launch.args, &launch.ignored),
        Ok(None) => {}
        Err(error) => {
            eprintln!("{error}");
            return std::process::ExitCode::from(2);
        }
    }
    // Set host-JIT Mojo lib paths before building the async runtime: mutating
    // process-global env after worker threads or telemetry exporters exist races
    // env readers on Unix, so this must precede all thread creation.
    engine_rt::ensure_mojo_jit_lib_paths();

    // Mirror the former `#[tokio::main]` (multi-threaded runtime, all drivers).
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime")
        .block_on(run())
}

/// An engine booted from `engine-cli` flags, with its run loop started.
pub struct BootedEngine {
    engine: Arc<Engine>,
    /// What a request that sets no `max_new_tokens` gets.
    default_max_new_tokens: usize,
    /// The disaggregation settings the admin service reports.
    disagg: engine_core::disagg::DisaggConfig,
    /// Whether speculative decoding serves the forwards.
    spec: bool,
    model_id: String,
    served_model_name: String,
    addr: std::net::SocketAddr,
    media_preprocessor: Option<Arc<MediaPreprocessor>>,
    /// The artifact's `vision_config.json` and its hex sha256, when media
    /// is laid out by it.
    vision_config: Option<(Vec<u8>, String)>,
    sampler_applies_masks: bool,
    grammar_backend_loaded: bool,
    vocab_fingerprint: Option<Vec<u8>>,
}

impl BootedEngine {
    #[must_use]
    pub fn handle(&self) -> Arc<dyn EngineHandle> {
        self.engine.clone()
    }

    /// The booted engine itself, for an in-process driver that calls
    /// `Engine`'s own methods rather than the `EngineHandle` trait's.
    #[must_use]
    pub fn engine(&self) -> Arc<Engine> {
        self.engine.clone()
    }

    /// Whether the engine enforces a request's grammar: a grammar backend
    /// built from the tokenizer, and a sampler that applies its token masks.
    /// Without both, a grammar request fails on its stream rather than at
    /// submission.
    #[must_use]
    pub fn supports_grammar(&self) -> bool {
        self.grammar_backend_loaded && self.sampler_applies_masks
    }

    /// What readies a request's media, when the engine serves images.
    #[must_use]
    pub fn media_preprocessor(&self) -> Option<Arc<MediaPreprocessor>> {
        self.media_preprocessor.clone()
    }

    /// Takes the engine, for a driver that owns it outright: the benchmark
    /// harness runs the loop itself, which needs `&mut Engine`.
    #[must_use]
    pub fn into_engine(self) -> Engine {
        Arc::into_inner(self.engine).expect("boot_engine's engine is held only by the BootedEngine")
    }
}

enum Booted {
    Engine(Box<BootedEngine>),
    Diffusion(PathBuf),
}

/// Boots the engine in process from `engine-cli` flags (without the program
/// name) exactly as the binary does, without serving gRPC.
///
/// Call it inside a multi-threaded tokio runtime, at most once per process,
/// after `engine_rt::ensure_mojo_jit_lib_paths()`.
///
/// # Errors
///
/// Returns the message `engine-cli` would log before exiting.
pub async fn boot_engine<I, T>(flags: I) -> Result<BootedEngine, String>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString>,
{
    let argv = std::iter::once(std::ffi::OsString::from("engine-cli"))
        .chain(flags.into_iter().map(Into::into));
    let expanded = config_file::expand_config(&Cli::command(), argv)?;
    let origins = ConfigOrigins::new(Cli::command(), &expanded);
    let matches = Cli::command()
        .try_get_matches_from(&expanded.argv)
        .map_err(|e| origins.annotate(None, &format!("engine-cli: {e}")))?;
    let cli = Cli::from_arg_matches(&matches)
        .map_err(|e| origins.annotate(Some(&matches), &format!("engine-cli: {e}")))?;
    let cli = with_overlap_default(cli);
    let booted = Box::pin(boot(&cli, &matches))
        .await
        .map_err(|e| origins.annotate(Some(&matches), &e))?;
    match booted {
        Booted::Engine(booted) => Ok(*booted),
        Booted::Diffusion(dir) => Err(format!(
            "engine-cli: {} is a diffusion bundle, which boot_engine does not serve",
            dir.display()
        )),
    }
}

/// `flags` are the matches `cli` was parsed from: a pipeline artifact refuses a
/// flag only when it was passed, which a value alone cannot tell from its
/// default.
async fn boot(cli: &Cli, flags: &ArgMatches) -> Result<Booted, String> {
    if let Some(t) = cli.dp_prefill_balance_threshold
        && !(0.0..=1.0).contains(&t)
    {
        return Err(format!(
            "engine-cli: --dp-prefill-balance-threshold {t} is outside [0, 1]"
        ));
    }
    // --model names the served artifact; the artifact itself decides the
    // boot path (a bundle manifest, a pipeline artifact, or a compiled MEF),
    // not a mode flag. With --spec it is the fused spec MEF.
    if !cli.model_mef_path.is_empty() {
        match detect_model_artifact(Path::new(&cli.model_mef_path)) {
            Ok(ModelArtifact::DiffusionBundle(bundle_dir)) => {
                refuse_artifact_only_flags(cli)?;
                return Ok(Booted::Diffusion(bundle_dir));
            }
            Ok(ModelArtifact::Pipeline(artifact_dir)) => {
                let artifact = PipelineArtifact::load(&artifact_dir)
                    .map_err(|e| format!("engine-cli: {e}"))?;
                return Box::pin(artifact::boot(cli, flags, &artifact)).await;
            }
            Ok(ModelArtifact::TokenMef) => {}
            Err(e) => {
                return Err(format!("engine-cli: {e}"));
            }
        }
    }
    refuse_artifact_only_flags(cli)?;
    // Token boot: --model-id / --weights-path carry no clap `required` so a
    // bundle boot can omit them; enforce them here, fail-loud by name.
    let Some(model_id) = cli.model_id.clone() else {
        return Err("engine-cli: --model-id is required for token serving".to_string());
    };
    let Some(weights_path) = cli.weights_path.clone() else {
        return Err("engine-cli: --weights-path is required for token serving".to_string());
    };
    if cli.spec && !cli.sampler_mef_path.is_empty() {
        return Err(
            "engine-cli: --spec serves every forward from the fused spec MEF --model \
             names, so nothing would load --sampler; drop it"
                .to_string(),
        );
    }
    // The graphs, and the sizing and device settings they were built for, come
    // from the flags naming a compiled MEF. Everything below reads them from
    // `config`, never from those flags.
    let config = config_from_mef_flags(cli).map_err(|e| format!("engine-cli: {e}"))?;

    let addr = start_telemetry(cli, &model_id).await?;

    // ---- Model params from registry ----------------------------------------
    let Some(mut model_params) = model_registry::params_for_id(&model_id) else {
        return Err(format!("engine-cli: unrecognised model-id '{model_id}'"));
    };
    // Client-facing name surfaced by GetModelInfo: an entry for one build of
    // a checkpoint is served under the checkpoint's id by default. The real
    // --model-id still drives registry/params resolution and telemetry.
    let served_model_name = resolve_served_model_name(
        cli.served_model_name.as_deref(),
        model_params.served_model_id.unwrap_or(&model_id),
    );

    // Both are on unless refused: eager decode costs a launch per step, and a
    // cold prefix cache re-prefills every shared prompt. Resolved after the
    // registry lookup because a pooled model refuses both.
    let (enable_graph_capture, enable_prefix_caching) =
        resolve_capture_and_prefix(cli, &model_params);

    // Give the profile digest this process's identity, so
    // `/debug/profile/{digest,doctor}` describe the real configuration rather
    // than defaults.
    // A config this refuses is refused again, by name, before anything loads.
    let chunked_prefill = resolve_chunked_prefill_for_model(
        &model_params,
        cli.enable_chunked_prefill && !cli.no_enable_chunked_prefill,
        cli.no_enable_chunked_prefill,
        config.spec.enabled,
    )
    .unwrap_or(false);
    // Published once startup settles overlap, which a defaulted request can
    // drop.
    let mut run_info = digest_run_info(
        cli,
        &config,
        &model_params,
        enable_graph_capture,
        enable_prefix_caching,
        chunked_prefill,
    );

    // Under spec decode the fused MEF declares the drafter's own KV group
    // beyond the base graph's; append it before the dtype override so
    // --kv-cache-dtype covers it too — unless the group pins its dtype
    // (a drafter that exports its own storage dtype must not be rewritten).
    let spec_algorithm = config.spec.algorithm;
    let mut has_draft_groups = false;
    let draft_groups = config
        .spec
        .enabled
        .then(|| model_registry::spec_draft_kv_groups(&model_id, spec_algorithm))
        .filter(|groups| !groups.is_empty());
    if let Some(drafts) = draft_groups {
        has_draft_groups = true;
        model_params.kv_cache_configs.extend(drafts);
    }
    if let Some(page_size) = cli.kv_cache_page_size {
        model_params.page_size = page_size as usize;
    }
    if let Some(name) = cli.kv_cache_dtype.as_deref()
        && let Err(e) = model_params.apply_kv_cache_format(name)
    {
        return Err(format!("--kv-cache-dtype {name}: {e}"));
    }
    // Packed NVFP4 inserts scales groups ahead of the drafter's groups and
    // after them, so the first draft group is only known once the format is
    // applied.
    let spec_draft_group_idx = has_draft_groups.then(|| {
        model_params.kv_cache_configs.len()
            - engine_core::model_registry::spec_draft_group_count(&model_params, spec_algorithm)
    });
    if let Some(name) = cli.state_pool_dtype.as_deref() {
        let dtype = match name {
            "bfloat16" => engine_core::Dtype::Bfloat16,
            "float32" => engine_core::Dtype::Float32,
            other => unreachable!("clap value_parser restricts --state-pool-dtype, got {other}"),
        };
        if let Err(e) = model_params.apply_state_pool_dtype_override(dtype) {
            return Err(format!("engine-cli: {e}"));
        }
    }

    // Resolved again (cheaply) here rather than threaded in from
    // `build_sched_config`'s later call: that needs a built `Config`, which
    // doesn't exist yet this early, and the alternative to checking before
    // anything loads is a crash deep in the runtime.
    let raw_chunked_prefill = cli.enable_chunked_prefill && !cli.no_enable_chunked_prefill;
    let enable_chunked_prefill_for_check = match resolve_chunked_prefill_for_model(
        &model_params,
        raw_chunked_prefill,
        cli.no_enable_chunked_prefill,
        config.spec.enabled,
    ) {
        Ok(v) => v,
        Err(e) => {
            return Err(format!("engine-cli: {e}"));
        }
    };
    // An unset flag uses the binary default, which is also what the config
    // resolves the chunk to.
    let routed_expert_budget = engine_core::config::RoutedExpertRowBudget {
        enable_chunked_prefill: enable_chunked_prefill_for_check,
        max_batch_input_tokens: config.ring_prefill_width,
        spec_enabled: config.spec.enabled,
        num_speculative_tokens: config.spec.k,
        per_row_verify: config.per_row_verify_in_effect(),
    };
    // How media is laid out and where its runs go in the prompt: the
    // registry's profile, keyed by name.
    let vision_layout = model_params
        .vision
        .map(|vision| {
            multimodal::profile(vision.profile)
                .map(|profile| (vision.tokens, profile, vision.profile.to_owned()))
                .ok_or_else(|| {
                    format!(
                        "engine-cli: unknown multimodal profile {:?}",
                        vision.profile
                    )
                })
        })
        .transpose()?;

    let mut config = config;
    bind_expert_load(cli, &mut config, &mut model_params)?;

    // Check the fused spec MEF: the algorithm, K, block size and draft KV
    // dtype it was exported with are unrecoverable from the MEF, and a
    // mismatch on any of them is silently wrong output rather than a crash.
    let mut spec_ring_rollback = false;
    if config.spec.enabled {
        let draft_kv_dtype = spec_draft_group_idx
            .and_then(|i| model_params.kv_cache_configs[i].kv_cache_format_name());
        let sidecar = engine_core::config::check_spec_mef_sidecar_for_model(
            &model_id,
            &config.spec.spec_mef_path,
            spec_algorithm,
            config.spec.k,
            draft_kv_dtype,
        );
        match sidecar {
            Err(e) => {
                return Err(format!("engine-cli: {e}"));
            }
            // Which state-tail layout the fused graph binds, read from the
            // hash-verified sidecar: the engine sizes and wires for the ring
            // from this, so KV gives up the ring's footprint and the adapter
            // refuses any MEF whose declared inputs do not match.
            Ok(ring) => {
                spec_ring_rollback = ring;
                // The export sizes its ring to the verify window, so the
                // registry's one geometry follows K: `DFlash2` runs at K = 7
                // (ring_len 8) where MTP runs at K = 3 (ring_len 4).
                if ring && let Some(pool) = model_params.state_pool.as_mut() {
                    pool.ring = pool
                        .ring
                        .map(|r| r.fit_to_window(config.spec.k + 1))
                        .transpose()
                        .map_err(|e| format!("engine-cli: {e}"))?;
                }
            }
        }
        let mixed = config.mixed_verify_in_effect(&model_params);
        engine_core::config::check_mixed_verify_spec_mef(
            &model_params,
            spec_algorithm,
            mixed && in_flight_batching_requested(cli, mixed),
            &config.spec.spec_mef_path,
        )
        .map_err(|e| format!("engine-cli: {e}"))?;
    }

    // ---- Media ingestion pipeline (vision phase 1) ---------------------------
    // Built when there is a vision MEF (the single vision switch: MEF,
    // ingestion pipeline, and the supports_multimodal capability all key off
    // it).
    // Constructed before engine startup so a bad flag/config fails fast; the
    // vision MEF itself loads fail-fast inside Engine::initialize.
    if let Some(refusal) = encoder_pull_mode_refusal(cli, &config.vision_mef_path) {
        return Err(format!("engine-cli: {refusal}"));
    }
    let media_preprocessor = if config.vision_mef_path.is_empty() {
        None
    } else {
        let Some((vision_tokens, layout, layout_key)) = vision_layout else {
            return Err(format!(
                "engine-cli: a vision MEF requires a vision-capable model; '{model_id}' has no \
                 vision metadata"
            ));
        };
        // processor_config.json lives in the checkpoint directory; --weights
        // may point at the directory itself or a file inside it.
        let weights_dir =
            engine_core::vision_compat::checkpoint_dir(std::path::Path::new(&weights_path));
        match MediaPreprocessor::for_family(
            weights_dir,
            layout,
            vision_tokens,
            model_params.vision_family,
        ) {
            Ok(mp) => {
                if cli.encoder_pull_timeout_ms != 0 {
                    let compat = engine_core::vision_compat::vision_compat_digest(
                        &layout_key,
                        model_params.hidden_size,
                        &config.vision_mef_path,
                        None,
                        weights_dir,
                    )
                    .map_err(|e| {
                        format!("engine-cli: cannot compute the vision compat digest: {e}")
                    })?;
                    engine_telemetry::metrics::record_media_encoder_compat(&compat);
                    let Ok(hidden) = u32::try_from(model_params.hidden_size) else {
                        return Err(format!(
                            "engine-cli: hidden size {} does not fit u32",
                            model_params.hidden_size
                        ));
                    };
                    engine_telemetry::metrics::record_media_encoder_pulls_required(
                        cli.encoder_pull_mode == EncoderPullMode::Required,
                    );
                    Some(Arc::new(
                        mp.with_encoder_pulls(
                            hidden,
                            std::time::Duration::from_millis(cli.encoder_pull_timeout_ms),
                            compat,
                            cli.encoder_pull_concurrency,
                            cli.encoder_pull_stripes,
                            cli.encoder_pull_rdma_landing_bytes,
                        )
                        .with_encoder_handles(cli.encoder_handles.unwrap_or(true))
                        .with_pull_mode(cli.encoder_pull_mode.into()),
                    ))
                } else {
                    if cli.encoder_handles == Some(true) {
                        warn!(
                            "engine-cli: --encoder-handles has no effect: encoder pulls are off \
                             (--encoder-pull-timeout-ms 0)"
                        );
                    }
                    Some(Arc::new(mp))
                }
            }
            Err(e) => {
                return Err(format!(
                    "engine-cli: failed to build the media preprocessor: {e}"
                ));
            }
        }
    };

    // ---- Build Config -------------------------------------------------------
    // Bound capacity by the active chunk only when the scheduler enforces a
    // hard token budget; otherwise preserve the existing unchunked capacity.
    // Text-only engines allocate no inject buffers.
    let max_image_embedding_rows = match &media_preprocessor {
        None => 0,
        Some(mp) => {
            match resolve_max_image_embedding_rows(
                cli.max_image_embedding_rows,
                config.ring_prefill_width,
                enable_chunked_prefill_for_check,
                mp.max_item_rows().map(|rows| rows as usize),
            ) {
                Ok(rows) => {
                    info!(
                        max_image_embedding_rows = rows,
                        // [rows, hidden] bf16 embeddings + [rows] i32 scatter
                        // indices; KvPoolPlan charges the same figure against
                        // the KV budget.
                        inject_bytes_per_device = rows * (model_params.hidden_size * 2 + 4),
                        "engine-cli: vision inject buffer capacity"
                    );
                    rows
                }
                Err(e) => {
                    return Err(format!("engine-cli: {e}"));
                }
            }
        }
    };

    let startup = match resolve_startup(cli, config, &model_params, spec_ring_rollback, |config| {
        config.weights_path.clone_from(&weights_path);
        config.max_image_embedding_rows = max_image_embedding_rows;
    }) {
        Ok(startup) => startup,
        Err(err) => {
            return Err(format!("engine-cli: {err}"));
        }
    };
    let Startup {
        config,
        sched: sched_config,
        raw_chunked_prefill,
        relaxed_capture,
    } = startup;
    run_info.flags.overlap = config.overlap_enabled;
    engine_telemetry::digest::set_run_info(run_info);

    let shapes = if config.executable_load().loads_base() {
        engine_core::config::check_mef_runtime_shapes_for_model(
            &config.model_path,
            config.max_batch_size,
            config.max_seq_len,
            &model_params,
            config.effective_device_ordinals().len(),
            cli.kv_cache_dtype.as_deref(),
            cli.state_pool_dtype.as_deref(),
            &routed_expert_budget,
        )
    } else {
        engine_core::config::check_spec_mef_runtime_shapes_for_model(
            &config.spec.spec_mef_path,
            config.max_batch_size,
            config.max_seq_len,
            &model_params,
            cli.devices.len().max(1),
            cli.kv_cache_dtype.as_deref(),
            cli.state_pool_dtype.as_deref(),
            &routed_expert_budget,
        )
    };
    if let Err(e) = shapes {
        return Err(format!("engine-cli: {e}"));
    }
    if let Some(reason) = relaxed_capture {
        if cli.device_graph_capture {
            // Asked for by name and dropped anyway, so say so at warn: the
            // operator set a flag that is not in effect, and on such a model
            // keeping spec is the faster arm.
            warn!(
                "engine-cli: --device-graph-capture dropped: {reason} cannot capture; \
                 serving with speculative decoding instead"
            );
        } else {
            info!("engine-cli: device graph capture disabled: {reason} cannot capture");
        }
    }
    if sched_config.enable_chunked_prefill && !raw_chunked_prefill {
        info!(
            "engine-cli: chunked prefill auto-enabled for '{}' (a windowed KV cache, a \
             compiled per-step prefill budget, or a spec-only load requires it)",
            model_id
        );
    }
    if let Some(widths) = &config.spec.adaptive_widths {
        info!(
            widths = ?widths,
            k = config.spec.k,
            min_batch_size = config.adaptive_speculative_min_batch_size,
            cost_context_length = config.adaptive_cost_context_length(),
            "engine-cli: adaptive verify width is on"
        );
    }
    log_sampling_provenance(&config, &model_params);

    // ---- Engine lifecycle --------------------------------------------------
    let mut engine = Engine::new(config.clone(), model_params);
    // The memory ledger measures the encoder in warmup steps filled with the
    // largest image (and, for a per-clip video family, the largest clip) this
    // pipeline lays out, instead of claiming the family's fixed reserve. An
    // encoder-only engine's tower never launches.
    if let Some(media) = media_preprocessor
        .as_ref()
        .filter(|_| cli.encoder_pull_mode != EncoderPullMode::Required)
    {
        let unmeasured = "so the vision encoder is not measured and its fixed reserve is held";
        match media.warmup_image() {
            Ok(Some(image)) => {
                info!(
                    rows = image.num_tokens,
                    grid = ?image.grid,
                    "engine-cli: vision warmup image ready"
                );
                engine.set_vision_warmup_image(image);
            }
            Ok(None) => warn!("engine-cli: the profile lays out no image, {unmeasured}"),
            Err(error) => warn!(
                %error,
                "engine-cli: the vision warmup image could not be built, {unmeasured}"
            ),
        }
        match media.warmup_clip() {
            Ok(Some(clip)) => {
                info!(
                    rows = clip.num_tokens,
                    grid = ?clip.grid,
                    "engine-cli: vision warmup clip ready"
                );
                engine.set_vision_warmup_clip(clip);
            }
            Ok(None) => {}
            // A pipeline that cannot build a clip from frames (an artifact's
            // video graph): the ledger measures images only.
            Err(error) => warn!(
                %error,
                "engine-cli: the vision warmup clip could not be built, so the memory \
                 ledger does not measure the encoder on the largest clip"
            ),
        }
    }
    engine.initialize(None, Some(DefaultSchedulingPolicy::new(sched_config)));

    if config.disagg.pipeline.is_some() && engine.disagg_capabilities().is_none() {
        return Err("pipeline decode imports failed startup validation".to_string());
    }
    #[cfg(feature = "dkv")]
    if let Some(media) = media_preprocessor
        .as_ref()
        .filter(|media| media.wants_media_transport())
    {
        match engine
            .media_transport()
            .and_then(|transport| media.attach_media_transport(transport))
        {
            Ok(()) => info!("encoder pulls READ through the engine's NIXL transport"),
            Err(error) => warn!(%error, "encoder pulls use TCP only"),
        }
    }

    // Read grammar capability now, while the executor is idle and uncontended and
    // the scheduler is still reachable (before `run()` spawns the worker and takes
    // it). All three are immutable post-init, and reading them off the scheduler's
    // own vocabulary means `GetModelInfo` advertises the backend a constrained
    // request will actually meet.
    let sampler_applies_masks = engine.sampler_supports_grammar();
    let grammar_backend_loaded = engine.grammar_backend_loaded();
    let vocab_fingerprint = engine.grammar_vocab_fingerprint();

    engine.run();

    Ok(Booted::Engine(Box::new(BootedEngine {
        engine: Arc::new(engine),
        default_max_new_tokens: config.default_max_new_tokens,
        disagg: config.disagg,
        spec: config.spec.enabled,
        model_id,
        served_model_name,
        addr,
        vision_config: None,
        media_preprocessor,
        sampler_applies_masks,
        grammar_backend_loaded,
        vocab_fingerprint,
    })))
}

/// Resolves `--address`, then sets up what both boots serve telemetry
/// through: the global meter provider and the `/metrics` endpoint, the
/// on-demand profiler and the kernel-trace export. Returns the address the
/// gRPC server binds.
///
/// # Errors
/// An address that does not resolve, or a meter provider or `/metrics`
/// endpoint that cannot start.
async fn start_telemetry(cli: &Cli, model_id: &str) -> Result<std::net::SocketAddr, String> {
    // ---- Resolve --address up front, before any engine startup -------------
    // Bad addresses must fail fast — process::exit after engine.run() would
    // orphan the scheduler/executor without running Engine::Drop.
    let addr = match cli.address.to_socket_addrs() {
        Ok(mut iter) => {
            if let Some(a) = iter.next() {
                a
            } else {
                return Err(format!(
                    "engine-cli: --address {:?} resolved to no addresses",
                    cli.address
                ));
            }
        }
        Err(e) => {
            return Err(format!(
                "engine-cli: failed to resolve --address {:?}: {e}",
                cli.address
            ));
        }
    };

    // ---- Meter provider + Prometheus /metrics endpoint ----------------------
    // Install the single global meter provider BEFORE anything records. That
    // is no longer just the first request: `MediaPreprocessor::from_pipeline`
    // publishes its pool size at construction, so on a multimodal boot the
    // instruments bind there. The global meter ignores a provider installed
    // afterwards and `install_meter_provider` never reinstalls, so moving the
    // preprocessor build above this line would export an empty registry with
    // no error — a `debug_assert` in `from_pipeline` catches that. This
    // carries the Prometheus reader always (and the OTLP reader under the
    // `otel` feature), so it runs even when the /metrics endpoint is
    // disabled. Bind before engine startup so a bad --metrics-address fails
    // fast.
    let registry = match engine_telemetry::prometheus::install_meter_provider() {
        Ok(registry) => registry,
        Err(e) => {
            return Err(format!("engine-cli: failed to install meter provider: {e}"));
        }
    };
    // Stamp the real --model-id on metrics, not the client-facing alias, so
    // dashboards track the actual model and the served name never leaks into
    // telemetry.
    engine_telemetry::metrics::set_model(model_id.to_owned());

    // On-demand, request-correlated profiler (Mechanism B): register the
    // libkineto backend (a no-op unless the shim was built with it) and hand
    // the process-global arm/disarm hooks to the per-request auto-arm
    // coordinator, which refcounts in-flight `x-mach-trace-level` requests.
    // Capture stays disarmed until such a request arrives, and only tags
    // kernels for sampled requests.
    engine_rt::profiling::init_backend();
    engine_telemetry::prometheus::set_profile_controls(
        engine_rt::profiling::enable,
        engine_rt::profiling::disable,
    );
    engine_telemetry::prometheus::set_disarm_linger(Duration::from_millis(
        cli.kernel_trace_disarm_linger_ms,
    ));
    // Lets the profile preflight tell whether profiler ranges will emit.
    engine_telemetry::digest::set_annotation_probe(|| {
        matches!(
            engine_core::nvtx::backend(),
            engine_core::nvtx::Backend::Resolved
        )
    });
    // Optionally replay each capture into OTLP spans for Datadog. Disabled
    // unless `--kernel-trace-level` opts in; the trace path mirrors the C++
    // default via `MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH`.
    let kernel_trace_level =
        KernelTraceLevel::parse(&cli.kernel_trace_level).unwrap_or_else(|| {
            error!(
                "engine-cli: unknown --kernel-trace-level {:?}; disabling kernel export",
                cli.kernel_trace_level
            );
            KernelTraceLevel::Off
        });
    engine_telemetry::kernel_export::configure(engine_telemetry::kernel_export::Config {
        // Machinery is installed when the global default is on OR per-request
        // headers are allowed (so a header can drive tracing even at level off).
        enabled: kernel_trace_level.is_on() || cli.kernel_trace_headers,
        default_level: kernel_trace_level,
        allow_headers: cli.kernel_trace_headers,
        kernel_sample_stride: cli.kernel_sample_stride,
        trace_path: engine_telemetry::kernel_export::Config::resolve_trace_path(None),
        max_kernel_spans: cli.otlp_max_kernel_spans,
    });
    if !cli.metrics_address.is_empty() {
        let listener = match tokio::net::TcpListener::bind(&cli.metrics_address).await {
            Ok(l) => l,
            Err(e) => {
                return Err(format!(
                    "engine-cli: failed to bind --metrics-address {:?}: {e}",
                    cli.metrics_address
                ));
            }
        };
        info!(
            "engine-cli: Prometheus /metrics listening on {}",
            cli.metrics_address
        );
        tokio::spawn(async move {
            if let Err(e) = engine_telemetry::prometheus::serve(listener, registry).await {
                error!("engine-cli: metrics server exited: {e}");
            }
        });
    }
    Ok(addr)
}

async fn run() -> std::process::ExitCode {
    engine_telemetry::init();

    let expanded = match config_file::expand_config(&Cli::command(), std::env::args_os()) {
        Ok(expanded) => expanded,
        Err(e) => {
            eprintln!("{e}");
            return std::process::ExitCode::from(2);
        }
    };
    let origins = ConfigOrigins::new(Cli::command(), &expanded);
    let flags = match Cli::command().try_get_matches_from(&expanded.argv) {
        Ok(flags) => flags,
        Err(e) => return origins.report_clap_error(&e, None),
    };
    let cli = match Cli::from_arg_matches(&flags) {
        Ok(cli) => with_overlap_default(cli),
        Err(e) => return origins.report_clap_error(&e, Some(&flags)),
    };
    if cli.print_config {
        eprint!("{}", origins.table(&flags));
    }
    let booted = match Box::pin(boot(&cli, &flags)).await {
        Ok(Booted::Engine(booted)) => *booted,
        Ok(Booted::Diffusion(bundle_dir)) => {
            // Boxed: its engine and config sit past the large-future limit.
            return match Box::pin(run_diffusion(&cli, &bundle_dir, &flags)).await {
                Ok(code) => code,
                Err(e) => {
                    error!("{}", origins.annotate(Some(&flags), &e));
                    std::process::ExitCode::from(1)
                }
            };
        }
        Err(e) => {
            error!("{}", origins.annotate(Some(&flags), &e));
            return std::process::ExitCode::from(1);
        }
    };
    let supports_grammar = booted.supports_grammar();
    let BootedEngine {
        engine,
        default_max_new_tokens,
        disagg,
        spec,
        model_id,
        served_model_name,
        addr,
        media_preprocessor,
        vision_config,
        sampler_applies_masks,
        grammar_backend_loaded,
        vocab_fingerprint,
    } = booted;

    // ---- gRPC server -------------------------------------------------------
    let shutdown_timeout = cli.shutdown_timeout;

    // Two handles to one engine: the service takes the trait object, and the
    // shutdown path needs `Engine`'s own spec counters (not on `EngineHandle`).
    let engine_arc: Arc<dyn EngineHandle> = engine.clone();

    // Grammar capability for GetModelInfo. The CPU argmax sampler always
    // applies token masks; the GPU sampler does only when loaded from a
    // bitmask-capable MEF, reported via the engine.
    info!(
        supports_grammar,
        grammar_backend_loaded, sampler_applies_masks, "engine-cli: grammar enforcement capability"
    );
    // Multimodal capability for GetModelInfo: the vision MEF is configured
    // (its load inside Engine::initialize is fail-fast, so reaching here
    // means it loaded), the registry entry carries vision tokens, and the
    // media ingestion pipeline is constructed — all three are implied by a
    // built preprocessor, since the two vision-gated exits above run first.
    let supports_multimodal = media_preprocessor.is_some();
    info!(
        supports_multimodal,
        max_vision_cache_bytes = vision_cache_bytes(&cli),
        device_vision_cache = cli.enable_device_vision_cache,
        "engine-cli: multimodal capability"
    );
    // model_id is the real --model-id (feeds telemetry and param resolution);
    // served_model_name is the client-facing alias returned by GetModelInfo.
    let model_info = ModelInfo {
        model_id: model_id.clone(),
        served_model_name,
        vocab_fingerprint: vocab_fingerprint.unwrap_or_default(),
        supports_grammar,
        supports_multimodal,
        supports_image_generation: false,
        diffusion: None,
        // The router lays media out by the file the engine loaded.
        vision_config: vision_config.filter(|_| supports_multimodal),
    };

    // Ingress geometry limits are derived from the engine handle in the service constructor.
    let mut service =
        InferenceServiceImpl::new(Arc::clone(&engine_arc), default_max_new_tokens, model_info);
    #[cfg(feature = "dkv")]
    let media_at_shutdown = media_preprocessor.clone();
    if let Some(media_preprocessor) = media_preprocessor {
        service = service.with_media_preprocessor(media_preprocessor);
    }
    if !cli.disagg_reserve_fast_refusal {
        info!("engine-cli: decoder reservations refuse no_seat only in the scheduler");
    }
    service = service.with_reserve_fast_refusal(cli.disagg_reserve_fast_refusal);
    info!(
        model_version = cli.model_version.as_ref().and_then(|v| v.to_str().ok()),
        weights_path = cli.weights_path.as_deref(),
        "engine-cli: model version sent to clients"
    );
    if let Some(version) = cli.model_version.clone() {
        service = service.with_model_version(version);
    }
    let admin = EngineAdminImpl::new(Arc::clone(&engine_arc), &disagg);
    let exit_code = serve_until_shutdown(
        service,
        admin,
        Arc::clone(&engine_arc),
        addr,
        shutdown_timeout,
    )
    .await;
    // The engine drops its NIXL transports and fabric before the device
    // goes, which needs encoder pulls to have let go of them first.
    #[cfg(feature = "dkv")]
    if let Some(media) = &media_at_shutdown {
        media.detach_media_transport().await;
    }
    log_spec_engagement(spec, engine.spec_metrics_snapshot());
    engine_telemetry::shutdown();

    std::process::ExitCode::from(exit_code)
}

/// Refuses, on a boot that serves no pipeline artifact, the first flag set
/// that only the artifact boot honors.
fn refuse_artifact_only_flags(cli: &Cli) -> Result<(), String> {
    let set = [
        (
            cli.fallback_eager_peak_bytes.is_some(),
            "--fallback-eager-peak-bytes",
        ),
        // TODO(HWB-1202): remove once the runtime's free-memory reading
        // reflects its allocations.
        (
            cli.device_resident_bytes.is_some(),
            "--device-resident-bytes",
        ),
        (cli.disagg_pipeline_artifact, "--disagg-pipeline-artifact"),
    ];
    match set.into_iter().find(|&(set, _)| set) {
        Some((_, flag)) => Err(format!("engine-cli: {}", artifact_only(flag))),
        None => Ok(()),
    }
}

/// The refusal of `flag`, which only an artifact boot honors.
pub(crate) fn artifact_only(flag: &str) -> String {
    format!("{flag} applies to artifact serving only (--model naming a pipeline artifact); drop it")
}

/// How `--model` will be served, detected from the artifact itself.
#[derive(Debug)]
enum ModelArtifact {
    /// A compiled MEF file: token serving.
    TokenMef,
    /// A diffusion bundle directory (holds `bundle.json`): image serving.
    DiffusionBundle(PathBuf),
    /// A `.m` pipeline artifact directory: token serving from its graphs.
    Pipeline(PathBuf),
}

/// Detect the artifact kind behind `--model`. A directory must hold
/// `bundle.json` to be a bundle; a bare directory is refused here by name,
/// because feeding it to the MEF loader could only fail later and worse.
/// A malformed manifest is refused downstream by the hash-verified
/// `DiffusionParams::load`. Any other path must be readable by `stat`, and is
/// a compiled MEF.
fn detect_model_artifact(path: &Path) -> Result<ModelArtifact, String> {
    if path.is_dir() {
        if PipelineArtifact::is_artifact_path(path) {
            Ok(ModelArtifact::Pipeline(path.to_path_buf()))
        } else if path.join("bundle.json").is_file() {
            Ok(ModelArtifact::DiffusionBundle(path.to_path_buf()))
        } else {
            Err(format!(
                "--model {} is a directory without a bundle.json; pass a compiled .mef \
                 or a .m pipeline artifact for token serving, or a bundle directory \
                 exported by gen_mef_diffusion",
                path.display()
            ))
        }
    } else if path.file_name() == Some(std::ffi::OsStr::new("bundle.json")) {
        let dir = match path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir,
            _ => Path::new("."),
        };
        Ok(ModelArtifact::DiffusionBundle(dir.to_path_buf()))
    } else {
        // Checked here because the MEF boot checks its flags before it opens
        // the file, so a path it cannot open would surface as a flag error.
        std::fs::metadata(path)
            .map(|_| ModelArtifact::TokenMef)
            .map_err(|e| format!("--model {}: {e}", path.display()))
    }
}

/// Token-serving flags explicitly set alongside a block-diffusion denoiser.
/// The denoiser replaces the sampler (its argmax IS the output), writes
/// canvas K/V into uncommitted slots (so prefix caching and capture cannot
/// apply), and runs its whole denoise loop inside one engine iteration (so
/// overlap and speculative decoding cannot interleave with it).
fn block_diffusion_conflicting_flags(cli: &Cli) -> Vec<&'static str> {
    let mut flags = Vec::new();
    if cli.spec {
        flags.push("--spec");
    }
    if !cli.spec_model_path.is_empty() {
        flags.push("--spec-model-path");
    }
    if !cli.sampler_mef_path.is_empty() {
        flags.push("--sampler-mef-path");
    }
    if cli.no_sampler {
        flags.push("--no-sampler");
    }
    // Named only: the default steps aside for a denoiser (`artifact::overlap`).
    if cli.overlap && !cli.overlap_defaulted {
        flags.push("--overlap");
    }
    if cli.device_graph_capture {
        flags.push("--device-graph-capture");
    }
    if cli.enable_prefix_caching {
        flags.push("--enable-prefix-caching");
    }
    if !cli.vision_mef_path.is_empty() {
        flags.push("--vision-mef-path");
    }
    flags
}

/// Token-serving flags explicitly set alongside a diffusion bundle. The
/// manifest is self-contained (identity, weights, sampler-free denoise
/// schedule), so a flag naming a component the bundle boot does not have is
/// rejected by name rather than ignored — the `--state-pool-dtype` precedent.
/// Value-defaulted modifier flags that are inert without their switch
/// (`--num-speculative-tokens`) are covered by the switch itself.
fn bundle_conflicting_flags(cli: &Cli) -> Vec<&'static str> {
    let mut flags = Vec::new();
    if cli.model_id.is_some() {
        flags.push("--model-id");
    }
    if cli.weights_path.is_some() {
        flags.push("--weights-path");
    }
    if cli.model_version.is_some() {
        flags.push("--model-version");
    }
    if !cli.sampler_mef_path.is_empty() {
        flags.push("--sampler-mef-path");
    }
    if cli.no_sampler {
        flags.push("--no-sampler");
    }
    if cli.spec {
        flags.push("--spec");
    }
    if !cli.spec_model_path.is_empty() {
        flags.push("--spec-model-path");
    }
    if !cli.vision_mef_path.is_empty() {
        flags.push("--vision-mef-path");
    }
    if cli.overlap && !cli.overlap_defaulted {
        flags.push("--overlap");
    }
    if !cli.overlap_realize_inplace_mef.is_empty() {
        flags.push("--overlap-realize-inplace-mef");
    }
    if !cli.overlap_update_cache_lengths_mef.is_empty() {
        flags.push("--overlap-update-cache-lengths-mef");
    }
    if !cli.overlap_realize_drafts_mef.is_empty() {
        flags.push("--overlap-realize-drafts-mef");
    }
    if !cli.overlap_realize_spec_tokens_mef.is_empty() {
        flags.push("--overlap-realize-spec-tokens-mef");
    }
    if !cli.overlap_spec_realize_inplace_mef.is_empty() {
        flags.push("--overlap-spec-realize-inplace-mef");
    }
    if cli.device_graph_capture {
        flags.push("--device-graph-capture");
    }
    if cli.enable_prefix_caching {
        flags.push("--enable-prefix-caching");
    }
    flags
}

/// The encoder a schema v2 bundle runs on: H.264 video plus AAC audio in an
/// mp4 container, through the system `FFmpeg`. The same mux the `h3_av_e2e`
/// harness validated clips with, so a served clip is the clip that harness
/// measured.
#[cfg(feature = "av-mux")]
fn av_mux_encoder() -> engine_rt::AvEncoder {
    Box::new(|input: engine_rt::AvEncodeInput| {
        let mut params =
            av_mux::MuxParams::new(input.width, input.height, input.fps, input.sample_rate);
        params.channels = input.channels;
        let frames = input
            .frames
            .into_iter()
            .map(|data| av_mux::RgbFrame { data });
        av_mux::mux_av(frames, &input.pcm_interleaved, &params).map_err(|e| {
            warn!(error = %e, "engine-cli: muxing the clip into mp4 failed");
            e.to_string()
        })
    })
}

/// Check the device flags against the ones a diffusion bundle was exported on.
///
/// A bundle's MEFs are compiled for `devices.ordinals`, so the flags can only
/// confirm that list: `--devices` must name exactly those ordinals in export
/// order (they bind per-device input slots positionally), and `--device` must
/// name the single ordinal of a single-device bundle. A mismatch is a boot
/// error rather than a warning: the runtime would otherwise fail deep in a
/// collective after registering a device set the graphs never bound.
fn confirm_device_flags(exported: &[u32], requested: &[usize]) -> Result<(), String> {
    if requested.is_empty() {
        // Neither flag was named: serve on the bundle's own ordinals.
        return Ok(());
    }
    let exported: Vec<usize> = exported.iter().map(|&o| o as usize).collect();
    if requested == exported {
        return Ok(());
    }
    Err(format!(
        "the device flags name {requested:?} but the bundle was exported on \
         {exported:?} (its MEFs are compiled for those devices, in that order); \
         serve on exactly the export ordinals or re-export the bundle"
    ))
}

/// Confirm each bound device's API through MAX before loading its MEFs.
fn confirm_device_apis(
    exported: engine_core::diffusion::BundleDeviceApi,
    ordinals: &[u32],
    mut api: impl FnMut(usize) -> Option<String>,
) -> Result<(), String> {
    for &ordinal in ordinals {
        let actual = api(ordinal as usize)
            .ok_or_else(|| format!("cannot determine accelerator API for device {ordinal}"))?;
        if actual != exported.as_str() {
            return Err(format!(
                "bundle was exported for {} but device {ordinal} serves {actual}; re-export on the serving devices",
                exported.as_str(),
            ));
        }
    }
    Ok(())
}

/// The device ordinals a boot's flags name, if any: `--devices` when it was
/// given, else `--device`. A defaulted flag names nothing — the bundle's own
/// `devices.ordinals` wins, so a diffusion boot need not repeat them.
fn named_device_ordinals(cli: &Cli, flags: &ArgMatches) -> Vec<usize> {
    if !cli.devices.is_empty() {
        return cli.devices.clone();
    }
    if flags.value_source("device") == Some(ValueSource::CommandLine) {
        return vec![cli.device];
    }
    Vec::new()
}

/// Boot and serve a diffusion bundle — schema v1 (text-to-image) or schema v2
/// (text-to-audio-video): a KV-less engine running the manifest's stage graph,
/// batch-1 sequential scheduling, geometry and denoise schedule from
/// `bundle.json`. Registry bypass is deliberate — the bundle manifest, not a
/// registry entry, is the model's identity.
///
/// # Errors
/// A flag the bundle refuses, or a bundle, device or listener that cannot
/// serve. The caller logs it and exits 1.
async fn run_diffusion(
    cli: &Cli,
    bundle_dir: &Path,
    flags: &ArgMatches,
) -> Result<std::process::ExitCode, String> {
    let conflicting = bundle_conflicting_flags(cli);
    if !conflicting.is_empty() {
        return Err(format!(
            "engine-cli: --model {} is a diffusion bundle; the manifest is \
             self-contained, so these flags cannot apply: {}",
            bundle_dir.display(),
            conflicting.join(", ")
        ));
    }
    // Bad addresses must fail fast, before any engine startup (same rule as
    // the text boot).
    let addr = match cli.address.to_socket_addrs() {
        Ok(mut iter) => {
            if let Some(a) = iter.next() {
                a
            } else {
                return Err(format!(
                    "engine-cli: --address {:?} resolved to no addresses",
                    cli.address
                ));
            }
        }
        Err(e) => {
            return Err(format!(
                "engine-cli: failed to resolve --address {:?}: {e}",
                cli.address
            ));
        }
    };

    let params = match DiffusionParams::load(bundle_dir) {
        Ok(params) => params,
        Err(e) => {
            return Err(format!("engine-cli: diffusion bundle: {e}"));
        }
    };
    // Before any replica setup: a bundle the executor refuses must never
    // advertise supports_image_generation.
    //
    // A schema v2 bundle runs on AvDiffusionExecutor, which muxes the clip
    // through the injected encoder; this build only has one with the
    // `av-mux` feature (it links FFmpeg). Refuse to boot without it rather
    // than serving audio with no video.
    let is_av = params.manifest.schema_version == engine_core::diffusion::BUNDLE_SCHEMA_V2;
    #[cfg(feature = "av-mux")]
    let av_encoder = Some(av_mux_encoder());
    #[cfg(not(feature = "av-mux"))]
    let av_encoder: Option<engine_rt::AvEncoder> = None;
    if is_av && av_encoder.is_none() {
        return Err(
            "engine-cli: diffusion bundle: schema v2 (audio-video) needs the mp4 encoder, \
             which this build does not carry: rebuild with --features engine-cli/av-mux \
             (links the system FFmpeg via FFMPEG_DIR)"
                .to_string(),
        );
    }
    let executor = match engine_rt::new_diffusion_executor(params.clone(), av_encoder) {
        Ok(executor) => executor,
        Err(e) => {
            return Err(format!("engine-cli: diffusion bundle: {e}"));
        }
    };
    let manifest = &params.manifest;
    let served_model_name =
        resolve_served_model_name(cli.served_model_name.as_deref(), &manifest.model_id);

    // Meter provider before the first request lazily creates instruments;
    // bind the /metrics endpoint before engine startup so a bad
    // --metrics-address fails fast.
    let registry = match engine_telemetry::prometheus::install_meter_provider() {
        Ok(registry) => registry,
        Err(e) => {
            return Err(format!("engine-cli: failed to install meter provider: {e}"));
        }
    };
    engine_telemetry::metrics::set_model(manifest.model_id.clone());
    if !cli.metrics_address.is_empty() {
        let listener = match tokio::net::TcpListener::bind(&cli.metrics_address).await {
            Ok(l) => l,
            Err(e) => {
                return Err(format!(
                    "engine-cli: failed to bind --metrics-address {:?}: {e}",
                    cli.metrics_address
                ));
            }
        };
        info!(
            "engine-cli: Prometheus /metrics listening on {}",
            cli.metrics_address
        );
        tokio::spawn(async move {
            if let Err(e) = engine_telemetry::prometheus::serve(listener, registry).await {
                error!("engine-cli: metrics server exited: {e}");
            }
        });
    }

    let geometry = &manifest.geometry;
    let schedule = &manifest.schedule;
    // Main-model shim: the runtime bridge requires a main model at
    // initialize, so point it at the bundle's weight-free denoise_predict
    // MEF; the diffusion executor dispatches stages through secondary
    // handles only, so the main model is loaded but never run.
    let Some(main_stage) = manifest.stages.iter().find(|s| s.name == "denoise_predict") else {
        return Err(
            "engine-cli: diffusion bundle: manifest declares no denoise_predict stage \
             (required as the bridge's main-model shim)"
                .to_string(),
        );
    };
    let Some(main_mef) = main_stage.mef.as_deref() else {
        return Err(
            "engine-cli: diffusion bundle: the denoise_predict stage carries no MEF \
             (required as the bridge's main-model shim)"
                .to_string(),
        );
    };
    let (Some(model_path), Some(weights_path)) = (
        bundle_dir.join(main_mef).to_str().map(str::to_owned),
        bundle_dir.join("main_weights").to_str().map(str::to_owned),
    ) else {
        return Err("engine-cli: diffusion bundle: bundle paths must be UTF-8".to_string());
    };
    let Some(&primary) = manifest.devices.ordinals.first() else {
        return Err("engine-cli: diffusion bundle: devices.ordinals must not be empty".to_string());
    };
    // The flags may only confirm the bundle: its MEFs are compiled for
    // `devices.ordinals`, so anything else fails here rather than deep in the
    // runtime. Flags the user did not name boot from the bundle.
    if let Err(e) = confirm_device_flags(
        &manifest.devices.ordinals,
        &named_device_ordinals(cli, flags),
    ) {
        return Err(format!("engine-cli: diffusion bundle: {e}"));
    }
    if let Err(e) = confirm_device_apis(
        manifest.devices.api,
        &manifest.devices.ordinals,
        engine_rt::accelerator_api,
    ) {
        return Err(format!("engine-cli: diffusion bundle: {e}"));
    }
    let config = Config {
        model_path,
        weights_path,
        // v1 bundles are batch-1; DiffusionParams::validate re-asserts.
        max_batch_size: 1,
        // Keeps the spine's own ISL+OSL arithmetic exact: prompt capacity +
        // one token per denoise step + the generation position.
        max_seq_len: geometry.max_prompt_tokens as usize + schedule.max_steps as usize + 1,
        // No KV pool to size.
        device_memory_utilization: 0.0,
        // Register exactly the ordinals the bundle's MEFs were compiled for
        // (`devices.ordinals`, primary first): a mesh stage's MEF binds every
        // one of them. `gpu_ordinal` names the primary (buffer default).
        gpu_ordinal: primary as usize,
        device_ordinals: manifest
            .devices
            .ordinals
            .iter()
            .map(|&o| o as usize)
            .collect(),
        diffusion: Some(params.clone()),
        ..Config::default()
    };
    let model = ModelParams {
        name: manifest.model_id.clone(),
        kv_cache_configs: smallvec::smallvec![],
        vocab_size: geometry.vocab_size as usize,
        eos_token_ids: smallvec::smallvec![],
        ..ModelParams::default()
    };
    // Sequential FIFO: a denoise request's prompt must prefill whole and its
    // steps must not share a batch (the driver asserts this attestation).
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: false,
        enable_in_flight_batching: false,
        ring_prefill_width: 0,
        ..DefaultSchedulingConfig::default()
    });
    let model_info = ModelInfo {
        model_id: manifest.model_id.clone(),
        served_model_name,
        // No tokenizer identity or grammar masks on a diffusion replica; the
        // orchestrator owns tokenization for this modality end to end.
        vocab_fingerprint: Vec::new(),
        supports_grammar: false,
        supports_multimodal: false,
        // A schema v2 bundle serves clips, not images, and its bounds reach the
        // service through `EngineHandle::audio_video_bounds`, so the image
        // capability and bounds stay unset.
        supports_image_generation: !is_av,
        diffusion: (!is_av).then_some(DiffusionInfo {
            width: geometry.width,
            height: geometry.height,
            default_steps: schedule.default_steps,
            min_steps: schedule.min_steps,
            max_steps: schedule.max_steps,
            max_prompt_tokens: geometry.max_prompt_tokens,
        }),
        vision_config: None,
    };
    info!(
        model_id = %manifest.model_id,
        width = geometry.width,
        height = geometry.height,
        default_steps = schedule.default_steps,
        audio_video = is_av,
        "engine-cli: serving diffusion bundle"
    );

    let mut engine = Engine::new(config, model);
    engine.initialize(Some(executor), Some(policy));
    engine.run();
    let engine_arc: Arc<dyn EngineHandle> = Arc::new(engine);

    let service = InferenceServiceImpl::new(Arc::clone(&engine_arc), 0, model_info);
    // A diffusion replica serves no imports.
    let admin = EngineAdminImpl::new(
        Arc::clone(&engine_arc),
        &engine_core::disagg::DisaggConfig::default(),
    );
    let exit_code =
        serve_until_shutdown(service, admin, engine_arc, addr, cli.shutdown_timeout).await;
    engine_telemetry::shutdown();

    Ok(std::process::ExitCode::from(exit_code))
}

/// Register tokio for SIGTERM and SIGINT, in that order, after putting both
/// back to `SIG_DFL`.
///
/// MAX's runtime init (`M_newRuntimeContext`, in libMGPRT) installs its own
/// handler for both, which restores the prior disposition and re-raises. tokio's
/// handler chains to whatever was installed before it, so without the reset a
/// SIGTERM ran tokio's handler and then MAX's, killing the process with 143
/// before the drain, and the health flip in it, could start.
///
/// One function so no registration can precede the reset. Once per process:
/// tokio installs its OS handler only on the first registration, so a second
/// call would reset tokio's own handler away for good.
fn shutdown_signals() -> std::io::Result<(Signal, Signal)> {
    for sig in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: `signal` with `SIG_DFL` installs no Rust code as a handler,
        // and nothing else in the process registers these signals concurrently:
        // the caller runs after MAX's init, and tokio registers only below.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
        }
    }
    Ok((
        signal(SignalKind::terminate())?,
        signal(SignalKind::interrupt())?,
    ))
}

/// Serve `service` on `addr` until SIGTERM/SIGINT, then drain with a
/// `shutdown_timeout`-second deadline. Shared by the text and diffusion boots.
async fn serve_until_shutdown(
    service: InferenceServiceImpl,
    admin: EngineAdminImpl,
    engine: Arc<dyn EngineHandle>,
    addr: std::net::SocketAddr,
    shutdown_timeout: u64,
) -> u8 {
    let health = HealthHandle::new().await;
    let server = InferenceServer::new(service, admin, health.clone());

    // Only after `Engine::initialize`, whose MAX runtime init installs the
    // handlers this discards; any earlier and MAX's would land on top of tokio's.
    let (mut sigterm, mut sigint) =
        shutdown_signals().expect("failed to register SIGTERM/SIGINT handlers");

    // Drain coordination: a single `watch::channel` carries the drain
    // request from the signal handler to the server. Racing
    // `server_future` against `deadline_future` in `tokio::select!`
    // means that when the deadline fires we *drop* `server_future`
    // rather than calling `process::exit` — which lets Engine::Drop
    // and any other destructors actually run.
    let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);

    // Loaded and running: announce readiness before the listener accepts. The
    // port opens only below, so during the load every key, `liveness` included,
    // answers connection refused.
    health.set_ready(engine, ENGINE_WATCH_PERIOD).await;

    let mut drain_rx_for_server = drain_rx.clone();
    let server_future = server.serve_with_shutdown(addr, async move {
        let _ = drain_rx_for_server.changed().await;
    });

    let deadline_future = async move {
        tokio::select! {
            _ = sigterm.recv() => {},
            _ = sigint.recv()  => {},
        }
        info!("engine-cli: shutdown signal received");
        begin_drain(&health, &drain_tx).await;
        info!("engine-cli: draining ({shutdown_timeout}s deadline)");
        tokio::time::sleep(Duration::from_secs(shutdown_timeout)).await;
    };

    info!("engine-cli: listening on {addr}");
    tokio::pin!(server_future);
    tokio::pin!(deadline_future);

    // Return an exit code rather than calling `process::exit` so that
    // `server_future` (and the service's Arc<Engine>) and the caller's
    // engine handle both drop at end of main — `process::exit` skips every
    // destructor, which would defeat the whole point of the
    // deadline-then-drop pattern.
    tokio::select! {
        res = &mut server_future => match res {
            Ok(()) => {
                info!("engine-cli: shutdown complete");
                0
            }
            Err(e) => {
                error!("engine-cli: transport error: {e}");
                1
            }
        },
        () = &mut deadline_future => {
            error!("engine-cli: drain deadline exceeded, dropping server");
            1
        }
    }
}

#[cfg(test)]
mod tests;
