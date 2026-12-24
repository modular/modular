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
use engine_core::{DiffusionParams, EngineHandle, pipeline_artifact::PipelineArtifact};
use engine_driver::Engine;
use engine_sched::{DefaultSchedulingConfig, PrefillStrategy};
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
    after_help = "Pipeline mode: with --model naming a staged pipeline artifact, serves the \
                  pipeline and accepts only the flags in docs/pipeline-parallelism.md \
                  (`engine-cli --model <staged artifact> --help` lists them); other engine \
                  flags are an error."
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
    /// The served model: a `.m` pipeline artifact exported by MAX Pipelines
    /// (its graphs, `engine_config` and `kv_cache` take the place of sizing,
    /// device and KV cache flags, which are refused beside it), or a
    /// diffusion bundle — a directory holding `bundle.json` (or a path to the
    /// `bundle.json` itself) — for image or audio-video generation. Detection is
    /// manifest-driven: the hash-verified manifest load refuses anything
    /// malformed.
    #[arg(long, visible_alias = "model")]
    model_mef_path: String,

    /// Path to the model weights file. Required for token serving; a
    /// diffusion bundle carries its weights beside the manifest, so passing
    /// both is rejected.
    #[arg(long, visible_alias = "weights")]
    weights_path: Option<String>,

    /// Diffusion bundles only: the GPU ordinal (0 = first GPU), which must be
    /// the one the bundle was exported for. A pipeline artifact records its
    /// devices and refuses the flag.
    #[arg(long, default_value = "0")]
    device: usize,

    /// Diffusion bundles only: comma-separated ordinals, e.g. `--devices 0,1`,
    /// which must be the ones the bundle was exported for, in order. Passing
    /// both this and `--device` is rejected.
    #[arg(long, value_delimiter = ',', conflicts_with = "device")]
    devices: Vec<usize>,

    /// Fraction of each device's TOTAL memory the process may occupy
    /// (vLLM-compatible: the denominator is total device memory, not what is
    /// free after the weights load). The one knob that sizes the unified KV
    /// pool: `util*total - resident - the memory ledger's measured claims`. One
    /// fraction per process; it must be positive.
    #[arg(long, default_value_t = engine_core::config::DEFAULT_DEVICE_MEMORY_UTILIZATION)]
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

    /// GiB of pinned host memory for a Hybrid `HiSparse` latent mirror. Unset
    /// leaves `HiSparse` off. A pipeline artifact exported with
    /// `max export --hisparse-offload` requires it; every other model refuses
    /// it.
    #[arg(long, value_parser = parse_gigabytes)]
    hisparse_host_gb: Option<f64>,

    /// Cap on tokens generated for a request that sends no `max_tokens`.
    /// Unset, such a request may generate up to the remaining context, as in
    /// MAX Serve.
    #[arg(long)]
    max_new_tokens: Option<usize>,

    // ---- Scheduling --------------------------------------------------------
    /// Mix prefill rows into decode steps (in-flight batching), the one switch
    /// for mixed CE+TG batches (off by default on every boot, regardless of
    /// replica count or speculation). On a speculative artifact whose verify
    /// takes prefill rows, the decode rows of a mixed step verify their drafts
    /// too. A speculative boot refuses this flag when its verify cannot take
    /// prefill rows. Of this flag and `--no-enable-in-flight-batching`, the
    /// last one passed wins.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_value_t = false,
        default_missing_value = "true",
        overrides_with = "no_enable_in_flight_batching"
    )]
    enable_in_flight_batching: bool,

    /// Turn in-flight batching off on every boot: no step mixes prefill rows
    /// into decode rows, and a speculative boot verifies no drafts on a step
    /// that carries a prefill row.
    #[arg(long, overrides_with = "enable_in_flight_batching")]
    no_enable_in_flight_batching: bool,

    /// Drafts a mixed verify step verifies, in 1..=K, the artifact's draft count
    /// (default: all). Applies only with in-flight batching on a verify that
    /// takes prefill rows; elsewhere it warns and changes nothing.
    #[arg(long)]
    num_speculative_tokens_mixed_batch: Option<usize>,

    /// Drafts a decode verify step verifies, by per-replica decode batch size, as JSON
    /// inclusive ranges, e.g.
    /// `[{"batch_start":1,"batch_end":16,"num_tokens":5},{"batch_start":17,"batch_end":64,"num_tokens":3}]`.
    /// Every step still drafts the artifact's K; this narrows how many the target checks.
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

    /// Accepted and ignored: chunked prefill (split over-budget prefills) is
    /// on unless `--no-enable-chunked-prefill` is passed.
    #[arg(long, default_value = "false")]
    enable_chunked_prefill: bool,

    /// Disables chunked prefill. A block-diffusion artifact boots only with
    /// this flag.
    #[arg(long, hide = true)]
    no_enable_chunked_prefill: bool,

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

    /// KV-pressure threshold: percent of the pool requests hold, in `[0, 100)`. Past it, a
    /// replica with running decoders admits no new prompt; prefills already
    /// holding KV continue. The same rule runs at every data-parallel degree.
    #[arg(long, default_value_t = engine_core::config::DEFAULT_DECODE_PRIORITY_KV_PCT, value_parser = parse_kv_pct)]
    decode_priority_kv_pct: f64,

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

    /// Enable CUDA graph capture. On by default; pass it explicitly to make
    /// a config that cannot capture fail instead of falling back to eager.
    #[arg(long, visible_alias = "enable-graph-capture", default_value = "false")]
    device_graph_capture: bool,

    /// Disable CUDA graph capture.
    #[arg(long)]
    no_device_graph_capture: bool,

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

    /// Keep an idle engine stepping for cross-node expert parallelism. Each
    /// node must join every EP forward, including forwards triggered by work
    /// on another node. Needs an artifact exported with expert parallelism.
    #[arg(long, default_value = "false")]
    ep_idle_step: bool,

    /// Byte budget of the vision embedding cache (total host bytes of
    /// resident encoder output, so a repeated image encodes once). A byte
    /// budget rather than an entry count because entries vary ~4x in size
    /// (still image vs pooled video frame). `0` disables caching. Ignored
    /// by an artifact that records no vision graph. Default 768 MiB, the
    /// old 256-entry default at the worst-case gemma4-31B image entry size,
    /// and 0 under
    /// `--encoder-pull-mode required`, which never inserts an entry.
    #[arg(long)]
    max_vision_cache_bytes: Option<usize>,

    /// Keep the vision encoder's output for repeated images on the GPU, as
    /// pages of the KV arena's embedding leaf, so a repeated image skips its
    /// encode and its rows never pass through host memory. The pages compete
    /// with KV for the arena, so there is no size to set. Ignored by an
    /// artifact that records no vision graph.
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
    /// by an artifact that records no vision graph.
    #[arg(long)]
    max_image_embedding_rows: Option<usize>,

    /// Deadline for one pull of an image's embeddings from the disaggregated
    /// encoder the router named on it, from when the pull takes its slot and
    /// including the encoder's wait for its own encode. A pull that misses it
    /// encodes locally instead. `0` ignores named encoders and always encodes
    /// locally. Ignored by an engine that serves no images: one whose artifact
    /// records no vision graph.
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
    /// too. Needs images (an artifact that records a vision graph) and a
    /// positive `--encoder-pull-timeout-ms` and `--encoder-pull-concurrency`.
    #[arg(long, value_enum, default_value_t = EncoderPullMode::Preferred)]
    encoder_pull_mode: EncoderPullMode,

    // ---- Sampler -----------------------------------------------------------
    /// Sampling temperature (0.0 = greedy). Defaults to the value in the
    /// pipeline artifact's `sampling_defaults` or 0.0.
    #[arg(long)]
    temperature: Option<f32>,

    /// Top-k sampling parameter; -1 is no limit. Defaults to the pipeline
    /// artifact's `sampling_defaults.top_k` or no limit. An artifact top-k that
    /// `sampling_defaults.top_k_synthesized` marks, or, in an artifact without
    /// the marker, a top-k of 1 beside a default temperature of 0, is ignored,
    /// so it also defaults to no limit.
    #[arg(long, allow_negative_numbers = true)]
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

    /// On an artifact with a watermark profile, watermarks a request's
    /// reasoning span too. Otherwise a request that reasons is watermarked
    /// from the first token after its reasoning span closes.
    #[arg(long)]
    watermark_thinking_enabled: bool,

    /// On an artifact with the binomial watermark profile, which requests
    /// are watermarked when they send no `watermark` object: `per_request`
    /// (only those that ask), `default_enabled` (every request but an
    /// opt-out) or `enforce_all` (every request; an opt-out is refused).
    #[arg(long, default_value = "per_request", value_parser = parse_watermark_mode)]
    watermark_mode: engine_core::watermark::binomial::Mode,

    /// On an artifact with the binomial watermark profile, the strength for a
    /// request that sends no `delta`.
    #[arg(long, default_value_t = 0.0)]
    watermark_delta: f64,

    /// Cache length, in tokens, every row holds when boot times each
    /// adaptive width's graph replay (default 8192, clamped to each graph's
    /// capture length). Read only when the artifact records an adaptive ladder.
    #[arg(long)]
    adaptive_speculative_cost_context_length: Option<usize>,

    /// Path to the assistant/draft model for MAX-backed spec decode.
    /// The draft's weights, for a speculative artifact whose draft head does
    /// not ship in the target checkpoint.
    #[arg(long, default_value = "")]
    spec_model_path: String,

    /// Benchmarking only: acknowledges a pipeline artifact exported with
    /// `max export --synthetic-acceptance-rate`. Its graph accepts drafts by
    /// a fixed schedule, not by the logits, so output text is not a faithful
    /// decode. The value is the mean accepted length, bonus token included.
    /// Needs a speculative artifact, must lie in `[1, K + 1]`, and must equal
    /// the length the export records. An export that records a length does
    /// not boot without it.
    #[arg(long)]
    synthetic_acceptance_length: Option<f32>,

    // ---- Overlap scheduling ------------------------------------------------
    /// Turn off overlap scheduling (dispatch-before-commit), which is on by
    /// default. A boot that cannot run it runs every step synchronously. A
    /// speculative artifact overlaps its verify steps too.
    #[arg(long)]
    no_overlap: bool,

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

    /// How many tier lookup rounds of one DP replica may be out to dKV at
    /// once, as MAX Serve's `MAX_SERVE_MAX_PENDING_CONNECTOR_LOOKUPS`; the
    /// rest queue in the store until one answers. A queued lookup keeps its
    /// 5 s deadline: still unanswered then, its request admits as a miss.
    /// `0` (the default) is unbounded. Only has effect in a build compiled
    /// with the `dkv` feature.
    #[arg(long, default_value_t = 0)]
    max_pending_tier_lookups: usize,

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

    /// On a pipeline decoder (`--disagg-pipeline-artifact`), read each
    /// stage's dKV share, which a hand-off names, past the decoder's own. The
    /// decoder does not save an imported page a stage loaded from its share,
    /// so without this it recomputes that page on its next miss. A page
    /// reloads only when every stage holds it. Each share's endpoint must be
    /// reachable from the decoder, and the decoder reads one prefill
    /// pipeline's shares at a time: with several pipelines handing off, it
    /// settles on one set rather than replace its readers on every hand-off.
    /// Needs `--dkv-endpoint`: without the decoder's own dKV
    /// tier it does nothing. Only has effect in a build compiled with the
    /// `dkv` feature.
    #[arg(
        long,
        env = "MACH_DKV_STAGE_SHARES",
        default_value = "false",
        value_parser = parse_switch
    )]
    dkv_stage_shares: bool,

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

    /// Encrypt every block the disk level writes with AES-256-GCM under a
    /// per-process key held only in memory. Needs a disk level.
    #[arg(long)]
    disk_offload_encryption: bool,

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
    /// Imports from a pipeline prefill that `engine-cli --model <staged artifact>`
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

/// A KV-pressure percentage in `[0, 100)`.
fn parse_kv_pct(value: &str) -> Result<f64, String> {
    let pct: f64 = value
        .parse()
        .map_err(|_| format!("expected a number in [0, 100), got {value:?}"))?;
    if !(0.0..100.0).contains(&pct) {
        return Err(format!("expected a number in [0, 100), got {value:?}"));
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

/// Warns that `--dkv-stage-shares` does nothing without `--dkv-endpoint`, so
/// an operator who asked for the reload learns why it never happens.
pub(crate) fn warn_stage_shares_without_tier(cli: &Cli) {
    if cli.dkv_stage_shares && cli.dkv_endpoint.is_empty() {
        warn!(
            "--dkv-stage-shares has no effect without --dkv-endpoint: the decoder reads its \
             stages' shares through its own dKV tier"
        );
    }
}

/// The dKV load bounds the flags set, with a 0 timeout or lookup cap read
/// as unset.
fn dkv_load_bounds_from_cli(cli: &Cli) -> engine_core::DkvLoadBounds {
    engine_core::DkvLoadBounds {
        timeout_ms: (cli.dkv_load_timeout_ms > 0).then_some(cli.dkv_load_timeout_ms),
        breaker_cooldown_ms: cli.dkv_load_breaker_cooldown_ms,
        breaker_failure_threshold: cli.dkv_load_breaker_failure_threshold,
        max_pending_lookups: (cli.max_pending_tier_lookups > 0)
            .then_some(cli.max_pending_tier_lookups),
    }
}

/// The dKV flags as the pipeline artifact boot serves them, with the same
/// "unset" sentinels resolved; `None` without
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
        stage_shares: cli.dkv_stage_shares,
    })
}

/// The in-process host/disk tier the flags ask for, or `None` without
/// `--host-offload-max-gb`. A GiB count rounds to whole bytes before the
/// tier rounds it down to whole huge blocks.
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
            ("--disk-offload-encryption", cli.disk_offload_encryption),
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
        disk_encryption: cli.disk_offload_encryption,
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

/// The `--disagg-*` flags as the engine's disaggregation config.
pub(crate) fn disagg_config_from_cli(cli: &Cli) -> engine_core::disagg::DisaggConfig {
    let ms = std::time::Duration::from_millis;
    engine_core::disagg::DisaggConfig {
        import_reuse: cli.disagg_import_reuse,
        pipeline_import: cli.disagg_pipeline_artifact,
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

/// Report whether speculation actually ran, once the run is over.
///
/// A spec boot can finish a run without committing one verify step, every
/// batch a K = 0 context step (no decode batch that qualifies), and still
/// report plausible numbers with no speculation in them.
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

fn dp_prefill_balance_threshold(cli: &Cli) -> f64 {
    cli.dp_prefill_balance_threshold
        .unwrap_or(engine_core::config::DEFAULT_DP_PREFILL_BALANCE_THRESHOLD)
}

/// Whether `--enable-dp-cross-replica-prefix-copy` is in effect: of it and
/// `--no-enable-dp-cross-replica-prefix-copy`, the last one passed wins.
fn dp_cross_replica_prefix_copy(cli: &Cli) -> bool {
    cli.enable_dp_cross_replica_prefix_copy && !cli.no_enable_dp_cross_replica_prefix_copy
}

fn prefill_strategy(cli: &Cli) -> PrefillStrategy {
    match cli.scheduling_strategy {
        SchedulingStrategy::Fcfs => PrefillStrategy::Fcfs,
        SchedulingStrategy::Sjf => PrefillStrategy::Sjf,
    }
}

/// Warns that `--scheduling-strategy sjf` changes nothing on a boot that
/// prefills whole prompts.
fn warn_inert_shortest_first(cli: &Cli, enable_chunked_prefill: bool) {
    if prefill_strategy(cli) == PrefillStrategy::Sjf && !enable_chunked_prefill {
        warn!("engine-cli: --scheduling-strategy sjf has no effect: it needs chunked prefill");
    }
}

/// The scheduling policy's settings the flags set, over its defaults.
fn scheduling_flags(cli: &Cli, enable_chunked_prefill: bool) -> DefaultSchedulingConfig {
    DefaultSchedulingConfig {
        enable_chunked_prefill,
        prefill_strategy: prefill_strategy(cli),
        prefill_head_share: cli.sjf_prefill_head_share,
        decode_priority_kv_pct: cli.decode_priority_kv_pct,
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
mod pipeline_main;

#[must_use]
pub fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `--model` naming a staged pipeline artifact serves it through the
    // pipeline server, which a launcher with only the regular flag set (the
    // Mammoth operator) starts the same way.
    if pipeline_main::selected(&args) {
        return pipeline_main::main(args);
    }
    // Set host-JIT Mojo lib paths before building the async runtime: mutating
    // process-global env after worker threads or telemetry exporters exist races
    // env readers on Unix, so this must precede all thread creation.
    engine_rt::ensure_mojo_jit_lib_paths();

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
    // boot path (a bundle manifest or a pipeline artifact), not a mode flag.
    match detect_model_artifact(Path::new(&cli.model_mef_path))
        .map_err(|e| format!("engine-cli: {e}"))?
    {
        ModelArtifact::DiffusionBundle(bundle_dir) => {
            refuse_artifact_only_flags(cli)?;
            Ok(Booted::Diffusion(bundle_dir))
        }
        ModelArtifact::Pipeline(artifact_dir) => {
            let artifact =
                PipelineArtifact::load(&artifact_dir).map_err(|e| format!("engine-cli: {e}"))?;
            Box::pin(artifact::boot(cli, flags, &artifact)).await
        }
    }
}

/// Resolves `--address`, then sets up what the engine serves telemetry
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
    // is no longer just the first request: `MediaPreprocessor::new`
    // publishes its pool size at construction, so on a multimodal boot the
    // instruments bind there. The global meter ignores a provider installed
    // afterwards and `install_meter_provider` never reinstalls, so moving the
    // preprocessor build above this line would export an empty registry with
    // no error — a `debug_assert` in `new` catches that. This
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
    // unless `--kernel-trace-level` opts in.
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
        Ok(cli) => cli,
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

    // Grammar capability for GetModelInfo. The sampler applies token masks only
    // when the artifact carries a bitmask sampler, reported via the engine.
    info!(
        supports_grammar,
        grammar_backend_loaded, sampler_applies_masks, "engine-cli: grammar enforcement capability"
    );
    // Multimodal capability for GetModelInfo: the vision graph is configured
    // (its load at boot is fail-fast, so reaching here
    // means it loaded), the artifact carries vision tokens, and the
    // media ingestion pipeline is constructed — all three are implied by a
    // built preprocessor.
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
        supports_label_scoring: engine.supports_label_scoring(),
        watermark_profile: engine
            .watermark_profile()
            .map(engine_core::WatermarkProfileId::name),
    };

    // Ingress geometry limits are derived from the engine handle in the service constructor.
    let mut service =
        InferenceServiceImpl::new(Arc::clone(&engine_arc), default_max_new_tokens, model_info)
            .with_vision_embedding_cache(engine.vision_embedding_cache());
    if let Some(disagg_roles) = engine.disagg_roles() {
        service = service.with_disagg(disagg_roles);
    }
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
    let downgrade_engine = Arc::clone(&engine);
    let admin = EngineAdminImpl::new(
        Some(Arc::new(move || {
            downgrade_engine.downgrade_import_output_reserve();
        })),
        &disagg,
    );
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
        (
            cli.watermark_thinking_enabled,
            "--watermark-thinking-enabled",
        ),
        (
            cli.watermark_mode != engine_core::watermark::binomial::Mode::PerRequest,
            "--watermark-mode",
        ),
        (cli.watermark_delta != 0.0, "--watermark-delta"),
    ];
    match set.into_iter().find(|&(set, _)| set) {
        Some((_, flag)) => Err(format!("engine-cli: {}", artifact_only(flag))),
        None => Ok(()),
    }
}

fn parse_watermark_mode(value: &str) -> Result<engine_core::watermark::binomial::Mode, String> {
    engine_core::watermark::binomial::Mode::parse(value)
        .ok_or_else(|| "expected per_request, default_enabled or enforce_all".to_string())
}

/// The refusal of `flag`, which only an artifact boot honors.
pub(crate) fn artifact_only(flag: &str) -> String {
    format!("{flag} applies to artifact serving only (--model naming a pipeline artifact); drop it")
}

/// How `--model` will be served, detected from the artifact itself.
#[derive(Debug)]
enum ModelArtifact {
    /// A diffusion bundle directory (holds `bundle.json`): image or audio-video serving.
    DiffusionBundle(PathBuf),
    /// A `.m` pipeline artifact directory: token serving from its graphs.
    Pipeline(PathBuf),
}

/// Detect the artifact kind behind `--model`. A directory must be a pipeline
/// artifact or hold `bundle.json`; anything else is refused here by name. A
/// malformed manifest is refused downstream by the hash-verified
/// `DiffusionParams::load`.
fn detect_model_artifact(path: &Path) -> Result<ModelArtifact, String> {
    if path.file_name() != Some(std::ffi::OsStr::new("bundle.json"))
        && let Err(e) = std::fs::metadata(path)
    {
        return Err(format!("--model {}: {e}", path.display()));
    }
    if path.is_dir() {
        if PipelineArtifact::is_artifact_path(path) {
            return Ok(ModelArtifact::Pipeline(path.to_path_buf()));
        }
        if path.join("bundle.json").is_file() {
            return Ok(ModelArtifact::DiffusionBundle(path.to_path_buf()));
        }
    } else if path.file_name() == Some(std::ffi::OsStr::new("bundle.json")) {
        let dir = match path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir,
            _ => Path::new("."),
        };
        return Ok(ModelArtifact::DiffusionBundle(dir.to_path_buf()));
    }
    Err(format!(
        "--model {} is neither a `.m` pipeline artifact nor a diffusion bundle \
         (a directory holding `bundle.json`, exported by gen_mef_diffusion)",
        path.display()
    ))
}

/// Token-serving flags explicitly set alongside a block-diffusion denoiser.
/// The denoiser replaces the sampler (its argmax IS the output), writes
/// canvas K/V into uncommitted slots (so prefix caching and capture cannot
/// apply), and runs its whole denoise loop inside one engine iteration (so
/// overlap and speculative decoding cannot interleave with it).
fn block_diffusion_conflicting_flags(cli: &Cli) -> Vec<&'static str> {
    let mut flags = Vec::new();
    if !cli.spec_model_path.is_empty() {
        flags.push("--spec-model-path");
    }
    if cli.device_graph_capture {
        flags.push("--device-graph-capture");
    }
    if cli.enable_prefix_caching {
        flags.push("--enable-prefix-caching");
    }
    flags
}

/// Token-serving flags explicitly set alongside a diffusion bundle. The
/// manifest is self-contained (identity, weights, sampler-free denoise
/// schedule), so a flag naming a component the bundle boot does not have is
/// rejected by name rather than ignored.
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
    if !cli.spec_model_path.is_empty() {
        flags.push("--spec-model-path");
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
/// `bundle.json`. The bundle manifest is the model's
/// identity.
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

    // The flags may only confirm the bundle: its MEFs are compiled for
    // `devices.ordinals`, so anything else fails here rather than deep in the
    // runtime. Flags the user did not name boot from the bundle.
    if manifest.devices.ordinals.is_empty() {
        return Err("engine-cli: diffusion bundle: devices.ordinals must not be empty".to_string());
    }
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
    let geometry = &manifest.geometry;
    let schedule = &manifest.schedule;
    let model_info = ModelInfo {
        model_id: manifest.model_id.clone(),
        served_model_name,
        // No tokenizer identity or grammar masks on a diffusion replica; the
        // orchestrator owns tokenization for this modality end to end.
        vocab_fingerprint: Vec::new(),
        supports_grammar: false,
        supports_multimodal: false,
        // A schema v2 bundle serves clips, not images, and its bounds reach the
        // service through `AudioVideoHandle::audio_video_bounds`, so the image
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
        supports_label_scoring: false,
        watermark_profile: None,
    };
    info!(
        model_id = %manifest.model_id,
        width = geometry.width,
        height = geometry.height,
        default_steps = schedule.default_steps,
        audio_video = is_av,
        "engine-cli: serving diffusion bundle"
    );

    // Register exactly the ordinals the bundle's MEFs were compiled for
    // (`devices.ordinals`, primary first): a mesh stage's MEF binds every
    // one of them.
    let mut rt = engine_rt::RuntimeBridge::open(&params.device_ordinals())
        .map_err(|e| format!("engine-cli: diffusion bundle: {e}"))?;
    let executor = executor.load(&mut rt);
    let mut engine = engine_driver::EngineParts::diffusion(params, Box::new(rt), executor)
        .and_then(Engine::from_parts)
        .map_err(|e| format!("engine-cli: diffusion bundle: {e}"))?;
    engine.run();
    let engine = Arc::new(engine);
    let engine_arc: Arc<dyn EngineHandle> = engine.clone();

    let service = InferenceServiceImpl::new(Arc::clone(&engine_arc), 0, model_info);
    let service = if is_av {
        service.with_audio_video(engine)
    } else {
        service.with_image_generation(engine)
    };
    // A diffusion replica serves no imports.
    let admin = EngineAdminImpl::new(None, &engine_core::disagg::DisaggConfig::default());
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

    // Only after the boot, whose MAX runtime init installs the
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
