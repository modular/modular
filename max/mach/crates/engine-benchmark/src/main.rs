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
//! `engine-benchmark` — port of `tools/offline-benchmark/BenchmarkEngine.cpp`.
//!
//! Reads a workload JSON file (produced by `tools/offline-benchmark/
//! generate_workload.py`, kept in Python and shipped alongside this crate),
//! submits requests to the engine, and reports per-request and aggregate
//! metrics.
//!
//! The harness starts the engine loop with `Engine::run()`, submits on an
//! arrival schedule (`--request-rate`, Poisson; `0` submits as fast as
//! `--max-concurrent-requests` allows), and drains each request's token stream.
//! For the engine's own view of a run — batch shape, KV pressure, where host
//! time went — use `--profile-digest` rather than inferring it out here.
//!
//! Numeric metrics use `f64`; usize↔f64 casts are intentional for stats
//! aggregation (request counts/durations stay well under 2^53).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::must_use_candidate,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::float_cmp
)]

use std::{
    collections::{BTreeMap, HashMap},
    env, fs,
    path::{Path, PathBuf},
    process,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use clap::Parser;
use engine_core::{
    Config, ModelParams, SamplerConfig, SamplerSource, SpecAlgorithm, SpecCompatibilityOptions,
    SpecDecodeConfig, SpecMetricsSnapshot, Submission, SubmitKind, TextSubmit,
    async_token_stream::AsyncTokenStream,
    model_registry::{self, is_tp_servable, params_for_id},
    overlap_helpers,
    request::{GrammarSpec, RequestId},
};
use engine_driver::Engine;
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use engine_telemetry::metrics::RequestFinishReason;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Exp};
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(
    name = "engine-benchmark",
    about = "Mach Inference Engine benchmark harness"
)]
#[allow(clippy::struct_excessive_bools)]
struct Cli {
    /// `HuggingFace` model ID (e.g. `modular/MiniMax-M3.1-preview-tp`).
    #[arg(long)]
    model_id: String,

    /// Path to compiled MEF file. With `--spec`, the fused spec MEF, which
    /// serves every forward.
    #[arg(long, visible_alias = "model-mef-path")]
    model: String,

    /// Path to weights directory.
    #[arg(long, visible_alias = "weights-path")]
    weights: String,

    /// Path to sampler MEF. Required unless `--no-sampler`, so a run always
    /// states which sampler it measured, and refused with `--spec`, whose
    /// fused graph samples every row.
    #[arg(
        long,
        visible_alias = "sampler-mef-path",
        default_value = "",
        conflicts_with = "spec"
    )]
    sampler: String,

    /// Benchmark the host argmax fallback.
    #[arg(long, conflicts_with = "sampler")]
    no_sampler: bool,

    /// GPU device ordinal (0 = first GPU). Must match the ordinal used when
    /// the MEF was exported with `DeviceSpec.accelerator(N)`.
    #[arg(long, default_value = "0")]
    device: usize,

    /// Accelerator ordinals in MEF export order; multiple values enable tensor
    /// parallelism and must match the MEF's TP degree. Defaults to `--device`
    /// and supersedes it, so passing both is rejected.
    #[arg(long, value_delimiter = ',', conflicts_with = "device")]
    devices: Vec<usize>,

    /// Path to pre-generated workload JSON file.
    #[arg(long, default_value = "")]
    workload: String,

    /// Generate workload inline. Only `random` is supported: a
    /// tokenizer-free synthetic workload. For a real dataset (sharegpt,
    /// sonnet, …) pre-generate a workload file with
    /// `tools/offline-benchmark/generate_workload.py` and pass it via
    /// `--workload <file>`.
    ///
    /// Named to mirror `dataset_name` in
    /// `max/python/max/benchmark/benchmark_shared/config.py`.
    #[arg(long = "dataset-name", visible_alias = "dataset", default_value = "")]
    dataset: String,

    /// Number of requests to generate (`--dataset-name random`). Named to
    /// mirror `num_prompts` in
    /// `max/python/max/benchmark/benchmark_shared/config.py`.
    #[arg(
        long = "num-prompts",
        visible_alias = "num-requests",
        default_value = "100"
    )]
    num_requests: usize,

    /// Prompt length in tokens (`--dataset-name random`). Named to mirror
    /// `random_input_len` in
    /// `max/python/max/benchmark/benchmark_shared/config.py`, but fixed
    /// value only: unlike that flag (and `generate_workload.py`'s own
    /// `--random-input-len`), this does not accept a distribution string
    /// (e.g. `N(512,128)`).
    #[arg(
        long = "random-input-len",
        visible_alias = "input-len",
        default_value = "512"
    )]
    input_len: usize,

    /// Max new tokens per request (`--dataset-name random`). Named to
    /// mirror `random_output_len` in
    /// `max/python/max/benchmark/benchmark_shared/config.py`; see
    /// `--random-input-len` for the same fixed-value-only limitation.
    #[arg(
        long = "random-output-len",
        visible_alias = "output-len",
        default_value = "128"
    )]
    output_len: usize,

    /// Requests/sec (0 = all at once).
    #[arg(long, default_value = "0.0")]
    request_rate: f64,

    /// Max batch size.
    #[arg(long, default_value = "32")]
    max_batch_size: usize,

    /// Max sequence length. Named `--max-length` (not `--max-seq-len`) to
    /// match `gen_mef`/`mach:run`'s own flag (see
    /// `max/mach/tools/gen-mef/README.md`), so the same name works compile-time
    /// and run-time across the mach toolchain.
    #[arg(
        long = "max-length",
        visible_alias = "max-seq-len",
        default_value = "2048"
    )]
    max_seq_len: usize,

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

    /// Recurrent state-pool storage dtype override for hybrid (SSM) models,
    /// mirroring `engine-cli --state-pool-dtype`. Must match the MEF's
    /// physical pool inputs. Overrides every floating pool.
    /// Record this setting when comparing runs because it changes memory cost.
    #[arg(long, value_parser = ["bfloat16", "float32"])]
    state_pool_dtype: Option<String>,

    /// Fraction of each device's TOTAL memory the process may occupy: the one
    /// knob that sizes the unified KV pool.
    #[arg(long, default_value_t = Config::default().device_memory_utilization)]
    device_memory_utilization: f64,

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

    /// Default maximum tokens to generate per request.
    #[arg(long, default_value = "256")]
    max_new_tokens: usize,

    /// Path to write JSON results (optional). Named to mirror
    /// `result_filename` in
    /// `max/python/max/benchmark/benchmark_shared/config.py`.
    #[arg(
        long = "result-filename",
        visible_alias = "result-file",
        default_value = ""
    )]
    result_file: String,

    /// Write a profile digest here when the run finishes. The benchmark drives a
    /// fixed, deterministic workload, which is what makes two digests
    /// comparable — a digest scraped from a live server summarizes whatever
    /// traffic happened to arrive.
    #[arg(long, default_value = "")]
    profile_digest: String,

    /// Record a GPU kernel trace for the measured window and summarize it into
    /// `--profile-digest`.
    ///
    /// Needs the profiler plugin: `MODULAR_MACH_ENABLE_KINETO=1` plus
    /// `MODULAR_PROFILER_PLUGIN=<libMAXProfilerPlugin.so>`, with the trace path
    /// from `MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH`. Arming happens after the
    /// engine is warm, so weight upload and capture warmup stay out of the trace.
    /// Kernel capture costs real time — take timings from a run without it.
    #[arg(long, default_value = "false")]
    kernel_capture: bool,

    // ---- Scheduling policy ------------------------------------------------
    /// Split large prefills across steps. A `--spec` run chunks without it.
    #[arg(long, default_value = "false")]
    enable_chunked_prefill: bool,

    /// Disable chunked prefill (hidden legacy flag).
    #[arg(long, hide = true)]
    no_enable_chunked_prefill: bool,

    /// Mix prefill and decode in the same batch.
    #[arg(long, default_value = "false")]
    enable_in_flight_batching: bool,

    /// Disable in-flight batching (hidden legacy flag).
    #[arg(long, hide = true)]
    no_enable_in_flight_batching: bool,

    /// Token budget for prefill batches. Named to mirror
    /// `pipeline.runtime.max_batch_input_tokens` (MAX's `PipelineArgs`
    /// runtime config, see `utils/benchmarking/engine/config.py`), and
    /// defaulted to match `DEFAULT_MAX_BATCH_INPUT_TOKENS` in
    /// `max/python/max/pipelines/lib/pipeline_runtime_config.py`.
    #[arg(
        long = "max-batch-input-tokens",
        visible_alias = "prefill-token-budget",
        default_value = "8192"
    )]
    prefill_token_budget: usize,

    // ---- GPU features ------------------------------------------------------
    /// Enable CUDA graph capture for decode batches. On by default; pass it
    /// explicitly to make a config that cannot capture fail instead of falling
    /// back to eager.
    #[arg(long, visible_alias = "enable-graph-capture", default_value = "false")]
    device_graph_capture: bool,

    /// Disable CUDA graph capture.
    #[arg(long)]
    no_device_graph_capture: bool,

    /// Enable KV page prefix caching (on by default; kept for explicitness).
    #[arg(long, default_value = "false")]
    enable_prefix_caching: bool,

    /// Disable prefix caching.
    #[arg(long)]
    no_enable_prefix_caching: bool,

    /// dKV control-plane endpoint (e.g. `ipc:///tmp/dkv.sock`). Empty leaves
    /// the tier off; needs the `dkv` feature and prefix caching.
    #[arg(long, default_value = "")]
    dkv_endpoint: String,

    /// How long to wait for a whole round's dKV lookups before serving it as a
    /// cache miss. 0 keeps engine-dkv's built-in bound of 500 ms; needs the
    /// `dkv` feature.
    #[arg(long, default_value_t = 0)]
    dkv_load_timeout_ms: u64,

    /// How long a dKV load plan stays valid between planning and transfer. 0
    /// keeps the connector's built-in 10 s. dKV's advertised reader-lease
    /// deadline can only shorten this, so raising it server-side does nothing
    /// on its own. Only has effect in a build compiled with the `dkv` feature.
    #[arg(long, default_value_t = 0)]
    dkv_plan_ttl_ms: u64,

    /// Ask a hinted request's first peer for its blocks while the co-located
    /// dKV is still answering, rather than once it has. Only has effect in a
    /// build compiled with the `dkv` feature.
    #[arg(long, default_value = "false")]
    dkv_overlap_peer_lookups: bool,

    /// Write the pages a hinted dKV peer filled back to the co-located dKV as
    /// their load lands. On by default; `--dkv-offload-peer-loads=false`
    /// turns it off. Only has effect in a build compiled with the `dkv`
    /// feature.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_value_t = true,
        default_missing_value = "true"
    )]
    dkv_offload_peer_loads: bool,

    /// Save and load a hybrid model's recurrent-state rungs through dKV, as
    /// `engine-cli --dkv-recurrent-state` does. Only has effect in a build
    /// compiled with the `dkv` feature.
    #[arg(long, default_value = "false")]
    dkv_recurrent_state: bool,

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

    /// Enable overlap scheduling: dispatch-before-commit executor loop.
    /// Without `--spec` it requires a sampler MEF (`--sampler`) and
    /// `--overlap-realize-inplace-mef`.
    #[arg(long, default_value = "false")]
    overlap: bool,

    /// Path to the `realize_future_tokens_inplace` helper MEF
    /// (`tools/GenOverlapHelpers.py --realize-inplace-output`). Required with
    /// `--overlap` unless `--spec` is set: it feeds every plain step, eager or
    /// captured.
    #[arg(long, default_value = "")]
    overlap_realize_inplace_mef: String,

    /// Path to the `update_cache_lengths` spec-overlap helper MEF
    /// (`tools/GenOverlapHelpers.py`). MANDATORY with `--overlap` AND spec
    /// decode (the spec-overlap path). Ignored for plain-decode overlap.
    #[arg(long, default_value = "")]
    overlap_update_cache_lengths_mef: String,

    /// Path to the `realize_draft_tokens` spec-overlap helper MEF
    /// (`tools/GenOverlapHelpers.py`). MANDATORY with `--overlap` AND spec
    /// decode. Ignored for plain-decode overlap.
    #[arg(long, default_value = "")]
    overlap_realize_drafts_mef: String,

    /// Path to the `realize_spec_next_tokens` spec-overlap helper MEF
    /// (`tools/GenOverlapHelpers.py`). MANDATORY with `--overlap` AND spec
    /// decode. Ignored for plain-decode overlap.
    #[arg(long, default_value = "")]
    overlap_realize_spec_tokens_mef: String,

    /// Path to the `spec_realize_inplace` helper MEF
    /// (`tools/GenOverlapHelpers.py --tp <devices> --kv-groups <groups>`).
    /// MANDATORY with `--overlap` AND spec decode AND graph capture: it is the
    /// one feed a captured spec replay can take, since it writes the previous
    /// step's outputs into the captured input map's own buffers.
    #[arg(long, default_value = "")]
    overlap_spec_realize_inplace_mef: String,

    // ---- Sampling ---------------------------------------------------------
    /// Sampling temperature (0 = greedy).
    #[arg(long, default_value = "0.0")]
    temperature: f32,

    /// Top-K for sampling.
    #[arg(long, default_value = "50000")]
    top_k: i64,

    /// Top-P (nucleus) sampling.
    #[arg(long, default_value = "1.0")]
    top_p: f32,

    /// Sampling / workload seed.
    #[arg(long, default_value = "42")]
    seed: u64,

    // ---- Speculative decoding ---------------------------------------------
    /// Enable speculative decoding. When unset, the normal decode path is used.
    #[arg(long, default_value = "false")]
    spec: bool,

    /// Draft tokens proposed per speculative step (K): one value, or a
    /// comma-separated list of values and inclusive `a-b` ranges, as
    /// engine-cli's flag of the same name takes them. A list turns adaptive
    /// verify width on; K is the largest value.
    #[arg(long, default_value = "2")]
    num_speculative_tokens: engine_core::verify_width::VerifyWidthList,

    /// Drafts a decode verify step verifies, by per-replica decode batch size, as engine-cli's
    /// flag of the same name takes them. Unset verifies all K.
    #[arg(long)]
    num_speculative_tokens_per_batch_size: Option<engine_core::verify_width::VerifyWidthSchedule>,

    /// Smallest decode batch, as the widest DP replica's rows, that may
    /// verify fewer than K drafts, as engine-cli's flag of the same name.
    /// Needs --num-speculative-tokens to name more than one width.
    #[arg(long)]
    adaptive_speculative_min_batch_size: Option<usize>,

    /// Cache length every row holds when boot times each adaptive width's
    /// replay, as engine-cli's flag of the same name (default 8192).
    #[arg(long)]
    adaptive_speculative_cost_context_length: Option<usize>,

    /// Speculative algorithm the fused spec MEF encodes: `mtp` (default),
    /// `dflash2`, `dflash`, `dspark` or `dspine`. Must match the model's
    /// registry declaration and the MEF sidecar's `speculative_method`.
    #[arg(
        long,
        default_value = "mtp",
        value_parser = ["mtp", "dflash2", "dflash", "dspark", "dspine"]
    )]
    spec_algorithm: String,

    /// Path to the assistant/draft model weights directory for MAX-backed spec decode.
    #[arg(long, default_value = "")]
    spec_model_path: String,

    // ---- Grammar / structured-output sampling -----------------------------
    /// Enable grammar sampling: attach a JSON-schema grammar constraint to
    /// every request so the masked-sampling path (per-step token-mask compute
    /// plus the grammar-capable GPU sampler bitmask) is exercised each decode
    /// step. Best run with a grammar-capable sampler MEF (built via `gen_mef
    /// --sampler-grammar`); a plain sampler still enforces the mask on the CPU
    /// argmax path. With `--spec` there is no sampler: the spec MEF must
    /// declare `bitmask_acceptance`, which masks every verify position, or the
    /// engine refuses every request.
    #[arg(long, default_value = "false")]
    grammar: bool,

    /// JSON schema applied as the grammar for every request when `--grammar`
    /// is set. Planned through `FormatSpec` as a tool-less `response_format` and
    /// enforced from the first generated token. Override to study a different
    /// constraint shape.
    #[arg(
        long,
        default_value = r#"{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}"#
    )]
    grammar_schema: String,

    // ---- Benchmark-specific knobs -----------------------------------------
    /// Bypass EOS detection: every request runs to its output budget
    /// (`--random-output-len`, or the workload file's per-request
    /// `max_new_tokens`). A random prompt does not stop the model from
    /// sampling EOS, so this matters for `--dataset-name random` too.
    #[arg(long, default_value = "false")]
    ignore_eos: bool,

    /// Drop the first N requests (by submission order) before computing
    /// aggregate percentiles. Warmup trim. Default 0 = keep all.
    #[arg(long, default_value = "0")]
    skip_first_n_requests: usize,

    /// Drop the last N requests (by submission order) before computing
    /// aggregate percentiles. Cooldown trim. Default 0 = keep all.
    #[arg(long, default_value = "0")]
    skip_last_n_requests: usize,

    /// Cap on in-flight requests (0 = unbounded, matches `--request-rate`
    /// arrival without admission control). Named to mirror
    /// `max_concurrency` in
    /// `max/python/max/benchmark/benchmark_shared/config.py`.
    #[arg(
        long = "max-concurrency",
        visible_alias = "max-concurrent-requests",
        default_value = "0"
    )]
    max_concurrent_requests: usize,

    /// Maximum allowed spec fallback rate for MAX-backed spec benchmarks.
    #[arg(long, default_value = "0.0")]
    max_spec_fallback_rate: f64,

    /// Minimum accepted draft length per committed row for MAX-backed spec benchmarks.
    #[arg(long, default_value = "0.0")]
    min_spec_avg_accepted_len: f64,

    /// Minimum fraction of decode-containing batches that must attempt spec.
    #[arg(long, default_value = "0.0")]
    min_spec_engagement_rate: f64,

    /// JSON result file from a baseline greedy run. When set, this run must
    /// produce identical generated tokens per workload row.
    #[arg(long, default_value = "")]
    parity_reference_result: String,

    /// Max fraction of requests allowed to diverge from the parity reference
    /// before the run fails (0.0 = strict bit-exact, the default). Greedy
    /// decode is NOT bitwise-stable across batch compositions: bf16 tiling in
    /// the attention/matmul kernels flips near-tied logits, so a run batched
    /// differently than the reference (e.g. overlap, or a different
    /// concurrency) diverges on a few streams even with identical logic. The
    /// baseline diverges from ITSELF at ~9% across concurrency 8 vs 16. Set a
    /// small tolerance (e.g. 0.1) for such runs; divergence within tolerance
    /// is reported as a warning, not a failure. Keep 0.0 for bit-exact gates
    /// (e.g. spec decode, same batch schedule).
    #[arg(long, default_value = "0.0")]
    parity_tolerance: f64,
}

// ---------------------------------------------------------------------------
// Path resolution
// ---------------------------------------------------------------------------

/// Resolve a relative path against `BUILD_WORKING_DIRECTORY` so that
/// `bazel run` paths behave the same way as in the C++ binary.
fn resolve_path(path: &str) -> String {
    let p = Path::new(path);
    if p.is_absolute() {
        return path.to_owned();
    }
    if let Ok(bwd) = env::var("BUILD_WORKING_DIRECTORY") {
        return PathBuf::from(bwd).join(p).to_string_lossy().into_owned();
    }
    path.to_owned()
}

impl Cli {
    /// The fused spec MEF a `--spec` run serves every forward from: its
    /// `--model`. Empty without `--spec`.
    fn spec_mef_path(&self) -> &str {
        if self.spec { &self.model } else { "" }
    }

    /// Whether prefills split across steps. A `--spec` run chunks unless told
    /// not to, as engine-cli's does: the fused graph runs every prefill, and
    /// the memory ledger claims room for its widest context forward.
    fn chunked_prefill(&self) -> bool {
        (self.enable_chunked_prefill || self.spec) && !self.no_enable_chunked_prefill
    }
}

/// The routed-expert row budget the MEF shape check charges, as engine-cli
/// builds it: a per-row MEF the boot serves adds each request's logits slot.
fn routed_expert_budget(cli: &Cli, config: &Config) -> engine_core::config::RoutedExpertRowBudget {
    engine_core::config::RoutedExpertRowBudget {
        enable_chunked_prefill: cli.chunked_prefill(),
        max_batch_input_tokens: cli.prefill_token_budget,
        spec_enabled: cli.spec,
        num_speculative_tokens: cli.num_speculative_tokens.k(),
        per_row_verify: config.per_row_verify_in_effect(),
    }
}

fn resolve_spec(cli: &Cli, ring_rollback: bool) -> SpecDecodeConfig {
    let algorithm = SpecAlgorithm::parse(&cli.spec_algorithm).unwrap_or_else(|| {
        panic!(
            "--spec-algorithm must name a spec method the engine serves, got '{}'",
            cli.spec_algorithm
        )
    });
    SpecDecodeConfig {
        enabled: cli.spec,
        k: cli.num_speculative_tokens.k(),
        algorithm,
        spec_model_path: if cli.spec_model_path.is_empty() {
            String::new()
        } else {
            resolve_path(&cli.spec_model_path)
        },
        spec_mef_path: if cli.spec {
            resolve_path(&cli.model)
        } else {
            String::new()
        },
        ring_rollback,
        adaptive_widths: cli
            .num_speculative_tokens
            .adaptive_for(cli.spec)
            .map(<[usize]>::to_vec),
    }
}

fn validate_spec_flags(cli: &Cli) -> Result<(), String> {
    if !cli.spec {
        return Ok(());
    }
    if !(0.0..=1.0).contains(&cli.max_spec_fallback_rate) {
        return Err("--max-spec-fallback-rate must be in [0.0, 1.0]".to_owned());
    }
    if !(0.0..=1.0).contains(&cli.min_spec_engagement_rate) {
        return Err("--min-spec-engagement-rate must be in [0.0, 1.0]".to_owned());
    }
    if !cli.min_spec_avg_accepted_len.is_finite() || cli.min_spec_avg_accepted_len < 0.0 {
        return Err("--min-spec-avg-accepted-len must be finite and non-negative".to_owned());
    }
    // Duplicates `validate_spec_compatibility` in the flag names the operator
    // typed, and fails before the run builds anything. A model whose draft
    // head ships in the target checkpoint has no separate weights to point at,
    // and its adapter never reads this path.
    if cli.spec_model_path.is_empty() && !model_registry::spec_draft_is_in_checkpoint(&cli.model_id)
    {
        return Err(
            "--spec requires --spec-model-path, unless the model's draft head ships \
             in the target checkpoint"
                .to_owned(),
        );
    }
    Ok(())
}

/// Build the grammar constraint applied to every request in grammar mode, or
/// `None` when `--grammar` is unset.
///
/// The schema is folded through `plan_constraints` so the run measures masked
/// sampling under a frame the scheduler's grammar cache actually admits, and it
/// resolves at startup so a rejected schema fails before weights are loaded. The
/// request declares no tools, so the schema is enforced from the first token.
fn resolve_grammar(cli: &Cli) -> Result<Option<GrammarSpec>, String> {
    if !cli.grammar {
        return Ok(None);
    }
    if cli.grammar_schema.trim().is_empty() {
        return Err("--grammar requires a non-empty --grammar-schema".to_owned());
    }
    // Any shipped spec folds a tool-less schema identically.
    let spec = formatspec::spec_from_json(formatspec::specs::GEMMA4)
        .map_err(|e| format!("the shipped spec is unreadable: {e}"))?;
    let request = formatspec::ConstraintRequest {
        tools_json: "[]",
        tool_choice: formatspec::ToolChoice::None,
        response_schema: Some(&cli.grammar_schema),
        parallel_tool_calls: false,
        reasoning_intent: formatspec::ReasoningIntent::Off,
    };
    let prompt = formatspec::PromptContext {
        token_ids: &[],
        origin: formatspec::PromptOrigin::CertifiedTemplate,
        explicit_initial_state: None,
    };
    let planned = formatspec::plan_constraints(&spec, &request, &prompt)
        .map_err(|e| format!("--grammar-schema was rejected: {e}"))?;
    let payload = planned
        .payload
        .ok_or_else(|| "--grammar-schema constrains nothing".to_owned())?;
    if !payload.gate().is_immediate() {
        return Err(
            "--grammar-schema planned a gated grammar, which the harness \
                    does not model"
                .to_owned(),
        );
    }
    Ok(Some(GrammarSpec {
        grammar: payload
            .to_wire()
            .map_err(|e| format!("--grammar-schema does not fit the wire: {e}"))?,
    }))
}

fn validate_spec_runtime_guards(
    config: &Config,
    model_params: &ModelParams,
    sched_config: &DefaultSchedulingConfig,
) -> Result<(), String> {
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
        .map_err(|err| err.to_string())
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WorkloadRequest {
    pub prompt_tokens: Vec<i64>,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct RequestMetrics {
    pub id: RequestId,
    pub workload_idx: usize,
    pub prompt_len: usize,
    pub generated_len: usize,
    pub generated_tokens: Vec<i64>,
    pub max_new_tokens: usize,
    pub submit_time: Instant,
    pub first_token_time: Option<Instant>,
    pub complete_time: Option<Instant>,

    pub ttft_ms: f64,
    pub total_latency_ms: f64,
    pub tpot_ms: f64,
}

impl RequestMetrics {
    fn new(
        id: RequestId,
        workload_idx: usize,
        prompt_len: usize,
        max_new_tokens: usize,
        submit_time: Instant,
    ) -> Self {
        Self {
            id,
            workload_idx,
            prompt_len,
            generated_len: 0,
            generated_tokens: Vec::new(),
            max_new_tokens,
            submit_time,
            first_token_time: None,
            complete_time: None,
            ttft_ms: 0.0,
            total_latency_ms: 0.0,
            tpot_ms: 0.0,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct AggregateMetrics {
    pub total_requests: usize,
    pub total_input_tokens: usize,
    pub total_output_tokens: usize,
    pub duration_ms: f64,
    pub request_throughput: f64,
    pub output_throughput: f64,
    pub input_throughput: f64,

    pub ttft_mean: f64,
    pub ttft_median: f64,
    pub ttft_p90: f64,
    pub ttft_p95: f64,
    pub ttft_p99: f64,

    pub tpot_mean: f64,
    pub tpot_median: f64,
    pub tpot_p90: f64,
    pub tpot_p95: f64,
    pub tpot_p99: f64,

    pub lat_mean: f64,
    pub lat_median: f64,
    pub lat_p90: f64,
    pub lat_p95: f64,
    pub lat_p99: f64,
}

// ---------------------------------------------------------------------------
// Workload loading
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct WorkloadJsonRequest {
    prompt_tokens: Vec<i64>,
    max_new_tokens: usize,
}

#[derive(Deserialize)]
struct WorkloadJsonRoot {
    requests: Vec<WorkloadJsonRequest>,
}

/// Load a workload JSON file. Diverges from C++ `loadWorkload`
/// (`BenchmarkEngine.cpp:240`): the C++ silently skips malformed
/// request entries; we fail the whole file with a serde error. A
/// half-loaded benchmark is worse than a loud failure — the operator
/// sees the schema error immediately instead of running on a partial
/// workload and wondering why throughput is off.
pub fn load_workload(path: &str) -> Vec<WorkloadRequest> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            error!("Failed to open workload {path}: {e}");
            return Vec::new();
        }
    };
    let root: WorkloadJsonRoot = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(e) => {
            error!("Failed to parse workload JSON: {e}");
            return Vec::new();
        }
    };
    root.requests
        .into_iter()
        .map(|r| WorkloadRequest {
            prompt_tokens: r.prompt_tokens,
            max_new_tokens: r.max_new_tokens,
        })
        .collect()
}

/// Generate a random workload deterministically from `seed`.
///
/// Range `1..=32_000` matches C++ `generateRandomWorkload`
/// (`BenchmarkEngine.cpp:298`,
/// `std::uniform_int_distribution<int64_t>(1, 32000)` — inclusive both
/// ends). RNG algorithm differs (Rust uses `ChaCha` via `StdRng`; C++
/// uses `std::mt19937_64`), so the same `--seed` will not produce
/// byte-identical workloads across tools — token IDs are arbitrary and
/// don't affect throughput, but cross-tool A/B comparisons should use a
/// pre-generated `--workload <path>` for byte parity.
pub fn generate_random_workload(
    num_requests: usize,
    input_len: usize,
    output_len: usize,
    seed: u64,
) -> Vec<WorkloadRequest> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..num_requests)
        .map(|_| WorkloadRequest {
            prompt_tokens: (0..input_len)
                .map(|_| rng.gen_range(1..=32_000_i64))
                .collect(),
            max_new_tokens: output_len,
        })
        .collect()
}

pub fn print_workload_summary(workload: &[WorkloadRequest]) {
    if workload.is_empty() {
        println!("Workload: empty");
        return;
    }
    let mut prompt_lens: Vec<usize> = workload.iter().map(|r| r.prompt_tokens.len()).collect();
    let mut output_lens: Vec<usize> = workload.iter().map(|r| r.max_new_tokens).collect();
    prompt_lens.sort_unstable();
    output_lens.sort_unstable();
    let p = |v: &[usize], pct: f64| -> usize {
        let idx = (pct / 100.0 * (v.len() - 1) as f64).round() as usize;
        v[idx]
    };
    println!();
    println!("--- Workload ---");
    println!("Requests:    {}", workload.len());
    println!(
        "Prompt len:  p50={} p95={} p99={} min={} max={}",
        p(&prompt_lens, 50.0),
        p(&prompt_lens, 95.0),
        p(&prompt_lens, 99.0),
        prompt_lens.first().unwrap(),
        prompt_lens.last().unwrap(),
    );
    println!(
        "Max new tok: p50={} p95={} p99={} min={} max={}",
        p(&output_lens, 50.0),
        p(&output_lens, 95.0),
        p(&output_lens, 99.0),
        output_lens.first().unwrap(),
        output_lens.last().unwrap(),
    );
    println!();
}

fn percentile_usize(sorted: &[usize], pct: f64) -> usize {
    let idx = (pct / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx]
}

// ---------------------------------------------------------------------------
// Stats helpers
// ---------------------------------------------------------------------------

pub fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = pct / 100.0 * (sorted.len() - 1) as f64;
    let lo = idx as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.iter().sum::<f64>() / v.len() as f64
}

fn elapsed_ms(start: Instant, end: Instant) -> f64 {
    end.duration_since(start).as_secs_f64() * 1000.0
}

fn derive_aggregates(
    results: &mut [RequestMetrics],
    bench_start: Instant,
    bench_end: Instant,
    skip_first: usize,
    skip_last: usize,
) -> AggregateMetrics {
    // Compute per-request latency fields on the full set (so callers
    // that inspect individual results still see timings), then build a
    // measured subset for aggregate percentiles. `workload_idx` is the
    // submission-order index set when each request was submitted.
    for m in results.iter_mut() {
        // NaN for missing timestamps so the issue propagates loudly
        // through mean/percentile rather than being silently zeroed.
        // C++ default-constructed time points produce obviously bogus
        // elapsed values for the same reason (BenchmarkEngine.cpp:204).
        m.ttft_ms = match m.first_token_time {
            Some(t) => elapsed_ms(m.submit_time, t),
            None => f64::NAN,
        };
        m.total_latency_ms = match m.complete_time {
            Some(t) => elapsed_ms(m.submit_time, t),
            None => f64::NAN,
        };
        if m.generated_len > 1 {
            m.tpot_ms = match (m.first_token_time, m.complete_time) {
                (Some(f), Some(c)) => elapsed_ms(f, c) / (m.generated_len - 1) as f64,
                _ => f64::NAN,
            };
        }
    }

    // Build the measured subset: sort by submission order, then drop
    // skip_first / skip_last from the ends. Mirrors canonical C++
    // `computeAggregates` (BenchmarkEngine.cpp:693). Per C++ semantics
    // the measured window only narrows percentile/mean metrics —
    // totals and throughput are computed over the full result set so
    // they reflect the engine's actual work, including warmup.
    let mut ordered: Vec<&RequestMetrics> = results.iter().collect();
    ordered.sort_by_key(|m| m.workload_idx);
    let lo = skip_first.min(ordered.len());
    let hi = ordered.len().saturating_sub(skip_last);
    let measured: &[&RequestMetrics] = if lo < hi { &ordered[lo..hi] } else { &[] };

    let mut agg = AggregateMetrics {
        total_requests: results.len(),
        duration_ms: elapsed_ms(bench_start, bench_end),
        ..AggregateMetrics::default()
    };
    for m in results.iter() {
        agg.total_input_tokens += m.prompt_len;
        agg.total_output_tokens += m.generated_len;
    }
    let dur_sec = agg.duration_ms / 1000.0;
    if dur_sec > 0.0 {
        agg.request_throughput = agg.total_requests as f64 / dur_sec;
        agg.output_throughput = agg.total_output_tokens as f64 / dur_sec;
        agg.input_throughput = agg.total_input_tokens as f64 / dur_sec;
    }

    let mut ttfts: Vec<f64> = measured.iter().map(|m| m.ttft_ms).collect();
    let mut tpots: Vec<f64> = measured
        .iter()
        .filter(|m| m.generated_len > 1)
        .map(|m| m.tpot_ms)
        .collect();
    let mut lats: Vec<f64> = measured.iter().map(|m| m.total_latency_ms).collect();
    ttfts.sort_by(f64::total_cmp);
    tpots.sort_by(f64::total_cmp);
    lats.sort_by(f64::total_cmp);

    agg.ttft_mean = mean(&ttfts);
    agg.ttft_median = percentile(&ttfts, 50.0);
    agg.ttft_p90 = percentile(&ttfts, 90.0);
    agg.ttft_p95 = percentile(&ttfts, 95.0);
    agg.ttft_p99 = percentile(&ttfts, 99.0);

    agg.tpot_mean = mean(&tpots);
    agg.tpot_median = percentile(&tpots, 50.0);
    agg.tpot_p90 = percentile(&tpots, 90.0);
    agg.tpot_p95 = percentile(&tpots, 95.0);
    agg.tpot_p99 = percentile(&tpots, 99.0);

    agg.lat_mean = mean(&lats);
    agg.lat_median = percentile(&lats, 50.0);
    agg.lat_p90 = percentile(&lats, 90.0);
    agg.lat_p95 = percentile(&lats, 95.0);
    agg.lat_p99 = percentile(&lats, 99.0);

    agg
}

// ---------------------------------------------------------------------------
// Benchmark harness
// ---------------------------------------------------------------------------

/// In-flight request state: the token stream, tokens seen, whether the first
/// token has landed, and the tracker to emit when the stream closes.
type StreamStates = HashMap<
    RequestId,
    (
        Arc<AsyncTokenStream>,
        usize,
        bool,
        Option<Arc<engine_telemetry::timing::RequestTracker>>,
    ),
>;

fn run_benchmark(
    engine: &mut Engine,
    workload: &[WorkloadRequest],
    request_rate: f64,
    seed: u64,
    ignore_eos: bool,
    max_concurrent_requests: usize,
    skip_first: usize,
    skip_last: usize,
    grammar: Option<&GrammarSpec>,
    request_metrics: bool,
    kernel_capture: bool,
) -> (Vec<RequestMetrics>, AggregateMetrics) {
    let mut metrics: HashMap<RequestId, RequestMetrics> = HashMap::new();
    let mut streams: StreamStates = HashMap::new();

    // Pre-sample cumulative arrival offsets so the schedule is fixed
    // before we start submitting and isn't affected by polling delays.
    // First request lands at t=0; each subsequent offset adds an
    // exponential sample. Matches canonical C++
    // `buildArrivalSchedule` (BenchmarkEngine.cpp:631), which seeds
    // from `--seed`.
    let arrival_offsets: Vec<Duration> = if request_rate > 0.0 {
        let mut rng = StdRng::seed_from_u64(seed);
        let dist = Exp::new(request_rate).expect("request-rate must be > 0");
        let mut t = 0.0_f64;
        workload
            .iter()
            .map(|_| {
                let here = t;
                t += dist.sample(&mut rng);
                Duration::from_micros((here * 1e6) as u64)
            })
            .collect()
    } else {
        vec![Duration::ZERO; workload.len()]
    };

    let bench_start = Instant::now();
    // The engine runs its own loop thread and feeds the result streams this
    // harness drains. Whether that loop pipelines (overlap) or not is the
    // engine's decision from executor capability, not the harness's. An
    // artifact boot (`engine_cli::boot_engine`) hands the engine over with
    // its loop already started.
    if !engine.is_running() {
        engine.run();
    }

    let mut next_to_submit: usize = 0;
    // Closure-local helper: drain one iteration of completed work from
    // every stream and return ids that finished. Used both during
    // submission (to make room under the concurrency cap) and during
    // the post-submission drain phase.
    let poll_streams = |streams: &mut StreamStates,
                        metrics: &mut HashMap<RequestId, RequestMetrics>|
     -> Vec<RequestId> {
        let mut completed: Vec<RequestId> = Vec::new();
        for (&id, (stream, count, got_first, _)) in streams.iter_mut() {
            while let Some(token) = stream.try_pop() {
                *count += 1;
                metrics.get_mut(&id).unwrap().generated_tokens.push(token);
                if !*got_first {
                    *got_first = true;
                    metrics.get_mut(&id).unwrap().first_token_time = Some(Instant::now());
                }
            }
            if stream.is_done() {
                // Drain again before recording generated_len. Producer
                // may have pushed more tokens between the drain above
                // and setting done=true; without this, generated_len
                // (and downstream TPOT / total_output_tokens) can be
                // off-by-N per request. For short generations the
                // *first* token can also land in this window, so
                // mirror the first-token bookkeeping from the primary
                // drain to avoid `ttft_ms = NaN` while
                // `generated_len > 0`. Diverges from C++ — same race
                // in `BenchmarkEngine.cpp:586`, fixed here.
                while let Some(token) = stream.try_pop() {
                    *count += 1;
                    metrics.get_mut(&id).unwrap().generated_tokens.push(token);
                    if !*got_first {
                        *got_first = true;
                        metrics.get_mut(&id).unwrap().first_token_time = Some(Instant::now());
                    }
                }
                let m = metrics.get_mut(&id).unwrap();
                m.complete_time = Some(Instant::now());
                m.generated_len = *count;
                completed.push(id);
            }
        }
        for id in &completed {
            // Emitting on stream close is the last step the engine does not do
            // for an embedder: only `engine-server` calls this.
            if let Some((stream, _, _, Some(tracker))) = streams.remove(id) {
                let request = &metrics[id];
                let reason = if stream.error().is_some() {
                    RequestFinishReason::Error
                } else if request.generated_len >= request.max_new_tokens {
                    RequestFinishReason::Length
                } else {
                    RequestFinishReason::Stop
                };
                engine_telemetry::metrics::record_request_metrics(&tracker, reason);
            }
        }
        completed
    };

    // Single loop: interleaves submission (gated by Poisson arrival
    // offset and concurrency cap) with polling. Submits as many ready
    // requests as the cap allows each tick; sleeps briefly only when
    // the next arrival hasn't elapsed or the cap is full.
    while next_to_submit < workload.len() || !streams.is_empty() {
        poll_streams(&mut streams, &mut metrics);

        // Try to admit as many requests as cap + arrival schedule allow.
        while next_to_submit < workload.len() {
            let cap_ok = max_concurrent_requests == 0 || streams.len() < max_concurrent_requests;
            if !cap_ok {
                break;
            }
            let elapsed = bench_start.elapsed();
            if elapsed < arrival_offsets[next_to_submit] {
                break;
            }
            let req = &workload[next_to_submit];
            // The engine records per-request metrics only when a tracker rides
            // along, so without one the digest's whole `serving` section — TTFT,
            // TPOT, sequence lengths, `requests_completed` — read `null` on every
            // offline run, leaving only the harness's client-side view.
            //
            // Gated on the digest or a capture being asked for: a tracker is
            // also read once per member per batch during batch construction, and
            // a benchmark that wants neither should not pay for one on its
            // measured path.
            let tracker = request_metrics.then(|| {
                let t = Arc::new(engine_telemetry::timing::RequestTracker::new());
                // Input length is the caller's to record — the engine sees
                // tokens, not the request that carried them.
                t.record_isl(req.prompt_tokens.len());
                if kernel_capture {
                    // The scheduler marks a batch `sampled` from its members'
                    // kernel trace level, and the executor emits the `batch id=`
                    // correlation range only for a sampled batch. Offline there
                    // are no headers to carry that level, so a captured run
                    // produced a trace whose kernels belonged to no batch —
                    // which the digest's ingest rejects outright.
                    t.record_kernel_trace_level(
                        engine_telemetry::kernel_export::KernelTraceLevel::Kernel,
                    );
                }
                t
            });
            let stream = engine
                .submit(Submission {
                    tokens: &req.prompt_tokens,
                    tracker: tracker.clone(),
                    kind: SubmitKind::Text(TextSubmit {
                        max_new_tokens: req.max_new_tokens,
                        ignore_eos,
                        grammar: grammar.cloned(),
                        ..TextSubmit::default()
                    }),
                })
                .expect("engine submit failed during benchmark");
            let id = stream.id();
            let m = RequestMetrics::new(
                id,
                next_to_submit,
                req.prompt_tokens.len(),
                req.max_new_tokens,
                Instant::now(),
            );
            metrics.insert(id, m);
            streams.insert(id, (stream, 0, false, tracker));
            next_to_submit += 1;
        }

        if next_to_submit >= workload.len() && streams.is_empty() {
            break;
        }
        thread::sleep(Duration::from_micros(100));
    }

    // `engine.shutdown()` (drains, joins the engine loop thread, releases GPU
    // sub-components) runs inside the measured `bench_end - bench_start`
    // window, matching C++ `BenchmarkEngine.cpp:601`. On small workloads the
    // duration is inflated by shutdown teardown, and throughput numbers are
    // correspondingly depressed.
    engine.shutdown();
    let bench_end = Instant::now();

    let mut results: Vec<RequestMetrics> = metrics.into_values().collect();
    let agg = derive_aggregates(&mut results, bench_start, bench_end, skip_first, skip_last);
    (results, agg)
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

fn print_results(agg: &AggregateMetrics) {
    println!();
    println!("=== InferenceEngine Benchmark Results ===");
    println!("Requests:        {}", agg.total_requests);
    println!(
        "Duration:        {:.1} ms ({:.2} s)",
        agg.duration_ms,
        agg.duration_ms / 1000.0
    );

    println!();
    println!("--- Throughput ---");
    println!("Request:         {:.1} req/s", agg.request_throughput);
    println!("Output tokens:   {:.1} tok/s", agg.output_throughput);
    println!("Input tokens:    {:.1} tok/s", agg.input_throughput);
    println!("Total input:     {} tokens", agg.total_input_tokens);
    println!("Total output:    {} tokens", agg.total_output_tokens);

    println!();
    println!("--- Latency (ms) ---");
    println!(
        "{:<14} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "", "mean", "median", "p90", "p95", "p99"
    );
    let row = |name: &str, mn, med, p90, p95, p99| {
        println!("{name:<14} {mn:>8.2} {med:>8.2} {p90:>8.2} {p95:>8.2} {p99:>8.2}");
    };
    row(
        "TTFT:",
        agg.ttft_mean,
        agg.ttft_median,
        agg.ttft_p90,
        agg.ttft_p95,
        agg.ttft_p99,
    );
    row(
        "TPOT:",
        agg.tpot_mean,
        agg.tpot_median,
        agg.tpot_p90,
        agg.tpot_p95,
        agg.tpot_p99,
    );
    row(
        "Total:",
        agg.lat_mean,
        agg.lat_median,
        agg.lat_p90,
        agg.lat_p95,
        agg.lat_p99,
    );
    println!();
}

#[derive(Serialize)]
struct JsonSummary {
    total_requests: usize,
    duration_ms: f64,
    total_input_tokens: usize,
    total_output_tokens: usize,
    request_throughput: f64,
    output_throughput: f64,
    input_throughput: f64,
}

#[derive(Serialize)]
struct JsonPercentiles {
    mean: f64,
    median: f64,
    p90: f64,
    p95: f64,
    p99: f64,
}

#[derive(Serialize)]
struct JsonLatency {
    ttft: JsonPercentiles,
    tpot: JsonPercentiles,
    total: JsonPercentiles,
}

#[derive(Serialize)]
struct JsonSpecMetrics {
    decode_batches: u64,
    attempted_batches: u64,
    committed_batches: u64,
    fallback_batches: u64,
    fallback_rate: f64,
    engagement_rate: f64,
    committed_rows: u64,
    accepted_draft_tokens: u64,
    avg_accepted_len: f64,
}

#[derive(Serialize)]
struct JsonSchedulingConfig {
    enable_chunked_prefill: bool,
    enable_in_flight_batching: bool,
    prefill_token_budget: usize,
}

#[derive(Serialize)]
struct JsonSamplerConfig {
    temperature: f32,
    top_k: i64,
    top_p: f32,
    /// Where these values came from, and how they compare to the checkpoint's
    /// published `generation_config.json`. Recorded so a number lifted out of
    /// this file carries its sampling context: the engine defaults to greedy
    /// and several checkpoints publish `do_sample: true`, which makes the two
    /// runs incomparable with nothing to say so.
    provenance: engine_core::SamplingProvenance,
}

#[derive(Serialize)]
struct JsonSpecConfig {
    enabled: bool,
    /// Always `max`, the only backend; kept for result-file readers.
    backend: String,
    k: usize,
    /// The adaptive arm's candidate widths, ascending; absent on a
    /// fixed-width arm, where `k` alone says what ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    adaptive_widths: Option<Vec<usize>>,
    /// The adaptive arm's floor: the smallest widest-replica row count
    /// that may verify below `k`. Absent on a fixed-width arm.
    #[serde(skip_serializing_if = "Option::is_none")]
    adaptive_min_batch_size: Option<usize>,
    /// The configured replay length for the adaptive arm's boot cost
    /// replays, clamped per graph at run time. Absent on a fixed-width arm.
    #[serde(skip_serializing_if = "Option::is_none")]
    adaptive_cost_context_length: Option<usize>,
    spec_model_path: String,
    spec_mef_path: String,
    max_fallback_rate: f64,
    min_avg_accepted_len: f64,
    min_engagement_rate: f64,
}

#[derive(Serialize)]
struct JsonGrammarConfig {
    enabled: bool,
}

#[derive(Serialize)]
struct JsonRunConfig {
    model_id: String,
    model_path: String,
    weights_path: String,
    sampler_path: String,
    device: usize,
    seed: u64,
    max_batch_size: usize,
    max_seq_len: usize,
    /// The unified KV pool's geometry, filled in once the engine is up (the
    /// pool is sized from device memory at `initialize`): pool bytes per
    /// device, the huge page `H`, the huge page count `M` and the little pages
    /// per huge page of each leaf. Zero and empty until then. It sets the
    /// greedy near-tie outcomes, so it is what a parity reference compares.
    pool_bytes: u64,
    huge_page_bytes: u64,
    huge_pages: u64,
    leaf_ratios: Vec<(String, u32)>,
    max_new_tokens: usize,
    ignore_eos: bool,
    enable_graph_capture: bool,
    enable_prefix_caching: bool,
    request_rate: f64,
    max_concurrent_requests: usize,
    skip_first_n_requests: usize,
    skip_last_n_requests: usize,
    sampler: JsonSamplerConfig,
    scheduling: JsonSchedulingConfig,
    spec: JsonSpecConfig,
    grammar: JsonGrammarConfig,
}

#[derive(Serialize)]
struct JsonLenSummary {
    min: usize,
    p50: usize,
    p95: usize,
    p99: usize,
    max: usize,
}

#[derive(Serialize)]
struct JsonWorkloadSummary {
    source: String,
    requests: usize,
    prompt_len: JsonLenSummary,
    max_new_tokens: JsonLenSummary,
}

#[derive(Serialize)]
struct JsonRequest {
    id: u64,
    workload_idx: usize,
    prompt_len: usize,
    generated_len: usize,
    generated_tokens: Vec<i64>,
    max_new_tokens: usize,
    ttft_ms: f64,
    tpot_ms: f64,
    total_latency_ms: f64,
}

#[derive(Serialize)]
struct JsonOutput {
    config: JsonRunConfig,
    workload: JsonWorkloadSummary,
    summary: JsonSummary,
    latency_ms: JsonLatency,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_metrics: Option<JsonSpecMetrics>,
    requests: Vec<JsonRequest>,
}

fn make_len_summary(mut values: Vec<usize>) -> JsonLenSummary {
    values.sort_unstable();
    JsonLenSummary {
        min: *values.first().expect("workload is non-empty"),
        p50: percentile_usize(&values, 50.0),
        p95: percentile_usize(&values, 95.0),
        p99: percentile_usize(&values, 99.0),
        max: *values.last().expect("workload is non-empty"),
    }
}

fn make_workload_summary(workload: &[WorkloadRequest], source: String) -> JsonWorkloadSummary {
    JsonWorkloadSummary {
        source,
        requests: workload.len(),
        prompt_len: make_len_summary(workload.iter().map(|r| r.prompt_tokens.len()).collect()),
        max_new_tokens: make_len_summary(workload.iter().map(|r| r.max_new_tokens).collect()),
    }
}

/// Provenance of this run's sampling, warning on each divergence.
///
/// The warning is on the console as well as in the JSON because the JSON is
/// read after the fact and the operator is watching the console now.
fn sampling_provenance(config: &Config, model: &ModelParams) -> engine_core::SamplingProvenance {
    let published = engine_core::load_published_sampling(&config.weights_path);
    if let Some(reason) = published.unavailable_reason() {
        // Recorded as `unavailable`, not as absent: the result file must not be
        // able to claim comparability for a run whose provenance is unknown.
        warn!(
            reason,
            "the checkpoint's published sampling is unreadable, so this run cannot be \
             reported as comparable to a published number",
        );
    }
    let record = engine_core::describe_sampling(&published, &config.sampler, &model.eos_token_ids);
    for divergence in &record.divergences {
        warn!("sampling provenance: {divergence}");
    }
    let refuses_sampled = config.spec.enabled && !config.spec_capabilities(model).sampled_rows;
    if let Some(note) = engine_core::spec_sampling_note(refuses_sampled, &published) {
        warn!("{note}");
    }
    record
}

fn make_run_config(
    cli: &Cli,
    config: &Config,
    model: &ModelParams,
    sched_config: &DefaultSchedulingConfig,
) -> JsonRunConfig {
    JsonRunConfig {
        model_id: cli.model_id.clone(),
        model_path: config.model_path.clone(),
        weights_path: config.weights_path.clone(),
        sampler_path: config
            .sampler_source
            .mef_path()
            .unwrap_or_default()
            .to_owned(),
        device: cli.device,
        seed: cli.seed,
        max_batch_size: config.max_batch_size,
        max_seq_len: config.max_seq_len,
        pool_bytes: 0,
        huge_page_bytes: 0,
        huge_pages: 0,
        leaf_ratios: Vec::new(),
        max_new_tokens: config.default_max_new_tokens,
        ignore_eos: cli.ignore_eos,
        enable_graph_capture: config.enable_graph_capture,
        enable_prefix_caching: config.enable_prefix_caching,
        request_rate: cli.request_rate,
        max_concurrent_requests: cli.max_concurrent_requests,
        skip_first_n_requests: cli.skip_first_n_requests,
        skip_last_n_requests: cli.skip_last_n_requests,
        sampler: JsonSamplerConfig {
            temperature: config.sampler.temperature,
            top_k: config.sampler.top_k,
            top_p: config.sampler.top_p,
            provenance: sampling_provenance(config, model),
        },
        scheduling: JsonSchedulingConfig {
            enable_chunked_prefill: sched_config.enable_chunked_prefill,
            enable_in_flight_batching: sched_config.enable_in_flight_batching,
            prefill_token_budget: sched_config.prefill_token_budget,
        },
        spec: JsonSpecConfig {
            enabled: config.spec.enabled,
            backend: "max".to_owned(),
            k: config.spec.k,
            adaptive_widths: config.spec.adaptive_widths.clone(),
            // Resolved values, not the raw flags: the floor and cost
            // context only take effect on an adaptive arm.
            adaptive_min_batch_size: config
                .spec
                .adaptive_widths
                .is_some()
                .then(|| config.adaptive_width_floor()),
            adaptive_cost_context_length: config
                .spec
                .adaptive_widths
                .is_some()
                .then(|| config.adaptive_cost_context_length()),
            spec_model_path: config.spec.spec_model_path.clone(),
            spec_mef_path: config.spec.spec_mef_path.clone(),
            max_fallback_rate: cli.max_spec_fallback_rate,
            min_avg_accepted_len: cli.min_spec_avg_accepted_len,
            min_engagement_rate: cli.min_spec_engagement_rate,
        },
        grammar: JsonGrammarConfig {
            enabled: cli.grammar,
        },
    }
}

fn make_json_spec_metrics(metrics: SpecMetricsSnapshot) -> JsonSpecMetrics {
    JsonSpecMetrics {
        decode_batches: metrics.decode_batches,
        attempted_batches: metrics.attempted_batches,
        committed_batches: metrics.committed_batches,
        fallback_batches: metrics.fallback_count(),
        fallback_rate: metrics.fallback_rate(),
        engagement_rate: metrics.engagement_rate(),
        committed_rows: metrics.committed_rows,
        accepted_draft_tokens: metrics.accepted_draft_tokens,
        avg_accepted_len: metrics.avg_accepted_len(),
    }
}

fn validate_spec_engaged(
    metrics: Option<SpecMetricsSnapshot>,
    max_fallback_rate: f64,
    min_avg_accepted_len: f64,
    min_engagement_rate: f64,
) -> Result<(), String> {
    let Some(metrics) = metrics else {
        return Err("spec benchmark used an executor with no spec metrics".to_owned());
    };
    if metrics.committed_batches == 0 || metrics.committed_rows == 0 {
        return Err(format!(
            "spec benchmark did not commit any spec batches \
             (attempted={}, committed={}, fallback={}); refusing to report spec results",
            metrics.attempted_batches,
            metrics.committed_batches,
            metrics.fallback_count(),
        ));
    }
    let fallback_rate = metrics.fallback_rate();
    if fallback_rate > max_fallback_rate {
        return Err(format!(
            "spec fallback rate {fallback_rate:.4} exceeded gate {max_fallback_rate:.4} \
             (attempted={}, committed={}, fallback={}); refusing to report spec results",
            metrics.attempted_batches,
            metrics.committed_batches,
            metrics.fallback_count(),
        ));
    }
    let engagement_rate = metrics.engagement_rate();
    if engagement_rate < min_engagement_rate {
        return Err(format!(
            "spec engagement rate {engagement_rate:.4} below gate {min_engagement_rate:.4} \
             (decode_batches={}, attempted={}); refusing to report spec results",
            metrics.decode_batches, metrics.attempted_batches,
        ));
    }
    let avg_accepted_len = metrics.avg_accepted_len();
    if avg_accepted_len < min_avg_accepted_len {
        return Err(format!(
            "spec avg accepted length {avg_accepted_len:.4} below gate {min_avg_accepted_len:.4} \
             (committed_rows={}, accepted_draft_tokens={}); refusing to report spec results",
            metrics.committed_rows, metrics.accepted_draft_tokens,
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
struct ParityReferenceResult {
    requests: Vec<ParityReferenceRequest>,
    /// The reference run's config block (written by this harness). Used to
    /// reject comparisons whose config would itself change greedy output.
    /// Absent in hand-written / legacy references → the config guard is skipped
    /// with a warning.
    #[serde(default)]
    config: Option<ParityConfig>,
}

#[derive(Deserialize)]
struct ParityReferenceRequest {
    workload_idx: usize,
    generated_tokens: Vec<i64>,
}

/// Fields that must match between a parity reference and the current run for a
/// greedy token comparison to mean anything. KV geometry (`pool_bytes`, the
/// huge page) sets which pages a request gets, so a mismatch silently changes
/// near-tie tokens; `enable_graph_capture` is excluded because capture-vs-eager
/// is the comparison. Names mirror `JsonRunConfig`; unknown fields (including
/// the per-class fields of an older reference) are ignored.
#[derive(Deserialize, Default, PartialEq, Clone)]
struct ParityConfig {
    #[serde(default)]
    model_id: String,
    #[serde(default)]
    model_path: String,
    #[serde(default)]
    weights_path: String,
    #[serde(default)]
    sampler_path: String,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    max_batch_size: usize,
    #[serde(default)]
    max_seq_len: usize,
    /// The pool's size and huge page: zero in a reference written before the
    /// unified cache, which then has nothing to compare against.
    #[serde(default)]
    pool_bytes: u64,
    #[serde(default)]
    huge_page_bytes: u64,
    /// Prefix caching changes which pages a request gets and so page layout.
    #[serde(default)]
    enable_prefix_caching: bool,
    #[serde(default)]
    sampler: ParitySamplerConfig,
    #[serde(default)]
    spec: ParitySpecConfig,
}

#[derive(Deserialize, Default, PartialEq, Clone)]
struct ParitySamplerConfig {
    /// A non-greedy *reference* (temperature != 0) would make the token compare
    /// meaningless; `main()` only rejects a non-greedy *current* run, so guard
    /// the reference here. `top_k`/`top_p` are omitted — greedy ignores them.
    #[serde(default)]
    temperature: f32,
}

#[derive(Deserialize, Default, PartialEq, Clone)]
struct ParitySpecConfig {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    backend: String,
    #[serde(default)]
    k: usize,
    #[serde(default)]
    spec_model_path: String,
    #[serde(default)]
    spec_mef_path: String,
}

impl ParityConfig {
    /// Human-readable list of fields that differ from `current` (empty = match).
    /// `self` is the reference; `current` is this run.
    fn diff(&self, current: &ParityConfig) -> Vec<String> {
        let mut d = Vec::new();
        if self.model_id != current.model_id {
            d.push(format!(
                "model_id: reference={:?} current={:?}",
                self.model_id, current.model_id
            ));
        }
        // A spec run serves from its fused spec MEF alone, so against a
        // non-spec reference its graph and sampler differ by construction.
        let same_spec = self.spec.enabled == current.spec.enabled;
        if same_spec && self.model_path != current.model_path {
            d.push(format!(
                "model_path: reference={:?} current={:?}",
                self.model_path, current.model_path
            ));
        }
        if self.weights_path != current.weights_path {
            d.push(format!(
                "weights_path: reference={:?} current={:?}",
                self.weights_path, current.weights_path
            ));
        }
        if same_spec && self.sampler_path != current.sampler_path {
            d.push(format!(
                "sampler_path: reference={:?} current={:?}",
                self.sampler_path, current.sampler_path
            ));
        }
        if self.seed != current.seed {
            d.push(format!(
                "seed: reference={} current={}",
                self.seed, current.seed
            ));
        }
        if self.max_batch_size != current.max_batch_size {
            d.push(format!(
                "max_batch_size: reference={} current={}",
                self.max_batch_size, current.max_batch_size
            ));
        }
        if self.max_seq_len != current.max_seq_len {
            d.push(format!(
                "max_seq_len: reference={} current={}",
                self.max_seq_len, current.max_seq_len
            ));
        }
        // A reference without the unified geometry (zero) has nothing to compare.
        for (name, reference, now) in [
            ("pool_bytes", self.pool_bytes, current.pool_bytes),
            (
                "huge_page_bytes",
                self.huge_page_bytes,
                current.huge_page_bytes,
            ),
        ] {
            if reference != 0 && now != 0 && reference != now {
                d.push(format!("{name}: reference={reference} current={now}"));
            }
        }
        if self.enable_prefix_caching != current.enable_prefix_caching {
            d.push(format!(
                "enable_prefix_caching: reference={} current={}",
                self.enable_prefix_caching, current.enable_prefix_caching
            ));
        }
        // Config provenance: any nonzero temperature delta means the reference (or
        // run) was not greedy. Epsilon compare avoids the float-equality lint.
        if (self.sampler.temperature - current.sampler.temperature).abs() > f32::EPSILON {
            d.push(format!(
                "sampler.temperature: reference={} current={}",
                self.sampler.temperature, current.sampler.temperature
            ));
        }
        // `spec.*` is intentionally not compared, mirroring
        // `enable_graph_capture`: spec-vs-baseline is a comparison this check
        // exists to enable (the README's "greedy baseline JSON run, followed
        // by an MTP run with --parity-reference-result"). Greedy-acceptance
        // spec commits exactly the target's greedy tokens, so spec config is
        // the mechanism under test, not a confound; batch-composition tie
        // flips are what `--parity-tolerance` is for.
        d
    }
}

fn validate_greedy_parity(
    results: &[RequestMetrics],
    reference_path: &str,
    tolerance: f64,
    current_config: &ParityConfig,
) -> Result<(), String> {
    // `tolerance` is a fraction of diverging requests; reject nonsense values
    // (NaN/inf or outside [0, 1]) so an accidental `--parity-tolerance 10` does
    // not silently pass every mismatch.
    if !(0.0..=1.0).contains(&tolerance) {
        return Err(format!(
            "--parity-tolerance must be a fraction in [0.0, 1.0], got {tolerance}"
        ));
    }
    let bytes = fs::read(reference_path)
        .map_err(|err| format!("failed to read parity reference {reference_path}: {err}"))?;
    let reference: ParityReferenceResult = serde_json::from_slice(&bytes).map_err(|err| {
        format!("failed to parse parity reference {reference_path}; expected engine-benchmark JSON with generated_tokens: {err}")
    })?;
    // Guard against the silent KV-size / model confound: a greedy token
    // comparison is only meaningful if the reference and current run share the
    // config that determines greedy output. Fail loudly with the exact differing
    // fields rather than reporting a phantom token "divergence".
    match &reference.config {
        Some(ref_config) => {
            let diffs = ref_config.diff(current_config);
            if !diffs.is_empty() {
                return Err(format!(
                    "parity reference config differs from the current run, so a greedy token \
                     comparison is invalid (these fields change greedy output). Regenerate the \
                     reference with matching config or align the flags. Differing fields: {}",
                    diffs.join("; ")
                ));
            }
            if ref_config.spec.enabled != current_config.spec.enabled {
                info!(
                    "parity: spec-vs-baseline comparison (reference spec.enabled={}, current \
                     spec.enabled={}); greedy acceptance should reproduce the baseline tokens — \
                     batch-composition tie flips are what --parity-tolerance is for",
                    ref_config.spec.enabled, current_config.spec.enabled
                );
            }
        }
        None => {
            warn!(
                "parity reference {reference_path} has no config block (legacy/hand-written); \
                 cannot verify matched KV geometry / model / spec config — the comparison may be \
                 invalid if the reference was generated with different settings"
            );
        }
    }
    let mut reference_by_idx: HashMap<usize, Vec<i64>> = HashMap::new();
    for req in reference.requests {
        if reference_by_idx
            .insert(req.workload_idx, req.generated_tokens)
            .is_some()
        {
            return Err(format!(
                "parity reference has duplicate workload_idx {}",
                req.workload_idx
            ));
        }
    }
    if reference_by_idx.len() != results.len() {
        return Err(format!(
            "parity reference request count {} does not match current result count {}",
            reference_by_idx.len(),
            results.len()
        ));
    }
    // Collect every diverging request rather than aborting on the first. An
    // abort-on-first-mismatch check reports a single workload_idx and hides the
    // true divergence rate and its distribution across token positions, which
    // matters when diagnosing systematic (vs flaky) spec-decode divergence.
    let mut mismatches: Vec<ParityMismatch> = Vec::new();
    for result in results {
        let Some(expected) = reference_by_idx.get(&result.workload_idx) else {
            return Err(format!(
                "parity reference missing workload_idx {}",
                result.workload_idx
            ));
        };
        if expected != &result.generated_tokens {
            let first_diff = expected
                .iter()
                .zip(result.generated_tokens.iter())
                .position(|(a, b)| a != b)
                .or_else(|| {
                    (expected.len() != result.generated_tokens.len())
                        .then_some(expected.len().min(result.generated_tokens.len()))
                });
            mismatches.push(ParityMismatch {
                workload_idx: result.workload_idx,
                first_diff_token: first_diff,
                reference_len: expected.len(),
                current_len: result.generated_tokens.len(),
            });
        }
    }
    if mismatches.is_empty() {
        return Ok(());
    }
    mismatches.sort_by_key(|m| m.workload_idx);
    let total = results.len();
    let n = mismatches.len();
    // Histogram of first-diverging token index: a tight cluster at one index is
    // the signature of a systematic bug; a spread is the signature of a race.
    let mut token_hist: BTreeMap<Option<usize>, usize> = BTreeMap::new();
    for m in &mismatches {
        *token_hist.entry(m.first_diff_token).or_default() += 1;
    }
    let hist_summary = token_hist
        .iter()
        .map(|(tok, count)| format!("tok{tok:?}:{count}"))
        .collect::<Vec<_>>()
        .join(", ");
    let detail = mismatches
        .iter()
        .map(|m| {
            format!(
                "idx {} @tok {:?} (ref_len={}, cur_len={})",
                m.workload_idx, m.first_diff_token, m.reference_len, m.current_len
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let rate = n as f64 / total as f64;
    let body = format!(
        "{n}/{total} requests diverge (rate {rate:.4}, tolerance {tolerance:.4}). first-diff histogram: [{hist_summary}]. {detail}"
    );
    if rate <= tolerance {
        // Within the configured numerical-noise tolerance: surface it loudly so
        // the divergence is never silent, but do not fail the run.
        warn!("greedy parity within tolerance: {body}");
        Ok(())
    } else {
        // Keep the "greedy parity mismatch" prefix: existing CI/scripts grep it.
        Err(format!("greedy parity mismatch: {body}"))
    }
}

/// One diverging request from a greedy-parity check.
struct ParityMismatch {
    workload_idx: usize,
    /// Index of the first token that differs from the reference, or `None`
    /// when the only difference is generated length.
    first_diff_token: Option<usize>,
    reference_len: usize,
    current_len: usize,
}

fn write_json_results(
    results: &[RequestMetrics],
    agg: &AggregateMetrics,
    path: &str,
    run_config: JsonRunConfig,
    workload_summary: JsonWorkloadSummary,
    spec_metrics: Option<SpecMetricsSnapshot>,
) {
    let pct = |mn, med, p90, p95, p99| JsonPercentiles {
        mean: mn,
        median: med,
        p90,
        p95,
        p99,
    };
    let out = JsonOutput {
        config: run_config,
        workload: workload_summary,
        summary: JsonSummary {
            total_requests: agg.total_requests,
            duration_ms: agg.duration_ms,
            total_input_tokens: agg.total_input_tokens,
            total_output_tokens: agg.total_output_tokens,
            request_throughput: agg.request_throughput,
            output_throughput: agg.output_throughput,
            input_throughput: agg.input_throughput,
        },
        latency_ms: JsonLatency {
            ttft: pct(
                agg.ttft_mean,
                agg.ttft_median,
                agg.ttft_p90,
                agg.ttft_p95,
                agg.ttft_p99,
            ),
            tpot: pct(
                agg.tpot_mean,
                agg.tpot_median,
                agg.tpot_p90,
                agg.tpot_p95,
                agg.tpot_p99,
            ),
            total: pct(
                agg.lat_mean,
                agg.lat_median,
                agg.lat_p90,
                agg.lat_p95,
                agg.lat_p99,
            ),
        },
        spec_metrics: spec_metrics.map(make_json_spec_metrics),
        requests: results
            .iter()
            .map(|m| JsonRequest {
                id: m.id.0,
                workload_idx: m.workload_idx,
                prompt_len: m.prompt_len,
                generated_len: m.generated_len,
                generated_tokens: m.generated_tokens.clone(),
                max_new_tokens: m.max_new_tokens,
                ttft_ms: m.ttft_ms,
                tpot_ms: m.tpot_ms,
                total_latency_ms: m.total_latency_ms,
            })
            .collect(),
    };
    let json = match serde_json::to_string_pretty(&out) {
        Ok(s) => s,
        Err(e) => {
            error!("Failed to serialize results: {e}");
            return;
        }
    };
    if let Err(e) = fs::write(path, format!("{json}\n")) {
        error!("Failed to write result file {path}: {e}");
        return;
    }
    info!("[Benchmark] Results written to {path}");
}

// ---------------------------------------------------------------------------
// Entry-point
// ---------------------------------------------------------------------------

/// Register the run's identity for every later digest: model, build, hardware
/// and the *resolved* serving configuration.
///
/// Anything the engine can resolve differently from what was asked for comes
/// from `Config`, not from the CLI: graph capture and prefix caching are engine
/// defaults that the flags only *request*, and capture can be relaxed off at
/// startup. Reading those from the CLI reported `device_graph_capture: false` on
/// runs that captured 125 graphs and replayed every step, and `mach_deep.py
/// diff` gates comparability on that field, so the mislabel let a
/// capture-on/capture-off A/B pass as though the two runs matched. The
/// scheduling flags are what the CLI says because nothing downstream overrides
/// them.
fn digest_run_info(cli: &Cli, config: &Config) -> engine_telemetry::digest::RunInfo {
    use engine_telemetry::digest::schema::{BuildInfo, HwInfo, RunFlags, RunInfo};

    RunInfo {
        model_id: Some(cli.model_id.clone()),
        build: BuildInfo {
            profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .to_string(),
            // No `otel` feature on this crate: the offline harness has no
            // collector to export to. `provenance` says so per digest.
            features: Vec::new(),
            engine_sha: option_env!("MACH_ENGINE_SHA").map(ToString::to_string),
        },
        hw: HwInfo {
            device_count: if cli.devices.is_empty() {
                1
            } else {
                cli.devices.len()
            },
            ..Default::default()
        },
        flags: RunFlags {
            device_graph_capture: config.enable_graph_capture,
            overlap: config.overlap_enabled,
            in_flight_batching: cli.enable_in_flight_batching && !cli.no_enable_in_flight_batching,
            chunked_prefill: cli.chunked_prefill(),
            prefix_caching: config.enable_prefix_caching,
            expert_parallel: config.ep_enabled,
            spec: config.spec.enabled.then(|| cli.spec_algorithm.clone()),
            max_batch_size: cli.max_batch_size,
            max_length: cli.max_seq_len,
            dkv_endpoint_configured: !cli.dkv_endpoint.is_empty(),
        },
    }
}

/// Summarize the run into a profile digest, folding in a kernel capture when one
/// was armed. Failures are logged rather than failing the benchmark: the
/// measurement already succeeded, and losing its summary must not lose its
/// results.
fn write_profile_digest(path: &std::path::Path, kernel_capture: bool) {
    // A capture armed during the run only materializes on disk at the end, so
    // ingest it now rather than leaving the device section empty. Only when this
    // run armed one: the path is shared across runs, and summarizing a file this
    // run did not write is worse than reporting no device section at all.
    let trace = engine_telemetry::kernel_export::configured_trace_path();
    if kernel_capture
        && trace.exists()
        && let Err(e) = engine_telemetry::gpu::ingest_trace_file(&trace)
    {
        warn!(
            "could not summarize the kernel capture at {}: {e}",
            trace.display()
        );
    }

    let Some(registry) = engine_telemetry::prometheus::installed_registry() else {
        warn!("no metrics registry; skipping the profile digest");
        return;
    };
    let digest = engine_telemetry::digest::build(&registry);
    match std::fs::write(path, engine_telemetry::digest::to_json(&digest)) {
        Ok(()) => info!("wrote profile digest to {}", path.display()),
        Err(e) => warn!("could not write {}: {e}", path.display()),
    }
}

fn main() -> process::ExitCode {
    // Set host-JIT Mojo lib paths before any thread (tracing subscriber below,
    // engine worker threads later) reads the environment: mutating process env
    // after threads exist races env readers on Unix.
    engine_rt::ensure_mojo_jit_lib_paths();

    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    // The benchmark records the same instruments the server does, but without a
    // meter provider they go nowhere. Install one up front so `--profile-digest`
    // has something to summarize.
    if !cli.profile_digest.is_empty()
        && let Err(e) = engine_telemetry::prometheus::install_meter_provider()
    {
        error!("failed to install the meter provider that --profile-digest reports through: {e}");
        return process::ExitCode::from(1);
    }

    if cli.request_rate.is_nan() || cli.request_rate.is_infinite() || cli.request_rate < 0.0 {
        error!(
            "--request-rate must be a finite non-negative number (got {}); 0 = burst all at once",
            cli.request_rate
        );
        return process::ExitCode::from(1);
    }
    if let Err(err) = validate_spec_flags(&cli) {
        error!("{err}");
        return process::ExitCode::from(1);
    }
    let grammar_spec = match resolve_grammar(&cli) {
        Ok(spec) => spec,
        Err(err) => {
            error!("{err}");
            return process::ExitCode::from(1);
        }
    };
    // A default build compiles out dKV bring-up, so a configured endpoint would
    // silently benchmark the local-only path. Reject it rather than measure a
    // tier this binary cannot provide.
    #[cfg(not(feature = "dkv"))]
    if !cli.dkv_endpoint.is_empty() {
        error!(
            "--dkv-endpoint was set but this binary was built without the `dkv` \
             feature; rebuild with `--features dkv` or omit the endpoint"
        );
        return process::ExitCode::from(1);
    }
    if cli.workload.is_empty() && cli.dataset.is_empty() {
        error!("Provide either --workload <path> or --dataset-name random");
        return process::ExitCode::from(1);
    }
    if !cli.workload.is_empty() && !cli.dataset.is_empty() {
        error!("--workload and --dataset-name are mutually exclusive");
        return process::ExitCode::from(1);
    }

    let (workload, workload_source): (Vec<WorkloadRequest>, String) = if cli.dataset.is_empty() {
        let path = resolve_path(&cli.workload);
        info!("[Benchmark] Loading workload: {path}");
        (load_workload(&path), format!("file:{path}"))
    } else if cli.dataset == "random" {
        info!(
            "[Benchmark] Generating random workload: {} requests, input={} output={}",
            cli.num_requests, cli.input_len, cli.output_len
        );
        (
            generate_random_workload(cli.num_requests, cli.input_len, cli.output_len, cli.seed),
            format!(
                "dataset:random,num_requests={},input_len={},output_len={},seed={}",
                cli.num_requests, cli.input_len, cli.output_len, cli.seed
            ),
        )
    } else {
        error!(
            "Unsupported --dataset-name value '{}'; only 'random' generates a \
             workload inline. Pre-generate a workload file with \
             tools/offline-benchmark/generate_workload.py and pass it via \
             --workload <file>.",
            cli.dataset
        );
        return process::ExitCode::from(1);
    };

    if workload.is_empty() {
        error!("No valid requests in workload");
        return process::ExitCode::from(1);
    }
    print_workload_summary(&workload);

    // A `.m` pipeline artifact boots through engine-cli's artifact path: the
    // artifact carries the graphs, the KV layout, the tokenizer and the
    // block-diffusion contract, so there is no registry entry to resolve and
    // no MEF-sidecar pair to check. The benchmark's chunked-prefill,
    // prefix-caching, capture and overlap choices pass through, and the boot
    // refuses the ones the artifact's serving mode cannot honor by name.
    if engine_core::pipeline_artifact::PipelineArtifact::is_artifact_path(std::path::Path::new(
        &resolve_path(&cli.model),
    )) {
        return benchmark_from_artifact(&cli, &workload, grammar_spec.as_ref());
    }
    let Some(mut model_params) = params_for_id(&cli.model_id) else {
        error!("Unknown model-id '{}'", cli.model_id);
        return process::ExitCode::from(1);
    };
    // Under spec decode the fused MEF declares the drafter's own KV group
    // beyond the base graph's; append it before the dtype override so
    // --kv-cache-dtype covers it too — unless the group pins its dtype
    // (a drafter that exports its own storage dtype must not be rewritten).
    let spec_algorithm = SpecAlgorithm::parse(&cli.spec_algorithm)
        .expect("clap value_parser restricts --spec-algorithm to known algorithms");
    let mut has_draft_groups = false;
    let draft_groups = cli
        .spec
        .then(|| engine_core::model_registry::spec_draft_kv_groups(&cli.model_id, spec_algorithm))
        .filter(|groups| !groups.is_empty());
    if let Some(drafts) = draft_groups {
        has_draft_groups = true;
        model_params.kv_cache_configs.extend(drafts);
    }
    if let Some(name) = cli.kv_cache_dtype.as_deref()
        && let Err(e) = model_params.apply_kv_cache_format(name)
    {
        error!("--kv-cache-dtype {name}: {e}");
        return process::ExitCode::from(1);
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
            error!("{e}");
            return process::ExitCode::from(1);
        }
    }

    // A spec run loads no base executable: its --model is the fused spec MEF.
    let model_path = if cli.spec {
        String::new()
    } else {
        resolve_path(&cli.model)
    };

    // Check the fused spec MEF: the algorithm, K, block size and draft KV
    // dtype it was exported with are unrecoverable from the artifact, and a
    // mismatch on any of them measures wrong output rather than crashing.
    let mut spec_ring_rollback = false;
    if cli.spec {
        let draft_kv_dtype = spec_draft_group_idx
            .and_then(|i| model_params.kv_cache_configs[i].kv_cache_format_name());
        let sidecar = engine_core::config::check_spec_mef_sidecar_for_model(
            &cli.model_id,
            &resolve_path(cli.spec_mef_path()),
            spec_algorithm,
            cli.num_speculative_tokens.k(),
            draft_kv_dtype,
        );
        match sidecar {
            Err(e) => {
                error!("{e}");
                return process::ExitCode::from(1);
            }
            // The sidecar names the state-tail layout the graph binds, as in
            // engine-cli; the export sizes its ring to the verify window.
            Ok(ring) => {
                spec_ring_rollback = ring;
                if ring && let Some(pool) = model_params.state_pool.as_mut() {
                    pool.ring = pool
                        .ring
                        .map(|r| r.fitted_to_window(cli.num_speculative_tokens.k() + 1));
                }
            }
        }
    }

    // On unless refused, matching engine-cli: the harness should measure the
    // configuration the engine actually ships with. A pooled model whose pool
    // cannot carry prefix caching has it refused by `Config::validate_for_model`,
    // so that DEFAULT is dropped here rather than panicking init; asked for by
    // name, it keeps the refusal.
    let enable_graph_capture = !cli.no_device_graph_capture;
    let enable_prefix_caching = !cli.no_enable_prefix_caching
        && (cli.enable_prefix_caching || !Config::prefix_caching_blocked_by(&model_params));
    if !cli.no_enable_prefix_caching && !enable_prefix_caching {
        info!(
            "engine-benchmark: prefix caching disabled by default: '{}' declares a \
             recurrent state pool",
            cli.model_id
        );
    }

    // Only resolve a path the user gave: `resolve_path("")` is the bazel working
    // directory, which would read as an explicit sampler.
    let explicit_sampler = (!cli.sampler.is_empty()).then(|| resolve_path(&cli.sampler));
    let sampler_source =
        match SamplerSource::resolve(explicit_sampler.as_deref(), cli.no_sampler, cli.spec) {
            Ok(source) => source,
            Err(e) => {
                eprintln!("{e}");
                return process::ExitCode::FAILURE;
            }
        };

    let mut config = Config {
        model_path: model_path.clone(),
        weights_path: resolve_path(&cli.weights),
        pipeline_draft_weights: None,
        sampler_source,
        max_batch_size: cli.max_batch_size,
        device_memory_utilization: cli.device_memory_utilization,
        kv_jenga_max_padding_fraction: cli.kv_jenga_max_padding_fraction,
        hisparse_host_bytes: None,
        max_seq_len: cli.max_seq_len,
        // Windowed ring sized to one full prefill chunk (see engine-cli).
        ring_prefill_width: cli.prefill_token_budget,
        default_max_new_tokens: cli.max_new_tokens,
        // The offline benchmark submits text-only workloads here, so the
        // executor keeps its zero-length image-embedding placeholders.
        max_image_embedding_rows: 0,
        encoder_pulls_required: false,
        vision_mef_path: String::new(),
        vision_landing_bytes: 0,
        max_vision_cache_bytes: 0,
        device_vision_cache: false,
        vision_encoder_reserve_bytes: None,
        diffusion: None,
        block_diffusion: None,
        enable_graph_capture,
        per_input_staging: false,
        dp_prefill_max_hold_us: Config::default().dp_prefill_max_hold_us,
        dp_prefill_balance_threshold: Config::default().dp_prefill_balance_threshold,
        decode_priority_kv_pct: Config::default().decode_priority_kv_pct,
        max_pending_tier_lookups: Config::default().max_pending_tier_lookups,
        grammar_park_timeout_secs: Config::default().grammar_park_timeout_secs,
        grammar_cache_max_bytes: Config::default().grammar_cache_max_bytes,
        decode_stall_timeout_secs: Config::default().decode_stall_timeout_secs,
        // The benchmark submits its whole workload up front; shedding any of
        // it would skew the run.
        max_queue_size: 0,
        enable_prefix_caching,
        // The offline benchmark is text-only, so the media policy never
        // applies; keep the engine default.
        gpu_ordinal: cli.device,
        device_ordinals: cli.devices.clone(),
        release_weight_pages: Config::default().release_weight_pages,
        sampler: SamplerConfig {
            repetition_penalty: 1.0,
            temperature: cli.temperature,
            top_k: cli.top_k,
            top_p: cli.top_p,
            min_p: 0.0,
            seed: cli.seed,
            thinking_temperature: None,
        },
        spec: resolve_spec(&cli, spec_ring_rollback),
        synthetic_acceptance_length: None,
        // `--overlap` requests overlap; the engine decides capability (helper
        // MEFs loaded) and, for spec runs, whether the spec realize helpers are
        // wired. Spec-overlap engages automatically when capable, else the run
        // stays synchronous.
        overlap_enabled: cli.overlap,
        overlap_defaulted: false,
        // Normalize like model/sampler/spec paths so relative helper paths
        // resolve consistently under `bazel run` (not against the runfiles dir).
        overlap_realize_inplace_mef_path: if cli.overlap_realize_inplace_mef.is_empty() {
            String::new()
        } else {
            resolve_path(&cli.overlap_realize_inplace_mef)
        },
        overlap_update_cache_lengths_mef_path: if cli.overlap_update_cache_lengths_mef.is_empty() {
            String::new()
        } else {
            resolve_path(&cli.overlap_update_cache_lengths_mef)
        },
        overlap_realize_drafts_mef_path: if cli.overlap_realize_drafts_mef.is_empty() {
            String::new()
        } else {
            resolve_path(&cli.overlap_realize_drafts_mef)
        },
        overlap_realize_spec_tokens_mef_path: if cli.overlap_realize_spec_tokens_mef.is_empty() {
            String::new()
        } else {
            resolve_path(&cli.overlap_realize_spec_tokens_mef)
        },
        overlap_spec_realize_inplace_mef_path: if cli.overlap_spec_realize_inplace_mef.is_empty() {
            String::new()
        } else {
            resolve_path(&cli.overlap_spec_realize_inplace_mef)
        },
        overlap_spec_feed_auto: false,
        overlap_spec_realize_mixed_inplace_mef_path: String::new(),
        overlap_mixed_batches: false,
        ep_enabled: cli.ep,
        ep_graph_capture_supported: engine_core::config::ep_graph_capture_supported(
            &model_params,
            cli.spec && cli.spec_algorithm == "dspark",
        ),
        ep_init_mef_path: if cli.ep_init_mef.is_empty() {
            String::new()
        } else {
            resolve_path(&cli.ep_init_mef)
        },
        ep_idle_step: cli.ep_idle_step,
        eplb: None,
        eplb_expert_load: None,
        dkv_endpoint: (!cli.dkv_endpoint.is_empty()).then(|| cli.dkv_endpoint.clone()),
        dkv_load_bounds: engine_core::DkvLoadBounds {
            timeout_ms: (cli.dkv_load_timeout_ms > 0).then_some(cli.dkv_load_timeout_ms),
            ..Default::default()
        },
        dkv_plan_ttl_ms: (cli.dkv_plan_ttl_ms > 0).then_some(cli.dkv_plan_ttl_ms),
        dkv_overlap_peer_lookups: cli.dkv_overlap_peer_lookups,
        dkv_offload_peer_loads: cli.dkv_offload_peer_loads,
        dkv_sequence_major_striping: false,
        dkv_recurrent_state: cli.dkv_recurrent_state,
        enable_dp_cross_replica_prefix_copy: true,
        // The offline benchmark runs on the devices it is given: no host/disk
        // tier behind its KV pool.
        host_tier: None,
        // The offline benchmark runs one engine; it neither exports nor imports.
        disagg: engine_core::disagg::DisaggConfig::default(),
        spec_mef_caps: engine_core::config::SpecMefCapabilitiesCache::default(),
        enable_spec_decode_mixed_batches: false,
        num_speculative_tokens_mixed_batch: None,
        num_speculative_tokens_per_batch_size: cli.num_speculative_tokens_per_batch_size.clone(),
        adaptive_speculative_min_batch_size: cli.adaptive_speculative_min_batch_size,
        adaptive_speculative_cost_context_length: cli.adaptive_speculative_cost_context_length,
    };

    if let Some(reason) =
        config.relax_default_graph_capture(&model_params, cli.device_graph_capture)
    {
        if cli.device_graph_capture {
            // Louder here than the info line below, and louder than it would
            // be in a server: a benchmark comparing capture against no
            // capture would otherwise report two runs of the same arm.
            warn!(
                "engine-benchmark: --device-graph-capture dropped: {reason} cannot \
                 capture; this run measures the uncaptured path"
            );
        } else {
            info!("engine-benchmark: device graph capture disabled: {reason} cannot capture");
        }
    }

    // After capture is settled: which helpers a boot loads depends on it.
    let helper_model = if config.executable_load().loads_base() {
        PathBuf::from(&model_path)
    } else {
        PathBuf::from(resolve_path(cli.spec_mef_path()))
    };
    overlap_helpers::fill(&mut config, &helper_model, &model_params);
    engine_rt::overlap_executor::drop_foreign_auto_feed(&mut config, &model_params);

    // The graph is built for one shape; a run at another measures nothing.
    let routed_expert_budget = routed_expert_budget(&cli, &config);
    let shapes = if config.executable_load().loads_base() {
        engine_core::config::check_mef_runtime_shapes_for_model(
            &model_path,
            cli.max_batch_size,
            cli.max_seq_len,
            &model_params,
            cli.devices.len().max(1),
            cli.kv_cache_dtype.as_deref(),
            cli.state_pool_dtype.as_deref(),
            &routed_expert_budget,
        )
    } else {
        engine_core::config::check_spec_mef_runtime_shapes_for_model(
            &resolve_path(cli.spec_mef_path()),
            cli.max_batch_size,
            cli.max_seq_len,
            &model_params,
            cli.devices.len().max(1),
            cli.kv_cache_dtype.as_deref(),
            cli.state_pool_dtype.as_deref(),
            &routed_expert_budget,
        )
    };
    if let Err(e) = shapes {
        error!("{e}");
        return process::ExitCode::from(1);
    }

    // Shared config invariants, ahead of every other pre-boot check like
    // engine-cli runs them. `Engine::initialize` enforces them too, but as an
    // `expect`: a harness run whose flags do not describe a servable engine
    // should say which flag, not print a panic over a benchmark's output.
    if let Err(e) = config.validate() {
        error!("{e}");
        return process::ExitCode::from(1);
    }

    // Under --ep the EP registry axis governs multi-device serving
    // (attention TP=N + experts EP=N); validate_ep_compatibility below
    // rejects a non-ep_servable model.
    if let Some(n) = config.multi_device_unsupported()
        && !is_tp_servable(&cli.model_id)
        && !config.ep_enabled
    {
        error!(
            "multi-device serving (--devices with {n} ordinals) is not supported for model \
             '{}'; its tensor-parallel ABI is not verified",
            cli.model_id
        );
        return process::ExitCode::from(1);
    }

    if let Err(e) = config.validate_ep_compatibility(&model_params) {
        error!("expert-parallel configuration rejected: {e}");
        return process::ExitCode::from(1);
    }

    // Before anything that loads: a mistyped path should not cost a weight upload.
    if let Err(e) = config.validate_artifact_paths() {
        error!("{e}");
        return process::ExitCode::from(1);
    }

    // ring_prefill_width is a per-row prefill cap only for windowed models;
    // non-windowed models must stay uncapped (mirror engine-cli).
    let windowed = model_params
        .kv_cache_configs
        .iter()
        .any(|kv| kv.sliding_window().is_some());
    let prefill_token_budget = cli.prefill_token_budget;
    let sched_config = DefaultSchedulingConfig {
        enable_chunked_prefill: cli.chunked_prefill(),
        enable_in_flight_batching: cli.enable_in_flight_batching
            && !cli.no_enable_in_flight_batching,
        prefill_token_budget,
        ring_prefill_width: if windowed {
            config.ring_prefill_width
        } else {
            usize::MAX
        },
        ..DefaultSchedulingConfig::default()
    };
    if let Err(err) = validate_spec_runtime_guards(&config, &model_params, &sched_config) {
        error!("{err}");
        return process::ExitCode::from(1);
    }
    let json_run_config = make_run_config(&cli, &config, &model_params, &sched_config);
    let json_workload_summary = make_workload_summary(&workload, workload_source);

    // Reject impossible skip windows early: percentiles need at least
    // one measured request. Mirror C++ `BenchmarkEngine.cpp:1286`.
    if cli.skip_first_n_requests + cli.skip_last_n_requests >= workload.len() {
        error!(
            "--skip-first-n-requests ({}) + --skip-last-n-requests ({}) >= num requests ({}); no measured window",
            cli.skip_first_n_requests,
            cli.skip_last_n_requests,
            workload.len()
        );
        return process::ExitCode::from(1);
    }

    let require_spec_engagement = config.spec.enabled;
    // The zero-commit refusal below is unconditional, but the rate gates
    // default off, so a run that speculates on one batch in a thousand passes.
    // Say so rather than letting the number be quoted as a spec measurement.
    if require_spec_engagement && cli.min_spec_engagement_rate <= 0.0 {
        warn!(
            "spec engagement is reported but not gated: pass \
             --min-spec-engagement-rate to fail a run whose speculation rarely engages",
        );
    }
    let sampler_temperature = config.sampler.temperature;
    // Built while the config is still here; registered after initialize, which
    // is what lets it carry the resolved admission limits.
    let run_info = digest_run_info(&cli, &config);
    // Load the kernel-capture backend. A no-op unless MODULAR_MACH_ENABLE_KINETO
    // permits it and a plugin is findable, but without it arming is a no-op
    // whatever the environment says -- the offline path had no way to record a
    // kernel trace at all, so the digest's device section was always absent.
    engine_rt::profiling::init_backend();
    let mut engine = Engine::new(config, model_params);
    engine.initialize(None, Some(DefaultSchedulingPolicy::new(sched_config)));

    benchmark_from_engine(
        &cli,
        engine,
        run_info,
        json_run_config,
        json_workload_summary,
        &workload,
        grammar_spec.as_ref(),
        sampler_temperature,
        require_spec_engagement,
    )
}

/// Drives the booted engine through the workload and reports the results.
///
/// Both boot paths converge here: the legacy `Engine::new` path and the
/// pipeline-artifact path (`engine-cli`'s `boot_engine`), which skips
/// `initialize` because the artifact boot built, allocated and warmed every
/// part itself.
#[allow(clippy::too_many_arguments)]
fn benchmark_from_engine(
    cli: &Cli,
    mut engine: Engine,
    run_info: engine_telemetry::digest::RunInfo,
    mut json_run_config: JsonRunConfig,
    json_workload_summary: JsonWorkloadSummary,
    workload: &[WorkloadRequest],
    grammar_spec: Option<&GrammarSpec>,
    sampler_temperature: f32,
    require_spec_engagement: bool,
) -> process::ExitCode {
    // The pool is sized from device memory at `initialize`: record the geometry
    // it settled on in the result file (`pool_bytes`, the huge page, and the
    // little pages per huge page of each leaf), which is what a parity
    // reference compares. Registering the run identity here rather than before
    // `initialize` keeps `set_run_info` first-value semantics intact.
    if let Some(pool) = engine.kv_pool_summary() {
        info!(
            pool_bytes = pool.pool_bytes,
            huge_page_bytes = pool.huge_page_bytes,
            huge_pages = pool.huge_pages,
            leaf_ratios = ?pool.leaf_ratios,
            "[Benchmark] unified KV pool geometry"
        );
        json_run_config.pool_bytes = pool.pool_bytes;
        json_run_config.huge_page_bytes = pool.huge_page_bytes;
        json_run_config.huge_pages = pool.huge_pages;
        json_run_config.leaf_ratios = pool.leaf_ratios;
    }
    engine_telemetry::digest::set_run_info(run_info);

    if let Some(spec) = grammar_spec {
        info!(
            "[Benchmark] Grammar sampling enabled (every request): {} (sampler grammar-capable: {})",
            spec.grammar,
            engine.sampler_supports_grammar()
        );
    }

    info!(
        "[Benchmark] Running {} requests at rate={}{}...",
        workload.len(),
        if cli.request_rate > 0.0 {
            format!("{:.2}", cli.request_rate)
        } else {
            "inf".to_string()
        },
        if cli.overlap { ", overlap" } else { "" }
    );
    if cli.kernel_capture {
        if !engine_telemetry::digest::doctor::kineto_enabled_by_env() {
            warn!(
                "--kernel-capture: MODULAR_MACH_ENABLE_KINETO is not set to 1, so the profiler \
                 plugin was never loaded and this run will record nothing"
            );
        }
        // A trace at the configured path outlives the run that wrote it, and
        // `write_profile_digest` ingests whatever is there — so a later
        // benchmark, including one without `--kernel-capture`, could fold a
        // previous run's kernels into its digest. Clear it before arming.
        let trace = engine_telemetry::kernel_export::configured_trace_path();
        if trace.exists()
            && let Err(e) = std::fs::remove_file(&trace)
        {
            warn!(
                "could not clear the stale kernel trace at {}: {e}; the digest may \
                 summarize kernels from an earlier run",
                trace.display()
            );
        }
        // Arm here, not at startup: the engine is initialized and warm, so the
        // trace covers the measured window rather than weight upload and the
        // per-shape graph captures. The loop's own `ensure_recording` starts the
        // backend on the thread that owns the CUDA context.
        engine_rt::profiling::enable();
        info!(
            "[Benchmark] kernel capture armed; trace will be written to {}",
            engine_telemetry::kernel_export::configured_trace_path().display()
        );
    }

    let (results, agg) = run_benchmark(
        &mut engine,
        workload,
        cli.request_rate,
        cli.seed,
        cli.ignore_eos,
        cli.max_concurrent_requests,
        cli.skip_first_n_requests,
        cli.skip_last_n_requests,
        grammar_spec,
        !cli.profile_digest.is_empty() || cli.kernel_capture,
        cli.kernel_capture,
    );

    let spec_metrics = engine.spec_metrics_snapshot();
    let spec_engagement_error = if require_spec_engagement {
        validate_spec_engaged(
            spec_metrics,
            cli.max_spec_fallback_rate,
            cli.min_spec_avg_accepted_len,
            cli.min_spec_engagement_rate,
        )
        .err()
    } else {
        None
    };
    if let Some(err) = spec_engagement_error.as_deref() {
        error!("{err}");
    }
    let parity_error = if cli.parity_reference_result.is_empty() {
        None
    } else if sampler_temperature != 0.0 {
        Some("--parity-reference-result requires greedy decoding (temperature 0)".to_owned())
    } else {
        let path = resolve_path(&cli.parity_reference_result);
        // Parity-relevant fields of THIS run, sourced from `json_run_config` (the
        // same struct that gets serialized into the result file) so the current
        // fingerprint and the reference's `config` block are built from identical
        // values. Geometry/model only; `enable_graph_capture` and `spec.*` are
        // intentionally not confounds (capture-vs-eager and spec-vs-baseline are
        // the comparisons the check exists to make; see `ParityConfig::diff`).
        let current_parity_config = ParityConfig {
            model_id: json_run_config.model_id.clone(),
            model_path: json_run_config.model_path.clone(),
            weights_path: json_run_config.weights_path.clone(),
            sampler_path: json_run_config.sampler_path.clone(),
            seed: json_run_config.seed,
            max_batch_size: json_run_config.max_batch_size,
            max_seq_len: json_run_config.max_seq_len,
            pool_bytes: json_run_config.pool_bytes,
            huge_page_bytes: json_run_config.huge_page_bytes,
            enable_prefix_caching: json_run_config.enable_prefix_caching,
            sampler: ParitySamplerConfig {
                temperature: json_run_config.sampler.temperature,
            },
            spec: ParitySpecConfig {
                enabled: json_run_config.spec.enabled,
                backend: json_run_config.spec.backend.clone(),
                k: json_run_config.spec.k,
                spec_model_path: json_run_config.spec.spec_model_path.clone(),
                spec_mef_path: json_run_config.spec.spec_mef_path.clone(),
            },
        };
        validate_greedy_parity(
            &results,
            &path,
            cli.parity_tolerance,
            &current_parity_config,
        )
        .err()
    };
    if let Some(err) = parity_error.as_deref() {
        error!("{err}");
    }

    print_results(&agg);

    if !cli.result_file.is_empty() {
        let path = resolve_path(&cli.result_file);
        write_json_results(
            &results,
            &agg,
            &path,
            json_run_config,
            json_workload_summary,
            spec_metrics,
        );
    }

    if !cli.profile_digest.is_empty() {
        write_profile_digest(
            std::path::Path::new(&resolve_path(&cli.profile_digest)),
            cli.kernel_capture,
        );
    }

    // Idempotent second call: `run_benchmark` already shut the engine down.
    engine.shutdown();
    if spec_engagement_error.is_some() || parity_error.is_some() {
        process::ExitCode::from(1)
    } else {
        process::ExitCode::from(0)
    }
}

/// engine-cli's flags for booting `cli.model` as a pipeline artifact.
///
/// Overlap is stated either way, so the run measures what the benchmark asks
/// for rather than the serving binary's on-by-default overlap; its helpers
/// are roles of the artifact. Chunked prefill, prefix caching and decode
/// capture follow the artifact, as they do when Mach serves it, unless
/// refused by name.
///
/// # Errors
/// A flag that describes a `gen_mef` export the artifact never was: `--spec`,
/// `--kernel-capture`, or an overlap helper MEF.
fn artifact_boot_flags(cli: &Cli) -> Result<Vec<String>, String> {
    for (set, flag) in [
        (cli.spec, "--spec"),
        (cli.kernel_capture, "--kernel-capture"),
        (
            !cli.overlap_realize_inplace_mef.is_empty(),
            "--overlap-realize-inplace-mef",
        ),
    ] {
        if set {
            return Err(format!(
                "--model is a pipeline artifact, which {flag} does not serve"
            ));
        }
    }
    let mut flags: Vec<String> = vec![
        "--model-id".into(),
        cli.model_id.clone(),
        "--model".into(),
        resolve_path(&cli.model),
        "--weights".into(),
        resolve_path(&cli.weights),
        // A block-diffusion artifact serves greedy: the denoise schedule
        // owns temperature, and the boot refuses a request that sets one.
        "--temperature".into(),
        "0".into(),
        if cli.overlap {
            "--overlap".into()
        } else {
            "--no-overlap".into()
        },
    ];
    for (refused, flag) in [
        (cli.no_enable_chunked_prefill, "--no-enable-chunked-prefill"),
        (cli.no_enable_prefix_caching, "--no-enable-prefix-caching"),
        (cli.no_device_graph_capture, "--no-device-graph-capture"),
    ] {
        if refused {
            flags.push(flag.into());
        }
    }
    // Asked for by name, a config that cannot capture fails the boot
    // instead of decoding eagerly.
    if cli.device_graph_capture {
        flags.push("--device-graph-capture".into());
    }
    Ok(flags)
}

/// Whether engine-cli serves the artifact with prefix caching: on unless
/// refused, where the export records it, as MAX Serve turns it off for some
/// architectures.
fn artifact_prefix_caching(cli: &Cli) -> bool {
    let exported = std::fs::read(
        std::path::Path::new(&resolve_path(&cli.model))
            .join(engine_core::pipeline_artifact::ARTIFACT_FILE),
    )
    .ok()
    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
    .and_then(|artifact| artifact["engine_config"]["prefix_caching"].as_bool());
    !cli.no_enable_prefix_caching && exported.unwrap_or(false)
}

/// Boots a `.m` pipeline artifact through engine-cli's artifact path and
/// runs the benchmark over it.
///
/// The artifact carries the graphs, the KV layout, the tokenizer and the
/// block-diffusion contract, so there is no registry entry to resolve. The
/// boot refuses the flags the artifact's serving mode cannot honor by name,
/// exactly as the serving binary does.
fn benchmark_from_artifact(
    cli: &Cli,
    workload: &[WorkloadRequest],
    grammar_spec: Option<&GrammarSpec>,
) -> process::ExitCode {
    let flags = match artifact_boot_flags(cli) {
        Ok(flags) => flags,
        Err(e) => {
            error!("{e}");
            return process::ExitCode::from(1);
        }
    };
    // `boot_engine` needs a multi-threaded tokio runtime, at most once per
    // process; the benchmark is otherwise sync.
    let booted = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| {
            error!("cannot build the boot runtime: {e}");
            process::ExitCode::from(1)
        })
        .and_then(|rt| {
            rt.block_on(engine_cli::boot_engine(flags)).map_err(|e| {
                error!("{e}");
                process::ExitCode::from(1)
            })
        });
    let Ok(booted) = booted else {
        return process::ExitCode::from(1);
    };
    let engine = booted.into_engine();
    // What engine-cli resolved, not the harness's own defaults: a
    // block-diffusion artifact refuses a boot that does not turn chunked
    // prefill off by name.
    let chunked_prefill = !cli.no_enable_chunked_prefill;
    let prefix_caching = artifact_prefix_caching(cli);
    let graph_capture = engine.graph_captured_count() > 0;
    let json_run_config = JsonRunConfig {
        model_id: cli.model_id.clone(),
        model_path: resolve_path(&cli.model),
        weights_path: resolve_path(&cli.weights),
        sampler_path: String::new(),
        device: cli.device,
        seed: cli.seed,
        max_batch_size: cli.max_batch_size,
        max_seq_len: cli.max_seq_len,
        pool_bytes: 0,
        huge_page_bytes: 0,
        huge_pages: 0,
        leaf_ratios: Vec::new(),
        max_new_tokens: cli.max_new_tokens,
        ignore_eos: cli.ignore_eos,
        enable_graph_capture: graph_capture,
        enable_prefix_caching: prefix_caching,
        request_rate: cli.request_rate,
        max_concurrent_requests: cli.max_concurrent_requests,
        skip_first_n_requests: cli.skip_first_n_requests,
        skip_last_n_requests: cli.skip_last_n_requests,
        sampler: JsonSamplerConfig {
            temperature: 0.0,
            top_k: cli.top_k,
            top_p: cli.top_p,
            provenance: sampling_provenance(
                &Config {
                    weights_path: resolve_path(&cli.weights),
                    sampler: SamplerConfig::default(),
                    ..Config::default()
                },
                &ModelParams::default(),
            ),
        },
        scheduling: JsonSchedulingConfig {
            enable_chunked_prefill: chunked_prefill,
            enable_in_flight_batching: false,
            prefill_token_budget: cli.prefill_token_budget,
        },
        spec: JsonSpecConfig {
            enabled: false,
            backend: "max".to_owned(),
            k: 0,
            adaptive_widths: None,
            adaptive_min_batch_size: None,
            adaptive_cost_context_length: None,
            spec_model_path: String::new(),
            spec_mef_path: String::new(),
            max_fallback_rate: cli.max_spec_fallback_rate,
            min_avg_accepted_len: cli.min_spec_avg_accepted_len,
            min_engagement_rate: cli.min_spec_engagement_rate,
        },
        grammar: JsonGrammarConfig {
            enabled: cli.grammar,
        },
    };
    let run_info = engine_telemetry::digest::RunInfo {
        model_id: Some(cli.model_id.clone()),
        flags: engine_telemetry::digest::schema::RunFlags {
            device_graph_capture: graph_capture,
            overlap: cli.overlap,
            chunked_prefill,
            prefix_caching,
            max_batch_size: cli.max_batch_size,
            max_length: cli.max_seq_len,
            ..engine_telemetry::digest::schema::RunFlags::default()
        },
        ..engine_telemetry::digest::RunInfo::default()
    };
    benchmark_from_engine(
        cli,
        engine,
        run_info,
        json_run_config,
        make_workload_summary(workload, String::new()),
        workload,
        grammar_spec,
        0.0,
        false,
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use clap::CommandFactory;

    use super::*;

    fn clap_long_names(cmd: &clap::Command) -> String {
        let mut names = BTreeSet::new();
        for arg in cmd.get_arguments() {
            if let Some(long) = arg.get_long() {
                names.insert(long.to_owned());
            }
            names.extend(
                arg.get_all_aliases()
                    .into_iter()
                    .flatten()
                    .map(str::to_owned),
            );
        }
        let mut out = names.into_iter().collect::<Vec<_>>().join("\n");
        out.push('\n');
        out
    }

    #[test]
    fn cli_flags_txt_matches_clap() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("cli_flags.txt");
        let actual = clap_long_names(&Cli::command());
        if std::env::var_os("UPDATE_CLI_FLAGS").is_some() {
            std::fs::write(&path, &actual).unwrap();
            return;
        }
        let expected = std::fs::read_to_string(&path).unwrap_or_default();
        assert_eq!(
            expected, actual,
            "clap flags drifted from cli_flags.txt; regenerate with \
             UPDATE_CLI_FLAGS=1 cargo test -p engine-benchmark \
             tests::cli_flags_txt_matches_clap -- --exact"
        );
    }

    /// A fully-populated `Cli` for tests that need one. Every field is
    /// spelled out so adding a flag breaks compilation here rather than
    /// silently defaulting in a test.
    fn test_cli() -> Cli {
        Cli {
            model_id: "test/model".to_owned(),
            model: "target.mef".to_owned(),
            weights: "weights".to_owned(),
            sampler: String::new(),
            no_sampler: false,
            device: 0,
            devices: Vec::new(),
            workload: String::new(),
            dataset: "random".to_owned(),
            num_requests: 1,
            input_len: 8,
            output_len: 4,
            request_rate: 0.0,
            max_batch_size: 1,
            max_seq_len: 128,
            kv_cache_dtype: None,
            state_pool_dtype: None,
            max_new_tokens: 4,
            result_file: String::new(),
            profile_digest: String::new(),
            kernel_capture: false,
            enable_chunked_prefill: false,
            no_enable_chunked_prefill: false,
            enable_in_flight_batching: false,
            no_enable_in_flight_batching: false,
            prefill_token_budget: 128,
            device_memory_utilization: 0.0,
            kv_jenga_max_padding_fraction: 0.0,
            device_graph_capture: false,
            no_device_graph_capture: false,
            enable_prefix_caching: false,
            no_enable_prefix_caching: false,
            temperature: 0.0,
            top_k: 50_000,
            top_p: 1.0,
            seed: 42,
            spec: true,
            num_speculative_tokens: "2".parse().expect("literal"),
            num_speculative_tokens_per_batch_size: None,
            adaptive_speculative_min_batch_size: None,
            adaptive_speculative_cost_context_length: None,
            spec_algorithm: "mtp".to_owned(),
            spec_model_path: String::new(),
            grammar: false,
            grammar_schema: r#"{"type":"object"}"#.to_owned(),
            ignore_eos: false,
            skip_first_n_requests: 0,
            skip_last_n_requests: 0,
            max_concurrent_requests: 0,
            max_spec_fallback_rate: 0.0,
            min_spec_avg_accepted_len: 0.0,
            min_spec_engagement_rate: 0.0,
            parity_reference_result: String::new(),
            parity_tolerance: 0.0,
            overlap: false,
            ep: false,
            ep_init_mef: String::new(),
            ep_idle_step: false,
            overlap_realize_inplace_mef: String::new(),
            overlap_update_cache_lengths_mef: String::new(),
            overlap_realize_drafts_mef: String::new(),
            overlap_realize_spec_tokens_mef: String::new(),
            overlap_spec_realize_inplace_mef: String::new(),
            dkv_endpoint: String::new(),
            dkv_load_timeout_ms: 0,
            dkv_plan_ttl_ms: 0,
            dkv_overlap_peer_lookups: false,
            dkv_offload_peer_loads: true,
            dkv_recurrent_state: false,
        }
    }

    #[test]
    fn percentile_basic() {
        let v = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile(&v, 0.0) - 1.0).abs() < 1e-9);
        assert!((percentile(&v, 50.0) - 3.0).abs() < 1e-9);
        assert!((percentile(&v, 100.0) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn percentile_empty_is_zero() {
        assert_eq!(percentile(&[], 50.0), 0.0);
    }

    #[test]
    fn mean_basic() {
        assert!((mean(&[1.0, 2.0, 3.0]) - 2.0).abs() < 1e-9);
        assert_eq!(mean(&[]), 0.0);
    }

    #[test]
    fn random_workload_is_deterministic_given_seed() {
        let a = generate_random_workload(8, 16, 32, 42);
        let b = generate_random_workload(8, 16, 32, 42);
        assert_eq!(a.len(), 8);
        assert_eq!(b.len(), 8);
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.prompt_tokens, y.prompt_tokens);
            assert_eq!(x.max_new_tokens, y.max_new_tokens);
        }
    }

    #[test]
    fn workload_json_round_trip() {
        let tmp = std::env::temp_dir().join(format!(
            "engine-benchmark-test-workload-{}.json",
            std::process::id()
        ));
        let json = r#"{
          "requests": [
            {"prompt_tokens": [1, 2, 3], "max_new_tokens": 16},
            {"prompt_tokens": [4, 5],    "max_new_tokens": 32}
          ]
        }"#;
        std::fs::write(&tmp, json).unwrap();
        let w = load_workload(tmp.to_str().unwrap());
        std::fs::remove_file(&tmp).ok();
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].prompt_tokens, vec![1, 2, 3]);
        assert_eq!(w[0].max_new_tokens, 16);
        assert_eq!(w[1].prompt_tokens, vec![4, 5]);
        assert_eq!(w[1].max_new_tokens, 32);
    }

    #[test]
    fn workload_summary_records_source_and_lengths() {
        let workload = vec![
            WorkloadRequest {
                prompt_tokens: vec![1, 2, 3],
                max_new_tokens: 8,
            },
            WorkloadRequest {
                prompt_tokens: vec![4, 5, 6, 7, 8],
                max_new_tokens: 16,
            },
        ];

        let summary = make_workload_summary(&workload, "dataset:random,seed=42".to_owned());

        assert_eq!(summary.source, "dataset:random,seed=42");
        assert_eq!(summary.requests, 2);
        assert_eq!(summary.prompt_len.min, 3);
        assert_eq!(summary.prompt_len.max, 5);
        assert_eq!(summary.max_new_tokens.min, 8);
        assert_eq!(summary.max_new_tokens.max, 16);
    }

    /// The shape check charges a per-row MEF's logits slot, as engine-cli
    /// does; a plain spec MEF charges K alone.
    #[test]
    fn routed_expert_budget_charges_a_per_row_mefs_logits_slot() {
        let budget_over = |tag: &str, body: &str| {
            let dir = std::env::temp_dir()
                .join(format!("engine-benchmark-prv-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let mef = dir.join("model.mef");
            std::fs::write(&mef, tag.as_bytes()).unwrap();
            let mef = mef.to_str().unwrap().to_owned();
            let sha = engine_core::mef_hash::mef_sha256(&mef).unwrap();
            std::fs::write(
                Path::new(&mef).with_extension("input-spec.json"),
                format!(r#"{{"mef_sha256": "{sha}", "acceptance_mode": "stochastic", {body}}}"#),
            )
            .unwrap();
            let mut cli = test_cli();
            cli.spec = true;
            let mut config = Config::default();
            config.spec.enabled = true;
            config.spec.algorithm = SpecAlgorithm::Dspark;
            config.spec.spec_mef_path = mef;
            let budget = routed_expert_budget(&cli, &config);
            std::fs::remove_dir_all(&dir).ok();
            budget
        };

        assert!(budget_over("on", r#""per_row_verify": true"#).per_row_verify);
        assert!(!budget_over("plain", r#""runtime_shapes": {}"#).per_row_verify);
    }

    #[test]
    fn validate_spec_flags_requires_max_backend_artifacts() {
        let mut cli = test_cli();

        assert!(
            validate_spec_flags(&cli)
                .unwrap_err()
                .contains("--spec-model-path")
        );
        cli.spec_model_path = "draft-weights".to_owned();
        assert!(validate_spec_flags(&cli).is_ok());

        cli.max_spec_fallback_rate = 1.1;
        assert!(
            validate_spec_flags(&cli)
                .unwrap_err()
                .contains("--max-spec-fallback-rate")
        );
        cli.max_spec_fallback_rate = 0.0;

        cli.min_spec_avg_accepted_len = f64::NAN;
        assert!(
            validate_spec_flags(&cli)
                .unwrap_err()
                .contains("--min-spec-avg-accepted-len")
        );
        cli.min_spec_avg_accepted_len = 0.0;

        cli.min_spec_engagement_rate = 1.1;
        assert!(
            validate_spec_flags(&cli)
                .unwrap_err()
                .contains("--min-spec-engagement-rate")
        );
        cli.min_spec_engagement_rate = 0.0;

        cli.spec = false;
        assert!(validate_spec_flags(&cli).is_ok());

        // ---- grammar flag validation ----
        cli.spec = false;
        cli.grammar = false;
        assert!(resolve_grammar(&cli).expect("no grammar mode").is_none());

        cli.grammar = true;
        cli.grammar_schema = r#"{"type":"object"}"#.to_owned();
        assert!(
            resolve_grammar(&cli)
                .expect("a valid schema folds")
                .is_some()
        );

        // Spec + grammar coexist (capture-off): the flag validators are
        // independent of each other. Grammar validation ignores --spec, and
        // spec validation ignores --grammar (it still checks its own artifacts).
        cli.spec = true;
        assert!(resolve_grammar(&cli).is_ok());
        cli.spec_model_path = "draft-weights".to_owned();
        assert!(validate_spec_flags(&cli).is_ok());
        cli.spec = false;
        cli.spec_model_path.clear();

        cli.grammar_schema = "   ".to_owned();
        assert!(resolve_grammar(&cli).unwrap_err().contains("non-empty"));

        cli.grammar_schema = "{not json".to_owned();
        assert!(resolve_grammar(&cli).unwrap_err().contains("rejected"));
    }

    fn artifact_cli(extra: &[&str]) -> Cli {
        Cli::parse_from(
            [
                "engine-benchmark",
                "--model-id",
                "org/m",
                "--model",
                "model.m",
                "--weights",
                "weights",
            ]
            .iter()
            .chain(extra),
        )
    }

    /// engine-cli turns overlap on by default on a GPU, so an artifact boot
    /// states the benchmark's choice either way.
    #[test]
    fn an_artifact_boot_states_the_benchmarks_overlap() {
        let off = artifact_boot_flags(&artifact_cli(&[])).expect("boots");
        assert!(off.iter().any(|f| f == "--no-overlap"));
        assert!(!off.iter().any(|f| f == "--overlap"));
        let on = artifact_boot_flags(&artifact_cli(&["--overlap"])).expect("boots");
        assert!(on.iter().any(|f| f == "--overlap"));
        assert!(!on.iter().any(|f| f == "--no-overlap"));
    }

    /// Chunked prefill, prefix caching and capture follow the artifact, as
    /// when Mach serves it: a windowed-cache artifact needs chunked prefill
    /// to boot at all. Only a refusal by name reaches the boot.
    #[test]
    fn an_artifact_boot_passes_the_schedulers_refusals_through() {
        let policy = [
            "--enable-chunked-prefill",
            "--no-enable-chunked-prefill",
            "--enable-prefix-caching",
            "--no-enable-prefix-caching",
            "--no-device-graph-capture",
        ];
        let plain = artifact_boot_flags(&artifact_cli(&[])).expect("boots");
        assert!(
            !plain.iter().any(|f| policy.contains(&f.as_str())),
            "{plain:?}"
        );
        let refused = artifact_boot_flags(&artifact_cli(&[
            "--no-enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--no-device-graph-capture",
        ]))
        .expect("boots");
        for flag in [
            "--no-enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--no-device-graph-capture",
        ] {
            assert!(refused.iter().any(|f| f == flag), "{flag}: {refused:?}");
        }
    }

    /// The run reports prefix caching as engine-cli serves it: where the
    /// export records it, and not refused.
    #[test]
    fn an_artifact_run_reports_the_exports_prefix_caching() {
        let dir = std::env::temp_dir().join(format!(
            "engine-benchmark-artifact-{}-{}.m",
            std::process::id(),
            line!(),
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let write = |on: bool| {
            std::fs::write(
                dir.join(engine_core::pipeline_artifact::ARTIFACT_FILE),
                serde_json::json!({"engine_config": {"prefix_caching": on}}).to_string(),
            )
            .expect("write");
        };
        let model = dir.to_str().expect("utf-8");
        let cli = |extra: &[&str]| {
            let mut cli = artifact_cli(extra);
            cli.model = model.to_owned();
            cli
        };

        write(true);
        assert!(artifact_prefix_caching(&cli(&[])));
        assert!(!artifact_prefix_caching(&cli(&[
            "--no-enable-prefix-caching"
        ])));
        write(false);
        assert!(!artifact_prefix_caching(&cli(&[])));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The overlap helpers are roles of the artifact, not files.
    #[test]
    fn an_artifact_boot_refuses_overlap_helper_mefs() {
        let flag = "--overlap-realize-inplace-mef";
        let err = artifact_boot_flags(&artifact_cli(&["--overlap", flag, "h.mef"]))
            .expect_err("the artifact holds its helpers");
        assert!(err.contains(flag), "{err}");
    }

    #[test]
    fn a_zero_width_list_is_a_clap_error() {
        let err = Cli::try_parse_from([
            "engine-benchmark",
            "--model-id",
            "some-model",
            "--model",
            "target.mef",
            "--weights",
            "weights",
            "--num-speculative-tokens",
            "0",
        ])
        .unwrap_err();
        assert!(err.to_string().contains("verifies 0 drafts"), "{err}");
    }

    /// A frame the engine refuses parks or fails every request while the run
    /// still reports numbers, so check the harness's output against the decoder
    /// the scheduler's grammar cache gates on.
    #[test]
    fn the_grammar_mode_builds_a_frame_the_engine_admits() {
        let mut cli = Cli::parse_from([
            "engine-benchmark",
            "--model-id",
            "test/model",
            "--model",
            "target.mef",
            "--weights",
            "weights",
        ]);
        cli.grammar = true;
        let spec = resolve_grammar(&cli)
            .expect("the default schema folds")
            .expect("grammar mode is on");

        let payload = formatspec_engine::GrammarPayload::from_slice(spec.grammar.as_bytes())
            .expect("the engine reads the frame the harness sends");
        assert!(
            payload.gate().is_immediate(),
            "a tool-less schema is enforced from the first generated token"
        );
    }

    /// MiniMax-M3.1's fused `DSpark` graph declares the drafter's KV group on
    /// top of the base graph's two; a params set missing the append must be
    /// refused before the executor wires a short slot map.
    #[test]
    fn validate_spec_runtime_guards_reject_wrong_model_shape() {
        let m31_params = params_for_id("modular/MiniMax-M3.1-preview-tp").unwrap();
        let config = Config {
            spec: SpecDecodeConfig {
                enabled: true,
                k: 7,
                algorithm: SpecAlgorithm::Dflash,
                spec_model_path: "/ckpt/dspark".to_owned(),
                spec_mef_path: "/mefs/spec.mef".to_owned(),
                ring_rollback: false,
                adaptive_widths: None,
            },
            ..Config::default()
        };
        let sched = DefaultSchedulingConfig::default();

        assert!(
            validate_spec_runtime_guards(&config, &m31_params, &sched)
                .unwrap_err()
                .contains("expects 3 KV groups")
        );
    }

    #[test]
    fn validate_spec_engaged_rejects_all_fallback_runs() {
        assert!(validate_spec_engaged(None, 0.0, 0.0, 0.0).is_err());
        assert!(
            validate_spec_engaged(
                Some(SpecMetricsSnapshot {
                    attempted_batches: 3,
                    committed_batches: 0,
                    committed_rows: 0,
                    accepted_draft_tokens: 0,
                    ..SpecMetricsSnapshot::default()
                }),
                0.0,
                0.0,
                0.0
            )
            .unwrap_err()
            .contains("did not commit")
        );
        assert!(
            validate_spec_engaged(
                Some(SpecMetricsSnapshot {
                    attempted_batches: 3,
                    committed_batches: 2,
                    committed_rows: 4,
                    accepted_draft_tokens: 8,
                    ..SpecMetricsSnapshot::default()
                }),
                0.5,
                2.0,
                0.0
            )
            .is_ok()
        );
    }

    #[test]
    fn validate_spec_engaged_applies_runtime_gates() {
        let metrics = SpecMetricsSnapshot {
            decode_batches: 4,
            attempted_batches: 4,
            committed_batches: 3,
            committed_rows: 6,
            accepted_draft_tokens: 9,
            mixed_verify_batches: 0,
        };

        assert!(
            validate_spec_engaged(Some(metrics), 0.0, 0.0, 0.0)
                .unwrap_err()
                .contains("fallback rate")
        );
        assert!(
            validate_spec_engaged(Some(metrics), 0.25, 2.0, 0.0)
                .unwrap_err()
                .contains("avg accepted length")
        );
        assert!(
            validate_spec_engaged(Some(metrics), 0.25, 1.5, 1.1)
                .unwrap_err()
                .contains("engagement rate")
        );
        assert!(validate_spec_engaged(Some(metrics), 0.25, 1.5, 1.0).is_ok());
    }

    #[test]
    fn validate_greedy_parity_accepts_matching_tokens() {
        let tmp = std::env::temp_dir().join(format!(
            "engine-benchmark-parity-ok-{}.json",
            std::process::id()
        ));
        let json = r#"{
          "requests": [
            {"workload_idx": 0, "generated_tokens": [10, 11]},
            {"workload_idx": 1, "generated_tokens": [20]}
          ]
        }"#;
        std::fs::write(&tmp, json).unwrap();

        let now = Instant::now();
        let mut first = RequestMetrics::new(RequestId(1), 0, 4, 2, now);
        first.generated_tokens = vec![10, 11];
        first.generated_len = 2;
        let mut second = RequestMetrics::new(RequestId(2), 1, 4, 1, now);
        second.generated_tokens = vec![20];
        second.generated_len = 1;

        // No `config` block in the reference → config guard is skipped (warn),
        // token comparison still runs.
        assert!(
            validate_greedy_parity(
                &[first, second],
                tmp.to_str().unwrap(),
                0.0,
                &ParityConfig::default()
            )
            .is_ok()
        );
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn validate_greedy_parity_rejects_config_mismatch() {
        let tmp = std::env::temp_dir().join(format!(
            "engine-benchmark-parity-cfgmismatch-{}.json",
            std::process::id()
        ));
        // Reference has a config block with pool_bytes = 8 GiB; tokens match,
        // so only the config guard can fail this.
        let json = r#"{
          "config": { "pool_bytes": 8589934592, "max_seq_len": 4096 },
          "requests": [
            {"workload_idx": 0, "generated_tokens": [10, 11]}
          ]
        }"#;
        std::fs::write(&tmp, json).unwrap();

        let mut result = RequestMetrics::new(RequestId(1), 0, 4, 2, Instant::now());
        result.generated_tokens = vec![10, 11];
        result.generated_len = 2;

        // Current run uses a different pool size → guard must reject even
        // though the tokens are identical, naming the differing field.
        let current = ParityConfig {
            pool_bytes: 4_294_967_296,
            max_seq_len: 4096,
            ..ParityConfig::default()
        };
        let err = validate_greedy_parity(&[result.clone()], tmp.to_str().unwrap(), 0.0, &current)
            .unwrap_err();
        assert!(err.contains("config differs"), "unexpected error: {err}");
        assert!(err.contains("pool_bytes"), "unexpected error: {err}");
        // A different huge page is a different page layout too.
        let reference = ParityConfig {
            pool_bytes: 8_589_934_592,
            huge_page_bytes: 1 << 20,
            max_seq_len: 4096,
            ..ParityConfig::default()
        };
        let other_huge = ParityConfig {
            huge_page_bytes: 2 << 20,
            ..reference.clone()
        };
        assert!(
            reference
                .diff(&other_huge)
                .iter()
                .any(|d| d.contains("huge_page_bytes")),
        );
        // A reference without the geometry (an older result file) has nothing
        // to compare it against.
        let pre_unified = ParityConfig {
            pool_bytes: 0,
            ..reference.clone()
        };
        assert!(pre_unified.diff(&reference).is_empty());

        // Matching config (and matching tokens) → passes.
        let matched = ParityConfig {
            pool_bytes: 8_589_934_592,
            max_seq_len: 4096,
            ..ParityConfig::default()
        };
        assert!(validate_greedy_parity(&[result], tmp.to_str().unwrap(), 0.0, &matched).is_ok());
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn validate_greedy_parity_allows_spec_vs_baseline() {
        let tmp = std::env::temp_dir().join(format!(
            "engine-benchmark-parity-specab-{}.json",
            std::process::id()
        ));
        // Non-spec greedy baseline reference; the current run is an MTP spec
        // run. This is the README's documented A/B (spec is the mechanism
        // under test, like capture-vs-eager) — the config guard must not
        // treat spec.* as a confound.
        let json = r#"{
          "config": {
            "model_path": "/mefs/base.mef",
            "sampler_path": "/mefs/sampler.mef",
            "max_seq_len": 4096,
            "spec": { "enabled": false, "backend": "", "k": 2 }
          },
          "requests": [
            {"workload_idx": 0, "generated_tokens": [10, 11]}
          ]
        }"#;
        std::fs::write(&tmp, json).unwrap();

        let mut result = RequestMetrics::new(RequestId(1), 0, 4, 2, Instant::now());
        result.generated_tokens = vec![10, 11];
        result.generated_len = 2;

        let current = ParityConfig {
            max_seq_len: 4096,
            spec: ParitySpecConfig {
                enabled: true,
                backend: "max".to_owned(),
                k: 3,
                spec_model_path: "/models/assistant".to_owned(),
                spec_mef_path: "/mefs/spec.mef".to_owned(),
            },
            ..ParityConfig::default()
        };
        assert!(validate_greedy_parity(&[result], tmp.to_str().unwrap(), 0.0, &current).is_ok());
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn validate_greedy_parity_rejects_token_mismatch() {
        let tmp = std::env::temp_dir().join(format!(
            "engine-benchmark-parity-mismatch-{}.json",
            std::process::id()
        ));
        let json = r#"{
          "requests": [
            {"workload_idx": 0, "generated_tokens": [10, 11]}
          ]
        }"#;
        std::fs::write(&tmp, json).unwrap();

        let mut result = RequestMetrics::new(RequestId(1), 0, 4, 2, Instant::now());
        result.generated_tokens = vec![10, 12];
        result.generated_len = 2;

        // Strict (tolerance 0.0): a single divergence is a hard failure.
        assert!(
            validate_greedy_parity(
                &[result.clone()],
                tmp.to_str().unwrap(),
                0.0,
                &ParityConfig::default()
            )
            .unwrap_err()
            .contains("greedy parity mismatch")
        );
        // With tolerance >= the 1/1 divergence rate, it passes (warning only).
        assert!(
            validate_greedy_parity(
                &[result],
                tmp.to_str().unwrap(),
                1.0,
                &ParityConfig::default()
            )
            .is_ok()
        );
        let _ = std::fs::remove_file(tmp);
    }

    /// C++ tolerates malformed per-request entries (skips them); we
    /// reject the whole file. This locks the divergence in so it
    /// doesn't drift back to silent partial loads.
    #[test]
    fn malformed_workload_returns_empty() {
        let tmp = std::env::temp_dir().join(format!(
            "engine-benchmark-test-malformed-{}.json",
            std::process::id()
        ));
        // `max_new_tokens` is the wrong type (string instead of int) →
        // serde rejects the entire root object.
        let json = r#"{
          "requests": [
            {"prompt_tokens": [1, 2], "max_new_tokens": "oops"}
          ]
        }"#;
        std::fs::write(&tmp, json).unwrap();
        let w = load_workload(tmp.to_str().unwrap());
        std::fs::remove_file(&tmp).ok();
        assert!(w.is_empty(), "malformed workload should return empty");
    }

    /// Missing first/complete timestamps must propagate as NaN, not 0.
    #[test]
    fn derive_aggregates_nans_missing_timestamps() {
        let now = Instant::now();
        let mut results = vec![RequestMetrics {
            id: RequestId(0),
            workload_idx: 0,
            prompt_len: 4,
            generated_len: 5,
            generated_tokens: vec![1, 2, 3, 4, 5],
            max_new_tokens: 8,
            submit_time: now,
            first_token_time: None,
            complete_time: None,
            ttft_ms: 0.0,
            total_latency_ms: 0.0,
            tpot_ms: 0.0,
        }];
        let _ = derive_aggregates(&mut results, now, now, 0, 0);
        assert!(results[0].ttft_ms.is_nan());
        assert!(results[0].total_latency_ms.is_nan());
        assert!(results[0].tpot_ms.is_nan());
    }

    /// Covers the whole `--profile-digest` tail: install the provider, build a
    /// digest, serialize it, write it. A run with no traffic still has to
    /// produce a readable document carrying the run's identity — that is what
    /// makes an empty digest diagnosable rather than just absent.
    #[tokio::test]
    async fn profile_digest_is_written_with_the_run_identity() {
        engine_telemetry::prometheus::install_meter_provider().unwrap();

        let mut cli = test_cli();
        cli.model_id = "acme/digest-test-model".to_owned();
        engine_telemetry::digest::set_run_info(digest_run_info(&cli, &Config::default()));
        let path = std::env::temp_dir().join(format!(
            "engine-benchmark-test-digest-{}.json",
            std::process::id()
        ));

        write_profile_digest(&path, false);

        let written = std::fs::read_to_string(&path).expect("digest was not written");
        std::fs::remove_file(&path).ok();
        assert!(
            written.contains("acme/digest-test-model"),
            "digest is missing the run's model id: {written}"
        );
    }

    /// The run flags a digest reports must be the engine's resolved
    /// configuration, not the CLI's request. Capture and prefix caching are on
    /// by default with the flags left at `false`, and a digest that called them
    /// off made a capture-on/capture-off comparison look like a like-for-like
    /// one to `mach_deep.py diff`, which gates comparability on exactly these
    /// fields.
    #[test]
    fn run_flags_follow_the_resolved_config_not_the_cli_bools() {
        let cli = test_cli();
        assert!(
            !cli.device_graph_capture && !cli.enable_prefix_caching,
            "the point of this test is that the CLI bools are still false"
        );

        let mut config = Config {
            enable_graph_capture: true,
            enable_prefix_caching: true,
            overlap_enabled: true,
            ep_enabled: true,
            ..Config::default()
        };
        config.spec.enabled = true;

        let flags = digest_run_info(&cli, &config).flags;
        assert!(flags.device_graph_capture, "capture was on in the engine");
        assert!(flags.prefix_caching, "prefix caching was on in the engine");
        assert!(flags.overlap, "overlap was on in the engine");
        assert!(flags.expert_parallel, "EP was on in the engine");
        assert_eq!(flags.spec.as_deref(), Some(cli.spec_algorithm.as_str()));

        // And the mirror: a run with them off must not claim otherwise.
        let off = digest_run_info(&cli, &Config::default()).flags;
        assert!(!off.device_graph_capture);
        assert!(off.spec.is_none());
    }

    /// A result file must carry enough to tell whether its numbers are
    /// comparable to a number published for the checkpoint. The greedy engine
    /// default against a `do_sample: true` checkpoint is exactly the case where
    /// they are not, and nothing else in the artefacts says so.
    #[test]
    fn the_result_config_records_sampling_provenance_against_the_checkpoint() {
        let dir = std::env::temp_dir().join(format!(
            "engine-benchmark-gencfg-{}-{}",
            std::process::id(),
            line!(),
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(
            dir.join("generation_config.json"),
            br#"{"do_sample": true, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                 "eos_token_id": [248046, 248044]}"#,
        )
        .expect("write");

        let config = Config {
            weights_path: dir.to_string_lossy().into_owned(),
            ..Config::default()
        };
        let model = ModelParams {
            eos_token_ids: [248_046_i64, 248_044].into_iter().collect(),
            ..ModelParams::default()
        };
        let run = make_run_config(
            &test_cli(),
            &config,
            &model,
            &DefaultSchedulingConfig::default(),
        );

        assert_eq!(run.sampler.temperature, 0.0, "engine default is greedy");
        assert_eq!(
            run.sampler.provenance.published_config,
            engine_core::PublishedConfigState::Present,
        );
        assert!(
            !run.sampler.provenance.comparable_to_published(),
            "greedy against a sampled checkpoint is not comparable",
        );
        let json = serde_json::to_string(&run).expect("serializes");
        assert!(json.contains("not comparable"), "{json}");
        assert!(json.contains("diverges-from-checkpoint"), "{json}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The spec block must tell a fixed-width arm from an adaptive one: the
    /// adaptive arm carries widths, floor and cost context, a fixed arm none.
    #[test]
    fn the_result_file_distinguishes_a_fixed_width_arm_from_an_adaptive_one() {
        let model = ModelParams::default();
        let fixed = make_run_config(
            &test_cli(),
            &Config {
                spec: SpecDecodeConfig {
                    enabled: true,
                    k: 5,
                    ..SpecDecodeConfig::default()
                },
                ..Config::default()
            },
            &model,
            &DefaultSchedulingConfig::default(),
        );
        let adaptive = make_run_config(
            &test_cli(),
            &Config {
                spec: SpecDecodeConfig {
                    enabled: true,
                    k: 5,
                    adaptive_widths: Some(vec![2, 3, 4, 5]),
                    ..SpecDecodeConfig::default()
                },
                adaptive_speculative_min_batch_size: Some(4),
                adaptive_speculative_cost_context_length: Some(4096),
                ..Config::default()
            },
            &model,
            &DefaultSchedulingConfig::default(),
        );

        let adaptive_defaults = make_run_config(
            &test_cli(),
            &Config {
                spec: SpecDecodeConfig {
                    enabled: true,
                    k: 5,
                    adaptive_widths: Some(vec![2, 3, 4, 5]),
                    ..SpecDecodeConfig::default()
                },
                ..Config::default()
            },
            &model,
            &DefaultSchedulingConfig::default(),
        );

        let fixed_json = serde_json::to_string(&fixed.spec).expect("serializes");
        let adaptive_json = serde_json::to_string(&adaptive.spec).expect("serializes");

        assert_ne!(fixed_json, adaptive_json);
        assert!(
            adaptive_json.contains("\"adaptive_widths\":[2,3,4,5]"),
            "{adaptive_json}"
        );
        assert!(
            adaptive_json.contains("\"adaptive_min_batch_size\":4"),
            "{adaptive_json}"
        );
        assert!(
            adaptive_json.contains("\"adaptive_cost_context_length\":4096"),
            "{adaptive_json}"
        );
        assert!(!fixed_json.contains("adaptive_"), "{fixed_json}");

        let adaptive_defaults_json =
            serde_json::to_string(&adaptive_defaults.spec).expect("serializes");
        assert!(
            adaptive_defaults_json.contains("\"adaptive_min_batch_size\":1"),
            "{adaptive_defaults_json}"
        );
        assert!(
            adaptive_defaults_json.contains("\"adaptive_cost_context_length\":8192"),
            "{adaptive_defaults_json}"
        );
    }
}
