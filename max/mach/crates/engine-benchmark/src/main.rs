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
//! `engine-benchmark`: drives the engine in-process, without the server.
//!
//! Reads a workload JSON file (produced by `internal/tools/offline-benchmark/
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
//! `--model` is a `.m` pipeline artifact (`max export`), booted through
//! `engine_cli::boot_engine` exactly as the serving binary boots it.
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

mod buckets;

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
    SpecMetricsSnapshot, Submission, SubmitKind, TextSubmit,
    async_token_stream::AsyncTokenStream,
    request::{GrammarSpec, RequestId},
};
use engine_driver::Engine;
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
    /// `HuggingFace` model ID.
    #[arg(long)]
    model_id: String,

    /// Path to the `.m` pipeline artifact (`max export`).
    #[arg(long)]
    model: String,

    /// Path to weights directory.
    #[arg(long, visible_alias = "weights-path")]
    weights: String,

    /// Draft model weights directory for a speculative artifact whose drafter
    /// does not ship beside the target weights.
    #[arg(long, default_value = "")]
    spec_model_path: String,

    /// Path to pre-generated workload JSON file.
    #[arg(long, default_value = "")]
    workload: String,

    /// Generate workload inline. Only `random` is supported: a
    /// tokenizer-free synthetic workload. For a real dataset (sharegpt,
    /// sonnet, …) pre-generate a workload file with
    /// `internal/tools/offline-benchmark/generate_workload.py` and pass it via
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

    /// Fraction of each device's TOTAL memory the process may occupy: the one
    /// knob that sizes the unified KV pool.
    #[arg(long, default_value_t = engine_core::config::DEFAULT_DEVICE_MEMORY_UTILIZATION)]
    device_memory_utilization: f64,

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

    /// Run these step shapes through the serving loop instead of the
    /// workload, for the MSN perf sim: `d<rows>x<cached>` decode and
    /// `p<fed>x<cached>` prefill buckets, comma-separated (`buckets.rs`); an
    /// empty list only boots. The step log (`MACH_STEP_LOG`) times them.
    #[arg(long)]
    buckets: Option<String>,

    /// `--buckets`: the steps each decode bucket keeps all its rows for, and
    /// the requests each prefill bucket runs.
    #[arg(long, default_value_t = 40)]
    bucket_steps: usize,

    /// `--buckets`: where to write which requests each bucket submitted.
    #[arg(long, default_value = "buckets.json")]
    bucket_out: String,

    // ---- Scheduling policy ------------------------------------------------
    /// Refuse chunked prefill. The artifact decides otherwise.
    #[arg(long)]
    no_enable_chunked_prefill: bool,

    // ---- GPU features ------------------------------------------------------
    /// Require CUDA graph capture for decode batches: a config that cannot
    /// capture fails the boot instead of decoding eagerly.
    #[arg(long, visible_alias = "enable-graph-capture", default_value = "false")]
    device_graph_capture: bool,

    /// Disable CUDA graph capture.
    #[arg(long)]
    no_device_graph_capture: bool,

    /// Disable prefix caching. The artifact decides otherwise.
    #[arg(long)]
    no_enable_prefix_caching: bool,

    /// dKV control-plane endpoint (e.g. `ipc:///tmp/dkv.sock`), passed to
    /// the boot as `engine-cli --dkv-endpoint`. Empty leaves the tier off;
    /// needs the `dkv` feature and prefix caching.
    #[arg(long, default_value = "")]
    dkv_endpoint: String,

    /// Turn off overlap scheduling (the dispatch-before-commit executor
    /// loop), which engine-cli runs by default.
    #[arg(long)]
    no_overlap: bool,

    /// Workload and arrival-schedule seed.
    #[arg(long, default_value = "42")]
    seed: u64,

    // ---- Grammar / structured-output sampling -----------------------------
    /// Enable grammar sampling: attach a JSON-schema grammar constraint to
    /// every request so the masked-sampling path (per-step token-mask compute
    /// plus the sampler bitmask) is exercised each decode step.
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

    // ---- Speculative gates ------------------------------------------------
    // Any of these fails a run that served no speculative batches, and checks
    // the speculative artifact's own metrics against the bound it sets.
    /// Maximum fraction of attempted speculative batches that fell back.
    #[arg(long)]
    max_spec_fallback_rate: Option<f64>,

    /// Minimum accepted draft length per committed row.
    #[arg(long)]
    min_spec_avg_accepted_len: Option<f64>,

    /// Minimum fraction of decode-containing batches that must attempt spec.
    #[arg(long)]
    min_spec_engagement_rate: Option<f64>,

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

/// Load a workload JSON file; any error yields an empty workload. A malformed
/// request entry fails the whole file: a partial workload would silently
/// misreport throughput.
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
/// Token ids are arbitrary in `1..=32_000` (inclusive) and do not affect
/// throughput. The id stream depends on the RNG, so share a pre-generated
/// `--workload <path>` across tools to get identical workloads.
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

    // Mirrors canonical C++ `computeAggregates` (BenchmarkEngine.cpp:693). Per
    // C++ semantics the measured window only narrows percentile/mean metrics —
    // totals and throughput are computed over the full result set so they
    // reflect the engine's actual work, including warmup.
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
) -> (Vec<RequestMetrics>, AggregateMetrics) {
    let mut metrics: HashMap<RequestId, RequestMetrics> = HashMap::new();
    let mut streams: StreamStates = HashMap::new();

    // Pre-sample cumulative arrival offsets so the schedule is fixed
    // before we start submitting and isn't affected by polling delays.
    // Matches canonical C++ `buildArrivalSchedule` (BenchmarkEngine.cpp:631),
    // which seeds from `--seed`.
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
    // harness drains. `engine_cli::boot_engine` hands the engine over with its
    // loop already started.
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
                // `generated_len > 0`.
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
            // The engine does not record per-request metrics at stream close;
            // the embedder does.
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

    while next_to_submit < workload.len() || !streams.is_empty() {
        poll_streams(&mut streams, &mut metrics);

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
            // Gated on the digest being asked for: a tracker is also read once
            // per member per batch during batch construction, and a benchmark
            // that does not want one should not pay for it on its measured path.
            let tracker = request_metrics.then(|| {
                let t = Arc::new(engine_telemetry::timing::RequestTracker::new());
                // Input length is the caller's to record — the engine sees
                // tokens, not the request that carried them.
                t.record_isl(req.prompt_tokens.len());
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
    // window, so on small workloads teardown inflates the duration and
    // depresses throughput.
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
    overlap: bool,
}

#[derive(Serialize)]
struct JsonSpecConfig {
    /// Whether the artifact decodes speculatively.
    enabled: bool,
    /// The drafts a verify row checks, from the artifact; 0 without
    /// speculative decoding.
    k: usize,
    spec_model_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_fallback_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_avg_accepted_len: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_engagement_rate: Option<f64>,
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
    seed: u64,
    /// The unified KV pool's geometry, filled in once the engine is up (the
    /// pool is sized from device memory at `initialize`): pool bytes per
    /// device, the huge page `H`, the huge page count `M` and the little pages
    /// per huge page of each leaf. Zero and empty until then. It sets the
    /// greedy near-tie outcomes, so it is what a parity reference compares.
    pool_bytes: u64,
    huge_page_bytes: u64,
    huge_pages: u64,
    leaf_ratios: Vec<(String, u32)>,
    ignore_eos: bool,
    enable_graph_capture: bool,
    enable_prefix_caching: bool,
    /// The `--dkv-endpoint` the boot attached, so a report can tell a
    /// treatment-on cell from its baseline; `null` with the tier off.
    dkv_endpoint: Option<String>,
    request_rate: f64,
    max_concurrent_requests: usize,
    skip_first_n_requests: usize,
    skip_last_n_requests: usize,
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

/// Checks a speculative run against the gates set; unset gates pass.
fn validate_spec_engaged(
    metrics: Option<SpecMetricsSnapshot>,
    max_fallback_rate: Option<f64>,
    min_avg_accepted_len: Option<f64>,
    min_engagement_rate: Option<f64>,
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
    if let Some(max_fallback_rate) = max_fallback_rate
        && fallback_rate > max_fallback_rate
    {
        return Err(format!(
            "spec fallback rate {fallback_rate:.4} exceeded gate {max_fallback_rate:.4} \
             (attempted={}, committed={}, fallback={}); refusing to report spec results",
            metrics.attempted_batches,
            metrics.committed_batches,
            metrics.fallback_count(),
        ));
    }
    let engagement_rate = metrics.engagement_rate();
    if let Some(min_engagement_rate) = min_engagement_rate
        && engagement_rate < min_engagement_rate
    {
        return Err(format!(
            "spec engagement rate {engagement_rate:.4} below gate {min_engagement_rate:.4} \
             (decode_batches={}, attempted={}); refusing to report spec results",
            metrics.decode_batches, metrics.attempted_batches,
        ));
    }
    let avg_accepted_len = metrics.avg_accepted_len();
    if let Some(min_avg_accepted_len) = min_avg_accepted_len
        && avg_accepted_len < min_avg_accepted_len
    {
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
    /// Absent in hand-written references → the config guard is skipped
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
/// is the comparison. Names mirror `JsonRunConfig`; unknown fields are ignored.
#[derive(Deserialize, Default, PartialEq, Clone)]
struct ParityConfig {
    #[serde(default)]
    model_id: String,
    #[serde(default)]
    model_path: String,
    #[serde(default)]
    weights_path: String,
    #[serde(default)]
    seed: u64,
    /// The pool's size and huge page: zero in a reference without them, which
    /// then has nothing to compare against.
    #[serde(default)]
    pool_bytes: u64,
    #[serde(default)]
    huge_page_bytes: u64,
    /// Prefix caching changes which pages a request gets and so page layout.
    #[serde(default)]
    enable_prefix_caching: bool,
    #[serde(default)]
    spec: ParitySpecConfig,
}

#[derive(Deserialize, Default, PartialEq, Clone)]
struct ParitySpecConfig {
    #[serde(default)]
    enabled: bool,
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
        // A speculative artifact is a different artifact from its non-spec
        // baseline by construction.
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
        if self.seed != current.seed {
            d.push(format!(
                "seed: reference={} current={}",
                self.seed, current.seed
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
        // `spec.*` is intentionally not compared, mirroring
        // `enable_graph_capture`: spec-vs-baseline is a comparison this check
        // exists to enable. Greedy-acceptance spec commits exactly the
        // target's greedy tokens, so spec is the mechanism under test, not a
        // confound; batch-composition tie flips are what `--parity-tolerance`
        // is for.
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
                "parity reference {reference_path} has no config block (hand-written); \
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

/// Summarize the run into a profile digest. Failures are logged rather than
/// failing the benchmark: the measurement already succeeded, and losing its
/// summary must not lose its results.
fn write_profile_digest(path: &std::path::Path) {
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
    let grammar_spec = match resolve_grammar(&cli) {
        Ok(spec) => spec,
        Err(err) => {
            error!("{err}");
            return process::ExitCode::from(1);
        }
    };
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
             internal/tools/offline-benchmark/generate_workload.py and pass it \
             via --workload <file>.",
            cli.dataset
        );
        return process::ExitCode::from(1);
    };

    if workload.is_empty() {
        error!("No valid requests in workload");
        return process::ExitCode::from(1);
    }
    print_workload_summary(&workload);

    if !engine_core::pipeline_artifact::PipelineArtifact::is_artifact_path(std::path::Path::new(
        &resolve_path(&cli.model),
    )) {
        error!(
            "--model {} is not a pipeline artifact (`max export`'s .m directory)",
            cli.model
        );
        return process::ExitCode::from(1);
    }
    benchmark_from_artifact(&cli, &workload, workload_source, grammar_spec.as_ref())
}

/// engine-cli's flags for booting `cli.model` as a pipeline artifact.
///
/// Overlap, chunked prefill, prefix caching and decode capture follow the
/// artifact, as they do when Mach serves it, unless refused by name.
fn artifact_boot_flags(cli: &Cli) -> Vec<String> {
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
        // The KV pool is sized from it, so the run's pool is the server's.
        "--device-memory-utilization".into(),
        cli.device_memory_utilization.to_string(),
    ];
    if !cli.spec_model_path.is_empty() {
        flags.push("--spec-model-path".into());
        flags.push(resolve_path(&cli.spec_model_path));
    }
    if !cli.dkv_endpoint.is_empty() {
        flags.push("--dkv-endpoint".into());
        flags.push(cli.dkv_endpoint.clone());
    }
    for (refused, flag) in [
        (cli.no_overlap, "--no-overlap"),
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
    flags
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

/// Whether any speculative gate is set, which makes the run require
/// speculative metrics.
fn spec_gated(cli: &Cli) -> bool {
    cli.max_spec_fallback_rate.is_some()
        || cli.min_spec_avg_accepted_len.is_some()
        || cli.min_spec_engagement_rate.is_some()
}

/// Boots a `.m` pipeline artifact through engine-cli's artifact path and
/// runs the benchmark over it.
///
/// The boot refuses the flags the artifact's serving mode cannot honor by
/// name, exactly as the serving binary does.
fn benchmark_from_artifact(
    cli: &Cli,
    workload: &[WorkloadRequest],
    workload_source: String,
    grammar_spec: Option<&GrammarSpec>,
) -> process::ExitCode {
    let flags = artifact_boot_flags(cli);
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
    let mut engine = booted.into_engine();
    let model = resolve_path(&cli.model);
    let drafts = buckets::drafts(Path::new(&model));
    if let Some(spec) = &cli.buckets {
        let ran = buckets::run(
            &engine,
            spec,
            cli.bucket_steps,
            drafts,
            buckets::recurrent(Path::new(&model)),
            cli.seed,
            Path::new(&cli.bucket_out),
        );
        engine.shutdown();
        return match ran {
            Ok(()) => process::ExitCode::SUCCESS,
            Err(e) => {
                error!("{e}");
                process::ExitCode::from(1)
            }
        };
    }
    // What engine-cli resolved, not the harness's own defaults: a
    // block-diffusion artifact refuses a boot that does not turn chunked
    // prefill off by name.
    let chunked_prefill = !cli.no_enable_chunked_prefill;
    let prefix_caching = artifact_prefix_caching(cli);
    let graph_capture = engine.graph_captured_count() > 0;
    let overlap = engine.overlap_active();
    let mut json_run_config = JsonRunConfig {
        model_id: cli.model_id.clone(),
        model_path: model,
        weights_path: resolve_path(&cli.weights),
        seed: cli.seed,
        pool_bytes: 0,
        huge_page_bytes: 0,
        huge_pages: 0,
        leaf_ratios: Vec::new(),
        ignore_eos: cli.ignore_eos,
        enable_graph_capture: graph_capture,
        enable_prefix_caching: prefix_caching,
        dkv_endpoint: (!cli.dkv_endpoint.is_empty()).then(|| cli.dkv_endpoint.clone()),
        request_rate: cli.request_rate,
        max_concurrent_requests: cli.max_concurrent_requests,
        skip_first_n_requests: cli.skip_first_n_requests,
        skip_last_n_requests: cli.skip_last_n_requests,
        scheduling: JsonSchedulingConfig {
            enable_chunked_prefill: chunked_prefill,
            overlap,
        },
        spec: JsonSpecConfig {
            enabled: drafts > 0,
            k: drafts,
            spec_model_path: cli.spec_model_path.clone(),
            max_fallback_rate: cli.max_spec_fallback_rate,
            min_avg_accepted_len: cli.min_spec_avg_accepted_len,
            min_engagement_rate: cli.min_spec_engagement_rate,
        },
        grammar: JsonGrammarConfig {
            enabled: cli.grammar,
        },
    };

    // Record the pool geometry the boot settled on (`pool_bytes`, the huge
    // page, and the little pages per huge page of each leaf), which is what a
    // parity reference compares.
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
    engine_telemetry::digest::set_run_info(engine_telemetry::digest::RunInfo {
        model_id: Some(cli.model_id.clone()),
        flags: engine_telemetry::digest::schema::RunFlags {
            device_graph_capture: graph_capture,
            overlap,
            chunked_prefill,
            prefix_caching,
            ..engine_telemetry::digest::schema::RunFlags::default()
        },
        ..engine_telemetry::digest::RunInfo::default()
    });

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
        if overlap { ", overlap" } else { "" }
    );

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
        !cli.profile_digest.is_empty(),
    );

    let spec_metrics = engine.spec_metrics_snapshot();
    let spec_engagement_error = if spec_gated(cli) {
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
    } else {
        let path = resolve_path(&cli.parity_reference_result);
        // Parity-relevant fields of THIS run, sourced from `json_run_config` (the
        // same struct that gets serialized into the result file) so the current
        // fingerprint and the reference's `config` block are built from identical
        // values. `enable_graph_capture` and `spec.*` are intentionally not
        // confounds (see `ParityConfig::diff`).
        let current_parity_config = ParityConfig {
            model_id: json_run_config.model_id.clone(),
            model_path: json_run_config.model_path.clone(),
            weights_path: json_run_config.weights_path.clone(),
            seed: json_run_config.seed,
            pool_bytes: json_run_config.pool_bytes,
            huge_page_bytes: json_run_config.huge_page_bytes,
            enable_prefix_caching: json_run_config.enable_prefix_caching,
            spec: ParitySpecConfig {
                enabled: json_run_config.spec.enabled,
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
            make_workload_summary(workload, workload_source),
            spec_metrics,
        );
    }

    if !cli.profile_digest.is_empty() {
        write_profile_digest(std::path::Path::new(&resolve_path(&cli.profile_digest)));
    }

    // Idempotent second call: `run_benchmark` already shut the engine down.
    engine.shutdown();
    if spec_engagement_error.is_some() || parity_error.is_some() {
        process::ExitCode::from(1)
    } else {
        process::ExitCode::from(0)
    }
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

    /// The artifact boot overlaps by default; `--no-overlap` reaches it.
    #[test]
    fn an_artifact_boot_overlaps_unless_turned_off() {
        let on = artifact_boot_flags(&artifact_cli(&[]));
        assert!(!on.iter().any(|f| f == "--no-overlap"));
        let off = artifact_boot_flags(&artifact_cli(&["--no-overlap"]));
        assert!(off.iter().any(|f| f == "--no-overlap"));
    }

    /// The benchmark's memory utilization reaches the boot, which sizes the
    /// KV pool from it.
    #[test]
    fn an_artifact_boot_passes_the_memory_utilization() {
        let flags = artifact_boot_flags(&artifact_cli(&["--device-memory-utilization", "0.8"]));
        let at = flags
            .iter()
            .position(|f| f == "--device-memory-utilization");
        assert_eq!(at.map(|i| flags[i + 1].as_str()), Some("0.8"), "{flags:?}");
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
        let plain = artifact_boot_flags(&artifact_cli(&[]));
        assert!(
            !plain.iter().any(|f| policy.contains(&f.as_str())),
            "{plain:?}"
        );
        let refused = artifact_boot_flags(&artifact_cli(&[
            "--no-enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--no-device-graph-capture",
        ]));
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

    #[test]
    fn an_artifact_boot_passes_the_spec_model_path() {
        let plain = artifact_boot_flags(&artifact_cli(&[]));
        assert!(!plain.iter().any(|f| f == "--spec-model-path"), "{plain:?}");
        let flags = artifact_boot_flags(&artifact_cli(&["--spec-model-path", "/draft"]));
        let at = flags.iter().position(|f| f == "--spec-model-path");
        assert_eq!(
            at.map(|i| flags[i + 1].as_str()),
            Some("/draft"),
            "{flags:?}"
        );
    }

    /// A dKV endpoint reaches the boot only when named, so a treatment-off
    /// cell's boot differs from a treatment-on cell's.
    #[test]
    fn an_artifact_boot_passes_the_dkv_endpoint() {
        let plain = artifact_boot_flags(&artifact_cli(&[]));
        assert!(!plain.iter().any(|f| f == "--dkv-endpoint"), "{plain:?}");
        let flags = artifact_boot_flags(&artifact_cli(&["--dkv-endpoint", "ipc:///tmp/dkv.sock"]));
        let at = flags.iter().position(|f| f == "--dkv-endpoint");
        assert_eq!(
            at.map(|i| flags[i + 1].as_str()),
            Some("ipc:///tmp/dkv.sock"),
            "{flags:?}"
        );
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
            "model.m",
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

    #[test]
    fn validate_spec_engaged_rejects_all_fallback_runs() {
        assert!(validate_spec_engaged(None, None, None, None).is_err());
        assert!(
            validate_spec_engaged(
                Some(SpecMetricsSnapshot {
                    attempted_batches: 3,
                    committed_batches: 0,
                    committed_rows: 0,
                    accepted_draft_tokens: 0,
                    ..SpecMetricsSnapshot::default()
                }),
                None,
                None,
                None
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
                Some(0.5),
                Some(2.0),
                None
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
            validate_spec_engaged(Some(metrics), Some(0.0), None, None)
                .unwrap_err()
                .contains("fallback rate")
        );
        assert!(
            validate_spec_engaged(Some(metrics), Some(0.25), Some(2.0), None)
                .unwrap_err()
                .contains("avg accepted length")
        );
        assert!(
            validate_spec_engaged(Some(metrics), Some(0.25), Some(1.5), Some(1.1))
                .unwrap_err()
                .contains("engagement rate")
        );
        assert!(validate_spec_engaged(Some(metrics), Some(0.25), Some(1.5), Some(1.0)).is_ok());
        assert!(validate_spec_engaged(Some(metrics), None, None, None).is_ok());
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
          "config": { "pool_bytes": 8589934592 },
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

        let matched = ParityConfig {
            pool_bytes: 8_589_934_592,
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
        // Non-spec greedy baseline reference; the current run is a
        // speculative artifact. This is the README's documented A/B (spec is
        // the mechanism under test, like capture-vs-eager) — the config guard
        // must not treat spec.* or the differing artifact as a confound.
        let json = r#"{
          "config": {
            "model_path": "/artifacts/base.m",
            "spec": { "enabled": false, "k": 0 }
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
            model_path: "/artifacts/spec.m".to_owned(),
            spec: ParitySpecConfig { enabled: true },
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

    /// A malformed per-request entry rejects the whole file, not just that entry.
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
}
