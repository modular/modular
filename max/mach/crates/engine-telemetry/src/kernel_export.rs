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
//! On-demand export of GPU kernel traces to OTLP (Datadog).
//!
//! Mechanism B captures a per-batch, request-scoped CUPTI/libkineto trace to a
//! local Chrome-trace JSON (see `max/mach/docs/tracing.md`). That file stays local
//! by default. This module ADDITIONALLY replays a just-saved capture into OTLP
//! spans, so the kernels a sampled request ran show up in the same Datadog trace
//! as its `max.generate` / `max.batch.construct` spans.
//!
//! Why replay a file instead of emitting live: the kernel records live entirely
//! inside libkineto (C++); Rust never sees them until libkineto serializes the
//! Chrome-trace JSON on capture stop. The only seam is therefore to parse that
//! JSON and emit backdated `OTel` spans, joined to the request via the `batch_id`
//! the scheduler already stamps on both the `max.batch.construct` span and the
//! libkineto `batch id=N` user annotation. Timestamps come from that file too,
//! re-anchored on its `baseTimeNanoseconds` (see [`kineto_window_to_systime`])
//! so kernel spans land on wall-clock time beside their host spans.
//!
//! Topology: each kernel span is parented to its batch's `max.batch.construct`
//! span context, so it lands in that batch's trace — which links to the member
//! `max.generate` request traces (batches link, never parent, to solve fan-in).
//! Pivot from a request to its kernels via `max.batch.id`.
//!
//! Granularity is a graded [`KernelTraceLevel`] (`off` < `batch` < `op` <
//! `kernel-sampled` < `kernel` < `full`): `batch` emits just the execute-window
//! bar, `op` per-op aggregates, `kernel`/`full` one span per launch (`full` adds
//! registers/occupancy/shared-mem), and `kernel-sampled` emits per-kernel for
//! only one in every `kernel_sample_stride` forward passes. Per-kernel volume is
//! capped by `max_kernel_spans`.
//!
//! Overhead: the registry insert is gated on [`is_capture_recording`] (a relaxed
//! atomic, false during normal serving), and the parse+emit runs on a detached
//! thread so the executor's GPU loop never blocks on it.

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use opentelemetry::{
    Context, KeyValue, global,
    trace::{Span, SpanContext, SpanKind, TraceContextExt, Tracer},
};
use tracing::warn;

/// Default kineto output path — must match the C++ default
/// (`Range.cpp` `expandOutputPath`) and `MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH`.
const DEFAULT_TRACE_PATH: &str = "/tmp/max-trace.json";

/// Default ceiling on full per-kernel spans emitted from a single capture, so a
/// long armed window on a busy stream can't flood Datadog. Aggregates are never
/// capped (they are ~ops-per-batch, bounded). Overridable via `Config`.
pub const DEFAULT_MAX_KERNEL_SPANS: usize = 200_000;

/// Default stride for [`KernelTraceLevel::KernelSampled`]: emit full per-kernel
/// spans for one in every N batches (forward passes); the rest get only their
/// `batch execute` bar. Decode forward passes are near-identical, so a sample is
/// representative at a fraction of the span volume.
pub const DEFAULT_KERNEL_SAMPLE_STRIDE: usize = 8;

/// Ceiling on retained `batch_id -> SpanContext` entries, so a long capture
/// cannot grow the registry without bound. The oldest (smallest `batch_id`)
/// entries are evicted first.
const MAX_REGISTRY_ENTRIES: usize = 500_000;

/// How much per-batch kernel detail to export, in increasing order (and cost).
/// Each variant answers a different question; see `max/mach/docs/tracing.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum KernelTraceLevel {
    /// No kernel spans (request/batch OTLP spans only).
    Off,
    /// Only the `max.batch.execute` execute-window span per batch — the
    /// GPU-time bar. Cheapest (one span/batch).
    Batch,
    /// `Batch` + per-op aggregates (`kernel_agg:<op>` with count / total / mean /
    /// max µs). No per-kernel spans.
    Op,
    /// `Batch` + per-kernel spans, but only for a *sample* of forward passes (one
    /// in every `kernel_sample_stride` batches); un-sampled batches get only their
    /// execute bar. No aggregates. Kernel timeline at a fraction of the volume.
    KernelSampled,
    /// `Batch` + per-kernel spans for *every* forward pass. No aggregates.
    Kernel,
    /// `Kernel` + extended per-kernel attributes (registers, shared memory,
    /// occupancy) where the capture provides them.
    Full,
}

impl KernelTraceLevel {
    /// Parse a level name (case-insensitive; `-` and `_` interchangeable).
    /// Unknown names return `None` so callers can warn / fall back.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "off" | "none" | "false" | "0" => Some(Self::Off),
            "batch" => Some(Self::Batch),
            "op" | "ops" | "agg" | "aggregate" => Some(Self::Op),
            "kernel-sampled" | "sampled" => Some(Self::KernelSampled),
            "kernel" | "kernels" | "on" | "true" => Some(Self::Kernel),
            "full" | "detailed" => Some(Self::Full),
            _ => None,
        }
    }

    /// True if this level emits any kernel spans.
    #[must_use]
    pub fn is_on(self) -> bool {
        self != Self::Off
    }

    /// True if per-op aggregate spans are emitted (only at `Op`).
    #[must_use]
    fn emits_aggregates(self) -> bool {
        self == Self::Op
    }

    /// True if per-kernel spans are emitted (possibly sampled — see
    /// [`Self::KernelSampled`]).
    #[must_use]
    fn emits_per_kernel(self) -> bool {
        matches!(self, Self::KernelSampled | Self::Kernel | Self::Full)
    }
}

impl std::fmt::Display for KernelTraceLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Batch => "batch",
            Self::Op => "op",
            Self::KernelSampled => "kernel-sampled",
            Self::Kernel => "kernel",
            Self::Full => "full",
        })
    }
}

/// Export configuration, set once at startup from CLI flags / env.
#[derive(Clone, Debug)]
pub struct Config {
    /// Master switch. When false every entry point below is a cheap no-op.
    pub enabled: bool,
    /// Level applied to a head-sampled request that carries no
    /// `x-mach-trace-level` header (the CLI `--kernel-trace-level` default). A
    /// batch exports at the max level of its member requests.
    pub default_level: KernelTraceLevel,
    /// Honor per-request `x-mach-trace-level` headers (and let them auto-arm the
    /// capture). When false, only `default_level` + the admin routes apply.
    pub allow_headers: bool,
    /// Stride for `KernelSampled`: emit per-kernel for one in every N batches.
    pub kernel_sample_stride: usize,
    /// Path libkineto writes the Chrome-trace JSON to (the concrete file, not a
    /// directory/template). Reused as the export input.
    pub trace_path: PathBuf,
    /// Ceiling on per-kernel spans per capture.
    pub max_kernel_spans: usize,
}

impl Config {
    /// Build a disabled config (the default when nothing opts in).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            default_level: KernelTraceLevel::Off,
            allow_headers: false,
            kernel_sample_stride: DEFAULT_KERNEL_SAMPLE_STRIDE,
            trace_path: PathBuf::from(DEFAULT_TRACE_PATH),
            max_kernel_spans: DEFAULT_MAX_KERNEL_SPANS,
        }
    }

    /// Resolve the trace path: the caller's override, else
    /// `MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH` (the same env libkineto reads),
    /// else the shared default. A directory/template value is used verbatim and
    /// will simply fail to open at export time with a logged warning — OTLP
    /// export needs a concrete file path.
    #[must_use]
    pub fn resolve_trace_path(explicit: Option<String>) -> PathBuf {
        explicit
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH").ok())
            .filter(|s| !s.is_empty())
            .map_or_else(|| PathBuf::from(DEFAULT_TRACE_PATH), PathBuf::from)
    }
}

/// Per-batch capture state stashed at construct time and drained on export: the
/// `max.batch.construct` span context, the effective level, and the client
/// request ids (`x-request-id`) of the batch's members — the last is used to
/// build the per-request downloadable Chrome-trace files.
type BatchEntry = (SpanContext, KernelTraceLevel, Vec<String>);

static CONFIG: OnceLock<Config> = OnceLock::new();
static CAPTURE_RECORDING: AtomicBool = AtomicBool::new(false);
static REGISTRY: OnceLock<Mutex<BTreeMap<u64, BatchEntry>>> = OnceLock::new();

fn registry() -> &'static Mutex<BTreeMap<u64, BatchEntry>> {
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Install the export configuration. Idempotent (first set wins). Call once at
/// startup, before serving begins.
pub fn configure(cfg: Config) {
    if cfg.enabled {
        tracing::info!(
            level = %cfg.default_level,
            kernel_sample_stride = cfg.kernel_sample_stride,
            path = %cfg.trace_path.display(),
            max_kernel_spans = cfg.max_kernel_spans,
            "engine-telemetry: OTLP kernel-trace export enabled",
        );
    }
    let _ = CONFIG.set(cfg);
}

/// The active config iff export is enabled.
fn active_config() -> Option<&'static Config> {
    CONFIG.get().filter(|c| c.enabled)
}

/// The path libkineto writes captures to, as configured at startup. Used to
/// re-ingest a capture that was produced outside the export path — a benchmark
/// harness, for instance, which never goes through gRPC.
#[must_use]
pub fn configured_trace_path() -> PathBuf {
    CONFIG.get().map_or_else(
        || Config::resolve_trace_path(None),
        |c| c.trace_path.clone(),
    )
}

/// The engine's default kernel-trace level (`--kernel-trace-level`), or `Off`
/// when export is disabled. Read by the scheduler to give a head-sampled request
/// with no `x-mach-trace-level` header its effective level.
#[must_use]
pub fn default_level() -> KernelTraceLevel {
    active_config().map_or(KernelTraceLevel::Off, |c| c.default_level)
}

/// Whether per-request `x-mach-trace-level` headers are honored (they can also
/// auto-arm the capture). Read at the gRPC boundary before recording a request's
/// level.
#[must_use]
pub fn headers_allowed() -> bool {
    active_config().is_some_and(|c| c.allow_headers)
}

/// Cheap gate for the scheduler's batch-construct path: true only while a
/// capture is recording AND export is configured. A single relaxed load.
#[inline]
#[must_use]
pub fn is_capture_recording() -> bool {
    CAPTURE_RECORDING.load(Ordering::Relaxed)
}

/// Called by the executor when the capture's recording state flips. Setting it
/// false does not clear the registry — [`export_last_kineto_trace`] drains it.
/// A no-op unless export is configured, so the scheduler gate stays false and
/// the registry stays empty during normal serving.
pub fn set_capture_recording(recording: bool) {
    if active_config().is_none() {
        return;
    }
    CAPTURE_RECORDING.store(recording, Ordering::Relaxed);
}

/// Record the `max.batch.construct` span context and effective kernel-trace
/// `level` for `batch_id`, so a later export can parent that batch's kernel spans
/// under the request's trace and emit them at the level its members requested.
/// Called from the scheduler only while a capture is recording (see
/// [`is_capture_recording`]).
pub fn record_sampled_batch(
    batch_id: u64,
    ctx: SpanContext,
    level: KernelTraceLevel,
    request_ids: Vec<String>,
) {
    let mut map = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    while map.len() >= MAX_REGISTRY_ENTRIES {
        // Evict the oldest batch (monotonic id ⇒ smallest key is oldest).
        let Some((&oldest, _)) = map.iter().next() else {
            break;
        };
        map.remove(&oldest);
    }
    map.insert(batch_id, (ctx, level, request_ids));
}

/// Drain the batch registry and, on a detached thread, parse the just-saved
/// kineto trace and emit its kernels as backdated OTLP spans. No-op unless
/// export is configured. Called by the executor on the recording→stopped edge.
pub fn export_last_kineto_trace() {
    let Some(cfg) = active_config().cloned() else {
        return;
    };
    // Drain now (cheap, on the caller thread) so batches constructed after the
    // capture window don't leak into this export and the next capture starts
    // clean.
    let batches: BTreeMap<u64, BatchEntry> = {
        let mut map = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *map)
    };
    let spawned = std::thread::Builder::new()
        .name("mach-kernel-export".to_string())
        .spawn(move || run_export(&cfg, &batches));
    if let Err(e) = spawned {
        warn!("engine-telemetry: kernel-export: could not spawn export thread: {e}");
    }
}

fn run_export(cfg: &Config, batches: &BTreeMap<u64, BatchEntry>) {
    let json = match std::fs::read_to_string(&cfg.trace_path) {
        Ok(s) => s,
        Err(e) => {
            warn!(
                "engine-telemetry: kernel-export: cannot read {}: {e}",
                cfg.trace_path.display()
            );
            return;
        }
    };
    let groups = match parse_and_group(&json) {
        Ok(g) => g,
        Err(e) => {
            warn!("engine-telemetry: kernel-export: parse failed: {e}");
            return;
        }
    };
    if groups.is_empty() {
        warn!(
            "engine-telemetry: kernel-export: no batch-grouped kernels in {}",
            cfg.trace_path.display()
        );
        return;
    }
    // The same parsed records feed the digest's device summary; previously they
    // were rendered into spans and dropped.
    crate::gpu::record(&groups);

    let (plan, orphan_batches) = plan_export(cfg, &groups, batches);
    let capture = crate::CaptureTracer::new(span_budget(cfg, &plan));
    let counts = emit_plan(capture.tracer(), cfg, &plan);
    if counts.dropped > 0 {
        warn!(
            kernel_spans = counts.kernel_spans,
            dropped = counts.dropped,
            cap = cfg.max_kernel_spans,
            "engine-telemetry: kernel-export: per-kernel span cap hit; some kernels omitted (aggregates unaffected)"
        );
    }
    // Callers wait on `kernel-export complete` as the sign that the capture's
    // spans have left the process, so only a flush that proves it logs that.
    match capture.flush() {
        crate::CaptureFlush::Exported => tracing::info!(
            default_level = %cfg.default_level,
            batches = groups.len(),
            orphan_batches,
            agg_spans = counts.agg_spans,
            kernel_spans = counts.kernel_spans,
            "engine-telemetry: kernel-export complete"
        ),
        crate::CaptureFlush::Shared => warn!(
            batches = groups.len(),
            orphan_batches,
            agg_spans = counts.agg_spans,
            kernel_spans = counts.kernel_spans,
            "engine-telemetry: kernel-export incomplete: flushed through the shared span queue, which drops spans past its capacity"
        ),
        crate::CaptureFlush::NoExporter => tracing::info!(
            batches = groups.len(),
            orphan_batches,
            "engine-telemetry: kernel-export done with no OTLP exporter installed; no spans left the process"
        ),
        crate::CaptureFlush::Failed(error) => warn!(
            batches = groups.len(),
            orphan_batches,
            agg_spans = counts.agg_spans,
            kernel_spans = counts.kernel_spans,
            %error,
            "engine-telemetry: kernel-export incomplete: the span flush failed"
        ),
    }

    // Also write the per-request, request-scoped Chrome-trace files that the
    // `GET /debug/profile/trace/<request_id>` endpoint serves.
    write_scoped_traces(cfg, &json, batches);
}

// ---- Per-request downloadable Chrome traces -------------------------------

/// Manifest of the most recent per-request scoped Chrome-trace files on disk,
/// backing `GET /debug/profile/trace/<request_id>`. Bounded LRU; evicting an
/// entry deletes its file.
struct Manifest {
    by_request: std::collections::HashMap<String, PathBuf>,
    order: std::collections::VecDeque<String>,
}

static MANIFEST: OnceLock<Mutex<Manifest>> = OnceLock::new();

/// Ceiling on retained per-request scoped trace files.
const MAX_SCOPED_TRACES: usize = 128;

fn manifest() -> &'static Mutex<Manifest> {
    MANIFEST.get_or_init(|| {
        Mutex::new(Manifest {
            by_request: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
        })
    })
}

/// Directory the scoped per-request traces are written to (a `mach-captures`
/// sibling of the live capture file).
fn captures_dir(cfg: &Config) -> PathBuf {
    cfg.trace_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("/tmp"))
        .join("mach-captures")
}

/// Filesystem-safe form of a client request id for use as a filename.
fn sanitize_filename(id: &str) -> String {
    let s: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .take(128)
        .collect();
    if s.is_empty() {
        "unnamed".to_string()
    } else {
        s
    }
}

/// For each member request in the capture, write a Chrome-trace filtered to just
/// that request's batches (via [`filter_chrome_trace`]) and record it in the
/// manifest. Best-effort: individual failures are logged and skipped.
fn write_scoped_traces(cfg: &Config, json: &str, batches: &BTreeMap<u64, BatchEntry>) {
    let mut by_request: std::collections::HashMap<String, std::collections::BTreeSet<u64>> =
        std::collections::HashMap::new();
    for (batch_id, (_, _, req_ids)) in batches {
        for rid in req_ids {
            by_request.entry(rid.clone()).or_default().insert(*batch_id);
        }
    }
    if by_request.is_empty() {
        return;
    }
    let dir = captures_dir(cfg);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        warn!(
            "engine-telemetry: kernel-export: cannot create {}: {e}",
            dir.display()
        );
        return;
    }
    let mut written = 0usize;
    for (rid, batch_ids) in by_request {
        match filter_chrome_trace(json, &batch_ids) {
            Ok(scoped) => {
                let path = dir.join(format!("{}.json", sanitize_filename(&rid)));
                if let Err(e) = std::fs::write(&path, scoped) {
                    warn!(
                        "engine-telemetry: kernel-export: cannot write {}: {e}",
                        path.display()
                    );
                } else {
                    manifest_insert(rid, path);
                    written += 1;
                }
            }
            Err(e) => warn!("engine-telemetry: kernel-export: filter failed for {rid}: {e}"),
        }
    }
    if written > 0 {
        tracing::info!(
            requests = written,
            dir = %dir.display(),
            "engine-telemetry: kernel-export: wrote request-scoped chrome traces"
        );
    }
}

/// Insert (last-write-wins) a request's scoped-trace path, evicting the oldest
/// entries (and deleting their files) past [`MAX_SCOPED_TRACES`].
fn manifest_insert(request_id: String, path: PathBuf) {
    let mut m = manifest()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = &mut *m;
    if let Some(old) = m.by_request.get(&request_id) {
        if *old != path {
            let _ = std::fs::remove_file(old);
        }
        m.order.retain(|r| r != &request_id);
    }
    m.by_request.insert(request_id.clone(), path);
    m.order.push_back(request_id);
    while m.order.len() > MAX_SCOPED_TRACES {
        let Some(evict) = m.order.pop_front() else {
            break;
        };
        if let Some(p) = m.by_request.remove(&evict) {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Path of the scoped Chrome-trace file for `request_id`, if one is retained.
/// Backs `GET /debug/profile/trace/<request_id>`.
#[must_use]
pub fn scoped_trace_path(request_id: &str) -> Option<PathBuf> {
    manifest()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .by_request
        .get(request_id)
        .cloned()
}

/// The retained per-request scoped traces as `(request_id, file_size_bytes)`,
/// newest last. Backs `GET /debug/profile/traces`.
#[must_use]
pub fn list_scoped_traces() -> Vec<(String, u64)> {
    let m = manifest()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    m.order
        .iter()
        .filter_map(|rid| {
            let p = m.by_request.get(rid)?;
            let size = std::fs::metadata(p).map_or(0, |md| md.len());
            Some((rid.clone(), size))
        })
        .collect()
}

/// Name of the span covering a batch's kernel window. It is fixed, with the
/// batch id and type as attributes, so trace consumers can select it by name.
const BATCH_EXECUTE_SPAN: &str = "max.batch.execute";

/// One batch's export decision: where its spans parent and what they carry.
struct BatchPlan<'a> {
    group: &'a BatchGroup,
    parent: Option<&'a SpanContext>,
    level: KernelTraceLevel,
    per_kernel: bool,
}

/// Decide each batch's parent and level, dropping the ones that export nothing.
/// Also returns how many batches the scheduler never registered.
fn plan_export<'a>(
    cfg: &Config,
    groups: &'a [BatchGroup],
    batches: &'a BTreeMap<u64, BatchEntry>,
) -> (Vec<BatchPlan<'a>>, usize) {
    let mut plan = Vec::with_capacity(groups.len());
    let mut orphan_batches = 0usize;
    // Counts `KernelSampled` batches so we can emit per-kernel for one in every
    // `kernel_sample_stride` forward passes.
    let mut sampled_seen = 0usize;
    for group in groups {
        // Per-batch level, set by the scheduler from the members' headers. An
        // orphan batch (context not stashed — e.g. the boundary batch as the
        // capture armed) falls back to the engine default.
        let (parent, level) = if let Some((sc, lvl, _reqs)) = batches.get(&group.batch_id) {
            (Some(sc), *lvl)
        } else {
            orphan_batches += 1;
            (None, cfg.default_level)
        };
        if !level.is_on() {
            continue;
        }
        let per_kernel = match level {
            KernelTraceLevel::KernelSampled => {
                let take = sampled_seen.is_multiple_of(cfg.kernel_sample_stride.max(1));
                sampled_seen += 1;
                take
            }
            KernelTraceLevel::Kernel | KernelTraceLevel::Full => true,
            _ => false,
        };
        if group.kernels.is_empty() {
            continue;
        }
        plan.push(BatchPlan {
            group,
            parent,
            level,
            per_kernel,
        });
    }
    (plan, orphan_batches)
}

/// The most spans `plan` can emit, which sizes the capture's export queue.
///
/// Each kind is budgeted on its own because the level is chosen per batch, so
/// one capture can mix `Op` batches with per-kernel ones: a pass span per batch,
/// an aggregate per op of each `Op` batch (never more than its kernels), and
/// per-kernel spans up to the capture-wide cap.
fn span_budget(cfg: &Config, plan: &[BatchPlan<'_>]) -> usize {
    let mut aggregates = 0usize;
    let mut kernels = 0usize;
    for p in plan {
        if p.level.emits_aggregates() {
            aggregates += p.group.kernels.len();
        }
        if p.level.emits_per_kernel() && p.per_kernel {
            kernels += p.group.kernels.len();
        }
    }
    plan.len() + aggregates + kernels.min(cfg.max_kernel_spans)
}

/// Spans [`emit_plan`] emitted below the pass spans, and per-kernel spans the
/// cap held back.
#[derive(Debug, Default)]
struct EmitCounts {
    agg_spans: usize,
    kernel_spans: usize,
    dropped: usize,
}

fn emit_plan(tracer: &global::BoxedTracer, cfg: &Config, plan: &[BatchPlan<'_>]) -> EmitCounts {
    let mut counts = EmitCounts::default();
    for p in plan {
        emit_batch(
            tracer,
            cfg,
            p.parent,
            p.group,
            p.level,
            p.per_kernel,
            &mut counts.agg_spans,
            &mut counts.kernel_spans,
            &mut counts.dropped,
        );
    }
    counts
}

/// Emit spans for one batch at `level`. Every on-level emits the
/// `max.batch.execute` execute-window span (the timeline bar / parent). `Op` adds per-op
/// aggregates; the per-kernel levels add one span per launch — `per_kernel`
/// gates that for this specific batch (always true for `Kernel`/`Full`, sampled
/// for `KernelSampled`). The per-kernel cap (`max_kernel_spans`) bounds volume.
#[allow(clippy::too_many_arguments)]
fn emit_batch(
    tracer: &global::BoxedTracer,
    cfg: &Config,
    parent: Option<&SpanContext>,
    g: &BatchGroup,
    level: KernelTraceLevel,
    per_kernel: bool,
    agg_spans: &mut usize,
    kernel_spans: &mut usize,
    dropped: &mut usize,
) {
    if !level.is_on() || g.kernels.is_empty() {
        return;
    }

    // Parent to the batch's `max.batch.construct` span (already ended in the
    // scheduler, hence "remote"). An unmapped (orphan) batch gets a fresh root
    // tagged with `max.batch.id`, so nothing is silently lost.
    let parent_cx = match parent {
        Some(sc) if sc.is_valid() => Context::new().with_remote_span_context(sc.clone()),
        _ => Context::new(),
    };

    // The `max.batch.execute` span covers the kernels' real `[min, max]` window.
    // It ENCOMPASSES the per-kernel/aggregate children so Datadog renders the
    // batch trace as a flame-graph timeline (the µs `batch_construct` marker is
    // too short to contain the ms-scale forward pass, which forces a flat list).
    let (win_start, win_end) = kernel_window(&g.kernels);
    let exec_builder = tracer
        .span_builder(BATCH_EXECUTE_SPAN)
        .with_kind(SpanKind::Internal)
        .with_start_time(win_start)
        .with_attributes(execute_attrs(g));
    let mut exec_span = tracer.build_with_context(exec_builder, &parent_cx);
    let exec_cx = Context::new().with_remote_span_context(exec_span.span_context().clone());

    if level.emits_aggregates() {
        for a in aggregate_ops(&g.kernels) {
            let mut attrs = batch_attrs(g);
            attrs.push(KeyValue::new("max.kernel.op", a.op));
            attrs.push(KeyValue::new("max.kernel.count", i64_of(a.count)));
            attrs.push(KeyValue::new(
                "max.kernel.total_us",
                i64::try_from(a.total_us).unwrap_or(i64::MAX),
            ));
            attrs.push(KeyValue::new("max.kernel.max_us", a.max_us));
            attrs.push(KeyValue::new(
                "max.kernel.mean_us",
                i64::try_from(a.total_us / i128::from(a.count as u64).max(1)).unwrap_or(i64::MAX),
            ));
            let builder = tracer
                .span_builder(format!("kernel_agg:{}", a.name_for_span))
                .with_kind(SpanKind::Internal)
                .with_start_time(a.start)
                .with_attributes(attrs);
            let mut span = tracer.build_with_context(builder, &exec_cx);
            span.end_with_timestamp(a.end);
            *agg_spans += 1;
        }
    }

    if level.emits_per_kernel() && per_kernel {
        for k in &g.kernels {
            if *kernel_spans >= cfg.max_kernel_spans {
                *dropped += 1;
                continue;
            }
            let builder = tracer
                .span_builder(k.name.clone())
                .with_kind(SpanKind::Internal)
                .with_start_time(k.start)
                .with_attributes(kernel_attrs(g, k, level));
            let mut span = tracer.build_with_context(builder, &exec_cx);
            span.end_with_timestamp(k.end);
            *kernel_spans += 1;
        }
    }
    exec_span.end_with_timestamp(win_end);
}

/// The `[min start, max end]` window across a batch's kernels — its real GPU
/// execution span, used as the synthetic parent so Datadog nests the per-kernel
/// spans as a flame-graph timeline. Caller guarantees `kernels` is non-empty.
fn kernel_window(kernels: &[KernelRecord]) -> (SystemTime, SystemTime) {
    let mut start = kernels[0].start;
    let mut end = kernels[0].end;
    for k in &kernels[1..] {
        start = start.min(k.start);
        end = end.max(k.end);
    }
    (start, end)
}

/// Attributes of one per-kernel span.
fn kernel_attrs(g: &BatchGroup, k: &KernelRecord, level: KernelTraceLevel) -> Vec<KeyValue> {
    let mut attrs = batch_attrs(g);
    attrs.push(KeyValue::new("max.kernel.name", k.name.clone()));
    attrs.push(KeyValue::new("max.kernel.kind", k.kind));
    attrs.push(KeyValue::new("max.kernel.duration_us", k.dur_us));
    if let Some(lag) = k.launch_to_start_ns {
        attrs.push(KeyValue::new("max.kernel.launch_to_start_ns", lag));
    }
    if let Some(grid) = &k.grid {
        attrs.push(KeyValue::new("max.kernel.grid", grid.clone()));
    }
    if let Some(block) = &k.block {
        attrs.push(KeyValue::new("max.kernel.block", block.clone()));
    }
    if let Some(stream) = k.stream {
        attrs.push(KeyValue::new("max.kernel.stream", stream));
    }
    if let Some(device) = k.device {
        attrs.push(KeyValue::new("max.kernel.device", device));
    }
    // `Full` surfaces the heavier per-kernel attributes when present.
    if level == KernelTraceLevel::Full {
        if let Some(regs) = k.registers {
            attrs.push(KeyValue::new("max.kernel.registers_per_thread", regs));
        }
        if let Some(occ) = k.occupancy_pct {
            attrs.push(KeyValue::new("max.kernel.occupancy_pct", occ));
        }
        if let Some(smem) = k.shared_mem {
            attrs.push(KeyValue::new("max.kernel.shared_mem", smem));
        }
    }
    attrs
}

/// Attributes of a batch's `max.batch.execute` span. Its busy time is
/// exported at every level, so a reader gets the batch's GPU time without its
/// kernel spans: at `batch` and `op`, and for the passes `kernel-sampled`
/// skips. Caller guarantees `g.kernels` is non-empty.
fn execute_attrs(g: &BatchGroup) -> Vec<KeyValue> {
    let mut attrs = batch_attrs(g);
    attrs.push(KeyValue::new("max.kernel.count", i64_of(g.kernels.len())));
    attrs.push(KeyValue::new("max.batch.busy_ns", busy_ns(&g.kernels)));
    attrs
}

/// Time at least one of `kernels` runs. Kernels on different streams overlap,
/// so this is the union of their intervals, not the sum of their durations.
/// Caller guarantees `kernels` is non-empty.
fn busy_ns(kernels: &[KernelRecord]) -> i64 {
    let (origin, _) = kernel_window(kernels);
    let offset_ns = |t: SystemTime| i64_of(t.duration_since(origin).unwrap_or_default().as_nanos());
    let mut intervals: Vec<(i64, i64)> = kernels
        .iter()
        .map(|k| (offset_ns(k.start), offset_ns(k.end)))
        .collect();
    crate::gpu::union_len(&mut intervals)
}

fn batch_attrs(g: &BatchGroup) -> Vec<KeyValue> {
    let mut attrs = vec![KeyValue::new("max.batch.id", i64_of(g.batch_id))];
    if let Some(kind) = &g.kind {
        attrs.push(KeyValue::new("max.batch.type", kind.clone()));
    }
    attrs
}

/// `usize`/`u64` → `i64` for `OTel` numeric attributes (the bridge maps `i64`
/// natively; saturating on the absurd-overflow path keeps values aggregatable).
fn i64_of<T: TryInto<i64>>(v: T) -> i64 {
    v.try_into().unwrap_or(i64::MAX)
}

// ---------------------------------------------------------------------------
// Chrome-trace parsing + grouping (pure; unit-tested against a fixture).
// ---------------------------------------------------------------------------

/// One GPU kernel (or memcpy/memset) record.
#[derive(Debug, Clone)]
pub(crate) struct KernelRecord {
    pub(crate) name: String,
    /// `kernel`, `memcpy` or `memset`.
    pub(crate) kind: &'static str,
    pub(crate) start: SystemTime,
    pub(crate) end: SystemTime,
    pub(crate) dur_us: i64,
    /// Nanoseconds from the host call that launched it to its GPU start. Only
    /// an eagerly launched activity has a launch call in the capture.
    pub(crate) launch_to_start_ns: Option<i64>,
    pub(crate) grid: Option<String>,
    pub(crate) block: Option<String>,
    pub(crate) stream: Option<i64>,
    pub(crate) device: Option<i64>,
    /// Extended attrs surfaced only at `KernelTraceLevel::Full` (present in the
    /// capture args for GPU kernel activities).
    pub(crate) registers: Option<i64>,
    pub(crate) occupancy_pct: Option<f64>,
    pub(crate) shared_mem: Option<i64>,
}

/// Kernels grouped under one scheduler batch.
#[derive(Debug)]
pub(crate) struct BatchGroup {
    pub(crate) batch_id: u64,
    /// `prefill` / `decode` / `mixed`, parsed from the `batch id=N type=...`
    /// annotation name (if present).
    pub(crate) kind: Option<String>,
    pub(crate) kernels: Vec<KernelRecord>,
}

/// A `batch id=N ...` annotation's time window.
struct BatchWindow {
    batch_id: u64,
    kind: Option<String>,
    start_us: i64,
    end_us: i64,
}

/// Per-op aggregate within a batch.
struct OpAggregate {
    /// Full op name (attribute value).
    op: String,
    /// Sanitized op name for the span name.
    name_for_span: String,
    count: usize,
    /// Exact sum — wider than the exported i64, so derived statistics stay
    /// true past the point where the exported total clamps.
    total_us: i128,
    max_us: i64,
    start: SystemTime,
    end: SystemTime,
}

/// Parse a libkineto Chrome-trace JSON and group GPU kernels by scheduler batch
/// (see [`BatchAttribution`] for how a kernel finds its batch).
pub(crate) fn parse_and_group(json: &str) -> Result<Vec<BatchGroup>, String> {
    let value: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let events = value
        .get("traceEvents")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing traceEvents array")?;
    let base_ns = trace_base_ns(&value)?;
    let attribution = BatchAttribution::new(events);

    let mut groups: BTreeMap<u64, BatchGroup> = BTreeMap::new();
    for ev in events {
        if !is_gpu_kernel(ev) {
            continue;
        }
        let Some(ts) = ev_us(ev, "ts") else { continue };
        let dur = match ev_dur_us(ev) {
            Some(dur) => dur,
            // A missing `dur` is an instantaneous event,
            None if ev.get("dur").is_none() => 0,
            // but a present-but-negative one drops the record whole.
            None => continue,
        };
        let name = ev
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("<unknown>")
            .to_string();

        let Some(batch_id) = attribution.batch_of(ev) else {
            continue;
        };

        let args = ev.get("args");
        // A window whose bounds cannot be represented drops the whole record:
        // replaying only the representable bound would export a span whose end
        // precedes its start, and the synthetic batch window would inherit it.
        let Some((start, end)) = kineto_window_to_systime(base_ns, ts, dur) else {
            continue;
        };
        let rec = KernelRecord {
            name,
            kind: activity_kind(ev),
            start,
            end,
            dur_us: dur,
            // A launch after the activity started is a broken capture.
            launch_to_start_ns: ev_ns(ev, "ts")
                .zip(attribution.launch_ns(ev))
                .and_then(|(start, launch)| start.checked_sub(launch))
                .filter(|lag| *lag >= 0),
            grid: arg_shape(args, "grid"),
            block: arg_shape(args, "block"),
            stream: arg_i64(args, "stream"),
            device: arg_i64(args, "device"),
            registers: arg_i64(args, "registers per thread"),
            occupancy_pct: arg_f64(args, "est. achieved occupancy %"),
            shared_mem: arg_i64(args, "shared memory"),
        };
        let kind = attribution.kind(batch_id);
        groups
            .entry(batch_id)
            .or_insert(BatchGroup {
                batch_id,
                kind,
                kernels: Vec::new(),
            })
            .kernels
            .push(rec);
    }

    Ok(groups.into_values().collect())
}

/// Decides which scheduler batch launched each GPU activity in a capture.
///
/// Three rules, most exact first:
///
/// 1. The host launch. An eagerly launched kernel shares its `correlation` id
///    with the `cuda_runtime`/`cuda_driver` call that launched it, and that
///    call's host timestamp falls inside the batch's CPU `user_annotation`.
///    Eager batches need this rule: kernels launched under a nested op range
///    (`matmul`, `flash_attention`, ...) carry that range's `External id`
///    rather than the batch's, and those ids collide with later batch ids.
/// 2. The `External id`, when it names a batch. A kernel replayed from a CUDA
///    graph has no launch event, but it inherits the batch's id.
/// 3. The tightest batch annotation window containing the kernel's GPU start.
///    This is the weakest: a batch's `gpu_user_annotation` can start at an
///    earlier batch's first kernel, so windows overlap.
struct BatchAttribution {
    /// CPU `user_annotation` windows only, which bound the batch's launches.
    host_windows: BTreeMap<u64, BatchWindow>,
    /// CPU and GPU annotation windows, unioned per batch.
    windows: BTreeMap<u64, BatchWindow>,
    /// Host timestamp of each launch call, by `correlation` id.
    launches: std::collections::HashMap<u64, LaunchTime>,
}

struct LaunchTime {
    us: i64,
    ns: Option<i64>,
}

impl BatchAttribution {
    fn new(events: &[serde_json::Value]) -> Self {
        let mut host_windows: BTreeMap<u64, BatchWindow> = BTreeMap::new();
        let mut windows: BTreeMap<u64, BatchWindow> = BTreeMap::new();
        let mut launches = std::collections::HashMap::new();
        for ev in events {
            let cat = ev.get("cat").and_then(serde_json::Value::as_str);
            if is_launch_call(cat) {
                if let (Some(corr), Some(ts)) =
                    (arg_u64(ev.get("args"), "correlation"), ev_us(ev, "ts"))
                {
                    launches.insert(
                        corr,
                        LaunchTime {
                            us: ts,
                            ns: ev_ns(ev, "ts"),
                        },
                    );
                }
                continue;
            }
            let Some((batch_id, kind)) = ev
                .get("name")
                .and_then(serde_json::Value::as_str)
                .and_then(parse_batch_annotation)
            else {
                continue;
            };
            let Some((ts, end_us)) = ev_window(ev) else {
                continue;
            };
            let is_host = cat.is_some_and(|c| c.eq_ignore_ascii_case("user_annotation"));
            if is_host {
                union_window(&mut host_windows, batch_id, kind.clone(), ts, end_us);
            }
            union_window(&mut windows, batch_id, kind, ts, end_us);
        }
        Self {
            host_windows,
            windows,
            launches,
        }
    }

    /// Host timestamp of the call that launched `ev`, if the capture has it.
    fn launch_us(&self, ev: &serde_json::Value) -> Option<i64> {
        arg_u64(ev.get("args"), "correlation")
            .and_then(|corr| self.launches.get(&corr).map(|t| t.us))
    }

    fn launch_ns(&self, ev: &serde_json::Value) -> Option<i64> {
        arg_u64(ev.get("args"), "correlation").and_then(|corr| self.launches.get(&corr)?.ns)
    }

    fn batch_of(&self, ev: &serde_json::Value) -> Option<u64> {
        let launched = self
            .launch_us(ev)
            .and_then(|ts| window_containing(&self.host_windows, ts));
        launched
            .or_else(|| external_id(ev).filter(|id| self.windows.contains_key(id)))
            .or_else(|| window_containing(&self.windows, ev_us(ev, "ts")?))
    }

    fn kind(&self, batch_id: u64) -> Option<String> {
        self.windows.get(&batch_id).and_then(|w| w.kind.clone())
    }
}

/// Widen `batch_id`'s window to cover `[start_us, end_us]`. libkineto emits a
/// CPU `user_annotation` and a joined `gpu_user_annotation` for the same range.
fn union_window(
    windows: &mut BTreeMap<u64, BatchWindow>,
    batch_id: u64,
    kind: Option<String>,
    start_us: i64,
    end_us: i64,
) {
    let entry = windows.entry(batch_id).or_insert(BatchWindow {
        batch_id,
        kind: kind.clone(),
        start_us,
        end_us,
    });
    entry.start_us = entry.start_us.min(start_us);
    entry.end_us = entry.end_us.max(end_us);
    if entry.kind.is_none() {
        entry.kind = kind;
    }
}

/// A host-side CUDA API call (`cudaLaunchKernel`, `cuLaunchKernelEx`,
/// `cudaMemcpyAsync`, ...), which shares its `correlation` id with the GPU
/// activity it started.
fn is_launch_call(cat: Option<&str>) -> bool {
    cat.is_some_and(|c| {
        c.eq_ignore_ascii_case("cuda_runtime") || c.eq_ignore_ascii_case("cuda_driver")
    })
}

/// Parse `"batch id=42 type=decode n=8"` → `(42, Some("decode"))`. Returns
/// `None` for any name that is not a batch annotation.
fn parse_batch_annotation(name: &str) -> Option<(u64, Option<String>)> {
    let rest = name.strip_prefix("batch id=")?;
    let mut tokens = rest.split_whitespace();
    let batch_id: u64 = tokens.next()?.parse().ok()?;
    let mut kind = None;
    for tok in tokens {
        if let Some(k) = tok.strip_prefix("type=") {
            kind = Some(k.to_string());
        }
    }
    Some((batch_id, kind))
}

/// A GPU-work event: libkineto tags GPU concurrent kernels `cat:"kernel"`, and
/// copies/sets `gpu_memcpy` / `gpu_memset`. Exclude the `gpu_user_annotation`
/// join events (those are the batch windows, handled in pass 1).
fn is_gpu_kernel(ev: &serde_json::Value) -> bool {
    let Some(cat) = ev.get("cat").and_then(serde_json::Value::as_str) else {
        return false;
    };
    if cat.eq_ignore_ascii_case("gpu_user_annotation")
        || cat.eq_ignore_ascii_case("user_annotation")
    {
        return false;
    }
    let cat_l = cat.to_ascii_lowercase();
    cat_l == "kernel" || cat_l == "gpu_memcpy" || cat_l == "gpu_memset" || cat_l.contains("kernel")
}

/// What a GPU activity is, in the vocabulary of MAX Serve's `max.kernel.kind`.
/// Call only on events [`is_gpu_kernel`] accepts.
fn activity_kind(ev: &serde_json::Value) -> &'static str {
    match ev.get("cat").and_then(serde_json::Value::as_str) {
        Some(c) if c.eq_ignore_ascii_case("gpu_memcpy") => "memcpy",
        Some(c) if c.eq_ignore_ascii_case("gpu_memset") => "memset",
        _ => "kernel",
    }
}

/// The batch window whose `[start, end]` contains `ts` (smallest such window,
/// so nested/adjacent windows resolve to the tightest fit). Widths subtract
/// in `i128`: an untrusted trace can union annotations into windows wider
/// than `i64::MAX`, and only the exact width preserves the tightest-fit order
/// where a saturating subtraction would tie them into batch-ID order.
fn window_containing(windows: &BTreeMap<u64, BatchWindow>, ts: i64) -> Option<u64> {
    windows
        .values()
        .filter(|w| ts >= w.start_us && ts <= w.end_us)
        .min_by_key(|w| i128::from(w.end_us) - i128::from(w.start_us))
        .map(|w| w.batch_id)
}

/// libkineto records the user correlation id under `args["External id"]`
/// (spelling varies across versions; accept the common forms).
fn external_id(ev: &serde_json::Value) -> Option<u64> {
    let args = ev.get("args")?;
    for key in ["External id", "external id", "External ID", "Ext id"] {
        if let Some(v) = args.get(key) {
            if let Some(n) = v.as_u64() {
                return Some(n);
            }
            if let Some(s) = v.as_str()
                && let Ok(n) = s.parse()
            {
                return Some(n);
            }
        }
    }
    None
}

/// Read an event timestamp/duration field as integer microseconds (kineto emits
/// these as numbers that may be fractional µs).
fn ev_us(ev: &serde_json::Value, key: &str) -> Option<i64> {
    ev.get(key).and_then(json_i64)
}

/// Preserve fractional microseconds before subtracting launch timestamps.
#[allow(clippy::cast_possible_truncation)] // Rounded ns, checked against i64 bounds.
fn ev_ns(ev: &serde_json::Value, key: &str) -> Option<i64> {
    let value = ev.get(key)?;
    if let Some(us) = value.as_i64() {
        return us.checked_mul(1_000);
    }
    let ns = (value.as_f64()? * 1_000.0).round();
    if !(ns > -9_223_372_036_854_775_808.0 && ns < 9_223_372_036_854_775_808.0) {
        return None;
    }
    Some(ns as i64)
}

/// A JSON number as i64. Out-of-range values reject: Rust's float-to-integer
/// cast saturates instead of failing, so `9223372036854775808` would clamp to
/// `i64::MAX` — a plausible-looking bound a window would then carry. The
/// bounds are exclusive on the float path because an f64 equal to a bound
/// may be the rounded image of a mathematically out-of-range number the
/// parse can no longer distinguish (integral tokens in range return above
/// via `as_i64`). In-range fractional µs truncate toward zero by design
/// (kineto emits fractional µs).
#[allow(clippy::cast_possible_truncation)] // fractional µs truncate by design
fn json_i64(v: &serde_json::Value) -> Option<i64> {
    if let Some(n) = v.as_i64() {
        return Some(n);
    }
    let f = v.as_f64()?;
    if !(f > -9_223_372_036_854_775_808.0 && f < 9_223_372_036_854_775_808.0) {
        return None;
    }
    Some(f as i64)
}

/// An event's `dur` with negative durations rejected on the raw JSON number:
/// `ev_us` truncates a fractional `-0.5` toward zero, which would slip past a
/// sign check on the parsed integer alone.
fn ev_dur_us(ev: &serde_json::Value) -> Option<i64> {
    let raw = ev.get("dur")?;
    if raw.as_f64().is_some_and(|f| f < 0.0) {
        return None;
    }
    let dur = ev_us(ev, "dur")?;
    (dur >= 0).then_some(dur)
}

/// An annotation's `(start, end)` window in trace-relative µs, with both
/// bounds required representable. Saturating an overflowing `ts + dur` would
/// widen the unioned batch window — an end pinned at `i64::MAX` swallows every
/// later kernel into the containment fallback — so the event drops instead,
/// matching the atomic rejection kernel records get.
fn ev_window(ev: &serde_json::Value) -> Option<(i64, i64)> {
    let ts = ev_us(ev, "ts")?;
    let dur = ev_dur_us(ev)?;
    Some((ts, ts.checked_add(dur)?))
}

#[allow(clippy::cast_possible_truncation)] // fractional µs truncate by design
fn arg_i64(args: Option<&serde_json::Value>, key: &str) -> Option<i64> {
    args?.get(key).and_then(json_i64)
}

fn arg_u64(args: Option<&serde_json::Value>, key: &str) -> Option<u64> {
    args?.get(key)?.as_u64()
}

#[allow(clippy::cast_precision_loss)] // profiler args are far below 2^52
fn arg_f64(args: Option<&serde_json::Value>, key: &str) -> Option<f64> {
    let v = args?.get(key)?;
    v.as_f64()
        .or_else(|| v.as_i64().map(|i| i as f64))
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
}

/// Format a grid/block arg (array like `[128,1,1]`, or a scalar/string) into a
/// compact attribute string.
fn arg_shape(args: Option<&serde_json::Value>, key: &str) -> Option<String> {
    let v = args?.get(key)?;
    match v {
        serde_json::Value::Array(a) => {
            let parts: Vec<String> = a
                .iter()
                .map(|x| x.as_i64().map_or_else(|| x.to_string(), |n| n.to_string()))
                .collect();
            Some(format!("[{}]", parts.join(",")))
        }
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Null => None,
        other => Some(other.to_string()),
    }
}

/// The trace's clock base, in ns past the Unix epoch. libkineto writes every
/// event `ts` in µs relative to it (a top-level `baseTimeNanoseconds` field),
/// so the JSON's numbers stay inside a double's exact range. Traces from older
/// libkineto, which wrote absolute µs, carry no such field and read as base 0;
/// a field that is present but not an integer is rejected instead — reading it
/// as base 0 would silently replay the whole trace decades early.
fn trace_base_ns(doc: &serde_json::Value) -> Result<i64, String> {
    match doc.get("baseTimeNanoseconds") {
        None => Ok(0),
        Some(v) => {
            let ns = v.as_i64().ok_or_else(|| {
                format!("baseTimeNanoseconds must be an integer in i64 range, got {v}")
            })?;
            // The field is nanoseconds past the Unix epoch, derived by
            // libkineto from the process start, so a negative one is malformed
            // and would replay every span near the epoch — decades early.
            if ns < 0 {
                return Err(format!(
                    "baseTimeNanoseconds must be non-negative, got {ns}"
                ));
            }
            Ok(ns)
        }
    }
}

/// Convert a kineto event window — `ts` µs past the trace's [`trace_base_ns`]
/// with duration `dur` µs — to (start, end) wall-clock [`SystemTime`]s: kineto's
/// `ts` is µs *relative to* that base, not absolute epoch µs, so reading it
/// absolute would stamp kernel spans decades early (the base is the process
/// start floored to 3-month multiples, ~1.78e18 ns). The trace JSON is
/// untrusted input, so every step is checked — including the `ts + dur` end
/// bound — and `None` when either bound is unrepresentable or the duration is
/// negative (a kernel cannot run backwards; unlike `ts`, which may legitimately
/// be negative because the base is floored to 3-month multiples) so the
/// caller drops the record whole instead of exporting one bound without the
/// other.
fn kineto_window_to_systime(
    base_ns: i64,
    ts_us: i64,
    dur_us: i64,
) -> Option<(SystemTime, SystemTime)> {
    let to_systime = |ns: i64| -> Option<SystemTime> {
        let ns = u64::try_from(ns).ok()?;
        Some(UNIX_EPOCH + Duration::from_nanos(ns))
    };
    if dur_us < 0 {
        return None;
    }
    let start_ns = ts_us.checked_mul(1_000)?.checked_add(base_ns)?;
    let end_ns = ts_us
        .checked_add(dur_us)?
        .checked_mul(1_000)?
        .checked_add(base_ns)?;
    Some((to_systime(start_ns)?, to_systime(end_ns)?))
}

/// Aggregate a batch's kernels by op name.
fn aggregate_ops(kernels: &[KernelRecord]) -> Vec<OpAggregate> {
    let mut by_op: BTreeMap<&str, OpAggregate> = BTreeMap::new();
    for k in kernels {
        let entry = by_op.entry(k.name.as_str()).or_insert_with(|| OpAggregate {
            op: k.name.clone(),
            name_for_span: sanitize_op(&k.name),
            count: 0,
            total_us: 0,
            max_us: 0,
            start: k.start,
            end: k.end,
        });
        entry.count += 1;
        entry.total_us += i128::from(k.dur_us);
        entry.max_us = entry.max_us.max(k.dur_us);
        entry.start = entry.start.min(k.start);
        entry.end = entry.end.max(k.end);
    }
    by_op.into_values().collect()
}

/// Trim a (possibly long, mangled) kernel name to a short span-name-friendly
/// form. The full name stays on `max.kernel.op`.
fn sanitize_op(name: &str) -> String {
    const MAX: usize = 80;
    if name.len() <= MAX {
        name.to_string()
    } else {
        // Trace JSON is untrusted input: back off to a char boundary so the
        // byte slice can't panic mid-codepoint.
        let mut end = MAX;
        while !name.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &name[..end])
    }
}

/// Filter a libkineto Chrome-trace JSON down to the events belonging to a set of
/// scheduler batch ids, producing a smaller, request-scoped trace for the
/// `/debug/profile/trace/<request_id>` download endpoint. Keeps all metadata
/// events (`ph:"M"`, so the trace stays valid), the `batch id=N` annotations for
/// `batch_ids`, and the GPU kernels attributed to those batches (the same
/// [`BatchAttribution`] as `parse_and_group`).
///
/// # Errors
///
/// Returns the JSON parse/serialize error, or a message if `traceEvents` is
/// missing.
pub fn filter_chrome_trace(
    json: &str,
    batch_ids: &std::collections::BTreeSet<u64>,
) -> Result<String, String> {
    let mut value: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;

    let filtered: Vec<serde_json::Value> = {
        let events = value
            .get("traceEvents")
            .and_then(serde_json::Value::as_array)
            .ok_or("missing traceEvents array")?;

        let attribution = BatchAttribution::new(events);

        let keep = |ev: &serde_json::Value| -> bool {
            // Metadata (process/thread names, etc.) — keep so the trace is valid.
            if ev.get("ph").and_then(serde_json::Value::as_str) == Some("M") {
                return true;
            }
            // The kept batches' own annotations.
            if let Some((bid, _)) = ev
                .get("name")
                .and_then(serde_json::Value::as_str)
                .and_then(parse_batch_annotation)
            {
                return batch_ids.contains(&bid);
            }
            // GPU kernels attributed to a kept batch.
            is_gpu_kernel(ev)
                && attribution
                    .batch_of(ev)
                    .is_some_and(|id| batch_ids.contains(&id))
        };

        events.iter().filter(|e| keep(e)).cloned().collect()
    };

    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "traceEvents".to_string(),
            serde_json::Value::Array(filtered),
        );
    }
    serde_json::to_string(&value).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    // A fixture mimicking libkineto's Chrome-trace schema: a batch annotation
    // (emitted both CPU-side and GPU-joined), three GPU kernels inside the
    // window (one joined by External id, two by time containment), and one
    // kernel outside any window (must be dropped, not misattributed).
    const FIXTURE: &str = r#"{
      "traceEvents": [
        {"ph":"X","cat":"user_annotation","name":"batch id=7 type=decode n=2","pid":1,"tid":1,"ts":1000,"dur":500},
        {"ph":"X","cat":"gpu_user_annotation","name":"batch id=7 type=decode n=2","pid":0,"tid":7,"ts":1000,"dur":500},
        {"ph":"X","cat":"kernel","name":"matmul","pid":0,"tid":7,"ts":1100,"dur":50,"args":{"External id":7,"stream":7,"device":0,"grid":[128,1,1],"block":[256,1,1]}},
        {"ph":"X","cat":"kernel","name":"matmul","pid":0,"tid":7,"ts":1200,"dur":40,"args":{"stream":7,"device":0}},
        {"ph":"X","cat":"kernel","name":"flash_attn","pid":0,"tid":7,"ts":1300,"dur":60,"args":{"stream":7,"device":0}},
        {"ph":"X","cat":"kernel","name":"orphan_kernel","pid":0,"tid":7,"ts":9000,"dur":10,"args":{"stream":7}}
      ]
    }"#;

    /// A kernel's wall-clock timestamp is `baseTimeNanoseconds + ts`: libkineto
    /// writes `ts` relative to that base, not as absolute epoch µs. Pins the
    /// real (`baseTimeNanoseconds`, `ts`) pair from a B200 capture so the
    /// anchoring cannot silently regress.
    #[test]
    fn kernel_timestamps_are_anchored_on_base_time_nanoseconds() {
        // Real capture fields: a kernel launched 87 days past the base.
        let json = r#"{"baseTimeNanoseconds":1782967788000000000,"traceEvents":[
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=9 type=decode n=1","ts":7551180780000.0,"dur":700,"pid":0,"tid":0},
            {"ph":"X","cat":"kernel","name":"warmup_fill_0f0f0f0f","pid":0,"tid":14,"ts":7551180780600.0,"dur":5.0,"args":{"External id":9,"stream":14,"device":0}}
        ]}"#;
        let groups = parse_and_group(json).expect("parse");
        let k = &groups[0].kernels[0];
        // The expectation is `base + ts`, in µs: 1782967788000000 + 7551180780600.
        assert_eq!(
            k.start,
            UNIX_EPOCH + Duration::from_micros(1_790_518_968_780_600)
        );
        assert_eq!(
            k.end,
            UNIX_EPOCH + Duration::from_micros(1_790_518_968_780_605)
        );
    }

    /// Traces from older libkineto carry no `baseTimeNanoseconds` and wrote
    /// absolute epoch µs; the conversion must keep reading those that way.
    #[test]
    fn a_trace_without_base_time_keeps_absolute_microseconds() {
        let groups = parse_and_group(FIXTURE).expect("parse");
        let k = &groups[0].kernels[0]; // matmul, ts=1100 µs, dur=50
        assert_eq!(k.start, UNIX_EPOCH + Duration::from_micros(1100));
        assert_eq!(k.end, UNIX_EPOCH + Duration::from_micros(1150));
    }

    /// The trace JSON is untrusted: adversarial timestamps must never panic.
    /// A `ts` whose conversion overflows — `i64::MAX` µs alone already exceeds
    /// the ns epoch range — drops the record whole instead of saturating one
    /// bound to the epoch, and the containment fallback stays overflow-safe
    /// where two annotations union into a full-range [`i64::MIN`, `i64::MAX`]
    /// window (the `wide-tie` case below exercises its width comparison).
    #[test]
    fn adversarial_timestamps_drop_the_record_instead_of_panicking() {
        let json = r#"{"baseTimeNanoseconds":1782967788000000000,"traceEvents":[
            {"ph":"X","cat":"user_annotation","name":"batch id=4 type=decode n=1","ts":100,"dur":700,"pid":0,"tid":0},
            {"ph":"X","cat":"kernel","name":"overflowing","pid":0,"tid":14,"ts":9223372036854775807,"dur":5,"args":{"External id":4,"stream":14}},
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=5","ts":-9223372036854775808,"dur":0,"pid":0,"tid":0},
            {"ph":"X","cat":"user_annotation","name":"batch id=5","ts":9223372036854775807,"dur":0,"pid":0,"tid":0},
            {"ph":"X","cat":"kernel","name":"fallback","pid":0,"tid":14,"ts":100,"dur":5,"args":{"stream":14}}
        ]}"#;
        let groups = parse_and_group(json).expect("parse must not panic");
        assert_eq!(groups.len(), 1, "batch 5's absurd window forms no group");
        assert_eq!(groups[0].batch_id, 4);
        // The overflowing kernel is gone; the External-id-less kernel reaches
        // the containment fallback, whose tightest fit is batch 4's 700us
        // window, not batch 5's full-range one.
        assert_eq!(groups[0].kernels.len(), 1);
        assert_eq!(groups[0].kernels[0].name, "fallback");
    }

    /// A kernel record whose window cannot be represented drops whole: an end
    /// bound past `i64::MAX`, or a negative duration — representable, but the
    /// span would end before it starts. Replaying only the representable
    /// bound would export a reversed span, and the synthetic batch window
    /// (min/max over the kernels) would inherit it.
    #[test]
    fn unrepresentable_kernel_records_drop_whole() {
        for (label, bad) in [
            (
                "end bound overflows",
                r#"{"ph":"X","cat":"kernel","name":"bad","pid":0,"tid":14,"ts":110,"dur":9223372036854775807,"args":{"External id":4,"stream":14}}"#,
            ),
            (
                "negative duration",
                r#"{"ph":"X","cat":"kernel","name":"bad","pid":0,"tid":14,"ts":300,"dur":-50,"args":{"External id":4,"stream":14}}"#,
            ),
            (
                "duration beyond i64 range",
                r#"{"ph":"X","cat":"kernel","name":"bad","pid":0,"tid":14,"ts":200,"dur":9223372036854775808,"args":{"External id":4,"stream":14}}"#,
            ),
        ] {
            let json = format!(
                r#"{{"baseTimeNanoseconds":1782967788000000000,"traceEvents":[
                    {{"ph":"X","cat":"user_annotation","name":"batch id=4 type=decode n=1","ts":100,"dur":700,"pid":0,"tid":0}},
                    {{"ph":"X","cat":"kernel","name":"ok","pid":0,"tid":14,"ts":200,"dur":10,"args":{{"External id":4,"stream":14}}}},
                    {bad}
                ]}}"#
            );
            let groups = parse_and_group(&json).expect("parse must not panic");
            assert_eq!(groups.len(), 1, "{label}");
            let kernels = &groups[0].kernels;
            assert_eq!(
                kernels.len(),
                1,
                "only the representable record survives: {label}"
            );
            assert_eq!(kernels[0].name, "ok");
            assert!(kernels[0].start < kernels[0].end, "{label}");
        }
    }

    /// A malformed annotation is rejected before window union: merging a
    /// negative-`dur` event — including a fractional `-0.5` that truncates
    /// toward zero — or one whose `ts + dur` end bound is unrepresentable,
    /// or one whose raw number is out of i64 range (the float-to-integer
    /// cast saturates it into a plausible-looking bound), widens a valid
    /// window in some direction and misattributes unrelated kernels
    /// through the containment fallback.
    #[test]
    fn malformed_annotations_do_not_widen_batch_windows() {
        for (label, bad) in [
            (
                "negative duration",
                r#"{"ph":"X","cat":"gpu_user_annotation","name":"batch id=4","ts":0,"dur":-1,"pid":0,"tid":0}"#,
            ),
            (
                "fractional negative duration",
                r#"{"ph":"X","cat":"user_annotation","name":"batch id=4","ts":5000,"dur":-0.5,"pid":0,"tid":0}"#,
            ),
            (
                "end bound overflows",
                r#"{"ph":"X","cat":"user_annotation","name":"batch id=4","ts":9223372036854775802,"dur":10,"pid":0,"tid":0}"#,
            ),
            (
                "duration beyond i64 range",
                r#"{"ph":"X","cat":"user_annotation","name":"batch id=4","ts":-1000000,"dur":9223372036854775808,"pid":0,"tid":0}"#,
            ),
            (
                "timestamp beyond i64 range",
                r#"{"ph":"X","cat":"user_annotation","name":"batch id=4","ts":9223372036854775808,"dur":0,"pid":0,"tid":0}"#,
            ),
            (
                "negative timestamp beyond i64 range rounds inward",
                r#"{"ph":"X","cat":"user_annotation","name":"batch id=4","ts":-9223372036854775809,"dur":0,"pid":0,"tid":0}"#,
            ),
        ] {
            // A stray kernel on either side of the valid [1000, 1100] window:
            // whichever direction a malformed union widens, one is swallowed.
            let json = format!(
                r#"{{"baseTimeNanoseconds":1782967788000000000,"traceEvents":[
                    {{"ph":"X","cat":"user_annotation","name":"batch id=4 type=decode n=1","ts":1000,"dur":100,"pid":0,"tid":0}},
                    {bad},
                    {{"ph":"X","cat":"kernel","name":"stray-early","pid":0,"tid":14,"ts":500,"dur":5,"args":{{"stream":14}}}},
                    {{"ph":"X","cat":"kernel","name":"stray-late","pid":0,"tid":14,"ts":5000,"dur":5,"args":{{"stream":14}}}},
                    {{"ph":"X","cat":"kernel","name":"in-window","pid":0,"tid":14,"ts":1050,"dur":5,"args":{{"stream":14}}}}
                ]}}"#
            );
            let groups = parse_and_group(&json).expect("parse must not panic");
            assert_eq!(groups.len(), 1, "{label}");
            assert_eq!(
                groups[0].kernels.len(),
                1,
                "no stray kernel is swallowed: {label}"
            );
            assert_eq!(groups[0].kernels[0].name, "in-window");
        }
    }

    /// The op aggregate keeps an exact `i128` sum — 1,300 max-representable
    /// durations overflow `i64` — so the mean stays the true average instead
    /// of shrinking with the count once the exported total clamps.
    #[test]
    fn op_totals_keep_an_exact_sum_beyond_i64() {
        let rec = |dur_us: i64| KernelRecord {
            name: "big".to_string(),
            kind: "kernel",
            start: UNIX_EPOCH,
            end: UNIX_EPOCH,
            dur_us,
            launch_to_start_ns: None,
            grid: None,
            block: None,
            stream: None,
            device: None,
            registers: None,
            occupancy_pct: None,
            shared_mem: None,
        };
        let kernels: Vec<KernelRecord> = std::iter::repeat_with(|| rec(7_440_404_248_854_775))
            .take(1300)
            .collect();
        let aggs = aggregate_ops(&kernels);
        assert_eq!(aggs.len(), 1);
        assert_eq!(aggs[0].count, 1300);
        assert_eq!(aggs[0].total_us, 9_672_525_523_511_207_500);
        assert!(aggs[0].total_us > i128::from(i64::MAX));
    }

    /// A `baseTimeNanoseconds` that is present but not an integer is rejected
    /// outright: falling back to base 0 would silently replay the trace
    /// decades early — the exact bug this module's anchoring exists to fix.
    /// Only a genuinely absent field keeps the legacy absolute-µs reading.
    #[test]
    fn a_present_but_malformed_base_time_is_rejected() {
        for malformed in [
            "\"1782967788000000000\"",
            "null",
            "1.782967788e18",
            "1e30",
            "-1",
        ] {
            let json = format!(
                "{{\"baseTimeNanoseconds\":{malformed},\"traceEvents\":[
                    {{\"ph\":\"X\",\"cat\":\"user_annotation\",\"name\":\"batch id=4 type=decode n=1\",\"ts\":100,\"dur\":700,\"pid\":0,\"tid\":0}}
                ]}}"
            );
            let err = parse_and_group(&json)
                .expect_err("a malformed base must fail the trace, not fall back");
            assert!(
                err.contains("baseTimeNanoseconds"),
                "the error must name the offending field: {err}"
            );
        }
    }

    /// Regression for the containment tie-break: two containing windows both
    /// wider than `i64::MAX` must still order by their exact widths. Batch 5
    /// spans the full range and batch 9 only [`i64::MIN`, 1], and batch 5's
    /// smaller ID is the one a saturating comparator would wrongly favor.
    #[test]
    fn containment_prefers_the_tighter_of_two_overwide_windows() {
        let json = r#"{"baseTimeNanoseconds":1782967788000000000,"traceEvents":[
            {"ph":"X","cat":"user_annotation","name":"batch id=9 type=decode n=1","ts":-9223372036854775808,"dur":0,"pid":0,"tid":0},
            {"ph":"X","cat":"user_annotation","name":"batch id=9 type=decode n=1","ts":1,"dur":0,"pid":0,"tid":0},
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=5","ts":-9223372036854775808,"dur":0,"pid":0,"tid":0},
            {"ph":"X","cat":"user_annotation","name":"batch id=5","ts":9223372036854775807,"dur":0,"pid":0,"tid":0},
            {"ph":"X","cat":"kernel","name":"wide-tie","pid":0,"tid":14,"ts":0,"dur":5,"args":{"stream":14}}
        ]}"#;
        let groups = parse_and_group(json).expect("parse must not panic");
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].batch_id, 9, "the tighter window must win");
        assert_eq!(groups[0].kernels[0].name, "wide-tie");
    }

    // The shape of a B200 capture's prefill batch. Batch 11 runs
    // eagerly, so its kernel has a host launch but carries the `External id` of
    // the nested `matmul` range (12), which is also the next batch's id, and it
    // runs on the GPU after the batch's CPU range has closed. Batches 12 and 13
    // replay CUDA graphs: no launch events, and `gpu_user_annotation` windows
    // that start at an earlier batch's first kernel.
    const EAGER_THEN_GRAPH: &str = r#"{
      "traceEvents": [
        {"ph":"X","cat":"user_annotation","name":"batch id=11 type=prefill n=1","ts":1000,"dur":1000,"args":{"External id":11}},
        {"ph":"X","cat":"user_annotation","name":"matmul","ts":1050,"dur":100,"args":{"External id":12}},
        {"ph":"X","cat":"cuda_driver","name":"cuLaunchKernelEx","ts":1100,"dur":5,"args":{"External id":12,"correlation":5}},
        {"ph":"X","cat":"kernel","name":"prefill_matmul","ts":2600,"dur":40,"args":{"External id":12,"correlation":5}},
        {"ph":"X","cat":"user_annotation","name":"batch id=12 type=decode n=1","ts":2100,"dur":400,"args":{"External id":12}},
        {"ph":"X","cat":"gpu_user_annotation","name":"batch id=12 type=decode n=1","ts":2550,"dur":1450,"args":{"External id":12}},
        {"ph":"X","cat":"kernel","name":"decode_12","ts":3000,"dur":20,"args":{"External id":12,"correlation":40,"graph id":3}},
        {"ph":"X","cat":"user_annotation","name":"batch id=13 type=decode n=1","ts":4100,"dur":400,"args":{"External id":13}},
        {"ph":"X","cat":"gpu_user_annotation","name":"batch id=13 type=decode n=1","ts":2550,"dur":3450,"args":{"External id":13}},
        {"ph":"X","cat":"kernel","name":"decode_13","ts":5000,"dur":20,"args":{"External id":13,"correlation":41,"graph id":3}}
      ]
    }"#;

    #[test]
    fn an_eager_kernel_belongs_to_the_batch_that_launched_it() {
        let groups = parse_and_group(EAGER_THEN_GRAPH).expect("parse");
        let names: Vec<(u64, Vec<&str>)> = groups
            .iter()
            .map(|g| {
                (
                    g.batch_id,
                    g.kernels.iter().map(|k| k.name.as_str()).collect(),
                )
            })
            .collect();
        assert_eq!(
            names,
            vec![
                (11, vec!["prefill_matmul"]),
                (12, vec!["decode_12"]),
                (13, vec!["decode_13"]),
            ]
        );
        assert_eq!(groups[0].kind.as_deref(), Some("prefill"));
    }

    #[test]
    fn a_scoped_trace_keeps_the_eager_kernels_its_batch_launched() {
        use std::collections::BTreeSet;
        let prefill: BTreeSet<u64> = [11].into_iter().collect();
        let out = filter_chrome_trace(EAGER_THEN_GRAPH, &prefill).unwrap();
        assert!(out.contains("prefill_matmul"));
        assert!(!out.contains("decode_12") && !out.contains("decode_13"));
    }

    #[test]
    fn groups_kernels_by_batch_window_and_external_id() {
        let groups = parse_and_group(FIXTURE).expect("parse");
        assert_eq!(groups.len(), 1, "one batch window, orphan kernel dropped");
        let g = &groups[0];
        assert_eq!(g.batch_id, 7);
        assert_eq!(g.kind.as_deref(), Some("decode"));
        assert_eq!(g.kernels.len(), 3, "3 in-window kernels, orphan excluded");
        assert!(g.kernels.iter().all(|k| k.name != "orphan_kernel"));
    }

    #[test]
    fn aggregates_by_op_name() {
        let groups = parse_and_group(FIXTURE).expect("parse");
        let aggs = aggregate_ops(&groups[0].kernels);
        // BTreeMap over op name ⇒ deterministic order: flash_attn, matmul.
        assert_eq!(aggs.len(), 2);
        let matmul = aggs.iter().find(|a| a.op == "matmul").unwrap();
        assert_eq!(matmul.count, 2);
        assert_eq!(matmul.total_us, 90);
        assert_eq!(matmul.max_us, 50);
        let attn = aggs.iter().find(|a| a.op == "flash_attn").unwrap();
        assert_eq!(attn.count, 1);
        assert_eq!(attn.total_us, 60);
    }

    #[test]
    fn kernel_shape_args_are_parsed() {
        let groups = parse_and_group(FIXTURE).expect("parse");
        let matmul_with_shape = groups[0]
            .kernels
            .iter()
            .find(|k| k.grid.is_some())
            .expect("one kernel carries grid/block");
        assert_eq!(matmul_with_shape.grid.as_deref(), Some("[128,1,1]"));
        assert_eq!(matmul_with_shape.block.as_deref(), Some("[256,1,1]"));
        assert_eq!(matmul_with_shape.stream, Some(7));
        assert_eq!(matmul_with_shape.device, Some(0));
    }

    #[test]
    fn parse_batch_annotation_forms() {
        assert_eq!(
            parse_batch_annotation("batch id=42 type=decode n=8"),
            Some((42, Some("decode".to_string())))
        );
        assert_eq!(
            parse_batch_annotation("batch id=0 type=prefill n=1"),
            Some((0, Some("prefill".to_string())))
        );
        assert_eq!(parse_batch_annotation("batch id=5"), Some((5, None)));
        assert_eq!(parse_batch_annotation("Executor::execute"), None);
    }

    #[test]
    fn sanitize_op_truncates_on_char_boundary() {
        assert_eq!(sanitize_op("matmul"), "matmul");
        let long_ascii = "a".repeat(200);
        assert_eq!(sanitize_op(&long_ascii), format!("{}…", "a".repeat(80)));
        // A multi-byte char straddling the 80-byte cut must not panic the
        // byte slice; the cut backs off to the previous char boundary.
        let straddling = format!("{}é", "a".repeat(79));
        assert_eq!(sanitize_op(&straddling), format!("{}…", "a".repeat(79)));
    }

    #[test]
    fn empty_or_annotationless_trace_yields_no_groups() {
        assert!(parse_and_group(r#"{"traceEvents":[]}"#).unwrap().is_empty());
        // Kernels with no batch window and no External id are unattributable.
        let no_window = r#"{"traceEvents":[
            {"ph":"X","cat":"kernel","name":"k","ts":10,"dur":1}
        ]}"#;
        assert!(parse_and_group(no_window).unwrap().is_empty());
    }

    #[test]
    fn disabled_config_is_the_default() {
        let cfg = Config::disabled();
        assert!(!cfg.enabled);
        assert_eq!(cfg.default_level, KernelTraceLevel::Off);
    }

    #[test]
    fn write_scoped_traces_produces_per_request_filtered_files() {
        let dir = std::env::temp_dir().join(format!("mach-kx-scoped-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = Config {
            enabled: true,
            default_level: KernelTraceLevel::Kernel,
            allow_headers: true,
            kernel_sample_stride: 8,
            trace_path: dir.join("cap.json"),
            max_kernel_spans: 1000,
        };
        // Two batches (71, 72) belonging to two different requests.
        let json = r#"{"traceEvents":[
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=71 type=decode n=1","ts":1000,"dur":500},
            {"ph":"X","cat":"kernel","name":"kA","ts":1100,"dur":50,"args":{"External id":71}},
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=72 type=decode n=1","ts":5000,"dur":500},
            {"ph":"X","cat":"kernel","name":"kB","ts":5100,"dur":50,"args":{"External id":72}}
        ]}"#;
        let sc = SpanContext::empty_context();
        let mut batches: BTreeMap<u64, BatchEntry> = BTreeMap::new();
        batches.insert(
            71,
            (sc.clone(), KernelTraceLevel::Kernel, vec!["kx-reqA".into()]),
        );
        batches.insert(72, (sc, KernelTraceLevel::Kernel, vec!["kx-reqB".into()]));

        write_scoped_traces(&cfg, json, &batches);

        // reqA's scoped file contains batch 71 only.
        let path_a = scoped_trace_path("kx-reqA").expect("reqA scoped path");
        let a = std::fs::read_to_string(&path_a).unwrap();
        assert!(a.contains("batch id=71") && a.contains("kA"));
        assert!(!a.contains("batch id=72") && !a.contains("kB"));
        // Both requests are listed.
        let list = list_scoped_traces();
        assert!(list.iter().any(|(r, _)| r == "kx-reqA"));
        assert!(list.iter().any(|(r, _)| r == "kx-reqB"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn budget_group(batch_id: u64, kernels: &[&str]) -> BatchGroup {
        BatchGroup {
            batch_id,
            kind: None,
            kernels: kernels
                .iter()
                .map(|name| KernelRecord {
                    name: (*name).to_string(),
                    kind: "kernel",
                    start: UNIX_EPOCH,
                    end: UNIX_EPOCH + Duration::from_micros(1),
                    dur_us: 1,
                    launch_to_start_ns: None,
                    grid: None,
                    block: None,
                    stream: None,
                    device: None,
                    registers: None,
                    occupancy_pct: None,
                    shared_mem: None,
                })
                .collect(),
        }
    }

    /// The queue size `span_budget` gives a capture, and the spans the export
    /// then emits into it: pass spans, aggregates and per-kernel spans.
    fn budget_and_emitted(
        max_kernel_spans: usize,
        groups: &[BatchGroup],
        levels: &[(u64, KernelTraceLevel)],
    ) -> (usize, usize) {
        let cfg = Config {
            enabled: true,
            default_level: KernelTraceLevel::Off,
            allow_headers: true,
            kernel_sample_stride: 2,
            trace_path: PathBuf::from("unused.json"),
            max_kernel_spans,
        };
        let batches: BTreeMap<u64, BatchEntry> = levels
            .iter()
            .map(|&(id, level)| (id, (SpanContext::empty_context(), level, Vec::new())))
            .collect();
        let (plan, _) = plan_export(&cfg, groups, &batches);
        let counts = emit_plan(&global::tracer("kernel-export-test"), &cfg, &plan);
        (
            span_budget(&cfg, &plan),
            plan.len() + counts.agg_spans + counts.kernel_spans,
        )
    }

    /// A capture's queue must hold every span its export emits, or the
    /// overflow is dropped silently. The level is chosen per batch, so
    /// aggregates and per-kernel spans are budgeted independently.
    #[test]
    fn span_budget_holds_every_span_at_each_level_and_mixed() {
        use KernelTraceLevel::{Batch, Full, Kernel, KernelSampled, Op};
        let distinct = ["a", "b", "c"];
        let groups = [
            budget_group(1, &distinct),
            budget_group(2, &distinct),
            budget_group(3, &distinct),
        ];
        let all = |level| [(1, level), (2, level), (3, level)];

        // Aggregates: one per distinct op, the worst case being one per kernel.
        assert_eq!(budget_and_emitted(100, &groups, &all(Op)), (12, 12));
        // Per-kernel, under and over the capture-wide cap.
        assert_eq!(budget_and_emitted(100, &groups, &all(Kernel)), (12, 12));
        assert_eq!(budget_and_emitted(100, &groups, &all(Full)), (12, 12));
        assert_eq!(budget_and_emitted(4, &groups, &all(Kernel)), (7, 7));
        // Stride 2: batches 1 and 3 export per-kernel, batch 2 only its pass.
        assert_eq!(
            budget_and_emitted(100, &groups, &all(KernelSampled)),
            (9, 9)
        );
        // Batch level: pass spans alone.
        assert_eq!(budget_and_emitted(100, &groups, &all(Batch)), (3, 3));

        // Mixed with the cap hit: the `Op` batch's aggregates don't count
        // against the per-kernel cap, so they need room of their own.
        let mixed = [(1, Op), (2, Kernel), (3, Kernel)];
        assert_eq!(budget_and_emitted(4, &groups, &mixed), (10, 10));
        let mixed = [(1, Op), (2, KernelSampled), (3, Full)];
        assert_eq!(budget_and_emitted(100, &groups, &mixed), (12, 12));

        // Repeated op names aggregate to fewer spans than the budget allows.
        let repeated = [budget_group(1, &["a", "a", "a"])];
        let (budget, emitted) = budget_and_emitted(100, &repeated, &[(1, Op)]);
        assert!(emitted <= budget, "{emitted} spans, budget {budget}");
    }

    #[test]
    fn level_parse_and_order() {
        use KernelTraceLevel::{Batch, Full, Kernel, KernelSampled, Off, Op};
        assert_eq!(KernelTraceLevel::parse("off"), Some(Off));
        assert_eq!(KernelTraceLevel::parse("BATCH"), Some(Batch));
        assert_eq!(KernelTraceLevel::parse("op"), Some(Op));
        assert_eq!(
            KernelTraceLevel::parse("kernel_sampled"),
            Some(KernelSampled)
        );
        assert_eq!(
            KernelTraceLevel::parse("kernel-sampled"),
            Some(KernelSampled)
        );
        assert_eq!(KernelTraceLevel::parse("kernel"), Some(Kernel));
        assert_eq!(KernelTraceLevel::parse("full"), Some(Full));
        assert_eq!(KernelTraceLevel::parse("bogus"), None);
        // Ordering drives `max(member levels)` and the aggregate/per-kernel gates.
        assert!(Off < Batch && Batch < Op && Op < KernelSampled);
        assert!(KernelSampled < Kernel && Kernel < Full);
        assert!(Op.emits_aggregates() && !Kernel.emits_aggregates());
        assert!(Kernel.emits_per_kernel() && KernelSampled.emits_per_kernel());
        assert!(!Op.emits_per_kernel() && !Batch.emits_per_kernel());
        assert_eq!(Off.to_string(), "off");
        assert_eq!(KernelSampled.to_string(), "kernel-sampled");
    }

    #[test]
    fn full_level_parses_extended_attrs() {
        let json = r#"{"traceEvents":[
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=3 type=decode n=1","ts":100,"dur":200},
            {"ph":"X","cat":"kernel","name":"mha","ts":110,"dur":20,"args":{"External id":3,"registers per thread":168,"est. achieved occupancy %":41.5,"shared memory":49152}}
        ]}"#;
        let g = &parse_and_group(json).unwrap()[0];
        let k = &g.kernels[0];
        assert_eq!(k.registers, Some(168));
        assert_eq!(k.occupancy_pct, Some(41.5));
        assert_eq!(k.shared_mem, Some(49152));
    }

    #[test]
    fn filter_chrome_trace_keeps_only_requested_batches() {
        use std::collections::BTreeSet;
        // Two batches (7, 8); filter to batch 7 only.
        let json = r#"{"traceEvents":[
            {"ph":"M","name":"process_name","args":{"name":"mach"}},
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=7 type=decode n=1","ts":1000,"dur":500},
            {"ph":"X","cat":"kernel","name":"k7","ts":1100,"dur":50,"args":{"External id":7}},
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=8 type=decode n=1","ts":5000,"dur":500},
            {"ph":"X","cat":"kernel","name":"k8","ts":5100,"dur":50,"args":{"External id":8}}
        ]}"#;
        let ids: BTreeSet<u64> = [7].into_iter().collect();
        let out = filter_chrome_trace(json, &ids).unwrap();
        assert!(out.contains("batch id=7") && out.contains("\"k7\""));
        assert!(!out.contains("batch id=8") && !out.contains("\"k8\""));
        // Metadata is always retained so the trace stays valid.
        assert!(out.contains("process_name"));
    }

    fn attr(attrs: &[KeyValue], key: &str) -> Option<opentelemetry::Value> {
        attrs
            .iter()
            .find(|kv| kv.key.as_str() == key)
            .map(|kv| kv.value.clone())
    }

    /// The execute span carries the batch's GPU busy time, so a reader has it
    /// at levels that export no kernel spans.
    #[test]
    fn execute_span_carries_the_batchs_busy_time() {
        let groups = parse_and_group(FIXTURE).expect("parse");
        let attrs = execute_attrs(&groups[0]);
        // matmul 50 µs, matmul 40 µs and flash_attn 60 µs, with gaps between.
        assert_eq!(
            attr(&attrs, "max.batch.busy_ns"),
            Some(opentelemetry::Value::I64(150_000))
        );
        assert_eq!(
            attr(&attrs, "max.kernel.count"),
            Some(opentelemetry::Value::I64(3))
        );
        assert_eq!(
            attr(&attrs, "max.batch.id"),
            Some(opentelemetry::Value::I64(7))
        );
    }

    /// Kernels on different streams overlap; their shared time counts once.
    #[test]
    fn busy_time_counts_overlapping_kernels_once() {
        let json = r#"{"traceEvents":[
            {"ph":"X","cat":"gpu_user_annotation","name":"batch id=3 type=decode n=1","ts":1000,"dur":1000,"pid":0,"tid":0},
            {"ph":"X","cat":"kernel","name":"a","pid":0,"tid":7,"ts":1100,"dur":100,"args":{"External id":3,"stream":7}},
            {"ph":"X","cat":"kernel","name":"b","pid":0,"tid":8,"ts":1150,"dur":100,"args":{"External id":3,"stream":8}},
            {"ph":"X","cat":"gpu_memcpy","name":"copy","pid":0,"tid":9,"ts":1500,"dur":10,"args":{"External id":3,"stream":9}}
        ]}"#;
        let groups = parse_and_group(json).expect("parse");
        assert_eq!(groups[0].kernels.len(), 3);
        // a and b cover 1100-1250 together; the copy adds 10 µs.
        assert_eq!(busy_ns(&groups[0].kernels), 160_000);
    }

    /// Each activity says what it is, and an eagerly launched one how long it
    /// waited between its launch call and the GPU.
    #[test]
    fn kernel_spans_carry_kind_and_launch_latency() {
        let json = r#"{"traceEvents":[
            {"ph":"X","cat":"user_annotation","name":"batch id=5 type=prefill n=1","pid":1,"tid":1,"ts":1000,"dur":1000},
            {"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1010,"dur":5,"args":{"correlation":21}},
            {"ph":"X","cat":"kernel","name":"eager","pid":0,"tid":7,"ts":1040,"dur":50,"args":{"correlation":21,"stream":7}},
            {"ph":"X","cat":"cuda_runtime","name":"cudaMemcpyAsync","pid":1,"tid":1,"ts":1020,"dur":5,"args":{"correlation":22}},
            {"ph":"X","cat":"gpu_memcpy","name":"Memcpy HtoD","pid":0,"tid":8,"ts":1100,"dur":10,"args":{"correlation":22,"stream":8}},
            {"ph":"X","cat":"gpu_memset","name":"Memset","pid":0,"tid":8,"ts":1200,"dur":2,"args":{"External id":5,"stream":8}},
            {"ph":"X","cat":"kernel","name":"replayed","pid":0,"tid":7,"ts":1300,"dur":20,"args":{"External id":5,"stream":7}}
        ]}"#;
        let groups = parse_and_group(json).expect("parse");
        let g = &groups[0];
        let by_name = |name: &str| -> Vec<KeyValue> {
            let k = g.kernels.iter().find(|k| k.name == name).expect(name);
            kernel_attrs(g, k, KernelTraceLevel::Kernel)
        };
        let kind = |name: &str| attr(&by_name(name), "max.kernel.kind");
        let lag = |name: &str| attr(&by_name(name), "max.kernel.launch_to_start_ns");

        assert_eq!(kind("eager"), Some(opentelemetry::Value::from("kernel")));
        assert_eq!(
            kind("Memcpy HtoD"),
            Some(opentelemetry::Value::from("memcpy"))
        );
        assert_eq!(kind("Memset"), Some(opentelemetry::Value::from("memset")));
        assert_eq!(kind("replayed"), Some(opentelemetry::Value::from("kernel")));
        assert_eq!(lag("eager"), Some(opentelemetry::Value::I64(30_000)));
        assert_eq!(lag("Memcpy HtoD"), Some(opentelemetry::Value::I64(80_000)));
        // No launch call shares their correlation id.
        assert_eq!(lag("Memset"), None);
        assert_eq!(lag("replayed"), None);
    }

    /// The trace is untrusted: a launch stamped after its kernel started gets
    /// no latency rather than a negative one.
    #[test]
    fn a_launch_after_its_kernel_gets_no_latency() {
        for launch in [1500.0, 1040.875] {
            let json = serde_json::json!({"traceEvents": [
                {"cat": "user_annotation", "name": "batch id=5", "ts": 1000, "dur": 1000},
                {"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": launch, "args": {"correlation": 21}},
                {"cat": "kernel", "name": "early", "ts": 1040.125, "dur": 50, "args": {"correlation": 21}}
            ]});
            let groups = parse_and_group(&json.to_string()).expect("parse");
            assert_eq!(groups[0].kernels[0].launch_to_start_ns, None);
        }
    }

    #[test]
    fn launch_latency_preserves_fractional_microseconds() {
        for offset in [0.0, 7_551_180_780_000.0] {
            let json = serde_json::json!({"traceEvents": [
                {"cat": "user_annotation", "name": "batch id=5", "ts": offset + 1000.0, "dur": 1000},
                {"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": offset + 1010.875, "args": {"correlation": 21}},
                {"cat": "kernel", "name": "eager", "ts": offset + 1040.125, "dur": 50, "args": {"correlation": 21}}
            ]});
            let groups = parse_and_group(&json.to_string()).unwrap();
            let attrs = kernel_attrs(&groups[0], &groups[0].kernels[0], KernelTraceLevel::Kernel);
            assert_eq!(
                attr(&attrs, "max.kernel.launch_to_start_ns"),
                Some(opentelemetry::Value::I64(29_250))
            );
        }
    }

    #[test]
    fn nanosecond_conversion_rejects_unrepresentable_timestamps() {
        for timestamp in [
            serde_json::json!(i64::MAX),
            serde_json::json!(i64::MIN),
            serde_json::json!(9_223_372_036_854_776.0),
            serde_json::json!(-9_223_372_036_854_776.0),
            serde_json::json!("1040.125"),
        ] {
            assert_eq!(ev_ns(&serde_json::json!({"ts": timestamp}), "ts"), None);
        }
        assert_eq!(ev_ns(&serde_json::json!({"ts": 0}), "ts"), Some(0));
    }
}
