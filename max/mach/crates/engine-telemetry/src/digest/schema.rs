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
//! The profile-digest wire schema.
//!
//! One versioned, bounded JSON document is the entire agent-facing contract, so
//! everything here is additive-only: fields may be added, never renamed or
//! removed, and [`SCHEMA_VERSION`] rises only on a breaking change. Sections a
//! given build cannot fill are `None` rather than zero, and the reason lands in
//! [`Provenance::known_limitations`] — a consumer must be able to tell "not
//! measured" from "measured as zero".

use serde::{Deserialize, Serialize};

/// Wire-format version. Bump only for a breaking change; additive fields do not.
pub const SCHEMA_VERSION: u32 = 1;

/// Hard ceiling on a serialized digest. The document is sized to fit in an LLM
/// context window alongside the rest of a conversation, so this is a cap the
/// serializer enforces by truncating ranked lists, not a guideline.
pub const MAX_DIGEST_BYTES: usize = 32 * 1024;

/// How a digest was produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DigestKind {
    /// Derived from live cumulative counters, no capture armed.
    SteadyState,
    /// Produced by a bounded, explicitly-armed capture window.
    Capture,
    /// The delta between two digests.
    Diff,
}

/// What the measured window was limited by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bound {
    Gpu,
    Host,
    Mixed,
    /// Dominated by idle waiting with an empty queue: the workload, not the
    /// engine, is the limiter.
    IdleStarved,
    /// Not enough instrumentation present in this build to classify. The
    /// default, so an unclassified window never reads as a positive verdict.
    #[default]
    Unknown,
}

/// Finding severity, ordered so a digest can rank most-severe first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Low,
    Medium,
    High,
    Critical,
}

/// How much weight a consumer should put on a finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

/// Which layer of the stack a finding is actionable at. Ordered coarse to fine:
/// a fix at a coarser layer reshapes the finer ones, so a kernel-layer finding
/// is only worth acting on once the coarser layers are exhausted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    /// The workload itself, not the engine.
    Workload,
    Model,
    Serving,
    Graph,
    Kernel,
    /// The measurement setup is wrong or incomplete.
    Tooling,
}

/// Availability of one profiling capability, as reported by the preflight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityStatus {
    Available,
    /// Present but will produce reduced or unreliable data.
    Degraded,
    Unavailable,
    /// Cannot be determined from inside the process.
    Unknown,
}

/// A distribution summary. Never constructed without `n` and `method`, because
/// a consumer cannot judge a number without knowing how many samples produced
/// it and how it was derived.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stat {
    pub p50: f64,
    pub p99: f64,
    pub mean: f64,
    pub n: u64,
    pub unit: String,
    /// How the values were derived, e.g. bucket interpolation over a Prometheus
    /// histogram. Distinguishes an exact quantile from an estimated one.
    pub method: String,
    /// Percent of samples above the largest finite bucket bound. A quantile
    /// whose rank falls in that overflow can only be reported as the top bound,
    /// so it is a *lower bound*, not an estimate: at 90% saturation a p50 of
    /// `10000` means "at least 10000", however precise it looks. `mean` is
    /// computed from the histogram sum and stays exact either way, which is why
    /// a mean far above p99 is the tell. Absent when nothing overflowed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saturated_pct: Option<f64>,
}

/// A scalar with its sample count and derivation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scalar {
    pub value: f64,
    pub n: u64,
    pub unit: String,
    pub method: String,
}

/// Build and environment identity for the measured process.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BuildInfo {
    /// `debug` or `release`, from the compiled assertion state.
    pub profile: String,
    pub features: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_sha: Option<String>,
}

/// Accelerator identity for the measured process.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HwInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    pub device_count: usize,
    /// Whether SM clocks were pinned. Unpinned clocks make kernel durations
    /// non-reproducible, so any kernel-level finding must declare this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sm_clock_locked: Option<bool>,
}

/// Serving configuration that changes how the numbers should be read.
///
/// A flat bag of booleans on purpose: it mirrors the serving flags one-for-one,
/// and grouping them would obscure the wire format a consumer reads.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunFlags {
    pub device_graph_capture: bool,
    pub overlap: bool,
    pub in_flight_batching: bool,
    pub chunked_prefill: bool,
    pub prefix_caching: bool,
    pub expert_parallel: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec: Option<String>,
    pub max_batch_size: usize,
    pub max_length: usize,
    /// An endpoint was configured. Necessary for a connector to attach, not
    /// sufficient: a handshake can still fail, which no digest field sees.
    pub dkv_endpoint_configured: bool,
}

/// Identity of the process the digest describes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    pub build: BuildInfo,
    pub hw: HwInfo,
    pub flags: RunFlags,
}

/// Batch counts by construction type.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BatchCounts {
    pub prefill: u64,
    pub decode: u64,
    pub mixed: u64,
}

/// The measured window.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Window {
    pub wall_ms: f64,
    pub batches: BatchCounts,
    pub requests_completed: u64,
    /// True when the window is the whole process lifetime, so startup and idle
    /// are inside it and the wall-relative shares — `time_accounting`'s
    /// percentages and each phase row's `pct_wall` — read low. Rates defined
    /// against something other than wall, such as the serving throughputs, are
    /// unaffected.
    pub since_process_start: bool,
}

/// Request-level serving latency and throughput.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Serving {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft: Option<Stat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tpot: Option<Stat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_duration: Option<Stat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_wait: Option<Stat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_sequence_length: Option<Stat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_sequence_length: Option<Stat>,
    /// Aggregate prefill throughput: prefill tokens over the forward time of
    /// batches that did prefill work. The aggregate ratio, never a mean of
    /// per-batch rates — that form has produced a documented 6.9x
    /// misdiagnosis on this engine, so it is not exposed at all.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_throughput: Option<Scalar>,
    /// Aggregate decode throughput, same construction as `prefill_throughput`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_throughput: Option<Scalar>,
    /// Terminal request counts keyed by finish reason.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub finish_reasons: Vec<LabelledCount>,
}

/// A count carried with the label value it was recorded under.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelledCount {
    pub label: String,
    pub count: u64,
}

/// One phase's contribution to host time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseStat {
    pub phase: String,
    /// `leaf` phases are summed against wall clock; `detail` phases are nested
    /// inside a leaf and are reported but never summed.
    #[serde(default)]
    pub kind: String,
    /// True when the phase is spent waiting — on the device, the scheduler, or
    /// a client — rather than doing host work a change could remove. Optimizing
    /// a blocking phase means making something else faster, not this code.
    #[serde(default)]
    pub blocking: bool,
    /// Exact, summed from the recorded nanoseconds.
    pub total_ms: f64,
    /// Exact.
    pub pct_wall: f64,
    /// Estimated from a log2-microsecond histogram, so accurate only to an
    /// octave. Use `total_ms` for anything that must be exact.
    pub p50_us: f64,
    /// Estimated; see `p50_us`.
    pub p99_us: f64,
    /// Completed occurrences. A phase still in flight contributes to `total_ms`
    /// but not here, so a park that has not returned yet reads as 0 against a
    /// real total.
    pub n: u64,
}

/// Where the window's wall-clock time went.
///
/// The host phase breakdown and the device-busy measurement arrive in later
/// implementation layers; until then the fields are `None` and `bound` is
/// [`Bound::Unknown`] rather than a guess.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TimeAccounting {
    pub wall_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_busy_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_busy_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_busy_method: Option<String>,
    /// Cumulative host-measured forward-pass window over wall clock. This is
    /// *not* device busy time: it includes host enqueue and host blocking on
    /// completion. Present as a coarse stand-in until device timing exists, and
    /// labelled as such so it is never read as GPU utilization.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forward_window_pct: Option<Scalar>,
    /// Every recorded phase, most expensive first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub host_phases: Vec<PhaseStat>,
    /// Wall-clock share the leaf phases claim. Every phase is recorded from the
    /// one engine loop thread, so the leaves partition the window. Deliberately
    /// not clamped: a value above 100 means leaves that must be mutually
    /// exclusive overlapped, and nothing derived from them holds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accounted_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accounted_pct: Option<f64>,
    /// Wall-clock time no leaf phase claimed, clamped at zero — so an
    /// overlapping book has to be caught through `accounted_pct`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unaccounted_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unaccounted_pct: Option<f64>,
    pub bound: Option<Bound>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_rationale: Option<String>,
    /// The line the classification turned on. `bound` gates other findings —
    /// `cpu-hot-frame`'s severity, `kernel-optimization-candidate`'s critical-path
    /// half — so a reader told only "Mixed" can disagree with the verdict but not
    /// with where it was drawn. 48% device wait reads as device-bound to a human
    /// and lands on `mixed` only because the bar is 60.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_threshold: Option<Threshold>,
}

/// Scheduler and cache pressure over the window.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Pressure {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_depth: Option<Scalar>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub running_requests: Option<Scalar>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_used_pct: Option<Scalar>,
    /// Never filled: Mach no longer exports a preemption counter. Kept because
    /// the schema is additive-only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preemptions: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub extend_oom: Vec<LabelledCount>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_cache_hit_rate_pct: Option<Scalar>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<Stat>,
}

/// Speculative-decode behaviour, with engagement computed the correct way.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SpecDecode {
    pub enabled: bool,
    /// Fraction of decode batches that actually ran the spec path. Computed as
    /// eligible batches over decode batches — the acceptance histograms alone
    /// cannot distinguish "spec is off" from "spec runs and rarely accepts".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engagement_rate_pct: Option<Scalar>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_acceptance_length: Option<Stat>,
    /// Why batches did not engage the spec path, most frequent first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skip_reasons: Vec<LabelledCount>,
}

/// Device-graph capture behaviour.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphCapture {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub captured_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_hit_rate_pct: Option<Scalar>,
}

/// How a CPU profile was taken.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuSampling {
    pub hz: u32,
    pub duration_ms: f64,
    pub samples: u64,
    pub unwinder: String,
    /// What the sampler can and cannot see. Travels with the numbers because
    /// "no samples in this function" means "no CPU time", not "no time".
    pub method: String,
}

/// One thread's share of sampled CPU time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadCpu {
    pub name: String,
    pub samples: u64,
    pub pct: f64,
}

/// One symbol's share of sampled CPU time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotFrame {
    pub symbol: String,
    /// Share of samples whose innermost frame is this symbol — the time spent
    /// in this function's own code.
    pub self_pct: f64,
    /// Share of samples with this symbol anywhere on the stack, counted once
    /// per stack so recursion does not inflate it.
    pub total_pct: f64,
    pub self_samples: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crate_name: Option<String>,
    /// True when the symbol is a device synchronization call. It burns CPU
    /// while semantically waiting, so it is not host work a change can remove.
    pub device_sync: bool,
}

/// On-disk outputs too large to inline.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuArtifacts {
    /// Folded-stack file, readable by the usual flamegraph tooling.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collapsed: Option<String>,
}

/// A completed CPU sampling capture.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuProfile {
    pub sampling: CpuSampling,
    pub threads: Vec<ThreadCpu>,
    /// Ranked by self time, most expensive first.
    pub hot_frames: Vec<HotFrame>,
    /// Symbols omitted for being below the noise threshold or past the cap, so
    /// the list is never read as exhaustive.
    pub frames_below_threshold: usize,
    /// Share of samples inside a device synchronization call. A spin-waiting
    /// sync burns CPU while waiting; a high value here means much of the
    /// "CPU time" below is really device wait.
    pub device_sync_pct: f64,
    pub artifacts: CpuArtifacts,
}

/// What a capture covered.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuCoverage {
    pub captured_batches: u64,
    pub kernels: u64,
    pub devices: usize,
    /// Span from the first kernel start to the last kernel end. Percentages in
    /// this section are against this, not the process lifetime.
    pub window_ms: f64,
    pub method: String,
}

/// One device's busy time over the captured window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceBusy {
    pub device: i64,
    /// Union of kernel intervals, so concurrent streams are not double-counted.
    pub busy_ms: f64,
    pub busy_pct: f64,
}

/// One op's cost across the capture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelStat {
    pub op: String,
    pub count: u64,
    pub total_ms: f64,
    /// Share of summed kernel time. Not a share of the window: kernels overlap
    /// across streams, so these do not partition wall clock.
    pub pct_kernel_time: f64,
    pub mean_us: f64,
    /// Report the body cost from this, not the mean, when `variance_class` is
    /// `launch_bound`.
    pub median_us: f64,
    pub max_us: f64,
    /// `stable`, `bimodal`, `launch_bound`, or `unknown`.
    pub variance_class: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occupancy_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block: Option<String>,
    /// Speed-of-light percentage. Reserved for the kernel-profiler layer; a
    /// kernel-optimization recommendation needs it, and its absence means that
    /// layer has not run rather than that the kernel is at its limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sol_pct: Option<f64>,
    /// Dominant stall reason. Reserved for the kernel-profiler layer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_top: Option<String>,
}

/// One bracketing kernel pair and the idle time between them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GapPair {
    /// The op the stream had just finished.
    pub after: String,
    /// The op it went on to run.
    pub before: String,
    pub count: u64,
    pub total_ms: f64,
}

/// Device idle time between consecutive kernels on the same stream.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LaunchGaps {
    pub total_ms: f64,
    pub pct_of_window: f64,
    pub p99_us: f64,
    pub top_between: Vec<GapPair>,
}

/// Device-side summary of a kernel capture.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuProfile {
    pub coverage: GpuCoverage,
    /// Per device. Never summed across devices — the total would exceed the
    /// window and match no request's latency.
    pub busy: Vec<DeviceBusy>,
    /// The busiest device's share of the window, which is the figure that maps
    /// to latency.
    pub busiest_device_pct: f64,
    pub kernels_top: Vec<KernelStat>,
    pub kernels_below_threshold: usize,
    pub launch_gaps: LaunchGaps,
}

/// One ranked, evidence-backed observation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    /// Stable kebab-case identifier, safe to match on.
    pub id: String,
    pub title: String,
    pub severity: Severity,
    pub layer: Layer,
    pub confidence: Confidence,
    pub evidence: Evidence,
    /// Named preconditions and whether they held. A consumer must not act on a
    /// finding whose gates did not pass; encoding them here means the check
    /// cannot be skipped by forgetting to make it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gates: Vec<Gate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_hint: Option<String>,
    pub next_step: String,
}

/// The line a rule compared a measurement against.
///
/// Surfaced with every threshold-driven finding because a threshold is a
/// judgement, not a measurement. The value carries the authority of code while
/// having the epistemic status of someone's estimate, and a reader who cannot
/// see the line can only disagree with the number — not with where the line was
/// drawn. `basis` says where it came from, including when the answer is
/// "nobody calibrated this".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Threshold {
    pub value: f64,
    /// How `value` was compared, e.g. `at or above` / `below`.
    pub comparison: String,
    pub basis: String,
}

/// The measurement a finding rests on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evidence {
    /// Dotted path to the digest field this finding was derived from.
    pub metric: String,
    pub value: f64,
    pub unit: String,
    pub n: u64,
    pub method: String,
    /// The threshold that made this fire. Absent when the finding rests on a
    /// logical condition rather than a tunable line — an idle engine or an
    /// impossible accounting needs no threshold to be wrong.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<Threshold>,
}

/// A named precondition on a finding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate {
    pub name: String,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A measurement reported without a verdict.
///
/// Findings only fire for shapes somebody anticipated, so a digest made of
/// findings alone is confidently silent about everything else. Observations are
/// the headline of each measured dimension whatever its value, plus the
/// near-misses — a rule that declined to fire still says what it saw and where
/// its line was. They exist so a reader can notice a pattern the rules do not
/// encode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    /// Stable kebab-case identifier, safe to match on.
    pub id: String,
    /// A plain declarative fact. No severity, no recommendation.
    pub statement: String,
    pub metric: String,
    pub value: f64,
    pub unit: String,
    pub n: u64,
    /// Present when a finding rule examined this and declined to fire, so the
    /// distance to the line is visible rather than implied by silence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub below_threshold: Option<Threshold>,
}

/// One preflight capability row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Capability {
    pub name: String,
    pub status: CapabilityStatus,
    pub detail: String,
    /// What to do about it, when the status is not `available`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remedy: Option<String>,
}

/// The preflight report: what this process can and cannot measure.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Doctor {
    pub capabilities: Vec<Capability>,
    /// True when every capability needed for a full digest is available.
    pub ready: bool,
}

/// What the size cap dropped, so a truncated list is never read as exhaustive.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Truncated {
    #[serde(skip_serializing_if = "is_zero")]
    pub findings: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub host_phases: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub kernels: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub hot_frames: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub observations: usize,
}

impl Truncated {
    #[must_use]
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)] // Signature fixed by serde's skip_serializing_if.
fn is_zero(v: &usize) -> bool {
    *v == 0
}

/// Provenance and self-declared blind spots.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Provenance {
    pub capabilities: Vec<Capability>,
    /// Plain-language statements of what this digest cannot tell you. Written
    /// for a reader that will otherwise assume absence means zero.
    pub known_limitations: Vec<String>,
}

/// The profile digest: the complete agent-facing output of one measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Digest {
    pub schema_version: u32,
    pub kind: DigestKind,
    pub generated_unix_ms: u64,
    pub run: RunInfo,
    pub window: Window,
    pub serving: Serving,
    pub time_accounting: TimeAccounting,
    pub pressure: Pressure,
    pub spec_decode: SpecDecode,
    pub graph_capture: GraphCapture,
    /// The most recent CPU capture, if one has been taken. Absent means no
    /// capture was requested, not that no CPU time was spent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<CpuProfile>,
    /// The most recent device capture, if one has been taken.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<GpuProfile>,
    /// Ranked most-severe first.
    pub findings: Vec<Finding>,
    /// Facts without verdicts, for the shapes no rule encodes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observations: Vec<Observation>,
    #[serde(skip_serializing_if = "Truncated::any_is_false")]
    pub truncated: Truncated,
    pub provenance: Provenance,
}

impl Truncated {
    #[allow(clippy::trivially_copy_pass_by_ref)] // Signature fixed by serde.
    fn any_is_false(t: &Self) -> bool {
        !t.any()
    }
}

impl Default for Digest {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            kind: DigestKind::SteadyState,
            generated_unix_ms: 0,
            run: RunInfo::default(),
            window: Window::default(),
            serving: Serving::default(),
            time_accounting: TimeAccounting::default(),
            pressure: Pressure::default(),
            spec_decode: SpecDecode::default(),
            graph_capture: GraphCapture::default(),
            cpu: None,
            gpu: None,
            findings: Vec::new(),
            observations: Vec::new(),
            truncated: Truncated::default(),
            provenance: Provenance::default(),
        }
    }
}
