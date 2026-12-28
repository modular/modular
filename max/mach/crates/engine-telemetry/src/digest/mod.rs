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
//! The profile digest: one bounded, typed document answering "where did the
//! time go, and what should I do about it".
//!
//! Existing observability surfaces are all human-UI artifacts — hundreds of
//! lines of Prometheus exposition, tens of megabytes of Chrome trace, a Datadog
//! flame graph. None fits in an automated reader's budget, and each leaves the
//! derived statistics to be recomputed by hand. The digest is the summarizing
//! surface over the same data: ranked, sample-counted, size-capped, and
//! explicit about what it could not measure.

mod collect;
pub mod doctor;
mod findings;
mod observe;
mod render;
pub mod schema;

use std::{
    sync::OnceLock,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub use doctor::{set_annotation_probe, set_capture_backend_probe};
use prometheus::Registry;
pub use schema::{Digest, Doctor, MAX_DIGEST_BYTES, RunInfo, SCHEMA_VERSION};

/// Never truncate below this many findings: the digest's whole purpose is the
/// ranked conclusion, so the size cap must eat detail before it eats verdicts.
const MIN_RETAINED_FINDINGS: usize = 3;

static RUN_INFO: OnceLock<RunInfo> = OnceLock::new();
static PROCESS_START: OnceLock<Instant> = OnceLock::new();

/// Record process identity and serving configuration for every later digest.
/// Idempotent (first set wins); call once at startup.
pub fn set_run_info(info: RunInfo) {
    let _ = run_info().set(info);
}

fn run_info() -> &'static OnceLock<RunInfo> {
    crate::context::current().map_or(&RUN_INFO, |ctx| &ctx.run_info)
}

fn process_start() -> &'static OnceLock<Instant> {
    crate::context::current().map_or(&PROCESS_START, |ctx| &ctx.process_start)
}

/// Start the digest's wall clock. Called when the meter provider is installed,
/// so the window matches the lifetime of the metrics it summarizes.
pub fn mark_process_start() {
    let _ = process_start().set(Instant::now());
}

fn wall_ms() -> f64 {
    process_start()
        .get()
        .map_or(0.0, |start| start.elapsed().as_secs_f64() * 1000.0)
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Build a steady-state digest from the live registry.
#[must_use]
pub fn build(registry: &Registry) -> Digest {
    let snapshot = collect::Snapshot::gather(registry);
    let metrics_populated = snapshot.has_any("max_");

    let mut digest = collect::collect(&snapshot, wall_ms());
    digest.generated_unix_ms = now_unix_ms();
    digest.run = run_info().get().cloned().unwrap_or_default();
    if digest.run.build.profile.is_empty() {
        digest.run.build.profile = default_profile().to_string();
    }

    digest.cpu = crate::cpu::last();
    digest.gpu = crate::gpu::last();

    let report = doctor::run(metrics_populated);
    digest.provenance.known_limitations = limitations(&report, &digest);
    digest.provenance.capabilities = report.capabilities;
    digest.findings = findings::evaluate(&digest);
    // After findings: an observation is suppressed once a rule has judged the
    // same dimension, so it never reads as a second, weaker opinion.
    digest.observations = observe::observe(&digest);
    digest
}

/// Run the preflight on its own, without building a digest.
#[must_use]
pub fn doctor(registry: &Registry) -> Doctor {
    let snapshot = collect::Snapshot::gather(registry);
    doctor::run(snapshot.has_any("max_"))
}

fn default_profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

/// Turn unavailable capabilities into plain statements of what the digest
/// cannot tell you, for a reader that would otherwise read absence as zero.
fn limitations(report: &Doctor, digest: &Digest) -> Vec<String> {
    use schema::CapabilityStatus::{Degraded, Unavailable};

    let mut out: Vec<String> = report
        .capabilities
        .iter()
        .filter(|c| matches!(c.status, Unavailable | Degraded))
        .map(|c| format!("{}: {}", c.name, c.detail))
        .collect();

    if run_info().get().is_none() {
        out.push(
            "run identity was not registered by the binary, so model, flags, and hardware \
             are unknown"
                .to_string(),
        );
    }
    if digest.window.since_process_start {
        out.push(
            "the window is the whole process lifetime, so startup and idle are inside it and \
             every wall-relative share reads low for a run that spent much of it starting up: \
             `time_accounting`'s percentages and each phase row's `pct_wall`. Serving throughput \
             divides by executed forward time, the latency statistics are per-request, and \
             `bound` compares the phase shares against each other, so none of those are diluted"
                .to_string(),
        );
    }
    out
}

/// Serialize, enforcing [`MAX_DIGEST_BYTES`] by dropping ranked detail from the
/// tail and recording what was dropped.
///
/// A truncated list that does not say it was truncated is worse than a short
/// one, so every drop is counted into `truncated`.
#[must_use]
pub fn to_json(digest: &Digest) -> String {
    let mut working = digest.clone();
    loop {
        // Escaping through a `Value` keeps the endpoint's JSON contract whatever
        // the error message contains.
        let json = serde_json::to_string_pretty(&working).unwrap_or_else(|e| {
            serde_json::json!({ "error": format!("digest serialization failed: {e}") }).to_string()
        });
        if json.len() <= MAX_DIGEST_BYTES || !shrink(&mut working) {
            return json;
        }
    }
}

/// Drop one unit of the largest remaining detail list. Returns false when
/// nothing further can be dropped without losing the ranked conclusion.
fn shrink(digest: &mut Digest) -> bool {
    let phases = digest.time_accounting.host_phases.len();
    let findings = digest.findings.len();

    // Order of sacrifice: observations first (they are context, and the tables
    // they summarize remain), then the long detail tables, then phases, and only
    // then findings — the ranked conclusion is the last thing to give way.
    // Observations drain to empty, unlike the lists below: each of those keeps
    // its rank-1 row because a truncated table still answers "what was worst",
    // whereas a lone surviving observation is just the tail of a list whose
    // point was breadth.
    if !digest.observations.is_empty() {
        digest.observations.pop();
        digest.truncated.observations += 1;
        return true;
    }
    if let Some(gpu) = digest.gpu.as_mut()
        && gpu.kernels_top.len() > 1
    {
        gpu.kernels_top.pop();
        digest.truncated.kernels += 1;
        return true;
    }
    if let Some(cpu) = digest.cpu.as_mut()
        && cpu.hot_frames.len() > 1
    {
        cpu.hot_frames.pop();
        digest.truncated.hot_frames += 1;
        return true;
    }
    if phases > 1 {
        digest.time_accounting.host_phases.pop();
        digest.truncated.host_phases += 1;
        return true;
    }
    if findings > MIN_RETAINED_FINDINGS {
        digest.findings.pop();
        digest.truncated.findings += 1;
        return true;
    }
    false
}

/// Render the digest as Markdown for a human reader. Generated from the same
/// structure as the JSON so the two can never disagree.
#[must_use]
pub fn to_markdown(digest: &Digest) -> String {
    render::to_markdown(digest)
}

/// Render a standalone GPU profile as Markdown.
#[must_use]
pub fn gpu_to_markdown(gpu: &schema::GpuProfile) -> String {
    let mut out = String::with_capacity(2048);
    render::gpu_section(&mut out, gpu);
    out
}

/// Render a standalone CPU profile as Markdown.
#[must_use]
pub fn cpu_to_markdown(cpu: &schema::CpuProfile) -> String {
    let mut out = String::with_capacity(2048);
    render::cpu_section(&mut out, cpu);
    out
}

/// Render a preflight report as Markdown.
#[must_use]
pub fn doctor_to_markdown(report: &Doctor) -> String {
    render::doctor_to_markdown(report)
}

#[cfg(test)]
mod tests {
    use schema::{Confidence, Evidence, Finding, Layer, PhaseStat, Severity};

    use super::*;

    fn filler_finding(i: usize) -> Finding {
        Finding {
            id: format!("filler-{i}"),
            title: "x".repeat(400),
            severity: Severity::Low,
            layer: Layer::Serving,
            confidence: Confidence::Low,
            evidence: Evidence {
                metric: "m".to_string(),
                value: 1.0,
                unit: "u".to_string(),
                n: 1,
                method: "y".repeat(400),
                threshold: None,
            },
            gates: Vec::new(),
            source_hint: None,
            next_step: "z".repeat(400),
        }
    }

    #[test]
    fn an_empty_digest_round_trips_and_keeps_its_version() {
        let json = to_json(&Digest::default());
        let parsed: Digest = serde_json::from_str(&json).expect("digest must round-trip");
        assert_eq!(parsed.schema_version, SCHEMA_VERSION);
    }

    /// Guards the whole `skip_serializing_if` family: a field skipped on write
    /// must have a default on read, or a digest that merely happens to populate
    /// it becomes undeserializable. An empty digest cannot catch that, because
    /// the skipped fields are exactly the ones it leaves empty.
    #[test]
    #[allow(clippy::too_many_lines)] // Exhaustive by design: every field must be set.
    fn a_fully_populated_digest_round_trips() {
        use schema::{
            BuildInfo, Capability, CapabilityStatus, DigestKind, Gate, GraphCapture, HwInfo,
            LabelledCount, Pressure, Provenance, RunFlags, Scalar, Serving, SpecDecode, Stat,
            Window,
        };

        let stat = || Stat {
            p50: 1.0,
            p99: 2.0,
            mean: 1.5,
            n: 10,
            unit: "ms".to_string(),
            method: "m".to_string(),
            saturated_pct: None,
        };
        let scalar = || Scalar {
            value: 1.0,
            n: 10,
            unit: "percent".to_string(),
            method: "m".to_string(),
        };
        let labelled = || {
            vec![LabelledCount {
                label: "l".to_string(),
                count: 1,
            }]
        };

        let digest = Digest {
            schema_version: SCHEMA_VERSION,
            kind: DigestKind::Capture,
            generated_unix_ms: 12345,
            run: RunInfo {
                model_id: Some("m".to_string()),
                build: BuildInfo {
                    profile: "release".to_string(),
                    features: vec!["otel".to_string()],
                    engine_sha: Some("abc".to_string()),
                },
                hw: HwInfo {
                    gpu: Some("B200".to_string()),
                    device_count: 1,
                    sm_clock_locked: Some(false),
                },
                flags: RunFlags {
                    spec: Some("gemma-mtp".to_string()),
                    ..RunFlags::default()
                },
            },
            window: Window {
                wall_ms: 1000.0,
                requests_completed: 5,
                ..Window::default()
            },
            serving: Serving {
                ttft: Some(stat()),
                tpot: Some(stat()),
                request_duration: Some(stat()),
                prefill_wait: Some(stat()),
                input_sequence_length: Some(stat()),
                output_sequence_length: Some(stat()),
                prefill_throughput: Some(scalar()),
                decode_throughput: Some(scalar()),
                finish_reasons: labelled(),
            },
            time_accounting: schema::TimeAccounting {
                wall_ms: 1000.0,
                gpu_busy_ms: Some(500.0),
                gpu_busy_pct: Some(50.0),
                gpu_busy_method: Some("union".to_string()),
                bound_threshold: None,
                forward_window_pct: Some(scalar()),
                host_phases: vec![PhaseStat {
                    phase: "exec.gpu_wait".to_string(),
                    kind: "leaf".to_string(),
                    blocking: true,
                    total_ms: 1.0,
                    pct_wall: 1.0,
                    p50_us: 1.0,
                    p99_us: 1.0,
                    n: 1,
                }],
                accounted_ms: Some(999.0),
                accounted_pct: Some(99.9),
                unaccounted_ms: Some(1.0),
                unaccounted_pct: Some(0.1),
                bound: Some(schema::Bound::Mixed),
                bound_rationale: Some("r".to_string()),
            },
            pressure: Pressure {
                queue_depth: Some(scalar()),
                running_requests: Some(scalar()),
                kv_used_pct: Some(scalar()),
                preemptions: Some(1),
                extend_oom: labelled(),
                prefix_cache_hit_rate_pct: Some(scalar()),
                batch_size: Some(stat()),
            },
            spec_decode: SpecDecode {
                enabled: true,
                engagement_rate_pct: Some(scalar()),
                avg_acceptance_length: Some(stat()),
                skip_reasons: labelled(),
            },
            graph_capture: GraphCapture {
                enabled: true,
                captured_count: Some(3),
                replay_hit_rate_pct: Some(scalar()),
            },
            cpu: Some(schema::CpuProfile {
                sampling: schema::CpuSampling {
                    hz: 199,
                    duration_ms: 5000.0,
                    samples: 900,
                    unwinder: "framehop".to_string(),
                    method: "m".to_string(),
                },
                threads: vec![schema::ThreadCpu {
                    name: "engine:loop".to_string(),
                    samples: 800,
                    pct: 88.9,
                }],
                hot_frames: vec![schema::HotFrame {
                    symbol: "engine_rt::x".to_string(),
                    self_pct: 30.0,
                    total_pct: 40.0,
                    self_samples: 270,
                    crate_name: Some("engine-rt".to_string()),
                    device_sync: false,
                }],
                frames_below_threshold: 4,
                device_sync_pct: 2.0,
                artifacts: schema::CpuArtifacts {
                    collapsed: Some("/tmp/cpu.folded".to_string()),
                },
            }),
            gpu: Some(schema::GpuProfile {
                coverage: schema::GpuCoverage {
                    captured_batches: 12,
                    kernels: 4096,
                    devices: 1,
                    window_ms: 250.0,
                    method: "m".to_string(),
                },
                busy: vec![schema::DeviceBusy {
                    device: 0,
                    busy_ms: 160.0,
                    busy_pct: 64.0,
                }],
                busiest_device_pct: 64.0,
                kernels_top: vec![schema::KernelStat {
                    op: "gemm".to_string(),
                    count: 512,
                    total_ms: 90.0,
                    pct_kernel_time: 40.0,
                    mean_us: 175.0,
                    median_us: 170.0,
                    max_us: 900.0,
                    variance_class: "stable".to_string(),
                    occupancy_pct: Some(22.0),
                    grid: Some("[1,1,1]".to_string()),
                    block: Some("[128,1,1]".to_string()),
                    sol_pct: None,
                    stall_top: None,
                }],
                kernels_below_threshold: 7,
                launch_gaps: schema::LaunchGaps {
                    total_ms: 20.0,
                    pct_of_window: 8.0,
                    p99_us: 180.0,
                    top_between: vec![schema::GapPair {
                        after: "rms_norm".to_string(),
                        before: "gemm".to_string(),
                        count: 30,
                        total_ms: 12.0,
                    }],
                },
            }),
            observations: Vec::new(),
            findings: vec![Finding {
                gates: vec![Gate {
                    name: "g".to_string(),
                    passed: true,
                    detail: Some("d".to_string()),
                }],
                source_hint: Some("s".to_string()),
                ..filler_finding(0)
            }],
            truncated: schema::Truncated {
                findings: 1,
                host_phases: 2,
                kernels: 3,
                hot_frames: 4,
                observations: 5,
            },
            provenance: Provenance {
                capabilities: vec![Capability {
                    name: "c".to_string(),
                    status: CapabilityStatus::Degraded,
                    detail: "d".to_string(),
                    remedy: Some("r".to_string()),
                }],
                known_limitations: vec!["l".to_string()],
            },
        };

        let json = to_json(&digest);
        let parsed: Digest = serde_json::from_str(&json).expect("populated digest must round-trip");
        assert_eq!(parsed.findings[0].gates.len(), 1);
        assert_eq!(parsed.serving.finish_reasons.len(), 1);
        assert_eq!(parsed.truncated.kernels, 3);
        assert_eq!(parsed.time_accounting.host_phases.len(), 1);
        let gpu = parsed.gpu.expect("the GPU section must round-trip");
        assert_eq!(gpu.kernels_top.len(), 1);
        assert_eq!(gpu.launch_gaps.top_between.len(), 1);
        assert_eq!(gpu.kernels_below_threshold, 7);
        let cpu = parsed.cpu.expect("the CPU section must round-trip");
        assert_eq!(cpu.hot_frames.len(), 1);
        assert_eq!(cpu.frames_below_threshold, 4);
    }

    #[test]
    fn oversize_digests_are_capped_and_declare_what_was_dropped() {
        let digest = Digest {
            findings: (0..100).map(filler_finding).collect(),
            time_accounting: schema::TimeAccounting {
                host_phases: (0..100)
                    .map(|i| PhaseStat {
                        phase: format!("phase.{i}"),
                        kind: "leaf".to_string(),
                        blocking: false,
                        total_ms: 1.0,
                        pct_wall: 1.0,
                        p50_us: 1.0,
                        p99_us: 1.0,
                        n: 1,
                    })
                    .collect(),
                ..schema::TimeAccounting::default()
            },
            ..Digest::default()
        };

        let json = to_json(&digest);
        assert!(
            json.len() <= MAX_DIGEST_BYTES,
            "digest exceeded the cap at {} bytes",
            json.len()
        );

        let parsed: Digest = serde_json::from_str(&json).unwrap();
        assert!(
            parsed.truncated.any(),
            "a truncated digest must say so, or a reader treats it as exhaustive"
        );
        assert!(
            parsed.findings.len() >= MIN_RETAINED_FINDINGS,
            "the ranked conclusion must survive truncation"
        );
    }

    /// Observations are context; the ranked tables are the conclusion. Keeping
    /// a lone observation alive would cost a kernel row that outranks it.
    #[test]
    fn observations_drain_before_any_ranked_row_is_dropped() {
        let mut digest = Digest {
            observations: (0..60)
                .map(|i| schema::Observation {
                    id: format!("obs-{i}"),
                    statement: "s".repeat(600),
                    metric: "m".to_string(),
                    value: 1.0,
                    unit: "u".to_string(),
                    n: 1,
                    below_threshold: None,
                })
                .collect(),
            gpu: Some(schema::GpuProfile {
                kernels_top: (0..10)
                    .map(|i| schema::KernelStat {
                        op: format!("k{i}"),
                        count: 1,
                        total_ms: 1.0,
                        pct_kernel_time: 10.0,
                        mean_us: 1.0,
                        median_us: 1.0,
                        max_us: 1.0,
                        variance_class: "stable".to_string(),
                        occupancy_pct: None,
                        grid: None,
                        block: None,
                        sol_pct: None,
                        stall_top: None,
                    })
                    .collect(),
                ..schema::GpuProfile::default()
            }),
            ..Digest::default()
        };
        while shrink(&mut digest) && !digest.observations.is_empty() {}

        assert!(digest.observations.is_empty(), "observations go first");
        assert_eq!(
            digest.truncated.kernels, 0,
            "no kernel row may be dropped while an observation survives"
        );
    }

    #[test]
    fn truncated_is_omitted_when_nothing_was_dropped() {
        let json = to_json(&Digest::default());
        assert!(
            !json.contains("truncated"),
            "an untruncated digest should not carry the field: {json}"
        );
    }

    #[test]
    fn a_fresh_registry_yields_a_digest_that_admits_it_measured_nothing() {
        let digest = build(&Registry::new());
        assert_eq!(digest.window.requests_completed, 0);
        assert!(
            digest.findings.iter().any(|f| f.id == "no-traffic"),
            "an empty registry must produce the idle finding, not a clean bill of health"
        );
        assert!(!digest.provenance.known_limitations.is_empty());
    }

    #[test]
    fn markdown_renders_without_panicking_on_an_empty_digest() {
        let md = to_markdown(&Digest::default());
        assert!(md.contains("Mach profile digest"));
    }

    /// The digest covers the process, and says so. Every share `bound` turns on
    /// is taken against the accounted total instead, so the reader is told what
    /// the denominator is rather than the denominator being narrowed to make the
    /// verdict work.
    #[test]
    fn a_process_lifetime_digest_declares_its_window() {
        let registry = Registry::new();

        let digest = build(&registry);
        assert!(digest.window.since_process_start);
        assert!(
            digest
                .provenance
                .known_limitations
                .iter()
                .any(|l| l.contains("whole process lifetime")),
            "a process-lifetime window must declare itself"
        );
    }

    /// A limitation that overstates its reach is as misleading as a missing one:
    /// a reader who is told every rate is diluted discounts the throughputs,
    /// which divide by executed forward time, and the latency percentiles, which
    /// are per-request. Neither has wall clock anywhere in it.
    #[test]
    fn the_window_limitation_names_the_shares_it_applies_to() {
        let digest = build(&Registry::new());
        let window = digest
            .provenance
            .known_limitations
            .iter()
            .find(|l| l.contains("whole process lifetime"))
            .expect("the window limitation must be present");

        assert!(
            window.contains("pct_wall") && window.contains("time_accounting"),
            "it must name the wall-relative shares it applies to: {window}"
        );
        assert!(
            !window.contains("every rate is diluted"),
            "throughput and latency are not wall-relative: {window}"
        );
    }
}
