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
//! Markdown rendering of a digest.
//!
//! Generated from the same structure the JSON serializes, so the two views can
//! never disagree. Kept to roughly a screenful: this is the skim format, and
//! anything that needs the full detail should read the JSON.

use std::fmt::Write as _;

use super::schema::{
    Capability, CapabilityStatus, CpuProfile, Digest, Doctor, Finding, GpuProfile, Scalar,
    Severity, Stat,
};

fn severity_marker(severity: Severity) -> &'static str {
    match severity {
        Severity::Critical => "CRITICAL",
        Severity::High => "HIGH",
        Severity::Medium => "MEDIUM",
        Severity::Low => "LOW",
        Severity::Info => "INFO",
    }
}

fn status_marker(status: CapabilityStatus) -> &'static str {
    match status {
        CapabilityStatus::Available => "ok",
        CapabilityStatus::Degraded => "degraded",
        CapabilityStatus::Unavailable => "unavailable",
        CapabilityStatus::Unknown => "unknown",
    }
}

fn stat_row(out: &mut String, label: &str, stat: Option<&Stat>) {
    if let Some(s) = stat {
        // A saturated percentile prints as a precise value, so mark it in the
        // cell itself: a footnote elsewhere is not read next to the number.
        // A quantile is pinned exactly when its rank falls in the overflow, so
        // the share decides it — p99 reads the top 1%, p50 the top half. Strict:
        // `HistAgg::quantile` crosses on `cumulative >= rank`, so at exactly the
        // share the rank is still met by the last finite bucket.
        let mark = |q: f64, tail_pct: f64| -> String {
            match s.saturated_pct {
                Some(p) if p > tail_pct => format!("≥{q:.1}"),
                _ => format!("{q:.1}"),
            }
        };
        let _ = writeln!(
            out,
            "| {label} | {} | {} | {:.1} | {} | {} |",
            mark(s.p50, 50.0),
            mark(s.p99, 1.0),
            s.mean,
            s.n,
            s.unit
        );
    }
}

fn scalar_line(out: &mut String, label: &str, scalar: Option<&Scalar>) {
    if let Some(s) = scalar {
        let _ = writeln!(out, "- {label}: {:.1} {} (n={})", s.value, s.unit, s.n);
    }
}

fn threshold_note(t: Option<&super::schema::Threshold>) -> String {
    t.map_or_else(String::new, |t| {
        format!(
            " [rule fires {} {:.1} — {}]",
            t.comparison, t.value, t.basis
        )
    })
}

fn finding_block(out: &mut String, index: usize, f: &Finding) {
    let _ = writeln!(
        out,
        "\n### {}. [{}] {}\n",
        index + 1,
        severity_marker(f.severity),
        f.title
    );
    let _ = writeln!(
        out,
        "- Evidence: `{}` = {:.2} {} (n={}, {}){}",
        f.evidence.metric,
        f.evidence.value,
        f.evidence.unit,
        f.evidence.n,
        f.evidence.method,
        threshold_note(f.evidence.threshold.as_ref())
    );
    let _ = writeln!(
        out,
        "- Layer: {:?} | Confidence: {:?}",
        f.layer, f.confidence
    );
    for gate in &f.gates {
        let verdict = if gate.passed { "pass" } else { "FAIL" };
        let detail = gate.detail.as_deref().unwrap_or("");
        let _ = writeln!(out, "- Gate `{}`: {verdict} {detail}", gate.name);
    }
    if let Some(hint) = &f.source_hint {
        let _ = writeln!(out, "- Source: {hint}");
    }
    let _ = writeln!(out, "- Next step: {}", f.next_step);
}

fn capability_rows(out: &mut String, capabilities: &[Capability]) {
    let _ = writeln!(out, "\n| Capability | Status | Detail |\n|---|---|---|");
    for c in capabilities {
        let _ = writeln!(
            out,
            "| {} | {} | {} |",
            c.name,
            status_marker(c.status),
            c.detail
        );
    }
    for c in capabilities.iter().filter(|c| c.remedy.is_some()) {
        if c.status == CapabilityStatus::Available {
            continue;
        }
        let _ = writeln!(
            out,
            "\n- Fix `{}`: {}",
            c.name,
            c.remedy.as_deref().unwrap_or_default()
        );
    }
}

fn header(out: &mut String, digest: &Digest) {
    let _ = writeln!(out, "# Mach profile digest\n");
    let _ = writeln!(
        out,
        "Schema v{} | kind: {:?} | window: {:.1}s{}",
        digest.schema_version,
        digest.kind,
        digest.window.wall_ms / 1000.0,
        if digest.window.since_process_start {
            " (whole process lifetime)"
        } else {
            ""
        }
    );
    if let Some(model) = &digest.run.model_id {
        let _ = writeln!(out, "Model: {model} | Build: {}", digest.run.build.profile);
    }

    let _ = writeln!(
        out,
        "\nBatches: {} prefill, {} decode, {} mixed | Requests completed: {}",
        digest.window.batches.prefill,
        digest.window.batches.decode,
        digest.window.batches.mixed,
        digest.window.requests_completed
    );
}

/// Findings lead: the ranked conclusion is the reason to read the document.
fn findings_section(out: &mut String, digest: &Digest) {
    if digest.findings.is_empty() {
        let _ = writeln!(out, "\n## Findings\n\nNone.");
    } else {
        let _ = writeln!(out, "\n## Findings");
        for (i, f) in digest.findings.iter().enumerate() {
            finding_block(out, i, f);
        }
    }
}

fn observations_section(out: &mut String, digest: &Digest) {
    if digest.observations.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "\n## Observations\n\nMeasurements without a verdict — the headline of each \
         dimension, including the ones no rule judged. A `[rule fires ...]` note means a \
         rule looked at this and declined, so you can see how far it was from the line."
    );
    for o in &digest.observations {
        let _ = writeln!(
            out,
            "\n- {}\n  `{}` = {:.2} {} (n={}){}",
            o.statement,
            o.metric,
            o.value,
            o.unit,
            o.n,
            threshold_note(o.below_threshold.as_ref())
        );
    }
}

fn serving_section(out: &mut String, digest: &Digest) {
    let _ = writeln!(out, "\n## Serving\n");
    let s = &digest.serving;
    let has_latency = s.ttft.is_some()
        || s.tpot.is_some()
        || s.request_duration.is_some()
        || s.prefill_wait.is_some()
        || s.input_sequence_length.is_some()
        || s.output_sequence_length.is_some();
    if has_latency {
        let _ = writeln!(
            out,
            "| Metric | p50 | p99 | mean | n | unit |\n|---|---|---|---|---|---|"
        );
    } else {
        // An empty table reads as "measured, all zero"; say which it is.
        let _ = writeln!(
            out,
            "No completed requests in this window, so there are no latency distributions."
        );
    }
    stat_row(out, "TTFT", digest.serving.ttft.as_ref());
    stat_row(out, "TPOT", digest.serving.tpot.as_ref());
    stat_row(
        out,
        "Request duration",
        digest.serving.request_duration.as_ref(),
    );
    stat_row(out, "Prefill wait", digest.serving.prefill_wait.as_ref());
    stat_row(
        out,
        "Input length",
        digest.serving.input_sequence_length.as_ref(),
    );
    stat_row(
        out,
        "Output length",
        digest.serving.output_sequence_length.as_ref(),
    );

    let _ = writeln!(out, "\n### Throughput (aggregate ratios)\n");
    scalar_line(out, "Prefill", digest.serving.prefill_throughput.as_ref());
    scalar_line(out, "Decode", digest.serving.decode_throughput.as_ref());
}

fn time_section(out: &mut String, digest: &Digest) {
    let _ = writeln!(out, "\n## Time accounting\n");
    let _ = writeln!(
        out,
        "- Bound: {:?}",
        digest.time_accounting.bound.unwrap_or_default()
    );
    if let Some(rationale) = &digest.time_accounting.bound_rationale {
        let _ = writeln!(out, "- Rationale: {rationale}");
    }
    // Markdown is what the default command asks for, so a line carried only in
    // the JSON would still leave the verdict looking like a bare judgement.
    if let Some(t) = &digest.time_accounting.bound_threshold {
        let _ = writeln!(
            out,
            "- Line: the verdict turns on {} {:.1} — {}",
            t.comparison, t.value, t.basis
        );
    }
    scalar_line(
        out,
        "Forward window (host-measured, NOT device busy)",
        digest.time_accounting.forward_window_pct.as_ref(),
    );
    if !digest.time_accounting.host_phases.is_empty() {
        let _ = writeln!(
            out,
            "\n| Phase | kind | total ms | % wall | ~p50 us | ~p99 us | n |\
             \n|---|---|---|---|---|---|---|"
        );
        for p in &digest.time_accounting.host_phases {
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {:.0} | {:.0} | {} |",
                p.phase, p.kind, p.total_ms, p.pct_wall, p.p50_us, p.p99_us, p.n
            );
        }
        let _ = writeln!(
            out,
            "\nOnly `leaf` phases sum against wall clock; they all run on the one engine loop \
             thread, so their total closes against the window. `total_ms` and `% wall` are \
             exact; `~p50`/`~p99` are log2-bucket estimates, so read them as an order of \
             magnitude."
        );
    }
}

fn pressure_section(out: &mut String, digest: &Digest) {
    let _ = writeln!(out, "\n## Pressure\n");
    scalar_line(out, "Queue depth", digest.pressure.queue_depth.as_ref());
    scalar_line(
        out,
        "Running requests",
        digest.pressure.running_requests.as_ref(),
    );
    scalar_line(out, "KV used", digest.pressure.kv_used_pct.as_ref());
    scalar_line(
        out,
        "Prefix-cache hit rate",
        digest.pressure.prefix_cache_hit_rate_pct.as_ref(),
    );

    if digest.spec_decode.enabled {
        let _ = writeln!(out, "\n## Speculative decode\n");
        scalar_line(
            out,
            "Engagement",
            digest.spec_decode.engagement_rate_pct.as_ref(),
        );
        for r in &digest.spec_decode.skip_reasons {
            let _ = writeln!(out, "- Skipped `{}`: {} batches", r.label, r.count);
        }
    }
}

pub(super) fn gpu_section(out: &mut String, gpu: &GpuProfile) {
    let c = &gpu.coverage;
    let _ = writeln!(out, "\n## GPU\n");
    let _ = writeln!(
        out,
        "{} kernels across {} batches on {} device(s), over a {:.1} ms captured window.",
        c.kernels, c.captured_batches, c.devices, c.window_ms
    );
    let _ = writeln!(out, "\n> {}", c.method);

    if !gpu.busy.is_empty() {
        let _ = writeln!(
            out,
            "\n| Device | busy ms | busy % of window |\n|---|---|---|"
        );
        for d in &gpu.busy {
            let _ = writeln!(
                out,
                "| {} | {:.1} | {:.1} |",
                d.device, d.busy_ms, d.busy_pct
            );
        }
        let _ = writeln!(
            out,
            "\nBusy time is the union of kernel intervals, so concurrent streams are not \
             double-counted, and it is never summed across devices."
        );
    }

    let g = &gpu.launch_gaps;
    if g.total_ms > 0.0 {
        let _ = writeln!(
            out,
            "\n### Launch gaps\n\nDevice idle between consecutive kernels on the same \
             stream: {:.1} ms, {:.1}% of the window, p99 {:.0} us.",
            g.total_ms, g.pct_of_window, g.p99_us
        );
        for p in &g.top_between {
            let _ = writeln!(
                out,
                "- after `{}` before `{}`: {:.1} ms over {} gaps",
                p.after, p.before, p.total_ms, p.count
            );
        }
    }

    if !gpu.kernels_top.is_empty() {
        let _ = writeln!(
            out,
            "\n| Op | count | total ms | % kernel time | median us | mean us | variance | \
             occupancy % |\n|---|---|---|---|---|---|---|---|"
        );
        for k in &gpu.kernels_top {
            let _ = writeln!(
                out,
                "| `{}` | {} | {:.1} | {:.1} | {:.0} | {:.0} | {} | {} |",
                k.op,
                k.count,
                k.total_ms,
                k.pct_kernel_time,
                k.median_us,
                k.mean_us,
                k.variance_class,
                k.occupancy_pct
                    .map_or_else(String::new, |o| format!("{o:.0}"))
            );
        }
        let _ = writeln!(
            out,
            "\nRead a `launch_bound` kernel's body cost from its median: its mean is \
             describing barrier-stall tails, not the kernel. No `sol_pct` is present, so no \
             kernel here has been shown to have roofline headroom."
        );
    }
    if gpu.kernels_below_threshold > 0 {
        let _ = writeln!(
            out,
            "\n{} further ops were outside the reported top.",
            gpu.kernels_below_threshold
        );
    }
}

pub(super) fn cpu_section(out: &mut String, cpu: &CpuProfile) {
    let _ = writeln!(out, "\n## CPU\n");
    let _ = writeln!(
        out,
        "{} samples at {} Hz over {:.1}s, unwinder {}.",
        cpu.sampling.samples,
        cpu.sampling.hz,
        cpu.sampling.duration_ms / 1000.0,
        cpu.sampling.unwinder
    );
    let _ = writeln!(out, "\n> {}", cpu.sampling.method);
    if cpu.device_sync_pct > 1.0 {
        let _ = writeln!(
            out,
            "\n{:.1}% of samples are inside a device synchronization call — that CPU time is \
             spin-waiting for the device, not host work a change can remove.",
            cpu.device_sync_pct
        );
    }

    if !cpu.threads.is_empty() {
        let _ = writeln!(out, "\n| Thread | samples | % |\n|---|---|---|");
        for t in &cpu.threads {
            let _ = writeln!(out, "| {} | {} | {:.1} |", t.name, t.samples, t.pct);
        }
    }
    if cpu.hot_frames.is_empty() {
        let _ = writeln!(out, "\nNo symbol reached the reporting threshold.");
        return;
    }
    let _ = writeln!(
        out,
        "\n| Symbol | self % | total % | crate | |\n|---|---|---|---|---|"
    );
    for f in &cpu.hot_frames {
        let _ = writeln!(
            out,
            "| `{}` | {:.1} | {:.1} | {} | {} |",
            f.symbol,
            f.self_pct,
            f.total_pct,
            f.crate_name.as_deref().unwrap_or(""),
            if f.device_sync { "device wait" } else { "" }
        );
    }
    if cpu.frames_below_threshold > 0 {
        let _ = writeln!(
            out,
            "\n{} further symbols were below the reporting threshold.",
            cpu.frames_below_threshold
        );
    }
    if let Some(path) = &cpu.artifacts.collapsed {
        let _ = writeln!(out, "\nFolded stacks: `{path}`");
    }
}

fn footer(out: &mut String, digest: &Digest) {
    if digest.truncated.any() {
        let _ = writeln!(
            out,
            "\n## Truncated\n\nThis digest hit its size cap; {} findings, {} observations, \
             {} phases, {} kernels and {} frames were dropped. The lists above are not \
             exhaustive.",
            digest.truncated.findings,
            digest.truncated.observations,
            digest.truncated.host_phases,
            digest.truncated.kernels,
            digest.truncated.hot_frames
        );
    }

    let _ = writeln!(out, "\n## Provenance");
    capability_rows(out, &digest.provenance.capabilities);
    if !digest.provenance.known_limitations.is_empty() {
        let _ = writeln!(out, "\n### Known limitations\n");
        for limitation in &digest.provenance.known_limitations {
            let _ = writeln!(out, "- {limitation}");
        }
    }
}

pub(super) fn to_markdown(digest: &Digest) -> String {
    let mut out = String::with_capacity(4096);
    header(&mut out, digest);
    findings_section(&mut out, digest);
    observations_section(&mut out, digest);
    serving_section(&mut out, digest);
    time_section(&mut out, digest);
    pressure_section(&mut out, digest);
    if let Some(gpu) = &digest.gpu {
        gpu_section(&mut out, gpu);
    }
    if let Some(cpu) = &digest.cpu {
        cpu_section(&mut out, cpu);
    }
    footer(&mut out, digest);
    out
}

pub(super) fn doctor_to_markdown(report: &Doctor) -> String {
    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "# Mach profiling preflight\n");
    let _ = writeln!(out, "Ready: {}", if report.ready { "yes" } else { "no" });
    capability_rows(&mut out, &report.capabilities);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest::schema::{Confidence, Evidence, Gate, Layer};

    fn stat(saturated_pct: Option<f64>) -> Stat {
        Stat {
            p50: 10_000.0,
            p99: 10_000.0,
            mean: 33_773.0,
            n: 436,
            unit: "ms".to_string(),
            method: "m".to_string(),
            saturated_pct,
        }
    }

    /// The number keeps its shape when a bucket pins it, so the mark has to be
    /// in the cell — a caveat further down the page is not read next to it.
    #[test]
    fn a_pinned_percentile_is_marked_where_it_is_printed() {
        let mut out = String::new();
        stat_row(&mut out, "Request duration", Some(&stat(Some(90.6))));
        assert!(out.contains("≥10000.0"), "{out}");

        let mut clean = String::new();
        stat_row(&mut clean, "Request duration", Some(&stat(None)));
        assert!(!clean.contains('≥'), "{clean}");
    }

    /// Only the quantiles the overflow actually reaches get marked, or the mark
    /// stops meaning anything.
    #[test]
    fn a_tail_only_overflow_marks_only_the_tail() {
        let mut out = String::new();
        stat_row(&mut out, "TTFT", Some(&stat(Some(4.6))));
        assert_eq!(out.matches('≥').count(), 1, "{out}");
    }

    /// At exactly the share the rank is still met inside the last finite
    /// bucket, so marking it would turn a measured value into a floor.
    #[test]
    fn an_overflow_exactly_at_the_line_is_not_marked() {
        let mut out = String::new();
        stat_row(&mut out, "Request duration", Some(&stat(Some(1.0))));
        assert!(!out.contains('≥'), "{out}");

        let mut half = String::new();
        stat_row(&mut half, "Request duration", Some(&stat(Some(50.0))));
        assert_eq!(half.matches('≥').count(), 1, "only p99 is pinned: {half}");
    }

    /// The verdict's line has to reach the surface the default command renders,
    /// or it is carried only where nobody reading the digest will look.
    #[test]
    fn the_bound_verdict_renders_the_line_it_turned_on() {
        let digest = Digest {
            time_accounting: crate::digest::schema::TimeAccounting {
                bound: Some(crate::digest::schema::Bound::Mixed),
                bound_rationale: Some("device wait 48% against 6% host work".to_string()),
                bound_threshold: Some(crate::digest::schema::Threshold {
                    value: 60.0,
                    comparison: "at or above".to_string(),
                    basis: "device wait at or above this share is called `gpu`".to_string(),
                }),
                ..Default::default()
            },
            ..Digest::default()
        };
        let md = to_markdown(&digest);
        assert!(md.contains("60.0"), "{md}");
        assert!(md.contains("called `gpu`"), "{md}");
    }

    #[test]
    fn findings_lead_the_document_and_show_failed_gates() {
        let digest = Digest {
            findings: vec![Finding {
                id: "t".to_string(),
                title: "Something is slow".to_string(),
                severity: Severity::High,
                layer: Layer::Serving,
                confidence: Confidence::Low,
                evidence: Evidence {
                    metric: "a.b".to_string(),
                    value: 12.5,
                    unit: "percent".to_string(),
                    n: 4,
                    method: "counter".to_string(),
                    threshold: None,
                },
                gates: vec![Gate {
                    name: "sample_sufficient".to_string(),
                    passed: false,
                    detail: Some("n=4".to_string()),
                }],
                source_hint: None,
                next_step: "Do the thing".to_string(),
            }],
            ..Digest::default()
        };

        let md = to_markdown(&digest);
        let findings_at = md.find("## Findings").expect("findings section");
        let serving_at = md.find("## Serving").expect("serving section");
        assert!(findings_at < serving_at, "the conclusion must come first");
        assert!(md.contains("[HIGH] Something is slow"));
        assert!(md.contains("Gate `sample_sufficient`: FAIL"));
    }

    #[test]
    fn the_forward_window_is_labelled_so_it_is_not_read_as_gpu_utilization() {
        let digest = Digest {
            time_accounting: super::super::schema::TimeAccounting {
                forward_window_pct: Some(Scalar {
                    value: 64.0,
                    n: 100,
                    unit: "percent".to_string(),
                    method: "host-measured".to_string(),
                }),
                ..Default::default()
            },
            ..Digest::default()
        };
        let md = to_markdown(&digest);
        assert!(md.contains("NOT device busy"));
    }
}
