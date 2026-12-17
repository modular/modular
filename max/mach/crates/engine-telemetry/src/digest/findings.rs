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
//! Finding rules: the analysis that would otherwise live in an agent's prompt.
//!
//! Each rule turns a measurement into a ranked statement with its evidence, its
//! preconditions, and a next step. Encoding them here rather than in prose is
//! the point of the design — a rule in code is testable, versioned, and cannot
//! be skipped by a reader who forgot it applied.

use super::{
    collect::{
        IMPLAUSIBLE_FORWARD_PCT, MIN_SAMPLES_FOR_CONFIDENCE, UNACCOUNTED_SUSPECT_PCT, to_f64,
    },
    schema::{Confidence, Digest, Evidence, Finding, Gate, Layer, Severity, Threshold},
};

/// Most thresholds here were chosen by inspection rather than measured against
/// a corpus of runs. Saying so in the digest is the point: a `const` in Rust
/// reads as settled, and a reader who cannot see the line can only disagree
/// with the number, never with where the line was drawn.
const UNCALIBRATED: &str = "chosen by inspection, not calibrated against a corpus of runs";

/// Overflow share past which the reported p99 is pinned to the top bucket
/// rather than measured. Not a taste judgement: p99 reads the top 1%. Strict —
/// [`super::collect::HistAgg::quantile`] crosses on `cumulative >= rank`, so at
/// exactly 1% the rank is still satisfied inside the last finite bucket and the
/// value is a real interpolation.
const P99_SATURATED_PCT: f64 = 1.0;

/// Overflow share past which even the median is pinned. Strict, for the same
/// reason as [`P99_SATURATED_PCT`].
const P50_SATURATED_PCT: f64 = 50.0;

fn at_or_above(value: f64, basis: &str) -> Threshold {
    Threshold {
        value,
        comparison: "at or above".to_string(),
        basis: basis.to_string(),
    }
}

fn above(value: f64, basis: &str) -> Threshold {
    Threshold {
        value,
        comparison: "above".to_string(),
        basis: basis.to_string(),
    }
}

fn below(value: f64, basis: &str) -> Threshold {
    Threshold {
        value,
        comparison: "below".to_string(),
        basis: basis.to_string(),
    }
}

/// Engagement below this means the spec path is mostly not running, so its
/// acceptance numbers describe a rare event rather than steady-state behaviour.
const SPEC_ENGAGEMENT_LOW_PCT: f64 = 50.0;

/// A replay miss rate above this means capture warmup was paid for without
/// getting the decode-path benefit back.
const GRAPH_REPLAY_MISS_HIGH_PCT: f64 = 10.0;

/// A non-waiting executor phase at or above this share of wall clock is worth
/// naming: it is host work on the decode critical path, so removing it moves
/// the metric directly.
const HOST_PHASE_DOMINANT_PCT: f64 = 10.0;

/// A symbol at or above this share of sampled CPU is worth naming.
const CPU_HOT_FRAME_PCT: f64 = 10.0;

/// Device idle between kernels above this share of the captured window is a
/// dispatch problem worth naming.
const LAUNCH_GAP_HIGH_PCT: f64 = 10.0;

/// Below this many completed requests, latency percentiles are noise.
const MIN_REQUESTS_FOR_LATENCY: u64 = 20;

/// Accounted time above this share of wall clock means leaves that are supposed
/// to be mutually exclusive overlapped. The margin over 100% absorbs the timer
/// rounding of thousands of short phases.
const ACCOUNTED_OVER_WALL_PCT: f64 = 101.0;

/// Whether the leaf phases account for the window, checked in both directions.
/// The residual is clamped at zero during collection, so overlap has to be
/// caught on the accounted side or it reads as perfect closure. `None` for
/// either share means nothing was recorded, which is not evidence of a bad book.
fn accounting_closes(digest: &Digest) -> bool {
    let t = &digest.time_accounting;
    t.unaccounted_pct.unwrap_or(0.0) <= UNACCOUNTED_SUSPECT_PCT
        && t.accounted_pct.unwrap_or(0.0) <= ACCOUNTED_OVER_WALL_PCT
}

/// The [`accounting_closes`] gate, carrying the coverage numbers behind it.
///
/// Three rules promote an actionable claim on the strength of `bound`, and
/// `bound` is a statement about the phases that were measured — it compares
/// their shares against each other, so it says nothing about how much of the
/// run they covered. One shared gate keeps the three from disagreeing about
/// when that is good enough to act on.
fn accounting_gate(digest: &Digest) -> Gate {
    Gate {
        name: "accounting_closes".to_string(),
        passed: accounting_closes(digest),
        detail: digest.time_accounting.accounted_pct.map(|accounted| {
            format!(
                "leaf phases accounted {accounted:.1}% of wall, unaccounted {:.1}%",
                digest.time_accounting.unaccounted_pct.unwrap_or(0.0)
            )
        }),
    }
}

/// The same lines the rules above compare against, so an observation reporting
/// a near-miss cites the identical threshold rather than a copy that can drift.
pub(super) mod thresholds {
    use super::{
        CPU_HOT_FRAME_PCT, HOST_PHASE_DOMINANT_PCT, LAUNCH_GAP_HIGH_PCT, SPEC_ENGAGEMENT_LOW_PCT,
        Threshold, UNCALIBRATED, at_or_above, below,
    };

    pub(crate) fn host_phase_dominant() -> Threshold {
        at_or_above(HOST_PHASE_DOMINANT_PCT, UNCALIBRATED)
    }
    pub(crate) fn cpu_hot_frame() -> Threshold {
        at_or_above(CPU_HOT_FRAME_PCT, UNCALIBRATED)
    }
    pub(crate) fn launch_gap() -> Threshold {
        at_or_above(LAUNCH_GAP_HIGH_PCT, UNCALIBRATED)
    }
    pub(crate) fn spec_engagement() -> Threshold {
        below(SPEC_ENGAGEMENT_LOW_PCT, UNCALIBRATED)
    }
}

fn confidence_for(n: u64) -> Confidence {
    if n >= MIN_SAMPLES_FOR_CONFIDENCE * 10 {
        Confidence::High
    } else if n >= MIN_SAMPLES_FOR_CONFIDENCE {
        Confidence::Medium
    } else {
        Confidence::Low
    }
}

fn sample_gate(n: u64) -> Gate {
    Gate {
        name: "sample_sufficient".to_string(),
        passed: n >= MIN_SAMPLES_FOR_CONFIDENCE,
        detail: Some(format!("n={n}, threshold={MIN_SAMPLES_FOR_CONFIDENCE}")),
    }
}

/// Apply every rule and rank the results most-severe first.
pub(super) fn evaluate(digest: &Digest) -> Vec<Finding> {
    let mut out: Vec<Finding> = [
        no_traffic(digest),
        insufficient_samples(digest),
        saturated_histogram(digest),
        implausible_time_accounting(digest),
        unaccounted_high(digest),
        accounting_overlap(digest),
        host_phase_dominant(digest),
        cpu_hot_frame(digest),
        launch_gap_stall(digest),
        spec_engagement_low(digest),
        kv_pressure(digest),
        graph_replay_miss(digest),
    ]
    .into_iter()
    .flatten()
    .collect();

    out.sort_by(|a, b| b.severity.cmp(&a.severity).then_with(|| a.id.cmp(&b.id)));
    out
}

/// A reported percentile is pinned to its histogram's top bucket rather than
/// measured. Worth a finding of its own because the number keeps its shape — a
/// saturated p50 still prints as a precise millisecond value — so nothing about
/// the table betrays that it is a lower bound.
fn saturated_histogram(digest: &Digest) -> Option<Finding> {
    let s = &digest.serving;
    let worst = [
        ("serving.request_duration", s.request_duration.as_ref()),
        ("serving.ttft", s.ttft.as_ref()),
        ("serving.tpot", s.tpot.as_ref()),
        ("serving.prefill_wait", s.prefill_wait.as_ref()),
        (
            "serving.input_sequence_length",
            s.input_sequence_length.as_ref(),
        ),
        (
            "serving.output_sequence_length",
            s.output_sequence_length.as_ref(),
        ),
    ]
    .into_iter()
    .filter_map(|(name, stat)| {
        let stat = stat?;
        Some((name, stat, stat.saturated_pct?))
    })
    .max_by(|a, b| a.2.total_cmp(&b.2))?;
    let (metric, stat, saturated) = worst;

    if saturated <= P99_SATURATED_PCT {
        return None;
    }

    // Which quantiles are compromised follows from the share itself: p99 reads
    // the top 1% of the distribution, p50 the top half.
    let (severity, quantiles) = if saturated > P50_SATURATED_PCT {
        (Severity::High, "p50 and p99 are")
    } else {
        (Severity::Medium, "p99 is")
    };

    Some(Finding {
        id: "histogram-saturated".to_string(),
        title: format!(
            "{saturated:.1}% of `{metric}` samples exceed its largest bucket, \
             so {quantiles} a lower bound"
        ),
        severity,
        layer: Layer::Tooling,
        confidence: Confidence::High,
        evidence: Evidence {
            metric: format!("{metric}.saturated_pct"),
            value: saturated,
            unit: "percent".to_string(),
            n: stat.n,
            method: "samples above the largest finite bucket bound / total".to_string(),
            threshold: Some(above(
                P99_SATURATED_PCT,
                "derived, not chosen: p99 reads the top 1% of the distribution, so the reported \
                 p99 is pinned to the top bound only once more than 1% overflows it — at exactly \
                 1% the rank is still met inside the last finite bucket",
            )),
        },
        gates: Vec::new(),
        source_hint: Some("engine-telemetry histogram bucket boundaries".to_string()),
        next_step: format!(
            "Read `{metric}.mean` ({:.1} {}), which is computed from the histogram sum and is \
             unaffected; widen the instrument's boundaries in engine-telemetry metrics.rs before \
             quoting its percentiles",
            stat.mean, stat.unit
        ),
    })
}

/// The engine served nothing in the window. Distinguishes an idle engine from a
/// broken one, which otherwise look identical: both produce an empty digest.
fn no_traffic(digest: &Digest) -> Option<Finding> {
    let batches =
        digest.window.batches.prefill + digest.window.batches.decode + digest.window.batches.mixed;
    if batches > 0 || digest.window.requests_completed > 0 {
        return None;
    }
    Some(Finding {
        id: "no-traffic".to_string(),
        title: "No batches were executed in this window; the digest describes an idle engine"
            .to_string(),
        severity: Severity::High,
        layer: Layer::Tooling,
        confidence: Confidence::High,
        evidence: Evidence {
            metric: "window.batches".to_string(),
            value: 0.0,
            unit: "batches".to_string(),
            n: 0,
            method: "sum of per-batch-type histogram sample counts".to_string(),
            threshold: None,
        },
        gates: Vec::new(),
        source_hint: None,
        next_step: "Drive a workload against the engine before reading this digest; every \
                    other section is empty because nothing ran, not because nothing is wrong"
            .to_string(),
    })
}

/// Enough traffic to have a digest, but not enough to trust its percentiles.
fn insufficient_samples(digest: &Digest) -> Option<Finding> {
    let requests = digest.window.requests_completed;
    if requests == 0 || requests >= MIN_REQUESTS_FOR_LATENCY {
        return None;
    }
    Some(Finding {
        id: "sample-insufficient".to_string(),
        title: format!(
            "Only {requests} completed requests; latency percentiles are not yet meaningful"
        ),
        severity: Severity::Medium,
        layer: Layer::Tooling,
        confidence: Confidence::High,
        evidence: Evidence {
            metric: "window.requests_completed".to_string(),
            value: to_f64(requests),
            unit: "requests".to_string(),
            n: requests,
            method: "terminal request counter".to_string(),
            threshold: Some(below(
                to_f64(MIN_REQUESTS_FOR_LATENCY),
                "percentiles over fewer requests than this are noise at any workload",
            )),
        },
        gates: Vec::new(),
        source_hint: None,
        next_step: format!(
            "Run at least {MIN_REQUESTS_FOR_LATENCY} requests before quoting p50/p99, and \
             prefer a fixed workload so runs are comparable"
        ),
    })
}

/// Summed forward time exceeds the window, so the time accounting is not a
/// partition of wall clock and nothing derived from it can be trusted. Fires
/// ahead of the performance findings because it invalidates them.
fn implausible_time_accounting(digest: &Digest) -> Option<Finding> {
    let forward = digest.time_accounting.forward_window_pct.as_ref()?;
    if forward.value <= IMPLAUSIBLE_FORWARD_PCT {
        return None;
    }
    Some(Finding {
        id: "time-accounting-implausible".to_string(),
        title: format!(
            "Forward time is {:.0}% of the window, which is impossible; time accounting is \
             not trustworthy",
            forward.value
        ),
        severity: Severity::High,
        layer: Layer::Tooling,
        confidence: Confidence::High,
        evidence: Evidence {
            metric: "time_accounting.forward_window_pct".to_string(),
            value: forward.value,
            unit: forward.unit.clone(),
            n: forward.n,
            method: forward.method.clone(),
            threshold: Some(at_or_above(
                IMPLAUSIBLE_FORWARD_PCT,
                "forward time cannot exceed wall clock; the margin absorbs clock skew",
            )),
        },
        gates: Vec::new(),
        source_hint: None,
        next_step: "Most likely the window is shorter than the metrics it summarizes (the \
                    digest was taken from counters that predate this process's clock), or \
                    forward windows genuinely overlap under overlap scheduling or multi-device \
                    execution, in which case they are not a partition of wall clock. Restart \
                    with the digest enabled from the start, or read per-batch execution time \
                    instead of this ratio"
            .to_string(),
    })
}

/// A single non-waiting phase dominates the executor's critical path, which is
/// the one shape where a host-side change moves the decode metric.
fn host_phase_dominant(digest: &Digest) -> Option<Finding> {
    // A blocking phase is the *absence* of removable work: shortening it means
    // making the device faster or the workload heavier, not touching host code.
    let worst = digest
        .time_accounting
        .host_phases
        .iter()
        .filter(|p| p.kind == "leaf" && !p.blocking)
        .max_by(|a, b| {
            a.pct_wall
                .partial_cmp(&b.pct_wall)
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;

    if worst.pct_wall < HOST_PHASE_DOMINANT_PCT {
        return None;
    }

    // A book that does not close means the percentages rest on time nobody
    // measured, or on time counted twice, so the finding still fires but says
    // the gate did not hold.
    let closure_ok = accounting_closes(digest);

    Some(Finding {
        id: "host-phase-dominant".to_string(),
        title: format!(
            "{} is {:.1}% of wall on the executor's critical path",
            worst.phase, worst.pct_wall
        ),
        severity: if closure_ok {
            Severity::High
        } else {
            Severity::Medium
        },
        layer: Layer::Serving,
        confidence: if closure_ok {
            confidence_for(worst.n)
        } else {
            Confidence::Low
        },
        evidence: Evidence {
            metric: format!("time_accounting.host_phases[{}].pct_wall", worst.phase),
            value: worst.pct_wall,
            unit: "percent".to_string(),
            n: worst.n,
            method: "per-step phase timer, summed over the window".to_string(),
            threshold: Some(at_or_above(HOST_PHASE_DOMINANT_PCT, UNCALIBRATED)),
        },
        gates: vec![sample_gate(worst.n), accounting_gate(digest)],
        source_hint: Some(worst.phase.clone()),
        next_step: format!(
            "This is host work on the decode critical path, not device wait — a host-side \
             change to {} should move TPOT directly. Profile it at function level to find \
             what inside it is slow",
            worst.phase
        ),
    })
}

/// One symbol dominates sampled CPU. Severity keys off the bound verdict: on a
/// host-bound engine this is the thing to fix, on a device-bound one it is
/// context, because removing host work that overlaps a longer device wait moves
/// nothing.
fn cpu_hot_frame(digest: &Digest) -> Option<Finding> {
    let cpu = digest.cpu.as_ref()?;
    // A device-sync frame is spin-waiting, not removable host work.
    let (index, hot) = cpu
        .hot_frames
        .iter()
        .enumerate()
        .find(|(_, f)| !f.device_sync)?;
    if hot.self_pct < CPU_HOT_FRAME_PCT {
        return None;
    }

    let host_bound = digest.time_accounting.bound == Some(crate::digest::schema::Bound::Host);
    // `host` is a comparison among the phases that were recorded, so on a book
    // that does not close it can be the verdict for a sliver of the run. That is
    // enough to name the symbol and not enough to tell someone to go optimize
    // it, so closure decides the promotion rather than the verdict alone.
    let closure_ok = accounting_closes(digest);
    let actionable = host_bound && closure_ok;
    let severity = if actionable {
        Severity::High
    } else {
        Severity::Low
    };
    let next_step = if actionable {
        format!(
            "The window is host-bound and `{}` is its largest single consumer, so removing \
             work here should move the decode metric directly",
            hot.symbol
        )
    } else if host_bound {
        format!(
            "`{}` is the largest CPU consumer and the recorded phases read host-bound, but \
             they account for only {:.0}% of wall — the verdict describes that slice, not the \
             run, so confirm the coverage before optimizing it",
            hot.symbol,
            digest.time_accounting.accounted_pct.unwrap_or(0.0)
        )
    } else {
        format!(
            "`{}` is the largest CPU consumer, but the window is not host-bound ({:?}), so \
             host work is overlapped by a longer wait and optimizing it will not move the \
             end-to-end metric on its own",
            hot.symbol,
            digest.time_accounting.bound.unwrap_or_default()
        )
    };

    Some(Finding {
        id: "cpu-hot-frame".to_string(),
        title: format!(
            "`{}` is {:.1}% of sampled CPU time",
            hot.symbol, hot.self_pct
        ),
        severity,
        layer: Layer::Serving,
        // The CPU sampler is independent of the phase book, so its own sample
        // count still sets confidence — except in the one case where closure is
        // what withdrew the promotion, which is exactly the claim a reader would
        // otherwise act on.
        confidence: if host_bound && !closure_ok {
            Confidence::Low
        } else {
            confidence_for(cpu.sampling.samples)
        },
        evidence: Evidence {
            // Device-sync frames are skipped, so the selected frame is not
            // always the first one.
            metric: format!("cpu.hot_frames[{index}].self_pct"),
            value: hot.self_pct,
            unit: "percent".to_string(),
            n: cpu.sampling.samples,
            method: cpu.sampling.method.clone(),
            threshold: Some(at_or_above(CPU_HOT_FRAME_PCT, UNCALIBRATED)),
        },
        gates: vec![
            sample_gate(cpu.sampling.samples),
            Gate {
                name: "host_bound".to_string(),
                passed: host_bound,
                detail: Some(format!(
                    "bound={:?}",
                    digest.time_accounting.bound.unwrap_or_default()
                )),
            },
            accounting_gate(digest),
        ],
        source_hint: hot.crate_name.clone(),
        next_step,
    })
}

/// The device sat idle between kernels on the same stream. This is measured on
/// the device, entirely independently of the host phase timers, so the two
/// mechanisms agreeing is strong evidence and the two disagreeing is a reason
/// to trust neither without a closer look.
fn launch_gap_stall(digest: &Digest) -> Option<Finding> {
    let gpu = digest.gpu.as_ref()?;
    let gaps = &gpu.launch_gaps;
    if gaps.pct_of_window < LAUNCH_GAP_HIGH_PCT {
        return None;
    }

    let bound = digest.time_accounting.bound.unwrap_or_default();
    let host_says_host = bound == crate::digest::schema::Bound::Host;
    let phases_present = !digest.time_accounting.host_phases.is_empty();
    // Agreement between the two mechanisms is the entire basis for the High
    // promotion, and a host verdict drawn from a fraction of the run does not
    // corroborate a device measurement of it: the two would be agreeing about
    // different spans.
    let closure_ok = accounting_closes(digest);
    let corroborated = phases_present && host_says_host && closure_ok;

    let (severity, confidence, corroboration) = match (phases_present, host_says_host, closure_ok) {
        (true, true, true) => (
            Severity::High,
            Confidence::High,
            "The host phase timers independently classify this window as host-bound, so two \
             mechanisms agree."
                .to_string(),
        ),
        (true, true, false) => (
            Severity::Medium,
            Confidence::Low,
            format!(
                "The host phase timers also read host-bound, but they account for only {:.0}% \
                 of wall, so the two mechanisms are not describing the same span and the \
                 agreement is not yet corroboration.",
                digest.time_accounting.accounted_pct.unwrap_or(0.0)
            ),
        ),
        (true, false, _) => (
            Severity::Medium,
            Confidence::Low,
            format!(
                "The host phase timers classify this window as {bound:?}, which disagrees with \
                 the device-side gaps. One of the two is measuring a different window — the \
                 capture covers only part of the run — so confirm before acting."
            ),
        ),
        (false, ..) => (
            Severity::Medium,
            Confidence::Low,
            "No host phase timings to corroborate this against.".to_string(),
        ),
    };

    let worst = gaps.top_between.first().map_or_else(String::new, |p| {
        format!(" Largest between `{}` and `{}`.", p.after, p.before)
    });

    Some(Finding {
        id: "launch-gap-stall".to_string(),
        title: format!(
            "The device is idle for {:.1}% of the captured window between consecutive kernels",
            gaps.pct_of_window
        ),
        severity,
        layer: Layer::Serving,
        confidence,
        evidence: Evidence {
            metric: "gpu.launch_gaps.pct_of_window".to_string(),
            value: gaps.pct_of_window,
            unit: "percent".to_string(),
            n: gpu.coverage.kernels,
            method: "per-stream inter-kernel gaps inside a batch window".to_string(),
            threshold: Some(at_or_above(LAUNCH_GAP_HIGH_PCT, UNCALIBRATED)),
        },
        gates: vec![
            Gate {
                name: "corroborated_by_host_phases".to_string(),
                passed: corroborated,
                detail: Some(corroboration.clone()),
            },
            accounting_gate(digest),
        ],
        source_hint: None,
        next_step: format!(
            "Device idle between kernels points at host-side dispatch, not kernel cost.\
             {worst} {corroboration} Device graph capture removes per-launch host work if \
             the decode shapes are stable."
        ),
    })
}

/// The executor track's phases do not add up to the window, so every percentage
/// derived from them is measured against time nobody attributed.
fn unaccounted_high(digest: &Digest) -> Option<Finding> {
    let pct = digest.time_accounting.unaccounted_pct?;
    if pct <= UNACCOUNTED_SUSPECT_PCT {
        return None;
    }
    // With no phases at all this is not a residual, it is an absence, and the
    // no-phase case is already described by the bound rationale.
    if digest.time_accounting.host_phases.is_empty() {
        return None;
    }
    Some(Finding {
        id: "time-accounting-unaccounted".to_string(),
        title: format!("{pct:.0}% of the executor track's wall time is unattributed"),
        severity: Severity::Medium,
        layer: Layer::Tooling,
        confidence: Confidence::High,
        evidence: Evidence {
            metric: "time_accounting.unaccounted_pct".to_string(),
            value: pct,
            unit: "percent".to_string(),
            n: u64::try_from(digest.time_accounting.host_phases.len()).unwrap_or(0),
            method: "wall clock minus summed executor leaf phases".to_string(),
            threshold: Some(at_or_above(UNACCOUNTED_SUSPECT_PCT, UNCALIBRATED)),
        },
        gates: Vec::new(),
        source_hint: None,
        next_step: "Either the engine was idle for part of the window, or a region of the \
                    executor path is not instrumented. Treat the phase percentages as a \
                    lower bound until the residual is explained"
            .to_string(),
    })
}

/// The leaves sum past the window, so they were not mutually exclusive and
/// every share derived from them is inflated. This is the residual check's
/// mirror image, and needs its own rule because the residual is clamped at zero:
/// an overlapping window reports a perfect 0% residual.
fn accounting_overlap(digest: &Digest) -> Option<Finding> {
    let accounted_pct = digest.time_accounting.accounted_pct?;
    if accounted_pct <= ACCOUNTED_OVER_WALL_PCT {
        return None;
    }
    Some(Finding {
        id: "time-accounting-overlap".to_string(),
        title: format!(
            "Phases sum to {accounted_pct:.0}% of wall clock, so they overlap and every share \
             below is inflated"
        ),
        severity: Severity::High,
        layer: Layer::Tooling,
        confidence: Confidence::High,
        evidence: Evidence {
            metric: "time_accounting.accounted_pct".to_string(),
            value: accounted_pct,
            unit: "percent".to_string(),
            n: u64::try_from(digest.time_accounting.host_phases.len()).unwrap_or(0),
            method: "summed leaf phases over wall clock".to_string(),
            threshold: Some(at_or_above(
                ACCOUNTED_OVER_WALL_PCT,
                "mutually exclusive leaves cannot exceed wall clock; the margin absorbs timer \
                 rounding",
            )),
        },
        gates: Vec::new(),
        source_hint: None,
        next_step: "Two leaves ran at once: either a leaf was entered inside another leaf \
                    instead of being declared detail, or one is recorded off the engine loop \
                    thread. Failing that, the recorder predates this window's clock, in which \
                    case restart with the digest enabled from the start. Fix the accounting \
                    before reading any phase share"
            .to_string(),
    })
}

/// Speculative decoding is configured but rarely running. The acceptance
/// histograms are emitted only when spec actually ran, so on their own they
/// cannot distinguish this from healthy operation — which is exactly why the
/// engagement rate is computed and checked here rather than left to a reader.
fn spec_engagement_low(digest: &Digest) -> Option<Finding> {
    if !digest.spec_decode.enabled {
        return None;
    }
    let rate = digest.spec_decode.engagement_rate_pct.as_ref()?;
    if rate.value >= SPEC_ENGAGEMENT_LOW_PCT {
        return None;
    }

    let dominant = digest
        .spec_decode
        .skip_reasons
        .first()
        .map(|r| format!("{} ({} batches)", r.label, r.count));

    // These vetoes are whole-batch, so their cost scales with batch size rather
    // than with the number of offending rows. Worth stating in the next step
    // because it changes the fix from "tune a row" to "split the batch".
    let whole_batch_veto = digest.spec_decode.skip_reasons.first().is_some_and(|r| {
        matches!(
            r.label.as_str(),
            "enforcing_grammar_no_fork" | "wide_decode" | "mixed_vision" | "mixed_grammar"
        )
    });

    let next_step = match (&dominant, whole_batch_veto) {
        (Some(reason), true) => format!(
            "Dominant skip reason is {reason}, a whole-batch veto: one offending row disables \
             spec for every co-resident decoder. Check whether splitting those rows into their \
             own batch recovers the rest"
        ),
        (Some(reason), false) => {
            format!("Dominant skip reason is {reason}; address that before reading acceptance")
        }
        (None, _) => "Inspect the spec eligibility reasons to find why batches skipped the \
                      spec path"
            .to_string(),
    };

    Some(Finding {
        id: "spec-engagement-low".to_string(),
        title: format!(
            "Speculative decode engaged on only {:.1}% of decode batches",
            rate.value
        ),
        severity: Severity::High,
        layer: Layer::Serving,
        confidence: confidence_for(rate.n),
        evidence: Evidence {
            metric: "spec_decode.engagement_rate_pct".to_string(),
            value: rate.value,
            unit: rate.unit.clone(),
            n: rate.n,
            method: rate.method.clone(),
            threshold: Some(below(SPEC_ENGAGEMENT_LOW_PCT, UNCALIBRATED)),
        },
        gates: vec![
            sample_gate(rate.n),
            Gate {
                name: "spec_configured".to_string(),
                passed: true,
                detail: None,
            },
        ],
        source_hint: Some("engine-sched spec eligibility".to_string()),
        next_step,
    })
}

/// Sequences are being evicted or retried under KV pressure, which shows up as
/// latency the request-level metrics cannot explain.
fn kv_pressure(digest: &Digest) -> Option<Finding> {
    let fatal = digest
        .pressure
        .extend_oom
        .iter()
        .find(|c| c.label == "extend_oom_fatal")
        .map_or(0, |c| c.count);
    let retries: u64 = digest
        .pressure
        .extend_oom
        .iter()
        .filter(|c| c.label != "extend_oom_fatal")
        .map(|c| c.count)
        .sum();

    if fatal == 0 && retries == 0 {
        return None;
    }

    // A fatal extend-OOM fails the request; the rest are retries the user never
    // sees, so they are a tuning signal rather than an incident.
    let (severity, title) = if fatal > 0 {
        (
            Severity::Critical,
            format!("{fatal} requests failed on a fatal KV extend-OOM"),
        )
    } else {
        (
            Severity::Medium,
            format!("KV pressure: {retries} extend-OOM retries"),
        )
    };

    Some(Finding {
        id: "kv-pressure".to_string(),
        title,
        severity,
        layer: Layer::Serving,
        confidence: Confidence::High,
        evidence: Evidence {
            metric: if fatal > 0 {
                "pressure.extend_oom[extend_oom_fatal]".to_string()
            } else {
                "pressure.extend_oom".to_string()
            },
            value: to_f64(if fatal > 0 { fatal } else { retries }),
            unit: "events".to_string(),
            n: fatal + retries,
            method: "cumulative counter".to_string(),
            // Any KV retry at all is worth reporting; there is no line to draw.
            threshold: None,
        },
        gates: Vec::new(),
        source_hint: Some("engine-kv page allocation".to_string()),
        next_step: "Raise the KV budget, lower concurrency, or enable the KV-pressure prefill \
                    watermark so admission defers instead of evicting"
            .to_string(),
    })
}

/// Graph capture was warmed but decode is not replaying it, so the capture cost
/// bought nothing.
fn graph_replay_miss(digest: &Digest) -> Option<Finding> {
    if !digest.graph_capture.enabled {
        return None;
    }
    let rate = digest.graph_capture.replay_hit_rate_pct.as_ref()?;
    let miss_pct = 100.0 - rate.value;
    if miss_pct <= GRAPH_REPLAY_MISS_HIGH_PCT {
        return None;
    }

    Some(Finding {
        id: "graph-capture-replay-miss".to_string(),
        title: format!("Device graph capture is missing on {miss_pct:.1}% of replay attempts"),
        severity: Severity::Medium,
        layer: Layer::Graph,
        confidence: confidence_for(rate.n),
        evidence: Evidence {
            metric: "graph_capture.replay_hit_rate_pct".to_string(),
            value: rate.value,
            unit: rate.unit.clone(),
            n: rate.n,
            method: rate.method.clone(),
            threshold: Some(at_or_above(GRAPH_REPLAY_MISS_HIGH_PCT, UNCALIBRATED)),
        },
        gates: vec![sample_gate(rate.n)],
        source_hint: Some("engine-rt graph capture manager".to_string()),
        next_step: "Check whether the decode batch shapes reaching the executor match the \
                    captured shapes; an unmatched shape falls back to eager dispatch"
            .to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest::schema::{BatchCounts, LabelledCount, PhaseStat, Scalar};

    fn scalar(value: f64, n: u64) -> Scalar {
        Scalar {
            value,
            n,
            unit: "percent".to_string(),
            method: "test".to_string(),
        }
    }

    /// A non-blocking leaf big enough to trip `host_phase_dominant`.
    fn dominant_phase(pct_wall: f64) -> PhaseStat {
        PhaseStat {
            phase: "exec.build_inputs".to_string(),
            kind: "leaf".to_string(),
            blocking: false,
            total_ms: pct_wall * 10.0,
            pct_wall,
            p50_us: 100.0,
            p99_us: 900.0,
            n: 500,
        }
    }

    fn busy_digest() -> Digest {
        let mut d = Digest::default();
        d.window.batches = BatchCounts {
            prefill: 10,
            decode: 500,
            mixed: 0,
        };
        d.window.requests_completed = 100;
        d
    }

    #[test]
    fn idle_engine_is_reported_rather_than_looking_healthy() {
        let findings = evaluate(&Digest::default());
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].id, "no-traffic");
    }

    #[test]
    fn a_busy_healthy_engine_produces_no_findings() {
        assert!(evaluate(&busy_digest()).is_empty());
    }

    fn saturated_stat(saturated_pct: Option<f64>) -> crate::digest::schema::Stat {
        crate::digest::schema::Stat {
            // The shape a saturated histogram produces: both quantiles pinned to
            // the same top bound while the mean, taken from the sum, runs away.
            p50: 10_000.0,
            p99: 10_000.0,
            mean: 33_773.0,
            n: 436,
            unit: "ms".to_string(),
            method: "test".to_string(),
            saturated_pct,
        }
    }

    /// The failure this exists to catch: a pinned percentile still prints as a
    /// precise value, so nothing about the number itself reveals it is a floor.
    #[test]
    fn a_percentile_pinned_to_the_top_bucket_is_reported_rather_than_trusted() {
        let mut d = busy_digest();
        d.serving.request_duration = Some(saturated_stat(Some(90.6)));

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "histogram-saturated")
            .expect("a 90% overflow must be reported");
        assert_eq!(f.severity, Severity::High, "the median itself is pinned");
        assert!(f.title.contains("p50 and p99"), "{}", f.title);
        // The mean survives bucketing, so it is the number to fall back on.
        assert!(f.next_step.contains("mean"), "{}", f.next_step);
    }

    /// Between the two lines only the tail is compromised, and saying so is the
    /// difference between "ignore this table" and "ignore its last column".
    #[test]
    fn an_overflow_that_only_reaches_the_tail_downgrades_to_the_tail() {
        let mut d = busy_digest();
        d.serving.ttft = Some(saturated_stat(Some(4.6)));

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "histogram-saturated")
            .expect("a 4.6% overflow still compromises p99");
        assert_eq!(f.severity, Severity::Medium);
        assert!(f.title.contains("p99 is"), "{}", f.title);
        assert!(!f.title.contains("p50"), "{}", f.title);
    }

    #[test]
    fn a_histogram_that_fits_its_buckets_is_not_reported() {
        let mut d = busy_digest();
        d.serving.request_duration = Some(saturated_stat(None));
        assert!(evaluate(&d).iter().all(|f| f.id != "histogram-saturated"));
    }

    /// A handful of samples past the top bound cannot move p99, so firing there
    /// would be noise rather than recall.
    #[test]
    fn an_overflow_too_small_to_reach_p99_is_not_reported() {
        let mut d = busy_digest();
        d.serving.request_duration = Some(saturated_stat(Some(0.4)));
        assert!(evaluate(&d).iter().all(|f| f.id != "histogram-saturated"));
    }

    /// `HistAgg::quantile` crosses on `cumulative >= rank`, so at exactly the
    /// share the rank is still met inside the last finite bucket and the value
    /// is a real interpolation. Firing here would call a measured number a
    /// floor.
    #[test]
    fn an_overflow_exactly_at_the_line_leaves_the_quantile_measured() {
        let mut d = busy_digest();
        d.serving.request_duration = Some(saturated_stat(Some(P99_SATURATED_PCT)));
        assert!(evaluate(&d).iter().all(|f| f.id != "histogram-saturated"));

        // The same boundary one level up: at exactly 50% the median still
        // resolves inside the last finite bucket, so only p99 is pinned.
        d.serving.request_duration = Some(saturated_stat(Some(P50_SATURATED_PCT)));
        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "histogram-saturated")
            .expect("p99 is still past its line");
        assert_eq!(f.severity, Severity::Medium, "{}", f.title);
        assert!(f.title.contains("p99 is"), "{}", f.title);
    }

    /// The threshold has to read the way the rule behaves, or it documents a
    /// comparison the code does not make.
    #[test]
    fn the_saturation_line_is_reported_as_strict() {
        let mut d = busy_digest();
        d.serving.request_duration = Some(saturated_stat(Some(90.6)));
        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "histogram-saturated")
            .expect("must report");
        let t = f.evidence.threshold.expect("must carry its line");
        assert_eq!(t.comparison, "above");
    }

    /// Detection has to span the stats the digest actually carries; a ladder
    /// that overflows unwatched is the original defect wearing a new instrument.
    #[test]
    fn overflow_is_detected_on_the_length_stats_too() {
        let mut d = busy_digest();
        d.serving.input_sequence_length = Some(saturated_stat(Some(30.0)));
        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "histogram-saturated")
            .expect("ISL overflow must be reported");
        assert!(
            f.evidence.metric.contains("input_sequence_length"),
            "{}",
            f.evidence.metric
        );
    }

    /// Whole-batch vetoes (grammar, a widened row, mixed verify) get the
    /// split-the-batch advice, not the tune-a-row advice.
    #[test]
    fn the_whole_batch_veto_labels_get_the_split_advice() {
        for label in [
            "enforcing_grammar_no_fork",
            "wide_decode",
            "mixed_vision",
            "mixed_grammar",
        ] {
            let mut d = busy_digest();
            d.spec_decode.enabled = true;
            d.spec_decode.engagement_rate_pct = Some(scalar(4.0, 500));
            d.spec_decode.skip_reasons = vec![LabelledCount {
                label: label.to_string(),
                count: 480,
            }];

            let findings = evaluate(&d);
            let f = findings
                .iter()
                .find(|f| f.id == "spec-engagement-low")
                .expect("expected the engagement finding");
            assert!(f.next_step.contains(label), "{}", f.next_step);
            assert!(f.next_step.contains("whole-batch veto"), "{}", f.next_step);
        }
    }

    #[test]
    fn low_spec_engagement_names_the_dominant_skip_reason() {
        let mut d = busy_digest();
        d.spec_decode.enabled = true;
        d.spec_decode.engagement_rate_pct = Some(scalar(4.0, 500));
        d.spec_decode.skip_reasons = vec![LabelledCount {
            label: "enforcing_grammar_no_fork".to_string(),
            count: 480,
        }];

        let findings = evaluate(&d);
        let f = findings
            .iter()
            .find(|f| f.id == "spec-engagement-low")
            .expect("expected the engagement finding");
        assert_eq!(f.severity, Severity::High);
        assert!(f.next_step.contains("enforcing_grammar_no_fork"));
        assert!(
            f.next_step.contains("whole-batch veto"),
            "a whole-batch veto must be called out, since the fix differs: {}",
            f.next_step
        );
        assert!(
            f.gates
                .iter()
                .any(|g| g.name == "sample_sufficient" && g.passed)
        );
    }

    #[test]
    fn healthy_spec_engagement_is_silent() {
        let mut d = busy_digest();
        d.spec_decode.enabled = true;
        d.spec_decode.engagement_rate_pct = Some(scalar(92.0, 500));
        assert!(evaluate(&d).iter().all(|f| f.id != "spec-engagement-low"));
    }

    #[test]
    fn low_sample_count_downgrades_confidence_and_fails_the_gate() {
        let mut d = busy_digest();
        d.spec_decode.enabled = true;
        d.spec_decode.engagement_rate_pct = Some(scalar(4.0, 5));

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "spec-engagement-low")
            .expect("expected the engagement finding");
        assert_eq!(f.confidence, Confidence::Low);
        assert!(
            f.gates
                .iter()
                .any(|g| g.name == "sample_sufficient" && !g.passed)
        );
    }

    #[test]
    fn fatal_kv_oom_outranks_retries_and_sorts_first() {
        let mut d = busy_digest();
        d.pressure.extend_oom = vec![
            LabelledCount {
                label: "extend_oom_fatal".to_string(),
                count: 2,
            },
            LabelledCount {
                label: "claim_recycle".to_string(),
                count: 40,
            },
        ];
        d.spec_decode.enabled = true;
        d.spec_decode.engagement_rate_pct = Some(scalar(4.0, 500));

        let findings = evaluate(&d);
        assert_eq!(findings[0].id, "kv-pressure", "critical must rank first");
        assert_eq!(findings[0].severity, Severity::Critical);
    }

    #[test]
    fn impossible_forward_accounting_is_flagged_rather_than_reported_straight() {
        let mut d = busy_digest();
        d.time_accounting.forward_window_pct = Some(Scalar {
            value: 80_944.5,
            n: 204,
            unit: "percent".to_string(),
            method: "test".to_string(),
        });

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "time-accounting-implausible")
            .expect("an impossible percentage must not pass through unqualified");
        assert_eq!(f.severity, Severity::High);
        assert_eq!(f.layer, Layer::Tooling);
        assert!(f.next_step.contains("overlap"));
    }

    /// The residual is clamped at zero during collection, so overlapping leaves
    /// look like a perfectly closed book. Catching that on the accounted side is
    /// the difference between qualifying a double-counted share and shipping it
    /// as a high-confidence answer.
    #[test]
    fn overlapping_leaves_fail_the_gate_and_are_reported() {
        let mut d = busy_digest();
        d.time_accounting.host_phases = vec![dominant_phase(45.0)];
        d.time_accounting.accounted_pct = Some(140.0);
        d.time_accounting.unaccounted_pct = Some(0.0);

        let findings = evaluate(&d);
        let overlap = findings
            .iter()
            .find(|f| f.id == "time-accounting-overlap")
            .expect("summing past the window must be reported, not clamped away");
        assert_eq!(overlap.layer, Layer::Tooling);
        assert_eq!(overlap.severity, Severity::High);

        let dominant = findings
            .iter()
            .find(|f| f.id == "host-phase-dominant")
            .expect("expected the dominant-phase finding");
        let gate = dominant
            .gates
            .iter()
            .find(|g| g.name == "accounting_closes")
            .expect("expected the closure gate");
        assert!(!gate.passed, "the book does not close at 140% accounted");
        assert!(
            gate.detail.as_ref().is_some_and(|d| d.contains("140.0%")),
            "the gate must name what failed, not just the clamped residual: {:?}",
            gate.detail
        );
        assert_eq!(dominant.confidence, Confidence::Low);
    }

    #[test]
    fn a_closed_book_passes_the_gate_without_an_overlap_finding() {
        let mut d = busy_digest();
        d.time_accounting.host_phases = vec![dominant_phase(45.0)];
        d.time_accounting.accounted_pct = Some(96.0);
        d.time_accounting.unaccounted_pct = Some(4.0);

        let findings = evaluate(&d);
        assert!(findings.iter().all(|f| f.id != "time-accounting-overlap"));
        let dominant = findings
            .iter()
            .find(|f| f.id == "host-phase-dominant")
            .expect("expected the dominant-phase finding");
        assert_eq!(dominant.severity, Severity::High);
        assert!(
            dominant
                .gates
                .iter()
                .any(|g| g.name == "accounting_closes" && g.passed)
        );
    }

    #[test]
    fn a_plausible_forward_window_is_not_flagged() {
        let mut d = busy_digest();
        d.time_accounting.forward_window_pct = Some(Scalar {
            value: 64.1,
            n: 204,
            unit: "percent".to_string(),
            method: "test".to_string(),
        });
        assert!(
            evaluate(&d)
                .iter()
                .all(|f| f.id != "time-accounting-implausible")
        );
    }

    fn cpu_with(
        symbol: &str,
        self_pct: f64,
        device_sync: bool,
    ) -> crate::digest::schema::CpuProfile {
        use crate::digest::schema::{CpuArtifacts, CpuProfile, CpuSampling, HotFrame};
        CpuProfile {
            sampling: CpuSampling {
                hz: 199,
                duration_ms: 5000.0,
                samples: 900,
                unwinder: "framehop".to_string(),
                method: "on-CPU time only".to_string(),
            },
            threads: Vec::new(),
            hot_frames: vec![HotFrame {
                symbol: symbol.to_string(),
                self_pct,
                total_pct: self_pct,
                self_samples: 300,
                crate_name: Some("engine-rt".to_string()),
                device_sync,
            }],
            frames_below_threshold: 0,
            device_sync_pct: if device_sync { self_pct } else { 0.0 },
            artifacts: CpuArtifacts::default(),
        }
    }

    /// The same hot symbol means different things depending on what the window
    /// was limited by; the gate is what stops it reading as actionable on a
    /// device-bound engine.
    #[test]
    fn cpu_hot_frame_severity_follows_the_bound_verdict() {
        let mut d = busy_digest();
        d.cpu = Some(cpu_with("engine_rt::build", 34.0, false));

        d.time_accounting.bound = Some(crate::digest::schema::Bound::Host);
        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "cpu-hot-frame")
            .expect("must fire");
        assert_eq!(f.severity, Severity::High);
        assert!(f.gates.iter().any(|g| g.name == "host_bound" && g.passed));

        d.time_accounting.bound = Some(crate::digest::schema::Bound::Gpu);
        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "cpu-hot-frame")
            .expect("must still report, at lower severity");
        assert_eq!(f.severity, Severity::Low);
        assert!(f.gates.iter().any(|g| g.name == "host_bound" && !g.passed));
        assert!(
            f.next_step.contains("will not move"),
            "it must say why acting on it is not indicated: {}",
            f.next_step
        );
    }

    /// `bound` compares the recorded phases against each other, so it reads
    /// `host` just as readily over 3% of a run as over all of it. Promoting a
    /// "go optimize this symbol" recommendation on that is the expensive
    /// mistake: the digest would be naming a frame inside a slice it has
    /// already said does not describe the run.
    #[test]
    fn a_host_verdict_over_an_unclosed_book_does_not_promote_a_hot_frame() {
        let mut d = busy_digest();
        d.cpu = Some(cpu_with("engine_rt::build", 34.0, false));
        d.time_accounting.bound = Some(crate::digest::schema::Bound::Host);
        d.time_accounting.accounted_pct = Some(3.0);
        d.time_accounting.unaccounted_pct = Some(97.0);

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "cpu-hot-frame")
            .expect("must still report the symbol");
        assert_eq!(
            f.severity,
            Severity::Low,
            "a bound over 3% of wall cannot carry a High recommendation"
        );
        assert_eq!(f.confidence, Confidence::Low);
        assert!(
            f.gates
                .iter()
                .any(|g| g.name == "accounting_closes" && !g.passed),
            "the reason must be machine-readable, not only in the prose"
        );
        assert!(
            f.gates.iter().any(|g| g.name == "host_bound" && g.passed),
            "the verdict itself still held; coverage is what withdrew the promotion"
        );
        assert!(
            f.next_step.contains("3%"),
            "the next step must cite the coverage it is hedging on: {}",
            f.next_step
        );
    }

    /// A spin-waiting device sync burns CPU but is not removable host work.
    #[test]
    fn a_device_sync_frame_is_not_reported_as_a_hot_host_frame() {
        let mut d = busy_digest();
        d.time_accounting.bound = Some(crate::digest::schema::Bound::Host);
        d.cpu = Some(cpu_with("cuStreamSynchronize", 80.0, true));
        assert!(evaluate(&d).iter().all(|f| f.id != "cpu-hot-frame"));
    }

    /// The evidence metric must name the frame the finding actually read, or a
    /// reader who looks up `hot_frames[0]` sees a different number.
    #[test]
    fn the_evidence_metric_names_the_selected_frame_not_the_first() {
        use crate::digest::schema::HotFrame;

        let mut d = busy_digest();
        d.time_accounting.bound = Some(crate::digest::schema::Bound::Host);
        let mut cpu = cpu_with("engine_rt::build", 34.0, false);
        cpu.hot_frames.insert(
            0,
            HotFrame {
                symbol: "cuStreamSynchronize".to_string(),
                self_pct: 80.0,
                total_pct: 80.0,
                self_samples: 700,
                crate_name: None,
                device_sync: true,
            },
        );
        d.cpu = Some(cpu);

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "cpu-hot-frame")
            .expect("must fire on the first non-device-sync frame");
        assert_eq!(f.evidence.metric, "cpu.hot_frames[1].self_pct");
        assert!((f.evidence.value - 34.0).abs() < f64::EPSILON);
    }

    fn gpu_with_gaps(pct: f64) -> crate::digest::schema::GpuProfile {
        use crate::digest::schema::{GapPair, GpuCoverage, GpuProfile, LaunchGaps};
        GpuProfile {
            coverage: GpuCoverage {
                captured_batches: 12,
                kernels: 5000,
                devices: 1,
                window_ms: 200.0,
                method: "m".to_string(),
            },
            launch_gaps: LaunchGaps {
                total_ms: 200.0 * pct / 100.0,
                pct_of_window: pct,
                p99_us: 180.0,
                top_between: vec![GapPair {
                    after: "rms_norm".to_string(),
                    before: "gemm".to_string(),
                    count: 30,
                    total_ms: 12.0,
                }],
            },
            ..GpuProfile::default()
        }
    }

    fn with_phase(d: &mut Digest, phase: &str, pct: f64, blocking: bool) {
        d.time_accounting
            .host_phases
            .push(crate::digest::schema::PhaseStat {
                phase: phase.to_string(),
                kind: "leaf".to_string(),
                blocking,
                total_ms: pct,
                pct_wall: pct,
                p50_us: 10.0,
                p99_us: 20.0,
                n: 500,
            });
    }

    /// Device-side gaps and host-side phase timers are independent
    /// measurements; agreement is what makes the conclusion trustworthy.
    #[test]
    fn launch_gaps_corroborated_by_host_phases_are_high_confidence() {
        let mut d = busy_digest();
        d.gpu = Some(gpu_with_gaps(28.0));
        d.time_accounting.bound = Some(crate::digest::schema::Bound::Host);
        with_phase(&mut d, "exec.build_inputs", 40.0, false);

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "launch-gap-stall")
            .expect("must fire");
        assert_eq!(f.severity, Severity::High);
        assert_eq!(f.confidence, Confidence::High);
        assert!(
            f.gates
                .iter()
                .any(|g| g.name == "corroborated_by_host_phases" && g.passed)
        );
        assert!(f.next_step.contains("rms_norm"), "name the bracketing pair");
    }

    /// When the two mechanisms disagree the finding must say so and drop its
    /// confidence, rather than presenting one of them as settled.
    #[test]
    fn launch_gaps_contradicted_by_host_phases_are_downgraded() {
        let mut d = busy_digest();
        d.gpu = Some(gpu_with_gaps(28.0));
        d.time_accounting.bound = Some(crate::digest::schema::Bound::Gpu);
        with_phase(&mut d, "exec.gpu_wait", 80.0, true);

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "launch-gap-stall")
            .expect("must still report");
        assert_eq!(f.severity, Severity::Medium);
        assert_eq!(f.confidence, Confidence::Low);
        assert!(
            f.gates
                .iter()
                .any(|g| g.name == "corroborated_by_host_phases" && !g.passed)
        );
        assert!(
            f.next_step.contains("disagrees"),
            "the disagreement must be stated: {}",
            f.next_step
        );
    }

    /// Two mechanisms agreeing is the entire basis for this finding's High
    /// promotion, so they have to be describing the same span. A host verdict
    /// taken over a fraction of the run agrees with the device measurement only
    /// by coincidence.
    #[test]
    fn launch_gaps_are_not_corroborated_by_a_host_verdict_over_an_unclosed_book() {
        let mut d = busy_digest();
        d.gpu = Some(gpu_with_gaps(28.0));
        d.time_accounting.bound = Some(crate::digest::schema::Bound::Host);
        with_phase(&mut d, "exec.build_inputs", 40.0, false);
        d.time_accounting.accounted_pct = Some(4.0);
        d.time_accounting.unaccounted_pct = Some(96.0);

        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "launch-gap-stall")
            .expect("must still report");
        assert_eq!(f.severity, Severity::Medium);
        assert_eq!(f.confidence, Confidence::Low);
        assert!(
            f.gates
                .iter()
                .any(|g| g.name == "corroborated_by_host_phases" && !g.passed)
        );
        assert!(
            f.next_step.contains("not yet corroboration"),
            "it must say the agreement does not count: {}",
            f.next_step
        );
    }

    #[test]
    fn small_launch_gaps_are_not_reported() {
        let mut d = busy_digest();
        d.gpu = Some(gpu_with_gaps(2.0));
        assert!(evaluate(&d).iter().all(|f| f.id != "launch-gap-stall"));
    }

    #[test]
    fn kv_retries_without_fatals_are_only_medium() {
        let mut d = busy_digest();
        d.pressure.extend_oom = vec![LabelledCount {
            label: "claim_recycle".to_string(),
            count: 40,
        }];
        let f = evaluate(&d)
            .into_iter()
            .find(|f| f.id == "kv-pressure")
            .expect("expected the KV finding");
        assert_eq!(f.severity, Severity::Medium);
    }

    #[test]
    fn graph_replay_miss_fires_only_past_the_threshold() {
        let mut d = busy_digest();
        d.graph_capture.enabled = true;
        d.graph_capture.replay_hit_rate_pct = Some(scalar(99.0, 500));
        assert!(
            evaluate(&d)
                .iter()
                .all(|f| f.id != "graph-capture-replay-miss")
        );

        d.graph_capture.replay_hit_rate_pct = Some(scalar(40.0, 500));
        assert!(
            evaluate(&d)
                .iter()
                .any(|f| f.id == "graph-capture-replay-miss")
        );
    }
}
