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
//! What a run reports: latency against the SLA, throughput, and what the
//! scheduler did to get there.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write as _},
    path::Path,
    time::Duration,
};

use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    config::{Positions, RunConfig},
    sim::{Outcome, Record, ReplicaStep, Run, StepRecord, Steps, seconds},
    trace::seconds_to_ns,
};

/// The run's summary. It covers the requests sent from the end of the warm-up
/// on.
#[must_use]
#[allow(clippy::too_many_lines)] // one JSON literal, a field a line
pub fn summary(config: &RunConfig, run: &Run, wall: Duration) -> Value {
    let from = seconds_to_ns(config.load.warmup_s);
    let to = (config.load.duration_s).map_or(run.end_ns, seconds_to_ns);
    let span = seconds(to.saturating_sub(from)).max(f64::MIN_POSITIVE);
    let sent: Vec<&Record> = run.records.iter().filter(|r| r.sent_ns >= from).collect();
    let completed: Vec<&Record> = (sent.iter().copied())
        .filter(|r| matches!(r.outcome, Outcome::Completed))
        .collect();

    let mut failed = BTreeMap::<&str, u64>::new();
    let mut rejected = BTreeMap::<&str, u64>::new();
    for record in &sent {
        match &record.outcome {
            Outcome::Completed | Outcome::Cancelled => {}
            Outcome::Failed(reason) => *failed.entry(reason).or_default() += 1,
            Outcome::Rejected(reason) => *rejected.entry(reason).or_default() += 1,
        }
    }
    let sum = |field: fn(&Record) -> usize| sent.iter().map(|r| field(r)).sum::<usize>();
    let output: usize = completed.iter().map(|r| r.output_tokens).sum();
    let windowed: usize = completed.iter().map(|r| tokens_by(r, to)).sum();

    let mut warnings = Vec::new();
    if let Some(at) = run.starved_ns {
        warnings.push(format!(
            "the trace ran out of sessions at {:.1} s, so the load fell from then on",
            seconds(at)
        ));
    }
    let step_time = &config.step_time;
    for (kind, steps, cost) in [
        ("decode", &run.decode, &step_time.decode),
        ("prefill", &run.prefill, &step_time.prefill),
    ] {
        if step_time.bounded(cost) && steps.extrapolated > 0 {
            warnings.push(format!(
                "{:.0}% of the {kind} steps lay outside the steps the step times were \
                 measured or fitted on, so their times are extrapolated",
                100.0 * ratio_u64(steps.extrapolated, steps.count)
            ));
        }
    }
    let busy = run.decode.busy_ns + run.prefill.busy_ns;

    let mut summary = json!({
        "simulated_s": seconds(run.end_ns),
        "wall_s": wall.as_secs_f64(),
        "window_s": [seconds(from), seconds(to)],
        "requests": {
            "sent": sent.len(),
            "completed": completed.len(),
            "failed": failed,
            "rejected": rejected,
        },
        "ttft_s": stats(completed.iter().filter_map(|r| ttft(r))),
        "tpot_ms": stats(completed.iter().filter_map(|r| tpot(r)).map(|s| s * 1e3)),
        "itl_ms": stats(
            (completed.iter())
                .flat_map(|r| r.token_gaps_ns.iter())
                .map(|&gap| seconds(gap) * 1e3),
        ),
        "latency_s": stats(completed.iter().map(|r| seconds(r.done_ns - r.sent_ns))),
        "queue_s": stats(
            (completed.iter()).filter_map(|r| Some(seconds(r.scheduled_ns? - r.sent_ns))),
        ),
        "tokens": {
            "prompt": sum(|r| r.prompt_tokens),
            "cached": sum(|r| r.cached_tokens),
            "tier": sum(|r| r.tier_tokens),
            "output": output,
        },
        "throughput": {
            "requests_per_s": ratio(completed.iter().filter(|r| r.done_ns <= to).count(), span),
            "output_tokens_per_s": ratio(windowed, span),
            "output_tokens_per_s_per_device": ratio(windowed, span) / ratio(run.devices, 1.0),
        },
        "steps": {
            "decode": steps(&run.decode, step_time.bounded(&step_time.decode)),
            "prefill": steps(&run.prefill, step_time.bounded(&step_time.prefill)),
            "device_busy": seconds(busy) / seconds(run.end_ns).max(f64::MIN_POSITIVE),
            "in_window": steps_by(run, from, to),
        },
        "speculative": (run.verify_rows > 0).then(|| json!({
            "acceptance": acceptance(config, &run.acceptance),
            "verify_rows": run.verify_rows,
            "accepted_drafts": run.accepted_drafts,
            "tokens_per_verify_row": 1.0 + ratio_u64(run.accepted_drafts, run.verify_rows),
        })),
        "preemptions": sent.iter().map(|r| u64::from(r.preemptions)).sum::<u64>(),
        "recomputed_tokens": sum(|r| r.recomputed_tokens),
        "in_flight": in_flight(run),
        "data_parallel": serde_json::to_value(DataParallel::of(run)).expect("plain data"),
        "peer_copies": serde_json::to_value(PeerCopies::of(run)).expect("plain data"),
        "host_tier": run.tier.map(|tier| json!({
            "onload_ms": stats(onload_ms(&sent)),
            "loads": tier.loads,
            "failed_loads": tier.failed_loads,
            "onload_gib": gib(tier.onload_bytes),
            "offload_gib": gib(tier.offload_bytes),
            "disk_read_gib": gib(tier.disk_read_bytes),
            "disk_write_gib": gib(tier.disk_write_bytes),
            "dropped_saves": tier.dropped_saves,
        })),
        "kv_pool": {
            "huge_pages": run.pool.huge_pages,
            "huge_page_bytes": run.pool.huge_page_bytes,
            "leaf_ratios": run.pool.leaves,
        },
        "warnings": warnings,
    });
    if !run.windows.is_empty() {
        summary["levels"] = levels(run);
    }
    if let Some(sla) = config.sla {
        let met = (completed.iter())
            .filter(|r| {
                let within = |value: Option<f64>, limit: Option<f64>| {
                    limit.is_none_or(|limit| value.is_none_or(|value| value <= limit))
                };
                within(ttft(r), sla.ttft_s) && within(tpot(r).map(|s| s * 1e3), sla.tpot_ms)
            })
            .count();
        summary["sla"] = json!({
            "ttft_s": sla.ttft_s,
            "tpot_ms": sla.tpot_ms,
            "attained": ratio(met, ratio(sent.len(), 1.0).max(1.0)),
        });
    }
    summary
}

/// Writes one JSON line per request to `path`.
pub fn write_requests(path: &Path, run: &Run) -> Result<(), String> {
    let error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut out = BufWriter::new(File::create(path).map_err(error)?);
    for r in &run.records {
        let (outcome, reason) = match &r.outcome {
            Outcome::Completed => ("completed", None),
            Outcome::Cancelled => ("cancelled", None),
            Outcome::Failed(reason) => ("failed", Some(reason.as_str())),
            Outcome::Rejected(reason) => ("rejected", Some(*reason)),
        };
        let line = json!({
            "level": r.level,
            "session": r.session,
            "request": r.request,
            "outcome": outcome,
            "reason": reason,
            "sent_s": seconds(r.sent_ns),
            "scheduled_s": r.scheduled_ns.map(seconds),
            "first_token_s": r.first_token_ns.map(seconds),
            "done_s": seconds(r.done_ns),
            "prompt_tokens": r.prompt_tokens,
            "cached_tokens": r.cached_tokens,
            "output_tokens": r.output_tokens,
            "preemptions": r.preemptions,
            "recomputed_tokens": r.recomputed_tokens,
            "tier_tokens": r.tier_tokens,
            "onload_s": seconds(r.onload_ns),
        });
        writeln!(out, "{line}").map_err(error)?;
    }
    out.flush().map_err(error)
}

/// One JSON line per step, in the engine step log's shape, each row
/// `[session, request, cached, fed, prompt]`: the step shapes a bucket
/// definition is picked from.
pub fn write_steps(path: &Path, run: &Run) -> Result<(), String> {
    let error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut out = BufWriter::new(File::create(path).map_err(error)?);
    for step in &run.step_log {
        let total = step.total();
        let kind = if total.prefill_rows > 0 {
            "prefill"
        } else {
            "decode"
        };
        let mut line = json!({
            "kind": kind,
            "at": seconds(step.at_ns),
            "ms": seconds(step.took_ns) * 1e3,
            "k": step.k,
            "rows": step.rows,
            "queued": step.queued,
        });
        if let Some(o) = &step.overlapped {
            line["end"] = json!(seconds(o.end_ns));
            line["launch_ms"] = json!(seconds(o.launch_ns) * 1e3);
            line["retire"] = json!(o.retire);
        }
        writeln!(out, "{line}").map_err(error)?;
    }
    out.flush().map_err(error)
}

/// Each level's benchmark metrics, by the benchmark client's rules.
pub(crate) fn levels(run: &Run) -> Value {
    (run.windows.iter().enumerate())
        .map(|(level, window)| {
            let mut value = benchmark(
                (run.records.iter()).filter(|r| r.level == level),
                window.open_ns,
                window.close_ns,
            );
            value["concurrency"] = json!(window.concurrency);
            value["window_s"] = json!([seconds(window.open_ns), seconds(window.close_ns)]);
            value
        })
        .collect()
}

/// What `benchmark_serving` reports over one window `[open, close)`: it
/// counts the requests sent in it that completed before it closed (the rest
/// it cancelled, `multi_turn.py`), divides by the span from the first counted
/// submit to the last counted completion (`serving_metrics.py`), and takes
/// numpy's interpolated percentiles over requests. Per request, TPOT is
/// `(latency - ttft) / (out - 1)` and decode speed is its inverse.
fn benchmark<'a>(records: impl Iterator<Item = &'a Record>, open: u64, close: u64) -> Value {
    let mut cancelled = 0;
    let mut counted = Vec::new();
    for r in records.filter(|r| (open..close).contains(&r.sent_ns)) {
        match r.outcome {
            Outcome::Completed if r.done_ns <= close => counted.push(r),
            Outcome::Completed | Outcome::Cancelled => cancelled += 1,
            _ => {}
        }
    }
    let first = counted.iter().map(|r| r.sent_ns).min().unwrap_or(open);
    let last = counted.iter().map(|r| r.done_ns).max().unwrap_or(open);
    let duration = seconds(last - first).max(f64::MIN_POSITIVE);
    let prompt: usize = counted.iter().map(|r| r.prompt_tokens).sum();
    let output: usize = counted.iter().map(|r| r.output_tokens).sum();
    let cached: usize = counted.iter().map(|r| r.cached_tokens).sum();
    let decode = |r: &&Record| {
        let first = r.first_token_ns?;
        let span = seconds(r.done_ns - first);
        (r.output_tokens > 1 && span > 0.0).then(|| ratio(r.output_tokens - 1, span))
    };
    json!({
        "completed": counted.len(),
        "cancelled": cancelled,
        "duration_s": duration,
        "requests_per_s": ratio(counted.len(), duration),
        "tpm": ratio(prompt + output, duration) * 60.0,
        "output_tokens_per_s": ratio(output, duration),
        "mean_output_tokens": ratio(output, ratio(counted.len().max(1), 1.0)),
        "cache_hit_rate": ratio(cached, ratio(prompt.max(1), 1.0)),
        "ttft_ms": interpolated(counted.iter().filter_map(|r| ttft(r)).map(|s| s * 1e3)),
        "tpot_ms": interpolated(counted.iter().filter_map(|r| tpot(r)).map(|s| s * 1e3)),
        "decode_tok_s_per_user": interpolated(counted.iter().filter_map(decode)),
    })
}

/// The mean and numpy's linearly interpolated percentiles of `values`.
fn interpolated(values: impl Iterator<Item = f64>) -> Value {
    let mut values: Vec<f64> = values.collect();
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_by(f64::total_cmp);
    let at = |p: f64| {
        let rank = p * ratio(values.len() - 1, 1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // within the values
        let lo = rank.floor() as usize;
        let hi = (lo + 1).min(values.len() - 1);
        values[lo] + (values[hi] - values[lo]) * (rank - rank.floor())
    };
    json!({
        "mean": values.iter().sum::<f64>() / ratio(values.len(), 1.0),
        "p50": at(0.5),
        "p90": at(0.9),
        "p95": at(0.95),
        "p99": at(0.99),
    })
}

/// Each request's wait on its loads from the host tier, in milliseconds, for
/// the requests that loaded.
fn onload_ms<'a>(records: &'a [&Record]) -> impl Iterator<Item = f64> + 'a {
    (records.iter())
        .filter(|r| r.onloads > 0)
        .map(|r| seconds(r.onload_ns) * 1e3)
}

#[allow(clippy::cast_precision_loss)] // byte counts stay far below 2^53
fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1_u32 << 30)
}

/// The mean number of requests the scheduler held over the run.
#[allow(clippy::cast_precision_loss)] // a ratio, to a few digits
fn in_flight(run: &Run) -> f64 {
    run.in_flight_ns as f64 / (run.end_ns as f64).max(1.0)
}

/// Output tokens `r` received by `to`: a run with `duration_s` divides its
/// rates by the window up to the cutoff, so the tokens requests receive while
/// draining after it are left out.
fn tokens_by(r: &Record, to: u64) -> usize {
    let Some(first) = r.first_token_ns.filter(|&first| first <= to) else {
        return 0;
    };
    let mut at = first;
    let later = (r.token_gaps_ns.iter())
        .take_while(|&&gap| {
            at += gap;
            at <= to
        })
        .count();
    1 + later
}

/// Seconds from a request's arrival to its first token.
fn ttft(r: &Record) -> Option<f64> {
    Some(seconds(r.first_token_ns? - r.sent_ns))
}

/// Mean seconds between a request's tokens, for one that got more than one.
fn tpot(r: &Record) -> Option<f64> {
    let gaps = r.output_tokens.checked_sub(1).filter(|&gaps| gaps > 0)?;
    Some(seconds(r.done_ns - r.first_token_ns?) / ratio(gaps, 1.0))
}

fn steps(steps: &Steps, bounded: bool) -> Value {
    let per_step = |total: u64| ratio_u64(total, steps.count);
    json!({
        "count": steps.count,
        "rows": per_step(steps.rows),
        "tokens": per_step(steps.tokens),
        "ms": per_step(steps.busy_ns) / 1e6,
        // Unknown when the costs do not say what they were fitted on.
        "extrapolated": bounded.then(|| per_step(steps.extrapolated)),
    })
}

/// Per step kind, the steps that started inside the report's window, their
/// mean rows and mean milliseconds: what a step log cut at the window holds.
fn steps_by(run: &Run, from: u64, to: u64) -> Value {
    let mut kinds = [(0_u64, 0_u64, 0_u64); 2];
    for step in (run.steps().iter()).filter(|step| (from..=to).contains(&step.at_ns)) {
        let total = step.total();
        let kind = &mut kinds[usize::from(total.prefill_tokens > 0)];
        kind.0 += 1;
        kind.1 += (total.decode_rows + total.prefill_rows) as u64;
        kind.2 += step.took_ns;
    }
    let kind = |(count, rows, ns): (u64, u64, u64)| json!({"count": count, "rows": ratio_u64(rows, count), "ms": ratio_u64(ns, count) / 1e6});
    json!({"decode": kind(kinds[0]), "prefill": kind(kinds[1])})
}

/// The shares verify rows drew from, one set a span of verify steps, and
/// where they came from, so a run on an assumed mean cannot pass for a
/// measured one.
fn acceptance(config: &RunConfig, positions: &Positions) -> Value {
    let spec = config.speculative.clone().unwrap_or_default();
    let assumed = std::iter::once(&spec)
        .chain(&spec.positions)
        .any(|s| s.tokens_per_verify_row.is_some());
    let source = if assumed {
        "assumed tokens_per_verify_row, geometric shares"
    } else {
        "measured acceptance"
    };
    match &positions[..] {
        [(None, shares)] => json!({"source": source, "shares": shares}),
        _ => json!({"source": source, "positions": positions.iter()
            .map(|(before, shares)| json!({"before_step": before, "shares": shares}))
            .collect::<Vec<_>>()}),
    }
}

/// The mean and the nearest-rank percentiles of `values`; null for none.
fn stats(values: impl Iterator<Item = f64>) -> Value {
    let values: Vec<f64> = values.collect();
    if values.is_empty() {
        return Value::Null;
    }
    serde_json::to_value(Percentiles::of(values.into_iter())).expect("plain data")
}

// Counts here are far below 2^53.
#[allow(clippy::cast_precision_loss)]
fn ratio(count: usize, over: f64) -> f64 {
    count as f64 / over
}

#[allow(clippy::cast_precision_loss)]
fn ratio_u64(total: u64, count: u64) -> f64 {
    if count == 0 {
        0.0
    } else {
        total as f64 / count as f64
    }
}

/// How the run spread its work over the attention replicas, and the time
/// replicas stalled, idle on a slower one to end a step.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DataParallel {
    pub replicas: usize,
    /// Prompt tokens each replica computed.
    pub prefill_tokens: Vec<usize>,
    /// Decode rows each replica ran, summed over the steps.
    pub decode_rows: Vec<usize>,
    /// Steps that computed prompt tokens on some replicas but not all.
    pub uneven_prefill_steps: usize,
    /// Milliseconds each replica stalled on a slower one, summed over the run.
    pub stall_ms: Vec<f64>,
    /// Stalls in steps with prompt tokens, summed over replicas, and their
    /// share of those steps' replica time (step time times replicas).
    pub prefill_stall: Stall,
    /// The same for steps of decode rows only.
    pub decode_stall: Stall,
}

/// Replica time stalled on a slower replica in some steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Stall {
    /// Replica-seconds stalled.
    pub seconds: f64,
    /// `seconds` over the steps' replica-seconds: 0 when every replica's
    /// share took as long as the step.
    pub share: f64,
}

impl DataParallel {
    #[must_use]
    pub fn of(run: &Run) -> Self {
        let n = run.replicas.max(1);
        let mut dp = Self {
            replicas: n,
            prefill_tokens: vec![0; n],
            decode_rows: vec![0; n],
            ..Self::default()
        };
        let mut stall_ns = vec![0_u64; n];
        // Stalled and replica nanoseconds in prefill steps, then decode steps.
        let mut kinds = [(0_u64, 0_u64); 2];
        for step in &run.step_log {
            for (i, replica) in step.replicas.iter().enumerate().take(n) {
                dp.prefill_tokens[i] += replica.prefill_tokens;
                dp.decode_rows[i] += replica.decode_rows;
            }
            let kind = &mut kinds[usize::from(step.total().prefill_tokens == 0)];
            for (i, stall) in step.stalls_ns().enumerate().take(n) {
                stall_ns[i] += stall;
                kind.0 += stall;
            }
            kind.1 += step.took_ns * step.replicas.len() as u64;
            let prefilling = (step.replicas.iter())
                .filter(|r| r.prefill_tokens > 0)
                .count();
            if prefilling > 0 && prefilling < n {
                dp.uneven_prefill_steps += 1;
            }
        }
        let stall = |(stalled, total): (u64, u64)| Stall {
            seconds: seconds(stalled),
            share: ratio_u64(stalled, total),
        };
        dp.prefill_stall = stall(kinds[0]);
        dp.decode_stall = stall(kinds[1]);
        dp.stall_ms = stall_ns.into_iter().map(|w| seconds(w) * 1e3).collect();
        dp
    }
}

/// The cross-replica prefix copies a run made. `batches`, `gib` and
/// `wait_ms` describe the side-stream copies, on the destination devices'
/// copy streams; `total_gib` adds the inline ones, which ride the step's page
/// ops when an admission also loads from the host tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct PeerCopies {
    /// Side-stream batches, one per destination device a step that copied.
    pub batches: u64,
    /// GiB the side-stream batches moved, summed over the destination devices.
    pub gib: f64,
    /// Mean milliseconds from a batch's submit to its completion, queueing
    /// behind an earlier batch included.
    pub wait_ms: f64,
    /// GiB of every peer copy, inline ones included, summed over the
    /// destination devices.
    pub total_gib: f64,
}

impl PeerCopies {
    #[must_use]
    pub fn of(run: &Run) -> Self {
        let stats = run.peer_copies;
        Self {
            batches: stats.batches,
            gib: gib(stats.bytes),
            wait_ms: ratio_u64(stats.wait_ns, stats.batches) / 1e6,
            total_gib: gib(run.peer_copy_bytes),
        }
    }
}

/// Nearest-rank percentiles of one metric.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Percentiles {
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Percentiles {
    /// Every value times `factor`, as for a change of unit.
    #[must_use]
    pub fn scaled(self, factor: f64) -> Self {
        Self {
            mean: self.mean * factor,
            p50: self.p50 * factor,
            p90: self.p90 * factor,
            p95: self.p95 * factor,
            p99: self.p99 * factor,
            max: self.max * factor,
        }
    }

    fn of(values: impl Iterator<Item = f64>) -> Self {
        let mut values: Vec<f64> = values.collect();
        if values.is_empty() {
            return Self::default();
        }
        values.sort_by(f64::total_cmp);
        let rank = |p: f64| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // p is in (0, 1]
            let index = (p * ratio(values.len(), 1.0)).ceil() as usize;
            values[index.clamp(1, values.len()) - 1]
        };
        Self {
            mean: values.iter().sum::<f64>() / ratio(values.len(), 1.0),
            p50: rank(0.5),
            p90: rank(0.9),
            p95: rank(0.95),
            p99: rank(0.99),
            max: values[values.len() - 1],
        }
    }
}

/// What one run of a workload scored: the numbers a performance test pins.
/// It covers the requests sent from the end of the warm-up on.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Scorecard {
    pub sent: usize,
    pub completed: usize,
    /// Failed or rejected.
    pub lost: usize,
    pub ttft_s: Percentiles,
    pub itl_ms: Percentiles,
    pub tpot_ms: Percentiles,
    pub latency_s: Percentiles,
    pub queue_s: Percentiles,
    pub output_tokens_per_s: f64,
    pub output_tokens_per_s_per_device: f64,
    pub prompt_tokens: usize,
    /// Prompt tokens the prefix cache held at first scheduling.
    pub cached_tokens: usize,
    /// `cached_tokens` over `prompt_tokens`.
    pub cache_hit_rate: f64,
    pub preemptions: u64,
    pub recomputed_tokens: usize,
    pub prefill_steps: u64,
    pub decode_steps: u64,
    pub data_parallel: DataParallel,
    pub peer_copies: PeerCopies,
    /// The host tier's share of the run, when it served one.
    pub host_tier: Option<HostTier>,
}

/// What a run's host tier served.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct HostTier {
    /// Prompt tokens loaded from the host or disk tier at admission, part of
    /// `cached_tokens`.
    pub tier_tokens: usize,
    /// `tier_tokens` over `prompt_tokens`.
    pub tier_hit_rate: f64,
    /// Requests that waited on a load, and each one's wait in milliseconds:
    /// from a load's start to the poll that saw it end, its loads summed.
    pub onload_requests: usize,
    pub onload_ms: Percentiles,
    /// GiB moved host to device and device to host, and read from disk.
    pub onload_gib: f64,
    pub offload_gib: f64,
    pub disk_read_gib: f64,
}

impl Scorecard {
    #[must_use]
    pub fn of(config: &RunConfig, run: &Run) -> Self {
        let from = seconds_to_ns(config.load.warmup_s);
        let to = (config.load.duration_s).map_or(run.end_ns, seconds_to_ns);
        let span = seconds(to.saturating_sub(from)).max(f64::MIN_POSITIVE);
        let sent: Vec<&Record> = run.records.iter().filter(|r| r.sent_ns >= from).collect();
        let completed: Vec<&Record> = (sent.iter().copied())
            .filter(|r| matches!(r.outcome, Outcome::Completed))
            .collect();
        let output: usize = completed.iter().map(|r| tokens_by(r, to)).sum();
        let prompt_tokens: usize = sent.iter().map(|r| r.prompt_tokens).sum();
        let cached_tokens: usize = sent.iter().map(|r| r.cached_tokens).sum();
        Self {
            sent: sent.len(),
            completed: completed.len(),
            lost: sent.len() - completed.len(),
            ttft_s: Percentiles::of(completed.iter().filter_map(|r| ttft(r))),
            itl_ms: Percentiles::of(
                (completed.iter())
                    .flat_map(|r| r.token_gaps_ns.iter())
                    .map(|&gap| seconds(gap) * 1e3),
            ),
            tpot_ms: Percentiles::of(completed.iter().filter_map(|r| tpot(r)).map(|s| s * 1e3)),
            latency_s: Percentiles::of(completed.iter().map(|r| seconds(r.done_ns - r.sent_ns))),
            queue_s: Percentiles::of(
                (completed.iter()).filter_map(|r| Some(seconds(r.scheduled_ns? - r.sent_ns))),
            ),
            output_tokens_per_s: ratio(output, span),
            output_tokens_per_s_per_device: ratio(output, span) / ratio(run.devices.max(1), 1.0),
            prompt_tokens,
            cached_tokens,
            cache_hit_rate: ratio(cached_tokens, ratio(prompt_tokens.max(1), 1.0)),
            preemptions: sent.iter().map(|r| u64::from(r.preemptions)).sum(),
            recomputed_tokens: sent.iter().map(|r| r.recomputed_tokens).sum(),
            prefill_steps: run.prefill.count,
            decode_steps: run.decode.count,
            data_parallel: DataParallel::of(run),
            peer_copies: PeerCopies::of(run),
            host_tier: run.tier.map(|tier| {
                let tier_tokens = sent.iter().map(|r| r.tier_tokens).sum();
                HostTier {
                    tier_tokens,
                    tier_hit_rate: ratio(tier_tokens, ratio(prompt_tokens.max(1), 1.0)),
                    onload_requests: sent.iter().filter(|r| r.onloads > 0).count(),
                    onload_ms: Percentiles::of(onload_ms(&sent)),
                    onload_gib: gib(tier.onload_bytes),
                    offload_gib: gib(tier.offload_bytes),
                    disk_read_gib: gib(tier.disk_read_bytes),
                }
            }),
        }
    }
}

/// The run's steps as a table a person reads: one line a step, with
/// consecutive steps that ran the same rows folded into one line.
///
/// `in_tok` counts the tokens the step computed (prompt tokens, and one a
/// decode row), `hit_tok` prompt tokens the prefix cache held for requests
/// scheduled for the first time, and `out_tok` output tokens delivered. A
/// folded line of `xN` steps shows one step's values, its first step's start
/// and the steps' mean duration and stalls.
/// `queued` and `run` count the requests the scheduler held, waiting for their
/// first step or running, as the step was built. With data parallelism,
/// `bs/replica`, `in_toks/replica` and `stall_ms/replica` give each replica's
/// rows, input tokens and time stalled on the slowest replica, replica
/// 0 first, separated by slashes.
#[must_use]
pub fn schedule_table(run: &Run) -> String {
    use std::fmt::Write as _;
    let dp = run.replicas > 1;
    // Each line's fixed columns, then its per-replica columns.
    let mut lines: Vec<(String, [String; 3])> = Vec::new();
    let mut i = 0;
    while i < run.step_log.len() {
        let first = &run.step_log[i];
        let mut j = i + 1;
        while j < run.step_log.len() && same_line(first, &run.step_log[j]) {
            j += 1;
        }
        lines.push(schedule_line(&run.step_log, i, j));
        i = j;
    }
    let header = format!(
        "{:>7} {:>7} {:>7}  {:<11} {:>6} {:>7} {:>7} {:>7} {:>6} {:>4} {:>4}",
        "step",
        "t_ms",
        "dur_ms",
        "kind",
        "pf/dec",
        "in_tok",
        "hit_tok",
        "out_tok",
        "queued",
        "run",
        "done"
    );
    let titles = ["bs/replica", "in_toks/replica", "stall_ms/replica"];
    let widths: Vec<usize> = (0..3)
        .map(|c| {
            (lines.iter().map(|(_, cells)| cells[c].len()))
                .chain([titles[c].len()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut out = String::new();
    let row = |out: &mut String, fixed: &str, cells: [&str; 3]| {
        out.push_str(fixed);
        if dp {
            let _ = write!(
                out,
                "  {:<w0$}  {:<w1$}  {}",
                cells[0],
                cells[1],
                cells[2],
                w0 = widths[0],
                w1 = widths[1]
            );
        }
        out.push('\n');
    };
    row(&mut out, &header, titles);
    for (fixed, cells) in &lines {
        row(&mut out, fixed, [&cells[0], &cells[1], &cells[2]]);
    }
    out
}

/// One line of [`schedule_table`] for `steps[i..j]`, which fold into one:
/// its fixed columns, then its per-replica rows, input tokens and stalls.
fn schedule_line(steps: &[StepRecord], i: usize, j: usize) -> (String, [String; 3]) {
    let folded = &steps[i..j];
    let first = &steps[i];
    let count = j - i;
    let mean_ms = |ns: u64| seconds(ns) * 1e3 / ratio(count, 1.0);
    let total = first.total();
    let kind = match (total.prefill_rows > 0, total.decode_rows > 0) {
        (true, true) => "mixed",
        (true, false) => "prefill",
        _ => "decode",
    };
    let kind = if count > 1 {
        format!("{kind} x{count}")
    } else {
        kind.to_owned()
    };
    let label = if count > 1 {
        format!("{}-{}", i + 1, j)
    } else {
        format!("{}", i + 1)
    };
    let fixed = format!(
        "{label:>7} {:>7.1} {:>7.1}  {kind:<11} {:>6} {:>7} {:>7} {:>7} {:>6} {:>4} {:>4}",
        seconds(first.at_ns) * 1e3,
        mean_ms(folded.iter().map(|s| s.took_ns).sum()),
        format!("{}/{}", total.prefill_rows, total.decode_rows),
        total.input_tokens(),
        total.hit_tokens,
        total.output_tokens,
        first.queued,
        first.in_flight - first.queued,
        first.finished,
    );
    let join = |f: fn(&ReplicaStep) -> usize| {
        (first.replicas.iter())
            .map(|r| f(r).to_string())
            .collect::<Vec<_>>()
            .join("/")
    };
    let stalls: Vec<String> = (0..first.replicas.len())
        .map(|r| {
            let ns = folded
                .iter()
                .map(|s| s.stalls_ns().nth(r).unwrap_or(0))
                .sum();
            format!("{:.1}", mean_ms(ns))
        })
        .collect();
    (
        fixed,
        [
            join(|r| r.prefill_rows + r.decode_rows),
            join(ReplicaStep::input_tokens),
            stalls.join("/"),
        ],
    )
}

/// Whether two consecutive steps show as one folded line: the same rows and
/// tokens on every replica, and the same queue. Their times may differ, as a
/// growing context makes each decode step a little longer.
fn same_line(a: &StepRecord, b: &StepRecord) -> bool {
    a.queued == b.queued
        && a.in_flight == b.in_flight
        && a.finished == b.finished
        && a.replicas.len() == b.replicas.len()
        && (a.replicas.iter())
            .zip(&b.replicas)
            .all(|(a, b)| a.same_work(b))
}
