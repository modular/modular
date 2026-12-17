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
//! Builds a [`Digest`] from the live Prometheus registry.
//!
//! Reading the registry in-process is what lets the digest ship *derived*
//! statistics rather than raw counters: the aggregate-ratio throughputs and the
//! spec engagement rate are computed here, correctly, once — instead of being
//! left for each consumer to re-derive from a few hundred lines of exposition
//! text and get wrong.

use std::collections::BTreeMap;

use prometheus::{
    Registry,
    proto::{Metric, MetricFamily, MetricType},
};

use super::schema::{
    BatchCounts, Bound, Digest, DigestKind, GraphCapture, LabelledCount, PhaseStat, Pressure,
    Scalar, Serving, SpecDecode, Stat, Threshold, TimeAccounting, Window,
};

/// Counts below this cannot support a conclusion; findings derived from fewer
/// samples are downgraded and the sample-sufficiency finding fires.
pub(super) const MIN_SAMPLES_FOR_CONFIDENCE: u64 = 30;

/// Forward time cannot legitimately exceed wall clock by much. Past this, the
/// accounting is broken rather than merely busy, and the digest must say so —
/// an unqualified "forward window: 80,000%" is worse than no number at all.
/// A small margin above 100 absorbs sampling skew between the two clocks.
pub(super) const IMPLAUSIBLE_FORWARD_PCT: f64 = 105.0;

/// `u64` sample counts exceed `f64`'s exact integer range only past 2^53, which
/// no counter here reaches; the conversion is exact in practice.
#[allow(clippy::cast_precision_loss)]
pub(super) fn to_f64(v: u64) -> f64 {
    v as f64
}

/// Counter values are non-negative integers carried as `f64` by the Prometheus
/// wire format; recovering the integer is exact for the magnitudes involved.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn to_u64(v: f64) -> u64 {
    if v <= 0.0 { 0 } else { v as u64 }
}

/// The generated protobuf model carries scalar payloads as optional fields, so
/// an unset counter reads as absent rather than zero.
fn counter_value(m: &Metric) -> f64 {
    m.get_counter()
        .as_ref()
        .and_then(|c| c.value)
        .unwrap_or(0.0)
}

fn gauge_value(m: &Metric) -> f64 {
    m.get_gauge().as_ref().and_then(|g| g.value).unwrap_or(0.0)
}

fn pct(numerator: f64, denominator: f64) -> Option<f64> {
    if denominator > 0.0 {
        Some(numerator / denominator * 100.0)
    } else {
        None
    }
}

/// A merged view of one histogram family's buckets.
struct HistAgg {
    count: u64,
    sum: f64,
    /// Cumulative counts keyed by upper bound, ascending; excludes `+Inf`.
    buckets: Vec<(f64, u64)>,
}

impl HistAgg {
    /// Bucket-interpolated quantile, matching `PromQL`'s `histogram_quantile`
    /// semantics: linear interpolation inside the bucket that crosses the rank.
    /// An estimate, never an exact order statistic — which is why every [`Stat`]
    /// built from one records the method.
    fn quantile(&self, q: f64) -> f64 {
        if self.count == 0 || self.buckets.is_empty() {
            return 0.0;
        }
        let rank = q * to_f64(self.count);
        let mut prev_bound = 0.0;
        let mut prev_count = 0u64;
        for &(bound, cumulative) in &self.buckets {
            if to_f64(cumulative) >= rank {
                let in_bucket = to_f64(cumulative - prev_count);
                if in_bucket <= 0.0 {
                    return bound;
                }
                let into = (rank - to_f64(prev_count)) / in_bucket;
                return prev_bound + (bound - prev_bound) * into;
            }
            prev_bound = bound;
            prev_count = cumulative;
        }
        // Rank falls in the `+Inf` bucket: the largest finite bound is the
        // tightest honest answer available.
        prev_bound
    }

    fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / to_f64(self.count)
        }
    }

    /// Share of samples above the largest finite bucket bound. Non-zero means
    /// every quantile past that rank is pinned to the top bound rather than
    /// measured, so the caller must not read those as estimates.
    fn saturated_pct(&self) -> Option<f64> {
        let top_cumulative = self.buckets.last()?.1;
        // Cumulative counts should never exceed the total, but a merged view
        // across label sets must not panic if an exporter disagrees.
        pct(
            to_f64(self.count.saturating_sub(top_cumulative)),
            to_f64(self.count),
        )
        .filter(|p| *p > 0.0)
    }

    fn stat(&self, unit: &str) -> Stat {
        Stat {
            p50: self.quantile(0.50),
            p99: self.quantile(0.99),
            mean: self.mean(),
            n: self.count,
            unit: unit.to_string(),
            method: "prometheus histogram, bucket-interpolated quantile".to_string(),
            saturated_pct: self.saturated_pct(),
        }
    }
}

/// Indexed snapshot of the registry, so each metric is looked up once.
pub(super) struct Snapshot {
    families: BTreeMap<String, MetricFamily>,
}

impl Snapshot {
    pub(super) fn gather(registry: &Registry) -> Self {
        let families = registry
            .gather()
            .into_iter()
            .map(|f| (f.name().to_string(), f))
            .collect();
        Self { families }
    }

    /// Look up a family, tolerating the `_total` counter suffix being present or
    /// absent — the exposition naming has shifted across exporter versions and a
    /// silently-missing metric would read as a zero measurement.
    fn family(&self, name: &str) -> Option<&MetricFamily> {
        if let Some(f) = self.families.get(name) {
            return Some(f);
        }
        if let Some(stripped) = name.strip_suffix("_total") {
            return self.families.get(stripped);
        }
        self.families.get(&format!("{name}_total"))
    }

    pub(super) fn has_any(&self, prefix: &str) -> bool {
        self.families.keys().any(|k| k.starts_with(prefix))
    }

    /// Sum a counter across every label set.
    fn counter(&self, name: &str) -> Option<f64> {
        let f = self.family(name)?;
        if f.get_field_type() != MetricType::COUNTER {
            return None;
        }
        Some(f.get_metric().iter().map(counter_value).sum())
    }

    /// Sum a counter across label sets whose `label` matches one of `values`.
    fn counter_where(&self, name: &str, label: &str, values: &[&str]) -> Option<f64> {
        let f = self.family(name)?;
        if f.get_field_type() != MetricType::COUNTER {
            return None;
        }
        Some(
            f.get_metric()
                .iter()
                .filter(|m| {
                    m.get_label()
                        .iter()
                        .any(|l| l.name() == label && values.contains(&l.value()))
                })
                .map(counter_value)
                .sum(),
        )
    }

    /// Break a counter down by one label, descending by count. Series that
    /// differ only in other labels (the finish count's `error_kind`) are summed
    /// into one entry per value.
    fn counter_by(&self, name: &str, label: &str) -> Vec<LabelledCount> {
        let Some(f) = self.family(name) else {
            return Vec::new();
        };
        let mut totals: BTreeMap<String, f64> = BTreeMap::new();
        for m in f.get_metric() {
            if let Some(l) = m.get_label().iter().find(|l| l.name() == label) {
                *totals.entry(l.value().to_string()).or_default() += counter_value(m);
            }
        }
        let mut out: Vec<LabelledCount> = totals
            .into_iter()
            .map(|(label, count)| LabelledCount {
                label,
                count: to_u64(count),
            })
            .filter(|c| c.count > 0)
            .collect();
        out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.label.cmp(&b.label)));
        out
    }

    /// Last-observed gauge value, summed across label sets.
    fn gauge(&self, name: &str) -> Option<f64> {
        let f = self.family(name)?;
        if f.get_field_type() != MetricType::GAUGE {
            return None;
        }
        Some(f.get_metric().iter().map(gauge_value).sum())
    }

    /// Merge a histogram family's buckets across all label sets, optionally
    /// restricted to those whose `label` is in `values`.
    fn histogram(&self, name: &str, filter: Option<(&str, &[&str])>) -> Option<HistAgg> {
        let f = self.family(name)?;
        if f.get_field_type() != MetricType::HISTOGRAM {
            return None;
        }
        let mut count = 0u64;
        let mut sum = 0.0;
        let mut buckets: BTreeMap<u64, u64> = BTreeMap::new();
        let mut any = false;

        for m in f.get_metric() {
            if let Some((label, values)) = filter {
                let matches = m
                    .get_label()
                    .iter()
                    .any(|l| l.name() == label && values.contains(&l.value()));
                if !matches {
                    continue;
                }
            }
            any = true;
            let h = m.get_histogram();
            count += h.get_sample_count();
            sum += h.get_sample_sum();
            for b in h.get_bucket() {
                let bound = b.upper_bound();
                if bound.is_finite() {
                    // Key on the bit pattern so bounds merge exactly across
                    // label sets without float-equality comparisons.
                    *buckets.entry(bound.to_bits()).or_insert(0) += b.cumulative_count();
                }
            }
        }
        if !any {
            return None;
        }
        let mut buckets: Vec<(f64, u64)> = buckets
            .into_iter()
            .map(|(bits, c)| (f64::from_bits(bits), c))
            .collect();
        buckets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        Some(HistAgg {
            count,
            sum,
            buckets,
        })
    }

    fn stat(&self, name: &str, unit: &str) -> Option<Stat> {
        Some(self.histogram(name, None)?.stat(unit))
    }
}

/// Assemble the metric-derived sections of a digest.
pub(super) fn collect(snapshot: &Snapshot, wall_ms: f64) -> Digest {
    let mut digest = Digest {
        kind: DigestKind::SteadyState,
        ..Digest::default()
    };

    digest.window = window(snapshot, wall_ms);
    digest.serving = serving(snapshot);
    digest.time_accounting = time_accounting(snapshot, wall_ms);
    digest.pressure = pressure(snapshot);
    digest.spec_decode = spec_decode(snapshot, &digest.window);
    digest.graph_capture = graph_capture(snapshot);
    digest
}

/// Batch counts come from the per-batch size histogram, which records one
/// observation per *constructed* batch — the denominator the spec engagement
/// rate is defined against. The executed-batch histogram is the fallback: the
/// two agree in a healthy engine, and reading zero because only one of them was
/// populated would silently zero out every rate derived from it.
fn batch_counts(snapshot: &Snapshot) -> BatchCounts {
    BatchCounts {
        prefill: batch_count(snapshot, "prefill"),
        decode: batch_count(snapshot, "decode"),
        mixed: batch_count(snapshot, "mixed"),
    }
}

fn batch_count(snapshot: &Snapshot, kind: &str) -> u64 {
    let constructed = snapshot
        .histogram("max_batch_size", Some(("batch_type", &[kind])))
        .map_or(0, |h| h.count);
    if constructed > 0 {
        return constructed;
    }
    snapshot
        .histogram(
            "max_batch_execution_time_milliseconds",
            Some(("batch_type", &[kind])),
        )
        .map_or(0, |h| h.count)
}

fn window(snapshot: &Snapshot, wall_ms: f64) -> Window {
    Window {
        wall_ms,
        batches: batch_counts(snapshot),
        requests_completed: snapshot
            .counter("max_request_count_total")
            .map_or(0, to_u64),
        since_process_start: true,
    }
}

fn serving(snapshot: &Snapshot) -> Serving {
    // Prefill and decode throughput must exclude batches that did no work of
    // that kind: a decode-only batch contributes zero prefill tokens but its
    // forward time would otherwise dilute the prefill denominator.
    let throughput = |tokens_metric: &str, kinds: &[&str], what: &str| -> Option<Scalar> {
        let tokens = snapshot.counter_where(tokens_metric, "batch_type", kinds)?;
        let ms = snapshot.counter_where(
            "max_batch_executed_time_milliseconds_total",
            "batch_type",
            kinds,
        )?;
        if ms <= 0.0 {
            return None;
        }
        Some(Scalar {
            value: tokens / (ms / 1000.0),
            // `n` is an observation count everywhere else in the schema, and
            // findings gate their confidence on it. The observations behind this
            // ratio are the contributing batches, not the tokens they carried:
            // 50k tokens can be a single batch.
            n: kinds.iter().map(|k| batch_count(snapshot, k)).sum(),
            unit: "tokens/s".to_string(),
            method: format!("aggregate: {what} tokens / forward time over batch_type in {kinds:?}"),
        })
    };

    Serving {
        ttft: snapshot.stat("max_request_ttft_milliseconds", "ms"),
        tpot: snapshot.stat("max_request_tpot_milliseconds", "ms"),
        request_duration: snapshot.stat("max_request_duration_milliseconds", "ms"),
        prefill_wait: snapshot.stat("max_request_prefill_wait_milliseconds", "ms"),
        input_sequence_length: snapshot.stat("max_request_input_sequence_length", "tokens"),
        output_sequence_length: snapshot.stat("max_request_output_sequence_length", "tokens"),
        prefill_throughput: throughput(
            "max_batch_executed_prefill_tokens_total",
            &["prefill", "mixed"],
            "prefill",
        ),
        decode_throughput: throughput(
            "max_batch_executed_decode_tokens_total",
            &["decode", "mixed"],
            "decode",
        ),
        finish_reasons: snapshot.counter_by("max_request_finish_count_total", "reason"),
    }
}

/// Above this share of *measured engine time*, `exec.gpu_wait` means the host is
/// mostly waiting for the device and host tuning will not help.
///
/// Measured engine time, not wall clock. The three shares the verdict compares
/// partition the accounted total exactly (see [`classify`]), so normalizing by
/// it makes the verdict independent of how much of the process was startup or
/// idle — the denominator that used to decide whether a bound could be claimed
/// at all.
const GPU_BOUND_WAIT_PCT: f64 = 60.0;

/// Starvation at or above this share of measured engine time is the engine
/// underfed: at least as much of the time it spent went to waiting for work as
/// to doing it.
///
/// Half, because the three shares partition the accounted total — so this one
/// line is starvation matching or outweighing device wait plus host work
/// combined, and needs no second condition beside it. Equality is starved
/// rather than a fall-through to `mixed`: an engine that waits for work exactly
/// as long as it works is still limited by the workload, and `mixed` would
/// describe the working half as though it were the whole.
const STARVED_DOMINATES_PCT: f64 = 50.0;

/// Above this, the residual is large enough that the classification rests on
/// time nobody measured.
pub(super) const UNACCOUNTED_SUSPECT_PCT: f64 = 10.0;

/// Below this share of wall covered by leaves, the verdict is annotated as
/// describing only the part of the process the engine was instrumented for.
///
/// A caveat on the verdict, not a replacement for it. Low coverage means time
/// nothing measured — weight upload and MEF load have no phase, so a digest over
/// a process lifetime is mostly them — and that says nothing about the balance
/// between device wait and host work in the part that *was* measured. Reporting
/// `idle_starved` for it called the engine underfed while it was loading weights.
const COVERAGE_SUSPECT_PCT: f64 = 50.0;

fn ns_to_ms(ns: u64) -> f64 {
    to_f64(ns) / 1_000_000.0
}

/// Per-phase rows, most expensive first.
fn phase_rows(aggregates: &[crate::phase::PhaseAggregate], wall_ms: f64) -> Vec<PhaseStat> {
    let ms = ns_to_ms;
    let mut phases: Vec<PhaseStat> = aggregates
        .iter()
        .map(|a| PhaseStat {
            phase: a.phase.id().to_string(),
            kind: match a.phase.kind() {
                crate::phase::Kind::Leaf => "leaf",
                crate::phase::Kind::Detail => "detail",
                crate::phase::Kind::Scope => "scope",
            }
            .to_string(),
            blocking: a.phase.is_blocking(),
            total_ms: ms(a.total_ns),
            pct_wall: pct(ms(a.total_ns), wall_ms).unwrap_or(0.0),
            p50_us: a.quantile_us(0.50),
            p99_us: a.quantile_us(0.99),
            n: a.count,
        })
        .collect();
    phases.sort_by(|a, b| {
        b.total_ms
            .partial_cmp(&a.total_ms)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.phase.cmp(&b.phase))
    });
    phases
}

/// Only leaves are summed. They all run on the one engine loop thread, so they
/// partition the window and their total closes against wall clock.
fn accounted_total(aggregates: &[crate::phase::PhaseAggregate]) -> f64 {
    aggregates
        .iter()
        .filter(|a| a.phase.is_accounted())
        .map(|a| ns_to_ms(a.total_ns))
        .sum()
}

fn line(value: f64, basis: &str) -> Threshold {
    Threshold {
        value,
        comparison: "at or above".to_string(),
        basis: basis.to_string(),
    }
}

fn gpu_bound_line() -> Threshold {
    line(
        GPU_BOUND_WAIT_PCT,
        "device wait at or above this share of measured engine time is called `gpu`; below it the \
         verdict falls through to `host` or `mixed`. Chosen by inspection, not calibrated against \
         a corpus of runs",
    )
}

fn starved_line() -> Threshold {
    line(
        STARVED_DOMINATES_PCT,
        "starvation at or above this share of measured engine time is called `idle_starved`. The \
         three shares partition that total, so this line is starvation matching or outweighing \
         device wait plus host work — derived from the split rather than chosen",
    )
}

/// Phase rows, how they close against the window, and the bound verdict with
/// the line it turned on.
#[derive(Default)]
struct HostAccounting {
    phases: Vec<PhaseStat>,
    accounted_ms: f64,
    bound: Option<Bound>,
    rationale: String,
    threshold: Option<Threshold>,
}

/// Classify what the window was limited by, with the line the classification
/// turned on so a reader can disagree with where it was drawn.
fn classify(
    aggregates: &[crate::phase::PhaseAggregate],
    wall_ms: f64,
) -> (Bound, String, Option<Threshold>) {
    let accounted = accounted_total(aggregates);

    // Split the accounted total three ways. Blocking-but-not-starvation is the
    // device wait; the remainder is host work a change could actually remove.
    let sum_where = |pred: fn(crate::phase::Phase) -> bool| -> f64 {
        aggregates
            .iter()
            .filter(|a| a.phase.is_accounted() && pred(a.phase))
            .map(|a| ns_to_ms(a.total_ns))
            .sum()
    };
    let starved = sum_where(crate::phase::Phase::is_starvation);
    let device_wait = sum_where(|p| p.is_blocking() && !p.is_starvation());
    let host_work = sum_where(|p| !p.is_blocking());

    // Against the accounted total, not wall clock. `is_starvation` is a subset
    // of `is_blocking`, so these three predicates — blocking-and-starved,
    // blocking-and-not, not-blocking — are exhaustive and disjoint over every
    // leaf: the shares sum to 100% by construction. The verdict asks which of
    // the three dominates, which is a question about their ratio alone, so the
    // denominator must not carry time no leaf claimed.
    let starved_pct = pct(starved, accounted).unwrap_or(0.0);
    let device_pct = pct(device_wait, accounted).unwrap_or(0.0);
    let host_pct = pct(host_work, accounted).unwrap_or(0.0);

    // How much of the process the leaves covered. Not a denominator for the
    // verdict any more, but still what says whether the verdict describes the
    // whole run or a slice of it.
    let coverage_pct = pct(accounted, wall_ms).unwrap_or(0.0);
    let caveat = if coverage_pct < COVERAGE_SUSPECT_PCT {
        format!(
            " — measured over the {coverage_pct:.0}% of wall the engine's phases covered, so it \
             describes that part and not the startup or idle outside it"
        )
    } else {
        String::new()
    };

    if accounted <= 0.0 {
        (Bound::Unknown, "no phases were recorded".to_string(), None)
    } else if starved_pct >= STARVED_DOMINATES_PCT {
        (
            Bound::IdleStarved,
            format!(
                "{starved_pct:.0}% of measured engine time was spent waiting for work, against \
                 {device_pct:.0}% device wait and {host_pct:.0}% host work — the engine spent at \
                 least as much of it waiting for something to do as doing it, so the workload, \
                 not the engine, is the limiter{caveat}"
            ),
            Some(starved_line()),
        )
    } else if device_pct >= GPU_BOUND_WAIT_PCT {
        (
            Bound::Gpu,
            format!(
                "{device_pct:.0}% of measured engine time was blocked on the device against \
                 {host_pct:.0}% host work{caveat}"
            ),
            Some(gpu_bound_line()),
        )
    } else if host_pct >= device_pct {
        (
            Bound::Host,
            format!(
                "host work ({host_pct:.0}% of measured engine time) exceeds device wait \
                 ({device_pct:.0}%){caveat}"
            ),
            // Host wins by comparison, not by clearing a line; the gpu bar is
            // still what kept it off `gpu`.
            Some(gpu_bound_line()),
        )
    } else {
        (
            Bound::Mixed,
            format!(
                "device wait {device_pct:.0}% of measured engine time against {host_pct:.0}% \
                 host work{caveat}"
            ),
            // `mixed` is the fall-through: naming the bar device wait missed is
            // the only way to see how close the verdict was.
            Some(gpu_bound_line()),
        )
    }
}

/// Turn the phase recorder's aggregates into per-phase rows, sum how much of
/// the window they cover, and classify what it was limited by.
fn host_accounting(wall_ms: f64) -> HostAccounting {
    let aggregates = crate::phase::snapshot();
    if aggregates.is_empty() {
        return HostAccounting {
            bound: Some(Bound::Unknown),
            rationale: "no host phases were recorded; either the engine is idle or this build \
                        does not instrument them"
                .to_string(),
            ..HostAccounting::default()
        };
    }
    let (bound, rationale, threshold) = classify(&aggregates, wall_ms);
    HostAccounting {
        phases: phase_rows(&aggregates, wall_ms),
        accounted_ms: accounted_total(&aggregates),
        bound: Some(bound),
        rationale,
        threshold,
    }
}

fn time_accounting(snapshot: &Snapshot, wall_ms: f64) -> TimeAccounting {
    // Cumulative from process start, which is the span it is divided by — so it
    // cannot read as forward time exceeding wall clock.
    let forward_ms = snapshot.counter("max_batch_executed_time_milliseconds_total");
    let batches = batch_counts(snapshot);
    let n = batches.prefill + batches.decode + batches.mixed;

    let forward_window_pct = forward_ms.and_then(|ms| {
        pct(ms, wall_ms).map(|p| Scalar {
            value: p,
            n,
            unit: "percent".to_string(),
            method: if p > IMPLAUSIBLE_FORWARD_PCT {
                "IMPLAUSIBLE: summed forward window exceeds wall clock; see the \
                 time-accounting-implausible finding"
                    .to_string()
            } else {
                "host-measured forward window / process uptime; NOT device busy time".to_string()
            },
        })
    });

    let host = host_accounting(wall_ms);

    // Device busy comes from the capture, which covers a sampled window rather
    // than the whole process, so it informs the reader but does not drive the
    // bound verdict — that stays on the phase timers, which cover everything.
    let gpu = crate::gpu::last();
    let (gpu_busy_ms, gpu_busy_pct, gpu_busy_method) =
        gpu.as_ref().map_or((None, None, None), |g| {
            let busiest = g.busy.iter().map(|d| d.busy_ms).fold(0.0_f64, f64::max);
            (
                Some(busiest),
                Some(g.busiest_device_pct),
                Some(
                    "union of kernel intervals on the busiest device, over the captured \
                     window rather than the process lifetime"
                        .to_string(),
                ),
            )
        });

    // Wall the leaves do not cover. One loop thread records them all, so this is
    // the whole engine's residual rather than one thread's share of it.
    let measured = host.accounted_ms > 0.0;
    let unaccounted_ms = measured.then(|| (wall_ms - host.accounted_ms).max(0.0));

    TimeAccounting {
        wall_ms,
        gpu_busy_ms,
        gpu_busy_pct,
        gpu_busy_method,
        forward_window_pct,
        accounted_ms: measured.then_some(host.accounted_ms),
        accounted_pct: measured.then(|| pct(host.accounted_ms, wall_ms)).flatten(),
        unaccounted_pct: unaccounted_ms.and_then(|ms| pct(ms, wall_ms)),
        unaccounted_ms,
        bound: host.bound,
        bound_rationale: Some(host.rationale),
        bound_threshold: host.threshold,
        host_phases: host.phases,
    }
}

fn pressure(snapshot: &Snapshot) -> Pressure {
    let gauge_scalar = |name: &str, unit: &str| {
        snapshot.gauge(name).map(|v| Scalar {
            value: v,
            n: 1,
            unit: unit.to_string(),
            method: "gauge, last observed".to_string(),
        })
    };
    let hist_scalar = |name: &str, unit: &str| {
        snapshot.histogram(name, None).map(|h| Scalar {
            value: h.mean(),
            n: h.count,
            unit: unit.to_string(),
            method: "histogram mean".to_string(),
        })
    };

    Pressure {
        queue_depth: gauge_scalar("max_scheduler_num_requests_queued", "requests"),
        running_requests: gauge_scalar("max_scheduler_num_requests_running", "requests"),
        kv_used_pct: hist_scalar("max_cache_used_kv_pct", "percent"),
        preemptions: None,
        extend_oom: snapshot.counter_by("max_cache_extend_oom_count_total", "reason"),
        prefix_cache_hit_rate_pct: hist_scalar("max_cache_hit_rate", "percent"),
        batch_size: snapshot.stat("max_batch_size", "rows"),
    }
}

fn spec_decode(snapshot: &Snapshot, window: &Window) -> SpecDecode {
    let reasons = snapshot.counter_by("max_spec_decode_eligibility_count_total", "reason");
    if reasons.is_empty() {
        return SpecDecode::default();
    }

    let eligible = reasons
        .iter()
        .find(|r| r.label == "eligible")
        .map_or(0, |r| r.count);
    let skip_reasons: Vec<LabelledCount> = reasons
        .iter()
        .filter(|r| r.label != "eligible")
        .cloned()
        .collect();

    // Engagement denominator is decode-containing batches, matching the metric's
    // own definition. Dividing by eligible+skipped would silently include
    // prefill batches, which were never candidates.
    let decode_batches = window.batches.decode + window.batches.mixed;
    let engagement_rate_pct = pct(to_f64(eligible), to_f64(decode_batches)).map(|p| Scalar {
        value: p,
        n: decode_batches,
        unit: "percent".to_string(),
        method: "eligible batches / decode-containing batches".to_string(),
    });

    let enabled = skip_reasons
        .iter()
        .find(|r| r.label == "spec_disabled")
        .is_none_or(|d| d.count < eligible + skip_reasons.iter().map(|r| r.count).sum::<u64>());

    SpecDecode {
        enabled: eligible > 0 || enabled,
        engagement_rate_pct,
        avg_acceptance_length: snapshot.stat("max_spec_decode_avg_acceptance_length", "tokens"),
        skip_reasons,
    }
}

fn graph_capture(snapshot: &Snapshot) -> GraphCapture {
    let captured = snapshot
        .gauge("max_graph_capture_captured_count")
        .map(to_u64);
    let hits = snapshot.counter_where(
        "max_graph_capture_replay_outcome_count_total",
        "outcome",
        &["hit"],
    );
    let total = snapshot.counter("max_graph_capture_replay_outcome_count_total");

    let replay_hit_rate_pct = match (hits, total) {
        (Some(h), Some(t)) => pct(h, t).map(|p| Scalar {
            value: p,
            n: to_u64(t),
            unit: "percent".to_string(),
            method: "replay hits / replay attempts".to_string(),
        }),
        _ => None,
    };

    GraphCapture {
        enabled: captured.is_some_and(|c| c > 0) || total.is_some_and(|t| t > 0.0),
        captured_count: captured,
        replay_hit_rate_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hist(buckets: &[(f64, u64)], count: u64, sum: f64) -> HistAgg {
        HistAgg {
            count,
            sum,
            buckets: buckets.to_vec(),
        }
    }

    use crate::phase::{Phase, record, test_lock};

    /// Error finishes carry `error_kind` as a second label, so one `reason`
    /// spans several series; the digest's breakdown sums them.
    #[test]
    fn counter_by_sums_series_that_share_a_label_value() {
        let registry = Registry::new();
        let finishes = prometheus::IntCounterVec::new(
            prometheus::Opts::new("max_request_finish_count_total", "finishes"),
            &["reason", "error_kind"],
        )
        .unwrap();
        registry.register(Box::new(finishes.clone())).unwrap();
        finishes
            .with_label_values(&["error", "invalid_grammar"])
            .inc_by(7);
        finishes
            .with_label_values(&["error", "kv_export"])
            .inc_by(3);
        finishes.with_label_values(&["stop", ""]).inc_by(20);

        let by = Snapshot::gather(&registry).counter_by("max_request_finish_count_total", "reason");
        let got: Vec<(&str, u64)> = by.iter().map(|c| (c.label.as_str(), c.count)).collect();
        assert_eq!(got, [("stop", 20), ("error", 10)]);
    }

    fn ms(n: u64) -> std::time::Duration {
        std::time::Duration::from_millis(n)
    }

    /// `bound` gates other findings' severity, so a reader who cannot see the
    /// line can disagree with the verdict but not with where it was drawn —
    /// 48% device wait reads as device-bound and lands on `mixed` only because
    /// the bar is 60.
    #[test]
    fn a_bound_verdict_carries_the_line_it_turned_on() {
        let _guard = test_lock();
        record(Phase::ExecGpuWait, ms(480));
        record(Phase::ExecLaunch, ms(60));
        record(Phase::SchedIdle, ms(420));

        let h = host_accounting(1000.0);
        assert_eq!(h.bound, Some(Bound::Mixed), "{}", h.rationale);
        let t = h
            .threshold
            .expect("a threshold-driven verdict must carry its line");
        assert!((t.value - GPU_BOUND_WAIT_PCT).abs() < f64::EPSILON);
        assert!(
            t.basis.contains("not calibrated"),
            "an uncalibrated line must admit it: {}",
            t.basis
        );
    }

    /// The starvation arm needed two conditions when the shares were taken
    /// against wall clock — an absolute bar, and starvation exceeding the work it
    /// competes with — because the residual left them summing to less than 100%.
    /// Against the accounted total the second condition *is* the line, so one
    /// threshold does the work of two and the reported line always matches the
    /// comparison that fired.
    #[test]
    fn starvation_is_one_line_because_the_shares_partition_the_total() {
        let _guard = test_lock();
        record(Phase::SchedIdle, ms(480));
        record(Phase::ExecGpuWait, ms(160));
        record(Phase::ExecLaunch, ms(70));

        // 48% of wall, but 68% of the 710 ms the engine accounted for. The old
        // 60%-of-wall bar could not see this; the comparison arm had to.
        let h = host_accounting(1000.0);
        assert_eq!(h.bound, Some(Bound::IdleStarved), "{}", h.rationale);
        let t = h.threshold.expect("must carry its line");
        assert!(
            (t.value - STARVED_DOMINATES_PCT).abs() < f64::EPSILON,
            "one line, and it is the half-of-the-split one: {}",
            t.value
        );
        assert!(t.basis.contains("derived"), "{}", t.basis);
    }

    /// A dominant residual is a statement about coverage, not about the balance
    /// between device wait and host work in the part that was measured. It
    /// annotates the verdict; it does not replace it.
    ///
    /// Withholding the verdict instead would say nothing new — the residual is
    /// already reported by `time-accounting-unaccounted` and already gates the
    /// findings that act on `bound` — while destroying the answer to the
    /// question the verdict exists for. Uncovered time is usually weight upload
    /// and MEF load, which have no phase and are not the engine being underfed.
    #[test]
    fn a_dominant_residual_annotates_the_verdict_instead_of_replacing_it() {
        let _guard = test_lock();
        record(Phase::ExecGpuWait, ms(80));
        record(Phase::ExecBuildInputs, ms(20));

        // 10% of wall covered, and of that 80% was device wait.
        let h = host_accounting(1000.0);
        let (bound, why) = (h.bound, h.rationale);
        assert_eq!(
            bound,
            Some(Bound::Gpu),
            "80% of measured engine time was device wait: {why}"
        );
        assert!(
            why.contains("10% of wall"),
            "a thin window must declare its coverage: {why}"
        );
    }

    /// An idle server reports as idle *while* it is idle. The park the engine
    /// loop is sitting in has not ended, so a verdict built only from completed
    /// phases describes the burst before it and calls a parked server
    /// device-bound. This is the scrape that matters — nobody asks why nothing
    /// is happening after it has stopped happening.
    #[test]
    fn a_park_that_has_not_ended_yet_flips_the_verdict_to_starved() {
        let _guard = test_lock();

        // A short burst, device-bound, all of it completed.
        record(Phase::ExecGpuWait, ms(90));
        record(Phase::ExecLaunch, ms(6));
        record(Phase::ExecBuildInputs, ms(4));
        let burst = host_accounting(100.0);
        assert_eq!(burst.bound, Some(Bound::Gpu), "{}", burst.rationale);

        // Then the loop parks, and stays parked.
        let _parked = crate::phase::open(Phase::SchedIdle);
        std::thread::sleep(std::time::Duration::from_millis(200));

        let idle = host_accounting(300.0);
        assert_eq!(
            idle.bound,
            Some(Bound::IdleStarved),
            "200 ms parked against 100 ms of load is a starved engine: {}",
            idle.rationale
        );
        assert!(
            idle.threshold
                .is_some_and(|t| (t.value - 50.0).abs() < f64::EPSILON),
            "the starved line is what it turned on"
        );
    }

    /// The verdict must not move when the denominator does. This is the whole
    /// point of taking the shares against the accounted total: the same engine
    /// behavior measured over a window that is all load, and over a process
    /// lifetime that is mostly startup, is the same verdict.
    #[test]
    fn the_verdict_is_invariant_to_how_much_startup_is_in_the_window() {
        let _guard = test_lock();
        record(Phase::ExecGpuWait, ms(900));
        record(Phase::ExecLaunch, ms(60));
        record(Phase::ExecBuildInputs, ms(40));

        // 1.0 s window that is all load, then the same load inside a 30 s
        // process — 3% coverage, the shape the digest actually saw.
        let tight = host_accounting(1_000.0);
        let diluted = host_accounting(30_000.0);
        assert_eq!(tight.bound, Some(Bound::Gpu), "{}", tight.rationale);
        assert_eq!(
            diluted.bound, tight.bound,
            "the denominator changed 30x and the verdict must not: {}",
            diluted.rationale
        );
        assert!(
            diluted.rationale.contains("3% of wall"),
            "the diluted one still declares its coverage: {}",
            diluted.rationale
        );
    }

    /// The line has to behave the way the contract it emits says it does. At
    /// exactly half, starvation equals device wait plus host work combined —
    /// `mixed` would describe the working half as though it were the whole, so
    /// equality is starved, and the emitted threshold must say `at or above`
    /// rather than leaving a reader to guess which side the boundary falls on.
    #[test]
    fn starvation_at_exactly_half_the_accounted_total_is_starved() {
        let _guard = test_lock();
        record(Phase::SchedIdle, ms(500));
        record(Phase::ExecGpuWait, ms(300));
        record(Phase::ExecBuildInputs, ms(200));

        let h = host_accounting(1_000.0);
        assert_eq!(
            h.bound,
            Some(Bound::IdleStarved),
            "500 starved against 500 of real work is the boundary: {}",
            h.rationale
        );
        let t = h.threshold.expect("the boundary case must cite its line");
        assert!(
            (t.value - 50.0).abs() < f64::EPSILON,
            "the line is half of the accounted total, got {}",
            t.value
        );
        assert_eq!(
            t.comparison, "at or above",
            "equality is starved, so the emitted comparison must include it"
        );
        assert!(
            t.basis.contains("matching or outweighing"),
            "the basis must admit equality rather than claiming strict dominance: {}",
            t.basis
        );
    }

    /// Starvation that is merely the *largest* component still means the engine
    /// is underfed. The numbers below are a measured gemma-4-31B run: 48% of
    /// wall waiting for work against 16% device and 7% host, which is 67% of the
    /// accounted total and has to read as starved rather than `mixed`.
    #[test]
    fn starvation_that_outweighs_real_work_is_reported_as_starved() {
        let _guard = test_lock();
        record(Phase::SchedIdle, ms(478));
        record(Phase::ExecSample, ms(164));
        record(Phase::ExecBuildInputs, ms(70));

        let h = host_accounting(1000.0);
        let (bound, why) = (h.bound, h.rationale);
        assert_eq!(bound, Some(Bound::IdleStarved), "{why}");
        // Each share is checked against the label it belongs to: a bare "48%"
        // passes even if the device and host shares are dropped entirely.
        for share in [
            "67% of measured engine time",
            "23% device wait",
            "10% host work",
        ] {
            assert!(
                why.contains(share),
                "the rationale must cite all three shares, missing {share:?}: {why}"
            );
        }
    }

    /// A window mostly blocked on device completion.
    #[test]
    fn gpu_wait_dominating_the_window_classifies_as_gpu_bound() {
        let _guard = test_lock();
        record(Phase::ExecGpuWait, ms(800));
        record(Phase::ExecBuildInputs, ms(50));
        record(Phase::ExecSample, ms(50));

        let HostAccounting {
            phases,
            accounted_ms,
            bound,
            rationale: why,
            ..
        } = host_accounting(1000.0);
        assert_eq!(bound, Some(Bound::Gpu), "{why}");
        assert!(
            why.contains("94%"),
            "the rationale must cite the share: {why}"
        );
        assert!((accounted_ms - 900.0).abs() < 0.01, "got {accounted_ms} ms");
        assert_eq!(phases[0].phase, "exec.gpu_wait", "ranked by total time");
    }

    /// The overlap path blocks on a completion event inside `retire`. Which
    /// phase that time lands in decides the verdict, so the split is pinned
    /// here: the same 700 ms reads as GPU-bound under `exec.gpu_wait` and
    /// host-bound under `exec.retire`. Recording a device wait in the
    /// non-blocking phase inverts the conclusion an operator acts on.
    #[test]
    fn a_device_wait_billed_to_retire_inverts_the_verdict() {
        let as_wait = {
            let _guard = test_lock();
            record(Phase::ExecGpuWait, ms(700));
            record(Phase::ExecBuildInputs, ms(100));
            host_accounting(1000.0).bound
        };
        let as_retire = {
            let _guard = test_lock();
            record(Phase::ExecRetire, ms(700));
            record(Phase::ExecBuildInputs, ms(100));
            host_accounting(1000.0).bound
        };
        assert_eq!(as_wait, Some(Bound::Gpu));
        assert_eq!(as_retire, Some(Bound::Host));
        assert!(
            Phase::ExecGpuWait.is_blocking() && !Phase::ExecRetire.is_blocking(),
            "the split above only holds while these classifications do",
        );
    }

    /// Host work exceeding device wait is the one shape where a host-side change
    /// moves the decode metric.
    #[test]
    fn host_work_exceeding_device_wait_classifies_as_host_bound() {
        let _guard = test_lock();
        record(Phase::ExecGpuWait, ms(200));
        record(Phase::ExecBuildInputs, ms(400));
        record(Phase::ExecRetire, ms(300));

        let h = host_accounting(1000.0);
        let (bound, why) = (h.bound, h.rationale);
        assert_eq!(bound, Some(Bound::Host), "{why}");
    }

    /// On the main decode path the blocking D2H lives inside the sampler, so
    /// `exec.sample` is device wait however much it looks like host work.
    /// Counting it as removable would turn a device-bound engine into a
    /// host-bound one and send someone optimizing code that is merely waiting.
    #[test]
    fn sampler_time_counts_as_device_wait_not_removable_host_work() {
        let _guard = test_lock();
        record(Phase::ExecSample, ms(700));
        record(Phase::ExecBuildInputs, ms(100));

        let HostAccounting {
            phases,
            bound,
            rationale: why,
            ..
        } = host_accounting(1000.0);
        assert_eq!(
            bound,
            Some(Bound::Gpu),
            "the sampler's blocking D2H is device wait: {why}"
        );
        let sample = phases.iter().find(|p| p.phase == "exec.sample").unwrap();
        assert!(sample.blocking, "exec.sample must be marked blocking");
        let build = phases
            .iter()
            .find(|p| p.phase == "exec.build_inputs")
            .unwrap();
        assert!(!build.blocking, "exec.build_inputs is real host work");
    }

    /// An engine waiting for work is not a slow engine, and conflating the two
    /// sends someone optimizing a system that is merely underfed.
    #[test]
    fn waiting_for_work_classifies_as_idle_starved_not_gpu_bound() {
        let _guard = test_lock();
        record(Phase::SchedIdle, ms(700));
        record(Phase::ExecGpuWait, ms(250));
        record(Phase::ExecBuildInputs, ms(20));

        let h = host_accounting(1000.0);
        let (bound, why) = (h.bound, h.rationale);
        assert_eq!(
            bound,
            Some(Bound::IdleStarved),
            "starvation must win over the gpu_wait share: {why}"
        );
        assert!(why.contains("workload"), "{why}");
    }

    /// Scheduler and executor phases run on the one loop thread, so they sum
    /// into a single book — and the classifier must see the scheduler's park,
    /// which is the only phase that reports an underfed engine.
    #[test]
    fn scheduler_and_executor_phases_sum_into_one_book() {
        let _guard = test_lock();
        record(Phase::ExecGpuWait, ms(300));
        record(Phase::SchedConstruct, ms(100));
        record(Phase::SchedIdle, ms(500));

        let HostAccounting {
            accounted_ms,
            bound,
            rationale: why,
            ..
        } = host_accounting(1000.0);
        assert!((accounted_ms - 900.0).abs() < 0.01, "got {accounted_ms} ms");
        assert_eq!(
            bound,
            Some(Bound::IdleStarved),
            "the loop's park is starvation and must reach the verdict: {why}"
        );
    }

    /// Detail phases are reported but must not inflate the accounted total.
    #[test]
    fn detail_phases_are_reported_but_not_summed() {
        let _guard = test_lock();
        record(Phase::ExecBuildInputs, ms(100));
        record(Phase::ExecH2dTokens, ms(60));
        record(Phase::ExecH2dRowOffsets, ms(30));

        let HostAccounting {
            phases,
            accounted_ms,
            ..
        } = host_accounting(1000.0);
        assert!(
            (accounted_ms - 100.0).abs() < 0.01,
            "only the leaf counts, got {accounted_ms} ms"
        );
        assert_eq!(phases.len(), 3, "detail rows are still reported");
        assert!(phases.iter().any(|p| p.kind == "detail"));
    }

    /// The eager forward's device tail is the `exec.forward.gpu_wait` detail
    /// inside the blocking `exec.forward` leaf, so the sampler is left holding
    /// only its own work and `exec.sample` stops reading as device wait.
    #[test]
    fn the_eager_forward_gpu_tail_bills_to_forward_not_sample() {
        let _guard = test_lock();
        record(Phase::ExecForward, ms(90));
        record(Phase::ExecForwardGpuWait, ms(44));
        record(Phase::ExecSample, ms(1));

        let HostAccounting {
            phases,
            accounted_ms,
            ..
        } = host_accounting(1000.0);
        assert!(
            (accounted_ms - 91.0).abs() < 0.01,
            "the gpu_wait detail must not inflate the leaf total, got {accounted_ms} ms"
        );
        let wait = phases.iter().find(|p| p.phase == "exec.forward.gpu_wait");
        assert!(
            wait.is_some_and(|p| p.kind == "detail"),
            "the wait must be reported as its own detail row"
        );
        let sample = phases
            .iter()
            .find(|p| p.phase == "exec.sample")
            .expect("the sampler's own work is still a leaf");
        assert!(
            (sample.total_ms - 1.0).abs() < 0.01,
            "exec.sample must not carry the forward's GPU tail, got {} ms",
            sample.total_ms
        );
    }

    /// With nothing recorded the classifier must abstain rather than guess.
    #[test]
    fn no_phases_yields_unknown_with_a_stated_reason() {
        let _guard = test_lock();
        let HostAccounting {
            phases,
            accounted_ms,
            bound,
            rationale: why,
            ..
        } = host_accounting(1000.0);
        assert!(phases.is_empty());
        assert!(accounted_ms.abs() < f64::EPSILON);
        assert_eq!(bound, Some(Bound::Unknown));
        assert!(!why.is_empty(), "abstaining must come with a reason");
    }

    #[test]
    fn quantile_interpolates_within_the_crossing_bucket() {
        // 100 samples, all in (10, 20]: the median sits halfway across it.
        let h = hist(&[(10.0, 0), (20.0, 100)], 100, 1500.0);
        assert!(
            (h.quantile(0.5) - 15.0).abs() < 1e-9,
            "got {}",
            h.quantile(0.5)
        );
        assert!((h.mean() - 15.0).abs() < 1e-9);
    }

    #[test]
    fn quantile_of_empty_histogram_is_zero_not_nan() {
        let h = hist(&[(10.0, 0)], 0, 0.0);
        assert!((h.quantile(0.99) - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn quantile_beyond_last_finite_bucket_clamps() {
        // 10 samples land in `+Inf`; the tightest honest answer is the largest
        // finite bound rather than an invented larger number.
        let h = hist(&[(10.0, 5)], 10, 500.0);
        assert!((h.quantile(0.99) - 10.0).abs() < f64::EPSILON);
    }
}
