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
//! Device-side summary over the kernel records a capture already produces.
//!
//! The engine parses libkineto captures into per-batch kernel records. This
//! turns them into three bounded answers an automated reader can use, which the
//! multi-megabyte Chrome trace is not.
//!
//! # Busy time is a union, not a sum
//!
//! Kernels on different streams overlap. Summing their durations counts the
//! overlap twice and can exceed the window, so busy time is the union of
//! intervals per device. Devices are kept separate for the same reason a
//! per-rank number differs from an aggregate one: a kernel that is 12% of
//! aggregate GPU time across eight devices is 12% of *one* device's wall, and
//! only the per-device figure maps to latency.
//!
//! # Launch gaps
//!
//! Idle stretches between consecutive kernels on the same stream inside one
//! batch. They are the device-side shadow of host-bound dispatch, and they are
//! measured independently of the host phase timers — so the two agreeing raises
//! confidence in a host-bound verdict, and the two disagreeing lowers it.

use std::collections::BTreeMap;

use crate::{
    digest::schema::{DeviceBusy, GapPair, GpuCoverage, GpuProfile, KernelStat, LaunchGaps},
    kernel_export::{BatchGroup, KernelRecord},
};

/// Kernels retained in the digest, ranked by total time.
const TOP_KERNELS: usize = 20;

/// Gap pairs retained, ranked by total idle time.
const TOP_GAP_PAIRS: usize = 8;

/// Gaps shorter than this are launch latency, not a stall worth reporting.
const MIN_GAP_US: i64 = 5;

/// Above this mean/median ratio a kernel's average is describing its tail, not
/// its body.
const LAUNCH_BOUND_RATIO: f64 = 5.0;

/// Milder version of the same skew.
const BIMODAL_RATIO: f64 = 2.0;

static LAST: std::sync::Mutex<Option<GpuProfile>> = std::sync::Mutex::new(None);

fn last_cell() -> &'static std::sync::Mutex<Option<GpuProfile>> {
    crate::context::current().map_or(&LAST, |ctx| &ctx.last_gpu)
}

/// The most recent device summary, for the digest to embed.
#[must_use]
pub fn last() -> Option<GpuProfile> {
    last_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Store a summary computed from a finished capture.
pub(crate) fn record(groups: &[BatchGroup]) {
    let profile = summarize(groups);
    *last_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(profile);
}

/// Parse a libkineto Chrome-trace file and store its summary.
///
/// The offline path: a capture taken by any means — including by a harness that
/// never goes through gRPC — becomes readable in the digest.
///
/// # Errors
///
/// Returns an error if the file cannot be read or contains no batch-grouped
/// kernels.
pub fn ingest_trace_file(path: &std::path::Path) -> Result<GpuProfile, String> {
    let json = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let groups = crate::kernel_export::parse_and_group(&json)?;
    if groups.is_empty() {
        return Err(format!(
            "{}: no batch-grouped kernels; was the capture armed while batches ran?",
            path.display()
        ));
    }
    let profile = summarize(&groups);
    *last_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(profile.clone());
    Ok(profile)
}

#[allow(clippy::cast_precision_loss)] // Microsecond counts stay far inside f64.
fn us_to_ms(us: i64) -> f64 {
    us as f64 / 1000.0
}

/// An exact i128 µs sum clamped into the i64 the digest exports.
fn clamp_i64(us: i128) -> i64 {
    i64::try_from(us).unwrap_or(i64::MAX)
}

#[allow(clippy::cast_precision_loss)] // µs sums sit far inside f64.
fn i128_to_ms(us: i128) -> f64 {
    us as f64 / 1000.0
}

/// Keep the `keep` most expensive entries, ranked by exact i128 total with
/// the entry name breaking ties ascending. More entries than that can
/// overflow i64 and their clamped exports tie, so the ranking uses the exact
/// totals and the clamp applies only to the retained entries.
fn keep_top_by_exact_total<T>(mut entries: Vec<(i128, String, T)>, keep: usize) -> Vec<T> {
    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    entries.truncate(keep);
    entries.into_iter().map(|(_, _, entry)| entry).collect()
}

fn pct(part: f64, whole: f64) -> f64 {
    if whole > 0.0 {
        part / whole * 100.0
    } else {
        0.0
    }
}

/// Total length of the union of `intervals`, which may overlap. Unit-agnostic.
pub(crate) fn union_len(intervals: &mut [(i64, i64)]) -> i64 {
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_unstable();
    let mut total = 0;
    let (mut cur_start, mut cur_end) = intervals[0];
    for &(start, end) in &intervals[1..] {
        if start > cur_end {
            total += cur_end - cur_start;
            cur_start = start;
            cur_end = end;
        } else {
            cur_end = cur_end.max(end);
        }
    }
    total + (cur_end - cur_start)
}

/// Microsecond offsets of a kernel, relative to the capture's own epoch.
fn interval(k: &KernelRecord, epoch: std::time::SystemTime) -> (i64, i64) {
    let to_us = |t: std::time::SystemTime| -> i64 {
        t.duration_since(epoch)
            .map_or(0, |d| i64::try_from(d.as_micros()).unwrap_or(i64::MAX))
    };
    (to_us(k.start), to_us(k.end))
}

/// Strip a kernel's template and argument noise down to an op name, so
/// instantiations of the same kernel aggregate together.
fn op_of(name: &str) -> String {
    let head = name.split(['<', '(']).next().unwrap_or(name).trim();
    head.rsplit("::").next().unwrap_or(head).to_string()
}

fn median(sorted: &[i64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mid = sorted.len() / 2;
    #[allow(clippy::cast_precision_loss)]
    if sorted.len().is_multiple_of(2) {
        f64::midpoint(sorted[mid - 1] as f64, sorted[mid] as f64)
    } else {
        sorted[mid] as f64
    }
}

/// Classify a kernel's duration spread.
///
/// A mean far above the median means the average is describing a tail of
/// barrier stalls and scheduler jitter, not the kernel's body. Reporting only
/// the mean there sends someone optimizing a body that already finishes fast,
/// so the class travels with the numbers.
fn variance_class(durations: &[i64], mean: f64, med: f64) -> &'static str {
    if durations.len() < 4 || med <= 0.0 {
        return "unknown";
    }
    #[allow(clippy::cast_precision_loss)]
    let variance = durations
        .iter()
        .map(|&d| {
            let delta = d as f64 - mean;
            delta * delta
        })
        .sum::<f64>()
        / durations.len() as f64;
    let stddev = variance.sqrt();
    let ratio = mean / med;

    if ratio > LAUNCH_BOUND_RATIO && stddev >= mean {
        "launch_bound"
    } else if ratio > BIMODAL_RATIO {
        "bimodal"
    } else {
        "stable"
    }
}

/// Idle stretches between consecutive kernels on one stream inside one batch.
fn launch_gaps(groups: &[BatchGroup], epoch: std::time::SystemTime, window_ms: f64) -> LaunchGaps {
    let mut total_us = 0i128;
    let mut all: Vec<i64> = Vec::new();
    let mut pairs: BTreeMap<(String, String), (u64, i128)> = BTreeMap::new();

    for group in groups {
        let mut by_stream: BTreeMap<i64, Vec<&KernelRecord>> = BTreeMap::new();
        for k in &group.kernels {
            by_stream.entry(k.stream.unwrap_or(-1)).or_default().push(k);
        }
        for kernels in by_stream.values_mut() {
            kernels.sort_by_key(|k| interval(k, epoch).0);
            for pair in kernels.windows(2) {
                let (_, prev_end) = interval(pair[0], epoch);
                let (next_start, _) = interval(pair[1], epoch);
                let gap = next_start - prev_end;
                if gap < MIN_GAP_US {
                    continue;
                }
                // Gaps from overlapping streams accumulate without a window
                // bound, so the sums stay exact in i128 and clamp at export.
                total_us += i128::from(gap);
                all.push(gap);
                let key = (op_of(&pair[0].name), op_of(&pair[1].name));
                let entry = pairs.entry(key).or_insert((0, 0));
                entry.0 += 1;
                entry.1 += i128::from(gap);
            }
        }
    }

    all.sort_unstable();
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let p99_us = if all.is_empty() {
        0.0
    } else {
        let idx = ((all.len() as f64 * 0.99) as usize).min(all.len() - 1);
        all[idx] as f64
    };

    let entries: Vec<(i128, String, GapPair)> = pairs
        .into_iter()
        .map(|((after, before), (count, gap_us))| {
            (
                gap_us,
                after.clone(),
                GapPair {
                    after,
                    before,
                    count,
                    total_ms: us_to_ms(clamp_i64(gap_us)),
                },
            )
        })
        .collect();
    let top = keep_top_by_exact_total(entries, TOP_GAP_PAIRS);

    LaunchGaps {
        total_ms: us_to_ms(clamp_i64(total_us)),
        pct_of_window: pct(i128_to_ms(total_us), window_ms),
        p99_us,
        top_between: top,
    }
}

/// Reduce parsed batch groups to the bounded device summary the digest carries.
#[allow(clippy::too_many_lines)] // One cohesive reduction over a single input.
fn summarize(groups: &[BatchGroup]) -> GpuProfile {
    let epoch = groups
        .iter()
        .flat_map(|g| g.kernels.iter())
        .map(|k| k.start)
        .min()
        .unwrap_or(std::time::UNIX_EPOCH);

    let mut per_device: BTreeMap<i64, Vec<(i64, i64)>> = BTreeMap::new();
    let mut per_op: BTreeMap<String, Vec<&KernelRecord>> = BTreeMap::new();
    let mut window_end = 0i64;
    let mut kernel_count = 0u64;

    for group in groups {
        for k in &group.kernels {
            let (start, end) = interval(k, epoch);
            window_end = window_end.max(end);
            kernel_count += 1;
            per_device
                .entry(k.device.unwrap_or(0))
                .or_default()
                .push((start, end));
            per_op.entry(op_of(&k.name)).or_default().push(k);
        }
    }

    let window_ms = us_to_ms(window_end);
    let devices = per_device.len();

    let mut busy: Vec<DeviceBusy> = per_device
        .into_iter()
        .map(|(device, mut intervals)| {
            let busy_us = union_len(&mut intervals);
            DeviceBusy {
                device,
                busy_ms: us_to_ms(busy_us),
                busy_pct: pct(us_to_ms(busy_us), window_ms),
            }
        })
        .collect();
    busy.sort_by_key(|d| d.device);

    // Per-device, never summed across devices: the aggregate would exceed the
    // window and would not correspond to any latency a request experiences.
    let busiest_pct = busy.iter().map(|d| d.busy_pct).fold(0.0_f64, f64::max);

    let total_kernel_ms: f64 = per_op
        .values()
        .flat_map(|ks| ks.iter())
        .map(|k| us_to_ms(k.dur_us))
        .sum();

    let entries: Vec<(i128, String, KernelStat)> = per_op
        .into_iter()
        .map(|(op, kernels)| {
            let mut durs: Vec<i64> = kernels.iter().map(|k| k.dur_us).collect();
            durs.sort_unstable();
            // Untrusted durations are only individually representable, so the
            // sum stays exact in i128; the exported i64 clamps while derived
            // statistics divide the exact sum, so saturation cannot shrink
            // the mean or the kernel-time share.
            let total_exact: i128 = durs.iter().copied().map(i128::from).sum();
            #[allow(clippy::cast_precision_loss)] // µs sums sit far inside f64
            let mean_us = total_exact as f64 / durs.len() as f64;
            let median_us = median(&durs);
            let stat = KernelStat {
                op: op.clone(),
                count: durs.len() as u64,
                total_ms: us_to_ms(clamp_i64(total_exact)),
                pct_kernel_time: pct(i128_to_ms(total_exact), total_kernel_ms),
                mean_us,
                median_us,
                #[allow(clippy::cast_precision_loss)]
                max_us: durs.last().copied().unwrap_or(0) as f64,
                variance_class: variance_class(&durs, mean_us, median_us).to_string(),
                occupancy_pct: kernels.iter().find_map(|k| k.occupancy_pct),
                grid: kernels.first().and_then(|k| k.grid.clone()),
                block: kernels.first().and_then(|k| k.block.clone()),
                sol_pct: None,
                stall_top: None,
            };
            (total_exact, op, stat)
        })
        .collect();
    let dropped = entries.len().saturating_sub(TOP_KERNELS);
    let kernels_top = keep_top_by_exact_total(entries, TOP_KERNELS);

    let gaps = launch_gaps(groups, epoch, window_ms);

    GpuProfile {
        coverage: GpuCoverage {
            captured_batches: groups.len() as u64,
            kernels: kernel_count,
            devices,
            window_ms,
            method: "libkineto capture; percentages are against the captured window, not the \
                     process lifetime"
                .to_string(),
        },
        busy,
        busiest_device_pct: busiest_pct,
        kernels_top,
        kernels_below_threshold: dropped,
        launch_gaps: gaps,
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, UNIX_EPOCH};

    use super::*;

    fn kernel(name: &str, start_us: u64, dur_us: i64, stream: i64, device: i64) -> KernelRecord {
        KernelRecord {
            name: name.to_string(),
            kind: "kernel",
            start: UNIX_EPOCH + Duration::from_micros(start_us),
            end: UNIX_EPOCH + Duration::from_micros(start_us + dur_us.unsigned_abs()),
            dur_us,
            launch_to_start_ns: None,
            grid: None,
            block: None,
            stream: Some(stream),
            device: Some(device),
            registers: None,
            occupancy_pct: None,
            shared_mem: None,
        }
    }

    fn group(id: u64, kernels: Vec<KernelRecord>) -> BatchGroup {
        BatchGroup {
            batch_id: id,
            kind: Some("decode".to_string()),
            kernels,
        }
    }

    /// The whole point of a union: concurrent streams must not double-count.
    #[test]
    fn busy_time_is_the_union_of_overlapping_streams_not_their_sum() {
        // Two 100us kernels overlapping by 50us on one device: busy is 150us,
        // not the 200us a naive sum would report.
        let g = group(
            1,
            vec![kernel("a", 0, 100, 7, 0), kernel("b", 50, 100, 8, 0)],
        );
        let p = summarize(&[g]);
        assert_eq!(p.busy.len(), 1);
        assert!(
            (p.busy[0].busy_ms - 0.150).abs() < 1e-9,
            "expected 150us union, got {} ms",
            p.busy[0].busy_ms
        );
        assert!((p.coverage.window_ms - 0.150).abs() < 1e-9);
        assert!((p.busy[0].busy_pct - 100.0).abs() < 0.01);
    }

    /// Devices are reported separately; an aggregate across them would exceed
    /// the window and match no request's latency.
    #[test]
    fn devices_are_kept_separate_rather_than_aggregated() {
        let g = group(1, vec![kernel("a", 0, 100, 7, 0), kernel("b", 0, 40, 7, 1)]);
        let p = summarize(&[g]);
        assert_eq!(p.busy.len(), 2);
        assert_eq!(p.coverage.devices, 2);
        assert!(
            (p.busy[0].busy_pct - 100.0).abs() < 0.01,
            "device 0 saturated"
        );
        assert!((p.busy[1].busy_pct - 40.0).abs() < 0.01, "device 1 at 40%");
        assert!(
            (p.busiest_device_pct - 100.0).abs() < 0.01,
            "the headline is the busiest device, not a sum"
        );
    }

    /// Gaps are per stream and inside a batch: a stream running back to back
    /// while another idles must not report the other's idleness as its own.
    #[test]
    fn launch_gaps_are_measured_per_stream() {
        let g = group(
            1,
            vec![
                kernel("norm", 0, 10, 7, 0),
                // 90us idle on stream 7 before the next kernel.
                kernel("matmul", 100, 10, 7, 0),
                // Stream 8 runs back to back across the same span.
                kernel("other", 0, 55, 8, 0),
                kernel("other", 55, 55, 8, 0),
            ],
        );
        let p = summarize(&[g]);
        assert!(
            (p.launch_gaps.total_ms - 0.090).abs() < 1e-9,
            "only stream 7's 90us gap counts, got {} ms",
            p.launch_gaps.total_ms
        );
        let top = &p.launch_gaps.top_between[0];
        assert_eq!(top.after, "norm");
        assert_eq!(top.before, "matmul");
    }

    /// A kernel whose mean is far above its median is launch-bound: the body
    /// finishes fast and the average is describing barrier-stall tails.
    #[test]
    fn a_skewed_kernel_is_labelled_launch_bound_and_keeps_its_median() {
        let mut kernels: Vec<KernelRecord> = (0..20)
            .map(|i| kernel("skewed", i * 1000, 10, 7, 0))
            .collect();
        kernels.push(kernel("skewed", 30_000, 20_000, 7, 0));
        let p = summarize(&[group(1, kernels)]);

        let k = p.kernels_top.iter().find(|k| k.op == "skewed").unwrap();
        assert_eq!(k.variance_class, "launch_bound");
        assert!(
            k.median_us <= 12.0,
            "the median must report the body ({}us)",
            k.median_us
        );
        assert!(
            k.mean_us > k.median_us * 5.0,
            "the mean is describing the tail"
        );
    }

    #[test]
    fn a_steady_kernel_is_stable_and_template_instantiations_aggregate() {
        let kernels: Vec<KernelRecord> = (0..20)
            .map(|i| kernel("ns::gemm<float, 128>(args)", i * 100, 50, 7, 0))
            .collect();
        let p = summarize(&[group(1, kernels)]);
        let k = &p.kernels_top[0];
        assert_eq!(k.op, "gemm", "template args and namespace are stripped");
        assert_eq!(k.count, 20);
        assert_eq!(k.variance_class, "stable");
    }

    #[test]
    fn an_empty_capture_summarizes_without_dividing_by_zero() {
        let p = summarize(&[]);
        assert_eq!(p.coverage.kernels, 0);
        assert!(p.busy.is_empty());
        assert!((p.busiest_device_pct - 0.0).abs() < f64::EPSILON);
        assert!((p.launch_gaps.pct_of_window - 0.0).abs() < f64::EPSILON);
    }
}
