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
//! The adaptive verify-width timing sweep's bookkeeping: the cost records a
//! sweep keeps per minted graph, the cache length a timing replay runs at,
//! and the policy that decides whether a replay is needed at all.
//!
//! The registry's executor owns the runtime side of a timing — claiming rows
//! and running the replay — while these pure helpers hold the rules every
//! route must agree on. The Config values they need arrive as explicit
//! parameters so a caller without a Config can supply its own.

use std::collections::{BTreeMap, VecDeque};

use tracing::{info, warn};

use crate::{DeviceEventToken, RuntimeBridge, traits::CapturedVerifyCost};

/// One live-timed captured step, as the executor hands the scheduler: the
/// width the step's plan verified, the rows it ran at, whether a captured
/// graph served it, and the device seconds between the bracket's two
/// events.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepTiming {
    /// The verify budget width the graph computes (the plan's k), not
    /// the carried drafts width.
    pub width: usize,
    /// The step's widest-replica rows as the graph ran them, padded where
    /// the route pads; the controller keys the sample to the covering rung.
    pub rows: usize,
    /// Whether a captured graph served the step.
    pub captured: bool,
    /// The device seconds the bracket's window measured.
    pub seconds: f64,
}

/// The live cost feed: timed events, the brackets steps closed, and the pair
/// a poll resolved. One thread owns the step and the retire, so no lock.
pub struct StepTimingFeed {
    /// Whether the boot armed the feed: unarmed, no events are created.
    armed: bool,
    /// The adaptive floor in widest-replica rows; a timing below it is never read.
    floor: usize,
    /// The timed events, created once at arm and recycled per pair.
    pool: Vec<DeviceEventToken>,
    /// The verify launches counted since the arm.
    launches: u64,
    /// The narrow-capable steps counted since the arm.
    eligible_steps: usize,
    /// The start event a bracket recorded, awaiting its end.
    open_start: Option<DeviceEventToken>,
    /// The brackets steps closed, in close order, awaiting a poll; bounded
    /// by `PENDING_PAIRS`.
    pending: VecDeque<TimingPair>,
    /// The pair a poll resolved, awaiting the result that carries it.
    resolved: Option<TimingPair>,
}

/// The pending queue's bound: the overlap routes' launch-before-retire
/// window of 2 plus one pair a poll found not ready and kept.
const PENDING_PAIRS: usize = 3;

/// The events the arm creates: a pair per pending slot, the resolved slot
/// and the open bracket.
const TIMED_EVENTS: usize = 2 * (PENDING_PAIRS + 2);

/// Among narrow-capable steps, one in this many is timed: a sample every
/// few dozen milliseconds without paying an event per step.
const TIMED_STEP_STRIDE: usize = 8;

/// One bracket's two events and the step it timed, with the launch's
/// answer to whether a captured graph served it.
struct TimingPair {
    start: DeviceEventToken,
    end: DeviceEventToken,
    /// The feed's launch count when the pair closed.
    launch: u64,
    width: usize,
    rows: usize,
    captured: bool,
}

impl Default for StepTimingFeed {
    fn default() -> Self {
        Self::new()
    }
}

impl StepTimingFeed {
    /// An unarmed feed: no events, no fields written.
    #[must_use]
    pub fn new() -> Self {
        Self {
            armed: false,
            floor: 0,
            pool: Vec::new(),
            launches: 0,
            eligible_steps: 0,
            open_start: None,
            pending: VecDeque::new(),
            resolved: None,
        }
    }

    /// Arms the feed: creates the timed events once, so no step creates or
    /// destroys one, and times steps at or above `floor` widest-replica rows.
    /// The feed is optional, so a refused event leaves it unarmed with one
    /// warning instead of failing the boot.
    pub fn arm(&mut self, rt: &mut dyn RuntimeBridge, floor: usize) {
        self.pool.clear();
        for _ in 0..TIMED_EVENTS {
            let Some(event) = rt.event_create_timed() else {
                warn!("the live verify cost feed is off: the device refused a timed event");
                self.pool.clear();
                self.armed = false;
                return;
            };
            self.pool.push(event);
        }
        self.armed = true;
        self.floor = floor;
    }

    /// Whether the boot armed the feed; an unarmed step skips every row scan
    /// and event call.
    #[must_use]
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Counts a verify launch at `rows` widest-replica rows and claims the
    /// stride's sample slot: one narrow-capable step in `TIMED_STEP_STRIDE`
    /// returns true, so a step below the floor or between samples makes no
    /// event call. Callers gate it on `is_armed`.
    pub fn take_sample(&mut self, rows: usize) -> bool {
        debug_assert!(self.armed, "callers gate the sample on is_armed");
        self.launches += 1;
        if rows < self.floor {
            return false;
        }
        let sampled = self.eligible_steps.is_multiple_of(TIMED_STEP_STRIDE);
        self.eligible_steps += 1;
        sampled
    }

    /// Polls a synchronous step before its close, never blocking: the
    /// previous step's readback drained the stream, so every pending pair
    /// has finished. Callers gate it, and `observe`, on `is_armed`.
    pub fn poll(&mut self, rt: &mut dyn RuntimeBridge) {
        debug_assert!(self.armed, "callers gate the poll on is_armed");
        self.poll_closed_by(rt, self.launches);
    }

    /// Polls at an overlap retire, never blocking whichever event call
    /// would wait: it reads only a pair closed two or more launches back,
    /// whose end event the step this retire synced follows on the stream.
    /// The retired step's own pair and the one launched behind it wait for
    /// a later retire.
    pub fn poll_at_retire(&mut self, rt: &mut dyn RuntimeBridge) {
        debug_assert!(self.armed, "callers gate the poll on is_armed");
        self.poll_closed_by(rt, self.launches.saturating_sub(2));
    }

    /// Moves the front pending pair to the resolved slot when a launch at
    /// or before `last` closed it and both its events fired; any other pair
    /// stays for a later poll, and a resolved pair no `observe` consumed
    /// keeps the front waiting.
    fn poll_closed_by(&mut self, rt: &mut dyn RuntimeBridge, last: u64) {
        if self.resolved.is_some() {
            return;
        }
        let ready = match self.pending.front() {
            Some(pair) if pair.launch <= last => {
                rt.event_is_ready(&pair.start) && rt.event_is_ready(&pair.end)
            }
            _ => return,
        };
        if ready {
            self.resolved = self.pending.pop_front();
        }
    }

    /// Records a pooled start event immediately before the step's device
    /// work; an empty pool records nothing.
    pub fn open(&mut self, rt: &mut dyn RuntimeBridge) {
        if let Some(previous) = self.open_start.take() {
            self.pool.push(previous);
        }
        let Some(start) = self.pool.pop() else {
            return;
        };
        rt.event_record(&start);
        self.open_start = Some(start);
    }

    /// Records the end event after the device work, with the verify
    /// budget width the graph computes (the plan's k), not the carried
    /// drafts width, and the launch's answer to whether a captured graph
    /// served the step. The overflow rule: a close onto a full queue
    /// recycles the oldest pair; the newer pair takes its place.
    pub fn close(&mut self, rt: &mut dyn RuntimeBridge, width: usize, rows: usize, captured: bool) {
        let Some(start) = self.open_start.take() else {
            return;
        };
        let Some(end) = self.pool.pop() else {
            self.pool.push(start);
            return;
        };
        rt.event_record(&end);
        if self.pending.len() >= PENDING_PAIRS
            && let Some(oldest) = self.pending.pop_front()
        {
            self.recycle(oldest);
        }
        self.pending.push_back(TimingPair {
            start,
            end,
            launch: self.launches,
            width,
            rows,
            captured,
        });
    }

    /// Drops the open bracket without a pair, returning its start event to
    /// the pool: a replay that brackets itself and then misses timed no
    /// device work, so its pair would price an empty window.
    pub fn drop_open(&mut self) {
        if let Some(start) = self.open_start.take() {
            self.pool.push(start);
        }
    }

    /// Uncounts a failed launch and returns its open start event to the
    /// pool without closing a pair, so the start cannot pair with a later
    /// close. A sampled step that fails returns its stride slot; an
    /// unsampled one never took one.
    pub fn abandon(&mut self, sampled: bool) {
        self.launches = self.launches.saturating_sub(1);
        if let Some(start) = self.open_start.take() {
            self.pool.push(start);
        }
        if sampled {
            self.eligible_steps = self.eligible_steps.saturating_sub(1);
        }
    }

    /// The resolved observation; `None` when no pair waits or the elapsed
    /// query answers nothing. The pair's events return to the pool.
    pub fn observe(&mut self, rt: &mut dyn RuntimeBridge) -> Option<StepTiming> {
        debug_assert!(self.armed, "callers gate the observe on is_armed");
        let pair = self.resolved.take()?;
        let timing = rt
            .event_elapsed_ms(&pair.start, &pair.end)
            .map(|ms| StepTiming {
                width: pair.width,
                rows: pair.rows,
                captured: pair.captured,
                seconds: ms / 1000.0,
            });
        self.recycle(pair);
        timing
    }

    /// Returns a dropped pair's events to the pool for the next bracket.
    fn recycle(&mut self, pair: TimingPair) {
        self.pool.push(pair.start);
        self.pool.push(pair.end);
    }

    /// The events the feed holds, wherever they sit.
    #[cfg(test)]
    fn held_events(&self) -> usize {
        self.pool.len()
            + usize::from(self.open_start.is_some())
            + 2 * (self.pending.len() + usize::from(self.resolved.is_some()))
    }
}

/// The timed replays behind every captured cost's median. The first replay
/// pays one-time setup, so the median excludes it.
pub const COST_REPLAYS: usize = 3;

/// One warmup call of `measure` — its seconds pay one-time setup and never
/// enter the median — then `COST_REPLAYS` timed ones, whose median returns.
/// A refusal at any point stops the asking and returns `None`.
#[must_use]
pub fn replay_median<F>(mut measure: F) -> Option<f64>
where
    F: FnMut() -> Option<f64>,
{
    measure()?;
    let mut times = [0.0; COST_REPLAYS];
    for time in &mut times {
        *time = measure()?;
    }
    times.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(times[COST_REPLAYS / 2])
}

/// A step time the choice can price: a zero, negative or non-finite time
/// would rate a width as free or infinite, so it reads as untimed.
#[must_use]
pub fn usable_step_time(step_time_s: Option<f64>) -> Option<f64> {
    step_time_s.filter(|time| time.is_finite() && *time > 0.0)
}

/// Records one minted graph's cost, one entry per (width, rows): a timed
/// value replaces an untimed one or one timed at a shorter length, so the
/// entry holds the cost length clamped to the longest capture at that key.
pub fn record_captured_width(
    costs: &mut Vec<CapturedVerifyCost>,
    width: usize,
    rows: usize,
    cache_length: usize,
    step_time_s: Option<f64>,
) {
    let step_time_s = usable_step_time(step_time_s);
    match costs
        .iter_mut()
        .find(|cost| cost.width == width && cost.rows == rows)
    {
        Some(cost) => {
            if step_time_s.is_some()
                && (cost.step_time_s.is_none() || cache_length > cost.cache_length)
            {
                cost.cache_length = cache_length;
                cost.step_time_s = step_time_s;
            }
        }
        None => costs.push(CapturedVerifyCost {
            width,
            rows,
            cache_length,
            step_time_s,
        }),
    }
}

/// Logs the captured-cost table, one line per (width, rows) entry with its
/// cost length and seconds, in the stable format the campaign's sweep
/// raw-median determinism check greps.
pub fn log_captured_verify_costs(costs: &[CapturedVerifyCost]) {
    info!("adaptive verify cost table");
    for cost in costs {
        if let Some(step_time_s) = cost.step_time_s {
            info!(
                width = cost.width,
                rows = cost.rows,
                cost_length = cost.cache_length,
                step_time_s,
                "adaptive verify cost entry"
            );
        } else {
            info!(
                width = cost.width,
                rows = cost.rows,
                cost_length = cost.cache_length,
                step_time_s = "untimed",
                "adaptive verify cost entry"
            );
        }
    }
}

/// Warns for each timed entry whose replay ran below the context length the
/// knobs clamp the requested cost context to: its captured graph holds less
/// cache, so the entry prices a shorter context than the workload's. A
/// request the engine's own limits shorten is no shortfall.
pub fn warn_short_cost_lengths(
    costs: &[CapturedVerifyCost],
    cost_context_length: usize,
    max_seq_len: usize,
    plan_max_seq_len: usize,
    timing_reserve: usize,
) {
    let expected = cost_length(
        true,
        cost_context_length,
        max_seq_len,
        plan_max_seq_len,
        timing_reserve,
        usize::MAX,
    );
    for cost in costs
        .iter()
        .filter(|cost| cost.step_time_s.is_some() && cost.cache_length < expected)
    {
        warn!(
            width = cost.width,
            rows = cost.rows,
            cost_length = cost.cache_length,
            expected,
            "adaptive verify cost entry timed below the cost context length"
        );
    }
}

/// Warns for each row count whose timed entries sit at different cache
/// lengths: costs at different lengths are not comparable.
pub fn warn_mixed_cost_lengths(costs: &[CapturedVerifyCost]) {
    let mut lengths = BTreeMap::<usize, (usize, usize)>::new();
    for cost in costs.iter().filter(|cost| cost.step_time_s.is_some()) {
        let (low, high) = lengths
            .entry(cost.rows)
            .or_insert((cost.cache_length, cost.cache_length));
        *low = (*low).min(cost.cache_length);
        *high = (*high).max(cost.cache_length);
    }
    for (rows, (low, high)) in lengths {
        if low != high {
            warn!(
                rows,
                shortest = low,
                longest = high,
                "adaptive verify costs at this row count were timed at different cache lengths"
            );
        }
    }
}

/// Whether any entry carries a timed cost: with none, no controller has a
/// boot cost to compare a live sample against.
#[must_use]
pub fn has_timed_cost(costs: &[CapturedVerifyCost]) -> bool {
    costs.iter().any(|cost| cost.step_time_s.is_some())
}

/// A timed window between two device events, the basis the live feed's
/// bracket reads. A bridge without timed events falls back to host wall
/// time over the same span.
pub struct EventWindow {
    events: Option<(DeviceEventToken, DeviceEventToken)>,
    started: std::time::Instant,
    host_seconds: Option<f64>,
}

impl EventWindow {
    /// Records the start event.
    pub fn begin(rt: &mut dyn RuntimeBridge) -> Self {
        let events = rt.event_create_timed().zip(rt.event_create_timed());
        let started = std::time::Instant::now();
        if let Some((start, _)) = &events {
            rt.event_record(start);
        }
        Self {
            events,
            started,
            host_seconds: None,
        }
    }

    /// Records the end event; work enqueued after it stays outside the window.
    pub fn end(&mut self, rt: &mut dyn RuntimeBridge) {
        if let Some((_, end)) = &self.events {
            rt.event_record(end);
        } else {
            // Host time reads the device only after the stream drains.
            rt.synchronize_devices();
            self.host_seconds = Some(self.started.elapsed().as_secs_f64());
        }
    }

    /// Syncs the devices, as the boot sweeps do per replay, and reads the
    /// window's seconds. A window with events never falls back to host time,
    /// which would price the enqueue rather than the device work.
    pub fn seconds(self, rt: &mut dyn RuntimeBridge) -> Option<f64> {
        rt.synchronize_devices();
        match self.events {
            Some((start, end)) => rt.event_elapsed_ms(&start, &end).map(|ms| ms / 1000.0),
            None => self.host_seconds,
        }
    }
}

/// Times `run` between two timed device events, then syncs the devices.
/// `run` returns `None` for a refused replay, which still syncs so its
/// staged writes cannot land in the next window.
pub fn time_by_events<F>(rt: &mut dyn RuntimeBridge, run: F) -> Option<f64>
where
    F: FnOnce(&mut dyn RuntimeBridge) -> Option<()>,
{
    let mut window = EventWindow::begin(rt);
    let ran = run(rt);
    window.end(rt);
    let seconds = window.seconds(rt);
    ran?;
    seconds
}

/// Timing must leave room for every write while staying in the captured run.
#[must_use]
pub fn cost_length(
    adaptive: bool,
    cost_context_length: usize,
    max_seq_len: usize,
    plan_max_seq_len: usize,
    timing_reserve: usize,
    capture_length: usize,
) -> usize {
    if adaptive {
        let limit = max_seq_len.min(plan_max_seq_len);
        cost_context_length
            .min(capture_length)
            .min(limit.saturating_sub(1 + timing_reserve))
    } else {
        capture_length
    }
}

/// One captured run at a row count: the cache-length span `[run_start,
/// bound]` that one verify width's capture serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidthRun {
    /// The verify budget width the capture keys.
    pub width: usize,
    /// The shortest cache length the capture serves.
    pub run_start: usize,
    /// The longest cache length the capture serves.
    pub bound: usize,
}

/// The length every width at a row count times at, and the widths it excludes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SharedCostLength {
    /// The longest length at or below the clamp that every width's runs cover.
    pub length: Option<usize>,
    /// Widths with no captured run at or below the clamp.
    pub uncovered: Vec<usize>,
}

/// The one cache length every width at a row count is timed at: the longest
/// length at or below the clamp that a captured run of every width covers.
///
/// Costs measured at different lengths are not comparable, so the choice
/// needs one length per row count. A width whose runs stop short lowers the
/// length; a width with no run at or below the clamp leaves no length to
/// share and is named in [`SharedCostLength::uncovered`], so the caller can
/// report it instead of letting each target fail the gate quietly.
#[must_use]
pub fn shared_cost_length(
    adaptive: bool,
    cost_context_length: usize,
    max_seq_len: usize,
    plan_max_seq_len: usize,
    timing_reserve: usize,
    runs: impl IntoIterator<Item = WidthRun>,
) -> SharedCostLength {
    let runs: Vec<WidthRun> = runs.into_iter().collect();
    let Some(widest) = runs.iter().map(|run| run.bound).max() else {
        return SharedCostLength::default();
    };
    let clamp = cost_length(
        adaptive,
        cost_context_length,
        max_seq_len,
        plan_max_seq_len,
        timing_reserve,
        widest,
    );

    let mut spans_by_width = BTreeMap::<usize, Vec<(usize, usize)>>::new();
    for run in &runs {
        if run.run_start <= run.bound {
            spans_by_width
                .entry(run.width)
                .or_default()
                .push((run.run_start, run.bound));
        }
    }
    let uncovered: Vec<usize> = spans_by_width
        .iter()
        .filter(|(_, spans)| !spans.iter().any(|&(start, _)| start <= clamp))
        .map(|(&width, _)| width)
        .collect();
    if !uncovered.is_empty() {
        return SharedCostLength {
            length: None,
            uncovered,
        };
    }

    // A common length is the right end of one width's run, so those ends and
    // the clamp are the only lengths that can be the longest.
    let mut candidates: Vec<usize> = runs.iter().map(|run| run.bound.min(clamp)).collect();
    candidates.push(clamp);
    candidates.sort_unstable_by(|a, b| b.cmp(a));
    candidates.dedup();
    let length = candidates.into_iter().find(|&length| {
        spans_by_width.values().all(|spans| {
            spans
                .iter()
                .any(|&(start, bound)| start <= length && length <= bound)
        })
    });
    SharedCostLength {
        length,
        uncovered: Vec::new(),
    }
}

/// The replay policy: whether the timing sweep replays a key at all. A width
/// is skipped when adaptive widths are off, when the capture's rows sit
/// below the adaptive floor (below the floor the scheduler always runs the
/// widest width, so a timing there is never read), or when an already-captured
/// cost covers the (width, rows) key at a cache length long enough for the
/// run.
#[must_use]
pub fn replay_needed(
    adaptive: bool,
    floor: usize,
    costs: &[CapturedVerifyCost],
    width: usize,
    rows: usize,
    cache_length: usize,
) -> bool {
    adaptive
        && rows >= floor
        && !costs.iter().any(|cost| {
            (cost.width, cost.rows) == (width, rows)
                && cost.step_time_s.is_some()
                && cost.cache_length >= cache_length
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zero, negative or NaN boot time never becomes a price.
    #[test]
    fn a_non_positive_or_nan_boot_time_is_not_recorded() {
        let mut costs = Vec::new();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            record_captured_width(&mut costs, 3, 4, 64, Some(bad));
        }
        assert!(
            costs.iter().all(|cost| cost.step_time_s.is_none()),
            "{costs:?}"
        );
        record_captured_width(&mut costs, 3, 4, 64, Some(0.002));
        assert_eq!(costs[0].step_time_s, Some(0.002));
    }

    /// The median excludes the warmup and is not the mean: 100 then 3, 1, 10
    /// gives 3, not 4.67.
    #[test]
    fn the_median_excludes_the_warmup_and_is_not_the_mean() {
        let mut calls = 0;
        let median = replay_median(|| {
            calls += 1;
            match calls {
                1 => Some(100.0),
                2 => Some(3.0),
                3 => Some(1.0),
                _ => Some(10.0),
            }
        })
        .expect("four calls time");
        assert_eq!(median, 3.0, "the median of 3, 1, 10");
        assert_eq!(calls, 4, "one warmup and three timed replays");
    }

    /// The shared length is the longest every width covers, clamped like one
    /// replay: the shortest of their widest runs sets the ceiling.
    #[test]
    fn the_shared_cost_length_is_the_longest_length_every_width_covers() {
        let runs = [
            WidthRun {
                width: 3,
                run_start: 0,
                bound: 96,
            },
            WidthRun {
                width: 5,
                run_start: 0,
                bound: 80,
            },
            WidthRun {
                width: 7,
                run_start: 0,
                bound: 64,
            },
        ];
        assert_eq!(
            shared_cost_length(true, 8192, 1024, 1024, 10, runs),
            SharedCostLength {
                length: Some(64),
                uncovered: Vec::new(),
            },
            "the widest capture the widths share"
        );
        assert_eq!(
            shared_cost_length(true, 50, 1024, 1024, 10, runs).length,
            Some(50),
            "the cost context caps the shared length"
        );
        assert_eq!(
            shared_cost_length(true, 8192, 1024, 1024, 10, std::iter::empty()),
            SharedCostLength::default(),
            "no capture, no shared length"
        );
    }

    /// A width whose captures stop short of the clamp pulls the shared
    /// length down, so no width is timed at a length its runs do not cover.
    #[test]
    fn a_width_that_leaves_the_top_uncovered_lowers_the_shared_length() {
        // Width 3's count-4 run stops at 1520; widths 7 and 5 reach the clamp.
        let runs = [
            WidthRun {
                width: 7,
                run_start: 1009,
                bound: 1524,
            },
            WidthRun {
                width: 5,
                run_start: 1011,
                bound: 1524,
            },
            WidthRun {
                width: 3,
                run_start: 1013,
                bound: 1520,
            },
        ];
        let shared = shared_cost_length(true, 1524, 1 << 20, 1 << 20, 1, runs);
        assert_eq!(shared.length, Some(1520), "the longest covered length");
        assert!(
            shared.uncovered.is_empty(),
            "every width covers the chosen length"
        );
    }

    /// A width with no run at or below the clamp is named, not dropped.
    #[test]
    fn a_width_with_no_run_below_the_clamp_is_reported_uncovered() {
        let runs = [
            WidthRun {
                width: 7,
                run_start: 0,
                bound: 1524,
            },
            WidthRun {
                width: 3,
                run_start: 1525,
                bound: 1600,
            },
        ];
        let shared = shared_cost_length(true, 1524, 1 << 20, 1 << 20, 1, runs);
        assert_eq!(shared.length, None, "no length every width covers");
        assert_eq!(shared.uncovered, vec![3], "the width with no covering run");
    }

    /// A refusal at any point stops the asking and returns `None`.
    #[test]
    fn a_refusal_stops_the_asking() {
        let mut calls = 0;
        let timed = replay_median(|| {
            calls += 1;
            (calls < 3).then_some(1.0)
        });
        assert!(timed.is_none(), "the third call's refusal ends the entry");
        assert_eq!(calls, 3, "no call runs past the refusal");
    }

    use crate::test_util::FakeBridge;

    /// A feed armed with one pending pair, closed as `captured`.
    fn feed_with_pending_pair(captured: bool, rt: &mut FakeBridge) -> StepTimingFeed {
        let mut feed = StepTimingFeed::new();
        feed.arm(rt, 1);
        feed.open(rt);
        feed.close(rt, 3, 2, captured);
        feed
    }

    /// The pair lifecycle: a poll resolves the pair, the observation carries
    /// the close's captured answer, and a second observe finds nothing.
    #[test]
    fn the_pair_lifecycle_observes_one_pair_once() {
        let mut rt = FakeBridge::new();
        let mut feed = feed_with_pending_pair(true, &mut rt);
        assert!(feed.observe(&mut rt).is_none(), "no pair resolved yet");
        feed.poll(&mut rt);
        rt.set_next_event_elapsed_ms(4.0);
        let timing = feed.observe(&mut rt).expect("the pair resolved");
        assert_eq!((timing.width, timing.rows), (3, 2));
        assert!(timing.captured, "the close's captured answer");
        assert!((timing.seconds - 0.004).abs() < 1e-9);
        assert!(
            feed.observe(&mut rt).is_none(),
            "a consumed pair leaves nothing for a second observe"
        );
    }

    /// A poll never overwrites an unconsumed resolved pair: the newer pair
    /// waits in the queue behind it instead, so a stashed retire cannot
    /// lose a sample and the queued pair observes at the next poll.
    #[test]
    fn a_poll_keeps_an_unconsumed_resolved_pair_and_the_queue_behind_it() {
        let mut rt = FakeBridge::new();
        let mut feed = feed_with_pending_pair(true, &mut rt);
        feed.poll(&mut rt);
        // A second bracket closes while the first pair sits resolved.
        feed.open(&mut rt);
        feed.close(&mut rt, 3, 4, true);
        feed.poll(&mut rt);
        rt.set_next_event_elapsed_ms(2.0);
        let timing = feed.observe(&mut rt).expect("the first pair survived");
        assert_eq!((timing.width, timing.rows), (3, 2), "the first pair's");
        // The queued pair was kept, not dropped: the next poll resolves it.
        feed.poll(&mut rt);
        rt.set_next_event_elapsed_ms(2.0);
        let timing = feed.observe(&mut rt).expect("the queued pair survived");
        assert_eq!((timing.width, timing.rows), (3, 4), "the second pair's");
    }

    /// A pair whose events have not fired waits at the front of the queue,
    /// never drops: the next poll retries it and the sample is observed.
    #[test]
    fn a_not_ready_pair_waits_for_the_next_poll() {
        let mut rt = FakeBridge::new();
        let mut feed = feed_with_pending_pair(true, &mut rt);
        rt.set_events_not_ready();
        feed.poll(&mut rt);
        assert!(
            feed.observe(&mut rt).is_none(),
            "a not-ready pair resolves nothing"
        );
        rt.set_events_ready();
        feed.poll(&mut rt);
        rt.set_next_event_elapsed_ms(4.0);
        let timing = feed.observe(&mut rt).expect("the kept pair resolves");
        assert_eq!((timing.width, timing.rows), (3, 2), "the kept pair's");
    }

    /// The overflow rule: a close onto a full queue (the window of 2 plus
    /// one kept pair) drops the oldest pair as abandoned, and the newer
    /// pairs still observe in close order.
    #[test]
    fn a_close_onto_a_full_queue_drops_the_oldest_pair_as_abandoned() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        for width in [3, 4, 5] {
            feed.open(&mut rt);
            feed.close(&mut rt, width, 2, true);
        }
        // The queue holds the window of 2 plus one kept pair; this close
        // drops the width-3 pair.
        feed.open(&mut rt);
        feed.close(&mut rt, 6, 2, true);
        for width in [4, 5, 6] {
            feed.poll(&mut rt);
            rt.set_next_event_elapsed_ms(1.0);
            let timing = feed.observe(&mut rt).expect("a queued pair observes");
            assert_eq!(timing.width, width, "the pairs observe in close order");
        }
        feed.poll(&mut rt);
        assert!(
            feed.observe(&mut rt).is_none(),
            "the abandoned pair is gone, not retried"
        );
    }

    /// An elapsed query that answers None drops the sample: the feed never
    /// blocks and never publishes a fabricated time.
    #[test]
    fn an_unanswerable_elapsed_drops_the_sample() {
        let mut rt = FakeBridge::new();
        rt.fail_event_elapsed_ms();
        let mut feed = feed_with_pending_pair(true, &mut rt);
        feed.poll(&mut rt);
        assert!(feed.observe(&mut rt).is_none(), "the sample drops");
        assert!(
            feed.observe(&mut rt).is_none(),
            "the dropped pair is gone, not retried"
        );
    }

    /// A no-op abandon would leak the open start into the next close:
    /// with no second bracket to overwrite the start, the close must
    /// find nothing to pair.
    #[test]
    fn an_abandoned_bracket_leaves_no_start_for_a_later_close() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        feed.open(&mut rt);
        feed.abandon(true);
        feed.close(&mut rt, 3, 2, true);
        feed.poll(&mut rt);
        rt.set_next_event_elapsed_ms(4.0);
        assert!(
            feed.observe(&mut rt).is_none(),
            "the abandoned bracket's start must not pair with a later close"
        );
    }

    /// A dropped bracket closes no pair: its start event returns to the
    /// pool, so the stride's next sample finds it and no dropped pair
    /// waits in the queue.
    #[test]
    fn a_dropped_bracket_returns_its_start_without_a_pair() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        assert!(feed.take_sample(2), "the stride's first step");
        feed.open(&mut rt);
        feed.drop_open();
        assert_eq!(feed.held_events(), TIMED_EVENTS, "no event left the pool");
        assert_eq!(
            rt.recorded_event_ids().len(),
            1,
            "only the start recorded; the drop records no end"
        );
        feed.poll(&mut rt);
        assert!(feed.observe(&mut rt).is_none(), "the drop queued no pair");
        // The dropped step consumed its stride slot, so the next sample is
        // a full stride away; the pool serves it without creating an event.
        for _ in 1..TIMED_STEP_STRIDE {
            assert!(!feed.take_sample(2), "between samples");
        }
        assert!(feed.take_sample(2), "the stride's next step");
        feed.open(&mut rt);
        feed.close(&mut rt, 3, 2, true);
        assert_eq!(
            rt.created_timed_event_ids().len(),
            TIMED_EVENTS,
            "the recycled start served the next bracket"
        );
    }

    /// A sampled step whose bracket already closed (the replay brackets
    /// itself, so a failed launch finds no open start) still returns its
    /// stride slot: the next eligible step samples on schedule.
    #[test]
    fn an_abandon_after_a_closed_bracket_returns_the_stride_slot() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        assert!(feed.take_sample(2), "the stride's first step");
        feed.open(&mut rt);
        feed.close(&mut rt, 3, 2, true);
        feed.abandon(true);
        // The refund returned the slot, so the very next step samples.
        assert!(
            feed.take_sample(2),
            "the failed step's refund kept the stride"
        );
    }

    /// An unsampled launch that fails returns no stride slot: it never
    /// took one, so the stride does not shift.
    #[test]
    fn an_unsampled_abandon_keeps_the_stride_slot() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        assert!(feed.take_sample(2), "the stride's first step");
        for _ in 1..TIMED_STEP_STRIDE {
            assert!(!feed.take_sample(2), "between samples");
        }
        feed.abandon(false);
        assert!(
            feed.take_sample(2),
            "the failed unsampled step kept the stride"
        );
    }

    /// One overlap launch through the feed at `rows`, as the executors
    /// bracket it: the stride decides, and a sampled step records a pair.
    /// Returns the pair's event ids when one was recorded.
    fn launch(feed: &mut StepTimingFeed, rt: &mut FakeBridge, rows: usize) -> Option<[usize; 2]> {
        if !feed.take_sample(rows) {
            return None;
        }
        feed.open(rt);
        feed.close(rt, 3, rows, true);
        let ids = rt.recorded_event_ids();
        Some([ids[ids.len() - 2], ids[ids.len() - 1]])
    }

    /// A step below the adaptive floor cannot narrow, so it records,
    /// queries and creates nothing after the arm's pool.
    #[test]
    fn a_step_below_the_floor_makes_no_event_call() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 4);
        for _ in 0..2 * TIMED_STEP_STRIDE {
            assert!(launch(&mut feed, &mut rt, 3).is_none(), "below the floor");
            feed.poll_at_retire(&mut rt);
            feed.poll(&mut rt);
            assert!(feed.observe(&mut rt).is_none());
        }
        assert_eq!(
            rt.created_timed_event_ids().len(),
            TIMED_EVENTS,
            "the arm's pool only"
        );
        assert!(rt.recorded_event_ids().is_empty(), "no event recorded");
        assert!(rt.queried_event_ids().is_empty(), "no event queried");
    }

    /// The arm creates the pool once; every later step reuses it, so no
    /// step creates an event or drops (destroys) one, sampled or not, and
    /// one eligible step per stride is timed.
    #[test]
    fn the_arm_pool_serves_every_step_without_create_or_destroy() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        let mut timings = 0;
        launch(&mut feed, &mut rt, 2).expect("the stride's first step");
        for _ in 0..4 * TIMED_STEP_STRIDE {
            launch(&mut feed, &mut rt, 2);
            feed.poll_at_retire(&mut rt);
            rt.set_next_event_elapsed_ms(1.0);
            timings += usize::from(feed.observe(&mut rt).is_some());
            assert_eq!(feed.held_events(), TIMED_EVENTS, "no event dropped");
        }
        assert_eq!(
            rt.created_timed_event_ids().len(),
            TIMED_EVENTS,
            "created once, at arm"
        );
        assert_eq!(timings, 4, "one timing per stride of eligible steps");
    }

    /// The overlap retire never queries the pair its own step closed, nor
    /// the one launched behind it: a sampled step's pair is read at the
    /// next step's retire, and a drained step's pair waits, unqueried.
    #[test]
    fn an_overlap_retire_reads_only_pairs_older_than_its_step() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        // launch(1), launch(2), retire(1): step 1's own pair is unread.
        let first = launch(&mut feed, &mut rt, 2).expect("the stride's first step");
        assert!(launch(&mut feed, &mut rt, 2).is_none(), "between samples");
        feed.poll_at_retire(&mut rt);
        assert!(
            feed.observe(&mut rt).is_none(),
            "step 1's retire reads nothing"
        );
        assert!(
            !rt.queried_event_ids().iter().any(|id| first.contains(id)),
            "the retired step's own pair is never queried"
        );
        // launch(3), retire(2): step 2's sync follows pair 1, so it reads.
        assert!(launch(&mut feed, &mut rt, 2).is_none());
        feed.poll_at_retire(&mut rt);
        rt.set_next_event_elapsed_ms(2.0);
        let timing = feed
            .observe(&mut rt)
            .expect("a later retire reads the sample");
        assert_eq!((timing.width, timing.rows), (3, 2));
        assert_eq!(
            rt.queried_event_ids(),
            first,
            "only the older pair was queried"
        );

        // A drained step: launch then retire with nothing behind it.
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        feed.arm(&mut rt, 1);
        launch(&mut feed, &mut rt, 2).expect("sampled");
        feed.poll_at_retire(&mut rt);
        assert!(feed.observe(&mut rt).is_none(), "the drained pair waits");
        assert!(rt.queried_event_ids().is_empty(), "and is never queried");
    }

    /// The armed check is a plain accessor the executors test before any
    /// row scan, so an unarmed feed reads false and an armed one true.
    #[test]
    fn the_feed_reports_whether_the_boot_armed_it() {
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        assert!(!feed.is_armed(), "a new feed is unarmed");
        rt.fail_timed_event_create();
        let logs = crate::test_logs::captured_logs(tracing::Level::WARN, || {
            feed.arm(&mut rt, 1);
        });
        assert!(!feed.is_armed());
        assert_eq!(feed.held_events(), 0, "no event kept");
        assert_eq!(
            logs.matches("the device refused a timed event").count(),
            1,
            "one warning: {logs}"
        );

        let mut rt = FakeBridge::new();
        feed.arm(&mut rt, 1);
        assert!(feed.is_armed());
    }

    /// A flag-off step does no feed work: the feed asserts when a disarmed
    /// one is polled or observed, so every executor call site that skips
    /// the armed check fails its flag-off tests.
    #[cfg(debug_assertions)]
    #[test]
    fn a_disarmed_feed_is_never_polled_or_observed() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let mut rt = FakeBridge::new();
        let mut feed = StepTimingFeed::new();
        let calls: [fn(&mut StepTimingFeed, &mut FakeBridge); 3] = [
            |feed, rt| feed.poll(rt),
            |feed, rt| feed.poll_at_retire(rt),
            |feed, rt| {
                let _ = feed.observe(rt);
            },
        ];
        for call in calls {
            let refused = catch_unwind(AssertUnwindSafe(|| call(&mut feed, &mut rt)));
            assert!(refused.is_err(), "a disarmed feed refuses the call");
        }
        assert!(rt.queried_event_ids().is_empty(), "no event was queried");
        feed.arm(&mut rt, 1);
        feed.poll(&mut rt);
        assert!(feed.observe(&mut rt).is_none(), "an armed feed answers");
    }

    fn timed_cost(width: usize, rows: usize, cache_length: usize) -> CapturedVerifyCost {
        CapturedVerifyCost {
            width,
            rows,
            cache_length,
            step_time_s: Some(1.0),
        }
    }

    /// An entry clamped by the engine's own limits is no shortfall: a
    /// request of 8192 at a max length of 512 expects 512 less the reserve.
    #[test]
    fn a_legitimate_clamp_does_not_warn_but_a_short_entry_does() {
        let costs = [timed_cost(3, 2, 497), timed_cost(5, 2, 256)];
        let logs = crate::test_logs::captured_logs(tracing::Level::WARN, || {
            warn_short_cost_lengths(&costs, 8192, 512, 512, 14);
        });
        assert_eq!(
            logs.matches("timed below the cost context length").count(),
            1,
            "only the entry under the clamped length warns: {logs}"
        );
        assert!(logs.contains("width=5"), "{logs}");
    }

    /// A feed arms only when boot timed an entry.
    #[test]
    fn a_table_without_a_timed_entry_has_no_timed_cost() {
        let untimed = CapturedVerifyCost {
            step_time_s: None,
            ..timed_cost(3, 2, 256)
        };
        assert!(!has_timed_cost(&[untimed]));
        assert!(has_timed_cost(&[untimed, timed_cost(5, 2, 256)]));
    }

    /// The boot window reads the same device events the live feed reads; a
    /// bridge without timed events falls back to host time, and a refused run
    /// still syncs and yields no time.
    #[test]
    fn the_boot_window_is_timed_by_device_events() {
        let mut rt = FakeBridge::new();
        rt.set_next_event_elapsed_ms(12.0);
        let seconds = time_by_events(&mut rt, |_| Some(()));
        assert_eq!(seconds, Some(0.012));
        assert_eq!(rt.recorded_event_ids().len(), 2, "a start and an end");
        rt.fail_event_elapsed_ms();
        assert_eq!(time_by_events(&mut rt, |_| Some(())), None);

        let mut rt = FakeBridge::new();
        rt.fail_timed_event_create();
        assert!(
            time_by_events(&mut rt, |_| Some(())).is_some_and(|s| s >= 0.0),
            "no timed events falls back to host time"
        );
        assert_eq!(
            rt.synchronize_devices_calls(),
            2,
            "the host window drains before timing"
        );
        assert!(time_by_events(&mut rt, |_| None).is_none(), "a refusal");
    }
}
