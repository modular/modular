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
//! The coordinator's admission state that other threads read.
//!
//! The active-seat cap (`--pp-active-seats`) bounds the requests that load,
//! compute or mint their export at once. A published export a decoder has not
//! read yet keeps its compiled seat and its pages, but does no work, so it
//! does not count: requests above the cap wait in the coordinator's queue
//! without KV pages instead of holding pages behind a full ticket window.
//!
//! The backlog behind the cap is kept in atomics, so reading it never waits on
//! the coordinator loop. Each counter is changed only through a guard
//! ([`ActiveSeat`], [`QueueSlot`]) that undoes its own contribution when
//! dropped, wherever the request ends.
//!
//! With a load-delay budget (`--pp-max-load-delay-ms`) the same counters
//! predict when an arriving request would start: the work ahead of it over the
//! saturated drain rate, plus the slowdown from sharing the ticket window with
//! the requests already active. Work is uncached prompt tokens plus a fixed
//! per-request overhead (`--pp-request-overhead-tokens`).

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{CapacitySnapshot, PrefillRefusal, PrefillRefusalReason};
use tokio::sync::OwnedSemaphorePermit;

/// How far under the budget a predicted delay is already refused, for what the
/// prediction misses.
pub(super) const LOAD_DELAY_MARGIN: Duration = Duration::from_millis(500);
/// The shortest retry hint an over-budget refusal carries.
const OVER_BUDGET_RETRY_MIN: Duration = Duration::from_secs(1);

/// The shortest and longest retry hint a refusal carries; a router caps and
/// jitters it again.
const RETRY_MIN: Duration = Duration::from_millis(100);
const RETRY_MAX: Duration = Duration::from_secs(30);
/// The hint before the drain rate has an estimate.
const RETRY_UNKNOWN: Duration = Duration::from_secs(1);

/// Counters the coordinator loop owns and any thread may read.
pub(super) struct Gauges {
    cap: u64,
    /// Tickets in flight at once (`--window`).
    window: u64,
    /// `--pp-max-load-delay-ms`, when set.
    budget: Option<Duration>,
    /// A request's fixed cost in prompt-token equivalents
    /// (`--pp-request-overhead-tokens`).
    overhead: u64,
    active: AtomicU64,
    /// Work the active requests have left.
    active_work: AtomicU64,
    queued: AtomicU64,
    queued_tokens: AtomicU64,
    queued_uncached: AtomicU64,
    /// Whole prompt tokens per busy second; 0 before the first estimate.
    drain_tps: AtomicU64,
    /// `--pp-nominal-drain-tps`, in work per second.
    nominal: Option<u64>,
    /// The work per second predictions price at: the saturated estimate,
    /// floored by the nominal rate; 0 while neither exists.
    pricing: AtomicU64,
}

impl Gauges {
    pub(super) fn new(
        cap: usize,
        window: usize,
        budget: Option<Duration>,
        overhead: u64,
        nominal: Option<u64>,
    ) -> Arc<Self> {
        Arc::new(Self {
            cap: cap as u64,
            window: window as u64,
            budget,
            overhead,
            nominal,
            pricing: AtomicU64::new(nominal.unwrap_or(0)),
            active: AtomicU64::new(0),
            active_work: AtomicU64::new(0),
            queued: AtomicU64::new(0),
            queued_tokens: AtomicU64::new(0),
            queued_uncached: AtomicU64::new(0),
            drain_tps: AtomicU64::new(0),
        })
    }

    /// A request's fixed cost, in prompt-token equivalents.
    pub(super) fn overhead(&self) -> u64 {
        self.overhead
    }

    /// A request's work: its uncached prompt tokens plus the per-request
    /// overhead.
    pub(super) fn request_work(&self, uncached: u64) -> u64 {
        uncached.saturating_add(self.overhead)
    }

    /// The work a seated request has left once `cached` of its `prompt`
    /// tokens are resident or computed: none once the prompt is.
    pub(super) fn remaining_work(&self, prompt: usize, cached: usize) -> u64 {
        if cached >= prompt {
            0
        } else {
            self.request_work((prompt - cached) as u64)
        }
    }

    /// Work the active requests have left.
    pub(super) fn active_work(&self) -> u64 {
        self.active_work.load(Ordering::Acquire)
    }

    /// Work ahead of a request arriving now: every queued request's, and what
    /// the active ones have left.
    pub(super) fn work_ahead(&self) -> u64 {
        let queued = self.queued.load(Ordering::Acquire);
        self.queued_uncached
            .load(Ordering::Acquire)
            .saturating_add(queued.saturating_mul(self.overhead))
            .saturating_add(self.active_work())
    }

    /// The load delay of a request with `own` work behind `ahead`: the work
    /// ahead over the saturated drain rate, plus its own work once for every
    /// request it shares the ticket window with. `None` before a saturated
    /// estimate or a nominal rate exists.
    pub(super) fn predict_load_delay(&self, ahead: u64, own: u64) -> Option<Duration> {
        let drain = self.pricing.load(Ordering::Acquire);
        if drain == 0 {
            return None;
        }
        let sharing = self
            .window
            .min(self.active.load(Ordering::Acquire) + 1)
            .saturating_sub(1);
        let work = ahead.saturating_add(own.saturating_mul(sharing));
        #[allow(clippy::cast_precision_loss, reason = "a delay estimate")]
        let secs = work as f64 / drain as f64;
        Some(Duration::try_from_secs_f64(secs).unwrap_or(Duration::MAX))
    }

    /// The retry hint for a request predicted to start `predicted` after arrival,
    /// when that is past the budget less its margin: the excess over the
    /// budget, at least a second and at most the budget. `None` within it, or
    /// without a budget.
    pub(super) fn over_budget(&self, predicted: Duration) -> Option<Duration> {
        let budget = self.budget?;
        (predicted > budget.saturating_sub(LOAD_DELAY_MARGIN)).then(|| {
            predicted
                .saturating_sub(budget)
                .max(OVER_BUDGET_RETRY_MIN)
                .min(budget)
        })
    }

    /// A refusal for `reason`, with what the coordinator holds now.
    pub(super) fn refusal(
        &self,
        reason: PrefillRefusalReason,
        retry_after: Duration,
    ) -> PrefillRefusal {
        PrefillRefusal {
            reason,
            retry_after,
            capacity: self.snapshot(),
        }
    }

    /// Whether the cap leaves room for another active request.
    pub(super) fn below_cap(&self) -> bool {
        self.active.load(Ordering::Acquire) < self.cap
    }

    /// Publishes the drain rates the loop measured: prompt tokens per busy
    /// second, and the saturated estimate predictions price at (floored by
    /// the nominal rate).
    pub(super) fn set_drain(&self, tokens: f64, saturated: Option<f64>) {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative rates far below 2^64"
        )]
        let (tokens, saturated) = (tokens.round() as u64, saturated.map(|r| r.round() as u64));
        self.drain_tps.store(tokens, Ordering::Release);
        let pricing = match (saturated, self.nominal) {
            (Some(rate), Some(nominal)) => rate.max(nominal),
            (rate, nominal) => rate.or(nominal).unwrap_or(0),
        };
        self.pricing.store(pricing, Ordering::Release);
    }

    /// Every counter, read one at a time. The queue is read before the active
    /// count: a seated request leaves the queue only after it counts as
    /// active, so a request seated meanwhile is counted at least once.
    pub(super) fn snapshot(&self) -> CapacitySnapshot {
        let queued = self.queued.load(Ordering::Acquire);
        let queued_tokens = self.queued_tokens.load(Ordering::Acquire);
        let queued_uncached = self.queued_uncached.load(Ordering::Acquire);
        CapacitySnapshot {
            active: self.active.load(Ordering::Acquire),
            cap: self.cap,
            queued,
            queued_tokens,
            queued_uncached,
            drain_tps: self.drain_tps.load(Ordering::Acquire),
        }
    }
}

/// How long until `capacity`'s queue has drained: its uncached tokens over
/// the drain rate, clamped, or a fixed guess before the rate is known.
pub(super) fn retry_after(capacity: &CapacitySnapshot) -> Duration {
    if capacity.drain_tps == 0 {
        return RETRY_UNKNOWN;
    }
    Duration::from_millis(capacity.queued_uncached.saturating_mul(1000) / capacity.drain_tps)
        .clamp(RETRY_MIN, RETRY_MAX)
}

/// A seated request's place under the active-seat cap, and the work it has
/// left, from its admission until its export is held for a decoder or it
/// retires. Dropping it returns the submission permit that counted the
/// request against the cap.
pub(super) struct ActiveSeat {
    _permit: Option<OwnedSemaphorePermit>,
    gauges: Arc<Gauges>,
    work: u64,
}

impl ActiveSeat {
    /// The seat of a request with `cached` of its `prompt` tokens resident.
    pub(super) fn new(
        permit: Option<OwnedSemaphorePermit>,
        gauges: &Arc<Gauges>,
        prompt: usize,
        cached: usize,
    ) -> Self {
        let work = gauges.remaining_work(prompt, cached);
        gauges.active.fetch_add(1, Ordering::AcqRel);
        gauges.active_work.fetch_add(work, Ordering::AcqRel);
        Self {
            _permit: permit,
            gauges: gauges.clone(),
            work,
        }
    }

    /// Revises the work the request has left, now that `cached` of its
    /// `prompt` tokens are resident or computed.
    pub(super) fn set_remaining(&mut self, prompt: usize, cached: usize) {
        let work = self.gauges.remaining_work(prompt, cached);
        if work > self.work {
            self.gauges
                .active_work
                .fetch_add(work - self.work, Ordering::AcqRel);
        } else {
            self.gauges
                .active_work
                .fetch_sub(self.work - work, Ordering::AcqRel);
        }
        self.work = work;
    }
}

impl Drop for ActiveSeat {
    fn drop(&mut self) {
        self.gauges.active.fetch_sub(1, Ordering::AcqRel);
        self.gauges
            .active_work
            .fetch_sub(self.work, Ordering::AcqRel);
    }
}

/// A request's share of the queue gauges, from its submission until it is
/// seated or dropped. Its uncached estimate starts at the whole prompt.
pub(super) struct QueueSlot {
    gauges: Arc<Gauges>,
    tokens: u64,
    uncached: u64,
}

impl QueueSlot {
    pub(super) fn new(gauges: &Arc<Gauges>, tokens: usize) -> Self {
        let tokens = tokens as u64;
        gauges.queued.fetch_add(1, Ordering::AcqRel);
        gauges.queued_tokens.fetch_add(tokens, Ordering::AcqRel);
        gauges.queued_uncached.fetch_add(tokens, Ordering::AcqRel);
        Self {
            gauges: gauges.clone(),
            tokens,
            uncached: tokens,
        }
    }

    /// The request's uncached tokens, as last estimated.
    pub(super) fn uncached(&self) -> u64 {
        self.uncached
    }

    /// Revises the request's uncached tokens as its prefix hit is estimated,
    /// then known.
    pub(super) fn set_uncached(&mut self, uncached: u64) {
        let uncached = uncached.min(self.tokens);
        if uncached > self.uncached {
            self.gauges
                .queued_uncached
                .fetch_add(uncached - self.uncached, Ordering::AcqRel);
        } else {
            self.gauges
                .queued_uncached
                .fetch_sub(self.uncached - uncached, Ordering::AcqRel);
        }
        self.uncached = uncached;
    }
}

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.gauges.queued.fetch_sub(1, Ordering::AcqRel);
        self.gauges
            .queued_tokens
            .fetch_sub(self.tokens, Ordering::AcqRel);
        self.gauges
            .queued_uncached
            .fetch_sub(self.uncached, Ordering::AcqRel);
    }
}

/// The share of device-only uncached tokens still uncached once the stages
/// answer a dKV lookup: a token-weighted exponential average over answers. A
/// lookup in flight is priced at this expected share, not at the device-only
/// upper bound, which counts every page dKV holds as work ahead.
#[derive(Default)]
pub(super) struct LookupMissShare {
    /// Decayed sums of the answered lookups' device-only and joint uncached
    /// tokens.
    device: f64,
    joint: f64,
}

impl LookupMissShare {
    /// What each sum keeps per answer: a half-life of about 44 answers.
    const KEEP: f64 = 1.0 - 1.0 / 64.0;

    /// Counts an answered lookup that left `joint` of `device` tokens
    /// uncached. One that found nothing leaves them all, so an outage walks
    /// the share back toward 1.
    pub(super) fn observe(&mut self, device: u64, joint: u64) {
        #[allow(clippy::cast_precision_loss, reason = "token counts")]
        let (device, joint) = (device as f64, joint.min(device) as f64);
        self.device = self.device * Self::KEEP + device;
        self.joint = self.joint * Self::KEEP + joint;
    }

    /// The uncached tokens to expect of a request with `device` of them by
    /// the device alone: all of them until a lookup has answered.
    pub(super) fn expected(&self, device: u64) -> u64 {
        if self.device <= 0.0 {
            return device;
        }
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a share of a token count"
        )]
        let expected = (device as f64 * (self.joint / self.device)).round() as u64;
        expected.min(device)
    }
}

/// Prompt tokens computed per second the pipeline was busy (had a ticket in
/// flight), an exponential moving average over the windows between
/// [`DrainMeter::tick`]s. Per busy second, not per wall second: at light load
/// the pipeline idles between requests, and a wall-second rate would read
/// that as low capacity. A window that committed nothing keeps the last
/// estimate: an idle pipeline has not slowed down.
pub(super) struct DrainMeter {
    since: Instant,
    /// Busy time in the window, and the start of the busy stretch under way.
    busy: Duration,
    busy_from: Option<Instant>,
    tokens: u64,
    rate: Option<f64>,
}

impl DrainMeter {
    /// The average's time constant.
    const TAU: Duration = Duration::from_secs(10);
    /// The least of a window counted as busy, so a chunk whose ticket ran
    /// mostly in the previous window does not read as a burst of capacity.
    const MIN_BUSY_SHARE: f64 = 0.25;

    pub(super) fn new(now: Instant) -> Self {
        Self {
            since: now,
            busy: Duration::ZERO,
            busy_from: None,
            tokens: 0,
            rate: None,
        }
    }

    /// Records whether the pipeline has a ticket in flight from `now` on.
    pub(super) fn set_busy(&mut self, now: Instant, busy: bool) {
        match (self.busy_from, busy) {
            (None, true) => self.busy_from = Some(now),
            (Some(from), false) => {
                self.busy += now.saturating_duration_since(from);
                self.busy_from = None;
            }
            _ => {}
        }
    }

    /// Counts what a committed chunk computed.
    pub(super) fn add(&mut self, tokens: u64) {
        self.tokens += tokens;
    }

    /// Folds the window since the last tick into the average and returns it;
    /// 0 before the first window with work.
    pub(super) fn tick(&mut self, now: Instant) -> f64 {
        // A stretch still under way counts up to now, and on into the next window.
        if let Some(from) = self.busy_from {
            self.busy += now.saturating_duration_since(from);
            self.busy_from = Some(now);
        }
        let window = now.saturating_duration_since(self.since).as_secs_f64();
        let busy = std::mem::take(&mut self.busy).as_secs_f64();
        self.since = now;
        let tokens = std::mem::take(&mut self.tokens);
        if tokens > 0 && window > 0.0 {
            #[allow(clippy::cast_precision_loss, reason = "a token count")]
            let sample = tokens as f64 / busy.max(Self::MIN_BUSY_SHARE * window);
            let weight = 1.0 - (-window / Self::TAU.as_secs_f64()).exp();
            self.rate = Some(
                self.rate
                    .map_or(sample, |rate| rate + (sample - rate) * weight),
            );
        }
        self.rate.unwrap_or(0.0)
    }
}

/// Work per second while the ticket window is full: the pipeline's capacity.
/// A partly full window does not fill the stages, so a rate measured there
/// reads well under what a backlog drains at, and would overstate a large
/// request's delay at ordinary load. A sample closes once a second of
/// saturated time with committed work has accrued, and samples average with a
/// 10 s time constant. Between them the estimate holds, decaying with a
/// six-hour half-life toward the busy-second rate, below which it never goes:
/// a capacity seen once outlasts hours of light load, but not a day.
pub(super) struct SaturatedDrain {
    /// Start of the saturated stretch under way.
    from: Option<Instant>,
    /// Saturated time and the work committed in it, toward the next sample.
    time: Duration,
    work: u64,
    rate: Option<f64>,
    /// When `rate` was last sampled or decayed.
    at: Instant,
}

impl SaturatedDrain {
    const SAMPLE: Duration = Duration::from_secs(1);
    const TAU: Duration = Duration::from_secs(10);
    const HALF_LIFE: Duration = Duration::from_hours(6);

    pub(super) fn new(now: Instant) -> Self {
        Self {
            from: None,
            time: Duration::ZERO,
            work: 0,
            rate: None,
            at: now,
        }
    }

    /// Records whether the ticket window is full from `now` on.
    pub(super) fn set_saturated(&mut self, now: Instant, saturated: bool) {
        match (self.from, saturated) {
            (None, true) => self.from = Some(now),
            (Some(from), false) => {
                self.time += now.saturating_duration_since(from);
                self.from = None;
            }
            _ => {}
        }
    }

    /// Counts work a committed chunk computed, when the window was full while
    /// it ran.
    pub(super) fn add(&mut self, work: u64) {
        if self.from.is_some() {
            self.work += work;
        }
    }

    /// Closes a sample when a second of saturated time with work has
    /// accrued, else decays the estimate toward `floor` (the busy-second
    /// rate). `None` before the first sample.
    pub(super) fn tick(&mut self, now: Instant, floor: f64) -> Option<f64> {
        if let Some(from) = self.from {
            self.time += now.saturating_duration_since(from);
            self.from = Some(now);
        }
        let elapsed = now.saturating_duration_since(self.at).as_secs_f64();
        self.at = now;
        if self.time >= Self::SAMPLE && self.work > 0 {
            let time = std::mem::take(&mut self.time).as_secs_f64();
            #[allow(clippy::cast_precision_loss, reason = "a work count")]
            let sample = std::mem::take(&mut self.work) as f64 / time;
            let weight = 1.0 - (-time / Self::TAU.as_secs_f64()).exp();
            self.rate = Some(
                self.rate
                    .map_or(sample, |rate| rate + (sample - rate) * weight),
            );
        } else if let Some(rate) = self.rate.filter(|&rate| rate > floor) {
            let keep = 0.5_f64.powf(elapsed / Self::HALF_LIFE.as_secs_f64());
            self.rate = Some(floor + (rate - floor) * keep);
        }
        self.rate = self.rate.map(|rate| rate.max(floor));
        self.rate
    }
}

/// The coordinator's drain meters: prompt tokens and work per busy second, and
/// work per saturated second.
pub(super) struct Drains {
    tokens: DrainMeter,
    work: DrainMeter,
    saturated: SaturatedDrain,
}

impl Drains {
    pub(super) fn new(now: Instant) -> Self {
        Self {
            tokens: DrainMeter::new(now),
            work: DrainMeter::new(now),
            saturated: SaturatedDrain::new(now),
        }
    }

    /// Records the ticket window from `now` on: busy with a ticket in
    /// flight, saturated when full.
    pub(super) fn set_window(&mut self, now: Instant, in_flight: usize, window: usize) {
        self.tokens.set_busy(now, in_flight > 0);
        self.work.set_busy(now, in_flight > 0);
        self.saturated.set_saturated(now, in_flight >= window);
    }

    /// Counts a committed chunk: the prompt `tokens` it computed, and its
    /// `work` (with the request's overhead once its prompt completes).
    pub(super) fn add(&mut self, tokens: u64, work: u64) {
        self.tokens.add(tokens);
        self.work.add(work);
        self.saturated.add(work);
    }

    /// Closes the window and publishes the rates: returns prompt tokens per
    /// busy second and the saturated work rate.
    pub(super) fn tick(&mut self, now: Instant, gauges: &Gauges) -> (f64, Option<f64>) {
        let tokens = self.tokens.tick(now);
        let busy_work = self.work.tick(now);
        let saturated = self.saturated.tick(now, busy_work);
        gauges.set_drain(tokens, saturated);
        (tokens, saturated)
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::Semaphore;

    use super::*;

    #[test]
    fn a_seat_counts_until_it_drops_and_returns_its_permit() {
        let gauges = Gauges::new(2, 16, None, 100, None);
        let permits = Arc::new(Semaphore::new(2));
        let mut first = ActiveSeat::new(permits.clone().try_acquire_owned().ok(), &gauges, 10, 0);
        assert!(gauges.below_cap());
        let second = ActiveSeat::new(permits.clone().try_acquire_owned().ok(), &gauges, 5, 0);
        assert_eq!(gauges.snapshot().active, 2);
        assert_eq!(gauges.active_work(), 215);
        first.set_remaining(10, 6);
        assert_eq!(gauges.active_work(), 209);
        first.set_remaining(10, 3);
        assert_eq!(gauges.active_work(), 212);
        assert!(!gauges.below_cap());
        assert_eq!(permits.available_permits(), 0);
        drop(first);
        assert_eq!(gauges.snapshot().active, 1);
        assert_eq!(gauges.active_work(), 105);
        assert_eq!(permits.available_permits(), 1);
        drop(second);
        assert_eq!(gauges.snapshot().active, 0);
        assert_eq!(gauges.active_work(), 0);
    }

    #[test]
    fn a_queue_slot_undoes_its_own_revised_share() {
        let gauges = Gauges::new(1, 16, None, 2_700, None);
        let mut first = QueueSlot::new(&gauges, 100);
        let second = QueueSlot::new(&gauges, 40);
        let queue = || {
            let s = gauges.snapshot();
            (s.queued, s.queued_tokens, s.queued_uncached)
        };
        assert_eq!(queue(), (2, 140, 140));
        assert_eq!(gauges.work_ahead(), 140 + 2 * 2_700);
        first.set_uncached(30);
        assert_eq!(queue().2, 70);
        assert_eq!(first.uncached(), 30);
        // A later estimate may find less cached (a page evicted meanwhile).
        first.set_uncached(60);
        assert_eq!(queue().2, 100);
        first.set_uncached(500);
        assert_eq!(queue().2, 140, "never past the prompt");
        drop(first);
        assert_eq!(queue(), (1, 40, 40));
        drop(second);
        assert_eq!(queue(), (0, 0, 0));
    }

    #[test]
    fn the_retry_hint_is_the_queue_over_the_drain_rate_clamped() {
        let capacity = |queued_uncached, drain_tps| CapacitySnapshot {
            queued_uncached,
            drain_tps,
            ..CapacitySnapshot::default()
        };
        assert_eq!(retry_after(&capacity(500_000, 0)), RETRY_UNKNOWN);
        assert_eq!(
            retry_after(&capacity(500_000, 100_000)),
            Duration::from_secs(5)
        );
        assert_eq!(retry_after(&capacity(0, 100_000)), RETRY_MIN);
        assert_eq!(retry_after(&capacity(u64::MAX, 1)), RETRY_MAX);
    }

    /// The simulation's rule: the work ahead over the drain rate, plus the
    /// request's own work once per active request it shares the window with,
    /// with the window bounding the sharing. No estimate, no prediction.
    #[test]
    fn the_load_delay_is_the_work_ahead_plus_the_window_sharing() {
        let gauges = Gauges::new(128, 4, Some(Duration::from_secs(10)), 2_700, None);
        assert_eq!(gauges.predict_load_delay(1_000_000, 0), None);
        gauges.set_drain(90_000.0, Some(100_000.0));
        assert_eq!(
            gauges.predict_load_delay(1_000_000, 50_000),
            Some(Duration::from_secs(10)),
            "alone, a request shares the window with nobody"
        );
        let seats: Vec<_> = (0..2)
            .map(|_| ActiveSeat::new(None, &gauges, 0, 0))
            .collect();
        assert_eq!(
            gauges.predict_load_delay(1_000_000, 50_000),
            Some(Duration::from_secs(11)),
            "two active: it shares the window with both"
        );
        let more: Vec<_> = (0..8)
            .map(|_| ActiveSeat::new(None, &gauges, 0, 0))
            .collect();
        assert_eq!(
            gauges.predict_load_delay(1_000_000, 50_000),
            Some(Duration::from_millis(11_500)),
            "ten active: the four-ticket window bounds the sharing at three"
        );
        drop((seats, more));
        gauges.set_drain(0.0, None);
        assert_eq!(gauges.predict_load_delay(1_000_000, 50_000), None);
    }

    #[test]
    fn over_budget_starts_the_margin_early_and_hints_at_the_excess() {
        let gauges = Gauges::new(1, 16, Some(Duration::from_secs(20)), 2_700, None);
        assert_eq!(gauges.over_budget(Duration::from_millis(19_500)), None);
        assert_eq!(
            gauges.over_budget(Duration::from_millis(19_600)),
            Some(Duration::from_secs(1)),
            "inside the margin: refused, with the shortest hint"
        );
        assert_eq!(
            gauges.over_budget(Duration::from_secs(27)),
            Some(Duration::from_secs(7))
        );
        assert_eq!(
            gauges.over_budget(Duration::from_secs(400)),
            Some(Duration::from_secs(20)),
            "never past the budget"
        );
        assert_eq!(
            Gauges::new(1, 16, None, 2_700, None).over_budget(Duration::MAX),
            None,
            "no budget, no refusal"
        );
    }

    #[test]
    fn a_seated_request_has_its_prompt_and_overhead_left_until_the_prompt_is() {
        let gauges = Gauges::new(1, 16, None, 2_700, None);
        assert_eq!(gauges.remaining_work(100, 0), 2_800);
        assert_eq!(gauges.remaining_work(100, 64), 2_736);
        assert_eq!(gauges.remaining_work(100, 100), 0);
        assert_eq!(
            gauges.remaining_work(100, 104),
            0,
            "decoding past the prompt"
        );
    }

    /// The per-request overhead is a model's fit, not a constant: it prices
    /// every queued request, every active one's remainder and the arriving
    /// one's own work, so a larger fit predicts a longer delay for the same
    /// backlog.
    #[test]
    fn the_request_overhead_scales_the_prediction() {
        let predict = |overhead| {
            let gauges = Gauges::new(128, 4, Some(Duration::from_secs(10)), overhead, None);
            gauges.set_drain(0.0, Some(100_000.0));
            let _queued = [
                QueueSlot::new(&gauges, 40_000),
                QueueSlot::new(&gauges, 60_000),
            ];
            let _active = ActiveSeat::new(None, &gauges, 200_000, 100_000);
            let own = gauges.request_work(50_000);
            gauges.predict_load_delay(gauges.work_ahead(), own)
        };
        // Ahead: 100K queued + 2 overheads, 100K active + 1; own: 50K + 1,
        // shared with the one active request.
        assert_eq!(predict(0), Some(Duration::from_millis(2_500)));
        assert_eq!(predict(10_000), Some(Duration::from_millis(2_900)));
        assert_eq!(predict(2_700), Some(Duration::from_millis(2_608)));
    }

    #[test]
    fn a_lookup_is_priced_at_its_device_tokens_until_an_answer_leaves_fewer() {
        let mut lookups = LookupMissShare::default();
        assert_eq!(lookups.expected(35_900), 35_900);
        lookups.observe(0, 0);
        assert_eq!(lookups.expected(35_900), 35_900, "no tokens, no estimate");
        // A page evicted during the lookup leaves more than the device did.
        lookups.observe(1_000, 4_000);
        assert_eq!(
            lookups.expected(35_900),
            35_900,
            "never above the device-only price"
        );
        // 1,000 of 1,000 decayed once, then 250 of 1,000.
        lookups.observe(1_000, 250);
        assert_eq!(lookups.expected(1_000), 622);
        lookups.observe(0, 0);
        assert_eq!(lookups.expected(1_000), 622);
    }

    /// The share is uncached tokens over device-only tokens, not a mean of the
    /// requests' shares, and an old share fades to (63/64)^64, about 0.37, of
    /// its weight over 64 answers.
    #[test]
    fn the_lookup_miss_share_weighs_answers_by_tokens_and_fades_old_ones() {
        let mut lookups = LookupMissShare::default();
        for _ in 0..8 {
            lookups.observe(1_000, 0);
        }
        lookups.observe(100_000, 100_000);
        assert_eq!(
            lookups.expected(1_000),
            931,
            "one 100K miss outweighs eight 1K hits"
        );

        let mut lookups = LookupMissShare::default();
        for _ in 0..640 {
            lookups.observe(35_900, 35_900);
        }
        for _ in 0..64 {
            lookups.observe(35_900, 7_600);
        }
        assert_eq!(lookups.expected(35_900), 17_929);
        for _ in 0..640 {
            lookups.observe(35_900, 7_600);
        }
        assert_eq!(lookups.expected(35_900), 7_600);
        assert_eq!(lookups.expected(1_000), 212);
    }

    /// A timeout, a dead dKV and an empty tier all answer with nothing found.
    #[test]
    fn an_outage_walks_the_lookup_miss_share_back_to_one() {
        let mut lookups = LookupMissShare::default();
        for _ in 0..640 {
            lookups.observe(1_000, 200);
        }
        assert_eq!(lookups.expected(1_000), 200);
        for _ in 0..64 {
            lookups.observe(1_000, 1_000);
        }
        assert_eq!(lookups.expected(1_000), 708);
        for _ in 0..640 {
            lookups.observe(1_000, 1_000);
        }
        assert_eq!(lookups.expected(1_000), 1_000);
    }

    #[test]
    fn the_drain_rate_averages_busy_windows_and_holds_through_idle_ones() {
        let start = Instant::now();
        let mut meter = DrainMeter::new(start);
        let second = |n| start + Duration::from_secs(n);
        assert!(
            meter.tick(second(1)).abs() < f64::EPSILON,
            "no estimate before work"
        );
        meter.set_busy(second(1), true);
        meter.add(10_000);
        assert!((meter.tick(second(2)) - 10_000.0).abs() < 1e-6);
        assert!(
            (meter.tick(second(3)) - 10_000.0).abs() < 1e-6,
            "an idle window holds it"
        );
        meter.add(20_000);
        let rate = meter.tick(second(4));
        let weight = 1.0 - (-0.1_f64).exp();
        assert!((rate - (10_000.0 + 10_000.0 * weight)).abs() < 1e-6);
        assert!(rate > 10_000.0 && rate < 20_000.0);
    }

    /// A pipeline busy half of each second runs at twice what a wall-second
    /// rate reads; a busy stretch crossing a tick counts in both windows.
    #[test]
    fn the_drain_rate_counts_busy_seconds_not_wall_seconds() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut meter = DrainMeter::new(start);
        meter.set_busy(at(0), true);
        meter.set_busy(at(500), false);
        meter.add(5_000);
        assert!((meter.tick(at(1000)) - 10_000.0).abs() < 1e-6);
        // A busy stretch from 0.5 s to 1.5 s counts half in each window.
        let mut meter = DrainMeter::new(start);
        meter.set_busy(at(500), true);
        meter.add(5_000);
        assert!((meter.tick(at(1000)) - 10_000.0).abs() < 1e-6);
        meter.add(5_000);
        meter.set_busy(at(1500), false);
        assert!((meter.tick(at(2000)) - 10_000.0).abs() < 1e-6);
        // Work committed with almost no busy time in its window counts the
        // window's floor, not a near-zero denominator.
        let mut meter = DrainMeter::new(start);
        meter.set_busy(at(990), true);
        meter.set_busy(at(1000), false);
        meter.add(2_500);
        assert!((meter.tick(at(1000)) - 10_000.0).abs() < 1e-6);
    }

    /// A rate measured while the window is part full never prices a backlog:
    /// light load leaves no estimate, and the first estimate comes from a
    /// second of saturated time with the work committed in it.
    #[test]
    fn only_a_full_window_measures_the_saturated_rate() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut drains = Drains::new(start);
        let gauges = Gauges::new(128, 2, None, 0, None);
        drains.set_window(at(0), 1, 2);
        drains.add(30_000, 30_000);
        drains.set_window(at(1000), 0, 2);
        assert_eq!(drains.tick(at(1000), &gauges), (30_000.0, None));
        assert_eq!(
            gauges.predict_load_delay(1, 0),
            None,
            "light load prices nothing"
        );
        // Full for 0.6 s and then 0.6 s more: the sample closes at 1.2 s.
        drains.set_window(at(1000), 2, 2);
        drains.add(60_000, 60_000);
        assert_eq!(
            drains.tick(at(1600), &gauges).1,
            None,
            "under a second saturated"
        );
        drains.add(60_000, 60_000);
        drains.set_window(at(2200), 1, 2);
        let (_, saturated) = drains.tick(at(2200), &gauges);
        assert!((saturated.unwrap() - 100_000.0).abs() < 1e-6);
        assert_eq!(
            gauges.predict_load_delay(200_000, 0),
            Some(Duration::from_secs(2))
        );
    }

    #[test]
    fn a_saturated_estimate_waits_for_work_and_decays_slowly_to_the_busy_rate() {
        let start = Instant::now();
        let mut meter = SaturatedDrain::new(start);
        // A stalled full window commits nothing: its time carries over.
        meter.set_saturated(start, true);
        assert_eq!(meter.tick(start + Duration::from_secs(2), 0.0), None);
        meter.add(300_000);
        meter.set_saturated(start + Duration::from_secs(3), false);
        let rate = meter.tick(start + Duration::from_secs(3), 0.0).unwrap();
        assert!((rate - 100_000.0).abs() < 1e-6, "{rate}");
        // Six hours of light load halve its excess over the busy rate...
        let later = start + Duration::from_secs(3 + 6 * 3600);
        let rate = meter.tick(later, 20_000.0).unwrap();
        assert!((rate - 60_000.0).abs() < 1e-6, "{rate}");
        // ...and it never drops below that rate.
        assert!((meter.tick(later, 80_000.0).unwrap() - 80_000.0).abs() < 1e-6);
    }

    #[test]
    fn predictions_price_at_the_saturated_rate_floored_by_the_nominal_one() {
        let gauges = Gauges::new(128, 1, None, 0, Some(50_000));
        assert_eq!(
            gauges.predict_load_delay(100_000, 0),
            Some(Duration::from_secs(2)),
            "the nominal rate prices a cold start"
        );
        gauges.set_drain(0.0, Some(200_000.0));
        assert_eq!(
            gauges.predict_load_delay(100_000, 0),
            Some(Duration::from_millis(500))
        );
        gauges.set_drain(0.0, Some(25_000.0));
        assert_eq!(
            gauges.predict_load_delay(100_000, 0),
            Some(Duration::from_secs(2)),
            "never below the nominal rate"
        );
        let unfloored = Gauges::new(128, 1, None, 0, None);
        unfloored.set_drain(90_000.0, None);
        assert_eq!(unfloored.predict_load_delay(100_000, 0), None);
    }
}
