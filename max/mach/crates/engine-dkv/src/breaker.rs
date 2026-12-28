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
//! Mach's own bound on the dKV load path: a per-round deadline plus a circuit
//! breaker that stops calling a dKV that is not answering.
//!
//! dKV's connector bounds every serving RPC at 5 s without flipping its health
//! flag, so a stalled dKV costs a full wait every round. See `max/mach/docs/dkv.md`.
//!
//! TODO(zyang): drop this module once dKV's `prepare_load` reports a serving
//! timeout as a degraded plan rather than an ordinary miss. Keep its
//! `--dkv-load-breaker-*` flags as accepted no-ops until deployments stop
//! passing them: both CLIs refuse an unknown flag, so dropping them stops
//! the engine at startup.
//!
//! TODO(zyang): split `Connector::prepare_load` the way `touch_detached` already
//! is, so no lookup holds the connector mutex past its own dKV wait. That
//! retires one of `groups::pump_detached`'s two reasons to exist; the orphan
//! queue a dropped `LoadPlan` feeds still needs a drainer until dKV expires
//! reader leases server-side (see `max/mach/docs/dkv.md`).
//!
//! Dependency-free (std only), so it compiles with the `dkv` feature off.

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Budget for a whole round's dKV lookups; past it the round is a miss. Errs
/// large: a budget under a healthy round's cost trips on a working dKV. A tier
/// lookup gives up sooner, at the connector's 250 ms presence bound, so this
/// governs the load's lease.
pub(crate) const DEFAULT_LOAD_TIMEOUT: Duration = Duration::from_millis(500);

/// Degraded rounds that trip the breaker. One slow round is a hiccup, not an
/// outage; three bounds the cost of noticing at `3 * DEFAULT_LOAD_TIMEOUT`. A
/// tier lookup's round degrades at the connector's 250 ms presence bound
/// instead, so three of those cost about 750 ms.
pub(crate) const DEFAULT_FAILURE_THRESHOLD: u32 = 3;

/// A degraded round's weight, above [`HEALTHY_WEIGHT`] so an alternating dKV
/// still trips; ceiling: a cold-round rate over one in three trips permanently.
pub(crate) const DEGRADED_WEIGHT: u32 = 2;
/// Counterpart to [`DEGRADED_WEIGHT`]: a healthy round decays the score rather
/// than clearing it.
pub(crate) const HEALTHY_WEIGHT: u32 = 1;

/// How long the breaker stays open before it lets one round probe again. Sized
/// against a dKV pod replacement, seconds to tens of seconds.
pub(crate) const DEFAULT_COOLDOWN: Duration = Duration::from_secs(10);

/// Bounds on the dKV load path. An unset flag keeps the default here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DkvLoadGuard {
    /// Budget for a whole round's dKV lookups, from `--dkv-load-timeout-ms`.
    pub timeout: Duration,
    /// Degraded rounds that open the breaker, scored rather than counted
    /// consecutively (see `LoadBreaker::record`), from
    /// `--dkv-load-breaker-failure-threshold`.
    pub failure_threshold: u32,
    /// How long the breaker skips dKV before probing again, from
    /// `--dkv-load-breaker-cooldown-ms`. A probe keeps it open until the
    /// probe answers, for up to the longer of this and `timeout`.
    pub cooldown: Duration,
    /// Whether a tier lookup asks the co-located dKV once more when it shed
    /// the presence query, from the pipeline's `--dkv-retry-shed-presence`.
    /// dKV sheds one whenever its light lane's backlog is full, which says
    /// nothing about what it holds, yet the lookup otherwise reads every page
    /// as a miss.
    pub retry_shed_presence: bool,
    /// How many presence lookups of one replica may be out to dKV at once,
    /// from `--max-pending-tier-lookups`; the rest queue until one answers.
    /// `0` is unbounded.
    pub max_pending_lookups: usize,
}

impl Default for DkvLoadGuard {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_LOAD_TIMEOUT,
            failure_threshold: DEFAULT_FAILURE_THRESHOLD,
            cooldown: DEFAULT_COOLDOWN,
            retry_shed_presence: false,
            max_pending_lookups: 0,
        }
    }
}

/// Cumulative breaker activity and load-round timing, shared with the metrics
/// exporter. A tripped breaker otherwise reads exactly like an empty dKV.
#[derive(Debug, Default)]
pub(crate) struct BreakerCounters {
    /// GROUP LOOKUPS mach gave up waiting for (a round has one per non-empty
    /// group, so this is not a request count).
    pub(crate) load_timed_out: AtomicU64,
    /// Tier lookups whose presence query the co-located dKV never looked at:
    /// it timed out at the connector's presence bound, met `NotReady`, or
    /// never received it. Each degrades its round as a timed out lookup does.
    pub(crate) presence_unanswered: AtomicU64,
    /// GROUP LOOKUPS whose task died without answering — a mach bug, counted
    /// apart from a timeout so a panic loop cannot masquerade as a dKV stall.
    pub(crate) lookups_lost: AtomicU64,
    /// REQUESTS whose round skipped dKV because the breaker was open.
    pub(crate) skipped_requests: AtomicU64,
    /// Closed -> open transitions.
    pub(crate) trips: AtomicU64,
    /// Rounds admitted to probe a recovered dKV after the cooldown.
    pub(crate) probes: AtomicU64,
    /// Probes that succeeded and closed the breaker.
    pub(crate) closes: AtomicU64,
    /// Highest wall time, in milliseconds, of a round every group answered.
    /// Only an answered round says what a round really costs; the exporter
    /// takes and clears it, so it is a per-interval max, not a lifetime one.
    pub(crate) load_round_max_ms: AtomicU64,
    /// Whether the breaker is open right now (`0`/`1`). A gauge, because
    /// `trips - closes` is wrong the moment an export is missed.
    pub(crate) open: AtomicU64,
}

impl BreakerCounters {
    fn bump(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

/// What a round may do with dKV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Admission {
    /// The breaker is closed: use dKV normally, recording against this generation.
    Allow(u64),
    /// The cooldown expired: this round alone probes this generation's recovery.
    Probe(u64),
    /// The breaker is open: this round skips dKV entirely (a plain miss).
    Skip,
}

/// How a round's dKV lookups resolved, as the breaker sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadOutcome {
    /// Every probed group answered inside the budget.
    Healthy,
    /// At least one group did not answer: it ran past the budget, or its
    /// lookup was lost.
    Degraded,
}

#[derive(Debug, Clone, Copy)]
enum State {
    Closed { failure_score: u32 },
    Open { until: Instant },
}

/// Per-engine circuit breaker over the dKV load path.
///
/// Engine-wide, not per group: a round's reusable prefix is the `min` across
/// groups, so the round has to be all-in or all-out to be safe.
///
/// Admission and recording share a lock, but lookups run concurrently. Each
/// admission carries its generation so an older round cannot change the state
/// after a trip, recovery probe, or successful recovery.
#[derive(Debug)]
pub(crate) struct LoadBreaker {
    config: DkvLoadGuard,
    state: State,
    generation: u64,
    counters: Arc<BreakerCounters>,
}

impl LoadBreaker {
    /// A closed breaker with `config`'s bounds.
    #[must_use]
    pub(crate) fn new(config: DkvLoadGuard) -> Self {
        Self {
            config,
            state: State::Closed { failure_score: 0 },
            generation: 0,
            counters: Arc::new(BreakerCounters::default()),
        }
    }

    /// The shared counters, for the metrics exporter.
    #[must_use]
    pub(crate) fn counters(&self) -> Arc<BreakerCounters> {
        Arc::clone(&self.counters)
    }

    /// The budget for a whole round's lookups.
    #[must_use]
    pub(crate) fn timeout(&self) -> Duration {
        self.config.timeout
    }

    /// The routing decision `self.state` alone implies, with no side effects
    /// -- the one place [`Self::admit`] and [`Self::peek_admission`] share, so
    /// they cannot silently diverge as `State` grows new arms.
    fn route(&self, now: Instant) -> Admission {
        match self.state {
            State::Closed { .. } => Admission::Allow(self.generation),
            State::Open { until } if now < until => Admission::Skip,
            State::Open { .. } => Admission::Probe(self.generation.wrapping_add(1)),
        }
    }

    /// [`Self::admit`]'s routing decision, read-only: no cooldown re-arm, no
    /// counter bump. For a caller that must never mutate breaker state (an
    /// observe-only probe) and must never consume the one real round the
    /// cooldown grants to test recovery.
    #[must_use]
    pub(crate) fn peek_admission(&self, now: Instant) -> Admission {
        self.route(now)
    }

    /// Decide what a round covering `requests` requests may do, counting the
    /// requests a skip costs. An expired cooldown admits this round as the probe.
    pub(crate) fn admit(&mut self, now: Instant, requests: usize) -> Admission {
        let decision = self.route(now);
        match decision {
            Admission::Allow(_) => {}
            Admission::Skip => {
                BreakerCounters::bump(&self.counters.skipped_requests, requests as u64);
            }
            Admission::Probe(generation) => {
                self.generation = generation;
                // Re-arm the window as the probe goes out: `record` is skipped
                // for a round with no lookups, which would leave it expired.
                // Hold it for at least the round budget, or a later probe bumps
                // the generation and drops this one's answer.
                self.state = State::Open {
                    until: now + self.config.cooldown.max(self.config.timeout),
                };
                BreakerCounters::bump(&self.counters.probes, 1);
            }
        }
        decision
    }

    /// Fold a round's outcome into the breaker. Call it only for a round that
    /// reached dKV: no lookups is no evidence, and would close it without a probe.
    ///
    /// Rounds are SCORED, not counted consecutively (see [`DEGRADED_WEIGHT`]).
    /// An outcome from an older admission generation carries no evidence about
    /// the current state and is ignored.
    pub(crate) fn record(&mut self, now: Instant, admission: Admission, outcome: LoadOutcome) {
        let (Admission::Allow(generation) | Admission::Probe(generation)) = admission else {
            return;
        };
        if generation != self.generation {
            return;
        }
        let trip_at = self.trip_score();
        let score = match (self.state, outcome) {
            (State::Open { .. }, LoadOutcome::Healthy) => {
                BreakerCounters::bump(&self.counters.closes, 1);
                self.generation = self.generation.wrapping_add(1);
                0
            }
            (State::Closed { failure_score }, LoadOutcome::Healthy) => {
                failure_score.saturating_sub(HEALTHY_WEIGHT)
            }
            // A failed probe re-opens immediately: the cooldown already bought
            // the evidence a fresh score would re-buy.
            (State::Open { .. }, LoadOutcome::Degraded) => trip_at,
            (State::Closed { failure_score }, LoadOutcome::Degraded) => {
                failure_score.saturating_add(DEGRADED_WEIGHT)
            }
        };
        if outcome == LoadOutcome::Degraded && score >= trip_at {
            if matches!(self.state, State::Closed { .. }) {
                BreakerCounters::bump(&self.counters.trips, 1);
                self.generation = self.generation.wrapping_add(1);
            }
            self.state = State::Open {
                until: now + self.config.cooldown,
            };
        } else {
            self.state = State::Closed {
                failure_score: score,
            };
        }
        self.counters
            .open
            .store(u64::from(self.is_open()), Ordering::Relaxed);
    }

    /// The failure score at which the breaker opens.
    fn trip_score(&self) -> u32 {
        self.config
            .failure_threshold
            .saturating_mul(DEGRADED_WEIGHT)
    }

    /// Whether the breaker is currently open, for logging and tests.
    #[must_use]
    pub(crate) fn is_open(&self) -> bool {
        matches!(self.state, State::Open { .. })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::atomic::Ordering::Relaxed,
        time::{Duration, Instant},
    };

    use super::{Admission, DkvLoadGuard, LoadBreaker, LoadOutcome};

    fn breaker() -> LoadBreaker {
        LoadBreaker::new(DkvLoadGuard {
            timeout: Duration::from_millis(150),
            failure_threshold: 3,
            cooldown: Duration::from_secs(10),
            retry_shed_presence: false,
            max_pending_lookups: 0,
        })
    }

    fn record(b: &mut LoadBreaker, now: Instant, outcome: LoadOutcome) {
        let admission = b.admit(now, 1);
        b.record(now, admission, outcome);
    }

    #[test]
    fn opens_after_a_run_of_degraded_rounds() {
        let mut b = breaker();
        let t0 = Instant::now();
        for _ in 0..2 {
            record(&mut b, t0, LoadOutcome::Degraded);
            assert!(
                matches!(b.admit(t0, 1), Admission::Allow(_)),
                "still under the threshold"
            );
        }
        record(&mut b, t0, LoadOutcome::Degraded);
        assert_eq!(b.admit(t0, 4), Admission::Skip);
        assert_eq!(b.counters().trips.load(Relaxed), 1);
        assert_eq!(
            b.counters().skipped_requests.load(Relaxed),
            4,
            "a skip costs the whole round's requests, which is the impact worth graphing"
        );
    }

    #[test]
    fn a_run_of_healthy_rounds_decays_the_failure_score() {
        let mut b = breaker();
        let t0 = Instant::now();
        for _ in 0..2 {
            record(&mut b, t0, LoadOutcome::Degraded);
        }
        for _ in 0..4 {
            record(&mut b, t0, LoadOutcome::Healthy);
        }
        for _ in 0..2 {
            record(&mut b, t0, LoadOutcome::Degraded);
        }
        assert!(
            matches!(b.admit(t0, 1), Admission::Allow(_)),
            "the earlier pair had decayed away, so this pair starts from zero"
        );
    }

    /// The case [`DEGRADED_WEIGHT`] exists for.
    #[test]
    fn an_alternating_dkv_still_trips() {
        let mut b = breaker();
        let t0 = Instant::now();
        for _ in 0..4 {
            record(&mut b, t0, LoadOutcome::Degraded);
            assert!(!b.is_open(), "one pair only nets one failure");
            record(&mut b, t0, LoadOutcome::Healthy);
        }
        record(&mut b, t0, LoadOutcome::Degraded);
        assert!(b.is_open());
    }

    /// The latch in [`LoadBreaker::admit`], which a round with no lookups needs.
    #[test]
    fn only_one_round_probes_per_cooldown_window() {
        let mut b = breaker();
        let t0 = Instant::now();
        for _ in 0..3 {
            record(&mut b, t0, LoadOutcome::Degraded);
        }
        let probe_at = t0 + Duration::from_secs(10);
        assert!(matches!(b.admit(probe_at, 1), Admission::Probe(_)));
        assert_eq!(
            b.admit(probe_at, 1),
            Admission::Skip,
            "the probe re-armed the window"
        );
        assert_eq!(b.counters().probes.load(Relaxed), 1);
    }

    #[test]
    fn probes_after_the_cooldown_and_closes_on_success() {
        let mut b = breaker();
        let t0 = Instant::now();
        for _ in 0..3 {
            record(&mut b, t0, LoadOutcome::Degraded);
        }
        assert_eq!(
            b.counters().open.load(Relaxed),
            1,
            "the state gauge tracks the trip"
        );
        assert_eq!(b.admit(t0 + Duration::from_secs(9), 1), Admission::Skip);
        let probe_at = t0 + Duration::from_secs(10);
        let probe = b.admit(probe_at, 1);
        assert!(matches!(probe, Admission::Probe(_)));
        b.record(probe_at, probe, LoadOutcome::Healthy);
        assert!(matches!(b.admit(probe_at, 1), Admission::Allow(_)));
        let counters = b.counters();
        assert_eq!(counters.probes.load(Relaxed), 1);
        assert_eq!(counters.closes.load(Relaxed), 1);
        assert_eq!(counters.open.load(Relaxed), 0);
    }

    #[test]
    fn a_failed_probe_reopens_for_another_cooldown() {
        let mut b = breaker();
        let t0 = Instant::now();
        for _ in 0..3 {
            record(&mut b, t0, LoadOutcome::Degraded);
        }
        let probe_at = t0 + Duration::from_secs(10);
        let probe = b.admit(probe_at, 1);
        assert!(matches!(probe, Admission::Probe(_)));
        b.record(probe_at, probe, LoadOutcome::Degraded);
        assert_eq!(b.admit(probe_at, 1), Admission::Skip);
        assert!(
            matches!(
                b.admit(probe_at + Duration::from_secs(10), 1),
                Admission::Probe(_)
            ),
            "recovery stays automatic: the next window probes again"
        );
        assert_eq!(
            b.counters().trips.load(Relaxed),
            1,
            "a re-open is not a second trip"
        );
    }

    /// `peek_admission` must never re-arm the cooldown or spend the one real
    /// probe it grants -- an observe-only caller that used `admit` here would
    /// starve every real round of ever closing the breaker (it never calls
    /// `record`).
    #[test]
    fn peek_admission_never_rearms_the_cooldown_or_counts_a_probe() {
        let mut b = breaker();
        let t0 = Instant::now();
        for _ in 0..3 {
            record(&mut b, t0, LoadOutcome::Degraded);
        }
        let probe_at = t0 + Duration::from_secs(10);
        assert!(matches!(b.peek_admission(probe_at), Admission::Probe(_)));
        assert!(
            matches!(b.peek_admission(probe_at), Admission::Probe(_)),
            "still unarmed"
        );
        assert_eq!(b.counters().probes.load(Relaxed), 0);
        // The real probe is still available: `admit` gets it, exactly as if
        // no peek had ever happened.
        assert!(matches!(b.admit(probe_at, 1), Admission::Probe(_)));
        assert_eq!(b.counters().probes.load(Relaxed), 1);
    }

    /// A cooldown shorter than the round budget must not let the next round
    /// supersede a probe still waiting for its answer, or a dKV that answers
    /// slowly but inside the budget never closes the breaker.
    #[test]
    fn a_slow_healthy_probe_closes_the_breaker_whatever_the_cooldown() {
        for cooldown in [Duration::ZERO, Duration::from_secs(1)] {
            let mut b = LoadBreaker::new(DkvLoadGuard {
                timeout: Duration::from_secs(5),
                cooldown,
                ..DkvLoadGuard::default()
            });
            let t0 = Instant::now();
            for _ in 0..3 {
                record(&mut b, t0, LoadOutcome::Degraded);
            }
            let probe_at = t0 + cooldown;
            let probe = b.admit(probe_at, 1);
            assert!(matches!(probe, Admission::Probe(_)), "{cooldown:?}");
            let answered_at = probe_at + Duration::from_millis(1_500);
            assert_eq!(
                b.admit(answered_at, 1),
                Admission::Skip,
                "{cooldown:?}: the probe is still out"
            );
            b.record(answered_at, probe, LoadOutcome::Healthy);
            assert!(!b.is_open(), "{cooldown:?}");
            assert_eq!(b.counters().closes.load(Relaxed), 1, "{cooldown:?}");
        }
    }

    /// The trip check runs only on a degraded round, so `score >= 0` needs no
    /// special case to keep `Closed` reachable.
    #[test]
    fn a_zero_threshold_still_opens_on_the_first_failure() {
        let mut b = LoadBreaker::new(DkvLoadGuard {
            failure_threshold: 0,
            ..DkvLoadGuard::default()
        });
        let t0 = Instant::now();
        record(&mut b, t0, LoadOutcome::Degraded);
        assert!(b.is_open());
    }

    #[test]
    fn stale_probes_and_pre_trip_failures_cannot_change_a_new_generation() {
        let mut b = breaker();
        let t0 = Instant::now();
        let older: Vec<_> = (0..3).map(|_| b.admit(t0, 1)).collect();
        for _ in 0..3 {
            record(&mut b, t0, LoadOutcome::Degraded);
        }
        let first_at = t0 + Duration::from_secs(10);
        let first = b.admit(first_at, 1);
        let second_at = first_at + Duration::from_secs(10);
        let second = b.admit(second_at, 1);
        assert!(matches!(first, Admission::Probe(_)));
        assert!(matches!(second, Admission::Probe(_)));
        b.record(second_at, first, LoadOutcome::Healthy);
        assert!(b.is_open(), "the superseded probe cannot close the breaker");
        assert_eq!(b.counters().closes.load(Relaxed), 0);

        b.record(second_at, second, LoadOutcome::Healthy);
        for admission in older {
            b.record(second_at, admission, LoadOutcome::Degraded);
        }
        assert!(
            !b.is_open(),
            "pre-trip failures cannot reopen a recovered breaker"
        );
        assert_eq!(b.counters().trips.load(Relaxed), 1);
        assert_eq!(b.counters().closes.load(Relaxed), 1);
    }
}
