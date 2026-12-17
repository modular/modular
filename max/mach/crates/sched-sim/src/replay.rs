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
//! Replays a trace's sessions: which request is sent when, given when the
//! ones before it finished.
//!
//! This is the client of a run, and it keeps no clock of its own. Times are
//! nanoseconds from the run's start, on the caller's clock: the simulator's
//! is virtual.

use std::{cmp::Reverse, collections::BinaryHeap};

use serde::Deserialize;
use smallvec::SmallVec;

use crate::{
    rng::Rng,
    trace::{Request, Session, seconds_to_ns},
};

/// The soonest a client answers a completion. The engine builds its next
/// step right after it commits one, before any client has seen the tokens, so
/// a request sent in answer to a completion always misses that step.
const CLIENT_TURNAROUND_NS: u64 = 1;

/// How sessions arrive.
#[derive(Clone, Copy, Debug)]
pub enum Arrivals {
    /// Keeps `sessions` in flight, starting the next when one ends. The first
    /// ones spread their starts over `ramp_ns`.
    Closed { sessions: usize, ramp_ns: u64 },
    /// Starts sessions at Poisson arrivals, `rate` a second.
    Open { rate: f64 },
}

/// When a replay stops sending.
#[derive(Clone, Copy, Debug)]
pub enum Stop {
    /// At this time, or never.
    At(Option<u64>),
    /// This long after the warm-up ends.
    Window(u64),
}

/// How long a session waits after a reply before it sends the turn that
/// follows, drawn afresh for each such turn.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ThinkTime {
    /// Exponential with mean `mean_s` seconds.
    Exponential { mean_s: f64 },
    /// Log-normal with median `median_s` seconds and log-space deviation
    /// `sigma`.
    Lognormal { median_s: f64, sigma: f64 },
}

impl ThinkTime {
    /// Refuses a distribution that draws negative or infinite times.
    ///
    /// # Errors
    /// A parameter that is negative or not finite.
    pub fn validate(&self) -> Result<(), String> {
        let ok = |x: f64| x.is_finite() && x >= 0.0;
        match *self {
            Self::Exponential { mean_s } if ok(mean_s) => Ok(()),
            Self::Lognormal { median_s, sigma } if ok(median_s) && ok(sigma) => Ok(()),
            _ => Err(format!(
                "load.think_time: {self:?} must have non-negative, finite parameters"
            )),
        }
    }

    /// One draw, in nanoseconds.
    fn draw_ns(&self, rng: &mut Rng) -> u64 {
        let seconds = match *self {
            // 1 - unit() is in (0, 1], so the log is finite.
            Self::Exponential { mean_s } => -mean_s * (1.0 - rng.unit()).ln(),
            Self::Lognormal { median_s, sigma } => rng.lognormal(median_s, sigma),
        };
        seconds_to_ns(seconds)
    }
}

/// A request that has come due.
#[derive(Clone, Copy, Debug)]
pub struct Due {
    /// When it came due, which is before now when the caller was busy.
    pub at: u64,
    pub session: usize,
    pub request: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    /// The next session of the trace starts.
    Start,
    Send {
        session: usize,
        request: usize,
    },
}

/// A session with requests still to finish.
#[derive(Debug)]
struct Live {
    /// Per request, the requests it still waits for.
    waiting: Vec<usize>,
    unfinished: usize,
    /// Its warm-up requests still to finish.
    warmups: usize,
}

/// The sessions of a trace, sent as their requests come due.
#[derive(Debug)]
pub struct Replay {
    trace: Vec<Session>,
    kind: Arrivals,
    /// Session arrivals a second when the load is open loop.
    rate: Option<f64>,
    /// Nothing is sent from this time on.
    stop_ns: Option<u64>,
    /// With a benchmark window: its length, and when it opened, which is when
    /// the trace's warm-up ended. `stop_ns` is set once it opens.
    window_ns: Option<u64>,
    opened_ns: Option<u64>,
    arrivals: Rng,
    /// Draws the delay before the turns that follow a reply; `None` takes
    /// the trace's `delay`.
    think: Option<ThinkTime>,
    seed: u64,
    events: BinaryHeap<Reverse<(u64, u64, Event)>>,
    pushed: u64,
    next_session: usize,
    sessions: Vec<Option<Live>>,
    starved_ns: Option<u64>,
    /// Warm-up requests of the trace still to finish, and the requests that
    /// wait for them with their delays.
    warmups: usize,
    held: Vec<(usize, usize, u64)>,
}

impl Replay {
    /// A replay of `trace` under `arrivals` that sends nothing from `stop_ns`
    /// on. The turns that follow a reply wait `think`, when given, instead
    /// of their `delay`. `seed` draws the open-loop arrivals and the think
    /// times.
    #[must_use]
    pub fn new(
        trace: Vec<Session>,
        arrivals: Arrivals,
        think: Option<ThinkTime>,
        stop_ns: Option<u64>,
        seed: u64,
    ) -> Self {
        Self::starting(trace, arrivals, think, 0, Stop::At(stop_ns), seed)
    }

    /// A replay whose sessions start at `origin`. A [`Stop::Window`] opens
    /// when the trace's last warm-up request finishes (at `origin` without
    /// one) and stops sending its length later.
    #[must_use]
    pub fn starting(
        trace: Vec<Session>,
        arrivals: Arrivals,
        think: Option<ThinkTime>,
        origin: u64,
        stop: Stop,
        seed: u64,
    ) -> Self {
        let warmups = (trace.iter().flat_map(|s| &s.requests))
            .filter(|r| r.warmup)
            .count();
        let mut replay = Self {
            sessions: trace.iter().map(|_| None).collect(),
            trace,
            kind: arrivals,
            rate: match arrivals {
                Arrivals::Closed { .. } => None,
                Arrivals::Open { rate } => Some(rate),
            },
            stop_ns: match stop {
                Stop::At(at) => at,
                Stop::Window(_) => None,
            },
            window_ns: match stop {
                Stop::At(_) => None,
                Stop::Window(window) => Some(window),
            },
            opened_ns: None,
            arrivals: Rng(seed ^ 0xA5A5_A5A5_A5A5_A5A5),
            think,
            seed,
            events: BinaryHeap::new(),
            pushed: 0,
            next_session: 0,
            starved_ns: None,
            warmups,
            held: Vec::new(),
        };
        if replay.warmups == 0 {
            replay.open(origin);
        }
        match arrivals {
            Arrivals::Closed { sessions, ramp_ns } => {
                for lane in 0..sessions {
                    replay.push(
                        origin + ramp_ns / sessions as u64 * lane as u64,
                        Event::Start,
                    );
                }
            }
            Arrivals::Open { .. } => {
                let first = replay.next_arrival(origin);
                replay.push(first, Event::Start);
            }
        }
        replay
    }

    fn open(&mut self, now: u64) {
        if let Some(window) = self.window_ns {
            self.opened_ns = Some(now);
            self.stop_ns = Some(now + window);
        }
    }

    #[must_use]
    pub fn arrivals(&self) -> Arrivals {
        self.kind
    }

    /// The warm-up requests a [`Stop::Window`] still waits for before it
    /// opens; `None` once it opened or without one.
    #[must_use]
    pub fn unopened(&self) -> Option<usize> {
        (self.window_ns.is_some() && self.opened_ns.is_none()).then_some(self.warmups)
    }

    /// The benchmark window, once it opened: `[open, close)`.
    #[must_use]
    pub fn window(&self) -> Option<(u64, u64)> {
        Some((self.opened_ns?, self.stop_ns?))
    }

    /// When the next request comes due or session starts, if any will.
    #[must_use]
    pub fn next_at(&self) -> Option<u64> {
        self.events.peek().map(|&Reverse((at, ..))| at)
    }

    /// The next request due by `now`, if there is one.
    pub fn pop_due(&mut self, now: u64) -> Option<Due> {
        while let Some(&Reverse((at, _, event))) = self.events.peek()
            && at <= now
        {
            self.events.pop();
            match event {
                Event::Start => self.start(at),
                Event::Send { session, .. } if self.sessions[session].is_none() => {}
                Event::Send { session, request } => {
                    return Some(Due {
                        at,
                        session,
                        request,
                    });
                }
            }
        }
        None
    }

    /// The request `due` names.
    #[must_use]
    pub fn request(&self, due: Due) -> &Request {
        &self.trace[due.session].requests[due.request]
    }

    /// When a session was due and the trace had none left.
    #[must_use]
    pub fn starved_ns(&self) -> Option<u64> {
        self.starved_ns
    }

    /// A request finished at `now`: the requests of its session that waited
    /// for it come due after their delays.
    ///
    /// With a think time, one draw replaces the earliest of those delays and
    /// the others keep their offsets from it, so requests a trace sends side
    /// by side stay side by side. The draw depends only on the seed and the
    /// finished request, not on the order requests finish in, so runs that
    /// differ only in scheduling see the same think times.
    pub fn completed(&mut self, session: usize, request: usize, now: u64) {
        let Some(live) = self.sessions[session].as_mut() else {
            return;
        };
        live.unfinished -= 1;
        if self.trace[session].requests[request].warmup {
            live.warmups -= 1;
            self.warmup_done(1, now);
        }
        let Some(live) = self.sessions[session].as_mut() else {
            return;
        };
        if live.unfinished == 0 {
            self.end(session, now);
            return;
        }
        let mut ready: SmallVec<[(usize, u64); 4]> = SmallVec::new();
        let later = self.trace[session].requests.iter().enumerate();
        for (index, next) in later.skip(request + 1) {
            if next.after.contains(&request) {
                live.waiting[index] -= 1;
                if live.waiting[index] == 0 {
                    ready.push((index, next.delay_ns));
                }
            }
        }
        let think = self.think.map(|think| {
            let earliest = ready.iter().map(|&(_, delay)| delay).min();
            (
                self.think_ns(think, session, request),
                earliest.unwrap_or(0),
            )
        });
        for (next, delay) in ready {
            let delay = think
                .map_or(delay, |(drawn, earliest)| {
                    drawn.saturating_add(delay - earliest)
                })
                .max(CLIENT_TURNAROUND_NS);
            self.ready(session, next, now, delay);
        }
    }

    /// The think time after `request` of `session` finishes.
    fn think_ns(&self, think: ThinkTime, session: usize, request: usize) -> u64 {
        let key = ((session as u64) << 32) ^ request as u64;
        think.draw_ns(&mut Rng(self.seed ^ 0x5A5A_5A5A_5A5A_5A5A ^ key))
    }

    /// Sends a request whose `after` have finished `delay` after `now`, or
    /// holds it until the warm-up ends.
    fn ready(&mut self, session: usize, request: usize, now: u64, delay: u64) {
        if self.warmups > 0 && self.trace[session].requests[request].after_warmup {
            self.held.push((session, request, delay));
        } else {
            // A draw past the clock's range saturates: the turn is never sent
            // before a `stop_ns`, and never wraps to an early send.
            self.push(now.saturating_add(delay), Event::Send { session, request });
        }
    }

    /// `n` warm-up requests finished at `now`: the last one releases the
    /// requests held for the warm-up.
    fn warmup_done(&mut self, n: usize, now: u64) {
        self.warmups -= n;
        if self.warmups == 0 {
            self.open(now);
            for (session, request, delay) in std::mem::take(&mut self.held) {
                let delay = delay.max(CLIENT_TURNAROUND_NS);
                self.push(now + delay, Event::Send { session, request });
            }
        }
    }

    /// A request failed or was refused at `now`, which ends its session.
    pub fn failed(&mut self, session: usize, now: u64) {
        self.end(session, now);
    }

    /// Schedules `event`, unless the load has ended by then: with nothing
    /// left to send, a run ends when its requests in flight do.
    fn push(&mut self, at: u64, event: Event) {
        if self.stop_ns.is_some_and(|stop| at >= stop) {
            return;
        }
        self.events.push(Reverse((at, self.pushed, event)));
        self.pushed += 1;
    }

    /// When the session after the one arriving at `at` arrives, on an
    /// open-loop load.
    fn next_arrival(&mut self, at: u64) -> u64 {
        let rate = self.rate.expect("an open-loop load");
        let gap = -(1.0 - self.arrivals.unit()).ln() / rate;
        at + seconds_to_ns(gap)
    }

    /// Starts the next session of the trace, at `at`.
    fn start(&mut self, at: u64) {
        if self.rate.is_some() {
            let next = self.next_arrival(at);
            self.push(next, Event::Start);
        }
        let session = self.next_session;
        let Some(spec) = self.trace.get(session) else {
            self.starved_ns.get_or_insert(at);
            // An open-loop load has nothing left to start.
            self.events
                .retain(|Reverse((_, _, event))| *event != Event::Start);
            return;
        };
        self.next_session += 1;
        self.sessions[session] = Some(Live {
            waiting: spec.requests.iter().map(|r| r.after.len()).collect(),
            unfinished: spec.requests.len(),
            warmups: spec.requests.iter().filter(|r| r.warmup).count(),
        });
        let ready: SmallVec<[(usize, u64); 4]> = (spec.requests.iter().enumerate())
            .filter(|(_, r)| r.after.is_empty())
            .map(|(request, r)| (request, r.delay_ns))
            .collect();
        for (request, delay) in ready {
            self.ready(session, request, at, delay);
        }
    }

    /// Ends `session` at `now`. A closed-loop load starts the next in its
    /// place.
    fn end(&mut self, session: usize, now: u64) {
        let Some(live) = self.sessions[session].take() else {
            return;
        };
        // A failed session's warm-ups never finish; the client stops waiting
        // for them.
        if live.warmups > 0 {
            self.warmup_done(live.warmups, now);
        }
        if self.rate.is_none() {
            self.push(now + CLIENT_TURNAROUND_NS, Event::Start);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace;

    /// A request after the warm-up waits for every warm-up request of the
    /// trace, not just its own session's, and then for its own delay.
    #[test]
    fn a_request_after_the_warmup_waits_for_every_warmup() {
        let sessions = trace::parse(
            r#"{"requests": [{"prompt": [[1, 0, 8]], "out": 1, "warmup": true},
                             {"prompt": [[1, 0, 9]], "out": 1, "after_warmup": true, "delay": 0.5}]}
               {"requests": [{"prompt": [[2, 0, 8]], "out": 1, "after_warmup": true}]}
               {"requests": [{"prompt": [[3, 0, 8]], "out": 1, "warmup": true}]}"#,
        )
        .expect("a valid trace");
        let mut replay = Replay::new(
            sessions,
            Arrivals::Closed {
                sessions: 3,
                ramp_ns: 0,
            },
            None,
            None,
            0,
        );
        let due = |replay: &mut Replay, now| {
            std::iter::from_fn(|| replay.pop_due(now))
                .map(|d| (d.session, d.request))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            due(&mut replay, 0),
            [(0, 0), (2, 0)],
            "only the warm-ups go out"
        );
        replay.completed(0, 0, 100);
        assert!(
            due(&mut replay, 10_000_000_000).is_empty(),
            "one warm-up is still running"
        );
        replay.completed(2, 0, 200);
        assert_eq!(due(&mut replay, 201), [(1, 0)]);
        assert_eq!(
            due(&mut replay, 500_000_200),
            [(0, 1)],
            "its own delay after the warm-up"
        );
    }

    /// Two sessions whose first request releases two side-by-side requests,
    /// 0.1 s and 0.3 s after it.
    fn fan_out() -> Vec<Session> {
        let session = r#"{"requests": [
            {"prompt": [[1, 0, 10]], "out": 1},
            {"prompt": [[1, 0, 20]], "out": 1, "after": [0], "delay": 0.1},
            {"prompt": [[1, 0, 30]], "out": 1, "after": [0], "delay": 0.3}
        ]}"#;
        trace::parse(&format!("{session}\n{session}\n")).expect("a valid trace")
    }

    fn replay() -> Replay {
        let think = ThinkTime::Exponential { mean_s: 1.0 };
        let closed = Arrivals::Closed {
            sessions: 2,
            ramp_ns: 0,
        };
        let mut replay = Replay::new(fan_out(), closed, Some(think), None, 7);
        while replay.pop_due(0).is_some() {}
        replay
    }

    /// When each request of `session` comes due after its first finishes at
    /// `now`.
    fn due(replay: &mut Replay, session: usize, now: u64) -> Vec<(usize, u64)> {
        replay.completed(session, 0, now);
        std::iter::from_fn(|| replay.pop_due(u64::MAX))
            .map(|due| (due.request, due.at - now))
            .collect()
    }

    #[test]
    fn think_time_leaves_a_first_request_its_delay() {
        let trace =
            trace::parse(r#"{"requests": [{"prompt": [[1, 0, 10]], "out": 1, "delay": 0.05}]}"#)
                .expect("a valid trace");
        let think = ThinkTime::Exponential { mean_s: 1.0 };
        let closed = Arrivals::Closed {
            sessions: 1,
            ramp_ns: 0,
        };
        let mut replay = Replay::new(trace, closed, Some(think), None, 7);
        let due = replay.pop_due(u64::MAX).expect("the first request");
        assert_eq!(due.at, seconds_to_ns(0.05));
    }

    #[test]
    fn a_think_time_past_the_clock_saturates() {
        let think = ThinkTime::Exponential { mean_s: 1e300 };
        let closed = Arrivals::Closed {
            sessions: 2,
            ramp_ns: 0,
        };
        let stop = Some(seconds_to_ns(10.0));
        let mut stopped = Replay::new(fan_out(), closed, Some(think), stop, 7);
        while stopped.pop_due(0).is_some() {}
        assert!(due(&mut stopped, 0, 5).is_empty(), "past the stop");
        let mut open = Replay::new(fan_out(), closed, Some(think), None, 7);
        while open.pop_due(0).is_some() {}
        let due = due(&mut open, 0, 5);
        assert!(due.iter().all(|&(_, wait)| wait == u64::MAX - 5), "{due:?}");
    }

    #[test]
    fn think_time_keeps_side_by_side_offsets() {
        let mut replay = replay();
        let due = due(&mut replay, 0, 0);
        assert_eq!(due.len(), 2);
        assert_eq!(due[1].1 - due[0].1, seconds_to_ns(0.2));
    }

    #[test]
    fn think_time_does_not_depend_on_completion_order() {
        let (mut a, mut b) = (replay(), replay());
        let a0 = due(&mut a, 0, 0);
        let a1 = due(&mut a, 1, 5);
        let b1 = due(&mut b, 1, 0);
        let b0 = due(&mut b, 0, 5);
        assert_eq!((a0, a1), (b0, b1));
        assert_ne!(due(&mut replay(), 0, 0), due(&mut replay(), 1, 0));
    }
}
