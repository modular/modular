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
//! The simulation: a trace's requests sent through the real scheduler in
//! virtual time.
//!
//! The loop is the engine's own (engine-driver's `EngineLoop`), one turn at a
//! time: synchronous, or overlapped under `engine.overlap`. Its executor
//! moves the clock by what the step-time model says the host and the device
//! take. With nothing to run, the clock jumps to the next arrival or to the
//! time the engine's idle loop would look again. The engine itself is
//! [`EngineSim`]; this is its client.

use std::{
    sync::atomic::Ordering,
    time::{Duration, Instant, SystemTime},
};

use engine_sched::Clock;
use smallvec::SmallVec;

use crate::{
    config::{Pool, Positions, RunConfig},
    engine::{EngineSim, Finished},
    replay::{Due, Replay, Stop, ThinkTime},
    tier::TierStats,
    trace::Session,
    transfer::{CopyStats, Now},
};

/// Virtual time the scheduler may hold queued work without running a step
/// before the run is called stuck.
const STALL_LIMIT_NS: u64 = 600_000_000_000;

/// The clock the scheduler and the loop decide on. It moves only when the
/// simulation moves it.
#[derive(Clone, Debug)]
pub(crate) struct SimClock {
    pub(crate) epoch: Instant,
    pub(crate) ns: Now,
}

impl SimClock {
    pub(crate) fn at(&self, ns: u64) -> Instant {
        self.epoch + Duration::from_nanos(ns)
    }
}

impl Clock for SimClock {
    fn now(&self) -> Instant {
        self.at(self.ns.load(Ordering::Relaxed))
    }

    fn system_now(&self) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_nanos(self.ns.load(Ordering::Relaxed))
    }
}

/// What became of one request.
#[derive(Debug)]
pub(crate) struct Record {
    /// The level of a sweep it was sent in.
    pub(crate) level: usize,
    pub(crate) session: usize,
    pub(crate) request: usize,
    pub(crate) sent_ns: u64,
    /// When a batch first carried it.
    pub(crate) scheduled_ns: Option<u64>,
    pub(crate) first_token_ns: Option<u64>,
    pub(crate) done_ns: u64,
    pub(crate) prompt_tokens: usize,
    /// Prompt tokens the prefix cache held when it was first scheduled.
    pub(crate) cached_tokens: usize,
    pub(crate) output_tokens: usize,
    /// Nanoseconds from each output token after the first to the one before
    /// it. A step that delivers several tokens of a row at once gives its
    /// first token the whole gap and the rest none: the client waits out the
    /// gap once, for the step's chunk.
    pub(crate) token_gaps_ns: Vec<u64>,
    /// Times the scheduler took its KV pages for another request, by the
    /// scheduler's own count.
    pub(crate) preemptions: u32,
    /// Tokens whose KV it computed a second time. A preempted request whose
    /// pages were still cached when it came back computes none again.
    pub(crate) recomputed_tokens: usize,
    /// Prompt tokens loaded from the host or disk tier before it was first
    /// scheduled: the part of `cached_tokens` the tier served.
    pub(crate) tier_tokens: usize,
    /// Loads from the tier it waited on, and the nanoseconds from each one's
    /// start to the poll that saw it end, summed.
    pub(crate) onloads: u32,
    pub(crate) onload_ns: u64,
    pub(crate) outcome: Outcome,
}

impl Record {
    pub(crate) fn sent(
        session: usize,
        request: usize,
        sent_ns: u64,
        prompt_tokens: usize,
        level: usize,
    ) -> Self {
        Self {
            level,
            session,
            request,
            sent_ns,
            scheduled_ns: None,
            first_token_ns: None,
            done_ns: sent_ns,
            prompt_tokens,
            cached_tokens: 0,
            output_tokens: 0,
            preemptions: 0,
            recomputed_tokens: 0,
            tier_tokens: 0,
            onloads: 0,
            onload_ns: 0,
            token_gaps_ns: Vec::new(),
            outcome: Outcome::Completed,
        }
    }
}

#[derive(Debug)]
pub(crate) enum Outcome {
    Completed,
    /// In flight when the benchmark window closed: the client cancelled it.
    Cancelled,
    /// The scheduler failed it, for this reason.
    Failed(String),
    /// It never reached the scheduler: `queue_full` or `too_long`.
    Rejected(&'static str),
}

/// The steps of one kind the run took.
#[derive(Debug, Default)]
pub(crate) struct Steps {
    pub(crate) count: u64,
    pub(crate) busy_ns: u64,
    pub(crate) rows: u64,
    pub(crate) tokens: u64,
    /// Steps larger than any the step times were fitted on.
    pub(crate) extrapolated: u64,
}

/// What one replica ran in one step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplicaStep {
    /// Rows that fed one token after a computed context.
    pub decode_rows: usize,
    /// Rows that fed prompt tokens.
    pub prefill_rows: usize,
    /// Prompt tokens computed.
    pub prefill_tokens: usize,
    /// Prompt tokens the prefix cache held for the rows scheduled for the
    /// first time.
    pub hit_tokens: usize,
    /// Output tokens the step delivered.
    pub output_tokens: usize,
    /// How long the replica's own share of the step took; it stalled for the
    /// rest of the step on the slowest replica.
    pub busy_ns: u64,
}

impl ReplicaStep {
    /// Tokens the step fed through the model: the prompt tokens, and one a
    /// decode row.
    #[must_use]
    pub fn input_tokens(&self) -> usize {
        self.prefill_tokens + self.decode_rows
    }

    /// Whether two replica steps ran the same rows and tokens, whatever
    /// their times.
    #[must_use]
    pub fn same_work(&self, other: &Self) -> bool {
        Self {
            busy_ns: 0,
            ..*self
        } == Self {
            busy_ns: 0,
            ..*other
        }
    }
}

/// One step the engine ran.
#[derive(Clone, Debug)]
pub struct StepRecord {
    /// When it started, in nanoseconds from the run's start.
    pub at_ns: u64,
    /// How long it ran.
    pub took_ns: u64,
    /// Per attention replica, in replica order.
    pub replicas: SmallVec<[ReplicaStep; 8]>,
    /// Requests the scheduler held but no batch had carried yet, after the
    /// step was built.
    pub queued: usize,
    /// Requests the scheduler held, queued or running, after the step was
    /// built.
    pub in_flight: usize,
    /// Requests the step ended.
    pub finished: usize,
    /// Each row's trace session and request, cached tokens, tokens fed
    /// (a decode row's drafts included), and 1 for a prompt row, else 0.
    pub rows: Vec<[usize; 5]>,
    /// Drafts a verify step checks per row.
    pub k: usize,
    /// How the overlap loop ran it; `None` in the synchronous loop.
    pub overlapped: Option<Overlapped>,
}

/// How the overlap loop ran one step, as the engine's step log says it. The
/// step's `took_ns` then runs from the previous retire to its own, and its
/// `at_ns` is its launch.
#[derive(Clone, Copy, Debug)]
pub struct Overlapped {
    /// How long its launch call took.
    pub launch_ns: u64,
    /// When its retire returned.
    pub end_ns: u64,
    /// Where the loop retired it: `pipelined` after the next launch, else
    /// `drain`.
    pub retire: &'static str,
}

impl StepRecord {
    /// The step's totals over its replicas.
    #[must_use]
    pub fn total(&self) -> ReplicaStep {
        self.replicas
            .iter()
            .fold(ReplicaStep::default(), |sum, r| ReplicaStep {
                decode_rows: sum.decode_rows + r.decode_rows,
                prefill_rows: sum.prefill_rows + r.prefill_rows,
                prefill_tokens: sum.prefill_tokens + r.prefill_tokens,
                hit_tokens: sum.hit_tokens + r.hit_tokens,
                output_tokens: sum.output_tokens + r.output_tokens,
                busy_ns: sum.busy_ns + r.busy_ns,
            })
    }

    /// How long each replica stalled on the slowest one, in replica order.
    pub fn stalls_ns(&self) -> impl Iterator<Item = u64> + '_ {
        (self.replicas.iter()).map(|r| self.took_ns.saturating_sub(r.busy_ns))
    }
}

/// A finished run.
#[derive(Debug)]
pub struct Run {
    pub(crate) pool: Pool,
    /// Attention replicas the engine ran.
    pub(crate) replicas: usize,
    /// Devices the engine spans.
    pub(crate) devices: usize,
    /// Rows a step may carry, across every replica.
    pub(crate) max_batch_size: usize,
    /// Prompt tokens a step may compute, across every replica.
    pub(crate) prefill_token_budget: usize,
    pub(crate) records: Vec<Record>,
    /// Every step, in order.
    pub(crate) step_log: Vec<StepRecord>,
    pub(crate) decode: Steps,
    pub(crate) prefill: Steps,
    /// When the last request finished.
    pub(crate) end_ns: u64,
    /// Requests the scheduler held, summed over every nanosecond of the run.
    pub(crate) in_flight_ns: u128,
    /// When a session was due and the trace had none left.
    pub(crate) starved_ns: Option<u64>,
    /// The cross-replica prefix copies the side-stream copier ran.
    pub(crate) peer_copies: CopyStats,
    /// Bytes of every cross-replica prefix copy, summed over the destination
    /// devices: the side-stream ones in `peer_copies` and the inline ones an
    /// admission that also loads from the tier makes with the step's page ops.
    pub(crate) peer_copy_bytes: u64,
    /// What moved through the host tier, when the run served one.
    pub(crate) tier: Option<TierStats>,
    /// Peer copies still holding their pins when the run ended.
    pub(crate) unsettled_peer_copies: usize,
    /// Rows of verify steps, and the drafts they accepted.
    pub(crate) verify_rows: u64,
    pub(crate) accepted_drafts: u64,
    /// The per-position shares verify rows drew from, by span of a request's
    /// verify steps; empty without speculative decoding.
    pub(crate) acceptance: Positions,
    /// Each level's benchmark window, `[open, close)`, by level.
    pub(crate) windows: Vec<Window>,
}

/// One level's benchmark window.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Window {
    pub(crate) concurrency: usize,
    pub(crate) open_ns: u64,
    pub(crate) close_ns: u64,
}

impl Run {
    /// Every step the engine ran, in order.
    #[must_use]
    pub fn steps(&self) -> &[StepRecord] {
        &self.step_log
    }

    /// Checks what every run must hold, whatever the flags: every request
    /// the scheduler took completes with the tokens it asked for, a step
    /// stays within the batch size and the prefill budget, and no request
    /// sees its first token before it is first scheduled, and no peer copy
    /// still pins its pages once the run ends.
    pub fn check_invariants(&self) -> Result<(), String> {
        for r in &self.records {
            let who = format!("session {} request {}", r.session, r.request);
            match &r.outcome {
                Outcome::Completed | Outcome::Cancelled => {}
                Outcome::Failed(why) => return Err(format!("{who} failed: {why}")),
                Outcome::Rejected(why) => return Err(format!("{who} was rejected: {why}")),
            }
            if let (Some(scheduled), Some(first)) = (r.scheduled_ns, r.first_token_ns)
                && first < scheduled
            {
                return Err(format!("{who} got a token before it was scheduled"));
            }
            if r.token_gaps_ns.len() + 1 != r.output_tokens.max(1) {
                return Err(format!(
                    "{who}: {} gaps between {} tokens",
                    r.token_gaps_ns.len(),
                    r.output_tokens
                ));
            }
        }
        if self.unsettled_peer_copies > 0 {
            return Err(format!(
                "{} peer copies still hold their pins after the run",
                self.unsettled_peer_copies
            ));
        }
        for (i, step) in self.step_log.iter().enumerate() {
            let total = step.total();
            let rows = total.decode_rows + total.prefill_rows;
            if rows == 0 || rows > self.max_batch_size {
                return Err(format!(
                    "step {}: {rows} rows, outside 1..={}",
                    i + 1,
                    self.max_batch_size
                ));
            }
            if total.prefill_tokens > self.prefill_token_budget {
                return Err(format!(
                    "step {}: {} prompt tokens, over the budget of {}",
                    i + 1,
                    total.prefill_tokens,
                    self.prefill_token_budget
                ));
            }
        }
        Ok(())
    }
}

/// One simulated run of a trace, or of a sweep of traces, under a
/// configuration.
pub struct Sim {
    engine: EngineSim,
    /// The levels still to run, next first.
    levels: std::vec::IntoIter<(crate::replay::Arrivals, Option<u64>, Vec<Session>)>,
    benchmark: bool,
    think: Option<ThinkTime>,
    seed: u64,
}

impl Sim {
    pub fn new(config: &RunConfig, trace: Vec<Session>) -> Result<Self, String> {
        Self::sweep(config, vec![trace])
    }

    /// A run of each level's trace in turn, `traces` in the order of
    /// `load.levels` (one trace without levels).
    pub fn sweep(config: &RunConfig, traces: Vec<Vec<Session>>) -> Result<Self, String> {
        let plan = config.load.plan();
        if plan.len() != traces.len() {
            return Err(format!(
                "{} traces for {} load levels",
                traces.len(),
                plan.len()
            ));
        }
        let levels: Vec<_> = (plan.into_iter().zip(traces))
            .map(|((arrivals, stop), trace)| (arrivals, stop, trace))
            .collect();
        Ok(Self {
            engine: EngineSim::new(config)?,
            levels: levels.into_iter(),
            benchmark: config.load.benchmark(),
            think: config.load.think_time,
            seed: config.seed,
        })
    }

    /// Runs every level to its end.
    pub fn run(mut self) -> Result<Run, String> {
        let mut first = true;
        while let Some((arrivals, stop, trace)) = self.levels.next() {
            if !first {
                self.engine.reset_prefix_cache();
                self.engine.level += 1;
            }
            first = false;
            let stop = match (self.benchmark, stop) {
                (true, Some(window)) => Stop::Window(window),
                (_, stop) => Stop::At(stop),
            };
            let replay = Replay::starting(
                trace,
                arrivals,
                self.think,
                self.engine.now(),
                stop,
                self.seed,
            );
            self.run_level(replay)?;
        }
        Ok(self.engine.close())
    }

    fn run_level(&mut self, mut replay: Replay) -> Result<(), String> {
        let engine = &mut self.engine;
        let mut last_step = engine.now();
        let mut spins = 0_u32;
        let mut cancelled = false;
        loop {
            while let Some(due) = replay.pop_due(engine.now()) {
                send(engine, &mut replay, due);
            }
            let deadline = (self.benchmark && !cancelled)
                .then(|| replay.window().map(|(_, close)| close))
                .flatten();
            let now = engine.now();
            if deadline.is_some_and(|close| now >= close) {
                engine.cancel_all(now);
                cancelled = true;
            }
            if engine.turn() {
                notify(engine, &mut replay);
                last_step = engine.now();
                spins = 0;
                continue;
            }
            let retry = engine.idle();
            notify(engine, &mut replay);
            let arrival = replay.next_at();
            let deadline = deadline.filter(|_| engine.in_flight() > 0);
            let Some(wake) = arrival.into_iter().chain(retry).chain(deadline).min() else {
                break;
            };
            // A deadline already due is retried at once, as the engine does;
            // one that never clears would spin here forever.
            let now = engine.now();
            spins = if wake <= now { spins + 1 } else { 0 };
            let stuck = arrival.is_none() && now.saturating_sub(last_step) > STALL_LIMIT_NS;
            if spins > 1_000 || stuck {
                return Err(engine.stalled());
            }
            engine.set_now(wake);
        }
        if engine.in_flight() > 0 {
            return Err(engine.stalled());
        }
        if let Some(left) = replay.unopened() {
            return Err(format!(
                "the window never opened: {left} warm-up requests never finished; every one must \
                 sit in a session the run starts"
            ));
        }
        if let Some((open_ns, close_ns)) = replay.window() {
            let concurrency = match replay.arrivals() {
                crate::replay::Arrivals::Closed { sessions, .. } => sessions,
                crate::replay::Arrivals::Open { .. } => 0,
            };
            engine.books().run.windows.push(Window {
                concurrency,
                open_ns,
                close_ns,
            });
        }
        let mut books = engine.books();
        if books.run.starved_ns.is_none() {
            books.run.starved_ns = replay.starved_ns();
        }
        Ok(())
    }
}

/// Sends one request of the trace to the engine. It came due at `due.at`,
/// which is before now when a step was running.
fn send(engine: &mut EngineSim, replay: &mut Replay, due: Due) {
    let spec = replay.request(due);
    let refused = match engine.build(spec, due.session, due.request, due.at) {
        Ok((request, record)) => engine.enqueue(request, record).err(),
        Err((why, mut record)) => {
            record.outcome = Outcome::Rejected(why);
            Some(record)
        }
    };
    if let Some(record) = refused {
        engine.refuse(*record);
        replay.failed(due.session, engine.now());
    }
}

fn notify(engine: &mut EngineSim, replay: &mut Replay) {
    for Finished {
        session,
        request,
        at,
        ok,
        ..
    } in engine.take_finished()
    {
        if ok {
            replay.completed(session, request, at);
        } else {
            replay.failed(session, at);
        }
    }
}

pub(crate) fn ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

#[allow(clippy::cast_precision_loss)] // a run is far shorter than 2^53 ns
pub(crate) fn seconds(ns: u64) -> f64 {
    ns as f64 / 1e9
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{config::Speculative, trace};

    /// A lone session through the real scheduler, timed by hand: a prompt
    /// that fits one prefill step yields its first token when that step ends
    /// and one more per decode step, and the follow-up turn reuses the pages
    /// the first one left in the prefix cache.
    #[test]
    fn a_lone_session_takes_the_steps_its_requests_need() {
        let config = RunConfig::from_value(
            json!({
                "artifact": "testdata/artifacts/gemma-4-31B-it.json",
                "artifact_patch": {"engine_config": {"max_batch_size": 8, "max_length": 4096}},
                "kv_pool_gib": 8,
                "step_time": {"decode": {"fixed_ms": 10}, "prefill": {"fixed_ms": 100}},
                "load": {"concurrency": 1},
            }),
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")),
        )
        .expect("a valid configuration");
        let trace = trace::parse(
            r#"{"requests": [
                {"prompt": [[0, 0, 300]], "out": 5},
                {"prompt": [[0, 0, 300], [1, 0, 200]], "out": 3, "delay": 1.0}
            ]}"#,
        )
        .expect("a valid trace");

        let run = Sim::new(&config, trace)
            .expect("the scheduler builds")
            .run()
            .expect("the run ends");

        let ms = |ns: u64| ns / 1_000_000;
        let [first, second] = &run.records[..] else {
            panic!("two requests, got {:?}", run.records)
        };
        assert!(matches!(first.outcome, Outcome::Completed));
        assert_eq!(first.output_tokens, 5);
        assert_eq!(first.cached_tokens, 0);
        assert_eq!(first.first_token_ns.map(ms), Some(100), "one prefill step");
        assert_eq!(ms(first.done_ns), 140, "then a decode step per token");

        assert_eq!(ms(second.sent_ns), 1_140, "a second after the first ends");
        assert!(
            (128..300).contains(&second.cached_tokens),
            "the first turn's whole pages are reused, got {}",
            second.cached_tokens
        );
        assert_eq!(second.first_token_ns.map(ms), Some(1_240));
        assert_eq!(ms(second.done_ns), 1_260);
        assert_eq!((run.prefill.count, run.decode.count), (2, 6));
    }

    /// The step log records each row's shape: the prompt step of the first
    /// turn, then one decode row a step on a context one token longer each
    /// time, then the second turn's prompt on top of its cached pages.
    #[test]
    fn the_step_log_records_each_rows_cache_tokens_fed_and_phase() {
        let config = gemma(&json!({"concurrency": 1}), &json!({}));
        let trace = trace::parse(
            r#"{"requests": [
                {"prompt": [[0, 0, 300]], "out": 5},
                {"prompt": [[0, 0, 300], [1, 0, 200]], "out": 3}
            ]}"#,
        )
        .expect("a valid trace");
        let run = Sim::new(&config, trace)
            .expect("the scheduler builds")
            .run()
            .expect("the run ends");

        let rows: Vec<&[[usize; 5]]> = run.steps().iter().map(|s| &s.rows[..]).collect();
        assert_eq!(rows[0], [[0, 0, 0, 300, 1]], "the first prompt, whole");
        for (i, step) in rows[1..5].iter().enumerate() {
            assert_eq!(*step, [[0, 0, 300 + i, 1, 0]], "decode step {i}");
        }
        let &[[0, 1, cached, fed, 1]] = rows[5] else {
            panic!("the second prompt, got {:?}", rows[5])
        };
        assert!(cached >= 128 && cached + fed == 500, "{cached} + {fed}");
    }

    fn gemma(load: &serde_json::Value, engine: &serde_json::Value) -> RunConfig {
        RunConfig::from_value(
            json!({
                "artifact": "testdata/artifacts/gemma-4-31B-it.json",
                "artifact_patch": {"engine_config": {"max_batch_size": 8, "max_length": 8192}},
                "kv_pool_gib": 8,
                "engine": engine,
                "step_time": {"decode": {"fixed_ms": 10}, "prefill": {"fixed_ms": 100}},
                "load": load,
            }),
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")),
        )
        .expect("a valid configuration")
    }

    /// With overlap the loop builds each step while the one ahead of it is in
    /// flight, so a prompt that arrives 5 ms into a 10 ms decode step waits
    /// out that step and the one already built behind it before its 100 ms
    /// prefill; without, only the first.
    #[test]
    fn with_overlap_a_prompt_waits_behind_the_step_already_built() {
        let ttft = |overlap: bool| {
            let config = gemma(&json!({"concurrency": 2}), &json!({"overlap": overlap}));
            let trace = trace::parse(
                r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 40}]}
                   {"requests": [{"prompt": [[1, 0, 300]], "out": 2, "delay": 0.125}]}"#,
            )
            .expect("a valid trace");
            let run = Sim::new(&config, trace)
                .expect("the scheduler builds")
                .run()
                .expect("the run ends");
            let late = run
                .records
                .iter()
                .find(|r| r.session == 1)
                .expect("its request");
            (late.first_token_ns.expect("a first token") - late.sent_ns) / 1_000_000
        };
        assert_eq!(ttft(false), 105, "the rest of the step, then the prefill");
        assert_eq!(ttft(true), 115, "and the decode step built behind it");
    }

    /// A Gemma run of `trace` with up to `seats` rows a step, these engine
    /// flags, a host turn of `turn_ms` before each launch, a decode step one
    /// graph of a 4 ms launch and 10 ms on the device, and a prompt step
    /// 100 ms on the device.
    fn timed_run(seats: usize, engine: &serde_json::Value, turn_ms: f64, trace: &str) -> Run {
        let shape = |device_ms: f64, launch_ms: f64| {
            json!([{"at": 1, "cached": 0, "device_ms": device_ms, "kernels": 1,
                    "launch_ms": launch_ms}])
        };
        let config = RunConfig::from_value(
            json!({
                "artifact": "testdata/artifacts/gemma-4-31B-it.json",
                "artifact_patch": {"engine_config": {"max_batch_size": seats, "max_length": 8192}},
                "kv_pool_gib": 8,
                "engine": engine,
                "step_time": {
                    "shapes": {"decode": shape(10.0, 4.0), "prefill": shape(100.0, 0.0)},
                    "host_ms": {"decode": turn_ms, "prefill": turn_ms},
                },
                "load": {"concurrency": 2},
            }),
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")),
        )
        .expect("a valid configuration");
        let trace = trace::parse(trace).expect("a valid trace");
        Sim::new(&config, trace)
            .expect("the scheduler builds")
            .run()
            .expect("the run ends")
    }

    fn rounded_ms(ns: u64) -> u64 {
        (ns + 500_000) / 1_000_000
    }

    /// Under overlap the host launches a step while the step ahead of it is
    /// on the device, so a decode step takes its 10 ms on the device, not the
    /// synchronous loop's 4 ms launch and 10 ms forward, until the host's
    /// turn and launch outlast the step ahead: at a 7 ms turn the host sets
    /// the pace.
    #[test]
    fn with_overlap_a_launch_hides_behind_the_step_on_the_device() {
        let decode_ms = |overlap: bool, turn_ms: f64| -> Vec<u64> {
            let run = timed_run(
                8,
                &json!({"overlap": overlap}),
                turn_ms,
                r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 20}]}"#,
            );
            (run.steps().iter())
                .filter(|s| s.total().prefill_rows == 0)
                .map(|s| rounded_ms(s.took_ns))
                .collect()
        };
        let sync = decode_ms(false, 0.0);
        assert!(sync.iter().all(|&ms| ms == 14), "{sync:?}");
        // The last step, retired by the tail drain, has no launch behind it.
        for (turn_ms, step_ms) in [(0.0, 10), (3.0, 10), (7.0, 11)] {
            let overlapped = decode_ms(true, turn_ms);
            assert!(
                overlapped[2..overlapped.len() - 1]
                    .iter()
                    .all(|&ms| ms == step_ms),
                "turn {turn_ms} ms: {overlapped:?}"
            );
        }
    }

    /// When a full decode step ends a row and no prompt is queued, the
    /// overlap loop launches the replacement prompt as soon as it arrives:
    /// it holds no device time for it.
    #[test]
    fn with_overlap_a_finished_row_leaves_the_device_busy() {
        let run = timed_run(
            2,
            &json!({"overlap": true}),
            0.0,
            r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 5},
                             {"prompt": [[0, 0, 300], [2, 0, 40]], "out": 5, "delay": 0.05}]}
               {"requests": [{"prompt": [[1, 0, 300]], "out": 40}]}"#,
        );
        let steps = run.steps();
        let longest_idle_ms = (steps.windows(2))
            .map(|w| {
                let end = w[0].overlapped.expect("an overlapped step").end_ns;
                rounded_ms(w[1].at_ns.saturating_sub(end))
            })
            .max()
            .expect("steps");
        assert_eq!(longest_idle_ms, 0);
    }

    /// The benchmark client's window: a request sent in it that finishes by
    /// its close counts, one still running then is cancelled and counts
    /// nowhere, and the duration runs from the first counted submit to the
    /// last counted completion.
    #[test]
    fn a_request_straddling_the_deadline_is_cancelled_and_not_counted() {
        let config = gemma(
            &json!({"concurrency": 2, "duration_s": 1.0, "deadline_cancels": true}),
            &json!({}),
        );
        config.validate().expect("runnable");
        // 100 ms prefill then 10 ms a token: 0.14 s and 2.09 s.
        let trace = trace::parse(
            r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 5}]}
               {"requests": [{"prompt": [[1, 0, 300]], "out": 200}]}"#,
        )
        .expect("a valid trace");
        let run = Sim::new(&config, trace)
            .expect("the scheduler builds")
            .run()
            .expect("the run ends");
        run.check_invariants().expect("invariants");
        let level = &crate::report::levels(&run)[0];
        assert_eq!(level["completed"], 1, "{level}");
        assert_eq!(level["cancelled"], 1, "{level}");
        let duration = level["duration_s"].as_f64().expect("a duration");
        assert!((duration - 0.14).abs() < 1e-6, "{duration}");
        assert!(
            run.records
                .iter()
                .any(|r| matches!(r.outcome, Outcome::Cancelled))
        );
    }

    /// A sweep resets the engine's prefix cache before each level, as the
    /// benchmark's `/reset_prefix_cache` does. On a complete engine the reset
    /// clears the host tier too (`UnifiedKvCache::reset_prefix_cache`), so a
    /// prompt the tier served in level 0 misses in level 1.
    #[test]
    fn a_later_level_starts_with_the_engines_reset_caches() {
        let level = json!({"concurrency": 1, "duration_s": 5.0, "trace": "unused"});
        let config = gemma(
            &json!({"levels": [level, level]}),
            &json!({"host_offload_max_gb": 64, "disk_offload_max_gb": 0}),
        );
        config.validate().expect("runnable");
        // Level 0's middle prompts push the first one's pages out to the tier,
        // and its last sends the first one again.
        let first = r#"{"prompt": [[0, 0, 2000]], "out": 4}"#;
        let level0 = (1..=16)
            .map(|stream| format!(r#"{{"prompt": [[{stream}, 0, 1500]], "out": 4}}"#))
            .fold(first.to_owned(), |trace, request| trace + ", " + &request);
        let level0 = trace::parse(&format!(r#"{{"requests": [{level0}, {first}]}}"#))
            .expect("a valid trace");
        let level1 = trace::parse(&format!(r#"{{"requests": [{first}]}}"#)).expect("a trace");
        let run = Sim::sweep(&config, vec![level0, level1])
            .expect("the scheduler builds")
            .run()
            .expect("the run ends");
        let level0: Vec<_> = run.records.iter().filter(|r| r.level == 0).collect();
        let again = level0.last().expect("requests");
        assert!(again.tier_tokens >= 1_024, "the tier served it: {again:?}");
        let level1 = run
            .records
            .iter()
            .find(|r| r.level == 1)
            .expect("a request");
        assert_eq!(
            (level1.cached_tokens, level1.tier_tokens),
            (0, 0),
            "{level1:?}"
        );
        assert_eq!(run.windows.len(), 2);
    }

    /// A Gemma deployment that verifies 3 MTP drafts a step, with
    /// `acceptance` when set.
    fn speculative_config(acceptance: Option<[f64; 3]>) -> Result<RunConfig, String> {
        let mut config = json!({
            "artifact": "testdata/artifacts/gemma-4-31B-it.json",
            "artifact_patch": {"engine_config": {
                "max_batch_size": 8, "max_length": 4096,
                "speculative": {
                    "speculative_method": "mtp", "num_speculative_tokens": 3,
                    "draft_query_len": 1, "proposer": "sequential", "verify_widths": [3],
                    "draft_proposal": "argmax", "acceptance_mode": "stochastic",
                    "reasoning_parser": null, "verify_takes_prefill_rows": false,
                    "verify_commits_long_rows": false, "successor_replay": false,
                },
            }},
            "kv_pool_gib": 8,
            "step_time": {"decode": {"fixed_ms": 10}, "prefill": {"fixed_ms": 100}},
            "load": {"concurrency": 1},
        });
        if let Some(acceptance) = acceptance {
            config["speculative"] = json!({"acceptance": acceptance});
        }
        RunConfig::from_value(config, std::path::Path::new(env!("CARGO_MANIFEST_DIR")))
    }

    /// A speculative artifact runs only with the acceptance its verify steps
    /// draw from: left out, the run is refused rather than accepting nothing.
    #[test]
    fn a_speculative_artifact_needs_its_acceptance() {
        let config = speculative_config(None).expect("a valid configuration");
        let trace = trace::parse(r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 13}]}"#)
            .expect("a valid trace");
        let err = Sim::new(&config, trace).err().expect("refused");
        assert!(err.contains("speculative.acceptance"), "{err}");
    }

    /// Each verify step delivers a row its accepted drafts and one token
    /// more: every draft accepted, 12 tokens after the first take 3 steps;
    /// none accepted, 12.
    #[test]
    fn a_verify_step_delivers_its_accepted_drafts() {
        for (acceptance, verify_steps) in [([1.0; 3], 3), ([0.0; 3], 12)] {
            let config = speculative_config(Some(acceptance)).expect("a valid configuration");
            let trace = trace::parse(r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 13}]}"#)
                .expect("a valid trace");
            let run = Sim::new(&config, trace)
                .expect("the scheduler builds")
                .run()
                .expect("the run ends");
            let [request] = &run.records[..] else {
                panic!("one request, got {:?}", run.records)
            };
            assert_eq!(request.output_tokens, 13);
            assert_eq!((run.prefill.count, run.decode.count), (1, verify_steps));
            assert_eq!(run.verify_rows, verify_steps);
        }
    }

    /// A verify step draws from the span of its position in the request:
    /// the first accepts every draft, every later one none. The 5-token
    /// request's 4 tokens after the first take one verify step; the 13-token
    /// one's 12 take 1 + 8.
    #[test]
    fn a_verify_step_draws_from_the_span_of_its_position() {
        let span = |share: f64, before: Option<usize>| Speculative {
            acceptance: Some(vec![share; 3]),
            before_step: before,
            ..Speculative::default()
        };
        let spanned = |positions| {
            let mut config = speculative_config(None).expect("a valid configuration");
            config.speculative = Some(Speculative {
                positions,
                ..Speculative::default()
            });
            config
        };
        let trace = trace::parse(
            r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 5}, {"prompt": [[1, 0, 300]], "out": 13}]}"#,
        )
        .expect("a valid trace");
        let run = Sim::new(&spanned(vec![span(1.0, Some(1)), span(0.0, None)]), trace)
            .expect("the scheduler builds")
            .run()
            .expect("the run ends");
        assert_eq!((run.verify_rows, run.accepted_drafts), (10, 6));
        let err = refusal(&spanned(vec![span(0.0, None), span(1.0, Some(1))]));
        assert!(err.starts_with("speculative.positions:"), "{err}");
    }

    /// With overlap on a speculative artifact the loop drains a prompt step
    /// the queue cannot fill before building the next, so a prompt two
    /// steps long runs its chunks back to back, though another session
    /// decodes beside it.
    #[test]
    fn with_overlap_a_two_chunk_prompt_runs_its_chunks_back_to_back() {
        let mut config = speculative_config(Some([0.5; 3])).expect("a valid configuration");
        config.engine.overlap = true;
        config.load.concurrency = Some(2);
        if let Some(patch) = config.artifact_patch.as_mut() {
            patch["engine_config"]["prefill_token_budget"] = json!(512);
        }
        let trace = trace::parse(
            r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 60}]}
               {"requests": [{"prompt": [[1, 0, 1000]], "out": 4, "delay": 0.25}]}"#,
        )
        .expect("a valid trace");
        let run = Sim::new(&config, trace)
            .expect("the scheduler builds")
            .run()
            .expect("the run ends");
        let chunks: Vec<usize> = (run.steps().iter().enumerate())
            .filter(|(_, s)| s.rows.iter().any(|r| r[0] == 1 && r[4] == 1))
            .map(|(i, _)| i)
            .collect();
        let [first, second] = chunks[..] else {
            panic!("two chunks, got steps {chunks:?}")
        };
        assert_eq!(second, first + 1, "no decode step between the chunks");
    }

    /// The Gemma MTP deployment with `speculative` set to these fields.
    fn speculative_with(acceptance: Option<Vec<f64>>, tokens: Option<f64>) -> RunConfig {
        let mut config = speculative_config(None).expect("a valid configuration");
        config.speculative = Some(Speculative {
            acceptance,
            tokens_per_verify_row: tokens,
            ..Speculative::default()
        });
        config
    }

    fn refusal(config: &RunConfig) -> String {
        let trace = trace::parse(r#"{"requests": [{"prompt": [[0, 0, 300]], "out": 13}]}"#)
            .expect("a valid trace");
        config
            .validate()
            .and_then(|()| Sim::new(config, trace).map(drop))
            .expect_err("refused")
    }

    /// Measured shares and an assumed mean are two sources of one number:
    /// both, or neither, is refused, naming which is which.
    #[test]
    fn a_speculative_run_takes_exactly_one_acceptance_source() {
        let neither = speculative_config(None).expect("a valid configuration");
        for config in [
            speculative_with(Some(vec![0.8, 0.6, 0.4]), Some(3.0)),
            speculative_with(None, None),
            neither,
        ] {
            let err = refusal(&config);
            for name in [
                "acceptance`, the measured",
                "tokens_per_verify_row`, an assumed",
            ] {
                assert!(err.contains(name), "{err}");
            }
        }
    }

    /// A verify row of 3 drafts yields 1 to 4 tokens.
    #[test]
    fn an_assumed_mean_outside_one_to_k_plus_one_is_refused() {
        for mean in [0.9, 4.01, f64::NAN] {
            let err = refusal(&speculative_with(None, Some(mean)));
            assert!(
                err.starts_with("speculative.tokens_per_verify_row:"),
                "{err}"
            );
        }
    }

    /// A run on an assumed mean realizes about that mean over many verify
    /// rows. The tolerance of 0.05 is about three standard errors of the
    /// seeded draw over some 4000 rows, plus the few rows at a request's end
    /// that verify fewer drafts.
    #[test]
    #[allow(clippy::cast_precision_loss)] // counts far below 2^53
    fn an_assumed_mean_is_realized_on_long_outputs() {
        let config = speculative_with(None, Some(3.0));
        let request = r#"{"prompt": [[0, 0, 300]], "out": 3000}"#;
        let trace = trace::parse(&format!(r#"{{"requests": [{}]}}"#, [request; 4].join(",")))
            .expect("a valid trace");
        let run = Sim::new(&config, trace)
            .expect("the scheduler builds")
            .run()
            .expect("the run ends");
        let realized = 1.0 + run.accepted_drafts as f64 / run.verify_rows as f64;
        assert!(run.verify_rows > 3000, "{}", run.verify_rows);
        assert!((realized - 3.0).abs() < 0.05, "{realized}");
    }
}
