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
//! The loop is the engine's synchronous one: construct a batch, run it,
//! commit it. Running it means asking the step-time model how long the device
//! takes and moving the clock by that. With nothing to run, the clock jumps to
//! the next arrival or to the time the engine's idle loop would look again.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

use engine_core::{
    AsyncTokenStream,
    ready_batch::ReadyBatch,
    request::{Request, RequestId},
};
use engine_kv::{TierBackend, UnifiedKvCache};
use engine_sched::{Clock, RequestManager, Scheduler};
use smallvec::SmallVec;

use crate::{
    config::{Pool, RunConfig},
    model::{SpecSim, StepTime, forward},
    replay::{Due, Replay},
    tier::{SimTier, SimTierStore, TierStats},
    trace::{Session, seconds_to_ns},
    transfer::{CopyStats, Now, SimCopier},
};

/// How long the engine's idle loop waits before it constructs again with work
/// queued that it could not schedule: `UNSCHEDULABLE_RETRY` of engine-driver's
/// `engine_loop.rs`.
const UNSCHEDULABLE_RETRY: Duration = Duration::from_millis(10);

/// How long the engine's idle loop waits before it polls the KV cache again
/// while a tier save or load is outstanding: `OFFLOAD_POLL_RETRY` of
/// engine-driver's `engine_loop.rs`. A tier load lands on this poll too.
const OFFLOAD_POLL_RETRY: Duration = Duration::from_millis(10);

/// How long the idle loop waits before it polls again while a peer copy (or a
/// disaggregated import) is landing: `IMPORT_POLL_RETRY` of `engine_loop.rs`.
/// A landing has no callback, so this interval is on the waiting request's
/// TTFT.
const IMPORT_POLL_RETRY: Duration = Duration::from_millis(1);

/// Virtual time the scheduler may hold queued work without running a step
/// before the run is called stuck.
const STALL_LIMIT_NS: u64 = 600_000_000_000;

/// The clock the scheduler decides on. It moves only when the simulation
/// moves it.
#[derive(Debug)]
struct SimClock {
    epoch: Instant,
    ns: Now,
}

impl SimClock {
    fn at(&self, ns: u64) -> Instant {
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

#[derive(Debug)]
pub(crate) enum Outcome {
    Completed,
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
                Outcome::Completed => {}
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

/// A request the scheduler holds.
#[derive(Debug)]
struct Flight {
    record: Record,
    stream: Arc<AsyncTokenStream>,
    /// Tokens whose KV its steps so far have computed or found cached.
    kv_tokens: usize,
    /// When its last output token arrived.
    last_token_ns: Option<u64>,
}

/// One simulated run of a trace under a configuration.
pub struct Sim {
    sched: Scheduler,
    requests: Arc<RequestManager>,
    cache: Arc<UnifiedKvCache>,
    clock: Arc<SimClock>,
    peer_copies: Arc<Mutex<CopyStats>>,
    tier: Option<Arc<SimTier>>,
    step_time: StepTime,
    spec: Option<SpecSim>,
    /// Verify steps run, which spreads [`SpecSim`]'s acceptance over steps.
    verify_steps: u64,
    replay: Replay,
    max_seq_len: usize,
    max_queue_size: usize,

    now: u64,
    flights: BTreeMap<u64, Flight>,
    next_id: u64,
    run: Run,
}

impl Sim {
    pub fn new(config: &RunConfig, trace: Vec<Session>) -> Result<Self, String> {
        let clock = Arc::new(SimClock {
            epoch: Instant::now(),
            ns: Arc::new(AtomicU64::new(0)),
        });
        let deployment = config.deployment()?;
        let (sched, cache) = config.scheduler(&deployment, Arc::clone(&clock) as Arc<dyn Clock>)?;
        // The engine copies on a side stream per device when the devices
        // have peer access, as B200s do; with copies off this attaches none.
        let peer_copies = Arc::default();
        cache.attach_peer_copy_engine(Box::new(SimCopier::new(
            Arc::clone(&clock.ns),
            config.step_time.peer_copy,
            deployment.devices(),
            Arc::clone(&peer_copies),
        )));
        let tier = config.host_tier().map(|host| {
            let layout = cache.fabric_layout();
            let disk = match host.disk_max_bytes {
                Some(0) => None,
                Some(bytes) => Some(bytes as u64),
                None => Some(2 * engine_host_tier::device_pool_bytes(&layout) as u64),
            };
            let store = SimTierStore::new(
                Arc::clone(&clock.ns),
                config.step_time.host_tier,
                &layout,
                (deployment.devices(), deployment.replicas()),
                host.host_bytes as u64,
                disk,
            );
            let tier_clock = Arc::clone(&clock);
            let tier = Arc::new(SimTier::new(
                store,
                engine_host_tier::served_mask(&layout),
                cache.plan().page_size as usize,
                Box::new(move || tier_clock.now()),
            ));
            cache.attach_tier(Arc::clone(&tier) as Arc<dyn TierBackend>);
            tier
        });
        let pool = Pool::of(&cache);
        Ok(Self {
            requests: sched.request_manager(),
            sched,
            cache,
            clock,
            peer_copies,
            tier,
            step_time: config.step_time,
            spec: config.spec,
            verify_steps: 0,
            replay: Replay::new(
                trace,
                config.load.arrivals(),
                config.load.think_time,
                config.load.duration_s.map(seconds_to_ns),
                config.seed,
            ),
            max_seq_len: deployment.engine_config.max_length,
            max_queue_size: config.engine.max_queue_size,
            now: 0,
            flights: BTreeMap::new(),
            next_id: 1,
            run: Run {
                pool,
                replicas: deployment.replicas(),
                devices: (config.gpus.filter(|&gpus| gpus > 0))
                    .unwrap_or_else(|| deployment.devices()),
                max_batch_size: deployment.engine_config.total_max_batch_size(),
                prefill_token_budget: deployment.engine_config.total_prefill_token_budget(),
                records: Vec::new(),
                step_log: Vec::new(),
                decode: Steps::default(),
                prefill: Steps::default(),
                end_ns: 0,
                in_flight_ns: 0,
                starved_ns: None,
                peer_copies: CopyStats::default(),
                peer_copy_bytes: 0,
                tier: None,
                unsettled_peer_copies: 0,
            },
        })
    }

    /// Runs the trace to its end.
    pub fn run(mut self) -> Result<Run, String> {
        let mut last_step = 0;
        let mut spins = 0_u32;
        loop {
            while let Some(due) = self.replay.pop_due(self.now) {
                self.send(due);
            }
            if let Some(batch) = self.sched.construct_batch() {
                // No device runs the step's page ops: they drop where the
                // launch would apply them, and their inline peer copies settle.
                for replica in 0..self.run.replicas {
                    self.cache
                        .drop_pending_ops_unapplied(u32::try_from(replica).expect("replica"));
                }
                // The launch hands out the copies this step's admissions
                // queued, after the step's own page ops (`apply_ops`).
                self.cache.issue_side_copies(None);
                // Admission can fail a request before any step runs.
                self.reap();
                let mut step = self.note_scheduled(&batch);
                let verify = self.spec.and_then(|spec| spec.priced(&batch));
                let priced = verify.as_ref().unwrap_or(&batch);
                let (took, extrapolated) = self.step_time.of(priced);
                self.note_step(&batch, took, extrapolated);
                step.took_ns = ns(took);
                for (replica, busy) in
                    (step.replicas.iter_mut()).zip(self.step_time.replica_times(priced))
                {
                    replica.busy_ns = ns(busy);
                }
                self.set_now(self.now + step.took_ns);
                let verify = match (self.spec, verify) {
                    (Some(spec), Some(_)) => {
                        self.verify_steps += 1;
                        Some((spec, self.verify_steps))
                    }
                    _ => None,
                };
                let result = forward(batch, verify);
                self.sched.advance(&result);
                self.collect(&result.batch, &mut step);
                self.run.step_log.push(step);
                last_step = self.now;
                spins = 0;
                continue;
            }
            self.reap();
            // The idle loop's poll: hand out queued copies and settle the
            // copies and loads that have finished.
            let transfers = self.sched.poll_pending_saves();
            let arrival = self.replay.next_at();
            let retry = idle_deadline(&self.sched, transfers).map(|wait| self.now + ns(wait));
            let Some(wake) = arrival.into_iter().chain(retry).min() else {
                break;
            };
            // A deadline already due is retried at once, as the engine does;
            // one that never clears would spin here forever.
            spins = if wake <= self.now { spins + 1 } else { 0 };
            let stuck = arrival.is_none() && self.now.saturating_sub(last_step) > STALL_LIMIT_NS;
            if spins > 1_000 || stuck {
                return Err(self.stalled());
            }
            self.set_now(wake.max(self.now));
        }
        if !self.flights.is_empty() {
            return Err(self.stalled());
        }
        self.run.starved_ns = self.replay.starved_ns();
        self.run.peer_copies = *self.peer_copies.lock().expect("copy stats");
        self.run.peer_copy_bytes = self.cache.stats().cross_replica_bytes_copied;
        self.run.tier = self.tier.as_ref().map(|tier| tier.stats());
        self.run.unsettled_peer_copies = self.cache.peer_copies_unsettled();
        Ok(self.run)
    }

    fn stalled(&self) -> String {
        format!(
            "the scheduler stopped making progress at {:.3} s with {} requests in flight, \
             {} of them queued",
            seconds(self.now),
            self.flights.len(),
            self.sched.num_requests_queued(),
        )
    }

    fn set_now(&mut self, ns: u64) {
        self.run.in_flight_ns += u128::from(ns - self.now) * self.flights.len() as u128;
        self.now = ns;
        self.clock.ns.store(ns, Ordering::Relaxed);
    }

    /// Sends one request of the trace to the scheduler. It came due at
    /// `due.at`, which is before now when a step was running.
    fn send(&mut self, due: Due) {
        let spec = self.replay.request(due);
        let mut record = Record {
            session: due.session,
            request: due.request,
            sent_ns: due.at,
            scheduled_ns: None,
            first_token_ns: None,
            done_ns: due.at,
            prompt_tokens: spec.prompt_len,
            cached_tokens: 0,
            output_tokens: 0,
            preemptions: 0,
            recomputed_tokens: 0,
            tier_tokens: 0,
            onloads: 0,
            onload_ns: 0,
            token_gaps_ns: Vec::new(),
            outcome: Outcome::Completed,
        };
        let refused = if spec.prompt_len + spec.out > self.max_seq_len {
            "too_long"
        } else {
            let id = RequestId(self.next_id);
            self.next_id += 1;
            let stream = Arc::new(AsyncTokenStream::new(id));
            let engine_request = Request {
                id,
                prompt_tokens: spec.tokens(),
                max_new_tokens: spec.out,
                ignore_eos: true,
                received_at: self.clock.at(due.at),
                stream: Some(Arc::clone(&stream)),
                ..Request::default()
            };
            if (self.requests)
                .try_enqueue(engine_request, self.max_queue_size)
                .is_ok()
            {
                let flight = Flight {
                    record,
                    stream,
                    kv_tokens: 0,
                    last_token_ns: None,
                };
                self.flights.insert(id.0, flight);
                return;
            }
            "queue_full"
        };
        record.outcome = Outcome::Rejected(refused);
        self.run.records.push(record);
        self.replay.failed(due.session, self.now);
    }

    /// Notes what `batch` shows of its requests before it runs: the first
    /// time each is scheduled, and what a preemption cost. A request that
    /// lost pages comes back with less KV than its steps had computed. Returns
    /// the step's record so far.
    fn note_scheduled(&mut self, batch: &ReadyBatch) -> StepRecord {
        let mut step = StepRecord {
            at_ns: self.now,
            took_ns: 0,
            replicas: SmallVec::new(),
            queued: self.sched.num_requests_queued(),
            in_flight: self.flights.len(),
            finished: 0,
        };
        for rows in replica_rows(batch) {
            let mut replica = ReplicaStep::default();
            for row in &batch.sequences[rows] {
                if row.is_prefilling {
                    replica.prefill_rows += 1;
                    replica.prefill_tokens += row.active_tokens.len();
                } else {
                    replica.decode_rows += 1;
                }
                let Some(flight) = self.flights.get_mut(&row.id.0) else {
                    continue;
                };
                if flight.record.scheduled_ns.is_none() {
                    flight.record.scheduled_ns = Some(self.now);
                    flight.record.cached_tokens = row.cached_token_count;
                    replica.hit_tokens += row.cached_token_count;
                    if let Some(tier) = &self.tier {
                        // A load covers whole pages; the hit may end inside
                        // the last.
                        flight.record.tier_tokens =
                            (tier.request(row.id.0).tokens).min(row.cached_token_count);
                    }
                }
                if let Some(count) =
                    (self.sched.requests().get_seated_or_queued(row.id)).map(|r| r.kv_preemptions)
                {
                    flight.record.preemptions = count;
                }
                flight.record.recomputed_tokens +=
                    flight.kv_tokens.saturating_sub(row.cached_token_count);
                flight.kv_tokens = row.cached_token_count + row.active_tokens.len();
            }
            step.replicas.push(replica);
        }
        step
    }

    fn note_step(&mut self, batch: &ReadyBatch, took: Duration, extrapolated: bool) {
        let steps = if batch.is_decode() {
            &mut self.run.decode
        } else {
            &mut self.run.prefill
        };
        steps.count += 1;
        steps.extrapolated += u64::from(extrapolated);
        steps.busy_ns += ns(took);
        steps.rows += batch.sequences.len() as u64;
        steps.tokens += (batch.sequences.iter())
            .map(|row| row.active_tokens.len() as u64)
            .sum::<u64>();
    }

    /// Reads the tokens the step delivered to the requests of `batch`, and
    /// counts them and the requests it ended into `step`.
    fn collect(&mut self, batch: &ReadyBatch, step: &mut StepRecord) {
        for (replica, rows) in replica_rows(batch).enumerate() {
            for row in &batch.sequences[rows] {
                let Some(flight) = self.flights.get_mut(&row.id.0) else {
                    continue;
                };
                let tokens = std::iter::from_fn(|| flight.stream.try_pop()).count();
                if tokens == 0 {
                    continue;
                }
                step.replicas[replica].output_tokens += tokens;
                flight.record.first_token_ns.get_or_insert(self.now);
                flight.record.output_tokens += tokens;
                if let Some(last) = flight.last_token_ns {
                    (flight.record.token_gaps_ns).push(self.now - last);
                    (flight.record.token_gaps_ns).extend(std::iter::repeat_n(0, tokens - 1));
                } else if tokens > 1 {
                    (flight.record.token_gaps_ns).extend(std::iter::repeat_n(0, tokens - 1));
                }
                flight.last_token_ns = Some(self.now);
            }
        }
        let before = self.run.records.len();
        self.reap();
        step.finished = self.run.records.len() - before;
    }

    /// Retires every request whose stream the scheduler closed.
    fn reap(&mut self) {
        let done: SmallVec<[u64; 8]> = (self.flights.iter())
            .filter(|(_, flight)| flight.stream.is_done())
            .map(|(&id, _)| id)
            .collect();
        for id in done {
            let Flight {
                mut record, stream, ..
            } = self.flights.remove(&id).expect("listed above");
            record.done_ns = self.now;
            self.run.end_ns = self.now;
            if let Some(tier) = &self.tier {
                let loaded = tier.take_request(id);
                record.onloads = loaded.loads;
                record.onload_ns = loaded.wait_ns;
            }
            let (session, request) = (record.session, record.request);
            if let Some(error) = stream.error() {
                let name = format!("{error:?}");
                let reason = name.split(['(', ' ', '{']).next().unwrap_or_default();
                record.outcome = Outcome::Failed(reason.to_owned());
                self.replay.failed(session, self.now);
            } else {
                self.replay.completed(session, request, self.now);
            }
            self.run.records.push(record);
        }
    }
}

/// Each attention replica's rows of `batch`, in replica order.
fn replica_rows(batch: &ReadyBatch) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let whole = [0, batch.sequences.len()];
    let splits: &[usize] = if batch.data_parallel_splits.is_empty() {
        &whole
    } else {
        &batch.data_parallel_splits
    };
    splits
        .windows(2)
        .map(|w| w[0]..w[1])
        .collect::<SmallVec<[_; 8]>>()
        .into_iter()
}

/// How long an engine with nothing to run waits before it constructs again:
/// `park_deadline` of engine-driver's `engine_loop.rs`. `transfers` is
/// whether a tier save or load is still outstanding.
fn idle_deadline(sched: &Scheduler, transfers: bool) -> Option<Duration> {
    let kv_wait = sched.kv_wait_deadline();
    (sched.next_watchdog_deadline().into_iter())
        .chain((sched.has_work() && kv_wait.is_none()).then_some(UNSCHEDULABLE_RETRY))
        .chain(kv_wait)
        .chain(transfers.then_some(OFFLOAD_POLL_RETRY))
        .chain(sched.imports_in_flight().then_some(IMPORT_POLL_RETRY))
        .min()
}

fn ns(duration: Duration) -> u64 {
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
    use crate::trace;

    /// A lone session through the real scheduler, timed by hand: a prompt
    /// that fits one prefill step yields its first token when that step ends
    /// and one more per decode step, and the follow-up turn reuses the pages
    /// the first one left in the prefix cache.
    #[test]
    fn a_lone_session_takes_the_steps_its_requests_need() {
        let config = RunConfig::from_value(
            json!({
                "artifact": "testdata/artifacts/gemma-4-31B-it.json",
                "artifact_patch": {"engine_config": {"max_batch_size": 8, "max_length": 4096,
                                                     "capture": {"max_batch_size": 8}}},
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
}
