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
//! One engine in virtual time: engine-driver's own loop
//! (`EngineLoop::stepped`) over the real scheduler and KV pool, with
//! [`SimExecutor`] in place of the device. It owns no client: requests come
//! in through [`EngineSim::enqueue`], and the ones that end come out through
//! [`EngineSim::take_finished`].

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use engine_core::{
    AsyncTokenStream, HostTierConfig,
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    request::{Request, RequestId},
};
use engine_driver::{EngineLoop, Turn};
use engine_kv::UnifiedKvCache;
use engine_sched::{Clock, RequestManager};
use smallvec::SmallVec;

use crate::{
    config::{Deployment, Pool, RunConfig, Speculative},
    device::{NoDevice, SimExecutor},
    model::{Acceptance, Reply},
    sim::{Outcome, Record, ReplicaStep, Run, SimClock, StepRecord, Steps, ns, seconds},
    tier::{SimTier, SimTierStore},
    trace,
    transfer::{CopyStats, SimCopier},
};

/// Keeps the acceptance draws off the stream the arrivals draw from.
const ACCEPTANCE_STREAM: u64 = 0xACCE_97ED;

/// A request the engine ended, for its client.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Finished {
    pub(crate) session: usize,
    pub(crate) request: usize,
    pub(crate) at: u64,
    pub(crate) ok: bool,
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

/// A step the executor retired, whose tokens the client has not read.
#[derive(Debug)]
struct Retired {
    step: StepRecord,
    /// Each row's replica and request id.
    rows: Vec<(usize, u64)>,
}

/// What the client sees of the engine's requests and steps, and the clock.
/// The driver and the executor share it: the executor times the steps.
pub(crate) struct Books {
    clock: SimClock,
    pub(crate) now: u64,
    flights: BTreeMap<u64, Flight>,
    pub(crate) replies: HashMap<u64, Reply>,
    requests: Arc<RequestManager>,
    tier: Option<Arc<SimTier>>,
    pub(crate) run: Run,
    finished: Vec<Finished>,
    retired: Vec<Retired>,
    /// Requests a step scheduled this turn, whose preemptions the client
    /// reads from the scheduler after it.
    scheduled: Vec<RequestId>,
}

/// One engine of a simulation.
pub(crate) struct EngineSim {
    engine: EngineLoop<SimClock>,
    books: Arc<Mutex<Books>>,
    requests: Arc<RequestManager>,
    cache: Arc<UnifiedKvCache>,
    peer_copies: Arc<Mutex<CopyStats>>,
    max_seq_len: usize,
    max_queue_size: usize,
    next_id: u64,
    /// Which level of a sweep the requests submitted now belong to.
    pub(crate) level: usize,
}

impl EngineSim {
    pub(crate) fn new(config: &RunConfig) -> Result<Self, String> {
        let clock = SimClock {
            epoch: Instant::now(),
            ns: Arc::new(AtomicU64::new(0)),
        };
        let deployment = config.deployment()?;
        if config.spec.is_some() && deployment.engine_config.speculative.is_some() {
            return Err(
                "spec: the artifact runs speculative decoding itself; set `speculative` \
                        for its verify steps instead"
                    .into(),
            );
        }
        let positions = Speculative::check(config.speculative.as_ref(), &deployment)?;
        let acceptance = (positions.clone())
            .map(|positions| Acceptance::new(positions, config.seed ^ ACCEPTANCE_STREAM));
        let (sched, cache) = config.scheduler(&deployment, Arc::new(clock.clone()))?;
        // The engine copies on a side stream per device when the devices
        // have peer access, as B200s do; with copies off this attaches none.
        let peer_copies = Arc::default();
        cache.attach_peer_copy_engine(Box::new(SimCopier::new(
            Arc::clone(&clock.ns),
            config.step_time.peer_copy,
            deployment.devices(),
            Arc::clone(&peer_copies),
        )));
        let tier = config
            .host_tier()
            .map(|host| attach_tier(config, &deployment, &cache, &clock, &host));
        let run = Run {
            pool: Pool::of(&cache),
            replicas: deployment.replicas(),
            devices: (config.gpus.filter(|&gpus| gpus > 0)).unwrap_or_else(|| deployment.devices()),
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
            verify_rows: 0,
            accepted_drafts: 0,
            acceptance: positions.unwrap_or_default(),
            windows: Vec::new(),
        };
        let requests = sched.request_manager();
        let books = Arc::new(Mutex::new(Books {
            clock: clock.clone(),
            now: 0,
            flights: BTreeMap::new(),
            replies: HashMap::new(),
            requests: Arc::clone(&requests),
            tier,
            run,
            finished: Vec::new(),
            retired: Vec::new(),
            scheduled: Vec::new(),
        }));
        let executor = SimExecutor::new(
            Arc::clone(&books),
            Arc::clone(&cache),
            deployment.replicas(),
            config,
            acceptance,
        );
        let engine = EngineLoop::stepped(
            Box::new(executor),
            Box::new(NoDevice),
            sched,
            config.engine.overlap,
            clock,
        );
        Ok(Self {
            engine,
            books,
            requests,
            cache,
            peer_copies,
            max_seq_len: deployment.engine_config.max_length,
            max_queue_size: config.engine.max_queue_size,
            next_id: 1,
            level: 0,
        })
    }

    pub(crate) fn books(&self) -> MutexGuard<'_, Books> {
        self.books.lock().expect("books")
    }

    pub(crate) fn now(&self) -> u64 {
        self.books().now
    }

    /// Requests in flight.
    pub(crate) fn in_flight(&self) -> usize {
        self.books().flights.len()
    }

    pub(crate) fn set_now(&self, ns: u64) {
        self.books().set_now(ns);
    }

    /// The requests that ended since the last call, in the order they did.
    pub(crate) fn take_finished(&self) -> Vec<Finished> {
        std::mem::take(&mut self.books().finished)
    }

    /// Builds `spec` as an engine request sent at `sent_ns`, with a fresh id,
    /// and the record it will report.
    pub(crate) fn build(
        &mut self,
        spec: &trace::Request,
        session: usize,
        request: usize,
        sent_ns: u64,
    ) -> Result<(Request, Record), (&'static str, Box<Record>)> {
        let record = Record::sent(session, request, sent_ns, spec.prompt_len, self.level);
        if spec.prompt_len + spec.out > self.max_seq_len {
            return Err(("too_long", Box::new(record)));
        }
        let id = RequestId(self.next_id);
        self.next_id += 1;
        let mut books = self.books();
        if let Some([stream, start]) = spec.reply {
            let prompt_len = spec.prompt_len;
            (books.replies).insert(
                id.0,
                Reply {
                    stream,
                    start,
                    prompt_len,
                },
            );
        }
        let request = Request {
            id,
            prompt_tokens: spec.tokens(),
            max_new_tokens: spec.out,
            ignore_eos: true,
            received_at: books.clock.at(sent_ns),
            stream: Some(Arc::new(AsyncTokenStream::new(id))),
            ..Request::default()
        };
        Ok((request, record))
    }

    /// Enqueues a built request, or reports why the engine refused it.
    pub(crate) fn enqueue(&mut self, request: Request, record: Record) -> Result<u64, Box<Record>> {
        let id = request.id.0;
        let stream = Arc::clone(request.stream.as_ref().expect("built with a stream"));
        if (self.requests)
            .try_enqueue(request, self.max_queue_size)
            .is_err()
        {
            let mut record = Box::new(record);
            record.outcome = Outcome::Rejected("queue_full");
            return Err(record);
        }
        let flight = Flight {
            record,
            stream,
            kv_tokens: 0,
            last_token_ns: None,
        };
        self.books().flights.insert(id, flight);
        Ok(id)
    }

    /// Records a request the engine never took.
    pub(crate) fn refuse(&self, record: Record) {
        self.books().run.records.push(record);
    }

    /// The client gave up on every request in flight at `now`: they count as
    /// cancelled, and the scheduler drops them on its next pass.
    pub(crate) fn cancel_all(&self, now: u64) {
        for (&id, flight) in &mut self.books().flights {
            if matches!(flight.record.outcome, Outcome::Completed) {
                flight.record.outcome = Outcome::Cancelled;
                flight.record.done_ns = now;
                self.requests.enqueue_cancel(RequestId(id));
            }
        }
    }

    /// One turn of the engine's loop, and the client's read of the tokens
    /// it committed: whether it ran a step.
    pub(crate) fn turn(&mut self) -> bool {
        let ran = self.engine.turn() == Turn::Ran;
        let mut books = self.books.lock().expect("books");
        let requests = self.engine.scheduler().requests();
        for id in std::mem::take(&mut books.scheduled) {
            let preemptions = requests.get_seated_or_queued(id).map(|r| r.kv_preemptions);
            if let (Some(count), Some(flight)) = (preemptions, books.flights.get_mut(&id.0)) {
                flight.record.preemptions = count;
            }
        }
        books.read_retired();
        ran
    }

    /// After a turn that ran nothing: when the engine looks again, if it
    /// would without new work. Settles the copies and loads that finished,
    /// as the engine's idle pass does.
    pub(crate) fn idle(&self) -> Option<u64> {
        let wait = self.engine.idle_deadline();
        let mut books = self.books();
        books.reap();
        wait.map(|wait| books.now + ns(wait))
    }

    /// The engine's `/reset_prefix_cache`, which on a complete engine also
    /// clears its host tier.
    pub(crate) fn reset_prefix_cache(&mut self) {
        self.engine.reset_prefix_cache();
        self.books().read_retired();
    }

    /// Settles what the run has to report once it ends.
    pub(crate) fn close(self) -> Run {
        // The loop owns the executor, which holds the other share of the books.
        drop(self.engine);
        let Ok(books) = Arc::try_unwrap(self.books) else {
            unreachable!("the executor dropped with the loop");
        };
        let books = books.into_inner().expect("books");
        let mut run = books.run;
        run.peer_copies = *self.peer_copies.lock().expect("copy stats");
        run.peer_copy_bytes = self.cache.stats().cross_replica_bytes_copied;
        run.tier = books.tier.as_ref().map(|tier| tier.stats());
        run.unsettled_peer_copies = self.cache.peer_copies_unsettled();
        run
    }

    pub(crate) fn stalled(&self) -> String {
        let books = self.books();
        format!(
            "the scheduler stopped making progress at {:.3} s with {} requests in flight, \
             {} of them queued",
            seconds(books.now),
            books.flights.len(),
            self.engine.scheduler().num_requests_queued(),
        )
    }
}

impl Books {
    pub(crate) fn set_now(&mut self, ns: u64) {
        let ns = ns.max(self.now);
        self.run.in_flight_ns += u128::from(ns - self.now) * self.flights.len() as u128;
        self.now = ns;
        self.clock.ns.store(ns, Ordering::Relaxed);
    }

    /// Notes what `batch` shows of its requests before it runs: the first
    /// time each is scheduled, and what a preemption cost. A request that
    /// lost pages comes back with less KV than its steps had computed. Returns
    /// the step's record so far.
    pub(crate) fn note_scheduled(&mut self, batch: &ReadyBatch) -> StepRecord {
        let mut step = StepRecord {
            at_ns: self.now,
            took_ns: 0,
            replicas: SmallVec::new(),
            // The construct drained the incoming queue, and the simulator
            // serves no imports: what waits is the prefill queue.
            queued: self.requests.waiting_count(),
            in_flight: self.flights.len(),
            finished: 0,
            rows: Vec::new(),
            k: match batch.spec_plan {
                SpecStepPlan::Verify { k } => k,
                _ => 0,
            },
            overlapped: None,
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
                let fed = row.active_tokens.len() + if row.is_prefilling { 0 } else { step.k };
                step.rows.push([
                    flight.record.session,
                    flight.record.request,
                    row.cached_token_count,
                    fed,
                    usize::from(row.is_prefilling),
                ]);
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
                self.scheduled.push(row.id);
                flight.record.recomputed_tokens +=
                    flight.kv_tokens.saturating_sub(row.cached_token_count);
                flight.kv_tokens = row.cached_token_count + row.active_tokens.len();
            }
            step.replicas.push(replica);
        }
        step
    }

    pub(crate) fn note_step(&mut self, batch: &ReadyBatch, busy_ns: u64, extrapolated: bool) {
        let steps = if batch.is_decode() {
            &mut self.run.decode
        } else {
            &mut self.run.prefill
        };
        steps.count += 1;
        steps.extrapolated += u64::from(extrapolated);
        steps.busy_ns += busy_ns;
        steps.rows += batch.sequences.len() as u64;
        steps.tokens += (batch.sequences.iter())
            .map(|row| row.active_tokens.len() as u64)
            .sum::<u64>();
    }

    /// Counts a verify step's rows and the drafts they accepted: each row
    /// returns its accepted drafts and one more token.
    pub(crate) fn note_verify(&mut self, result: &ExecutionResult) {
        if !matches!(result.batch.spec_plan, SpecStepPlan::Verify { .. }) {
            return;
        }
        for (row, tokens) in result.batch.sequences.iter().zip(&result.sampled_tokens) {
            if !row.is_prefilling {
                self.run.verify_rows += 1;
                self.run.accepted_drafts += tokens.len().saturating_sub(1) as u64;
            }
        }
    }

    /// Holds `step`, which ran `batch`, until the scheduler has committed it
    /// and the client reads its tokens.
    pub(crate) fn retire(&mut self, batch: &ReadyBatch, step: StepRecord) {
        let rows = (replica_rows(batch).enumerate())
            .flat_map(|(replica, rows)| {
                batch.sequences[rows].iter().map(move |r| (replica, r.id.0))
            })
            .collect();
        self.retired.push(Retired { step, rows });
    }

    /// Reads the tokens each retired step delivered, counts them and the
    /// requests it ended into its record, and logs it.
    fn read_retired(&mut self) {
        for Retired { mut step, rows } in std::mem::take(&mut self.retired) {
            for (replica, id) in rows {
                let Some(flight) = self.flights.get_mut(&id) else {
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
            let before = self.run.records.len();
            self.reap();
            step.finished = self.run.records.len() - before;
            self.run.step_log.push(step);
        }
        self.reap();
    }

    /// Retires every request whose stream the scheduler closed.
    pub(crate) fn reap(&mut self) {
        let done: SmallVec<[u64; 8]> = (self.flights.iter())
            .filter(|(_, flight)| flight.stream.is_done())
            .map(|(&id, _)| id)
            .collect();
        for id in done {
            let Flight {
                mut record, stream, ..
            } = self.flights.remove(&id).expect("listed above");
            let cancelled = matches!(record.outcome, Outcome::Cancelled);
            if !cancelled {
                record.done_ns = self.now;
            }
            self.run.end_ns = self.now;
            if let Some(tier) = &self.tier {
                let loaded = tier.take_request(id);
                record.onloads = loaded.loads;
                record.onload_ns = loaded.wait_ns;
            }
            let (session, request) = (record.session, record.request);
            let ok = if cancelled {
                false
            } else if let Some(error) = stream.error() {
                let name = format!("{error:?}");
                let reason = name.split(['(', ' ', '{']).next().unwrap_or_default();
                record.outcome = Outcome::Failed(reason.to_owned());
                false
            } else {
                true
            };
            self.finished.push(Finished {
                session,
                request,
                at: self.now,
                ok,
            });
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

/// Attaches the host tier `host` describes to `cache`.
fn attach_tier(
    config: &RunConfig,
    deployment: &Deployment,
    cache: &UnifiedKvCache,
    clock: &SimClock,
    host: &HostTierConfig,
) -> Arc<SimTier> {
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
    let tier_clock = clock.clone();
    let tier = Arc::new(SimTier::new(
        store,
        engine_host_tier::served_mask(&layout),
        cache.plan().page_size as usize,
        Box::new(move || tier_clock.now()),
    ));
    cache.attach_tier(tier.tier());
    tier
}
