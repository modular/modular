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
//! The scheduler over the unified KV manager, against
//! `UnifiedKvCache::for_test`: the real pool behind a fake bridge, so
//! admission, growth, preemption, commit and resume run through the real
//! accounting and nothing is faked but the forward.
//!
//! Every test checks the pool's invariants after each scheduler call, and the
//! workload tests compare each request's output with the one an un-preempted
//! run would produce (a deterministic fake sampler), so a preempt that loses
//! or duplicates a token fails loudly.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, KvDemand, KvDemandQuery, PageKey, PrefillEntry, SampledToken,
    SchedulingDecision, SchedulingState, StreamError,
    config::{SpecCapabilities, Speculation},
    disagg::{
        CLOSE_REPLICA_AFTER, DisaggCapabilities, Disaggregation, ImportOutcome,
        ImportOutputReserve, KvImport, KvTransferError,
    },
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{PrefixCachePolicy, Request, RequestId},
    test_util::FakeBridge,
    watermark::{WatermarkSession, binomial, dual_key},
};
use engine_host_tier::{BlockHash, Counter, HostTierStore, PlaneTransfer, TierPlane};
use engine_kv::{
    ExportSnapshot, GroupPages, HandleState, KvTransferConnector, LeafLookup, LeafStore, LeafTier,
    PendingLookup, PostFailure, QueuedHitStats, StoreHandle, TransferPoll, UnifiedKvCache,
    pool::{
        Admit, AdmitCtx, LeafId as PoolLeaf, LittleId, Release, ReqId, check_invariants,
        testing::{
            TestSpec, active_pages, family_prompt, gen_tokens, holders, is_active, min_huge_pages,
        },
        window_start_page,
    },
    test_util::MemStore,
    transfer::ImportTargets,
};
use smallvec::{SmallVec, smallvec};

use super::{Admission, ImportCheck};
use crate::{
    DefaultSchedulingConfig, DefaultSchedulingPolicy, PrefillStrategy, Scheduler, SchedulerConfig,
};

const PAGE: usize = 16;

/// The test model's sampler vocabulary.
const VOCAB: usize = 128_256;

fn config(max_batch: usize, max_seq_len: usize) -> SchedulerConfig {
    SchedulerConfig {
        max_batch_size: max_batch,
        max_seq_len,
        enable_prefix_caching: true,
        ..SchedulerConfig::default()
    }
}

/// A scheduler over `kv` under `config`, speculating at draft width `k` when
/// set: the rig's forward verifies every decode row's `k` drafts and proposes
/// the next ones. `mixed_verify` lets a verify step carry prompt rows.
fn spec_sched(
    mut config: SchedulerConfig,
    kv: Arc<UnifiedKvCache>,
    policy: Option<DefaultSchedulingPolicy>,
    k: Option<usize>,
    mixed_verify: bool,
) -> Scheduler {
    if let Some(k) = k {
        config.speculation = Speculation {
            enabled: true,
            k,
            mixed_width: k,
            capabilities: SpecCapabilities {
                mixed_verify,
                penalty_rows: true,
                ..SpecCapabilities::default()
            },
            ..Speculation::default()
        };
    }
    Scheduler::for_test(config, kv, policy, VOCAB)
}

fn policy(budget: usize) -> DefaultSchedulingPolicy {
    DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: budget,
        ..DefaultSchedulingConfig::default()
    })
}

/// The token the fake forward samples for the `index`th generated token of
/// request `id`: independent of the schedule, so any preempt-and-resume must
/// land on the same output.
fn sampled(id: u64, index: usize) -> i64 {
    1_000 + ((id * 977 + index as u64 * 131) % 40_000) as i64
}

fn expected(id: u64, max_new: usize) -> Vec<i64> {
    (0..max_new).map(|k| sampled(id, k)).collect()
}

fn request(id: u64, prompt: &[u32], max_new: usize) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: prompt.iter().map(|t| i64::from(*t)).collect(),
        max_new_tokens: max_new,
        eos_token_ids: smallvec![],
        ..Request::default()
    }
}

fn prompt(family: u64, shared_pages: usize, uniq: u64, pages: usize) -> Vec<u32> {
    family_prompt(family, shared_pages * PAGE, uniq, pages * PAGE)
}

/// The fake device a rig's steps run on, with the KV arena allocated.
fn fake_rt(kv: &UnifiedKvCache) -> FakeBridge {
    let mut rt = FakeBridge::new();
    kv.allocate(&mut rt).expect("the fake arena allocates");
    rt
}

struct Rig {
    sched: Scheduler,
    kv: Arc<UnifiedKvCache>,
    /// The device the steps' ops run on (cross-replica copies read the peers'
    /// arenas and end their pins at a fence).
    rt: RefCell<FakeBridge>,
    replicas: u32,
    /// Seats the manager grants in all (per pool times pools).
    seat_cap: usize,
    max_new: HashMap<u64, usize>,
    streams: HashMap<u64, Arc<AsyncTokenStream>>,
    collected: RefCell<HashMap<u64, Vec<i64>>>,
    /// The draft width a spec config's forward proposes for every row.
    spec_k: Option<usize>,
}

struct RigOpts {
    spec: TestSpec,
    /// The draft width the scheduler speculates at, when set.
    spec_k: Option<usize>,
    pool_pages: u64,
    dp: u32,
    config: SchedulerConfig,
    budget: usize,
    in_flight_batching: bool,
    shortest_first: bool,
    /// The window a prefix hit rebuilds by replay, the scheduler's
    /// `prefix_replay_window`.
    replay_window: Option<usize>,
}

impl RigOpts {
    fn new(max_batch: u32, max_seq_len: u32, pool_pages: u64) -> Self {
        Self {
            spec: TestSpec::new()
                .full("kv", 1)
                .max_seq_len(max_seq_len)
                .max_batch(max_batch),
            spec_k: None,
            pool_pages,
            dp: 1,
            config: config(max_batch as usize, max_seq_len as usize),
            budget: 2048,
            in_flight_batching: false,
            shortest_first: false,
            replay_window: None,
        }
    }

    fn build(self) -> Rig {
        let mut spec = self.spec.spec();
        spec.dp_degree = self.dp;
        let kv = Arc::new(UnifiedKvCache::for_test(
            spec,
            self.spec.pool_bytes(self.pool_pages),
        ));
        let rt = fake_rt(&kv);
        let spec_k = self.spec_k;
        let config = SchedulerConfig {
            data_parallel_degree: self.dp as usize,
            prefix_replay_window: self.replay_window,
            ..self.config
        };
        let sched = spec_sched(
            config,
            kv.clone(),
            Some(DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
                prefill_token_budget: self.budget,
                enable_in_flight_batching: self.in_flight_batching,
                prefill_strategy: if self.shortest_first {
                    PrefillStrategy::Sjf
                } else {
                    PrefillStrategy::Fcfs
                },
                ..DefaultSchedulingConfig::default()
            })),
            spec_k,
            false,
        );
        Rig {
            sched,
            kv,
            rt: RefCell::new(rt),
            replicas: self.dp,
            seat_cap: self.spec.spec().max_batch_size as usize * self.dp as usize,
            max_new: HashMap::new(),
            streams: HashMap::new(),
            collected: RefCell::default(),
            spec_k,
        }
    }
}

impl Rig {
    fn submit(&mut self, id: u64, prompt: &[u32], max_new: usize) {
        self.submit_edited(id, prompt, max_new, |_| {});
    }

    /// [`Self::submit`] with `edit` applied to the request before it is
    /// queued.
    fn submit_edited(
        &mut self,
        id: u64,
        prompt: &[u32],
        max_new: usize,
        edit: impl FnOnce(&mut Request),
    ) {
        self.max_new.insert(id, max_new);
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        self.streams.insert(id, Arc::clone(&stream));
        let mut req = request(id, prompt, max_new);
        req.stream = Some(stream);
        req.dkv_cache_hint = Some(Arc::from(id.to_le_bytes()));
        edit(&mut req);
        self.sched.request_mgr.enqueue(req);
    }

    fn check(&self) {
        for r in 0..self.replicas {
            self.kv.with_engine(r, |e| {
                if let Err(v) = check_invariants(e) {
                    panic!("pool invariant violated: {v:?}");
                }
            });
        }
        assert!(
            self.sched.kv_seated_oldest_first().len() <= self.seat_cap,
            "seated requests exceed max_batch_size"
        );
        let u = &self.sched.unified;
        let share = self.sched.config.max_batch_size.div_ceil(u.replicas);
        for (replica, free) in u.free_seats.iter().enumerate() {
            let held = (u.seats.values()).filter(|seat| seat.replica as usize == replica);
            let mut seats: Vec<u32> = (held.map(|seat| seat.number))
                .chain(free.iter().copied())
                .collect();
            seats.sort_unstable();
            assert!(
                seats.into_iter().eq(1..=u32::try_from(share).unwrap()),
                "replica {replica}'s held and free seats are not its seats, each once"
            );
        }
    }

    fn execution(&self, batch: ReadyBatch) -> ExecutionResult {
        // The launch runs the steps' ops before the forward.
        for replica in 0..batch.kv_steps.len() {
            let replica = u32::try_from(replica).expect("replica");
            self.kv
                .apply_pending_ops(&mut *self.rt.borrow_mut(), replica);
        }
        let mut result = ExecutionResult {
            batch,
            sampled_tokens: SmallVec::new(),
            ..Default::default()
        };
        for (row, seq) in result.batch.sequences.iter().enumerate() {
            let index = self.sched.requests.generated_token_count(seq.id);
            // A verify row commits the drafts the target accepted plus the
            // bonus token: 1..=k+1 tokens, a deterministic mix per request and
            // position. The tokens are the ones an unspeculated run samples.
            // A prefill row in a mixed verify carries MAGIC drafts, which never accept.
            let width = result
                .batch
                .spec_draft_tokens
                .as_ref()
                .and_then(|drafts| drafts.get(row))
                .filter(|_| !seq.is_prefilling)
                .map_or(0, SmallVec::len);
            let accepted = if width > 0 {
                ((seq.id.0 * 7 + index as u64 * 3) % (width as u64 + 1)) as usize
            } else {
                0
            };
            let mut v = SmallVec::new();
            v.extend((0..=accepted).map(|i| SampledToken::new(sampled(seq.id.0, index + i))));
            result.sampled_tokens.push(v);
        }
        // Every spec forward proposes `k` next drafts for every row.
        if let Some(k) = self.spec_k {
            result.spec_next_draft_tokens = Some(
                result
                    .batch
                    .sequences
                    .iter()
                    .map(|_| SmallVec::from_elem(0, k))
                    .collect(),
            );
        }
        result
    }

    /// One synchronous step: construct, run the fake forward, advance.
    fn step(&mut self) -> Option<ReadyBatch> {
        let batch = self.sched.construct_batch()?;
        self.check();
        let result = self.execution(batch.clone());
        self.sched.advance(&result);
        self.check();
        Some(batch)
    }

    fn drain(&mut self, limit: usize) -> usize {
        let mut idle = 0;
        for tick in 0..limit {
            if self.step().is_none() {
                idle += 1;
                if !self.sched.has_work() {
                    return tick;
                }
                assert!(idle < 50, "scheduler is idle with work and no progress");
            } else {
                idle = 0;
            }
        }
        panic!(
            "did not finish in {limit} steps; seated {:?}",
            self.sched.kv_seated_oldest_first()
        );
    }

    /// The driver's overlap loop: construct before the previous launch
    /// retires, retire before a prefill launch, drain on `None`.
    fn drain_overlap(&mut self, limit: usize) -> usize {
        self.sched.set_overlap_active(true);
        let mut prev: Option<ReadyBatch> = None;
        let mut idle = 0;
        for tick in 0..limit {
            match self.sched.construct_batch() {
                Some(batch) => {
                    idle = 0;
                    self.check();
                    if batch.sequences.iter().any(|s| s.is_prefilling)
                        && let Some(p) = prev.take()
                    {
                        self.retire(p);
                    }
                    if let Some(p) = prev.replace(batch) {
                        self.retire(p);
                    }
                }
                None => {
                    if let Some(p) = prev.take() {
                        self.retire(p);
                    } else if !self.sched.has_work() {
                        return tick;
                    } else {
                        idle += 1;
                        assert!(idle < 50, "scheduler is idle with work and no progress");
                    }
                }
            }
        }
        panic!("did not finish in {limit} steps");
    }

    fn retire(&mut self, batch: ReadyBatch) {
        let result = self.execution(batch);
        self.sched.advance(&result);
        self.sched.flush_overlap_deferred_releases();
        self.check();
    }

    /// The tokens a finished request streamed; `None` while it runs. A request
    /// that failed panics with its error.
    fn output(&self, id: u64) -> Option<Vec<i64>> {
        let stream = &self.streams[&id];
        let mut collected = self.collected.borrow_mut();
        collected.entry(id).or_default().extend(stream.drain_all());
        if let Some(err) = stream.error() {
            panic!("request {id} failed: {err:?}");
        }
        stream.is_done().then(|| collected[&id].clone())
    }

    fn assert_all_correct(&self) {
        self.assert_all_correct_for("");
    }

    fn assert_all_correct_for(&self, what: &str) {
        for (&id, &max_new) in &self.max_new {
            assert_eq!(
                self.output(id).as_deref(),
                Some(expected(id, max_new).as_slice()),
                "{what} request {id} output"
            );
        }
    }

    fn seated(&self) -> Vec<u64> {
        self.sched
            .kv_seated_oldest_first()
            .iter()
            .map(|id| id.0)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Admission
// ---------------------------------------------------------------------------

/// The manager has a seat cap of its own: a policy that selects more prefills
/// than it has seats sees the surplus refused (`Seats`) and queued in order,
/// not failed, and the seated requests never exceed the cap.
#[test]
fn admission_enforces_the_seat_cap_and_queues_the_surplus_in_order() {
    let mut opts = RigOpts::new(2, 128, 40);
    // The scheduler believes in four seats; the manager has two.
    opts.config.max_batch_size = 4;
    let mut rig = opts.build();
    for id in 1..=4 {
        rig.submit(id, &prompt(id, 0, id, 2), 3);
    }
    let batch = rig.step().expect("first batch");
    assert_eq!(batch.sequences.len(), 2, "only two seats exist");
    assert_eq!(rig.seated(), [1, 2]);
    assert_eq!(rig.sched.num_requests_queued(), 2, "the surplus waits");
    rig.drain(200);
    rig.assert_all_correct();
    assert_eq!(rig.kv.stats().preempts, 0);
}

/// Admission asks `can_satisfy` for the next chunk plus the decode reserve of
/// every running row: a request that fits alone but would eat the pages the
/// running rows need for their next token waits, and nothing is preempted.
#[test]
fn the_decode_reserve_holds_back_an_admission_that_would_force_a_preemption() {
    let mut rig = RigOpts::new(4, 64, 9).build();
    rig.submit(1, &prompt(1, 0, 1, 2), 3);
    rig.submit(2, &prompt(2, 0, 2, 2), 3);
    rig.step().expect("prefill of the two");
    assert_eq!(rig.seated(), [1, 2]);
    // Two rows hold 4 pages and each owes a page for its next token; a third
    // request needing 3 pages plus its own reserve would leave nothing.
    rig.submit(3, &prompt(3, 0, 3, 3), 2);
    let batch = rig.step().expect("decode of the running rows");
    assert!(
        batch.sequences.iter().all(|s| !s.is_prefilling),
        "the third request must not be admitted yet"
    );
    assert_eq!(rig.seated(), [1, 2]);
    assert_eq!(rig.sched.num_requests_queued(), 1);
    rig.drain(100);
    rig.assert_all_correct();
    assert_eq!(
        rig.kv.stats().preempts,
        0,
        "the reserve made preemption unnecessary"
    );
}

/// The same under speculation: the reserve covers the draft loop's writes past
/// the verify, so a prompt cannot take the page they land on.
#[test]
fn the_decode_reserve_holds_back_an_admission_that_would_take_the_draft_loops_page() {
    let mut opts = RigOpts::new(4, 64, 8);
    opts.config = config(4, 64);
    opts.spec_k = Some(8);
    let mut rig = opts.build();
    // A drafter whose draft loop writes `K - 1` positions past the verify.
    rig.sched.set_k_draft_reach_for_test();
    rig.submit(1, &family_prompt(1, 0, 1, 20), 30);
    rig.submit(2, &family_prompt(2, 0, 2, 20), 30);
    rig.step().expect("prefill of the two");
    assert_eq!(rig.seated(), [1, 2]);
    // Each row's verify fits its held pages; its draft loop needs one more.
    rig.submit(3, &prompt(3, 0, 3, 2), 4);
    let batch = rig.step().expect("decode of the running rows");
    assert!(
        batch.sequences.iter().all(|s| !s.is_prefilling),
        "the third request must not be admitted yet"
    );
    assert_eq!(rig.seated(), [1, 2]);
    rig.drain(300);
    rig.assert_all_correct();
    assert_eq!(
        rig.kv.stats().preempts,
        0,
        "the reserve made preemption unnecessary"
    );
}

// ---------------------------------------------------------------------------
// The 3.13 victim rule
// ---------------------------------------------------------------------------

/// Three one-page prompts are admitted together (each with its own and the
/// others' one-page decode reserve) into a six-page pool; once the rows grow
/// past their reserves the head runs out of pages. The victim is the youngest
/// request, then the next youngest, never the head, which keeps its seat and
/// finishes first; the preempted requests keep their place and complete with
/// the right output.
#[test]
fn the_youngest_non_head_is_the_victim_and_the_head_keeps_its_seat() {
    let mut rig = RigOpts::new(4, 64, 6).build();
    for id in 1..=3 {
        rig.submit(id, &prompt(id, 0, id, 1), 40);
    }
    rig.step().expect("prefill of all three");
    assert_eq!(rig.seated(), [1, 2, 3]);
    assert_eq!(rig.kv.stats().seated, 3);
    // Decode until the head's grow cannot be satisfied.
    for _ in 0..40 {
        rig.step().expect("a decode batch");
        if rig.sched.requests.total_preemptions() > 0 {
            break;
        }
    }
    let seated = rig.seated();
    assert_eq!(
        seated.first(),
        Some(&1),
        "the head never loses its seat: {seated:?}"
    );
    assert!(!seated.contains(&3), "the youngest went first: {seated:?}");
    assert!(rig.sched.requests.total_preemptions() >= 1);
    assert!(
        rig.sched.unified.barriers[0].is_some(),
        "a blocked head raises the barrier"
    );
    rig.drain(300);
    rig.assert_all_correct();
}

/// A preempted request commits its full pages into the prefix cache, and its
/// re-admission is a normal admission that hits them: the resume recomputes
/// only the rest (here: the one token past the cached pages).
#[test]
fn a_preempted_request_resumes_from_the_prefix_cache_and_recomputes_the_rest() {
    let mut rig = RigOpts::new(4, 128, 40).build();
    rig.submit(1, &prompt(1, 0, 1, 3), 6);
    rig.step().expect("prefill");
    let hits_before = rig.kv.stats().prefix_hit_tokens_local;
    rig.sched.preempt_for_test(RequestId(1));
    rig.check();
    assert!(rig.seated().is_empty());
    assert_eq!(rig.sched.requests.total_preemptions(), 1);
    let resume = rig.step().expect("the resume prefill");
    let seq = &resume.sequences[0];
    assert!(seq.is_prefilling);
    assert_eq!(
        seq.cached_token_count,
        3 * PAGE,
        "the full pages were a hit"
    );
    assert_eq!(seq.active_tokens.len(), 1, "only the tail is recomputed");
    assert_eq!(
        rig.kv.stats().prefix_hit_tokens_local - hits_before,
        3 * PAGE as u64
    );
    rig.drain(100);
    rig.assert_all_correct();
}

/// A preempted request keeps its original arrival order: whatever order the
/// requests are seated in again, the seats read oldest-arrival first, and the
/// outputs survive the round trips.
#[test]
fn preempted_requests_keep_their_arrival_order_and_their_output() {
    let mut rig = RigOpts::new(4, 64, 6).build();
    for id in 1..=3 {
        rig.submit(id, &prompt(id, 0, id, 1), 40);
    }
    let mut preempted_once = false;
    for _ in 0..300 {
        if rig.step().is_none() && !rig.sched.has_work() {
            break;
        }
        preempted_once |= rig.sched.requests.total_preemptions() > 0;
        let seated = rig.seated();
        let mut sorted = seated.clone();
        sorted.sort_unstable();
        assert_eq!(seated, sorted, "seated requests stay in arrival order");
    }
    assert!(preempted_once, "the pool is tight enough to preempt");
    rig.assert_all_correct();
}

/// Overlap end to end: the driver loop that constructs before the previous
/// launch retires runs requests to completion with the right output.
#[test]
fn overlap_runs_requests_to_completion() {
    let mut rig = RigOpts::new(4, 128, 40).build();
    for id in 1..=3 {
        rig.submit(id, &prompt(id, 0, id, 2), 6);
    }
    rig.drain_overlap(200);
    rig.assert_all_correct();
    assert_eq!(rig.kv.stats().seated, 0);
}

/// A head that is alone and out of pages does not lose its seat on the first
/// refusal: it waits for pins and leases to drain (here: a request the
/// scheduler does not know holds the pool), and self-preempts only after the
/// deadline.
#[test]
fn a_lone_stuck_head_waits_then_self_preempts_after_the_deadline() {
    let mut rig = RigOpts::new(4, 64, 6).build();
    rig.sched.unified.stuck_wait = Duration::from_hours(1);
    // A pin: four of the six pages are held outside the scheduler.
    let hog = prompt(99, 0, 99, 4);
    let adm = Admit {
        id: ReqId(9999),
        tokens: &hog,
        media: &[],
        through: hog.len() as u32,
        presence: None,
        peer: None,
    };
    rig.kv.with_engine(0, |e| {
        e.try_admit(&adm, AdmitCtx::default())
            .expect("the hog fits");
    });
    rig.submit(1, &prompt(1, 0, 1, 2), 8);
    rig.step().expect("prefill");
    assert!(
        rig.sched.kv_wait_deadline().is_none(),
        "nothing is waiting while the request still grows"
    );
    // Page 3 is the last free page, page 4 does not exist.
    for _ in 0..40 {
        rig.step();
        assert_eq!(rig.seated(), [1], "the sole request keeps its seat");
    }
    let left = rig
        .sched
        .kv_wait_deadline()
        .expect("a lone stuck head is waiting for the drain");
    assert!(
        left > Duration::from_mins(59) && left <= Duration::from_hours(1),
        "the loop parks for the rest of the wait, not a retry tick: {left:?}"
    );
    assert_eq!(
        rig.sched.requests.total_preemptions(),
        0,
        "nothing was preempted while waiting"
    );
    assert!(rig.output(1).is_none(), "and it was not failed");
    // The deadline passes: it self-preempts (and does not fail).
    rig.sched.unified.stuck_wait = Duration::ZERO;
    assert_eq!(
        rig.sched.kv_wait_deadline(),
        Some(Duration::ZERO),
        "the wait is over: the next tick self-preempts"
    );
    rig.step();
    assert_eq!(rig.sched.requests.total_preemptions(), 1);
    assert!(rig.seated().is_empty());
    assert!(
        rig.sched.kv_wait_deadline().is_none(),
        "the wait ended with the preemption"
    );
    // The hog leaves; the request resumes and completes.
    rig.kv.with_engine(0, |e| {
        let lease = e
            .release(ReqId(9999), Release::Finish)
            .expect("hog is seated");
        e.drop_lease(lease);
    });
    rig.drain(200);
    rig.assert_all_correct();
}

/// A lone head that preempted itself is admitted again alone: its barrier
/// stays up, so a younger request queued while it was stuck waits until the
/// head grows past the point it failed at. Admitted together, the younger
/// request's prefix hits would take the pages the head needs, and the head
/// would fail after its last self-preemption.
#[test]
fn a_self_preempted_head_is_admitted_again_alone() {
    let mut rig = RigOpts::new(4, 64, 6).build();
    rig.sched.unified.stuck_wait = Duration::ZERO;
    // A pin: four of the six pages are held outside the scheduler.
    let hog = prompt(99, 0, 99, 4);
    let adm = Admit {
        id: ReqId(9999),
        tokens: &hog,
        media: &[],
        through: hog.len() as u32,
        presence: None,
        peer: None,
    };
    rig.kv.with_engine(0, |e| {
        e.try_admit(&adm, AdmitCtx::default())
            .expect("the hog fits");
    });
    rig.submit(1, &prompt(1, 0, 1, 2), 8);
    rig.step().expect("prefill");
    rig.submit(2, &prompt(1, 0, 2, 1), 4);
    for _ in 0..40 {
        rig.step();
        if rig.sched.requests.total_preemptions() > 0 {
            break;
        }
    }
    assert_eq!(
        rig.sched.requests.total_preemptions(),
        1,
        "the head preempted itself"
    );
    assert!(rig.seated().is_empty());
    assert!(
        rig.sched.unified.barriers[0].is_some_and(|b| b.head == RequestId(1)),
        "the barrier outlives the self-preemption"
    );
    // The hog leaves: both requests would fit now, but the head goes first.
    rig.kv.with_engine(0, |e| {
        let lease = e
            .release(ReqId(9999), Release::Finish)
            .expect("hog is seated");
        e.drop_lease(lease);
    });
    rig.step().expect("the head's resume prefill");
    assert_eq!(rig.seated(), [1], "the head is admitted again, and alone");
    rig.drain(200);
    rig.assert_all_correct();
    assert!(
        rig.sched.unified.barriers[0].is_none(),
        "the barrier lifted"
    );
}

/// Under the incremental output reserve, a victim the head preempted earlier
/// is the replica's oldest recompute waiter. Once it closes the replica, it is
/// admitted past the barrier the head kept when it preempted itself, and both
/// finish.
#[test]
fn a_closing_waiter_is_admitted_past_a_self_preempted_heads_barrier() {
    closing_waiter_passes_the_barrier(2048);
}

/// [`a_closing_waiter_is_admitted_past_a_self_preempted_heads_barrier`] with a
/// prefill budget the head's resume chunk fills: the barrier head must not be
/// planned ahead of the waiter its replica is closed for.
#[test]
fn a_closing_waiter_is_planned_before_a_budget_filling_barrier_head() {
    closing_waiter_passes_the_barrier(PAGE);
}

fn closing_waiter_passes_the_barrier(budget: usize) {
    let mut opts = RigOpts::new(4, 64, 6);
    opts.config.disagg.output_reserve = ImportOutputReserve::Incremental;
    opts.budget = budget;
    let mut rig = opts.build();
    rig.sched.unified.stuck_wait = Duration::ZERO;
    let incremental = |r: &mut Request| r.incremental_output = true;
    rig.submit_edited(1, &prompt(1, 0, 1, 1), 47, incremental);
    rig.submit_edited(2, &prompt(2, 0, 2, 1), 16, incremental);
    for _ in 0..20 {
        if rig.seated() == [1, 2] {
            break;
        }
        rig.step().expect("both prefill");
    }
    assert_eq!(rig.seated(), [1, 2], "both requests prefilled");
    // A pin takes the four free pages, so the head's growth must preempt.
    let hog = prompt(99, 0, 99, 4);
    let adm = Admit {
        id: ReqId(9999),
        tokens: &hog,
        media: &[],
        through: hog.len() as u32,
        presence: None,
        peer: None,
    };
    rig.kv.with_engine(0, |e| {
        e.try_admit(&adm, AdmitCtx::default())
            .expect("the hog fits");
    });
    for _ in 0..80 {
        rig.step();
        if rig.sched.requests.total_preemptions() >= 2 {
            break;
        }
    }
    assert_eq!(
        rig.sched.requests.total_preemptions(),
        2,
        "the head preempted the victim, then itself"
    );
    assert!(rig.seated().is_empty());
    assert!(
        rig.sched.unified.barriers[0].is_some_and(|b| b.head == RequestId(1)),
        "the head kept its barrier"
    );
    // The victim waited longest and closes the replica to the head.
    rig.sched
        .backdate_recompute_wait_for_test(RequestId(2), CLOSE_REPLICA_AFTER);
    rig.kv.with_engine(0, |e| {
        let lease = e
            .release(ReqId(9999), Release::Finish)
            .expect("hog is seated");
        e.drop_lease(lease);
    });
    rig.step();
    assert_eq!(
        rig.seated(),
        [2],
        "the waiter that closed the replica goes first"
    );
    rig.drain(400);
    rig.assert_all_correct();
}

// ---------------------------------------------------------------------------
// Progress under a tight pool
// ---------------------------------------------------------------------------

/// xorshift, so the workload is the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Submit a randomized workload (shared prefixes included) at random ticks and
/// run it to completion on a pool barely larger than one maximum request.
fn tight_workload(seed: u64, overlap: bool, dp: u32) -> u64 {
    tight_workload_with(seed, overlap, dp, None)
}

/// [`tight_workload`], optionally with speculative decode at draft width `k`.
fn tight_workload_with(seed: u64, overlap: bool, dp: u32, spec_k: Option<usize>) -> u64 {
    tight_workload_budget(seed, overlap, dp, spec_k, None)
}

/// [`tight_workload_with`] at a prefill token budget of `budget` (chunked
/// prefill when it is below the prompts).
fn tight_workload_budget(
    seed: u64,
    overlap: bool,
    dp: u32,
    spec_k: Option<usize>,
    budget: Option<usize>,
) -> u64 {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut opts = RigOpts::new(5, 96, 12);
    if let Some(k) = spec_k {
        opts.config = config(5, 96);
        opts.spec_k = Some(k);
    }
    if let Some(budget) = budget {
        opts.budget = budget;
    }
    if dp > 1 {
        opts.dp = dp;
    }
    let mut rig = opts.build();
    rig.sched.unified.stuck_wait = Duration::ZERO;
    let total = 24u64;
    let mut next = 1u64;
    let mut prev: Option<ReadyBatch> = None;
    if overlap {
        rig.sched.set_overlap_active(true);
    }
    let mut idle = 0;
    let mut cancelled: Vec<u64> = Vec::new();
    for tick in 0..6_000 {
        // Arrivals.
        while next <= total && rng.below(3) == 0 {
            let pages = 1 + rng.below(4) as usize;
            let family = rng.below(4);
            let p = prompt(family, 1 + rng.below(2) as usize, next, pages.max(2));
            let max_new = 1 + rng.below(24) as usize;
            rig.submit(next, &p, max_new);
            next += 1;
        }
        // Now and then the client goes away.
        if next > 1 && rng.below(14) == 0 {
            let id = 1 + rng.below(next - 1);
            if rig.max_new.remove(&id).is_some() {
                rig.sched.request_manager().enqueue_cancel(RequestId(id));
                cancelled.push(id);
            }
        }
        // `construct_batch` drains the arrivals, so `has_work` is only
        // trustworthy after it.
        let constructed = rig.sched.construct_batch();
        let finished = next > total && prev.is_none() && !rig.sched.has_work();
        match constructed {
            Some(batch) => {
                idle = 0;
                rig.check();
                if overlap {
                    if batch.sequences.iter().any(|s| s.is_prefilling)
                        && let Some(p) = prev.take()
                    {
                        rig.retire(p);
                    }
                    if let Some(p) = prev.replace(batch) {
                        rig.retire(p);
                    }
                } else {
                    rig.retire(batch);
                }
            }
            None => {
                if let Some(p) = prev.take() {
                    rig.retire(p);
                } else if rig.sched.has_work() {
                    idle += 1;
                    assert!(
                        idle < 200,
                        "seed {seed}: stalled with work at tick {tick}; seated {:?}",
                        rig.seated()
                    );
                }
            }
        }
        assert!(tick < 5_999, "seed {seed}: workload did not finish");
        if finished && !rig.sched.has_work() && prev.is_none() {
            break;
        }
    }
    assert!(next > total, "seed {seed}: not every request arrived");
    for id in cancelled {
        // A cancelled request ends with the cancellation, or finished first.
        let stream = &rig.streams[&id];
        assert!(
            stream.is_done(),
            "seed {seed}: cancelled request {id} never ended"
        );
    }
    rig.assert_all_correct_for(&format!("seed {seed} overlap {overlap} dp {dp}:"));
    assert_eq!(rig.kv.stats().seated, 0, "seed {seed}: seats leaked");
    rig.kv.stats().preempts
}

/// Seeds per workload test: a handful by default, `UNIFIED_SCHED_SEEDS=n` to
/// soak.
fn seeds() -> std::ops::RangeInclusive<u64> {
    let n = std::env::var("UNIFIED_SCHED_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    1..=n
}

fn soak(overlap: bool, dp: u32) {
    let preempts: u64 = seeds().map(|seed| tight_workload(seed, overlap, dp)).sum();
    assert!(
        preempts > 0,
        "the pool is tight enough to force preemptions"
    );
}

#[test]
fn a_tight_pool_neither_deadlocks_nor_livelocks_without_overlap() {
    soak(false, 1);
}

#[test]
fn a_tight_pool_neither_deadlocks_nor_livelocks_with_overlap() {
    soak(true, 1);
}

/// Speculative decode over the unified pool: verify rows reserve `k + 1`
/// positions, commit a variable number of tokens (1 to k + 1), and the output
/// stays the one an unspeculated run produces.
#[test]
fn speculative_decode_over_the_unified_pool_matches_the_unspeculated_output() {
    for k in [1, 2, 4] {
        let mut opts = RigOpts::new(4, 128, 40);
        opts.config = config(4, 128);
        opts.spec_k = Some(k);
        let mut rig = opts.build();
        for id in 1..=3 {
            rig.submit(id, &prompt(id, 1, id, 3), 20);
        }
        let mut verify_rows = 0usize;
        let mut widths = HashSet::new();
        for tick in 0..400 {
            let Some(batch) = rig.sched.construct_batch() else {
                assert!(
                    rig.sched.has_work() || tick > 0,
                    "k={k}: the first tick must build a batch"
                );
                if !rig.sched.has_work() {
                    break;
                }
                continue;
            };
            rig.check();
            if let Some(drafts) = &batch.spec_draft_tokens {
                verify_rows += drafts.len();
                widths.extend(drafts.iter().map(SmallVec::len));
                // The manager's step prices the verify window: each row
                // queries its last token plus its k drafts.
                let step = batch.kv_step(0).expect("a unified step");
                assert!(
                    step.max_lengths[0] as usize > k,
                    "k={k}: a verify row's query covers the drafts, got {:?}",
                    step.max_lengths
                );
            }
            rig.retire(batch);
        }
        assert!(verify_rows > 0, "k={k}: no verify step ran");
        assert_eq!(
            widths,
            HashSet::from([k]),
            "every verify row drafts k tokens"
        );
        rig.assert_all_correct_for(&format!("spec k={k}:"));
        assert_eq!(rig.kv.stats().seated, 0, "k={k}: seats leaked");
    }
}

/// The same, on a pool tight enough to force preemptions in the middle of
/// verify steps, with arrivals and cancels.
#[test]
fn a_tight_pool_with_speculative_decode_neither_deadlocks_nor_livelocks() {
    let preempts: u64 = seeds()
        .map(|seed| tight_workload_with(seed, false, 1, Some(2)))
        .sum();
    assert!(
        preempts > 0,
        "the pool forces preemptions under speculation"
    );
}

/// Chunked prefill under overlap: a seated mid-chunk prefill competes with new
/// admissions for pages, and a request preempted before it was ever
/// dispatched gives its pages back at once instead of holding them until the
/// next retire.
#[test]
fn a_tight_pool_with_chunked_prefill_and_overlap_makes_progress() {
    let preempts: u64 = seeds()
        .map(|seed| tight_workload_budget(seed, true, 1, None, Some(PAGE)))
        .sum();
    assert!(
        preempts > 0,
        "the pool is tight enough to force preemptions"
    );
}

#[test]
fn a_tight_data_parallel_pool_neither_deadlocks_nor_livelocks() {
    soak(false, 2);
    soak(true, 2);
}

// ---------------------------------------------------------------------------
// The decode fast path
// ---------------------------------------------------------------------------

/// A decode step whose rows all stay inside the pages they hold makes no call
/// into the manager's grow path (no grow, demand, step plan or `can_satisfy`,
/// so no lock for them) and moves no page; a step where a row crosses a page
/// boundary grows. The rows cross at different steps (staggered prompts), and
/// every output is still the un-preempted one.
#[test]
fn a_decode_step_inside_the_held_pages_skips_the_manager() {
    let mut rig = RigOpts::new(4, 256, 64).build();
    for id in 1..=4u64 {
        let tokens = family_prompt(id, 0, id, 2 * PAGE + 3 * id as usize);
        rig.submit(id, &tokens, 40);
    }
    let mut prefilled = false;
    let (mut quiet, mut crossing) = (0, 0);
    for _ in 0..30 {
        let calls = rig.kv.grow_path_calls();
        let held = |rig: &Rig| -> u64 { rig.kv.stats().leaves.iter().map(|l| l.active).sum() };
        let pages = held(&rig);
        let batch = rig.sched.construct_batch().expect("a batch");
        rig.check();
        let decode = batch.sequences.iter().all(|s| !s.is_prefilling);
        if prefilled && decode {
            // A decode row writes its token at `cached_token_count`: it
            // crosses into a new page when that starts one.
            let crosses = batch
                .sequences
                .iter()
                .any(|s| s.cached_token_count % PAGE == 0);
            if crosses {
                crossing += 1;
                assert!(rig.kv.grow_path_calls() > calls, "a crossing row grows");
            } else {
                quiet += 1;
                assert_eq!(
                    rig.kv.grow_path_calls(),
                    calls,
                    "a step inside the held pages calls no grow path"
                );
                assert_eq!(held(&rig), pages, "and takes no page");
            }
        }
        prefilled |= decode;
        let result = rig.execution(batch);
        rig.sched.advance(&result);
        rig.check();
    }
    assert!(
        quiet > 0 && crossing > 0,
        "{quiet} quiet, {crossing} crossing"
    );
    rig.drain(200);
    rig.assert_all_correct();
}

// ---------------------------------------------------------------------------
// Steps and overlap
// ---------------------------------------------------------------------------

/// The batch carries the unified step and none of the legacy recurrent-slot
/// fields.
#[test]
fn the_batch_carries_the_step_and_leaves_the_legacy_slot_fields_empty() {
    let mut rig = RigOpts::new(4, 128, 40).build();
    rig.submit(1, &prompt(1, 0, 1, 3), 3);
    let batch = rig.step().expect("prefill");
    assert_eq!(batch.kv_steps.len(), 1);
    let step = batch.kv_step(0).expect("step");
    assert_eq!(step.cache_lengths.as_slice(), &[0]);
    assert_eq!(step.real_rows, 1);
    assert_eq!(batch.kv_inputs.classes.len(), 1, "one entry per paged leaf");
}

/// A step that batches a prefill chunk with decode rows carries the split
/// record of its rows: the prefill rows lead, the one-token decode rows trail.
#[test]
fn a_mixed_step_carries_the_split_record_of_its_rows() {
    let mut opts = RigOpts::new(4, 128, 40);
    opts.in_flight_batching = true;
    let mut rig = opts.build();
    rig.submit(1, &prompt(1, 0, 1, 1), 20);
    let mut mixed = None;
    for tick in 0..30 {
        if tick == 2 {
            rig.submit(2, &prompt(2, 0, 2, 3), 3);
        }
        let Some(batch) = rig.step() else { continue };
        let prefill = batch.sequences.iter().filter(|s| s.is_prefilling).count();
        if prefill > 0 && prefill < batch.sequences.len() {
            mixed = Some(batch);
            break;
        }
    }
    let batch = mixed.expect("a step mixed a prefill chunk with a decode row");
    let record = batch.kv_step(0).expect("step").mixed_step_split;
    let leading = batch
        .sequences
        .iter()
        .take_while(|s| s.is_prefilling)
        .count();
    assert_eq!(record[0] as usize, leading, "{record:?}");
    assert_eq!(record[4], 1, "the decode rows are one token wide");
    rig.drain(200);
    rig.assert_all_correct();
}

/// Under overlap a forward that has been built but has not retired publishes
/// nothing: a request's pages enter the prefix cache only when its forward
/// retires.
#[test]
fn an_in_flight_forward_never_commits_early() {
    let mut rig = RigOpts::new(4, 128, 40).build();
    rig.sched.set_overlap_active(true);
    let p = prompt(7, 0, 7, 3);
    rig.submit(1, &p, 3);
    let batch = rig.sched.construct_batch().expect("prefill launch");
    rig.check();
    assert_eq!(
        rig.kv.resident_prefix_pages(0, &p, &[]),
        0,
        "constructed and launched, not retired: nothing is published"
    );
    // A second construct while the first is in flight changes nothing either.
    let _ = rig.sched.construct_batch();
    assert_eq!(rig.kv.resident_prefix_pages(0, &p, &[]), 0);
    rig.retire(batch);
    assert!(
        rig.kv.resident_prefix_pages(0, &p, &[]) > 0,
        "retiring the forward commits its pages"
    );
}

/// Cancelling a seated request that is waiting between chunks returns its
/// seat and pages immediately.
#[test]
fn cancelling_a_seated_request_returns_its_pages() {
    let mut opts = RigOpts::new(4, 128, 40);
    opts.budget = 2 * PAGE;
    let mut rig = opts.build();
    rig.submit(1, &prompt(1, 0, 1, 6), 2);
    rig.step().expect("first chunk");
    assert_eq!(rig.seated(), [1]);
    rig.sched.request_manager().enqueue_cancel(RequestId(1));
    rig.sched.process_cancellations();
    rig.check();
    assert!(rig.seated().is_empty());
    assert_eq!(rig.kv.stats().seated, 0);
}

// ---------------------------------------------------------------------------
// DP and recurrent rungs
// ---------------------------------------------------------------------------

/// A data-parallel batch carries one step per replica pool, each over its own
/// rows, in replica order.
#[test]
fn data_parallel_builds_one_step_per_replica() {
    let mut opts = RigOpts::new(8, 128, 30);
    opts.dp = 2;
    let mut rig = opts.build();
    for id in 1..=4 {
        rig.submit(id, &prompt(id, 0, id, 2), 3);
    }
    let batch = rig.step().expect("prefill");
    assert_eq!(batch.kv_steps.len(), 2, "a step per replica pool");
    assert_eq!(batch.data_parallel_splits.len(), 3);
    let (a, b) = (batch.kv_step(0).unwrap(), batch.kv_step(1).unwrap());
    assert_eq!(a.real_rows + b.real_rows, batch.sequences.len());
    assert_eq!(
        batch.data_parallel_splits[1], a.real_rows,
        "the first replica's rows come first"
    );
    assert!(
        a.real_rows > 0 && b.real_rows > 0,
        "load spread over both pools"
    );
    rig.drain(200);
    rig.assert_all_correct();
}

/// A recurrent model's prefill chunk short of the prompt end is never cut to
/// land a ladder rung, and the zero ops of the new request ride the step
/// instead of legacy slot zeroing.
#[test]
fn a_recurrent_prefill_chunk_is_never_cut_and_ops_ride_the_step() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 1)
        .max_seq_len(128)
        .max_batch(4);
    let kv = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(30)));
    let mut opts = RigOpts::new(4, 128, 30);
    opts.budget = 40;
    let sched = Scheduler::for_test(config(4, 128), kv.clone(), Some(policy(opts.budget)), VOCAB);
    let rt = RefCell::new(fake_rt(&kv));
    let mut rig = Rig {
        sched,
        kv,
        rt,
        replicas: 1,
        seat_cap: 4,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: None,
    };
    rig.submit(1, &prompt(1, 0, 1, 5), 3);
    let batch = rig.step().expect("first chunk");
    let width = batch.sequences[0].active_tokens.len();
    assert_eq!(width, 40, "the chunk runs at the policy's size");
    // The step's launch ran its ops: the live conv and state pages' zeros,
    // which the arena may merge into one run.
    let zeros = rig.rt.borrow().zero_tensor_range_calls();
    assert!(
        !zeros.is_empty(),
        "the live conv and state pages are zeroed by ops"
    );
    rig.drain(100);
    rig.assert_all_correct();
}

/// A Qwen3.8-shaped hybrid: 256-token pages, a full leaf and a coupled conv
/// and state pair whose bytes derive `R = 5` pages, in a pool far bigger than
/// the workload, with prefix caching on and an 8192-token prefill budget and
/// no per-row chunk cap.
fn qwen_like_rig() -> Rig {
    const QPAGE: usize = 256;
    let ts = TestSpec::new()
        .full("kv", 16)
        .recurrent_pair("conv", 3, "state", 72)
        .page_size(QPAGE as u32)
        .max_seq_len(4096)
        .max_batch(64);
    let kv = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(700)));
    // As the CLI configures a model with no sliding window: no per-row cap.
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 8192,
        ring_prefill_width: usize::MAX,
        ..DefaultSchedulingConfig::default()
    });
    let sched = Scheduler::for_test(config(64, 4096), kv.clone(), Some(policy), VOCAB);
    let rt = RefCell::new(fake_rt(&kv));
    Rig {
        sched,
        kv,
        rt,
        replicas: 1,
        seat_cap: 64,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: None,
    }
}

/// Step until the first batch with no prefill row; the prefill batches, as
/// `(rows, tokens)`.
fn prefill_forwards(rig: &mut Rig) -> Vec<(usize, usize)> {
    let mut forwards = Vec::new();
    for _ in 0..20 {
        let batch = rig.step().expect("work to do");
        let rows: Vec<usize> = batch
            .sequences
            .iter()
            .filter(|s| s.is_prefilling)
            .map(|s| s.active_tokens.len())
            .collect();
        if rows.is_empty() {
            return forwards;
        }
        forwards.push((rows.len(), rows.iter().sum()));
    }
    panic!("still prefilling after 20 steps: {forwards:?}");
}

/// A page-aligned hybrid prompt that fits the budget prefills in one forward
/// (its rung is its full depth), and an unaligned one is cut once, at its last
/// page boundary, so its prompt-end rung lands; the tail runs next step.
#[test]
fn a_hybrid_prompt_is_cut_only_at_the_last_page_boundary_of_an_unaligned_end() {
    for (len, want) in [
        (1024, vec![(1, 1024)]),
        (500, vec![(1, 256), (1, 244)]),
        (1025, vec![(1, 1024), (1, 1)]),
        (2112, vec![(1, 2048), (1, 64)]),
    ] {
        let mut rig = qwen_like_rig();
        rig.submit(1, &family_prompt(1, 0, 1, len), 3);
        assert_eq!(prefill_forwards(&mut rig), want, "a {len}-token prompt");
        rig.drain(50);
        rig.assert_all_correct();
    }
}

/// The prefix the next prefill of `id` resumes from: its first prefill row's
/// cached tokens.
fn resumed_from(rig: &mut Rig, id: u64) -> usize {
    let batch = rig.step().expect("the follower's first chunk");
    batch
        .sequences
        .iter()
        .find(|s| s.id.0 == id && s.is_prefilling)
        .expect("a prefill row")
        .cached_token_count
}

/// A 2112-token prompt publishes its prompt-end rung at 2048, and a follower
/// sharing those 2048 tokens resumes from all of them.
#[test]
fn a_follower_resumes_from_the_rung_at_the_last_page_boundary() {
    let mut rig = qwen_like_rig();
    rig.submit(1, &family_prompt(7, 2048, 1, 2112), 3);
    rig.drain(50);
    rig.submit(2, &family_prompt(7, 2048, 2, 2400), 3);
    assert_eq!(resumed_from(&mut rig, 2), 2048);
    rig.drain(50);
    rig.assert_all_correct();
}

/// A 500-token first turn that decodes 3 tokens computes 502 and leaves an
/// exact-end tail there (on by default for a hybrid plan), so the next turn
/// (the prompt, the reply and a new message) resumes from all 502, not from
/// the rung at 256.
#[test]
fn an_unaligned_turn_leaves_its_next_turn_a_hit_at_its_exact_end() {
    let mut rig = qwen_like_rig();
    let turn1 = family_prompt(8, 0, 1, 500);
    rig.submit(1, &turn1, 3);
    rig.drain(50);
    let mut turn2 = turn1.clone();
    turn2.extend(
        rig.output(1)
            .expect("turn 1 done")
            .iter()
            .map(|t| *t as u32),
    );
    turn2.extend(family_prompt(9, 0, 2, 100));
    rig.submit(2, &turn2, 3);
    assert_eq!(resumed_from(&mut rig, 2), 502);
    rig.drain(50);
    rig.assert_all_correct();
}

/// A 500-token turn that decodes 16 tokens computes 515: past the decode rung
/// at 512, its exact-end tail lets the next turn (the prompt, the reply and a
/// new message) resume from all 515.
#[test]
fn a_turn_that_decodes_past_a_page_leaves_its_next_turn_a_hit_at_its_exact_end() {
    let mut rig = qwen_like_rig();
    let turn1 = family_prompt(10, 0, 1, 500);
    rig.submit(1, &turn1, 16);
    rig.drain(50);
    let mut turn2 = turn1.clone();
    turn2.extend(
        rig.output(1)
            .expect("turn 1 done")
            .iter()
            .map(|t| *t as u32),
    );
    assert_eq!(turn2.len(), 516);
    turn2.extend(family_prompt(11, 0, 2, 100));
    rig.submit(2, &turn2, 3);
    assert_eq!(resumed_from(&mut rig, 2), 515);
    rig.drain(50);
    rig.assert_all_correct();
}

/// A burst of page-aligned hybrid prompts is never cut: 16 x 1024 tokens take
/// two full-budget forwards, eight whole prompts each in arrival order.
#[test]
fn a_burst_of_aligned_hybrid_prompts_prefills_in_two_full_budget_forwards() {
    let mut rig = qwen_like_rig();
    for id in 1..=16 {
        rig.submit(id, &family_prompt(id, 0, id, 1024), 3);
    }
    assert_eq!(prefill_forwards(&mut rig), vec![(8, 8192), (8, 8192)]);
    rig.drain(50);
    rig.assert_all_correct();
}

/// A burst of unaligned hybrid prompts is cut at each prompt's last page
/// boundary: in arrival order the row the budget ends on is cut back to a
/// boundary, so 16 x 1000 tokens take four forwards, the first short of the
/// budget by the cut.
#[test]
fn a_burst_of_unaligned_hybrid_prompts_batches_its_tails() {
    let mut rig = qwen_like_rig();
    for id in 1..=16 {
        rig.submit(id, &family_prompt(id, 0, id, 1000), 3);
    }
    assert_eq!(
        prefill_forwards(&mut rig),
        vec![(9, 6336), (15, 6800), (8, 2400), (2, 464)]
    );
    rig.drain(50);
    rig.assert_all_correct();
}

// ---------------------------------------------------------------------------
// The tier seam: a Loading request is held out until its load lands
// ---------------------------------------------------------------------------

/// One started lookup's state, which the test turns by hand.
#[derive(Default)]
struct Gate {
    answered: AtomicBool,
    /// The tier dropped the lookup unread.
    dropped: AtomicBool,
}

/// A started lookup that answers once the test says so.
struct GatedLookup {
    gate: Arc<Gate>,
    /// Whether an admission that waits on the lookup before it answered
    /// fails the test.
    strict: bool,
    id: u64,
    masks: Vec<Option<Vec<bool>>>,
}

impl PendingLookup for GatedLookup {
    fn ready(&self) -> bool {
        self.gate.answered.load(Ordering::Relaxed)
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        assert!(
            !self.strict || self.ready(),
            "request {}'s admission blocked on its unanswered tier lookup",
            self.id
        );
        self.masks
    }

    fn abort(&self) {
        self.gate.dropped.store(true, Ordering::Relaxed);
    }
}

/// One leaf's share of a started lookup, as the store is asked it: the leaf,
/// its page indices and their block hashes.
type StoreAsk = (PoolLeaf, Vec<u32>, Vec<u64>);

/// How a posted load ends, once the test settles it.
type Settle = Arc<Mutex<Option<bool>>>;

struct SettledHandle(Settle);

impl StoreHandle for SettledHandle {
    fn poll(&mut self) -> HandleState {
        match *self.0.lock().unwrap() {
            None => HandleState::Pending,
            Some(true) => HandleState::Landed,
            Some(false) => HandleState::Failed,
        }
    }
}

/// A store that keeps every page saved to it, answers each request's started
/// lookup when the test says so, and settles loads when told to. The rig
/// tags each request's dKV hint with its id, so the store can tell whose
/// lookup it is asked.
#[derive(Default)]
struct TestStore {
    pages: MemStore,
    /// Requests whose lookup was started ahead of their admission.
    prefetched: Mutex<Vec<u64>>,
    /// Each started lookup's leaf asks, in ask order.
    asks: Mutex<Vec<(u64, Vec<StoreAsk>)>>,
    /// Each request's latest started lookup.
    gates: Mutex<HashMap<u64, Arc<Gate>>>,
    /// While set, a started lookup answers at once, as the primer's does:
    /// the test answers the later ones by hand.
    auto_answer: AtomicBool,
    /// Whether an admission that waits on an unanswered lookup fails the
    /// test: it must wait in the queue instead, never block.
    strict: AtomicBool,
    loads: Mutex<Vec<Settle>>,
    /// The tier's clock, in seconds past its epoch.
    clock: Arc<AtomicU64>,
}

impl TestStore {
    /// Finish every load posted so far, successfully or not.
    fn complete_loads(&self, ok: bool) {
        for load in std::mem::take(&mut *self.loads.lock().unwrap()) {
            *load.lock().unwrap() = Some(ok);
        }
    }

    fn posted(&self) -> usize {
        self.loads.lock().unwrap().len()
    }

    /// The lookup of `id` answers.
    fn answer(&self, id: u64) {
        if let Some(gate) = self.gates.lock().unwrap().get(&id) {
            gate.answered.store(true, Ordering::Relaxed);
        }
    }

    /// The requests whose lookups have not answered and were not dropped.
    fn pending_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self
            .gates
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, g)| {
                !g.answered.load(Ordering::Relaxed) && !g.dropped.load(Ordering::Relaxed)
            })
            .map(|(id, _)| *id)
            .collect();
        ids.sort_unstable();
        ids
    }
}

impl TestStore {
    fn lookup(&self, replica: u32, leaf: PoolLeaf, hashes: &[u64]) -> Option<Vec<bool>> {
        self.pages.lookup(replica, leaf, hashes)
    }

    fn post_load(
        &self,
        _replica: u32,
        _leaf: PoolLeaf,
        _hashes: &[u64],
        _dst: &[u32],
    ) -> Box<dyn StoreHandle> {
        let settle = Settle::default();
        self.loads.lock().unwrap().push(Arc::clone(&settle));
        Box::new(SettledHandle(settle))
    }
}

impl LeafStore for TestStore {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[engine_kv::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| self.lookup(replica, ask.leaf, ask.hashes))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_kv::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn engine_kv::StoreHandle>, engine_kv::PostFailure>> {
        engine_kv::post_leaves_in_turn(loads, |load| {
            Ok(self.post_load(replica, load.leaf, load.hashes, load.dst))
        })
    }

    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Box<dyn PendingLookup> {
        let id = u64::from_le_bytes(
            hint.and_then(|h| h.try_into().ok())
                .expect("the rig tags each request's hint with its id"),
        );
        self.prefetched.lock().unwrap().push(id);
        self.asks.lock().unwrap().push((
            id,
            asks.iter()
                .map(|ask| (ask.leaf, ask.page_indices.to_vec(), ask.hashes.to_vec()))
                .collect(),
        ));
        let gate = Arc::new(Gate::default());
        if self.auto_answer.load(Ordering::Relaxed) {
            gate.answered.store(true, Ordering::Relaxed);
        }
        self.gates.lock().unwrap().insert(id, Arc::clone(&gate));
        Box::new(GatedLookup {
            gate,
            strict: self.strict.load(Ordering::Relaxed),
            id,
            masks: self.lookup_leaves(replica, asks, hint),
        })
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: PoolLeaf,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.pages
            .post_save(replica, leaf, hashes, src, placement_keys)
    }
}

/// A tier over a fresh [`TestStore`] for the rig's one leaf, on the store's
/// clock.
fn test_tier() -> Arc<LeafTier<TestStore>> {
    let store = TestStore::default();
    let clock = Arc::clone(&store.clock);
    let epoch = Instant::now();
    Arc::new(
        LeafTier::new(store, vec![true]).with_clock(Box::new(move || {
            epoch + Duration::from_secs(clock.load(Ordering::Relaxed))
        })),
    )
}

/// A rig whose first request has run to completion and been saved to a tier,
/// with the local prefix cache then dropped: the next request with the same
/// prompt finds its pages only in the tier.
fn tiered_rig(pool_pages: u64) -> (Rig, Arc<LeafTier<TestStore>>, Vec<u32>) {
    let mut rig = RigOpts::new(4, 128, pool_pages).build();
    let tier = test_tier();
    tier.store().auto_answer.store(true, Ordering::Relaxed);
    rig.kv.attach_tier(tier.clone());
    let p = prompt(11, 4, 1, 4);
    rig.submit(1, &p, 2);
    rig.drain(50);
    // The per-step flush stages and posts the saves; the next tick polls them.
    let _ = rig.sched.construct_batch();
    let _ = rig.sched.construct_batch();
    assert!(
        !tier.store().pages.blocks.lock().unwrap().is_empty(),
        "committed pages were saved"
    );
    rig.kv.reset_prefix_cache();
    (rig, tier, p)
}

#[test]
fn a_request_with_a_tier_hit_waits_for_its_load_and_then_runs_from_the_hit() {
    let (mut rig, tier, p) = tiered_rig(40);
    rig.submit(2, &p, 2);
    // Admitted from the tier: seated, loading, not in any batch.
    assert!(
        rig.sched.construct_batch().is_none(),
        "a loading request cannot run"
    );
    assert_eq!(rig.seated(), [2]);
    assert_eq!(tier.store().posted(), 1, "one load was posted");
    for _ in 0..5 {
        assert!(rig.sched.construct_batch().is_none());
    }
    // The load lands: the request runs from the hit.
    tier.store().complete_loads(true);
    let batch = rig.step().expect("the loaded request runs");
    let seq = &batch.sequences[0];
    assert!(seq.is_prefilling);
    assert_eq!(
        seq.cached_token_count,
        3 * PAGE,
        "the tier hit is the cached prefix"
    );
    rig.drain(50);
    assert_eq!(rig.output(2).unwrap(), expected(2, 2));
}

/// A prompt whose prefix the tier holds starts its load before the policy
/// plans the step, so it draws nothing from the step's budget: the cold
/// prompt queued behind it gets the whole budget and finishes its prefill in
/// one step, rather than a share beside a row that only loads.
#[test]
fn a_tier_hit_loads_outside_the_budget_and_the_cold_prompt_takes_all_of_it() {
    let mut opts = RigOpts::new(4, 128, 60);
    opts.budget = 4 * PAGE;
    let mut rig = opts.build();
    let tier = test_tier();
    tier.store().auto_answer.store(true, Ordering::Relaxed);
    rig.kv.attach_tier(tier.clone());
    let p = prompt(11, 4, 1, 4);
    rig.submit(1, &p, 2);
    rig.drain(50);
    let _ = rig.sched.construct_batch();
    let _ = rig.sched.construct_batch();
    rig.kv.reset_prefix_cache();

    rig.submit(2, &p, 2);
    rig.submit(3, &prompt(99, 0, 7, 4), 2);
    let batch = rig.step().expect("the cold prompt runs");
    assert_eq!(
        batch.sequences.iter().map(|s| s.id.0).collect::<Vec<_>>(),
        [3],
        "the loading prompt is not in the step"
    );
    assert_eq!(rig.seated(), [2, 3]);
    assert_eq!(tier.store().posted(), 1, "the tier hit's load started");
    assert_eq!(
        rig.sched.requests.generated_token_count(RequestId(3)),
        1,
        "the cold prompt took the whole budget and finished its prefill"
    );
    tier.store().complete_loads(true);
    rig.drain(50);
    rig.assert_all_correct();
}

/// A tier-hit prompt queued behind more than a step of cold work starts its
/// load only once the work ahead of it fits one step's budget, under every
/// fill: a load started further back pins its pages for steps. Its load then
/// lands and the prompt runs.
#[test]
fn a_tier_hit_loads_once_the_work_ahead_fits_a_step() {
    for shortest_first in [false, true] {
        let mut opts = RigOpts::new(4, 128, 60);
        opts.budget = 4 * PAGE;
        opts.shortest_first = shortest_first;
        let mut rig = opts.build();
        let tier = test_tier();
        tier.store().auto_answer.store(true, Ordering::Relaxed);
        rig.kv.attach_tier(tier.clone());
        let p = prompt(11, 4, 1, 4);
        rig.submit(1, &p, 2);
        rig.drain(50);
        let _ = rig.sched.construct_batch();
        let _ = rig.sched.construct_batch();
        rig.kv.reset_prefix_cache();

        // Two steps of cold work, then the tier hit.
        rig.submit(3, &prompt(97, 0, 7, 4), 2);
        rig.submit(4, &prompt(98, 0, 8, 4), 2);
        rig.submit(2, &p, 2);
        let fill = if shortest_first { "sjf" } else { "fcfs" };
        let _ = rig.step().expect("the cold prompts run");
        assert_eq!(
            tier.store().posted(),
            0,
            "fill {fill}: a step of work ahead holds the load"
        );
        let mut steps = 0;
        while tier.store().posted() == 0 {
            steps += 1;
            assert!(steps < 10, "fill {fill}: the tier hit's load never started");
            let _ = rig.step();
        }
        tier.store().complete_loads(true);
        rig.drain(50);
        rig.assert_all_correct();
    }
}

/// Under an arrival-order fill, a tier load refused pages holds only the new
/// prompts queued behind it: an older cold prompt ahead of it still runs.
/// The pool shrinks until the load is refused while the decoder runs.
#[test]
fn a_stalled_tier_load_holds_only_the_prompts_behind_it() {
    let mut stalled = false;
    for pool in (10..40).rev() {
        let mut rig = RigOpts::new(4, 128, pool).build();
        let tier = test_tier();
        tier.store().auto_answer.store(true, Ordering::Relaxed);
        rig.kv.attach_tier(tier.clone());
        let p = prompt(11, 4, 1, 4);
        rig.submit(1, &p, 2);
        rig.drain(50);
        let _ = rig.sched.construct_batch();
        let _ = rig.sched.construct_batch();
        rig.kv.reset_prefix_cache();

        // A decoder holds most of the pool, its 96 + 30 tokens inside the
        // 128-token context.
        rig.submit(5, &prompt(50, 0, 5, 6), 30);
        let _ = rig.step();
        rig.submit(3, &prompt(97, 0, 7, 1), 2);
        rig.submit(2, &p, 2);
        let Some(batch) = rig.step() else {
            continue;
        };
        if tier.store().posted() > 0 || rig.seated().contains(&2) {
            // The load fit this pool.
            continue;
        }
        stalled = true;
        assert!(
            batch.sequences.iter().any(|s| s.id.0 == 3),
            "pool {pool}: the older cold prompt runs beside the stalled load"
        );
        // The stalled load starts once the decoder frees its pages; the tier
        // lands every load it is given.
        let mut idle = 0;
        while rig.sched.has_work() {
            tier.store().complete_loads(true);
            if rig.step().is_some() {
                idle = 0;
            } else {
                idle += 1;
                assert!(idle < 50, "pool {pool}: no progress with loads landing");
            }
        }
        rig.assert_all_correct();
        break;
    }
    assert!(stalled, "no pool refused the load");
}

#[test]
fn a_queued_requests_tier_lookup_starts_before_its_admission() {
    let (mut rig, tier, p) = tiered_rig(40);
    tier.store().prefetched.lock().unwrap().clear();
    rig.submit(2, &p, 2);
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(rig.seated(), [2]);
    assert_eq!(
        *tier.store().prefetched.lock().unwrap(),
        [2],
        "the lookup was started once, while the request was queued"
    );
}

#[test]
fn a_failed_load_recomputes_from_the_surviving_prefix() {
    let (mut rig, tier, p) = tiered_rig(40);
    rig.submit(2, &p, 2);
    assert!(rig.sched.construct_batch().is_none());
    tier.store().complete_loads(false);
    let batch = rig
        .step()
        .expect("the request recomputes after the failed load");
    let seq = &batch.sequences[0];
    assert!(seq.is_prefilling);
    assert_eq!(
        seq.cached_token_count, 0,
        "nothing survived locally: recompute from zero"
    );
    rig.drain(50);
    assert_eq!(rig.output(2).unwrap(), expected(2, 2));
}

// ---------------------------------------------------------------------------
// The host tier's lookup worker
// ---------------------------------------------------------------------------

/// Pages in a prompt whose tier lookup asks more hashes than the host tier
/// answers on the engine thread.
const HOST_PROMPT_PAGES: usize = 4200;

/// A host-tier plane that holds every block it is asked about and lands every
/// transfer at once, so a request's whole committed prefix is a tier hit. A
/// lookup on the store's lookup worker waits while `held` is set.
struct ResidentPlane {
    held: Arc<AtomicBool>,
    worker_lookups: Arc<AtomicU64>,
}

impl ResidentPlane {
    fn landed(blocks: usize) -> PlaneTransfer {
        PlaneTransfer {
            counter: Counter::new(0),
            taken: blocks,
            already_held: 0,
        }
    }
}

impl TierPlane for ResidentPlane {
    fn lookup(&mut self, _leaf: usize, hashes: &[BlockHash]) -> Vec<bool> {
        if std::thread::current().name() == Some("kv-host-lookup") {
            self.worker_lookups.fetch_add(1, Ordering::SeqCst);
            while self.held.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        vec![true; hashes.len()]
    }

    fn load(
        &mut self,
        _replica: usize,
        _leaf: usize,
        hashes: &[BlockHash],
        _dst: &[usize],
    ) -> Result<PlaneTransfer, String> {
        Ok(Self::landed(hashes.len()))
    }

    fn offload(
        &mut self,
        _replica: usize,
        _leaf: usize,
        hashes: &[BlockHash],
        _src: &[usize],
    ) -> Result<PlaneTransfer, String> {
        Ok(Self::landed(hashes.len()))
    }

    fn touch_plan(&self, _hashes: &[BlockHash]) -> Vec<(usize, Vec<BlockHash>)> {
        Vec::new()
    }

    fn touch_leaf(&mut self, _leaf: usize, _ordered: &[BlockHash]) {}

    fn reset_prefix_cache(&mut self) {}

    fn shutdown(&mut self) {}
}

/// The host tier with every lookup answered on the engine thread, as the seam's
/// default `prefetch_leaves` answers it, and every other call forwarded: the
/// reference the lookup worker's answer must match.
struct InlineHostTier(HostTierStore<ResidentPlane>);

impl LeafStore for InlineHostTier {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        self.0.lookup_leaves(replica, asks, hint)
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_kv::LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        self.0.post_load_leaves(replica, loads, hint)
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: PoolLeaf,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.0.post_save(replica, leaf, hashes, src, placement_keys)
    }

    fn rung_saves(&self) -> engine_kv::RungSaves {
        self.0.rung_saves()
    }

    fn touch(
        &self,
        replica: u32,
        leaf: PoolLeaf,
        hashes: &[u64],
        sources: &[Arc<engine_kv::DkvSource>],
    ) {
        self.0.touch(replica, leaf, hashes, sources);
    }

    fn touch_refreshes_every_leaf(&self) -> bool {
        self.0.touch_refreshes_every_leaf()
    }

    fn reset_prefix_cache(&self) {
        self.0.reset_prefix_cache();
    }
}

/// Clears a [`ResidentPlane`]'s hold when dropped.
struct ReleaseOnDrop(Arc<AtomicBool>);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A host-tier plane, its hold, and the count of lookups that reached its
/// lookup worker.
fn resident_plane(held: bool) -> (ResidentPlane, Arc<AtomicBool>, Arc<AtomicU64>) {
    let held = Arc::new(AtomicBool::new(held));
    let worker_lookups = Arc::new(AtomicU64::new(0));
    let plane = ResidentPlane {
        held: Arc::clone(&held),
        worker_lookups: Arc::clone(&worker_lookups),
    };
    (plane, held, worker_lookups)
}

/// A rig that fits a [`HOST_PROMPT_PAGES`] prompt, over `store` on a frozen
/// tier clock, so no lookup reaches its deadline however slow the host.
fn host_tier_rig(store: impl LeafStore + 'static) -> Rig {
    let max_seq_len = u32::try_from((HOST_PROMPT_PAGES + 4) * PAGE).expect("fits");
    let rig = RigOpts::new(4, max_seq_len, 2 * HOST_PROMPT_PAGES as u64 + 64).build();
    let epoch = Instant::now();
    rig.kv.attach_tier(Arc::new(
        LeafTier::new(store, vec![true]).with_clock(Box::new(move || epoch)),
    ));
    rig
}

/// Steps until request `id` runs and returns the cached prefix of its first
/// step. A lookup or load still out leaves a step empty, so this polls.
fn first_cached_tokens(rig: &mut Rig, id: u64) -> usize {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(seq) = rig
            .step()
            .and_then(|batch| batch.sequences.into_iter().find(|s| s.id.0 == id))
        {
            return seq.cached_token_count;
        }
        assert!(Instant::now() < deadline, "request {id} never ran");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A host-tier lookup big enough for the lookup worker cordons its request
/// until the worker answers, then admits it with the hit the engine-thread
/// lookup gives the same prompt.
#[test]
fn a_host_tier_lookup_on_its_worker_cordons_then_admits_the_inline_hit() {
    let p = prompt(11, 0, 1, HOST_PROMPT_PAGES);
    let (plane, _, inline_worker_lookups) = resident_plane(false);
    let mut rig = host_tier_rig(InlineHostTier(HostTierStore::new(plane, vec![true], 1)));
    rig.submit(2, &p, 2);
    let inline_hit = first_cached_tokens(&mut rig, 2);
    rig.drain(50);
    rig.assert_all_correct();
    assert_eq!(inline_worker_lookups.load(Ordering::SeqCst), 0);
    assert!(
        inline_hit >= (HOST_PROMPT_PAGES - 1) * PAGE,
        "the tier serves the prompt's prefix: {inline_hit} cached tokens"
    );

    let (plane, held, worker_lookups) = resident_plane(true);
    let mut rig = host_tier_rig(HostTierStore::new(plane, vec![true], 1));
    // Dropped before the rig, on a failed assert too, so the rig's drop can
    // join the lookup worker the plane holds.
    let release = ReleaseOnDrop(held);
    rig.submit(2, &p, 2);
    for _ in 0..3 {
        assert!(rig.sched.construct_batch().is_none());
    }
    assert!(rig.seated().is_empty(), "the request waits on its lookup");
    assert_eq!(rig.kv.stats().tier_lookups_cordoned, 3);
    let deadline = Instant::now() + Duration::from_secs(10);
    while worker_lookups.load(Ordering::SeqCst) == 0 {
        assert!(
            Instant::now() < deadline,
            "the lookup never reached the worker"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(release);
    assert_eq!(
        first_cached_tokens(&mut rig, 2),
        inline_hit,
        "the worker's answer admits the inline lookup's hit"
    );
    assert_eq!(rig.kv.stats().tier_lookups_given_up, 0);
    rig.drain(50);
    rig.assert_all_correct();
}

// ---------------------------------------------------------------------------
// Request-owned tier lookups: asked once at enqueue, read at admission
// ---------------------------------------------------------------------------

/// [`tiered_rig`] with the tier strict once the primer is done: an admission
/// that blocks on a lookup that has not answered fails the test.
fn tiered_rig_held(pool_pages: u64) -> (Rig, Arc<LeafTier<TestStore>>, Vec<u32>) {
    let mut rig = RigOpts::new(4, 128, pool_pages).build();
    let tier = test_tier();
    tier.store().auto_answer.store(true, Ordering::Relaxed);
    rig.kv.attach_tier(tier.clone());
    let p = prompt(11, 4, 1, 4);
    rig.submit(1, &p, 2);
    rig.drain(50);
    let _ = rig.sched.construct_batch();
    let _ = rig.sched.construct_batch();
    assert!(
        !tier.store().pages.blocks.lock().unwrap().is_empty(),
        "committed pages were saved"
    );
    rig.kv.reset_prefix_cache();
    tier.store().prefetched.lock().unwrap().clear();
    tier.store().auto_answer.store(false, Ordering::Relaxed);
    tier.store().strict.store(true, Ordering::Relaxed);
    (rig, tier, p)
}

/// Every queued request is asked once, however many passes it waits, and
/// none admits until its own answer is in; nothing waits on the engine
/// thread.
#[test]
fn each_queued_request_is_asked_once_and_admits_on_its_answer() {
    let (mut rig, tier, p) = tiered_rig_held(60);
    for id in 2..=4u64 {
        rig.submit(id, &p, 2);
    }
    for _ in 0..3 {
        assert!(rig.sched.construct_batch().is_none());
    }
    assert_eq!(
        *tier.store().prefetched.lock().unwrap(),
        [2, 3, 4],
        "each lookup is started once"
    );
    assert!(rig.seated().is_empty(), "no admission blocks on its answer");
    for id in 2..=4u64 {
        tier.store().answer(id);
    }
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(rig.seated(), [2, 3, 4], "every admission reads its answer");
    let stats = rig.kv.stats();
    assert_eq!(stats.tier_lookups_cordoned, 9);
    assert_eq!(stats.tier_lookups_given_up, 0);
    assert_eq!(tier.store().posted(), 3);
    assert_eq!(*tier.store().prefetched.lock().unwrap(), [2, 3, 4]);
    tier.store().complete_loads(true);
    rig.drain(50);
    rig.assert_all_correct();
}

#[test]
fn tier_lookups_cordoned_counts_each_unanswered_candidate_once_per_pass() {
    let (mut rig, tier, p) = tiered_rig_held(60);
    for id in 2..=4 {
        rig.submit(id, &p, 2);
    }
    assert_eq!(rig.kv.stats().tier_lookups_cordoned, 0);
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(rig.kv.stats().tier_lookups_cordoned, 3);
    tier.store().answer(3);
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(rig.kv.stats().tier_lookups_cordoned, 5);
}

/// A queued request's tier ask is built from its own page keys, not from a
/// hash of its prompt: corrupting one of request 2's keys changes its ask and
/// leaves the asks of the requests beside it alone.
#[test]
fn a_tier_ask_follows_the_requests_own_page_keys() {
    let mut arms: Vec<Vec<(u64, Vec<StoreAsk>)>> = Vec::new();
    let mut corrupted: Option<Arc<[PageKey]>> = None;
    for corrupt in [false, true] {
        let (mut rig, tier, p) = tiered_rig_held(60);
        tier.store().asks.lock().unwrap().clear();
        for id in 2..=4u64 {
            rig.submit_edited(id, &p, 2, |req| {
                if corrupt && id == 2 {
                    req.prefix_keys.clone_from(&corrupted);
                }
            });
        }
        for _ in 0..3 {
            assert!(rig.sched.construct_batch().is_none());
        }
        if corrupted.is_none() {
            let keys = rig
                .sched
                .requests()
                .get_seated_or_queued(RequestId(2))
                .and_then(|req| req.prefix_keys.clone())
                .expect("the first pass hashed the prompt");
            let mut wrong: Vec<PageKey> = keys.iter().copied().collect();
            wrong[1] = PageKey::from(0xdead_beef);
            corrupted = Some(Arc::from(wrong));
        }
        let asks = tier.store().asks.lock().unwrap().clone();
        let asked: Vec<u64> = asks.iter().map(|(id, _)| *id).collect();
        assert_eq!(asked, [2, 3, 4], "corrupt {corrupt}");
        arms.push(asks);
    }
    assert_ne!(
        arms[1][0].1, arms[0][0].1,
        "the ask followed the corrupted page keys, not the prompt"
    );
    assert_eq!(arms[1][1..], arms[0][1..]);
}

/// A queued request that already generated, as a recompute preemption
/// leaves it (`processed_prompt_tokens` back at 0), is asked over its prompt
/// and generated tokens: its page keys extend over what it generated, so the
/// query matches the one a fresh request whose prompt holds both gets.
#[test]
fn a_preempted_requests_tier_ask_covers_its_generated_tokens() {
    let full = prompt(11, 4, 1, 4);
    let (head, tail) = full.split_at(full.len() - 2 * PAGE);
    let mut asked: Vec<Vec<StoreAsk>> = Vec::new();
    for generated in [false, true] {
        let (mut rig, tier, _) = tiered_rig_held(60);
        tier.store().asks.lock().unwrap().clear();
        if generated {
            rig.submit_edited(2, head, 2, |req| {
                req.generated_tokens = tail.iter().map(|t| i64::from(*t)).collect();
            });
        } else {
            rig.submit(2, &full, 2);
        }
        assert!(rig.sched.construct_batch().is_none());
        let asks = tier.store().asks.lock().unwrap().clone();
        assert_eq!(asks.len(), 1, "generated {generated}");
        asked.push(asks[0].1.clone());
    }
    assert_eq!(asked[0], asked[1]);
}

/// A lookup unanswered at its deadline stops holding its request, which
/// admits as a miss and recomputes its prompt: it is never asked again and
/// never read on the engine thread.
#[test]
fn a_lookup_past_its_deadline_admits_its_request_as_a_miss() {
    let (mut rig, tier, p) = tiered_rig_held(60);
    rig.submit(2, &p, 2);
    assert!(rig.sched.construct_batch().is_none());
    assert!(rig.seated().is_empty(), "the lookup has not answered");
    tier.store().clock.store(6, Ordering::Relaxed);
    let batch = rig
        .sched
        .construct_batch()
        .expect("the request runs as a miss");
    assert_eq!(batch.sequences[0].cached_token_count, 0);
    assert_eq!(tier.store().posted(), 0, "a miss loads nothing");
    assert_eq!(rig.kv.stats().tier_lookups_given_up, 1);
    assert_eq!(*tier.store().prefetched.lock().unwrap(), [2]);
    assert_eq!(tier.store().pending_ids(), Vec::<u64>::new());
}

/// A request still loading is a legal victim: its load is cordoned, its pages
/// count as freed only once the load drains, and the head is not handed a
/// second victim in the meantime.
#[test]
fn a_loading_victim_is_cordoned_and_the_head_waits_for_it() {
    // Nine pages: the head holds 3, the request loading from the tier takes 4,
    // and the gate keeps both one-page decode reserves free. The head needs 7
    // pages in all, more than the cordoned landing pages leave it.
    let (mut rig, tier, p) = tiered_rig(9);
    rig.submit(3, &prompt(21, 0, 3, 3), 60);
    rig.submit(2, &p, 2);
    rig.step().expect("the head prefills while the other loads");
    assert_eq!(rig.seated(), [3, 2], "seats read oldest arrival first");
    let mut ticks = 0;
    loop {
        let batch = rig.step();
        if rig.sched.requests.total_preemptions() > 0 {
            assert!(
                batch.is_none(),
                "the head is deferred on the tick it cordons a loading victim"
            );
            break;
        }
        ticks += 1;
        assert!(ticks < 60, "the head never ran out of pages");
    }
    assert_eq!(
        rig.seated(),
        [3],
        "the loading request was the victim, the head kept its seat"
    );
    // The load is still outstanding. The head runs while it has pages and
    // waits when it has none, but is never given a second victim, preempted
    // or failed.
    for _ in 0..40 {
        rig.step();
        assert_eq!(rig.seated(), [3]);
        assert_eq!(rig.sched.requests.total_preemptions(), 1);
    }
    // The orphaned load completes and frees the pages; the preempted request
    // is admitted again (its tier hit posts a fresh load, which lands too).
    for _ in 0..400 {
        tier.store().complete_loads(true);
        if rig.step().is_none() && !rig.sched.has_work() {
            break;
        }
    }
    assert!(!rig.sched.has_work(), "both requests finished");
    assert_eq!(rig.output(2).unwrap(), expected(2, 2));
    assert_eq!(rig.output(3).unwrap(), expected(3, 60));
    assert_eq!(rig.kv.stats().seated, 0);
}

// ---------------------------------------------------------------------------
// The admission gate is exact
// ---------------------------------------------------------------------------

/// A rig whose pool holds the four full pages of a finished request in the
/// prefix cache (family 5, unreferenced) and runs request 2 (two pages,
/// decoding).
fn cached_prefix_rig(pool_pages: u64, budget: usize, max_seq_len: u32) -> Rig {
    let mut opts = RigOpts::new(4, max_seq_len, pool_pages);
    opts.budget = budget;
    let mut rig = opts.build();
    rig.submit(1, &prompt(5, 4, 1, 4), 1);
    rig.drain(50);
    assert_eq!(
        rig.kv.resident_prefix_pages(0, &prompt(5, 4, 99, 6), &[]),
        4,
        "the finished prompt's pages are cached"
    );
    rig.submit(2, &prompt(9, 0, 2, 2), 10);
    rig.step().expect("prefill of the running row");
    assert_eq!(rig.seated(), [2]);
    rig
}

/// The gate claims the candidate's own cached hit instead of counting it as
/// evictable supply for the running rows: with one free page, a request whose
/// four-page hit is the only evictable memory waits, rather than being
/// admitted and preempted by the running row's next grow.
#[test]
fn the_gate_does_not_count_the_candidates_own_hit_as_free() {
    let mut rig = cached_prefix_rig(7, 2048, 7 * PAGE as u32);
    // One fresh page past the hit, its decode reserve and the running row's
    // reserve: three pages, one free.
    rig.submit(3, &prompt(5, 4, 3, 5), 4);
    rig.step().expect("the running row decodes");
    assert_eq!(rig.seated(), [2], "the candidate waits for the running row");
    rig.drain(200);
    rig.assert_all_correct();
    assert_eq!(
        rig.kv.stats().preempts,
        0,
        "nothing was admitted to be evicted"
    );
}

/// The gate prices the first chunk from the hit: a chunk of `budget` tokens
/// after a four-page hit ends six pages in, not two.
#[test]
fn the_gate_prices_the_first_chunk_past_the_hit() {
    let mut rig = cached_prefix_rig(9, 2 * PAGE, 9 * PAGE as u32);
    // Two chunk pages past the hit, the candidate's reserve and the running
    // row's: four pages, three free (the hit is the candidate's own).
    rig.submit(3, &prompt(5, 4, 3, 8), 2);
    rig.step().expect("the running row decodes");
    assert_eq!(rig.seated(), [2], "the candidate waits for the running row");
    rig.drain(300);
    rig.assert_all_correct();
    assert_eq!(rig.kv.stats().preempts, 0);
}

// ---------------------------------------------------------------------------
// Arrival order bookkeeping
// ---------------------------------------------------------------------------

/// A preempted request cancelled while it waits in the queue gives back its
/// arrival order: nothing is left once every request has ended.
#[test]
fn a_preempted_request_cancelled_in_the_queue_leaves_no_arrival() {
    let mut rig = RigOpts::new(4, 64, 6).build();
    for id in 1..=3 {
        rig.submit(id, &prompt(id, 0, id, 2), 4);
    }
    rig.step().expect("prefill of all three");
    rig.step().expect("a decode batch");
    assert!(!rig.seated().contains(&3), "the youngest was preempted");
    rig.max_new.remove(&3);
    rig.sched.request_manager().enqueue_cancel(RequestId(3));
    rig.sched.process_cancellations();
    rig.check();
    assert!(rig.streams[&3].is_done(), "the cancel ended the request");
    rig.drain(300);
    rig.assert_all_correct();
    assert_eq!(rig.sched.unified.arrivals.len(), 0, "an arrival leaked");
}

// ---------------------------------------------------------------------------
// Disaggregated imports
// ---------------------------------------------------------------------------

/// A transfer connector whose imports land when the test says so.
#[derive(Default)]
struct TestTransfer {
    landed: Mutex<Vec<RequestId>>,
    started: Mutex<Vec<RequestId>>,
    targets: Mutex<Vec<ImportTargets>>,
}

impl KvTransferConnector for TestTransfer {
    fn reads_suffix(&self) -> bool {
        true
    }

    fn capabilities(&self) -> DisaggCapabilities {
        DisaggCapabilities {
            kv_import: true,
            ..DisaggCapabilities::default()
        }
    }

    fn export(
        &self,
        _id: RequestId,
        _snapshot: &ExportSnapshot,
        _tokens: &[i64],
        _lease: Option<Duration>,
        _images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        Err(KvTransferError::Unsupported)
    }

    fn on_release(&self, _id: RequestId) -> bool {
        false
    }

    fn release_export(&self, _handle: &[u8]) -> bool {
        false
    }

    fn plan_import(
        &self,
        _id: RequestId,
        _handle: &[u8],
        tokens: &[i64],
        _images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        Ok(tokens.len() - 1)
    }

    fn import_origins(&self, _id: RequestId) -> Vec<GroupPages> {
        Vec::new()
    }

    fn start_import(&self, id: RequestId, targets: &ImportTargets) -> Result<(), KvTransferError> {
        self.started.lock().unwrap().push(id);
        self.targets.lock().unwrap().push(targets.clone());
        Ok(())
    }

    fn abort_import(&self, _id: RequestId) {}

    fn poll(&self) -> TransferPoll {
        TransferPoll {
            imports: std::mem::take(&mut *self.landed.lock().unwrap())
                .into_iter()
                .map(|id| (id, ImportOutcome::Landed))
                .collect(),
            ..TransferPoll::default()
        }
    }

    fn imports_in_flight(&self) -> bool {
        !self.started.lock().unwrap().is_empty()
    }

    fn pending(&self) -> bool {
        false
    }
}

impl Rig {
    fn submit_import(&mut self, id: u64, prompt: &[u32], max_new: usize) {
        self.max_new.insert(id, max_new);
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        self.streams.insert(id, Arc::clone(&stream));
        let mut req = request(id, prompt, max_new);
        req.stream = Some(stream);
        req.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
            &b"handle"[..],
        )))));
        self.sched.request_mgr.enqueue(req);
    }
}

/// Whether a step of the batch's first request starts its state from
/// `generated` committed tokens.
fn starts_from(
    batch: &engine_core::ReadyBatch,
    session: &WatermarkSession,
    generated: &[i64],
) -> bool {
    let request = Request {
        generated_tokens: generated.iter().copied().collect(),
        ..Request::default()
    };
    batch.sequences[0].initial_state.as_deref() == Some(&session.start(&request)[..])
}

#[test]
fn a_watermarked_import_starts_once_under_speculative_overlap() {
    let mut opts = RigOpts::new(4, 128, 40);
    opts.spec_k = Some(2);
    let mut rig = opts.build();
    rig.sched.set_overlap_active(true);
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    for (id, marker) in [(1, None), (2, Some(9))] {
        let session = WatermarkSession::DualKey(dual_key::Session::for_test(marker));
        rig.submit_edited(id, &prompt(21, 0, id, 3), 24, |req| {
            req.watermark = Some(session.clone());
            req.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
                &b"handle"[..],
            )))));
        });
        assert!(rig.sched.construct_batch().is_none());
        transfer.landed.lock().unwrap().push(RequestId(id));
        let first = rig.sched.construct_batch().expect("landed import");
        assert!(!first.sequences[0].is_prefilling);
        assert_eq!(
            first.sequences[0].seat, 1,
            "each import takes the seat the last one left"
        );
        assert!(starts_from(&first, &session, &[]));

        let second = rig.sched.construct_batch().expect("overlapped verify");
        assert_eq!(second.sequences[0].seat, first.sequences[0].seat);
        assert_eq!(second.sequences[0].initial_state, None);
        rig.retire(first);
        rig.retire(second);
        rig.drain_overlap(100);
    }
    rig.assert_all_correct();
}

#[test]
fn only_the_final_prefill_chunk_starts_the_watermark() {
    let mut opts = RigOpts::new(4, 128, 40);
    opts.budget = 2 * PAGE;
    let mut rig = opts.build();
    let session = WatermarkSession::DualKey(dual_key::Session::for_test(None));
    rig.submit_edited(1, &prompt(21, 0, 1, 3), 2, |req| {
        req.watermark = Some(session.clone());
    });
    let first = rig.sched.construct_batch().expect("intermediate chunk");
    assert_eq!(first.sequences[0].initial_state, None);
    rig.retire(first);
    let last = rig.sched.construct_batch().expect("final chunk");
    assert!(starts_from(&last, &session, &[]));
    rig.retire(last);
    rig.drain(100);
    rig.assert_all_correct();
}

#[test]
fn a_watermarked_prefill_rebuilds_history_after_preemption() {
    let mut rig = RigOpts::new(4, 128, 40).build();
    let session = WatermarkSession::DualKey(dual_key::Session::for_test(None));
    rig.submit_edited(1, &prompt(21, 0, 1, 3), 6, |req| {
        req.watermark = Some(session.clone());
    });
    let first = rig.sched.construct_batch().expect("prefill");
    assert!(starts_from(&first, &session, &[]));
    rig.retire(first);
    rig.sched.preempt_for_test(RequestId(1));
    let replay = rig.sched.construct_batch().expect("replay");
    assert!(starts_from(&replay, &session, &[sampled(1, 0)]));
    rig.retire(replay);
    rig.drain(100);
    rig.assert_all_correct();
}

#[test]
fn a_second_turn_import_reuses_its_shared_prefix() {
    let mut opts = RigOpts::new(4, 128, 32);
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    let first = prompt(19, 0, 1, 3);
    rig.submit(1, &first, 2);
    rig.drain(100);

    let mut second = first;
    second.extend(prompt(20, 0, 2, 1));
    let tracker = Arc::new(engine_core::RequestTracker::new());
    let mut req = request(2, &second, 2);
    req.stream = Some(Arc::new(AsyncTokenStream::new(RequestId(2))));
    req.tracker = Some(Arc::clone(&tracker));
    req.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
        &b"handle"[..],
    )))));
    rig.sched.request_mgr.enqueue(req);
    let _ = rig.sched.construct_batch();
    let targets = transfer.targets.lock().unwrap();
    assert_eq!(targets.len(), 1);
    let reused = targets[0].groups[0].first_slot * PAGE;
    assert!(reused > 0);
    drop(targets);
    transfer.landed.lock().unwrap().push(RequestId(2));
    rig.drain(100);
    assert_eq!(tracker.cached_prompt_tokens(), Some(reused));
    assert_eq!(
        tracker.imported_prompt_tokens(),
        Some(second.len() - 1 - reused)
    );
}

/// A pool with recurrent leaves reuses the shared paged prefix too: the
/// transfer reads the paged suffix and every recurrent leaf's live row whole.
#[test]
fn a_second_turn_import_reuses_its_shared_prefix_in_a_recurrent_pool() {
    let mut opts = RigOpts::new(4, 128, 32);
    opts.spec = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 1)
        .max_seq_len(128)
        .max_batch(4);
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    let first = prompt(23, 0, 1, 3);
    rig.submit(1, &first, 2);
    rig.drain(100);

    let mut second = first;
    second.extend(prompt(24, 0, 2, 1));
    let tracker = Arc::new(engine_core::RequestTracker::new());
    let mut req = request(2, &second, 2);
    req.stream = Some(Arc::new(AsyncTokenStream::new(RequestId(2))));
    req.tracker = Some(Arc::clone(&tracker));
    req.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
        &b"handle"[..],
    )))));
    rig.sched.enqueue(req);
    let _ = rig.sched.construct_batch();
    let targets = transfer.targets.lock().unwrap();
    assert_eq!(targets.len(), 1);
    let groups = &targets[0].groups;
    let reused = groups[0].first_slot * PAGE;
    assert_eq!(reused, 3 * PAGE, "the first turn's three prompt pages");
    assert_eq!(groups.len(), 3, "the paged suffix and two live rows");
    assert!(
        groups[1..]
            .iter()
            .all(|g| g.first_slot == 0 && g.pages.len() == 1)
    );
    drop(targets);
    transfer.landed.lock().unwrap().push(RequestId(2));
    rig.drain(100);
    assert_eq!(tracker.cached_prompt_tokens(), Some(reused));
    assert_eq!(
        tracker.imported_prompt_tokens(),
        Some(second.len() - 1 - reused)
    );
}

/// A decode replica counts no prefix lookup for an import, nor for its
/// recompute readmission after preemption, so the figure it reports stays the
/// import's.
#[test]
fn a_preempted_import_keeps_its_reported_figure_at_readmission() {
    let mut rig = RigOpts::new(4, 128, 32).build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    let tracker = Arc::new(engine_core::RequestTracker::new());
    let mut req = request(1, &prompt(21, 0, 1, 3), 6);
    req.stream = Some(Arc::new(AsyncTokenStream::new(RequestId(1))));
    req.tracker = Some(Arc::clone(&tracker));
    req.disaggregation = Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
        &b"handle"[..],
    )))));
    rig.sched.request_mgr.enqueue(req);
    let _ = rig.sched.construct_batch();
    transfer.landed.lock().unwrap().push(RequestId(1));
    rig.step().expect("the landed import decodes");
    let imported = tracker.cached_prompt_tokens();
    rig.sched.preempt_for_test(RequestId(1));
    rig.drain(100);
    assert_eq!(rig.sched.requests.total_preemptions(), 1);
    assert_eq!(tracker.cached_prompt_tokens(), imported);
}

#[test]
fn a_dp_import_prefers_the_replica_holding_its_prefix() {
    let mut opts = RigOpts::new(4, 128, 32);
    opts.dp = 2;
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    let first = prompt(23, 0, 1, 3);
    rig.submit(1, &first, 2);
    rig.drain(100);
    let mut second = first;
    second.extend(prompt(24, 0, 2, 1));
    let hits: Vec<_> = (0..2)
        .map(|replica| rig.kv.resident_prefix_pages(replica, &second, &[]))
        .collect();
    assert!(hits.iter().any(|&hit| hit > 0));
    assert_ne!(hits[0], hits[1]);

    rig.submit_import(2, &second, 2);
    let _ = rig.sched.construct_batch();
    let targets = transfer.targets.lock().unwrap();
    assert_eq!(targets.len(), 1);
    assert_eq!(targets[0].replica, usize::from(hits[1] > hits[0]));
}

/// A data-parallel replica seats its share of the batch. With one replica
/// full, a prompt and an import that share its prefix run on the other. With
/// both full, the next of each waits, and takes the seat a cancelled or
/// preempted request gives up, which its first step there starts over.
#[test]
fn a_full_dp_replica_seats_no_one_until_a_seat_frees() {
    let mut opts = RigOpts::new(4, 256, 64);
    opts.dp = 2;
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    let first = prompt(40, 0, 1, 4);
    let turn = |id| [first.clone(), prompt(41, 0, id, 1)].concat();
    rig.submit(1, &first, 1);
    rig.drain(100);
    let home = usize::from(rig.kv.resident_prefix_pages(1, &first, &[]) > 0);
    let land = |rig: &mut Rig, id| {
        rig.step().expect("the running rows decode");
        assert_eq!(
            transfer.started.lock().unwrap().last(),
            Some(&RequestId(id))
        );
        transfer.landed.lock().unwrap().push(RequestId(id));
    };
    let row = |batch: &ReadyBatch, id| {
        let seq = (batch.sequences.iter()).find(|seq| seq.id == RequestId(id));
        seq.map(|seq| (seq.seat, seq.first_in_seat))
    };

    for id in [2, 3] {
        rig.sched.dp_replicas.insert(RequestId(id), home);
        rig.submit(id, &turn(id), 100);
    }
    let batch = rig
        .step()
        .expect("two turns fill the replica with their prefix");
    assert_eq!(
        [2, 3].map(|id| row(&batch, id)),
        [Some((1, true)), Some((2, true))]
    );
    rig.submit(4, &turn(4), 100);
    rig.step().expect("the third turn prefills");
    rig.submit_import(5, &turn(5), 100);
    land(&mut rig, 5);
    let batch = rig.step().expect("four rows");
    let away = Some(1 - home);
    assert_eq!(
        [4, 5].map(|id| rig.sched.dp_replica_for_test(RequestId(id))),
        [away; 2]
    );
    assert_eq!(
        [3, 5].map(|id| row(&batch, id)),
        [Some((2, false)), Some((2, true))]
    );

    // Every seat is taken.
    rig.submit_import(6, &turn(6), 100);
    rig.submit(7, &turn(7), 100);
    rig.step().expect("the running rows decode");
    let refused = rig.sched.unified_start_import(RequestId(6), PAGE);
    assert_eq!(refused.unwrap_err(), KvTransferError::NoCapacity);
    let refusal = rig.sched.unified.import_refusal;
    assert_eq!(refusal, Some(ImportCheck::NoDecodeSeat));
    let entry = PrefillEntry {
        id: RequestId(7),
        token_count: PAGE,
    };
    for replica in 0..2 {
        let admission = (rig.sched).unified_admit_one(&entry, replica, &mut Vec::new(), &[]);
        assert!(matches!(admission, Admission::NoSeat));
    }
    assert_eq!(rig.seated(), [2, 3, 4, 5]);

    rig.sched.request_manager().enqueue_cancel(RequestId(2));
    rig.step().expect("the cancelled row leaves");
    land(&mut rig, 6);
    let batch = rig
        .step()
        .expect("the import takes the cancelled request's seat");
    assert_eq!(row(&batch, 6), Some((1, true)));
    rig.sched.preempt_for_test(RequestId(3));
    let batch = rig
        .step()
        .expect("the prompt takes the preempted request's seat");
    assert_eq!(row(&batch, 7), Some((2, true)));
    rig.max_new.remove(&2);
    rig.drain(400);
    rig.assert_all_correct();
}

/// A second turn imported to a DP2 decoder while a row of `busy_pages`
/// unique pages runs on the replica holding the first turn. Returns that
/// replica, and the replica and first read slot the import got.
fn second_turn_beside_a_busy_row(busy_pages: usize, copies: bool) -> (usize, usize, usize) {
    let mut opts = RigOpts::new(4, 256, 32);
    opts.dp = 2;
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    rig.kv.set_cross_replica_prefix_copy(copies);
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    let first = prompt(25, 0, 1, 4);
    rig.submit(1, &first, 2);
    rig.drain(100);
    let mut second = first.clone();
    second.extend(prompt(26, 0, 2, 2));
    let home = u32::from(rig.kv.resident_prefix_pages(1, &second, &[]) > 0);
    assert!(rig.kv.resident_prefix_pages(home, &second, &[]) >= 4);

    // A long row on the home replica, routed there by the prefix it shares,
    // and a short one on the other, so both hold one row and the fair-share
    // cap leaves the choice to room and prefix.
    let mut busy = first;
    busy.extend(prompt(27, 0, 3, busy_pages));
    rig.submit(3, &busy, 64);
    for _ in 0..4 {
        rig.step().expect("the busy row runs");
    }
    rig.submit(4, &prompt(28, 0, 4, 1), 64);
    for _ in 0..2 {
        rig.step().expect("the short row runs");
    }
    assert_eq!(
        rig.sched.dp_replica_for_test(RequestId(4)),
        Some(1 - home as usize)
    );
    let free = |r| rig.kv.replica_free_huge_pages(r);
    assert!(
        free(home) + 1 < free(1 - home),
        "home {} other {}",
        free(home),
        free(1 - home)
    );

    rig.submit_import(2, &second, 2);
    let _ = rig.sched.construct_batch();
    let targets = transfer.targets.lock().unwrap();
    assert_eq!(targets.len(), 1);
    (
        home as usize,
        targets[0].replica,
        targets[0].groups[0].first_slot,
    )
}

/// The replica holding a turn's prefix wins its next import while a running
/// row leaves it a little less room than an idle replica: the reused prompt
/// outweighs the row.
#[test]
fn a_dp_import_follows_its_prefix_to_a_busier_replica() {
    // With copies on every replica hits the prefix, and the one holding it
    // wins the tie: no copy is made.
    for copies in [false, true] {
        let (home, replica, first_slot) = second_turn_beside_a_busy_row(3, copies);
        assert_eq!(replica, home, "copies {copies}");
        assert!(first_slot >= 4, "reads only the suffix");
    }
}

/// Past an eighth of a pool, room wins: a replica that busy loses the import
/// to an idle one, which reads the whole prompt, or with cross-replica copies
/// copies the prefix from the busy one and reads only the rest.
#[test]
fn a_dp_import_leaves_a_replica_short_of_room() {
    let (home, replica, first_slot) = second_turn_beside_a_busy_row(6, false);
    assert_ne!(replica, home);
    assert_eq!(first_slot, 0);
    let (home, replica, first_slot) = second_turn_beside_a_busy_row(6, true);
    assert_ne!(replica, home);
    assert!(first_slot >= 4, "the peer's prefix is copied, not read");
}

/// Lands `ids`' imports and steps until every row has decoded at least once,
/// returning the DP binding each holds while still alive. The first
/// construct plans the imports and starts their reads; only then does
/// landing mark them, and the constructs after that take them into decode.
fn land_imports_and_bind(
    rig: &mut Rig,
    transfer: &Arc<TestTransfer>,
    ids: &[u64],
) -> Vec<Option<usize>> {
    let started_before = transfer.started.lock().unwrap().len();
    for _ in 0..4 {
        let Some(batch) = rig.sched.construct_batch() else {
            continue;
        };
        let result = rig.execution(batch);
        rig.sched.advance(&result);
        rig.check();
        if transfer.started.lock().unwrap().len() - started_before == ids.len() {
            break;
        }
    }
    assert_eq!(
        transfer.started.lock().unwrap().len() - started_before,
        ids.len(),
        "every import's read started"
    );
    for &id in ids {
        transfer.landed.lock().unwrap().push(RequestId(id));
    }
    for _ in 0..4 {
        let Some(batch) = rig.sched.construct_batch() else {
            continue;
        };
        let result = rig.execution(batch);
        rig.sched.advance(&result);
        rig.check();
    }
    ids.iter()
        .map(|&id| rig.sched.dp_replica_for_test(RequestId(id)))
        .collect()
}

/// A landed import's binding is not the binder's to give: `unified_start_import`
/// mints it by free-page order before the binder runs, so a second import lands
/// on the more-free replica whether or not a long-context row sits on the other.
/// Guards the narrowed claim — the binder steers the unbound queue, never
/// placement of imports — so a future change that *does* route imports through
/// the binder must update this test consciously.
#[test]
fn a_second_import_still_lands_by_free_pages_not_by_the_binder() {
    let mut opts = RigOpts::new(8, 1024, 64);
    opts.dp = 2;
    opts.budget = 8192;
    let mut rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());

    let long = prompt(31, 0, 1, 4);
    rig.submit_import(1, &long, 40);
    let long_binding = land_imports_and_bind(&mut rig, &transfer, &[1])[0];
    assert!(long_binding.is_some_and(|r| r < 2));

    let short = prompt(32, 0, 2, 1);
    rig.submit_import(2, &short, 40);
    let short_binding = land_imports_and_bind(&mut rig, &transfer, &[2])[0];
    assert_eq!(
        short_binding,
        long_binding.map(|r| 1 - r),
        "the more-free replica wins an import's landing: the binder takes \
         no part in an import's own placement"
    );
    assert!(
        rig.sched
            .dp_replica_for_test(RequestId(1))
            .is_some_and(|r| r < 2),
        "both imports stay bound for their lifetime"
    );
    rig.drain(200);
    rig.assert_all_correct();
}

/// Imports of second turns sharing one first turn, onto a DP2 decoder.
/// With `first_running` the first turn still decodes on its replica while the
/// imports place. Returns the replica holding the first turn and each import's
/// binding.
fn second_turns_sharing_a_prefix(imports: u64, first_running: bool) -> (usize, Vec<Option<usize>>) {
    let mut opts = RigOpts::new(16, 1024, 256);
    opts.dp = 2;
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    rig.kv.set_cross_replica_prefix_copy(false);
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    let first = prompt(80, 0, 1, 4);
    let turn = |id| {
        let mut tokens = first.clone();
        tokens.extend(prompt(81, 0, id, 1));
        tokens
    };
    if first_running {
        rig.submit(1, &first, 64);
        for _ in 0..4 {
            rig.step();
        }
        assert!(rig.sched.dp_replica_for_test(RequestId(1)).is_some());
    } else {
        rig.submit(1, &first, 1);
        rig.drain(100);
    }
    let home = usize::from(rig.kv.resident_prefix_pages(1, &turn(2), &[]) > 0);
    assert_eq!(rig.kv.resident_prefix_pages(home as u32, &turn(2), &[]), 4);
    let ids: Vec<u64> = (2..2 + imports).collect();
    for &id in &ids {
        rig.submit_import(id, &turn(id), 64);
    }
    let bound = land_imports_and_bind(&mut rig, &transfer, &ids);
    rig.drain(300);
    rig.assert_all_correct();
    (home, bound)
}

/// A prefix draws an import to its replica only while that replica stays
/// within the fair-share cap: EP makes every step wait for the replica with
/// the most rows.
#[test]
fn dp_imports_leave_their_prefix_once_it_is_past_fair_share() {
    let (home, bound) = second_turns_sharing_a_prefix(4, false);
    assert_eq!(
        bound,
        vec![Some(home), Some(1 - home), Some(home), Some(1 - home)]
    );
}

/// A decoding row counts toward its replica's share like an import does, so
/// the first import goes to the empty replica despite the prefix.
#[test]
fn a_dp_import_counts_seated_decoders_toward_fair_share() {
    let (home, bound) = second_turns_sharing_a_prefix(2, true);
    assert_eq!(bound, vec![Some(1 - home), Some(home)]);
}

/// The room band is measured within a cap tier: a replica past the
/// fair-share cap with the most room must not put every replica below it
/// outside the band, where the prefix would win regardless of room. DP4 with
/// rows [2, 1, 1, 1] caps the light replica; of the rest, the one holding the
/// prefix is short of room and a roomier one wins the import.
#[test]
fn a_capped_replica_does_not_set_the_room_band_for_the_rest() {
    let mut opts = RigOpts::new(16, 2048, 128);
    opts.dp = 4;
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    rig.kv.set_cross_replica_prefix_copy(false);
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());

    // A long row whose first pages the import shares runs on the holder.
    rig.submit(1, &prompt(90, 4, 1, 60), 128);
    for _ in 0..4 {
        rig.step().expect("the prefix row runs");
    }
    let holder = rig
        .sched
        .dp_replica_for_test(RequestId(1))
        .expect("the prefix row is bound");

    // Unshared imports go to the roomiest replica below the fair-share cap:
    // one to each other replica in turn, then the last to the lightest.
    let bound = [(2, 60), (3, 30), (4, 2), (5, 2)].map(|(id, pages)| {
        rig.submit_import(id, &prompt(91, 0, id, pages), 128);
        land_imports_and_bind(&mut rig, &transfer, &[id])[0].expect("the import is bound")
    });
    let (crowded, roomier, capped) = (bound[0], bound[1], bound[2]);
    assert_eq!(bound[3], capped);
    let mut replicas = vec![holder, crowded, roomier, capped];
    replicas.sort_unstable();
    replicas.dedup();
    assert_eq!(replicas.len(), 4);

    let turn = prompt(90, 4, 9, 6);
    let through = u32::try_from(turn.len() - 1).unwrap();
    let room = |r: usize| {
        rig.kv
            .import_placement(r as u32, &turn, &[], None, through, true)
            .free_huge_pages
    };
    let band = rig.kv.replica_huge_pages(0) / 8;
    assert!(rig.kv.resident_prefix_pages(holder as u32, &turn, &[]) >= 4);
    assert!(
        room(roomier) + band < room(capped) && room(holder) + band < room(roomier),
        "capped {} roomier {} holder {} band {band}",
        room(capped),
        room(roomier),
        room(holder)
    );
    assert!(room(crowded) < room(roomier));

    rig.submit_import(6, &turn, 128);
    assert_eq!(
        land_imports_and_bind(&mut rig, &transfer, &[6]),
        vec![Some(roomier)],
        "the roomier replica wins over the prefix holder {holder}"
    );
    rig.drain(400);
    rig.assert_all_correct();
}

fn cached_followup_with_unequal_decoder_contexts(
    max_seq_len: u32,
    prefix_pages: usize,
) -> (usize, usize) {
    // Keep the long imports within the free-page band where prefix reuse
    // chooses their landing replica.
    let mut opts = RigOpts::new(16, max_seq_len, u64::from(max_seq_len) * 4);
    opts.dp = 2;
    opts.budget = max_seq_len as usize / 2;
    opts.config.disagg.import_reuse = true;
    let mut rig = opts.build();
    // These tests price the recompute a replica without the hit pays; with
    // cross-replica prefix copies the hit is free on every replica.
    rig.kv.set_cross_replica_prefix_copy(false);
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());

    let first = prompt(70, 0, 1, prefix_pages);
    rig.submit(1, &first, 1);
    rig.drain(100);
    let mut followup = first.clone();
    followup.extend(prompt(73, 0, 8, 2));
    let home = usize::from(rig.kv.resident_prefix_pages(1, &followup, &[]) > 0);
    assert_eq!(
        rig.kv.resident_prefix_pages(home as u32, &followup, &[]),
        prefix_pages as u32
    );

    // A long and a short import at a time: the fair-share cap sends the
    // short one to the other replica, so the long ones reuse the prefix
    // and both replicas end with three decoders of different contexts.
    let long_pages = max_seq_len as usize * 7 / (8 * PAGE);
    for id in 2..=4 {
        let mut tokens = first.clone();
        tokens.extend(prompt(71, 0, id, long_pages - prefix_pages));
        rig.submit_import(id, &tokens, 64);
        rig.submit_import(id + 3, &prompt(72, 0, id + 3, 1), 64);
        assert_eq!(
            land_imports_and_bind(&mut rig, &transfer, &[id, id + 3]),
            vec![Some(home), Some(1 - home)],
            "the long decoder reuses the warm replica's prefix"
        );
    }

    assert_eq!(
        rig.kv.resident_prefix_pages(home as u32, &followup, &[]),
        prefix_pages as u32
    );
    assert_eq!(
        rig.kv
            .resident_prefix_pages((1 - home) as u32, &followup, &[]),
        0
    );
    rig.submit(8, &followup, 2);
    rig.step().expect("the follow-up is placed");
    let replica = rig
        .sched
        .dp_replica_for_test(RequestId(8))
        .expect("the follow-up holds a binding");
    rig.drain(200);
    rig.assert_all_correct();
    (home, replica)
}

#[test]
fn a_cached_followup_keeps_a_large_prefix_beside_long_decoders() {
    for max_seq_len in [1024, 2048] {
        let (home, replica) = cached_followup_with_unequal_decoder_contexts(
            max_seq_len,
            max_seq_len as usize / (2 * PAGE),
        );
        assert_eq!(replica, home, "max_seq_len={max_seq_len}");
    }
}

/// A `needs_prefill()` row's price counts its unprocessed prompt tokens, so
/// a short and a long plain prompt spread across the replicas and both
/// finish correctly.
#[test]
fn dp_prefill_pricing_is_unchanged_for_rows_that_need_prefill() {
    let mut opts = RigOpts::new(8, 1024, 64);
    opts.dp = 2;
    opts.budget = 8192;
    let mut rig = opts.build();

    rig.submit(1, &prompt(41, 0, 1, 1), 3);
    rig.submit(2, &prompt(42, 0, 2, 3), 3);
    let batch = rig.step().expect("prefill");
    assert!(batch.sequences.iter().all(|s| s.is_prefilling));
    assert_eq!(
        batch.data_parallel_splits.as_slice(),
        &[0, 1, 2],
        "the prefill spreads across both replicas"
    );
    assert!(
        batch
            .sequences
            .iter()
            .any(|s| s.id == RequestId(2) && s.active_tokens.len() > PAGE),
        "the long prompt keeps its full unprocessed-token price"
    );
    rig.drain(200);
    rig.assert_all_correct();
}

/// A decoder whose pool is full past an import's admission wait: a row holds
/// five of six pages while a three-page import plans, then the wait runs out.
fn import_with_no_room(shed: bool) -> (Rig, Arc<TestTransfer>) {
    let mut opts = RigOpts::new(4, 96, 6);
    opts.config.disagg.admission_wait = Duration::from_millis(1);
    opts.config.disagg.import_shed = shed;
    let mut rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    rig.submit(1, &prompt(1, 0, 1, 5), 8);
    rig.step().expect("prefill of the decode row");
    rig.submit_import(2, &prompt(2, 0, 2, 3), 4);
    rig.step().expect("a decode step while the import plans");
    assert!(
        transfer.started.lock().unwrap().is_empty(),
        "the import found no pages to land in"
    );
    std::thread::sleep(Duration::from_millis(5));
    rig.step().expect("a decode step past the admission wait");
    (rig, transfer)
}

/// Shedding ends the import with `KvPressureOverloaded`, the overload the
/// orchestrator answers 429, instead of prefilling it on the full decoder.
#[test]
fn a_shedding_decoder_refuses_an_import_it_has_no_room_for() {
    let (mut rig, _transfer) = import_with_no_room(true);
    let stream = Arc::clone(&rig.streams[&2]);
    assert!(
        matches!(stream.error(), Some(StreamError::KvPressureOverloaded(_))),
        "{:?}",
        stream.error()
    );
    assert!(stream.is_done());
    assert!(!rig.seated().contains(&2), "never prefilled locally");
    rig.drain(200);
    assert!(rig.streams[&1].error().is_none(), "the decode row finishes");
    assert!(
        stream.drain_all().is_empty(),
        "the shed import produced nothing"
    );
}

/// An import whose wait runs out in the step that freed its room starts
/// instead of being shed: shedding tries it once more first.
#[test]
fn a_shedding_decoder_starts_an_import_whose_room_frees_as_its_wait_ends() {
    let mut opts = RigOpts::new(4, 96, 6);
    opts.config.disagg.admission_wait = Duration::from_millis(1);
    opts.config.disagg.import_shed = true;
    let mut rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    rig.submit(1, &prompt(1, 0, 1, 5), 2);
    rig.step().expect("prefill of the decode row");
    rig.submit_import(2, &prompt(2, 0, 2, 3), 4);
    rig.step()
        .expect("the row's last token while the import plans");
    assert!(transfer.started.lock().unwrap().is_empty(), "no room yet");
    std::thread::sleep(Duration::from_millis(5));
    let _ = rig.sched.construct_batch();
    assert_eq!(
        *transfer.started.lock().unwrap(),
        [RequestId(2)],
        "the freed pages take the import"
    );
    assert!(
        rig.streams[&2].error().is_none(),
        "{:?}",
        rig.streams[&2].error()
    );
}

/// Without shedding the same import is prefilled locally once room frees.
#[test]
fn without_shedding_an_import_with_no_room_is_prefilled_locally() {
    let (mut rig, _transfer) = import_with_no_room(false);
    rig.drain(200);
    let stream = &rig.streams[&2];
    assert!(stream.error().is_none(), "{:?}", stream.error());
    assert!(!stream.drain_all().is_empty(), "served by a local prefill");
}

/// A decoder with a transfer attached, on a full leaf of 1 MiB pages and a
/// private window leaf of `window_mib` pages, in a pool of `pool_pages`.
fn private_window_rig(window_mib: u64, pool_pages: u64) -> (Rig, Arc<TestTransfer>) {
    let mut opts = RigOpts::new(4, 256, pool_pages);
    opts.spec = TestSpec::new()
        .full("kv", 1)
        .window("w", WINDOW_TOKENS, window_mib)
        .private_window()
        .max_seq_len(256)
        .max_batch(4);
    let rig = opts.build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    (rig, transfer)
}

/// A cached follow-up on a model with a private replay window prefills in one
/// chunk. Its claim rewinds the start by the window and recomputes it, so a
/// first chunk sized from the hit alone would end a window short of the prompt
/// and leave a second chunk.
#[test]
fn a_cached_follow_up_with_a_replay_window_prefills_in_one_chunk() {
    let mut opts = RigOpts::new(4, 256, 64);
    opts.spec = TestSpec::new()
        .full("kv", 1)
        .window("w", WINDOW_TOKENS, 1)
        .private_window()
        .max_seq_len(256)
        .max_batch(4);
    opts.replay_window = Some(WINDOW_TOKENS as usize);
    let mut rig = opts.build();
    let first = prompt(7, 0, 7, 8);
    rig.submit(1, &first, 1);
    rig.drain(50);
    let mut follow_up = first.clone();
    follow_up.extend(prompt(8, 0, 8, 2));
    rig.submit(2, &follow_up, 1);
    let mut chunks = Vec::new();
    for _ in 0..50 {
        let Some(batch) = rig.step() else {
            if !rig.sched.has_work() {
                break;
            }
            continue;
        };
        chunks.extend(
            batch
                .sequences
                .iter()
                .filter(|seq| seq.id == RequestId(2) && seq.is_prefilling)
                .map(|seq| seq.active_tokens.len()),
        );
    }
    assert!(
        chunks.iter().sum::<usize>() < follow_up.len(),
        "the follow-up hits its first turn: {chunks:?}"
    );
    assert_eq!(chunks.len(), 1, "one chunk, window included: {chunks:?}");
    rig.assert_all_correct();
}

/// A follow-up that resumes where its first turn's kept prompt-end window
/// ends claims that window: its first chunk starts at the hit, covers the rest
/// of the prompt, and carries no write floor.
#[test]
fn a_follow_up_at_a_kept_prompt_end_window_prefills_from_the_hit() {
    let mut opts = RigOpts::new(4, 256, 64);
    opts.spec = TestSpec::new()
        .full("kv", 1)
        .window("w", WINDOW_TOKENS, 1)
        .replayed_window()
        .max_seq_len(256)
        .max_batch(4);
    opts.replay_window = Some(WINDOW_TOKENS as usize);
    let mut rig = opts.build();
    let first = prompt(7, 0, 7, 8);
    rig.submit(1, &first, 1);
    rig.drain(50);
    let mut follow_up = first.clone();
    follow_up.extend(prompt(8, 0, 8, 2));
    rig.submit(2, &follow_up, 1);
    let batch = rig.step().expect("the follow-up's first chunk");
    let row = (batch.sequences.iter())
        .find(|seq| seq.id == RequestId(2) && seq.is_prefilling)
        .expect("a prefill row");
    assert_eq!(
        row.cached_token_count,
        first.len(),
        "no replay below the hit"
    );
    assert_eq!(row.active_tokens.len(), follow_up.len() - first.len());
    assert_eq!(row.global_write_floor, 0);
    rig.drain(50);
    rig.assert_all_correct();
}

/// A long cold import beside a decode row, on a pool with a private window
/// leaf, starts at once. Its transfer lands ten full-leaf pages and the two
/// pages of the reader's window, which fit. A local prefill of the same
/// prompt would hold ten window pages as well, which do not.
#[test]
fn a_long_cold_import_is_gated_on_the_window_pages_it_lands() {
    let (mut rig, transfer) = private_window_rig(1, 24);
    rig.submit(1, &prompt(1, 0, 1, 2), 8);
    rig.step().expect("prefill of the decode row");
    // The gate protects the rows of the last snapshot: let it see this one.
    rig.step().expect("the row's first decode step");
    rig.submit_import(2, &prompt(2, 0, 2, 10), 4);
    rig.step().expect("a decode step while the import plans");
    assert_eq!(
        *transfer.started.lock().unwrap(),
        [RequestId(2)],
        "the import's landing pages fit beside the row's decode reserve"
    );
    transfer.landed.lock().unwrap().push(RequestId(2));
    rig.drain(200);
    rig.assert_all_correct();
    assert_eq!(
        rig.sched.requests.total_preemptions(),
        0,
        "the row kept its pages"
    );
}

/// An import started beside decode rows leaves them the free huge pages
/// their window reserves count on: its landing pages evict the full leaf's
/// own cache instead. The full leaf has eight pages to a huge page here and
/// the private window leaf one.
#[test]
fn an_import_started_beside_decode_rows_leaves_them_their_reserves() {
    let (mut rig, transfer) = private_window_rig(8, 14);
    // Two one-token requests finish beside the rows and leave ten cached
    // pages in the two huge pages the rows' full-leaf pages fill up.
    rig.submit(10, &prompt(10, 0, 10, 6), 1);
    rig.submit(1, &prompt(1, 0, 1, 1), 40);
    rig.step().expect("prefill");
    rig.step().expect("a decode step");
    rig.submit(11, &prompt(11, 0, 11, 4), 1);
    rig.submit(2, &prompt(2, 0, 2, 1), 40);
    rig.submit(3, &prompt(3, 0, 3, 1), 40);
    rig.step().expect("prefill");
    // The gate protects the rows of the last snapshot: let it see these.
    rig.step().expect("a decode step");
    let usage = rig.kv.with_engine(0, |e| e.usage());
    let full = usage.leaves[0];
    // Six free huge pages: two for the import's window pages, one for its
    // decode reserve and one for each row's. The full leaf's pinned huge page
    // keeps seven free pages beside its null page.
    assert_eq!((full.pristine, full.evictable, usage.pristine), (7, 10, 6));
    rig.submit_import(9, &prompt(9, 0, 9, 9), 4);
    rig.step().expect("a decode step while the import plans");
    assert_eq!(*transfer.started.lock().unwrap(), [RequestId(9)]);
    let reserves: Vec<KvDemand> = (1..=3)
        .map(|id| {
            let decoded = rig.sched.requests.generated_token_count(RequestId(id)) - 1;
            let row = KvDemandQuery::Decode {
                id: RequestId(id),
                cache_len: (PAGE + decoded) as u32,
                spec: None,
            };
            rig.kv.demand_for(0, &row)
        })
        .collect();
    assert!(
        rig.kv.can_satisfy(0, &reserves),
        "the rows can still take their next step"
    );
}

/// An import waiting on its transfer is seated (it holds its landing pages)
/// but is not in the active set: it is never picked as a victim. A decode row that runs out of pages while the import reads
/// waits and preempts itself instead, and both requests finish once the
/// import lands.
#[test]
fn an_import_waiting_on_its_transfer_is_never_a_victim() {
    let mut rig = RigOpts::new(4, 96, 6).build();
    rig.sched.unified.stuck_wait = Duration::ZERO;
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    rig.submit(1, &prompt(1, 0, 1, 2), 40);
    rig.step().expect("prefill of the decode row");
    // The import plans and takes its two landing pages next to the row.
    rig.submit_import(2, &prompt(2, 0, 2, 2), 4);
    rig.step().expect("a decode step");
    assert_eq!(rig.seated(), [1, 2], "the import is seated and reading");
    // The row grows into the last free pages, then runs out with only the
    // import to evict.
    for _ in 0..80 {
        rig.step();
        assert!(rig.seated().contains(&2), "the import was never preempted");
        if rig.sched.requests.total_preemptions() > 0 {
            break;
        }
    }
    assert!(
        rig.sched.requests.total_preemptions() > 0,
        "the row ran out of pages"
    );
    transfer.landed.lock().unwrap().push(RequestId(2));
    rig.drain(400);
    rig.assert_all_correct();
    assert_eq!(rig.kv.stats().seated, 0);
}

/// The driver's retire: `advance` alone. [`Rig::retire`] also flushes every
/// lease, which the driver does only with nothing in flight.
fn commit(rig: &mut Rig, batch: ReadyBatch) {
    let result = rig.execution(batch);
    rig.sched.advance(&result);
    rig.check();
}

/// The requests `batch` runs, in row order.
fn rows(batch: &ReadyBatch) -> Vec<u64> {
    batch.sequences.iter().map(|s| s.id.0).collect()
}

/// A failed retire's `fail_retire` stands in for the `advance` the overlap
/// depth-1 check waits on. Request 2's import lands while N runs, so N+1
/// re-dispatches request 1 and runs request 2 for the first time. N's retire
/// fails, which fails request 1 and leaves request 2 with one step in flight,
/// N+1's; re-dispatching it into N+2 is depth 1, not a second step.
#[test]
fn a_failed_retire_lets_the_next_construct_redispatch_a_row_it_never_ran() {
    let mut rig = RigOpts::new(4, 128, 40).build();
    let transfer = Arc::new(TestTransfer::default());
    rig.kv.attach_transfer(transfer.clone());
    rig.sched.set_overlap_active(true);
    rig.submit(1, &prompt(1, 0, 1, 1), 20);
    let prefill = rig.sched.construct_batch().expect("prefill");
    commit(&mut rig, prefill);
    rig.submit_import(2, &prompt(2, 0, 2, 1), 6);
    let n = rig.sched.construct_batch().expect("decode N");
    assert_eq!(rig.seated(), [1, 2], "the import waits on its transfer");
    transfer.landed.lock().unwrap().push(RequestId(2));
    let next = rig
        .sched
        .construct_batch()
        .expect("overlap re-dispatch N+1");
    assert_eq!(rows(&next), [1, 2]);

    rig.sched
        .fail_retire(&[RequestId(1)], n.batch_id, "retire failed");
    let last = rig
        .sched
        .construct_batch()
        .expect("request 2 re-dispatched into N+2");
    assert_eq!(rows(&last), [2]);
    assert_eq!(
        last.sequences[0].cached_token_count,
        next.sequences[1].cached_token_count + 1,
        "one step in flight"
    );

    commit(&mut rig, next);
    commit(&mut rig, last);
    rig.drain_overlap(200);
    assert!(matches!(
        rig.streams[&1].error(),
        Some(StreamError::ExecutionFailed(_))
    ));
    rig.max_new.remove(&1);
    rig.assert_all_correct();
}

/// A request that finishes while its overrun step is in flight hands its pages
/// to a lease. That step's retire fails, so no `advance` drops the lease: the
/// reset must drop it first, or the finished prompt stays cached.
#[test]
fn a_prefix_cache_reset_drops_a_finished_requests_lease_first() {
    let mut rig = RigOpts::new(4, 128, 40).build();
    rig.sched.set_overlap_active(true);
    let p = prompt(1, 0, 1, 3);
    rig.submit(1, &p, 2);
    let prefill = rig.sched.construct_batch().expect("prefill");
    commit(&mut rig, prefill);
    let last = rig
        .sched
        .construct_batch()
        .expect("decode of the last token");
    let overrun = rig.sched.construct_batch().expect("overrun decode");
    assert_eq!(rows(&overrun), [1]);
    commit(&mut rig, last);
    assert_eq!(rig.output(1), Some(expected(1, 2)));
    rig.sched
        .fail_retire(&[RequestId(1)], overrun.batch_id, "retire failed");
    let cached = usize::try_from(rig.kv.resident_prefix_pages(0, &p, &[])).unwrap();
    assert!(cached > 0, "the finished prompt is cached");

    let dropped = rig.sched.reset_prefix_cache();
    assert!(dropped >= cached, "{dropped} dropped, {cached} cached");
    assert_eq!(rig.kv.resident_prefix_pages(0, &p, &[]), 0);
    rig.check();
}

/// A finished request's pages stay on a lease until its overrun step retires;
/// the window stays open until then, so a reset off the loop thread cannot
/// miss them. Without overlap the lease drops at the release, so it never
/// stays open.
#[test]
fn the_prefix_lease_window_stays_open_until_a_finished_requests_lease_drops() {
    for overlap in [true, false] {
        let mut rig = RigOpts::new(4, 128, 40).build();
        rig.sched.set_overlap_active(overlap);
        let window = rig.sched.prefix_lease_window();
        rig.submit(1, &prompt(1, 0, 1, 3), 2);
        let prefill = rig.sched.construct_batch().expect("prefill");
        commit(&mut rig, prefill);
        let last = rig
            .sched
            .construct_batch()
            .expect("decode of the last token");
        let overrun = overlap.then(|| rig.sched.construct_batch().expect("overrun decode"));
        assert!(!window.load(Ordering::Acquire), "no request has finished");
        commit(&mut rig, last);
        assert_eq!(rig.output(1), Some(expected(1, 2)));
        assert_eq!(window.load(Ordering::Acquire), overlap, "overlap {overlap}");
        if let Some(overrun) = overrun {
            commit(&mut rig, overrun);
            assert!(!window.load(Ordering::Acquire), "the lease dropped");
        }
    }
}

// ---------------------------------------------------------------------------
// Liveness: a hybrid MTP pool under multi-turn conversations past capacity
// ---------------------------------------------------------------------------

/// One client of [`hybrid_conversations`]: its history (prompt plus the
/// replies so far) and the request it waits on.
struct Conversation {
    family: u64,
    history: Vec<u32>,
    turns_left: u32,
    waiting: Option<u64>,
}

/// More multi-turn conversations than seats on a tight hybrid pool with every
/// leaf kind of a Qwen3.5/3.8 MTP model (full KV, coupled conv and state, the
/// verify ring, the drafter's KV), chunked prefill and speculative decode at
/// `k = 3`. Each turn's prompt is the conversation so far plus a new user
/// message, so later turns hit the prefix cache, grow past the budget and get
/// preempted mid-resume. Every request must finish with the right output, and
/// no stretch of `STALL_TICKS` ticks may pass without a batch.
fn hybrid_conversations(seed: u64, overlap: bool) -> u64 {
    const CLIENTS: usize = 14;
    const SEATS: u32 = 6;
    const MAX_SEQ: usize = 256;
    const STALL_TICKS: usize = 200;
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let ts = TestSpec::new()
        .full("g0", 1)
        .full("draft0", 1)
        .draft()
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 2)
        .max_batch(SEATS)
        .max_seq_len(MAX_SEQ as u32);
    let pool = min_huge_pages(&ts) + 1;
    let kv = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(pool)));
    let sched = spec_sched(
        config(SEATS as usize, MAX_SEQ),
        kv.clone(),
        Some(policy(3 * PAGE)),
        Some(3),
        false,
    );
    let rt = RefCell::new(fake_rt(&kv));
    let mut rig = Rig {
        sched,
        kv,
        rt,
        replicas: 1,
        seat_cap: SEATS as usize,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: Some(3),
    };
    rig.sched.unified.stuck_wait = Duration::ZERO;
    if overlap {
        rig.sched.set_overlap_active(true);
    }
    let mut clients: Vec<Conversation> = (0..CLIENTS as u64)
        .map(|c| Conversation {
            family: c % 4,
            history: Vec::new(),
            turns_left: 3,
            waiting: None,
        })
        .collect();
    let mut next_id = 1u64;
    let mut done = 0usize;
    let mut idle = 0usize;
    let mut prev: Option<ReadyBatch> = None;
    for tick in 0..20_000 {
        // Every idle client sends its next turn: the history plus a new
        // message of 1 to 5 pages and a ragged tail.
        for client in &mut clients {
            if client.waiting.is_some() || client.turns_left == 0 {
                continue;
            }
            let id = next_id;
            next_id += 1;
            let user = PAGE * (1 + rng.below(5) as usize) + rng.below(PAGE as u64) as usize;
            let max_new = 4 + rng.below(20) as usize;
            if client.history.len() + user + max_new > MAX_SEQ {
                // The conversation would outgrow the window: a new one.
                client.history.clear();
                client.family += 4;
            }
            let mut p = client.history.clone();
            if p.is_empty() {
                p = family_prompt(client.family, 2 * PAGE, id, 2 * PAGE + user);
            } else {
                p.extend(gen_tokens(id, user));
            }
            client.history.clone_from(&p);
            client.waiting = Some(id);
            client.turns_left -= 1;
            rig.submit(id, &p, max_new);
        }
        match rig.sched.construct_batch() {
            Some(batch) => {
                idle = 0;
                rig.check();
                if overlap {
                    if batch.sequences.iter().any(|s| s.is_prefilling)
                        && let Some(p) = prev.take()
                    {
                        rig.retire(p);
                    }
                    if let Some(p) = prev.replace(batch) {
                        rig.retire(p);
                    }
                } else {
                    rig.retire(batch);
                }
            }
            None => {
                if let Some(p) = prev.take() {
                    rig.retire(p);
                } else if rig.sched.has_work() {
                    idle += 1;
                    assert!(
                        idle < STALL_TICKS,
                        "seed {seed} overlap {overlap}: no batch for {STALL_TICKS} ticks \
                         at tick {tick} with {} queued, {done} done; seated {:?}",
                        rig.sched.num_requests_queued(),
                        rig.seated()
                    );
                }
            }
        }
        // Collect the replies; a finished turn joins the history.
        for client in &mut clients {
            let Some(id) = client.waiting else { continue };
            if let Some(out) = rig.output(id) {
                assert_eq!(
                    out,
                    expected(id, rig.max_new[&id]),
                    "seed {seed}: request {id} output"
                );
                client
                    .history
                    .extend(out.iter().map(|t| u32::try_from(*t).expect("token")));
                client.waiting = None;
                done += 1;
            }
        }
        if prev.is_none()
            && clients
                .iter()
                .all(|c| c.turns_left == 0 && c.waiting.is_none())
        {
            assert!(!rig.sched.has_work(), "seed {seed}: work left over");
            assert_eq!(rig.kv.stats().seated, 0, "seed {seed}: seats leaked");
            return rig.kv.stats().preempts;
        }
    }
    panic!(
        "seed {seed} overlap {overlap}: {done} of {} turns finished in 20000 ticks",
        CLIENTS * 3
    );
}

#[test]
fn multi_turn_conversations_past_capacity_on_a_hybrid_mtp_pool_finish() {
    let preempts: u64 = seeds()
        .flat_map(|seed| [false, true].map(|overlap| (seed, overlap)))
        .map(|(seed, overlap)| hybrid_conversations(seed, overlap))
        .sum();
    assert!(
        preempts > 0,
        "the pool is tight enough to force preemptions"
    );
}

// Started prefills that each claimed only part of their sequence fill a pool
// between them while each still needs pages, with no decoder to free one. The
// unified scheduler has no wedge breaker; these assert that none is needed.
// Each pool is sized so that the wedge forms (the workload must preempt at
// least once) and every request still finishes with the output an
// un-preempted run produces.

/// A recompute resume: `prompt` plus `generated` tokens already sampled, the
/// way a preempted request re-enters the queue.
fn resume(id: u64, prompt: &[u32], generated: usize, max_new: usize) -> Request {
    let mut req = request(id, prompt, max_new);
    req.generated_tokens = (0..generated).map(|k| sampled(id, k)).collect();
    req.recompute = true;
    req
}

fn submit_request(rig: &mut Rig, req: Request) {
    let id = req.id.0;
    rig.max_new.insert(id, req.max_new_tokens);
    let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
    rig.streams.insert(id, Arc::clone(&stream));
    let mut req = req;
    req.stream = Some(stream);
    rig.sched.request_mgr.enqueue(req);
}

fn drain_either(rig: &mut Rig, overlap: bool, limit: usize) {
    if overlap {
        rig.drain_overlap(limit);
    } else {
        rig.drain(limit);
    }
}

/// Which pools the wedge scenarios run on.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// One full-attention pool of sixteen pages: a 160-token sequence is ten
    /// 16-token pages.
    Full,
    /// A full pool beside a 64-token sliding-window pool (a hybrid model),
    /// sized to the planner's minimum for one maximum-length request plus
    /// three.
    Hybrid,
    /// The full pool on two data-parallel replicas.
    DataParallel,
}

/// A rig over `shape` with 32-token prefill chunks.
fn wedge_rig(shape: Shape) -> Rig {
    let mut opts = match shape {
        Shape::Full | Shape::DataParallel => RigOpts::new(6, 256, 16),
        Shape::Hybrid => {
            let mut opts = RigOpts::new(6, 256, 24);
            opts.spec = TestSpec::new()
                .full("kv", 1)
                .window("swa", 64, 1)
                .max_seq_len(256)
                .max_batch(6);
            opts
        }
    };
    if matches!(shape, Shape::DataParallel) {
        opts.dp = 2;
    }
    opts.budget = 32;
    let mut rig = opts.build();
    rig.sched.unified.stuck_wait = Duration::ZERO;
    rig
}

/// `n` requests of 100 prompt tokens and 60 generated ones (ten pages each)
/// on `shape`, fresh or as recompute resumes carrying their 60 tokens. Every
/// one finishes, and the pool preempted to get there (more than one fits the
/// pool at the start of a chunk, not at the end of their sequences), except
/// for resumes without overlap, which never wedge, and resumes on
/// data-parallel replicas, which are only checked to finish (see below).
fn run_wedge(shape: Shape, n: u64, resumes: bool, overlap: bool) -> u64 {
    let mut rig = wedge_rig(shape);
    for id in 1..=n {
        let p = prompt(id, 0, id, 7);
        if resumes {
            submit_request(&mut rig, resume(id, &p[..100], 60, 61 + 8));
        } else {
            rig.submit(id, &p[..100], 60);
        }
    }
    drain_either(&mut rig, overlap, 4_000);
    if resumes {
        for id in 1..=n {
            assert!(
                rig.output(id).is_some(),
                "overlap {overlap}: resume {id} never finished"
            );
        }
    } else {
        rig.assert_all_correct_for(&format!("overlap {overlap}:"));
    }
    assert_eq!(rig.kv.stats().seated, 0, "overlap {overlap}: seats leaked");
    let preempts = rig.kv.stats().preempts;
    if resumes && !overlap {
        // A resume claims its whole sequence (prompt plus generated tokens)
        // up front, and without overlap admission seats only the resumes
        // whose pages fit beside the rows already seated, so a pool they
        // split never forms: a wedge needs rows holding partial claims.
        // Overlap seats on the pool before the previous launch retires, and its
        // extension failures preempt.
        assert_eq!(preempts, 0, "admission serializes whole-sequence claims");
    } else if resumes && matches!(shape, Shape::DataParallel) {
        // In arrival order a replica's resumes never split its pool, even
        // under overlap, at any count up to eight on these pools: every
        // resume finishing is the property here.
    } else {
        assert!(
            preempts > 0,
            "{shape:?}, overlap {overlap}: the pool is tight enough to wedge, so it must preempt"
        );
    }
    preempts
}

/// Three requests that each fit the pool alone, not together, are prefilled in
/// chunks side by side until they hold the whole pool. All must still finish:
/// one gives its pages back, or the pool admits them in turn.
#[test]
fn chunked_prefills_that_split_the_pool_all_finish() {
    for overlap in [false, true] {
        run_wedge(Shape::Full, 3, false, overlap);
    }
}

/// The same split with recompute resumes (a prompt plus tokens already
/// generated).
#[test]
fn recompute_resumes_that_split_the_pool_all_finish() {
    for overlap in [false, true] {
        run_wedge(Shape::Full, 3, true, overlap);
    }
}

/// A hybrid model's full-attention pool wedges the same way while its windowed
/// pool still has free pages. Its pool is the planner's minimum, where three
/// requests in arrival order finish one after another, so it takes six.
#[test]
fn recompute_resumes_that_split_a_hybrid_models_full_pool_all_finish() {
    for overlap in [false, true] {
        run_wedge(Shape::Hybrid, 6, true, overlap);
        run_wedge(Shape::Hybrid, 6, false, overlap);
    }
}

/// Data-parallel replicas each own a pool: chunked prefills that fill a
/// replica's pool are preempted on that replica, and every request finishes.
/// Recompute resumes are only checked to finish: in arrival order they do not
/// split a replica's pool.
#[test]
fn data_parallel_replicas_with_chunked_prefills_all_finish() {
    for overlap in [false, true] {
        run_wedge(Shape::DataParallel, 4, false, overlap);
        run_wedge(Shape::DataParallel, 4, true, overlap);
    }
}

/// A replica whose rows do not decode still admits a prefill beside a sibling
/// that does: with a long decoder on one replica and chunked prefills filling
/// the pools, no replica's prefills starve behind a sibling's free pages or
/// its decoder.
#[test]
fn a_decoding_sibling_does_not_starve_a_full_data_parallel_replica() {
    for overlap in [false, true] {
        let mut rig = wedge_rig(Shape::DataParallel);
        rig.submit(1, &prompt(1, 0, 1, 1), 100);
        for id in 2..=5 {
            rig.submit(id, &prompt(id, 0, id, 7)[..100], 60);
        }
        drain_either(&mut rig, overlap, 4_000);
        rig.assert_all_correct_for(&format!("overlap {overlap}:"));
        assert_eq!(rig.kv.stats().seated, 0, "overlap {overlap}: seats leaked");
    }
}

/// A recompute resume prefills its prompt and the tokens it already generated,
/// not the prompt alone: the KV for the replayed tokens must exist before the
/// next decode step writes after them.
#[test]
fn a_recompute_resume_prefills_prompt_plus_generated() {
    let mut opts = RigOpts::new(4, 256, 16);
    opts.budget = 64;
    let mut rig = opts.build();
    let p = prompt(1, 0, 1, 7);
    submit_request(&mut rig, resume(1, &p[..100], 40, 41 + 4));
    let mut prefilled = 0;
    for _ in 0..40 {
        let batch = rig.step().expect("work to do");
        let tokens: usize = batch
            .sequences
            .iter()
            .filter(|s| s.is_prefilling)
            .map(|s| s.active_tokens.len())
            .sum();
        if tokens == 0 {
            break;
        }
        prefilled += tokens;
    }
    assert_eq!(prefilled, 140, "prompt 100 plus 40 generated tokens");
    rig.drain(200);
    assert!(rig.output(1).is_some());
}

// ---- cross-replica prefix copies ----------------------------------------------

/// Which replica pool a batch row seats: the last split boundary at or
/// before the row.
fn replica_of_row(splits: &[usize], row: usize) -> usize {
    splits.iter().rposition(|&s| s <= row).unwrap_or(0)
}

/// Which replica pool seats request `id`, if any.
fn replica_of(rig: &Rig, id: u64) -> Option<u32> {
    (0..rig.replicas).find(|r| {
        rig.kv
            .with_engine(*r, |e| e.request(engine_kv::pool::ReqId(id)).is_some())
    })
}

/// A DP2 rig, replica 0 holding a finished request's six-page prefix, and an
/// eight-page prompt queued for prefill (request 2), which binds to replica 0
/// on the next step beside the request under test, so the holder carries more
/// prompt tokens than a copy of the prefix costs. Returns the prompt the next
/// request will share it.
fn dp_with_a_loaded_holder(copies: bool) -> (Rig, Vec<u32>) {
    let mut opts = RigOpts::new(8, 1024, 80);
    opts.dp = 2;
    let mut rig = opts.build();
    rig.kv.set_cross_replica_prefix_copy(copies);
    let shared = prompt(7, 6, 1, 6);
    let mut p = shared.clone();
    p.extend([1, 2, 3]);
    rig.submit(1, &p, 2);
    rig.drain(100);
    assert_eq!(
        rig.kv.resident_prefix_pages(0, &p, &[]),
        6,
        "replica 0 holds the prefix"
    );
    assert_eq!(rig.kv.resident_prefix_pages(1, &p, &[]), 0);
    rig.submit(2, &prompt(8, 0, 2, 8), 40);
    (rig, p)
}

/// A page any replica holds is a hit for every replica: the request moves to
/// the idle replica and copies the prefix instead of queuing behind the
/// holder's prompt.
#[test]
fn a_peer_held_prefix_is_priced_like_a_local_hit_and_placement_follows_load() {
    let (mut rig, p) = dp_with_a_loaded_holder(true);
    rig.submit(3, &p, 2);
    rig.step().expect("the new request's prefill");
    assert_eq!(
        replica_of(&rig, 2),
        Some(0),
        "the long prompt sits on the holder"
    );
    assert_eq!(replica_of(&rig, 3), Some(1), "the idle replica takes it");
    assert_eq!(
        rig.kv.with_engine(1, |e| e.stats().prefix_hit_tokens_peer),
        6 * PAGE as u64,
        "its prefix was copied from replica 0"
    );
    rig.drain(200);
    rig.assert_all_correct();
}

/// With copies off the hit is the holder's alone: the request stays with it.
#[test]
fn without_copies_the_holder_keeps_its_hit() {
    let (mut rig, p) = dp_with_a_loaded_holder(false);
    rig.submit(3, &p, 2);
    rig.step().expect("the new request's prefill");
    assert_eq!(
        replica_of(&rig, 2),
        Some(0),
        "the long prompt sits on the holder"
    );
    assert_eq!(replica_of(&rig, 3), Some(0));
    assert_eq!(
        rig.kv.with_engine(1, |e| e.stats().prefix_hit_tokens_peer),
        0
    );
    rig.drain(200);
    rig.assert_all_correct();
}

/// At equal load the replica holding the pages wins the tie: the conversation
/// stays put and nothing is copied.
#[test]
fn a_tie_goes_to_the_replica_that_holds_the_pages() {
    let mut opts = RigOpts::new(8, 128, 60);
    opts.dp = 2;
    let mut rig = opts.build();
    // Pin the first request to replica 1 by loading replica 0 first.
    rig.submit(9, &prompt(9, 0, 9, 2), 6);
    rig.step().expect("prefill");
    assert_eq!(replica_of(&rig, 9), Some(0));
    let p = prompt(7, 6, 1, 7);
    rig.submit(1, &p, 2);
    rig.drain(100);
    assert_eq!(rig.kv.resident_prefix_pages(1, &p, &[]), 6, "it ran on 1");
    // The decoder is gone and both replicas are idle again.
    rig.submit(2, &p, 2);
    rig.step().expect("prefill");
    assert_eq!(replica_of(&rig, 2), Some(1), "back to the holder");
    assert_eq!(
        rig.kv.with_engine(0, |e| e.stats().prefix_hit_tokens_peer),
        0
    );
    assert_eq!(
        rig.kv.with_engine(1, |e| e.stats().prefix_hit_tokens_peer),
        0
    );
    rig.drain(200);
    rig.assert_all_correct();
}

// ---------------------------------------------------------------------------
// Sliding-window reclaim under overlap
// ---------------------------------------------------------------------------

/// The window leaf of [`window_rig`]'s pool, and its window.
const WINDOW_LEAF: PoolLeaf = PoolLeaf(1);
const WINDOW_TOKENS: u32 = 32;

/// A full leaf beside a 32-token sliding-window leaf (two pages).
fn window_opts(pool_pages: u64) -> RigOpts {
    let mut opts = RigOpts::new(4, 128, pool_pages);
    opts.spec = TestSpec::new()
        .full("kv", 1)
        .window("w", WINDOW_TOKENS, 1)
        .max_seq_len(128)
        .max_batch(4);
    opts
}

fn window_rig(pool_pages: u64) -> Rig {
    window_opts(pool_pages).build()
}

/// A page a step reads, with the request that holds it for the step.
type Read = (u64, PoolLeaf, LittleId);

/// Page ids by `(request, leaf, page index)` as of the last construct. An
/// entry outlives a window reclaim, so it still names the page a step built
/// before the reclaim reads.
#[derive(Default)]
struct PageBook(HashMap<(u64, PoolLeaf, u32), LittleId>);

impl PageBook {
    /// Record every page a seated request holds now.
    fn update(&mut self, rig: &Rig) {
        rig.kv.with_engine(0, |e| {
            for req in e.requests() {
                for (leaf, p, page) in active_pages(e, req.id) {
                    self.0.insert((req.id.0, leaf, p), page);
                }
            }
        });
    }

    /// The pages `batch`'s forward reads, with their owner: every full-leaf
    /// page through each row's last query, and the window-leaf pages from the
    /// window start of its first query, `first_query[row's request]`.
    fn reads(&self, batch: &ReadyBatch, first_query: &HashMap<u64, usize>) -> Vec<Read> {
        let page = PAGE as u32;
        let mut reads = Vec::new();
        for (row, seq) in batch.sequences.iter().enumerate() {
            let q = first_query[&seq.id.0] as u32;
            let drafts = batch
                .spec_draft_tokens
                .as_ref()
                .and_then(|drafts| drafts.get(row))
                .map_or(0, SmallVec::len);
            let end = (q + (seq.active_tokens.len() + drafts) as u32).div_ceil(page);
            for (leaf, from) in [
                (PoolLeaf(0), 0),
                (WINDOW_LEAF, window_start_page(WINDOW_TOKENS, q, page)),
            ] {
                for p in from..end {
                    if let Some(&id) = self.0.get(&(seq.id.0, leaf, p)) {
                        reads.push((seq.id.0, leaf, id));
                    }
                }
            }
        }
        reads
    }
}

/// Of `pages`, those their owner no longer holds, with who holds them now
/// (`None`: free, cached, or held by a lease).
fn left_owner(rig: &Rig, pages: &[Read]) -> Vec<(Read, Option<u64>)> {
    rig.kv.with_engine(0, |e| {
        pages
            .iter()
            .filter_map(|&(owner, leaf, page)| {
                let now = holders(e, leaf, page);
                if now.contains(&ReqId(owner)) {
                    return None;
                }
                Some(((owner, leaf, page), now.first().map(|id| id.0)))
            })
            .collect()
    })
}

/// Of `pages`, those no request or lease holds: free, or cached and
/// evictable, so an allocation may hand them out.
fn unheld(rig: &Rig, pages: &[Read]) -> Vec<Read> {
    rig.kv.with_engine(0, |e| {
        pages
            .iter()
            .copied()
            .filter(|&(_, leaf, page)| !is_active(e, leaf, page))
            .collect()
    })
}

/// Under overlap a re-dispatched decode row queries one position past the
/// step in flight, but its grow reclaims the window from that step's query:
/// request 1 decodes position 46 in N, whose window starts at token 15 (page
/// 0), and position 47 in N+1, whose window starts at token 16. Constructing
/// N+1 keeps page 0, which N reads; the construct after N retires gives it
/// back.
#[test]
fn an_overlap_redispatch_keeps_the_window_page_the_step_in_flight_reads() {
    // The engine loop runs on a 16 MiB stack; three debug `construct_batch`
    // calls in one frame outgrow a test thread's default 2 MiB.
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(overlap_redispatch_keeps_the_window_page)
        .unwrap()
        .join()
        .unwrap();
}

fn overlap_redispatch_keeps_the_window_page() {
    let mut rig = window_rig(40);
    rig.sched.set_overlap_active(true);
    rig.submit(1, &family_prompt(1, 0, 1, 46), 8);
    let prefill = rig.sched.construct_batch().expect("prefill");
    rig.retire(prefill);

    let mut book = PageBook::default();
    let n = rig.sched.construct_batch().expect("decode N");
    assert_eq!(n.sequences[0].cached_token_count, 46);
    book.update(&rig);
    let read = book.reads(&n, &HashMap::from([(1, 46)]));
    let window_page_0 = (1, WINDOW_LEAF, book.0[&(1, WINDOW_LEAF, 0)]);
    assert!(read.contains(&window_page_0), "N reads it");
    let next = rig
        .sched
        .construct_batch()
        .expect("overlap re-dispatch N+1");
    assert_eq!(next.sequences[0].cached_token_count, 47);
    rig.check();
    assert_eq!(left_owner(&rig, &read), [], "N+1 gave back a page N reads");

    commit(&mut rig, n);
    let last = rig
        .sched
        .construct_batch()
        .expect("overlap re-dispatch N+2");
    assert_eq!(last.sequences[0].cached_token_count, 48);
    assert_eq!(
        left_owner(&rig, &read),
        [(window_page_0, None)],
        "N retired: N+2 gave back window page 0, and only that"
    );
    assert_eq!(unheld(&rig, &read), [window_page_0]);

    commit(&mut rig, next);
    commit(&mut rig, last);
    rig.drain_overlap(200);
    rig.assert_all_correct();
}

/// A reclaim never frees a page a forward in flight reads, and no admission
/// or import takes one. The workload keeps window rows crossing page
/// boundaries while new requests queue for pages on a tight pool, and checks
/// at every construct that every page a step still in flight reads stays
/// held, by its owner or a lease, and that no request the construct seated
/// holds one.
#[test]
fn no_reclaim_frees_a_page_a_forward_in_flight_reads() {
    let crossings: usize = seeds().map(|seed| window_workload(seed, None)).sum();
    assert!(
        crossings > 0,
        "no re-dispatched window row crossed a page boundary"
    );
}

/// [`no_reclaim_frees_a_page_a_forward_in_flight_reads`] under speculative
/// decode, which is how the window model runs in production. A re-dispatched
/// spec row is neither bumped nor counted in flight: its host count stays at
/// the step in flight's query, and the device adds what that step accepts.
#[test]
fn no_reclaim_frees_a_page_a_spec_forward_in_flight_reads() {
    for k in [1, 3] {
        let crossings: usize = seeds().map(|seed| window_workload(seed, Some(k))).sum();
        assert!(
            crossings > 0,
            "k {k}: no re-dispatched window row crossed a page boundary"
        );
    }
}

/// One [`no_reclaim_frees_a_page_a_forward_in_flight_reads`] run, at draft
/// width `spec_k` if set; returns how many re-dispatched rows moved their
/// window start to a later page than the step in flight's: the reclaims that
/// would free a page that step reads if they ran from the new step's query.
fn window_workload(seed: u64, spec_k: Option<usize>) -> usize {
    let mut opts = window_opts(14);
    if let Some(k) = spec_k {
        opts.config = config(4, 128);
        opts.spec_k = Some(k);
    }
    let mut rig = opts.build();
    rig.sched.set_overlap_active(true);
    rig.sched.unified.stuck_wait = Duration::ZERO;
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let total = 24u64;
    let mut next_id = 1u64;
    let mut book = PageBook::default();
    // The batch in flight, the pages its forward reads, and each row's first
    // query.
    let mut flight: Option<(ReadyBatch, Vec<Read>, HashMap<u64, usize>)> = None;
    let mut crossings = 0usize;
    let mut idle = 0;
    let window_page = |q: usize| window_start_page(WINDOW_TOKENS, q as u32, PAGE as u32);
    for tick in 0..6_000 {
        while next_id <= total && rng.below(3) == 0 {
            let tokens = 20 + rng.below(40) as usize;
            let max_new = 4 + rng.below(30) as usize;
            rig.submit(
                next_id,
                &family_prompt(next_id, 0, next_id, tokens),
                max_new,
            );
            next_id += 1;
        }
        let before: HashSet<u64> = rig.seated().into_iter().collect();
        let constructed = rig.sched.construct_batch();
        if let Some((_, read, _)) = &flight {
            assert_eq!(
                unheld(&rig, read),
                [],
                "seed {seed} tick {tick}: freed while a step in flight reads them"
            );
            let seated: Vec<u64> = rig
                .seated()
                .into_iter()
                .filter(|id| !before.contains(id))
                .collect();
            for ((owner, leaf, page), holder) in left_owner(&rig, read) {
                assert!(
                    holder.is_none_or(|h| !seated.contains(&h)),
                    "seed {seed} tick {tick}: request {holder:?}, seated now, holds \
                     {leaf:?}/{page:?}, which request {owner} reads in a step still in flight"
                );
            }
        }
        book.update(&rig);
        match constructed {
            Some(batch) => {
                idle = 0;
                rig.check();
                // The driver retires the step in flight before the next
                // construct, whether before this launch (a prefill) or after.
                // A row it ran queries next past the tokens it sampled there.
                let mut old = HashMap::new();
                if let Some((p, _, queries)) = flight.take() {
                    let result = rig.execution(p);
                    // A prefill moves its row past its whole chunk, a decode
                    // past the tokens it sampled.
                    for (seq, tokens) in result.batch.sequences.iter().zip(&result.sampled_tokens) {
                        let moved = if seq.is_prefilling {
                            seq.active_tokens.len()
                        } else {
                            tokens.len()
                        };
                        old.insert(seq.id.0, (queries[&seq.id.0], moved));
                    }
                    rig.sched.advance(&result);
                    rig.check();
                }
                // A re-dispatched spec row's host count stays at the step in
                // flight's query; the device adds what that step accepts.
                let first_query: HashMap<u64, usize> = batch
                    .sequences
                    .iter()
                    .map(|seq| {
                        let id = seq.id.0;
                        let q = match old.get(&id) {
                            Some(&(q, moved)) if !seq.is_prefilling => q + moved,
                            _ => seq.cached_token_count,
                        };
                        if spec_k.is_none() {
                            assert_eq!(q, seq.cached_token_count, "the overlap bump");
                        }
                        (id, q)
                    })
                    .collect();
                for (id, q) in &first_query {
                    crossings += usize::from(
                        old.get(id)
                            .is_some_and(|&(prev, _)| window_page(*q) > window_page(prev)),
                    );
                }
                let read = book.reads(&batch, &first_query);
                flight = Some((batch, read, first_query));
            }
            None => {
                if let Some((p, ..)) = flight.take() {
                    commit(&mut rig, p);
                } else if next_id > total && !rig.sched.has_work() {
                    break;
                } else {
                    idle += 1;
                    assert!(idle < 200, "seed {seed}: stalled with work at tick {tick}");
                }
            }
        }
    }
    assert!(
        next_id > total && !rig.sched.has_work(),
        "seed {seed}: the workload did not finish"
    );
    rig.assert_all_correct_for(&format!("seed {seed}:"));
    crossings
}

// ---- cross-replica copies under tight reserves ----

fn hybrid_dp2_rig(pool_pages: u64) -> Rig {
    let mut opts = RigOpts::new(6, 208, pool_pages);
    opts.spec = TestSpec::new()
        .full("kv", 1)
        .window("w", 32, 1)
        .max_seq_len(208)
        .max_batch(6);
    opts.dp = 2;
    opts.build()
}

/// A follow-up stays with its resident prefix beside the holder's decoders:
/// decoders count as requests, not as prompt tokens, so they never outweigh
/// the prefix.
#[test]
fn a_follow_up_keeps_its_prefix_beside_decoders_in_a_tight_hybrid_pool() {
    let mut rig = hybrid_dp2_rig(34);
    let shared = prompt(7, 12, 1, 12);
    let mut first = shared.clone();
    first.extend([1, 2, 3]);
    rig.submit(1, &first, 2);
    rig.drain(100);
    assert_eq!(
        rig.kv.resident_prefix_pages(0, &first, &[]),
        12,
        "replica 0 holds it"
    );
    // Decoders bind by prompt tokens, then by request count: a long one on the
    // holder, a short one on the other replica.
    for id in 2..=3u64 {
        let (pages, max_new) = if id == 2 { (8, 30) } else { (2, 60) };
        rig.submit(id, &prompt(20 + id, 0, id, pages), max_new);
        for _ in 0..2 {
            rig.step().expect("the decoder runs");
        }
    }
    assert_eq!(replica_of(&rig, 2), Some(0));
    assert_eq!(replica_of(&rig, 3), Some(1));
    let mut followup = shared.clone();
    followup.extend([4, 5, 6]);
    rig.submit(5, &followup, 2);
    for _ in 0..4 {
        rig.step().expect("the follow-up's prefill");
    }
    assert_eq!(
        rig.kv.with_engine(0, |e| e.stats().prefix_hit_tokens_local),
        12 * PAGE as u64,
        "the follow-up reused its resident prefix"
    );
    rig.drain(300);
    rig.assert_all_correct();
}

/// A K = 3 mixed verify rig on a `dp`-replica pool of `pool_pages` pages, chunked prefill at
/// `budget`, first come, first served with `arrival_order`, else shortest job first.
fn mixed_verify_rig(budget: usize, dp: u32, pool_pages: u64, arrival_order: bool) -> Rig {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(256).max_batch(8);
    mixed_verify_rig_on(&ts, budget, dp, pool_pages, arrival_order)
}

/// [`mixed_verify_rig`] over the leaves of `ts`.
fn mixed_verify_rig_on(
    ts: &TestSpec,
    budget: usize,
    dp: u32,
    pool_pages: u64,
    arrival_order: bool,
) -> Rig {
    mixed_verify_rig_with(
        ts,
        dp,
        pool_pages,
        mixed_verify_policy(budget, arrival_order),
    )
}

/// A mixed-verify-shaped policy fixture: the budget and the in-flight flag
/// the rig tests need, first come, first served with `arrival_order` and
/// shortest job first without it (the scheduler's mixed-verify term holds
/// arrival order either way).
fn mixed_verify_policy(budget: usize, arrival_order: bool) -> DefaultSchedulingPolicy {
    DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: budget,
        enable_in_flight_batching: true,
        prefill_strategy: if arrival_order {
            PrefillStrategy::Fcfs
        } else {
            PrefillStrategy::Sjf
        },
        ..DefaultSchedulingConfig::default()
    })
}

/// [`mixed_verify_rig_on`] scheduled by `policy`.
fn mixed_verify_rig_with(
    ts: &TestSpec,
    dp: u32,
    pool_pages: u64,
    policy: DefaultSchedulingPolicy,
) -> Rig {
    let mut spec = ts.spec();
    spec.dp_degree = dp;
    let kv = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(pool_pages)));
    let config = SchedulerConfig {
        data_parallel_degree: dp as usize,
        ..config(8, 256)
    };
    let sched = spec_sched(config, kv.clone(), Some(policy), Some(3), true);
    let rt = RefCell::new(fake_rt(&kv));
    Rig {
        sched,
        kv,
        rt,
        replicas: dp,
        seat_cap: 8 * dp as usize,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: Some(3),
    }
}

/// [`mixed_verify_rig_with`] without speculative decoding: plain in-flight batching.
fn in_flight_rig_with(ts: &TestSpec, pool_pages: u64, policy: DefaultSchedulingPolicy) -> Rig {
    let kv = Arc::new(UnifiedKvCache::for_test(
        ts.spec(),
        ts.pool_bytes(pool_pages),
    ));
    let sched = Scheduler::for_test(config(8, 256), kv.clone(), Some(policy), VOCAB);
    let rt = RefCell::new(fake_rt(&kv));
    Rig {
        sched,
        kv,
        rt,
        replicas: 1,
        seat_cap: 8,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: None,
    }
}

/// Where and when each prefill row of a mixed verify run got its first token, and the most
/// prefill rows one replica's step cut short.
#[derive(Default)]
struct FirstTokens {
    step: HashMap<u64, usize>,
    replica: HashMap<u64, usize>,
    most_cut: usize,
    /// Steps that ran without a prefill row while a prompt still waited for its first token.
    stalled: usize,
    /// The first prefill row of each step that had one.
    heads: Vec<u64>,
}

impl FirstTokens {
    /// The prompts of `replica`, in first-token order.
    fn order(&self, replica: usize) -> Vec<u64> {
        let mut ids: Vec<u64> = self
            .step
            .keys()
            .copied()
            .filter(|id| self.replica[id] == replica)
            .collect();
        ids.sort_by_key(|id| (self.step[id], *id));
        ids
    }

    /// Whether every prompt of `replica` got its first token on its own step.
    fn one_per_step(&self, replica: usize) -> bool {
        let steps: HashSet<usize> = self.order(replica).iter().map(|id| self.step[id]).collect();
        steps.len() == self.order(replica).len()
    }
}

/// Runs `rig` until every prompt in `prompts` has its first token, under overlap scheduling if
/// `overlap` (the driver's loop), and checks every prefill step carries the decoding rows in
/// `decoders` and stays inside the budget.
fn run_mixed_verify(
    rig: &mut Rig,
    prompts: &HashMap<u64, usize>,
    decoders: &[u64],
    budget: usize,
    overlap: bool,
) -> FirstTokens {
    rig.sched.set_overlap_active(overlap);
    let mut first = FirstTokens::default();
    let mut prev: Option<ReadyBatch> = None;
    let mut step = 0usize;
    while first.step.len() < prompts.len() {
        step += 1;
        assert!(step < 2_000, "prompts still prefilling: {:?}", first.step);
        let Some(batch) = rig.sched.construct_batch() else {
            let p = prev.take().expect("a step in flight or work to construct");
            rig.retire(p);
            continue;
        };
        rig.check();
        let prefill: Vec<_> = batch.sequences.iter().filter(|s| s.is_prefilling).collect();
        if prefill.is_empty() {
            first.stalled += 1;
        } else {
            first.heads.push(prefill[0].id.0);
            for id in decoders {
                assert!(
                    batch
                        .sequences
                        .iter()
                        .any(|s| s.id.0 == *id && !s.is_prefilling),
                    "step {step}: a prefill step without decode row {id}"
                );
            }
            let splits = &batch.data_parallel_splits;
            let mut cut = vec![0usize; rig.replicas as usize];
            for (row, seq) in batch.sequences.iter().enumerate() {
                if !seq.is_prefilling {
                    continue;
                }
                let replica = if splits.is_empty() {
                    0
                } else {
                    replica_of_row(splits, row)
                };
                first.replica.entry(seq.id.0).or_insert(replica);
                if seq.cached_token_count + seq.active_tokens.len() < prompts[&seq.id.0] {
                    cut[replica] += 1;
                }
            }
            first.most_cut = first.most_cut.max(cut.into_iter().max().unwrap_or(0));
            let prefill_tokens: usize = prefill.iter().map(|s| s.active_tokens.len()).sum();
            assert!(
                prefill_tokens + batch.sequences.len() - prefill.len() <= budget,
                "step {step}: {prefill_tokens} prefill tokens pass the {budget}-token budget"
            );
        }
        if overlap {
            if !prefill.is_empty()
                && let Some(p) = prev.take()
            {
                rig.retire(p);
            }
            if let Some(p) = prev.replace(batch) {
                rig.retire(p);
            }
        } else {
            rig.retire(batch);
        }
        for &id in prompts.keys() {
            if !first.step.contains_key(&id)
                && rig.sched.requests.generated_token_count(RequestId(id)) > 0
            {
                first.step.insert(id, step);
            }
        }
    }
    if let Some(p) = prev.take() {
        rig.retire(p);
    }
    first
}

/// Decode rows `decoders` start decoding, then `count` 200-token prompts arrive at once; returns
/// each prompt's length.
fn decoders_then_prompts(rig: &mut Rig, decoders: &[u64], count: u64) -> HashMap<u64, usize> {
    for &id in decoders {
        rig.submit(id, &prompt(id, 0, id, 2), 200);
    }
    while decoders
        .iter()
        .any(|&id| rig.sched.requests.generated_token_count(RequestId(id)) == 0)
    {
        rig.step().expect("the decoders prefill");
    }
    (100..100 + count)
        .map(|id| {
            rig.submit(id, &family_prompt(id, 0, id, 200), 4);
            (id, 200)
        })
        .collect()
}

/// Under mixed verify, long prefill rows complete in arrival order, one per step, beside the
/// decode row.
#[test]
fn mixed_verify_prefill_rows_complete_in_arrival_order() {
    for overlap in [false, true] {
        let mut rig = mixed_verify_rig(64, 1, 200, true);
        let prompts = decoders_then_prompts(&mut rig, &[1], 6);
        let first = run_mixed_verify(&mut rig, &prompts, &[1], 64, overlap);
        assert_eq!(
            first.order(0),
            (100..106).collect::<Vec<_>>(),
            "overlap {overlap}"
        );
        assert!(first.one_per_step(0), "overlap {overlap}: {:?}", first.step);
        assert_eq!(first.most_cut, 1, "overlap {overlap}");
        rig.drain(2_000);
        rig.assert_all_correct_for(&format!("overlap {overlap}:"));
    }
}

/// With no decode row, overlap scheduling builds the next prompt step while the head row's chunk
/// is in flight; the step waits for that chunk, so the head keeps the budget.
#[test]
fn mixed_verify_prefill_rows_keep_the_head_first_without_decode_rows() {
    for overlap in [false, true] {
        let mut rig = mixed_verify_rig(64, 1, 200, true);
        let prompts: HashMap<u64, usize> = (100..103)
            .map(|id| {
                rig.submit(id, &family_prompt(id, 0, id, 200), 4);
                (id, 200)
            })
            .collect();
        let first = run_mixed_verify(&mut rig, &prompts, &[], 64, overlap);
        assert!(
            first.heads.is_sorted(),
            "overlap {overlap}: {:?}",
            first.heads
        );
        assert_eq!(first.order(0), [100, 101, 102], "overlap {overlap}");
        rig.drain(2_000);
        rig.assert_all_correct_for(&format!("overlap {overlap}:"));
    }
}

/// The same per replica under data parallelism, each replica with its own decode row.
#[test]
fn mixed_verify_prefill_rows_complete_in_arrival_order_per_replica() {
    let mut rig = mixed_verify_rig(128, 2, 400, true);
    let prompts = decoders_then_prompts(&mut rig, &[1, 2], 8);
    let first = run_mixed_verify(&mut rig, &prompts, &[1, 2], 128, false);
    for replica in 0..2 {
        let order = first.order(replica);
        assert!(!order.is_empty(), "replica {replica} prefilled nothing");
        assert!(order.is_sorted(), "replica {replica}: {order:?}");
        assert!(
            first.one_per_step(replica),
            "replica {replica}: {:?}",
            first.step
        );
    }
    assert_eq!(first.most_cut, 1);
    rig.drain(2_000);
    rig.assert_all_correct();
}

/// A pool too small for the next prompt holds it at the head of the claim round until a finished
/// row frees pages, so no prompt gets its first token before an earlier one.
#[test]
fn mixed_verify_prefill_rows_keep_arrival_order_when_the_pool_holds_the_head() {
    let mut rig = mixed_verify_rig(64, 1, 24, true);
    let prompts = decoders_then_prompts(&mut rig, &[1], 6);
    let first = run_mixed_verify(&mut rig, &prompts, &[1], 64, false);
    assert!(first.stalled > 0, "the pool never held a prompt back");
    assert_eq!(rig.kv.stats().preempts, 0);
    assert_eq!(first.order(0), (100..106).collect::<Vec<_>>());
    assert!(first.one_per_step(0), "{:?}", first.step);
    rig.drain(4_000);
    rig.assert_all_correct();
}

/// Plain in-flight batching fills prefill in arrival order too: long prefill rows complete one
/// per step beside the decode row.
#[test]
fn in_flight_prefill_rows_complete_in_arrival_order() {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(256).max_batch(8);
    let mut rig = in_flight_rig_with(&ts, 200, mixed_verify_policy(64, true));
    let prompts = decoders_then_prompts(&mut rig, &[1], 6);
    let first = run_mixed_verify(&mut rig, &prompts, &[1], 64, false);
    assert_eq!(first.order(0), (100..106).collect::<Vec<_>>());
    assert!(first.one_per_step(0), "{:?}", first.step);
    rig.drain(2_000);
    rig.assert_all_correct();
}

/// Under plain in-flight batching, first come, first served, a seated row
/// short of pages holds the short new row behind it, so the new row does not
/// get its first token first; shortest job first passes it.
#[test]
fn in_flight_seated_row_short_of_pages_holds_new_rows_only_in_arrival_order() {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(256).max_batch(8);
    for arrival_order in [true, false] {
        let mut rig = in_flight_rig_with(&ts, 20, mixed_verify_policy(128, arrival_order));
        rig.submit(1, &prompt(1, 0, 1, 8), 100);
        rig.step().expect("the decoder prefills");
        let arrivals = [(100, 100), (101, 100), (102, 8)];
        for (id, len) in arrivals {
            rig.submit(id, &family_prompt(id, 0, id, len), 4);
        }
        let prompts: HashMap<u64, usize> = arrivals.into();
        let first = run_mixed_verify(&mut rig, &prompts, &[1], 128, false);
        assert_eq!(
            first.step[&101] <= first.step[&102],
            arrival_order,
            "arrival order {arrival_order}: {:?}",
            first.step
        );
        rig.drain(4_000);
        rig.assert_all_correct();
    }
}

/// Under overlap scheduling a prompt's next chunk rides the step behind its
/// chunk in flight: alone in arrival order, beside
/// the later prompt in the shortest-first fill.
#[test]
fn in_flight_overlap_step_requeues_the_heads_next_chunk() {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(256).max_batch(8);
    for arrival_order in [true, false] {
        let mut rig = in_flight_rig_with(&ts, 200, mixed_verify_policy(64, arrival_order));
        rig.sched.set_overlap_active(true);
        rig.submit(100, &family_prompt(100, 0, 100, 200), 4);
        let head = rig.sched.construct_batch().expect("request 100's chunk");
        assert_eq!(rows(&head), [100]);
        rig.submit(101, &family_prompt(101, 0, 101, 200), 4);
        let next = rig
            .sched
            .construct_batch()
            .expect("the head's next chunk behind its chunk in flight");
        let head_row = (next.sequences.iter())
            .find(|seq| seq.id.0 == 100)
            .expect("the head's next chunk rides the step");
        assert_eq!(head_row.cached_token_count, 64);
        if arrival_order {
            assert_eq!(rows(&next), [100], "the head's next chunk takes the budget");
        }
    }
}

/// Under overlap scheduling, only a chunk that leaves prompt tokens holds the
/// prompts behind it. The head's prompt fits the budget whole, so its chunk is
/// final: the prompt behind it runs beside it, on the flag (plain in-flight
/// batching) and under mixed verify. Either way the head also joins that step
/// as a decode row, fed its first token on device.
#[test]
fn in_flight_final_chunk_does_not_hold_prompts_behind_it() {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(256).max_batch(8);
    for mixed_verify in [false, true] {
        let mut rig = if mixed_verify {
            mixed_verify_rig_with(&ts, 1, 200, mixed_verify_policy(64, true))
        } else {
            in_flight_rig_with(&ts, 200, mixed_verify_policy(64, true))
        };
        rig.sched.set_overlap_active(true);
        rig.submit(100, &family_prompt(100, 0, 100, 40), 4);
        let head = rig
            .sched
            .construct_batch()
            .expect("request 100's final chunk");
        assert_eq!(rows(&head), [100]);
        rig.submit(101, &family_prompt(101, 0, 101, 200), 4);
        let beside = rig
            .sched
            .construct_batch()
            .expect("the prompt runs beside the final chunk");
        assert_eq!(rows(&beside), [101, 100], "mixed verify {mixed_verify}");
        rig.retire(head);
        rig.retire(beside);
        rig.drain(2_000);
        rig.assert_all_correct_for(&format!("mixed verify {mixed_verify}:"));
    }
}

/// Plain overlap with in-flight batching, in the driver's order: prompts
/// arrive while other requests decode, so mixed steps re-dispatch rows whose
/// step is still in flight, beside prompt chunks and rows whose prompt that
/// step finishes. Every request commits what a synchronous run does, and the
/// pool invariants hold at every construct.
#[test]
fn plain_overlap_mixed_steps_carry_rows_in_flight() {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(256).max_batch(8);
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 32,
        enable_chunked_prefill: true,
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut rig = in_flight_rig_with(&ts, 200, policy);
    rig.sched.set_overlap_active(true);
    let mut prev: Option<ReadyBatch> = None;
    let mut mixed_beside_in_flight = 0;
    let mut next_id = 1_u64;
    for tick in 0..2_000 {
        if tick % 5 == 0 && next_id <= 8 {
            let len = 20 + 9 * usize::try_from(next_id).expect("id");
            rig.submit(next_id, &family_prompt(next_id, 0, next_id, len), 12);
            next_id += 1;
        }
        if let Some(batch) = rig.sched.construct_batch() {
            rig.check();
            if batch.is_mixed()
                && prev.as_ref().is_some_and(|p| {
                    p.sequences
                        .iter()
                        .any(|q| batch.sequences.iter().any(|s| s.id == q.id))
                })
            {
                mixed_beside_in_flight += 1;
            }
            if let Some(p) = prev.replace(batch) {
                rig.retire(p);
            }
        } else if let Some(p) = prev.take() {
            rig.retire(p);
        } else if next_id > 8 && !rig.sched.has_work() {
            break;
        }
    }
    assert!(prev.is_none(), "a step was left in flight");
    assert!(
        mixed_beside_in_flight > 0,
        "no mixed step carried a row of the step in flight"
    );
    rig.assert_all_correct();
}

/// A seated row whose next chunk needs pages the pool lacks holds the new
/// row behind it on a mixed step (the hold stays on mixed verify even under
/// shortest job first). On a step that does not mix the row does not hold
/// it, but a pool that short is past the KV rule's 90% while the decoder
/// runs, so the rule holds the new row instead.
#[test]
fn a_seated_row_short_of_pages_holds_new_rows() {
    for mixed in [true, false] {
        let ts = TestSpec::new().full("kv", 1).max_seq_len(256).max_batch(8);
        let mut policy = mixed_verify_policy(128, true);
        if !mixed {
            // Arrival-order fill whose steps do not mix, as a policy may
            // decide per step.
            policy.edit = Some(Box::new(
                |_: &SchedulingState, decision: Option<SchedulingDecision>| {
                    let mut decision = decision?;
                    decision.allow_mixed_batch = false;
                    Some(decision)
                },
            ));
        }
        let mut rig = mixed_verify_rig_with(&ts, 1, 19, policy);
        rig.submit(1, &prompt(1, 0, 1, 8), 100);
        rig.step().expect("the decoder prefills");
        let arrivals = [(100, 100), (101, 100), (102, 8)];
        for (id, len) in arrivals {
            rig.submit(id, &family_prompt(id, 0, id, len), 4);
        }
        let prompts: HashMap<u64, usize> = arrivals.into();
        let decoders: &[u64] = if mixed { &[1] } else { &[] };
        let first = run_mixed_verify(&mut rig, &prompts, decoders, 128, false);
        assert!(
            first.step[&101] <= first.step[&102],
            "mixed {mixed}: {:?}",
            first.step
        );
        rig.drain(4_000);
        rig.assert_all_correct_for(&format!("mixed {mixed}:"));
    }
}

/// Two prefill rows cut short in one step (the first at its prompt's last page boundary, so the
/// prompt-end rung lands, the second by the budget) return to the queue in their order, so the
/// first one's tail runs next.
#[test]
fn prefill_rows_cut_in_one_step_keep_their_order() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 1)
        .max_seq_len(256)
        .max_batch(8);
    let mut rig = mixed_verify_rig_on(&ts, 48, 1, 60, true);
    rig.submit(100, &family_prompt(100, 0, 100, 40), 4);
    rig.submit(101, &family_prompt(101, 0, 101, 100), 4);
    let rows = |batch: &ReadyBatch| -> Vec<(u64, usize)> {
        batch
            .sequences
            .iter()
            .map(|s| (s.id.0, s.active_tokens.len()))
            .collect()
    };
    let cut = rig.step().expect("both prompts cut");
    assert_eq!(rows(&cut), [(100, 32), (101, 8)]);
    let next = rig.step().expect("the next chunks");
    assert_eq!(rows(&next), [(100, 8), (101, 40)]);
    rig.drain(500);
    rig.assert_all_correct();
}

// ---------------------------------------------------------------------------
// The KV-pressure relief valve (MAX's TG_PRIORITY_KV_PERCENTAGE)
// ---------------------------------------------------------------------------

/// Pages in a fill prompt below: three of them plus their decode growth
/// hold a 290-page replica past the valve's threshold without preempting,
/// because three prompts plus their remaining decode still fit the pool.
const FILL_PAGES: usize = 34;

/// A DP2 mixed-verify rig on a `pool_pages`-page pool, whose KV-pressure
/// valve runs a replica's decoders ahead of new prefill past 90% KV
/// pressure (MAX's `TG_PRIORITY_KV_PERCENTAGE`).
fn valved_rig(pool_pages: u64) -> Rig {
    valved_rig_full(pool_pages, 8, mixed_verify_policy(256, true))
}

/// [`valved_rig`] with the batch cap and policy of the caller.
fn valved_rig_full(pool_pages: u64, max_batch: usize, policy: DefaultSchedulingPolicy) -> Rig {
    let ts = TestSpec::new()
        .full("kv", 1)
        .max_seq_len(2048)
        .max_batch(max_batch as u32);
    let mut spec = ts.spec();
    spec.dp_degree = 2;
    let kv = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(pool_pages)));
    let config = SchedulerConfig {
        data_parallel_degree: 2,
        ..config(max_batch, 2048)
    };
    let sched = spec_sched(config, kv.clone(), Some(policy), Some(3), true);
    Rig {
        sched,
        kv: kv.clone(),
        rt: RefCell::new(fake_rt(&kv)),
        replicas: 2,
        seat_cap: 2 * max_batch,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: Some(3),
    }
}

/// How full `replica`'s pool is, in percent, as the valve reads it: the
/// share of its pages requests hold.
fn pressure(rig: &Rig, replica: u32) -> f64 {
    rig.kv.pressure_pct(replica)
}

/// One step of a rig whose client keeps pace with its streams: the fill
/// prompts decode far past the stream ring's 256-token capacity, and a
/// request whose ring fills is terminated as a slow consumer.
fn valved_step(rig: &mut Rig) -> Option<ReadyBatch> {
    let batch = rig.step();
    for id in rig.streams.keys().copied().collect::<Vec<_>>() {
        rig.output(id);
    }
    batch
}

/// [`Rig::drain`] over [`valved_step`].
fn valved_drain(rig: &mut Rig, limit: usize) {
    let mut idle = 0;
    for _ in 0..limit {
        if valved_step(rig).is_none() {
            idle += 1;
            if !rig.sched.has_work() {
                return;
            }
            assert!(idle < 50, "scheduler is idle with work and no progress");
        } else {
            idle = 0;
        }
    }
    panic!("did not finish in {limit} steps");
}

/// A rig whose five fill prompts are placed three on replica 0 and two on
/// replica 1, run past their first token and then decoded until replica 0
/// crosses 90% full: replica 0 ends past the valve's threshold with its three
/// prompts decoding, replica 1 below it.
fn pressurized_rig() -> Rig {
    let mut rig = valved_rig(290);
    for id in 1..=2u64 {
        rig.submit(id, &prompt(id, 0, id, 1), 16);
    }
    for id in 100..=104u64 {
        rig.submit(id, &family_prompt(id, 0, id, FILL_PAGES * PAGE), 960);
    }
    while (100..=104u64).any(|id| rig.sched.requests.generated_token_count(RequestId(id)) == 0) {
        valved_step(&mut rig).expect("the prompts prefill");
    }
    while pressure(&rig, 0) <= 90.0 {
        valved_step(&mut rig).expect("the prompts decode the replica full");
    }
    rig
}

/// A prompt of `pages` pages whose first 13 pages are prompt 100's, so DP
/// placement prices replica 0, where those pages are resident, far below the
/// other replica and binds it there.
fn replica0_prompt(pages: usize) -> Vec<u32> {
    let mut t = family_prompt(100, 0, 100, 13 * PAGE);
    t.extend(family_prompt(100, 0, 300, pages * PAGE - 13 * PAGE));
    t
}

#[test]
fn the_valve_drops_new_prefill_above_the_threshold_and_keeps_decoding() {
    let mut rig = pressurized_rig();
    assert!(
        pressure(&rig, 0) > 90.0,
        "replica 0 sits past the threshold: {}",
        pressure(&rig, 0)
    );
    rig.submit(200, &replica0_prompt(15), 4);
    for _ in 0..10 {
        let batch = valved_step(&mut rig).expect("the decoders keep their steps");
        assert!(
            batch.sequences.iter().any(|s| !s.is_prefilling),
            "a step above the threshold still carries decode rows"
        );
        assert!(
            !batch.sequences.iter().any(|s| s.id.0 == 200),
            "the new prefill was dropped from the step"
        );
    }
    assert_eq!(
        rig.sched.requests.generated_token_count(RequestId(200)),
        0,
        "the new prefill never ran while the replica sat past the threshold"
    );
    valved_drain(&mut rig, 500);
    rig.assert_all_correct();
}

#[test]
fn the_valve_leaves_a_step_below_the_threshold_alone() {
    let mut rig = valved_rig(2_000);
    for id in 1..=2u64 {
        rig.submit(id, &prompt(id, 0, id, 1), 200);
    }
    while (1..=2u64).any(|id| rig.sched.requests.generated_token_count(RequestId(id)) == 0) {
        valved_step(&mut rig).expect("the decoders prefill");
    }
    rig.submit(200, &family_prompt(200, 0, 200, 2 * PAGE), 4);
    let mut first = None;
    for step in 0..10 {
        if rig.sched.requests.generated_token_count(RequestId(200)) > 0 {
            first = Some(step);
            break;
        }
        valved_step(&mut rig).expect("the step forms");
    }
    assert!(
        first.is_some(),
        "a replica below the threshold admits new prefill as before"
    );
    valved_drain(&mut rig, 500);
    rig.assert_all_correct();
}

#[test]
fn the_valve_is_per_replica() {
    let mut rig = pressurized_rig();
    assert!(pressure(&rig, 0) > 90.0, "replica 0 is past the threshold");
    assert!(pressure(&rig, 1) < 90.0, "replica 1 is below it");
    // 200 shares prompt 100's prefix, so it binds to the pressured replica;
    // 201 is fresh, so it binds to the other one.
    rig.submit(200, &replica0_prompt(15), 4);
    rig.submit(201, &family_prompt(201, 0, 201, 2 * PAGE), 4);
    for _ in 0..10 {
        valved_step(&mut rig).expect("the steps form");
        assert_eq!(
            rig.sched.requests.generated_token_count(RequestId(200)),
            0,
            "the pressured replica's new prefill waits"
        );
        if rig.sched.requests.generated_token_count(RequestId(201)) > 0 {
            valved_drain(&mut rig, 500);
            rig.assert_all_correct();
            return;
        }
    }
    panic!("the unpressured replica's new prefill never ran");
}

#[test]
fn the_valve_keeps_a_seated_prefill_chunk_running() {
    // Batch cap 12: replica 0 runs three fill prompts plus the seated one
    // and still keeps a seat free, so only the valve can hold the new prompt.
    let mut rig = valved_rig_full(290, 12, mixed_verify_policy(256, true));
    for id in 1..=2u64 {
        rig.submit(id, &prompt(id, 0, id, 1), 16);
    }
    for id in 100..=104u64 {
        rig.submit(id, &family_prompt(id, 0, id, FILL_PAGES * PAGE), 960);
    }
    while (100..=104u64).any(|id| rig.sched.requests.generated_token_count(RequestId(id)) == 0) {
        valved_step(&mut rig).expect("the prompts prefill");
    }
    // Decode the replica nearly full, then seat a prompt whose chunks carry
    // it past the threshold: the valve must drop only the new arrivals that
    // come after, not the chunk that is already seated.
    while pressure(&rig, 0) < 88.0 {
        valved_step(&mut rig).expect("the prompts decode the replica nearly full");
    }
    let mut seated = family_prompt(100, 0, 100, 20 * PAGE);
    seated.extend(family_prompt(100, 0, 301, 20 * PAGE));
    rig.submit(300, &seated, 16);
    while pressure(&rig, 0) <= 90.0 {
        valved_step(&mut rig).expect("the seated prompt chunks on");
    }
    let mut fresh = family_prompt(100, 0, 100, 30 * PAGE);
    fresh.extend(family_prompt(100, 0, 302, 4 * PAGE));
    rig.submit(200, &fresh, 4);
    for _ in 0..10 {
        let batch = valved_step(&mut rig).expect("the seated chunk keeps running");
        assert!(
            !batch.sequences.iter().any(|s| s.id.0 == 200),
            "the new prefill waits"
        );
        if rig.sched.requests.generated_token_count(RequestId(300)) > 0 {
            valved_drain(&mut rig, 500);
            rig.assert_all_correct();
            return;
        }
    }
    panic!("the seated prefill chunk never finished");
}

#[test]
fn the_admission_gate_holds_new_prefill_while_a_replica_is_past_the_threshold() {
    // Five 60-page fill prompts on replica 0, which prefill-only steps run
    // past the threshold; the policy hides every decoder, so the valve cannot
    // fire and only the admission gate can hold. The per-replica decision
    // carries no decode rows, as a step whose decoders are all held out behind
    // an in-flight one.
    let mut policy = mixed_verify_policy(256, true);
    policy.edit = Some(Box::new(
        |_: &SchedulingState, decision: Option<SchedulingDecision>| {
            let mut decision = decision?;
            decision.decode_requests.clear();
            Some(decision)
        },
    ));
    let mut rig = valved_rig_full(325, 16, policy);
    for id in 1..=2u64 {
        rig.submit(id, &prompt(id, 0, id, 1), 16);
    }
    for id in 100..=108u64 {
        rig.submit(id, &family_prompt(id, 0, id, 60 * PAGE), 64);
    }
    while (100..=108u64).any(|id| rig.sched.requests.generated_token_count(RequestId(id)) == 0) {
        valved_step(&mut rig).expect("the prompts prefill");
    }
    assert!(pressure(&rig, 0) > 90.0, "replica 0 is full");
    rig.submit(200, &replica0_prompt(15), 4);
    assert!(
        valved_step(&mut rig).is_none(),
        "the admission gate must hold new prefill"
    );
    // The policy hides the decoders, so they never finish and the rig cannot
    // drain; the pool invariants still hold.
    rig.check();
}

// ---------------------------------------------------------------------------
// The relief valve and tier lookups together
// ---------------------------------------------------------------------------

/// A request cordoned on its unanswered lookup is kept out of the policy's
/// candidates and holds nobody: a follower whose lookup answers starts its
/// load at once, while the head keeps waiting on its own answer.
#[test]
fn a_ready_follower_is_admitted_while_the_head_waits_on_its_lookup() {
    let (mut rig, tier, p) = tiered_rig_held(60);
    for id in 2..=3u64 {
        rig.submit(id, &p, 2);
    }
    // Both lookups start; neither has answered, so nobody is admitted.
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(*tier.store().prefetched.lock().unwrap(), [2, 3]);
    assert!(
        rig.seated().is_empty(),
        "the head's lookup has not answered"
    );
    // The follower's lookup answers: it is seated and its load starts on the
    // next pass, ahead of the head still waiting on its answer.
    tier.store().answer(3);
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(
        rig.seated(),
        [3],
        "the ready follower is not held behind the head's unanswered lookup"
    );
    assert_eq!(
        tier.store().pending_ids(),
        [2],
        "the head's lookup is still out"
    );
    // The head's lookup answers too and it admits behind the follower.
    tier.store().answer(2);
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(rig.seated(), [2, 3]);
    tier.store().complete_loads(true);
    rig.drain(50);
    rig.assert_all_correct();
}

/// A queued request that is cancelled drops its lookup at once, aborting it;
/// the requests behind it were asked at enqueue and admit on their own
/// answers.
#[test]
fn a_cancelled_queued_request_drops_its_lookup() {
    let (mut rig, tier, p) = tiered_rig_held(60);
    for id in 2..=4u64 {
        rig.submit(id, &p, 2);
    }
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(*tier.store().prefetched.lock().unwrap(), [2, 3, 4]);
    // Cancel two, as a client would. A cancelled request never finishes, so
    // it leaves the rig's ledger too.
    for id in 2..=3u64 {
        rig.sched.request_manager().enqueue_cancel(RequestId(id));
        rig.max_new.remove(&id);
    }
    rig.sched.process_cancellations();
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(
        tier.store().pending_ids(),
        [4],
        "the cancels' lookups are dropped"
    );
    tier.store().answer(4);
    assert!(rig.sched.construct_batch().is_none());
    assert_eq!(rig.seated(), [4]);
    assert_eq!(*tier.store().prefetched.lock().unwrap(), [2, 3, 4]);
    tier.store().complete_loads(true);
    rig.drain(50);
    rig.assert_all_correct();
}

/// The valve applies at DP=1 too: a
/// one-replica engine past the threshold holds a new prompt's prefill the
/// same way, and the step drop (not just the claim gate) fires there.
#[test]
fn the_valve_holds_new_prefill_on_a_one_replica_engine() {
    // A DP1 mixed-verify rig on a 290-page pool, valve at 90.
    let ts = TestSpec::new().full("kv", 1).max_seq_len(2048).max_batch(8);
    let spec = ts.spec();
    let kv = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(290)));
    let config = SchedulerConfig {
        data_parallel_degree: 2,
        ..config(8, 2048)
    };
    let sched = spec_sched(
        config,
        kv.clone(),
        Some(mixed_verify_policy(256, true)),
        Some(3),
        true,
    );
    let mut rig = Rig {
        sched,
        kv: kv.clone(),
        rt: RefCell::new(fake_rt(&kv)),
        replicas: 1,
        seat_cap: 8,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: Some(3),
    };
    for id in 1..=2u64 {
        rig.submit(id, &prompt(id, 0, id, 1), 16);
    }
    for id in 100..=104u64 {
        rig.submit(id, &family_prompt(id, 0, id, FILL_PAGES * PAGE), 960);
    }
    while (100..=104u64).any(|id| rig.sched.requests.generated_token_count(RequestId(id)) == 0) {
        valved_step(&mut rig).expect("the prompts prefill");
    }
    while pressure(&rig, 0) <= 90.0 {
        valved_step(&mut rig).expect("the prompts decode the pool full");
    }
    assert!(pressure(&rig, 0) > 90.0, "the pool sits past the threshold");
    let before = rig.sched.pair_stats.relief_valve;
    rig.submit(200, &family_prompt(200, 0, 200, 15 * PAGE), 4);
    for _ in 0..10 {
        let batch = valved_step(&mut rig).expect("the decoders keep their steps");
        assert!(
            !batch.sequences.iter().any(|s| s.id.0 == 200),
            "the valve holds the new prefill on one replica too"
        );
    }
    assert!(
        rig.sched.pair_stats.relief_valve > before,
        "the step drop fires at DP=1"
    );
    assert_eq!(
        rig.sched.requests.generated_token_count(RequestId(200)),
        0,
        "the new prefill never ran while the pool sat past the threshold"
    );
    valved_drain(&mut rig, 500);
    rig.assert_all_correct();
}

/// The step drop is the valve's own layer, not just the admission gate in
/// front of it: it counts the steps it dropped a new prefill row from, so
/// removing it fails here even though the gate would hold the same rows.
#[test]
fn the_step_drop_itself_drops_and_counts_new_prefill() {
    let mut rig = pressurized_rig();
    assert!(
        pressure(&rig, 0) > 90.0,
        "replica 0 sits past the threshold"
    );
    let before = rig.sched.pair_stats.relief_valve;
    rig.submit(200, &replica0_prompt(15), 4);
    for _ in 0..10 {
        let batch = valved_step(&mut rig).expect("the decoders keep their steps");
        assert!(
            !batch.sequences.iter().any(|s| s.id.0 == 200),
            "the new prefill was dropped from the step"
        );
    }
    assert!(
        rig.sched.pair_stats.relief_valve > before,
        "the step drop fired on its own, not just the admission gate"
    );
    assert_eq!(
        rig.sched.requests.generated_token_count(RequestId(200)),
        0,
        "the new prefill never ran while the replica sat past the threshold"
    );
    valved_drain(&mut rig, 500);
    rig.assert_all_correct();
}

/// A [`LeafStore`] whose prefetched lookups answer only once a gate is set,
/// as dKV's connector store does while its round is out, and which counts
/// the lookup rounds it was asked.
struct HeldConnectorStore {
    gate: Arc<AtomicBool>,
    /// Lookup rounds started, by the page keys each asked.
    rounds: Arc<Mutex<Vec<Vec<u64>>>>,
}

impl LeafStore for HeldConnectorStore {
    fn lookup_leaves(
        &self,
        _replica: u32,
        asks: &[LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| Some(vec![false; ask.hashes.len()]))
            .collect()
    }

    fn post_load_leaves(
        &self,
        _replica: u32,
        loads: &[engine_kv::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        loads
            .iter()
            .map(|_| {
                Err(PostFailure {
                    reason: "loads unused".to_owned(),
                    posted: 0,
                    in_flight: None,
                })
            })
            .collect()
    }

    fn prefetch_leaves(
        &self,
        _replica: u32,
        asks: &[LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Box<dyn PendingLookup> {
        self.rounds
            .lock()
            .unwrap()
            .push(asks.iter().flat_map(|a| a.hashes.iter().copied()).collect());
        Box::new(HeldConnectorLookup {
            gate: Arc::clone(&self.gate),
            masks: asks
                .iter()
                .map(|a| Some(vec![false; a.hashes.len()]))
                .collect(),
        })
    }

    fn post_save(
        &self,
        _replica: u32,
        _leaf: PoolLeaf,
        _hashes: &[u64],
        _src: &[u32],
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        Err(PostFailure {
            reason: "saves unused".to_owned(),
            posted: 0,
            in_flight: None,
        })
    }
}

/// [`HeldConnectorStore`]'s answer, released by its gate.
struct HeldConnectorLookup {
    gate: Arc<AtomicBool>,
    masks: Vec<Option<Vec<bool>>>,
}

impl PendingLookup for HeldConnectorLookup {
    fn ready(&self) -> bool {
        self.gate.load(Ordering::Relaxed)
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        while !self.gate.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.masks
    }
}

#[test]
fn tier_lookups_given_up_is_exported_through_manager_stats() {
    let opts = RigOpts::new(4, 128, 60);
    let mut rig = opts.build();
    let store = HeldConnectorStore {
        gate: Arc::new(AtomicBool::new(false)),
        rounds: Arc::new(Mutex::new(Vec::new())),
    };
    let epoch = Instant::now();
    let offset = Arc::new(AtomicU64::new(0));
    let clock = Arc::clone(&offset);
    rig.kv
        .attach_tier(Arc::new(LeafTier::new(store, vec![true]).with_clock(
            Box::new(move || epoch + Duration::from_secs(clock.load(Ordering::Relaxed))),
        )));
    assert_eq!(rig.kv.stats().tier_lookups_given_up, 0);
    rig.submit(1, &prompt(11, 4, 1, 4), 2);
    let _ = rig.sched.construct_batch();
    // Past the 5 s freshness window, the unanswered lookup is given up on.
    offset.store(6, Ordering::Relaxed);
    assert!(rig.sched.construct_batch().is_some());
    assert!(rig.kv.stats().tier_lookups_given_up >= 1);
}

/// The valve and a real [`engine_kv::LeafTier`] together, on a DP2
/// mixed-verify rig: a valved replica holds the new prompt's admission, its
/// lookup asked once whatever the valve does; once the pressure passes, the
/// admission waits on the unanswered lookup and proceeds once the store's
/// round answers — the readiness poll of a real pending lookup, not a test
/// tier's hand-turned answer.
#[test]
fn the_valve_and_a_pending_lookup_compose_over_a_real_leaf_tier() {
    // The store's rounds answer while the rig pressurizes; the gate closes
    // before the prompt under test is submitted, so its lookup — the only
    // one the valve lets start — hangs unanswered until the test opens it.
    let gate = Arc::new(AtomicBool::new(true));
    let rounds = Arc::new(Mutex::new(Vec::new()));
    let store = HeldConnectorStore {
        gate: Arc::clone(&gate),
        rounds: Arc::clone(&rounds),
    };
    let asked_rounds = || rounds.lock().unwrap().len();
    let ts = TestSpec::new().full("kv", 1).max_seq_len(2048).max_batch(8);
    let mut spec = ts.spec();
    spec.dp_degree = 2;
    let kv = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(290)));
    // A frozen tier clock: the lookup's deadline never passes, however long
    // the replica takes to drain on a slow host.
    let epoch = Instant::now();
    kv.attach_tier(Arc::new(
        LeafTier::new(store, vec![true]).with_clock(Box::new(move || epoch)),
    ));
    let config = SchedulerConfig {
        data_parallel_degree: 2,
        ..config(8, 2048)
    };
    let sched = spec_sched(
        config,
        kv.clone(),
        Some(mixed_verify_policy(256, true)),
        Some(3),
        true,
    );
    let mut rig = Rig {
        sched,
        kv: kv.clone(),
        rt: RefCell::new(fake_rt(&kv)),
        replicas: 2,
        seat_cap: 16,
        max_new: HashMap::new(),
        streams: HashMap::new(),
        collected: RefCell::default(),
        spec_k: Some(3),
    };
    // Pressurize replica 0 as the valve tests do: three fill prompts decode
    // it past the threshold while replica 1 stays empty.
    for id in 1..=2u64 {
        rig.submit(id, &prompt(id, 0, id, 1), 16);
    }
    for id in 100..=104u64 {
        rig.submit(id, &family_prompt(id, 0, id, FILL_PAGES * PAGE), 960);
    }
    while (100..=104u64).any(|id| rig.sched.requests.generated_token_count(RequestId(id)) == 0) {
        valved_step(&mut rig).expect("the prompts prefill");
    }
    while pressure(&rig, 0) <= 90.0 {
        valved_step(&mut rig).expect("the prompts decode the replica full");
    }
    gate.store(false, Ordering::Release);
    let asked = asked_rounds();
    rig.submit(200, &replica0_prompt(15), 4);
    for _ in 0..10 {
        let batch = valved_step(&mut rig).expect("the decoders keep their steps");
        assert!(
            !batch.sequences.iter().any(|s| s.id.0 == 200),
            "the valve holds the new prompt's admission"
        );
    }
    assert!(
        asked_rounds() <= asked + 1,
        "the valved prompt's lookup is asked at most once"
    );
    assert_eq!(
        rig.sched.requests.generated_token_count(RequestId(200)),
        0,
        "the new prompt never ran while the replica sat past the threshold"
    );
    // The decoders finish, the pressure passes and the valve lifts: the
    // prompt's lookup, over the real leaf tier, hangs on the closed gate.
    let mut lifted = false;
    for _ in 0..2_000 {
        valved_step(&mut rig);
        if pressure(&rig, 0) <= 90.0 && asked_rounds() > asked {
            lifted = true;
            break;
        }
    }
    assert!(lifted, "the valve lifts with the lookup asked");
    assert!(
        !rig.sched.kv_seated_oldest_first().contains(&RequestId(200)),
        "the admission waits on the unanswered lookup"
    );
    // The store's round answers: the readiness poll opens the cordon and the
    // admission proceeds without anyone having read the answer first.
    gate.store(true, Ordering::Release);
    let mut seated = false;
    for _ in 0..50 {
        valved_step(&mut rig);
        if rig.sched.kv_seated_oldest_first().contains(&RequestId(200)) {
            seated = true;
            break;
        }
    }
    assert!(seated, "the admission proceeds once the store answers");
    assert_eq!(asked_rounds(), asked + 1, "the lookup was asked once");
    valved_drain(&mut rig, 500);
    rig.assert_all_correct();
}

// ---------------------------------------------------------------------------
// The queued requests' records
// ---------------------------------------------------------------------------

/// A construction over an unchanged index walks no queued record again,
/// whatever the queue length: the snapshot's cost tracks index changes, not
/// the queue. The first construction seats the one request the seat cap
/// allows and every later one is refused seats, so nothing moves.
#[test]
fn a_second_construct_with_an_unchanged_index_recomputes_no_entry() {
    for n in [8usize, 64, 256] {
        let mut rig = RigOpts::new(1, 4 * 16, 4096).build();
        for i in 1..=n {
            rig.submit(i as u64, &prompt(i as u64, 2, i as u64, 3), 1);
        }
        let _ = rig.sched.construct_batch();
        rig.check();
        let first = rig.kv.queued_hit_stats();
        let _ = rig.sched.construct_batch();
        rig.check();
        let second = rig.kv.queued_hit_stats();
        // Every queued prompt was served cached on the second construction:
        // one local query each, nothing recomputed.
        assert_eq!(
            second.recomputes, first.recomputes,
            "{n} queued prompts: an unchanged index recomputed an entry"
        );
        assert_eq!(
            second.hits - first.hits,
            (n - 1) as u64,
            "{n} queued prompts: the second construct served every queued prompt cached"
        );
        let before = second;
        let _ = rig.sched.construct_batch();
        rig.check();
        let after = rig.kv.queued_hit_stats();
        assert_eq!(
            after.recomputes, before.recomputes,
            "{n} queued prompts: an unchanged index recomputed an entry"
        );
        assert_eq!(after.hits - before.hits, (n - 1) as u64);
        assert_eq!(after.invalidations, before.invalidations);
    }
}

/// Each construction looks every priced request up in exactly one prefix
/// refresh, however many requests DP placement and the stage pass price.
#[test]
fn each_construct_runs_one_prefix_refresh() {
    let mut opts = RigOpts::new(1, 4 * 16, 4096);
    opts.dp = 2;
    let mut rig = opts.build();
    for i in 1..=32u64 {
        rig.submit(i, &prompt(i, 2, i, 3), 1);
    }
    for _ in 0..4 {
        let before = rig.kv.prefix_refreshes();
        let _ = rig.sched.construct_batch();
        rig.check();
        assert_eq!(rig.kv.prefix_refreshes(), before + 1);
    }
}

/// The tier is asked once per queued record, and never without a tier: a
/// record with nothing to ask is not left pending, so a queued request costs
/// no lock past the step's one refresh.
#[test]
fn each_queued_record_asks_the_tier_once_and_never_without_one() {
    let queue = |rig: &mut Rig| {
        for i in 1..=8u64 {
            rig.submit(i, &prompt(i, 2, i, 3), 1);
        }
    };
    let mut bare = RigOpts::new(1, 4 * 16, 4096).build();
    queue(&mut bare);
    for _ in 0..4 {
        let _ = bare.sched.construct_batch();
        bare.check();
    }
    assert_eq!(bare.kv.tier_asks(), 0, "no tier, no asks");

    let mut tiered = RigOpts::new(1, 4 * 16, 4096).build();
    let tier = test_tier();
    tier.store().auto_answer.store(true, Ordering::Relaxed);
    tiered.kv.attach_tier(tier);
    queue(&mut tiered);
    for _ in 0..4 {
        let _ = tiered.sched.construct_batch();
        tiered.check();
    }
    assert_eq!(
        tiered.kv.tier_asks(),
        8,
        "each queued request is asked once across steps"
    );
}

/// One seeded run of the randomized DP workload (a tight pool, evictions,
/// preemptions and peer copies): the queued records' counters and the
/// pages copied across replicas.
fn dp_workload(seed: u64) -> (QueuedHitStats, u64) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut opts = RigOpts::new(5, 96, 12);
    opts.dp = 2;
    let mut rig = opts.build();
    rig.sched.unified.stuck_wait = Duration::ZERO;
    let mut next = 1u64;
    let mut idle = 0;
    for tick in 0..6_000 {
        while next <= 24 && rng.below(3) == 0 {
            let pages = 1 + rng.below(4) as usize;
            let family = rng.below(4);
            let p = prompt(family, 1 + rng.below(2) as usize, next, pages.max(2));
            rig.submit(next, &p, 1 + rng.below(24) as usize);
            next += 1;
        }
        if rig.step().is_some() {
            idle = 0;
        } else {
            idle += 1;
            if next > 24 && !rig.sched.has_work() {
                break;
            }
            assert!(
                idle < 200,
                "seed {seed}: stalled with work at tick {tick}; seated {:?}",
                rig.seated()
            );
        }
    }
    assert!(
        next > 24,
        "seed {seed}: the workload never finished arriving"
    );
    rig.assert_all_correct();
    let copied = rig.kv.stats().cross_replica_pages_copied;
    (rig.kv.queued_hit_stats(), copied)
}

/// A randomized DP run with a tight pool (evictions and preemptions) and
/// peer copies, with the queued records wired into every step: each cached
/// hit equals its walk (the refresh asserts it in debug builds), the peer
/// copies really ran, and the outputs stay the un-preempted ones. The tier's
/// answered run is exercised beside this by the tier tests, which read the
/// same views.
#[test]
fn a_dp_workload_with_evictions_and_peer_copies_serves_fresh_hits() {
    let mut invalidations = 0;
    for seed in seeds() {
        let (stats, copied) = dp_workload(seed);
        invalidations += stats.invalidations;
        assert!(stats.hits > 0, "seed {seed}");
        assert!(copied > 0, "seed {seed}: no peer copy ever ran");
    }
    // A record's hit is dirtied only while the request waits in the queue,
    // so a seed whose queue drains between churns dirties none; across the
    // seeds the tight pool does.
    assert!(
        invalidations > 0,
        "the tight pool never churned a queued hit"
    );
}

/// The queued records' counters are a function of the workload alone:
/// the same seed run twice reports the same stats, so an invalidation
/// count is comparable against a fixed expectation.
#[test]
fn the_queued_hit_stats_of_a_seed_are_deterministic() {
    for seed in seeds() {
        let (first, _) = dp_workload(seed);
        let (second, _) = dp_workload(seed);
        assert_eq!(first, second, "seed {seed}");
    }
}

/// A `Bypass` prompt has no prefix record, so it is sized from nothing even
/// when its text matches a resident prefix: its first chunk computes a full
/// budget from token 0. A shared follow-up with the same text plans past its
/// four-page hit.
#[test]
fn a_bypass_prompt_is_sized_from_nothing_over_a_resident_prefix() {
    let mut opts = RigOpts::new(4, 256, 40);
    opts.budget = 3 * PAGE;
    let mut rig = opts.build();
    rig.submit(1, &prompt(5, 4, 1, 4), 1);
    rig.drain(50);
    let followup = prompt(5, 4, 2, 6);
    assert_eq!(rig.kv.resident_prefix_pages(0, &followup, &[]), 4);

    rig.submit_edited(2, &followup, 1, |r| {
        r.prefix_cache_policy = PrefixCachePolicy::Bypass;
    });
    let seq = rig
        .step()
        .and_then(|b| b.sequences.into_iter().find(|s| s.id.0 == 2))
        .expect("the bypass prompt's first chunk");
    assert_eq!(seq.cached_token_count, 0, "a bypass prompt reuses nothing");
    assert_eq!(
        seq.active_tokens.len(),
        3 * PAGE,
        "sized from no hit, the chunk fills the budget"
    );
    rig.drain(100);

    rig.submit(3, &followup, 1);
    let seq = rig
        .step()
        .and_then(|b| b.sequences.into_iter().find(|s| s.id.0 == 3))
        .expect("the shared follow-up's first chunk");
    assert_eq!(seq.cached_token_count, 4 * PAGE);
    assert_eq!(seq.active_tokens.len(), 2 * PAGE);
    rig.assert_all_correct();
}

#[test]
fn a_binomial_watermark_row_rebuilds_its_hashes_after_preemption() {
    let dims = binomial::Dims {
        window: 2,
        capacity: 16,
    };
    let words = [7, 1, 1, 0, 0x104, 2, u64::MAX, u64::MAX];
    let session = WatermarkSession::Binomial(binomial::Config::new(dims).session(words));
    let mut rig = RigOpts::new(4, 128, 40).build();
    let tokens = prompt(21, 0, 1, 3);
    let sampling = engine_core::SamplerConfig {
        temperature: 1.0,
        top_k: 8,
        ..Default::default()
    };
    rig.submit_edited(1, &tokens, 8, |req| {
        req.sampling = sampling.clone();
        req.watermark = Some(session.clone());
    });
    let start = |generated: &[i64]| {
        session.start(&Request {
            prompt_tokens: tokens.iter().map(|&t| i64::from(t)).collect(),
            generated_tokens: generated.iter().copied().collect(),
            sampling: sampling.clone(),
            ..Request::default()
        })
    };
    let first = rig.sched.construct_batch().expect("prefill");
    assert_eq!(
        first.sequences[0].initial_state.as_deref(),
        Some(&start(&[])[..]),
        "the first sample seeds the row"
    );
    rig.retire(first);
    for _ in 0..2 {
        let step = rig.sched.construct_batch().expect("decode");
        assert_eq!(
            step.sequences[0].initial_state, None,
            "a decode step keeps the row"
        );
        rig.retire(step);
    }
    rig.sched.preempt_for_test(RequestId(1));
    let replay = rig.sched.construct_batch().expect("replay");
    let restored = start(&[sampled(1, 0), sampled(1, 1), sampled(1, 2)]);
    assert!(restored.len() > 1, "the generated contexts have an index");
    assert_eq!(
        replay.sequences[0].initial_state.as_deref(),
        Some(&restored[..])
    );
    rig.retire(replay);
    rig.drain(100);
    rig.assert_all_correct();
}
