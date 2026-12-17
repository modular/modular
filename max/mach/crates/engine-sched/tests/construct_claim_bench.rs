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
//! Microbenchmark: the host cost of `construct_batch`, split into its `claim`
//! and `kv_poll` details, at the M3.1-Flash `DSpark` EP8/DP2 serving shape:
//! `modular/MiniMax-M3.1-preview-ep8-dp8`'s groups and its drafter's at DP2
//! (page 128, NVFP4 KV, K = 7), the long-chat multi-turn load at a client concurrency
//! of 32, 48 or 64, built by the real scheduler over the unified KV pool.
//!
//! The load is closed-loop, as the serving client is. There are twice as many
//! chat sessions as outstanding requests, so a session sits idle for about
//! `rows` turns between its own: the pool is sized so a returning session's
//! history has been evicted by then and its prefix comes back from the tier. A
//! fake tier stands in for dKV: it keeps every saved page, answers lookups from
//! them, and lands a posted load after [`LOAD_POLLS`] polls. That is the path
//! production spends its host time on at this concurrency: `claim` admits a
//! returning session through the tier lookup and plans its load, and `kv_poll`
//! publishes the pages of a landed load.
//!
//! Each arm prints, over the timed steps:
//!
//! - `construct_batch` per step, for decode-only steps and steps with a prefill
//!   row, with its mean, median and p99.
//! - The mean and p99 of the `sched.construct.claim` and
//!   `sched.construct.kv_poll` details per step, and their share of
//!   `construct_batch`.
//! - The load's shape: the share of prompt tokens hit locally and from the
//!   tier, the loads posted per turn and the pages per load. A run that stops
//!   loading from the tier reads zero here, so a `kv_poll` that fell is visible
//!   as a bench that stopped exercising it rather than as a win.
//!
//! The `_no_tier` arm runs the same load with no tier attached, so evicted
//! histories recompute. It is the control that separates the tier's cost from
//! the pool's.
//!
//! The `_slow_store` arm runs the same load through the real per-leaf tier
//! ([`LeafTier`]) over a store that waits [`LOOKUP_DELAY`] per leaf lookup and
//! [`POST_DELAY`] per leaf load post, as the dKV store measured at c48 on
//! M3.1-Flash `DSpark` EP8/DP2. It shows what the store's waits cost `claim`,
//! which the instant fake tier hides. Like the dKV store, it asks a request's
//! leaves at once, so a request waits one leaf's lookup delay, and posts them
//! off the engine thread, so `claim` never waits on [`POST_DELAY`]. The delays
//! are a model of dKV, not dKV.
//!
//! Host time only: the fake bridge executes nothing, so a step's cost is what
//! the scheduler spends before and after the device step it would launch. It
//! omits the dKV connector's own thread, the grammar mask walk and the
//! orchestrator, so read ratios between arms and between refs, not absolutes.
//!
//! Run with: `cargo test --release -p engine-sched --test construct_claim_bench
//!           -- --ignored --nocapture --exact <arm>`
//!
//! One arm per process: the first touches of a large pool and of the sessions'
//! histories fault pages, and an earlier arm's heap moves a later one.
//!
//! Marked `#[ignore]` so it doesn't run in normal CI. About 20 s wall time per
//! arm.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::{
    collections::{HashSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, Config, PageKey, SampledToken, SpecAlgorithm, SpecDecodeConfig,
    model_registry,
    phase::{Phase, snapshot},
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    request::{Request, RequestId},
};
use engine_kv::{
    HandleState, LeafLookup, LeafPost, LeafStore, LeafTier, PostFailure, StoreHandle, TierBackend,
    TierCompletion, UnifiedKvCache,
    derive::{DeriveInput, derive},
    pool::{
        LeafId as PoolLeaf, LeafKind, LoadPlan, SaveItem, TierPresence, TierQuery,
        testing::gen_tokens,
    },
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler};
use smallvec::SmallVec;

const M31: &str = "modular/MiniMax-M3.1-preview-ep8-dp8";
const K: usize = 7;
const MAX_SEQ: usize = 1 << 20;
/// `--max-batch-size 128`: 64 rows per replica.
const MAX_BATCH: usize = 128;
/// `--max-batch-input-tokens 16384`.
const PREFILL_BUDGET: usize = 16_384;
/// A session's first history, spread over this range. Long-chat prompts average
/// about 150K tokens once a conversation is a few turns in.
const FIRST_HISTORY: std::ops::Range<usize> = 90_000..190_000;
/// New user tokens per turn: what a request adds past the last one's answer, and
/// so what a 96%-cached prompt prefills.
const TURN_USER: usize = 5_000;
/// A turn's output length, spread over this range (mean about 500).
const ANSWER: std::ops::Range<usize> = 250..750;
/// A session restarts from a fresh history once its prompt passes this.
const HISTORY_CAP: usize = 280_000;
/// Polls a posted load takes to land: a few milliseconds of NIXL at a decode
/// step each.
const LOAD_POLLS: u32 = 2;
/// The pool holds this many times the running rows' contexts, so the rest of the
/// cache keeps the most recent histories and evicts the older ones.
const POOL_HEADROOM: f64 = 1.6;
const TIMED_STEPS: usize = 4_000;
/// The slow store's wait per leaf lookup and per leaf load post: the dKV
/// store's mean per call at c48 on M3.1-Flash `DSpark` EP8/DP2.
const LOOKUP_DELAY: Duration = Duration::from_micros(1_800);
const POST_DELAY: Duration = Duration::from_micros(6_500);

/// What stands in for dKV.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tier {
    /// No tier: an evicted history recomputes.
    Off,
    /// [`BenchTier`], which never waits.
    Instant,
    /// [`LeafTier`] over [`SlowStore`].
    Slow,
}

struct Arm {
    /// The client's concurrency: outstanding requests.
    rows: usize,
    tier: Tier,
}

/// Loads and pages a stand-in tier posted, and pages it holds, for the
/// report's load shape.
#[derive(Default)]
struct TierCounts {
    loads_posted: AtomicU64,
    pages_posted: AtomicU64,
    saved: AtomicU64,
}

/// A dKV stand-in: keeps every page it is asked to save and lands every load
/// posted after [`LOAD_POLLS`] polls.
#[derive(Default)]
struct BenchTier {
    store: Mutex<HashSet<(PoolLeaf, PageKey)>>,
    /// `(replica, plan, polls left)` of each posted load.
    loads: Mutex<Vec<(u32, LoadPlan, u32)>>,
    done: Mutex<Vec<TierCompletion>>,
    counts: Arc<TierCounts>,
}

impl TierBackend for BenchTier {
    fn lookup(&self, _replica: u32, q: &TierQuery) -> TierPresence {
        let store = self.store.lock().unwrap();
        let mut out = TierPresence::default();
        for ask in &q.asks {
            for p in &ask.pages {
                if q.keys
                    .get(*p as usize)
                    .is_some_and(|k| store.contains(&(ask.leaf, *k)))
                {
                    out.set(ask.leaf, *p);
                }
            }
        }
        out
    }

    fn start_load(&self, replica: u32, plan: &LoadPlan) {
        self.counts.loads_posted.fetch_add(1, Ordering::Relaxed);
        self.counts
            .pages_posted
            .fetch_add(plan.items.len() as u64, Ordering::Relaxed);
        self.loads
            .lock()
            .unwrap()
            .push((replica, plan.clone(), LOAD_POLLS));
    }

    fn start_save(&self, replica: u32, item: &SaveItem) {
        if self.store.lock().unwrap().insert((item.leaf, item.key)) {
            self.counts.saved.fetch_add(1, Ordering::Relaxed);
        }
        self.done.lock().unwrap().push(TierCompletion::Save {
            replica,
            id: item.id,
            ok: true,
        });
    }

    fn poll(&self) -> Vec<TierCompletion> {
        let mut done = self.done.lock().unwrap();
        let mut loads = self.loads.lock().unwrap();
        for (replica, plan, left) in loads.iter_mut() {
            *left = left.saturating_sub(1);
            if *left == 0 {
                done.push(TierCompletion::Load {
                    replica: *replica,
                    id: plan.id,
                    ok: true,
                    landed: Vec::new(),
                    remote: Vec::new(),
                });
            }
        }
        loads.retain(|(_, _, left)| *left > 0);
        std::mem::take(&mut *done)
    }
}

/// A transfer that lands after [`LOAD_POLLS`] polls.
struct PolledHandle(AtomicU32);

impl StoreHandle for PolledHandle {
    fn poll(&mut self) -> HandleState {
        let left = self.0.get_mut();
        *left = left.saturating_sub(1);
        if *left == 0 {
            HandleState::Landed
        } else {
            HandleState::Pending
        }
    }
}

/// A [`LeafStore`] that keeps every page saved to it and waits
/// [`LOOKUP_DELAY`] per leaf lookup and [`POST_DELAY`] per leaf load post.
#[derive(Default)]
struct SlowStore {
    pages: Mutex<HashSet<(u16, u64)>>,
    counts: Arc<TierCounts>,
}

impl SlowStore {
    fn present(&self, leaf: PoolLeaf, hashes: &[u64]) -> Vec<bool> {
        let pages = self.pages.lock().unwrap();
        hashes
            .iter()
            .map(|h| pages.contains(&(leaf.0, *h)))
            .collect()
    }

    fn posted(&self, hashes: &[u64]) -> Box<dyn StoreHandle> {
        self.counts
            .pages_posted
            .fetch_add(hashes.len() as u64, Ordering::Relaxed);
        Box::new(PolledHandle(AtomicU32::new(LOAD_POLLS)))
    }
}

impl LeafStore for SlowStore {
    fn lookup(&self, _replica: u32, leaf: PoolLeaf, hashes: &[u64]) -> Option<Vec<bool>> {
        std::thread::sleep(LOOKUP_DELAY);
        Some(self.present(leaf, hashes))
    }

    /// The dKV store asks a request's leaves at once, so the request waits
    /// one leaf's lookup.
    fn lookup_leaves(
        &self,
        _replica: u32,
        asks: &[LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        std::thread::sleep(LOOKUP_DELAY);
        asks.iter()
            .map(|ask| Some(self.present(ask.leaf, ask.hashes)))
            .collect()
    }

    fn post_load(
        &self,
        _replica: u32,
        _leaf: PoolLeaf,
        hashes: &[u64],
        _dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        std::thread::sleep(POST_DELAY);
        Ok(self.posted(hashes))
    }

    /// The dKV store posts a request's leaves on a task of its own and
    /// returns at once, so the engine thread does not wait on the post.
    fn post_load_leaves(
        &self,
        _replica: u32,
        loads: &[LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        loads
            .iter()
            .map(|load| Ok(self.posted(load.hashes)))
            .collect()
    }

    fn post_save(
        &self,
        _replica: u32,
        leaf: PoolLeaf,
        hashes: &[u64],
        _src: &[u32],
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        let mut pages = self.pages.lock().unwrap();
        for h in hashes {
            if pages.insert((leaf.0, *h)) {
                self.counts.saved.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(Box::new(PolledHandle(AtomicU32::new(1))))
    }
}

/// [`LeafTier`] over a [`SlowStore`], counting each load once rather than once
/// per leaf.
struct SlowTier(LeafTier<SlowStore>);

impl TierBackend for SlowTier {
    fn lookup(&self, replica: u32, query: &TierQuery) -> TierPresence {
        self.0.lookup(replica, query)
    }

    fn start_load(&self, replica: u32, plan: &LoadPlan) {
        self.0
            .store()
            .counts
            .loads_posted
            .fetch_add(1, Ordering::Relaxed);
        self.0.start_load(replica, plan);
    }

    fn start_save(&self, replica: u32, item: &SaveItem) {
        self.0.start_save(replica, item);
    }

    fn flush_saves(&self, replica: u32) {
        self.0.flush_saves(replica);
    }

    fn poll(&self) -> Vec<TierCompletion> {
        self.0.poll()
    }
}

fn scheduler(arm: &Arm, counts: &Arc<TierCounts>) -> Scheduler {
    let mut model = model_registry::params_for_id(M31).expect("registered");
    model.data_parallel = 2;
    model
        .apply_kv_cache_format("float4_e2m1fn")
        .expect("an M3.1 KV format");
    model
        .kv_cache_configs
        .extend(model_registry::spec_draft_kv_groups(
            M31,
            SpecAlgorithm::Dspark,
        ));
    let replicas = model.data_parallel_degree();
    let config = Config {
        max_batch_size: MAX_BATCH,
        max_seq_len: MAX_SEQ,
        device_ordinals: (0..replicas).collect(),
        enable_prefix_caching: true,
        // Production holds a lone prefill up to 1.5 s.
        // The hold reads wall time and a bench step runs about 200 times
        // faster than a served one, so its ceiling is scaled by the same
        // factor.
        dp_prefill_max_hold_us: 10_000,
        spec: SpecDecodeConfig {
            enabled: true,
            k: K,
            algorithm: SpecAlgorithm::Dspark,
            ..SpecDecodeConfig::default()
        },
        ..Config::default()
    };
    let spec = derive(&DeriveInput::for_config(&config, &model))
        .expect("M3.1 derives")
        .spec;
    let page = u64::from(spec.page_size);
    let per_page: u64 = spec.leaves.iter().map(|l| l.data_bytes).sum();
    let mean_context = usize::midpoint(FIRST_HISTORY.start, FIRST_HISTORY.end) + TURN_USER * 3;
    let rows_pages =
        (arm.rows.div_ceil(replicas) * (mean_context + ANSWER.end)) as f64 / page as f64;
    let pages = ((rows_pages * POOL_HEADROOM) as u64).max(MAX_SEQ as u64 / page * 5 / 4);
    let cacheable: Vec<bool> = spec
        .leaves
        .iter()
        .map(|l| l.class.kind() != LeafKind::Scratch)
        .collect();
    let cache = UnifiedKvCache::for_test(spec, pages * per_page);
    match arm.tier {
        Tier::Off => {}
        Tier::Instant => cache.attach_tier(Arc::new(BenchTier {
            counts: Arc::clone(counts),
            ..BenchTier::default()
        })),
        Tier::Slow => cache.attach_tier(Arc::new(SlowTier(LeafTier::new(
            SlowStore {
                counts: Arc::clone(counts),
                ..SlowStore::default()
            },
            cacheable,
        )))),
    }
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: PREFILL_BUDGET,
        enable_chunked_prefill: true,
        ..DefaultSchedulingConfig::default()
    });
    Scheduler::new(config, &model, Arc::new(cache), Some(policy))
}

struct Session {
    history: Vec<i64>,
    turn: u64,
    stream: Arc<AsyncTokenStream>,
    id: RequestId,
    answer: Vec<i64>,
    out_len: usize,
}

struct Load {
    sched: Scheduler,
    sessions: Vec<Session>,
    /// Sessions with no request outstanding, oldest first.
    idle: VecDeque<usize>,
    by_id: std::collections::HashMap<RequestId, usize>,
    next_id: u64,
    finished: u64,
}

impl Load {
    fn new(arm: &Arm, counts: &Arc<TierCounts>) -> Self {
        let sessions_n = arm.rows * 2;
        let mut load = Self {
            sched: scheduler(arm, counts),
            sessions: Vec::new(),
            idle: VecDeque::new(),
            by_id: std::collections::HashMap::new(),
            next_id: 1,
            finished: 0,
        };
        let span = FIRST_HISTORY.end - FIRST_HISTORY.start;
        for s in 0..sessions_n {
            // Staggered lengths, so turns do not line up.
            let len = FIRST_HISTORY.start + (s * 7_919) % span;
            let history = gen_tokens(10_000 + s as u64, len)
                .into_iter()
                .map(i64::from)
                .collect();
            load.sessions.push(Session {
                history,
                turn: 0,
                stream: Arc::new(AsyncTokenStream::new(RequestId(0))),
                id: RequestId(0),
                answer: Vec::new(),
                out_len: 0,
            });
            if s < arm.rows {
                load.submit(s);
            } else {
                load.idle.push_back(s);
            }
        }
        load
    }

    fn submit(&mut self, s: usize) {
        let id = RequestId(self.next_id);
        self.next_id += 1;
        let stream = Arc::new(AsyncTokenStream::new(id));
        let sess = &mut self.sessions[s];
        sess.id = id;
        sess.stream = Arc::clone(&stream);
        sess.answer.clear();
        sess.out_len =
            ANSWER.start + (sess.turn as usize * 389 + s * 131) % (ANSWER.end - ANSWER.start);
        self.by_id.insert(id, s);
        self.sched.enqueue(Request {
            id,
            prompt_tokens: sess.history.clone().into(),
            max_new_tokens: sess.out_len,
            ignore_eos: true,
            eos_token_ids: SmallVec::new(),
            stream: Some(stream),
            ..Request::default()
        });
    }

    /// Collects tokens and, for each finished turn, extends that session's
    /// history and submits the longest-idle session's next turn.
    fn drain(&mut self) {
        let mut done = Vec::new();
        for (s, sess) in self.sessions.iter_mut().enumerate() {
            if self.by_id.contains_key(&sess.id) {
                sess.answer.extend(sess.stream.drain_all());
                if sess.stream.is_done() {
                    done.push(s);
                }
            }
        }
        for s in done {
            self.finished += 1;
            let sess = &mut self.sessions[s];
            self.by_id.remove(&sess.id);
            sess.turn += 1;
            let answer = std::mem::take(&mut sess.answer);
            sess.history.extend(answer);
            let user = gen_tokens(1_000_000 + s as u64 * 1_000 + sess.turn, TURN_USER);
            sess.history.extend(user.into_iter().map(i64::from));
            if sess.history.len() > HISTORY_CAP {
                sess.history =
                    gen_tokens(20_000 + s as u64 * 1_000 + sess.turn, FIRST_HISTORY.start)
                        .into_iter()
                        .map(i64::from)
                        .collect();
            }
            self.idle.push_back(s);
            let next = self.idle.pop_front().expect("a session is idle");
            self.submit(next);
        }
    }
}

/// Two to four committed tokens per verify row (M3.1's acceptance is about
/// 3.3 drafts), and K next-round drafts for every row.
fn execution(batch: ReadyBatch, step: usize) -> ExecutionResult {
    let rows = batch.batch_size();
    let sampled_tokens = batch
        .sequences
        .iter()
        .enumerate()
        .map(|(i, seq)| {
            let n = if seq.is_prefilling {
                1
            } else {
                3 + (i + step) % 3
            };
            (0..n)
                .map(|j| {
                    let t = 1_000 + (seq.id.0 * 977 + (seq.cached_token_count + j) as u64 * 131);
                    SampledToken::new((t % 40_000).cast_signed())
                })
                .collect()
        })
        .collect();
    ExecutionResult {
        batch,
        sampled_tokens,
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some((0..rows).map(|_| (10_i64..).take(K).collect()).collect()),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

/// Nanoseconds the scheduler recorded in `phase` so far.
fn phase_ns(phase: Phase) -> u64 {
    snapshot()
        .iter()
        .find(|a| a.phase == phase)
        .map_or(0, |a| a.total_ns)
}

#[derive(Default)]
struct Samples {
    construct: Vec<f64>,
    claim: Vec<f64>,
    kv_poll: Vec<f64>,
}

fn mean_us(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64 * 1e6
    }
}

/// The `q` quantile in microseconds.
fn quantile_us(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 * q) as usize).min(v.len() - 1)] * 1e6
}

fn line(name: &str, v: &mut [f64]) {
    println!(
        "    {name:<10} {:9.1} us/step (p50 {:9.1}, p99 {:9.1})",
        mean_us(v),
        quantile_us(v, 0.5),
        quantile_us(v, 0.99)
    );
}

/// Runs two turns of every session: each one's first turn prefills a cold
/// history, and the second is the first to find it in the tier. Returns the
/// number of steps run.
fn warm_up(load: &mut Load, rows: usize) -> usize {
    let warm_turns = (rows * 2 * 2) as u64;
    let (mut step, mut empties) = (0, 0_u64);
    while load.finished < warm_turns {
        if let Some(batch) = load.sched.construct_batch() {
            let result = execution(batch, step);
            load.sched.advance(&result);
            step += 1;
        } else {
            empties += 1;
            assert!(empties < 1_000_000, "the load wedged in warmup");
        }
        load.drain();
    }
    step
}

#[allow(clippy::too_many_lines)] // one arm, start to report
fn run(arm: &Arm) {
    let counts = Arc::new(TierCounts::default());
    let mut load = Load::new(arm, &counts);
    let mut step = warm_up(&mut load, arm.rows);

    let (mut dec, mut pre) = (Samples::default(), Samples::default());
    let mut none_ticks = 0_u64;
    let (mut decode_steps, mut prefill_steps) = (0_usize, 0_usize);
    let finished_before = load.finished;
    let (loads_before, pages_before) = (
        counts.loads_posted.load(Ordering::Relaxed),
        counts.pages_posted.load(Ordering::Relaxed),
    );
    let wall = Instant::now();
    let mut steps = 0;
    while steps < TIMED_STEPS {
        let (claim0, poll0) = (phase_ns(Phase::SchedClaim), phase_ns(Phase::SchedKvPoll));
        let t = Instant::now();
        let batch = load.sched.construct_batch();
        let construct = t.elapsed().as_secs_f64();
        let (claim1, poll1) = (phase_ns(Phase::SchedClaim), phase_ns(Phase::SchedKvPoll));
        let Some(batch) = batch else {
            none_ticks += 1;
            assert!(none_ticks < 1_000_000, "the load wedged");
            load.drain();
            continue;
        };
        let prefilling = batch.sequences.iter().any(|s| s.is_prefilling);
        if !prefilling {
            assert!(
                matches!(batch.spec_plan, SpecStepPlan::Verify { k } if k == K),
                "a decode-only step verifies K drafts"
            );
        }
        let s = if prefilling {
            prefill_steps += 1;
            &mut pre
        } else {
            decode_steps += 1;
            &mut dec
        };
        s.construct.push(construct);
        s.claim.push((claim1 - claim0) as f64 * 1e-9);
        s.kv_poll.push((poll1 - poll0) as f64 * 1e-9);
        let result = execution(batch, step);
        load.sched.advance(&result);
        step += 1;
        steps += 1;
        load.drain();
    }
    let wall = wall.elapsed().as_secs_f64();
    let turns = (load.finished - finished_before).max(1);

    let mut all = Samples::default();
    for s in [&dec, &pre] {
        all.construct.extend(&s.construct);
        all.claim.extend(&s.claim);
        all.kv_poll.extend(&s.kv_poll);
    }
    let (claim_mean, poll_mean, construct_mean) = (
        mean_us(&all.claim),
        mean_us(&all.kv_poll),
        mean_us(&all.construct),
    );
    println!(
        "{} outstanding rows, {} sessions, tier {}: {steps} steps in {wall:.1} s \
         ({decode_steps} decode-only, {prefill_steps} with a prefill row, {none_ticks} empty ticks), \
         {turns} turns",
        arm.rows,
        arm.rows * 2,
        match arm.tier {
            Tier::Off => "off",
            Tier::Instant => "instant",
            Tier::Slow => "slow store",
        },
    );
    println!("  construct_batch");
    line("all", &mut all.construct);
    line("decode-only", &mut dec.construct);
    line("w/ prefill", &mut pre.construct);
    println!(
        "  sched.construct.claim ({:.0}% of construct)",
        claim_mean / construct_mean * 100.0
    );
    line("all", &mut all.claim);
    line("decode-only", &mut dec.claim);
    line("w/ prefill", &mut pre.claim);
    println!(
        "  sched.construct.kv_poll ({:.0}% of construct)",
        poll_mean / construct_mean * 100.0
    );
    line("all", &mut all.kv_poll);
    line("decode-only", &mut dec.kv_poll);
    line("w/ prefill", &mut pre.kv_poll);
    // `MACH_CLAIM_PROBE=1` arms the claim probes: their totals over the whole
    // run, warm-up included, since the probes keep no baseline.
    for (probe, calls, ns) in engine_core::probe::totals() {
        if calls > 0 {
            println!(
                "    probe {:<28} {calls:8} calls, {:9.1} us/call, {:7.1} ms total",
                probe.name(),
                ns as f64 / calls as f64 / 1e3,
                ns as f64 / 1e6,
            );
        }
    }
    if arm.tier != Tier::Off {
        let loads = counts.loads_posted.load(Ordering::Relaxed) - loads_before;
        let pages = counts.pages_posted.load(Ordering::Relaxed) - pages_before;
        println!(
            "  tier loads: {:.2} per turn, {:.0} pages per load, {} pages saved",
            loads as f64 / turns as f64,
            pages as f64 / loads.max(1) as f64,
            counts.saved.load(Ordering::Relaxed),
        );
    }
}

/// The scheduler's construct path is deep; the engine loop runs on a 16 MiB
/// stack.
fn on_big_stack(arm: Arm) {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || run(&arm))
        .expect("spawn")
        .join()
        .expect("bench thread");
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_claim_at_c32() {
    on_big_stack(Arm {
        rows: 32,
        tier: Tier::Instant,
    });
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_claim_at_c48() {
    on_big_stack(Arm {
        rows: 48,
        tier: Tier::Instant,
    });
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_claim_at_c64() {
    on_big_stack(Arm {
        rows: 64,
        tier: Tier::Instant,
    });
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_claim_at_c48_no_tier() {
    on_big_stack(Arm {
        rows: 48,
        tier: Tier::Off,
    });
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_claim_at_c48_slow_store() {
    on_big_stack(Arm {
        rows: 48,
        tier: Tier::Slow,
    });
}
