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
//! Scheduling over the unified KV manager (design `docs/design/jenga_kv.md`
//! 3.13, 3.14 and 5.4).
//!
//! The scheduler takes its KV decisions from a [`UnifiedKvCache`], which replaced
//! the legacy `SchedulerKVCache`, state slot table and checkpoint table. The
//! pieces:
//!
//! * **Admission** is demand based: a request waits unless `can_satisfy` holds
//!   for its next chunk plus the decode reserve of every running row; the
//!   manager's own `admit` then claims the hit and the chunk atomically.
//! * **Growth** happens in the grow loop of `construct_batch`, rows in arrival
//!   order. A row that cannot grow triggers the livelock rule of 3.13: the
//!   victim is the youngest seated request other than the head, the head
//!   preempts itself only when it is alone (after waiting for pins and leases
//!   to drain), and a blocked head raises an admission barrier.
//! * **Commit** runs per row after the forward retires, **release** and
//!   **preempt** hand their lease to the overlap flush, and a launch that
//!   never ran rolls the stamped rows back (recompute).
//! * **Steps**: one [`engine_core::KvStepInputs`] per DP replica pool, attached
//!   to the batch after its rows are final.
//!
//! Nothing here reads the legacy backpressure, watermark, decode-reserve,
//! request-admission or checkpoint flags.

use std::{
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    BatchRow, BatchView, CommitPhase, DECODE_RESERVE_PAGES, ImportOp, ImportPlacement,
    ImportResult, KvAdmit, KvAdmitCtx, KvDemand, KvDemandQuery, KvEvents, KvGrowError, KvGrowReach,
    KvLease, KvRefusal, KvRelease, KvSpecWidth, LeafDeviceBinding, MediaHashSpan, PageKey,
    PrefillEntry, SchedulingState, StepPhase, StreamError, TransferPoll,
    disagg::{ImportOutcome, KvTransferError},
    phase,
    phase::Phase,
    ready_batch::{ReadyBatch, SequenceInfo, SpecStepPlan},
    request::{PrefixCachePolicy, Request, RequestId},
};
use engine_kv::UnifiedKvCache;
use engine_telemetry::metrics::{
    AdmissionHeldReason, KvHoldOutcome, KvPreemptReason, KvReleasePath, PrefixTierTokens,
    RecomputeWaitOutcome, record_disagg_import_refusal, record_extend_oom, record_kv_hold,
    record_kv_preemption_victims, record_kv_release, record_prefix_cache_admission,
};
use hashbrown::{HashMap, HashSet};
use smallvec::{SmallVec, smallvec};
use tracing::{debug, info, warn};

use super::{MAX_EXTEND_OOM_SELF_PREEMPTS, Scheduler, rewind_to_replay_floor};
use crate::{clock::Clock, request_manager::PreemptMode, requests::Requests};

/// How long a head that is alone and cannot grow waits for pins and leases to
/// drain before it preempts itself: the cordon deadline of a dKV load
/// (`LOAD_CORDON_DEADLINE`, design 3.13 rule 3).
pub(super) const STUCK_WAIT: Duration = Duration::from_secs(30);

/// Consecutive ticks that built no batch while requests wait and nothing is in
/// flight, before the scheduler logs a stall diagnostic (and again every as
/// many ticks after). The driver retries such a tick every 10 ms, so this is
/// about ten seconds of a wedged engine.
pub(super) const STALL_WARN_TICKS: u64 = 1_000;

/// One seated request: admitted, not yet released or preempted.
struct Seat {
    replica: u32,
    /// A request that opted out of the prefix cache: its chain is salted so it
    /// hits nothing, and nothing it computes is published.
    bypass: bool,
    /// Mirror of the request's `prompt + generated` tokens as `u32`, appended
    /// to as tokens commit, so a per-step `commit` never re-converts the
    /// prompt. Empty for a bypass request.
    tokens: Vec<u32>,
    /// A disagg import whose transfer has not been committed: it is in the
    /// import queue, not the active set, and runs no row. It is never a head
    /// or a victim.
    importing: bool,
    /// How far the request reaches before a grow would change anything, as
    /// of its last grow: a row whose step it covers skips the manager (the
    /// decode fast path). Reset whenever the pages change other than by grow.
    reach: KvGrowReach,
    /// The depth (computed tokens, capped at the token count) below which a
    /// commit would change nothing, as of the last commit: a retired row
    /// short of it skips the manager.
    commit_reach: u32,
}

/// The admission barrier of a blocked head (3.13 rule 2).
#[derive(Clone, Copy)]
struct Barrier {
    head: RequestId,
    /// Lifts once the head's cached tokens reach this: its failed chunk plus
    /// the next one (a decoding head: `DECODE_RESERVE_PAGES` pages).
    until_tokens: usize,
}

/// A step whose rows are stamped on the manager and whose forward has not yet
/// retired (it is, or is about to be, in flight).
struct Stamped {
    forward: u64,
    ids: SmallVec<[RequestId; 32]>,
    feed: StepFeed,
}

/// What a step in flight leaves the next construct under overlap
/// ([`Scheduler::step_feed`]); empty off it.
#[derive(Default)]
pub(super) struct StepFeed {
    /// The rows the next step may carry while this one is in flight: it
    /// feeds them their tokens on the device. After an async prefill, the
    /// rows whose prompt it finishes, which the next decode may seat
    /// ([`Scheduler::joining_prefill_view`]).
    pub(super) chains: HashSet<RequestId>,
    /// Registry boot only: the step runs inside its launch, so every row it
    /// carries waits for its commit.
    pub(super) unfed: bool,
    /// The step verifies drafts, or is a fed mixed context step that commits
    /// one token per decode row: a row it is certain to end sits out the
    /// next step ([`Scheduler::in_flight_step_ends`]).
    pub(super) ends_rows: bool,
    /// The step carries a row of a step in flight when it was built: a
    /// re-dispatched row or a requeued prompt chunk. Debug builds only, for
    /// the depth-1 tripwire.
    pub(super) redispatches: bool,
}

/// A Shared admission's prefix-cache hit, for `max.cache.hits`.
struct PrefixHit {
    /// Prompt tokens cached: as claimed, or as a failed load rolled them back.
    cached: usize,
    /// Prompt pages its tier load fills, ascending and distinct.
    tier_pages: Vec<u32>,
    /// Prompt tokens looked up.
    prompt_tokens: u64,
}

impl PrefixHit {
    /// Record the hit, unless an earlier admission of request `id` did: a
    /// request counts its prompt once, as on MAX. Returns whether it recorded.
    /// A tier page at or past the kept prefix served nothing.
    fn record_once(&self, requests: &mut Requests, id: RequestId, page: usize) -> bool {
        let first = requests
            .get_seated_or_queued_mut(id)
            .map(|r| !std::mem::replace(&mut r.prefix_metrics_emitted, true));
        debug_assert!(
            first.is_some(),
            "request {id:?} settling a prefix hit is live"
        );
        if first != Some(true) {
            return false;
        }
        let kept = self.cached / page;
        let tier_pages = self.tier_pages.partition_point(|&p| (p as usize) < kept);
        record_prefix_cache_admission(
            PrefixTierTokens::from_admission(self.cached, tier_pages, page),
            self.prompt_tokens,
        );
        true
    }
}

/// Scheduler state of the unified KV path.
pub(super) struct UnifiedKv {
    pub(super) kv: Arc<UnifiedKvCache>,
    pub(super) bindings: Vec<LeafDeviceBinding>,
    pub(super) replicas: usize,
    pub(super) page_size: usize,
    /// The decision clock: the arrival-order tiebreak for unknown ids reads
    /// it, so a virtual clock keeps head and victim selection on one
    /// timeline with the rest of the scheduler.
    clock: Arc<dyn Clock>,
    seats: HashMap<RequestId, Seat>,
    /// Arrival order of every request that was ever seated and still lives; a
    /// preempted request keeps its entry (3.13 "keeps its arrival order").
    arrivals: HashMap<RequestId, (Instant, u64)>,
    /// One barrier per DP replica pool.
    barriers: Vec<Option<Barrier>>,
    /// Seated requests whose tier or peer load has not landed: held out of
    /// batches. Each keeps its admission's prefix hit, recorded once the load
    /// settles. A request that leaves first is not counted; a preempted one is
    /// counted at its next admission.
    loading: HashMap<RequestId, Option<PrefixHit>>,
    /// Leases handed over by release and preempt under overlap, dropped at the
    /// next `advance` (design 3.14).
    pub(super) leases: SmallVec<[KvLease; 8]>,
    /// Set before a finished request's stream ends and kept while `leases`
    /// is not empty: a prefix-cache reset that reads it false misses no pages.
    pub(super) lease_window: Arc<AtomicBool>,
    /// Steps built and not yet retired, oldest first: what an in-flight
    /// forward is, to the scheduler (the `in_flight` set under-reports rows
    /// that were re-dispatched under overlap).
    flights: Vec<Stamped>,
    /// Replicas where a victim that was still loading was preempted this tick:
    /// its pages do not count as freed until its load drains.
    draining: HashSet<u32>,
    /// Per replica, the sole seated request stuck on `grow` and since when.
    stuck: HashMap<u32, (RequestId, Instant)>,
    pub(super) stuck_wait: Duration,
    /// Decode rows at snapshot time: `(id, cache_len)`, for the decode reserve.
    running: Vec<(RequestId, u32)>,
    /// The grow loop's rows that need the manager this step, kept across
    /// steps so the decode fast path allocates nothing.
    grow_order: Vec<RequestId>,
    /// The grow loop's rows the fast path covered this step.
    grow_covered: Vec<(RequestId, u32, bool)>,
    /// The forward `advance` is committing, if any.
    pub(super) forward: Option<u64>,
    /// Consecutive ticks that built no batch with work waiting and nothing in
    /// flight (the stall diagnostic).
    idle_ticks: u64,
    /// Events polled by `poll_pending_saves`, applied by the next tick.
    events: Mutex<KvEvents>,
    /// Import outcomes polled while parked, taken by the next tick's drive.
    transfers: Mutex<TransferPoll>,
    /// The pool statistics the last batch exported, for counter deltas.
    last_stats: Mutex<Option<engine_core::KvStats>>,
    /// Queued requests whose tier lookup was started ahead of admission.
    tier_prefetched: HashSet<RequestId>,
    /// Queued requests whose tier lookup this pass did not start, past the
    /// bound on unanswered lookups: they wait at the queue front until a
    /// lookup answers and a slot frees.
    tier_deferred: HashSet<RequestId>,
    /// The most telling check that refused the import
    /// [`Scheduler::unified_start_import`] last tried, `None` when it started.
    pub(super) import_refusal: Option<ImportCheck>,
}

/// The import [`Scheduler::unified_start_import`] was asked to start, for the
/// log of its refusals.
struct ImportAsk<'a> {
    id: RequestId,
    tokens: &'a [u32],
    media: &'a [MediaHashSpan],
    keys: Option<&'a [PageKey]>,
    reuse: bool,
    imported: u32,
}

/// The check that kept an import off a replica. A later variant tells more
/// than an earlier one: the page claim refusing after the gate passed it
/// points at the claim itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ImportCheck {
    MissingRequest,
    CanAdmitImport,
    AdmitImportReserving,
}

impl ImportCheck {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::MissingRequest => "missing_request",
            Self::CanAdmitImport => "can_admit_import",
            Self::AdmitImportReserving => "admit_import_reserving",
        }
    }
}

impl UnifiedKv {
    pub(super) fn new(kv: Arc<UnifiedKvCache>, clock: Arc<dyn Clock>) -> Self {
        let bindings = kv.leaf_bindings().to_vec();
        let replicas = kv.replicas().max(1);
        let page_size = kv.page_size();
        Self {
            kv,
            bindings,
            replicas,
            page_size,
            clock,
            seats: HashMap::new(),
            arrivals: HashMap::new(),
            barriers: vec![None; replicas],
            loading: HashMap::new(),
            leases: SmallVec::new(),
            lease_window: Arc::new(AtomicBool::new(false)),
            flights: Vec::new(),
            draining: HashSet::new(),
            stuck: HashMap::new(),
            stuck_wait: STUCK_WAIT,
            running: Vec::new(),
            grow_order: Vec::new(),
            grow_covered: Vec::new(),
            forward: None,
            idle_ticks: 0,
            events: Mutex::new(KvEvents::default()),
            transfers: Mutex::new(TransferPoll::default()),
            last_stats: Mutex::new(None),
            tier_prefetched: HashSet::new(),
            tier_deferred: HashSet::new(),
            import_refusal: None,
        }
    }

    fn arrival_key(&self, id: RequestId) -> (Instant, u64) {
        // A seat always has an arrival; an unknown id sorts youngest.
        self.arrivals
            .get(&id)
            .copied()
            .unwrap_or_else(|| (self.clock.now() + Duration::from_hours(1), id.0))
    }

    /// The oldest seated request of `replica` by arrival order. An import
    /// still waiting on its transfer runs no row, so it is never the head.
    fn head(&self, replica: u32) -> Option<RequestId> {
        self.seats
            .iter()
            .filter(|(_, s)| s.replica == replica && !s.importing)
            .map(|(id, _)| *id)
            .min_by_key(|id| self.arrival_key(*id))
    }

    /// The youngest seated request of `replica` other than its head. An
    /// import waiting on its transfer is never a victim: it is not in the
    /// active set, so it cannot be preempted, and a transfer may still be
    /// writing its pages.
    fn youngest_non_head(&self, replica: u32) -> Option<RequestId> {
        let head = self.head(replica)?;
        self.seats
            .iter()
            .filter(|(id, s)| s.replica == replica && **id != head && !s.importing)
            .map(|(id, _)| *id)
            .max_by_key(|id| self.arrival_key(*id))
    }

    /// Drop `id`'s grow and commit reaches: its pages changed other than by
    /// a grow, so its next grow and commit go to the manager.
    fn forget_reach(&mut self, id: RequestId) {
        if let Some(seat) = self.seats.get_mut(&id) {
            seat.reach = KvGrowReach::NONE;
            seat.commit_reach = 0;
        }
    }

    /// Drop every seated row's grow and commit reaches on `replica`: a
    /// reclaim moved pages the cached reaches still describe, so the next
    /// commit of any row on the replica must reach the manager.
    fn forget_replica_reach(&mut self, replica: u32) {
        for seat in self.seats.values_mut() {
            if seat.replica == replica {
                seat.reach = KvGrowReach::NONE;
                seat.commit_reach = 0;
            }
        }
    }

    /// Whether `id` is seated.
    pub(super) fn is_seated(&self, id: RequestId) -> bool {
        self.seats.contains_key(&id)
    }

    /// The forwards up to and including `forward` retired: no forward still
    /// reads what they read.
    pub(super) fn retired(&mut self, forward: u64) {
        self.flights.retain(|f| f.forward > forward);
    }

    /// The forwards built and not yet retired, oldest first.
    #[cfg(test)]
    pub(super) fn flight_forwards(&self) -> Vec<u64> {
        self.flights.iter().map(|f| f.forward).collect()
    }
}

/// What one admission attempt came to.
enum Admission {
    /// Seated and ready to run this tick.
    Seated,
    /// Seated, waiting for its tier load.
    Loading,
    /// Seated and already a decode row (see
    /// [`Scheduler::set_sim_prefix_tail_decode`]): no prefill chunk runs for it
    /// this tick.
    Promoted,
    /// Not now: the request goes back to the queue and nothing behind it on
    /// the same replica is admitted this tick (strict head-of-line).
    Wait,
    /// As [`Admission::Wait`], because every seat of the replica is taken:
    /// not a KV shortfall, so neither an extend-OOM event nor a refusal.
    NoSeat,
    /// Failed for good; the request is gone.
    Failed,
}

/// What the grow loop does after an out-of-pages result.
enum Oom {
    /// A victim was preempted: grow again.
    Retry,
    /// Sparse-offload pages were released: grow again, having taken no
    /// victim.
    RetryReleased,
    /// The row was dropped from the batch (deferred, preempted or failed).
    Handled,
}

/// Why a seated request is being preempted (log label only).
#[derive(Clone, Copy)]
enum PreemptKind {
    Victim,
    SelfPreempt,
    Test,
}

impl PreemptKind {
    fn label(self) -> &'static str {
        match self {
            Self::Victim => "victim",
            Self::SelfPreempt => "self",
            Self::Test => "test",
        }
    }
}

/// Token `t` as the manager's `u32` token id.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn token_u32(t: i64) -> u32 {
    t as u32
}

/// Bring `mirror` (a request's `prompt + generated` tokens as `u32`) up to date
/// with `req`: an append is O(new tokens); a pop or a replaced tail rebuilds
/// the generated part.
fn sync_mirror(mirror: &mut Vec<u32>, req: &Request) {
    let p = req.prompt_tokens.len();
    if mirror.len() < p {
        mirror.clear();
        mirror.extend(req.prompt_tokens.iter().map(|t| token_u32(*t)));
    }
    let g = req.generated_tokens.len();
    let mut have = mirror.len() - p;
    if have > g || (have > 0 && mirror[p + have - 1] != token_u32(req.generated_tokens[have - 1])) {
        mirror.truncate(p);
        have = 0;
    }
    mirror.extend(req.generated_tokens[have..].iter().map(|t| token_u32(*t)));
}

/// Tokens of `req` whose KV a retired forward has written: the processed
/// prompt while prefilling, else everything but the trailing uncomputed tokens.
/// [`Request::cached_token_count`] without its decode-row assertion, which a
/// cancelled request that discarded its landing token (a decode-mode request
/// with nothing generated) would trip.
fn computed_tokens(req: &Request) -> usize {
    if req.needs_prefill() {
        req.processed_prompt_tokens
    } else if req.feeds_prompt_tail() {
        req.prompt_tokens.len().saturating_sub(1)
    } else {
        (req.prompt_tokens.len() + req.generated_tokens.len()).saturating_sub(req.uncached_len())
    }
}

/// The KV row of `seq` in a step of `plan`, whose mixed-verify state ends
/// at a prompt row's chunk. A block-diffusion row's query extends past its
/// active tokens by the canvas the denoiser writes beyond them, the way a
/// verify step's extends by its drafts.
pub(super) fn kv_batch_row(
    seq: &SequenceInfo,
    plan: SpecStepPlan,
    canvas_width: usize,
) -> BatchRow {
    let (verify, k) = match plan {
        SpecStepPlan::Verify { k } => (true, k),
        _ => (false, 0),
    };
    let (query_len, cache_len) = seq.verify_row_dims(plan);
    let to_u32 = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    BatchRow {
        id: seq.id,
        cache_len,
        query_len: query_len.saturating_add(to_u32(canvas_width)),
        phase: if seq.is_prefilling {
            StepPhase::Prefill
        } else {
            StepPhase::Decode
        },
        speculative: verify && !seq.is_prefilling,
        discarded_tail: if seq.is_prefilling { to_u32(k) } else { 0 },
    }
}

/// The salt that gives a `Bypass` request a chain nobody else can hit.
#[allow(clippy::cast_possible_wrap)]
fn bypass_salt(id: RequestId) -> MediaHashSpan {
    MediaHashSpan {
        start: 0,
        content_key: (id.0 ^ 0x9e37_79b9_7f4a_7c15) as i64,
    }
}

impl Scheduler {
    fn u(&self) -> &UnifiedKv {
        &self.unified
    }

    fn um(&mut self) -> &mut UnifiedKv {
        &mut self.unified
    }

    /// The replica pool `id` lives on: its seat, else its DP binding.
    pub(super) fn unified_replica_of(&self, id: RequestId) -> u32 {
        self.unified.seats.get(&id).map_or_else(
            || {
                u32::try_from(self.dp_replicas.get(&id).copied().unwrap_or(0))
                    .expect("replica index fits u32")
            },
            |s| s.replica,
        )
    }

    /// Whether `id` is seated in the unified manager.
    pub(super) fn unified_seated(&self, id: RequestId) -> bool {
        self.unified.is_seated(id)
    }

    /// The newest built, unretired step that carries `id`. Inside `advance`
    /// the retiring step is no longer listed, so any step found runs after it.
    pub(super) fn unified_last_flight_of(&self, id: RequestId) -> Option<u64> {
        self.u()
            .flights
            .iter()
            .filter(|f| f.ids.contains(&id))
            .map(|f| f.forward)
            .max()
    }

    /// Seated requests that wait for a tier load (held out of the policy).
    pub(super) fn unified_is_loading(&self, id: RequestId) -> bool {
        self.unified.loading.contains_key(&id)
    }

    /// The seated requests waiting for a tier load or peer copy to land.
    pub(super) fn unified_loading_ids(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.unified.loading.keys().copied()
    }

    /// Test hook: how long a lone stuck head waits before preempting itself.
    pub fn set_kv_stuck_wait_for_test(&mut self, wait: Duration) {
        self.unified.stuck_wait = wait;
    }

    /// How long until a lone stuck head stops waiting for pins and leases to
    /// drain and preempts itself (design 3.13 rule 3), when one is waiting.
    ///
    /// A driver whose `construct_batch` returned `None` parks on this instead
    /// of retrying every few milliseconds: nothing the wait is for is
    /// invisible to the loop. A retiring forward and a tier completion are the
    /// loop's own events, a submit or cancel wakes it, and a reader releasing
    /// an export or a prefix-cache reset wake it from the server's thread. Only
    /// a wait that is still in force counts: the stuck request must still be
    /// its pool's seated head with the barrier up.
    #[must_use]
    pub fn kv_wait_deadline(&self) -> Option<Duration> {
        let u = &self.unified;
        let now = self.clock.now();
        u.stuck
            .iter()
            .filter(|&(&replica, &(id, _))| {
                u.is_seated(id)
                    && u.barriers
                        .get(replica as usize)
                        .is_some_and(|b| b.is_some_and(|b| b.head == id))
            })
            .map(|(_, &(_, since))| (since + u.stuck_wait).saturating_duration_since(now))
            .min()
    }

    /// Preempt seated request `id` to recompute its prompt: the prompt step
    /// sampled its first token without the masks it waited for.
    pub(super) fn unified_preempt_for_recompute(&mut self, id: RequestId) {
        if self.unified_seated(id) {
            self.unified_preempt_request(id, None, PreemptKind::SelfPreempt);
        }
    }

    /// Test hook: preempt seated request `id` (recompute). Nothing may be in
    /// flight for it.
    pub fn preempt_for_test(&mut self, id: RequestId) {
        debug_assert!(
            self.unified_seated(id),
            "preempt_for_test: {id:?} is not seated"
        );
        self.unified_preempt_request(id, None, PreemptKind::Test);
    }

    /// Take the page ops replica `replica`'s built steps owe, as the launch
    /// that applies them would ([`UnifiedKvCache::take_pending_ops`]): for a driver
    /// with no device (a simulator, a test), which must still consume them.
    #[must_use]
    pub fn take_pending_kv_ops(&self, replica: u32) -> Vec<engine_core::KvOp> {
        self.unified.kv.take_pending_ops(replica)
    }

    /// Test hook: the seated requests, oldest first.
    #[must_use]
    pub fn kv_seated_for_test(&self) -> Vec<RequestId> {
        let u = &self.unified;
        let mut ids: Vec<RequestId> = u.seats.keys().copied().collect();
        ids.sort_by_key(|id| u.arrival_key(*id));
        ids
    }

    /// Test hook: how many requests hold an arrival order (seated, or
    /// preempted and still alive).
    #[must_use]
    pub fn kv_arrivals_for_test(&self) -> usize {
        self.unified.arrivals.len()
    }

    /// Test hook: whether an admission barrier is up on `replica`.
    #[must_use]
    pub fn kv_barrier_up_for_test(&self, replica: usize) -> bool {
        self.unified
            .barriers
            .get(replica)
            .is_some_and(Option::is_some)
    }

    // ------------------------------------------------------------------
    // Tick start
    // ------------------------------------------------------------------

    /// Once per `construct_batch`, before the admission pass: flush staged
    /// saves, apply tier completions and failed loads, and lift barriers whose
    /// head has grown by its next chunk or left.
    pub(super) fn unified_prologue(&mut self) {
        let u = &mut self.unified;
        u.draining.clear();
        // Nothing in flight, so nothing can still read a lease's pages (and
        // no advance is coming to drop them).
        if u.flights.is_empty() && !u.leases.is_empty() {
            let leases = std::mem::take(&mut u.leases);
            let pages = leases.iter().map(KvLease::pages).sum::<u64>();
            drop(leases);
            u.lease_window.store(false, Ordering::Release);
            record_kv_release(
                KvReleasePath::IdleFlush,
                usize::try_from(pages).unwrap_or(0),
            );
        }
        u.kv.flush_saves();
        let mut events = u.kv.poll();
        {
            let mut held = u.events.lock().unwrap_or_else(PoisonError::into_inner);
            events.landed.append(&mut held.landed);
            events.failed.append(&mut held.failed);
        }
        let page = u.page_size;
        for id in &events.landed {
            if let Some(hit) = u.loading.remove(id).flatten() {
                hit.record_once(&mut self.requests, *id, page);
            }
            u.forget_reach(*id);
            debug!(target: "engine::kv", request_id = id.0, "tier load landed");
        }
        for &(id, cached) in &events.failed {
            let cached = cached as usize;
            let counted = u.loading.remove(&id).flatten().is_some_and(|hit| {
                PrefixHit { cached, ..hit }.record_once(&mut self.requests, id, page)
            });
            // A failed load cuts the request's slots back to what landed.
            u.forget_reach(id);
            let replay_window = self.config.prefix_replay_window;
            if let Some(req) = self.requests.get_seated_or_queued_mut(id) {
                // The same rewind a first claim runs, so the replay bounds
                // follow the shrunken hit instead of staying at the
                // pre-rollback one. The floor is checked too: a page-aligned
                // external share rolls `processed` back to exactly `cached`
                // while the stale floor still skips rewriting the global rows
                // whose pages were just rolled back. `global_write_floor` is 0
                // without a replay window, so the extra disjunct changes
                // nothing there.
                if req.processed_prompt_tokens > cached || req.global_write_floor > cached {
                    rewind_to_replay_floor(req, cached, replay_window);
                }
                // A rollback corrects the counted admission's figure only.
                if (counted || !req.prefix_metrics_emitted)
                    && let Some(t) = req.tracker.as_ref()
                {
                    t.record_cached_prompt_tokens(cached);
                }
            }
            warn!(
                target: "engine::kv_preempt",
                request_id = id.0,
                reason = "dkv_load_failed",
                cached_after_rollback = cached,
                "tier load did not fully land; recomputing past the prefix it kept"
            );
        }

        self.unified_refresh_barriers();
    }

    fn unified_refresh_barriers(&mut self) {
        let requests = &self.requests;
        let u = &mut self.unified;
        for replica in 0..u.replicas {
            let Some(b) = u.barriers[replica] else {
                continue;
            };
            let grown = requests
                .get_seated_or_queued(b.head)
                .is_none_or(|r| computed_tokens(r) >= b.until_tokens);
            if !u.is_seated(b.head) || grown {
                u.barriers[replica] = None;
                u.stuck
                    .remove(&u32::try_from(replica).expect("replica index"));
            }
        }
    }

    /// The decode rows of this tick's snapshot, for the admission reserve.
    pub(super) fn unified_note_running(&mut self, views: &[engine_core::RequestView]) {
        let overlap = self.overlap_active;
        let extra: Vec<u32> = views
            .iter()
            .map(|v| {
                if overlap {
                    self.requests.state(v.id).map_or(0, |s| s.inflight_decodes)
                } else {
                    0
                }
            })
            .collect();
        let u = self.um();
        u.running.clear();
        u.running
            .extend(views.iter().zip(extra).map(|(v, inflight)| {
                (
                    v.id,
                    u32::try_from(v.cached_token_count)
                        .unwrap_or(u32::MAX)
                        .saturating_add(inflight),
                )
            }));
    }

    /// Prefix pages already resident for a queued request (policy view).
    ///
    /// Asked for every queued request every tick, so it reads the request's
    /// `prefix_keys` (hashed once, at its first appearance in the queue)
    /// rather than re-hashing its prompt; the tokens are hashed only when the
    /// keys cannot answer (none were derived, or generated tokens extend the
    /// sequence past them).
    pub(super) fn unified_resident_pages(&self, id: RequestId) -> usize {
        let replica = self.unified_replica_of(id);
        let hashed = || {
            let (tokens, media) = self.requests.get_queued(id).map(|req| {
                let tokens: Vec<u32> = req
                    .prompt_tokens
                    .iter()
                    .chain(&req.generated_tokens)
                    .map(|t| token_u32(*t))
                    .collect();
                (tokens, req.media_hash_spans().into_vec())
            })?;
            Some(self.u().kv.admit_prefix_pages(replica, &tokens, &media))
        };
        // The keys leave the request lock before the manager is asked.
        let keyed = self
            .requests
            .get_queued(id)
            .and_then(|req| {
                let keys = req.prefix_keys.clone().filter(|k| !k.is_empty())?;
                Some((keys, req.prompt_tokens.len() + req.generated_tokens.len()))
            })
            .and_then(|(keys, len)| self.u().kv.admit_prefix_pages_keyed(replica, &keys, len));
        let pages = match keyed {
            Some(pages) => {
                debug_assert_eq!(
                    Some(pages),
                    hashed(),
                    "the keyed lookup answers as the hashed one for {id:?}"
                );
                pages
            }
            None => hashed().unwrap_or(0),
        };
        pages.try_into().unwrap_or(usize::MAX)
    }

    /// The prompt's prefix pages per DP replica (placement): what each holds
    /// itself and, with cross-replica copies on, the union every replica can
    /// reuse. Hashed once for all replicas.
    pub(super) fn unified_dp_prefix_hits(
        &self,
        degree: usize,
        tokens: &[i64],
        media: &[MediaHashSpan],
    ) -> engine_core::DpPrefixHits {
        let tokens: Vec<u32> = tokens.iter().map(|t| token_u32(*t)).collect();
        self.u().kv.dp_prefix_hits(degree, &tokens, media)
    }

    /// [`Self::unified_dp_prefix_hits`] from `req`'s `prefix_keys`, without
    /// hashing. `None` when the request has no keys or they cannot answer for
    /// its whole history, as for [`Self::unified_resident_pages`].
    pub(super) fn unified_dp_prefix_hits_keyed(
        &self,
        degree: usize,
        req: &engine_core::request::Request,
    ) -> Option<engine_core::DpPrefixHits> {
        let keys = req.prefix_keys.as_deref().filter(|k| !k.is_empty())?;
        let len = req.prompt_tokens.len() + req.generated_tokens.len();
        self.u().kv.dp_prefix_hits_keyed(degree, keys, len)
    }

    /// Order the policy's view of the prefill queue: seated requests first,
    /// oldest arrival first, then everything else in queue order.
    ///
    /// A seated request between chunks holds its seat and pages, and the queue
    /// does not keep it in front: a recompute resume yields to the back after
    /// every chunk. Behind it, unseated requests that the claim round will not
    /// admit (the head-of-line stall after a refusal, or a blocked head's
    /// barrier) would take the whole prefill budget every tick, so the seated
    /// rows, the barrier's head among them, never ran and nothing ever freed
    /// the pages the refused request waited for: a livelock with free pages
    /// in the pool and no batch built. Seated first, a seated row always gets
    /// its chunk (design 3.13: the head grows first).
    pub(super) fn unified_seated_first(&self, queue: &mut [engine_core::RequestView]) {
        let u = self.u();
        if !queue.iter().any(|v| u.is_seated(v.id)) {
            return;
        }
        // Stable: the unseated keep their queue order (strict head-of-line).
        queue.sort_by_key(|v| {
            u.is_seated(v.id)
                .then(|| u.arrival_key(v.id))
                .map_or((true, None), |key| (false, Some(key)))
        });
    }

    /// Count a tick that built no batch while work waits and nothing is in
    /// flight, and log a scheduler and pool snapshot every `STALL_WARN_TICKS`
    /// such ticks in a row. A diagnostic only: it changes no decision.
    pub(super) fn unified_note_tick(&mut self, built: bool) {
        if built || !self.in_flight.is_empty() || !self.has_work() {
            self.unified.idle_ticks = 0;
            return;
        }
        self.unified.idle_ticks += 1;
        if self.unified.idle_ticks.is_multiple_of(STALL_WARN_TICKS) {
            self.unified_log_stall();
        }
    }

    fn unified_log_stall(&self) {
        let u = self.u();
        let snap = self
            .requests
            .snapshot(self.config.max_batch_size, self.unified.page_size);
        // `id`, then `s` when seated and `r` for a recompute resume.
        let queue: Vec<String> = snap
            .prefill_queue
            .iter()
            .take(16)
            .map(|v| {
                format!(
                    "{}{}{}",
                    v.id.0,
                    if u.is_seated(v.id) { "s" } else { "" },
                    if v.recompute { "r" } else { "" }
                )
            })
            .collect();
        let seated: Vec<u64> = self.kv_seated_for_test().iter().map(|id| id.0).collect();
        let barriers: Vec<Option<(u64, usize)>> = u
            .barriers
            .iter()
            .map(|b| b.map(|b| (b.head.0, b.until_tokens)))
            .collect();
        let stats = u.kv.stats();
        let leaves: Vec<String> = stats
            .leaves
            .iter()
            .map(|l| {
                format!(
                    "{} free={} cached={} held={} huge={}",
                    l.name, l.pristine, l.evictable, l.active, l.huge_pages
                )
            })
            .collect();
        warn!(
            target: "engine::kv_stall",
            idle_ticks = u.idle_ticks,
            queued = snap.prefill_queue.len(),
            decode_rows = snap.active_decode_requests.len(),
            queue_head = ?queue,
            seated = ?seated,
            barriers = ?barriers,
            loading = u.loading.len(),
            flights = u.flights.len(),
            leases = u.leases.len(),
            huge_pages = stats.huge_pages,
            pristine = stats.pristine,
            evictable = stats.evictable,
            typed_not_full = stats.typed_not_full,
            leaves = ?leaves,
            "no batch built with requests waiting and nothing in flight"
        );
    }

    // ------------------------------------------------------------------
    // Admission
    // ------------------------------------------------------------------

    /// Moves a claimed entry into the running set. A requeued prompt is
    /// already running, owned by its step in flight.
    fn unified_activate(&mut self, id: RequestId) {
        if self.requeue_candidate(id).is_none() {
            self.requests.activate_from_prefill_queue(id);
        }
    }

    /// Claim every entry the policy chose: continuing chunks are already
    /// seated; new requests are admitted through the manager, strictly in
    /// order per replica, and wait behind a blocked head's barrier. With
    /// `arrival_order_step`, a seated row short of pages holds them too. Returns
    /// the entries that run this tick as `(id, token_count)`, and per replica
    /// the first entry that stalled it.
    pub(super) fn unified_claim_round(
        &mut self,
        entries: &[PrefillEntry],
        arrival_order_step: bool,
        held: &mut super::kv_observability::HeldRows,
    ) -> (Vec<(RequestId, usize)>, Vec<Option<RequestId>>) {
        let tally = held;
        let mut admitted = Vec::with_capacity(entries.len());
        let mut recycle: Vec<RequestId> = Vec::new();
        let mut stalled: Vec<Option<RequestId>> = vec![None; self.u().replicas];
        // Per replica, whether the KV-pressure relief valve holds new prefill,
        // read once per tick rather than once per candidate.
        let mut valve: SmallVec<[Option<bool>; 8]> = smallvec![None; self.u().replicas];
        // Per replica, the decode reserves the gate protects: the running
        // rows' (read once per tick, not per candidate) plus the reserve of
        // each request this round seats, so admissions in one tick protect
        // each other's next step too.
        let mut reserves: Vec<Option<Vec<KvDemand>>> = vec![None; self.u().replicas];
        for entry in entries {
            self.unified_activate(entry.id);
            let replica = self.unified_replica_of(entry.id);
            let r = replica as usize;
            if self.u().is_seated(entry.id) {
                // A continuing chunk of anything but the head must leave the
                // running rows' decode reserve alone, as an admission does.
                // Otherwise it runs, a prefill batch holds the decode rows
                // out, its next chunk preempts itself, and a decoding head
                // never gets a step.
                if self.u().head(replica) != Some(entry.id) {
                    let held = reserves[r]
                        .take()
                        .unwrap_or_else(|| self.unified_reserve_demands(replica));
                    let fits = held.is_empty() || self.unified_chunk_fits(entry, replica, &held);
                    reserves[r] = Some(held);
                    if !fits {
                        tally[r][AdmissionHeldReason::Budget.index()] += 1;
                        // An arrival-order step: a row short of pages holds
                        // the new rows behind it.
                        if arrival_order_step {
                            stalled[r].get_or_insert(entry.id);
                        }
                        recycle.push(entry.id);
                        continue;
                    }
                }
                admitted.push((entry.id, entry.token_count));
                continue;
            }
            if self.replica_closed_to(r, Some(entry.id)) {
                // A recompute waiter closed the replica: only it is admitted.
                tally[r][AdmissionHeldReason::ReplicaClosed.index()] += 1;
                recycle.push(entry.id);
                continue;
            }
            if stalled[r].is_some() || self.u().barriers[r].is_some() {
                // A blocked head's barrier holds admissions until it grows,
                // as main's extend-OOM blockers hold a recycled row.
                let reason = if self.u().barriers[r].is_some() {
                    AdmissionHeldReason::ExtendOomBlockers
                } else {
                    AdmissionHeldReason::FreshWaiter
                };
                tally[r][reason.index()] += 1;
                recycle.push(entry.id);
                continue;
            }
            // The relief valve's admission gate: under KV pressure a new
            // prompt's pages come out of what the replica's decoders still
            // need, so it waits like any other admission that would eat the
            // decode reserve, and the rows behind it wait too.
            if *valve
                .get_mut(r)
                .expect("a replica per row")
                .get_or_insert_with(|| self.decode_priority_holds_new_prefill(r))
            {
                debug!(
                    target: "engine::kv",
                    request_id = entry.id.0,
                    replica,
                    "KV pressure past the decode-priority threshold; new prefill waits"
                );
                // The admission gate's holds, counted apart from the step
                // drops the valve makes of a whole decision.
                self.pair_stats.bump(|s| &mut s.valve_holds);
                tally[r][AdmissionHeldReason::Budget.index()] += 1;
                stalled[r].get_or_insert(entry.id);
                recycle.push(entry.id);
                continue;
            }
            let source_reserves = self.unified_source_reserves(r, &mut reserves);
            let mut held = reserves[r]
                .take()
                .unwrap_or_else(|| self.unified_reserve_demands(replica));
            let admission = self.unified_admit_one(entry, replica, &mut held, &source_reserves);
            reserves[r] = Some(held);
            match admission {
                Admission::Seated => admitted.push((entry.id, entry.token_count)),
                Admission::Loading => recycle.push(entry.id),
                Admission::Wait => {
                    tally[r][AdmissionHeldReason::Budget.index()] += 1;
                    stalled[r].get_or_insert(entry.id);
                    recycle.push(entry.id);
                }
                Admission::NoSeat => {
                    tally[r][AdmissionHeldReason::Seats.index()] += 1;
                    stalled[r].get_or_insert(entry.id);
                    recycle.push(entry.id);
                }
                Admission::Promoted | Admission::Failed => {}
            }
        }
        // Recycling pushes to the front of the queue: reverse keeps the order.
        // A requeued prompt left out stays running; its step's commit
        // recycles it.
        recycle.retain(|id| self.requeue_candidate(*id).is_none());
        for id in recycle.into_iter().rev() {
            self.requests.recycle_to_prefill(id);
            self.clear_spec_state(id);
        }
        (admitted, stalled)
    }

    /// Whether seated `entry`'s next chunk fits together with `reserves`.
    fn unified_chunk_fits(
        &self,
        entry: &PrefillEntry,
        replica: u32,
        reserves: &[KvDemand],
    ) -> bool {
        let Some(committed) = self
            .requests
            .get(entry.id)
            .map(|r| r.processed_prompt_tokens)
        else {
            return true;
        };
        // A requeued prompt's chunk starts past its chunk in flight, whose
        // query still reads from the commit.
        let processed = committed + self.prefill_offset(entry.id);
        let through = processed + entry.token_count + self.prompt_row_reach();
        let u = self.u();
        let mut demands = reserves.to_vec();
        demands.push(u.kv.demand_for(
            replica,
            &KvDemandQuery::Grow {
                id: entry.id,
                through: u32::try_from(through).unwrap_or(u32::MAX),
                min_q: u32::try_from(committed).unwrap_or(u32::MAX),
            },
        ));
        u.kv.can_satisfy(replica, &demands)
    }

    /// Whether the free pages of in-flight prefill row `id`'s replica cover
    /// its next chunk, past the `chunk` in flight, with the running rows'
    /// decode reserves. The next chunk is priced as the one in flight, capped
    /// at the prompt left, as a blocked head's next need is.
    pub(super) fn unified_next_chunk_fits(&self, id: RequestId, chunk: usize) -> bool {
        let Some(left) = self.requests.get(id).map(|r| {
            r.prefill_target_len()
                .saturating_sub(r.processed_prompt_tokens + chunk)
        }) else {
            return true;
        };
        let replica = self.unified_replica_of(id);
        let entry = PrefillEntry {
            id,
            token_count: chunk + chunk.min(left),
        };
        self.unified_chunk_fits(&entry, replica, &self.unified_reserve_demands(replica))
    }

    /// The speculative width a decode reserve is priced at.
    fn unified_spec_width(&self) -> Option<KvSpecWidth> {
        (self.config.speculation.enabled).then(|| KvSpecWidth {
            k: u32::try_from(self.config.speculation.k).unwrap_or(u32::MAX),
            overlap: self.verify_steps_overlap(),
            reach: u32::try_from(self.k_draft_reach).unwrap_or(u32::MAX),
        })
    }

    /// A copy out of a peer pins its pages there: the peers' decode reserves
    /// (read once into `reserves`, by replica) are what the pin must leave room
    /// for. Empty when copies are off.
    fn unified_source_reserves(
        &self,
        replica: usize,
        reserves: &mut [Option<Vec<KvDemand>>],
    ) -> Vec<Vec<KvDemand>> {
        if !self.u().kv.cross_replica_prefix_copy_active() {
            return Vec::new();
        }
        (0..self.u().replicas)
            .map(|s| {
                if s == replica {
                    return Vec::new();
                }
                reserves[s]
                    .get_or_insert_with(|| {
                        self.unified_reserve_demands(u32::try_from(s).expect("replica index"))
                    })
                    .clone()
            })
            .collect()
    }

    /// The decode reserve of every running row of `replica`.
    pub(super) fn unified_reserve_demands(&self, replica: u32) -> Vec<KvDemand> {
        let kv = &self.u().kv;
        self.unified_reserve_queries(replica)
            .iter()
            .map(|q| kv.demand_for(replica, q))
            .collect()
    }

    /// The decode-reserve queries of the rows running on `replica`, which
    /// [`unified_reserve_demands`](Self::unified_reserve_demands) prices.
    pub(super) fn unified_reserve_queries(&self, replica: u32) -> Vec<KvDemandQuery> {
        let u = self.u();
        let spec = self.unified_spec_width();
        u.running
            .iter()
            .filter(|(id, _)| u.seats.get(id).is_some_and(|s| s.replica == replica))
            .map(|&(id, cache_len)| KvDemandQuery::Decode {
                id,
                cache_len,
                spec,
            })
            .collect()
    }

    /// Start the tier lookup of each queued request once it is bound to a
    /// replica, so its admission reads the answer instead of holding the
    /// engine thread on dKV. A request asked once is not asked again while it
    /// stays queued: the tier keeps the answer for its retries, one still
    /// pending past the window the tier gives up on and serves as a miss,
    /// and one answered but stale the pass asks again, within the bound, so
    /// no admission reads an answer older than the window gives. With
    /// [`Config::max_pending_tier_lookups`] unanswered lookups already in
    /// flight on a replica, the requests past them are not asked and wait at
    /// the queue front, as MAX's connector-lookup cordon does; a pass also
    /// starts no more lookups than the prefill tokens it could have run, as
    /// MAX's lookup budget does.
    ///
    /// [`Config::max_pending_tier_lookups`]: engine_core::Config::max_pending_tier_lookups
    #[allow(clippy::too_many_lines)] // one pass over the queue: valve, bound and budget read together
    pub(super) fn unified_prefetch_tier(&mut self, state: &SchedulingState) {
        self.unified.tier_deferred.clear();
        if !self.config.enable_prefix_caching {
            return;
        }
        // MAX bounds a replica's unanswered connector lookups
        // (`MAX_SERVE_MAX_PENDING_CONNECTOR_LOOKUPS`): past the bound a
        // queued request is not asked until a lookup answers. `0` is
        // unbounded.
        let bound = self.config.max_pending_tier_lookups;
        let mut pending: SmallVec<[usize; 8]> = smallvec![0; self.unified.replicas];
        if bound > 0 {
            for (replica, count) in pending.iter_mut().enumerate() {
                *count = self
                    .u()
                    .kv
                    .pending_tier_lookups(u32::try_from(replica).expect("replica index"));
            }
        }
        let queued: HashSet<RequestId> = state.prefill_queue.iter().map(|v| v.id).collect();
        let mut left: Vec<RequestId> = Vec::new();
        self.unified.tier_prefetched.retain(|id| {
            let keep = queued.contains(id);
            if !keep {
                left.push(*id);
            }
            keep
        });
        for id in left {
            self.unified_forget_prefetch(id);
        }
        // The relief valve holds a valved replica's new prefill anyway, so
        // no lookup is started for one until the pressure passes: MAX asks
        // for a block only when it admits the request that needs it. The
        // pressure each replica's valve reads is noted for the pairing log
        // and the `max.kv.pressure` gauge.
        let mut valved: SmallVec<[bool; 8]> = smallvec![false; self.unified.replicas];
        for (r, holds) in valved.iter_mut().enumerate() {
            *holds = match self.valve_read(r) {
                Some((threshold, pct)) => {
                    self.note_valve_pressure(r, pct);
                    self.unified_replica_decodes(u32::try_from(r).expect("replica index"))
                        && pct > threshold
                }
                None => false,
            };
        }
        // MAX's lookup budget: a pass starts no more lookups than the
        // prefill tokens it could have run, each charged its request's
        // whole prompt, since before the answer its window is still the
        // whole prompt. Kept apart from the batch budget, which only work
        // that runs this step draws on; `usize::MAX` without a per-pass
        // prefill budget (chunked prefill off). Like the bound's deferrals,
        // it only marks a request with the bound on: without it a pass
        // asks every queued request. Either way no admission waits on an
        // answer.
        let mut lookup_budget: SmallVec<[usize; 8]> = smallvec![
            self.policy
                .max_prefill_tokens_per_sequence()
                .map_or(usize::MAX, |budget| {
                    budget.div_ceil(self.unified.replicas)
                });
            self.unified.replicas
        ];
        let mut lookup_events = [0; 3];
        for view in &state.prefill_queue {
            let id = view.id;
            if self.unified.is_seated(id) {
                continue;
            }
            // Asked once already, unless this marks the first ask: only a
            // lookup whose answer has grown stale is asked again, so an
            // admission never reads an answer older than the window gives;
            // every other ask stands, as the tier keeps the answer for its
            // retries.
            let asked = !self.unified.tier_prefetched.insert(id);
            // Decided before the prompt is copied: most queued requests were
            // asked on an earlier pass, and a long queue of long prompts would
            // otherwise be copied on every pass only to be skipped.
            let replica = self.unified_replica_of(id);
            if valved[replica as usize] {
                // A request not asked yet is left unmarked, so the next pass
                // asks once the valve lifts and the lookup answers close to
                // its admission. One asked already keeps its mark and its
                // lookup: unmarking it would start a second one.
                if !asked {
                    self.unified.tier_prefetched.remove(&id);
                }
                continue;
            }
            if asked && !self.u().kv.prefetch_stale(replica, id) {
                continue;
            }
            // As admission does: a request with a media item and no hash span
            // is downgraded to Bypass there, so it is not asked here. A queued
            // request is not active yet, so it is read where it waits.
            let Some(Some((tokens, media, hint))) =
                self.requests.get_seated_or_queued(id).map(|req| {
                    let media: Vec<MediaHashSpan> = req.media_hash_spans().into_vec();
                    (req.prefix_cache_policy == PrefixCachePolicy::Shared
                        && req.processed_prompt_tokens == 0
                        && media.len() >= req.hash_spans_needed())
                    .then(|| {
                        let tokens: Vec<u32> = req
                            .prompt_tokens
                            .iter()
                            .chain(&req.generated_tokens)
                            .map(|t| token_u32(*t))
                            .collect();
                        (tokens, media, req.dkv_cache_hint.clone())
                    })
                })
            else {
                continue;
            };
            // A prompt with no whole page to ask starts no lookup, so it
            // draws on neither the replica's bound nor this pass's budget.
            let starts_lookup = tokens.len() > self.unified.page_size;
            if bound > 0 && starts_lookup && lookup_budget[replica as usize] == 0 {
                // Past this pass's share the request stays queued and is
                // asked once a later pass has budget for it; it is marked so
                // its admission waits too, and unmarked here so that pass
                // asks it.
                self.unified.tier_prefetched.remove(&id);
                self.unified.tier_deferred.insert(id);
                lookup_events[engine_core::kv_manager::TierLookupEvent::Deferred as usize] += 1;
                continue;
            }
            if bound > 0 && pending[replica as usize] >= bound {
                // Past the bound the request stays queued and is asked once a
                // lookup answers; it is marked so its admission waits too,
                // and unmarked here so the next pass asks it again.
                self.unified.tier_prefetched.remove(&id);
                self.unified.tier_deferred.insert(id);
                if starts_lookup {
                    lookup_events[engine_core::kv_manager::TierLookupEvent::Deferred as usize] += 1;
                }
                continue;
            }
            // Stale by the tier's own view, not by the mark: a deferral drops
            // the mark, so a stale request asked on a later pass still counts.
            if starts_lookup && self.u().kv.prefetch_stale(replica, id) {
                lookup_events[engine_core::kv_manager::TierLookupEvent::Reasked as usize] += 1;
            }
            self.u().kv.prefetch_tier(&KvAdmit {
                id,
                tokens: &tokens,
                media: &media,
                through: 0,
                replica,
                tier: None,
                hint: hint.as_deref(),
            });
            // Only a lookup the tier actually started (a manager without a
            // tier, or a prompt with nothing to ask, starts none) takes one of
            // the replica's bound's slots, and only a pass with budget left
            // starts one.
            if bound > 0 {
                if starts_lookup {
                    lookup_budget[replica as usize] =
                        lookup_budget[replica as usize].saturating_sub(tokens.len());
                }
                if !self.u().kv.prefetch_ready(replica, id) {
                    pending[replica as usize] += 1;
                }
            }
        }
        self.u().kv.record_tier_lookup_events(&lookup_events);
    }

    pub(super) fn unified_note_lookup_cordoned(
        &self,
        id: RequestId,
        valved: bool,
        events: &mut [u64; 3],
    ) {
        // A valved replica's requests wait on the valve, not on a lookup.
        if !valved && !self.unified.tier_deferred.contains(&id) {
            events[engine_core::kv_manager::TierLookupEvent::Cordoned as usize] += 1;
        }
    }

    /// Whether `id`'s admission waits on its tier lookup: it was not asked
    /// (past its replica's bound or this pass's lookup budget), its answer
    /// has not arrived, or its answered lookup has grown stale and is being
    /// asked again. Such a request is kept out of the policy's candidates
    /// for the pass, so the prefill slot it would consume every pass goes to
    /// the ready prompts behind it.
    pub(super) fn unified_lookup_cordoned(&self, id: RequestId) -> bool {
        if self.unified.tier_deferred.contains(&id) {
            return true;
        }
        let replica = self.unified_replica_of(id);
        !self.u().kv.prefetch_ready(replica, id)
    }

    /// Drop `id`'s tier-lookup state: the request left the queue without
    /// admitting (cancelled, aborted or failed), so its lookup, asked or
    /// not, is never read, and its slot in the replica's bound frees now
    /// rather than at the tier's own prune.
    pub(super) fn unified_forget_prefetch(&mut self, id: RequestId) {
        self.unified.tier_prefetched.remove(&id);
        self.unified.tier_deferred.remove(&id);
        self.u().kv.forget_prefetch(id);
    }

    /// Admit one new request. `reserves` holds the decode reserves the gate
    /// protects on `replica`; a request seated here appends its own.
    #[allow(clippy::too_many_lines)]
    fn unified_admit_one(
        &mut self,
        entry: &PrefillEntry,
        replica: u32,
        reserves: &mut Vec<KvDemand>,
        source_reserves: &[Vec<KvDemand>],
    ) -> Admission {
        let page = self.unified.page_size;
        let caching = self.config.enable_prefix_caching;
        let id = entry.id;
        // Every seat taken (a seated prefill between chunks or a tier load
        // still landing holds one): the manager can only refuse, so skip the
        // prefix hash and fit checks. The request waits as before.
        if !self.u().kv.seat_free(replica) {
            debug!(
                target: "engine::kv",
                request_id = id.0,
                replica,
                "no free seat; the request waits"
            );
            return Admission::NoSeat;
        }
        // The Lookup stage keeps a prompt whose tier lookup has not answered
        // out of every claim (`stages.rs`).
        debug_assert!(
            !self.unified_lookup_cordoned(id),
            "a claim reached a prompt still in the Lookup stage"
        );
        let admit_tokens =
            engine_telemetry::probe::time(engine_telemetry::probe::Probe::AdmitTokens);
        let Some((tokens, mut media, policy, received_at, deferrals, parent_span, hint, keys)) =
            self.requests.get_mut(id).map(|req| {
                // A media item with no derivable hash span would share
                // unsalted pages: downgrade the request to Bypass.
                let media: Vec<MediaHashSpan> = req.media_hash_spans().into_vec();
                let media_items = req.hash_spans_needed();
                if req.prefix_cache_policy == PrefixCachePolicy::Shared && media.len() < media_items
                {
                    warn!(
                        target: "engine::kv",
                        request_id = id.0,
                        media_items,
                        salted_spans = media.len(),
                        "media items missing hash spans; downgrading request to Bypass",
                    );
                    req.prefix_cache_policy = PrefixCachePolicy::Bypass;
                }
                debug_assert_eq!(
                    req.processed_prompt_tokens, 0,
                    "an unseated request starts from nothing"
                );
                let tokens: Vec<u32> = req
                    .prompt_tokens
                    .iter()
                    .chain(&req.generated_tokens)
                    .map(|t| token_u32(*t))
                    .collect();
                let parent_span = req.tracker.as_ref().and_then(|t| t.parent_span_id());
                (
                    tokens,
                    media,
                    req.prefix_cache_policy,
                    req.received_at,
                    std::mem::take(&mut req.prefix_deferrals),
                    parent_span,
                    req.dkv_cache_hint.clone(),
                    req.prefix_keys.clone(),
                )
            })
        else {
            panic!("just-activated request {id:?} not found");
        };
        drop(admit_tokens);
        let bypass = policy == PrefixCachePolicy::Bypass || !caching;
        if policy == PrefixCachePolicy::Bypass {
            media.push(bypass_salt(id));
        }
        let len = tokens.len();
        // The first chunk runs from the hit (`entry.token_count` is its length;
        // the policy sized it from nothing processed), though the manager may
        // still settle on a shallower hit. Beside running rows it is gated on
        // and leaves room for their decode reserves.
        let shared = policy == PrefixCachePolicy::Shared && caching;
        let admit = KvAdmit {
            id,
            tokens: &tokens,
            media: &media,
            through: u32::try_from(entry.token_count).unwrap_or(u32::MAX),
            replica,
            tier: None,
            hint: hint.as_deref(),
        };
        let ctx = KvAdmitCtx {
            reserves: reserves.as_slice(),
            source_reserves,
            // Hashed with the request's unsalted media: a Bypass prompt's keys
            // are its salted ones, hashed by the manager.
            keys: keys.as_deref().filter(|_| shared),
            from_hit: shared,
            spec: self.unified_spec_width(),
        };
        let admit_pages =
            engine_telemetry::probe::time(engine_telemetry::probe::Probe::AdmitReserve);
        let admit_result = self.u().kv.try_admit(&admit, &ctx);
        drop(admit_pages);
        let (admitted, reserve) = match admit_result {
            Ok(a) => a,
            Err(KvRefusal::Reserves) => {
                let facts = self.row_facts(id);
                debug!(
                    target: "engine::kv_preempt",
                    request_id = id.0,
                    reason = "reserve_gate",
                    replica = facts.replica,
                    victim_kind = facts.kind.label(),
                    x_request_id = facts.x_request_id,
                    "admission would eat the decode reserve; waiting"
                );
                record_extend_oom(KvPreemptReason::ClaimRecycle, facts.kind);
                return Admission::Wait;
            }
            Err(KvRefusal::Seats) => {
                // `seat_free` said otherwise; kept for a manager without it.
                debug!(
                    target: "engine::kv",
                    request_id = id.0,
                    replica,
                    "no free seat; the request waits"
                );
                return Admission::NoSeat;
            }
            Err(KvRefusal::NoRoom) => {
                let facts = self.row_facts(id);
                tracing::info!(
                    target: "engine::kv_preempt",
                    request_id = id.0,
                    prompt_tokens = len,
                    reason = "claim_recycle",
                    replica = facts.replica,
                    victim_kind = facts.kind.label(),
                    x_request_id = facts.x_request_id,
                    "KV admission did not fit; returning the request to the prefill queue"
                );
                record_extend_oom(KvPreemptReason::ClaimRecycle, facts.kind);
                return Admission::Wait;
            }
            Err(KvRefusal::NeverFits) => {
                let detail = format!(
                    "{len} tokens can never fit the KV pool (page size {page}, \
                     max_seq_len {})",
                    self.config.max_seq_len
                );
                warn!(
                    target: "engine::kv_preempt",
                    request_id = id.0,
                    prompt_tokens = len,
                    reason = "footprint_unservable",
                    detail,
                    "KV admission can never fit; failing the request instead of recycling"
                );
                self.end_recompute_wait_of(id, RecomputeWaitOutcome::Rejected);
                self.fail_request(id, StreamError::KvFootprintUnservable(detail));
                self.clear_spec_state(id);
                return Admission::Failed;
            }
            Err(e @ (KvRefusal::BadPrompt | KvRefusal::Duplicate(_))) => {
                warn!(target: "engine::kv", request_id = id.0, "KV admission refused: {e}");
                self.end_recompute_wait_of(id, RecomputeWaitOutcome::Rejected);
                self.fail_request(id, StreamError::KvFootprintUnservable(e.to_string()));
                self.clear_spec_state(id);
                return Admission::Failed;
            }
        };

        // A successful claim ends a recompute wait.
        self.end_recompute_wait_of(id, RecomputeWaitOutcome::Admitted);
        // Seated. Later admissions this round protect its reserve too: what
        // its first step past this chunk would take.
        reserves.push(reserve);
        // Bookkeeping that the legacy path did at its first claim.
        let cached = admitted.cached_tokens as usize;
        let replay_window = self.config.prefix_replay_window;
        self.dp_replicas.entry(id).or_insert(replica as usize);
        {
            let u = self.um();
            u.arrivals.entry(id).or_insert((received_at, id.0));
            u.seats.insert(
                id,
                Seat {
                    replica,
                    bypass,
                    tokens: if bypass { Vec::new() } else { tokens },
                    importing: false,
                    reach: KvGrowReach::NONE,
                    commit_reach: 0,
                },
            );
        }
        if let Some(req) = self.requests.get_mut(id) {
            rewind_to_replay_floor(req, cached, replay_window);
            // The reported figure is the counted admission's, as on MAX.
            if !req.prefix_metrics_emitted
                && let Some(t) = &req.tracker
            {
                t.record_cached_prompt_tokens(cached);
            }
        }
        if deferrals > 0 {
            engine_telemetry::metrics::record_prefix_defer_claim(cached, deferrals);
        }
        let mut tier_pages: Vec<u32> = admitted
            .load
            .as_ref()
            .map_or_else(Vec::new, |l| l.items.iter().map(|i| i.page_index).collect());
        tier_pages.sort_unstable();
        tier_pages.dedup();
        tracing::debug!(
            target: "max.prefix_cache.lookup",
            parent: parent_span,
            request_id = id.0,
            prefix_hit_tokens = cached,
            peer_hit_tokens = admitted.peer_tokens,
            external_hit_tokens = tier_pages.len() * page,
            lookup_tokens = len,
            "prefix-cache admission and hit accounting"
        );
        let prefix_hit = (policy == PrefixCachePolicy::Shared).then_some(PrefixHit {
            cached,
            tier_pages,
            prompt_tokens: len as u64,
        });
        if admitted.load.is_some() || admitted.peer_loading {
            self.um().loading.insert(id, prefix_hit);
            return Admission::Loading;
        }
        if let Some(prefix_hit) = prefix_hit {
            prefix_hit.record_once(&mut self.requests, id, page);
        }
        if self.sim_prefix_tail_decode
            && policy == PrefixCachePolicy::Shared
            && cached + 1 == len
            && self.requests.promote_prefix_tail(id)
        {
            return Admission::Promoted;
        }
        Admission::Seated
    }

    /// The chunk of `token_count` tokens from `id`'s processed depth, cut at
    /// the last page boundary of a prompt that does not end on one, so the
    /// prompt-end rung lands (main's `clamp_prefill_to_state_boundary`). A
    /// `Bypass` request publishes nothing and is never cut.
    pub(super) fn unified_chunk_hint(&self, id: RequestId, token_count: usize) -> usize {
        if self.u().seats.get(&id).is_none_or(|s| s.bypass) {
            return token_count;
        }
        let Some(processed) = self
            .requests
            .get(id)
            .map(|r| r.processed_prompt_tokens + self.prefill_offset(id))
        else {
            return token_count;
        };
        let want_end = u32::try_from(processed + token_count).unwrap_or(u32::MAX);
        let end = self.u().kv.chunk_hint(id, want_end) as usize;
        if end > processed {
            (end - processed).min(token_count)
        } else {
            token_count
        }
    }

    // ------------------------------------------------------------------
    // Growth, victims and the livelock rules (design 3.13)
    // ------------------------------------------------------------------

    /// Undo what `construct_batch` did to dispatch `id`: the row leaves the
    /// batch and its in-flight bookkeeping returns to what it was before this
    /// construct. The request itself is untouched.
    fn unified_undo_row(&mut self, batch: &mut ReadyBatch, id: RequestId) {
        let decodes = batch
            .sequences
            .iter()
            .any(|seq| seq.id == id && !seq.is_prefilling);
        batch.sequences.retain(|seq| seq.id != id);
        // A row re-dispatched under overlap is still in flight from the
        // previous batch; everything else was only in flight through this one.
        let _ = self.undo_dispatch(id, decodes, true);
    }

    /// Hold `id` out of this batch without touching its KV: it retries after
    /// the next retire.
    fn unified_defer_row(&mut self, batch: &mut ReadyBatch, id: RequestId) {
        let prefilling = batch
            .sequences
            .iter()
            .find(|seq| seq.id == id)
            .is_some_and(|seq| seq.is_prefilling);
        // A requeued prompt stays running: its step in flight recycles it.
        let requeued = self.requeued(id).is_some();
        self.unified_undo_row(batch, id);
        if prefilling && !requeued {
            self.requests.recycle_to_prefill(id);
            self.clear_spec_state(id);
        }
    }

    /// Grow every row of `batch` to cover this step (replaces
    /// `run_extend_loop`): rows in arrival order, so the head grows first, and
    /// a row that cannot grow follows the 3.13 rules.
    ///
    /// The decode fast path: a row whose step stays inside the pages it holds
    /// (its seat's grow reach covers the step) would grow nothing, so it skips
    /// the manager: no grow, no demand, no step plan, no lock. Only the rows
    /// crossing a page boundary are priced, planned as one step and grown.
    pub(super) fn unified_grow_loop(&mut self, batch: &mut ReadyBatch, reserve_width: usize) {
        phase!(Phase::SchedKvExtend);
        // Before this step's growth competes for pages: lease a hot region to
        // every decoding request that can hold one (Hybrid HiSparse).
        self.unified_hisparse_lease();
        let mut order = std::mem::take(&mut self.um().grow_order);
        let mut covered = std::mem::take(&mut self.um().grow_covered);
        order.clear();
        covered.clear();
        for seq in &batch.sequences {
            let (_, through, min_q) = self.unified_row_extent(seq, reserve_width);
            match self.u().seats.get(&seq.id) {
                Some(seat) if seat.reach.covers(through, min_q) => {
                    covered.push((seq.id, seat.replica, seq.is_prefilling));
                }
                _ => order.push(seq.id),
            }
        }
        let grew = !order.is_empty();
        if grew {
            self.unified_grow_rows(batch, &mut order, reserve_width);
        } else {
            // No row crosses a page: no step plan, but compaction a refused
            // admission asked for, or a huge page being emptied, still runs.
            // One atomic load per replica while nothing is asked.
            self.unified_service_compaction();
        }
        // A covered row grew trivially: a grow's success bookkeeping, after
        // the slow rows so it lands as it would have in arrival order (a row
        // a slow row's OOM preempted never grew). Nothing to do while no row
        // owes a self-preempt retry and no replica is stuck.
        for &(id, replica, prefilling) in &covered {
            let owes = !prefilling
                && (self.requests.state(id)).is_some_and(|s| s.extend_oom_self_preempts > 0);
            if !owes && self.u().stuck.is_empty() {
                continue;
            }
            if grew && !batch.sequences.iter().any(|s| s.id == id) {
                continue;
            }
            if owes && let Some(s) = self.requests.state_mut(id) {
                s.extend_oom_self_preempts = 0;
            }
            self.um().stuck.remove(&replica);
        }
        let u = self.um();
        u.grow_order = order;
        u.grow_covered = covered;
    }

    /// Run the compaction work each replica's pool has pending
    /// ([`UnifiedKvCache::compaction_pending`]), for a step that plans no grow.
    fn unified_service_compaction(&mut self) {
        for replica in 0..self.u().replicas {
            let replica = u32::try_from(replica).expect("replica index");
            if self.u().kv.compaction_pending(replica) {
                self.u().kv.service_compaction(replica);
            }
        }
    }

    /// Lease a sparse-offload hot region to every decoding request that can
    /// hold one, once per replica, and — under `MACH_HISPARSE_FORCE_RELEASE` —
    /// give up every page it can right after, so a smoke test runs the
    /// hot-buffer path with no real memory pressure. A manager without a
    /// sparse-offload leaf answers both calls with a no-op.
    fn unified_hisparse_lease(&mut self) {
        for replica in 0..self.u().replicas {
            let replica = u32::try_from(replica).expect("replica index");
            let leased = self.u().kv.lease_sparse_hot_regions(replica);
            if leased > 0 {
                debug!(
                    target: "engine::kv_hisparse",
                    replica,
                    leased,
                    "HiSparse leased hot regions"
                );
            }
            if !self.hisparse_force_release {
                continue;
            }
            let freed = self.u().kv.reclaim_sparse(replica, u32::MAX);
            debug!(
                target: "engine::kv_hisparse",
                replica,
                freed_now = freed.freed_now,
                freed_at_retire = freed.freed_at_retire,
                forced = true,
                "HiSparse forced release"
            );
        }
    }

    /// The grow loop over the rows `order` that cross a page boundary.
    fn unified_grow_rows(
        &mut self,
        batch: &mut ReadyBatch,
        order: &mut [RequestId],
        reserve_width: usize,
    ) {
        order.sort_by_key(|id| self.u().arrival_key(*id));
        // Plan the step's merged grow demand once per replica pool, so one
        // row's slack never takes a page a later row of the step needs. A
        // covered row's grow demand is zero, so these rows' merge is the
        // step's.
        let mut step: Vec<Vec<KvDemand>> = vec![Vec::new(); self.u().replicas];
        for seq in batch.sequences.iter().filter(|s| order.contains(&s.id)) {
            let (_, through, min_q) = self.unified_row_extent(seq, reserve_width);
            let replica = self.unified_replica_of(seq.id);
            step[replica as usize].push(self.u().kv.demand_for(
                replica,
                &KvDemandQuery::Grow {
                    id: seq.id,
                    through,
                    min_q,
                },
            ));
        }
        for (replica, demands) in step.iter().enumerate() {
            if !demands.is_empty() {
                let replica = u32::try_from(replica).expect("replica index");
                self.u().kv.begin_step(replica, demands);
            }
        }
        // The replicas no row grows on still run compaction a refused
        // admission asked for, or settle a huge page being emptied.
        for (replica, demands) in step.iter().enumerate() {
            let replica = u32::try_from(replica).expect("replica index");
            if demands.is_empty() && self.u().kv.compaction_pending(replica) {
                self.u().kv.service_compaction(replica);
            }
        }
        for &id in order.iter() {
            // Victims taken since this row's first failed grow, one sample
            // (`max.cache.kv_preemption_victims`) when it grows or leaves.
            let mut victims: Option<usize> = None;
            while let Some(seq) = batch.sequences.iter().find(|s| s.id == id) {
                let current = seq.cached_token_count;
                let prefilling = seq.is_prefilling;
                let (through, through32, min_q) = self.unified_row_extent(seq, reserve_width);
                match self.u().kv.grow_reach(id, through32, min_q) {
                    Ok(reach) => {
                        if let Some(n) = victims.take() {
                            record_kv_preemption_victims(n);
                        }
                        // Only decode-phase success is progress: re-admission
                        // re-succeeds a prefill's own claim and then fails again.
                        if !prefilling && let Some(s) = self.requests.state_mut(id) {
                            s.extend_oom_self_preempts = 0;
                        }
                        let replica = self.unified_replica_of(id);
                        let u = self.um();
                        u.stuck.remove(&replica);
                        if let Some(seat) = u.seats.get_mut(&id) {
                            seat.reach = reach;
                        }
                        break;
                    }
                    Err(KvGrowError::Oom(oom)) => {
                        debug!(
                            target: "engine::kv_preempt",
                            request_id = id.0,
                            leaf = oom.leaf.0,
                            deficit = oom.deficit,
                            "KV grow out of pages"
                        );
                        match self.unified_handle_oom(
                            batch,
                            id,
                            current,
                            through,
                            prefilling,
                            oom.deficit,
                        ) {
                            Oom::Retry => *victims.get_or_insert(0) += 1,
                            // Pages came back without a victim: nothing to
                            // count, and the row grows again.
                            Oom::RetryReleased => {}
                            Oom::Handled => {
                                // A row that gave up its seat ends its episode
                                // with the victims it took, none included; a
                                // held row samples only if it took some.
                                if let Some(n) = victims.take() {
                                    record_kv_preemption_victims(n);
                                } else if !self.unified_seated(id) {
                                    record_kv_preemption_victims(0);
                                }
                                break;
                            }
                        }
                    }
                    Err(KvGrowError::Loading(_)) => {
                        // Its tier load has not landed: not this step.
                        self.unified_defer_row(batch, id);
                        break;
                    }
                    Err(KvGrowError::Unknown(_)) => {
                        // The scheduler thought it seated a request the manager
                        // does not know: a bug, never a reason to run its row.
                        warn!(
                            target: "engine::kv",
                            request_id = id.0,
                            "grow of an unknown request; failing it"
                        );
                        self.unified_undo_row(batch, id);
                        self.fail_request(id, StreamError::KvAdmissionExhausted);
                        break;
                    }
                }
            }
        }
        self.u().kv.end_step();
    }

    /// The extent row `seq` grows to this step: `(through, through as u32,
    /// min_q)`. A widened row writes its whole tail this step; a prefill row
    /// also reserves the drafter's first block or draft loop past its prompt,
    /// and under mixed verify its MAGIC drafts (`prompt_row_reach`).
    ///
    /// `min_q` is the first query of the oldest step that reads the row's
    /// pages. An overlap re-dispatch is bumped past the step still in flight,
    /// whose query starts one position earlier, so its window reclaim keeps
    /// the page that step reads until the step retires.
    pub(super) fn unified_row_extent(
        &self,
        seq: &engine_core::ready_batch::SequenceInfo,
        reserve_width: usize,
    ) -> (usize, u32, u32) {
        let current = seq.cached_token_count;
        let reservation = if seq.is_prefilling {
            // A block-diffusion prefill row's denoiser writes a canvas past
            // the prompt it commits in the same step, so the row's extent
            // covers both — the decode arm's `reserve_width` already does.
            let canvas = self.canvas_width(seq);
            seq.active_tokens.len() + self.prompt_row_reach() + canvas
        } else {
            reserve_width + seq.active_tokens.len().saturating_sub(1)
        };
        // The tokens the steps before this one fed and have not committed: the
        // count already holds this construct's step, which feeds this row's
        // tokens, so a row with nothing else in flight queries from its
        // committed length.
        let launched = if seq.is_prefilling {
            0
        } else {
            (self
                .requests
                .state(seq.id)
                .map_or(0, |s| s.inflight_decodes) as usize)
                .saturating_sub(seq.active_tokens.len())
        };
        // The staged length counts them.
        let committed = current.saturating_sub(launched);
        let through = committed + launched + reservation;
        let min_q = if (!seq.is_prefilling && self.in_flight_prompt(seq.id))
            || self.requeued(seq.id).is_some()
        {
            // A row that joined behind its prefill, or a prompt's next chunk
            // requeued behind its chunk in flight: that step, still in flight,
            // queries from its chunk's start, which it has not yet committed.
            self.requests
                .get(seq.id)
                .map_or(current, |req| req.processed_prompt_tokens)
        } else {
            committed
        };
        (
            through,
            u32::try_from(through).unwrap_or(u32::MAX),
            u32::try_from(min_q).unwrap_or(u32::MAX),
        )
    }

    /// The row `id` could not grow to `through`. Rule 1: preempt the youngest
    /// seated request other than the head (waiting first for retiring
    /// forwards' leases); rule 2: a blocked head raises the barrier; rule 3: a
    /// head that is alone waits for pins and leases, then preempts itself.
    fn unified_handle_oom(
        &mut self,
        batch: &mut ReadyBatch,
        id: RequestId,
        current: usize,
        through: usize,
        prefilling: bool,
        deficit: u32,
    ) -> Oom {
        let replica = self.unified_replica_of(id);
        let reserve = DECODE_RESERVE_PAGES as usize * self.unified.page_size;
        // The head's next need past the blocked step (design 3.13): its next
        // chunk while prompt remains past this one, else the decode reserve. A
        // last chunk's size is no measure of what decode will take.
        let prompt_len = if prefilling {
            self.requests
                .get_seated_or_queued(id)
                .map_or(0, |r| r.prompt_tokens.len())
        } else {
            0
        };
        let next = if prefilling && through < prompt_len {
            (through - current).min(prompt_len - through).max(reserve)
        } else if prefilling {
            reserve
        } else {
            (through - current).max(reserve)
        };
        let u = self.um();
        if u.head(replica) == Some(id) {
            let until = through + next;
            let barrier = &mut u.barriers[replica as usize];
            let keep = barrier.filter(|b| b.head == id);
            *barrier = Some(Barrier {
                head: id,
                until_tokens: keep.map_or(until, |b| b.until_tokens.max(until)),
            });
        }
        // A retiring forward's lease will free pages: the head retries after
        // that retire instead of preempting for pages that are already coming.
        // This is change P's hold against its pending-free ledger, which on
        // the unified pool is the outstanding leases themselves.
        if (!u.leases.is_empty() && !u.flights.is_empty()) || u.draining.contains(&replica) {
            record_kv_hold(KvHoldOutcome::Claimed);
            self.unified_defer_row(batch, id);
            return Oom::Handled;
        }
        // Sparse offload (Hybrid `HiSparse`): give up cold sparse pages from
        // requests that already hold a hot region before preempting a row. A
        // manager without a sparse leaf frees nothing and the preemption path
        // below is unchanged.
        let freed = u.kv.reclaim_sparse(replica, deficit);
        debug!(
            target: "engine::kv_hisparse",
            request_id = id.0,
            replica,
            deficit,
            freed_now = freed.freed_now,
            freed_at_retire = freed.freed_at_retire,
            "HiSparse reclaim on KV grow out of pages"
        );
        if freed.freed_now > 0 {
            // The pages are in the pool: retry the growth this OOM came from
            // instead of taking a victim.
            return Oom::RetryReleased;
        }
        if freed.freed_at_retire > 0 {
            // The pages come back when the launched forward that reads them
            // retires: hold this step, as the outstanding-lease hold does.
            // That retire runs at the next commit, whose seat reach was
            // cached before the reclaim moved the pages, so drop the
            // replica's reaches or the freed pages wait on a skipped commit.
            u.forget_replica_reach(replica);
            record_kv_hold(KvHoldOutcome::SparseRetire);
            self.unified_defer_row(batch, id);
            return Oom::Handled;
        }
        let youngest = u.youngest_non_head(replica);
        let victim = if self.incremental_victims {
            self.cheapest_victim(replica, id)
        } else {
            youngest
        };
        let Some(victim) = victim else {
            return self.unified_alone_and_stuck(batch, id, replica);
        };
        let loading = self.u().loading.contains_key(&victim);
        let facts = self.row_facts(victim);
        let extender = self.row_facts(id);
        info!(
            target: "engine::kv_preempt",
            request_id = id.0,
            victim_id = victim.0,
            reason = "extend_oom_victim",
            decision = "victim",
            replica = facts.replica,
            extender_replica = extender.replica,
            victim_kind = facts.kind.label(),
            recompute_tokens = facts.context_tokens,
            x_request_id = facts.x_request_id,
            extender_x_request_id = extender.x_request_id,
            "KV grow out of pages: preempting the youngest non-head request"
        );
        record_extend_oom(
            if victim == id {
                KvPreemptReason::ExtendOomSelf
            } else {
                KvPreemptReason::ExtendOomVictim
            },
            facts.kind,
        );
        if victim != id
            && let Some(s) = self.requests.state_mut(victim)
        {
            s.extend_oom_victim_preempts += 1;
        }
        self.unified_preempt_request(victim, Some(batch), PreemptKind::Victim);
        if victim == id {
            return Oom::Handled;
        }
        if loading {
            // Its load is cordoned, not cancelled: the pages count as freed
            // only once it drains, so no further victim this tick.
            self.um().draining.insert(replica);
            self.unified_defer_row(batch, id);
            return Oom::Handled;
        }
        Oom::Retry
    }

    /// Incremental output reserve's victim order on `replica`: the seated row
    /// cheapest to recompute (prompt plus generated, then fewer prior KV
    /// preemptions, then the youngest), the extender included unless it is
    /// the head; only rows cheaper than the extender, so a just-landed import,
    /// the costliest row, is the last victim. A row preempted as a victim
    /// twice is protected. When no row qualifies and the extender is the head,
    /// rule 1 (the youngest non-head) keeps the head's progress guarantee.
    fn cheapest_victim(&self, replica: u32, extender: RequestId) -> Option<RequestId> {
        const MAX_INCREMENTAL_VICTIM_PREEMPTS: u32 = 2;
        let u = self.u();
        let head = u.head(replica);
        let cost = |id: RequestId| {
            let (tokens, preemptions) = self
                .requests
                .get_seated_or_queued(id)
                .map(|r| {
                    (
                        r.prompt_tokens.len() + r.generated_tokens.len(),
                        r.kv_preemptions,
                    )
                })
                .unwrap_or_default();
            (tokens, preemptions, std::cmp::Reverse(u.arrival_key(id)))
        };
        let own = cost(extender);
        let cheapest = u
            .seats
            .iter()
            .filter(|(id, s)| {
                s.replica == replica
                    && !s.importing
                    && Some(**id) != head
                    && **id != extender
                    && (self.requests.state(**id)).is_none_or(|s| {
                        s.extend_oom_victim_preempts < MAX_INCREMENTAL_VICTIM_PREEMPTS
                    })
            })
            .map(|(id, _)| (cost(*id), *id))
            .filter(|(key, _)| *key < own)
            .min()
            .map(|(_, id)| id);
        match cheapest {
            Some(victim) => Some(victim),
            None if head == Some(extender) => u.youngest_non_head(replica),
            // The extender is itself the cheapest row: it preempts itself.
            None => Some(extender),
        }
    }

    fn unified_alone_and_stuck(
        &mut self,
        batch: &mut ReadyBatch,
        id: RequestId,
        replica: u32,
    ) -> Oom {
        let now = self.clock.now();
        let wait = self.u().stuck_wait;
        let since = {
            let u = self.um();
            match u.stuck.get(&replica) {
                Some(&(stuck_id, since)) if stuck_id == id => since,
                _ => {
                    u.stuck.insert(replica, (id, now));
                    now
                }
            }
        };
        if now.saturating_duration_since(since) < wait {
            // Every pin and lease that can still free pages gets its chance;
            // the sole request is never failed on the first refusal.
            self.unified_defer_row(batch, id);
            return Oom::Handled;
        }
        self.um().stuck.remove(&replica);
        let facts = self.row_facts(id);
        let retries = {
            let s = self.requests.state_mut(id).expect("stuck row is live");
            s.extend_oom_self_preempts += 1;
            s.extend_oom_self_preempts
        };
        if retries > MAX_EXTEND_OOM_SELF_PREEMPTS {
            self.requests
                .state_mut(id)
                .expect("stuck row is live")
                .extend_oom_self_preempts = 0;
            warn!(
                target: "engine::kv_preempt",
                request_id = id.0,
                reason = "extend_oom_fatal",
                decision = "self",
                replica = facts.replica,
                victim_kind = facts.kind.label(),
                recompute_tokens = 0,
                x_request_id = facts.x_request_id,
                "KV grow: the sole request repeatedly could not grow; failing it"
            );
            record_extend_oom(KvPreemptReason::ExtendOomFatal, facts.kind);
            self.unified_undo_row(batch, id);
            self.fail_request_with_reason(
                id,
                StreamError::KvAdmissionExhausted,
                engine_telemetry::metrics::StreamTerminationReason::KvAdmissionExhausted,
            );
            return Oom::Handled;
        }
        info!(
            target: "engine::kv_preempt",
            request_id = id.0,
            reason = "extend_oom_self",
            decision = "self",
            replica = facts.replica,
            victim_kind = facts.kind.label(),
            recompute_tokens = facts.context_tokens,
            x_request_id = facts.x_request_id,
            "KV grow: the sole request is stuck after the drain; preempting itself"
        );
        record_extend_oom(KvPreemptReason::ExtendOomSelf, facts.kind);
        self.unified_preempt_request(id, Some(batch), PreemptKind::SelfPreempt);
        Oom::Handled
    }

    // ------------------------------------------------------------------
    // Preempt, release, commit
    // ------------------------------------------------------------------

    /// Whether an unretired step carries `id`. Unlike `in_flight`, it keeps a row that an earlier
    /// step's commit cleared there.
    pub(super) fn unified_row_in_flight(&self, id: RequestId) -> bool {
        self.u().flights.iter().any(|f| f.ids.contains(&id))
    }

    pub(super) fn unified_step_in_flight(&self) -> bool {
        !self.u().flights.is_empty()
    }

    /// What the newest step in flight feeds the next one; `None` with none
    /// in flight.
    pub(super) fn step_feed(&self) -> Option<&StepFeed> {
        self.u().flights.last().map(|f| &f.feed)
    }

    /// Whether the next step may carry `id` behind the newest step in flight.
    pub(super) fn chains(&self, id: RequestId) -> bool {
        self.step_feed().is_some_and(|f| f.chains.contains(&id))
    }

    /// The newest step in flight feeds the next one nothing: its rows wait
    /// for its commit. `unfed` marks a step that ran synchronously.
    pub(super) fn unchain_step_in_flight(&mut self, unfed: bool) -> Option<&mut StepFeed> {
        let feed = &mut self.um().flights.last_mut()?.feed;
        feed.chains.clear();
        feed.unfed = unfed;
        Some(feed)
    }

    /// Take ownership of a detached lease: dropped now off the overlap path,
    /// else handed to the next `advance` flush together with the request's
    /// overlap slot, so neither is reused while a forward may still read them.
    ///
    /// Only a request some unretired step stamped can have its pages read by
    /// a forward: one admitted this tick and never dispatched (a victim of the
    /// grow loop, say) gives its pages back at once.
    fn unified_hold_lease(&mut self, id: RequestId, lease: KvLease) {
        let in_flight = self.unified_row_in_flight(id);
        let pages = usize::try_from(lease.pages()).unwrap_or(0);
        if self.overlap_active && in_flight {
            record_kv_release(KvReleasePath::Leased, pages);
            self.clear_inflight_decode(id);
            self.um().leases.push(lease);
            self.u().lease_window.store(true, Ordering::Release);
        } else {
            record_kv_release(KvReleasePath::Immediate, pages);
            // Frees under the manager's lock, which nothing here holds.
            drop(lease);
            self.clear_inflight_decode(id);
        }
    }

    /// The client may reset as soon as it sees the stream end, which comes
    /// before the release; so the window opens first.
    pub(super) fn unified_open_lease_window(&self, id: RequestId) {
        if self.unified_seated(id) {
            self.u().lease_window.store(true, Ordering::Release);
        }
    }

    /// After a release: closed unless a deferred lease still holds pages.
    pub(super) fn unified_settle_lease_window(&self) {
        let u = self.u();
        u.lease_window
            .store(!u.leases.is_empty(), Ordering::Release);
    }

    /// Bring a seat's token mirror up to date with its request.
    fn unified_sync_tokens(&mut self, id: RequestId) {
        let Some(seat) = self.unified.seats.get_mut(&id) else {
            return;
        };
        if seat.bypass {
            return;
        }
        if let Some(req) = self.requests.get_seated_or_queued(id) {
            sync_mirror(&mut seat.tokens, req);
        }
    }

    /// Preempt a seated request (recompute, design 5.4): commit its full
    /// pages, release the rest, and send it back to the queue.
    fn unified_preempt_request(
        &mut self,
        id: RequestId,
        batch: Option<&mut ReadyBatch>,
        kind: PreemptKind,
    ) {
        if let Some(batch) = batch
            && batch.sequences.iter().any(|seq| seq.id == id)
        {
            self.unified_undo_row(batch, id);
        }
        // Gone from every in-flight set, so a result it still owes under
        // overlap is discarded at `advance` (the request is no longer active).
        self.in_flight.remove(&id);
        if let Some(f) = self.um().flights.last_mut() {
            f.feed.chains.remove(&id);
        }
        self.unified_sync_tokens(id);
        let computed = self
            .requests
            .get_seated_or_queued(id)
            .map_or(0, |r| u32::try_from(computed_tokens(r)).unwrap_or(u32::MAX));
        let lease = {
            let u = self.um();
            u.loading.remove(&id);
            let kv = Arc::clone(&u.kv);
            let tokens = u.seats.remove(&id).map(|s| s.tokens).unwrap_or_default();
            let lease = kv.preempt(id, &tokens, computed);
            if let Some(b) = u
                .barriers
                .iter_mut()
                .find(|b| b.is_some_and(|b| b.head == id))
            {
                *b = None;
            }
            lease
        };
        self.unified_hold_lease(id, lease);
        // The request stays alive, but its resume prefill re-acquires the
        // vision refs it reaches; a dispatched batch keeps its own lease.
        self.release_vision_refs(id);
        if !self.requests.preempt_prefill_queued(id) {
            self.requests.preempt(id, PreemptMode::Recompute);
        }
        self.clear_spec_state(id);
        debug!(
            target: "engine::kv_preempt",
            request_id = id.0,
            kind = kind.label(),
            computed,
            "preempted for recompute"
        );
    }

    /// Release a request's KV (finish, cancel, error). The caller commits the
    /// retired forward's pages first on a clean finish (`unified_commit_row`),
    /// so the terminal rung and the full pages publish.
    /// `id`'s last step consumed `extra` tokens past its committed depth
    /// ([`UnifiedKvCache::consumed_past_commit`]); before its release.
    pub(super) fn unified_consumed_past_commit(&mut self, id: RequestId, extra: &[u32]) {
        if self.unified_seated(id) {
            self.u().kv.consumed_past_commit(id, extra);
        }
    }

    pub(super) fn unified_release(&mut self, id: RequestId, why: KvRelease) {
        if !self.unified_seated(id) {
            self.um().arrivals.remove(&id);
            return;
        }
        let lease = {
            let u = self.um();
            u.seats.remove(&id);
            u.loading.remove(&id);
            u.arrivals.remove(&id);
            for b in &mut u.barriers {
                if b.is_some_and(|b| b.head == id) {
                    *b = None;
                }
            }
            u.kv.release(id, why)
        };
        self.unified_hold_lease(id, lease);
    }

    /// Commit what `id`'s retired forward computed: the full pages publish and
    /// the forward's recurrent rungs retire. Between forwards (a finish
    /// outside `advance`) only the pages publish.
    pub(super) fn unified_commit_row(&mut self, id: RequestId) {
        // Per row of every step: one seat lookup and one request lookup, which
        // both syncs the token mirror and reads the computed depth. A row
        // short of its commit reach has no page to publish and no rung to
        // retire, so it skips the manager.
        let u = &mut self.unified;
        let phase = u
            .forward
            .map_or(CommitPhase::Pages, |forward| CommitPhase::Retired {
                forward,
            });
        let Some(seat) = u.seats.get_mut(&id) else {
            return;
        };
        let Some((computed, depth)) = self.requests.get_seated_or_queued(id).map(|r| {
            if !seat.bypass {
                sync_mirror(&mut seat.tokens, r);
            }
            let computed = u32::try_from(computed_tokens(r)).unwrap_or(u32::MAX);
            let len = r.prompt_tokens.len() + r.generated_tokens.len();
            (
                computed,
                computed.min(u32::try_from(len).unwrap_or(u32::MAX)),
            )
        }) else {
            return;
        };
        if depth < seat.commit_reach {
            return;
        }
        seat.commit_reach = u.kv.commit_reach(id, &seat.tokens, computed, phase);
    }

    /// The canvas width a block-diffusion row's query extends past its
    /// active tokens: the denoiser writes the canvas's keys and values into
    /// the slots after the row's commit, so the step's KV inputs must cover
    /// them. Zero for every row of a token engine.
    fn canvas_width(&self, _seq: &engine_core::ready_batch::SequenceInfo) -> usize {
        self.config
            .block_diffusion
            .as_ref()
            .map_or(0, |p| p.contract.canvas_length as usize)
    }

    // ------------------------------------------------------------------
    // Steps
    // ------------------------------------------------------------------

    /// One KV step per DP replica pool for the final rows of `batch`, stamped
    /// with the batch's forward number and attached (replaces the state slot
    /// and copy fields, which stay empty).
    pub(super) fn unified_build_steps(&mut self, batch: &mut ReadyBatch) {
        let forward = batch.batch_id;
        let plan = match batch.spec_plan {
            SpecStepPlan::Verify { k } => {
                // A per-row step may verify up to K drafts of a row, so the
                // stamp and decode view carry the export's width, not the plan's.
                let width = if self.per_row_verify() {
                    self.config.speculation.k
                } else {
                    k
                };
                SpecStepPlan::Verify { k: width }
            }
            other => other,
        };
        let k = match plan {
            SpecStepPlan::Verify { k } => k,
            _ => 0,
        };
        let decode_width = u32::try_from(1 + k).expect("verify width fits u32");
        let u = self.u();
        let mut per_replica: Vec<Vec<BatchRow>> = vec![Vec::new(); u.replicas];
        for seq in &batch.sequences {
            let replica = u
                .seats
                .get(&seq.id)
                .map_or_else(|| self.unified_replica_of(seq.id), |s| s.replica);
            per_replica[replica as usize].push(kv_batch_row(seq, plan, self.canvas_width(seq)));
        }
        let views: Vec<BatchView<'_>> = per_replica
            .iter()
            .map(|rows| BatchView {
                forward,
                rows,
                pad_to: rows.len(),
                decode_width,
            })
            .collect();
        batch.attach_built_kv_steps(u.kv.build_steps(&views, &u.bindings));
        let ids: SmallVec<[RequestId; 32]> = batch.sequences.iter().map(|s| s.id).collect();
        let feed = if self.overlap_active {
            self.device_feed(batch)
        } else {
            StepFeed::default()
        };
        // Depth-1 contract: a step that re-dispatches rows of the step in
        // flight must follow that step's commit, so every row carries at most
        // one un-committed step, as the cache bump and the device feed assume.
        // A re-dispatching step behind any step but the oldest in flight
        // breaks it. `Engine::run`'s overlap loop commits a step before it
        // builds the one after next; this catches any other caller.
        debug_assert!(
            !feed.redispatches
                || self
                    .u()
                    .flights
                    .iter()
                    .skip(1)
                    .all(|f| !f.feed.redispatches),
            "construct_batch re-dispatched an in-flight row twice without an intervening \
             advance()/withdraw_construct() — violates the overlap depth-1 contract (the \
             cache bump assumes one un-committed step)",
        );
        self.um().flights.push(Stamped { forward, ids, feed });
    }

    // ------------------------------------------------------------------
    // Reads
    // ------------------------------------------------------------------

    /// Grow the rows of `batch` for this step.
    pub(super) fn grow_rows(&mut self, batch: &mut ReadyBatch, reserve_width: usize) {
        self.unified_grow_loop(batch, reserve_width);
    }

    /// Free little pages across leaves and replicas.
    pub(super) fn unified_free_pages(&self) -> usize {
        let stats = self.u().kv.stats();
        stats
            .leaves
            .iter()
            .map(|l| usize::try_from(l.pristine).unwrap_or(usize::MAX))
            .fold(0, usize::saturating_add)
    }

    /// How full `replica`'s pool is, in percent: the fullest leaf's held
    /// pages over held plus what it could still take. Cached pages count as
    /// free, as they would evict for a claim.
    pub(super) fn replica_kv_pressure_pct(&self, replica: usize) -> f64 {
        let pages =
            self.u()
                .kv
                .replica_pages(u32::try_from(replica).expect("replica index"), &[], false);
        pages
            .used
            .iter()
            .zip(&pages.headroom)
            .filter(|&(&used, &headroom)| used + headroom > 0)
            .map(|(&used, &headroom)| {
                #[allow(clippy::cast_precision_loss)] // page counts stay far below 2^52
                let pct = used as f64 * 100.0 / (used + headroom) as f64;
                pct
            })
            .fold(0.0, f64::max)
    }

    /// How full `replica`'s pool is, in percent, as MAX's KV-pressure valve
    /// reads it: how many more copies of the pool's joint demand units the
    /// pool can serve, each against the same pristine pool, so every leaf's
    /// demand is charged against the same huge pages and the leaves fill
    /// together or not at all. Cached pages count as free, as they would
    /// evict for a claim.
    pub(super) fn joint_kv_pressure_pct(&self, replica: usize) -> f64 {
        self.u()
            .kv
            .pressure_pct(u32::try_from(replica).expect("replica index"))
    }

    /// The KV-pressure threshold above which a replica runs its decoders
    /// ahead of new prefill (MAX's `TG_PRIORITY_KV_PERCENTAGE`), or `None`
    /// when the explicit valve is off: unset, `0`, or `>= 100`. Unset, the
    /// data-parallel step keeps its separate 90% rule
    /// ([`Scheduler::default_kv_priority_drop`]).
    ///
    /// [`Config::decode_priority_kv_pct`]: engine_core::Config::decode_priority_kv_pct
    pub(super) fn decode_priority_kv_pct(&self) -> Option<f64> {
        let pct = self.config.decode_priority_kv_pct?;
        (pct > 0.0 && pct < 100.0).then_some(pct)
    }

    /// Whether any decode row runs on `replica` (MAX's `tg_reqs`): the rows
    /// whose pages a new prefill would compete with. The one predicate the
    /// relief valve's step drop and admission gate share.
    pub(super) fn unified_replica_decodes(&self, replica: u32) -> bool {
        let u = self.u();
        u.running
            .iter()
            .any(|&(id, _)| u.seats.get(&id).is_some_and(|s| s.replica == replica))
    }

    /// The KV-pressure threshold above which the relief valve holds a
    /// replica's new prefill, and the joint pressure `replica`'s pool reads
    /// now: `None` when the rule is off. The one read both valve sites (the
    /// step drop and the admission gate) share.
    ///
    /// [`Config::decode_priority_kv_pct`]: engine_core::Config::decode_priority_kv_pct
    pub(super) fn valve_read(&self, replica: usize) -> Option<(f64, f64)> {
        let threshold = self.decode_priority_kv_pct()?;
        let pct = self.joint_kv_pressure_pct(replica);
        Some((threshold, pct))
    }

    /// Whether the KV-pressure relief valve holds new prefill on `replica`:
    /// its pool is past [`Config::decode_priority_kv_pct`] while its
    /// decoders run, so a new prompt's pages would come out of what those
    /// decoders still need. MAX's in-flight backfill stop: above the
    /// threshold only prefills that already hold KV continue. MAX applies
    /// the rule per replica whatever the degree, and so does the engine:
    /// a one-replica engine holds new prefill the same way.
    ///
    /// [`Config::decode_priority_kv_pct`]: engine_core::Config::decode_priority_kv_pct
    pub(super) fn decode_priority_holds_new_prefill(&self, replica: usize) -> bool {
        self.valve_read(replica).is_some_and(|(threshold, pct)| {
            self.unified_replica_decodes(u32::try_from(replica).expect("replica index"))
                && pct > threshold
        })
    }

    /// Record pool usage for the per-batch metrics from one `stats()` read and
    /// return `(free, total)` little pages for the batch log line.
    pub(super) fn unified_record_usage(&self) -> (usize, usize) {
        let stats = self.u().kv.stats();
        let total = |l: &engine_core::KvLeafStats| l.pristine + l.active + l.evictable;
        let used: u64 = stats.leaves.iter().map(|l| l.active).sum();
        let all: u64 = stats.leaves.iter().map(total).sum();
        // Occupancy of the whole pool, pristine and evictable huge pages
        // included: each leaf's held little pages as a share of its huge
        // pages (leaves' little pages differ in bytes, so they are not summed).
        #[allow(clippy::cast_precision_loss)]
        let held_huge: f64 = stats
            .leaves
            .iter()
            .filter(|l| total(l) > 0)
            .map(|l| l.active as f64 * l.huge_pages as f64 / total(l) as f64)
            .sum();
        #[allow(clippy::cast_precision_loss)]
        let pct = if stats.huge_pages == 0 {
            0.0
        } else {
            held_huge / stats.huge_pages as f64 * 100.0
        };
        engine_telemetry::metrics::record_kv_cache_usage(used, all, pct);
        // The `max.kv.*` series: gauges as sampled, counters as deltas.
        let prev = self
            .u()
            .last_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(stats.clone());
        stats.record_metrics(prev.as_ref());
        if stats.leaves.len() > 1 {
            for l in &stats.leaves {
                engine_telemetry::metrics::record_kv_class_usage(
                    l.leaf.index(),
                    l.active,
                    total(l),
                );
            }
        }
        let free: u64 = stats.leaves.iter().map(|l| l.pristine).sum();
        (
            usize::try_from(free).unwrap_or(usize::MAX),
            usize::try_from(all).unwrap_or(usize::MAX),
        )
    }

    /// For a driver about to park: advance the tier without blocking, keeping
    /// the events for the next tick. True while a load is outstanding.
    pub(super) fn unified_poll_pending(&self) -> bool {
        let u = self.u();
        // Nothing is left to launch: side-stream peer copies queued since the
        // last step go out now, or a request waiting only for them would wait
        // forever.
        u.kv.issue_peer_copies();
        u.kv.flush_saves();
        let ev = u.kv.poll();
        let mut held = u.events.lock().unwrap_or_else(PoisonError::into_inner);
        held.landed.extend(ev.landed);
        held.failed.extend(ev.failed);
        drop(held);
        // A held export settles only when the connector is polled: keep the
        // outcomes of finished imports for the next drive.
        let polled = u.kv.poll_transfers();
        let mut transfers = u.transfers.lock().unwrap_or_else(PoisonError::into_inner);
        transfers.completed.extend(polled.completed);
        transfers.failed.extend(polled.failed);
        // Outstanding copy fences hold pins that only a later poll releases:
        // an engine that parked now would sit on them until the next request.
        !u.loading.is_empty() || u.kv.transfers_pending() || u.kv.peer_fences_outstanding()
    }

    // ------------------------------------------------------------------
    // Disaggregation (design 3.14)
    // ------------------------------------------------------------------

    /// Validate an import handle against the request's prompt; how many prompt
    /// tokens it delivers.
    pub(super) fn unified_plan_import(
        &self,
        id: RequestId,
        handle: &[u8],
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        self.u().kv.plan_import(id, handle, tokens, images)
    }

    /// Progress the transfer connector and take the imports that finished,
    /// those polled while parked included.
    pub(super) fn unified_poll_transfers(&self) -> Vec<(RequestId, ImportOutcome)> {
        let u = self.u();
        let polled = u.kv.poll_transfers();
        let mut held = u.transfers.lock().unwrap_or_else(PoisonError::into_inner);
        held.completed.extend(polled.completed);
        held.failed.extend(polled.failed);
        let TransferPoll { completed, failed } = std::mem::take(&mut *held);
        completed
            .into_iter()
            .map(|id| (id, ImportOutcome::Landed))
            .chain(
                failed
                    .into_iter()
                    .map(|(id, err)| (id, ImportOutcome::Failed(err))),
            )
            .collect()
    }

    pub(super) fn unified_abort_import(&self, id: RequestId) {
        self.u().kv.abort_import(id);
    }

    pub(super) fn unified_imports_in_flight(&self) -> bool {
        self.u().kv.imports_in_flight()
    }

    /// Whether a cross-replica copy is queued or running, with a request
    /// loading behind it.
    pub(super) fn unified_peer_copies_in_flight(&self) -> bool {
        let u = self.u();
        !u.loading.is_empty() && u.kv.peer_fences_outstanding()
    }

    /// The replicas to try an import of `through` tokens on, best first.
    ///
    /// Rows come first: a replica at its share of the batch seats goes last,
    /// and next to last a replica past the fair-share cap, where it holds
    /// `max(ceil((total rows + 1) / replicas), most rows)` rows or more. EP
    /// dispatch makes every DP step wait for the replica with the most rows,
    /// so while the replicas are uneven an import goes below the busiest. A
    /// replica past either cap stays in the order as a fallback.
    ///
    /// Within each cap tier, the deepest resident prefix (with `reuse`) wins
    /// among the replicas left with nearly the tier's most room once the
    /// import lands, the one holding the prefix landing only the suffix; with
    /// cross-replica copies a peer's pages count as resident, and the replica
    /// holding more of them itself wins a tie. Nearly is an eighth of a pool:
    /// a running row's pages must not outweigh a whole reused prompt. `keys`,
    /// the request's prefix keys, spare hashing the prompt once per replica.
    fn import_replica_order(
        &self,
        tokens: &[u32],
        media: &[MediaHashSpan],
        keys: Option<&[PageKey]>,
        through: u32,
        reuse: bool,
    ) -> Vec<u32> {
        let replicas = u32::try_from(self.u().replicas).unwrap_or(1);
        let mut order: Vec<u32> = (0..replicas).collect();
        if order.len() < 2 {
            return order;
        }
        let kv = &self.u().kv;
        let placed: Vec<ImportPlacement> = order
            .iter()
            .map(|&r| kv.import_placement(r, tokens, media, keys, through, reuse))
            .collect();
        let hits: Vec<u32> = placed.iter().map(|p| p.hit_pages).collect();
        let held: Vec<u32> = placed.iter().map(|p| p.local_hit_pages).collect();
        let room: Vec<u64> = placed.iter().map(|p| p.free_huge_pages).collect();
        let pool = order
            .iter()
            .map(|&r| kv.replica_huge_pages(r))
            .min()
            .unwrap_or(0);
        let band = (pool / 8).max(1);
        let mut rows = vec![0usize; order.len()];
        for &replica in self.dp_replicas.values() {
            rows[replica] += 1;
        }
        let total: usize = rows.iter().sum();
        let fair = (total + 1)
            .div_ceil(order.len())
            .max(rows.iter().copied().max().unwrap_or(0));
        let share = self.config.max_batch_size.div_ceil(order.len());
        let capped = |r: usize| (rows[r] >= share, rows[r] >= fair);
        // The room band measures a replica against the roomiest replica in its
        // own cap tier: one the caps already put behind it cannot set the bar.
        let most: Vec<u64> = (0..order.len())
            .map(|r| {
                (0..order.len())
                    .filter(|&other| capped(other) == capped(r))
                    .map(|other| room[other])
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        order.sort_by_key(|&r| {
            let (hit, room) = (hits[r as usize], room[r as usize]);
            let (at_share, past_fair) = capped(r as usize);
            (
                at_share,
                past_fair,
                room.saturating_add(band) < most[r as usize],
                std::cmp::Reverse(hit),
                // A page a peer copies in is a hit like a local one; of equal
                // hits the replica holding more of it needs no copy (as the
                // binder's tie-break).
                std::cmp::Reverse(held[r as usize]),
                std::cmp::Reverse(room),
            )
        });
        order
    }

    /// Claim landing pages for the planned import of `imported` tokens of
    /// `id`'s prompt and start the transfer into them, on the replica with the
    /// most room that takes it. The request is seated until it is released.
    ///
    /// # Errors
    /// `NoCapacity` when no replica could take it (nothing was claimed); any
    /// other error leaves nothing claimed either.
    #[allow(clippy::too_many_lines)] // one pass over the replicas: gate, claim and seat read together
    pub(super) fn unified_start_import(
        &mut self,
        id: RequestId,
        imported: usize,
    ) -> Result<(usize, &'static str), KvTransferError> {
        self.um().import_refusal = None;
        if self.config.disagg.import_reuse && self.config.enable_prefix_caching {
            self.requests
                .ensure_import_prefix_keys(id, self.unified.page_size);
        }
        let Some((tokens, media, received_at, policy, keys)) =
            self.requests.get_importing(id).map(|req| {
                (
                    req.prompt_tokens
                        .iter()
                        .map(|t| token_u32(*t))
                        .collect::<Vec<u32>>(),
                    req.media_hash_spans().into_vec(),
                    req.received_at,
                    req.prefix_cache_policy,
                    req.prefix_keys.clone().filter(|k| !k.is_empty()),
                )
            })
        else {
            self.note_import_refusal(None, ImportCheck::MissingRequest);
            return Err(KvTransferError::NoCapacity);
        };
        let imported32 = u32::try_from(imported).map_err(|_| KvTransferError::TokenMismatch)?;
        let wants_reuse = self.config.disagg.import_reuse
            && self.config.enable_prefix_caching
            && policy == PrefixCachePolicy::Shared;
        let suffix_reads = self.u().kv.can_reuse_import(id);
        let reuse = wants_reuse && suffix_reads;
        let order = self.import_replica_order(&tokens, &media, keys.as_deref(), imported32, reuse);
        let mut peer_reserves: Vec<Option<Vec<KvDemand>>> = vec![None; self.u().replicas];
        let mut turned_away: SmallVec<[(u32, ImportCheck); 8]> = SmallVec::new();
        for replica in order {
            // The landing pages must leave the running rows' decode reserve
            // alone, as an admission's chunk does. They are priced as the
            // claim below takes them: a local prefill of the same tokens
            // would hold every window page of the prompt.
            let reserves = self.unified_reserve_demands(replica);
            if !reserves.is_empty() {
                let admit = KvAdmit {
                    id,
                    tokens: &tokens,
                    media: &media,
                    through: imported32,
                    replica,
                    tier: None,
                    hint: None,
                };
                let kv = &self.u().kv;
                if !kv.can_admit_import(&admit, keys.as_deref(), reuse, &reserves) {
                    self.note_import_refusal(Some(replica), ImportCheck::CanAdmitImport);
                    turned_away.push((replica, ImportCheck::CanAdmitImport));
                    continue;
                }
            }
            let source_reserves = if reuse {
                self.unified_source_reserves(replica as usize, &mut peer_reserves)
            } else {
                Vec::new()
            };
            match self.u().kv.start_import(
                id,
                &tokens,
                &media,
                imported32,
                replica,
                reuse,
                &reserves,
                &source_reserves,
            ) {
                Ok(reused) => {
                    self.dp_replicas.insert(id, replica as usize);
                    let u = self.um();
                    u.arrivals.entry(id).or_insert((received_at, id.0));
                    u.seats.insert(
                        id,
                        Seat {
                            replica,
                            bypass: false,
                            tokens,
                            importing: true,
                            reach: KvGrowReach::NONE,
                            commit_reach: 0,
                        },
                    );
                    let reason = if !self.config.disagg.import_reuse {
                        "flag_off"
                    } else if !self.config.enable_prefix_caching
                        || policy != PrefixCachePolicy::Shared
                    {
                        "bypass_policy"
                    } else if !suffix_reads {
                        "connector_no_suffix"
                    } else if reused == 0 {
                        "no_hit"
                    } else {
                        "reused"
                    };
                    return Ok((reused as usize, reason));
                }
                Err(KvTransferError::NoCapacity) => {
                    self.note_import_refusal(Some(replica), ImportCheck::AdmitImportReserving);
                    turned_away.push((replica, ImportCheck::AdmitImportReserving));
                }
                Err(e) => return Err(e),
            }
        }
        let ask = ImportAsk {
            id,
            tokens: &tokens,
            media: &media,
            keys: keys.as_deref(),
            reuse,
            imported: imported32,
        };
        self.log_import_refusals(&ask, &turned_away);
        Err(KvTransferError::NoCapacity)
    }

    /// Count a refusal of an import start by `check` on `replica`, and keep
    /// the most telling one for the import's expiry.
    fn note_import_refusal(&mut self, replica: Option<u32>, check: ImportCheck) {
        record_disagg_import_refusal(replica, check.label());
        let held = &mut self.um().import_refusal;
        *held = (*held).max(Some(check));
    }

    /// Log, at most once a second, why every replica refused an import: per
    /// replica the check, the running rows whose decode reserve the landing
    /// pages must leave alone, whether the import would fit without that
    /// reserve, and the pages each leaf could still take with it set aside
    /// and without it.
    fn log_import_refusals(&self, ask: &ImportAsk<'_>, refused: &[(u32, ImportCheck)]) {
        let Some(suppressed) = self.refusal_log.admit("import_refused", Instant::now()) else {
            return;
        };
        let u = self.u();
        let per_replica: Vec<String> = refused
            .iter()
            .map(|&(replica, check)| {
                let queries = self.unified_reserve_queries(replica);
                let reserved = u.kv.replica_pages(replica, &queries, false);
                let unreserved = u.kv.replica_pages(replica, &[], false);
                let seated = u.seats.values().filter(|s| s.replica == replica).count();
                let placed = u.kv.import_placement(
                    replica,
                    ask.tokens,
                    ask.media,
                    ask.keys,
                    ask.imported,
                    ask.reuse,
                );
                let admit = KvAdmit {
                    id: ask.id,
                    tokens: ask.tokens,
                    media: ask.media,
                    through: ask.imported,
                    replica,
                    tier: None,
                    hint: None,
                };
                let fits_without_reserve = u.kv.can_admit_import(&admit, ask.keys, ask.reuse, &[]);
                format!(
                    "replica {replica}: {} running_rows={} seated={seated} \
                     fits_without_reserve={fits_without_reserve} hit_pages={} \
                     huge_pages_left_after_landing={} \
                     headroom_with_reserve={:?} headroom_without_reserve={:?} used={:?}",
                    check.label(),
                    queries.len(),
                    placed.hit_pages,
                    placed.free_huge_pages,
                    reserved.headroom,
                    unreserved.headroom,
                    unreserved.used,
                )
            })
            .collect();
        info!(
            target: "engine::kv",
            request_id = ask.id.0,
            tokens = ask.imported,
            prompt_pages = ask.imported.div_ceil(u32::try_from(u.page_size).unwrap_or(u32::MAX)),
            max_batch_size = self.config.max_batch_size,
            suppressed,
            "every replica refused the import: {}",
            per_replica.join("; ")
        );
    }

    /// The import landed: publish its full pages and make the request a
    /// seated decode row. False when the manager no longer holds the request.
    pub(super) fn unified_commit_import(&mut self, id: RequestId, imported: usize) -> bool {
        let Some(media) = self
            .requests
            .get_importing(id)
            .map(|req| req.media_hash_spans().into_vec())
        else {
            return false;
        };
        let u = self.u();
        let Some(seat) = u.seats.get(&id) else {
            return false;
        };
        let imported = u32::try_from(imported).unwrap_or(u32::MAX);
        let result = u.kv.import(ImportOp {
            id,
            tokens: &seat.tokens,
            media: &media,
            imported,
        });
        match result {
            ImportResult::Imported { .. } => {
                // A decode row from here on: an ordinary head and victim.
                if let Some(seat) = self.um().seats.get_mut(&id) {
                    seat.importing = false;
                }
                true
            }
            ImportResult::Refused(why) => {
                warn!(target: "engine::kv", request_id = id.0, "KV import refused: {why}");
                false
            }
        }
    }

    /// Pin `id`'s pages for a reader and mint the handle to import through.
    pub(super) fn unified_export_handle(
        &self,
        id: RequestId,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        let u = self.u();
        // A Bypass request's pages are salted: no reader could use them.
        if u.seats.get(&id).is_none_or(|s| s.bypass) {
            return Err(KvTransferError::Unsupported);
        }
        u.kv.export_handle(id, tokens, lease, images)
    }
}
