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
//! The per-leaf tier of the unified cache: one byte-moving store per leaf
//! behind the [`TierBackend`] seam (design 4.1 to 4.4).
//!
//! The pool plans everything that has a shape (which pages to ask for, which
//! to load and where, which to save, the cordon, rollback and drain-before-free
//! state machine); this module only moves bytes, and does so per leaf: a lookup
//! is one batched probe per leaf returning a presence mask, a load is one
//! H2D batch per leaf into the plan's pinned landing pages, a save is
//! one coalesced D2H batch per leaf per step. A request's load or a step's
//! save completes, and is reported to the pool, only once every handle of it is
//! terminal (retain until terminal), so the pool never reuses a page a
//! transfer may still touch. A load with a doomed handle is reported early
//! through [`TierBackend::take_doomed`], so its request rolls back at once,
//! and is still retained until terminal.
//!
//! The byte-moving plane is the [`LeafStore`] trait so the whole thing runs
//! against a mock in unit tests: `engine-dkv`'s `ConnectorStore` implements it
//! over the external dKV connectors, and an in-process tier implements it over
//! its own host/disk plane. It lives here, beside [`TierBackend`], so a store
//! needs neither the `dkv` feature nor its NIXL/Tokio dependencies.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::probe::{self, Probe};
use page_hash::PageKey;

use crate::{
    DkvSource, RungSaves, TierBackend, TierCompletion, TouchSources, WritebackHolds,
    pool::{LeafId, LoadId, LoadPlan, ReqId, SaveId, SaveItem, TierPresence, TierQuery, TouchItem},
};

/// Where one transfer stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandleState {
    Pending,
    /// The transfer will not land usefully, but it may still write (a load)
    /// or read (a save) its pages, so it is polled on until it reports
    /// `Landed` or `Failed`. Whatever it then reports, it counts as failed.
    Doomed,
    /// The bytes landed (a save: and the blocks are registered in the store).
    Landed,
    Failed,
}

/// One in-flight transfer (possibly several wire handles behind it).
pub trait StoreHandle: Send {
    /// Advance the transfer without blocking.
    fn poll(&mut self) -> HandleState;

    /// A load's granting instance, when it named one. A handle whose post
    /// finishes after it was returned may name it only once it is terminal.
    fn source(&self) -> Option<Arc<DkvSource>> {
        None
    }

    /// The leading run of the asked pages the transfer posted, when it turned
    /// out shorter than asked. `None` is every page. Read once the handle
    /// reports `Landed`; a store whose post finishes after it returned the
    /// handle reports a short post here instead of as a [`PostFailure`].
    fn posted(&self) -> Option<usize> {
        None
    }

    /// Leading blocks of a load that ended `Failed` which landed whole
    /// anyway, so the pool keeps them. A handle that cannot say reports 0.
    fn landed_before_failure(&self) -> usize {
        0
    }

    /// The landing pages of a load that a remote dKV instance filled rather
    /// than this node's own, read once the handle reports `Landed`, or
    /// `Failed` with a [`landed_before_failure`](Self::landed_before_failure)
    /// run. The pool writes back those it keeps to its own tier. A store with
    /// no remote source reports none.
    fn remote(&self) -> Vec<u32> {
        Vec::new()
    }
}

/// Why a post did not start (or not fully).
pub struct PostFailure {
    pub reason: String,
    /// Blocks posted, a leading run of the post's `hashes` that the pool may
    /// keep once it lands. A store that cannot say reports 0.
    pub posted: usize,
    /// Wire handles that were posted before the failure. They may still be
    /// writing the destination pages, so they are tracked to terminal.
    pub in_flight: Option<Box<dyn StoreHandle>>,
}

impl std::fmt::Debug for PostFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PostFailure")
            .field("reason", &self.reason)
            .field("posted", &self.posted)
            .field("in_flight", &self.in_flight.is_some())
            .finish()
    }
}

/// One leaf's share of a request's lookup, as in
/// [`LeafStore::lookup_hinted`].
#[derive(Debug, Clone, Copy)]
pub struct LeafLookup<'a> {
    pub leaf: LeafId,
    pub hashes: &'a [u64],
    pub page_indices: &'a [u32],
}

/// One leaf's share of a request's load, as in
/// [`LeafStore::post_load_hinted`].
#[derive(Debug, Clone, Copy)]
pub struct LeafPost<'a> {
    pub leaf: LeafId,
    pub hashes: &'a [u64],
    pub page_indices: &'a [u32],
    pub dst: &'a [u32],
}

/// A presence lookup started by [`LeafStore::prefetch_leaves`].
pub trait PendingLookup: Send {
    /// Whether the answer is in, without waiting for it: `true` once
    /// [`wait`](Self::wait) would return without blocking. The admission
    /// cordon polls this rather than the answer itself, so a completed
    /// lookup lets its request admit without anyone first reading the
    /// answer on the engine thread.
    fn ready(&self) -> bool;

    /// The answer, as [`LeafStore::lookup_leaves`] gives it, waiting for it
    /// if it is not in yet.
    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>>;

    /// Give up on the answer without reading it: the lookup is dropped
    /// without [`wait`](Self::wait), so the task behind it (a store with a
    /// runtime of its own) is aborted rather than left stuck on it. A
    /// lookup dropped after its answer was read does not pass through here.
    fn abort(&self) {}
}

/// A lookup answered before it was handed out.
pub struct AnsweredLookup(pub Vec<Option<Vec<bool>>>);

impl PendingLookup for AnsweredLookup {
    fn ready(&self) -> bool {
        true
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        self.0
    }
}

/// The byte-moving plane of one leaf's tier, per DP replica.
///
/// [`LeafTier`] orders a save past a write-back by not polling it until the
/// write-back lands, which orders the store's registers only if a save's
/// blocks publish no earlier than the poll that first sees its copy land,
/// and the saves one replica's polls see land publish in that order. dKV's
/// connector does both, through its one FIFO settle worker per replica.
/// Across replicas the hold orders only the polls.
pub trait LeafStore: Send + Sync {
    /// Which of this cache's rungs the store takes. Read once, when the tier
    /// is attached, through
    /// [`TierBackend::rung_saves`](crate::TierBackend::rung_saves).
    fn rung_saves(&self) -> RungSaves {
        RungSaves::None
    }

    /// Which of `hashes` the tier holds for `leaf`, positionally and past any
    /// gap. `None`: unknown (breaker open, timeout): treated as a miss.
    fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>>;

    /// [`lookup`](Self::lookup) for a request with a dKV cache hint (opaque
    /// bytes naming the peers that already hold its prefix).
    /// `page_indices[i]` is `hashes[i]`'s page index in the request's chain,
    /// ascending and counted from the root, which the hint is checked against.
    /// A store that does not route by hint keeps this default.
    fn lookup_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        hint: Option<&[u8]>,
    ) -> Option<Vec<bool>> {
        let _ = (page_indices, hint);
        self.lookup(replica, leaf, hashes)
    }

    /// [`lookup_hinted`](Self::lookup_hinted) for several leaves of one
    /// request, one answer per ask in ask order. The default asks one leaf at
    /// a time; a store whose leaves answer independently overrides it to ask
    /// them at once.
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| self.lookup_hinted(replica, ask.leaf, ask.hashes, ask.page_indices, hint))
            .collect()
    }

    /// [`lookup_leaves`](Self::lookup_leaves) started without waiting for its
    /// answer. The default answers it now; a store with a runtime of its own
    /// overrides it to run the lookup there.
    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Box<dyn PendingLookup> {
        Box::new(AnsweredLookup(self.lookup_leaves(replica, asks, hint)))
    }

    /// Start the H2D filling little pages `dst` of `leaf` with `hashes[i]`.
    ///
    /// # Errors
    /// Nothing, or only part, was posted. A part is always a leading run of
    /// `hashes`, counted in [`PostFailure::posted`].
    fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure>;

    /// [`post_load`](Self::post_load) for a request with a dKV cache hint: the
    /// load re-probes the same peers the hinted lookup answered from.
    /// `page_indices` are as in [`lookup_hinted`](Self::lookup_hinted).
    ///
    /// # Errors
    /// Nothing, or only part, was posted. A part is always a leading run of
    /// `hashes`, counted in [`PostFailure::posted`].
    fn post_load_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        dst: &[u32],
        hint: Option<&[u8]>,
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        let _ = (page_indices, hint);
        self.post_load(replica, leaf, hashes, dst)
    }

    /// [`post_load_hinted`](Self::post_load_hinted) for several leaves of one
    /// request, one result per load in load order, each under that method's
    /// contract.
    ///
    /// The default posts one leaf at a time. Once a leaf posts short, no leaf
    /// can be kept at or past the first page it left unposted, so each later
    /// leaf posts only its pages below that one and reports the rest unposted.
    /// A store whose leaves post independently overrides this to post them at
    /// once. It then posts every page, and the pool releases a page that
    /// lands past the joint depth.
    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        let mut reach = u32::MAX;
        let mut out = Vec::with_capacity(loads.len());
        for load in loads {
            let n = load.page_indices.partition_point(|&p| p < reach);
            let posted = if n == 0 {
                Err(PostFailure {
                    reason: "past a short leaf's reach".to_owned(),
                    posted: 0,
                    in_flight: None,
                })
            } else {
                self.post_load_hinted(
                    replica,
                    load.leaf,
                    &load.hashes[..n],
                    &load.page_indices[..n],
                    &load.dst[..n],
                    hint,
                )
            };
            let posted = match posted {
                Ok(h) if n < load.dst.len() => Err(PostFailure {
                    reason: "past a short leaf's reach".to_owned(),
                    posted: n,
                    in_flight: Some(h),
                }),
                Err(mut f) => {
                    f.posted = f.posted.min(n);
                    if let Some(&p) = load.page_indices.get(f.posted) {
                        reach = reach.min(p);
                    }
                    Err(f)
                }
                ok => ok,
            };
            out.push(posted);
        }
        out
    }

    /// Start the D2H of little pages `src` of `leaf` as blocks `hashes[i]`.
    /// `placement_keys[i]` names the request that first published block `i`,
    /// so a store that spreads blocks over regions can keep each key's blocks
    /// in one.
    ///
    /// # Errors
    /// Nothing, or only part, was posted.
    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure>;

    /// Refresh the recency of `leaf`'s blocks `hashes` (one request's
    /// sequence, root first), here and at `sources`. Detached: never waits.
    fn touch(&self, replica: u32, leaf: LeafId, hashes: &[u64], sources: &[Arc<DkvSource>]) {
        let _ = (replica, leaf, hashes, sources);
    }

    /// Whether one [`touch`](Self::touch) refreshes every leaf the store
    /// serves, so a released request needs it once rather than once per leaf.
    fn touch_refreshes_every_leaf(&self) -> bool {
        false
    }

    /// Drop every block the store holds, for a prefix cache reset. A store
    /// that other engines share (dKV) keeps the default, which drops nothing.
    fn reset_prefix_cache(&self) {}
}

struct LoadRec {
    replica: u32,
    id: LoadId,
    req: ReqId,
    handles: Vec<(LeafId, Box<dyn StoreHandle>)>,
    /// Per leaf of the plan, the leading blocks posted, zeroed if its handle
    /// fails: what a failed load reports as landed.
    posted: Vec<(LeafId, u32)>,
    /// Per leaf, the instances that granted the posted blocks.
    sources: TouchSources,
    /// Per leaf, the landing pages a remote dKV instance filled.
    remote: Vec<(LeafId, Vec<u32>)>,
    failed: bool,
    /// A handle reported `Doomed`. The whole round then lands nothing, since
    /// a doomed handle and its siblings may have read from the same stale peer.
    doomed: bool,
    /// The pool was told, through `take_doomed`.
    doom_reported: bool,
}

impl LoadRec {
    fn doom(&mut self) {
        self.doomed = true;
        self.failed = true;
        for slot in &mut self.posted {
            slot.1 = 0;
        }
    }

    /// Settles a handle that landed: a short post keeps only its leading run,
    /// a source the handle named late is kept for the touch, and the pages a
    /// remote instance filled are kept for the write-back.
    fn landed(&mut self, leaf: LeafId, h: &dyn StoreHandle) {
        if let Some(n) = h.posted() {
            self.failed = true;
            if let Some(slot) = self.posted.iter_mut().find(|(l, _)| *l == leaf) {
                slot.1 = slot.1.min(u32::try_from(n).unwrap_or(0));
            }
        }
        self.keep_remote(leaf, h);
        if let Some(source) = h.source()
            && !self
                .sources
                .iter()
                .any(|(l, s)| *l == leaf && Arc::ptr_eq(s, &source))
        {
            self.sources.push((leaf, source));
        }
    }

    /// Keeps the pages a remote instance filled for the write-back.
    fn keep_remote(&mut self, leaf: LeafId, h: &dyn StoreHandle) {
        let remote = h.remote();
        if !remote.is_empty() {
            self.remote.push((leaf, remote));
        }
    }

    fn set_posted(&mut self, leaf: LeafId, n: usize) {
        if let Some(slot) = self.posted.iter_mut().find(|(l, _)| *l == leaf) {
            // A count past `u32` is no leading run the pool could have asked
            // for, so it keeps nothing.
            slot.1 = u32::try_from(n).unwrap_or(0);
        }
    }

    /// The completion once every handle is terminal.
    fn completion(&self) -> TierCompletion {
        TierCompletion::Load {
            replica: self.replica,
            id: self.id,
            ok: !self.failed,
            landed: if self.failed {
                self.posted.clone()
            } else {
                Vec::new()
            },
            remote: self.remote.clone(),
        }
    }
}

struct SaveRec {
    replica: u32,
    leaf: u16,
    ids: Vec<SaveId>,
    handle: Box<dyn StoreHandle>,
    /// The handle reported `Doomed`, so the save fails however it ends.
    doomed: bool,
    hold: Hold,
    /// When it was posted behind a write-back, until it is first polled.
    held_since: Option<Instant>,
    /// The runs it counts in [`WritebackHolds`]: its write-backs' runs, or
    /// its run behind its block, unless a batch of the same flush on an
    /// earlier leaf counts them.
    runs: u32,
}

/// How a posted save takes part in the write-back hold.
#[derive(Default)]
struct Hold {
    /// The blocks it saves that the saves past them in their chains wait for:
    /// a write-back's, and those of the saves that follow one, posted with it
    /// or held behind it. A plain save on another chain holds nothing, even
    /// in the same batch.
    holding: Vec<u64>,
    /// Until when it holds the saves past `holding` and waits on `behind`,
    /// the tier's hold from its post.
    until: Option<Instant>,
    /// The block before its pages in their chains that a write-back, or a
    /// save held behind one, had yet to publish when it was posted. It is not
    /// polled while that block is unpublished, since a poll that sees its
    /// copy land registers it, and it holds the saves past it until it lands.
    behind: Option<u64>,
}

impl SaveRec {
    /// Whether its `holding` blocks still hold back the saves past them.
    fn holds(&self, now: Instant) -> bool {
        self.hold.until.is_some_and(|until| now < until)
    }
}

#[derive(Clone, Copy)]
struct Staged {
    id: SaveId,
    hash: u64,
    src: u32,
    parent: Option<u64>,
    writeback: bool,
    placement_key: u64,
}

/// A run count as [`SaveRec::runs`] keeps it.
fn count(runs: usize) -> u32 {
    u32::try_from(runs).unwrap_or(u32::MAX)
}

/// Where a staged save posts, by the holds on its chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// In its leaf's batch. `holds` when it is a write-back or follows one in
    /// that batch, so the saves staged past it later wait for it.
    Free { holds: bool },
    /// Behind this unpublished block, in one batch with the other saves that
    /// wait on it.
    Behind(u64),
}

/// Places one leaf's staged saves, `(replica, save)` on every replica, given
/// which blocks the posted saves still hold. A save waits on the first such
/// block its chain meets, through any staged saves before it, whatever order
/// they were staged in. A staged save on another replica that holds or waits
/// is such a block too, since it posts in another batch.
fn place(items: &[(u32, Staged)], unpublished: impl Fn(u64) -> bool) -> Vec<Placement> {
    let on_replica: HashMap<(u32, u64), usize> = items
        .iter()
        .enumerate()
        .map(|(i, (r, s))| ((*r, s.hash), i))
        .collect();
    let anywhere: HashMap<u64, usize> = items
        .iter()
        .enumerate()
        .rev()
        .map(|(i, (_, s))| (s.hash, i))
        .collect();
    // The staged save before `i` in its chain, its own replica's first.
    let up = |i: usize| {
        let (r, s) = items[i];
        let parent = s.parent?;
        on_replica
            .get(&(r, parent))
            .or_else(|| anywhere.get(&parent))
            .copied()
    };
    let mut placed: Vec<Option<Placement>> = vec![None; items.len()];
    let mut visited = vec![false; items.len()];
    for start in 0..items.len() {
        // Up through the staged saves before it not yet placed, then placed
        // root first, so each one's parent is placed before it.
        let mut path = Vec::new();
        let mut cur = start;
        while !visited[cur] {
            visited[cur] = true;
            path.push(cur);
            match up(cur) {
                Some(next) => cur = next,
                None => break,
            }
        }
        for &i in path.iter().rev() {
            let (replica, item) = items[i];
            let free = Placement::Free {
                holds: item.writeback,
            };
            let same_replica = |j: usize| items[j].0 == replica;
            placed[i] = Some(match item.parent {
                Some(parent) if unpublished(parent) => Placement::Behind(parent),
                Some(parent) => match up(i).and_then(|j| placed[j].map(|p| (j, p))) {
                    Some((j, Placement::Free { holds })) if same_replica(j) => Placement::Free {
                        holds: holds || item.writeback,
                    },
                    Some((j, behind @ Placement::Behind(_))) if same_replica(j) => behind,
                    Some((_, Placement::Free { holds: false })) | None => free,
                    Some(_) => Placement::Behind(parent),
                },
                None => free,
            });
        }
    }
    placed
        .into_iter()
        .map(|p| p.unwrap_or(Placement::Free { holds: false }))
        .collect()
}

/// How long a write-back, or a save held behind one, holds the saves past it
/// in their chains. Past it they register unordered, which costs only the
/// brief hole the hold exists to close, while holding them for good would pin
/// their pages for good: a save that never lands, as a doomed one may not,
/// would hold every save past it. MAX's value
/// (`_PEER_WRITEBACK_HOLD_TIMEOUT_S`), which MAX puts on write-backs alone;
/// dKV keeps an unregistered block far longer than this.
const WRITEBACK_HOLD: Duration = Duration::from_secs(4);

/// One leaf's share of a load plan: each block's hash, chain page index and
/// landing page.
#[derive(Default)]
struct LeafLoad {
    hashes: Vec<u64>,
    page_indices: Vec<u32>,
    dst: Vec<u32>,
}

#[derive(Default)]
struct State {
    loads: Vec<LoadRec>,
    saves: Vec<SaveRec>,
    /// Saves staged since the last flush, per (replica, leaf).
    staged: BTreeMap<(u32, u16), Vec<Staged>>,
    /// Completions decided without waiting for a handle (a refused post).
    ready: Vec<TierCompletion>,
    /// Instances that supplied each request's landed loads, until its touch.
    sources: BTreeMap<(u32, ReqId), TouchSources>,
    holds: WritebackHolds,
}

impl State {
    /// The blocks, per leaf, that a save posted now waits on: those a
    /// write-back, or a save posted behind one, has yet to publish, on any
    /// replica.
    fn unpublished(&self, now: Instant) -> HashSet<(u16, u64)> {
        self.saves
            .iter()
            .filter(|rec| rec.holds(now))
            .flat_map(|rec| rec.hold.holding.iter().map(|&hash| (rec.leaf, hash)))
            .collect()
    }
}

/// The [`TierBackend`] over per-leaf connectors.
pub struct LeafTier<S: LeafStore> {
    store: S,
    /// Per pool leaf: whether it has a connector (everything but `Scratch`).
    cacheable: Vec<bool>,
    state: Mutex<State>,
    /// How long a write-back, or a save held behind one, holds the saves past
    /// it: [`WRITEBACK_HOLD`] unless set.
    hold: Duration,
    /// Lookups started ahead of their request's admission, by request.
    prefetched: Mutex<HashMap<ReqId, Prefetched>>,
    /// Requests whose lookup the tier was asked and whose answer it still
    /// owes, entry or not: one whose entry is gone (nothing to ask, or pruned
    /// past [`PREFETCH_KEPT`]) is served as a miss, never looked up again on
    /// the engine thread.
    asked: Mutex<HashSet<ReqId>>,
    /// Asked requests whose entry was pruned past [`PREFETCH_KEPT`] while
    /// they stayed queued: the scheduler asks them again
    /// ([`TierBackend::prefetch_stale`]) rather than serve them as a miss.
    pruned: Mutex<HashSet<ReqId>>,
    /// How old a prefetched answer may be and still answer an admission:
    /// [`PREFETCH_FRESH`] unless a test shrank it.
    fresh: Duration,
    /// How long an entry is kept before it is pruned: [`PREFETCH_KEPT`]
    /// unless a test shrank it.
    kept: Duration,
    /// The bound the scheduler enforces on unanswered lookups
    /// (`max_pending_tier_lookups`), set through
    /// [`TierBackend::set_lookup_bound`]: `0`, the default, is unbounded.
    /// It only caps how many lookups are in flight: an admission never
    /// looks up on the engine thread, bound or not.
    bound: AtomicUsize,
    lookups_given_up: AtomicU64,
    /// The clock the prefetch ages and the save holds read: `Instant::now`
    /// unless set.
    clock: TierClock,
}

/// A clock [`LeafTier`] reads in place of `Instant::now`.
pub type TierClock = Box<dyn Fn() -> Instant + Send + Sync>;

/// How old a prefetched answer may be and still answer an admission. dKV
/// rarely drops a block this soon; a block it did drop fails its load, and the
/// request recomputes it. A lookup out this long is given up on, as MAX gives
/// up on one past `_CONNECTOR_LOOKUP_TIMEOUT_S`: its handle is handed back and
/// the request served as a cache miss, so a lookup that never answers holds
/// its request no longer than this.
const PREFETCH_FRESH: Duration = Duration::from_secs(5);
/// How long a prefetch whose request was never admitted is kept.
const PREFETCH_KEPT: Duration = Duration::from_secs(30);

/// One request's prefetched lookup and what it asked.
struct Prefetched {
    replica: u32,
    /// The query's chain keys: an answer counts only for pages whose keys
    /// are still the admission's.
    keys: Vec<PageKey>,
    /// The pages each leaf asked, in the order the answer's masks follow.
    leaves: Vec<(LeafId, Vec<u32>)>,
    answer: Prefetch,
    at: Instant,
}

enum Prefetch {
    Pending(PendingHandle),
    Answered(Vec<Option<Vec<bool>>>),
}

/// A prefetched lookup's outstanding task, aborted when it is dropped
/// without its answer being read: a lookup given up on must not stay stuck
/// on the store's runtime, as a hung dKV would pile the tasks of lookups
/// that timed out and were re-asked.
struct PendingHandle(Option<Box<dyn PendingLookup>>);

impl PendingHandle {
    fn new(task: Box<dyn PendingLookup>) -> Self {
        Self(Some(task))
    }

    fn ready(&self) -> bool {
        self.0.as_ref().is_some_and(|task| task.ready())
    }

    /// The answer, waiting for it. The task is taken first, so dropping the
    /// handle after does not abort it.
    fn wait(mut self) -> Vec<Option<Vec<bool>>> {
        match self.0.take() {
            Some(task) => task.wait(),
            None => Vec::new(),
        }
    }
}

impl Drop for PendingHandle {
    fn drop(&mut self) {
        if let Some(task) = &self.0 {
            task.abort();
        }
    }
}

impl Prefetched {
    /// What this answer says of `query`'s asks: a page counts as present only
    /// if the tier held it and the chain up to it is unchanged. The second
    /// half says whether the answer covers every page asked: a page of the
    /// unchanged chain this lookup did not ask is a miss in the first half
    /// and `false` in the second, so the caller decides — ask the tier
    /// itself, as today's admission does, or ask it again in the background,
    /// as a bounded one does.
    fn presence(&self, masks: &[Option<Vec<bool>>], query: &TierQuery) -> (TierPresence, bool) {
        let same = self
            .keys
            .iter()
            .zip(&query.keys)
            .take_while(|(a, b)| a == b)
            .count();
        let mut out = TierPresence::default();
        let mut covered = true;
        for ask in &query.asks {
            let asked = ask.pages.iter().filter(|&&p| (p as usize) < same);
            let Some(((_, pages), mask)) = self
                .leaves
                .iter()
                .zip(masks)
                .find(|((leaf, _), _)| *leaf == ask.leaf)
            else {
                if asked.count() > 0 {
                    covered = false;
                }
                continue;
            };
            // An unanswered leaf is a miss, as a lookup made now treats it.
            let mask = mask.as_ref().filter(|m| m.len() == pages.len());
            for &page in asked {
                match pages.binary_search(&page) {
                    Ok(i) => {
                        if mask.is_some_and(|m| m[i]) {
                            out.set(ask.leaf, page);
                        }
                    }
                    Err(_) => covered = false,
                }
            }
        }
        (out, covered)
    }
}

impl<S: LeafStore> LeafTier<S> {
    /// `cacheable[l]` says whether leaf `l` has a connector.
    pub fn new(store: S, cacheable: Vec<bool>) -> Self {
        Self {
            store,
            cacheable,
            state: Mutex::new(State::default()),
            hold: WRITEBACK_HOLD,
            prefetched: Mutex::new(HashMap::new()),
            asked: Mutex::new(HashSet::new()),
            pruned: Mutex::new(HashSet::new()),
            fresh: PREFETCH_FRESH,
            kept: PREFETCH_KEPT,
            bound: AtomicUsize::new(0),
            lookups_given_up: AtomicU64::new(0),
            clock: Box::new(Instant::now),
        }
    }

    /// Holds the saves past a write-back for `hold` rather than
    /// [`WRITEBACK_HOLD`], for a caller that cannot pick the time its polls
    /// run at.
    #[must_use]
    pub fn with_writeback_hold(mut self, hold: Duration) -> Self {
        self.hold = hold;
        self
    }

    /// Lets a prefetched answer be at most `fresh` old, rather than
    /// [`PREFETCH_FRESH`]: a test seam for tests that cannot wait out the
    /// real window.
    #[must_use]
    pub fn with_prefetch_fresh(mut self, fresh: Duration) -> Self {
        self.fresh = fresh;
        self
    }

    /// [`PREFETCH_KEPT`]: a test seam like [`Self::with_prefetch_fresh`].
    #[must_use]
    pub fn with_prefetch_kept(mut self, kept: Duration) -> Self {
        self.kept = kept;
        self
    }

    fn pruned(&self) -> std::sync::MutexGuard<'_, HashSet<ReqId>> {
        self.pruned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Drops entries past [`PREFETCH_KEPT`] and notes the ones
    /// pruned so they are asked again if their request is still queued.
    /// Reads `clock` rather than `Instant::now` for how old a prefetched
    /// lookup is and how long a save has been held, for a caller that runs
    /// in virtual time.
    #[must_use]
    pub fn with_clock(mut self, clock: TierClock) -> Self {
        self.clock = clock;
        self
    }

    fn now(&self) -> Instant {
        (self.clock)()
    }

    /// How long ago `at` was on the tier's clock.
    fn age(&self, at: Instant) -> Duration {
        self.now().saturating_duration_since(at)
    }

    fn prune_prefetched(&self) {
        let mut gone = Vec::new();
        self.prefetched().retain(|req, p| {
            let keep = self.age(p.at) < self.kept;
            if !keep {
                gone.push(*req);
            }
            keep
        });
        if !gone.is_empty() {
            self.pruned().extend(gone);
        }
    }

    fn asked(&self) -> std::sync::MutexGuard<'_, HashSet<ReqId>> {
        self.asked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn bound(&self) -> usize {
        self.bound.load(Ordering::Acquire)
    }

    fn serves(&self, leaf: LeafId) -> bool {
        self.cacheable.get(leaf.index()).copied().unwrap_or(false)
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("leaf tier state poisoned")
    }

    fn prefetched(&self) -> std::sync::MutexGuard<'_, HashMap<ReqId, Prefetched>> {
        self.prefetched
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Per leaf the store serves, the committed pages `query` asks and their
    /// hashes, in ask order.
    fn leaf_asks(&self, query: &TierQuery) -> Vec<(LeafId, Vec<u32>, Vec<u64>)> {
        let mut leaves = Vec::new();
        for ask in &query.asks {
            if !self.serves(ask.leaf) {
                continue;
            }
            let pages: Vec<u32> = ask
                .pages
                .iter()
                .copied()
                .filter(|p| {
                    query
                        .keys
                        .get(*p as usize)
                        .is_some_and(|k| !k.is_uncommitted())
                })
                .collect();
            if pages.is_empty() {
                continue;
            }
            let hashes: Vec<u64> = pages
                .iter()
                .map(|p| query.keys[*p as usize].as_u64())
                .collect();
            leaves.push((ask.leaf, pages, hashes));
        }
        leaves
    }

    /// Loads and saves still tracked (posted or staged), for shutdown drains
    /// and tests.
    #[must_use]
    pub fn in_flight(&self) -> (usize, usize) {
        let st = self.state();
        (
            st.loads.len(),
            st.saves.len() + st.staged.values().map(Vec::len).sum::<usize>(),
        )
    }

    /// The store, for an owner that acts on it once the tier is attached,
    /// such as the driver arming dKV's deferred-attach watch.
    #[must_use]
    pub fn store(&self) -> &S {
        &self.store
    }

    /// [`TierBackend::flush_saves`] at `now`. The saves whose chain meets a
    /// block that a write-back, or a save behind one, has yet to publish are
    /// posted apart from the rest of their leaf's batch, one batch per such
    /// block, so only they wait, and each only on its own block. That block
    /// may be posted on another replica, or still staged there.
    fn flush_saves_at(&self, replica: u32, now: Instant) {
        let (staged, others, unpublished) = {
            let mut st = self.state();
            let keys: Vec<(u32, u16)> = st
                .staged
                .range((replica, 0)..=(replica, u16::MAX))
                .map(|(k, _)| *k)
                .collect();
            if keys.is_empty() {
                return;
            }
            let staged: Vec<(u16, Vec<Staged>)> = keys
                .into_iter()
                .filter_map(|k| st.staged.remove(&k).map(|v| (k.1, v)))
                .collect();
            let unpublished = st.unpublished(now);
            // Without a write-back in flight or staged, nothing is held, and
            // the other replicas' saves need not be read.
            let others: Vec<(u16, u32, Staged)> = if unpublished.is_empty()
                && !staged.iter().flat_map(|(_, v)| v).any(|s| s.writeback)
                && !st.staged.values().flatten().any(|s| s.writeback)
            {
                Vec::new()
            } else {
                st.staged
                    .iter()
                    .flat_map(|(&(r, leaf), v)| v.iter().map(move |s| (leaf, r, *s)))
                    .collect()
            };
            (staged, others, unpublished)
        };
        // Runs counted so far, by the block a held run waits on and by the
        // last block of a write-back's run, which every leaf shares.
        let mut counted_behind = HashSet::new();
        let mut counted_tips = HashSet::new();
        for (leaf, items) in staged {
            let mine = items.len();
            let all: Vec<(u32, Staged)> = items
                .iter()
                .map(|s| (replica, *s))
                .chain(
                    others
                        .iter()
                        .filter(|(l, _, _)| *l == leaf)
                        .map(|&(_, r, s)| (r, s)),
                )
                .collect();
            let mut placed = place(&all, |parent| unpublished.contains(&(leaf, parent)));
            placed.truncate(mine);
            let mut free = Vec::new();
            let mut holding = Vec::new();
            let mut behind: Vec<(u64, Vec<Staged>)> = Vec::new();
            for (item, placement) in items.into_iter().zip(placed) {
                match placement {
                    Placement::Free { holds } => {
                        if holds {
                            holding.push(item.hash);
                        }
                        free.push(item);
                    }
                    Placement::Behind(block) => {
                        match behind.iter_mut().find(|(b, _)| *b == block) {
                            Some((_, run)) => run.push(item),
                            None => behind.push((block, vec![item])),
                        }
                    }
                }
            }
            let until = (!holding.is_empty()).then(|| now + self.hold);
            let follows: HashSet<u64> = free
                .iter()
                .filter(|s| holding.contains(&s.hash))
                .filter_map(|s| s.parent)
                .collect();
            let tips = holding
                .iter()
                .filter(|h| !follows.contains(h) && counted_tips.insert(**h))
                .count();
            let hold = Hold {
                holding,
                until,
                behind: None,
            };
            self.post_saves(replica, leaf, &free, hold, count(tips), now);
            for (block, run) in behind {
                let hold = Hold {
                    holding: run.iter().map(|s| s.hash).collect(),
                    until: Some(now + self.hold),
                    behind: Some(block),
                };
                let runs = u32::from(counted_behind.insert(block));
                self.post_saves(replica, leaf, &run, hold, runs, now);
            }
        }
    }

    /// Posts one batch of a leaf's saves under `hold`, counting `runs`.
    fn post_saves(
        &self,
        replica: u32,
        leaf: u16,
        items: &[Staged],
        hold: Hold,
        runs: u32,
        now: Instant,
    ) {
        if items.is_empty() {
            return;
        }
        let hashes: Vec<u64> = items.iter().map(|s| s.hash).collect();
        let src: Vec<u32> = items.iter().map(|s| s.src).collect();
        let ids: Vec<SaveId> = items.iter().map(|s| s.id).collect();
        let placement_keys: Vec<u64> = items.iter().map(|s| s.placement_key).collect();
        let held_since = hold.behind.is_some().then_some(now);
        let posted = self
            .store
            .post_save(replica, LeafId(leaf), &hashes, &src, &placement_keys);
        let mut st = self.state();
        let handle = match posted {
            Ok(handle) => handle,
            // A partial post still reads the pages: track it, report the
            // failure when it settles.
            Err(PostFailure {
                in_flight: Some(handle),
                ..
            }) => Box::new(Failing(handle)),
            Err(_) => {
                st.ready
                    .extend(ids.into_iter().map(|id| TierCompletion::Save {
                        replica,
                        id,
                        ok: false,
                    }));
                return;
            }
        };
        st.saves.push(SaveRec {
            replica,
            leaf,
            ids,
            handle,
            doomed: false,
            hold,
            held_since,
            runs,
        });
    }

    /// [`TierBackend::poll`] at `now`. A save held behind a block is polled
    /// once the save that holds it has landed, in this poll if that save was
    /// posted before it, otherwise in the next.
    fn poll_at(&self, now: Instant) -> Vec<TierCompletion> {
        let mut st = self.state();
        let mut out = std::mem::take(&mut st.ready);
        let loads = std::mem::take(&mut st.loads);
        for mut rec in loads {
            let mut pending = Vec::new();
            for (leaf, mut h) in std::mem::take(&mut rec.handles) {
                match h.poll() {
                    HandleState::Pending => pending.push((leaf, h)),
                    HandleState::Doomed => {
                        rec.doom();
                        pending.push((leaf, h));
                    }
                    HandleState::Landed => rec.landed(leaf, h.as_ref()),
                    HandleState::Failed => {
                        rec.failed = true;
                        let kept = h.landed_before_failure();
                        rec.set_posted(leaf, kept);
                        if kept > 0 {
                            rec.keep_remote(leaf, h.as_ref());
                        }
                    }
                }
            }
            if pending.is_empty() {
                out.push(rec.completion());
                // A short load's pool keeps what each leaf landed, so a leaf
                // that landed any of its run keeps its source for the touch.
                let landed: TouchSources = rec
                    .sources
                    .into_iter()
                    .filter(|(leaf, _)| rec.posted.iter().any(|(l, n)| l == leaf && *n > 0))
                    .collect();
                if !landed.is_empty() {
                    st.sources
                        .entry((rec.replica, rec.req))
                        .or_default()
                        .extend(landed);
                }
            } else {
                // Retain the round until every handle is terminal: a sibling
                // that failed does not free pages another may still write.
                rec.handles = pending;
                st.loads.push(rec);
            }
        }
        let saves = std::mem::take(&mut st.saves);
        // Read before polling, since a save posted later, on another replica,
        // may hold the block one posted earlier waits on.
        let mut unpublished: HashSet<(u16, u64)> = saves
            .iter()
            .filter(|rec| rec.holds(now))
            .flat_map(|rec| rec.hold.holding.iter().map(|&hash| (rec.leaf, hash)))
            .collect();
        for mut rec in saves {
            let expired = rec.hold.until.is_some_and(|until| now >= until);
            if expired {
                rec.hold.until = None;
            }
            // Its own deadline is never before its block's, so a save past
            // its deadline no longer waits.
            if rec.holds(now)
                && rec
                    .hold
                    .behind
                    .is_some_and(|block| unpublished.contains(&(rec.leaf, block)))
            {
                st.saves.push(rec);
                continue;
            }
            if let Some(since) = rec.held_since.take() {
                let runs = f64::from(rec.runs);
                st.holds.held += u64::from(rec.runs);
                st.holds.held_ms += runs * now.saturating_duration_since(since).as_secs_f64() * 1e3;
            }
            match rec.handle.poll() {
                state @ (HandleState::Pending | HandleState::Doomed) => {
                    // Counted once: a hold its deadline ended with its own
                    // copy still out.
                    if expired {
                        st.holds.expired += u64::from(rec.runs);
                    }
                    // A doomed save may still read its source pages, so they
                    // stay pinned until it ends.
                    rec.doomed |= state == HandleState::Doomed;
                    st.saves.push(rec);
                }
                s => {
                    for &hash in &rec.hold.holding {
                        unpublished.remove(&(rec.leaf, hash));
                    }
                    out.extend(rec.ids.iter().map(|&id| TierCompletion::Save {
                        replica: rec.replica,
                        id,
                        ok: s == HandleState::Landed && !rec.doomed,
                    }));
                }
            }
        }
        out
    }
}

impl<S: LeafStore> TierBackend for LeafTier<S> {
    fn rung_saves(&self) -> RungSaves {
        self.store.rung_saves()
    }

    fn reset_prefix_cache(&self) {
        self.store.reset_prefix_cache();
    }

    fn lookup(&self, replica: u32, query: &TierQuery) -> TierPresence {
        self.lookup_hinted(replica, query, None)
    }

    fn lookup_hinted(&self, replica: u32, query: &TierQuery, hint: Option<&[u8]>) -> TierPresence {
        let _lookup = probe::time(Probe::TierLookup);
        let mut out = TierPresence::default();
        let leaves = self.leaf_asks(query);
        if leaves.is_empty() {
            return out;
        }
        // One batched probe per leaf, every leaf asked at once.
        let asks: Vec<LeafLookup<'_>> = leaves
            .iter()
            .map(|(leaf, pages, hashes)| LeafLookup {
                leaf: *leaf,
                hashes,
                page_indices: pages,
            })
            .collect();
        let store_lookup = probe::time(Probe::TierStoreLookup);
        let masks = self.store.lookup_leaves(replica, &asks, hint);
        drop(store_lookup);
        for ((leaf, pages, _), mask) in leaves.iter().zip(masks) {
            // A reply of the wrong shape is a miss.
            let Some(mask) = mask.filter(|m| m.len() == pages.len()) else {
                continue;
            };
            for (&page, present) in pages.iter().zip(mask) {
                if present {
                    out.set(*leaf, page);
                }
            }
        }
        out
    }

    fn lookups_given_up(&self) -> u64 {
        self.lookups_given_up.load(Ordering::Relaxed)
    }

    fn set_lookup_bound(&self, bound: usize) {
        self.bound.store(bound, Ordering::Release);
    }

    fn prefetch(&self, replica: u32, req: ReqId, query: &TierQuery, hint: Option<&[u8]>) {
        let _prefetch = probe::time(Probe::TierPrefetch);
        self.prune_prefetched();
        self.pruned().remove(&req);
        // Asked once: even an entry with nothing on it (or one pruned below)
        // means the tier owes this request an answer, so a later admission of
        // it is served as a miss rather than a lookup on the engine thread.
        self.asked().insert(req);
        let leaves = self.leaf_asks(query);
        if leaves.is_empty() {
            self.prefetched().remove(&req);
            return;
        }
        let asks: Vec<LeafLookup<'_>> = leaves
            .iter()
            .map(|(leaf, pages, hashes)| LeafLookup {
                leaf: *leaf,
                hashes,
                page_indices: pages,
            })
            .collect();
        let pending = self.store.prefetch_leaves(replica, &asks, hint);
        let entry = Prefetched {
            replica,
            keys: query.keys.clone(),
            leaves: leaves
                .into_iter()
                .map(|(leaf, pages, _)| (leaf, pages))
                .collect(),
            answer: Prefetch::Pending(PendingHandle::new(pending)),
            at: self.now(),
        };
        self.prefetched().insert(req, entry);
    }

    fn lookup_for(
        &self,
        replica: u32,
        req: ReqId,
        query: &TierQuery,
        hint: Option<&[u8]>,
    ) -> TierPresence {
        let taken = self
            .prefetched()
            .remove(&req)
            .filter(|p| p.replica == replica);
        let Some(mut entry) = taken else {
            // A request never asked looks its answer up now. One that was
            // asked is served as a miss instead: its answer is gone
            // (nothing to ask, an entry of another replica's, or one pruned
            // past [`PREFETCH_KEPT`]) and the engine thread must not block
            // on a fresh lookup.
            if self.asked().contains(&req) {
                return TierPresence::default();
            }
            return self.lookup_hinted(replica, query, hint);
        };
        // A lookup still pending past its freshness window is
        // given up on, as MAX gives up on one past
        // `_CONNECTOR_LOOKUP_TIMEOUT_S`: its handle is dropped (its task
        // aborted) and the request served as a miss, so a lookup that never
        // answers holds its request no longer than the hold holds the
        // prompts behind it, and its slot frees for the replica's bound. An
        // answered entry, or a pending one whose lookup has finished but
        // was not read yet, is never given up on, however old: the scheduler
        // re-asks it in the background ([`Self::prefetch_stale`]).
        if self.age(entry.at) >= self.fresh
            && matches!(&entry.answer, Prefetch::Pending(pending) if !pending.ready())
        {
            self.lookups_given_up.fetch_add(1, Ordering::Relaxed);
            return TierPresence::default();
        }
        let _lookup = probe::time(Probe::TierLookupPrefetched);
        let masks = match std::mem::replace(&mut entry.answer, Prefetch::Answered(Vec::new())) {
            Prefetch::Pending(pending) => pending.wait(),
            Prefetch::Answered(masks) => masks,
        };
        let (out, covered) = entry.presence(&masks, query);
        // Kept for a retry: an admission that did not fit asks again.
        entry.answer = Prefetch::Answered(masks);
        self.prefetched().insert(req, entry);
        if covered {
            return out;
        }
        // The answer does not cover the query: pages of the unchanged chain
        // this lookup did not ask. They are asked asynchronously — a fresh
        // lookup within the replica's bound, whose answer waits at the next
        // admission — and the answer so far serves what it covers.
        let bound = self.bound();
        if bound == 0 || self.pending_prefetch_lookups(replica) < bound {
            self.prefetch(replica, req, query, hint);
        }
        out
    }

    fn forget_prefetch(&self, req: ReqId) {
        self.prefetched().remove(&req);
        self.asked().remove(&req);
        self.pruned().remove(&req);
    }

    fn prefetched_hit_pages(&self, replica: u32, req: ReqId, keys: &[PageKey]) -> Option<u32> {
        let mut prefetched = self.prefetched();
        let entry = prefetched.get_mut(&req)?;
        // Another replica's entry is discarded at its lookup, and one past the
        // freshness window is asked again: neither answers.
        if entry.replica != replica || self.age(entry.at) >= self.fresh {
            return None;
        }
        // A lookup that has finished but whose answer no admission read yet
        // is answered: read it here without blocking, as `lookup_for` does.
        let masks = match std::mem::replace(&mut entry.answer, Prefetch::Answered(Vec::new())) {
            Prefetch::Answered(masks) => masks,
            Prefetch::Pending(pending) => {
                if !pending.ready() {
                    entry.answer = Prefetch::Pending(pending);
                    return None;
                }
                pending.wait()
            }
        };
        // A reply of the wrong shape answers nothing, as in `presence`.
        let result = (!entry.leaves.is_empty() && masks.len() == entry.leaves.len()).then(|| {
            // Only the run whose keys an admission of `keys` would still find.
            let same = entry
                .keys
                .iter()
                .zip(keys)
                .take_while(|(a, b)| a == b)
                .count();
            let mut pages = 0u32;
            'chain: for p in 0..same {
                let p = u32::try_from(p).unwrap_or(u32::MAX);
                // A token page is reusable only when every leaf holds it.
                for ((_, asked), mask) in entry.leaves.iter().zip(&masks) {
                    let Ok(i) = asked.binary_search(&p) else {
                        break 'chain;
                    };
                    if !mask
                        .as_ref()
                        .is_some_and(|m| m.len() == asked.len() && m[i])
                    {
                        break 'chain;
                    }
                }
                pages += 1;
            }
            pages
        });
        entry.answer = Prefetch::Answered(masks);
        result
    }

    /// A lookup this backend started is answered only once its store's
    /// handles all have; an entry of another replica's is discarded at
    /// [`Self::lookup_for`], so it reads as ready here. A pending lookup
    /// that has finished is ready too: its answer waits at
    /// [`Self::lookup_for`], but the cordon only asks whether it may
    /// proceed, so the request admits and reads it there. A lookup still
    /// pending past the freshness window reads as
    /// ready instead — it is given up on and its request served as a miss —
    /// while an answered one past the window reads as not ready: it is
    /// asked again ([`Self::prefetch_stale`]) and the cordon holds the
    /// request until the fresh answer is in.
    fn prefetch_ready(&self, replica: u32, req: ReqId) -> bool {
        self.prefetched().get(&req).is_none_or(|p| {
            p.replica != replica
                || match &p.answer {
                    Prefetch::Pending(pending) => {
                        // A finished lookup past the window is stale like an
                        // answered one; an unfinished one is given up.
                        pending.ready() != (self.age(p.at) >= self.fresh)
                    }
                    Prefetch::Answered(_) => self.age(p.at) < self.fresh,
                }
        })
    }

    /// Whether request `req`'s answered lookup on `replica` has grown too
    /// old to answer its admission ([`PREFETCH_FRESH`]-like freshness): dKV
    /// may have dropped its blocks since. The scheduler asks such a request
    /// again in the background, within the bound, so its admission never
    /// reads the stale answer nor blocks on a fresh lookup. A lookup still
    /// pending is never stale: it is given up on instead, at its
    /// admission. Only a bounded scheduler re-asks.
    fn prefetch_stale(&self, replica: u32, req: ReqId) -> bool {
        let Some(stale) = self.prefetched().get(&req).map(|p| {
            p.replica == replica
                && self.age(p.at) >= self.fresh
                && match &p.answer {
                    Prefetch::Answered(_) => true,
                    Prefetch::Pending(pending) => pending.ready(),
                }
        }) else {
            // An asked request whose entry was pruned past
            // [`PREFETCH_KEPT`] (it stayed queued that long) is asked again,
            // or its admission would serve it as a miss.
            return self.pruned().contains(&req);
        };
        stale
    }

    /// The replica's lookups that have not answered yet. A lookup past its
    /// freshness window is given up on, so it no longer
    /// counts: its slot frees for the replica's bound. Entries whose
    /// request never admitted are pruned here, not only at the next
    /// [`Self::prefetch`]: a cancelled request must not pin the replica's
    /// bound until the prune runs.
    fn pending_prefetch_lookups(&self, replica: u32) -> usize {
        self.prune_prefetched();
        self.prefetched()
            .values()
            .filter(|p| {
                p.replica == replica
                    && self.age(p.at) < self.fresh
                    && matches!(&p.answer, Prefetch::Pending(pending) if !pending.ready())
            })
            .count()
    }

    fn start_load(&self, replica: u32, plan: &LoadPlan) {
        self.start_load_hinted(replica, plan, None);
    }

    fn start_load_hinted(&self, replica: u32, plan: &LoadPlan, hint: Option<&[u8]>) {
        let _start_load = probe::time(Probe::TierStartLoad);
        let mut rec = LoadRec {
            replica,
            id: plan.id,
            req: plan.req,
            handles: Vec::new(),
            posted: Vec::new(),
            sources: Vec::new(),
            remote: Vec::new(),
            failed: false,
            doomed: false,
            doom_reported: false,
        };
        // One load per leaf, in the plan's page order.
        let mut per_leaf: BTreeMap<u16, LeafLoad> = BTreeMap::new();
        for it in &plan.items {
            // Every leaf of the plan is reported, an unposted one as 0, so a
            // join across stages never mistakes it for a leaf the stage lacks.
            if !rec.posted.iter().any(|(l, _)| *l == it.leaf) {
                rec.posted.push((it.leaf, 0));
            }
            if !self.serves(it.leaf) || it.key.is_uncommitted() {
                rec.failed = true;
                continue;
            }
            let e = per_leaf.entry(it.leaf.0).or_default();
            e.hashes.push(it.key.as_u64());
            e.page_indices.push(it.page_index);
            e.dst.push(it.dst.0);
        }
        if !rec.failed {
            // Every leaf posts its whole share at once. When one leaf posts
            // short, the pool keeps only the joint depth of what each leaf
            // landed and releases the rest, so a sibling's pages past the short
            // leaf's reach land unused rather than wrongly.
            let posts: Vec<LeafPost<'_>> = per_leaf
                .iter()
                .map(|(&leaf, load)| LeafPost {
                    leaf: LeafId(leaf),
                    hashes: &load.hashes,
                    page_indices: &load.page_indices,
                    dst: &load.dst,
                })
                .collect();
            let store_post = probe::time(Probe::TierStorePostLoad);
            let results = self.store.post_load_leaves(replica, &posts, hint);
            drop(store_post);
            for (post, posted) in posts.iter().zip(results) {
                let (leaf, n) = (post.leaf, post.dst.len());
                match posted {
                    Ok(h) => {
                        rec.sources.extend(h.source().map(|s| (leaf, s)));
                        rec.set_posted(leaf, n);
                        rec.handles.push((leaf, h));
                    }
                    Err(f) => {
                        tracing::debug!(reason = %f.reason, leaf = leaf.0, "dKV leaf load not posted");
                        let posted = match f.in_flight {
                            Some(h) => {
                                if f.posted > 0 {
                                    rec.sources.extend(h.source().map(|s| (leaf, s)));
                                }
                                rec.handles.push((leaf, h));
                                f.posted.min(n)
                            }
                            None => 0,
                        };
                        rec.set_posted(leaf, posted);
                        rec.failed = true;
                    }
                }
            }
        }
        let mut st = self.state();
        if rec.handles.is_empty() {
            st.ready.push(rec.completion());
        } else {
            st.loads.push(rec);
        }
    }

    fn start_save(&self, replica: u32, item: &SaveItem) {
        let mut st = self.state();
        if !self.serves(item.leaf) || item.key.is_uncommitted() {
            st.ready.push(TierCompletion::Save {
                replica,
                id: item.id,
                ok: false,
            });
            return;
        }
        st.staged
            .entry((replica, item.leaf.0))
            .or_default()
            .push(Staged {
                id: item.id,
                hash: item.key.as_u64(),
                src: item.src.0,
                parent: item
                    .parent
                    .filter(|key| !key.is_uncommitted())
                    .map(PageKey::as_u64),
                writeback: item.writeback,
                placement_key: item.placement_key,
            });
    }

    fn flush_saves(&self, replica: u32) {
        self.flush_saves_at(replica, self.now());
    }

    fn poll(&self) -> Vec<TierCompletion> {
        self.poll_at(self.now())
    }

    fn writeback_holds(&self) -> WritebackHolds {
        self.state().holds.clone()
    }

    fn take_doomed(&self) -> Vec<(u32, LoadId)> {
        let mut st = self.state();
        st.loads
            .iter_mut()
            .filter(|rec| rec.doomed && !rec.doom_reported)
            .map(|rec| {
                rec.doom_reported = true;
                (rec.replica, rec.id)
            })
            .collect()
    }

    fn touch(&self, replica: u32, touch: &TouchItem, imported: &TouchSources) {
        let mut sources = self
            .state()
            .sources
            .remove(&(replica, touch.req))
            .unwrap_or_default();
        sources.extend(imported.iter().cloned());
        for (leaf, keys) in &touch.leaves {
            if !self.serves(*leaf) {
                continue;
            }
            let hashes: Vec<u64> = keys
                .iter()
                .filter(|k| !k.is_uncommitted())
                .map(|k| k.as_u64())
                .collect();
            let mut from: Vec<Arc<DkvSource>> = Vec::new();
            for (_, s) in sources.iter().filter(|(l, _)| l == leaf) {
                if !from.contains(s) {
                    from.push(Arc::clone(s));
                }
            }
            if !hashes.is_empty() {
                self.store.touch(replica, *leaf, &hashes, &from);
                if self.store.touch_refreshes_every_leaf() {
                    break;
                }
            }
        }
    }
}

/// A handle whose outcome is a failure whatever the wire says.
struct Failing(Box<dyn StoreHandle>);

impl StoreHandle for Failing {
    fn poll(&mut self) -> HandleState {
        match self.0.poll() {
            s @ (HandleState::Pending | HandleState::Doomed) => s,
            HandleState::Landed | HandleState::Failed => HandleState::Failed,
        }
    }
}

/// A leaf store over the engine's own store and a reader of a share another
/// engine wrote, such as a pipeline stage's own share and a complete
/// decoder's. A page either holds counts as held. A load takes the leading run
/// its own store holds and reads the rest through the reader, so a chain
/// whose root the engine saved and whose suffix the other engine saved loads
/// whole. Saves, touches and resets go to its own store only, because the
/// reader writes nothing and the other engine keeps its own pages fresh.
pub struct ChainedStore<S: LeafStore, R: LeafStore> {
    pub own: S,
    pub reader: R,
    /// Whether the own store held each page at its latest lookup, so a load
    /// posts it only the run it holds and costs no probe for the rest.
    own_held: Mutex<OwnHeld>,
}

/// Pages [`ChainedStore`] remembers the own store's answer for. A page it
/// forgot loads as before the memo, through its own store first.
const OWN_HELD_CAP: usize = 1 << 16;

/// The own store's answers from recent lookups, by page. A load forgets the
/// pages it used, and past [`OWN_HELD_CAP`] the oldest are forgotten first, so
/// a lookup's answers outlive later lookups until its own load uses them.
#[derive(Default)]
struct OwnHeld {
    held: HashMap<(u32, LeafId, u64), bool>,
    order: VecDeque<(u32, LeafId, u64)>,
}

impl OwnHeld {
    fn remember(&mut self, key: (u32, LeafId, u64), held: bool) {
        if self.held.insert(key, held).is_none() {
            self.order.push_back(key);
        }
        while self.order.len() > OWN_HELD_CAP {
            if let Some(oldest) = self.order.pop_front() {
                self.held.remove(&oldest);
            }
        }
    }

    /// The leading run of `hashes` the own store held at its lookup, or
    /// `None` when no lookup answered for the first page.
    fn run(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<usize> {
        if !self.held.contains_key(&(replica, leaf, *hashes.first()?)) {
            return None;
        }
        Some(
            hashes
                .iter()
                .take_while(|&&hash| self.held.get(&(replica, leaf, hash)) == Some(&true))
                .count(),
        )
    }

    fn forget(&mut self, replica: u32, leaf: LeafId, hashes: &[u64]) {
        for &hash in hashes {
            self.held.remove(&(replica, leaf, hash));
        }
    }
}

impl<S: LeafStore, R: LeafStore> ChainedStore<S, R> {
    pub fn new(own: S, reader: R) -> Self {
        Self {
            own,
            reader,
            own_held: Mutex::new(OwnHeld::default()),
        }
    }

    fn own_held(&self) -> std::sync::MutexGuard<'_, OwnHeld> {
        self.own_held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The leading run of `hashes` the own store held at its lookup, or
    /// `None` when no lookup answered for the first page. The load that asks
    /// uses the answers, so they are forgotten.
    fn own_run(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<usize> {
        let mut held = self.own_held();
        let run = held.run(replica, leaf, hashes);
        held.forget(replica, leaf, hashes);
        run
    }
}

impl<S: LeafStore, R: LeafStore> LeafStore for ChainedStore<S, R> {
    fn rung_saves(&self) -> RungSaves {
        self.own.rung_saves()
    }

    fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        self.lookup_hinted(replica, leaf, hashes, &[], None)
    }

    fn lookup_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        hint: Option<&[u8]>,
    ) -> Option<Vec<bool>> {
        let ask = LeafLookup {
            leaf,
            hashes,
            page_indices,
        };
        self.lookup_leaves(replica, &[ask], hint).pop().flatten()
    }

    /// Asks the own store about every leaf in one round, then the reader, in
    /// one more, about only the pages the own store missed.
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        let mut answers = self.own.lookup_leaves(replica, asks, hint);
        {
            let mut held = self.own_held();
            for (ask, own) in asks.iter().zip(&answers) {
                for (i, &hash) in ask.hashes.iter().enumerate() {
                    held.remember(
                        (replica, ask.leaf, hash),
                        own.as_ref().is_some_and(|own| own[i]),
                    );
                }
            }
        }
        let missed: Vec<Vec<usize>> = (asks.iter().zip(&answers))
            .map(|(ask, own)| {
                (0..ask.hashes.len())
                    .filter(|&i| !own.as_ref().is_some_and(|held| held[i]))
                    .collect()
            })
            .collect();
        let pick = |values: &[u64], at: &[usize]| at.iter().map(|&i| values[i]).collect::<Vec<_>>();
        let hashes: Vec<Vec<u64>> = (asks.iter().zip(&missed))
            .map(|(ask, at)| pick(ask.hashes, at))
            .collect();
        let indices: Vec<Vec<u32>> = (asks.iter().zip(&missed))
            .map(|(ask, at)| {
                if ask.page_indices.is_empty() {
                    Vec::new()
                } else {
                    at.iter().map(|&i| ask.page_indices[i]).collect()
                }
            })
            .collect();
        let asked: Vec<usize> = (0..asks.len()).filter(|&k| !missed[k].is_empty()).collect();
        if asked.is_empty() {
            return answers;
        }
        let reads: Vec<LeafLookup<'_>> = (asked.iter())
            .map(|&k| LeafLookup {
                leaf: asks[k].leaf,
                hashes: &hashes[k],
                page_indices: &indices[k],
            })
            .collect();
        let found = self.reader.lookup_leaves(replica, &reads, hint);
        for (&k, read) in asked.iter().zip(found) {
            let Some(read) = read else {
                continue;
            };
            let held = answers[k].get_or_insert_with(|| vec![false; asks[k].hashes.len()]);
            for (&i, present) in missed[k].iter().zip(read) {
                held[i] |= present;
            }
        }
        answers
    }

    fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.post_load_hinted(replica, leaf, hashes, &[], dst, None)
    }

    fn post_load_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        dst: &[u32],
        hint: Option<&[u8]>,
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        // The own store is asked only for the run its lookup held, so a page
        // only the reader holds costs it no probe.
        let held = self.own_run(replica, leaf, hashes).unwrap_or(hashes.len());
        let own = if held == 0 {
            OwnPart::none()
        } else {
            OwnPart::new(
                self.own.post_load_hinted(
                    replica,
                    leaf,
                    &hashes[..held],
                    page_indices.get(..held).unwrap_or_default(),
                    &dst[..held],
                    hint,
                ),
                held,
                hashes.len(),
            )
        };
        if own.whole {
            return Ok(own.handle.expect("a whole own part has a handle"));
        }
        let posted = own.posted;
        own.join(self.reader.post_load_hinted(
            replica,
            leaf,
            &hashes[posted..],
            page_indices.get(posted..).unwrap_or_default(),
            &dst[posted..],
            hint,
        ))
    }

    /// Posts every leaf's own run in one round, then every leaf's rest to the
    /// reader in one more, as [`post_load_hinted`](Self::post_load_hinted)
    /// splits one leaf. Each leaf posts independently, so the pool releases
    /// what lands past the joint depth.
    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        let held: Vec<usize> = (loads.iter())
            .map(|load| {
                self.own_run(replica, load.leaf, load.hashes)
                    .unwrap_or(load.hashes.len())
            })
            .collect();
        let own_loads: Vec<LeafPost<'_>> = (loads.iter().zip(&held))
            .filter(|&(_, &held)| held > 0)
            .map(|(load, &held)| LeafPost {
                leaf: load.leaf,
                hashes: &load.hashes[..held],
                page_indices: load.page_indices.get(..held).unwrap_or_default(),
                dst: &load.dst[..held],
            })
            .collect();
        let mut own_posts = self
            .own
            .post_load_leaves(replica, &own_loads, hint)
            .into_iter();
        let parts: Vec<OwnPart> = (loads.iter().zip(&held))
            .map(|(load, &held)| {
                if held == 0 {
                    OwnPart::none()
                } else {
                    let post = own_posts.next().expect("one result per own load");
                    OwnPart::new(post, held, load.hashes.len())
                }
            })
            .collect();
        let reads: Vec<LeafPost<'_>> = (loads.iter().zip(&parts))
            .filter(|(_, own)| !own.whole)
            .map(|(load, own)| LeafPost {
                leaf: load.leaf,
                hashes: &load.hashes[own.posted..],
                page_indices: load.page_indices.get(own.posted..).unwrap_or_default(),
                dst: &load.dst[own.posted..],
            })
            .collect();
        let mut read_posts = self
            .reader
            .post_load_leaves(replica, &reads, hint)
            .into_iter();
        parts
            .into_iter()
            .map(|own| {
                if own.whole {
                    Ok(own.handle.expect("a whole own part has a handle"))
                } else {
                    own.join(read_posts.next().expect("one result per read"))
                }
            })
            .collect()
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.own
            .post_save(replica, leaf, hashes, src, placement_keys)
    }

    fn touch(&self, replica: u32, leaf: LeafId, hashes: &[u64], sources: &[Arc<DkvSource>]) {
        self.own.touch(replica, leaf, hashes, sources);
    }

    fn touch_refreshes_every_leaf(&self) -> bool {
        self.own.touch_refreshes_every_leaf()
    }

    fn reset_prefix_cache(&self) {
        self.own.reset_prefix_cache();
    }
}

/// The part of one leaf's chained load its own store took.
struct OwnPart {
    handle: Option<Box<dyn StoreHandle>>,
    /// Leading blocks the own store posted.
    posted: usize,
    /// Whether the own store took the whole load.
    whole: bool,
}

impl OwnPart {
    fn none() -> Self {
        Self {
            handle: None,
            posted: 0,
            whole: false,
        }
    }

    /// The own store's answer to a post of the `held` leading blocks of a
    /// `len`-block load.
    fn new(post: Result<Box<dyn StoreHandle>, PostFailure>, held: usize, len: usize) -> Self {
        match post {
            Ok(handle) => Self {
                handle: Some(handle),
                posted: held,
                whole: held == len,
            },
            Err(failure) => Self {
                handle: failure.in_flight,
                posted: failure.posted.min(held),
                whole: false,
            },
        }
    }

    /// The chained load, once the reader posted the blocks past this part.
    fn join(
        self,
        read: Result<Box<dyn StoreHandle>, PostFailure>,
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        match read {
            Ok(read) => Ok(Box::new(Joined::new(self.handle, self.posted, Some(read)))),
            Err(failure) => Err(PostFailure {
                reason: failure.reason,
                posted: self.posted + failure.posted,
                in_flight: (self.handle.is_some() || failure.in_flight.is_some()).then(|| {
                    Box::new(Joined::new(self.handle, self.posted, failure.in_flight))
                        as Box<dyn StoreHandle>
                }),
            }),
        }
    }
}

/// The handles of one load posted through two stores, terminal once both are
/// and landed only if both landed.
struct Joined {
    handles: Vec<(Box<dyn StoreHandle>, HandleState)>,
    /// Whether the first handle is the engine's own part, the only one a
    /// touch goes to.
    has_own: bool,
    /// The leading blocks the engine's own part was asked for, and the
    /// offset of the read's first block.
    own_blocks: usize,
}

impl Joined {
    fn new(
        own: Option<Box<dyn StoreHandle>>,
        own_blocks: usize,
        read: Option<Box<dyn StoreHandle>>,
    ) -> Self {
        Self {
            has_own: own.is_some(),
            own_blocks,
            handles: own
                .into_iter()
                .chain(read)
                .map(|handle| (handle, HandleState::Pending))
                .collect(),
        }
    }

    fn own(&self) -> Option<&(Box<dyn StoreHandle>, HandleState)> {
        self.handles.first().filter(|_| self.has_own)
    }

    fn read(&self) -> Option<&(Box<dyn StoreHandle>, HandleState)> {
        self.handles.get(usize::from(self.has_own))
    }
}

impl StoreHandle for Joined {
    fn poll(&mut self) -> HandleState {
        let terminal = |state| matches!(state, HandleState::Landed | HandleState::Failed);
        for (handle, state) in &mut self.handles {
            if !terminal(*state) {
                *state = handle.poll();
            }
        }
        let states = || self.handles.iter().map(|(_, state)| *state);
        if states().any(|state| state == HandleState::Doomed) {
            HandleState::Doomed
        } else if states().all(terminal) {
            if states().all(|state| state == HandleState::Landed) {
                HandleState::Landed
            } else {
                HandleState::Failed
            }
        } else {
            // A part that failed waits for the other, which may still write
            // its pages and may yet land the own run.
            HandleState::Pending
        }
    }

    /// A short own part ends the leading run, and a short read ends it past
    /// the own part.
    fn posted(&self) -> Option<usize> {
        if let Some(n) = self.own().and_then(|(handle, _)| handle.posted()) {
            return Some(n.min(self.own_blocks));
        }
        let read = self.read().and_then(|(handle, _)| handle.posted())?;
        Some(self.own_blocks + read)
    }

    fn landed_before_failure(&self) -> usize {
        match self.own() {
            Some((handle, HandleState::Landed)) => handle
                .posted()
                .map_or(self.own_blocks, |n| n.min(self.own_blocks)),
            _ => 0,
        }
    }

    fn source(&self) -> Option<Arc<DkvSource>> {
        self.own().and_then(|(handle, _)| handle.source())
    }

    fn remote(&self) -> Vec<u32> {
        self.handles
            .iter()
            .flat_map(|(handle, _)| handle.remote())
            .collect()
    }
}

#[cfg(test)]
#[path = "leaf_tier_tests.rs"]
mod tests;
