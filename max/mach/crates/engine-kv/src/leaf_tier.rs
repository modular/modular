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
//! The per-leaf tier of the unified cache: one byte-moving store per leaf,
//! the cache's only tier seam.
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
//! through [`LeafTier::take_doomed`], so its request rolls back at once,
//! and is still retained until terminal.
//!
//! The byte-moving plane is the [`LeafStore`] trait so the whole thing runs
//! against a mock in unit tests: `engine-dkv`'s `ConnectorStore` implements it
//! over the external dKV connectors, and an in-process tier implements it over
//! its own host/disk plane. It lives here, beside [`LeafTier`], so a store
//! needs neither the `dkv` feature nor its NIXL/Tokio dependencies.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use engine_core::probe::{self, Probe};
use page_hash::PageKey;

use crate::{
    DkvSource, RungSaves, TierCompletion, TouchSources, WritebackHolds,
    pool::{LeafId, LoadId, LoadPlan, ReqId, SaveId, SaveItem, TierPresence, TierQuery, TouchItem},
};

/// The most hashes a store that serves imports ([`LeafStore::serves_imports`])
/// is asked inline, on the engine thread, by one import's lookup, and the
/// bound an in-process store answers a queued ask within before it hands it
/// to a worker. A probe costs tens of nanoseconds per hash, so a lookup of
/// this many stalls a step by well under a millisecond.
pub const INLINE_LOOKUP_HASHES: usize = 4096;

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
/// [`LeafStore::lookup_leaves`]. `page_indices[i]` is `hashes[i]`'s page
/// index in the request's chain, ascending and counted from the root, which a
/// dKV cache hint is checked against; empty when the caller has none.
#[derive(Debug, Clone, Copy)]
pub struct LeafLookup<'a> {
    pub leaf: LeafId,
    pub hashes: &'a [u64],
    pub page_indices: &'a [u32],
}

/// One leaf's share of a request's load, as in
/// [`LeafStore::post_load_leaves`]: fill little pages `dst` with blocks
/// `hashes`. `page_indices` are as in [`LeafLookup`].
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
/// and the saves one replica's polls see land publish in that order.
/// Across replicas the hold orders only the polls.
pub trait LeafStore: Send + Sync {
    /// Which of this cache's rungs the store takes. Read once, when the tier
    /// is attached, through
    /// [`LeafTier::rung_saves`].
    fn rung_saves(&self) -> RungSaves {
        RungSaves::None
    }

    /// Whether a disaggregated import may load from this store, through
    /// [`LeafTier::serves_imports`]: only an in-process store, whose
    /// [`lookup_leaves`](Self::lookup_leaves) answers inline, on the engine
    /// thread, within [`INLINE_LOOKUP_HASHES`] hashes.
    fn serves_imports(&self) -> bool {
        false
    }

    /// Which of each ask's `hashes` the tier holds for its leaf, positionally
    /// and past any gap, one answer per ask in ask order. `hint`, a request's
    /// dKV cache hint, is opaque bytes naming the peers that already hold its
    /// prefix; a store that does not route by hint ignores it. `None`:
    /// unknown (breaker open, timeout), treated as a miss.
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>>;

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

    /// Start the H2D of every leaf of one request's load, one result per
    /// load in load order. A hinted load re-probes the peers the hinted lookup
    /// answered from. A store whose leaves cannot post independently posts
    /// them through [`post_leaves_in_turn`].
    ///
    /// # Errors
    /// Per load: nothing, or only part, was posted. A part is always a
    /// leading run of its `hashes`, counted in [`PostFailure::posted`].
    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>>;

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

/// Posts `loads` one leaf at a time through `post`, for a store whose leaves
/// do not post independently. Once a leaf posts short, no leaf can be kept at
/// or past the first page it left unposted, so each later leaf posts only its
/// pages below that one and reports the rest unposted.
pub fn post_leaves_in_turn(
    loads: &[LeafPost<'_>],
    mut post: impl FnMut(&LeafPost<'_>) -> Result<Box<dyn StoreHandle>, PostFailure>,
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
            post(&LeafPost {
                leaf: load.leaf,
                hashes: &load.hashes[..n],
                page_indices: &load.page_indices[..n],
                dst: &load.dst[..n],
            })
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
/// would hold every save past it. dKV keeps an unregistered block far longer
/// than this.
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
    /// Set by [`LeafTier::with_load_log`].
    log: Option<LoadLog>,
}

/// A load that ended, as [`LeafTier::take_load_log`] gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoggedLoad {
    pub req: ReqId,
    pub ok: bool,
    /// The distinct pages its plan loads.
    pub pages: usize,
    /// From [`LeafTier::start_load`] to the poll that reported it, on the
    /// tier clock.
    pub waited: Duration,
}

#[derive(Debug, Default)]
struct LoadLog {
    started: HashMap<(u32, LoadId), (ReqId, Instant, usize)>,
    ended: Vec<LoggedLoad>,
}

impl LoadLog {
    /// Records the loads among `done` that ended at `now`.
    fn end(&mut self, done: &[TierCompletion], now: Instant) {
        for c in done {
            if let TierCompletion::Load {
                replica, id, ok, ..
            } = c
                && let Some((req, at, pages)) = self.started.remove(&(*replica, *id))
            {
                self.ended.push(LoggedLoad {
                    req,
                    ok: *ok,
                    pages,
                    waited: now.saturating_duration_since(at),
                });
            }
        }
    }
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

/// The KV tier over per-leaf connectors: the pool plans (lookup asks, load
/// and save plans, the cordon state machine) and the tier moves the bytes
/// through its [`LeafStore`]. The cache holds it as `LeafTier`, the store
/// erased; a caller that needs the store's own methods keeps the typed
/// `Arc<LeafTier<S>>`, which coerces.
pub struct LeafTier<S: LeafStore + ?Sized = dyn LeafStore> {
    /// Per pool leaf: whether it has a connector (everything but `Scratch`).
    cacheable: Vec<bool>,
    state: Mutex<State>,
    /// The clock lookup deadlines and save holds read: `Instant::now`
    /// unless set.
    clock: TierClock,
    /// Last, so the store can be erased behind a pointer.
    store: S,
}

/// A clock [`LeafTier`] reads in place of `Instant::now`.
pub type TierClock = Box<dyn Fn() -> Instant + Send + Sync>;

/// How long a tier lookup may stay unanswered before its request is served
/// as a cache miss, as MAX gives up on one past `_CONNECTOR_LOOKUP_TIMEOUT_S`:
/// a lookup that never answers holds its request no longer than this.
pub const LOOKUP_DEADLINE: Duration = Duration::from_secs(5);

/// One request's tier lookup: asked once, when the request is queued
/// ([`LeafTier::ask`]), and held by the request until it admits. Admission
/// only reads it. The answer is a hint and is never asked again: a page the
/// tier dropped since fails its load, and the request recomputes it.
pub struct TierLookup {
    replica: u32,
    /// The query's chain keys: an answer counts only for pages whose keys
    /// are still the admission's.
    keys: Arc<[PageKey]>,
    /// The pages each leaf asked, in the order the answer's masks follow.
    leaves: Vec<(LeafId, Vec<u32>)>,
    /// On the tier's clock ([`LeafTier::now`]).
    deadline: Instant,
    /// Behind a lock so the scheduler reads it through a shared borrow, as
    /// it reads the rest of a queued request.
    state: Mutex<Answer>,
}

enum Answer {
    Pending(PendingHandle),
    /// The masks, with the run they hold from the chain root
    /// ([`TierLookup::hit_pages`]), walked once when they landed.
    Answered {
        masks: Vec<Option<Vec<bool>>>,
        run: Option<u32>,
    },
    /// Unanswered at its deadline: served as a miss.
    GivenUp,
}

/// A lookup's outstanding task, aborted when it is dropped without its answer
/// being read: a lookup given up on must not stay stuck on the store's
/// runtime, as a hung dKV would pile the tasks up.
struct PendingHandle(Option<Box<dyn PendingLookup>>);

impl PendingHandle {
    fn ready(&self) -> bool {
        self.0.as_ref().is_some_and(|task| task.ready())
    }

    /// The answer, once [`Self::ready`]. The task is taken first, so dropping
    /// the handle after does not abort it.
    fn take(mut self) -> Vec<Option<Vec<bool>>> {
        self.0.take().map_or_else(Vec::new, PendingLookup::wait)
    }
}

impl Drop for PendingHandle {
    fn drop(&mut self) {
        if let Some(task) = &self.0 {
            task.abort();
        }
    }
}

impl TierLookup {
    /// The replica the lookup asked; an admission on another one reads it as
    /// a miss.
    #[must_use]
    pub fn replica(&self) -> u32 {
        self.replica
    }

    fn state(&self, now: Instant) -> std::sync::MutexGuard<'_, Answer> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Answer::Pending(pending) = &*st {
            if pending.ready() {
                let Answer::Pending(pending) = std::mem::replace(&mut *st, Answer::GivenUp) else {
                    unreachable!()
                };
                let masks = pending.take();
                let run = self.walk(&masks);
                *st = Answer::Answered { masks, run };
            } else if now >= self.deadline {
                *st = Answer::GivenUp;
            }
        }
        st
    }

    /// Whether the lookup is still out and before its deadline at `now`:
    /// its request is not admitted yet. Past the deadline it is given up
    /// and reads as a miss.
    #[must_use]
    pub fn waiting(&self, now: Instant) -> bool {
        matches!(&*self.state(now), Answer::Pending(_))
    }

    /// Whether the lookup went unanswered past its deadline.
    #[must_use]
    pub fn given_up(&self, now: Instant) -> bool {
        matches!(&*self.state(now), Answer::GivenUp)
    }

    /// What the answer says of `query`'s asks at `now`: a page counts as
    /// present only if the tier held it and the chain up to it is unchanged.
    /// A page the lookup did not ask, or an answer not in, is a miss.
    #[must_use]
    pub fn presence(&self, query: &TierQuery, now: Instant) -> TierPresence {
        let mut out = TierPresence::default();
        let st = self.state(now);
        let Answer::Answered { masks, .. } = &*st else {
            return out;
        };
        let same = self
            .keys
            .iter()
            .zip(query.keys.iter())
            .take_while(|(a, b)| a == b)
            .count();
        for ask in &query.asks {
            let Some(((_, pages), mask)) = self
                .leaves
                .iter()
                .zip(masks)
                .find(|((leaf, _), _)| *leaf == ask.leaf)
            else {
                continue;
            };
            // An unanswered leaf is a miss.
            let Some(mask) = mask.as_ref().filter(|m| m.len() == pages.len()) else {
                continue;
            };
            for &page in ask.pages.iter().filter(|&&p| (p as usize) < same) {
                if pages.binary_search(&page).is_ok_and(|i| mask[i]) {
                    out.set(ask.leaf, page);
                }
            }
        }
        out
    }

    /// Leading pages of the lookup's keys the answer holds on every leaf,
    /// from the chain root. `None` while the answer is not in (or was given
    /// up), so a caller can tell "the tier adds nothing here" from "the tier
    /// has not said". No I/O and never blocks: the run is walked once, when
    /// the answer lands.
    #[must_use]
    pub fn hit_pages(&self, now: Instant) -> Option<u32> {
        match &*self.state(now) {
            Answer::Answered { run, .. } => *run,
            Answer::Pending(_) | Answer::GivenUp => None,
        }
    }

    fn walk(&self, masks: &[Option<Vec<bool>>]) -> Option<u32> {
        // A reply of the wrong shape answers nothing, as in `presence`.
        (!self.leaves.is_empty() && masks.len() == self.leaves.len()).then(|| {
            let mut pages = 0u32;
            'chain: for p in 0..self.keys.len() {
                let p = u32::try_from(p).unwrap_or(u32::MAX);
                // A token page is reusable only when every leaf holds it.
                for ((_, asked), mask) in self.leaves.iter().zip(masks) {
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
        })
    }
}

impl<S: LeafStore + ?Sized> LeafTier<S> {
    /// `cacheable[l]` says whether leaf `l` has a connector.
    pub fn new(store: S, cacheable: Vec<bool>) -> Self
    where
        S: Sized,
    {
        Self {
            store,
            cacheable,
            state: Mutex::new(State::default()),
            clock: Box::new(Instant::now),
        }
    }

    /// Reads `clock` rather than `Instant::now` for lookup deadlines and how
    /// long a save has been held, for a caller that runs in virtual time.
    #[must_use]
    pub fn with_clock(mut self, clock: TierClock) -> Self
    where
        S: Sized,
    {
        self.clock = clock;
        self
    }

    /// Logs each load from its start to the poll that reports it, for a
    /// caller that accounts loads per request (the scheduler simulator).
    #[must_use]
    pub fn with_load_log(self) -> Self
    where
        S: Sized,
    {
        self.state().log = Some(LoadLog::default());
        self
    }

    /// The loads that ended since the last call; empty unless
    /// [`Self::with_load_log`].
    pub fn take_load_log(&self) -> Vec<LoggedLoad> {
        (self.state().log.as_mut()).map_or_else(Vec::new, |log| std::mem::take(&mut log.ended))
    }

    /// The tier's clock, which a [`TierLookup`]'s deadline is on.
    #[must_use]
    pub fn now(&self) -> Instant {
        (self.clock)()
    }

    fn serves(&self, leaf: LeafId) -> bool {
        self.cacheable.get(leaf.index()).copied().unwrap_or(false)
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("leaf tier state poisoned")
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

    /// [`LeafTier::flush_saves`] at `now`. The saves whose chain meets a
    /// block that a write-back, or a save behind one, has yet to publish are
    /// posted apart from the rest of their leaf's batch, one batch per such
    /// block, so only they wait, and each only on its own block. That block
    /// may be posted on another replica, or still staged there.
    #[allow(clippy::too_many_lines, reason = "timed parts of one flush")]
    fn flush_saves_at(&self, replica: u32, now: Instant) {
        /// A flush this slow logs where its time went (`slow kv flush parts`).
        /// This runs every step, so `info` waits for the scheduler's slow-build
        /// threshold and `debug` reports from 5 ms.
        const SLOW_PARTS_INFO: std::time::Duration = std::time::Duration::from_millis(100);
        const SLOW_PARTS_DEBUG: std::time::Duration = std::time::Duration::from_millis(5);
        let started = std::time::Instant::now();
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
        let collected = started.elapsed();
        let mut counted_behind = HashSet::new();
        let mut counted_tips = HashSet::new();
        let mut placing = std::time::Duration::ZERO;
        let mut posting = std::time::Duration::ZERO;
        let mut pages = 0usize;
        for (leaf, items) in staged {
            let mine = items.len();
            pages += mine;
            let place_started = std::time::Instant::now();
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
            let until = (!holding.is_empty()).then(|| now + WRITEBACK_HOLD);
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
            placing += place_started.elapsed();
            let post_started = std::time::Instant::now();
            self.post_saves(replica, leaf, &free, hold, count(tips), now);
            posting += post_started.elapsed();
            for (block, run) in behind {
                let hold = Hold {
                    holding: run.iter().map(|s| s.hash).collect(),
                    until: Some(now + WRITEBACK_HOLD),
                    behind: Some(block),
                };
                let runs = u32::from(counted_behind.insert(block));
                let post_started = std::time::Instant::now();
                self.post_saves(replica, leaf, &run, hold, runs, now);
                posting += post_started.elapsed();
            }
        }
        let total = started.elapsed();
        if total < SLOW_PARTS_DEBUG {
            return;
        }
        let ms = |d: std::time::Duration| format!("{:.1}", d.as_secs_f64() * 1e3);
        let total_ms = ms(total);
        let collect_ms = ms(collected);
        let place_ms = ms(placing);
        let post_ms = ms(posting);
        if total >= SLOW_PARTS_INFO {
            tracing::info!(
                target: "engine::kv_poll",
                total_ms,
                collect_ms,
                place_ms,
                post_ms,
                pages,
                replica,
                "slow kv flush parts"
            );
        } else {
            tracing::debug!(
                target: "engine::kv_poll",
                total_ms,
                collect_ms,
                place_ms,
                post_ms,
                pages,
                replica,
                "slow kv flush parts"
            );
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

    /// [`LeafTier::poll`] at `now`. A save held behind a block is polled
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
        if let Some(log) = &mut st.log {
            log.end(&out, now);
        }
        out
    }
}

impl<S: LeafStore + ?Sized> LeafTier<S> {
    /// Which rungs the tier takes. Read once, when the tier is attached.
    pub fn rung_saves(&self) -> RungSaves {
        self.store.rung_saves()
    }

    /// Whether a disaggregated import may load its prefix from this tier
    /// (`UnifiedKvCache::start_import`). Read once, when the tier is
    /// attached. Only an in-process tier says yes: the import asks it
    /// through [`Self::lookup`], inline on the engine thread, for at most
    /// [`INLINE_LOOKUP_HASHES`] pages and without a cordon, and the pages it
    /// holds load beside the import's read. A remote tier (dKV) keeps the
    /// store's default and is never asked for an import.
    pub fn serves_imports(&self) -> bool {
        self.store.serves_imports()
    }

    /// Drop every page the tier holds, for a prefix cache reset. A tier that
    /// other engines share (dKV) keeps the default, which drops nothing.
    pub fn reset_prefix_cache(&self) {
        self.store.reset_prefix_cache();
    }

    /// Which of the asked pages the tier holds, asked now and waited for.
    /// `hint` is the request's opaque dKV cache hint (the peers that already
    /// hold its prefix), `None` for a request without one.
    pub fn lookup(&self, replica: u32, query: &TierQuery, hint: Option<&[u8]>) -> TierPresence {
        let _lookup = probe::time(Probe::TierLookup);
        let mut out = TierPresence::default();
        let leaves = self.leaf_asks(query);
        if leaves.is_empty() {
            return out;
        }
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

    /// Ask the tier for `query` without waiting, for the request to hold
    /// until it admits. `None` when there is nothing to ask (no committed
    /// page on a leaf the store serves): the request has no tier hit.
    #[must_use]
    pub fn ask(&self, replica: u32, query: &TierQuery, hint: Option<&[u8]>) -> Option<TierLookup> {
        let _ask = probe::time(Probe::TierPrefetch);
        let leaves = self.leaf_asks(query);
        if leaves.is_empty() {
            return None;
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
        Some(TierLookup {
            replica,
            keys: Arc::clone(&query.keys),
            leaves: leaves
                .into_iter()
                .map(|(leaf, pages, _)| (leaf, pages))
                .collect(),
            deadline: self.now() + LOOKUP_DEADLINE,
            state: Mutex::new(Answer::Pending(PendingHandle(Some(pending)))),
        })
    }

    /// Start loading `plan` into its pinned landing pages, reading from the
    /// peers `hint` names when the request carries one. Never DMA into a page
    /// the plan does not name.
    pub fn start_load(&self, replica: u32, plan: &LoadPlan, hint: Option<&[u8]>) {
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
        if let Some(log) = &mut st.log {
            let pages: BTreeSet<u32> = plan.items.iter().map(|it| it.page_index).collect();
            (log.started).insert((replica, plan.id), (plan.req, self.now(), pages.len()));
        }
        if rec.handles.is_empty() {
            st.ready.push(rec.completion());
        } else {
            st.loads.push(rec);
        }
    }

    /// Start saving one page (write-through or before eviction).
    pub fn start_save(&self, replica: u32, item: &SaveItem) {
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

    /// Post the saves staged by [`start_save`](Self::start_save) since the
    /// last call, coalesced per leaf (one D2H batch per leaf per step). The
    /// cache calls it once per replica at the end of `flush_saves`, after it
    /// has staged every replica's saves. A backend that posts inside
    /// `start_save` leaves the default no-op.
    pub fn flush_saves(&self, replica: u32) {
        self.flush_saves_at(replica, self.now());
    }

    /// Completions since the last call.
    pub fn poll(&self) -> Vec<TierCompletion> {
        self.poll_at(self.now())
    }

    /// How its write-backs held back the saves past them so far. A backend
    /// that does not order saves behind write-backs keeps the default.
    pub fn writeback_holds(&self) -> WritebackHolds {
        self.state().holds.clone()
    }

    /// Loads that [`poll`](Self::poll) found doomed since the last call, each
    /// reported once. A doomed load will not land usefully, so the pool rolls
    /// its request back now, but its transfer may still write the landing
    /// pages, so they stay pinned until `poll` reports the load terminal. A
    /// backend that never dooms a load keeps the default.
    pub fn take_doomed(&self) -> Vec<(u32, LoadId)> {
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

    /// Refresh the tier's recency for a released request's pages, here and at
    /// the instances that supplied them: `sources` names those of its imported
    /// pages, per leaf. Best effort and detached: a dropped touch only lets the
    /// blocks age out sooner.
    pub fn touch(&self, replica: u32, touch: &TouchItem, imported: &TouchSources) {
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
    /// Shared with the lookups [`LeafStore::prefetch_leaves`] started, which
    /// ask it once the own store's answer is in.
    pub reader: Arc<R>,
    /// Whether the own store held each page at its latest lookup, so a load
    /// posts it only the run it holds and costs no probe for the rest.
    /// Shared with the lookups [`LeafStore::prefetch_leaves`] started, which
    /// record their answers once the own store's answer is in.
    own_held: Arc<Mutex<OwnHeld>>,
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

fn lock_own_held(own_held: &Mutex<OwnHeld>) -> std::sync::MutexGuard<'_, OwnHeld> {
    own_held
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl OwnHeld {
    /// Remembers the own store's answer `own` about `hashes` of `leaf`: a
    /// page it did not answer for, or answered past, counts as missed.
    fn remember_answer(
        &mut self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        own: Option<&[bool]>,
    ) {
        for (i, &hash) in hashes.iter().enumerate() {
            let held = own.and_then(|own| own.get(i)).copied().unwrap_or(false);
            self.remember((replica, leaf, hash), held);
        }
    }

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
            reader: Arc::new(reader),
            own_held: Arc::new(Mutex::new(OwnHeld::default())),
        }
    }

    /// The own store, which answers first.
    pub fn own(&self) -> &S {
        &self.own
    }

    fn own_held(&self) -> std::sync::MutexGuard<'_, OwnHeld> {
        lock_own_held(&self.own_held)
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

impl<S: LeafStore, R: LeafStore + 'static> LeafStore for ChainedStore<S, R> {
    fn rung_saves(&self) -> RungSaves {
        self.own.rung_saves()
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
        answers.resize(asks.len(), None);
        remember_answers(&self.own_held, replica, asks, &answers);
        let missed = ReaderAsk::new(asks, &answers);
        if missed.asked.is_empty() {
            return answers;
        }
        let found = (self.reader).lookup_leaves(replica, &missed.reads(asks), hint);
        missed.merge(asks, &mut answers, found);
        answers
    }

    /// Starts the own store's lookup on its runtime, and once its answer is
    /// in, the reader's, on the reader's, about only the pages the own store
    /// missed, as [`lookup_leaves`](Self::lookup_leaves) asks. An own store
    /// that holds every page costs the reader no probe. The reader's lookup
    /// starts when the tier polls the lookup's readiness past the own answer,
    /// or reads it, so neither waits on the engine thread.
    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Box<dyn PendingLookup> {
        Box::new(PendingChained {
            chain: Mutex::new(Chain::Own(self.own.prefetch_leaves(replica, asks, hint))),
            reader: Arc::clone(&self.reader),
            own_held: Arc::clone(&self.own_held),
            replica,
            asks: (asks.iter())
                .map(|ask| (ask.leaf, ask.hashes.to_vec(), ask.page_indices.to_vec()))
                .collect(),
            hint: hint.map(<[u8]>::to_vec),
        })
    }

    /// Posts every leaf's own run in one round, then every leaf's rest to the
    /// reader in one more. The own store is asked only for the run its lookup
    /// held, so a page only the reader holds costs it no probe. Each leaf
    /// posts independently, so the pool releases what lands past the joint
    /// depth.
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

/// Records the own store's `answers` to `asks`, so a load posts the own
/// store only the run it held.
fn remember_answers(
    own_held: &Mutex<OwnHeld>,
    replica: u32,
    asks: &[LeafLookup<'_>],
    answers: &[Option<Vec<bool>>],
) {
    let mut held = lock_own_held(own_held);
    for (ask, own) in asks.iter().zip(answers) {
        held.remember_answer(replica, ask.leaf, ask.hashes, own.as_deref());
    }
}

/// The pages of a chained lookup's asks the own store did not answer held,
/// which the reader is asked about.
struct ReaderAsk {
    /// The asks with a missed page, by index.
    asked: Vec<usize>,
    /// Per ask, the positions of its missed pages.
    missed: Vec<Vec<usize>>,
    /// Per ask, its missed pages' hashes and page indices.
    hashes: Vec<Vec<u64>>,
    indices: Vec<Vec<u32>>,
}

impl ReaderAsk {
    fn new(asks: &[LeafLookup<'_>], answers: &[Option<Vec<bool>>]) -> Self {
        let missed: Vec<Vec<usize>> = (asks.iter().zip(answers))
            .map(|(ask, own)| {
                (0..ask.hashes.len())
                    .filter(|&i| own.as_ref().is_none_or(|held| held.get(i) != Some(&true)))
                    .collect()
            })
            .collect();
        let hashes = (asks.iter().zip(&missed))
            .map(|(ask, at)| at.iter().map(|&i| ask.hashes[i]).collect())
            .collect();
        let indices = (asks.iter().zip(&missed))
            .map(|(ask, at)| {
                if ask.page_indices.is_empty() {
                    Vec::new()
                } else {
                    at.iter().map(|&i| ask.page_indices[i]).collect()
                }
            })
            .collect();
        Self {
            asked: (0..asks.len()).filter(|&k| !missed[k].is_empty()).collect(),
            missed,
            hashes,
            indices,
        }
    }

    /// The reader's asks, one per ask with a missed page.
    fn reads(&self, asks: &[LeafLookup<'_>]) -> Vec<LeafLookup<'_>> {
        (self.asked.iter())
            .map(|&k| LeafLookup {
                leaf: asks[k].leaf,
                hashes: &self.hashes[k],
                page_indices: &self.indices[k],
            })
            .collect()
    }

    /// ORs the reader's answers to [`reads`](Self::reads) into `answers`.
    fn merge(
        &self,
        asks: &[LeafLookup<'_>],
        answers: &mut [Option<Vec<bool>>],
        found: Vec<Option<Vec<bool>>>,
    ) {
        for (&k, read) in self.asked.iter().zip(found) {
            let Some(read) = read else {
                continue;
            };
            let held = answers[k].get_or_insert_with(|| vec![false; asks[k].hashes.len()]);
            held.resize(asks[k].hashes.len(), false);
            for (&i, present) in self.missed[k].iter().zip(read) {
                held[i] |= present;
            }
        }
    }
}

/// A [`ChainedStore`] lookup started by
/// [`prefetch_leaves`](LeafStore::prefetch_leaves): the own store's, then the
/// reader's of the pages it missed.
struct PendingChained<R: LeafStore> {
    chain: Mutex<Chain>,
    reader: Arc<R>,
    own_held: Arc<Mutex<OwnHeld>>,
    replica: u32,
    /// Each ask's leaf, hashes and page indices.
    asks: Vec<(LeafId, Vec<u64>, Vec<u32>)>,
    hint: Option<Vec<u8>>,
}

/// Where a [`PendingChained`] lookup is.
enum Chain {
    /// Waiting on the own store.
    Own(Box<dyn PendingLookup>),
    /// The own store's answers, and the reader's lookup of what it missed.
    Read {
        answers: Vec<Option<Vec<bool>>>,
        missed: ReaderAsk,
        read: Box<dyn PendingLookup>,
    },
    /// Answered: the own store held every page.
    Answered(Vec<Option<Vec<bool>>>),
    /// Read, or being moved on.
    Taken,
}

impl<R: LeafStore> PendingChained<R> {
    fn lookups(&self) -> Vec<LeafLookup<'_>> {
        (self.asks.iter())
            .map(|(leaf, hashes, page_indices)| LeafLookup {
                leaf: *leaf,
                hashes,
                page_indices,
            })
            .collect()
    }

    fn chain(&self) -> std::sync::MutexGuard<'_, Chain> {
        self.chain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Moves `chain` past the own store's answer once it is in, or at once
    /// waiting for it when `block`, starting the reader's lookup of the
    /// pages it missed.
    fn advance(&self, chain: Chain, block: bool) -> Chain {
        match chain {
            Chain::Own(own) if block || own.ready() => {
                let asks = self.lookups();
                let mut answers = own.wait();
                answers.resize(asks.len(), None);
                remember_answers(&self.own_held, self.replica, &asks, &answers);
                let missed = ReaderAsk::new(&asks, &answers);
                if missed.asked.is_empty() {
                    return Chain::Answered(answers);
                }
                let read = (self.reader).prefetch_leaves(
                    self.replica,
                    &missed.reads(&asks),
                    self.hint.as_deref(),
                );
                Chain::Read {
                    answers,
                    missed,
                    read,
                }
            }
            chain => chain,
        }
    }
}

impl<R: LeafStore + 'static> PendingLookup for PendingChained<R> {
    fn ready(&self) -> bool {
        let mut chain = self.chain();
        let current = std::mem::replace(&mut *chain, Chain::Taken);
        *chain = self.advance(current, false);
        match &*chain {
            Chain::Answered(_) => true,
            Chain::Read { read, .. } => read.ready(),
            Chain::Own(_) | Chain::Taken => false,
        }
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        let current = std::mem::replace(&mut *self.chain(), Chain::Taken);
        match self.advance(current, true) {
            Chain::Answered(answers) => answers,
            Chain::Read {
                mut answers,
                missed,
                read,
            } => {
                missed.merge(&self.lookups(), &mut answers, read.wait());
                answers
            }
            // Read once: a lookup is waited on only by its owner.
            Chain::Own(_) | Chain::Taken => vec![None; self.asks.len()],
        }
    }

    fn abort(&self) {
        match &*self.chain() {
            Chain::Own(own) => own.abort(),
            Chain::Read { read, .. } => read.abort(),
            Chain::Answered(_) | Chain::Taken => {}
        }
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

/// Read-only shares several other engines wrote, read as one, such as the
/// dKV shares of a pipeline's decoders behind a [`ChainedStore`]. A lookup
/// starts every share's at once and answers with one share's presence: the
/// share holding the most leading pages of the request's asks, so a
/// conversation whose turns one decoder served loads whole. The set remembers
/// which shares held each page it asked about, and a load reads each leaf from
/// the share that held the longest leading run of that load's pages. That
/// share holds at least what the answering share held of them, so the set
/// never prices a page its load would not read. It saves and touches nothing.
pub struct ShareSet<R: LeafStore> {
    pub shares: Vec<R>,
    /// Shared with the lookups [`LeafStore::prefetch_leaves`] started, which
    /// record their answers once every share's is in.
    held: Arc<Mutex<SharesHeld>>,
}

/// The shares a [`ShareSet`] remembers pages for, one bit of a mask each. A
/// later share is read only when a load's first page hashes to it.
const MASKED_SHARES: usize = u64::BITS as usize;

/// Which of a [`ShareSet`]'s shares held each page at the latest lookup that
/// asked about it, as a mask over the set's first [`MASKED_SHARES`] shares.
/// A load forgets nothing, since every request sharing a prefix reads it from
/// the share that holds it; past [`OWN_HELD_CAP`] pages the oldest are
/// forgotten first.
#[derive(Default)]
struct SharesHeld {
    held: HashMap<(u32, LeafId, u64), u64>,
    order: VecDeque<(u32, LeafId, u64)>,
}

fn lock_shares_held(held: &Mutex<SharesHeld>) -> std::sync::MutexGuard<'_, SharesHeld> {
    held.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl SharesHeld {
    /// Records each share's answer to `asks`, `answers[share][ask]`. A page a
    /// share did not answer for counts as missed there.
    fn remember(
        &mut self,
        replica: u32,
        asks: &[(LeafId, Vec<u64>)],
        answers: &[Vec<Option<Vec<bool>>>],
    ) {
        for (k, (leaf, hashes)) in asks.iter().enumerate() {
            for (i, &hash) in hashes.iter().enumerate() {
                let mask = (answers.iter().take(MASKED_SHARES))
                    .enumerate()
                    .filter(|(_, answer)| {
                        answer
                            .get(k)
                            .and_then(Option::as_ref)
                            .and_then(|held| held.get(i))
                            .copied()
                            .unwrap_or(false)
                    })
                    .fold(0u64, |mask, (share, _)| mask | (1 << share));
                self.insert((replica, *leaf, hash), mask);
            }
        }
    }

    fn insert(&mut self, key: (u32, LeafId, u64), mask: u64) {
        if self.held.insert(key, mask).is_none() {
            self.order.push_back(key);
        }
        while self.order.len() > OWN_HELD_CAP {
            if let Some(oldest) = self.order.pop_front() {
                self.held.remove(&oldest);
            }
        }
    }

    /// The share to read `hashes` of `leaf` from: the one that held the
    /// longest leading run of them, then the most of them. A tie goes to the
    /// first tied share from the one the first page hashes to, so shares
    /// holding the same pages split their loads. `None` when no share is
    /// known to hold any.
    fn pick(&self, replica: u32, leaf: LeafId, hashes: &[u64], shares: usize) -> Option<usize> {
        let shares = shares.min(MASKED_SHARES);
        let start = hashes.first().map_or(0, |&first| {
            usize::try_from(first % shares.max(1) as u64).unwrap_or(0)
        });
        let masks: Vec<u64> = (hashes.iter())
            .map(|&hash| self.held.get(&(replica, leaf, hash)).copied().unwrap_or(0))
            .collect();
        (0..shares)
            .map(|share| {
                let holds = |mask: &&u64| **mask & (1 << share) != 0;
                let run = masks.iter().take_while(holds).count();
                (run, masks.iter().filter(holds).count(), share)
            })
            .filter(|&(_, held, _)| held > 0)
            .max_by_key(|&(run, held, share)| {
                (
                    run,
                    held,
                    std::cmp::Reverse((share + shares - start) % shares),
                )
            })
            .map(|(_, _, share)| share)
    }
}

impl<R: LeafStore> ShareSet<R> {
    #[must_use]
    pub fn new(shares: Vec<R>) -> Self {
        Self {
            shares,
            held: Arc::new(Mutex::new(SharesHeld::default())),
        }
    }

    /// The share a load of `hashes` of `leaf` reads from: the one that held
    /// the longest run of them, or with none known to hold any, the one its
    /// first page hashes to, so no one share takes every such load.
    fn share_for(&self, held: &SharesHeld, replica: u32, leaf: LeafId, hashes: &[u64]) -> usize {
        held.pick(replica, leaf, hashes, self.shares.len())
            .unwrap_or_else(|| {
                let shares = self.shares.len().max(1) as u64;
                hashes
                    .first()
                    .map_or(0, |&first| usize::try_from(first % shares).unwrap_or(0))
            })
    }

    fn no_share(reason: &str) -> PostFailure {
        PostFailure {
            reason: reason.to_owned(),
            posted: 0,
            in_flight: None,
        }
    }
}

/// Leading pages held across one request's answers, the measure a
/// [`ShareSet`] picks the share it answers with by.
fn leading_held(answers: &[Option<Vec<bool>>]) -> usize {
    (answers.iter().flatten())
        .map(|held| held.iter().take_while(|&&held| held).count())
        .sum()
}

impl<R: LeafStore> LeafStore for ShareSet<R> {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        self.prefetch_leaves(replica, asks, hint).wait()
    }

    /// Starts every share's lookup, each on its own store's runtime, so a
    /// lookup waits for the slowest share rather than for all of them in
    /// turn. One share is asked as it is, and remembers nothing.
    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Box<dyn PendingLookup> {
        match self.shares.as_slice() {
            [] => Box::new(AnsweredLookup(vec![None; asks.len()])),
            [share] => share.prefetch_leaves(replica, asks, hint),
            shares => Box::new(PendingShares {
                lookups: (shares.iter())
                    .map(|share| share.prefetch_leaves(replica, asks, hint))
                    .collect(),
                held: Arc::clone(&self.held),
                replica,
                asks: (asks.iter())
                    .map(|ask| (ask.leaf, ask.hashes.to_vec()))
                    .collect(),
            }),
        }
    }

    /// Posts each leaf to the share that held the longest run of its pages,
    /// in one round per share.
    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        match self.shares.as_slice() {
            [] => {
                return (loads.iter())
                    .map(|_| Err(Self::no_share("no share to read from")))
                    .collect();
            }
            [share] => return share.post_load_leaves(replica, loads, hint),
            _ => {}
        }
        let picks: Vec<usize> = {
            let held = lock_shares_held(&self.held);
            (loads.iter())
                .map(|load| self.share_for(&held, replica, load.leaf, load.hashes))
                .collect()
        };
        let mut out: Vec<Option<Result<Box<dyn StoreHandle>, PostFailure>>> =
            loads.iter().map(|_| None).collect();
        for (at, share) in self.shares.iter().enumerate() {
            let mine: Vec<usize> = (0..loads.len()).filter(|&k| picks[k] == at).collect();
            if mine.is_empty() {
                continue;
            }
            let posts: Vec<LeafPost<'_>> = mine.iter().map(|&k| loads[k]).collect();
            let mut posted = share.post_load_leaves(replica, &posts, hint).into_iter();
            for k in mine {
                out[k] = Some(posted.next().unwrap_or_else(|| {
                    Err(Self::no_share(
                        "the share answered fewer loads than it was posted",
                    ))
                }));
            }
        }
        (out.into_iter())
            .map(|posted| posted.unwrap_or_else(|| Err(Self::no_share("no share to read from"))))
            .collect()
    }

    fn post_save(
        &self,
        _replica: u32,
        _leaf: LeafId,
        _hashes: &[u64],
        _src: &[u32],
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        Err(Self::no_share(
            "the shares other engines wrote are read-only",
        ))
    }
}

/// A [`ShareSet`] lookup started by
/// [`prefetch_leaves`](LeafStore::prefetch_leaves): every share's at once.
struct PendingShares {
    lookups: Vec<Box<dyn PendingLookup>>,
    held: Arc<Mutex<SharesHeld>>,
    replica: u32,
    /// Each ask's leaf and hashes.
    asks: Vec<(LeafId, Vec<u64>)>,
}

impl PendingLookup for PendingShares {
    fn ready(&self) -> bool {
        self.lookups.iter().all(|lookup| lookup.ready())
    }

    /// Every share's answer, recorded by page, then the answer of the share
    /// holding the most leading pages, the earlier share on a tie, so a
    /// request no share holds answers as the first share.
    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        let Self {
            lookups,
            held,
            replica,
            asks,
        } = *self;
        let mut answers: Vec<Vec<Option<Vec<bool>>>> = (lookups.into_iter())
            .map(|lookup| {
                let mut answer = lookup.wait();
                answer.resize(asks.len(), None);
                answer
            })
            .collect();
        lock_shares_held(&held).remember(replica, &asks, &answers);
        let pick = (answers.iter().enumerate())
            .map(|(share, answer)| (leading_held(answer), std::cmp::Reverse(share)))
            .max()
            .map_or(0, |(_, std::cmp::Reverse(share))| share);
        if answers.is_empty() {
            return vec![None; asks.len()];
        }
        answers.swap_remove(pick)
    }

    fn abort(&self) {
        for lookup in &self.lookups {
            lookup.abort();
        }
    }
}

#[cfg(test)]
#[path = "leaf_tier_tests.rs"]
mod tests;
