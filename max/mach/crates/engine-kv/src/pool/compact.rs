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
//! Huge-page compaction: move a full or window leaf's held pages out of the
//! active huge page that is emptiest by share, so it becomes evictable and a
//! leaf that lacks room can take it.
//!
//! A running request's pages land wherever the cache had room, and a prefix hit
//! holds pages where earlier turns wrote them, so held pages end up in every
//! huge page and none becomes evictable. A leaf whose own huge pages are all
//! held grows only by typing an evictable or pristine huge page: a fixed-size
//! leaf (window, scratch, recurrent) always grows that way, and a full leaf
//! does once its cache is gone. It starves while the other leaves sit on cache.
//! Moving a few held pages (a huge page's held bytes, a few MB) frees a whole
//! huge page without evicting the cache in it.
//!
//! Compaction runs on demand: an admission gate or admission that does not fit
//! records the shared huge pages it lacks and the leaves that lack room
//! ([`Engine::note_short`]), and the next step empties huge pages of the other
//! donor leaves until the pristine and evictable ones, plus those already being
//! emptied, cover the largest such ask. Nothing turned away, nothing moved.
//!
//! Full and window leaves donate: their held pages sit in request slots, and a
//! complete one is published and never written again. Scratch pages are never
//! published and every forward rewrites them. A recurrent leaf's live and
//! successor pages are held from the request's recurrent state, outside its
//! slots, and a live page is rewritten every forward, so neither kind
//! donates.
//!
//! # A move copies first and switches after
//!
//! Emptying huge page `h` (a *drain*) moves each of its active pages `src` to a
//! pristine or evictable slot `dst` of another huge page of the leaf in three steps,
//! so no reader or writer anywhere sees a page whose bytes are not there yet:
//!
//! 1. **Copy.** `dst` is taken as a private page pinned with
//!    [`TierBits::MOVE_PENDING`]: unpublished and in no request slot, so no
//!    peer replica is offered it, no tier save or export reads it, no import
//!    claims it. `src` is pinned with [`TierBits::MOVE_SOURCE`] and stays
//!    published and in its holders' slots, so every reader keeps reading
//!    valid bytes, and nothing can free, reuse or retype it. An
//!    [`Op::Copy`] out of the live page leads the step's ops, on the forward's
//!    stream.
//! 2. **Switch**, once the copy has executed on the device: a forward at or
//!    past the one that carried it retired ([`Engine::take_ops_carried_by`]),
//!    or a driver that runs ops as it takes them took it
//!    ([`Engine::take_ops`]). The entry and every request slot holding `src`
//!    point at `dst` instead, and `dst`'s pin ends. A `src` that another pin
//!    (a tier save, a peer's read) or a non-slot reference (a lease, a
//!    deferred page) still holds waits for it to end; one whose entry changed
//!    under it (evicted, swept) gives the move up and frees `dst`.
//! 3. **Release**, once every forward stamped before the switch has retired:
//!    those may read `src` through lookup tables built before it. `src`'s pin
//!    ends, it frees, and `h` becomes evictable when its last one does.
//!
//! Until step 3, `src` keeps `h` active, so neither the leaf nor a refused
//! import can type or write `h`; [`Engine::compact`] counts the huge pages
//! still being emptied toward the ask, so it does not empty more than asked.
//!
//! # Cost
//!
//! Nothing a step while no admission is turned away (one atomic load on the
//! scheduler's fast path). A search reads the active index
//! ([`super::slab::Pool::emptiest`]): O(candidates x leaves + leaves x
//! ratio / 64), then O(ratio / 64 + active) per candidate to check its active
//! pages, never a scan of every huge page. A search that found nothing does
//! not run again until the pool's epoch moves (a reference or pin dropped, a
//! evictable page freed), so a full, stuck pool costs O(1) a step. Starting a
//! drain reads each evictable page it skips for destinations once. A switch
//! finds a moved page's holders at its slot index, at most O(seated
//! requests) per page moved (none once no request holds it; the scan stops
//! at its last holder), paid once per page actually copied; one settle
//! switches pages until it has charged [`SWITCH_SLOT_READS`] slots, a full
//! scan per page, so a drain's switches spread over steps instead of landing
//! on one.

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use smallvec::SmallVec;

use super::{
    Demand, Engine, Op, Plan, ReqId, accounting,
    ops::CopyDir,
    prefix_index::NodeIdx,
    recurrent::WARMUP_FORWARD_BASE,
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId},
    tier::TierBits,
};

/// Candidate huge pages tried per search, smallest active share first. A
/// candidate fails only on a page it may not move (pinned by a tier save or
/// a peer read, unpublished, in a queued op) or for want of room for its held
/// pages elsewhere, so the cap bounds one search, not where compaction can
/// reach.
const TRIES: usize = 8;

/// Settles a drain waits, after its copies executed, for a source page's
/// other pins and references to end before it gives the move up.
const SETTLE_TRIES: u32 = 256;

/// Request slots one settle reads to switch moves (each switch reads every
/// seated request's slot at the page's index), past the first switch: at a
/// few ns a read, a settle stays well under a millisecond however many rows
/// are seated or pages a drain moves, and the rest switch on later settles.
const SWITCH_SLOT_READS: usize = 1 << 16;

#[cfg(test)]
thread_local! {
    /// Evictable pages one drain's destination search has read, and the reads
    /// of a page it had already read, for the test that bounds the search.
    static DEST_SEEN: std::cell::RefCell<std::collections::HashSet<LittleId>> =
        std::cell::RefCell::default();
    pub(super) static DEST_READS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
thread_local! {
    /// Per switch attempt: whether a request still held the source, and the
    /// request slots the attempt read, for the test that bounds the scan.
    pub(super) static SWITCH_READS: std::cell::RefCell<Vec<(bool, usize)>> =
        std::cell::RefCell::default();
}

#[cfg(test)]
fn note_dest_read(id: LittleId) {
    let again = DEST_SEEN.with(|s| !s.borrow_mut().insert(id));
    DEST_READS.with(|r| {
        let (n, again_n) = r.get();
        r.set((n + 1, again_n + u64::from(again)));
    });
}

/// When a drain's copies have executed on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Carrier {
    /// Not handed out yet: still in [`Compactor::copies`].
    Queued,
    /// Handed out with the ops of forward `f`, which run before it on its
    /// stream: executed once a forward at or past `f` retires.
    Forward(u64),
    /// Handed out to a driver that runs ops as it takes them.
    Taken,
}

/// Where one move of a drain stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MoveState {
    /// The copy may not have executed: `src` holds everything, `dst` is a
    /// pinned private page.
    Copying,
    /// Holders and entry are on `dst`; `src` stays pinned until a forward at
    /// or past `until` (the last stamped at the switch) retires.
    Switched { until: u64 },
    /// Released or given up.
    Done,
}

/// One active page's move.
#[derive(Debug, Clone, Copy)]
pub(super) struct Move {
    pub src: LittleId,
    pub dst: LittleId,
    /// The entry `src` was published under when the move began.
    pub node: NodeIdx,
    pub state: MoveState,
}

/// A huge page being emptied.
#[derive(Debug, Clone)]
pub(super) struct Drain {
    pub leaf: LeafId,
    pub h: u32,
    pub carrier: Carrier,
    pub moves: Vec<Move>,
    /// Settles since the copies executed.
    settles: u32,
}

/// What a switch attempt found.
enum Switch {
    Done,
    Wait,
    GiveUp,
}

/// [`Engine::compact`]'s state.
#[derive(Debug)]
pub(super) struct Compactor {
    /// The leaves whose huge pages may be emptied (full and window), as a bit
    /// per leaf index.
    donors: u64,
    /// The pristine plus evictable huge pages the admissions turned away since
    /// the last step asked for (the largest ask). Atomic because the
    /// admission gate is a `&self` check.
    want: AtomicU64,
    /// The leaves those admissions found short of room
    /// ([`accounting::huge_short`]), which may not donate.
    short_leaves: AtomicU64,
    /// What the last step's ask lacked before compacting, for the gauge.
    missing: u64,
    /// The copies of drains not handed out yet, kept out of the engine's
    /// `ops`, which [`Engine::take_ops`] filters by later frees: both ends are
    /// pinned, so nothing may drop them.
    pub(super) copies: Vec<Op>,
    /// Huge pages being emptied, oldest first.
    pub(super) drains: Vec<Drain>,
    /// The pool epoch and donor set of the last search that found nothing:
    /// the same pair finds nothing again.
    stuck: Option<(u64, u64)>,
    /// The last forward stamped and the last retired on this engine.
    stamped: u64,
    retired: u64,
    /// A retire advanced `retired`, or copies were handed out, since the
    /// drains last settled: a retire settles only then, so a step's many
    /// retires of one forward walk the moves once.
    settle_due: bool,
    /// Whether the scheduler should run [`Engine::service_compaction`] this
    /// step: an ask is waiting or a drain is in flight. Read without the
    /// manager's lock on the scheduler's fast path.
    flag: Arc<AtomicBool>,
}

impl Clone for Compactor {
    fn clone(&self) -> Self {
        Compactor {
            donors: self.donors,
            want: AtomicU64::new(self.want.load(Ordering::Relaxed)),
            short_leaves: AtomicU64::new(self.short_leaves.load(Ordering::Relaxed)),
            missing: self.missing,
            copies: self.copies.clone(),
            drains: self.drains.clone(),
            stuck: self.stuck,
            stamped: self.stamped,
            retired: self.retired,
            settle_due: self.settle_due,
            // A clone answers for itself, not for the engine it came from.
            flag: Arc::new(AtomicBool::new(self.flag.load(Ordering::Relaxed))),
        }
    }
}

impl Compactor {
    pub(super) fn new(plan: &Plan) -> Self {
        Compactor {
            donors: plan
                .leaves
                .iter()
                .filter(|l| {
                    matches!(l.class.kind(), LeafKind::Full | LeafKind::Window { .. })
                        && !l.class.sparse_offload()
                        && l.id.index() < 64
                })
                .fold(0, |bits, l| bits | 1 << l.id.index()),
            want: AtomicU64::new(0),
            short_leaves: AtomicU64::new(0),
            missing: 0,
            copies: Vec::new(),
            drains: Vec::new(),
            stuck: None,
            stamped: 0,
            retired: 0,
            settle_due: false,
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Forward `f` was stamped on this engine. A warmup forward
    /// ([`WARMUP_FORWARD_BASE`] on) never retires here and reads only its own
    /// claims, released right after: counting it would leave every later
    /// switch waiting for it, its source pinned for good.
    pub(super) fn stamped(&mut self, f: u64) {
        if f < WARMUP_FORWARD_BASE {
            self.stamped = self.stamped.max(f);
        }
    }

    /// Forward `f` retired on this engine: every op and forward enqueued
    /// before it on the replica's stream has executed. A warmup forward says
    /// nothing about the served ones.
    pub(super) fn retired(&mut self, f: u64) {
        if f > self.retired && f < WARMUP_FORWARD_BASE {
            self.retired = f;
            self.settle_due = true;
        }
    }

    /// The drains whose copies were just handed out now run with `carrier`.
    /// Copies a warmup forward carries run before the next served forward
    /// too, and only its retire says so.
    pub(super) fn handed_out(&mut self, carrier: Carrier) {
        let carrier = match carrier {
            Carrier::Forward(f) if f >= WARMUP_FORWARD_BASE => Carrier::Forward(self.stamped + 1),
            c => c,
        };
        for d in &mut self.drains {
            if d.carrier == Carrier::Queued {
                d.carrier = carrier;
                self.settle_due = true;
            }
        }
    }

    fn executed(&self, c: Carrier) -> bool {
        match c {
            Carrier::Queued => false,
            Carrier::Forward(f) => self.retired >= f,
            Carrier::Taken => true,
        }
    }

    fn draining(&self, h: u32) -> bool {
        self.drains.iter().any(|d| d.h == h)
    }
}

impl Engine {
    /// Pristine plus evictable huge pages, prompt-checkpoint holds counted
    /// as dropped as [`accounting::huge_short`] counts them: what a
    /// fixed-size leaf can type.
    fn shared_huge(&self) -> u64 {
        let u = self.usage();
        u.pristine + u.evictable
    }

    /// Record that `demand` (with `own_hit` claimed) did not fit: ask the
    /// next step for the shared huge pages it lacks, and keep the leaves that
    /// lack room from donating ([`accounting::huge_short`]). O(leaves + own
    /// hit); called only on a "no".
    pub(super) fn note_short(&self, demand: &Demand, own_hit: &[(LeafId, LittleId)]) {
        if self.cfg.max_huge_blocks_compacted_per_step == 0 {
            return;
        }
        let (short, short_leaves) =
            accounting::huge_short(&self.pool, demand, own_hit, &self.held_supply(own_hit));
        if short > 0 {
            self.compactor
                .want
                .fetch_max(self.shared_huge() + short, Ordering::Relaxed);
            self.compactor
                .short_leaves
                .fetch_or(short_leaves, Ordering::Relaxed);
            self.compactor.flag.store(true, Ordering::Relaxed);
        }
    }

    /// Huge pages the last step's turned-away admissions lacked before it
    /// compacted, beyond those already being emptied: 0 while every admission
    /// fits.
    #[must_use]
    pub fn missing_free_huge_blocks(&self) -> u64 {
        self.compactor.missing
    }

    /// Set while compaction has work this step (an ask waits, or a drain is in
    /// flight): the scheduler then calls [`Engine::service_compaction`] even
    /// on a step whose rows all fit their pages. Shared, so it reads without
    /// the engine's lock.
    #[must_use]
    pub fn compaction_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.compactor.flag)
    }

    /// Huge pages being emptied (drains in flight).
    #[must_use]
    pub fn compactions_in_flight(&self) -> usize {
        self.compactor.drains.len()
    }

    /// Settle the drains in flight and answer any ask: what
    /// [`Engine::begin_step`] runs first, for a step that has no grow to plan.
    pub fn service_compaction(&mut self) {
        self.compact();
    }

    /// Settle the drains in flight (no new search): what a retiring forward
    /// runs. O(1) without a drain, or when neither `retired` advanced nor a
    /// copy was handed out since the last settle (the step's other retires).
    pub(super) fn settle_compaction(&mut self) {
        if self.compactor.settle_due && !self.compactor.drains.is_empty() {
            self.settle_moves();
            self.update_flag();
        }
    }

    fn update_flag(&self) {
        let asked = self.compactor.want.load(Ordering::Relaxed) > 0;
        self.compactor.flag.store(
            asked || !self.compactor.drains.is_empty(),
            Ordering::Relaxed,
        );
    }

    /// Settle the drains in flight, then empty up to
    /// [`super::EngineConfig::max_huge_blocks_compacted_per_step`] huge pages
    /// while pristine, evictable and draining ones fall short of what the
    /// admissions turned away since the last step asked for. Called once a
    /// step. See the module docs for the cost.
    pub(super) fn compact(&mut self) {
        self.settle_moves();
        let want = std::mem::take(self.compactor.want.get_mut());
        let short_leaves = std::mem::take(self.compactor.short_leaves.get_mut());
        let covered = |e: &Self| e.shared_huge() + e.compactor.drains.len() as u64;
        self.compactor.missing = want.saturating_sub(covered(self));
        // No donor outside the short leaves: nothing to empty, and no scan.
        let donors = self.compactor.donors & !short_leaves;
        if self.compactor.missing == 0
            || donors == 0
            || self.cfg.max_huge_blocks_compacted_per_step == 0
            || self.compactor.stuck == Some((self.pool.epoch(), donors))
        {
            self.update_flag();
            return;
        }
        for _ in 0..self.cfg.max_huge_blocks_compacted_per_step {
            if covered(self) >= want {
                break;
            }
            if !self.compact_one(donors) {
                self.stats.compaction_scans_with_no_candidates += 1;
                self.compactor.stuck = Some((self.pool.epoch(), donors));
                break;
            }
        }
        self.update_flag();
    }

    /// Start emptying one huge page of a `donors` leaf (a bit per leaf
    /// index); false if none can be. Candidates go by active share, not active
    /// count: the bytes a move copies are the active share of a huge page, and
    /// leaves differ in pages per huge page.
    fn compact_one(&mut self, donors: u64) -> bool {
        self.stats.compaction_scans += 1;
        // A huge page whose only active pages are held already counts as
        // supply: draining it would drop the holds and gain nothing, so it
        // takes no candidate slot. The scan walks past every such huge page
        // as well as the draining ones, so a call costs O((TRIES + draining
        // + hold-only huge pages) x leaves), which grows with the requests
        // that hold; `stuck` bounds how often it runs, not that.
        let cands = self.pool.emptiest(donors, TRIES, |h| {
            self.compactor.draining(h) || self.only_held(h)
        });
        for (leaf, h, active) in cands {
            // Every active page must fit outside `h` and the leaf's other
            // draining huge pages, in the pristine and evictable pages of its active huge
            // pages (where `start_drain` looks), or a drain would stop
            // partway.
            let mut room = self.pool.active_supply(leaf);
            for x in std::iter::once(h).chain(
                self.compactor
                    .drains
                    .iter()
                    .filter(|d| d.leaf == leaf)
                    .map(|d| d.h),
            ) {
                let info = &self.pool.huge[x as usize];
                room = room.saturating_sub(u64::from(info.pristine) + u64::from(info.evictable));
            }
            // A page only checkpoint holds keep needs no destination: the
            // drain leaves it and drops its holds.
            let held = self.pool.hold_only().get(&h).copied().unwrap_or(0);
            let needed = u64::from(active).saturating_sub(u64::from(held));
            if room < needed || !self.pages_movable(leaf, h) {
                continue;
            }
            if self.start_drain(leaf, h) {
                // A page only checkpoint holds keep is cache here: the drain
                // left it, and dropping the holds caches it.
                self.stats.compaction_dropped_held_pages += self.drop_holds_in(leaf, h);
                self.stats.compaction_moved_huge_blocks += 1;
                return true;
            }
        }
        false
    }

    /// Whether every active page of huge page `h` is one only checkpoint holds
    /// keep, so it already counts as supply and draining it gains nothing.
    /// O(1).
    pub(super) fn only_held(&self, h: u32) -> bool {
        self.pool
            .hold_only()
            .get(&h)
            .is_some_and(|n| *n > 0 && *n == self.pool.huge[h as usize].active)
    }

    /// Whether every active page of `leaf` in `h` may move by its own state:
    /// unpinned (no tier save or load, no peer's read, no move), published
    /// under a full-page entry, not cached under an image, not dying, not in
    /// a queued op. O(ratio / 64 + active).
    fn pages_movable(&self, leaf: LeafId, h: u32) -> bool {
        self.pool.active_in(leaf, h).all(|id| {
            let m = self.pool.meta(leaf, id);
            m.pins == 0
                && m.node
                    .is_some_and(|n| self.chain.node(n).tail == 0 && self.chain.node(n).depth > 0)
                && m.image.is_none()
                && !m.dead_pending
                && !self.op_pages.contains(&(leaf, id))
        })
    }

    /// Begin moving every active page of `leaf` out of `h` (step 1 of the module
    /// docs): pin each source, take and pin a private destination outside
    /// `h` and the other draining huge pages, queue the copies. All or none:
    /// a destination that cannot be had unwinds what began. A page only
    /// checkpoint holds keep is not moved: the caller drops those holds once
    /// the drain began, which caches the page.
    fn start_drain(&mut self, leaf: LeafId, h: u32) -> bool {
        #[cfg(test)]
        DEST_SEEN.with(|s| s.borrow_mut().clear());
        // A page only checkpoint holds keep stays: the caller drops the holds.
        let srcs: SmallVec<[LittleId; 16]> = self
            .pool
            .active_in(leaf, h)
            .filter(|id| !self.pool.is_hold_only(leaf, *id))
            .collect();
        if srcs.is_empty() {
            return true;
        }
        let mut moves: Vec<Move> = Vec::with_capacity(srcs.len());
        // The evictable pages destinations evict, read once for the whole drain.
        let mut spare: Vec<LittleId> = Vec::new();
        let left = srcs.len();
        for src in srcs {
            let Some(dst) = self.move_destination(leaf, h, left - moves.len(), &mut spare) else {
                self.unwind(leaf, &moves);
                return false;
            };
            self.pool.take(leaf, dst);
            let m = self.pool.meta_mut(leaf, dst);
            m.pins = 1;
            m.tier = TierBits::MOVE_PENDING;
            self.pool.add_pin(leaf, src, TierBits::MOVE_SOURCE);
            let node = self
                .pool
                .meta(leaf, src)
                .node
                .expect("a movable page is published");
            moves.push(Move {
                src,
                dst,
                node,
                state: MoveState::Copying,
            });
        }
        for mv in &moves {
            // The copy overwrites the whole page: bytes another leaf left are
            // gone.
            let _ = self.pool.take_stale(leaf, mv.dst);
            self.compactor.copies.push(Op::Copy {
                leaf,
                src: mv.src,
                dst: mv.dst,
                dir: CopyDir::OutOfLive,
            });
        }
        self.stats.compaction_moved_small_blocks += moves.len() as u64;
        // New pages of the leaf go to its other huge pages first while `h`
        // drains.
        self.pool.open_to_back(leaf, h);
        self.compactor.drains.push(Drain {
            leaf,
            h,
            carrier: Carrier::Queued,
            moves,
            settles: 0,
        });
        true
    }

    /// A pristine page of `leaf` outside `h` and the draining huge pages, else
    /// the oldest evictable one there, evicted. `spare` keeps, oldest last, the
    /// evictable pages the drain's first search for one found (up to `want`, the
    /// moves left), so its later moves pop the next instead of reading the
    /// cache from its head again past the avoided huge pages' pages (the
    /// leaf's oldest, for the emptiest huge page). O(draining huge pages +
    /// ratio / 64) per call, plus once per drain the evictable pages that search
    /// skips.
    fn move_destination(
        &mut self,
        leaf: LeafId,
        h: u32,
        want: usize,
        spare: &mut Vec<LittleId>,
    ) -> Option<LittleId> {
        let avoid = |e: &Self, x: u32| x == h || e.compactor.draining(x);
        if let Some(id) = self.pool.open_pristine_except(leaf, |x| avoid(self, x)) {
            return Some(id);
        }
        loop {
            if spare.is_empty() {
                *spare = self
                    .pool
                    .active_evictable(leaf)
                    .filter(|id| {
                        #[cfg(test)]
                        note_dest_read(*id);
                        !avoid(self, self.pool.locate(leaf, *id).0)
                    })
                    .take(want)
                    .collect();
                spare.reverse();
            }
            let id = spare.pop()?;
            // Evicting a page never evicts another of its leaf, so the rest
            // stay evictable; check anyway rather than evict an active page.
            if self.pool.meta(leaf, id).state != PageState::Evictable {
                continue;
            }
            self.evict_cached(leaf, id);
            return (self.pool.meta(leaf, id).state == PageState::Pristine).then_some(id);
        }
    }

    /// Undo moves whose copies were never handed out.
    fn unwind(&mut self, leaf: LeafId, moves: &[Move]) {
        for mv in moves {
            self.unpin(leaf, mv.src, TierBits::MOVE_SOURCE);
            self.unpin(leaf, mv.dst, TierBits::MOVE_PENDING);
        }
    }

    /// A prefix-cache reset drops what only the cache holds, and a page held
    /// by its move's pin alone is cache: unpublish it, so the move gives up
    /// (its entry changed) instead of switching the entry to the copy, and
    /// both pages free once the copy has executed. A source a request or a
    /// lease still holds stays published, as every held page does through a
    /// reset. O(moves); a reset is rare.
    pub(super) fn drop_unheld_move_sources(&mut self) {
        let unheld: Vec<(LeafId, LittleId)> = self
            .compactor
            .drains
            .iter()
            .flat_map(|d| d.moves.iter().map(move |mv| (d.leaf, mv)))
            .filter(|(leaf, mv)| {
                let m = self.pool.meta(*leaf, mv.src);
                mv.state == MoveState::Copying && m.refcnt == 1 && m.pins == 1
            })
            .map(|(leaf, mv)| (leaf, mv.src))
            .collect();
        for (leaf, src) in unheld {
            self.drop_published(leaf, src);
        }
    }

    /// Advance every drain whose copies have executed: switch what can switch
    /// (step 2), release what every older reader has retired past (step 3),
    /// and drop drains with nothing left. O(drains) while none advances.
    fn settle_moves(&mut self) {
        if self.compactor.drains.is_empty() {
            return;
        }
        self.compactor.settle_due = false;
        let mut drains = std::mem::take(&mut self.compactor.drains);
        let mut reads = SWITCH_SLOT_READS;
        drains.retain_mut(|d| {
            if !self.compactor.executed(d.carrier) {
                return true;
            }
            d.settles += 1;
            let give_up = d.settles > SETTLE_TRIES;
            let leaf = d.leaf;
            for mv in &mut d.moves {
                if mv.state == MoveState::Copying && reads > 0 {
                    reads = reads.saturating_sub(self.reqs.len().max(1));
                    match self.switch_move(leaf, mv) {
                        Switch::Done => {
                            mv.state = MoveState::Switched {
                                until: self.compactor.stamped,
                            };
                            self.stats.compaction_switched_small_blocks += 1;
                        }
                        Switch::Wait if !give_up => {}
                        Switch::Wait | Switch::GiveUp => {
                            self.unpin(leaf, mv.src, TierBits::MOVE_SOURCE);
                            self.unpin(leaf, mv.dst, TierBits::MOVE_PENDING);
                            mv.state = MoveState::Done;
                            self.stats.compaction_abandoned_small_blocks += 1;
                        }
                    }
                }
                if let MoveState::Switched { until } = mv.state
                    && self.compactor.retired >= until
                {
                    self.unpin(leaf, mv.src, TierBits::MOVE_SOURCE);
                    mv.state = MoveState::Done;
                    self.stats.compaction_released_small_blocks += 1;
                }
            }
            let live = d.moves.iter().any(|m| m.state != MoveState::Done);
            if !live {
                // Nothing allocates during a settle, so a huge page with no
                // active page of the leaf left is the one the drain emptied: it
                // became evictable (or pristine), not one retyped since.
                let info = &self.pool.huge[d.h as usize];
                if info.leaf != Some(leaf) || info.active == 0 {
                    self.stats.compaction_emptied_huge_blocks += 1;
                }
            }
            live
        });
        // Nothing above starts a drain.
        debug_assert!(self.compactor.drains.is_empty());
        self.compactor.drains = drains;
    }

    /// Step 2 for one move whose copy has executed: point its entry and every
    /// request slot holding `src` at `dst`. O(seated requests).
    fn switch_move(&mut self, leaf: LeafId, mv: &Move) -> Switch {
        let (src, dst, node) = (mv.src, mv.dst, mv.node);
        let m = self.pool.meta(leaf, src);
        if m.state != PageState::Active
            || m.node != Some(node)
            || self.chain.node(node).local_page(leaf) != Some(src)
            || m.image.is_some()
        {
            // Evicted, swept or relinked since: the copy fills nothing.
            return Switch::GiveUp;
        }
        if m.pins != 1 {
            // A tier save or a peer's copy still reads it here.
            return Switch::Wait;
        }
        let need = m.refcnt - 1;
        // A published page sits at the slot of its entry's page index.
        let p = self.chain.node(node).depth - 1;
        #[cfg(test)]
        let read = std::cell::Cell::new(0_usize);
        // Every non-null slot is a reference, so the scan stops once it has
        // found the `need` references that are not the pin, and a page no
        // request holds any more reads no slot at all.
        let scan = if need == 0 {
            None
        } else {
            Some(self.reqs.iter())
        };
        let holders: SmallVec<[ReqId; 4]> = scan
            .into_iter()
            .flatten()
            .filter(|(_, r)| {
                #[cfg(test)]
                read.set(read.get() + 1);
                r.slots[leaf.index()].pages.get(p as usize) == Some(&src)
            })
            .map(|(id, _)| *id)
            .take(need as usize)
            .collect();
        #[cfg(test)]
        SWITCH_READS.with(|s| s.borrow_mut().push((need > 0, read.get())));
        if holders.len() as u64 != u64::from(need) {
            // A lease or a deferred page holds it too: wait for it to drop.
            return Switch::Wait;
        }
        let carried = TierBits::SAVED
            .with(TierBits::FAILED)
            .with(TierBits::RESTORED)
            .with(TierBits::FROM_PEER)
            .with(TierBits::REMOTE);
        let old = self.pool.meta(leaf, src).clone();
        self.chain.replace_local(node, leaf, dst);
        {
            let d = self.pool.meta_mut(leaf, dst);
            d.node = Some(node);
            d.bucket = old.bucket;
            d.window_checkpoint = old.window_checkpoint;
            d.window_branch = old.window_branch;
            d.rung_kind = old.rung_kind;
            d.stamp = old.stamp;
            d.dead_pending = old.dead_pending;
            for bit in [
                TierBits::SAVED,
                TierBits::FAILED,
                TierBits::RESTORED,
                TierBits::FROM_PEER,
                TierBits::REMOTE,
            ] {
                if old.tier.contains(bit) {
                    d.tier = d.tier.with(bit);
                }
            }
        }
        {
            let s = self.pool.meta_mut(leaf, src);
            s.node = None;
            s.dead_pending = false;
            s.window_checkpoint = false;
            s.window_branch = false;
            s.tier = s.tier.without(carried);
        }
        for id in holders {
            self.claim_page(leaf, dst);
            if let Some(r) = self.reqs.get_mut(&id) {
                r.slots[leaf.index()].pages[p as usize] = dst;
            }
            self.release_page(leaf, src);
        }
        self.unpin(leaf, dst, TierBits::MOVE_PENDING);
        Switch::Done
    }
}
