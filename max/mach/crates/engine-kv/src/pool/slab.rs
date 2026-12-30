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
//! Huge pages, per-leaf little-page slabs and placement.
//!
//! A huge page is `Pristine` (untyped) or typed to one leaf and carved into
//! `ratio[leaf]` little pages. Every little page is `Pristine` (empty),
//! `Active` (referenced by a request slot, a lease or a pin) or `Evictable`
//! (published, unreferenced). A huge page takes the highest state of its
//! little pages: active if any is active, else evictable if any is evictable,
//! else it returns to `Pristine`. Each leaf's null page is held for life, so
//! its huge page never returns to `Pristine` and is never evicted whole.
//! The lists follow MAX Serve's `JengaBlockPool`: each leaf keeps one list of
//! its unreferenced pages and one list holds the zero-reference huge pages.
//! The pool only moves counters and lists; deciding what to evict and
//! detaching chain nodes is the engine's job.

use smallvec::SmallVec;

use super::{
    accounting::{Held, LeafUsage},
    active_index::ActiveIndex,
    evict::{Bucket, EvictKey},
    free_list::FreeList,
    geometry::Plan,
    images::ImageIdx,
    prefix_index::NodeIdx,
    spec::{LeafId, LittleId},
    tier::TierBits,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageState {
    /// Unreferenced and holding nothing reusable.
    Pristine,
    /// Referenced by a request, lease or pin.
    Active,
    /// Unreferenced but published: cached for reuse until evicted.
    Evictable,
}

/// Slot-metadata reads on this thread so far, for the tests that bound a
/// caller's per-step work.
#[cfg(test)]
pub(super) fn meta_reads() -> u64 {
    READS.with(|r| r.get().0)
}

#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // independent per-page flags
pub struct LittleMeta {
    pub state: PageState,
    /// Request slots, lease entries and pins pointing at the page.
    pub refcnt: u32,
    /// The pin part of `refcnt` (in-flight load, save or export).
    pub pins: u32,
    /// The prompt-checkpoint hold part of `refcnt` (`engine-kv::pool::hold`):
    /// one per running request holding the page.
    pub holds: u32,
    /// A hold kept the page and no admission has hit it since: the first
    /// to hit it counts in `checkpoint_hold_hits` and clears this.
    pub was_held: bool,
    /// The chain node the page is published under.
    pub node: Option<NodeIdx>,
    /// The image the page is cached under once its rows are written.
    pub image: Option<ImageIdx>,
    pub bucket: Bucket,
    /// Why the rung on this page was published; `None` for other pages.
    pub rung_kind: Option<super::recurrent::RungKind>,
    pub window_checkpoint: bool,
    /// The page lies in a checkpoint window ending at a branch point, which
    /// sibling branches resume from (see `Engine::reclaim_windows`).
    pub window_branch: bool,
    pub stamp: u64,
    pub tier: TierBits,
    /// Held when the chain sweep killed it: it enters `Dead` once released.
    pub dead_pending: bool,
    /// The bytes under the page belong to another leaf: its huge page was
    /// typed to a different leaf before this one. Cleared when the page is
    /// handed out fresh, which zeroes it (see [`Pool::take_stale`]).
    pub stale: bool,
    /// Pinned for a save while it was cached, by save-before-evict: once the
    /// pin goes it returns to the head of its bucket, where it was found, with
    /// its release stamp. A given-way checkpoint hold sets it too, to return
    /// the page as of the hold's start. A request's claim makes it an ordinary
    /// held page.
    pub refront: bool,
    /// The bucket the page is counted under in its huge page's
    /// [`Pool::bucket_counts`], `Some` exactly while it is cached.
    counted: Option<Bucket>,
}

impl LittleMeta {
    fn fresh() -> Self {
        LittleMeta {
            state: PageState::Pristine,
            refcnt: 0,
            pins: 0,
            holds: 0,
            was_held: false,
            node: None,
            image: None,
            bucket: Bucket::Default,
            rung_kind: None,
            window_checkpoint: false,
            window_branch: false,
            stamp: 0,
            tier: TierBits::NONE,
            dead_pending: false,
            stale: false,
            refront: false,
            counted: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HugeInfo {
    /// `None` is `Pristine`.
    pub leaf: Option<LeafId>,
    pub active: u32,
    pub evictable: u32,
    pub pristine: u32,
    /// The leaf the page was last typed to, kept while it is `Pristine`;
    /// `None` until its first typing (the arena starts zeroed).
    pub last_leaf: Option<LeafId>,
}

/// What [`Pool::decref`] did with the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decref {
    StillActive,
    /// Published: evictable, retained on the release LRU for reuse.
    Evictable,
    /// Unpublished: pristine again, returned to the free list.
    Pristine,
}

/// [`Pool::idle`] class of a pristine huge page; an evictable one is filed under
/// `1 + ` the bucket of its most valuable cached page.
const PRISTINE: usize = 0;
const NOT_IDLE: u8 = u8::MAX;

#[cfg(test)]
thread_local! {
    /// Slot-metadata reads and free-bit word reads on this thread, for the
    /// tests that bound the allocator's per-page work.
    static READS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
fn count_reads(metas: u64, words: u64) {
    READS.with(|r| {
        let (m, w) = r.get();
        r.set((m + metas, w + words));
    });
}

#[derive(Debug, Clone)]
pub struct Pool {
    ratios: Vec<u32>,
    pub(super) huge: Vec<HugeInfo>,
    /// Per leaf, indexed by `LittleId`: the `ratio` slots of each of the `M`
    /// huge pages.
    pub(super) littles: Vec<Vec<LittleMeta>>,
    /// Per leaf, MAX's `free_little_blocks`: every unreferenced little page of
    /// a huge page typed to the leaf, evictable or active, as lists that read as
    /// one: free pages, then cached pages by bucket (`Dead`, `Demoted`,
    /// `Default`), each in release order. Allocation takes the head.
    free_pages: Vec<FreeList<u32>>,
    /// Per leaf, one bit per `LittleId`, set while the page is on
    /// `free_pages`: finds a huge page's lowest free slot a word at a time
    /// instead of reading every slot's metadata.
    free_bits: Vec<Vec<u64>>,
    lru: Vec<[FreeList<u32>; 3]>,
    /// Per leaf, the cached pages of active huge pages, in the same order:
    /// packing takes the head without spending a shared unit. A huge page
    /// that stops being evictable appends its cached pages in stamp order.
    active_lru: Vec<[FreeList<u32>; 3]>,
    /// Per leaf, the ordinary evictable pages not yet saved to the tier, in
    /// release order: save-before-evict candidates.
    saveable: Vec<FreeList<u32>>,
    /// Per leaf, active huge pages with a free page.
    open: Vec<FreeList<u32>>,
    /// MAX's `free_huge_blocks`, the zero-reference huge pages: pristine ones,
    /// then evictable ones under the bucket of their most valuable cached page.
    /// Pages enter their class at the tail when they become evictable or a page
    /// is promoted; stamps grow, so the class stays in order of its newest page
    /// in O(1). A page whose best page is demoted or evicted is re-filed at the
    /// tail of its new class: the one approximation.
    idle: [FreeList<u32>; 4],
    /// Each huge page's class in `idle`, or `NOT_IDLE` while active.
    idle_class: Vec<u8>,
    /// Per leaf, the sums of its typed huge pages' counters, so `usage` (read
    /// every step) costs O(leaves), not a scan of every huge page. Kept by
    /// `reclassify`, which ends every change to a huge page's counters.
    sums: Vec<LeafUsage>,
    /// The part of `sums` from evictable huge pages, so the exact fit check
    /// ([`super::accounting::plan`]) splits each leaf's free and cached pages
    /// into active and shared supply without a scan. Kept beside `sums`.
    evictable_sums: Vec<LeafUsage>,
    /// Typed huge pages with a free slot.
    typed_not_full: u64,
    /// What each huge page last added to `sums`.
    shares: Vec<Share>,
    /// Per huge page, its cached pages by bucket, so the best one's bucket,
    /// which files an evictable page, is O(1) instead of a scan of `ratio`
    /// slots.
    bucket_counts: Vec<[u32; 3]>,
    /// Per leaf, one bit per `LittleId`, set while the page is active: lists a
    /// huge page's active pages a word at a time (compaction's movability
    /// check) instead of reading every slot's metadata.
    active_bits: Vec<Vec<u64>>,
    /// The active huge pages of each leaf by active count (compaction's
    /// candidates), filed by `reclassify`.
    active_index: ActiveIndex,
    /// Counts the changes that can let a compaction search that found nothing
    /// succeed: a reference or pin dropped, an evictable page freed. A search that
    /// failed runs again only once this moved ([`super::compact`]).
    epoch: u64,
    /// Counts the changes to an evictable huge page's counters: a page of it
    /// referenced, evicted or moved. A retire dedup that every remaining slot
    /// refused because its canonical copy sat in an evictable huge page runs
    /// again only once this moved ([`super::Engine::dedup_completed`]).
    evictable_epoch: u64,
    /// Huge pages `0..pinned` are the leaves' pinned ones.
    pinned: u32,
    /// Per huge page, its pages only prompt-checkpoint holds reference
    /// (`refcnt == holds`): what dropping every hold caches. Kept on every
    /// reference and hold change.
    hold_only: Held,
}

fn add_share(s: &mut LeafUsage, pristine: u32, active: u32, evictable: u32) {
    s.pristine += u64::from(pristine);
    s.active += u64::from(active);
    s.evictable += u64::from(evictable);
    s.huge_pages += 1;
}

fn sub_share(s: &mut LeafUsage, pristine: u32, active: u32, evictable: u32) {
    s.pristine -= u64::from(pristine);
    s.active -= u64::from(active);
    s.evictable -= u64::from(evictable);
    s.huge_pages -= 1;
}

/// One huge page's contribution to [`Pool`]'s usage sums.
#[derive(Debug, Clone, Copy, Default)]
struct Share {
    leaf: Option<LeafId>,
    evictable_huge: bool,
    pristine: u32,
    active: u32,
    evictable: u32,
}

impl Pool {
    /// The pool of `plan`, each leaf's null page held on its pinned huge page.
    #[must_use]
    pub fn new(plan: &Plan) -> Self {
        let mut pool = Self::unpinned(plan);
        pool.pinned = u32::try_from(plan.leaves.len()).expect("leaf count fits u32");
        for l in &plan.leaves {
            let null = pool.claim(plan.pinned_huge(l.id), l.id);
            debug_assert_eq!(null, plan.null_id(l.id));
        }
        pool
    }

    /// [`Self::new`] without the pinned huge pages: the slab tests' pool.
    #[must_use]
    pub(super) fn unpinned(plan: &Plan) -> Self {
        let m = plan.huge_pages as usize;
        let ratios: Vec<u32> = plan.leaves.iter().map(|l| l.ratio).collect();
        let littles = ratios
            .iter()
            .map(|r| vec![LittleMeta::fresh(); m * *r as usize])
            .collect();
        let per_leaf = |len: &dyn Fn(u32) -> usize| -> Vec<FreeList<u32>> {
            ratios.iter().map(|r| FreeList::new(len(*r))).collect()
        };
        let buckets = || -> Vec<[FreeList<u32>; 3]> {
            let lists = |r: u32| std::array::from_fn(|_| FreeList::new(m * r as usize));
            ratios.iter().map(|r| lists(*r)).collect()
        };
        let active_bits = ratios
            .iter()
            .map(|r| vec![0; (m * *r as usize).div_ceil(64)])
            .collect();
        let active_index = ActiveIndex::new(&ratios, m);
        let mut idle: [FreeList<u32>; 4] = std::array::from_fn(|_| FreeList::new(m));
        for h in 0..plan.huge_pages {
            idle[PRISTINE].insert(h);
        }
        Pool {
            free_pages: per_leaf(&|r| m * r as usize),
            free_bits: ratios
                .iter()
                .map(|r| vec![0; (m * *r as usize).div_ceil(64)])
                .collect(),
            lru: buckets(),
            active_lru: buckets(),
            saveable: per_leaf(&|r| m * r as usize),
            open: per_leaf(&|_| m),
            idle,
            idle_class: vec![0; m],
            huge: vec![
                HugeInfo {
                    leaf: None,
                    active: 0,
                    evictable: 0,
                    pristine: 0,
                    last_leaf: None,
                };
                m
            ],
            ratios,
            littles,
            hold_only: Held::new(),
            sums: vec![LeafUsage::default(); plan.leaves.len()],
            evictable_sums: vec![LeafUsage::default(); plan.leaves.len()],
            typed_not_full: 0,
            shares: vec![Share::default(); m],
            bucket_counts: vec![[0; 3]; m],
            active_bits,
            active_index,
            epoch: 0,
            evictable_epoch: 0,
            pinned: 0,
        }
    }

    #[must_use]
    pub fn n_leaves(&self) -> usize {
        self.ratios.len()
    }

    #[must_use]
    pub fn ratio(&self, leaf: LeafId) -> u32 {
        self.ratios[leaf.index()]
    }

    #[must_use]
    pub fn huge_count(&self) -> u32 {
        u32::try_from(self.huge.len()).expect("huge page count fits u32")
    }

    /// The huge page and slot a little page lives in.
    #[must_use]
    pub fn locate(&self, leaf: LeafId, id: LittleId) -> (u32, u32) {
        let r = self.ratios[leaf.index()];
        (id.0 / r, id.0 % r)
    }

    #[must_use]
    pub fn id_at(&self, leaf: LeafId, huge: u32, slot: u32) -> LittleId {
        LittleId(huge * self.ratios[leaf.index()] + slot)
    }

    /// Whether `h` is a leaf's pinned huge page.
    #[must_use]
    pub fn is_pinned(&self, h: u32) -> bool {
        h < self.pinned
    }

    #[must_use]
    pub fn meta(&self, leaf: LeafId, id: LittleId) -> &LittleMeta {
        #[cfg(test)]
        count_reads(1, 0);
        &self.littles[leaf.index()][id.0 as usize]
    }

    pub fn meta_mut(&mut self, leaf: LeafId, id: LittleId) -> &mut LittleMeta {
        &mut self.littles[leaf.index()][id.0 as usize]
    }

    #[must_use]
    pub fn pristine_count(&self) -> usize {
        self.idle[PRISTINE].len()
    }

    #[must_use]
    pub fn evictable_count(&self) -> usize {
        self.idle[PRISTINE + 1..].iter().map(FreeList::len).sum()
    }

    #[must_use]
    pub fn is_evictable(&self, h: u32) -> bool {
        !matches!(self.idle_class(h), None | Some(PRISTINE))
    }

    /// The idle class `h` is filed under, or `None` while it is active.
    #[must_use]
    pub fn idle_class(&self, h: u32) -> Option<usize> {
        let class = self.idle_class[h as usize];
        (class != NOT_IDLE).then_some(class as usize)
    }

    /// The huge pages of one idle class, least recently touched first.
    #[must_use]
    pub fn idle_list(&self, class: usize) -> &FreeList<u32> {
        &self.idle[class]
    }

    /// Per-leaf usage sums and the typed huge pages with a free slot.
    #[must_use]
    pub fn usage_sums(&self) -> (&[LeafUsage], u64) {
        (&self.sums, self.typed_not_full)
    }

    /// The evictable huge pages' part of [`Pool::usage_sums`], per leaf.
    #[must_use]
    pub fn evictable_sums(&self) -> &[LeafUsage] {
        &self.evictable_sums
    }

    /// [`Pool::evictable_sums`] recomputed from every evictable huge page's
    /// counters: the reference the invariant check holds the kept sums to.
    #[must_use]
    pub fn evictable_sums_scan(&self) -> Vec<LeafUsage> {
        let mut out = vec![LeafUsage::default(); self.n_leaves()];
        for h in 0..self.huge_count() {
            if self.is_evictable(h) {
                let info = &self.huge[h as usize];
                let leaf = info.leaf.expect("evictable page is typed");
                add_share(
                    &mut out[leaf.index()],
                    info.pristine,
                    info.active,
                    info.evictable,
                );
            }
        }
        out
    }

    /// Recompute a huge page's list memberships from its counters, returning
    /// an emptied page to `Pristine`, and move its share of the usage sums.
    fn reclassify(&mut self, h: u32) {
        self.reclassify_lists(h, false);
        let old = self.shares[h as usize];
        if let Some(leaf) = old.leaf {
            let (pristine, active, evictable) = (old.pristine, old.active, old.evictable);
            sub_share(&mut self.sums[leaf.index()], pristine, active, evictable);
            if old.evictable_huge {
                sub_share(
                    &mut self.evictable_sums[leaf.index()],
                    pristine,
                    active,
                    evictable,
                );
            }
            self.typed_not_full -= u64::from(old.pristine > 0);
        }
        self.evictable_epoch += u64::from(old.evictable_huge);
        let info = &self.huge[h as usize];
        let new = Share {
            leaf: info.leaf,
            evictable_huge: self.is_evictable(h),
            pristine: info.pristine,
            // The pool's own null page is no request's: usage leaves it out.
            active: info.active - u32::from(self.is_pinned(h)),
            evictable: info.evictable,
        };
        if let Some(leaf) = new.leaf {
            let (pristine, active, evictable) = (new.pristine, new.active, new.evictable);
            add_share(&mut self.sums[leaf.index()], pristine, active, evictable);
            if new.evictable_huge {
                add_share(
                    &mut self.evictable_sums[leaf.index()],
                    pristine,
                    active,
                    evictable,
                );
            }
            self.typed_not_full += u64::from(new.pristine > 0);
        }
        self.shares[h as usize] = new;
        let key = new.leaf.filter(|_| new.active > 0).map(|l| (l, new.active));
        self.active_index.file(h, key);
    }

    /// File `h` in the open and idle lists its counters call for; `touch`
    /// moves an evictable page to its class tail even when its class is kept.
    fn reclassify_lists(&mut self, h: u32, touch: bool) {
        let info = &self.huge[h as usize];
        let class = match info.leaf {
            None => Some(PRISTINE),
            Some(leaf) if info.active + info.evictable == 0 => {
                // Entirely free: its slots leave the leaf, which forgets it.
                let li = leaf.index();
                for j in 0..self.ratios[li] {
                    let id = self.id_at(leaf, h, j);
                    self.free_pages[li].remove(&id.0);
                    self.set_free_bit(li, id, false);
                }
                self.open[li].remove(&h);
                let info = &mut self.huge[h as usize];
                info.leaf = None;
                info.pristine = 0;
                Some(PRISTINE)
            }
            Some(leaf) => {
                let open = info.active > 0 && info.pristine > 0;
                let evictable = info.active == 0;
                if open != self.open[leaf.index()].contains(&h) {
                    if open {
                        self.open[leaf.index()].insert(h);
                    } else {
                        self.open[leaf.index()].remove(&h);
                    }
                }
                evictable.then(|| {
                    1 + self
                        .max_bucket(h)
                        .expect("an evictable page has a cached page")
                        as usize
                })
            }
        };
        let was = self.idle_class(h);
        if was == class && !(touch && class.is_some_and(|c| c != PRISTINE)) {
            return;
        }
        if let Some(was) = was {
            self.idle[was].remove(&h);
        }
        // An emptied page is reused first; evictable pages enter at the tail.
        match class {
            Some(PRISTINE) => self.idle[PRISTINE].push_front(h),
            Some(class) => self.idle[class].insert(h),
            None => {}
        }
        if let Some(leaf) = self.huge[h as usize].leaf
            && (was.is_none() || class.is_none())
        {
            // Becoming evictable or active moves the cached pages out of or
            // into the active order: O(ratio).
            let mut keys: SmallVec<[EvictKey; 8]> = self.evictable_keys(h).collect();
            let lists = &mut self.active_lru[leaf.index()];
            if was.is_none() {
                for k in keys {
                    lists[k.bucket as usize].remove(&k.id.0);
                }
            } else {
                // Rejoining at the tail, oldest first keeps their order.
                keys.sort_unstable_by_key(|k| k.stamp);
                for k in keys {
                    lists[k.bucket as usize].insert(k.id.0);
                }
            }
        }
        self.idle_class[h as usize] =
            class.map_or(NOT_IDLE, |c| u8::try_from(c).expect("four idle classes"));
    }

    /// Keep `bucket_counts` in step with page `id`'s state and bucket. Every
    /// change to a page's state, or to a cached page's bucket, ends here.
    fn sync_count(&mut self, leaf: LeafId, id: LittleId) {
        let m = &self.littles[leaf.index()][id.0 as usize];
        let want = (m.state == PageState::Evictable).then_some(m.bucket);
        if m.counted == want {
            return;
        }
        let h = self.locate(leaf, id).0 as usize;
        if let Some(b) = m.counted {
            self.bucket_counts[h][b as usize] -= 1;
        }
        if let Some(b) = want {
            self.bucket_counts[h][b as usize] += 1;
        }
        self.littles[leaf.index()][id.0 as usize].counted = want;
    }

    /// Typed huge page `h`'s cached pages by bucket (`Dead`, `Demoted`,
    /// `Default`), for the invariant check.
    #[must_use]
    pub fn bucket_counts(&self, h: u32) -> [u32; 3] {
        self.bucket_counts[h as usize]
    }

    /// The bucket of typed huge page `h`'s most valuable cached page: O(1).
    #[must_use]
    pub fn max_bucket(&self, h: u32) -> Option<Bucket> {
        let c = &self.bucket_counts[h as usize];
        [Bucket::Default, Bucket::Demoted, Bucket::Dead]
            .into_iter()
            .find(|b| c[*b as usize] > 0)
    }

    /// Whether evictable huge page `h`'s best page is worth less than `key`:
    /// O(1) unless the buckets tie, then O(ratio).
    #[must_use]
    pub fn evictable_below(&self, h: u32, key: EvictKey) -> bool {
        match self.max_bucket(h) {
            Some(b) if b != key.bucket => b < key.bucket,
            _ => self.max_evictable(h) < key,
        }
    }

    /// The most valuable cached page of typed huge page `h`: O(ratio).
    #[must_use]
    pub fn max_evictable(&self, h: u32) -> EvictKey {
        self.evictable_keys(h)
            .max()
            .expect("an evictable page has a cached page")
    }

    /// The cached pages of typed huge page `h`, in slot order.
    pub fn evictable_keys(&self, h: u32) -> impl Iterator<Item = EvictKey> + '_ {
        let leaf = self.huge[h as usize].leaf;
        leaf.into_iter().flat_map(move |leaf| {
            (0..self.ratios[leaf.index()])
                .map(move |j| self.id_at(leaf, h, j))
                .filter(move |id| self.meta(leaf, *id).state == PageState::Evictable)
                .map(move |id| self.evict_key(leaf, id))
        })
    }

    /// Link an unreferenced page of a typed huge page into its leaf's lists:
    /// a free page at the head, a cached page at the tail of its bucket.
    fn link(&mut self, leaf: LeafId, id: LittleId) {
        self.link_at(leaf, id, false);
    }

    /// [`Self::link`], at the head of the page's bucket with `front`.
    fn link_at(&mut self, leaf: LeafId, id: LittleId, front: bool) {
        let li = leaf.index();
        let m = &self.littles[li][id.0 as usize];
        if m.state == PageState::Pristine {
            self.free_pages[li].push_front(id.0);
            self.set_free_bit(li, id, true);
            self.sync_count(leaf, id);
            return;
        }
        let bucket = m.bucket as usize;
        let active = self.huge[self.locate(leaf, id).0 as usize].active > 0;
        for (list, on) in [
            (&mut self.lru[li][bucket], true),
            (&mut self.active_lru[li][bucket], active),
        ] {
            if !on {
                continue;
            }
            if front {
                list.push_front(id.0);
            } else {
                list.insert(id.0);
            }
        }
        if self.saveable_key(leaf, id) {
            self.saveable[li].insert(id.0);
        }
        self.sync_count(leaf, id);
    }

    /// Takes `id` off every list it is on. A free page is only on the free
    /// list and a cached one only on its bucket's lists and the saveable
    /// list, so those touch just those lists: each list is its own array
    /// over every page, and each removal is a cache miss. A held page may
    /// sit on any bucket's list, so it is taken off all of them.
    fn unlink(&mut self, leaf: LeafId, id: LittleId) {
        let li = leaf.index();
        let m = &self.littles[li][id.0 as usize];
        match m.state {
            PageState::Pristine => {
                self.free_pages[li].remove(&id.0);
                self.set_free_bit(li, id, false);
            }
            PageState::Evictable => {
                let b = m.bucket as usize;
                self.lru[li][b].remove(&id.0);
                self.active_lru[li][b].remove(&id.0);
                self.saveable[li].remove(&id.0);
            }
            PageState::Active => {
                self.free_pages[li].remove(&id.0);
                self.set_free_bit(li, id, false);
                for list in self.lru[li].iter_mut().chain(&mut self.active_lru[li]) {
                    list.remove(&id.0);
                }
                self.saveable[li].remove(&id.0);
            }
        }
        debug_assert!(
            !self.free_pages[li].contains(&id.0)
                && !self.saveable[li].contains(&id.0)
                && self.lru[li]
                    .iter()
                    .chain(&self.active_lru[li])
                    .all(|list| !list.contains(&id.0)),
            "{leaf:?}/{id:?} is still listed after unlink"
        );
    }

    /// The head of `leaf`'s lists: its next free page or eviction victim.
    #[must_use]
    pub fn front(&self, leaf: LeafId) -> Option<LittleId> {
        let li = leaf.index();
        let first = self.free_pages[li]
            .first()
            .or_else(|| self.lru[li].iter().find_map(FreeList::first));
        first.map(|id| LittleId(*id))
    }

    /// A free page of an active huge page, else the head cached page of the
    /// active huge pages: allocation without a shared unit. O(ratio / 64).
    #[must_use]
    pub fn active_front(&self, leaf: LeafId) -> Option<LittleId> {
        let li = leaf.index();
        let first = self.active_lru[li].iter().find_map(FreeList::first);
        self.open_pristine(leaf).or(first.map(|id| LittleId(*id)))
    }

    /// A free page of an active huge page: the lowest free slot of the first
    /// open huge page, the page [`Self::cheapest_slot`] would pick, found in
    /// O(ratio / 64) word reads.
    #[must_use]
    pub fn open_pristine(&self, leaf: LeafId) -> Option<LittleId> {
        let h = *self.open[leaf.index()].first()?;
        let first = self.id_at(leaf, h, 0).0;
        Some(
            self.first_free_bit(leaf.index(), first, first + self.ratio(leaf))
                .unwrap_or_else(|| self.cheapest_slot(leaf, h)),
        )
    }

    /// The lowest free slot of `leaf`'s typed huge page `h`, in O(ratio / 64)
    /// word reads.
    #[must_use]
    pub fn pristine_in(&self, leaf: LeafId, h: u32) -> Option<LittleId> {
        let first = self.id_at(leaf, h, 0).0;
        self.first_free_bit(leaf.index(), first, first + self.ratio(leaf))
    }

    fn set_free_bit(&mut self, li: usize, id: LittleId, free: bool) {
        let (word, bit) = (id.0 as usize / 64, id.0 % 64);
        if free {
            self.free_bits[li][word] |= 1 << bit;
        } else {
            self.free_bits[li][word] &= !(1 << bit);
        }
    }

    /// The lowest id in `[start, end)` whose free bit is set.
    fn first_free_bit(&self, li: usize, start: u32, end: u32) -> Option<LittleId> {
        let bits = &self.free_bits[li];
        let mut word = start as usize / 64;
        let mut mask = u64::MAX << (start % 64);
        while (word * 64) < end as usize {
            #[cfg(test)]
            count_reads(0, 1);
            let set = bits[word] & mask;
            if set != 0 {
                let id =
                    u32::try_from(word * 64).expect("little ids fit u32") + set.trailing_zeros();
                return (id < end).then_some(LittleId(id));
            }
            word += 1;
            mask = u64::MAX;
        }
        None
    }

    /// Free pages of `leaf` in its typed huge pages, evictable or active.
    #[must_use]
    pub fn pristine_slots(&self, leaf: LeafId) -> u64 {
        self.sums[leaf.index()].pristine
    }

    /// Free and cached pages of `leaf` in active huge pages: what it can
    /// allocate without a shared unit.
    #[must_use]
    pub fn active_supply(&self, leaf: LeafId) -> u64 {
        let (all, evictable) = (&self.sums[leaf.index()], &self.evictable_sums[leaf.index()]);
        all.pristine + all.evictable - evictable.pristine - evictable.evictable
    }

    /// Free pages of `leaf` in active huge pages.
    #[must_use]
    pub fn active_free(&self, leaf: LeafId) -> u64 {
        self.sums[leaf.index()].pristine - self.evictable_sums[leaf.index()].pristine
    }

    /// A free page of typed huge page `h`, else its cheapest cached page.
    #[must_use]
    pub fn cheapest_slot(&self, leaf: LeafId, h: u32) -> LittleId {
        (0..self.ratio(leaf))
            .map(|j| self.id_at(leaf, h, j))
            .filter(|id| self.meta(leaf, *id).state != PageState::Active)
            .min_by_key(|id| {
                let cached = self.meta(leaf, *id).state == PageState::Evictable;
                (cached, self.evict_key(leaf, *id))
            })
            .expect("an unreferenced page")
    }

    /// The cheapest evictable huge page by the value of its best cached page.
    #[must_use]
    pub fn cheapest_evictable(&self) -> Option<u32> {
        self.idle[PRISTINE + 1..]
            .iter()
            .find_map(|list| list.first().copied())
    }

    /// The unreferenced pages of `leaf`, head first.
    pub fn unreferenced(&self, leaf: LeafId) -> impl Iterator<Item = LittleId> + '_ {
        let li = leaf.index();
        let lru = self.lru[li].iter().flat_map(FreeList::iter);
        self.free_pages[li]
            .iter()
            .chain(lru)
            .filter(move |id| self.littles[li][**id as usize].state != PageState::Active)
            .map(|id| LittleId(*id))
    }

    /// The cached pages of `leaf`, in eviction order.
    pub fn evictable_pages(&self, leaf: LeafId) -> impl Iterator<Item = EvictKey> + '_ {
        self.unreferenced(leaf)
            .filter(move |id| self.meta(leaf, *id).state == PageState::Evictable)
            .map(move |id| self.evict_key(leaf, id))
    }

    /// The cached pages of `leaf` in active huge pages, eviction order.
    pub fn active_evictable(&self, leaf: LeafId) -> impl Iterator<Item = LittleId> + '_ {
        let li = leaf.index();
        let lists = self.active_lru[li].iter().flat_map(FreeList::iter);
        lists
            .filter(move |id| self.littles[li][**id as usize].state == PageState::Evictable)
            .map(|id| LittleId(*id))
    }

    /// Whether every cached page of `leaf` is listed under its own bucket.
    #[must_use]
    pub fn buckets_consistent(&self, leaf: LeafId) -> bool {
        let li = leaf.index();
        [&self.lru[li], &self.active_lru[li]].iter().all(|lists| {
            lists.iter().enumerate().all(|(b, list)| {
                list.iter().all(|id| {
                    let m = &self.littles[li][*id as usize];
                    m.state == PageState::Active || m.bucket as usize == b
                })
            })
        })
    }

    /// The active huge pages with a free page of `leaf`.
    #[must_use]
    pub fn open_list(&self, leaf: LeafId) -> &FreeList<u32> {
        &self.open[leaf.index()]
    }

    /// The ordinary evictable pages of `leaf` not yet saved, in release order.
    pub fn saveable(&self, leaf: LeafId) -> impl Iterator<Item = LittleId> + '_ {
        self.saveable[leaf.index()].iter().map(|id| LittleId(*id))
    }

    /// Type pristine huge page `h` to `leaf` and take its first slot. A page
    /// last typed to another leaf holds that leaf's bytes (fp32 recurrent
    /// state read as bf16 K/V can be NaN, which an attention kernel that loads
    /// masked positions of a partial tile propagates), so each of its little
    /// pages is marked stale and zeroed when handed out fresh.
    pub fn claim(&mut self, h: u32, leaf: LeafId) -> LittleId {
        debug_assert_eq!(self.idle_class(h), Some(PRISTINE));
        let foreign = self.huge[h as usize]
            .last_leaf
            .is_some_and(|last| last != leaf);
        let ratio = self.ratios[leaf.index()];
        let info = &mut self.huge[h as usize];
        info.last_leaf = Some(leaf);
        info.leaf = Some(leaf);
        info.pristine = ratio;
        for j in (0..ratio).rev() {
            let id = self.id_at(leaf, h, j);
            self.littles[leaf.index()][id.0 as usize].stale |= foreign;
            self.link(leaf, id);
        }
        self.take(leaf, self.id_at(leaf, h, 0))
    }

    /// Claim the first pristine huge page for `leaf`: one shared unit.
    pub fn alloc_pristine(&mut self, leaf: LeafId) -> Option<LittleId> {
        let h = *self.idle[PRISTINE].first()?;
        Some(self.claim(h, leaf))
    }

    /// Hand out free page `id` of a typed huge page.
    pub fn take(&mut self, leaf: LeafId, id: LittleId) -> LittleId {
        let li = leaf.index();
        debug_assert_eq!(self.meta(leaf, id).state, PageState::Pristine);
        self.unlink(leaf, id);
        let old = &self.littles[li][id.0 as usize];
        let (stale, counted) = (old.stale, old.counted);
        self.littles[li][id.0 as usize] = LittleMeta {
            state: PageState::Active,
            refcnt: 1,
            stale,
            counted,
            ..LittleMeta::fresh()
        };
        self.set_active_bit(li, id, true);
        self.sync_count(leaf, id);
        let h = self.locate(leaf, id).0;
        let info = &mut self.huge[h as usize];
        info.pristine -= 1;
        info.active += 1;
        self.reclassify(h);
        id
    }

    /// Mark a free page as holding bytes nobody zeroed.
    pub fn mark_stale(&mut self, leaf: LeafId, id: LittleId) {
        self.littles[leaf.index()][id.0 as usize].stale = true;
    }

    /// Whether page `id` of `leaf` still holds another leaf's bytes, clearing
    /// the mark: the caller zeroes it before the page's first forward.
    pub fn take_stale(&mut self, leaf: LeafId, id: LittleId) -> bool {
        std::mem::take(&mut self.littles[leaf.index()][id.0 as usize].stale)
    }

    /// A pristine slot of `leaf` in an active huge page that `avoid` does not
    /// name. O(open huge pages `avoid` rejects + ratio / 64).
    #[must_use]
    pub fn open_pristine_except(
        &self,
        leaf: LeafId,
        avoid: impl Fn(u32) -> bool,
    ) -> Option<LittleId> {
        self.open[leaf.index()]
            .iter()
            .copied()
            .find(|h| !avoid(*h))
            .and_then(|h| self.pristine_in(leaf, h))
    }

    /// File `h` last among `leaf`'s open huge pages, so allocation fills the
    /// others first (a huge page compaction is emptying). O(1).
    pub fn open_to_back(&mut self, leaf: LeafId, h: u32) {
        let open = &mut self.open[leaf.index()];
        if open.contains(&h) {
            open.remove(&h);
            open.insert(h);
        }
    }

    fn set_active_bit(&mut self, li: usize, id: LittleId, active: bool) {
        let (word, bit) = (id.0 as usize / 64, id.0 % 64);
        if active {
            self.active_bits[li][word] |= 1 << bit;
        } else {
            self.active_bits[li][word] &= !(1 << bit);
        }
    }

    /// The active pages of `leaf`'s typed huge page `h`, lowest first, in
    /// O(ratio / 64 + active) word reads.
    pub fn active_in(&self, leaf: LeafId, h: u32) -> impl Iterator<Item = LittleId> + '_ {
        let first = self.id_at(leaf, h, 0).0;
        let end = first + self.ratio(leaf);
        let bits = &self.active_bits[leaf.index()];
        let mut id = first;
        std::iter::from_fn(move || {
            while id < end {
                let (word, bit) = (id as usize / 64, id % 64);
                let set = bits[word] >> bit;
                if set == 0 {
                    id = (id - bit + 64).min(end);
                    continue;
                }
                let found = id + set.trailing_zeros();
                if found >= end {
                    id = end;
                    return None;
                }
                id = found + 1;
                return Some(LittleId(found));
            }
            None
        })
    }

    /// [`Pool::epoch`]: moves on every change that can let a failed
    /// compaction search succeed.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// [`Pool::evictable_epoch`]: moves on every change to an evictable huge
    /// page's counters. O(1).
    #[must_use]
    pub fn evictable_epoch(&self) -> u64 {
        self.evictable_epoch
    }

    /// Up to `k` active huge pages of the `donors` leaves (a bit per leaf
    /// index), emptiest by active share first (`active / ratio`, compared
    /// exactly), skipping those `skip` names, as `(leaf, huge page, active)`.
    /// O((k + skipped) * leaves + leaves * ratio / 64) from the active index:
    /// never a scan of every huge page.
    pub fn emptiest(
        &self,
        donors: u64,
        k: usize,
        skip: impl Fn(u32) -> bool,
    ) -> SmallVec<[(LeafId, u32, u32); 8]> {
        // Per donor leaf, the next huge page in ascending active order.
        let mut cursors: SmallVec<[(LeafId, u32, u32); 8]> = SmallVec::new();
        for li in 0..self.n_leaves().min(64) {
            if donors & (1 << li) == 0 {
                continue;
            }
            let leaf = LeafId(u16::try_from(li).expect("leaf index fits u16"));
            if let Some(active) = self.active_index.first_count(leaf, 1) {
                let h = self
                    .active_index
                    .head(leaf, active)
                    .expect("a set bit has a head");
                cursors.push((leaf, active, h));
            }
        }
        let mut out = SmallVec::new();
        while out.len() < k && !cursors.is_empty() {
            let share = |c: &(LeafId, u32, u32)| (c.1, self.ratio(c.0));
            let best = (0..cursors.len())
                .min_by(|a, b| {
                    let ((ha, ra), (hb, rb)) = (share(&cursors[*a]), share(&cursors[*b]));
                    (u64::from(ha) * u64::from(rb))
                        .cmp(&(u64::from(hb) * u64::from(ra)))
                        .then(cursors[*a].2.cmp(&cursors[*b].2))
                })
                .expect("a cursor");
            let (leaf, active, h) = cursors[best];
            if !skip(h) {
                out.push((leaf, h, active));
            }
            let next = self.active_index.after(h).map(|n| (active, n)).or_else(|| {
                let c = self.active_index.first_count(leaf, active + 1)?;
                Some((
                    c,
                    self.active_index
                        .head(leaf, c)
                        .expect("a set bit has a head"),
                ))
            });
            match next {
                Some((c, n)) => cursors[best] = (leaf, c, n),
                None => {
                    cursors.swap_remove(best);
                }
            }
        }
        out
    }

    /// The active index and active bits agree with a scan of every huge page and
    /// page: the invariant check. O(pages).
    pub fn compaction_indexes_consistent(&self) -> Result<(), String> {
        self.active_index.consistent()?;
        for h in 0..self.huge_count() {
            let share = &self.shares[h as usize];
            let want = share
                .leaf
                .filter(|_| share.active > 0)
                .map(|l| (l, share.active));
            if self.active_index.filed(h) != want {
                return Err(format!(
                    "huge page {h} filed {:?}, its counters say {want:?}",
                    self.active_index.filed(h)
                ));
            }
        }
        for (li, metas) in self.littles.iter().enumerate() {
            for (raw, m) in metas.iter().enumerate() {
                let bit = self.active_bits[li][raw / 64] & (1 << (raw % 64)) != 0;
                if bit != (m.state == PageState::Active) {
                    return Err(format!(
                        "leaf {li} page {raw}: active bit {bit}, state {:?}",
                        m.state
                    ));
                }
            }
        }
        Ok(())
    }

    /// Take one more reference. A cached page leaves its LRU and is held.
    pub fn incref(&mut self, leaf: LeafId, id: LittleId) {
        let li = leaf.index();
        let (h, _) = self.locate(leaf, id);
        let state = self.littles[li][id.0 as usize].state;
        match state {
            PageState::Active => {
                let was = self.is_hold_only(leaf, id);
                let meta = &mut self.littles[li][id.0 as usize];
                meta.refcnt += 1;
                meta.refront = false;
                self.note_hold_only(leaf, id, was);
            }
            PageState::Evictable => {
                self.unlink(leaf, id);
                let meta = &mut self.littles[li][id.0 as usize];
                meta.state = PageState::Active;
                meta.refcnt = 1;
                self.set_active_bit(li, id, true);
                self.sync_count(leaf, id);
                let info = &mut self.huge[h as usize];
                info.evictable -= 1;
                info.active += 1;
                self.reclassify(h);
            }
            PageState::Pristine => panic!("incref of free page {leaf:?}/{id:?}"),
        }
    }

    /// Drop one reference. At zero the page is cached if published or
    /// image-linked (in the bucket already recorded on it, or `Dead` if swept
    /// while held) and freed otherwise.
    pub fn decref(&mut self, leaf: LeafId, id: LittleId, stamp: u64) -> Decref {
        let li = leaf.index();
        let (h, _) = self.locate(leaf, id);
        let meta = &mut self.littles[li][id.0 as usize];
        assert!(
            meta.state == PageState::Active && meta.refcnt > 0,
            "decref of unheld {leaf:?}/{id:?}"
        );
        let was = meta.holds > 0 && meta.refcnt == meta.holds;
        meta.refcnt -= 1;
        if meta.refcnt > 0 {
            self.note_hold_only(leaf, id, was);
            return Decref::StillActive;
        }
        debug_assert_eq!(meta.holds, 0, "a hold's reference released as a plain one");
        self.epoch += 1;
        self.set_active_bit(li, id, false);
        let meta = &mut self.littles[li][id.0 as usize];
        let refront = std::mem::take(&mut meta.refront);
        let info = &mut self.huge[h as usize];
        info.active -= 1;
        let out = if meta.node.is_some() || meta.image.is_some() {
            if meta.dead_pending {
                meta.bucket = Bucket::Dead;
                meta.dead_pending = false;
            }
            meta.state = PageState::Evictable;
            if !refront {
                meta.stamp = stamp;
            }
            info.evictable += 1;
            Decref::Evictable
        } else {
            // A page nobody zeroed (an import released before it landed)
            // keeps its mark for the next owner.
            *meta = LittleMeta {
                stale: meta.stale,
                counted: meta.counted,
                ..LittleMeta::fresh()
            };
            info.pristine += 1;
            Decref::Pristine
        };
        self.sync_count(leaf, id);
        self.link_at(leaf, id, refront && out == Decref::Evictable);
        self.reclassify(h);
        out
    }

    /// A pin is a reference tagged in `tier` so it can be told apart. A save
    /// pin on a cached page returns it to the head of its bucket when it goes
    /// (see [`LittleMeta::refront`]).
    pub fn add_pin(&mut self, leaf: LeafId, id: LittleId, flag: TierBits) {
        let staged = self.meta(leaf, id).state == PageState::Evictable && flag == TierBits::SAVING;
        self.incref(leaf, id);
        let meta = self.meta_mut(leaf, id);
        meta.refront = staged;
        meta.pins += 1;
        meta.tier = meta.tier.with(flag);
    }

    /// Release a pin and clear its `flag` tier bit.
    pub fn remove_pin(&mut self, leaf: LeafId, id: LittleId, flag: TierBits, stamp: u64) -> Decref {
        self.epoch += 1;
        let meta = self.meta_mut(leaf, id);
        assert!(meta.pins > 0, "unpin of unpinned {leaf:?}/{id:?}");
        meta.pins -= 1;
        meta.tier = meta.tier.without(flag);
        self.decref(leaf, id, stamp)
    }

    /// The eviction key of a cached page.
    #[must_use]
    pub fn evict_key(&self, leaf: LeafId, id: LittleId) -> EvictKey {
        let m = self.meta(leaf, id);
        EvictKey {
            bucket: m.bucket,
            unsaved: !m.tier.contains(TierBits::SAVED)
                && !m.tier.contains(TierBits::FAILED)
                && !m.tier.contains(TierBits::RESTORED)
                // Bytes copied from a DP peer are already held by it or the tier.
                && !m.tier.contains(TierBits::FROM_PEER),
            stamp: m.stamp,
            id,
        }
    }

    /// Whether an evictable `id` belongs on the save-before-evict list: valuable,
    /// unsaved, and neither held back for release nor a tail page no tier is
    /// asked for. Either keeps its eviction order; it is only never rescued.
    #[must_use]
    pub fn saveable_key(&self, leaf: LeafId, id: LittleId) -> bool {
        let key = self.evict_key(leaf, id);
        let tier = self.meta(leaf, id).tier;
        key.bucket == Bucket::Default
            && key.unsaved
            && !tier.contains(TierBits::HELD_BACK)
            && !tier.contains(TierBits::NEVER_ASKED)
    }

    /// Evictable to pristine. The caller has already detached the chain node.
    pub fn make_evictable_pristine(&mut self, leaf: LeafId, id: LittleId) {
        let li = leaf.index();
        let (h, _) = self.locate(leaf, id);
        assert_eq!(
            self.meta(leaf, id).state,
            PageState::Evictable,
            "make_evictable_pristine of {leaf:?}/{id:?}"
        );
        self.unlink(leaf, id);
        self.epoch += 1;
        let old = &self.littles[li][id.0 as usize];
        let (stale, counted) = (old.stale, old.counted);
        self.littles[li][id.0 as usize] = LittleMeta {
            stale,
            counted,
            ..LittleMeta::fresh()
        };
        self.link(leaf, id);
        let info = &mut self.huge[h as usize];
        info.evictable -= 1;
        info.pristine += 1;
        self.reclassify(h);
    }

    /// Whether only prompt-checkpoint holds reference page `id`: dropping
    /// them caches it.
    #[must_use]
    pub fn is_hold_only(&self, leaf: LeafId, id: LittleId) -> bool {
        let m = self.meta(leaf, id);
        m.holds > 0 && m.refcnt == m.holds
    }

    /// [`Self::is_hold_only`] per huge page, for every huge page with such
    /// a page.
    #[must_use]
    pub fn hold_only(&self) -> &Held {
        &self.hold_only
    }

    /// Recount `id`'s huge page in [`Self::hold_only`] after a change that
    /// may have made the page hold-only or not; `was` is before.
    fn note_hold_only(&mut self, leaf: LeafId, id: LittleId, was: bool) {
        let now = self.is_hold_only(leaf, id);
        if was == now {
            return;
        }
        let h = self.locate(leaf, id).0;
        if now {
            *self.hold_only.entry(h).or_default() += 1;
        } else {
            let n = self
                .hold_only
                .get_mut(&h)
                .expect("a hold-only page counted");
            *n -= 1;
            if *n == 0 {
                self.hold_only.remove(&h);
            }
        }
    }

    /// Turn one of an active page's references into a prompt-checkpoint
    /// hold's.
    pub fn hold(&mut self, leaf: LeafId, id: LittleId) {
        let was = self.is_hold_only(leaf, id);
        let m = self.meta_mut(leaf, id);
        assert!(
            m.state == PageState::Active && m.holds < m.refcnt,
            "hold of a page without a spare reference {leaf:?}/{id:?}"
        );
        m.holds += 1;
        self.note_hold_only(leaf, id, was);
    }

    /// Turn a hold's reference on page `id` back into a plain one, for its
    /// owner to release.
    pub fn unhold(&mut self, leaf: LeafId, id: LittleId) {
        let was = self.is_hold_only(leaf, id);
        let m = self.meta_mut(leaf, id);
        assert!(m.holds > 0, "unhold of an unheld page {leaf:?}/{id:?}");
        m.holds -= 1;
        self.note_hold_only(leaf, id, was);
    }

    /// Reinsert with low-value pages at the head and ordinary pages at the
    /// tail. A promotion touches an evictable huge page.
    pub fn requeue(&mut self, leaf: LeafId, id: LittleId, bucket: Bucket) {
        self.unlink(leaf, id);
        self.meta_mut(leaf, id).bucket = bucket;
        self.link(leaf, id);
        let h = self.locate(leaf, id).0;
        self.reclassify_lists(h, bucket == Bucket::Default);
    }
}

#[cfg(test)]
impl Pool {
    /// Operations on every intrusive list so far, for the scaling tests.
    pub fn list_ops(&self) -> usize {
        self.free_pages
            .iter()
            .chain(self.lru.iter().flatten())
            .chain(self.active_lru.iter().flatten())
            .chain(&self.saveable)
            .chain(&self.open)
            .chain(&self.idle)
            .map(FreeList::operations)
            .sum()
    }

    /// A free page of an active huge page, else a pristine huge page, else a
    /// free page of an evictable one.
    pub fn alloc_cheap(&mut self, leaf: LeafId) -> Option<LittleId> {
        if let Some(id) = self.alloc_open(leaf) {
            return Some(id);
        }
        if let Some(id) = self.alloc_pristine(leaf) {
            return Some(id);
        }
        let id = self
            .unreferenced(leaf)
            .find(|id| self.meta(leaf, *id).state == PageState::Pristine)?;
        Some(self.take(leaf, id))
    }

    /// A free page of an active huge page.
    pub fn alloc_open(&mut self, leaf: LeafId) -> Option<LittleId> {
        let id = self.unreferenced(leaf).find(|id| {
            self.meta(leaf, *id).state == PageState::Pristine
                && !self.is_evictable(self.locate(leaf, *id).0)
        })?;
        Some(self.take(leaf, id))
    }

    /// The head cached page of `leaf`'s list.
    #[must_use]
    pub fn lowest_evictable(&self, leaf: LeafId) -> Option<EvictKey> {
        self.evictable_pages(leaf).next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{spec::LeafClass, testing::plan_with_huge};

    fn pool(ratios: &[u32], m: u32) -> Pool {
        Pool::unpinned(&plan_with_huge(ratios, m))
    }

    fn list_operations(p: &Pool) -> usize {
        p.free_pages
            .iter()
            .chain(p.lru.iter().flatten())
            .chain(p.active_lru.iter().flatten())
            .chain(&p.saveable)
            .chain(&p.open)
            .chain(&p.idle)
            .map(FreeList::operations)
            .sum()
    }

    /// Release `id` as a published page in `bucket`.
    fn cache(p: &mut Pool, leaf: LeafId, id: LittleId, bucket: Bucket, stamp: u64) {
        let m = p.meta_mut(leaf, id);
        m.node = Some(NodeIdx(0));
        m.bucket = bucket;
        assert_eq!(p.decref(leaf, id, stamp), Decref::Evictable);
    }

    #[test]
    fn an_image_page_caches_on_its_last_decref_and_an_unlinked_one_frees() {
        let mut plan = plan_with_huge(&[2], 1);
        plan.leaves[0].class = LeafClass::Embedding;
        let mut p = Pool::unpinned(&plan);
        let l = LeafId(0);
        let linked = p.alloc_pristine(l).unwrap();
        p.meta_mut(l, linked).image = Some(ImageIdx(0));
        assert_eq!(p.decref(l, linked, 1), Decref::Evictable);
        // The huge page is evictable once the linked page cached, so only the
        // cheap path hands out its free page.
        let unlinked = p.alloc_cheap(l).unwrap();
        assert_eq!(p.decref(l, unlinked, 2), Decref::Pristine);
    }

    #[test]
    fn allocator_list_work_does_not_grow_with_pool_size() {
        fn replay(huge_pages: u32) -> usize {
            let mut slab = pool(&[4, 2], huge_pages);
            let leaf = LeafId(0);
            let before = list_operations(&slab);
            let first = slab.alloc_cheap(leaf).unwrap();
            let second = slab.alloc_cheap(leaf).unwrap();
            cache(&mut slab, leaf, second, Bucket::Default, 1);
            cache(&mut slab, leaf, first, Bucket::Default, 2);
            slab.incref(leaf, first);
            slab.requeue(leaf, second, Bucket::Demoted);
            slab.make_evictable_pristine(leaf, second);
            slab.decref(leaf, first, 3);
            let _ = (
                slab.front(leaf),
                slab.cheapest_evictable(),
                slab.active_front(leaf),
            );
            list_operations(&slab) - before
        }
        let small = replay(8);
        assert!(
            small < 160,
            "single-page operations require bounded list work: {small}"
        );
        assert_eq!(small, replay(8192));
    }

    #[test]
    fn a_huge_page_retyped_to_another_leaf_hands_out_stale_pages() {
        // Leaf 0 at ratio 2, leaf 1 at ratio 1, one huge page.
        let mut p = pool(&[2, 1], 1);
        let (kv, other) = (LeafId(0), LeafId(1));
        // First typing since boot: the arena is zero, nothing is stale.
        let first = p.alloc_pristine(kv).unwrap();
        assert!(!p.take_stale(kv, first));
        assert_eq!(p.decref(kv, first, 1), Decref::Pristine);
        // Retyped to the other leaf: its page holds kv's bytes.
        let retyped = p.alloc_pristine(other).unwrap();
        assert!(
            p.take_stale(other, retyped),
            "the first page after a retype is stale"
        );
        assert!(!p.take_stale(other, retyped), "taking the mark clears it");
        assert_eq!(p.decref(other, retyped, 1), Decref::Pristine);
        // Typed to the same leaf again: its own bytes, not stale.
        let same = p.alloc_pristine(other).unwrap();
        assert!(!p.take_stale(other, same));
        assert_eq!(p.decref(other, same, 1), Decref::Pristine);
        // Back to kv: both of its slots are stale until handed out.
        let slot0 = p.alloc_pristine(kv).unwrap();
        let slot1 = p.alloc_open(kv).unwrap();
        assert!(p.take_stale(kv, slot0) && p.take_stale(kv, slot1));
    }

    #[test]
    fn free_and_low_value_pages_lead_the_list_and_ordinary_pages_follow_release_order() {
        let mut p = pool(&[8], 1);
        let l = LeafId(0);
        let ids: Vec<LittleId> = (0..6)
            .map(|_| p.alloc_open(l).or_else(|| p.alloc_pristine(l)).unwrap())
            .collect();
        cache(&mut p, l, ids[0], Bucket::Default, 1);
        cache(&mut p, l, ids[1], Bucket::Default, 2);
        cache(&mut p, l, ids[2], Bucket::Demoted, 3);
        cache(&mut p, l, ids[3], Bucket::Dead, 4);
        assert_eq!(p.decref(l, ids[4], 5), Decref::Pristine);
        assert_eq!(p.front(l), Some(ids[4]), "free pages come first");
        let cached: Vec<LittleId> = p.evictable_pages(l).map(|k| k.id).collect();
        assert_eq!(cached, [ids[3], ids[2], ids[0], ids[1]]);
        // A promotion moves the page to the tail; a pin takes it off the list.
        p.requeue(l, ids[2], Bucket::Default);
        assert_eq!(p.unreferenced(l).last(), Some(ids[2]));
        p.add_pin(l, ids[0], TierBits::SAVING);
        assert!(p.unreferenced(l).all(|id| id != ids[0]));
        assert_eq!(p.saveable(l).collect::<Vec<_>>(), [ids[1], ids[2]]);
    }

    #[test]
    fn evictable_pages_are_filed_by_their_best_page_and_touched_to_the_tail() {
        let mut p = pool(&[2], 3);
        let l = LeafId(0);
        let mut huge = Vec::new();
        for (stamp, buckets) in [
            (10, [Bucket::Default, Bucket::Dead]),
            (20, [Bucket::Dead, Bucket::Dead]),
            (30, [Bucket::Demoted, Bucket::Default]),
        ] {
            let a = p.alloc_pristine(l).unwrap();
            let b = p.alloc_open(l).unwrap();
            cache(&mut p, l, a, buckets[0], stamp);
            cache(&mut p, l, b, buckets[1], stamp + 1);
            huge.push(p.locate(l, a).0);
        }
        assert_eq!(p.evictable_count(), 3);
        assert_eq!(p.idle_class(huge[1]), Some(1 + Bucket::Dead as usize));
        assert_eq!(p.cheapest_evictable(), Some(huge[1]));
        assert_eq!(
            p.idle_list(1 + Bucket::Default as usize)
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [huge[0], huge[2]]
        );
        // Demoting the best page re-files the page under its new best class.
        let best = p.id_at(l, huge[0], 0);
        p.requeue(l, best, Bucket::Dead);
        assert_eq!(p.cheapest_evictable(), Some(huge[1]), "classes are FIFO");
        assert_eq!(p.idle_class(huge[0]), Some(1 + Bucket::Dead as usize));
        // Promoting a page touches its huge page to the tail of its class.
        p.requeue(l, best, Bucket::Default);
        assert_eq!(
            p.idle_list(1 + Bucket::Default as usize)
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [huge[2], huge[0]]
        );
        // Claiming a page makes the huge page active again.
        p.incref(l, best);
        assert_eq!(p.idle_class(huge[0]), None);
        assert_eq!(
            p.active_evictable(l).collect::<Vec<_>>(),
            [p.id_at(l, huge[0], 1)],
            "its other cached page joins the active order"
        );
    }

    #[test]
    fn empty_huge_page_returns_to_pristine() {
        let mut p = pool(&[2], 2);
        let l = LeafId(0);
        let a = p.alloc_cheap(l).unwrap();
        let b = p.alloc_cheap(l).unwrap();
        assert_eq!(p.pristine_count(), 1);
        p.decref(l, a, 1);
        assert_eq!(p.pristine_count(), 1);
        p.decref(l, b, 2);
        assert_eq!(p.pristine_count(), 2);
        assert!(p.huge.iter().all(|h| h.leaf.is_none() && h.pristine == 0));
        assert_eq!(p.unreferenced(l).count(), 0);
    }

    #[test]
    fn cached_pages_make_a_huge_page_evictable_until_claimed() {
        let mut p = pool(&[2], 2);
        let l = LeafId(0);
        let a = p.alloc_cheap(l).unwrap();
        let b = p.alloc_cheap(l).unwrap();
        cache(&mut p, l, a, Bucket::Default, 10);
        assert_eq!(p.evictable_count(), 0, "b is still held");
        cache(&mut p, l, b, Bucket::Default, 11);
        assert_eq!(p.evictable_count(), 1);
        p.incref(l, a);
        assert_eq!(
            p.evictable_count(),
            0,
            "a cached page claimed again is held"
        );
        assert_eq!(p.lowest_evictable(l).unwrap().id, b);
    }

    #[test]
    fn pins_hold_pages_and_keep_their_huge_page_active() {
        let mut p = pool(&[2], 2);
        let l = LeafId(0);
        let a = p.alloc_cheap(l).unwrap();
        p.meta_mut(l, a).node = Some(NodeIdx(0));
        p.add_pin(l, a, TierBits::SAVING);
        assert_eq!(p.decref(l, a, 1), Decref::StillActive);
        assert_eq!(p.evictable_count(), 0);
        assert_eq!(p.remove_pin(l, a, TierBits::SAVING, 2), Decref::Evictable);
        assert_eq!(p.evictable_count(), 1);
    }

    /// A save pin on a cached page returns it to the head of its bucket with
    /// its stamp when it drops, success or failure alike. Another reference
    /// taken meanwhile clears that: the page is released like any other, to
    /// the tail with its new stamp.
    #[test]
    fn a_save_pin_returns_its_page_to_the_head_unless_it_was_claimed_meanwhile() {
        let mut p = pool(&[4], 2);
        let l = LeafId(0);
        let ids: Vec<LittleId> = (0..3).map(|_| p.alloc_cheap(l).unwrap()).collect();
        for (stamp, id) in (1..).zip(&ids) {
            cache(&mut p, l, *id, Bucket::Default, stamp);
        }
        let order = |p: &Pool| {
            p.evictable_pages(l)
                .map(|k| (k.id, k.stamp))
                .collect::<Vec<_>>()
        };
        let before = order(&p);
        for flag in [TierBits::SAVED, TierBits::FAILED] {
            p.add_pin(l, ids[1], TierBits::SAVING);
            assert!(p.meta(l, ids[1]).refront);
            p.meta_mut(l, ids[1]).tier = p.meta(l, ids[1]).tier.with(flag);
            p.remove_pin(l, ids[1], TierBits::SAVING, 99);
            assert!(!p.meta(l, ids[1]).refront);
            assert_eq!(order(&p), vec![before[1], before[0], before[2]]);
        }
        p.add_pin(l, ids[0], TierBits::SAVING);
        p.incref(l, ids[0]);
        assert!(!p.meta(l, ids[0]).refront, "a claim clears the record");
        assert_eq!(p.decref(l, ids[0], 100), Decref::StillActive);
        assert_eq!(
            p.remove_pin(l, ids[0], TierBits::SAVING, 101),
            Decref::Evictable
        );
        assert_eq!(order(&p), vec![before[1], before[2], (ids[0], 101)]);
    }

    #[test]
    fn open_pristine_takes_the_slot_the_full_scan_picks() {
        // 130 slots: huge pages straddle 64-bit words at both ends.
        let mut p = pool(&[130], 3);
        let l = LeafId(0);
        let mut held: Vec<LittleId> = (0..100).map(|_| p.alloc_cheap(l).unwrap()).collect();
        let mut stamp = 0;
        for i in [3, 64, 65, 0, 97, 40, 99] {
            stamp += 1;
            if i % 2 == 0 {
                assert_eq!(p.decref(l, held[i], stamp), Decref::Pristine);
            } else {
                cache(&mut p, l, held[i], Bucket::Default, stamp);
            }
            let h = p.locate(l, held[0]).0;
            assert_eq!(p.open_pristine(l), Some(p.cheapest_slot(l, h)), "after {i}");
            let id = p.open_pristine(l).unwrap();
            held[i] = p.take(l, id);
        }
        for id in p.unreferenced(l).collect::<Vec<_>>() {
            let free = p.meta(l, id).state == PageState::Pristine;
            assert_eq!(p.first_free_bit(0, id.0, id.0 + 1).is_some(), free);
        }
    }

    #[test]
    fn open_pristine_on_a_nearly_full_window_leaf_reads_words_not_slots() {
        // The DSv4.1 packed window leaf: 66,048 little pages per huge page.
        const RATIO: u32 = 66_048;
        let mut p = pool(&[RATIO], 2);
        let l = LeafId(0);
        let first = p.alloc_pristine(l).unwrap();
        let h = p.locate(l, first).0;
        for j in 1..RATIO - 2 {
            let id = p.id_at(l, h, j);
            p.take(l, id);
        }
        READS.with(|r| r.set((0, 0)));
        assert_eq!(p.open_pristine(l), Some(p.id_at(l, h, RATIO - 2)));
        let (metas, words) = READS.with(std::cell::Cell::get);
        assert_eq!(metas, 0, "open_pristine read {metas} slot metas");
        assert!(
            words <= u64::from(RATIO.div_ceil(64)) + 1,
            "open_pristine read {words} words"
        );
    }
}
