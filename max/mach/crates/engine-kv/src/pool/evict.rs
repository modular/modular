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
//! Allocation and eviction over the pool's intrusive lists. Low-value pages
//! enter a leaf's list at the head; ordinary published pages enter at the
//! tail.

use page_hash::PageKey;
use smallvec::SmallVec;

use super::{
    Engine, Oom,
    accounting::Grant,
    prefix_index::NodeIdx,
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId, window_reservation},
    tier::TierBits,
};

/// Page classification for head insertion, tier eligibility and telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Bucket {
    /// Unreachable: an ancestor's anchor page is gone locally and not in the
    /// tier, or a checkpoint whose KV prefix is gone.
    Dead,
    /// Window pages slid out outside every anchor window, and ladder rungs a
    /// deeper rung dominates.
    Demoted,
    /// Everything else: one bucket, no priority levels.
    Default,
}

/// A cursor over the entries below a lost `Full` page: demote `entry`, then
/// its later siblings, then (queued behind) its children. Dropped once the
/// anchor's key holds that leaf's page again, locally or in the tier, in
/// whatever slot its entry is published in by then.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lost {
    entry: (NodeIdx, u32),
    /// The entry's parent, to restart the siblings if the entry went.
    parent: (NodeIdx, u32),
    anchor: PageKey,
    leaf: LeafId,
}

/// A cached page's value: bucket, then saved-in-tier first, then release
/// stamp. Prices a huge page by its most valuable page; list position, not
/// this key, orders one leaf's pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EvictKey {
    pub bucket: Bucket,
    /// Eligible for a tier save: neither saved already nor failed.
    pub unsaved: bool,
    pub stamp: u64,
    pub id: LittleId,
}

/// Which fill huge page a cacheable window page goes to
/// ([`Engine::alloc_placed`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowFill {
    /// A page that slides out of the window and stays cached `Demoted`.
    Slides = 0,
    /// A page that stays cached `Default` once released: in an anchor window,
    /// or generated, so in the window a finished request still holds.
    Kept = 1,
}

impl Engine {
    // ---- allocation and eviction ---------------------------------------------

    /// The [`WindowFill`] of page `p` of a request whose prompt is
    /// `prompt_len` tokens with branch point `branch`: `Kept` when it lies in
    /// an anchor window ([`Self::window_anchor`]) or holds generated tokens.
    /// O(1).
    pub(super) fn window_fill_of(
        &self,
        leaf: LeafId,
        p: u32,
        prompt_len: u32,
        branch: u32,
    ) -> WindowFill {
        if (p + 1) * self.plan.page_size > prompt_len
            || self.window_anchor(leaf, p, prompt_len, branch)
        {
            WindowFill::Kept
        } else {
            WindowFill::Slides
        }
    }

    /// One page of `leaf` under its own exact plan: `Oom` iff a demand of one
    /// page does not fit.
    #[cfg(test)]
    pub(super) fn alloc_page(&mut self, leaf: LeafId) -> Result<LittleId, Oom> {
        let mut d = super::Demand::zeros(self.plan.leaves.len());
        d.add(leaf, 1);
        match self.room_for(&d, &[]) {
            Ok(mut g) => self.alloc_granted(leaf, &mut g),
            Err(s) => Err(Oom {
                leaf,
                deficit: s.pages,
            }),
        }
    }

    /// Allocate one page under an exact shared-unit grant: a free page of an
    /// active huge page, else the head of the leaf's lists (once no pristine
    /// page is left, the head of the active huge pages), unless a pristine huge
    /// page spares a committed page or an evictable huge page costs less. A
    /// page of an evictable huge page, free or cached, is priced by that page's
    /// best sibling, and taking it or a pristine page spends a unit. Without a
    /// spare unit ([`Grant::tight`]), or in a pool below `pack_floor` once
    /// pristine pages run short, the allocation packs: it takes a free page,
    /// else the oldest cached page, of the active huge pages. Constant work in
    /// pool size.
    ///
    /// A window page is placed as one that slides out ([`Self::alloc_placed`]).
    pub(super) fn alloc_granted(
        &mut self,
        leaf: LeafId,
        grant: &mut Grant,
    ) -> Result<LittleId, Oom> {
        self.alloc_placed(leaf, grant, WindowFill::Slides)
    }

    /// Whether `leaf` is a cacheable window leaf whose huge page holds at
    /// least two windows' reservations, so window pages fill huge pages one
    /// at a time ([`Self::alloc_placed`]). O(1).
    pub(super) fn fills_window(&self, leaf: LeafId) -> bool {
        let spec = self.plan.leaf(leaf);
        match spec.class.kind() {
            LeafKind::Window { tokens } => {
                spec.class.cacheable()
                    && self.pool.ratio(leaf) >= 2 * window_reservation(tokens, self.plan.page_size)
            }
            _ => false,
        }
    }

    /// [`Self::alloc_granted`] for a page whose window fill is known: a page
    /// of a cacheable window leaf that will stay cached `Default` (see
    /// [`Self::window_fill_of`]) is placed apart from the pages that slide
    /// out. Other leaves ignore `fill`.
    pub(super) fn alloc_placed(
        &mut self,
        leaf: LeafId,
        grant: &mut Grant,
        fill: WindowFill,
    ) -> Result<LittleId, Oom> {
        self.demote_lost(8);
        if self.fills_window(leaf) {
            self.alloc_window(leaf, grant, fill)
        } else {
            self.alloc_any(leaf, grant)
        }
    }

    /// A cacheable window page fills one huge page at a time, one for each
    /// [`WindowFill`]: a free or low-value slot of the current fill page,
    /// else the ordinary allocation, whose huge page becomes the fill.
    ///
    /// Every running request slides its window a page at a time, so taking the
    /// leaf's oldest unreferenced page would scatter each request's few live
    /// pages over every huge page the leaf holds. None of them would ever
    /// become evictable, and a full leaf can retype only an evictable huge
    /// page: the window leaves would keep the huge pages they once grew to,
    /// full of `Demoted` pages. Filling one page at a time keeps live pages
    /// together, so the other huge pages drain and become evictable. Pages that
    /// stay `Default` fill their own huge pages, so one kept page does not
    /// price a huge page of slid-out ones as `Default`.
    ///
    /// Only a leaf whose huge page holds at least two requests' live windows
    /// fills ([`Self::alloc_placed`]). Below that, scattered live pages pin
    /// few huge pages, and taking the leaf's oldest slid-out page, which can
    /// still serve a hit, is worth more than packing: a one-page window three
    /// to a huge page, as `MiMo-V2.6-Flash` has, loses hits filling.
    fn alloc_window(
        &mut self,
        leaf: LeafId,
        grant: &mut Grant,
        fill: WindowFill,
    ) -> Result<LittleId, Oom> {
        let class = fill as usize;
        if let Some((h, next)) = self.window_fill[leaf.index()][class] {
            let ratio = self.pool.ratio(leaf);
            let info = &self.pool.huge[h as usize];
            if info.leaf == Some(leaf) && info.active < ratio && !self.pool.is_evictable(h) {
                // First fit from where the last allocation left off, once
                // round: amortized O(1), since the page is given up after a
                // lap that finds nothing.
                let slot = (0..ratio).map(|k| (next + k) % ratio).find(|&j| {
                    let m = self.pool.meta(leaf, self.pool.id_at(leaf, h, j));
                    m.state == PageState::Pristine
                        || (m.state == PageState::Evictable && m.bucket != Bucket::Default)
                });
                if let Some(j) = slot {
                    self.window_fill[leaf.index()][class] = Some((h, (j + 1) % ratio));
                    let id = self.pool.id_at(leaf, h, j);
                    grant.took(leaf);
                    if self.pool.meta(leaf, id).state == PageState::Evictable {
                        self.evict_cached(leaf, id);
                    }
                    return Ok(self.take_own(leaf, id));
                }
            }
            // Spent: only held or kept pages left, or no longer the leaf's.
            self.window_fill[leaf.index()][class] = None;
        }
        let id = self.alloc_any(leaf, grant)?;
        let (h, j) = self.pool.locate(leaf, id);
        if self.window_fill[leaf.index()][1 - class].is_none_or(|(other, _)| other != h) {
            self.window_fill[leaf.index()][class] = Some((h, (j + 1) % self.pool.ratio(leaf)));
        }
        Ok(id)
    }

    /// Whether the pool holds fewer huge pages than `pack_floor`, a
    /// maximum-length request's footprint plus one spare per leaf. O(1).
    pub(super) fn below_pack_floor(&self) -> bool {
        u64::from(self.plan.huge_pages) < self.pack_floor
    }

    /// The allocation [`Self::alloc_granted`] describes, with no window fill.
    fn alloc_any(&mut self, leaf: LeafId, grant: &mut Grant) -> Result<LittleId, Oom> {
        let units = grant.units(leaf) > 0;
        let pool = &self.pool;
        // Below the floor, spreading a lone request over more huge pages than
        // it fills can starve its own growth, so scarce pristine capacity
        // also packs there.
        // Below the floor only free pages of active huge pages count: their
        // cached pages are taken only once the grant's units run out.
        let below = self.below_pack_floor();
        let active = if below {
            pool.active_free(leaf)
        } else {
            pool.active_supply(leaf)
        };
        let pack = grant.tight(leaf, active, pool.ratio(leaf))
            || (below && pool.pristine_count() < self.plan.leaves.len());
        grant.took(leaf);
        // With no free page in an active huge page, no pristine page to spare
        // and no low-value page at the leaf's head or in an evictable huge
        // page, evict the least recently used leaf block in every leaf at once.
        let blocks = self.plan.leaf(leaf).class.cacheable()
            && matches!(
                self.plan.leaf(leaf).class.kind(),
                LeafKind::Full | LeafKind::Window { .. }
            );
        if blocks
            && pool.open_pristine(leaf).is_none()
            && pool.pristine_count() == 0
            && pool.front(leaf).is_none_or(|id| {
                let m = pool.meta(leaf, id);
                m.state == PageState::Evictable && m.bucket == Bucket::Default
            })
            && pool.cheapest_evictable().is_none_or(|h| {
                pool.max_bucket(h) == Some(Bucket::Default) && !self.images_older_than_blocks(h)
            })
            && let Some(id) =
                self.pop_leaf_blocks(leaf, units && (!pack || !self.below_pack_floor()))
        {
            let h = self.pool.locate(leaf, id).0;
            if self.pool.is_evictable(h) || self.pool.huge[h as usize].leaf.is_none() {
                grant.spend(leaf);
            }
            return Ok(self.take_own(leaf, id));
        }
        let pool = &self.pool;
        let evictable = |id: &LittleId| pool.is_evictable(pool.locate(leaf, *id).0);
        let own = if pack {
            pool.active_front(leaf)
                .or_else(|| pool.front(leaf).filter(|_| units))
        } else if pool.pristine_count() == 0 {
            // No pristine page left: the active LRU head competes with the
            // cheapest evictable page.
            pool.active_front(leaf).or_else(|| pool.front(leaf))
        } else {
            pool.open_pristine(leaf).or_else(|| pool.front(leaf))
        };
        // A free page is taken directly in an active huge page, and in an
        // evictable one too once the leaf already strands a huge page's worth of
        // free slots: typing yet another huge page would only add to them.
        let free_active = own.is_some_and(|id| {
            pool.meta(leaf, id).state == PageState::Pristine
                && (!evictable(&id) || pool.pristine_slots(leaf) >= u64::from(pool.ratio(leaf)))
        });
        if units && !free_active && !(pack && own.as_ref().is_some_and(|id| !evictable(id))) {
            let price = own.map(|id| {
                if evictable(&id) {
                    pool.max_evictable(pool.locate(leaf, id).0)
                } else {
                    pool.evict_key(leaf, id)
                }
            });
            // Keep committed pages while pristine capacity remains; an
            // unreachable page is worth nothing.
            if price.is_none_or(|k| k.bucket != Bucket::Dead)
                && let Some(id) = self.pool.alloc_pristine(leaf)
            {
                grant.spend(leaf);
                return Ok(id);
            }
            if let Some(h) = self.pool.cheapest_evictable()
                && price.is_none_or(|k| self.pool.evictable_below(h, k))
            {
                grant.spend(leaf);
                if self.pool.huge[h as usize].leaf != Some(leaf) {
                    self.retype_huge(h, leaf);
                    return Ok(self.pool.claim(h, leaf));
                }
                // Adopt the leaf's own evictable page by its cheapest page.
                let id = self.pool.cheapest_slot(leaf, h);
                if self.pool.meta(leaf, id).state == PageState::Evictable {
                    self.evict_cached(leaf, id);
                }
                return Ok(self.take_own(leaf, id));
            }
        }
        let id = own.ok_or(Oom { leaf, deficit: 1 })?;
        if self.pool.is_evictable(self.pool.locate(leaf, id).0) {
            grant.spend(leaf);
        }
        if self.pool.meta(leaf, id).state == PageState::Evictable {
            self.evict_cached(leaf, id);
        }
        Ok(self.take_own(leaf, id))
    }

    /// Whether evictable huge page `h` holds images all older than the least
    /// recently released leaf block. Image pages are not in the leaf-block
    /// LRU, so the blocks path never weighs them: without this check, KV
    /// pressure would evict every cached block before any image. When it
    /// holds, the allocation takes the image huge page instead, so images and
    /// KV compete on recency.
    fn images_older_than_blocks(&self, h: u32) -> bool {
        if self
            .embedding_leaf()
            .is_none_or(|e| self.pool.huge[h as usize].leaf != Some(e))
        {
            return false;
        }
        let Some(n) = self.chain.lru_first() else {
            return false;
        };
        self.chain
            .node(n)
            .local()
            .iter()
            .filter(|(l, id)| self.pool.meta(*l, *id).state == PageState::Evictable)
            .map(|(l, id)| self.pool.evict_key(*l, *id))
            .max()
            .is_some_and(|block| self.pool.evictable_below(h, block))
    }

    /// Record a tier load's landing pages per leaf: the most any one load
    /// has taken is what [`reclaim_ahead`](Self::reclaim_ahead) keeps free.
    pub(super) fn note_landing(&mut self, items: &[super::tier::LoadItem]) {
        let mut taken = vec![0u64; self.landing_high.len()];
        for item in items {
            taken[item.leaf.index()] += 1;
        }
        for (high, n) in self.landing_high.iter_mut().zip(taken) {
            *high = (*high).max(n);
        }
    }

    /// Whether a leaf has fewer pages it can take without evicting (its free
    /// pages, and pristine huge pages) than one tier load lands. The reserve
    /// is at most an eighth of the leaf's capacity, so it never empties the
    /// cache.
    pub(super) fn reserve_short(&self) -> bool {
        let pristine = self.pool.pristine_count() as u64;
        let huge = u64::from(self.pool.huge_count());
        self.plan.leaves.iter().any(|l| {
            let ratio = u64::from(self.pool.ratio(l.id));
            let want = self.landing_high[l.id.index()].min(huge * ratio / 8);
            want > 0 && self.pool.pristine_slots(l.id) + pristine * ratio < want
        })
    }

    /// Evict up to `max_blocks` least recently released leaf blocks while a
    /// leaf has fewer free pages than its largest tier load has landed, so
    /// the next load's landing pages are free pages rather than one eviction
    /// each on its admission's path. Returns the blocks evicted. Nothing is
    /// evicted before the first tier load.
    pub fn reclaim_ahead(&mut self, max_blocks: usize) -> usize {
        let mut evicted = 0;
        let mut popped = 0;
        while evicted < max_blocks && popped < max_blocks * 4 && self.reserve_short() {
            let Some(n) = self.chain.lru_first() else {
                break;
            };
            self.chain.lru_remove(n);
            popped += 1;
            if !self.leaf_block(n) {
                continue;
            }
            let pages: SmallVec<[(LeafId, LittleId); 4]> =
                self.chain.node(n).local().iter().copied().collect();
            for (l, id) in pages {
                if self.pool.meta(l, id).state == PageState::Evictable {
                    self.evict_cached(l, id);
                }
            }
            evicted += 1;
        }
        evicted
    }

    /// Evict the least recently released leaf block (an entry no cached
    /// entry descends from) in every leaf at once, up to four times, until
    /// `leaf` gets a page it may take: one in an active huge page, or with
    /// `shared` any. `None` falls back to the leaf's own lists. An entry that
    /// stopped being a block since it was linked is unlinked on the way;
    /// each link is unlinked once, so that is amortized O(1).
    fn pop_leaf_blocks(&mut self, leaf: LeafId, shared: bool) -> Option<LittleId> {
        let mut pop = 0;
        while pop < 4 {
            let n = self.chain.lru_first()?;
            self.chain.lru_remove(n);
            if !self.leaf_block(n) {
                continue;
            }
            pop += 1;
            let pages: SmallVec<[(LeafId, LittleId); 4]> =
                self.chain.node(n).local().iter().copied().collect();
            // A block with no page of a window leaf cannot serve it, and the
            // window leaf's own head is a slid-out page whose loss strands
            // nothing: leave the block and fall back. A full leaf keeps
            // trimming tail-first, since its own head is a page inside a
            // chain that cuts off every entry below it.
            if matches!(self.plan.leaf(leaf).class.kind(), LeafKind::Window { .. })
                && !pages.iter().any(|(l, _)| *l == leaf)
            {
                self.chain.lru_push_front(n);
                break;
            }
            // Without a unit, a block whose page of `leaf` sits in an evictable
            // huge page cannot serve: fall back without evicting it.
            if !shared
                && pages.iter().any(|(l, id)| {
                    *l == leaf && self.pool.is_evictable(self.pool.locate(leaf, *id).0)
                })
            {
                self.chain.lru_push_front(n);
                break;
            }
            let mut got = None;
            for (l, id) in pages {
                if self.pool.meta(l, id).state == PageState::Evictable {
                    self.evict_cached(l, id);
                }
                if l == leaf {
                    got = Some(id);
                }
            }
            if let Some(id) = got {
                let h = self.pool.locate(leaf, id).0;
                let usable = self.pool.meta(leaf, id).state == PageState::Pristine
                    && (shared
                        || (self.pool.huge[h as usize].leaf.is_some()
                            && !self.pool.is_evictable(h)));
                if usable {
                    self.stats.block_allocs += 1;
                    self.stats.block_multi_pops += u64::from(pop > 1);
                    return Some(id);
                }
            }
        }
        self.stats.block_fallbacks += 1;
        None
    }

    /// A released page's childless entry goes to the tail of the leaf-block
    /// LRU. One whose other pages are still held is skipped when popped and
    /// linked again as they are released.
    pub(super) fn relink_block(&mut self, leaf: LeafId, id: LittleId) {
        let m = self.pool.meta(leaf, id);
        if let Some(n) = m.node
            && m.state == PageState::Evictable
            && self.chain.is_leaf(n)
        {
            self.chain.lru_push_back(n);
        }
    }

    /// Whether `n` is an evictable leaf block: no child entry, and every page
    /// cached (none held). The LRU links only live entries.
    pub(super) fn leaf_block(&self, n: NodeIdx) -> bool {
        let node = self.chain.node(n);
        self.chain.is_leaf(n)
            && !node.local().is_empty()
            && node
                .local()
                .iter()
                .all(|(l, id)| self.pool.meta(*l, *id).state == PageState::Evictable)
    }

    /// Take free page `id`, typing its huge page again if evicting the page
    /// emptied it.
    fn take_own(&mut self, leaf: LeafId, id: LittleId) -> LittleId {
        let h = self.pool.locate(leaf, id).0;
        if self.pool.huge[h as usize].leaf.is_none() {
            return self.pool.claim(h, leaf);
        }
        self.pool.take(leaf, id)
    }

    /// Evict every cached page of an evictable huge page; it returns to
    /// `Pristine` and is typed again by the caller.
    pub(super) fn retype_huge(&mut self, h: u32, to: LeafId) {
        let from = self.pool.huge[h as usize].leaf;
        let cached: SmallVec<[LittleId; 8]> = self.pool.evictable_keys(h).map(|k| k.id).collect();
        for id in cached {
            let leaf = from.expect("evictable page is typed");
            // A coupled sibling may already have gone with an earlier page.
            if self.pool.meta(leaf, id).state == PageState::Evictable {
                self.evict_cached(leaf, id);
            }
        }
        debug_assert!(
            self.pool.huge[h as usize].leaf.is_none(),
            "retype emptied the page"
        );
        *self.stats.retypes.entry((from, to)).or_default() += 1;
    }

    /// Evict one cached little page and its coupled recurrent pages. Other
    /// leaves at a lost full-leaf anchor become low value; descendants retain
    /// their LRU position and cannot hit through the missing anchor.
    pub(super) fn evict_cached(&mut self, leaf: LeafId, id: LittleId) {
        self.evict_cached_counted(leaf, id, true);
    }

    /// [`Self::evict_cached`]; `count_rung` is false for a coupled sibling, so
    /// a rung counts once in `rungs_evicted`, not once per leaf.
    fn evict_cached_counted(&mut self, leaf: LeafId, id: LittleId, count_rung: bool) {
        let meta = self.pool.meta(leaf, id);
        debug_assert_eq!(meta.state, PageState::Evictable);
        let (node, bucket, image) = (meta.node, meta.bucket, meta.image);
        let tier_saved = meta.tier.contains(TierBits::SAVED);
        *self.stats.evictions.entry((leaf, bucket)).or_default() += 1;
        let kind = self.plan.leaf(leaf).class.kind();
        let mut siblings: SmallVec<[(LeafId, LittleId); 2]> = SmallVec::new();
        if let Some(n) = node {
            if kind == LeafKind::Full {
                self.full_loss_epoch = self.full_loss_epoch.wrapping_add(1);
            }
            let nd = self.chain.node(n);
            let key = nd.key;
            #[cfg(any(test, feature = "testing"))]
            if self.cfg.record_events {
                let log_key = self.residency_log_key(n);
                self.page_log.push(super::PageEvent::Evicted {
                    leaf,
                    key,
                    id,
                    log_key,
                });
            }
            if kind == LeafKind::Recurrent {
                for s in self.couples[leaf.index()].iter().filter(|s| **s != leaf) {
                    if let Some(sid) = nd.local_page(*s) {
                        siblings.push((*s, sid));
                    }
                }
            }
            if kind == LeafKind::Full && !tier_saved {
                self.sweep_dead(n, leaf);
                // Queue what it reached under this loss, even when the page
                // was already `Dead`: a lost prefix above may come back, which
                // drops its own records but not this one. `still_demoted`
                // keeps it to one demotion per entry.
                self.queue_lost(n, key, leaf);
            }
            if kind == LeafKind::Recurrent && count_rung {
                self.stats.rungs_evicted += 1;
            }
            self.chain.detach(n, leaf);
        }
        self.pool.make_evictable_pristine(leaf, id);
        // The evicted page's bytes are gone: so is any host copy of them.
        self.release_device_mirror(leaf, id);
        if let Some(idx) = image {
            // A partial image cannot serve a request, which needs every
            // row, so one page going drops the whole image.
            let entry = self.images.remove(idx);
            debug_assert_eq!(entry.holders, 0, "a cached image page but a holder");
            self.stats.images_evicted += 1;
            for page in entry.pages.iter().filter(|p| **p != id) {
                self.pool.meta_mut(entry.leaf, *page).image = None;
                debug_assert_ne!(
                    self.pool.meta(entry.leaf, *page).state,
                    PageState::Active,
                    "an image page held while a sibling cached"
                );
                if self.pool.meta(entry.leaf, *page).state == PageState::Evictable {
                    self.evict_cached_counted(entry.leaf, *page, false);
                }
            }
        }
        for (sl, sid) in siblings {
            if self.pool.meta(sl, sid).state == PageState::Evictable {
                self.evict_cached_counted(sl, sid, false);
            } else {
                self.drop_published(sl, sid);
            }
        }
        // A lost rung leaves the pages above it, up to the next rung, with
        // nothing to resume from.
        if kind == LeafKind::Recurrent
            && let Some(n) = node
            && self.chain.is_live(n, self.chain.generation(n))
        {
            self.kill_endless_tail(n);
        }
    }

    /// [`Engine::drop_published`] for tests of other crates: the cache forgets
    /// that this replica holds the page's key.
    #[doc(hidden)]
    pub fn drop_published_for_test(&mut self, leaf: LeafId, id: LittleId) {
        self.drop_published(leaf, id);
    }

    /// Remove a published page from the cache index: a cached one is evicted,
    /// a held one is unpublished and frees when released.
    pub(super) fn drop_published(&mut self, leaf: LeafId, id: LittleId) {
        if self.pool.meta(leaf, id).state == PageState::Evictable {
            self.evict_cached(leaf, id);
            return;
        }
        let Some(node) = self.pool.meta(leaf, id).node else {
            return;
        };
        if self.plan.leaf(leaf).class.kind() == LeafKind::Full {
            self.full_loss_epoch = self.full_loss_epoch.wrapping_add(1);
        }
        #[cfg(any(test, feature = "testing"))]
        if self.cfg.record_events {
            let key = self.chain.node(node).key;
            let log_key = self.residency_log_key(node);
            self.page_log.push(super::PageEvent::Evicted {
                leaf,
                key,
                id,
                log_key,
            });
        }
        let (key, tail) = {
            let n = self.chain.node(node);
            (n.key, n.tail > 0)
        };
        self.chain.detach(node, leaf);
        let m = self.pool.meta_mut(leaf, id);
        m.node = None;
        m.dead_pending = false;
        if tail && self.chain.lookup(key) == Some(node) {
            self.tail_page_lost(node);
        }
    }

    /// Demote up to `budget` entries below lost prefixes: their pages become
    /// `Dead`, their later siblings come next and their children are queued
    /// in turn. Each step is O(leaves), so an allocation does O(budget).
    /// An entry whose anchor holds its page locally again is reachable again
    /// and dropped with what is below it: one expected O(1) key lookup.
    pub(super) fn demote_lost(&mut self, budget: usize) {
        for _ in 0..budget {
            let Some(lost) = self.lost.pop_front() else {
                return;
            };
            let (anchor, leaf) = (lost.anchor, lost.leaf);
            let resident = self.chain.lookup(anchor).is_some_and(|a| {
                let a = self.chain.node(a);
                a.local_page(leaf).is_some()
            });
            if resident {
                continue;
            }
            // An entry that went since: restart its parent's children, whose
            // demoted ones are skipped below.
            let n = if self.chain.is_live(lost.entry.0, lost.entry.1) {
                lost.entry.0
            } else if self.chain.is_live(lost.parent.0, lost.parent.1)
                && let Some(c) = self.chain.first_child(lost.parent.0)
            {
                c
            } else {
                continue;
            };
            if let Some(s) = self.chain.next_sibling(n) {
                let entry = (s, self.chain.generation(s));
                self.lost.push_front(Lost { entry, ..lost });
            }
            if self.still_demoted(n) {
                continue;
            }
            self.sweep_dead(n, LeafId(u16::MAX));
            self.queue_lost(n, anchor, leaf);
        }
    }

    /// Queue a cursor over the children of `n` below `anchor`'s lost page:
    /// O(1) whatever the fanout.
    fn queue_lost(&mut self, n: NodeIdx, anchor: PageKey, leaf: LeafId) {
        if let Some(c) = self.chain.first_child(n) {
            self.lost.push_back(Lost {
                entry: (c, self.chain.generation(c)),
                parent: (n, self.chain.generation(n)),
                anchor,
                leaf,
            });
        }
    }

    /// Mark `n` reached by a demotion; true if an earlier one reached it and
    /// a hit has not revived any of its pages since, so neither has one below.
    fn still_demoted(&mut self, n: NodeIdx) -> bool {
        let dead = self.chain.node(n).local().iter().all(|(l, id)| {
            let m = self.pool.meta(*l, *id);
            m.bucket == Bucket::Dead || m.dead_pending
        });
        !self.chain.sweep(n) && dead
    }

    /// Demote the pages of `node` in other leaves than `evicted`; its
    /// descendants follow through [`Engine::demote_lost`].
    pub(super) fn sweep_dead(&mut self, node: NodeIdx, evicted: LeafId) {
        let doomed: SmallVec<[(LeafId, LittleId); 4]> = self
            .chain
            .node(node)
            .local()
            .iter()
            .copied()
            .filter(|(l, _)| *l != evicted)
            .collect();
        for (leaf, id) in doomed {
            let m = self.pool.meta(leaf, id);
            match m.state {
                PageState::Evictable if m.bucket != Bucket::Dead => {
                    self.pool.requeue(leaf, id, Bucket::Dead);
                    self.stats.dead_sweep_pages += 1;
                }
                PageState::Active if !m.dead_pending => {
                    self.pool.meta_mut(leaf, id).dead_pending = true;
                    self.stats.dead_sweep_pages += 1;
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::testing::{TestSpec, min_huge_pages};

    /// Leaf `a` at ratio 2 and leaf `b` at ratio 1, with no pristine page left
    /// beyond `spare`: every other huge page is held by `b`.
    fn engine(spare: u64) -> Engine {
        let spec = TestSpec::new().full("a", 1).full("b", 2).max_seq_len(16);
        let mut e = spec.engine(min_huge_pages(&spec) + 2 + spare);
        // Hold the free slot beside a's null page: only the test's pages are open.
        e.pool.alloc_open(LeafId(0)).unwrap();
        e
    }

    fn hold_pristine(e: &mut Engine, leave: usize) {
        while e.pool.pristine_count() > leave {
            e.pool.alloc_pristine(LeafId(1)).unwrap();
        }
    }

    /// Publish held page `id` under a fresh key and release it.
    fn release(e: &mut Engine, leaf: LeafId, id: LittleId, bucket: Bucket, stamp: u64) {
        let key = page_hash::PageKey::from(stamp * 4 + u64::from(leaf.0));
        let node = e.chain.get_or_insert(key, 1);
        e.chain.attach(node, leaf, id);
        let meta = e.pool.meta_mut(leaf, id);
        meta.node = Some(node);
        meta.bucket = bucket;
        e.pool.decref(leaf, id, stamp);
    }

    fn grant(units: u32) -> Grant {
        Grant {
            budget: [units, 0].into_iter().collect(),
            ..Grant::default()
        }
    }

    /// A low-value head page whose huge page also holds a recent ordinary
    /// page costs that page: an older foreign evictable page is retyped instead,
    /// and both of the own pages stay cached. A newer foreign page is kept.
    #[test]
    fn an_own_evictable_page_is_priced_by_its_best_sibling() {
        let (a, b) = (LeafId(0), LeafId(1));
        for foreign_older in [true, false] {
            let mut e = engine(0);
            let dead = e.pool.alloc_pristine(a).unwrap();
            let hot = e.pool.alloc_open(a).unwrap();
            let foreign = e.pool.alloc_pristine(b).unwrap();
            hold_pristine(&mut e, 0);
            release(&mut e, a, dead, Bucket::Dead, 1);
            let foreign_stamp = if foreign_older { 10 } else { 60 };
            if foreign_older {
                release(&mut e, b, foreign, Bucket::Default, foreign_stamp);
            }
            release(&mut e, a, hot, Bucket::Default, 50);
            if !foreign_older {
                release(&mut e, b, foreign, Bucket::Default, foreign_stamp);
            }
            assert_eq!(e.pool.front(a), Some(dead));
            let mut g = grant(1);
            let id = e.alloc_granted(a, &mut g).unwrap();
            assert_eq!(g.units(a), 0);
            assert_eq!(e.pool.meta(a, hot).state, PageState::Evictable);
            if foreign_older {
                assert_eq!(e.pool.locate(a, id).0, e.pool.locate(b, foreign).0);
                assert_eq!(e.pool.meta(a, dead).state, PageState::Evictable);
                assert_eq!(e.stats.retypes.values().sum::<u64>(), 1);
            } else {
                assert_eq!(id, dead, "the dead head page is the cheaper victim");
                assert_eq!(e.pool.meta(b, foreign).state, PageState::Evictable);
                assert!(e.stats.retypes.is_empty());
            }
        }
    }

    /// A pristine page spares a committed head page, but an unreachable head
    /// page is evicted first.
    #[test]
    fn pristine_capacity_spares_only_ordinary_cached_pages() {
        let a = LeafId(0);
        for bucket in [Bucket::Default, Bucket::Demoted, Bucket::Dead] {
            // Two pristine pages: above the packing floor of one per leaf.
            let mut e = engine(2);
            let old = e.pool.alloc_pristine(a).unwrap();
            let live = e.pool.alloc_open(a).unwrap();
            hold_pristine(&mut e, 2);
            release(&mut e, a, old, bucket, 1);
            let mut g = grant(1);
            let id = e.alloc_granted(a, &mut g).unwrap();
            if bucket == Bucket::Dead {
                assert_eq!(id, old);
                assert_eq!((e.pool.pristine_count(), g.units(a)), (2, 1));
            } else {
                assert_ne!(id, old);
                assert_eq!(e.pool.meta(a, old).state, PageState::Evictable);
                assert_eq!((e.pool.pristine_count(), g.units(a)), (1, 0));
            }
            let _ = live;
        }
    }

    /// Without a shared unit, a head page in an evictable huge page is not
    /// eligible: the allocation takes a page of an active huge page.
    #[test]
    fn without_a_grant_only_active_huge_pages_are_disturbed() {
        let a = LeafId(0);
        let mut e = engine(0);
        let evictable = e.pool.alloc_pristine(a).unwrap();
        let evictable_sibling = e.pool.alloc_open(a).unwrap();
        let live = e.pool.alloc_pristine(a).unwrap();
        let active = e.pool.alloc_open(a).unwrap();
        hold_pristine(&mut e, 0);
        release(&mut e, a, evictable, Bucket::Dead, 1);
        release(&mut e, a, evictable_sibling, Bucket::Default, 2);
        release(&mut e, a, active, Bucket::Default, 3);
        assert_eq!(e.pool.front(a), Some(evictable));
        let mut g = grant(0);
        assert_eq!(e.alloc_granted(a, &mut g).unwrap(), active);
        assert_eq!(e.pool.meta(a, evictable).state, PageState::Evictable);
        assert!(
            e.alloc_granted(a, &mut g).is_err(),
            "no active huge page has a page left"
        );
        let _ = live;
    }
}
