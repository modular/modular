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
//! One record per queued request: its chained page keys, the prefix hits the
//! scheduler prices it by on every replica, and its tier lookup.
//!
//! A record lives from the step the scheduler first prices the request in
//! the queue until the request admits or leaves the queue
//! ([`QueuedLookups::track`], [`QueuedLookups::untrack`]). Its hits are pure
//! functions of the keys, the token length, the immutable leaf rules and the
//! replicas' local page residency, so a hit stays cached until a page its
//! walk read changes residency: every attach and detach of a chain page is
//! recorded by the engine ([`Engine::watch_residency`]) and applied here once
//! per step, marking dirty exactly the hits that read the changed key
//! through the key-to-record watch table.

use std::{collections::HashMap, sync::Arc};

use engine_core::{DpPrefixHits, RequestId};
use page_hash::PageKey;
use smallvec::SmallVec;

use crate::{
    LeafTier, TierLookup,
    pool::{
        Engine,
        peer::union_hit_pages_resolved,
        prefix_index::{KeyHashState, ResidencyChange},
    },
};

/// Counters of the queued-request records, read through
/// `UnifiedKvCache::queued_hit_stats` and exported as `max.kv.events`
/// (`queued_hit_*`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueuedHitStats {
    /// Hits a refresh served from a record without walking.
    pub hits: u64,
    /// Walks a refresh ran for a record: a hit not computed yet, or one a
    /// residency change marked dirty.
    pub recomputes: u64,
    /// Cached hits a residency change marked dirty.
    pub invalidations: u64,
    /// Records live now.
    pub entries: u64,
}

/// A cached hit, in pages, and the chain depth its walk read: a change at
/// a page index at or past `resolved` cannot move it.
#[derive(Debug, Clone, Copy)]
struct Walked {
    pages: u32,
    resolved: u32,
}

/// One queued request's record.
pub(crate) struct Record {
    keys: Arc<[PageKey]>,
    len: usize,
    /// Per replica, its own joint hit; `None` while dirty.
    local: SmallVec<[Option<Walked>; 8]>,
    /// The joint hit over every replica's residency; `None` while dirty.
    union: Option<Walked>,
    /// Where the record's watch of `keys[i]` sits in that key's watcher
    /// list, for `i` below its length: the keys any walk read.
    watched_at: Vec<u32>,
    /// Whether the tier was asked for the request ([`QueuedLookups::ask_tier`]).
    tier_asked: bool,
    /// The tier lookup, owned here and dropped with the record, which aborts
    /// it if it is still out. Read off the core lock: answering it may call
    /// into the store.
    pub(crate) tier: Option<Arc<TierLookup>>,
}

/// The records of the queued requests, with the page-key watch table their
/// cached hits are marked dirty through.
#[derive(Default)]
pub(crate) struct QueuedLookups {
    slots: HashMap<RequestId, u32>,
    records: Vec<Option<Record>>,
    free: Vec<u32>,
    /// The records watching each page key, with the key's page index in
    /// their chain. A watch carries no position of its own: the record's
    /// `watched_at` points back at it, so removing a record is one
    /// swap-remove per key it watched.
    watchers: HashMap<PageKey, SmallVec<[(u32, u32); 2]>, KeyHashState>,
    /// One engine's residency changes, reused across steps.
    changes: Vec<ResidencyChange>,
    stats: QueuedHitStats,
    /// Watches a residency change visited, for the tests that hold a
    /// change's cost to its key's watchers.
    #[cfg(test)]
    watch_visits: u64,
}

impl QueuedLookups {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[must_use]
    pub(crate) fn stats(&self) -> QueuedHitStats {
        QueuedHitStats {
            entries: self.slots.len() as u64,
            ..self.stats
        }
    }

    fn record(&self, slot: u32) -> &Record {
        self.records[slot as usize]
            .as_ref()
            .expect("a slot in use holds its record")
    }

    fn record_mut(&mut self, slot: u32) -> &mut Record {
        self.records[slot as usize]
            .as_mut()
            .expect("a slot in use holds its record")
    }

    #[must_use]
    pub(crate) fn slot(&self, id: RequestId) -> Option<u32> {
        self.slots.get(&id).copied()
    }

    /// Whether the tier was asked for the record in `slot`.
    #[must_use]
    pub(crate) fn tier_asked(&self, slot: u32) -> bool {
        self.record(slot).tier_asked
    }

    /// The tier lookup of the record in `slot`.
    #[must_use]
    pub(crate) fn tier_of(&self, slot: u32) -> Option<&Arc<TierLookup>> {
        self.record(slot).tier.as_ref()
    }

    /// The keys of `id`'s record.
    #[must_use]
    pub(crate) fn keys(&self, id: RequestId) -> Option<&Arc<[PageKey]>> {
        self.slot(id).map(|s| &self.record(s).keys)
    }

    /// The ids of every record, for the refresh's lifecycle check.
    #[cfg(debug_assertions)]
    pub(crate) fn ids(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.slots.keys().copied()
    }

    /// `id`'s tier lookup, when one was asked and returned one.
    #[must_use]
    pub(crate) fn tier(&self, id: RequestId) -> Option<&Arc<TierLookup>> {
        self.slot(id).and_then(|s| self.record(s).tier.as_ref())
    }

    /// The record of `id`, created for `keys` and `len` when it has none.
    /// Returns its slot.
    pub(crate) fn track(
        &mut self,
        id: RequestId,
        keys: &Arc<[PageKey]>,
        len: usize,
        replicas: usize,
    ) -> u32 {
        if let Some(slot) = self.slot(id) {
            debug_assert!(
                Arc::ptr_eq(&self.record(slot).keys, keys) || *self.record(slot).keys == **keys,
                "a queued request's keys change only once it left the queue"
            );
            return slot;
        }
        let record = Record {
            keys: Arc::clone(keys),
            len,
            local: SmallVec::from_elem(None, replicas),
            union: None,
            watched_at: Vec::new(),
            tier_asked: false,
            tier: None,
        };
        let slot = if let Some(slot) = self.free.pop() {
            self.records[slot as usize] = Some(record);
            slot
        } else {
            self.records.push(Some(record));
            u32::try_from(self.records.len() - 1).expect("records fit u32")
        };
        self.slots.insert(id, slot);
        slot
    }

    /// Remove `id`'s record and its watches. The caller drops the record
    /// off the core lock: dropping an unanswered tier lookup aborts it in
    /// the store.
    pub(crate) fn untrack(&mut self, id: RequestId) -> Option<Record> {
        let slot = self.slots.remove(&id)?;
        let record = self.records[slot as usize]
            .take()
            .expect("a slot in use holds its record");
        for (key, &at) in record.keys.iter().zip(&record.watched_at) {
            let watching = self
                .watchers
                .get_mut(key)
                .expect("a watched key has a watcher list");
            let at = at as usize;
            debug_assert_eq!(watching[at].0, slot, "a record's watch position is its own");
            watching.swap_remove(at);
            // The watch that moved into the freed position is repaired.
            if let Some(&(moved, index)) = watching.get(at) {
                self.records[moved as usize]
                    .as_mut()
                    .expect("a watch names a live record")
                    .watched_at[index as usize] =
                    u32::try_from(at).expect("a watcher list fits u32");
            }
            if watching.is_empty() {
                self.watchers.remove(key);
            }
        }
        self.free.push(slot);
        Some(record)
    }

    /// Whether `id` has a record the tier was not asked for yet, and its
    /// keys and length if so. Marks it asked.
    pub(crate) fn ask_tier(&mut self, id: RequestId) -> Option<(Arc<[PageKey]>, usize)> {
        let slot = self.slot(id)?;
        let record = self.record_mut(slot);
        if record.tier_asked {
            return None;
        }
        record.tier_asked = true;
        Some((Arc::clone(&record.keys), record.len))
    }

    /// Hand `id`'s record the lookup its ask returned.
    pub(crate) fn set_tier(&mut self, id: RequestId, lookup: Option<Arc<TierLookup>>) {
        if let Some(slot) = self.slot(id) {
            self.record_mut(slot).tier = lookup;
        }
    }

    /// Mark dirty every hit a residency change on `engines` since the last
    /// call touched: a replica's own hit for that replica's changes, and the
    /// union hit for every replica's.
    pub(crate) fn apply_changes(&mut self, engines: &mut [Engine]) {
        for (replica, engine) in engines.iter_mut().enumerate() {
            engine.take_residency_changes(&mut self.changes);
            let changes = std::mem::take(&mut self.changes);
            for change in &changes {
                self.apply(replica, change);
            }
            self.changes = changes;
            self.changes.clear();
        }
    }

    fn apply(&mut self, replica: usize, change: &ResidencyChange) {
        let Some(watching) = self.watchers.get(&change.key) else {
            return;
        };
        let at = change.page_index;
        #[cfg(test)]
        {
            self.watch_visits += watching.len() as u64;
        }
        for &(slot, index) in watching {
            if index != at {
                continue;
            }
            let record = self.records[slot as usize]
                .as_mut()
                .expect("a watch names a live record");
            if let Some(local) = record.local.get_mut(replica)
                && local.is_some_and(|w| at < w.resolved)
            {
                *local = None;
                self.stats.invalidations += 1;
            }
            if record.union.is_some_and(|w| at < w.resolved) {
                record.union = None;
                self.stats.invalidations += 1;
            }
        }
    }

    /// Mark every cached hit dirty: the prefix cache was reset.
    pub(crate) fn clear(&mut self) {
        for record in self.records.iter_mut().flatten() {
            record.local.iter_mut().for_each(|l| *l = None);
            record.union = None;
        }
    }

    /// The record's own joint hit on `replica`
    /// ([`Engine::resident_prefix_pages`]), walked only when dirty.
    pub(crate) fn local(&mut self, slot: u32, replica: usize, engines: &[&Engine]) -> u32 {
        if let Some(w) = self.record(slot).local[replica] {
            self.stats.hits += 1;
            return w.pages;
        }
        let record = self.record(slot);
        let (pages, resolved) =
            engines[replica].resident_prefix_pages_resolved(&record.keys, record.len);
        self.stats.recomputes += 1;
        self.record_mut(slot).local[replica] = Some(Walked { pages, resolved });
        self.watch_through(slot, resolved);
        pages
    }

    /// The record's joint hit over every replica's residency
    /// ([`crate::pool::union_hit_pages`]), walked only when dirty. `None`
    /// in the connector-only hit mode.
    pub(crate) fn union(&mut self, slot: u32, engines: &[&Engine]) -> Option<u32> {
        if let Some(w) = self.record(slot).union {
            self.stats.hits += 1;
            return Some(w.pages);
        }
        let record = self.record(slot);
        let (pages, resolved) = union_hit_pages_resolved(engines, &record.keys, record.len)?;
        self.stats.recomputes += 1;
        self.record_mut(slot).union = Some(Walked { pages, resolved });
        self.watch_through(slot, resolved);
        Some(pages)
    }

    /// Watch `keys[..resolved]`, past what the record already watches.
    fn watch_through(&mut self, slot: u32, resolved: u32) {
        let record = self.record(slot);
        let from = record.watched_at.len();
        let to = (resolved as usize).min(record.keys.len());
        if to <= from {
            return;
        }
        let keys = Arc::clone(&record.keys);
        let mut positions = Vec::with_capacity(to - from);
        for (i, key) in keys.iter().enumerate().take(to).skip(from) {
            let watching = self.watchers.entry(*key).or_default();
            positions.push(u32::try_from(watching.len()).expect("a watcher list fits u32"));
            watching.push((slot, u32::try_from(i).expect("a page index fits u32")));
        }
        self.record_mut(slot).watched_at.extend(positions);
    }

    /// The watch table agrees with the records: every watch names a live
    /// record watching its key at its index, and every record's stored
    /// position points back at its watch. For tests.
    #[cfg(test)]
    pub(crate) fn check_watches(&self) {
        for (key, watching) in &self.watchers {
            for (at, &(slot, index)) in watching.iter().enumerate() {
                let record = self.record(slot);
                assert_eq!(record.keys.get(index as usize), Some(key));
                assert_eq!(record.watched_at[index as usize] as usize, at);
            }
        }
        for &slot in self.slots.values() {
            let record = self.record(slot);
            for (i, &at) in record.watched_at.iter().enumerate() {
                assert_eq!(
                    self.watchers[&record.keys[i]].get(at as usize),
                    Some(&(slot, u32::try_from(i).expect("index")))
                );
            }
        }
    }
}

/// One request a step's prefix refresh prices
/// ([`UnifiedKvCache::refresh_prefix_views`](crate::UnifiedKvCache::refresh_prefix_views)).
#[derive(Debug, Clone)]
pub struct PrefixAsk {
    pub id: RequestId,
    /// The request's chained page keys over its prompt and generated tokens
    /// ([`Request::prefix_keys`](engine_core::Request::prefix_keys)).
    pub keys: Arc<[PageKey]>,
    /// The tokens the keys cover.
    pub len: usize,
    /// The replica it is bound to; `None` prices every replica.
    pub replica: Option<u32>,
    /// A queued request that has not started: it keeps a record (its hits
    /// cached across steps, its tier lookup) until it admits or leaves the
    /// queue. Any other request is priced uncached for this step alone.
    pub queued: bool,
}

/// What one step's refresh found for a request: its own hit on each priced
/// replica, the union hit, and its tier lookup.
#[derive(Clone)]
pub struct PrefixView {
    pub(crate) len: usize,
    pub(crate) local: SmallVec<[Option<u32>; 8]>,
    pub(crate) union: Option<u32>,
    pub(crate) tier: Option<Arc<TierLookup>>,
    /// A queued request's record the tier was not asked for yet.
    pub(crate) ask_pending: bool,
}

impl PrefixView {
    /// The joint hit, in pages, replica `r` holds itself.
    ///
    /// # Panics
    /// When the refresh did not price `r`.
    #[must_use]
    pub fn local(&self, r: usize) -> u32 {
        self.local[r].expect("the refresh priced this replica")
    }

    /// The joint hit over every replica's residency, with cross-replica
    /// copies on.
    #[must_use]
    pub fn union(&self) -> Option<u32> {
        self.union
    }

    /// The pages an admission on `r` starts from: its own hit and, with
    /// copies on, the union hit.
    #[must_use]
    pub fn start_on(&self, r: usize) -> u32 {
        let local = self.local(r);
        self.union.map_or(local, |u| u.max(local))
    }

    /// Every replica's own hit and the union hit, for placement.
    #[must_use]
    pub fn dp_hits(&self, degree: usize) -> DpPrefixHits {
        DpPrefixHits {
            local: (0..degree).map(|r| self.local(r)).collect(),
            union: self.union,
        }
    }
}

/// One step's prefix views of the requests the scheduler prices, read by DP
/// placement and the prefill stages alike.
#[derive(Default, Clone)]
pub struct PrefixViews {
    pub(crate) views: HashMap<RequestId, PrefixView>,
    pub(crate) backend: Option<Arc<LeafTier>>,
}

impl PrefixViews {
    #[must_use]
    pub fn get(&self, id: RequestId) -> Option<&PrefixView> {
        self.views.get(&id)
    }

    /// Whether `id`'s tier lookup is still out and before its deadline, on
    /// the tier's clock: its admission waits for it.
    #[must_use]
    pub fn cordoned(&self, id: RequestId) -> bool {
        let Some(backend) = &self.backend else {
            return false;
        };
        self.tier(id).is_some_and(|l| l.waiting(backend.now()))
    }

    /// `id`'s tier lookup.
    #[must_use]
    pub fn tier(&self, id: RequestId) -> Option<&Arc<TierLookup>> {
        self.views.get(&id).and_then(|v| v.tier.as_ref())
    }

    /// Whether `id` keeps a record the tier was not asked for yet
    /// ([`UnifiedKvCache::ask_tier_queued`](crate::UnifiedKvCache::ask_tier_queued)).
    #[must_use]
    pub fn tier_ask_pending(&self, id: RequestId) -> bool {
        self.views.get(&id).is_some_and(|v| v.ask_pending)
    }

    /// Note that `id`'s tier was asked this step, and the lookup the ask
    /// returned, if any.
    pub fn set_tier(&mut self, id: RequestId, lookup: Option<Arc<TierLookup>>) {
        if let Some(v) = self.views.get_mut(&id) {
            v.ask_pending = false;
            if lookup.is_some() {
                v.tier = lookup;
            }
        }
    }

    /// Drop `id`'s view: it admitted or left the queue mid-step.
    pub fn remove(&mut self, id: RequestId) {
        self.views.remove(&id);
    }

    /// Drop every view (and with them the step's references to the tier
    /// lookups, which the records keep).
    pub fn clear(&mut self) {
        self.views.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{
        Engine,
        peer::union_hit_pages,
        request::Release,
        spec::ReqId,
        testing::{PeerSim, Sim, TestSpec, family_prompt},
    };

    const PAGE: usize = 16;

    fn work(e: &Engine) -> usize {
        e.pool().list_ops() + e.chain().ops()
    }

    fn run(s: &mut Sim, id: u64, tokens: &[u32]) {
        s.admit(ReqId(id), tokens, &[], 64).expect("admit");
        s.prefill(ReqId(id), 64).expect("prefill");
        s.release(ReqId(id), Release::Finish).expect("release");
        s.drop_all_leases();
    }

    fn keys(n: u64) -> Arc<[PageKey]> {
        (1..=n).map(PageKey::from).collect()
    }

    /// Records leave in any order without leaving a ghost watch: removing
    /// one repairs the watch that moved into its position.
    #[test]
    fn untracking_in_any_order_leaves_no_ghost_watch() {
        let mut q = QueuedLookups::default();
        let shared = keys(4);
        for id in 10..13 {
            let slot = q.track(RequestId(id), &shared, 64, 1);
            q.watch_through(slot, 4);
        }
        q.check_watches();
        for id in [10, 12, 11] {
            assert!(q.untrack(RequestId(id)).is_some());
            q.check_watches();
        }
        assert!(q.watchers.is_empty());
        assert!(q.is_empty());
    }

    /// A change marks dirty only the hits whose walk read the changed page,
    /// on the replica it changed on, and the union.
    #[test]
    fn a_change_dirties_only_the_hits_that_read_it() {
        let mut q = QueuedLookups::default();
        let k = keys(6);
        let slot = q.track(RequestId(1), &k, 6 * 16, 2);
        let r = q.record_mut(slot);
        r.local[0] = Some(Walked {
            pages: 2,
            resolved: 3,
        });
        r.local[1] = Some(Walked {
            pages: 4,
            resolved: 5,
        });
        r.union = Some(Walked {
            pages: 4,
            resolved: 5,
        });
        q.watch_through(slot, 5);
        // Page 3 on replica 0 is past what replica 0's walk read.
        q.apply(
            0,
            &ResidencyChange {
                page_index: 3,
                key: k[3],
            },
        );
        assert!(q.record(slot).local[0].is_some());
        assert!(q.record(slot).local[1].is_some());
        assert!(q.record(slot).union.is_none(), "the union read page 3");
        // Page 1 on replica 1 dirties replica 1 alone.
        q.apply(
            1,
            &ResidencyChange {
                page_index: 1,
                key: k[1],
            },
        );
        assert!(q.record(slot).local[0].is_some());
        assert!(q.record(slot).local[1].is_none());
        // A key at another index is not this record's page.
        q.apply(
            0,
            &ResidencyChange {
                page_index: 2,
                key: k[1],
            },
        );
        assert!(q.record(slot).local[0].is_some());
        assert_eq!(q.stats().invalidations, 2);
    }

    /// A randomized track, walk and untrack sequence keeps the watch table
    /// consistent at every step.
    #[test]
    fn a_randomized_sequence_keeps_the_watch_table_consistent() {
        let mut seed = 0x5EED_u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 16) % n
        };
        let mut q = QueuedLookups::default();
        for _ in 0..2_000 {
            let id = RequestId(next(8));
            match next(3) {
                0 => {
                    let n = 1 + next(6);
                    let slot = match q.slot(id) {
                        Some(slot) => slot,
                        None => q.track(id, &keys(n), 16 * 7, 1),
                    };
                    let have = q.record(slot).keys.len() as u64;
                    let resolved = u32::try_from(next(have + 1)).expect("depth");
                    q.watch_through(slot, resolved);
                }
                1 => {
                    q.untrack(id);
                }
                _ => q.clear(),
            }
            q.check_watches();
        }
    }

    /// A queue refreshed again with no mutation does no index work: every
    /// queued request's record answers from its cached hit, so the cost tracks
    /// index changes, not the queue length.
    #[test]
    fn a_queue_refreshed_again_does_no_index_work() {
        for n in [16usize, 64, 256] {
            let ts = TestSpec::new().full("a", 1).max_seq_len(16 * 16);
            let mut s = Sim::new(&ts, 256);
            run(&mut s, 1, &family_prompt(7, 6 * PAGE, 0, 6 * PAGE));
            let mut q = QueuedLookups::default();
            s.eng.watch_residency(true);
            let slots: Vec<(u32, usize)> = (1..=n)
                .map(|i| {
                    let tokens = family_prompt(7, 6 * PAGE, i as u64, 8 * PAGE);
                    let keys = s.eng.chain_keys(&tokens, &[], 8).into();
                    let id = RequestId(i as u64);
                    (q.track(id, &keys, tokens.len(), 1), i)
                })
                .collect();
            let query = |q: &mut QueuedLookups, eng: &Engine| {
                let engines = [eng];
                for &(slot, i) in &slots {
                    assert_eq!(q.local(slot, 0, &engines), 6, "prompt {i} keeps its prefix");
                }
            };
            query(&mut q, &s.eng);
            q.apply_changes(std::slice::from_mut(&mut s.eng));
            let before = work(&s.eng);
            query(&mut q, &s.eng);
            assert_eq!(
                work(&s.eng) - before,
                0,
                "{n} queued prompts refreshed without a mutation"
            );
            assert!(q.stats().hits >= n as u64, "{n} prompts served cached");
        }
    }

    /// Residency changes on keys shared by `n` records mark each of their hits
    /// dirty once, through the keys' watcher lists, not a scan of every record.
    #[test]
    fn changes_on_shared_keys_dirty_each_watcher_once() {
        for n in [16usize, 64, 256] {
            let ts = TestSpec::new().full("a", 1).max_seq_len(16 * 20);
            let mut s = Sim::new(&ts, 1024);
            run(&mut s, 1, &family_prompt(7, 6 * PAGE, 0, 6 * PAGE));
            let mut q = QueuedLookups::default();
            s.eng.watch_residency(true);
            for i in 0..n {
                let tokens = family_prompt(7, 6 * PAGE, i as u64, 8 * PAGE);
                let keys = s.eng.chain_keys(&tokens, &[], 8).into();
                let slot = q.track(RequestId(i as u64), &keys, tokens.len(), 1);
                assert_eq!(
                    q.local(slot, 0, &[&s.eng]),
                    6,
                    "record {i} keeps the prefix"
                );
            }
            // Dropping the cache detaches every shared page at once: each
            // record's hit is dirtied once, not once per page.
            s.eng.reset_prefix_cache();
            q.apply_changes(std::slice::from_mut(&mut s.eng));
            assert_eq!(
                q.stats().invalidations,
                n as u64,
                "{n} records watched the shared pages"
            );
            q.check_watches();
        }
    }
    /// A residency change visits only the watchers of its key: its cost is
    /// flat in the number of records that watch other keys.
    #[test]
    fn a_change_visits_only_its_keys_watchers() {
        for n in [16u64, 64, 256] {
            let mut q = QueuedLookups::default();
            let shared: Arc<[PageKey]> = (1..=4).map(PageKey::from).collect();
            for id in 0..3 {
                let slot = q.track(RequestId(id), &shared, 4 * 16, 1);
                q.watch_through(slot, 4);
            }
            for i in 0..n {
                let own: Arc<[PageKey]> =
                    (0..4).map(|j| PageKey::from(1_000 + 4 * i + j)).collect();
                let slot = q.track(RequestId(100 + i), &own, 4 * 16, 1);
                q.watch_through(slot, 4);
            }
            q.apply(
                0,
                &ResidencyChange {
                    page_index: 0,
                    key: shared[0],
                },
            );
            assert_eq!(q.watch_visits, 3, "{n} other records were not visited");
        }
    }

    /// A randomized two-replica workload (admissions that evict under a tight
    /// pool, peer copies, prefix-cache resets, records joining and leaving
    /// the queue): after each step's changes are applied, every record's
    /// cached local and union hit equals a fresh walk.
    #[test]
    fn cached_hits_match_a_fresh_walk_under_a_randomized_workload() {
        fn prompt(next: &mut impl FnMut(u64) -> u64) -> Vec<u32> {
            let pages = |n: u64| usize::try_from(n).expect("a few pages") * PAGE;
            let total = pages(2 + next(5));
            family_prompt(next(3), pages(1 + next(4)), next(1_000), total)
        }
        let specs = [
            ("full", TestSpec::new().full("kv", 1).full("pad", 2)),
            ("hybrid", TestSpec::new().full("kv", 1).window("w", 16, 4)),
        ];
        for (name, ts) in specs {
            let ts = ts.max_seq_len(128);
            let mut seed = 0x0DD5_EED5_u64;
            let mut next = |n: u64| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 16) % n
            };
            let mut ps = PeerSim::new(&ts, 30, 2);
            for s in &mut ps.sims {
                s.eng.watch_residency(true);
            }
            let mut q = QueuedLookups::default();
            let mut changes = Vec::new();
            let mut served = 0u64;
            for step in 0..600 {
                match next(8) {
                    0..=3 => {
                        let r = usize::from(next(2) == 1);
                        let t = prompt(&mut next);
                        served += 1;
                        let id = ReqId(served);
                        ps.admit(r, id, &t, &[], 48).expect("admit");
                        ps.apply_step(r);
                        let s = &mut ps.sims[r];
                        s.prefill(id, 48).expect("prefill");
                        s.release(id, Release::Finish).expect("release");
                        s.drop_all_leases();
                    }
                    4 | 5 => {
                        let id = RequestId(next(12));
                        if q.slot(id).is_none() {
                            let t = prompt(&mut next);
                            let keys = ps.sims[0].eng.chain_keys(&t, &[], u32::MAX).into();
                            q.track(id, &keys, t.len(), 2);
                        }
                    }
                    6 => drop(q.untrack(RequestId(next(12)))),
                    _ => {
                        ps.sims[usize::from(next(2) == 1)].eng.reset_prefix_cache();
                    }
                }
                for (r, s) in ps.sims.iter_mut().enumerate() {
                    s.eng.take_residency_changes(&mut changes);
                    for c in &changes {
                        q.apply(r, c);
                    }
                    changes.clear();
                }
                let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
                let slots: Vec<u32> = q.slots.values().copied().collect();
                for slot in slots {
                    let keys = Arc::clone(&q.record(slot).keys);
                    let len = q.record(slot).len;
                    for (r, e) in engines.iter().enumerate() {
                        assert_eq!(
                            q.local(slot, r, &engines),
                            e.resident_prefix_pages(&keys, len),
                            "{name} step {step}: replica {r}"
                        );
                    }
                    assert_eq!(
                        q.union(slot, &engines),
                        union_hit_pages(&engines, &keys, len),
                        "{name} step {step}: union"
                    );
                }
                q.check_watches();
            }
            let stats = q.stats();
            assert!(stats.hits > 0, "{name}: no hit was served cached");
            assert!(stats.invalidations > 0, "{name}: no change dirtied a hit");
        }
    }
}
