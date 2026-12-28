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
//! [`GatherStore`]: a read-only [`LeafStore`] that gathers each page from
//! several readers, each holding part of every page, as a decoder reads its
//! pipeline stages' dKV shares.

use std::sync::{Arc, Mutex, OnceLock};

use crate::{
    leaf_tier::{
        HandleState, LeafLookup, LeafPost, LeafStore, PendingLookup, PostFailure, StoreHandle,
    },
    pool::LeafId,
};

/// A read-only leaf store that gathers each page from several readers, each
/// of which holds only part of every page: a decoder's readers of its
/// pipeline stages' shares, each holding that stage's layers. A page counts as
/// held only if every reader that serves its leaf holds it, and a load lands
/// only once every reader's part landed, so a page is whole or a miss.
///
/// The readers are installed once the engine learns where the shares are,
/// and replaced as a set; until then the store holds nothing. A load keeps
/// the readers it posted through alive until its handle drops, so a set
/// replaced mid-load does not free a transfer still in flight.
///
/// Clones share the reader set and the observer: a reader installed through
/// one clone serves every other, as the engine relies on to install readers
/// into the store its tier already holds.
#[derive(Clone, Default)]
pub struct GatherStore {
    parts: Arc<Mutex<Arc<[GatherPart]>>>,
    observer: Arc<OnceLock<GatherObserver>>,
}

/// One reader of a [`GatherStore`].
#[derive(Clone)]
pub struct GatherPart {
    pub store: Arc<dyn LeafStore>,
    /// The pool leaves the reader serves, a prefix: a pipeline stage holds a
    /// prefix of the exported leaves.
    pub held_leaves: u16,
    /// The name the store's events give the reader, such as its pipeline
    /// stage.
    pub id: u16,
}

/// What a [`GatherStore`] tells its observer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherEvent {
    /// A lookup asked about `asked` pages, of which every reader serving
    /// their leaf held `held`.
    Lookup { asked: u64, held: u64 },
    /// Reader `id` gave no usable answer to a lookup, so the leaves it
    /// serves missed.
    Unanswered { id: u16 },
    /// Reader `id` posted its part of a load short or not at all.
    PostShort { id: u16 },
    /// Reader `id`'s part of a load failed.
    PartFailed { id: u16 },
    /// A gathered load of `blocks` pages ended.
    Load { outcome: GatherOutcome, blocks: u64 },
}

/// How a gathered load ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherOutcome {
    Landed,
    Failed,
    /// A part was doomed, so the load counts as failed whatever it reported.
    Doomed,
}

/// Called for each [`GatherEvent`], on the thread that caused it.
pub type GatherObserver = Arc<dyn Fn(GatherEvent) + Send + Sync>;

impl GatherPart {
    fn serves(&self, leaf: LeafId) -> bool {
        leaf.0 < self.held_leaves
    }
}

impl GatherStore {
    /// Replaces the readers with `parts`, returning the set it replaced. An
    /// empty set holds nothing.
    #[must_use]
    pub fn install(&self, parts: Vec<GatherPart>) -> Arc<[GatherPart]> {
        std::mem::replace(&mut *self.lock(), parts.into())
    }

    /// Removes every reader, so the store holds nothing, returning the set it
    /// removed for the caller to drop where stopping it may block.
    #[must_use]
    pub fn clear(&self) -> Arc<[GatherPart]> {
        self.install(Vec::new())
    }

    /// How many readers the store gathers from.
    #[must_use]
    pub fn readers(&self) -> usize {
        self.lock().len()
    }

    /// Sets the observer told of the store's events. A store keeps the first
    /// observer it is given; this returns `false` when it already had one.
    pub fn observe(&self, observer: GatherObserver) -> bool {
        self.observer.set(observer).is_ok()
    }

    fn tell(&self, event: GatherEvent) {
        tell(self.observer.get(), event);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Arc<[GatherPart]>> {
        self.parts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn parts(&self) -> Arc<[GatherPart]> {
        Arc::clone(&self.lock())
    }
}

impl LeafStore for GatherStore {
    /// Asks each reader about the leaves it serves, one round per reader. A
    /// reader is never handed the engine's hint, which names peers of the
    /// engine's own share rather than of the reader's.
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        let mut lookup = GatherLookup::new(&self.parts(), asks, self.observer.get().cloned());
        let rounds = std::mem::take(&mut lookup.rounds);
        for (part, mine) in rounds {
            let reads: Vec<LeafLookup<'_>> = mine.iter().map(|&k| asks[k]).collect();
            let found = part.store.lookup_leaves(replica, &reads, None);
            lookup.and(part.id, &mine, found);
        }
        lookup.finish()
    }

    /// Starts every reader's lookup together, each on its own store's
    /// runtime, and joins their answers when the tier reads them.
    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Box<dyn PendingLookup> {
        let mut lookup = GatherLookup::new(&self.parts(), asks, self.observer.get().cloned());
        let rounds = std::mem::take(&mut lookup.rounds);
        let mut pending = Vec::with_capacity(rounds.len());
        let mut stores = Vec::with_capacity(rounds.len());
        for (part, mine) in rounds {
            let reads: Vec<LeafLookup<'_>> = mine.iter().map(|&k| asks[k]).collect();
            pending.push((
                part.store.prefetch_leaves(replica, &reads, None),
                mine,
                part.id,
            ));
            stores.push(part.store);
        }
        Box::new(PendingGather {
            pending,
            lookup,
            _stores: stores,
        })
    }

    /// Posts each reader its leaves' loads, one round per reader. A load
    /// posted short by any reader keeps only the run every reader posted.
    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        self.gather_posts(loads, |store, loads| {
            store.post_load_leaves(replica, loads, None)
        })
    }

    fn post_save(
        &self,
        _replica: u32,
        _leaf: LeafId,
        _hashes: &[u64],
        _src: &[u32],
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        Err(PostFailure {
            reason: "a gathered store writes nothing".to_owned(),
            posted: 0,
            in_flight: None,
        })
    }
}

type Posts = Vec<Result<Box<dyn StoreHandle>, PostFailure>>;

/// `load` cut to its first `cap` blocks, when a cap is set.
fn capped_post(load: LeafPost<'_>, cap: Option<usize>) -> LeafPost<'_> {
    let Some(cap) = cap.filter(|&cap| cap < load.hashes.len()) else {
        return load;
    };
    LeafPost {
        leaf: load.leaf,
        hashes: &load.hashes[..cap],
        page_indices: load.page_indices.get(..cap).unwrap_or(load.page_indices),
        dst: &load.dst[..cap],
    }
}

fn tell(observer: Option<&GatherObserver>, event: GatherEvent) {
    if let Some(observer) = observer {
        observer(event);
    }
}

/// One [`GatherStore`] lookup: which asks each reader answers, and the
/// answers combined so far.
struct GatherLookup {
    /// Each reader serving any ask, with the asks it serves.
    rounds: Vec<(GatherPart, Vec<usize>)>,
    /// `Some(all true)` for an ask some reader serves, cleared page by page as the
    /// readers answer; `None` for one no reader serves or one a reader did
    /// not answer.
    answers: Vec<Option<Vec<bool>>>,
    /// Pages of the asks some reader serves.
    asked: u64,
    observer: Option<GatherObserver>,
}

impl GatherLookup {
    fn new(
        parts: &[GatherPart],
        asks: &[LeafLookup<'_>],
        observer: Option<GatherObserver>,
    ) -> Self {
        let answers: Vec<Option<Vec<bool>>> = (asks.iter())
            .map(|ask| {
                (parts.iter().any(|part| part.serves(ask.leaf)))
                    .then(|| vec![true; ask.hashes.len()])
            })
            .collect();
        let asked = (asks.iter().zip(&answers))
            .filter(|(_, answer)| answer.is_some())
            .map(|(ask, _)| ask.hashes.len() as u64)
            .sum();
        let rounds = (parts.iter())
            .map(|part| {
                let mine: Vec<usize> = (0..asks.len())
                    .filter(|&k| part.serves(asks[k].leaf))
                    .collect();
                (part.clone(), mine)
            })
            .filter(|(_, mine)| !mine.is_empty())
            .collect();
        Self {
            rounds,
            answers,
            asked,
            observer,
        }
    }

    /// Joins reader `id`'s answers `found` to the asks `mine` into the
    /// lookup. An answer missing, unknown or of the wrong length leaves its
    /// ask unknown: a reader that did not say it holds a page cannot be
    /// taken to.
    fn and(&mut self, id: u16, mine: &[usize], found: Vec<Option<Vec<bool>>>) {
        let mut found = found.into_iter();
        let mut unanswered = false;
        for &k in mine {
            match (found.next().flatten(), self.answers[k].as_mut()) {
                (Some(found), Some(held)) if found.len() == held.len() => {
                    for (held, found) in held.iter_mut().zip(found) {
                        *held &= found;
                    }
                }
                (_, None) => {}
                _ => {
                    self.answers[k] = None;
                    unanswered = true;
                }
            }
        }
        if unanswered {
            tell(self.observer.as_ref(), GatherEvent::Unanswered { id });
        }
    }

    /// The answers, once every reader's are in.
    fn finish(self) -> Vec<Option<Vec<bool>>> {
        if self.asked > 0 && self.observer.is_some() {
            let held = (self.answers.iter().flatten())
                .map(|held| held.iter().filter(|&&held| held).count() as u64)
                .sum();
            tell(
                self.observer.as_ref(),
                GatherEvent::Lookup {
                    asked: self.asked,
                    held,
                },
            );
        }
        self.answers
    }
}

/// A [`GatherStore`] lookup started by
/// [`prefetch_leaves`](LeafStore::prefetch_leaves): every reader's, in
/// flight together.
struct PendingGather {
    /// Each reader's lookup, with the asks it serves and its id.
    pending: Vec<(Box<dyn PendingLookup>, Vec<usize>, u16)>,
    lookup: GatherLookup,
    /// The readers asked, kept until their lookups drop (fields drop in
    /// declaration order), so a set replaced meanwhile is not freed here.
    _stores: Vec<Arc<dyn LeafStore>>,
}

impl PendingLookup for PendingGather {
    fn ready(&self) -> bool {
        self.pending.iter().all(|(pending, ..)| pending.ready())
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        let Self {
            pending,
            mut lookup,
            _stores,
        } = *self;
        for (pending, mine, id) in pending {
            lookup.and(id, &mine, pending.wait());
        }
        lookup.finish()
    }

    fn abort(&self) {
        for (pending, ..) in &self.pending {
            pending.abort();
        }
    }
}

impl GatherStore {
    /// `loads` posted through `post` to each reader serving their leaves,
    /// gathered per load.
    fn gather_posts(
        &self,
        loads: &[LeafPost<'_>],
        post: impl Fn(&dyn LeafStore, &[LeafPost<'_>]) -> Posts,
    ) -> Posts {
        let parts = self.parts();
        let observer = self.observer.get().cloned();
        let mut gathered: Vec<Gathered> = (loads.iter())
            .map(|load| Gathered::new(load.hashes.len(), observer.clone()))
            .collect();
        let mut short: Vec<Option<String>> = vec![None; loads.len()];
        for part in parts.iter() {
            // A load an earlier reader posted short keeps only the run every
            // reader posted, so a later reader is asked for that run alone,
            // and for nothing once the run is empty.
            let mine: Vec<usize> = (0..loads.len())
                .filter(|&k| part.serves(loads[k].leaf) && gathered[k].cap != Some(0))
                .collect();
            if mine.is_empty() {
                continue;
            }
            let reads: Vec<LeafPost<'_>> = (mine.iter())
                .map(|&k| capped_post(loads[k], gathered[k].cap))
                .collect();
            let mut posts = post(&*part.store, &reads).into_iter();
            for &k in &mine {
                gathered[k].stores.push(Arc::clone(&part.store));
                // A reader that gave no result for a load posted none of it.
                let post = posts.next().unwrap_or_else(|| {
                    Err(PostFailure {
                        reason: "a gathered reader gave no result for this load".to_owned(),
                        posted: 0,
                        in_flight: None,
                    })
                });
                match post {
                    Ok(handle) => gathered[k].push(handle, part.id),
                    Err(failure) => {
                        self.tell(GatherEvent::PostShort { id: part.id });
                        // The run this reader posted caps the load's, whether
                        // or not a handle survives to say so.
                        gathered[k].cap_at(failure.posted);
                        if let Some(handle) = failure.in_flight {
                            gathered[k].push(handle, part.id);
                        }
                        short[k].get_or_insert(failure.reason);
                    }
                }
            }
        }
        (gathered.into_iter().zip(short))
            .map(|(mut gathered, short)| match short {
                None if gathered.stores.is_empty() => Err(PostFailure {
                    reason: "no gathered reader serves this leaf".to_owned(),
                    posted: 0,
                    in_flight: None,
                }),
                None => Ok(Box::new(gathered) as Box<dyn StoreHandle>),
                Some(reason) => {
                    let posted = gathered.cap.unwrap_or(gathered.blocks);
                    let in_flight = if gathered.handles.is_empty() {
                        // Never polled: it ends here.
                        gathered.tell_end(HandleState::Failed);
                        None
                    } else {
                        Some(Box::new(gathered) as Box<dyn StoreHandle>)
                    };
                    Err(PostFailure {
                        reason,
                        posted,
                        in_flight,
                    })
                }
            })
            .collect()
    }
}

/// The handles of one load gathered from several readers, terminal once all
/// are and landed only if all landed.
struct Gathered {
    handles: Vec<(Box<dyn StoreHandle>, HandleState)>,
    /// The reader each handle was posted through, by id.
    ids: Vec<u16>,
    /// Blocks the load asked for.
    blocks: usize,
    /// The shortest run a reader posted when it failed to post the whole
    /// load, its handle or not: no block past it holds that reader's part.
    cap: Option<usize>,
    /// The readers posted through, kept until the handles drop (fields drop
    /// in declaration order).
    stores: Vec<Arc<dyn LeafStore>>,
    observer: Option<GatherObserver>,
    doomed: bool,
    /// Set once the observer was told how the load ended.
    told: bool,
}

impl Gathered {
    fn new(blocks: usize, observer: Option<GatherObserver>) -> Self {
        Self {
            handles: Vec::new(),
            ids: Vec::new(),
            blocks,
            cap: None,
            stores: Vec::new(),
            observer,
            doomed: false,
            told: false,
        }
    }

    fn push(&mut self, handle: Box<dyn StoreHandle>, id: u16) {
        self.handles.push((handle, HandleState::Pending));
        self.ids.push(id);
    }

    fn cap_at(&mut self, posted: usize) {
        self.cap = Some(self.cap.map_or(posted, |cap| cap.min(posted)));
    }

    fn capped(&self, run: usize) -> usize {
        self.cap.map_or(run, |cap| cap.min(run)).min(self.blocks)
    }

    /// Tells the observer how the load ended, once. A load that landed no
    /// block every reader posted counts as failed.
    fn tell_end(&mut self, state: HandleState) {
        if self.told || self.observer.is_none() {
            return;
        }
        let (outcome, blocks) = match state {
            HandleState::Landed if !self.doomed => {
                let run = self.posted().unwrap_or(self.blocks);
                if run == 0 {
                    (GatherOutcome::Failed, self.blocks)
                } else {
                    (GatherOutcome::Landed, run)
                }
            }
            HandleState::Landed | HandleState::Failed if self.doomed => {
                (GatherOutcome::Doomed, self.blocks)
            }
            HandleState::Failed => (GatherOutcome::Failed, self.blocks),
            HandleState::Pending | HandleState::Doomed | HandleState::Landed => return,
        };
        self.told = true;
        tell(
            self.observer.as_ref(),
            GatherEvent::Load {
                outcome,
                blocks: blocks as u64,
            },
        );
    }
}

impl StoreHandle for Gathered {
    fn poll(&mut self) -> HandleState {
        let terminal = |state| matches!(state, HandleState::Landed | HandleState::Failed);
        let mut failed = Vec::new();
        for ((handle, state), &id) in self.handles.iter_mut().zip(&self.ids) {
            if !terminal(*state) {
                *state = handle.poll();
                if *state == HandleState::Failed {
                    failed.push(id);
                }
            }
        }
        for id in failed {
            tell(self.observer.as_ref(), GatherEvent::PartFailed { id });
        }
        let states = || self.handles.iter().map(|(_, state)| *state);
        let state = if states().any(|state| state == HandleState::Doomed) {
            HandleState::Doomed
        } else if states().all(terminal) {
            if states().all(|state| state == HandleState::Landed) {
                HandleState::Landed
            } else {
                HandleState::Failed
            }
        } else {
            HandleState::Pending
        };
        self.doomed |= state == HandleState::Doomed;
        self.tell_end(state);
        state
    }

    /// The shortest reader's run, its handle's or the one it posted when its
    /// post failed: a block past it is missing a part.
    fn posted(&self) -> Option<usize> {
        let run = (self.handles.iter())
            .filter_map(|(handle, _)| handle.posted())
            .min();
        match (run, self.cap) {
            (None, None) => None,
            (run, _) => Some(self.capped(run.unwrap_or(self.blocks))),
        }
    }

    /// The run every reader landed, no longer than any reader posted.
    fn landed_before_failure(&self) -> usize {
        let run = (self.handles.iter())
            .map(|(handle, state)| match state {
                HandleState::Landed => handle.posted().unwrap_or(self.blocks),
                _ => handle.landed_before_failure(),
            })
            .min()
            .unwrap_or(0);
        self.capped(run)
    }

    // A gathered page is the stages' KV, which the engine reloads from them
    // again rather than writing it back to its own share, so it names no
    // remote page and keeps the default `remote`.
}

#[cfg(test)]
mod gather_tests {
    use std::{
        collections::HashSet,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::leaf_tier::ChainedStore;

    /// A reader holding `held` blocks of every leaf it is asked about, whose
    /// loads end in `ends` (a post short by `short` blocks fails with that
    /// many posted and the rest in flight).
    #[allow(clippy::struct_excessive_bools)] // independent fault switches
    struct Part {
        held: HashSet<u64>,
        ends: HandleState,
        short: Option<usize>,
        unknown: bool,
        /// Refuses every load: posts none of it and keeps no handle.
        refuse: bool,
        /// Its loads report `Doomed` on their first poll.
        doomed_first: bool,
        /// What its failed loads report landed anyway.
        landed_before_failure: usize,
        /// Answers and posts only the first ask or load of a round.
        one_per_round: bool,
        asked: Mutex<Vec<LeafId>>,
        asked_hashes: Mutex<Vec<u64>>,
        /// How many blocks each load it was posted asked for.
        posted: Mutex<Vec<usize>>,
        lookups: AtomicUsize,
        prefetches: AtomicUsize,
        /// Prefetched lookups given up on.
        aborts: Arc<AtomicUsize>,
    }

    impl Part {
        fn holding(held: &[u64]) -> Self {
            Self {
                held: held.iter().copied().collect(),
                ends: HandleState::Landed,
                short: None,
                unknown: false,
                refuse: false,
                doomed_first: false,
                landed_before_failure: 0,
                one_per_round: false,
                asked: Mutex::new(Vec::new()),
                asked_hashes: Mutex::new(Vec::new()),
                posted: Mutex::new(Vec::new()),
                lookups: AtomicUsize::new(0),
                prefetches: AtomicUsize::new(0),
                aborts: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn answer(&self, hashes: &[u64]) -> Option<Vec<bool>> {
            (!self.unknown).then(|| hashes.iter().map(|h| self.held.contains(h)).collect())
        }

        fn ends(&self, posted: Option<usize>) -> Box<dyn StoreHandle> {
            Box::new(Ends {
                doomed: self.doomed_first,
                state: self.ends,
                posted,
                landed_before_failure: self.landed_before_failure,
            })
        }
    }

    /// A [`Part`]'s prefetched lookup, answered at once, counting aborts.
    struct PartLookup {
        answers: Vec<Option<Vec<bool>>>,
        aborts: Arc<AtomicUsize>,
    }

    impl PendingLookup for PartLookup {
        fn ready(&self) -> bool {
            true
        }
        fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
            self.answers
        }
        fn abort(&self) {
            self.aborts.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct Ends {
        doomed: bool,
        state: HandleState,
        posted: Option<usize>,
        landed_before_failure: usize,
    }

    impl StoreHandle for Ends {
        fn poll(&mut self) -> HandleState {
            if std::mem::take(&mut self.doomed) {
                return HandleState::Doomed;
            }
            self.state
        }
        fn posted(&self) -> Option<usize> {
            self.posted
        }
        fn landed_before_failure(&self) -> usize {
            self.landed_before_failure
        }
    }

    impl Part {
        fn lookup(&self, _: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            self.asked.lock().unwrap().push(leaf);
            self.asked_hashes.lock().unwrap().extend_from_slice(hashes);
            self.answer(hashes)
        }
        fn post_load(
            &self,
            _: u32,
            _: LeafId,
            hashes: &[u64],
            _: &[u32],
        ) -> Result<Box<dyn StoreHandle>, PostFailure> {
            self.posted.lock().unwrap().push(hashes.len());
            if self.refuse {
                return Err(PostFailure {
                    reason: "no such replica".to_owned(),
                    posted: 0,
                    in_flight: None,
                });
            }
            match self.short {
                Some(posted) => Err(PostFailure {
                    reason: "short".to_owned(),
                    posted,
                    in_flight: Some(self.ends(Some(posted))),
                }),
                None => Ok(self.ends(None)),
            }
        }
    }

    impl LeafStore for Part {
        fn lookup_leaves(
            &self,
            replica: u32,
            asks: &[LeafLookup<'_>],
            _: Option<&[u8]>,
        ) -> Vec<Option<Vec<bool>>> {
            let n = if self.one_per_round { 1 } else { asks.len() };
            (asks.iter().take(n))
                .map(|ask| self.lookup(replica, ask.leaf, ask.hashes))
                .collect()
        }
        /// Records the round without asking [`lookup`](Self::lookup), as a
        /// store with a runtime of its own would start it there.
        fn prefetch_leaves(
            &self,
            _: u32,
            asks: &[LeafLookup<'_>],
            _: Option<&[u8]>,
        ) -> Box<dyn PendingLookup> {
            self.prefetches.fetch_add(1, Ordering::Relaxed);
            for ask in asks {
                self.asked_hashes
                    .lock()
                    .unwrap()
                    .extend_from_slice(ask.hashes);
            }
            Box::new(PartLookup {
                answers: asks.iter().map(|ask| self.answer(ask.hashes)).collect(),
                aborts: Arc::clone(&self.aborts),
            })
        }
        fn post_load_leaves(
            &self,
            replica: u32,
            loads: &[LeafPost<'_>],
            _: Option<&[u8]>,
        ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
            let n = if self.one_per_round { 1 } else { loads.len() };
            (loads.iter().take(n))
                .map(|load| self.post_load(replica, load.leaf, load.hashes, load.dst))
                .collect()
        }
        fn post_save(
            &self,
            _: u32,
            _: LeafId,
            _: &[u64],
            _: &[u32],
            _: &[u64],
        ) -> Result<Box<dyn StoreHandle>, PostFailure> {
            unreachable!("a gathered store never saves")
        }
    }

    /// One leaf's lookup and load, as the tests ask them.
    impl GatherStore {
        fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
            let ask = LeafLookup {
                leaf,
                hashes,
                page_indices: &[],
            };
            self.lookup_leaves(replica, &[ask], None).pop().flatten()
        }

        fn post_load(
            &self,
            replica: u32,
            leaf: LeafId,
            hashes: &[u64],
            dst: &[u32],
        ) -> Result<Box<dyn StoreHandle>, PostFailure> {
            let load = LeafPost {
                leaf,
                hashes,
                page_indices: &[],
                dst,
            };
            (self.post_load_leaves(replica, &[load], None).pop()).expect("one result per load")
        }
    }

    fn gather(parts: Vec<(Part, u16)>) -> (GatherStore, Vec<Arc<Part>>) {
        let store = GatherStore::default();
        let arcs: Vec<(Arc<Part>, u16)> =
            parts.into_iter().map(|(p, n)| (Arc::new(p), n)).collect();
        drop(
            store.install(
                (arcs.iter())
                    .enumerate()
                    .map(|(id, (part, held_leaves))| GatherPart {
                        store: Arc::clone(part) as Arc<dyn LeafStore>,
                        held_leaves: *held_leaves,
                        id: u16::try_from(id).expect("a few test readers"),
                    })
                    .collect(),
            ),
        );
        (store, arcs.into_iter().map(|(p, _)| p).collect())
    }

    #[test]
    fn holds_nothing_until_readers_are_installed() {
        let store = GatherStore::default();
        assert_eq!(store.lookup(0, LeafId(0), &[1, 2]), None);
        assert!(store.post_load(0, LeafId(0), &[1], &[0]).is_err());
        assert!(store.post_save(0, LeafId(0), &[1], &[0], &[1]).is_err());
    }

    #[test]
    fn a_page_is_held_only_where_every_reader_of_its_leaf_holds_it() {
        let (store, _) = gather(vec![
            (Part::holding(&[1, 2, 4]), 2),
            (Part::holding(&[1, 3, 4]), 2),
        ]);
        assert_eq!(
            store.lookup(0, LeafId(0), &[1, 2, 3, 4]),
            Some(vec![true, false, false, true])
        );
        assert_eq!(
            store.lookup(0, LeafId(2), &[1]),
            None,
            "no reader serves leaf 2"
        );
    }

    #[test]
    fn a_reader_is_asked_only_about_the_leaves_it_serves() {
        let (store, parts) = gather(vec![(Part::holding(&[1]), 2), (Part::holding(&[]), 1)]);
        assert_eq!(store.lookup(0, LeafId(1), &[1]), Some(vec![true]));
        assert!(parts[1].asked.lock().unwrap().is_empty());
    }

    #[test]
    fn a_reader_that_cannot_answer_makes_the_leaf_unknown() {
        let mut unknown = Part::holding(&[1]);
        unknown.unknown = true;
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (unknown, 1)]);
        assert_eq!(store.lookup(0, LeafId(0), &[1]), None);
    }

    #[test]
    fn a_load_lands_only_once_every_part_landed() {
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (Part::holding(&[1]), 1)]);
        let mut handle = store.post_load(0, LeafId(0), &[1, 2], &[5, 6]).unwrap();
        assert_eq!(handle.poll(), HandleState::Landed);
        assert_eq!(handle.posted(), None);
        assert!(handle.remote().is_empty());

        let mut failing = Part::holding(&[1]);
        failing.ends = HandleState::Failed;
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (failing, 1)]);
        let mut handle = store.post_load(0, LeafId(0), &[1, 2], &[5, 6]).unwrap();
        assert_eq!(handle.poll(), HandleState::Failed);
        assert_eq!(handle.landed_before_failure(), 0);
    }

    #[test]
    fn a_short_part_keeps_only_the_run_every_part_posted() {
        let mut short = Part::holding(&[1]);
        short.short = Some(1);
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (short, 1)]);
        let failure = store
            .post_load(0, LeafId(0), &[1, 2, 3], &[5, 6, 7])
            .err()
            .expect("one part posted short");
        assert_eq!(failure.posted, 1);
        let mut in_flight = failure.in_flight.expect("both parts are tracked");
        assert_eq!(in_flight.poll(), HandleState::Landed);
        assert_eq!(in_flight.posted(), Some(1));
    }

    /// A reader after one that posted a load short is posted only the run
    /// the load can still keep, and nothing once that run is empty.
    #[test]
    fn a_later_part_is_posted_only_the_run_an_earlier_one_kept() {
        let mut short = Part::holding(&[1]);
        short.short = Some(1);
        let (store, parts) = gather(vec![(short, 1), (Part::holding(&[1]), 1)]);
        let failure = store
            .post_load(0, LeafId(0), &[1, 2, 3], &[5, 6, 7])
            .err()
            .expect("one part posted short");
        assert_eq!(failure.posted, 1);
        assert_eq!(*parts[0].posted.lock().unwrap(), [3]);
        assert_eq!(*parts[1].posted.lock().unwrap(), [1]);

        let mut refusing = Part::holding(&[1]);
        refusing.refuse = true;
        let (store, parts) = gather(vec![(refusing, 1), (Part::holding(&[1]), 1)]);
        let failure = store
            .post_load(0, LeafId(0), &[1, 2], &[5, 6])
            .err()
            .expect("the first part refused");
        assert_eq!(failure.posted, 0);
        assert!(parts[1].posted.lock().unwrap().is_empty());
    }

    #[test]
    fn each_leaf_gathers_from_the_readers_that_serve_it() {
        let (store, _) = gather(vec![(Part::holding(&[1]), 2), (Part::holding(&[1]), 1)]);
        let load = |leaf| LeafPost {
            leaf: LeafId(leaf),
            hashes: &[1, 2],
            page_indices: &[0, 1],
            dst: &[5, 6],
        };
        let posts = store.post_load_leaves(0, &[load(0), load(1), load(2)], None);
        let readers: Vec<usize> = (posts.iter())
            .map(|post| post.as_ref().map_or(0, |_| 1))
            .collect();
        assert_eq!(readers, vec![1, 1, 0], "no reader serves leaf 2");
        for mut post in posts.into_iter().flatten() {
            assert_eq!(post.poll(), HandleState::Landed);
        }
    }

    #[test]
    fn a_replaced_set_serves_the_next_lookup() {
        let (store, _) = gather(vec![(Part::holding(&[1]), 1)]);
        assert_eq!(store.readers(), 1);
        assert_eq!(store.clear().len(), 1, "the removed set");
        assert_eq!(store.readers(), 0);
        assert_eq!(store.lookup(0, LeafId(0), &[1]), None);
    }

    fn observed(store: &GatherStore) -> Arc<Mutex<Vec<GatherEvent>>> {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        assert!(store.observe(Arc::new(move |event| sink.lock().unwrap().push(event))));
        assert!(!store.observe(Arc::new(|_| {})), "the first observer stays");
        events
    }

    #[test]
    fn the_observer_hears_each_lookup_and_the_reader_that_could_not_answer() {
        let mut unknown = Part::holding(&[]);
        unknown.unknown = true;
        let (store, _) = gather(vec![(Part::holding(&[1, 2]), 2), (unknown, 1)]);
        let events = observed(&store);
        let ask = |leaf, hashes| LeafLookup {
            leaf: LeafId(leaf),
            hashes,
            page_indices: &[],
        };
        let answers = store.lookup_leaves(0, &[ask(0, &[1, 2]), ask(1, &[1, 2, 3])], None);
        assert_eq!(answers, vec![None, Some(vec![true, true, false])]);
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                GatherEvent::Unanswered { id: 1 },
                GatherEvent::Lookup { asked: 5, held: 2 },
            ]
        );
    }

    #[test]
    fn the_observer_hears_how_each_load_ended_once() {
        let mut failing = Part::holding(&[1]);
        failing.ends = HandleState::Failed;
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (failing, 1)]);
        let events = observed(&store);
        let mut handle = store.post_load(0, LeafId(0), &[1, 2], &[5, 6]).unwrap();
        assert_eq!(handle.poll(), HandleState::Failed);
        assert_eq!(handle.poll(), HandleState::Failed);
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                GatherEvent::PartFailed { id: 1 },
                GatherEvent::Load {
                    outcome: GatherOutcome::Failed,
                    blocks: 2,
                },
            ]
        );

        let mut short = Part::holding(&[1]);
        short.short = Some(1);
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (short, 1)]);
        let events = observed(&store);
        let failure = store
            .post_load(0, LeafId(0), &[1, 2, 3], &[5, 6, 7])
            .err()
            .expect("one part posted short");
        let mut in_flight = failure.in_flight.expect("both parts are tracked");
        assert_eq!(in_flight.poll(), HandleState::Landed);
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                GatherEvent::PostShort { id: 1 },
                GatherEvent::Load {
                    outcome: GatherOutcome::Landed,
                    blocks: 1,
                },
            ]
        );
    }

    #[test]
    fn a_load_keeps_its_readers_alive_past_a_replaced_set() {
        let (store, parts) = gather(vec![(Part::holding(&[1]), 1)]);
        let handle = store.post_load(0, LeafId(0), &[1], &[5]).unwrap();
        drop(store.clear());
        assert_eq!(Arc::strong_count(&parts[0]), 2, "the load holds the reader");
        drop(handle);
        assert_eq!(Arc::strong_count(&parts[0]), 1, "released with the load");
    }

    #[test]
    fn a_doomed_part_dooms_the_load_and_counts_as_doomed() {
        let mut doomed = Part::holding(&[1]);
        doomed.doomed_first = true;
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (doomed, 1)]);
        let events = observed(&store);
        let mut handle = store.post_load(0, LeafId(0), &[1, 2], &[5, 6]).unwrap();
        assert_eq!(handle.poll(), HandleState::Doomed);
        assert_eq!(handle.poll(), HandleState::Landed);
        assert_eq!(
            *events.lock().unwrap(),
            vec![GatherEvent::Load {
                outcome: GatherOutcome::Doomed,
                blocks: 2,
            }]
        );
    }

    #[test]
    fn a_refused_part_keeps_nothing_and_counts_no_landed_pages() {
        let mut refusing = Part::holding(&[1]);
        refusing.refuse = true;
        let (store, _) = gather(vec![(Part::holding(&[1]), 1), (refusing, 1)]);
        let events = observed(&store);
        let failure = store
            .post_load(0, LeafId(0), &[1, 2], &[5, 6])
            .err()
            .expect("a part refused");
        assert_eq!(failure.posted, 0);
        let mut in_flight = failure.in_flight.expect("the posted part is tracked");
        assert_eq!(in_flight.poll(), HandleState::Landed);
        assert_eq!(
            in_flight.posted(),
            Some(0),
            "no block holds the refused part"
        );
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                GatherEvent::PostShort { id: 1 },
                GatherEvent::Load {
                    outcome: GatherOutcome::Failed,
                    blocks: 2,
                },
            ]
        );

        let mut refusing = Part::holding(&[1]);
        refusing.refuse = true;
        let (store, _) = gather(vec![(refusing, 1)]);
        let events = observed(&store);
        let failure = store.post_load(0, LeafId(0), &[1], &[5]).err().unwrap();
        assert!(failure.in_flight.is_none());
        assert_eq!(
            events.lock().unwrap().last(),
            Some(&GatherEvent::Load {
                outcome: GatherOutcome::Failed,
                blocks: 1,
            }),
            "a load with no handle left ends at once"
        );
    }

    #[test]
    fn a_failed_part_landing_a_run_keeps_no_block_another_part_refused() {
        let mut refusing = Part::holding(&[1]);
        refusing.refuse = true;
        let mut failing = Part::holding(&[1]);
        failing.ends = HandleState::Failed;
        failing.landed_before_failure = 2;
        // The failing part posts first: a part after the refusing one is
        // posted nothing.
        let (store, _) = gather(vec![(failing, 1), (refusing, 1)]);
        let failure = store
            .post_load(0, LeafId(0), &[1, 2], &[5, 6])
            .err()
            .unwrap();
        let mut in_flight = failure.in_flight.expect("the failing part is tracked");
        assert_eq!(in_flight.poll(), HandleState::Failed);
        assert_eq!(in_flight.landed_before_failure(), 0);

        let mut short = Part::holding(&[1]);
        short.short = Some(1);
        short.ends = HandleState::Failed;
        short.landed_before_failure = 1;
        let mut failing = Part::holding(&[1]);
        failing.ends = HandleState::Failed;
        failing.landed_before_failure = 3;
        let (store, _) = gather(vec![(short, 1), (failing, 1)]);
        let failure = store
            .post_load(0, LeafId(0), &[1, 2, 3], &[5, 6, 7])
            .err()
            .unwrap();
        let mut in_flight = failure.in_flight.unwrap();
        assert_eq!(in_flight.poll(), HandleState::Failed);
        assert_eq!(in_flight.landed_before_failure(), 1, "the shortest run");
    }

    #[test]
    fn a_reader_short_of_answers_leaves_the_rest_unknown() {
        let mut terse = Part::holding(&[1]);
        terse.one_per_round = true;
        let (store, _) = gather(vec![(Part::holding(&[1]), 2), (terse, 2)]);
        let ask = |leaf| LeafLookup {
            leaf: LeafId(leaf),
            hashes: &[1],
            page_indices: &[],
        };
        assert_eq!(
            store.lookup_leaves(0, &[ask(0), ask(1)], None),
            vec![Some(vec![true]), None]
        );
    }

    #[test]
    fn a_reader_short_of_posts_leaves_the_rest_unposted() {
        let mut terse = Part::holding(&[1]);
        terse.one_per_round = true;
        let (store, _) = gather(vec![(Part::holding(&[1]), 2), (terse, 2)]);
        let load = |leaf| LeafPost {
            leaf: LeafId(leaf),
            hashes: &[1, 2],
            page_indices: &[0, 1],
            dst: &[5, 6],
        };
        let posts = store.post_load_leaves(0, &[load(0), load(1)], None);
        assert!(posts[0].is_ok());
        let failure = posts.into_iter().nth(1).unwrap().err().expect("no post");
        assert_eq!(failure.posted, 0);
        let mut in_flight = failure.in_flight.expect("the other part is tracked");
        assert_eq!(in_flight.poll(), HandleState::Landed);
        assert_eq!(in_flight.posted(), Some(0));
    }

    #[test]
    fn a_prefetch_starts_every_reader_without_asking_inline() {
        let (store, parts) = gather(vec![(Part::holding(&[1, 2]), 1), (Part::holding(&[1]), 1)]);
        let asks = [LeafLookup {
            leaf: LeafId(0),
            hashes: &[1, 2],
            page_indices: &[],
        }];
        let pending = store.prefetch_leaves(0, &asks, None);
        for part in &parts {
            assert_eq!(part.prefetches.load(Ordering::Relaxed), 1);
            assert_eq!(part.lookups.load(Ordering::Relaxed), 0);
        }
        assert!(pending.ready());
        assert_eq!(pending.wait(), vec![Some(vec![true, false])]);
    }

    /// A gather prefetch given up on aborts every reader's lookup, so a
    /// request cancelled before admission leaves no stage's task behind.
    #[test]
    fn an_aborted_gather_prefetch_aborts_every_readers_lookup() {
        let (store, parts) = gather(vec![(Part::holding(&[1, 2]), 1), (Part::holding(&[1]), 1)]);
        let asks = [LeafLookup {
            leaf: LeafId(0),
            hashes: &[1, 2],
            page_indices: &[],
        }];
        store.prefetch_leaves(0, &asks, None).abort();
        for part in &parts {
            assert_eq!(part.aborts.load(Ordering::Relaxed), 1);
        }
    }

    /// A chained gather given up on once its own store answered aborts the
    /// stages' lookups of what it missed.
    #[test]
    fn an_aborted_chained_gather_prefetch_aborts_the_stages_lookups() {
        let (store, own, parts) = chained(&[1], vec![Part::holding(&[2]), Part::holding(&[2])]);
        let asks = [LeafLookup {
            leaf: LeafId(0),
            hashes: &[1, 2],
            page_indices: &[],
        }];
        let pending = store.prefetch_leaves(0, &asks, None);
        let _ = pending.ready();
        pending.abort();
        assert_eq!(own.aborts.load(Ordering::Relaxed), 0, "its answer was in");
        for part in &parts {
            assert_eq!(part.aborts.load(Ordering::Relaxed), 1);
        }
    }

    /// A chained gather, its own store and its stages' readers.
    type Chained = (
        ChainedStore<Arc<Part>, GatherStore>,
        Arc<Part>,
        Vec<Arc<Part>>,
    );

    /// The engine's own store before readers of two stages' shares.
    fn chained(own: &[u64], stages: Vec<Part>) -> Chained {
        let own = Arc::new(Part::holding(own));
        let (gather, parts) = gather(stages.into_iter().map(|part| (part, 1)).collect());
        (ChainedStore::new(Arc::clone(&own), gather), own, parts)
    }

    impl LeafStore for Arc<Part> {
        fn lookup_leaves(
            &self,
            replica: u32,
            asks: &[LeafLookup<'_>],
            hint: Option<&[u8]>,
        ) -> Vec<Option<Vec<bool>>> {
            (**self).lookup_leaves(replica, asks, hint)
        }
        fn prefetch_leaves(
            &self,
            replica: u32,
            asks: &[LeafLookup<'_>],
            hint: Option<&[u8]>,
        ) -> Box<dyn PendingLookup> {
            (**self).prefetch_leaves(replica, asks, hint)
        }
        fn post_load_leaves(
            &self,
            replica: u32,
            loads: &[LeafPost<'_>],
            hint: Option<&[u8]>,
        ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
            (**self).post_load_leaves(replica, loads, hint)
        }
        fn post_save(
            &self,
            _: u32,
            _: LeafId,
            _: &[u64],
            _: &[u32],
            _: &[u64],
        ) -> Result<Box<dyn StoreHandle>, PostFailure> {
            unreachable!("no test saves")
        }
    }

    #[test]
    fn a_chained_gather_asks_the_stages_only_what_its_own_store_missed() {
        let (store, _, parts) = chained(&[1], vec![Part::holding(&[2, 3]), Part::holding(&[2])]);
        assert_eq!(
            store.lookup(0, LeafId(0), &[1, 2, 3]),
            Some(vec![true, true, false]),
            "own, then every stage, then a stage short"
        );
        for part in &parts {
            assert_eq!(*part.asked_hashes.lock().unwrap(), vec![2, 3]);
        }
    }

    #[test]
    fn a_chained_gather_loads_its_own_run_and_gathers_the_rest() {
        let (store, _, _) = chained(&[1], vec![Part::holding(&[2]), Part::holding(&[2])]);
        assert_eq!(store.lookup(0, LeafId(0), &[1, 2]), Some(vec![true, true]));
        let mut handle = store.post_load(0, LeafId(0), &[1, 2], &[5, 6]).unwrap();
        assert_eq!(handle.poll(), HandleState::Landed);
        assert_eq!(handle.posted(), None);

        let mut failing = Part::holding(&[2]);
        failing.ends = HandleState::Failed;
        let (store, _, _) = chained(&[1], vec![Part::holding(&[2]), failing]);
        assert_eq!(store.lookup(0, LeafId(0), &[1, 2]), Some(vec![true, true]));
        let mut handle = store.post_load(0, LeafId(0), &[1, 2], &[5, 6]).unwrap();
        assert_eq!(handle.poll(), HandleState::Failed, "a stage's part failed");
        assert_eq!(handle.landed_before_failure(), 1, "the own run still lands");
    }

    #[test]
    fn a_chained_gather_keeps_a_short_stage_run_past_its_own() {
        let mut short = Part::holding(&[2, 3]);
        short.short = Some(1);
        let (store, _, _) = chained(&[1], vec![Part::holding(&[2, 3]), short]);
        assert_eq!(
            store.lookup(0, LeafId(0), &[1, 2, 3]),
            Some(vec![true, true, true])
        );
        let failure = store
            .post_load(0, LeafId(0), &[1, 2, 3], &[5, 6, 7])
            .err()
            .expect("a stage posted short");
        assert_eq!(failure.posted, 2, "the own block and one gathered");
        let mut in_flight = failure.in_flight.unwrap();
        assert_eq!(in_flight.poll(), HandleState::Landed);
        assert_eq!(in_flight.posted(), Some(2));
    }

    #[test]
    fn a_chained_prefetch_starts_every_store_without_asking_inline() {
        let (store, own, parts) = chained(&[1], vec![Part::holding(&[2]), Part::holding(&[2])]);
        let asks = [LeafLookup {
            leaf: LeafId(0),
            hashes: &[1, 2, 3],
            page_indices: &[],
        }];
        let pending = store.prefetch_leaves(0, &asks, None);
        // The stages are asked only once the own store's answer is in, about
        // what it missed.
        assert_eq!(own.prefetches.load(Ordering::Relaxed), 1);
        for part in &parts {
            assert_eq!(part.prefetches.load(Ordering::Relaxed), 0);
        }
        let _ = pending.ready();
        for part in parts.iter().chain([&own]) {
            assert_eq!(part.prefetches.load(Ordering::Relaxed), 1);
            assert_eq!(part.lookups.load(Ordering::Relaxed), 0);
        }
        assert_eq!(pending.wait(), vec![Some(vec![true, true, false])]);
        // The own store's answer is remembered for the load, which posts it
        // only the run it held.
        let mut handle = store.post_load(0, LeafId(0), &[1, 2], &[5, 6]).unwrap();
        assert_eq!(handle.poll(), HandleState::Landed);
    }
}
