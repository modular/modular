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

use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use page_hash::PageKey;

use super::*;
use crate::pool::{
    LittleId,
    tier::{LeafAsk, LoadItem},
};

/// A handle that lands only once the test opens its gate. `gate: None`
/// is a vacuous post (nothing was asked for), already landed.
struct MockHandle {
    gate: Option<Arc<AtomicBool>>,
    source: Option<Arc<DkvSource>>,
    /// Fails, rather than lands, once its gate opens.
    fails: bool,
    /// Reports `Doomed`, rather than `Pending`, until its gate opens.
    doomed: bool,
    /// The landing pages it reports a remote instance filled.
    remote: Vec<u32>,
}

impl StoreHandle for MockHandle {
    fn poll(&mut self) -> HandleState {
        if !self.gate.as_ref().is_none_or(|g| g.load(Ordering::Acquire)) {
            if self.doomed {
                HandleState::Doomed
            } else {
                HandleState::Pending
            }
        } else if self.fails {
            HandleState::Failed
        } else {
            HandleState::Landed
        }
    }

    fn source(&self) -> Option<Arc<DkvSource>> {
        self.source.clone()
    }

    fn remote(&self) -> Vec<u32> {
        self.remote.clone()
    }
}

impl MockStore {
    /// Posts `posted` of `hashes`: a full post returns the handle, a partial
    /// one returns it in flight inside a `PostFailure`, and none refuses.
    /// The handle fails when it settles if `fails`, reports doomed until it
    /// settles if `doomed`, and reports `remote` as filled by a remote
    /// instance.
    fn post(
        &self,
        posted: usize,
        hashes: &[u64],
        fails: bool,
        doomed: bool,
        remote: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        // `landed`: a vacuous post (nothing was asked for) is already
        // complete; every other transfer waits on a fresh gate.
        let handle = |landed: bool| {
            Box::new(MockHandle {
                gate: (!landed).then(|| self.gate()),
                source: self.source.clone(),
                fails,
                doomed,
                remote: remote.to_vec(),
            }) as Box<dyn StoreHandle>
        };
        if posted == hashes.len() {
            Ok(handle(hashes.is_empty()))
        } else {
            Err(PostFailure {
                reason: format!("mock posts {posted} of {} blocks", hashes.len()),
                posted,
                in_flight: (posted > 0).then(|| handle(false)),
            })
        }
    }
}

impl MockStore {
    fn lookup(&self, _replica: u32, leaf: LeafId, hashes: &[u64]) -> Vec<bool> {
        self.lookups.fetch_add(1, Ordering::Relaxed);
        self.asked
            .lock()
            .expect("mock asks poisoned")
            .push((leaf.0, hashes.to_vec()));
        hashes
            .iter()
            .map(|k| self.resident.contains(&(leaf.0, *k)))
            .collect()
    }

    fn post_load(
        &self,
        _replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.loads.lock().expect("mock loads poisoned").push((
            leaf.0,
            hashes.to_vec(),
            dst.to_vec(),
        ));
        let posted = self
            .short_loads
            .get(&leaf.0)
            .copied()
            .unwrap_or(hashes.len())
            .min(hashes.len());
        let remote = self.remote_loads.get(&leaf.0).copied().unwrap_or(0);
        self.post(
            posted,
            hashes,
            self.failing_loads.contains(&leaf.0),
            self.doomed_loads.contains(&leaf.0),
            &dst[posted.saturating_sub(remote)..posted],
        )
    }
}

impl LeafStore for MockStore {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[crate::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| Some(self.lookup(replica, ask.leaf, ask.hashes)))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[crate::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn crate::StoreHandle>, crate::PostFailure>> {
        crate::post_leaves_in_turn(loads, |load| {
            self.post_load(replica, load.leaf, load.hashes, load.dst)
        })
    }

    fn rung_saves(&self) -> RungSaves {
        self.rung_saves
    }

    fn post_save(
        &self,
        _replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.saves.lock().expect("mock saves poisoned").push((
            leaf.0,
            hashes.to_vec(),
            src.to_vec(),
        ));
        self.placement_keys
            .lock()
            .expect("mock placement keys poisoned")
            .push(placement_keys.to_vec());
        let posted = self
            .short_saves
            .get(&leaf.0)
            .copied()
            .unwrap_or(hashes.len())
            .min(hashes.len());
        self.post(
            posted,
            hashes,
            false,
            self.doomed_saves.contains(&leaf.0),
            &[],
        )
    }

    fn touch(&self, _replica: u32, leaf: LeafId, hashes: &[u64], sources: &[Arc<DkvSource>]) {
        self.touches.lock().expect("mock touches poisoned").push((
            leaf.0,
            hashes.to_vec(),
            sources.iter().map(|s| s.instance_name.clone()).collect(),
        ));
    }
}

/// A `LeafStore` that records every call and posts transfers that stay
/// pending until the test opens their gates.
#[derive(Default)]
#[allow(clippy::type_complexity)] // the mock records its calls verbatim
struct MockStore {
    /// Which rungs the store reports taking (the trait default is none,
    /// so the field stands in for a real store's answer).
    rung_saves: RungSaves,
    resident: HashSet<(u16, u64)>,
    /// Leaf lookups asked of the store.
    lookups: AtomicUsize,
    /// Each lookup's leaf and hashes, in order.
    asked: Mutex<Vec<(u16, Vec<u64>)>>,
    loads: Mutex<Vec<(u16, Vec<u64>, Vec<u32>)>>,
    saves: Mutex<Vec<(u16, Vec<u64>, Vec<u32>)>>,
    placement_keys: Mutex<Vec<Vec<u64>>>,
    touches: Mutex<Vec<(u16, Vec<u64>, Vec<String>)>>,
    /// Per leaf: how many leading blocks a load posts before refusing the
    /// rest. Absent: the whole plan. Zero: refuse outright.
    short_loads: BTreeMap<u16, usize>,
    /// Per leaf: how many leading blocks a save posts before dropping the
    /// rest (a partial post: in flight, but not all of it).
    short_saves: BTreeMap<u16, usize>,
    /// Leaves whose posted load fails rather than lands.
    failing_loads: HashSet<u16>,
    /// Leaves whose posted load or save reports doomed until it settles.
    doomed_loads: HashSet<u16>,
    doomed_saves: HashSet<u16>,
    /// The instance every granted load names as its source.
    source: Option<Arc<DkvSource>>,
    /// Per leaf: how many trailing pages of a posted load a remote
    /// instance filled.
    remote_loads: BTreeMap<u16, usize>,
    gates: Mutex<Vec<Arc<AtomicBool>>>,
}

impl MockStore {
    fn gate(&self) -> Arc<AtomicBool> {
        let gate = Arc::new(AtomicBool::new(false));
        self.gates
            .lock()
            .expect("mock gates poisoned")
            .push(Arc::clone(&gate));
        gate
    }

    /// Lands the `i`-th transfer posted, loads and saves counted together.
    fn land(&self, i: usize) {
        self.gates.lock().expect("mock gates poisoned")[i].store(true, Ordering::Release);
    }

    /// Lands every posted transfer.
    fn land_all(&self) {
        for gate in self.gates.lock().expect("mock gates poisoned").iter() {
            gate.store(true, Ordering::Release);
        }
    }

    fn posts(&self) -> usize {
        self.loads.lock().expect("mock loads poisoned").len()
    }

    /// The saves the flushes posted, one batch per leaf.
    fn posted_saves(&self) -> Vec<(u16, Vec<u64>, Vec<u32>)> {
        self.saves.lock().expect("mock saves poisoned").clone()
    }

    /// Each posted save batch's placement keys.
    fn posted_placement_keys(&self) -> Vec<Vec<u64>> {
        self.placement_keys
            .lock()
            .expect("mock placement keys poisoned")
            .clone()
    }

    fn touch_names(&self) -> Vec<Vec<String>> {
        self.touches
            .lock()
            .expect("mock touches poisoned")
            .iter()
            .map(|(_, _, sources)| sources.clone())
            .collect()
    }
}

/// `tier` on a clock the test moves by hand: the clock's offset from its
/// epoch, in milliseconds.
fn on_test_clock<S: LeafStore>(tier: LeafTier<S>) -> (LeafTier<S>, Arc<AtomicU64>) {
    let epoch = Instant::now();
    let offset = Arc::new(AtomicU64::new(0));
    let clock = Arc::clone(&offset);
    let tier = tier.with_clock(Box::new(move || {
        epoch + Duration::from_millis(clock.load(Ordering::Relaxed))
    }));
    (tier, offset)
}

/// A clock offset just past `window`, in milliseconds.
fn past(window: Duration) -> u64 {
    u64::try_from(window.as_millis()).expect("a window fits") + 10
}

fn key(v: u64) -> PageKey {
    PageKey::from(v)
}

fn source(name: &str) -> Arc<DkvSource> {
    Arc::new(DkvSource {
        instance_name: name.to_owned(),
        ..DkvSource::default()
    })
}

fn load_plan(id: u64, req: u64, items: &[(u16, u64, u32)]) -> LoadPlan {
    LoadPlan {
        id: LoadId(id),
        req: ReqId(req),
        items: items
            .iter()
            .map(|&(leaf, k, dst)| LoadItem {
                leaf: LeafId(leaf),
                key: key(k),
                page_index: dst,
                dst: LittleId(dst),
            })
            .collect(),
    }
}

fn save_item(id: u64, leaf: u16, k: u64, src: u32) -> SaveItem {
    SaveItem {
        id: SaveId(id),
        leaf: LeafId(leaf),
        key: key(k),
        page_index: src,
        src: LittleId(src),
        parent: None,
        writeback: false,
        placement_key: 0,
    }
}

/// A save of block `k` whose chain's previous block is `parent`, a
/// write-back if `writeback`.
fn chained_save(id: u64, k: u64, parent: Option<u64>, writeback: bool) -> SaveItem {
    SaveItem {
        parent: parent.map(key),
        writeback,
        ..save_item(id, 0, k, u32::try_from(k).expect("a small key"))
    }
}

/// The save completions of a poll at `now`, as `(id, ok)` in report order.
fn saves_at(t: &LeafTier<MockStore>, now: Instant) -> Vec<(u64, bool)> {
    t.poll_at(now)
        .into_iter()
        .filter_map(|c| match c {
            TierCompletion::Save { id, ok, .. } => Some((id.0, ok)),
            TierCompletion::Load { .. } => None,
        })
        .collect()
}

fn tier(cacheable: &[bool]) -> LeafTier<MockStore> {
    LeafTier::new(MockStore::default(), cacheable.to_vec())
}

/// One load completion of `poll`, if any, as `(id, ok)`.
fn one_load<S: LeafStore>(t: &LeafTier<S>) -> Option<(u64, bool)> {
    t.poll().into_iter().find_map(|c| match c {
        TierCompletion::Load { id, ok, .. } => Some((id.0, ok)),
        TierCompletion::Save { .. } => None,
    })
}

/// A load completion as `(id, ok, landed)`.
type LoadOutcome = (u64, bool, Vec<(u16, u32)>);

/// One load completion of `poll`, if any.
fn one_load_landed<S: LeafStore>(t: &LeafTier<S>) -> Option<LoadOutcome> {
    t.poll().into_iter().find_map(|c| match c {
        TierCompletion::Load { id, ok, landed, .. } => Some((
            id.0,
            ok,
            landed.into_iter().map(|(l, n)| (l.0, n)).collect(),
        )),
        TierCompletion::Save { .. } => None,
    })
}

/// The save completions of `poll`, as `(id, ok)` in report order.
fn saves(t: &LeafTier<MockStore>) -> Vec<(u64, bool)> {
    t.poll()
        .into_iter()
        .filter_map(|c| match c {
            TierCompletion::Save { id, ok, .. } => Some((id.0, ok)),
            TierCompletion::Load { .. } => None,
        })
        .collect()
}

#[test]
fn the_tier_reports_whether_its_store_holds_recurrent_state() {
    let holding = LeafTier::new(
        MockStore {
            rung_saves: RungSaves::Every,
            ..MockStore::default()
        },
        vec![true],
    );
    assert!(holding.rung_saves().holds());
    // The store's answer is the tier's: without an override, a tier keeps
    // no rungs.
    assert!(!tier(&[true]).rung_saves().holds());
}

fn query(keys: &[u64], pages: &[u32]) -> TierQuery {
    TierQuery {
        keys: keys.iter().copied().map(key).collect(),
        asks: vec![LeafAsk {
            leaf: LeafId(0),
            pages: pages.to_vec(),
        }],
    }
}

/// The answer serves only the pages whose chain is still the admission's,
/// and an admission that did not fit retries on the same answer: the store
/// is asked once.
#[test]
fn a_lookup_answers_only_where_the_chain_is_unchanged() {
    let mut store = MockStore::default();
    for k in [1, 2, 3] {
        store.resident.insert((0, k));
    }
    let t = LeafTier::new(store, vec![true]);
    let lookups = || t.store().lookups.load(Ordering::Relaxed);
    let asked = t
        .ask(0, &query(&[1, 2, 3], &[0, 1, 2]), None)
        .expect("a lookup");
    assert_eq!(lookups(), 1);
    assert_eq!(asked.replica(), 0);
    let changed = query(&[1, 2, 9], &[0, 1, 2]);
    let presence = asked.presence(&changed, t.now());
    assert!(presence.present(LeafId(0), 0) && presence.present(LeafId(0), 1));
    assert!(!presence.present(LeafId(0), 2));
    assert_eq!(asked.presence(&changed, t.now()), presence);
    assert_eq!(lookups(), 1, "the store is asked once");
}

/// Nothing to ask (no page on a served leaf): no lookup, so the request
/// has no tier hit by design.
#[test]
fn a_query_with_no_served_page_asks_nothing() {
    let t = LeafTier::new(MockStore::default(), vec![false]);
    assert!(t.ask(0, &query(&[1], &[0]), None).is_none());
    assert_eq!(t.store().lookups.load(Ordering::Relaxed), 0);
}

/// A store whose lookups answer only once a gate is set, as dKV's connector
/// store does while its round is out: the answer is held, not computed at
/// `prefetch_leaves` time. A lookup given up on records the abort, as the
/// real store's task leaving its runtime.
struct HeldStore {
    gate: Arc<AtomicBool>,
    aborted: Arc<AtomicBool>,
    resident: HashSet<(u16, u64)>,
}

impl HeldStore {
    fn new(resident: &[(u16, u64)]) -> (Self, Arc<AtomicBool>, Arc<AtomicBool>) {
        let gate = Arc::new(AtomicBool::new(false));
        let aborted = Arc::new(AtomicBool::new(false));
        (
            Self {
                gate: Arc::clone(&gate),
                aborted: Arc::clone(&aborted),
                resident: resident.iter().copied().collect(),
            },
            gate,
            aborted,
        )
    }

    fn held(&self, asks: &[LeafLookup<'_>]) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| {
                Some(
                    ask.hashes
                        .iter()
                        .map(|k| self.resident.contains(&(ask.leaf.0, *k)))
                        .collect(),
                )
            })
            .collect()
    }
}

impl LeafStore for HeldStore {
    fn lookup_leaves(
        &self,
        _replica: u32,
        asks: &[LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        self.held(asks)
    }

    fn post_load_leaves(
        &self,
        _replica: u32,
        loads: &[LeafPost<'_>],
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
        let masks = self.held(asks);
        Box::new(HeldLookup {
            gate: Arc::clone(&self.gate),
            aborted: Arc::clone(&self.aborted),
            masks,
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
            reason: "saves unused".to_owned(),
            posted: 0,
            in_flight: None,
        })
    }
}

/// [`HeldStore`]'s answer, released by its gate.
struct HeldLookup {
    gate: Arc<AtomicBool>,
    aborted: Arc<AtomicBool>,
    masks: Vec<Option<Vec<bool>>>,
}

impl PendingLookup for HeldLookup {
    fn ready(&self) -> bool {
        self.gate.load(Ordering::Relaxed)
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        while !self.gate.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.masks
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }
}

/// A lookup that finishes reads as answered without anyone first reading
/// its answer, so the cordon on its request opens. Before that it answers
/// nothing, rather than blocking the engine thread.
#[test]
fn a_finished_lookup_stops_waiting_and_its_answer_is_read() {
    let (store, gate, aborted) = HeldStore::new(&[(0, 1)]);
    let t = LeafTier::new(store, vec![true]);
    let q = query(&[1, 2], &[0, 1]);
    let asked = t.ask(0, &q, None).expect("a lookup");
    assert!(asked.waiting(t.now()), "the lookup has not answered");
    assert_eq!(asked.presence(&q, t.now()), TierPresence::default());
    assert_eq!(asked.hit_pages(t.now()), None);
    gate.store(true, Ordering::Release);
    assert!(
        !asked.waiting(t.now()),
        "the finished lookup reads answered"
    );
    assert!(!asked.given_up(t.now()));
    let presence = asked.presence(&q, t.now());
    assert!(presence.present(LeafId(0), 0) && !presence.present(LeafId(0), 1));
    drop(asked);
    assert!(
        !aborted.load(Ordering::Acquire),
        "a read answer is not aborted"
    );
}

/// A lookup still out at its deadline is given up on, as MAX gives up on
/// one past `_CONNECTOR_LOOKUP_TIMEOUT_S`: it stops holding its request,
/// answers nothing, and its task is aborted. An answer that lands after
/// is not read: a lookup is never asked or read twice.
#[test]
fn a_lookup_unanswered_at_its_deadline_is_given_up() {
    let (store, gate, aborted) = HeldStore::new(&[(0, 1)]);
    let (t, clock) = on_test_clock(LeafTier::new(store, vec![true]));
    let q = query(&[1], &[0]);
    let asked = t.ask(0, &q, None).expect("a lookup");
    clock.store(past(LOOKUP_DEADLINE) - 20, Ordering::Relaxed);
    assert!(asked.waiting(t.now()), "still before its deadline");
    clock.store(past(LOOKUP_DEADLINE), Ordering::Relaxed);
    assert!(!asked.waiting(t.now()));
    assert!(asked.given_up(t.now()));
    assert!(aborted.load(Ordering::Acquire), "its task is aborted");
    gate.store(true, Ordering::Release);
    assert_eq!(asked.presence(&q, t.now()), TierPresence::default());
    assert_eq!(asked.hit_pages(t.now()), None);
}

/// A lookup that finished before its deadline is read however late its
/// first admission comes: only a lookup still unanswered at the deadline
/// is served as a miss, as MAX checks completion before its lookup timeout.
#[test]
fn a_finished_lookup_read_past_its_deadline_still_hits() {
    let mut store = MockStore::default();
    for k in [1, 2] {
        store.resident.insert((0, k));
    }
    let (t, clock) = on_test_clock(LeafTier::new(store, vec![true]));
    let q = query(&[1, 2], &[0, 1]);
    let asked = t.ask(0, &q, None).expect("a lookup");
    clock.store(past(LOOKUP_DEADLINE), Ordering::Relaxed);
    assert!(!asked.given_up(t.now()));
    let late = asked.presence(&q, t.now());
    assert!(late.present(LeafId(0), 0) && late.present(LeafId(0), 1));
    assert_eq!(t.store().lookups.load(Ordering::Relaxed), 1);
}

/// A pending answer that lands is walked then: an unanswered lookup holds
/// no run, and the landed one serves the run it was walked for.
#[test]
fn a_pending_answer_that_lands_serves_its_run() {
    let (store, gate, _) = HeldStore::new(&[(0, 1)]);
    let t = LeafTier::new(store, vec![true]);
    let q = query(&[1, 2], &[0, 1]);
    let asked = t.ask(0, &q, None).expect("a lookup");
    assert_eq!(asked.hit_pages(t.now()), None);
    gate.store(true, Ordering::Release);
    assert_eq!(asked.hit_pages(t.now()), Some(1));
    assert_eq!(asked.hit_pages(t.now()), Some(1));
}

/// A coupled multi-leaf answer counts a page only where every leaf holds it.
#[test]
fn a_partial_multi_leaf_answer_counts_pages_every_leaf_holds() {
    let mut store = MockStore::default();
    for (leaf, k) in [(0, 1), (0, 2), (1, 1), (1, 3)] {
        store.resident.insert((leaf, k));
    }
    let t = LeafTier::new(store, vec![true, true]);
    let q = TierQuery {
        keys: [key(1), key(2), key(3)].into(),
        asks: vec![
            LeafAsk {
                leaf: LeafId(0),
                pages: vec![0, 1, 2],
            },
            LeafAsk {
                leaf: LeafId(1),
                pages: vec![0, 1, 2],
            },
        ],
    };
    let asked = t.ask(0, &q, None).expect("a lookup");
    assert_eq!(
        asked.hit_pages(t.now()),
        Some(1),
        "page 0 is on both leaves, page 1 is not"
    );
}

#[test]
fn a_lookup_reports_only_the_pages_a_served_leaf_holds() {
    let mut store = MockStore::default();
    store.resident.insert((0, 7));
    let t = LeafTier::new(store, vec![true, false, true]);
    let query = TierQuery {
        keys: [key(7), key(8)].into(),
        asks: vec![
            LeafAsk {
                leaf: LeafId(0),
                pages: vec![0, 1],
            },
            LeafAsk {
                leaf: LeafId(1),
                pages: vec![0],
            },
            LeafAsk {
                leaf: LeafId(2),
                pages: vec![1],
            },
        ],
    };
    let presence = t.lookup(0, &query, None);
    assert!(presence.present(LeafId(0), 0));
    assert!(!presence.present(LeafId(0), 1));
    // Leaf 1 has no connector, so its ask is never answered.
    assert!(!presence.present(LeafId(1), 0));
}

#[test]
fn a_load_posts_once_per_leaf_and_lands_with_its_last_handle() {
    let t = tier(&[true, true]);
    t.start_load(
        0,
        &load_plan(3, 9, &[(0, 7, 1), (0, 8, 2), (1, 7, 4)]),
        None,
    );
    let loads = t.store().loads.lock().expect("mock loads poisoned");
    assert_eq!(
        *loads,
        vec![(0, vec![7, 8], vec![1, 2]), (1, vec![7], vec![4])]
    );
    drop(loads);
    assert_eq!(t.in_flight(), (1, 0));
    // One leaf landed: the load is not done yet.
    t.store().gates.lock().expect("mock gates poisoned")[0].store(true, Ordering::Release);
    assert!(one_load(&t).is_none());
    t.store().land_all();
    assert_eq!(one_load_landed(&t), Some((3, true, vec![])));
    assert_eq!(t.in_flight(), (0, 0));
}

#[test]
fn a_partially_posted_load_drains_before_it_reports_the_failure() {
    let mut store = MockStore::default();
    store.short_loads.insert(1, 1);
    let t = LeafTier::new(store, vec![true, true]);
    t.start_load(
        0,
        &load_plan(4, 9, &[(0, 7, 1), (1, 7, 2), (1, 8, 3)]),
        None,
    );
    // The in-flight part keeps the load tracked, so its pages stay pinned.
    assert_eq!(t.in_flight(), (1, 0));
    assert!(one_load(&t).is_none());
    t.store().land_all();
    assert_eq!(
        one_load_landed(&t),
        Some((4, false, vec![(0, 1), (1, 1)])),
        "each leaf reports the leading run that landed"
    );
}

#[test]
fn a_failed_handle_lands_nothing_for_its_leaf() {
    let mut store = MockStore::default();
    store.failing_loads.insert(0);
    store.short_loads.insert(1, 1);
    let t = LeafTier::new(store, vec![true, true]);
    t.start_load(
        0,
        &load_plan(7, 9, &[(0, 7, 1), (1, 7, 2), (1, 8, 3)]),
        None,
    );
    t.store().land_all();
    assert_eq!(one_load_landed(&t), Some((7, false, vec![(0, 0), (1, 1)])));
}

/// A refused leaf lands nothing, and no later leaf is posted at or past
/// the page it refused, since no leaf can be kept there.
#[test]
fn a_refused_leaf_lands_nothing_and_caps_the_later_leaves_below_it() {
    let mut store = MockStore::default();
    store.short_loads.insert(1, 0);
    let t = LeafTier::new(store, vec![true, true, true]);
    t.start_load(
        0,
        &load_plan(
            8,
            9,
            &[(0, 7, 1), (0, 8, 2), (1, 7, 2), (2, 7, 1), (2, 8, 2)],
        ),
        None,
    );
    let loads = t.store().loads.lock().expect("mock loads poisoned").clone();
    assert_eq!(
        loads,
        vec![
            (0, vec![7, 8], vec![1, 2]),
            (1, vec![7], vec![2]),
            (2, vec![7], vec![1])
        ],
        "leaf 2 posts only its page below leaf 1's refused page 2"
    );
    t.store().land_all();
    assert_eq!(
        one_load_landed(&t),
        Some((8, false, vec![(0, 2), (1, 0), (2, 1)]))
    );
}

/// A short first leaf does not stop the plan: each later leaf posts its
/// pages below the first page the short leaf left unposted, so the pool
/// can keep the joint depth they reach.
#[test]
fn a_short_first_leaf_still_posts_the_later_leaves_below_its_run() {
    let mut store = MockStore::default();
    store.short_loads.insert(0, 1);
    let t = LeafTier::new(store, vec![true, true]);
    t.start_load(
        0,
        &load_plan(
            9,
            9,
            &[
                (0, 7, 0),
                (0, 8, 1),
                (0, 9, 2),
                (1, 7, 0),
                (1, 8, 1),
                (1, 9, 2),
            ],
        ),
        None,
    );
    let loads = t.store().loads.lock().expect("mock loads poisoned").clone();
    assert_eq!(
        loads,
        vec![(0, vec![7, 8, 9], vec![0, 1, 2]), (1, vec![7], vec![0])]
    );
    t.store().land_all();
    assert_eq!(one_load_landed(&t), Some((9, false, vec![(0, 1), (1, 1)])));
}

/// A handle a store returned before its post finished: pending until the
/// test opens its gate, then landed with the run it really posted and the
/// instance that granted it.
struct LatePost {
    gate: Arc<AtomicBool>,
    posted: Option<usize>,
    source: Arc<DkvSource>,
}

impl StoreHandle for LatePost {
    fn poll(&mut self) -> HandleState {
        if self.gate.load(Ordering::Acquire) {
            HandleState::Landed
        } else {
            HandleState::Pending
        }
    }

    fn source(&self) -> Option<Arc<DkvSource>> {
        self.gate
            .load(Ordering::Acquire)
            .then(|| Arc::clone(&self.source))
    }

    fn posted(&self) -> Option<usize> {
        self.posted
    }
}

/// Posts every leaf at once and hands back [`LatePost`]s, leaf 0 short by
/// `leaf0_posted`.
struct LateStore {
    gate: Arc<AtomicBool>,
    leaf0_posted: Option<usize>,
}

impl LateStore {
    fn post_load(&self, _: u32, leaf: LeafId, _: &[u64], _: &[u32]) -> Box<dyn StoreHandle> {
        Box::new(LatePost {
            gate: Arc::clone(&self.gate),
            posted: if leaf.0 == 0 { self.leaf0_posted } else { None },
            source: source("late"),
        })
    }
}

impl LeafStore for LateStore {
    fn lookup_leaves(
        &self,
        _: u32,
        asks: &[LeafLookup<'_>],
        _: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| Some(vec![true; ask.hashes.len()]))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[crate::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn crate::StoreHandle>, crate::PostFailure>> {
        crate::post_leaves_in_turn(loads, |load| {
            Ok(self.post_load(replica, load.leaf, load.hashes, load.dst))
        })
    }

    fn post_save(
        &self,
        _: u32,
        _: LeafId,
        _: &[u64],
        _: &[u32],
        _: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        Err(PostFailure {
            reason: "saves unused".to_owned(),
            posted: 0,
            in_flight: None,
        })
    }
}

fn late_tier(leaf0_posted: Option<usize>) -> (LeafTier<LateStore>, Arc<AtomicBool>) {
    let gate = Arc::new(AtomicBool::new(false));
    let store = LateStore {
        gate: Arc::clone(&gate),
        leaf0_posted,
    };
    (LeafTier::new(store, vec![true, true]), gate)
}

fn late_load(t: &LeafTier<LateStore>) -> Vec<TierCompletion> {
    t.start_load(
        0,
        &load_plan(4, 9, &[(0, 7, 0), (0, 8, 1), (1, 7, 0), (1, 8, 1)]),
        None,
    );
    t.poll()
}

/// A load whose posts finish after `start_load` returned is reported only
/// once they land, and keeps the source its handles named on landing.
#[test]
fn a_post_that_finishes_after_its_start_reports_on_landing() {
    let (t, gate) = late_tier(None);

    assert!(late_load(&t).is_empty(), "nothing landed yet");
    assert_eq!(t.in_flight().0, 1, "the load is tracked while it posts");

    gate.store(true, Ordering::Release);
    let done = t.poll();
    assert!(matches!(
        done.as_slice(),
        [TierCompletion::Load { ok: true, .. }]
    ));
    let sources = t
        .state()
        .sources
        .get(&(0, ReqId(9)))
        .cloned()
        .unwrap_or_default();
    let leaves: Vec<u16> = sources.iter().map(|(l, _)| l.0).collect();
    assert_eq!(
        leaves,
        vec![0, 1],
        "each leaf keeps the source it named late"
    );
}

/// A post that turns out short reports its leading run when it lands, so
/// the load fails with what that leaf landed rather than all it asked.
#[test]
fn a_post_found_short_on_landing_reports_its_run() {
    let (t, gate) = late_tier(Some(1));

    assert!(late_load(&t).is_empty());
    gate.store(true, Ordering::Release);

    assert_eq!(
        t.poll(),
        vec![TierCompletion::Load {
            replica: 0,
            id: LoadId(4),
            ok: false,
            landed: vec![(LeafId(0), 1), (LeafId(1), 2)],
            remote: Vec::new(),
        }]
    );
}

/// A landed load names, per leaf, the pages a remote instance filled, so
/// the pool can write them back; a leaf whose handle failed names none.
#[test]
fn a_landed_load_reports_the_pages_a_remote_instance_filled() {
    let mut store = MockStore::default();
    store.remote_loads.insert(0, 2);
    let t = LeafTier::new(store, vec![true, true]);
    t.start_load(
        0,
        &load_plan(
            4,
            9,
            &[(0, 7, 0), (0, 8, 1), (0, 9, 2), (1, 7, 0), (1, 8, 1)],
        ),
        None,
    );
    t.store().land_all();
    assert_eq!(
        t.poll(),
        vec![TierCompletion::Load {
            replica: 0,
            id: LoadId(4),
            ok: true,
            landed: Vec::new(),
            remote: vec![(LeafId(0), vec![1, 2])],
        }]
    );

    let mut store = MockStore::default();
    store.remote_loads.insert(0, 2);
    store.failing_loads.insert(0);
    let t = LeafTier::new(store, vec![true]);
    t.start_load(0, &load_plan(5, 9, &[(0, 7, 0), (0, 8, 1)]), None);
    t.store().land_all();
    assert!(matches!(
        t.poll().as_slice(),
        [TierCompletion::Load { ok: false, remote, .. }] if remote.is_empty()
    ));
}

#[test]
fn a_refused_load_reports_the_failure_without_a_handle() {
    let mut store = MockStore::default();
    store.short_loads.insert(0, 0);
    let t = LeafTier::new(store, vec![true]);
    t.start_load(0, &load_plan(5, 9, &[(0, 7, 1)]), None);
    assert_eq!(t.in_flight(), (0, 0));
    assert_eq!(one_load_landed(&t), Some((5, false, vec![(0, 0)])));
}

#[test]
fn an_uncommitted_page_is_never_posted() {
    let t = tier(&[true, true]);
    t.start_load(
        0,
        &load_plan(6, 9, &[(0, 7, 1), (1, PageKey::UNCOMMITTED.as_u64(), 2)]),
        None,
    );
    assert_eq!(t.store().posts(), 0);
    assert_eq!(one_load(&t), Some((6, false)));

    t.start_save(0, &save_item(1, 0, 0, 3));
    assert_eq!(
        t.store().saves.lock().expect("mock saves poisoned").len(),
        0
    );
    assert_eq!(saves(&t), vec![(1, false)]);
}

#[test]
fn saves_stage_per_leaf_and_flush_as_one_batch_per_leaf() {
    let t = tier(&[true, true]);
    t.start_save(0, &save_item(1, 0, 7, 3));
    t.start_save(0, &save_item(2, 0, 8, 4));
    t.start_save(0, &save_item(3, 1, 7, 5));
    // Staged, not posted: the cache flushes once per step.
    assert_eq!(t.store().posts(), 0);
    t.flush_saves(0);
    assert_eq!(
        t.store().posted_saves(),
        vec![(0, vec![7, 8], vec![3, 4]), (1, vec![7], vec![5])]
    );
    t.store().land_all();
    assert_eq!(saves(&t), vec![(1, true), (2, true), (3, true)]);
    assert_eq!(t.in_flight(), (0, 0));
}

/// One flush merges every request's staged saves of a leaf, so each block
/// carries its own placement key, parallel to its hash.
#[test]
fn a_mixed_flush_carries_each_blocks_own_placement_key() {
    let t = tier(&[true]);
    for (id, k, src, placement_key) in [(1, 7, 3, 40), (2, 8, 4, 41), (3, 9, 5, 40)] {
        let item = SaveItem {
            placement_key,
            ..save_item(id, 0, k, src)
        };
        t.start_save(0, &item);
    }
    t.flush_saves(0);
    assert_eq!(
        t.store().posted_saves(),
        vec![(0, vec![7, 8, 9], vec![3, 4, 5])]
    );
    assert_eq!(t.store().posted_placement_keys(), vec![vec![40, 41, 40]]);
}

#[test]
fn a_partially_posted_save_fails_when_its_in_flight_part_lands() {
    let mut store = MockStore::default();
    store.short_saves.insert(0, 1);
    let t = LeafTier::new(store, vec![true]);
    t.start_save(0, &save_item(1, 0, 7, 3));
    t.start_save(0, &save_item(2, 0, 8, 4));
    t.flush_saves(0);
    assert_eq!(t.in_flight(), (0, 1));
    assert!(saves(&t).is_empty());
    t.store().land_all();
    assert_eq!(saves(&t), vec![(1, false), (2, false)]);
}

#[test]
fn a_touch_names_the_instances_that_supplied_a_landed_load() {
    let store = MockStore {
        source: Some(source("peer-a")),
        ..MockStore::default()
    };
    let t = LeafTier::new(store, vec![true]);
    t.start_load(0, &load_plan(8, 9, &[(0, 7, 1)]), None);
    t.store().land_all();
    assert_eq!(one_load(&t), Some((8, true)));
    t.touch(
        0,
        &TouchItem {
            req: ReqId(9),
            leaves: vec![(LeafId(0), vec![key(7)])],
        },
        &Vec::new(),
    );
    assert_eq!(
        t.store().touch_names(),
        vec![vec!["peer-a".to_owned()]],
        "the landed load's granting instance is named at the touch"
    );
}

/// A short load's pool keeps the leading run each leaf landed, so the
/// touch names the instance that supplied those leaves, and not one for a
/// leaf that landed nothing.
#[test]
fn a_touch_names_the_instances_that_supplied_a_short_loads_landed_run() {
    let mut store = MockStore {
        source: Some(source("peer-a")),
        ..MockStore::default()
    };
    store.short_loads.insert(1, 1);
    let t = LeafTier::new(store, vec![true, true, true]);
    t.start_load(
        0,
        &load_plan(8, 9, &[(0, 7, 1), (1, 7, 2), (1, 8, 3), (2, 7, 4)]),
        None,
    );
    t.store().land_all();
    assert_eq!(
        one_load_landed(&t),
        Some((8, false, vec![(0, 1), (1, 1), (2, 0)]))
    );
    t.touch(
        0,
        &TouchItem {
            req: ReqId(9),
            leaves: (0..3).map(|l| (LeafId(l), vec![key(7)])).collect(),
        },
        &Vec::new(),
    );
    assert_eq!(
        t.store().touch_names(),
        vec![vec!["peer-a".to_owned()], vec!["peer-a".to_owned()], vec![]],
    );
}

/// A doomed handle reports its load once, so the pool can roll the request
/// back now, and keeps the load tracked until the handle is terminal.
#[test]
fn a_doomed_handle_reports_its_load_once_and_keeps_it_tracked() {
    let mut store = MockStore::default();
    store.doomed_loads.insert(0);
    let t = LeafTier::new(store, vec![true]);
    t.start_load(0, &load_plan(3, 9, &[(0, 7, 1), (0, 8, 2)]), None);
    assert!(one_load(&t).is_none(), "a doomed load is not terminal");
    assert_eq!(t.take_doomed(), vec![(0, LoadId(3))]);
    assert!(one_load(&t).is_none());
    assert!(t.take_doomed().is_empty(), "reported once");
    assert_eq!(t.in_flight(), (1, 0), "its pages may still be written");
    t.store().land_all();
    assert_eq!(
        one_load_landed(&t),
        Some((3, false, vec![(0, 0)])),
        "a doomed load lands nothing, even when its bytes arrive"
    );
    assert_eq!(t.in_flight(), (0, 0));
    assert!(t.take_doomed().is_empty());
}

/// One doomed leaf dooms the whole round, so no leaf of it is kept and no
/// source is named at the touch.
#[test]
fn a_doomed_leaf_lands_nothing_for_any_leaf_of_its_round() {
    let mut store = MockStore {
        source: Some(source("peer-a")),
        ..MockStore::default()
    };
    store.doomed_loads.insert(1);
    let t = LeafTier::new(store, vec![true, true]);
    t.start_load(0, &load_plan(4, 9, &[(0, 7, 1), (1, 7, 2)]), None);
    // Leaf 0 lands first, then leaf 1 dooms.
    t.store().gates.lock().expect("mock gates poisoned")[0].store(true, Ordering::Release);
    assert!(one_load(&t).is_none());
    assert_eq!(t.take_doomed(), vec![(0, LoadId(4))]);
    t.store().land_all();
    assert_eq!(one_load_landed(&t), Some((4, false, vec![(0, 0), (1, 0)])));
    t.touch(
        0,
        &TouchItem {
            req: ReqId(9),
            leaves: (0..2).map(|l| (LeafId(l), vec![key(7)])).collect(),
        },
        &Vec::new(),
    );
    assert_eq!(t.store().touch_names(), vec![Vec::<String>::new(); 2]);
}

/// A doomed save keeps its source pages pinned until it settles, and
/// reports a failure even if its bytes arrive.
#[test]
fn a_doomed_save_is_tracked_until_terminal_and_fails() {
    let mut store = MockStore::default();
    store.doomed_saves.insert(0);
    let t = LeafTier::new(store, vec![true]);
    t.start_save(0, &save_item(1, 0, 7, 3));
    t.flush_saves(0);
    assert!(saves(&t).is_empty(), "a doomed save is not terminal");
    assert_eq!(t.in_flight(), (0, 1));
    assert!(t.take_doomed().is_empty(), "only loads roll back");
    t.store().land_all();
    assert_eq!(saves(&t), vec![(1, false)]);
    assert_eq!(t.in_flight(), (0, 0));
}

/// A partial save whose in-flight part is doomed keeps polling it rather
/// than reporting the failure while it may still read the pages.
#[test]
fn a_doomed_partial_save_is_tracked_until_terminal() {
    let mut store = MockStore::default();
    store.short_saves.insert(0, 1);
    store.doomed_saves.insert(0);
    let t = LeafTier::new(store, vec![true]);
    t.start_save(0, &save_item(1, 0, 7, 3));
    t.start_save(0, &save_item(2, 0, 8, 4));
    t.flush_saves(0);
    assert!(saves(&t).is_empty());
    assert_eq!(t.in_flight(), (0, 1));
    t.store().land_all();
    assert_eq!(saves(&t), vec![(1, false), (2, false)]);
}

/// A save whose parent a write-back has yet to publish is posted apart and
/// not polled, and so not registered, until the write-back lands. A save
/// on another chain is not held.
#[test]
fn a_save_past_a_write_back_waits_for_it_to_land() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.start_save(0, &chained_save(2, 11, Some(10), true));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(3, 12, Some(11), false));
    t.start_save(0, &chained_save(4, 20, Some(19), false));
    t.flush_saves_at(0, now);
    let posted: Vec<Vec<u64>> = t
        .store()
        .posted_saves()
        .into_iter()
        .map(|(_, hashes, _)| hashes)
        .collect();
    assert_eq!(posted, vec![vec![10, 11], vec![20], vec![12]]);

    t.store().land(2);
    t.store().land(1);
    assert_eq!(saves_at(&t, now), vec![(4, true)]);
    t.store().land(0);
    let later = now + Duration::from_millis(30);
    assert_eq!(saves_at(&t, later), vec![(1, true), (2, true), (3, true)]);
    assert_eq!(
        t.writeback_holds(),
        WritebackHolds {
            held: 1,
            held_ms: 30.0,
            expired: 0,
        }
    );
}

/// A write-back and the save past it staged in one step post together,
/// so dKV registers them in one call and nothing is held.
#[test]
fn a_write_back_and_the_save_past_it_staged_together_post_as_one() {
    let t = tier(&[true]);
    t.start_save(0, &chained_save(1, 10, None, true));
    t.start_save(0, &chained_save(2, 11, Some(10), false));
    t.flush_saves(0);
    assert_eq!(t.store().posted_saves().len(), 1);
}

/// Another replica's save past a write-back waits for it too: the hold
/// defers the poll on whichever replica posts the save.
#[test]
fn a_save_on_another_replica_waits_for_the_write_back() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.flush_saves_at(0, now);
    t.start_save(1, &chained_save(2, 11, Some(10), false));
    t.flush_saves_at(1, now);
    t.store().land(1);
    assert!(saves_at(&t, now).is_empty());
    t.store().land(0);
    assert_eq!(saves_at(&t, now), vec![(1, true), (2, true)]);
}

/// A save waits for a write-back another replica staged in the same step,
/// though its own replica flushes first and its batch is polled first.
#[test]
fn a_save_waits_for_a_write_back_another_replica_has_only_staged() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(1, &chained_save(1, 10, None, true));
    t.start_save(0, &chained_save(2, 11, Some(10), false));
    t.flush_saves_at(0, now);
    t.flush_saves_at(1, now);
    t.store().land(0);
    assert!(saves_at(&t, now).is_empty());
    t.store().land(1);
    assert_eq!(saves_at(&t, now), vec![(1, true)]);
    assert_eq!(saves_at(&t, now), vec![(2, true)]);
}

/// A write-back that has not landed within its hold stops holding the
/// saves past it, and is counted once.
#[test]
fn a_write_back_stops_holding_past_its_deadline() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(2, 11, Some(10), false));
    t.flush_saves_at(0, now);
    t.store().land(1);
    assert!(saves_at(&t, now + WRITEBACK_HOLD / 2).is_empty());
    assert_eq!(saves_at(&t, now + WRITEBACK_HOLD), vec![(2, true)]);
    assert!(saves_at(&t, now + WRITEBACK_HOLD * 2).is_empty());
    let holds = t.writeback_holds();
    assert_eq!((holds.held, holds.expired), (1, 1));

    // Past the deadline a save posted after it is not held at all.
    t.start_save(0, &chained_save(3, 12, Some(10), false));
    t.flush_saves_at(0, now + WRITEBACK_HOLD * 2);
    t.store().land(2);
    assert_eq!(saves_at(&t, now + WRITEBACK_HOLD * 2), vec![(3, true)]);
}

/// A save held behind a write-back keeps holding the saves past it until
/// its own copy lands, even once the write-back has landed.
#[test]
fn a_held_save_holds_the_saves_past_it_until_it_lands() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(2, 11, Some(10), false));
    t.flush_saves_at(0, now);
    t.store().land(0);
    assert_eq!(saves_at(&t, now), vec![(1, true)]);

    t.start_save(0, &chained_save(3, 12, Some(11), false));
    t.flush_saves_at(0, now);
    t.store().land(2);
    assert!(saves_at(&t, now).is_empty(), "save 2 has not landed");
    t.store().land(1);
    assert_eq!(saves_at(&t, now), vec![(2, true), (3, true)]);
}

/// A save held behind a write-back holds the saves past it for no longer
/// than a write-back does: one that never lands, as a doomed save may not,
/// stops holding them at its deadline, and the expiry is counted once.
#[test]
fn a_held_save_that_never_lands_stops_holding_past_its_deadline() {
    let store = MockStore {
        doomed_saves: HashSet::from([0]),
        ..MockStore::default()
    };
    let t = LeafTier::new(store, vec![true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(2, 11, Some(10), false));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(3, 12, Some(11), false));
    t.flush_saves_at(0, now);
    t.store().land(0);
    t.store().land(2);
    assert_eq!(saves_at(&t, now), vec![(1, true)]);
    assert!(saves_at(&t, now + WRITEBACK_HOLD / 2).is_empty());
    assert_eq!(saves_at(&t, now + WRITEBACK_HOLD), vec![(3, true)]);
    assert_eq!(t.writeback_holds().expired, 1);
    assert_eq!(t.in_flight().1, 1, "the doomed save is tracked to terminal");
}

/// A write-back's run, and the run held behind it, count once across the
/// leaves they post on.
#[test]
fn a_run_held_on_several_leaves_counts_once() {
    let t = tier(&[true, true]);
    let now = Instant::now();
    let on = |leaf: u16, item: SaveItem| SaveItem {
        id: SaveId(item.id.0 + 10 * u64::from(leaf)),
        leaf: LeafId(leaf),
        ..item
    };
    for leaf in [0, 1] {
        t.start_save(0, &on(leaf, chained_save(1, 10, None, true)));
        t.start_save(0, &on(leaf, chained_save(2, 11, Some(10), true)));
    }
    t.flush_saves_at(0, now);
    for leaf in [0, 1] {
        t.start_save(0, &on(leaf, chained_save(3, 12, Some(11), false)));
    }
    t.flush_saves_at(0, now);
    t.store().land(2);
    t.store().land(3);
    assert!(saves_at(&t, now).is_empty());
    assert_eq!(
        saves_at(&t, now + WRITEBACK_HOLD),
        vec![(3, true), (13, true)]
    );
    assert_eq!(
        t.writeback_holds(),
        WritebackHolds {
            held: 1,
            held_ms: 4000.0,
            expired: 1,
        }
    );
}

/// A plain save flushed in one batch with a write-back on another chain
/// holds nothing, so the save past it on its own chain is not held.
#[test]
fn a_write_back_holds_only_its_own_chain() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.start_save(0, &chained_save(2, 20, None, false));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(3, 21, Some(20), false));
    t.flush_saves_at(0, now);
    let posted: Vec<Vec<u64>> = t
        .store()
        .posted_saves()
        .into_iter()
        .map(|(_, hashes, _)| hashes)
        .collect();
    assert_eq!(posted, vec![vec![10, 20], vec![21]]);
    t.store().land(1);
    assert_eq!(saves_at(&t, now), vec![(3, true)]);
    assert_eq!(t.writeback_holds().held, 0);
}

/// A save staged ahead of the save before it in its chain still waits,
/// with it, behind the write-back they both follow.
#[test]
fn a_save_staged_before_its_held_parent_waits_with_it() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(3, 12, Some(11), false));
    t.start_save(0, &chained_save(2, 11, Some(10), false));
    t.flush_saves_at(0, now);
    let posted: Vec<Vec<u64>> = t
        .store()
        .posted_saves()
        .into_iter()
        .map(|(_, hashes, _)| hashes)
        .collect();
    assert_eq!(posted, vec![vec![10], vec![12, 11]]);
    t.store().land(1);
    assert!(saves_at(&t, now).is_empty());
    t.store().land(0);
    assert_eq!(saves_at(&t, now), vec![(1, true), (3, true), (2, true)]);
}

/// Saves held behind two write-backs wait each on its own: the one whose
/// write-back landed is not held by the other.
#[test]
fn saves_behind_different_write_backs_wait_only_on_their_own() {
    let t = tier(&[true]);
    let now = Instant::now();
    t.start_save(0, &chained_save(1, 10, None, true));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(2, 20, None, true));
    t.flush_saves_at(0, now);
    t.start_save(0, &chained_save(3, 11, Some(10), false));
    t.start_save(0, &chained_save(4, 21, Some(20), false));
    t.flush_saves_at(0, now);
    let posted: Vec<Vec<u64>> = t
        .store()
        .posted_saves()
        .into_iter()
        .map(|(_, hashes, _)| hashes)
        .collect();
    assert_eq!(posted, vec![vec![10], vec![20], vec![11], vec![21]]);
    // The second write-back and both saves past them land.
    t.store().land(1);
    t.store().land(2);
    t.store().land(3);
    assert_eq!(saves_at(&t, now), vec![(2, true), (4, true)]);
    t.store().land(0);
    assert_eq!(saves_at(&t, now), vec![(1, true), (3, true)]);
}

/// A stage's own share holding pages 1 and 2, and a decoder's share,
/// named `decoder`, holding 2 and 3.
/// One leaf of a request's lookup or load, asked as the tier asks every leaf
/// of one.
impl<S: LeafStore + 'static, R: LeafStore + 'static> ChainedStore<S, R> {
    pub(crate) fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        let ask = LeafLookup {
            leaf,
            hashes,
            page_indices: &[],
        };
        self.lookup_leaves(replica, &[ask], None).pop().flatten()
    }

    pub(crate) fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        let pages: Vec<u32> = (0..u32::try_from(hashes.len()).expect("pages fit u32")).collect();
        let load = LeafPost {
            leaf,
            hashes,
            page_indices: &pages,
            dst,
        };
        (self.post_load_leaves(replica, &[load], None).pop()).expect("one result per load")
    }
}

fn chained() -> ChainedStore<MockStore, MockStore> {
    let mut own = MockStore::default();
    own.resident.extend([(0, 1), (0, 2)]);
    let mut reader = MockStore {
        source: Some(source("decoder")),
        ..MockStore::default()
    };
    reader.resident.extend([(0, 2), (0, 3)]);
    ChainedStore::new(own, reader)
}

/// The reader of a chained store no lookup has shared yet, to set up.
fn reader_mut(store: &mut ChainedStore<MockStore, MockStore>) -> &mut MockStore {
    Arc::get_mut(&mut store.reader).expect("no lookup shares the reader yet")
}

#[test]
fn a_chained_store_holds_what_either_holds_and_asks_the_reader_only_for_misses() {
    let store = chained();
    assert_eq!(
        store.lookup(0, LeafId(0), &[1, 2, 3, 4]),
        Some(vec![true, true, true, false])
    );
    assert_eq!(
        store.reader.asked.lock().expect("asks").clone(),
        vec![(0, vec![3, 4])]
    );

    assert_eq!(store.lookup(0, LeafId(0), &[1, 2]), Some(vec![true, true]));
    assert_eq!(
        store.reader.asked.lock().expect("asks").len(),
        1,
        "nothing to ask when its own store holds every page"
    );
}

/// A prefetched chained lookup asks the reader, as a synchronous one does,
/// only about the pages its own store missed: none when it held them all.
#[test]
fn a_chained_prefetch_asks_the_reader_only_for_misses() {
    let store = chained();
    let ask = |hashes: &[u64]| {
        store
            .prefetch_leaves(
                0,
                &[LeafLookup {
                    leaf: LeafId(0),
                    hashes,
                    page_indices: &[],
                }],
                None,
            )
            .wait()
    };
    assert_eq!(ask(&[1, 2]), vec![Some(vec![true, true])]);
    assert!(
        store.reader.asked.lock().expect("asks").is_empty(),
        "an own store holding every page costs the reader no probe"
    );
    assert_eq!(
        ask(&[1, 2, 3, 4]),
        vec![Some(vec![true, true, true, false])]
    );
    assert_eq!(
        store.reader.asked.lock().expect("asks").clone(),
        vec![(0, vec![3, 4])]
    );
}

/// A chained prefetch given up on aborts the lookup it is waiting on: the
/// own store's before its answer is in, then the reader's.
#[test]
fn an_aborted_chained_prefetch_aborts_the_lookup_in_flight() {
    let ask = [LeafLookup {
        leaf: LeafId(0),
        hashes: &[1, 2],
        page_indices: &[],
    }];
    let (own, own_gate, own_aborted) = HeldStore::new(&[(0, 1)]);
    let (reader, read_gate, read_aborted) = HeldStore::new(&[(0, 2)]);
    let store = ChainedStore::new(own, reader);
    let pending = store.prefetch_leaves(0, &ask, None);
    assert!(!pending.ready());
    pending.abort();
    assert!(own_aborted.load(Ordering::Acquire), "the own lookup aborts");
    assert!(
        !read_aborted.load(Ordering::Acquire),
        "no reader lookup yet"
    );

    own_aborted.store(false, Ordering::Release);
    let pending = store.prefetch_leaves(0, &ask, None);
    own_gate.store(true, Ordering::Release);
    assert!(!pending.ready(), "the reader's lookup of page 2 is out");
    pending.abort();
    assert!(
        read_aborted.load(Ordering::Acquire),
        "the reader's lookup aborts"
    );
    assert!(!own_aborted.load(Ordering::Acquire));

    // Once both are in, the answer is the two ORed.
    let pending = store.prefetch_leaves(0, &ask, None);
    read_gate.store(true, Ordering::Release);
    assert!(pending.ready());
    assert_eq!(pending.wait(), vec![Some(vec![true, true])]);
}

#[test]
fn a_chained_load_takes_its_own_leading_run_and_reads_the_rest() {
    let mut store = chained();
    store.own.short_loads.insert(0, 2);
    let mut handle = store
        .post_load(0, LeafId(0), &[1, 2, 3, 4], &[10, 11, 12, 13])
        .expect("posted whole");

    assert_eq!(
        store.own.loads.lock().expect("loads").clone(),
        vec![(0, vec![1, 2, 3, 4], vec![10, 11, 12, 13])]
    );
    assert_eq!(
        store.reader.loads.lock().expect("loads").clone(),
        vec![(0, vec![3, 4], vec![12, 13])]
    );
    assert!(
        handle.source().is_none(),
        "a touch never reaches the decoder's share"
    );

    store.own.land_all();
    assert_eq!(handle.poll(), HandleState::Pending, "the read is still out");
    store.reader.land_all();
    assert_eq!(handle.poll(), HandleState::Landed);
}

/// Each part of a chained load names the pages a remote instance filled
/// for it, and the load names both.
#[test]
fn a_chained_load_reports_the_remote_pages_of_both_parts() {
    let mut store = chained();
    store.own.short_loads.insert(0, 2);
    store.own.remote_loads.insert(0, 1);
    reader_mut(&mut store).remote_loads.insert(0, 1);
    let mut handle = store
        .post_load(0, LeafId(0), &[1, 2, 3, 4], &[10, 11, 12, 13])
        .expect("posted whole");
    store.own.land_all();
    store.reader.land_all();
    assert_eq!(handle.poll(), HandleState::Landed);
    assert_eq!(handle.remote(), vec![11, 13]);
}

#[test]
fn a_chained_load_its_own_store_posts_whole_never_reaches_the_reader() {
    let store = chained();
    let mut handle = store
        .post_load(0, LeafId(0), &[1, 2], &[10, 11])
        .expect("posted whole");
    assert!(store.reader.loads.lock().expect("loads").is_empty());
    store.own.land_all();
    assert_eq!(handle.poll(), HandleState::Landed);
}

#[test]
fn a_chained_load_the_reader_cuts_short_keeps_both_runs_in_flight() {
    let mut store = chained();
    store.own.short_loads.insert(0, 2);
    reader_mut(&mut store).short_loads.insert(0, 1);
    let Err(failure) = store.post_load(0, LeafId(0), &[1, 2, 3, 4], &[10, 11, 12, 13]) else {
        panic!("the reader posted one of its two blocks");
    };
    assert_eq!(failure.posted, 3, "the leading run of both stores");
    let mut in_flight = failure.in_flight.expect("both runs may still write");
    store.own.land_all();
    assert_eq!(in_flight.poll(), HandleState::Pending);
    store.reader.land_all();
    assert_eq!(in_flight.poll(), HandleState::Landed);
}

#[test]
fn a_failed_part_waits_for_the_other_part_that_may_still_write() {
    let mut store = chained();
    store.own.short_loads.insert(0, 2);
    store.own.failing_loads.insert(0);
    let mut handle = store
        .post_load(0, LeafId(0), &[1, 2, 3], &[10, 11, 12])
        .expect("posted whole");
    store.own.land_all();
    assert_eq!(
        handle.poll(),
        HandleState::Pending,
        "a failed part dooms nothing else in the round"
    );
    store.reader.land_all();
    assert_eq!(handle.poll(), HandleState::Failed);
    assert_eq!(handle.landed_before_failure(), 0, "its own run failed");
}

/// After a lookup, a load asks each store only for the pages it held,
/// so the own store spends no probe on pages only the reader holds.
#[test]
fn a_chained_load_after_its_lookup_asks_each_store_for_what_it_held() {
    let store = chained();
    store.lookup(0, LeafId(0), &[1, 2, 3]);
    let mut handle = store
        .post_load(0, LeafId(0), &[1, 2, 3], &[10, 11, 12])
        .expect("posted whole");
    assert_eq!(
        store.own.loads.lock().expect("loads").clone(),
        vec![(0, vec![1, 2], vec![10, 11])]
    );
    assert_eq!(
        store.reader.loads.lock().expect("loads").clone(),
        vec![(0, vec![3], vec![12])]
    );
    store.own.land_all();
    store.reader.land_all();
    assert_eq!(handle.poll(), HandleState::Landed);

    store.lookup(0, LeafId(0), &[3]);
    let _read = store
        .post_load(0, LeafId(0), &[3], &[13])
        .expect("posted whole");
    assert_eq!(
        store.own.loads.lock().expect("loads").len(),
        1,
        "nothing posted to a store its lookup found empty"
    );
}

/// A prefetched lookup, as the tier asks it, records what the own store
/// held, so the load after it splits as after a synchronous lookup.
#[test]
fn a_chained_load_after_its_prefetch_asks_each_store_for_what_it_held() {
    let store = chained();
    let ask = [LeafLookup {
        leaf: LeafId(0),
        hashes: &[1, 2, 3],
        page_indices: &[],
    }];
    let pending = store.prefetch_leaves(0, &ask, None);
    assert!(pending.ready());
    assert_eq!(pending.wait(), vec![Some(vec![true, true, true])]);
    let _handle = store
        .post_load(0, LeafId(0), &[1, 2, 3], &[10, 11, 12])
        .expect("posted whole");
    assert_eq!(
        store.own.loads.lock().expect("loads").clone(),
        vec![(0, vec![1, 2], vec![10, 11])]
    );
    assert_eq!(
        store.reader.loads.lock().expect("loads").clone(),
        vec![(0, vec![3], vec![12])]
    );
}

#[test]
fn a_chained_load_whose_read_fails_keeps_its_own_run() {
    let mut store = chained();
    reader_mut(&mut store).failing_loads.insert(0);
    store.lookup(0, LeafId(0), &[1, 2, 3]);
    let mut handle = store
        .post_load(0, LeafId(0), &[1, 2, 3], &[10, 11, 12])
        .expect("posted whole");
    store.reader.land_all();
    assert_eq!(
        handle.poll(),
        HandleState::Pending,
        "its own run is still out"
    );
    store.own.land_all();
    assert_eq!(handle.poll(), HandleState::Failed);
    assert_eq!(
        handle.landed_before_failure(),
        2,
        "the pages its own share landed"
    );
}

#[test]
fn a_chained_store_saves_and_touches_only_its_own_share() {
    let store = chained();
    let _save = store.post_save(0, LeafId(0), &[5], &[20], &[0]);
    store.touch(0, LeafId(0), &[1, 2, 3], &[source("decoder")]);
    assert_eq!(store.own.posted_saves().len(), 1);
    assert_eq!(store.own.touch_names(), vec![vec!["decoder".to_owned()]]);
    assert!(store.reader.posted_saves().is_empty());
    assert!(store.reader.touch_names().is_empty());
}

/// The tier over a chained store loads a chain whose root its own share
/// holds and whose suffix only the reader does.
#[test]
fn a_tier_over_a_chained_store_loads_a_chain_from_both_shares() {
    let mut store = chained();
    store.own.short_loads.insert(0, 2);
    let t = LeafTier::new(store, vec![true]);
    let query = TierQuery {
        keys: [key(1), key(2), key(3)].into(),
        asks: vec![LeafAsk {
            leaf: LeafId(0),
            pages: vec![0, 1, 2],
        }],
    };
    let presence = t.lookup(0, &query, None);
    assert!((0..3).all(|page| presence.present(LeafId(0), page)));

    t.start_load(
        0,
        &load_plan(1, 9, &[(0, 1, 0), (0, 2, 1), (0, 3, 2)]),
        None,
    );
    assert_eq!(one_load(&t), None);
    t.store().own.land_all();
    t.store().reader.land_all();
    assert_eq!(one_load(&t), Some((1, true)));
}

/// A chain whose read from the reader fails still keeps the root its own
/// share landed, instead of recomputing it.
#[test]
fn a_tier_keeps_the_own_run_of_a_chained_load_whose_read_failed() {
    let mut store = chained();
    reader_mut(&mut store).failing_loads.insert(0);
    let t = LeafTier::new(store, vec![true]);
    let query = TierQuery {
        keys: [key(1), key(2), key(3)].into(),
        asks: vec![LeafAsk {
            leaf: LeafId(0),
            pages: vec![0, 1, 2],
        }],
    };
    t.lookup(0, &query, None);

    t.start_load(
        0,
        &load_plan(1, 9, &[(0, 1, 0), (0, 2, 1), (0, 3, 2)]),
        None,
    );
    t.store().own.land_all();
    t.store().reader.land_all();
    assert_eq!(one_load_landed(&t), Some((1, false, vec![(0, 2)])));
}

/// A load that fails after landing a leading run keeps the pages a remote
/// instance filled in it, so the pool writes them back rather than
/// publishing them as saved.
#[test]
fn a_failed_load_keeps_the_remote_pages_of_the_run_it_landed() {
    let mut store = chained();
    store.own.remote_loads.insert(0, 1);
    reader_mut(&mut store).failing_loads.insert(0);
    let t = LeafTier::new(store, vec![true]);
    let query = TierQuery {
        keys: [key(1), key(2), key(3)].into(),
        asks: vec![LeafAsk {
            leaf: LeafId(0),
            pages: vec![0, 1, 2],
        }],
    };
    t.lookup(0, &query, None);

    t.start_load(
        0,
        &load_plan(1, 9, &[(0, 1, 0), (0, 2, 1), (0, 3, 2)]),
        None,
    );
    t.store().own.land_all();
    t.store().reader.land_all();
    assert!(matches!(
        t.poll().as_slice(),
        [TierCompletion::Load { ok: false, landed, remote, .. }]
            if *landed == vec![(LeafId(0), 2)] && *remote == vec![(LeafId(0), vec![1])]
    ));
}

/// A store that posts after it returns reports a short post and its
/// instance only once the handle lands, and a chained load passes both on.
#[test]
fn a_chained_load_passes_on_a_late_short_post_and_its_own_source() {
    let gate = Arc::new(AtomicBool::new(false));
    let late = |posted| {
        Box::new(LatePost {
            gate: Arc::clone(&gate),
            posted,
            source: source("own"),
        }) as Box<dyn StoreHandle>
    };

    let mut short_own = Joined::new(Some(late(Some(1))), 2, Some(late(None)));
    let mut short_read = Joined::new(Some(late(None)), 2, Some(late(Some(1))));
    assert_eq!(short_own.poll(), HandleState::Pending);
    assert!(short_own.source().is_none(), "named once it lands");
    gate.store(true, Ordering::Release);

    assert_eq!(short_own.poll(), HandleState::Landed);
    assert_eq!(short_own.posted(), Some(1), "the own part's run ends it");
    assert!(short_own.source().is_some());
    assert_eq!(short_read.poll(), HandleState::Landed);
    assert_eq!(
        short_read.posted(),
        Some(3),
        "the read's run past the own part"
    );
}

/// The memo forgets a load's pages once the load uses them, and past its
/// cap forgets the oldest pages first rather than every page.
#[test]
fn the_own_store_memo_forgets_used_and_oldest_pages_only() {
    let mut held = OwnHeld::default();
    let key = |hash| (0, LeafId(0), hash);
    for hash in 0..=OWN_HELD_CAP as u64 {
        held.remember(key(hash), true);
    }
    assert_eq!(
        held.run(0, LeafId(0), &[0]),
        None,
        "the oldest page is forgotten"
    );
    assert_eq!(held.run(0, LeafId(0), &[1, 2]), Some(2), "the rest is kept");
    let newest = OWN_HELD_CAP as u64;
    held.forget(0, LeafId(0), &[newest]);
    assert_eq!(
        held.run(0, LeafId(0), &[newest]),
        None,
        "a used page is forgotten"
    );
}

/// A store that answers and posts a request's leaves in rounds, as the
/// dKV store does, counting each round.
#[derive(Default)]
struct Rounds {
    inner: MockStore,
    lookups: std::sync::atomic::AtomicUsize,
    posts: std::sync::atomic::AtomicUsize,
}

impl LeafStore for Rounds {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        _: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        self.lookups.fetch_add(1, Ordering::Relaxed);
        (asks.iter())
            .map(|ask| Some(self.inner.lookup(replica, ask.leaf, ask.hashes)))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[LeafPost<'_>],
        _: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        self.posts.fetch_add(1, Ordering::Relaxed);
        (loads.iter())
            .map(|load| {
                self.inner
                    .post_load(replica, load.leaf, load.hashes, load.dst)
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
        self.inner
            .post_save(replica, leaf, hashes, src, placement_keys)
    }
}

/// A chained store asks each store about every leaf of a request in one
/// round, and posts to each in one round, so it keeps the dKV store's
/// batching for its own share and adds one round for the reader.
#[test]
fn a_chained_store_asks_and_posts_each_store_once_per_request() {
    let mut own = Rounds::default();
    own.inner.resident.extend([(0, 1), (1, 1)]);
    let mut reader = Rounds::default();
    reader.inner.resident.extend([(0, 2), (1, 2)]);
    let store = ChainedStore::new(own, reader);

    let ask = |leaf| LeafLookup {
        leaf: LeafId(leaf),
        hashes: &[1, 2],
        page_indices: &[0, 1],
    };
    assert_eq!(
        store.lookup_leaves(0, &[ask(0), ask(1)], None),
        vec![Some(vec![true, true]); 2]
    );
    assert_eq!(store.own.lookups.load(Ordering::Relaxed), 1);
    assert_eq!(store.reader.lookups.load(Ordering::Relaxed), 1);

    let loads = [
        LeafPost {
            leaf: LeafId(0),
            hashes: &[1, 2],
            page_indices: &[0, 1],
            dst: &[10, 11],
        },
        LeafPost {
            leaf: LeafId(1),
            hashes: &[1, 2],
            page_indices: &[0, 1],
            dst: &[20, 21],
        },
    ];
    assert!(
        store
            .post_load_leaves(0, &loads, None)
            .iter()
            .all(Result::is_ok)
    );
    assert_eq!(store.own.posts.load(Ordering::Relaxed), 1);
    assert_eq!(store.reader.posts.load(Ordering::Relaxed), 1);
    assert_eq!(
        store.own.inner.loads.lock().expect("loads").clone(),
        vec![(0, vec![1], vec![10]), (1, vec![1], vec![20])]
    );
    assert_eq!(
        store.reader.inner.loads.lock().expect("loads").clone(),
        vec![(0, vec![2], vec![11]), (1, vec![2], vec![21])]
    );
}

impl<R: LeafStore> ShareSet<R> {
    pub(crate) fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        let ask = LeafLookup {
            leaf,
            hashes,
            page_indices: &[],
        };
        self.lookup_leaves(replica, &[ask], None).pop().flatten()
    }

    pub(crate) fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        let pages: Vec<u32> = (0..u32::try_from(hashes.len()).expect("pages fit u32")).collect();
        let load = LeafPost {
            leaf,
            hashes,
            page_indices: &pages,
            dst,
        };
        (self.post_load_leaves(replica, &[load], None).pop()).expect("one result per load")
    }
}

/// A share holding `pages` of leaf 0.
fn share(pages: &[u64]) -> MockStore {
    let mut share = MockStore::default();
    share.resident.extend(pages.iter().map(|&page| (0, page)));
    share
}

fn loads(share: &MockStore) -> Vec<(u16, Vec<u64>, Vec<u32>)> {
    share.loads.lock().expect("loads").clone()
}

/// Three decoders' shares: the first holds another conversation's page
/// 9, the second turn 1's reply (3) and the third turns 1 and 2 (3, 4).
fn decoders() -> ShareSet<MockStore> {
    ShareSet::new(vec![share(&[9]), share(&[3]), share(&[3, 4])])
}

#[test]
fn a_share_set_reads_a_request_from_the_share_holding_its_longest_run() {
    let set = decoders();
    assert_eq!(
        set.lookup(0, LeafId(0), &[3, 4, 5]),
        Some(vec![true, true, false]),
        "the third share's answer, not every share's pages ORed"
    );
    for share in &set.shares {
        assert_eq!(
            share.lookups.load(Ordering::Relaxed),
            1,
            "every share is asked"
        );
    }

    let mut handle = set
        .post_load(0, LeafId(0), &[3, 4], &[10, 11])
        .expect("posted whole");
    assert!(set.shares[..2].iter().all(|s| loads(s).is_empty()));
    assert_eq!(loads(&set.shares[2]), vec![(0, vec![3, 4], vec![10, 11])]);
    set.shares[2].land_all();
    assert_eq!(handle.poll(), HandleState::Landed);

    assert_eq!(set.lookup(0, LeafId(0), &[8]), Some(vec![false]));
    set.post_load(0, LeafId(0), &[8], &[12]).expect("posted");
    assert_eq!(
        loads(&set.shares[2]).last(),
        Some(&(0, vec![8], vec![12])),
        "a page no share holds reads from the share it hashes to (8 % 3)"
    );
    assert!(set.post_save(0, LeafId(0), &[3], &[10], &[0]).is_err());
}

/// The device cache grew a page between the lookup and the load, so the
/// load starts past the lookup's first page and still reads the share that
/// held it.
#[test]
fn a_load_past_its_lookups_first_page_reads_the_share_that_held_it() {
    let set = ShareSet::new(vec![share(&[]), share(&[2, 3, 4])]);
    assert_eq!(set.lookup(0, LeafId(0), &[2, 3, 4]), Some(vec![true; 3]));
    set.post_load(0, LeafId(0), &[3, 4], &[10, 11])
        .expect("posted");
    assert!(loads(&set.shares[0]).is_empty());
    assert_eq!(loads(&set.shares[1]), vec![(0, vec![3, 4], vec![10, 11])]);
}

/// Two conversations share a first page and moved to different decoders:
/// each load reads the share holding its own pages, whichever lookup came
/// last.
#[test]
fn lookups_sharing_a_first_page_each_load_from_the_share_holding_them() {
    let set = ShareSet::new(vec![share(&[]), share(&[5, 6]), share(&[5, 7])]);
    assert_eq!(set.lookup(0, LeafId(0), &[5, 6]), Some(vec![true, true]));
    assert_eq!(set.lookup(0, LeafId(0), &[5, 7]), Some(vec![true, true]));
    set.post_load(0, LeafId(0), &[5, 6], &[10, 11])
        .expect("posted");
    set.post_load(0, LeafId(0), &[5, 7], &[12, 13])
        .expect("posted");
    assert!(loads(&set.shares[0]).is_empty());
    assert_eq!(loads(&set.shares[1]), vec![(0, vec![5, 6], vec![10, 11])]);
    assert_eq!(loads(&set.shares[2]), vec![(0, vec![5, 7], vec![12, 13])]);
}

/// A stage's third turn: its own share holds the first prompt (1) and the
/// second user message (3), which it computed, and the decoder that
/// served both turns holds them and the replies (2, 4). The load takes
/// the own share's leading run and reads the rest from that decoder.
#[test]
fn a_chained_store_over_a_share_set_loads_a_turn_from_the_decoder_that_served_it() {
    let mut own = MockStore::default();
    own.resident.extend([(0, 1), (0, 3)]);
    let store = ChainedStore::new(own, ShareSet::new(vec![share(&[9]), share(&[1, 2, 3, 4])]));

    assert_eq!(
        store.lookup(0, LeafId(0), &[1, 2, 3, 4, 5]),
        Some(vec![true, true, true, true, false])
    );
    store
        .post_load(0, LeafId(0), &[1, 2, 3, 4], &[10, 11, 12, 13])
        .expect("posted whole");
    assert_eq!(loads(&store.own), vec![(0, vec![1], vec![10])]);
    assert!(loads(&store.reader.shares[0]).is_empty());
    assert_eq!(
        loads(&store.reader.shares[1]),
        vec![(0, vec![2, 3, 4], vec![11, 12, 13])]
    );
}

/// The own share posts short of the run it held, so the read starts at a
/// page no share was asked about, and goes to the share that held the rest.
#[test]
fn a_read_past_a_short_own_post_goes_to_the_share_that_held_the_rest() {
    let mut own = MockStore::default();
    own.resident.extend([(0, 1), (0, 2)]);
    own.short_loads.insert(0, 1);
    let store = ChainedStore::new(own, ShareSet::new(vec![share(&[9]), share(&[3])]));

    assert_eq!(
        store.lookup(0, LeafId(0), &[1, 2, 3]),
        Some(vec![true, true, true])
    );
    let _ = store.post_load(0, LeafId(0), &[1, 2, 3], &[10, 11, 12]);
    assert!(loads(&store.reader.shares[0]).is_empty());
    assert_eq!(
        loads(&store.reader.shares[1]),
        vec![(0, vec![2, 3], vec![11, 12])]
    );
}

/// Two leaves of one request read from the share their lookup picked, in
/// one round, and the other share gets no post.
#[test]
fn a_share_set_posts_a_requests_leaves_to_its_picked_share_in_one_round() {
    let mut first = Rounds::default();
    first.inner.resident.insert((0, 9));
    let mut second = Rounds::default();
    second.inner.resident.extend([(0, 2), (1, 2)]);
    let set = ShareSet::new(vec![first, second]);
    let ask = |leaf| LeafLookup {
        leaf: LeafId(leaf),
        hashes: &[2],
        page_indices: &[1],
    };
    assert_eq!(
        set.lookup_leaves(0, &[ask(0), ask(1)], None),
        vec![Some(vec![true]); 2]
    );
    let load = |leaf, dst: &'static [u32]| LeafPost {
        leaf: LeafId(leaf),
        hashes: &[2],
        page_indices: &[1],
        dst,
    };
    assert!(
        set.post_load_leaves(0, &[load(0, &[10]), load(1, &[20])], None)
            .iter()
            .all(Result::is_ok)
    );
    assert_eq!(set.shares[0].posts.load(Ordering::Relaxed), 0);
    assert_eq!(set.shares[1].posts.load(Ordering::Relaxed), 1);
}

/// Two decoders hold the same conversation, so neither holds more: loads
/// split between them by their first page rather than all reading the
/// first share.
#[test]
fn shares_holding_the_same_pages_split_their_loads() {
    let set = ShareSet::new(vec![share(&[4, 5, 6, 7]), share(&[4, 5, 6, 7])]);
    assert_eq!(set.lookup(0, LeafId(0), &[4, 5, 6, 7]), Some(vec![true; 4]));
    set.post_load(0, LeafId(0), &[4, 5], &[10, 11])
        .expect("posted");
    set.post_load(0, LeafId(0), &[5, 6], &[12, 13])
        .expect("posted");
    assert_eq!(loads(&set.shares[0]), vec![(0, vec![4, 5], vec![10, 11])]);
    assert_eq!(loads(&set.shares[1]), vec![(0, vec![5, 6], vec![12, 13])]);
}

/// A share that answers no load of a round it was posted.
#[derive(Default)]
struct Silent(MockStore);

impl LeafStore for Silent {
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
        _: u32,
        _: &[LeafPost<'_>],
        _: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        Vec::new()
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.0.post_save(replica, leaf, hashes, src, placement_keys)
    }
}

#[test]
fn a_share_that_answers_no_load_fails_the_load_rather_than_the_stage() {
    let mut holds = Silent::default();
    holds.0.resident.insert((0, 2));
    let set = ShareSet::new(vec![Silent::default(), holds]);
    assert_eq!(set.lookup(0, LeafId(0), &[2]), Some(vec![true]));
    let Err(failure) = set.post_load(0, LeafId(0), &[2], &[10]) else {
        panic!("a share that answered nothing posted nothing");
    };
    assert_eq!(failure.posted, 0);
}
