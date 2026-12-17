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
//! The per-leaf dKV tier against a mock store:
//! `UnifiedKvCache` plans, `LeafTier` posts one batch per leaf, and the mock
//! plays dKV (blocks become visible only when a save lands). No network, no GPU.
#![allow(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};

use engine_core::{
    BatchRow, BatchView, CommitPhase, KvAdmit, KvGrowError, KvRelease, RequestId, StepPhase,
};
use engine_dkv::{
    HandleState, LeafStore, LeafTier, PostFailure, StoreHandle, fabric_glue::cacheable_mask,
};
use engine_kv::{
    DkvSource, RungSaves, UnifiedKvCache,
    pool::{
        LeafId, TierQuery, check_invariants,
        testing::{TestSpec, family_prompt},
    },
};
use page_hash::PageKey;

const PAGE: usize = 16;

// ---- the mock dKV ---------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Lookup {
        leaf: u16,
        n: usize,
    },
    Load {
        leaf: u16,
        hashes: Vec<u64>,
        dst: Vec<u32>,
    },
    Save {
        leaf: u16,
        hashes: Vec<u64>,
        src: Vec<u32>,
    },
    Touch {
        leaf: u16,
        hashes: Vec<u64>,
        sources: Vec<String>,
    },
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Mode {
    #[default]
    Normal,
    /// Lookups are unanswered (breaker open).
    Unanswered,
    /// Loads are refused at post.
    RefuseLoads,
}

#[derive(Default)]
struct Inner {
    /// Blocks the store holds: registered when a save lands.
    blocks: Mutex<HashSet<(u16, u64)>>,
    posted: Mutex<Vec<(Call, Arc<Mutex<HandleState>>)>>,
    calls: Mutex<Vec<Call>>,
    mode: Mutex<Mode>,
    /// The hint of every hinted lookup and load, in call order.
    hints: Mutex<Vec<(&'static str, Option<Vec<u8>>)>>,
    /// The leaf, hashes and page indices of every hinted lookup and load.
    page_indices: Mutex<Vec<(&'static str, u16, Vec<u64>, Vec<u32>)>>,
    /// The instance every posted load names as its grantor.
    load_source: Mutex<Option<Arc<DkvSource>>>,
    /// Per leaf: how many leading blocks a load posts before dKV refuses the
    /// rest, as it does a G2 block it cannot stage.
    short_loads: Mutex<HashMap<u16, usize>>,
    /// Which rungs the store reports taking.
    rungs: RungSaves,
}

#[derive(Clone, Default)]
struct Mock(Arc<Inner>);

struct Handle {
    state: Arc<Mutex<HandleState>>,
    land: Option<(Arc<Inner>, Vec<(u16, u64)>)>,
    source: Option<Arc<DkvSource>>,
}

impl StoreHandle for Handle {
    fn poll(&mut self) -> HandleState {
        let s = *self.state.lock().unwrap();
        if s == HandleState::Landed
            && let Some((inner, blocks)) = self.land.take()
        {
            inner.blocks.lock().unwrap().extend(blocks);
        }
        s
    }

    fn source(&self) -> Option<Arc<DkvSource>> {
        self.source.clone()
    }
}

impl Mock {
    fn post(&self, call: Call, land: Vec<(u16, u64)>) -> Box<dyn StoreHandle> {
        let source = matches!(call, Call::Load { .. })
            .then(|| self.0.load_source.lock().unwrap().clone())
            .flatten();
        let state = Arc::new(Mutex::new(HandleState::Pending));
        self.0.calls.lock().unwrap().push(call.clone());
        self.0
            .posted
            .lock()
            .unwrap()
            .push((call, Arc::clone(&state)));
        Box::new(Handle {
            state,
            land: (!land.is_empty()).then(|| (Arc::clone(&self.0), land)),
            source,
        })
    }

    fn set_mode(&self, m: Mode) {
        *self.0.mode.lock().unwrap() = m;
    }

    fn mode(&self) -> Mode {
        *self.0.mode.lock().unwrap()
    }

    fn calls(&self) -> Vec<Call> {
        self.0.calls.lock().unwrap().clone()
    }

    fn saves(&self) -> Vec<Call> {
        self.calls()
            .into_iter()
            .filter(|c| matches!(c, Call::Save { .. }))
            .collect()
    }

    fn touches(&self) -> Vec<Call> {
        self.calls()
            .into_iter()
            .filter(|c| matches!(c, Call::Touch { .. }))
            .collect()
    }

    fn loads(&self) -> Vec<Call> {
        self.calls()
            .into_iter()
            .filter(|c| matches!(c, Call::Load { .. }))
            .collect()
    }

    /// Drive every pending transfer matching `pick` to `to`.
    fn drive(&self, pick: impl Fn(&Call) -> bool, to: HandleState) -> usize {
        let mut n = 0;
        for (c, s) in self.0.posted.lock().unwrap().iter() {
            let mut s = s.lock().unwrap();
            if *s == HandleState::Pending && pick(c) {
                *s = to;
                n += 1;
            }
        }
        n
    }

    fn land_saves(&self) {
        self.drive(|c| matches!(c, Call::Save { .. }), HandleState::Landed);
    }

    fn land_loads(&self) {
        self.drive(|c| matches!(c, Call::Load { .. }), HandleState::Landed);
    }

    fn blocks(&self) -> HashSet<(u16, u64)> {
        self.0.blocks.lock().unwrap().clone()
    }
}

impl Mock {
    fn lookup_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        hint: Option<&[u8]>,
    ) -> Option<Vec<bool>> {
        self.0
            .hints
            .lock()
            .unwrap()
            .push(("lookup", hint.map(<[u8]>::to_vec)));
        self.0.page_indices.lock().unwrap().push((
            "lookup",
            leaf.0,
            hashes.to_vec(),
            page_indices.to_vec(),
        ));
        self.lookup(replica, leaf, hashes)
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
        self.0
            .hints
            .lock()
            .unwrap()
            .push(("load", hint.map(<[u8]>::to_vec)));
        self.0.page_indices.lock().unwrap().push((
            "load",
            leaf.0,
            hashes.to_vec(),
            page_indices.to_vec(),
        ));
        self.post_load(replica, leaf, hashes, dst)
    }

    fn lookup(&self, _replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        self.0.calls.lock().unwrap().push(Call::Lookup {
            leaf: leaf.0,
            n: hashes.len(),
        });
        if self.mode() == Mode::Unanswered {
            return None;
        }
        let b = self.0.blocks.lock().unwrap();
        Some(hashes.iter().map(|h| b.contains(&(leaf.0, *h))).collect())
    }

    fn post_load(
        &self,
        _replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        if self.mode() == Mode::RefuseLoads {
            return Err(PostFailure {
                reason: "refused".to_owned(),
                posted: 0,
                in_flight: None,
            });
        }
        let short = self.0.short_loads.lock().unwrap().get(&leaf.0).copied();
        if let Some(posted) = short.filter(|n| *n < hashes.len()) {
            return Err(PostFailure {
                reason: "short".to_owned(),
                posted,
                in_flight: (posted > 0).then(|| {
                    self.post(
                        Call::Load {
                            leaf: leaf.0,
                            hashes: hashes[..posted].to_vec(),
                            dst: dst[..posted].to_vec(),
                        },
                        Vec::new(),
                    )
                }),
            });
        }
        Ok(self.post(
            Call::Load {
                leaf: leaf.0,
                hashes: hashes.to_vec(),
                dst: dst.to_vec(),
            },
            Vec::new(),
        ))
    }
}

impl LeafStore for Mock {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[engine_kv::LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| self.lookup_hinted(replica, ask.leaf, ask.hashes, ask.page_indices, hint))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_kv::LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn engine_kv::StoreHandle>, engine_kv::PostFailure>> {
        engine_kv::post_leaves_in_turn(loads, |load| {
            self.post_load_hinted(
                replica,
                load.leaf,
                load.hashes,
                load.page_indices,
                load.dst,
                hint,
            )
        })
    }

    fn rung_saves(&self) -> RungSaves {
        self.0.rungs
    }

    fn post_save(
        &self,
        _replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        Ok(self.post(
            Call::Save {
                leaf: leaf.0,
                hashes: hashes.to_vec(),
                src: src.to_vec(),
            },
            hashes.iter().map(|h| (leaf.0, *h)).collect(),
        ))
    }

    fn touch(&self, _replica: u32, leaf: LeafId, hashes: &[u64], sources: &[Arc<DkvSource>]) {
        self.0.calls.lock().unwrap().push(Call::Touch {
            leaf: leaf.0,
            hashes: hashes.to_vec(),
            sources: sources.iter().map(|s| s.instance_name.clone()).collect(),
        });
    }
}

// ---- fixtures ---------------------------------------------------------------

fn setup(ts: &TestSpec, m: u64) -> (UnifiedKvCache, Mock, Arc<LeafTier<Mock>>) {
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(m));
    let mock = Mock::default();
    let tier = Arc::new(LeafTier::new(
        mock.clone(),
        cacheable_mask(&kv.fabric_layout()),
    ));
    kv.attach_tier(tier.clone());
    (kv, mock, tier)
}

/// [`setup`] with rung units and a store that skips the rungs a request's own
/// deeper rung supersedes, as dKV does.
fn setup_with_rungs(ts: &TestSpec, m: u64) -> (UnifiedKvCache, Mock, Arc<LeafTier<Mock>>) {
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(m));
    let mock = Mock(Arc::new(Inner {
        rungs: RungSaves::PromptAndDeepestGenerated,
        ..Inner::default()
    }));
    let tier = Arc::new(LeafTier::new(
        mock.clone(),
        cacheable_mask(&kv.fabric_layout_with_rungs()),
    ));
    kv.attach_tier(tier.clone());
    (kv, mock, tier)
}

fn hybrid_window() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("win", 32, 2)
        .max_batch(3)
}

fn prompt(family: u64, pages: usize, extra: usize) -> Vec<u32> {
    family_prompt(family, usize::MAX / 2, 0, pages * PAGE + extra)
}

fn admit(tokens: &[u32], id: u64, through: u32) -> KvAdmit<'_> {
    KvAdmit {
        id: RequestId(id),
        tokens,
        media: &[],
        through,
        replica: 0,
        hint: None,
    }
}

fn prefill(kv: &UnifiedKvCache, id: u64, tokens: &[u32], through: u32, forward: u64) {
    chunk(kv, id, tokens, 0, through, forward);
}

/// One prefill forward over tokens `[from, to)`, retired.
fn chunk(kv: &UnifiedKvCache, id: u64, tokens: &[u32], from: u32, to: u32, forward: u64) {
    kv.grow(RequestId(id), to, from).expect("grow");
    kv.build_step(&BatchView {
        forward,
        rows: &[BatchRow {
            id: RequestId(id),
            cache_len: from,
            query_len: to - from,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(RequestId(id), tokens, to, CommitPhase::Retired { forward });
}

/// One decode forward of a token appended to `tokens`, retired.
fn decode(kv: &UnifiedKvCache, id: u64, tokens: &mut Vec<u32>, forward: u64) {
    let from = u32::try_from(tokens.len()).expect("fits");
    tokens.push(7 + u32::try_from(forward).expect("fits"));
    kv.grow(RequestId(id), from + 1, from).expect("grow");
    kv.build_step(&BatchView {
        forward,
        rows: &[BatchRow {
            id: RequestId(id),
            cache_len: from,
            query_len: 1,
            phase: StepPhase::Decode,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(
        RequestId(id),
        tokens,
        from + 1,
        CommitPhase::Retired { forward },
    );
}

fn held(kv: &UnifiedKvCache) -> u64 {
    kv.stats().leaves.iter().map(|l| l.active).sum()
}

/// Request 1 prefills `t`, finishes, its saves post and land, the saves are
/// reported, and the local cache is wiped: the tier is the only copy.
fn saved_then_wiped(kv: &UnifiedKvCache, mock: &Mock, t: &[u32]) {
    saved_then_wiped_in(kv, mock, t, &[t.len() as u32]);
}

/// As [`saved_then_wiped`], prefilling in chunks ending at `ends`.
fn saved_then_wiped_in(kv: &UnifiedKvCache, mock: &Mock, t: &[u32], ends: &[u32]) {
    kv.ask_and_admit(&admit(t, 1, ends[0])).expect("admit");
    let mut from = 0;
    for (i, &to) in ends.iter().enumerate() {
        chunk(kv, 1, t, from, to, i as u64 + 1);
        from = to;
    }
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    assert!(!mock.saves().is_empty(), "write-through saves post");
    mock.land_saves();
    kv.poll();
    kv.reset_prefix_cache();
}

fn leaf_of(kv: &UnifiedKvCache, name: &str) -> u16 {
    kv.fabric_layout()
        .leaves
        .iter()
        .find(|l| l.name == name)
        .unwrap_or_else(|| panic!("no leaf named {name}"))
        .leaf
        .0
}

// ---- lookup -----------------------------------------------------------------

#[test]
fn a_lookup_is_one_batched_probe_per_leaf_over_only_the_asked_pages() {
    let kv = UnifiedKvCache::for_test(hybrid_window().spec(), hybrid_window().pool_bytes(40));
    let mock = Mock::default();
    let tier = LeafTier::new(mock.clone(), cacheable_mask(&kv.fabric_layout()));
    let keys: Vec<PageKey> = (1..=5).map(|i| PageKey::from(1000 + i)).collect();
    mock.0.blocks.lock().unwrap().extend([
        (0, keys[1].as_u64()),
        (0, keys[3].as_u64()),
        (1, keys[3].as_u64()),
    ]);
    let q = TierQuery {
        keys: keys.clone().into(),
        asks: vec![
            engine_kv::pool::tier::LeafAsk {
                leaf: LeafId(0),
                pages: vec![0, 1, 2, 3, 4],
            },
            engine_kv::pool::tier::LeafAsk {
                leaf: LeafId(1),
                pages: vec![3],
            },
        ],
    };
    let p = tier.lookup(0, &q, None);
    assert!(!p.present(LeafId(0), 0) && p.present(LeafId(0), 1) && p.present(LeafId(0), 3));
    assert!(p.present(LeafId(1), 3) && !p.present(LeafId(1), 1));
    assert_eq!(
        mock.calls(),
        vec![
            Call::Lookup { leaf: 0, n: 5 },
            Call::Lookup { leaf: 1, n: 1 }
        ],
        "one probe per leaf, carrying just its asked pages"
    );
}

#[test]
fn a_request_hint_rides_every_leaf_probe_and_load_of_its_admission() {
    let (kv, mock, _tier) = setup(&hybrid_window(), 40);
    let t = prompt(7, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    mock.0.hints.lock().unwrap().clear();
    let hint = b"peer-3".to_vec();
    let a = kv
        .ask_and_admit(&KvAdmit {
            hint: Some(&hint),
            ..admit(&t, 2, 80)
        })
        .expect("admit from tier");
    assert!(a.load.is_some(), "the tier holds the prompt");
    let seen = mock.0.hints.lock().unwrap().clone();
    assert!(
        seen.iter().any(|(k, _)| *k == "lookup") && seen.iter().any(|(k, _)| *k == "load"),
        "both a probe and a load were posted: {seen:?}"
    );
    assert!(
        seen.iter()
            .all(|(_, h)| h.as_deref() == Some(hint.as_slice())),
        "every leaf's probe and load carries the request's hint: {seen:?}"
    );
}

/// The calls a hinted admission makes, each with its leaf, hashes and page
/// indices, after checking every call names one ascending index per hash and
/// that every call agrees on which hash sits at an index.
type IndexedCall = (&'static str, u16, Vec<u64>, Vec<u32>);

fn hinted_admission(kv: &UnifiedKvCache, mock: &Mock, tokens: &[u32]) -> Vec<IndexedCall> {
    mock.0.page_indices.lock().unwrap().clear();
    let hint = b"peer-3".to_vec();
    kv.ask_and_admit(&KvAdmit {
        hint: Some(&hint),
        ..admit(tokens, 2, 80)
    })
    .expect("admit");

    let seen = mock.0.page_indices.lock().unwrap().clone();
    let mut at: HashMap<u32, u64> = HashMap::new();
    for (call, leaf, hashes, indices) in &seen {
        assert_eq!(
            hashes.len(),
            indices.len(),
            "{call} {leaf}: one index per hash"
        );
        assert!(
            indices.is_sorted_by(|a, b| a < b),
            "{call} {leaf}: ascending {indices:?}"
        );
        for (hash, index) in hashes.iter().zip(indices) {
            assert_eq!(
                *at.entry(*index).or_insert(*hash),
                *hash,
                "{call} {leaf}: page {index} names another hash than an earlier call"
            );
        }
    }
    seen
}

/// The page indices of `leaf`'s hinted probes.
fn probed(seen: &[IndexedCall], leaf: u16) -> Vec<Vec<u32>> {
    seen.iter()
        .filter(|(call, l, _, _)| *call == "lookup" && *l == leaf)
        .map(|(_, _, _, indices)| indices.clone())
        .collect()
}

/// A hinted probe and load name each hash's page index in the request's chain.
/// With the device wiped, the full leaf asks from the chain root.
#[test]
fn a_hinted_probe_and_load_carry_each_hash_page_index() {
    let (kv, mock, _tier) = setup(&hybrid_window(), 40);
    let t = prompt(7, 4, 3);
    saved_then_wiped(&kv, &mock, &t);

    let seen = hinted_admission(&kv, &mock, &t);

    assert!(
        seen.iter().any(|(call, ..)| *call == "load"),
        "the tier holds the prompt, so a load was posted: {seen:?}"
    );
    let cap = u32::try_from((t.len() - 1) / PAGE).unwrap();
    assert_eq!(
        probed(&seen, leaf_of(&kv, "kv")),
        [(0..cap).collect::<Vec<_>>()]
    );
}

/// A lookup is asked ahead of its admission, by which time a page on the
/// device now may be evicted, so the full leaf's probe starts at the root even
/// with a leading run on the device.
#[test]
fn a_lookup_asked_ahead_of_admission_probes_the_device_prefix_too() {
    let (kv, mock, _tier) = setup(&hybrid_window(), 40);
    let t = prompt(7, 4, 3);
    kv.ask_and_admit(&admit(&t, 1, t.len() as u32))
        .expect("admit");
    prefill(&kv, 1, &t, t.len() as u32, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    let longer = prompt(7, 6, 3);
    assert_eq!(
        longer[..t.len()],
        t[..],
        "the longer prompt extends the first"
    );

    let seen = hinted_admission(&kv, &mock, &longer);

    let cap = u32::try_from((longer.len() - 1) / PAGE).unwrap();
    assert_eq!(
        probed(&seen, leaf_of(&kv, "kv")),
        [(0..cap).collect::<Vec<_>>()]
    );
}

// ---- save -------------------------------------------------------------------

#[test]
fn saves_post_one_batch_per_leaf_and_register_only_after_landing() {
    let (kv, mock, tier) = setup(&hybrid_window(), 40);
    let t = prompt(1, 4, 3);
    kv.ask_and_admit(&admit(&t, 1, t.len() as u32))
        .expect("admit");
    prefill(&kv, 1, &t, t.len() as u32, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    let saves = mock.saves();
    let mut leaves: Vec<u16> = saves
        .iter()
        .map(|c| match c {
            Call::Save { leaf, hashes, src } => {
                assert_eq!(hashes.len(), src.len());
                assert_eq!(
                    hashes.iter().collect::<HashSet<_>>().len(),
                    hashes.len(),
                    "a page is saved once"
                );
                *leaf
            }
            _ => unreachable!(),
        })
        .collect();
    let n = leaves.len();
    leaves.sort_unstable();
    leaves.dedup();
    assert_eq!(leaves.len(), n, "one coalesced batch per leaf per step");
    assert!(
        leaves.contains(&leaf_of(&kv, "kv")),
        "the full leaf saves its pages"
    );
    // The D2H is in flight: nothing is visible to a lookup yet, and the pages
    // stay pinned (SAVING) until it lands.
    assert!(mock.blocks().is_empty(), "publish only after landing");
    assert!(tier.in_flight().1 > 0);
    kv.poll();
    assert!(
        tier.in_flight().1 > 0,
        "still pinned: the D2H has not landed"
    );
    mock.land_saves();
    kv.poll();
    assert!(!mock.blocks().is_empty(), "landed blocks are registered");
    assert_eq!(tier.in_flight().1, 0);
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

/// A dKV store with no rung group holds no recurrent state
/// (`LeafTier::rung_saves`), so a hybrid's published rungs are never
/// saved to it and its lookups are never asked for one: only the full leaf's
/// pages reach the store.
#[test]
fn a_hybrid_publishes_no_rung_to_the_dkv_leaf_tier() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let (kv, mock, tier) = setup(&ts, 60);
    assert!(
        !tier.rung_saves().holds(),
        "a store with no rung group holds no recurrent state"
    );
    // 64 tokens: the prompt ends on a page boundary, so a rung publishes at
    // its full depth when the one forward retires.
    let t = prompt(4, 4, 0);
    saved_then_wiped(&kv, &mock, &t);
    let saved: HashSet<u16> = mock
        .saves()
        .into_iter()
        .filter_map(|c| match c {
            Call::Save { leaf, .. } => Some(leaf),
            _ => None,
        })
        .collect();
    assert_eq!(
        saved,
        HashSet::from([leaf_of(&kv, "kv")]),
        "only the full leaf's pages are saved"
    );
    // Every lookup of this run asks dKV about the full leaf only: no rung is
    // in it, so none is ever asked for.
    kv.ask_and_admit(&admit(&t, 2, 64)).expect("admit");
    let asked: HashSet<u16> = mock
        .calls()
        .into_iter()
        .filter_map(|c| match c {
            Call::Lookup { leaf, .. } => Some(leaf),
            _ => None,
        })
        .collect();
    assert_eq!(asked, HashSet::from([leaf_of(&kv, "kv")]));
}

/// Attaching a store that takes only the deepest generated rung reaches every
/// engine: neither the prompt-end rung nor a decode rung is saved as it
/// publishes, not even by the save-before-evict pass each step runs, and at
/// release the deepest decode rung is, both coupled pages, while the prompt-end
/// one it superseded is not. Detaching clears it.
#[test]
fn a_deepest_only_dkv_store_gets_only_the_deepest_rung_at_release() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let (kv, mock, _tier) = setup_with_rungs(&ts, 60);
    kv.with_engine(0, |e| {
        assert_eq!(e.tier_rung_saves(), RungSaves::PromptAndDeepestGenerated);
    });
    let (conv, state) = (leaf_of(&kv, "conv"), leaf_of(&kv, "state"));
    let rung_saves = |mock: &Mock| -> Vec<(u16, Vec<u64>)> {
        mock.saves()
            .into_iter()
            .filter_map(|c| match c {
                Call::Save { leaf, hashes, .. } if leaf == conv || leaf == state => {
                    Some((leaf, hashes))
                }
                _ => None,
            })
            .collect()
    };
    // 69 tokens, prefilled to the prompt-end boundary (page 4) and then the
    // tail, so the prompt-end rung publishes at depth 4.
    let mut t = prompt(9, 4, 5);
    kv.ask_and_admit(&admit(&t, 1, 64)).expect("admit");
    chunk(&kv, 1, &t, 0, 64, 1);
    chunk(&kv, 1, &t, 64, 69, 2);
    kv.flush_saves();
    let keys = |t: &[u32]| -> Vec<u64> {
        page_hash::hash_pages(
            &t.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(),
            PAGE,
            PageKey::UNCOMMITTED,
        )
        .iter()
        .map(|k| k.as_u64())
        .collect()
    };
    assert!(
        rung_saves(&mock).is_empty(),
        "the prompt-end rung waits for release"
    );
    mock.land_saves();
    kv.poll();
    // Decode to 109 tokens: decode rungs at depths 5 and 6.
    for forward in 3..43 {
        decode(&kv, 1, &mut t, forward);
        kv.flush_saves();
    }
    assert!(rung_saves(&mock).is_empty(), "no rung before release");
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    let all = keys(&t);
    assert_eq!(
        rung_saves(&mock),
        [(conv, vec![all[5]]), (state, vec![all[5]])],
        "only the deepest decode rung is saved at release"
    );
    kv.with_engine(0, |e| check_invariants(e).expect("invariants"));
    kv.detach_tier();
    kv.with_engine(0, |e| assert_eq!(e.tier_rung_saves(), RungSaves::None));
}

// ---- load -------------------------------------------------------------------

#[test]
fn a_tier_hit_loads_per_leaf_into_the_planned_landing_pages_and_lands() {
    let (kv, mock, tier) = setup(&hybrid_window(), 40);
    let t = prompt(2, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    let a = kv
        .ask_and_admit(&admit(&t, 2, 80))
        .expect("admit from tier");
    let load = a.load.expect("a tier hit plans a load");
    assert!(a.cached_tokens > 0);
    let loads = mock.loads();
    assert!(!loads.is_empty());
    for c in &loads {
        let Call::Load { leaf, hashes, dst } = c else {
            unreachable!()
        };
        // The connector is told exactly the plan's pages and landing ids.
        let items: Vec<_> = load.items.iter().filter(|i| i.leaf.0 == *leaf).collect();
        assert_eq!(
            hashes,
            &items.iter().map(|i| i.key.as_u64()).collect::<Vec<_>>()
        );
        assert_eq!(dst, &items.iter().map(|i| i.dst).collect::<Vec<_>>());
    }
    let posted_pages: usize = loads
        .iter()
        .map(|c| match c {
            Call::Load { dst, .. } => dst.len(),
            _ => 0,
        })
        .sum();
    assert_eq!(
        posted_pages,
        load.items.len(),
        "every planned page is posted"
    );
    // Cordon: not landed, cannot grow.
    assert!(kv.poll().landed.is_empty());
    assert_eq!(
        kv.grow(RequestId(2), 80, 0),
        Err(KvGrowError::Loading(RequestId(2)))
    );
    mock.land_loads();
    assert_eq!(kv.poll().landed, vec![RequestId(2)]);
    assert_eq!(tier.in_flight().0, 0);
    kv.grow(RequestId(2), 80, a.cached_tokens)
        .expect("active after the load lands");
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

#[test]
fn a_failed_load_rolls_back_and_returns_the_id_to_recompute() {
    let (kv, mock, tier) = setup(&hybrid_window(), 40);
    let t = prompt(3, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    let a = kv
        .ask_and_admit(&admit(&t, 2, 80))
        .expect("admit from tier");
    assert!(a.load.is_some());
    let nloads = mock.loads().len();
    assert!(nloads >= 2, "the hybrid posts a load per leaf: {nloads}");
    // One leaf's transfer fails; the sibling is still in flight.
    let first_leaf = match &mock.loads()[0] {
        Call::Load { leaf, .. } => *leaf,
        _ => unreachable!(),
    };
    mock.drive(
        |c| matches!(c, Call::Load { leaf, .. } if *leaf == first_leaf),
        HandleState::Failed,
    );
    let ev = kv.poll();
    assert!(
        ev.failed.is_empty() && ev.landed.is_empty(),
        "retained until every handle is terminal"
    );
    assert_eq!(tier.in_flight().0, 1);
    mock.drive(|c| matches!(c, Call::Load { .. }), HandleState::Landed);
    let ev = kv.poll();
    assert_eq!(
        ev.failed,
        vec![(RequestId(2), 0)],
        "recompute from the local depth"
    );
    assert_eq!(tier.in_flight().0, 0);
    // The request is Active again and recomputes the whole prompt.
    prefill(&kv, 2, &t, 80, 2);
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

/// dKV posts only the leading run of one leaf's load: once the posted pages
/// land, the request keeps the joint depth they reach and recomputes the rest.
#[test]
fn a_short_load_keeps_its_landed_run_and_recomputes_the_rest() {
    let ts = TestSpec::new().full("kv", 1).full("pad", 2);
    let (kv, mock, tier) = setup(&ts, 40);
    let t = prompt(5, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    let pad = leaf_of(&kv, "pad");
    mock.0.short_loads.lock().unwrap().insert(pad, 2);
    let a = kv
        .ask_and_admit(&admit(&t, 2, 80))
        .expect("admit from tier");
    assert_eq!(a.cached_tokens, 4 * PAGE as u32);
    mock.land_loads();
    let ev = kv.poll();
    assert_eq!(
        ev.failed,
        vec![(RequestId(2), 2 * PAGE as u32)],
        "recompute from the depth both leaves landed"
    );
    assert_eq!(tier.in_flight().0, 0);
    chunk(&kv, 2, &t, 2 * PAGE as u32, 80, 2);
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

/// The leaf posted first comes back short: the later leaf still posts its
/// pages below that leaf's run, and the request keeps the depth both reach.
#[test]
fn a_short_first_leaf_keeps_the_depth_every_leaf_reaches() {
    let ts = TestSpec::new().full("kv", 1).full("pad", 2);
    let (kv, mock, tier) = setup(&ts, 40);
    let t = prompt(6, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    let first = leaf_of(&kv, "kv");
    mock.0.short_loads.lock().unwrap().insert(first, 2);
    let a = kv
        .ask_and_admit(&admit(&t, 2, 80))
        .expect("admit from tier");
    assert_eq!(a.cached_tokens, 4 * PAGE as u32);
    mock.land_loads();
    let ev = kv.poll();
    assert_eq!(
        ev.failed,
        vec![(RequestId(2), 2 * PAGE as u32)],
        "recompute from the depth both leaves landed"
    );
    assert_eq!(tier.in_flight().0, 0);
    chunk(&kv, 2, &t, 2 * PAGE as u32, 80, 2);
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

#[test]
fn the_cordon_deadline_rolls_back_at_once_and_pages_drain_before_free() {
    let (kv, mock, tier) = setup(&hybrid_window(), 40);
    let t = prompt(4, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    let a = kv
        .ask_and_admit(&admit(&t, 2, 80))
        .expect("admit from tier");
    assert!(a.load.is_some());
    // Far past the cordon deadline, with the transfer still pending.
    kv.with_engine(0, |e| e.tier_tick(1_000_000));
    let ev = kv.poll();
    assert_eq!(ev.failed, vec![(RequestId(2), 0)], "rolled back at once");
    // The landing pages stay pinned and tracked while the handle is live.
    assert_eq!(tier.in_flight().0, 1);
    assert!(held(&kv) > 0, "landing pages are held until terminal");
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants while draining");
    });
    // A late completion drains it: the pins are gone and the content (valid)
    // is published for the next request.
    mock.land_loads();
    kv.poll();
    assert_eq!(tier.in_flight().0, 0);
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants after the drain");
    });
}

#[test]
fn a_breaker_open_lookup_is_a_miss_and_a_refused_post_fails_the_load() {
    let (kv, mock, tier) = setup(&hybrid_window(), 40);
    let t = prompt(5, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    // Unanswered lookups: served as a miss, nothing posted.
    mock.set_mode(Mode::Unanswered);
    let a = kv.ask_and_admit(&admit(&t, 2, 80)).expect("admit");
    assert_eq!((a.cached_tokens, a.load.is_some()), (0, false));
    assert!(mock.loads().is_empty());
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    // A refused post: the load fails at the next poll with nothing in flight.
    mock.set_mode(Mode::RefuseLoads);
    let a = kv.ask_and_admit(&admit(&t, 3, 80)).expect("admit");
    assert!(a.load.is_some());
    let ev = kv.poll();
    assert_eq!(ev.failed, vec![(RequestId(3), 0)]);
    assert_eq!(tier.in_flight().0, 0);
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

// ---- recurrent rungs --------------------------------------------------------

/// A padded leaf saves and restores through the tier by the same page ids; the
/// connector moves `stride` bytes at `id * stride`, so every saved and loaded
/// id's whole stride lies inside its leaf unit, up to the last page of the pool.
#[test]
fn a_padded_leaf_saves_and_restores_whole_strides_inside_its_unit() {
    let ts = TestSpec::new()
        .full("packed", 5)
        .full_bytes("padded", 7_360_512)
        .stride_aligned()
        .padding(0.1)
        .max_batch(3);
    let kv = UnifiedKvCache::for_test_padded(ts.spec(), ts.pool_bytes(40), 0.1);
    let mock = Mock::default();
    let tier = Arc::new(LeafTier::new(
        mock.clone(),
        cacheable_mask(&kv.fabric_layout()),
    ));
    kv.attach_tier(tier);
    let units = kv.fabric_layout().leaves;
    let t = prompt(2, 4, 3);
    saved_then_wiped(&kv, &mock, &t);
    let a = kv
        .ask_and_admit(&admit(&t, 2, 80))
        .expect("admit from tier");
    assert!(
        a.load.is_some() && a.cached_tokens > 0,
        "a padded page restores"
    );
    let fits = |leaf: u16, ids: &[u32]| {
        let u = &units[usize::from(leaf)];
        assert_eq!(u.page_bytes, if leaf == 1 { 7_536_640 } else { 5 << 20 });
        for &id in ids {
            assert!(
                (u64::from(id) + 1) * u.page_bytes <= u.len,
                "leaf {leaf} page {id} ends past its unit"
            );
        }
    };
    let mut padded_pages = 0;
    for c in mock.saves().into_iter().chain(mock.loads()) {
        match c {
            Call::Save { leaf, src: ids, .. } | Call::Load { leaf, dst: ids, .. } => {
                fits(leaf, &ids);
                padded_pages += usize::from(leaf == 1) * ids.len();
            }
            Call::Lookup { .. } | Call::Touch { .. } => {}
        }
    }
    assert!(padded_pages > 0, "the padded leaf moved pages");
    // The last page of the leaf also fits: its end is the unit's end.
    let u = &units[1];
    assert_eq!(u.blocks * u.page_bytes, u.len);
    mock.land_loads();
    assert_eq!(kv.poll().landed, vec![RequestId(2)]);
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

// ---- recency touches --------------------------------------------------------

/// The hashes of every save posted for `leaf`, in post order.
fn saved_hashes(mock: &Mock, leaf: u16) -> Vec<u64> {
    mock.saves()
        .into_iter()
        .filter_map(|c| match c {
            Call::Save {
                leaf: l, hashes, ..
            } if l == leaf => Some(hashes),
            _ => None,
        })
        .flatten()
        .collect()
}

/// A released request touches each leaf's sequence root first, but only once
/// the saves of its pages have registered (CLIN-1893), and a request served
/// by a load also touches the instance that granted it.
#[test]
fn a_release_touches_its_sequence_after_its_saves_and_at_its_load_source() {
    let (kv, mock, _tier) = setup(&TestSpec::new().full("kv", 1).max_batch(3), 40);
    let kv_leaf = leaf_of(&kv, "kv");
    let t = prompt(7, 4, 3);
    kv.ask_and_admit(&admit(&t, 1, t.len() as u32))
        .expect("admit");
    prefill(&kv, 1, &t, t.len() as u32, 1);
    drop(kv.release(RequestId(1), KvRelease::Finish));
    kv.flush_saves();
    kv.poll();
    assert!(mock.touches().is_empty(), "the touch waits for its saves");
    mock.land_saves();
    kv.poll();
    let sequence = saved_hashes(&mock, kv_leaf);
    assert_eq!(sequence.len(), 4);
    assert_eq!(
        mock.touches(),
        vec![Call::Touch {
            leaf: kv_leaf,
            hashes: sequence.clone(),
            sources: Vec::new(),
        }]
    );

    kv.reset_prefix_cache();
    *mock.0.load_source.lock().unwrap() = Some(Arc::new(DkvSource {
        instance_name: "peer".to_owned(),
        ..DkvSource::default()
    }));
    let a = kv
        .ask_and_admit(&admit(&t, 2, t.len() as u32))
        .expect("admit from tier");
    assert!(a.load.is_some());
    mock.land_loads();
    assert_eq!(kv.poll().landed, vec![RequestId(2)]);
    drop(kv.release(RequestId(2), KvRelease::Finish));
    kv.poll();
    assert_eq!(
        mock.touches().last(),
        Some(&Call::Touch {
            leaf: kv_leaf,
            hashes: sequence,
            sources: vec!["peer".to_owned()],
        }),
        "a hit request touches its whole sequence, here and at its grantor"
    );
    kv.with_engine(0, |e| {
        check_invariants(e).expect("invariants");
    });
}

// ---- decode context parallelism (MODELS-1720) -------------------------------

/// Under decode context parallelism the pool's page is the logical page,
/// `dcp` device pages of 128 rows (one per rank), so the tier sees exactly
/// one block per logical page per leaf, in every path: a save keys and
/// moves each complete logical page once and never the partial last one,
/// the keys are the prefix chain over logical pages, and a re-admission
/// probes those same keys and loads each into one landing page id, which the
/// connector addresses as one device page on each rank.
#[test]
fn a_dcp_cache_moves_one_block_per_logical_page_in_every_path() {
    use engine_core::pipeline_artifact::test_support::glm_5_3_nvfp4;
    for (id, model, dcp) in [
        ("DCP8-I128", glm_5_3_nvfp4(8, 128), 8),
        ("DCP4", glm_5_3_nvfp4(4, 1), 4),
    ] {
        let bounds = engine_kv::LayoutBounds {
            n_devices: 8,
            prefix_caching: true,
            ..engine_kv::LayoutBounds::for_test(16_384, 8)
        };
        let (derived, _) = engine_kv::artifact::derive_layout(&model, &bounds).expect("derives");
        let kv = UnifiedKvCache::from_derived(derived, None, 4_000_000_000, 0).expect("plans");
        let layout = kv.fabric_layout();
        let page = layout.page_size as usize;
        assert_eq!(page, 128 * dcp, "{id}: the logical page");
        let mock = Mock::default();
        let tier = Arc::new(LeafTier::new(mock.clone(), cacheable_mask(&layout)));
        kv.attach_tier(tier.clone());
        let cacheable: HashSet<u16> = engine_dkv::fabric_glue::leaf_units(&layout)
            .iter()
            .map(|u| u.leaf)
            .collect();

        // two and a half logical pages
        let t: Vec<u32> = (0..2 * page + page / 2)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761) % 100_000)
            .collect();
        let chain: Vec<u64> = page_hash::hash_pages(
            &t.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(),
            page,
            PageKey::UNCOMMITTED,
        )
        .iter()
        .map(|k| k.as_u64())
        .collect();
        assert_eq!(chain.len(), 2, "{id}: the partial page has no key");

        saved_then_wiped(&kv, &mock, &t);
        let mut saved: HashMap<u16, Vec<u64>> = HashMap::new();
        for c in mock.saves() {
            let Call::Save { leaf, hashes, src } = c else {
                unreachable!()
            };
            assert_eq!(hashes.len(), src.len(), "{id}: one page id per block");
            saved.entry(leaf).or_default().extend(hashes);
        }
        assert_eq!(
            saved.keys().copied().collect::<HashSet<_>>(),
            cacheable,
            "{id}: every cacheable leaf saves"
        );
        for (leaf, hashes) in &saved {
            assert_eq!(
                hashes, &chain,
                "{id}: leaf {leaf} saves the complete logical pages, keyed by the chain"
            );
        }

        let a = kv
            .ask_and_admit(&admit(&t, 2, t.len() as u32))
            .expect("admit from tier");
        let load = a.load.expect("a tier hit plans a load");
        assert_eq!(a.cached_tokens as usize, 2 * page, "{id}: both pages hit");
        let loads = mock.loads();
        assert_eq!(loads.len(), cacheable.len(), "{id}: one load per leaf");
        for c in &loads {
            let Call::Load { leaf, hashes, dst } = c else {
                unreachable!()
            };
            assert_eq!(hashes, &chain, "{id}: leaf {leaf} loads the chain");
            assert_eq!(dst.len(), 2, "{id}: one landing page per logical page");
            let planned: Vec<u32> = load
                .items
                .iter()
                .filter(|i| i.leaf.0 == *leaf)
                .map(|i| i.dst)
                .collect();
            assert_eq!(dst, &planned);
        }
        mock.land_loads();
        assert_eq!(kv.poll().landed, vec![RequestId(2)], "{id}");
        assert_eq!(tier.in_flight().0, 0);
    }
}
