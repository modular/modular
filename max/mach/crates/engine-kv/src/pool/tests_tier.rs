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
//! Tier planning against a mock backend: lookup rounds, write-through, cordon,
//! deferred publish, failed-load rollback, deadline, retain-until-terminal,
//! drain-before-free, breaker-open misses, window and rung presence,
//! save-before-evict and stage reconciliation.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use page_hash::{MediaHashSpan, PageKey};

use super::{
    evict::Bucket,
    hit::{LeafRule, RuleKind, joint_hit},
    request::{GrowError, Release},
    slab::PageState,
    spec::{LeafId, LittleId, ReqId},
    testing::{Sim, Tag, TestSpec, family_prompt},
    tests_engine::{PAGE, prompt, r, run_and_finish},
    tier::{Event, RungSaves, TierBits, TierPresence},
};

const KV: LeafId = LeafId(0);
const PAD: LeafId = LeafId(1);

fn spec2() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_seq_len(128)
}

pub(super) fn tiered(ts: &TestSpec, m: u64) -> Sim {
    let mut s = Sim::new(ts, m);
    s.attach_tier();
    s
}

/// [`tiered`] with a tier that holds recurrent state, so rungs are asked for,
/// saved and loaded. dKV attaches without the capability and keeps its
/// `recurrent_leaves_never_reach_the_tier` behavior.
fn rung_tiered(ts: &TestSpec, m: u64) -> Sim {
    let mut s = Sim::new(ts, m);
    s.attach_tier();
    s.eng.set_tier_rung_saves(RungSaves::Every);
    s
}

/// [`tiered`] in the connector-only hit mode
/// (`MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE`, the smoke harness's
/// mode for every KV-connector recipe): a device-resident page is still
/// saved to the tier but serves no hit, so every hit is forced through it.
fn forced_tiered(ts: &TestSpec, m: u64, holds_recurrent: bool) -> Sim {
    let mut s = Sim::with_engine(ts.engine_with(
        m,
        super::EngineConfig {
            only_tier_hits: true,
            ..super::EngineConfig::default()
        },
    ));
    s.attach_tier();
    s.eng.set_tier_rung_saves(if holds_recurrent {
        RungSaves::Every
    } else {
        RungSaves::None
    });
    s
}

/// kv 1 MiB plus the coupled conv 1 MiB + state 2 MiB pair: `H` = 2 MiB,
/// ratios 2, 2, 1 and a derived rung period `R = 3` pages.
fn hybrid() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
}

/// A finishes with its pages saved in the tier; the local cache is then dropped.
pub(super) fn saved_then_wiped(s: &mut Sim, t: &[u32]) {
    s.admit(r(1), t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.reset();
    s.check().unwrap();
}

#[test]
fn write_through_pins_pages_until_the_save_lands() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(1, 3, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    // 3 committed pages in each of two leaves are staged and pinned.
    assert_eq!(s.eng.stats().saves_posted, 6);
    assert_eq!(s.eng.tier_in_flight(), (0, 6));
    s.check().unwrap();
    let req = s.eng.request(r(1)).unwrap();
    let page0 = req.slots[KV.index()].pages[0];
    assert!(s.eng.pool().meta(KV, page0).tier.contains(TierBits::SAVING));
    s.finish_saves(true);
    assert_eq!(s.eng.tier_in_flight(), (0, 0));
    let m = s.eng.pool().meta(KV, page0);
    assert!(m.tier.contains(TierBits::SAVED) && !m.tier.contains(TierBits::SAVING));
    s.check().unwrap();
    // The same page is never staged twice.
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert_eq!(s.eng.stats().saves_posted, 6);
}

#[test]
fn a_failed_save_releases_the_pin_without_marking_the_page_saved() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(2, 3, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(false);
    let page0 = s.eng.request(r(1)).unwrap().slots[KV.index()].pages[0];
    let m = s.eng.pool().meta(KV, page0);
    assert!(!m.tier.contains(TierBits::SAVED) && !m.tier.contains(TierBits::SAVING));
    assert_eq!(m.pins, 0);
    s.check().unwrap();
}

#[test]
fn tier_saved_status_does_not_override_release_lru() {
    let mut s = tiered(&spec2(), 30);
    s.eng.set_tier(true, false);
    run_and_finish(&mut s, r(1), &prompt(3, 3, 1), 32);
    s.eng.set_tier(true, true);
    run_and_finish(&mut s, r(2), &prompt(4, 3, 1), 32);
    s.finish_saves(true);
    let first = s.eng.pool().lowest_evictable(KV).unwrap();
    assert!(
        first.unsaved,
        "the older unsaved prefix precedes the newer saved prefix"
    );
    s.check().unwrap();
}

#[test]
fn eviction_saves_stage_the_next_victims_that_are_not_yet_saved() {
    let mut s = tiered(&spec2(), 30);
    s.eng.set_tier(true, false); // the breaker is open while the pages are written
    run_and_finish(&mut s, r(1), &prompt(5, 3, 1), 32);
    assert_eq!(s.eng.stats().saves_posted, 0);
    s.eng.set_tier(true, true);
    let n = s.eng.stage_eviction_saves(8);
    s.sync();
    assert_eq!(n, 6);
    // Pinned pages are not eviction candidates until the saves land.
    assert!(s.eng.pool().evictable_pages(KV).next().is_none());
    s.check().unwrap();
    s.finish_saves(true);
    assert_eq!(s.eng.pool().evictable_pages(KV).count(), 3);
    assert!(s.eng.pool().evictable_pages(KV).all(|k| !k.unsaved));
    s.check().unwrap();
}

#[test]
fn pinned_pages_are_never_evicted_or_retyped_under_pressure() {
    let mut s = tiered(&spec2(), 14);
    run_and_finish(&mut s, r(1), &prompt(6, 3, 1), 32);
    // saves still in flight: every committed page is pinned.
    assert_eq!(s.eng.tier_in_flight().1, 6);
    // Take everything the allocator can give.
    let mut got = Vec::new();
    for leaf in [KV, PAD] {
        while let Ok(id) = s.eng.alloc_page(leaf) {
            got.push((leaf, id));
        }
    }
    let lease = s.eng.new_lease(got);
    s.leases.push(lease);
    // Pinned pages survived: still published, still held by their pin.
    let keys = s.eng.chain_keys(&prompt(6, 3, 1), &[], 3);
    for k in &keys {
        let n = s.eng.chain().lookup(*k).expect("node survives");
        for leaf in [KV, PAD] {
            let id = s
                .eng
                .chain()
                .node(n)
                .local_page(leaf)
                .expect("pinned page survives");
            assert_eq!(s.eng.pool().meta(leaf, id).state, PageState::Active);
        }
    }
    s.check().unwrap();
    // Once the saves land, the pages are evictable again.
    s.finish_saves(true);
    s.drop_all_leases();
    s.check().unwrap();
}

/// A page marked restored (an import whose exporter restored it from the
/// tier) is never staged for a save, and stays restored once cached.
#[test]
fn eviction_saves_skip_pages_marked_restored() {
    let mut s = tiered(&spec2(), 30);
    s.eng.set_tier(true, false);
    let t = prompt(5, 3, 1);
    s.admit(r(1), &t, &[], 32).expect("admit");
    s.prefill(r(1), 32).expect("prefill");
    for page in 0..3 {
        s.eng.mark_restored(r(1), KV, page);
        assert!(s.eng.page_restored(r(1), KV, page));
        assert!(!s.eng.page_restored(r(1), PAD, page));
    }
    s.release(r(1), Release::Finish).expect("release");
    s.drop_all_leases();
    s.check().unwrap();
    s.eng.set_tier(true, true);
    let n = s.eng.stage_eviction_saves(8);
    s.sync();
    assert_eq!(n, 3, "only the pad leaf's pages are saved");
    assert!(s.eng.pool().evictable_pages(KV).all(|k| !k.unsaved));
    s.finish_saves(true);
    s.check().unwrap();
}

#[test]
fn a_tier_hit_loads_into_pinned_unpublished_pages_then_publishes_on_landing() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(7, 4, 3);
    saved_then_wiped(&mut s, &t);
    assert!(s.eng.chain().is_empty());
    let q = s.eng.tier_query(&s.eng.keys_of(&t, &[]), t.len());
    assert_eq!(
        q.asks.len(),
        2,
        "both full leaves are asked about the whole chain"
    );
    let adm = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(adm.cached_tokens, 4 * PAGE as u32);
    let plan = adm.load.clone().expect("a load is posted");
    assert_eq!(plan.items.len(), 8, "4 pages x 2 leaves");
    assert_eq!(s.eng.tier_in_flight().0, 1);
    // Cordon: while loading, nothing is published and the request cannot grow.
    assert!(s.eng.chain().is_empty());
    assert!(matches!(
        s.eng.grow(r(2), 96, 64),
        Err(GrowError::Loading(_))
    ));
    s.check().unwrap();
    s.finish_loads(true);
    assert_eq!(s.events, vec![Event::LoadLanded { req: r(2) }]);
    assert_eq!(s.eng.tier_in_flight(), (0, 0));
    assert_eq!(
        s.eng.hit_pages(&t, &[]),
        4,
        "deferred publish made the pages hittable"
    );
    assert!(
        (0..4).all(|p| s.eng.page_restored(r(2), KV, p)),
        "landed pages are restored, so an export tells its reader not to offload them"
    );
    s.check().unwrap();
    // The request carries on from the hit.
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    assert_eq!(s.eng.stats().prefix_hit_tokens_tier, 64);
}

/// A tier this pool alone fills is asked only for pages it saved: a prompt
/// the device covers, or one never seen, asks for nothing, and a wiped chain
/// is asked about exactly the pages that were saved.
#[test]
fn a_tier_asked_only_for_saved_pages_skips_a_prompt_never_saved() {
    let mut s = tiered(&spec2(), 30);
    s.eng.set_tier_asks_saved_only(true);
    let t = prompt(7, 4, 3);
    assert!(
        s.eng
            .tier_query(&s.eng.keys_of(&t, &[]), t.len())
            .asks
            .is_empty(),
        "nothing saved yet"
    );
    // The first two pages were saved; the longer prompt's last two never.
    saved_then_wiped(&mut s, &t[..=2 * PAGE]);
    let q = s.eng.tier_query(&s.eng.keys_of(&t, &[]), t.len());
    assert_eq!(q.asks.len(), 2, "both full leaves");
    assert!(q.asks.iter().all(|a| a.pages == vec![0, 1]), "{:?}", q.asks);
    // A prompt saved whole is asked about every page, as without the filter.
    let u = prompt(8, 4, 3);
    saved_then_wiped(&mut s, &u);
    let q = s.eng.tier_query(&s.eng.keys_of(&u, &[]), u.len());
    assert!(
        q.asks.iter().all(|a| a.pages == vec![0, 1, 2, 3]),
        "{:?}",
        q.asks
    );
    s.eng.set_tier_asks_saved_only(false);
    let other = prompt(9, 4, 3);
    let q = s.eng.tier_query(&s.eng.keys_of(&other, &[]), other.len());
    assert!(
        q.asks.len() == 2 && q.asks.iter().all(|a| a.pages == vec![0, 1, 2, 3]),
        "a shared tier is asked about everything: {:?}",
        q.asks
    );
}

/// A lookup's keys give the joint hit a later admission would claim, without
/// hashing the prompt again: device pages alone, then device pages joined
/// with what the tier reported.
#[test]
fn the_keyed_joint_hit_matches_the_hashed_one() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(8, 4, 3);
    // The device holds the first two of the four pages a hit may cover.
    run_and_finish(&mut s, r(1), &t[..=2 * PAGE], 48);
    let q = s.eng.tier_query(&s.eng.keys_of(&t, &[]), t.len());
    let mut pres = TierPresence::default();
    for leaf in [KV, PAD] {
        for page in 2..4 {
            pres.set(leaf, page);
        }
    }
    for presence in [None, Some(&pres)] {
        assert_eq!(
            s.eng.joint_hit_pages(&q.keys, t.len(), presence),
            s.eng.hit_pages_with(&t, &[], presence).1,
        );
    }
    assert_eq!(s.eng.joint_hit_pages(&q.keys, t.len(), Some(&pres)), 4);
    assert_eq!(s.eng.joint_hit_pages(&q.keys, t.len(), None), 2);
    // Fewer keys than the prompt's pages bound the hit at the keys.
    assert_eq!(s.eng.joint_hit_pages(&q.keys[..1], t.len(), Some(&pres)), 1);
}

#[test]
fn a_failed_load_rolls_back_to_the_surviving_local_depth() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(8, 4, 3);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // Evict local pages from depth 2 on: they stay reachable in the tier.
    let keys = s.eng.chain_keys(&t, &[], 4);
    for p in [3usize, 2] {
        let n = s.eng.chain().lookup(keys[p]).unwrap();
        for leaf in [KV, PAD] {
            let id = s.eng.chain().node(n).local_page(leaf).unwrap();
            s.eng.evict_cached(leaf, id);
        }
    }
    s.sync();
    assert_eq!(
        s.eng.stats().dead_sweep_pages,
        0,
        "tier-saved anchors are not swept"
    );
    assert_eq!(s.eng.hit_pages(&t, &[]), 2);
    let adm = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(adm.cached_tokens, 64, "joint hit through the tier");
    assert_eq!(
        adm.load.as_ref().unwrap().items.len(),
        4,
        "only the missing pages load"
    );
    s.check().unwrap();
    s.finish_loads(false);
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 32
        }]
    );
    s.check().unwrap();
    // The request is Active again, recomputes from depth 2 and fills the holes.
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    assert_eq!(s.eng.stats().load_failures, 1);
}

/// Whether leaf `leaf`'s page `p` of `t` is published in the chain.
fn published(s: &Sim, t: &[u32], leaf: LeafId, p: usize) -> bool {
    let keys = s.eng.chain_keys(t, &[], u32::try_from(p + 1).unwrap());
    s.eng
        .chain()
        .lookup(keys[p])
        .is_some_and(|n| s.eng.chain().node(n).local_page(leaf).is_some())
}

/// A short load keeps the joint depth of what landed: KV lands all four pages
/// and PAD only its first two, so the request resumes from depth 2 with those
/// pages published, and the KV pages past it are released.
#[test]
fn a_short_load_keeps_the_joint_depth_of_what_landed() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(30, 4, 3);
    saved_then_wiped(&mut s, &t);
    let adm = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(adm.cached_tokens, 4 * PAGE as u32);
    s.finish_loads_short(&[(KV, 4), (PAD, 2)]);
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 2 * PAGE as u32
        }]
    );
    assert_eq!(s.eng.request(r(2)).unwrap().hit_pages, 2);
    let keys = s.eng.chain_keys(&t, &[], 2);
    let req = s.eng.request(r(2)).unwrap();
    for leaf in [KV, PAD] {
        for (p, key) in keys.iter().enumerate() {
            let node = s.eng.chain().lookup(*key).unwrap();
            assert_eq!(
                Some(req.slots[leaf.index()].pages[p]),
                s.eng.chain().node(node).local_page(leaf),
                "{leaf:?} page {p} stays held"
            );
        }
    }
    s.check().unwrap();
    assert!((0..2).all(|p| published(&s, &t, KV, p) && published(&s, &t, PAD, p)));
    assert!(
        !published(&s, &t, KV, 2),
        "a landed page past the joint depth is released, not published"
    );
    assert_eq!(s.eng.hit_pages(&t, &[]), 2);
    // The request recomputes from depth 2.
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    let st = s.eng.stats();
    assert_eq!(st.loads_short, 1);
    assert_eq!(
        st.load_failures, 0,
        "a short load that kept pages is no failure"
    );
    assert_eq!(st.landed_pages_dropped, 2, "KV pages 2 and 3");
}

/// A window leaf whose landed run misses the window under every deeper
/// endpoint keeps nothing: the load settles at the local depth, counted as a
/// failure.
#[test]
fn a_short_window_run_settles_at_the_local_depth() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .max_seq_len(256);
    let mut s = tiered(&ts, 60);
    let (kv, w) = (LeafId(0), LeafId(1));
    let t = prompt(33, 8, 3);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.reset();
    let adm = s.admit(r(2), &t, &[], 16).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    // Every KV page lands, but only window page 6 of the 6..8 the endpoint needs.
    s.finish_loads_short(&[(kv, 8), (w, 1)]);
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 0
        }]
    );
    s.check().unwrap();
    s.prefill(r(2), 16).unwrap();
    s.check().unwrap();
    let st = s.eng.stats();
    assert_eq!((st.load_failures, st.loads_short), (1, 0));
    assert_eq!(st.landed_pages_dropped, 9);
}

/// A hybrid's request references a rung only at the tier and local depths, so a
/// load that did not fully land settles at the local depth even when every
/// page arrived.
#[test]
fn a_short_load_of_a_hybrid_settles_at_the_local_rung() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(34, 8, 5);
    let mut s = rung_tiered(&hybrid(), 60);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    let keys = s.eng.chain_keys(&t, &[], 8);
    for p in (3..8).rev() {
        let n = s.eng.chain().lookup(keys[p]).unwrap();
        let id = s.eng.chain().node(n).local_page(kv).unwrap();
        s.eng.evict_cached(kv, id);
    }
    s.sync();
    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    s.finish_loads_short(&[(kv, 5), (conv, 1), (state, 1)]);
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 3 * PAGE as u32
        }]
    );
    s.check().unwrap();
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    assert_eq!(s.eng.stats().load_failures, 1);
}

/// The cordon deadline rolls the request back first; the late short completion
/// then drains the pins and publishes only the leading pages that landed, for
/// the next request.
#[test]
fn a_late_short_load_publishes_only_what_landed() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(35, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.eng.tier_tick(100);
    s.admit(r(2), &t, &[], 64).unwrap();
    s.eng.tier_tick(130);
    s.sync();
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 0
        }]
    );
    s.finish_loads_short(&[(KV, 3), (PAD, 1)]);
    assert_eq!(s.eng.tier_in_flight().0, 0, "the pins are gone");
    s.check().unwrap();
    assert!((0..3).all(|p| published(&s, &t, KV, p)));
    assert!(published(&s, &t, PAD, 0));
    assert!(
        !published(&s, &t, PAD, 1),
        "an unlanded page never publishes"
    );
    assert_eq!(s.eng.hit_pages(&t, &[]), 1);
    assert_eq!(
        s.eng.stats().load_failures,
        1,
        "the deadline counted it; the late completion does not count it again"
    );
}

/// Every shape of short load over the zoo's specs: each leaf lands none, one,
/// all but one or all of its items. The request settles at the reference joint
/// depth of what landed (the local depth for a hybrid), and `check` holds
/// after the settle and after the recompute, so nothing unlanded publishes.
#[test]
fn every_short_load_settles_at_the_reference_depth_of_what_landed() {
    let mut shapes = 0;
    for (name, ts) in super::testing::spec_zoo() {
        let m = super::testing::min_huge_pages(&ts) + 24;
        let t = prompt(40, 5, 3);
        let fresh = || {
            let mut s = rung_tiered(&ts, m);
            saved_then_wiped(&mut s, &t);
            let adm = s.admit(r(2), &t, &[], 64).unwrap();
            (s, adm)
        };
        let (_, adm) = fresh();
        let Some(plan) = adm.load else {
            continue;
        };
        let target = adm.cached_tokens / PAGE as u32;
        let mut leaves: Vec<(LeafId, u32)> = Vec::new();
        for it in &plan.items {
            match leaves.iter_mut().find(|(l, _)| *l == it.leaf) {
                Some((_, n)) => *n += 1,
                None => leaves.push((it.leaf, 1)),
            }
        }
        let choices: Vec<Vec<u32>> = leaves
            .iter()
            .map(|&(_, n)| {
                let mut c = vec![0, 1, n.saturating_sub(1), n];
                c.sort_unstable();
                c.dedup();
                c
            })
            .collect();
        let combos: usize = choices.iter().map(Vec::len).product();
        for mut i in 0..combos {
            let landed: Vec<(LeafId, u32)> = leaves
                .iter()
                .zip(&choices)
                .map(|(&(leaf, _), c)| {
                    let n = c[i % c.len()];
                    i /= c.len();
                    (leaf, n)
                })
                .collect();
            let (mut s, adm) = fresh();
            let items = adm.load.unwrap().items;
            let is_landed = |leaf: LeafId, p: u32| {
                let n = landed.iter().find(|(l, _)| *l == leaf).map_or(0, |e| e.1);
                items
                    .iter()
                    .filter(|it| it.leaf == leaf)
                    .take(n as usize)
                    .any(|it| it.page_index == p)
            };
            let len = u32::try_from(t.len()).expect("len");
            let want = if s.eng.rec_groups.is_empty() {
                super::hit::brute_force_hit(&s.eng.rules, target, len, &is_landed)
            } else {
                0
            };
            s.finish_loads_short(&landed);
            assert_eq!(
                s.events,
                vec![Event::LoadFailed {
                    req: r(2),
                    cached_tokens: want * PAGE as u32
                }],
                "{name}: landed {landed:?} of a {target}-page hit"
            );
            s.check()
                .unwrap_or_else(|v| panic!("{name}: landed {landed:?}: {v}"));
            // The request still holds every page its settled depth needs.
            let req = s.eng.request(r(2)).unwrap();
            for rule in &s.eng.rules {
                if matches!(
                    rule.kind,
                    RuleKind::Full | RuleKind::Window { .. } | RuleKind::PromptEndWindow { .. }
                ) {
                    for p in super::hit::needed_range(rule.kind, want, len) {
                        assert!(
                            req.slots[rule.leaf.index()]
                                .pages
                                .get(p as usize)
                                .is_some_and(|id| !id.is_null()),
                            "{name}: landed {landed:?}: {:?} page {p} under K={want} is not held",
                            rule.leaf
                        );
                    }
                }
            }
            s.prefill(r(2), 32).unwrap();
            s.check()
                .unwrap_or_else(|v| panic!("{name}: landed {landed:?}, recomputed: {v}"));
            shapes += 1;
        }
    }
    assert!(
        shapes > 50,
        "the zoo yields short loads to settle: {shapes}"
    );
}

/// The connector-only hit mode lands every hit page from the tier, the local
/// copies being duplicates, and a short load keeps the same joint depth.
#[test]
fn the_connector_only_mode_keeps_a_short_loads_landed_run() {
    let mut s = forced_tiered(&spec2(), 30, false);
    let t = prompt(36, 4, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let adm = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(adm.cached_tokens, 4 * PAGE as u32);
    s.finish_loads_short(&[(KV, 3), (PAD, 2)]);
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 2 * PAGE as u32
        }]
    );
    s.check().unwrap();
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    assert_eq!(s.eng.stats().loads_short, 1);
}

#[test]
fn the_cordon_deadline_rolls_the_request_back_but_keeps_the_pages_pinned_until_terminal() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(9, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.eng.tier_tick(100);
    s.admit(r(2), &t, &[], 64).unwrap();
    s.eng.tier_tick(110);
    assert_eq!(s.eng.tier_in_flight().0, 1, "not yet");
    s.eng.tier_tick(130);
    s.sync();
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 0
        }]
    );
    // The request recomputes, but the transfer may still be writing: its landing pages
    // stay pinned and tracked until the handle is terminal.
    assert_eq!(s.eng.tier_in_flight().0, 1);
    let pinned: u64 = s.eng.usage().leaves.iter().map(|l| l.active).sum();
    assert!(pinned >= 6, "landing pages are still held: {pinned}");
    s.check().unwrap();
    // Pressure cannot reuse them: take everything the allocator can give.
    let mut got = Vec::new();
    for leaf in [KV, PAD] {
        while let Ok(id) = s.eng.alloc_page(leaf) {
            got.push((leaf, id));
        }
    }
    let lease = s.eng.new_lease(got);
    s.leases.push(lease);
    s.check().unwrap();
    s.drop_all_leases();
    // The late completion drains the handle: the landed content is valid, so it is
    // published for the next request, and the pins are gone.
    s.finish_loads(true);
    assert_eq!(s.eng.tier_in_flight().0, 0);
    s.check().unwrap();
}

#[test]
fn a_load_is_retained_until_terminal_even_if_its_request_is_cancelled() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(10, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 64).unwrap();
    let lease = s.release(r(2), Release::Cancel).unwrap();
    // The request is gone but its load handle is still tracked, and its landing pages
    // stay pinned: the lease alone cannot free them.
    assert_eq!(s.eng.tier_in_flight().0, 1);
    s.check().unwrap();
    s.eng.drop_lease(lease);
    s.leases.clear();
    s.sync();
    let held: u64 = s.eng.usage().leaves.iter().map(|l| l.active).sum();
    assert_eq!(held, 6, "pins keep the landing pages");
    s.check().unwrap();
    s.finish_loads(true);
    assert_eq!(s.eng.tier_in_flight().0, 0);
    s.check().unwrap();
    // The landed content was valid: the next request hits it.
    assert_eq!(s.eng.hit_pages(&t, &[]), 3);
    let held: u64 = s.eng.usage().leaves.iter().map(|l| l.active).sum();
    assert_eq!(held, 0);
}

#[test]
fn an_orphaned_failed_load_just_frees_its_pages() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(11, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 64).unwrap();
    s.release(r(2), Release::Error);
    s.drop_all_leases();
    s.finish_loads(false);
    s.check().unwrap();
    assert_eq!(
        s.eng.usage().leaves.iter().map(|l| l.active).sum::<u64>(),
        0
    );
    assert!(s.eng.chain().is_empty());
    assert_eq!(s.eng.stats().load_failures, 1, "it kept nothing");
}

fn held(s: &Sim) -> u64 {
    s.eng.usage().leaves.iter().map(|l| l.active).sum()
}

/// A doomed load rolls its request back at once, with no wait for the cordon
/// deadline, and its landing pages stay pinned until the backend reports the
/// load terminal, because the transfer may still write them.
#[test]
fn a_doomed_load_rolls_back_at_once_and_keeps_its_pages_pinned_until_terminal() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(9, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.eng.tier_tick(100);
    let plan = s
        .admit(r(2), &t, &[], 64)
        .unwrap()
        .load
        .expect("a load is posted");
    s.eng.load_doomed(plan.id);
    s.sync();
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 0
        }],
        "rolled back on the doom, not at the deadline"
    );
    assert_eq!(s.eng.tier_in_flight().0, 1, "tracked until terminal");
    s.check().unwrap();
    // Pressure hands no landing page to anyone else.
    let mut got = Vec::new();
    for leaf in [KV, PAD] {
        while let Ok(id) = s.eng.alloc_page(leaf) {
            got.push((leaf, id));
        }
    }
    assert!(
        plan.items
            .iter()
            .all(|it| !got.contains(&(it.leaf, it.dst))),
        "a landing page of a doomed load was handed out"
    );
    let lease = s.eng.new_lease(got);
    s.leases.push(lease);
    s.check().unwrap();
    // The deadline passing later changes nothing, since the request already
    // rolled back.
    s.eng.tier_tick(130);
    s.sync();
    assert_eq!(s.events.len(), 1);
    s.drop_all_leases();
    let before = held(&s);
    s.finish_loads(false);
    assert_eq!(s.eng.tier_in_flight().0, 0);
    assert_eq!(
        before - held(&s),
        plan.items.len() as u64,
        "the terminal report frees every landing page"
    );
    // A second report of the same load frees nothing again.
    let after = held(&s);
    s.eng.load_done(plan.id, false);
    assert_eq!(held(&s), after);
    assert_eq!(s.eng.stats().load_failures, 1, "counted once, at the doom");
    s.check().unwrap();
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
}

/// A doomed load whose transfer later lands frees its pages once and publishes
/// nothing, because its bytes are not trusted, unlike a load past the cordon
/// deadline.
#[test]
fn a_doomed_load_that_later_lands_frees_its_pages_once_and_publishes_nothing() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(9, 3, 3);
    saved_then_wiped(&mut s, &t);
    let plan = s
        .admit(r(2), &t, &[], 64)
        .unwrap()
        .load
        .expect("a load is posted");
    s.eng.load_doomed(plan.id);
    s.sync();
    let before = held(&s);
    // The late completion writes the landing pages and reports them landed.
    s.finish_loads(true);
    assert_eq!(s.eng.tier_in_flight().0, 0);
    assert_eq!(before - held(&s), plan.items.len() as u64);
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 0
        }],
        "the rolled-back request hears nothing more"
    );
    assert!(s.eng.chain().is_empty(), "nothing published");
    assert_eq!(s.eng.hit_pages(&t, &[]), 0);
    s.check().unwrap();
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
}

/// A load doomed after the cordon deadline already rolled its request back
/// publishes nothing when it lands, where it would otherwise publish its landed
/// content, and its failure is counted once.
#[test]
fn a_load_doomed_after_its_deadline_publishes_nothing_when_it_lands() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(9, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.eng.tier_tick(100);
    let plan = s
        .admit(r(2), &t, &[], 64)
        .unwrap()
        .load
        .expect("a load is posted");
    s.eng.tier_tick(130);
    s.eng.load_doomed(plan.id);
    s.sync();
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 0
        }],
        "the doom rolls nothing back twice"
    );
    let before = held(&s);
    s.finish_loads(true);
    assert_eq!(s.eng.tier_in_flight().0, 0);
    assert_eq!(before - held(&s), plan.items.len() as u64);
    assert!(s.eng.chain().is_empty(), "nothing published");
    assert_eq!(s.eng.stats().load_failures, 1);
    s.check().unwrap();
}

/// A load doomed after its request was cancelled publishes nothing when it
/// lands, where an undoomed orphan would publish its landed content.
#[test]
fn a_doomed_orphan_publishes_nothing_when_it_lands() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(10, 3, 3);
    saved_then_wiped(&mut s, &t);
    let plan = s
        .admit(r(2), &t, &[], 64)
        .unwrap()
        .load
        .expect("a load is posted");
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    s.eng.load_doomed(plan.id);
    s.sync();
    assert!(s.events.is_empty(), "no request is left to roll back");
    assert_eq!(
        held(&s),
        plan.items.len() as u64,
        "pins keep the landing pages"
    );
    s.finish_loads(true);
    assert_eq!(s.eng.tier_in_flight().0, 0);
    assert_eq!(held(&s), 0);
    assert!(s.eng.chain().is_empty());
    assert_eq!(s.eng.stats().load_failures, 1);
    s.check().unwrap();
}

#[test]
fn an_open_breaker_means_every_lookup_is_a_miss_and_no_saves() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(12, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.tier.breaker_open = true;
    let adm = s.admit(r(2), &t, &[], 64).unwrap();
    assert_eq!(adm.cached_tokens, 0);
    assert!(adm.load.is_none());
    s.eng.set_tier(true, false);
    s.prefill(r(2), 32).unwrap();
    assert_eq!(
        s.eng.stats().saves_posted,
        6,
        "the earlier run's saves only"
    );
    s.check().unwrap();
}

#[test]
fn a_window_only_tier_load_publishes_without_older_hash_entries() {
    let ts = TestSpec::new().window("window", 32, 1).max_seq_len(256);
    let mut s = tiered(&ts, 40);
    let t = prompt(72, 8, 3);
    saved_then_wiped(&mut s, &t);
    assert!(s.eng.chain().is_empty());
    let admitted = s.admit(r(2), &t, &[], 16).unwrap();
    assert_eq!(admitted.cached_tokens, 8 * PAGE as u32);
    let load = admitted.load.unwrap();
    assert_eq!(load.items.len(), 2, "only the endpoint window is needed");
    s.finish_loads(true);
    assert_eq!(s.eng.hit_pages(&t, &[]), 8);
    s.check().unwrap();
}

#[test]
fn simultaneous_window_loads_deduplicate_at_retirement() {
    let ts = TestSpec::new().window("window", 32, 1).max_seq_len(256);
    let mut s = tiered(&ts, 40);
    let t = prompt(73, 8, 3);
    saved_then_wiped(&mut s, &t);
    let first = s.admit(r(2), &t, &[], 16).unwrap().load.unwrap();
    let second = s.admit(r(3), &t, &[], 16).unwrap().load.unwrap();
    let a = &first.items[0];
    let b = second
        .items
        .iter()
        .find(|it| it.page_index == a.page_index)
        .unwrap();
    assert_ne!(a.dst, b.dst);
    s.finish_loads(true);
    assert_eq!(
        s.eng.request(r(3)).unwrap().slots[KV.index()].pages[b.page_index as usize],
        b.dst
    );
    s.decode(r(3), 1).unwrap();
    assert_eq!(
        s.eng.request(r(3)).unwrap().slots[KV.index()].pages[b.page_index as usize],
        a.dst
    );
    s.check().unwrap();
}

#[test]
fn window_leaves_hit_through_the_tier_on_their_anchor_windows() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .max_seq_len(256);
    let mut s = tiered(&ts, 60);
    let (kv, w) = (LeafId(0), LeafId(1));
    let t = prompt(13, 8, 3);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.reset();
    // Endpoint 8 needs window pages 6 and 7, both in anchor windows (p mod 4 >= 2).
    let adm = s.admit(r(2), &t, &[], 16).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    let plan = adm.load.unwrap();
    let kv_items = plan.items.iter().filter(|i| i.leaf == kv).count();
    let w_items: Vec<u32> = plan
        .items
        .iter()
        .filter(|i| i.leaf == w)
        .map(|i| i.page_index)
        .collect();
    assert_eq!(kv_items, 8);
    assert_eq!(w_items, vec![6, 7], "a window leaf loads only its tail");
    s.finish_loads(true);
    s.check().unwrap();
}

#[test]
fn a_tier_hit_restores_shared_pages_and_replays_a_private_window() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("private", 32, 1)
        .private_window()
        .max_seq_len(256);
    let mut s = tiered(&ts, 60);
    let tokens = prompt(14, 8, 3);
    s.admit(r(1), &tokens, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    assert!(s.saves_in_flight().iter().all(|item| item.leaf == KV));
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.reset();

    let admitted = s.admit(r(2), &tokens, &[], 16).unwrap();
    assert_eq!(admitted.cached_tokens, 8 * PAGE as u32);
    let load = admitted.load.expect("shared leaves restore from the tier");
    assert!(load.items.iter().all(|item| item.leaf == KV));
    let private = &s.eng.request(r(2)).unwrap().slots[PAD.index()].pages;
    assert!(private[6..8].iter().all(|page| !page.is_null()));
    s.finish_loads(true);
    s.check().unwrap();
}

/// Gemma-shaped geometry (`W = 8` window pages): a prompt of exactly 16
/// pages hits at most 15 pages on resubmission, and the window under that
/// endpoint (pages 7..15) is not a stride anchor (`S = 64`, so 56..64).
/// The window ending at the prompt end is an anchor too, so the resubmission
/// reloads `S - 1` pages instead of none. A longer prompt reloads through its
/// prompt end as well.
#[test]
fn window_leaves_hit_through_the_tier_at_the_prompt_end() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 128, 1)
        .max_seq_len(1024);
    let (kv, w) = (LeafId(0), LeafId(1));
    for (pages, extra, want) in [(16usize, 0usize, 15u32), (30, 12, 30)] {
        let mut s = tiered(&ts, 400);
        let t = prompt(21, pages, extra);
        s.admit(r(1), &t, &[], 64).unwrap();
        s.prefill(r(1), 64).unwrap();
        s.finish_saves(true);
        s.release(r(1), Release::Finish);
        s.drop_all_leases();
        s.finish_saves(true);
        s.reset();
        let adm = s.admit(r(2), &t, &[], 64).unwrap();
        assert_eq!(
            adm.cached_tokens,
            want * PAGE as u32,
            "{pages} pages + {extra} tokens"
        );
        let plan = adm.load.unwrap();
        let kv_items = plan.items.iter().filter(|i| i.leaf == kv).count();
        let w_items: Vec<u32> = plan
            .items
            .iter()
            .filter(|i| i.leaf == w)
            .map(|i| i.page_index)
            .collect();
        assert_eq!(kv_items, want as usize);
        assert_eq!(w_items, (want - 8..want).collect::<Vec<_>>());
        s.finish_loads(true);
        s.check().unwrap();
    }
}

/// MiMo-V2.6-Flash + `DFlash` shape: a one-page target window `w` and an
/// eight-page draft window `w2`, so the tier stride is `8 * 8 = 64` pages for
/// both, and a prompt diverging at page 200 hits at 192.
#[test]
fn window_leaves_of_different_sizes_save_and_hit_at_one_tier_stride() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("w", 16, 4)
        .window("w2", 128, 4)
        .max_seq_len(8192);
    let (w, w2) = (LeafId(1), LeafId(2));
    let mut s = tiered(&ts, 1200);
    let t = prompt(31, 256, 5);
    saved_then_wiped(&mut s, &t);
    let saved = |leaf| s.tier.store.keys().filter(|(l, _)| *l == leaf).count();
    // Stride windows ending at 64, 128, 192 and 256, the last also the
    // prompt end's.
    assert_eq!(saved(w), 4, "a per-leaf 8W saves 32");
    assert_eq!(saved(w2), 4 * 8);
    let mut next = t[..200 * PAGE].to_vec();
    next.extend(prompt(32, 8, 3));
    let adm = s.admit(r(2), &next, &[], 32).unwrap();
    assert_eq!(adm.cached_tokens, 192 * PAGE as u32);
    let plan = adm.load.unwrap();
    let tail = |leaf| -> Vec<u32> {
        plan.items
            .iter()
            .filter(|i| i.leaf == leaf)
            .map(|i| i.page_index)
            .collect()
    };
    assert_eq!(tail(w), vec![191]);
    assert_eq!(tail(w2), (184..192).collect::<Vec<_>>());
    s.finish_loads(true);
    s.check().unwrap();
}

#[test]
fn lookup_asks_only_for_what_is_not_already_local() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(16, 4, 3);
    run_and_finish(&mut s, r(1), &t, 32);
    // Evict depth >= 2 locally.
    let keys = s.eng.chain_keys(&t, &[], 4);
    for p in [3usize, 2] {
        let n = s.eng.chain().lookup(keys[p]).unwrap();
        for leaf in [KV, PAD] {
            let id = s.eng.chain().node(n).local_page(leaf).unwrap();
            if s.eng.pool().meta(leaf, id).state == PageState::Evictable {
                s.eng.evict_cached(leaf, id);
            }
        }
    }
    let q = s.eng.tier_query(&s.eng.keys_of(&t, &[]), t.len());
    for ask in &q.asks {
        assert_eq!(ask.pages, vec![2, 3], "{:?}", ask.leaf);
    }
}

#[test]
fn stage_presence_reconciles_to_one_joint_depth() {
    // Two pipeline stages report presence for one full leaf and one window leaf.
    let rules = [
        LeafRule {
            leaf: LeafId(0),
            kind: RuleKind::Full,
        },
        LeafRule {
            leaf: LeafId(1),
            kind: RuleKind::Window { pages: 2 },
        },
    ];
    let mut a = TierPresence::default();
    let mut b = TierPresence::default();
    for p in 0..6 {
        a.set(LeafId(0), p);
    }
    for p in 2..6 {
        a.set(LeafId(1), p);
    }
    for p in 0..4 {
        b.set(LeafId(0), p);
    }
    // Stage B holds no window pages yet: the window leaf is absent for the pipeline.
    let one = TierPresence::all_of(&[a.clone(), b.clone()]);
    assert_eq!(joint_hit(&rules, 6, 0, &|l, p| one.present(l, p)), 0);
    // Once B holds the window tail at 2..4, the stages agree on depth 4 (the full
    // leaf's common run), not on A's deeper 6.
    for p in 2..4 {
        b.set(LeafId(1), p);
    }
    let one = TierPresence::all_of(&[a, b]);
    assert_eq!(joint_hit(&rules, 6, 0, &|l, p| one.present(l, p)), 4);
}

#[test]
fn dead_pages_do_not_block_the_tier_view() {
    // A swept (dead) chain whose anchor is saved in the tier is still reachable through it.
    let mut s = tiered(&spec2(), 30);
    let t = prompt(17, 4, 3);
    saved_then_wiped(&mut s, &t);
    let adm = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(adm.cached_tokens, 64);
    s.finish_loads(true);
    let n = s.eng.pool().lowest_evictable(KV).map(|k| k.bucket);
    assert!(n.is_none_or(|b| b == Bucket::Default));
    s.check().unwrap();
}

/// A tier that holds recurrent state is asked about every depth that can
/// carry a rung, minus the rungs already on the device. Rungs publish wherever
/// a forward ends on a page boundary -- decode rungs at any boundary they fill,
/// the terminal rung at whatever depth the retired state sits on -- so the ask
/// is the whole chain, exactly like a full leaf's, and not just the depths this
/// prompt's own rung policy would pick.
#[test]
fn a_rung_holding_tier_is_asked_about_every_rung_depth_not_already_local() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(14, 8, 5);
    let mut s = rung_tiered(&hybrid(), 40);
    let ask = |s: &Sim, leaf: LeafId| -> Vec<u32> {
        s.eng
            .tier_query(&s.eng.keys_of(&t, &[]), t.len())
            .asks
            .into_iter()
            .find(|a| a.leaf == leaf)
            .map_or(Vec::new(), |a| a.pages)
    };
    assert_eq!(ask(&s, kv), (0..8).collect::<Vec<_>>());
    assert_eq!(ask(&s, conv), (0..8).collect::<Vec<_>>());
    assert_eq!(ask(&s, state), (0..8).collect::<Vec<_>>());
    // After a prefill the rungs on the device are no longer worth asking for,
    // while the depths without one still are.
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    assert!(ask(&s, kv).is_empty(), "the whole chain is local");
    // Rungs published at depths 3, 6 and 8: chain pages 2, 5 and 7.
    assert_eq!(ask(&s, conv), vec![0, 1, 3, 4, 6]);
    assert_eq!(ask(&s, state), vec![0, 1, 3, 4, 6]);
    s.check().unwrap();
}

/// A tier that takes no rungs (dKV without rung groups): a rung is never saved
/// to or asked of it, so after the device cache is dropped a hybrid prompt misses
/// even though its full-attention pages are in the tier; with the rung still
/// on the device the same prompt hits.
#[test]
fn recurrent_leaves_never_reach_the_tier() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(14, 8, 5);
    for reset in [false, true] {
        let mut s = tiered(&ts, 40);
        s.admit(r(1), &t, &[], 32).unwrap();
        s.prefill(r(1), 32).unwrap();
        assert!(
            s.saves_in_flight()
                .iter()
                .all(|i| i.leaf != conv && i.leaf != state),
            "no rung save is posted"
        );
        assert!(s.saves_in_flight().iter().any(|i| i.leaf == kv));
        s.finish_saves(true);
        s.release(r(1), Release::Finish);
        s.drop_all_leases();
        s.finish_saves(true);
        assert!(
            s.tier.store.keys().all(|(l, _)| *l == kv),
            "only full-attention pages are in the tier"
        );
        let q = s.eng.tier_query(&s.eng.keys_of(&t, &[]), t.len());
        assert!(q.asks.iter().all(|a| a.leaf == kv), "rungs are never asked");
        if reset {
            s.reset();
        }
        let adm = s.admit(r(2), &t, &[], 133).unwrap();
        assert_eq!(
            adm.cached_tokens,
            if reset { 0 } else { 128 },
            "reset {reset}"
        );
        assert!(adm.load.is_none(), "nothing loads without a device rung");
        s.check().unwrap();
    }
}

/// A hybrid prompt writes every published rung through, both coupled pages,
/// and never a live page: the rungs land in the tier under their chain keys,
/// so a later request can reload them once the device copies are gone.
#[test]
fn a_published_rung_writes_through_to_a_rung_holding_tier() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(16, 8, 5);
    let mut s = rung_tiered(&hybrid(), 40);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    assert!(s.saves_in_flight().iter().any(|i| i.leaf == kv));
    // Rungs published at depths 3, 6 and 8 (the prompt end): chain pages 2,
    // 5 and 7, one save per coupled page and no other recurrent page.
    let rungs: Vec<(LeafId, u32)> = s
        .saves_in_flight()
        .iter()
        .filter(|i| i.leaf == conv || i.leaf == state)
        .map(|i| (i.leaf, i.page_index))
        .collect();
    assert_eq!(rungs.len(), 6, "three rungs, both coupled pages: {rungs:?}");
    assert!(rungs.iter().all(|(_, p)| [2, 5, 7].contains(p)));
    assert_eq!(
        s.eng.stats().saves_posted,
        8 + 6,
        "8 full pages write through as well"
    );
    s.finish_saves(true);
    let keys = s.eng.chain_keys(&t, &[], 8);
    for (leaf, p) in [
        (conv, 2),
        (state, 2),
        (conv, 5),
        (state, 5),
        (conv, 7),
        (state, 7),
    ] {
        assert!(
            s.tier.store.contains_key(&(leaf, keys[p])),
            "rung at page {p} of {leaf:?}"
        );
    }
    s.check().unwrap();
}

/// A rung-holding tier gets every decode rung as it publishes, unless it
/// takes only a request's deepest rung in generated tokens: then none goes
/// at publish, the deepest goes at release, the prompt's ladder rungs still
/// write through, and the prompt-end rung the deepest superseded never goes.
#[test]
fn a_deepest_only_tier_gets_the_deepest_decode_rung_at_release() {
    let (conv, state) = (LeafId(1), LeafId(2));
    let rungs = rung_save_pages;
    for rungs_saved in [RungSaves::Every, RungSaves::PromptAndDeepestGenerated] {
        let only = rungs_saved == RungSaves::PromptAndDeepestGenerated;
        let mut s = rung_tiered(&hybrid(), 40);
        s.eng.set_tier_rung_saves(rungs_saved);
        let t = prompt(16, 8, 5); // 133 tokens: pages 1..=8 are the prompt's
        s.admit(r(1), &t, &[], 32).unwrap();
        s.prefill(r(1), 32).unwrap();
        let prompt_rungs = if only {
            vec![2, 2, 5, 5]
        } else {
            vec![2, 2, 5, 5, 7, 7]
        };
        assert_eq!(
            rungs(&s),
            prompt_rungs,
            "the prompt's rungs write through (only {only})"
        );
        s.finish_saves(true);
        // 44 decode steps reach 177 tokens: decode rungs at depths 9, 10, 11.
        for _ in 0..44 {
            s.decode(r(1), 1).unwrap();
        }
        let tokens = s.reqs[&r(1)].tokens.clone();
        if only {
            assert!(rungs(&s).is_empty(), "no decode rung at publish");
        } else {
            assert_eq!(rungs(&s), vec![8, 8, 9, 9, 10, 10]);
        }
        s.finish_saves(true);
        s.release(r(1), Release::Finish);
        if only {
            assert_eq!(rungs(&s), vec![10, 10], "the deepest, both coupled pages");
            assert!(s.eng.take_touches().is_empty(), "the touch waits for it");
        } else {
            assert!(rungs(&s).is_empty(), "every one went at publish");
        }
        s.finish_saves(true);
        assert_eq!(s.eng.take_touches().len(), 1);
        let keys = s.eng.chain_keys(&tokens, &[], 11);
        for p in [7, 8, 9] {
            assert_eq!(
                s.tier.store.contains_key(&(state, keys[p])),
                !only,
                "superseded rung at page {p} (only {only})"
            );
        }
        assert!(s.tier.store.contains_key(&(conv, keys[10])));
        assert!(s.tier.store.contains_key(&(state, keys[10])));
        s.drop_all_leases();
        s.check().unwrap();
    }
}

/// The next turn of a conversation resumes from the deepest decode rung a
/// deepest-only tier took at release, once the device copies are gone.
#[test]
fn a_next_turn_resumes_from_the_deepest_decode_rung_in_the_tier() {
    let (conv, state) = (LeafId(1), LeafId(2));
    let mut s = deepest_only(&hybrid(), 40);
    let t = prompt(16, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    for _ in 0..44 {
        s.decode(r(1), 1).unwrap();
    }
    let tokens = s.reqs[&r(1)].tokens.clone();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.reset();
    assert!(s.eng.chain().is_empty(), "nothing is left on the device");
    let mut next = tokens[..176].to_vec();
    next.extend(prompt(17, 0, 20));
    let adm = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(adm.cached_tokens, 11 * PAGE as u32);
    let plan = adm.load.clone().expect("the rung loads");
    assert_eq!(
        plan.items
            .iter()
            .filter(|i| i.leaf == conv || i.leaf == state)
            .map(|i| (i.leaf, i.page_index))
            .collect::<Vec<_>>(),
        vec![(conv, 10), (state, 10)],
    );
    s.finish_loads(true);
    assert_eq!(s.eng.stats().rungs_restored, 1);
    assert_eq!(loaded_restores(&s), 1, "a rung landed from the tier");
    s.check().unwrap();
}

/// [`rung_tiered`] with a tier that takes the prompt's rungs and only a
/// request's deepest generated rung, as dKV does.
fn deepest_only(ts: &TestSpec, m: u64) -> Sim {
    let mut s = Sim::new(ts, m);
    s.attach_tier();
    s.eng
        .set_tier_rung_saves(RungSaves::PromptAndDeepestGenerated);
    s
}

/// The chain page index of every rung page saving now, sorted.
fn rung_save_pages(s: &Sim) -> Vec<u32> {
    let (conv, state) = (LeafId(1), LeafId(2));
    let mut v: Vec<u32> = s
        .saves_in_flight()
        .iter()
        .filter(|i| i.leaf == conv || i.leaf == state)
        .map(|i| i.page_index)
        .collect();
    v.sort_unstable();
    v
}

/// A 133-token prompt (pages 1..=8 are the prompt's) prefilled, its saves
/// landed, then `steps` one-token decode steps.
fn decoded(s: &mut Sim, id: ReqId, steps: u32) {
    let t = prompt(16, 8, 5);
    s.admit(id, &t, &[], 32).unwrap();
    s.prefill(id, 32).unwrap();
    s.finish_saves(true);
    for _ in 0..steps {
        s.decode(id, 1).unwrap();
    }
}

/// Releases `id` and checks that release saves its deepest rung, at `page`.
fn release_saves_rung_at(s: &mut Sim, id: ReqId, page: u32) {
    s.release(id, Release::Finish);
    assert_eq!(rung_save_pages(s), vec![page, page]);
    s.finish_saves(true);
    s.drop_all_leases();
    s.check().unwrap();
}

/// The save-before-evict pass every step runs rescues unsaved evictable pages,
/// but never a rung a deepest-only tier waits for: the prompt-end rung or a
/// decode rung, which a deeper one supersedes, and release saves the deepest.
#[test]
fn save_before_evict_never_rescues_a_held_back_decode_rung() {
    let mut s = deepest_only(&hybrid(), 40);
    decoded(&mut s, r(1), 0);
    for _ in 0..44 {
        s.decode(r(1), 1).unwrap();
        s.eng.save_before_evict();
        s.sync();
        assert!(rung_save_pages(&s).is_empty(), "a decode rung was rescued");
        s.finish_saves(true);
    }
    release_saves_rung_at(&mut s, r(1), 10);
}

/// A reply that ends exactly on a page boundary: the rung there publishes as
/// the request's live pages and is still the one release saves.
#[test]
fn a_reply_ending_on_a_page_boundary_saves_its_last_rung() {
    let mut s = deepest_only(&hybrid(), 40);
    decoded(&mut s, r(1), 43); // 176 tokens: depth 11 exactly
    assert!(rung_save_pages(&s).is_empty());
    release_saves_rung_at(&mut s, r(1), 10);
}

/// A deepest-only tier's release touches a rung leaf with the rung the
/// request resumed from and the rungs past it the tier took, never an earlier
/// turn's rungs below the hit, which would stay warm forever. The full leaf
/// still touches the whole chain.
#[test]
fn a_next_turns_release_touches_only_its_hit_rung_and_the_rungs_past_it() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let mut s = deepest_only(&hybrid(), 60);
    let t = prompt(16, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    for _ in 0..44 {
        s.decode(r(1), 1).unwrap();
    }
    let tokens = s.reqs[&r(1)].tokens.clone();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.eng.take_touches();
    s.reset();

    let mut next = tokens[..176].to_vec();
    next.extend(prompt(17, 0, 20));
    s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    s.finish_loads(true);
    s.prefill(r(2), 32).unwrap();
    for _ in 0..30 {
        s.decode(r(2), 1).unwrap();
    }
    let tokens = s.reqs[&r(2)].tokens.clone();
    s.release(r(2), Release::Finish);
    s.finish_saves(true);
    let touches = s.eng.take_touches();
    assert_eq!(touches.len(), 1);
    let keys = s.eng.chain_keys(&tokens, &[], 14);
    let held = |range: std::ops::Range<usize>| -> Vec<_> {
        range
            .filter(|&p| s.tier.store.contains_key(&(state, keys[p])))
            .map(|p| keys[p])
            .collect()
    };
    let earlier = held(0..10);
    assert!(
        !earlier.is_empty(),
        "an earlier turn's rungs are in the tier"
    );
    let mut want = vec![keys[10]];
    want.extend(held(11..14));
    assert!(want.contains(&keys[13]), "the deepest generated rung");
    assert_eq!(
        touches[0].leaves,
        vec![(kv, keys.clone()), (conv, want.clone()), (state, want)],
    );
    s.drop_all_leases();
    s.check().unwrap();
}

/// A deepest-only tier waits for release to take the prompt-end rung, and
/// takes it then when no deeper rung of the request superseded it. One on a
/// ladder anchor writes through: other prompts resume from it.
#[test]
fn a_prompt_end_rung_waits_for_release_unless_others_resume_from_it() {
    let state = LeafId(2);
    let mut s = deepest_only(&hybrid(), 40);
    decoded(&mut s, r(1), 5); // 138 tokens: no page boundary past the prompt end
    assert!(rung_save_pages(&s).is_empty(), "it waits for release");
    let tokens = s.reqs[&r(1)].tokens.clone();
    s.release(r(1), Release::Finish);
    assert_eq!(
        rung_save_pages(&s),
        vec![7, 7],
        "the request's deepest rung"
    );
    s.finish_saves(true);
    let keys = s.eng.chain_keys(&tokens, &[], 8);
    assert!(s.tier.store.contains_key(&(state, keys[7])));
    s.drop_all_leases();
    s.check().unwrap();

    // 197 tokens end past page 12, the ladder anchor at four rung periods.
    let mut s = deepest_only(&hybrid(), 60);
    s.admit(r(1), &prompt(16, 12, 5), &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    assert_eq!(
        rung_save_pages(&s).iter().filter(|&&p| p == 11).count(),
        2,
        "the anchor writes through"
    );
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    assert!(rung_save_pages(&s).is_empty(), "nothing waited for release");
    s.drop_all_leases();
    s.check().unwrap();
}

/// A cancelled, failed or preempted request saves its deepest decode rung
/// too, as every release goes through the same detach, and its prompt-end
/// rung: only a finished reply supersedes it.
#[test]
fn every_kind_of_release_saves_the_deepest_decode_rung() {
    for why in [Some(Release::Cancel), Some(Release::Error), None] {
        let mut s = deepest_only(&hybrid(), 40);
        decoded(&mut s, r(1), 44);
        match why {
            Some(why) => {
                s.release(r(1), why);
            }
            None => {
                s.preempt(r(1));
            }
        }
        assert_eq!(rung_save_pages(&s), vec![7, 7, 10, 10], "{why:?}");
        s.finish_saves(true);
        s.drop_all_leases();
        s.check().unwrap();
    }
}

/// A finished reply whose deepest rung sits one page past the prompt
/// supersedes the prompt-end rung, though the device keeps it: release saves
/// only the deepest. A cancel keeps both.
#[test]
fn a_finished_reply_one_page_past_the_prompt_saves_only_its_deepest_rung() {
    for (why, want) in [
        (Release::Finish, vec![8, 8]),
        (Release::Cancel, vec![7, 7, 8, 8]),
    ] {
        let mut s = deepest_only(&hybrid(), 40);
        decoded(&mut s, r(1), 11); // 144 tokens: the deepest rung is at depth 9
        s.release(r(1), why);
        assert_eq!(rung_save_pages(&s), want, "{why:?}");
        s.finish_saves(true);
        s.drop_all_leases();
        s.check().unwrap();
    }
}

/// A held-back prompt-end rung whose entry gains a second child before a
/// long finished reply is what that other branch resumes from: release still
/// saves it beside the deepest rung.
#[test]
fn a_held_back_prompt_end_rung_that_becomes_a_branch_point_is_saved() {
    let mut s = deepest_only(&hybrid(), 80);
    decoded(&mut s, r(1), 5); // 138 tokens: the prompt-end rung is held back
    assert!(rung_save_pages(&s).is_empty());
    // The same 8 pages, then another continuation.
    s.admit(r(2), &family_prompt(16, 128, 7, 160), &[], 32)
        .unwrap();
    s.prefill(r(2), 32).unwrap();
    s.finish_saves(true);
    for _ in 0..39 {
        s.decode(r(1), 1).unwrap(); // 177 tokens: rungs at depths 9, 10, 11
    }
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    assert_eq!(rung_save_pages(&s), vec![7, 7, 10, 10]);
    s.finish_saves(true);
    s.release(r(2), Release::Cancel);
    s.finish_saves(true);
    s.drop_all_leases();
    s.check().unwrap();
}

/// A page-aligned prompt holds back two rungs below its first generated
/// page: the prompt-end one and the whole prompt's. A finished reply past
/// them supersedes both; a cancel saves both and its deepest.
#[test]
fn a_page_aligned_prompt_holds_back_both_of_its_last_rungs() {
    for (why, want) in [
        (Release::Finish, vec![9, 9]),
        (Release::Cancel, vec![6, 6, 7, 7, 9, 9]),
    ] {
        let mut s = deepest_only(&hybrid(), 40);
        s.admit(r(1), &prompt(16, 8, 0), &[], 32).unwrap();
        s.prefill(r(1), 32).unwrap();
        s.finish_saves(true);
        for _ in 0..44 {
            s.decode(r(1), 1).unwrap(); // 172 tokens: the deepest rung is at depth 10
        }
        s.finish_saves(true);
        s.release(r(1), why);
        assert_eq!(rung_save_pages(&s), want, "{why:?}");
        s.finish_saves(true);
        s.drop_all_leases();
        s.check().unwrap();
    }
}

/// Release finds the rungs it saves by chain key, not by owner: a request
/// that shares a running one's prompt saves the prompt-end rung that one
/// held back.
#[test]
fn a_release_saves_a_shared_prompt_end_rung_another_request_holds_back() {
    let state = LeafId(2);
    let mut s = deepest_only(&hybrid(), 60);
    decoded(&mut s, r(1), 5);
    let t = prompt(16, 8, 5);
    s.admit(r(2), &t, &[], 32).unwrap();
    s.prefill(r(2), 32).unwrap();
    s.finish_saves(true);
    for _ in 0..5 {
        s.decode(r(2), 1).unwrap();
    }
    s.release(r(2), Release::Finish);
    assert_eq!(rung_save_pages(&s), vec![7, 7], "r(1) is still running");
    s.finish_saves(true);
    let keys = s.eng.chain_keys(&t, &[], 8);
    assert!(s.tier.store.contains_key(&(state, keys[7])));
    s.release(r(1), Release::Finish);
    assert!(rung_save_pages(&s).is_empty(), "already saved");
    s.drop_all_leases();
    s.check().unwrap();
}

/// No lookup asks a tier for an exact-end tail, so save-before-evict never
/// ships one, on any leaf.
#[test]
fn save_before_evict_never_stages_a_tail_page() {
    let mut s = rung_tiered(&hybrid(), 40);
    s.admit(r(1), &prompt(16, 8, 5), &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    assert_eq!(s.eng.stats().tails_published, 1);
    s.eng.save_before_evict();
    s.sync();
    assert!(
        s.saves_in_flight().iter().all(|i| i.page_index < 8),
        "a tail page was staged: {:?}",
        s.saves_in_flight()
    );
    s.finish_saves(true);
    s.check().unwrap();
}

/// Nothing is saved at release while the breaker is open, and nothing when
/// the deepest rung is gone from the device: a shallower decode rung is
/// superseded, so release does not fall back to it.
#[test]
fn release_saves_no_rung_with_the_breaker_open_or_the_rung_evicted() {
    let mut s = deepest_only(&hybrid(), 40);
    decoded(&mut s, r(1), 44);
    s.eng.set_tier(true, false);
    s.release(r(1), Release::Finish);
    assert!(rung_save_pages(&s).is_empty(), "breaker open");
    s.drop_all_leases();
    s.check().unwrap();

    let mut s = deepest_only(&hybrid(), 40);
    decoded(&mut s, r(1), 44);
    // The rung at depth 11 is cached once the request moved off it; dropping
    // the device cache takes it.
    s.reset();
    s.release(r(1), Release::Finish);
    assert!(rung_save_pages(&s).is_empty(), "the deepest rung is gone");
    s.drop_all_leases();
    s.check().unwrap();
}

/// A rung that missed write-through (the breaker was open when it published)
/// is rescued by save-before-evict, and the rescued copy reloads.
#[test]
fn an_eviction_save_rescues_a_rung_that_missed_write_through() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(15, 8, 5);
    let mut s = Sim::without_tails(&hybrid(), 40);
    s.attach_tier();
    s.eng.set_tier_rung_saves(RungSaves::Every);
    s.eng.set_tier(true, false); // the breaker is open while the pages are written
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    assert!(
        s.saves_in_flight().is_empty(),
        "nothing saves while it is open"
    );
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.eng.set_tier(true, true);
    let n = s.eng.stage_eviction_saves(8);
    s.sync();
    // The prompt-end rung demoted the shallower rungs of the same chain (the
    // ladder prune), so only it is a `Default`-bucket victim: 8 full pages
    // plus one rung page of each coupled leaf.
    assert_eq!(n, 10);
    assert_eq!(
        s.saves_in_flight().iter().filter(|i| i.leaf == kv).count(),
        8,
        "the full pages are victims too"
    );
    let rescued: Vec<(LeafId, u32)> = s
        .saves_in_flight()
        .iter()
        .filter(|i| i.leaf == conv || i.leaf == state)
        .map(|i| (i.leaf, i.page_index))
        .collect();
    assert_eq!(rescued, vec![(conv, 7), (state, 7)]);
    s.finish_saves(true);
    // The rescued rungs reload once the device copies are dropped.
    s.reset();
    s.check().unwrap();
    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    s.finish_loads(true);
    s.check().unwrap();
}

/// A tier rung lands like a device rung: the joint hit reaches the deepest
/// rung both coupled leaves hold in the tier, the rung pages publish under
/// their chain keys, and the restore copy resumes the recurrence from there
/// exactly as a device-resident rung does.
#[test]
fn a_tier_rung_lands_like_a_device_rung_and_resumes_the_recurrence() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(17, 8, 5);
    let mut s = rung_tiered(&hybrid(), 40);
    saved_then_wiped(&mut s, &t);
    assert!(s.eng.chain().is_empty(), "nothing is left on the device");
    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    let plan = adm.load.clone().expect("the rung loads");
    assert_eq!(
        plan.items.iter().filter(|i| i.leaf == kv).count(),
        8,
        "the whole chain"
    );
    assert_eq!(
        plan.items
            .iter()
            .filter(|i| i.leaf == conv || i.leaf == state)
            .map(|i| (i.leaf, i.page_index))
            .collect::<Vec<_>>(),
        vec![(conv, 7), (state, 7)],
        "one rung page per coupled leaf, at the hit depth"
    );
    s.finish_loads(true);
    assert_eq!(s.events, vec![Event::LoadLanded { req: r(2) }]);
    let req = s.eng.request(r(2)).unwrap();
    let rec = &req.rec[0];
    let key = s.eng.chain_keys(&t, &[], 8)[7];
    assert_eq!(
        s.mem.tag(conv, rec.live[0]),
        Tag::State {
            tokens: 8 * PAGE as u32,
            key
        },
        "the restore copy resumed the recurrence from the rung"
    );
    assert_eq!(
        s.mem.tag(state, rec.live[1]),
        Tag::State {
            tokens: 8 * PAGE as u32,
            key
        }
    );
    assert_eq!(s.eng.stats().rungs_restored, 1);
    assert_eq!(loaded_restores(&s), 1, "a rung landed from the tier");
    s.check().unwrap();
    // The request carries on from the hit.
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    assert_eq!(s.eng.stats().prefix_hit_tokens_tier, 8 * PAGE as u64);
}

/// A rung needs both coupled pages: with the state leaf's deepest rung
/// missing from the tier the joint hit caps at the previous rung the pair
/// still holds, and nothing deeper loads.
#[test]
fn a_missing_rung_page_for_one_coupled_leaf_caps_the_hit_at_the_previous_rung() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(18, 8, 5);
    let mut s = rung_tiered(&hybrid(), 40);
    saved_then_wiped(&mut s, &t);
    let keys = s.eng.chain_keys(&t, &[], 8);
    assert!(s.tier.store.remove(&(state, keys[7])).is_some());
    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(
        adm.cached_tokens,
        6 * PAGE as u32,
        "the previous common rung"
    );
    let plan = adm.load.unwrap();
    assert_eq!(plan.items.iter().filter(|i| i.leaf == kv).count(), 6);
    assert_eq!(
        plan.items
            .iter()
            .filter(|i| i.leaf == conv || i.leaf == state)
            .map(|i| (i.leaf, i.page_index))
            .collect::<Vec<_>>(),
        vec![(conv, 5), (state, 5)],
        "the load stops at the rung the pair still holds"
    );
    s.finish_loads(true);
    s.check().unwrap();
    // The rest is recomputed from the shallower rung.
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
}

/// A failed rung load rolls back like a failed full-page load: the request
/// falls back to its surviving local rung, restores the recurrence from
/// there and recomputes the pages the load was filling.
#[test]
fn a_failed_rung_load_rolls_back_to_the_surviving_local_rung() {
    let (kv, conv, _state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(20, 8, 5);
    let mut s = rung_tiered(&hybrid(), 60);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    // Keep the first three full pages and the rung at depth 3 on the device;
    // everything deeper lives only in the tier.
    let keys = s.eng.chain_keys(&t, &[], 8);
    for p in (3..8).rev() {
        let n = s.eng.chain().lookup(keys[p]).unwrap();
        let id = s.eng.chain().node(n).local_page(kv).unwrap();
        s.eng.evict_cached(kv, id);
    }
    s.sync();
    assert_eq!(s.eng.hit_pages(&t, &[]), 3);
    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(
        adm.cached_tokens,
        8 * PAGE as u32,
        "the joint hit is deeper"
    );
    s.finish_loads(false);
    assert_eq!(
        s.events,
        vec![Event::LoadFailed {
            req: r(2),
            cached_tokens: 3 * PAGE as u32
        }]
    );
    s.check().unwrap();
    // The fallback rung restored the recurrence, not the failed tier one.
    let rec = &s.eng.request(r(2)).unwrap().rec[0];
    assert_eq!(
        s.mem.tag(conv, rec.live[0]),
        Tag::State {
            tokens: 3 * PAGE as u32,
            key: keys[2]
        }
    );
    // The request recomputes the rest.
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
}

/// A released hybrid touches its rungs too, once their saves land, so a tier
/// that reloads them keeps them fresh.
#[test]
fn a_release_touches_a_hybrids_rungs_once_their_saves_land() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(19, 4, 0); // page-aligned: a rung at its full depth
    let mut s = rung_tiered(&hybrid(), 40);
    s.admit(r(1), &t, &[], 64).unwrap();
    s.prefill(r(1), 64).unwrap();
    s.release(r(1), Release::Finish);
    assert!(s.eng.take_touches().is_empty(), "its saves are in flight");
    s.finish_saves(true);
    let touches = s.eng.take_touches();
    assert_eq!(touches.len(), 1);
    let keys = s.eng.chain_keys(&t, &[], 4);
    assert_eq!(
        touches[0].leaves,
        vec![(kv, keys.clone()), (conv, keys.clone()), (state, keys)],
        "the rungs are touched with the full pages"
    );
    s.check().unwrap();
}

/// Staged eviction saves that land return their pages to the head of the
/// line with their release stamps, whatever order a batch completes in and
/// whether it succeeds or fails: the next evictions still take those pages,
/// not a page never saved, which would be lost to both GPU and tier.
#[test]
fn landed_eviction_saves_keep_their_pages_in_line() {
    for (reversed, ok) in [(false, true), (true, true), (true, false)] {
        let mut s = tiered(&spec2(), 30);
        s.eng.set_tier(true, false);
        run_and_finish(&mut s, r(1), &prompt(5, 3, 1), 32);
        run_and_finish(&mut s, r(2), &prompt(6, 3, 1), 32);
        s.eng.set_tier(true, true);
        let order = |s: &Sim| -> Vec<(u32, u64)> {
            s.eng
                .pool()
                .evictable_pages(KV)
                .map(|k| (k.id.0, k.stamp))
                .collect()
        };
        let before = order(&s);
        assert_eq!(s.eng.stage_eviction_saves(4), 8);
        s.sync();
        s.finish_saves_in_order(ok, reversed);
        let after = order(&s);
        let head = |v: &[(u32, u64)]| {
            let mut v = v[..4].to_vec();
            v.sort_unstable();
            v
        };
        assert_eq!(head(&after), head(&before), "reversed {reversed}, ok {ok}");
        assert_eq!(after[4..], before[4..], "reversed {reversed}, ok {ok}");
        let pool = s.eng.pool();
        assert!(
            pool.evictable_pages(KV)
                .all(|k| !pool.meta(KV, k.id).refront)
        );
        let saved = s
            .eng
            .pool()
            .evictable_pages(KV)
            .filter(|k| !k.unsaved)
            .count();
        assert_eq!(saved, 4);
        s.check().unwrap();
    }
}

/// A window page landed from the tier publishes once every `Full` leaf of
/// the plan holds a page for each chain node under it (`pairing_ok`), so the
/// landed pages are locally hittable.
#[test]
fn landed_window_pages_publish_beside_a_full_leaf() {
    let ts = TestSpec::new()
        .window("sliding", 32, 2)
        .full("global", 1)
        .max_seq_len(160);
    let mut s = tiered(&ts, 40);
    let t = prompt(31, 6, 3);
    saved_then_wiped(&mut s, &t);
    let adm = s.admit(r(2), &t, &[], 96).unwrap();
    assert!(adm.load.is_some(), "tier hit expected, got {adm:?}");
    s.finish_loads(true);
    s.check().unwrap();
    assert_eq!(
        s.eng.hit_pages(&t, &[]),
        adm.cached_tokens / PAGE as u32,
        "landed pages must be locally hittable once landed"
    );
}

fn one_full() -> TestSpec {
    TestSpec::new().full("kv", 1).max_seq_len(128)
}

/// Run `id` over `t` with every save landing, and finish it.
fn run_saved(s: &mut Sim, id: ReqId, t: &[u32]) {
    s.admit(id, t, &[], 64).unwrap();
    s.prefill(id, 64).unwrap();
    s.finish_saves(true);
    s.release(id, Release::Finish).unwrap();
    s.drop_all_leases();
    s.finish_saves(true);
    s.check().unwrap();
}

/// The cached `KV` page at chain page `p` of `t`.
fn kv_page(s: &Sim, t: &[u32], p: usize) -> Option<LittleId> {
    let key = s.eng.chain_keys(t, &[], p as u32 + 1)[p];
    let node = s.eng.chain().lookup(key)?;
    s.eng.chain().node(node).local_page(KV)
}

/// An imported page marked restored may be absent from this replica's tier,
/// so it is not `SAVED`: evicting it as a `Full` anchor demotes what lies
/// below it, as an unsaved anchor's eviction does.
#[test]
fn an_evicted_restored_import_anchor_demotes_below_it() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(81, 4, 1);
    s.admit(r(1), &t, &[], 64).unwrap();
    s.prefill(r(1), 64).unwrap();
    for page in 0..4 {
        s.eng.mark_restored(r(1), KV, page);
    }
    s.release(r(1), Release::Finish).unwrap();
    s.drop_all_leases();
    let (anchor, below) = (kv_page(&s, &t, 1).unwrap(), kv_page(&s, &t, 2).unwrap());
    s.eng.evict_cached(KV, anchor);
    s.eng.demote_lost(usize::MAX);
    assert_eq!(s.eng.pool().meta(KV, below).bucket, Bucket::Dead);
    let m = s.eng.pool().meta(KV, below);
    assert!(m.tier.contains(TierBits::RESTORED) && !m.tier.contains(TierBits::SAVED));
    s.check().unwrap();
}

/// A lookup that answers nothing (absent, failed or timed out) demotes the
/// cached pages below a locally evicted `SAVED` anchor on the admitted path.
/// They are the pages the admitted request recomputes, as its hit stops at
/// the same hole: its own allocation may reuse them, and it publishes the
/// path again, so nothing is lost beyond that recompute.
#[test]
fn a_missed_lookup_demotes_below_an_evicted_saved_anchor_for_the_request_to_recompute() {
    let mut s = tiered(&one_full(), 40);
    let t = prompt(83, 4, 1);
    run_saved(&mut s, r(1), &t);
    let anchor = kv_page(&s, &t, 1).unwrap();
    assert!(s.eng.pool().meta(KV, anchor).tier.contains(TierBits::SAVED));
    s.eng.evict_cached(KV, anchor);
    let below = [kv_page(&s, &t, 2).unwrap(), kv_page(&s, &t, 3).unwrap()];
    assert!(
        below
            .iter()
            .all(|id| s.eng.pool().meta(KV, *id).bucket == Bucket::Default)
    );
    s.tier.breaker_open = true;
    let adm = s.admit(r(2), &t, &[], 64).unwrap();
    assert_eq!(adm.cached_tokens, PAGE as u32);
    assert!(below.iter().all(|id| {
        let m = s.eng.pool().meta(KV, *id);
        m.state != PageState::Evictable || m.bucket == Bucket::Dead
    }));
    s.prefill(r(2), 64).unwrap();
    s.release(r(2), Release::Finish).unwrap();
    s.drop_all_leases();
    s.finish_saves(true);
    assert_eq!(
        s.eng.hit_pages(&t, &[]),
        4,
        "the request published the path"
    );
    s.check().unwrap();
}

/// A page recomputed at a key whose saved copy was evicted locally is staged
/// for write-through again: the engine keeps no mirror of the tier, whose
/// acquire dedups the bytes.
#[test]
fn a_recomputed_page_whose_saved_copy_was_evicted_is_saved_again() {
    let mut s = tiered(&one_full(), 40);
    let t = prompt(85, 3, 1);
    run_saved(&mut s, r(1), &t);
    assert_eq!(s.eng.stats().saves_posted, 3);
    s.eng.evict_cached(KV, kv_page(&s, &t, 2).unwrap());
    s.tier.breaker_open = true;
    run_saved(&mut s, r(2), &t);
    assert_eq!(s.eng.stats().saves_posted, 4, "only the recomputed page");
    let page = kv_page(&s, &t, 2).unwrap();
    assert!(s.eng.pool().meta(KV, page).tier.contains(TierBits::SAVED));
}

/// A release touches every published page of each paged leaf, root first,
/// and only once the saves of those pages have landed (CLIN-1893).
#[test]
fn a_release_touches_its_pages_once_their_saves_land() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(41, 3, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    assert!(s.eng.take_touches().is_empty(), "its saves are in flight");
    s.finish_saves(true);
    let keys = s.eng.chain_keys(&t, &[], 3);
    let touches = s.eng.take_touches();
    assert_eq!(touches.len(), 1);
    assert_eq!(touches[0].req, r(1));
    assert_eq!(touches[0].leaves, vec![(KV, keys.clone()), (PAD, keys)]);
    s.check().unwrap();
}

/// With nothing saving the touch is ready at release; without a tier there is
/// none.
#[test]
fn a_release_touch_is_immediate_when_nothing_saves_and_absent_untiered() {
    let t = prompt(42, 3, 5);
    let mut plain = Sim::new(&spec2(), 30);
    run_and_finish(&mut plain, r(1), &t, 32);
    assert!(plain.eng.take_touches().is_empty(), "no tier, no touch");

    let mut s = tiered(&spec2(), 30);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    assert_eq!(s.eng.take_touches().len(), 1);
    s.check().unwrap();
}

/// A window leaf touches every page it published, the ones that slid out
/// included, and waits for the saves of those keys even once their pages are
/// gone from the request.
#[test]
fn a_window_touch_covers_slid_out_pages_and_waits_for_their_saves() {
    let ts = TestSpec::new().window("w", 32, 1).max_seq_len(1024);
    let mut s = tiered(&ts, 80);
    // Long enough that the first stride anchor (pages 14, 15) slides out.
    let t = prompt(83, 30, 4);
    s.admit(r(1), &t, &[], 64).unwrap();
    s.prefill(r(1), 64).unwrap();
    let reclaimed = s.eng.request(r(1)).unwrap().slots[KV.index()].reclaimed;
    assert!(reclaimed > 16, "the anchor at pages 14, 15 slid out");
    s.release(r(1), Release::Finish);
    s.finish_saves_if(true, |it| it.page_index >= reclaimed);
    assert!(
        s.eng.take_touches().is_empty(),
        "the slid-out anchor is still saving"
    );
    s.finish_saves(true);
    let touches = s.eng.take_touches();
    assert_eq!(touches.len(), 1);
    assert_eq!(touches[0].leaves, vec![(KV, s.eng.chain_keys(&t, &[], 30))]);
    s.check().unwrap();
}

/// A load that lands after its request left queues an empty touch, so the
/// backend drops the sources it recorded for that load.
#[test]
fn an_orphaned_landed_load_queues_an_empty_touch() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(84, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.eng.take_touches();
    s.admit(r(2), &t, &[], 64).unwrap();
    s.release(r(2), Release::Cancel);
    let at_release = s.eng.take_touches();
    let keys = s.eng.chain_keys(&t, &[], 3);
    assert_eq!(at_release.len(), 1);
    assert_eq!(
        at_release[0].leaves,
        vec![(KV, keys.clone()), (PAD, keys)],
        "a cancelled request still touches every hash it asked for"
    );
    s.finish_loads(true);
    let landed = s.eng.take_touches();
    assert_eq!(landed.len(), 1);
    assert_eq!(landed[0].req, r(2));
    assert!(landed[0].leaves.is_empty());
    s.drop_all_leases();
    s.check().unwrap();
}

/// A short load that lands after its request is gone records sources for the
/// run it landed, so it too queues the empty touch that drops them.
#[test]
fn an_orphaned_short_load_queues_an_empty_touch() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(85, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.eng.take_touches();
    s.admit(r(2), &t, &[], 64).unwrap();
    s.release(r(2), Release::Cancel);
    assert_eq!(s.eng.take_touches().len(), 1, "the release touch");
    s.finish_loads_short(&[(KV, 2), (PAD, 1)]);
    let landed = s.eng.take_touches();
    assert_eq!(landed.len(), 1);
    assert_eq!(landed[0].req, r(2));
    assert!(landed[0].leaves.is_empty());
    assert_eq!(
        s.eng.stats().load_failures,
        0,
        "its landed run publishes, so it is no failure"
    );
    s.drop_all_leases();
    s.check().unwrap();
}

/// A release touches every hash of the request, whether its page was loaded
/// from the tier, hit in the local cache or computed by the request itself.
#[test]
fn a_release_touches_every_hash_whether_loaded_hit_or_computed() {
    let mut s = tiered(&spec2(), 40);
    let long = prompt(43, 6, 5);
    let mid = &long[..=(4 * PAGE)];
    saved_then_wiped(&mut s, &long[..=(2 * PAGE)]);
    s.eng.take_touches();
    let touched = |s: &mut Sim, id: ReqId, t: &[u32], pages: u32| {
        s.finish_saves(true);
        s.release(id, Release::Finish);
        s.finish_saves(true);
        let touches = s.eng.take_touches();
        let keys = s.eng.chain_keys(t, &[], pages);
        assert_eq!(touches.len(), 1);
        assert_eq!(touches[0].leaves, vec![(KV, keys.clone()), (PAD, keys)]);
    };
    // Two pages loaded from the tier, two computed.
    let adm = s.admit(r(2), mid, &[], 64).unwrap();
    assert!(adm.load.is_some());
    s.finish_loads(true);
    s.prefill(r(2), 64).unwrap();
    touched(&mut s, r(2), mid, 4);
    // Four pages hit locally, two computed.
    let adm = s.admit(r(3), &long, &[], 96).unwrap();
    assert_eq!(adm.cached_tokens, 4 * PAGE as u32);
    s.prefill(r(3), 96).unwrap();
    touched(&mut s, r(3), &long, 6);
    s.check().unwrap();
}

/// The connector-only hit mode over a full-attention pool: a repeated prompt
/// whose pages the device still holds gets no device hit, and its whole hit
/// comes from the tier — every hit page is landed from it, bytes and all.
#[test]
fn the_connector_only_mode_serves_a_full_attention_hit_entirely_from_the_tier() {
    let mut s = forced_tiered(&spec2(), 30, false);
    let t = prompt(21, 4, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    assert_eq!(
        s.eng.hit_pages(&t, &[]),
        0,
        "the device cache serves no hit"
    );
    let adm = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(
        adm.cached_tokens,
        4 * PAGE as u32,
        "the whole hit from the tier"
    );
    let plan = adm
        .load
        .clone()
        .expect("the hit is loaded through the tier");
    assert_eq!(
        plan.items.len(),
        8,
        "4 pages x 2 leaves, none claimed from the device"
    );
    s.finish_loads(true);
    s.check().unwrap();
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    assert_eq!(s.eng.stats().prefix_hit_tokens_local, 0, "no device hit");
    assert_eq!(s.eng.stats().prefix_hit_tokens_tier, 64, "the whole hit");
}

/// The connector-only hit mode over a hybrid: the rung is part of the tier
/// traffic too — no device rung counts, and the restored recurrence resumes
/// from the rung the tier served.
#[test]
fn the_connector_only_mode_serves_a_hybrid_rung_hit_entirely_from_the_tier() {
    let (kv, conv, state) = (LeafId(0), LeafId(1), LeafId(2));
    let t = prompt(22, 8, 5);
    let mut s = forced_tiered(&hybrid(), 40, true);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 133).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    assert_eq!(s.eng.hit_pages(&t, &[]), 0, "no device hit, rungs included");
    let adm = s.admit(r(2), &t, &[], 133).unwrap();
    assert_eq!(
        adm.cached_tokens,
        8 * PAGE as u32,
        "the whole hit from the tier"
    );
    let plan = adm.load.clone().expect("the rung loads through the tier");
    assert_eq!(plan.items.iter().filter(|i| i.leaf == kv).count(), 8);
    assert_eq!(
        plan.items
            .iter()
            .filter(|i| i.leaf == conv || i.leaf == state)
            .map(|i| (i.leaf, i.page_index))
            .collect::<Vec<_>>(),
        vec![(conv, 7), (state, 7)],
        "the rung pages land from the tier, not from the device"
    );
    s.finish_loads(true);
    assert_eq!(s.eng.stats().rungs_restored, 1, "the recurrence resumed");
    assert_eq!(loaded_restores(&s), 1, "a rung landed from the tier");
    let rec = &s.eng.request(r(2)).unwrap().rec[0];
    let key = s.eng.chain_keys(&t, &[], 8)[7];
    assert_eq!(
        s.mem.tag(conv, rec.live[0]),
        Tag::State {
            tokens: 8 * PAGE as u32,
            key
        },
        "the restore copy resumed from the tier's rung"
    );
    s.check().unwrap();
    s.prefill(r(2), 32).unwrap();
    s.check().unwrap();
    assert_eq!(s.eng.stats().prefix_hit_tokens_local, 0, "no device hit");
    assert_eq!(
        s.eng.stats().prefix_hit_tokens_tier,
        8 * PAGE as u64,
        "the whole hit, rungs included"
    );
}

/// The scheduler's prefill: every forward ends where `chunk_hint` cuts it, so
/// the prompt-end rung (and a later question's branch-point rung) lands.
fn chunked_prefill(s: &mut Sim, id: ReqId) {
    loop {
        let (stamped, prompt_len) = {
            let st = &s.reqs[&id];
            (st.stamped, st.prompt_len)
        };
        if stamped as usize >= prompt_len {
            return;
        }
        let want = stamped.max(1) + 64;
        let cut = s.eng.chunk_hint(id, want).max(stamped.max(1));
        s.forward(id, cut).unwrap();
        s.retire_all(id);
    }
}

/// gsm8k's shape: every question shares one header and diverges inside its
/// own tail, so the first question's prompt-end rung is keyed past the header.
/// The second question hits the header's ladder rung and publishes a
/// branch-point rung at the header's end, one page past it, which every later
/// question hits. The hit still has to come through the tier, rung included.
#[test]
fn the_connector_only_mode_serves_a_shared_headers_rung_hit_from_the_tier() {
    let (conv, state) = (LeafId(1), LeafId(2));
    let header = prompt(7, 4, 0);
    let tail = |f: u64| {
        let mut t = header.clone();
        t.extend(prompt(f, 1, 5));
        t
    };
    let mut s = forced_tiered(&hybrid(), 40, true);

    s.admit(r(1), &tail(8), &[], 32).unwrap();
    chunked_prefill(&mut s, r(1));
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();

    // The second question shares only the header, so the first question's
    // prompt-end rung is keyed in its own tail and serves nothing; the
    // header's ladder rung is what it hits, through the tier.
    let adm = s.admit(r(2), &tail(9), &[], 32).unwrap();
    assert_eq!(
        adm.cached_tokens,
        3 * PAGE as u32,
        "the header's ladder rung, not the first question's own"
    );
    s.finish_loads(true);
    chunked_prefill(&mut s, r(2));
    s.finish_saves(true);
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();

    // A third question gets the same header the same way: the shared rung is
    // part of the load, not a device-resident page.
    let adm = s.admit(r(3), &tail(10), &[], 32).unwrap();
    assert_eq!(
        adm.cached_tokens,
        4 * PAGE as u32,
        "the whole header from the tier, through its branch-point rung"
    );
    let plan = adm.load.clone().expect("the header loads through the tier");
    assert!(
        plan.items
            .iter()
            .any(|i| (i.leaf == conv || i.leaf == state) && i.page_index == 3),
        "the shared rung is in the tier load"
    );
    s.finish_loads(true);
    s.check().unwrap();
    chunked_prefill(&mut s, r(3));
    s.check().unwrap();
    assert_eq!(s.eng.stats().prefix_hit_tokens_local, 0, "no device hit");
    assert_eq!(
        s.eng.stats().prefix_hit_tokens_tier,
        7 * PAGE as u64,
        "both questions' whole hits, rungs included"
    );
}

/// The evictions a second tier load's admission makes once a first load has
/// landed and the cache is full, with or without eviction ahead of it.
fn second_landing_evictions(reclaim: bool) -> u64 {
    let mut s = tiered(&spec2(), 120);
    let evictions = |s: &Sim| s.eng.stats().evictions.values().sum::<u64>();
    let (t1, t2) = (prompt(7, 4, 3), prompt(8, 4, 3));
    for (id, t) in [(r(1), &t1), (r(2), &t2)] {
        s.admit(id, t, &[], 80).unwrap();
        s.prefill(id, 80).unwrap();
        s.finish_saves(true);
        s.release(id, Release::Finish).unwrap();
        s.drop_all_leases();
    }
    s.finish_saves(true);
    s.reset();
    s.check().unwrap();
    assert_eq!(s.eng.reclaim_ahead(1000), 0, "no tier load yet");

    let first = s.admit(r(3), &t1, &[], 80).unwrap();
    assert_eq!(first.load.expect("a tier load").items.len(), 8);
    s.finish_loads(true);
    s.prefill(r(3), 80).unwrap();
    s.release(r(3), Release::Finish).unwrap();
    s.drop_all_leases();
    s.finish_saves(true);
    // Fill the cache until it has no free page left.
    let mut f = 100;
    while !s.eng.reserve_short() {
        run_and_finish(&mut s, r(f), &prompt(f, 4, 3), 80);
        s.finish_saves(true);
        f += 1;
        assert!(f < 1000, "the pool never filled");
    }
    if reclaim {
        assert!(s.eng.reclaim_ahead(1000) > 0);
        assert!(!s.eng.reserve_short());
        s.check().unwrap();
    }
    let before = evictions(&s);
    let second = s.admit(r(4), &t2, &[], 64).unwrap();
    assert_eq!(second.load.expect("a tier load").items.len(), 8);
    s.check().unwrap();
    evictions(&s) - before
}

/// Eviction ahead of demand keeps a tier load's landing pages free: nothing
/// is evicted before the first load, and once the cache is full the next
/// load's admission evicts less, taking the freed pages instead.
#[test]
fn reclaim_ahead_frees_the_next_tier_loads_landing_pages() {
    let (inline, ahead) = (
        second_landing_evictions(false),
        second_landing_evictions(true),
    );
    assert!(inline > 0, "a full cache evicts on admission");
    assert!(
        ahead < inline,
        "evicted {ahead} with the reserve, {inline} without"
    );
}

/// The tier bits of request `id`'s page `p` of `leaf`.
fn bits(s: &Sim, id: ReqId, leaf: LeafId, p: usize) -> TierBits {
    let page = s.eng.request(id).unwrap().slots[leaf.index()].pages[p];
    s.eng.pool().meta(leaf, page).tier
}

/// The `(leaf, page)` of each save in flight, in staging order.
fn staged(s: &Sim) -> Vec<(LeafId, u32)> {
    s.saves_in_flight()
        .iter()
        .map(|i| (i.leaf, i.page_index))
        .collect()
}

/// A page a remote dKV instance filled publishes neither saved nor restored,
/// and its save to this node's tier is staged as it lands. A page this node's
/// tier served is not saved again, and an export reports both restored.
#[test]
fn a_peer_filled_page_is_written_back_as_its_load_lands() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(21, 4, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 80).unwrap();
    assert!(s.saves_in_flight().is_empty());
    s.finish_loads_remote(|it| it.leaf == KV);
    assert_eq!(s.events, vec![Event::LoadLanded { req: r(2) }]);
    assert_eq!(staged(&s), (0..4).map(|p| (KV, p)).collect::<Vec<_>>());
    assert_eq!(s.eng.stats().peer_writeback_blocks, 4);
    for p in 0..4 {
        let remote = bits(&s, r(2), KV, p);
        assert!(remote.contains(TierBits::REMOTE) && remote.contains(TierBits::SAVING));
        assert!(!remote.contains(TierBits::SAVED) && !remote.contains(TierBits::RESTORED));
        let local = bits(&s, r(2), PAD, p);
        assert!(local.contains(TierBits::SAVED) && local.contains(TierBits::RESTORED));
        assert!(s.eng.page_restored(r(2), KV, p) && s.eng.page_restored(r(2), PAD, p));
    }
    s.check().unwrap();

    s.finish_saves(true);
    assert!(bits(&s, r(2), KV, 0).contains(TierBits::SAVED));
    s.release(r(2), Release::Finish).unwrap();
    s.drop_all_leases();
    s.sync();
    assert!(s.saves_in_flight().is_empty());
    assert_eq!(
        s.eng.stage_eviction_saves(16),
        0,
        "every page is saved, here or by the write-back"
    );
    s.check().unwrap();
}

/// A load whose request was cancelled before it landed still publishes, so
/// its peer-filled pages are written back for the next request.
#[test]
fn an_orphaned_peer_load_is_still_written_back() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(22, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 64).unwrap();
    s.release(r(2), Release::Cancel).unwrap();
    s.drop_all_leases();
    s.finish_loads_remote(|_| true);
    assert_eq!(s.eng.hit_pages(&t, &[]), 3);
    assert_eq!(s.saves_in_flight().len(), 6);
    assert_eq!(s.eng.stats().peer_writeback_blocks, 6);
    s.finish_saves(true);
    s.check().unwrap();
}

/// A peer-filled page that lands after another request published the same
/// page stays private. When this node never saved that twin, the twin is
/// written back in its place, so the saves past it wait for it.
#[test]
fn an_unsaved_twin_of_a_peer_filled_page_is_written_back() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(23, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 64).unwrap();
    // The breaker hides the tier from request 3, which computes the prefix
    // and saves none of it.
    s.tier.breaker_open = true;
    s.eng.set_tier(true, false);
    s.admit(r(3), &t, &[], 64).unwrap();
    s.prefill(r(3), 48).unwrap();
    s.tier.breaker_open = false;
    s.eng.set_tier(true, true);
    s.finish_loads_remote(|_| true);
    let saves = s.saves_in_flight();
    assert_eq!(saves.len(), 6);
    assert!(saves.iter().all(|i| i.writeback));
    let twin = s.eng.request(r(3)).unwrap().slots[KV.index()].pages[0];
    assert!(saves.iter().any(|i| i.leaf == KV && i.src == twin));
    assert_eq!(s.eng.stats().peer_writeback_blocks, 6);
    assert_eq!(s.eng.stats().peer_writeback_blocks_evicted, 0);
    s.finish_saves(true);
    s.check().unwrap();
}

/// A twin this node is saving already is not saved again.
#[test]
fn a_saving_twin_of_a_peer_filled_page_is_not_written_back() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(28, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 64).unwrap();
    // Request 3 misses the tier but writes the prefix through.
    s.tier.breaker_open = true;
    s.eng.set_tier(true, false);
    s.admit(r(3), &t, &[], 64).unwrap();
    s.tier.breaker_open = false;
    s.eng.set_tier(true, true);
    s.prefill(r(3), 48).unwrap();
    let through = s.saves_in_flight().len();
    assert_eq!(through, 6);
    s.finish_loads_remote(|_| true);
    assert_eq!(s.saves_in_flight().len(), through);
    assert_eq!(s.eng.stats().peer_writeback_blocks, 0);
    assert_eq!(s.eng.stats().peer_writeback_blocks_evicted, 6);
    s.finish_saves(true);
    s.check().unwrap();
}

/// A peer-filled page of a cancelled request that lands after the local
/// pages under it were evicted cannot publish, so it is counted as dropped.
#[test]
fn a_peer_filled_orphan_that_cannot_publish_is_dropped() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(24, 4, 3);
    saved_then_wiped(&mut s, &t);
    // Pages 0 and 1 computed here, with the tier hidden.
    s.tier.breaker_open = true;
    s.eng.set_tier(true, false);
    let head = &t[..=2 * PAGE];
    s.admit(r(1), head, &[], 48).unwrap();
    s.prefill(r(1), 48).unwrap();
    s.release(r(1), Release::Finish).unwrap();
    s.drop_all_leases();
    s.tier.breaker_open = false;
    s.eng.set_tier(true, true);
    let adm = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(adm.cached_tokens, 4 * PAGE as u32);
    s.release(r(2), Release::Cancel).unwrap();
    s.drop_all_leases();
    s.reset();
    s.finish_loads_remote(|_| true);
    assert!(s.saves_in_flight().is_empty());
    assert_eq!(s.eng.stats().peer_writeback_blocks_dropped, 4);
    s.check().unwrap();
}

/// A short load writes back only the peer-filled pages it keeps.
#[test]
fn a_short_peer_load_writes_back_only_what_it_keeps() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(25, 4, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 80).unwrap();
    s.finish_loads_short_remote(&[(KV, 4), (PAD, 2)], |_| true);
    assert!(published(&s, &t, KV, 1) && !published(&s, &t, KV, 2));
    assert_eq!(
        staged(&s),
        vec![(KV, 0), (KV, 1), (PAD, 0), (PAD, 1)],
        "the joint depth of what landed"
    );
    s.check().unwrap();
}

/// A doomed or failed load keeps nothing, so it writes nothing back.
#[test]
fn a_doomed_or_failed_peer_load_writes_nothing_back() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(26, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 64).unwrap();
    let id = s.loads_in_flight()[0].id;
    s.eng.load_doomed(id);
    s.finish_loads_remote(|_| true);
    s.admit(r(3), &t, &[], 64).unwrap();
    s.finish_loads(false);
    assert!(s.saves_in_flight().is_empty());
    assert_eq!(s.eng.stats().peer_writeback_blocks, 0);
    s.check().unwrap();
}

/// A window leaf loads, and so writes back, only the window under the
/// request's depth, which was an anchor window for whoever saved it.
#[test]
fn a_window_leaf_writes_back_the_window_it_loaded() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .max_seq_len(256);
    let mut s = tiered(&ts, 60);
    let (kv, w) = (LeafId(0), LeafId(1));
    let t = prompt(29, 8, 3);
    saved_then_wiped(&mut s, &t);
    let plan = s.admit(r(2), &t, &[], 16).unwrap().load.unwrap();
    s.finish_loads_remote(|_| true);
    let mut loaded: Vec<(LeafId, u32)> =
        plan.items.iter().map(|i| (i.leaf, i.page_index)).collect();
    loaded.sort_unstable();
    let mut written = staged(&s);
    written.sort_unstable();
    assert_eq!(written, loaded);
    assert_eq!(
        written
            .iter()
            .filter(|(l, _)| *l == w)
            .map(|(_, p)| *p)
            .collect::<Vec<_>>(),
        vec![6, 7]
    );
    assert_eq!(written.iter().filter(|(l, _)| *l == kv).count(), 8);
    assert!(s.saves_in_flight().iter().all(|i| i.writeback));
    s.finish_saves(true);
    s.check().unwrap();
}

/// A hybrid's load, and so its write-back, carries its kv pages and the rung
/// at its depth, which reach only a tier that holds recurrent state.
#[test]
fn a_hybrid_writes_back_the_rung_it_loaded() {
    let mut s = rung_tiered(&hybrid(), 60);
    let t = prompt(30, 6, 5);
    saved_then_wiped(&mut s, &t);
    let plan = s.admit(r(2), &t, &[], 32).unwrap().load.unwrap();
    assert!(
        plan.items.iter().any(|i| i.leaf != LeafId(0)),
        "a rung is loaded"
    );
    s.finish_loads_remote(|_| true);
    let mut loaded: Vec<(LeafId, u32)> =
        plan.items.iter().map(|i| (i.leaf, i.page_index)).collect();
    loaded.sort_unstable();
    let mut written = staged(&s);
    written.sort_unstable();
    assert_eq!(written, loaded);
    assert!(s.saves_in_flight().iter().all(|i| i.writeback));
    s.finish_saves(true);
    s.check().unwrap();
}

/// A peer-filled page that lands while the breaker is open stays unsaved
/// and not restored, so save-before-evict writes it back later.
#[test]
fn a_peer_filled_page_landing_on_an_open_breaker_is_saved_before_eviction() {
    let mut s = tiered(&spec2(), 30);
    let t = prompt(27, 3, 3);
    saved_then_wiped(&mut s, &t);
    s.admit(r(2), &t, &[], 64).unwrap();
    s.eng.set_tier(true, false);
    s.finish_loads_remote(|it| it.leaf == KV);
    assert!(s.saves_in_flight().is_empty());
    s.eng.set_tier(true, true);
    s.release(r(2), Release::Finish).unwrap();
    s.drop_all_leases();
    assert_eq!(s.eng.stage_eviction_saves(16), 3);
    s.sync();
    assert_eq!(s.eng.stats().peer_writeback_blocks, 3);
    s.finish_saves(true);
    s.check().unwrap();
}

/// Every save a request's commits stage, across prefill chunks and decode
/// steps, carries that request's id as its placement key, so dKV can keep the
/// whole sequence in one region.
#[test]
fn every_save_of_a_request_carries_its_id_as_the_placement_key() {
    let mut s = tiered(&one_full(), 30);
    s.admit(r(7), &prompt(30, 3, 5), &[], PAGE as u32).unwrap();
    s.prefill(r(7), PAGE as u32).unwrap();
    for _ in 0..2 * PAGE {
        s.decode(r(7), 1).unwrap();
    }
    let keys: Vec<u64> = s
        .saves_in_flight()
        .iter()
        .map(|i| i.placement_key)
        .collect();
    assert_eq!(keys.len(), 5, "three prompt pages and two decoded ones");
    assert!(keys.iter().all(|&k| k == 7), "{keys:?}");
}

/// A prefix a second request shares keeps the key of the request that first
/// published it, as dKV keeps the first writer's copy, while the second
/// request's own pages carry its own id.
#[test]
fn a_shared_prefix_keeps_its_first_publishers_key() {
    let mut s = tiered(&one_full(), 30);
    let first = family_prompt(31, 2 * PAGE, 1, 4 * PAGE + 1);
    let second = family_prompt(31, 2 * PAGE, 2, 4 * PAGE + 1);
    run_saved(&mut s, r(1), &first);
    s.admit(r(2), &second, &[], 64).unwrap();
    s.prefill(r(2), 64).unwrap();

    let saved: Vec<(u32, u64)> = s
        .saves_in_flight()
        .iter()
        .map(|i| (i.page_index, i.placement_key))
        .collect();
    assert_eq!(
        saved,
        vec![(2, 2), (3, 2)],
        "only its own pages, under its id"
    );
    for p in 0..2 {
        let key = s.eng.chain_keys(&second, &[], 2)[p];
        let node = s
            .eng
            .chain()
            .lookup(key)
            .expect("the shared prefix is cached");
        assert_eq!(s.eng.chain().node(node).placement_key, 1, "page {p}");
    }
}

/// A save staged ahead of eviction has no request behind it, so it takes the
/// key the page's publisher left on its prefix entry.
#[test]
fn an_eviction_save_carries_its_publishers_key() {
    let mut s = tiered(&spec2(), 30);
    s.eng.set_tier(true, false);
    run_and_finish(&mut s, r(5), &prompt(32, 3, 1), 32);
    s.eng.set_tier(true, true);
    assert_eq!(s.eng.stage_eviction_saves(8), 6);
    s.sync();
    assert!(
        s.saves_in_flight().iter().all(|i| i.placement_key == 5),
        "{:?}",
        s.saves_in_flight()
    );
}

/// `DeepSeek`'s shape: two full leaves beside three window leaves, five
/// cacheable leaves whose window pages write back only around their anchors.
/// Each dep4 DP replica runs its own pool over one shared dKV store, and the
/// engine numbers requests across every replica, so a replica's saves for a
/// request, anchor windows included, all carry that request's id, and two
/// replicas' requests carry distinct keys.
#[test]
fn a_dp_replicas_saves_for_one_request_all_carry_its_key() {
    let spec = TestSpec::new()
        .full("kv", 1)
        .full("index", 1)
        .window("swa_a", PAGE as u32, 1)
        .window("swa_b", PAGE as u32, 1)
        .window("swa_c", PAGE as u32, 1)
        .max_seq_len(512);
    for (replica, id) in [(0_u64, 41_u64), (1, 42)] {
        let mut s = tiered(&spec, 200);
        let t = prompt(40 + replica, 20, 3);
        s.admit(r(id), &t, &[], 64).unwrap();
        s.prefill(r(id), 64).unwrap();
        for _ in 0..PAGE {
            s.decode(r(id), 1).unwrap();
        }

        let saves = s.saves_in_flight();
        let mut leaves: Vec<LeafId> = saves.iter().map(|i| i.leaf).collect();
        leaves.sort_unstable();
        leaves.dedup();
        assert_eq!(leaves.len(), 5, "every cacheable leaf saves: {leaves:?}");
        let window_saves = saves.iter().filter(|i| i.leaf.0 >= 2).count();
        let full_saves = saves.len() - window_saves;
        assert!(
            window_saves > 0 && window_saves < full_saves,
            "window leaves save only their anchors: {window_saves} of {full_saves}"
        );
        assert!(
            saves.iter().all(|i| i.placement_key == id),
            "replica {replica}: {saves:?}"
        );
    }
}

/// A whole query over a request's keys (every complete page, as
/// `Request::fill_prefix_keys` hashes them) asks what one over the keys a
/// hit may cover asks, for text and media prompts over full, window and
/// recurrent leaves, at lengths on and just past a page boundary.
#[test]
fn a_whole_query_over_request_keys_matches_the_capped_one() {
    let windowed = TestSpec::new()
        .full("kv", 1)
        .window("swa", PAGE as u32, 1)
        .recurrent("rnn", 1)
        .max_seq_len(256);
    for spec in [spec2(), hybrid(), windowed] {
        let mut s = tiered(&spec, 30);
        s.eng.set_tier_rung_saves(RungSaves::Every);
        let page = s.eng.plan.page_size as usize;
        let one = [MediaHashSpan {
            start: 3,
            content_key: 9,
        }];
        // Spans on the first page's last token and inside a later page, so
        // each path folds media into more than one page's hash.
        let several = [
            MediaHashSpan {
                start: page - 1,
                content_key: 9,
            },
            MediaHashSpan {
                start: 2 * page + 2,
                content_key: 11,
            },
        ];
        for len in [1, page, page + 1, 3 * page, 3 * page + 1, 3 * page - 1] {
            let tokens: Vec<u32> = (0..len).map(|i| i as u32 * 7 + 1).collect();
            for media in [&[] as &[MediaHashSpan], &one[..], &several[..]] {
                let cap = (len - 1) / page;
                let keys: std::sync::Arc<[PageKey]> =
                    s.eng.chain_keys(&tokens, media, cap as u32).into();
                let wide: Vec<i64> = tokens.iter().map(|t| i64::from(*t)).collect();
                let request_keys: std::sync::Arc<[PageKey]> =
                    page_hash::hash_pages_with_media(&wide, page, media).into();
                assert_eq!(request_keys[..cap], keys[..], "len {len}");
                assert_eq!(
                    s.eng.tier_query_whole(&request_keys, len).asks,
                    s.eng.tier_query_whole(&keys, len).asks,
                    "leaves {:?}, len {len}",
                    s.eng.plan.leaves
                );
            }
        }
        s.check().unwrap();
    }
}

/// Restores counted as `rungs_restored_loaded`: rungs landed from a tier or
/// a peer replica.
fn loaded_restores(s: &Sim) -> u64 {
    s.eng.stats().rungs_restored_by_kind[super::recurrent::RungKind::Loaded.index()]
}
