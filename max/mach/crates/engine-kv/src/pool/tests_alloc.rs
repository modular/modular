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
//! Admission accounting against the real allocator (design 3.6, 8.1, 8.2):
//! `can_satisfy` is exact and its grant makes allocation order-independent;
//! `admit` claims its whole hit before allocating anything (no own-hit
//! aliasing). Regressions from the pool code review, plus properties over
//! random pool states and a brute-force oracle on tiny pools.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::collections::HashSet;

use super::{
    Demand,
    request::Release,
    spec::LeafId,
    testing::{Sim, TestSpec, alloc_in_order, orders},
    tests_engine::{prompt, r},
};

fn demand(v: &[u32]) -> Demand {
    Demand {
        pages: v.iter().copied().collect(),
    }
}

// ---- B1: own-hit aliasing ---------------------------------------------------

/// A landing allocation used to evict a cached page of the request's own hit
/// that had not been claimed yet, and then hand it out again: two slots of one
/// request aliased one page.
#[test]
fn admit_claims_its_whole_hit_before_any_landing_allocation() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_seq_len(128);
    let pad = LeafId(1);
    let mut s = Sim::new(&ts, 12);
    s.attach_tier();
    // A: 4 full pages + 3, saved in the tier, then cached locally.
    let ta = prompt(7, 4, 3);
    s.admit(r(1), &ta, &[], 80).unwrap();
    s.prefill(r(1), 80).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    // D: unsaved cache (breaker open): evictable supply that is not tier-saved.
    s.eng.set_tier(true, false);
    let td = prompt(8, 3, 3);
    s.admit(r(2), &td, &[], 64).unwrap();
    s.prefill(r(2), 64).unwrap();
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    s.eng.set_tier(true, true);
    s.check().unwrap();
    // Evict A's pad page 0 locally: it stays in the tier, so the hit mixes a
    // landing page with local pages of the same leaf.
    let keys = s.eng.chain_keys(&ta, &[], 4);
    let n0 = s.eng.chain().lookup(keys[0]).unwrap();
    let pad0 = s.eng.chain().node(n0).local_page(pad).unwrap();
    s.eng.evict_cached(pad, pad0);
    s.check().unwrap();
    // A tiny live request, so the lone-request fallback does not apply.
    s.admit(r(3), &prompt(9, 0, 5), &[], 5).unwrap();
    let adm = s.admit(r(4), &ta, &[], 80);
    s.check().expect("no page is referenced twice");
    if adm.is_ok() {
        let req = s.eng.request(r(4)).unwrap();
        let mut seen = HashSet::new();
        for leaf in 0..2 {
            for (_, id) in req.slots[leaf].held() {
                assert!(seen.insert((leaf, id)), "leaf {leaf}: {id:?} aliased");
            }
        }
    }
}

#[test]
fn the_invariant_checker_flags_an_aliased_slot() {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(128);
    let mut s = Sim::new(&ts, 10);
    s.admit(r(1), &prompt(1, 3, 1), &[], 49).unwrap();
    s.check().unwrap();
    let id = {
        let req = s.eng.request(r(1)).unwrap();
        req.slots[0].pages[0]
    };
    s.eng.corrupt_slot_for_test(r(1), 0, 1, id);
    // The refcount check or the double-reference check fires.
    assert!(super::check_invariants(&s.eng).is_err());
}

// ---- M1: exact can_satisfy, order independence ------------------------------

/// `a` ratio 4, `b` ratio 1. Each finished request leaves one `a` huge page
/// evictable with cached pages and a free slot; a leaf that took one shared
/// unit per evictable free slot used to starve the other. Both leaf orders must
/// allocate.
#[test]
fn evictable_free_slots_do_not_overpromise_in_either_leaf_order() {
    let ts = TestSpec::new().full("a", 1).full("b", 4).max_seq_len(112);
    let mut promised = 0;
    for m in 10..20u64 {
        let mut s = Sim::new(&ts, m);
        for i in 0..6u64 {
            let t = prompt(500 + i, 3, 1);
            if s.admit(r(i + 1), &t, &[], 49).is_ok() {
                s.prefill(r(i + 1), 49).ok();
                s.release(r(i + 1), Release::Finish);
                s.drop_all_leases();
            }
        }
        for na in 0..6u32 {
            for nb in 0..20u32 {
                let d = demand(&[na, nb]);
                if s.eng.can_satisfy(&d) {
                    promised += 1;
                    let (fwd, rev) = orders(&d);
                    assert!(alloc_in_order(&s.eng, &d, &fwd), "m={m} {d:?} spec order");
                    assert!(
                        alloc_in_order(&s.eng, &d, &rev),
                        "m={m} {d:?} reverse order"
                    );
                }
            }
        }
    }
    assert!(
        promised > 100,
        "the scan promised too little to prove anything"
    );
}

#[test]
fn the_grant_never_exceeds_the_shared_units() {
    let ts = TestSpec::new()
        .full("a", 1)
        .full("b", 2)
        .full("c", 4)
        .max_seq_len(112);
    let mut s = Sim::new(&ts, 40);
    for i in 0..4u64 {
        let t = prompt(40 + i, 2, 3);
        s.admit(r(i + 1), &t, &[], 40).unwrap();
        s.prefill(r(i + 1), 40).unwrap();
        if i % 2 == 0 {
            s.release(r(i + 1), Release::Finish);
        }
    }
    s.drop_all_leases();
    let u = s.eng.usage();
    let shared = u.pristine + u.evictable;
    for a in 0..10 {
        for b in 0..6 {
            for c in 0..4 {
                let d = demand(&[a, b, c]);
                if let Some(g) = s.eng.plan_demand(&d, &[]) {
                    let sum: u64 = g.budget.iter().map(|x| u64::from(*x)).sum();
                    assert!(sum <= shared, "{d:?}: budgets {g:?} exceed {shared}");
                }
            }
        }
    }
}

// ---- Step-merged planning ----------------------------------------------------

/// Grow every live request of `s` by `extra` tokens as one step, its merged
/// demand planned once (as the scheduler does through `begin_step`). Returns
/// whether the merged demand fit and, if so, whether every grow succeeded.
fn grow_step(s: &mut Sim, live: &[(super::ReqId, u32)], extra: &[u32]) -> Option<bool> {
    use super::DemandQuery;
    let mut total = Demand::default();
    for (&(id, len), &more) in live.iter().zip(extra) {
        total.merge(&s.eng.demand_for(&DemandQuery::Grow {
            id,
            through: len + more,
            min_q: len,
        }));
    }
    if !s.eng.can_satisfy(&total) {
        return None;
    }
    assert!(s.eng.begin_step(&total));
    let ok = live
        .iter()
        .zip(extra)
        .all(|(&(id, len), &more)| s.eng.grow(id, len + more, len).is_ok());
    s.eng.end_step();
    super::check_invariants(&s.eng).expect("invariants after a step");
    Some(ok)
}

/// Review finding: each grow planned alone is exact, but its slack can spend a
/// pristine page that a later grow of the same step needs (a leaf with a cached
/// page of its own takes a fresh unit instead of evicting it). With the step's
/// merged demand planned once, a step whose merged demand fits grows every
/// row.
#[test]
fn a_step_whose_merged_grow_demand_fits_grows_every_row() {
    let ts = TestSpec::new()
        .full("a", 1)
        .full("b", 2)
        .max_seq_len(64)
        .max_batch(8);
    let mut fits = 0;
    for seed in 0..3000u64 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n) as u32
        };
        let mut s = Sim::new(&ts, 8);
        let mut live = Vec::new();
        // Interleave live admissions with finished requests, so cached pages
        // sit beside held ones in active huge pages.
        for k in 0..2 + next(4) {
            if next(2) == 0 {
                let t = prompt(100 + u64::from(k), 1, next(16) as usize);
                if s.admit(r(50 + u64::from(k)), &t, &[], t.len() as u32)
                    .is_ok()
                {
                    s.prefill(r(50 + u64::from(k)), t.len() as u32)
                        .expect("prefill");
                    s.release(r(50 + u64::from(k)), Release::Finish);
                    s.drop_all_leases();
                }
            }
            let t = prompt(200 + u64::from(k), 0, 1 + next(16) as usize);
            if s.admit(r(u64::from(k)), &t, &[], t.len() as u32).is_ok() {
                live.push((r(u64::from(k)), t.len() as u32));
            }
        }
        let extra: Vec<u32> = live.iter().map(|_| 16 * (1 + next(2))).collect();
        if let Some(ok) = grow_step(&mut s, &live, &extra) {
            fits += 1;
            assert!(
                ok,
                "seed {seed}: a grow of a step whose merged demand fits failed"
            );
        }
    }
    assert!(fits > 200, "the workload exercises fitting steps: {fits}");
}

/// Publish cached page `id` of `leaf` under its own one-page entry.
fn cache_block(e: &mut super::Engine, leaf: LeafId, id: super::spec::LittleId, key: u64) {
    let node = e.chain.get_or_insert(page_hash::PageKey::from(key), 1);
    e.chain.attach(node, leaf, id);
    let m = e.pool.meta_mut(leaf, id);
    m.node = Some(node);
    m.bucket = super::evict::Bucket::Default;
    e.release_page(leaf, id);
}

/// For a window allocation the leaf-block LRU leaves a block with no window
/// page alone: evicting it would lose cache and serve nothing.
#[test]
fn a_window_block_pop_skips_blocks_without_a_window_page() {
    let (kv, win) = (LeafId(0), LeafId(1));
    let mut plan = super::testing::plan_with_huge(&[2, 1], 16);
    plan.max_seq_len = 64;
    plan.leaves[1].class =
        super::testing::class_of(super::spec::LeafKind::Window { tokens: 32 }, 1, 1);
    let mut e = super::Engine::new(plan, super::EngineConfig::default());
    let mut full_blocks = Vec::new();
    for k in 0..4 {
        let cached = e.pool.alloc_pristine(kv).unwrap();
        let _held = e.pool.alloc_open(kv).unwrap();
        cache_block(&mut e, kv, cached, 100 + k);
        full_blocks.push(cached);
    }
    let w = e.pool.alloc_pristine(win).unwrap();
    cache_block(&mut e, win, w, 200);
    while e.pool.pristine_count() > 0 {
        e.pool.alloc_pristine(kv).unwrap();
    }
    assert!(u64::from(e.plan.huge_pages) >= e.pack_floor);
    let mut g = super::accounting::Grant {
        budget: [0, 1].into_iter().collect(),
        remaining: [0, 1].into_iter().collect(),
    };
    e.alloc_granted(win, &mut g).unwrap();
    let still = full_blocks
        .iter()
        .filter(|id| e.pool.meta(kv, **id).state == super::slab::PageState::Evictable)
        .count();
    assert_eq!(
        still, 4,
        "a window allocation evicted full-only blocks it could not use"
    );
}
