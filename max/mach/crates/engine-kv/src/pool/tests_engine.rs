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
//! Engine-level scenarios: allocation, hits, sweep, eviction,
//! windows, fungibility, scratch leaves, seats, admission and preemption.
//! Recurrent rungs and the tier have their own files.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::collections::HashMap;

use page_hash::{MediaHashSpan, PageKey};

use super::{
    Admit, AdmitCtx, Demand, Engine,
    evict::Bucket,
    prefix_index::ResidencyChange,
    recurrent::{Phase, Stamp},
    request::{Refusal, Release},
    slab::PageState,
    spec::{LeafId, LittleId, ReqId},
    testing::{Sim, Tag, TestSpec, family_prompt, gen_tokens},
};

pub(super) fn r(n: u64) -> ReqId {
    ReqId(n)
}

pub(super) const PAGE: usize = 16;

/// A prompt of `pages` full pages plus `extra` tokens.
pub(super) fn prompt(family: u64, pages: usize, extra: usize) -> Vec<u32> {
    family_prompt(family, usize::MAX / 2, 0, pages * PAGE + extra)
}

/// Run a request through prefill, retire it and finish it, dropping the lease.
pub(super) fn run_and_finish(s: &mut Sim, id: ReqId, tokens: &[u32], chunk: u32) {
    s.admit(id, tokens, &[], chunk).expect("admit");
    s.prefill(id, chunk).expect("prefill");
    s.release(id, Release::Finish).expect("release");
    s.drop_all_leases();
    s.check().expect("invariants");
}

fn cached_in(e: &Engine, leaf: LeafId) -> usize {
    e.pool().evictable_pages(leaf).count()
}

fn one_full() -> TestSpec {
    // H = 2 MiB, ratios kv 2 and pad 1: a second leaf keeps the pool typed.
    TestSpec::new().full("kv", 1).full("pad", 2)
}

/// A replayed window holds only its window and the chunk it writes. It keeps
/// only the window ending at each prompt end, which a later hit there
/// restores.
#[test]
fn replayed_window_releases_huge_pages_without_losing_shared_prefix() {
    let spec = TestSpec::new()
        .window("replayed", 32, 2)
        .replayed_window()
        .full("shared", 1)
        .max_seq_len(512);
    let mut s = Sim::new(&spec, 80);
    let first = prompt(900, 12, 1);
    for n in 1..=8 {
        let tokens = if n == 1 {
            first.clone()
        } else {
            prompt(900 + n, 12, 1)
        };
        s.admit(r(n), &tokens, &[], 16).unwrap();
        s.prefill(r(n), 16).unwrap();
        assert!(s.eng.request(r(n)).unwrap().slots[0].held().count() <= 3);
        s.release(r(n), Release::Finish);
        s.drop_all_leases();
        s.check().unwrap();
        // Pages 10 and 11 of each finished request.
        assert_eq!(cached_in(&s.eng, LeafId(0)), 2 * n as usize);
    }
    let hit = s.admit(r(9), &first, &[], 193).expect("shared hit");
    assert_eq!(hit.cached_tokens, 192);
    assert!(!hit.replays_window);
    s.release(r(9), Release::Cancel);
    s.drop_all_leases();
    s.check().expect("invariants");
}

#[test]
fn a_private_window_hit_allocates_replay_pages_without_replacing_shared_pages() {
    let spec = TestSpec::new()
        .window("private", 32, 1)
        .private_window()
        .full("shared", 2)
        .max_seq_len(256);
    let mut s = Sim::new(&spec, 40);
    let tokens = prompt(902, 6, 1);
    s.admit(r(1), &tokens, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let shared = s.eng.request(r(1)).unwrap().slots[1].pages[..6].to_vec();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();

    let hit = s.admit(r(2), &tokens, &[], 97).unwrap();
    assert_eq!(hit.cached_tokens, 96);
    let req = s.eng.request(r(2)).unwrap();
    assert_eq!(&req.slots[1].pages[..6], shared.as_slice());
    assert!(req.slots[1].published[..6].iter().all(|&p| p));
    assert!(req.slots[0].pages[4..6].iter().all(|p| !p.is_null()));
    s.check().unwrap();
}

#[test]
fn admit_prefill_release_then_hit() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(1, 5, 3);
    run_and_finish(&mut s, r(1), &t, 48);
    // 5 full pages are committed in each leaf.
    assert_eq!(cached_in(&s.eng, LeafId(0)), 5);
    assert_eq!(cached_in(&s.eng, LeafId(1)), 5);
    let a = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(a.cached_tokens, 80, "5 pages of 16");
    s.check().unwrap();
    assert_eq!(s.eng.stats().prefix_hit_tokens_local, 80);
}

#[test]
fn a_fully_cached_prompt_still_recomputes_its_last_page() {
    // "No 100% hit": a prompt of exactly 5 pages hits at most 4.
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(1, 5, 0);
    run_and_finish(&mut s, r(1), &t, 80);
    let a = s.admit(r(2), &t, &[], 80).unwrap();
    assert_eq!(a.cached_tokens, 64);
}

#[test]
fn media_salted_chains_diverge_at_the_media_page() {
    let mut s = Sim::new(&one_full(), 60);
    let t = prompt(2, 6, 1);
    let m1 = [MediaHashSpan {
        start: 20,
        content_key: 11,
    }];
    let m2 = [MediaHashSpan {
        start: 20,
        content_key: 22,
    }];
    s.admit(r(1), &t, &m1, 112).unwrap();
    s.prefill(r(1), 112).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // Same tokens, same media: full hit (6 pages, cap = (97 - 1) / 16 = 6).
    let a = s.admit(r(2), &t, &m1, 112).unwrap();
    assert_eq!(a.cached_tokens, 96);
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    // Different media content in page 1: only page 0 is shared.
    let b = s.admit(r(3), &t, &m2, 112).unwrap();
    assert_eq!(b.cached_tokens, 16);
    s.release(r(3), Release::Cancel);
    s.drop_all_leases();
    // Text only shares page 0 too (media replaces the token at its slot).
    let c = s.admit(r(4), &t, &[], 112).unwrap();
    assert_eq!(c.cached_tokens, 16);
    s.check().unwrap();
}

#[test]
fn shared_prefix_is_shared_between_live_requests() {
    let mut s = Sim::new(&one_full(), 60);
    let a = family_prompt(3, 64, 1, 96 + 5);
    let b = family_prompt(3, 64, 2, 96 + 5);
    s.admit(r(1), &a, &[], 101).unwrap();
    s.prefill(r(1), 101).unwrap();
    let adm = s.admit(r(2), &b, &[], 101).unwrap();
    assert_eq!(
        adm.cached_tokens, 64,
        "4 shared pages, claimed while r1 still runs"
    );
    // the shared pages are physically the same pages
    let (p1, p2) = (s.eng.request(r(1)).unwrap(), s.eng.request(r(2)).unwrap());
    assert_eq!(p1.slots[0].pages[..4], p2.slots[0].pages[..4]);
    assert_ne!(p1.slots[0].pages[4], p2.slots[0].pages[4]);
    s.check().unwrap();
    for id in [r(1), r(2)] {
        s.release(id, Release::Cancel);
    }
    s.drop_all_leases();
    s.check().unwrap();
}

#[test]
fn missing_anchor_limits_hits_without_walking_descendants() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(4, 6, 1);
    run_and_finish(&mut s, r(1), &t, 112);
    let (a, b) = (LeafId(0), LeafId(1));
    let keys = s.eng.chain_keys(&t, &[], 6);
    let nodes: Vec<_> = keys
        .iter()
        .map(|k| s.eng.chain().lookup(*k).unwrap())
        .collect();
    let page_at =
        |s: &Sim, i: usize, l: LeafId| s.eng.chain().node(nodes[i]).local_page(l).unwrap();
    let victim = page_at(&s, 2, a);
    s.eng.evict_cached(a, victim);
    assert_eq!(s.eng.pool().meta(b, page_at(&s, 2, b)).bucket, Bucket::Dead);
    for i in 3..6 {
        for l in [a, b] {
            assert_eq!(
                s.eng.pool().meta(l, page_at(&s, i, l)).bucket,
                Bucket::Default
            );
        }
    }
    assert_eq!(
        s.eng.stats().dead_sweep_pages,
        1,
        "only co-located leaves touched"
    );
    s.check().unwrap();
    // the hit stops before the evicted anchor
    assert_eq!(s.eng.hit_pages(&t, &[]), 2);
}

#[test]
fn held_descendants_remain_lru_after_anchor_loss() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(5, 6, 1);
    run_and_finish(&mut s, r(1), &t, 112);
    // r2 claims the whole prefix, so every page is held.
    let adm = s.admit(r(2), &t, &[], 112).unwrap();
    assert_eq!(adm.cached_tokens, 96);
    let keys = s.eng.chain_keys(&t, &[], 6);
    let n1 = s.eng.chain().lookup(keys[1]).unwrap();
    let n4 = s.eng.chain().lookup(keys[4]).unwrap();
    let held4 = s.eng.chain().node(n4).local_page(LeafId(1)).unwrap();
    // A held page can be unpublished without touching its descendants.
    let anchor = s.eng.chain().node(n1).local_page(LeafId(0)).unwrap();
    s.eng.drop_published(LeafId(0), anchor);
    assert_eq!(s.eng.hit_pages(&t, &[]), 1);
    assert!(!s.eng.pool().meta(LeafId(1), held4).dead_pending);
    assert_ne!(s.eng.pool().meta(LeafId(1), held4).bucket, Bucket::Dead);
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    assert_eq!(s.eng.pool().meta(LeafId(1), held4).bucket, Bucket::Default);
    assert_eq!(
        s.eng.pool().meta(LeafId(1), held4).state,
        PageState::Evictable
    );
}

/// Admit `tokens` with no prefix hit, as a decoder's import does, publish
/// all but the last token and finish: pages over a cached prefix are
/// duplicates, the rest hang below it.
fn import_and_finish(s: &mut Sim, id: ReqId, tokens: &[u32]) {
    let through = tokens.len() as u32 - 1;
    let asked = Admit {
        id,
        tokens,
        media: &[],
        through,
        presence: None,
        peer: None,
    };
    s.eng
        .try_admit(&asked, AdmitCtx::import(false))
        .expect("admit the import");
    s.sync();
    // The transfer lands every page the import claimed.
    let keys = s.eng.chain_keys(tokens, &[], through / PAGE as u32);
    let slots = s.eng.request(id).unwrap().slots.clone();
    for (l, slot) in slots.iter().enumerate() {
        for (p, &page) in slot.pages.iter().enumerate().take(keys.len()) {
            if !page.is_null() {
                s.mem.write(LeafId(l as u16), page, Tag::Page(keys[p]));
            }
        }
    }
    s.eng.stamp(&Stamp {
        id,
        forward: 1_000 + id.0,
        start_tokens: 0,
        end_tokens: through,
        phase: Phase::Prefill,
        speculative: false,
    });
    s.eng.retire(id, 1_000 + id.0, tokens, through);
    s.release(id, Release::Finish);
    s.drop_all_leases();
    s.check().expect("invariants");
}

/// A decoder's next turn imports the whole conversation with no hit, so its
/// new pages hang below the older turn's cached chain with newer stamps, and
/// the older turn's pages are evicted first. Each such eviction sweeps the
/// newer tail; it must walk it once, not once per evicted page, and a page
/// published below the swept tail later must still be swept.
#[test]
fn a_swept_tail_is_walked_once_and_a_page_published_below_it_is_swept_again() {
    let (kv, pad) = (LeafId(0), LeafId(1));
    let mut s = Sim::new(&one_full(), 40);
    let turn1 = prompt(7, 4, 1);
    let turn2 = prompt(7, 8, 1);
    run_and_finish(&mut s, r(1), &turn1, 64);
    import_and_finish(&mut s, r(2), &turn2);
    let keys = s.eng.chain_keys(&turn2, &[], 8);
    let node = |s: &Sim, i: usize| s.eng.chain().lookup(keys[i]).unwrap();
    let page = |s: &Sim, i: usize, l: LeafId| s.eng.chain().node(node(s, i)).local_page(l);

    // The first turn's deepest anchor goes: the second turn's tail is swept.
    s.eng.evict_cached(kv, page(&s, 3, kv).unwrap());
    s.eng.demote_lost(usize::MAX);
    for i in 4..8 {
        assert!(s.eng.chain().node(node(&s, i)).swept, "node {i} swept");
        for l in [kv, pad] {
            let id = page(&s, i, l).unwrap();
            assert_eq!(s.eng.pool().meta(l, id).bucket, Bucket::Dead, "node {i}");
        }
    }
    let swept = s.eng.stats().dead_sweep_pages;
    s.check().unwrap();
    // The next anchor up reaches only node 3; the tail is already swept.
    s.eng.evict_cached(kv, page(&s, 2, kv).unwrap());
    s.eng.demote_lost(usize::MAX);
    assert!(s.eng.chain().node(node(&s, 3)).swept);
    // Only node 2's own pad page is newly unreachable.
    assert_eq!(s.eng.stats().dead_sweep_pages, swept + 1);
    s.check().unwrap();

    // A third turn republishes the lost anchors and a page below the swept
    // tail, which clears the marks above it.
    let turn3 = prompt(7, 9, 1);
    run_and_finish(&mut s, r(3), &turn3, 160);
    let deep = s.eng.chain_keys(&turn3, &[], 9)[8];
    let n8 = s.eng.chain().lookup(deep).unwrap();
    let live = s.eng.chain().node(n8).local_page(kv).unwrap();
    assert_eq!(s.eng.pool().meta(kv, live).bucket, Bucket::Default);
    for i in 3..8 {
        assert!(!s.eng.chain().node(node(&s, i)).swept, "node {i} unswept");
    }
    // Losing the republished anchor again reaches the new page.
    s.eng.evict_cached(kv, page(&s, 2, kv).unwrap());
    s.eng.demote_lost(usize::MAX);
    assert_eq!(s.eng.pool().meta(kv, live).bucket, Bucket::Dead);
    s.check().unwrap();
}

#[test]
fn a_tier_saved_anchor_is_not_swept() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(6, 5, 1);
    run_and_finish(&mut s, r(1), &t, 96);
    let keys = s.eng.chain_keys(&t, &[], 5);
    let n2 = s.eng.chain().lookup(keys[2]).unwrap();
    let victim = s.eng.chain().node(n2).local_page(LeafId(0)).unwrap();
    s.eng.pool.meta_mut(LeafId(0), victim).tier = super::tier::TierBits::SAVED;
    s.eng.evict_cached(LeafId(0), victim);
    assert_eq!(
        s.eng.stats().dead_sweep_pages,
        0,
        "descendants stay reachable through the tier"
    );
    assert_eq!(s.eng.hit_pages(&t, &[]), 2);
    let mut presence = super::tier::TierPresence::default();
    presence.set(LeafId(0), 2);
    assert_eq!(s.eng.hit_pages_with(&t, &[], Some(&presence)), (2, 5));
    s.check().unwrap();
}

// Callers that commit without stamp/retire (`CommitPhase::Pages`) retain
// private physical IDs, so repair must remain correct for that path.
pub(super) fn prefill_unstamped(s: &mut Sim, id: ReqId, chunk: u32) {
    assert!(s.eng.rec_groups.is_empty());
    let tokens = s.reqs[&id].tokens.clone();
    let total = tokens.len() as u32;
    let page = s.eng.plan().page_size;
    let mut start = s.reqs[&id].retired;
    while start < total {
        let end = (start + chunk).min(total);
        s.eng.grow(id, end, start).unwrap();
        s.sync();
        let keys = s.eng.chain_keys(&tokens, &[], end / page);
        let req = s.eng.request(id).unwrap();
        for leaf in &s.eng.plan().leaves {
            for p in start / page..=(end - 1) / page {
                let little = req.slots[leaf.id.index()].pages[p as usize];
                if !little.is_null() {
                    let tag = if (p + 1) * page <= end {
                        Tag::Page(keys[p as usize])
                    } else {
                        Tag::Partial
                    };
                    s.mem.write(leaf.id, little, tag);
                }
            }
        }
        s.eng.commit(id, &tokens, end);
        let state = s.reqs.get_mut(&id).unwrap();
        state.stamped = end;
        state.retired = end;
        s.sync();
        start = end;
    }
    assert!(s.eng.request(id).unwrap().last_stamped_forward.is_none());
}

#[test]
fn releasing_an_unstamped_duplicate_repairs_a_missing_anchor_below_cached_descendants() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(9, 6, 1);
    s.admit(r(1), &t, &[], 112).unwrap();
    s.admit(r(2), &t, &[], 112).unwrap();
    s.prefill(r(1), 112).unwrap();
    prefill_unstamped(&mut s, r(2), 112);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let keys = s.eng.chain_keys(&t, &[], 6);
    let node = s.eng.chain().lookup(keys[1]).unwrap();
    let victim = s.eng.chain().node(node).local_page(LeafId(0)).unwrap();
    s.eng.evict_cached(LeafId(0), victim);
    assert_eq!(s.eng.hit_pages(&t, &[]), 1);
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    assert_eq!(s.eng.hit_pages(&t, &[]), 6);
    s.check().unwrap();
}

#[test]
fn an_unstamped_duplicate_repairs_a_lost_full_copy_without_replacing_held_ids() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(74, 6, 1);
    s.admit(r(1), &t, &[], 112).unwrap();
    s.admit(r(2), &t, &[], 112).unwrap();
    s.prefill(r(1), 112).unwrap();
    prefill_unstamped(&mut s, r(2), 112);
    let leaf = LeafId(0);
    let private = s.eng.request(r(2)).unwrap().slots[leaf.index()].pages[1];
    assert!(s.eng.pool().meta(leaf, private).node.is_none());
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let keys = s.eng.chain_keys(&t, &[], 6);
    let node = s.eng.chain().lookup(keys[1]).unwrap();
    let original = s.eng.chain().node(node).local_page(leaf).unwrap();
    s.eng.evict_cached(leaf, original);
    assert_eq!(s.eng.hit_pages(&t, &[]), 1);
    s.eng.commit(r(2), &t, t.len() as u32);
    s.sync();
    assert_eq!(s.eng.hit_pages(&t, &[]), 6);
    assert_eq!(
        s.eng.request(r(2)).unwrap().slots[leaf.index()].pages[1],
        private
    );
    assert_eq!(s.eng.chain().node(node).local_page(leaf), Some(private));
    assert_eq!(s.eng.pool().meta(leaf, private).state, PageState::Active);
    s.check().unwrap();
}

#[test]
fn missing_anchor_does_not_reorder_descendant_lru() {
    let ts = TestSpec::new().full("kv", 2).full("pad", 2).max_seq_len(96);
    let mut s = Sim::new(&ts, 20);
    let t = prompt(7, 4, 1);
    run_and_finish(&mut s, r(1), &t, 80);
    let keys = s.eng.chain_keys(&t, &[], 4);
    let root = s.eng.chain().lookup(keys[0]).unwrap();
    let id = s.eng.chain().node(root).local_page(LeafId(0)).unwrap();
    let first = s.eng.pool().lowest_evictable(LeafId(0)).unwrap();
    assert_ne!(first.id, id, "reverse prefix release keeps the root newest");
    s.eng.evict_cached(LeafId(0), id);
    assert_eq!(
        s.eng.pool().lowest_evictable(LeafId(0)).unwrap().id,
        first.id
    );
    assert_eq!(s.eng.hit_pages(&t, &[]), 0);
    s.check().unwrap();
}

#[test]
fn retype_moves_evictable_huge_pages_between_leaves() {
    // leaf a: 1 MiB (ratio 2), leaf b: 2 MiB (ratio 1); H = 2 MiB.
    let ts = TestSpec::new().full("a", 1).full("b", 2).max_seq_len(112);
    let mut s = Sim::new(&ts, 12);
    // Cache 6 pages of each leaf, then demand enough of b that the pristine pages run
    // out and evictable a-pages must be retyped.
    for i in 0..3 {
        run_and_finish(&mut s, r(i + 1), &prompt(140 + i, 6, 1), 112);
    }
    let retypes: u64 = s.eng.stats().retypes.values().sum();
    assert!(
        retypes > 0,
        "the pool is too small to hold three prompts without retyping"
    );
    assert!(
        s.eng.stats().retypes.keys().any(|(from, _)| from.is_some()),
        "{:?}",
        s.eng.stats().retypes
    );
    s.check().unwrap();
}

#[test]
fn fungibility_fill_with_one_leaf_release_fill_with_another() {
    let ts = TestSpec::new().full("a", 1).full("b", 2).max_seq_len(112);
    let mut s = Sim::new(&ts, 12);
    let (a, b) = (LeafId(0), LeafId(1));
    // Phase 1: leaf a and b both demanded by one request; the pool is typed by both.
    let t = prompt(10, 6, 1);
    run_and_finish(&mut s, r(1), &t, 112);
    let used = s.eng.usage();
    assert!(used.leaves[a.index()].evictable > 0 && used.leaves[b.index()].evictable > 0);
    // Phase 2: a different family forces eviction/retyping across leaves.
    for i in 0..6 {
        let t2 = prompt(20 + i, 6, 1);
        run_and_finish(&mut s, r(10 + i), &t2, 112);
    }
    let u = s.eng.usage();
    // Every huge page is either pristine, evictable, or holds cached pages:
    // none stranded by a request, since all requests finished.
    assert_eq!(u.leaves.iter().map(|l| l.active).sum::<u64>(), 0);
    s.check().unwrap();
}

#[test]
fn seats_are_capped_and_freed_at_release() {
    let ts = TestSpec::new().full("kv", 1).full("pad", 2).max_batch(2);
    let mut s = Sim::new(&ts, 30);
    let t1 = prompt(30, 2, 1);
    let t2 = prompt(31, 2, 1);
    let t3 = prompt(32, 2, 1);
    s.admit(r(1), &t1, &[], 33).unwrap();
    s.admit(r(2), &t2, &[], 33).unwrap();
    assert_eq!(s.admit(r(3), &t3, &[], 33), Err(Refusal::Seats));
    assert_eq!(s.eng.seated(), 2);
    // A released request stops counting at once, even though its lease holds pages.
    s.release(r(1), Release::Cancel);
    assert_eq!(s.eng.seated(), 1);
    s.admit(r(3), &t3, &[], 33).unwrap();
    s.check().unwrap();
    assert_eq!(s.admit(r(2), &t2, &[], 33), Err(Refusal::Duplicate(r(2))));
}

#[test]
fn no_room_refuses_cleanly_and_a_max_request_always_fits_an_empty_pool() {
    // Boot check B guarantees a maximum-length request fits an empty pool, so
    // `NeverFits` is a defensive refusal only.
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_seq_len(112);
    let mut s = Sim::new(&ts, 12);
    let plan = s.eng.plan().clone();
    let need =
        super::accounting::huge_pages_needed(&plan, &super::accounting::max_request_demand(&plan));
    assert!(need <= u64::from(plan.huge_pages));
    let a = prompt(41, 6, 1);
    let b = prompt(42, 6, 1);
    s.admit(r(2), &a, &[], 97).unwrap();
    s.eng.grow(r(2), 112, 97).unwrap();
    assert_eq!(s.admit(r(3), &b, &[], 97), Err(Refusal::NoRoom));
    s.check().unwrap();
    assert_eq!(s.eng.seated(), 1);
    assert_eq!(s.eng.stats().refusals, 1);
}

#[test]
fn own_hit_pages_are_not_supply_for_their_own_admission() {
    // Only the request's own cached prefix could be evicted to make room:
    // admission must refuse rather than claim pages it would then need.
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_seq_len(112);
    let mut s = Sim::new(&ts, 12);
    let t = prompt(50, 4, 1);
    run_and_finish(&mut s, r(1), &t, 81);
    // A hog takes everything the cached prefix does not occupy.
    let hog = prompt(51, 4, 1);
    let mut id = 100;
    // fill with live requests until refused
    loop {
        let h = prompt(id, 4, 1);
        if s.admit(r(id), &h, &[], 81).is_err() {
            break;
        }
        id += 1;
        if id > 120 {
            break;
        }
    }
    let _ = hog;
    // Whatever the state, a `true` from can_satisfy must never be followed by an Oom:
    // the admission either succeeds or is refused cleanly.
    let res = s.admit(r(7), &t, &[], 81);
    assert!(matches!(res, Ok(_) | Err(Refusal::NoRoom | Refusal::Seats)));
    s.check().unwrap();
}

#[test]
fn window_leaf_reclaims_slid_pages_and_hits_on_its_tail() {
    // kv full (ratio 1 at H = 2 MiB... ), window 32 tokens = 2 pages of tail.
    let ts = TestSpec::new().full("kv", 2).window("w", 32, 1);
    let mut s = Sim::new(&ts, 60);
    let (kv, w) = (LeafId(0), LeafId(1));
    let t = prompt(60, 10, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    // After a long prefill the window leaf holds only the last pages.
    let req = s.eng.request(r(1)).unwrap();
    let held_w: Vec<u32> = req.slots[w.index()].held().map(|(p, _)| p).collect();
    assert!(
        held_w.len() <= 4,
        "window leaf holds a bounded tail, got {held_w:?}"
    );
    assert!(held_w.contains(&9), "the newest page is held");
    assert_eq!(
        req.slots[kv.index()].held().count(),
        11,
        "full leaf keeps every page"
    );
    s.check().unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // A second request hits through the window tail: endpoint 10 needs pages 8, 9.
    let adm = s.admit(r(2), &t, &[], 164).unwrap();
    assert_eq!(adm.cached_tokens, 160);
    s.check().unwrap();
    // The window leaf holds the tail, null elsewhere.
    let req = s.eng.request(r(2)).unwrap();
    assert!(req.slots[w.index()].pages[..8].iter().all(|p| p.is_null()));
    assert!(!req.slots[w.index()].pages[8].is_null());
}

/// A replayed window (a drafter's) needs only the pages below a hit that the
/// drafter reads from the request's prompt end on. A request keeps its
/// prompt-end window `Default` and its generation-end window `Demoted`. A next
/// turn that adds less than a window restores the part of the kept window it
/// reads and passes the rest, which goes `Demoted`; one that adds a whole
/// window needs none of it; and a hit where nothing is kept stops where the
/// prompt end starts reading.
#[test]
fn a_replayed_window_hit_needs_only_what_its_prompt_end_reads() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window();
    let mut s = Sim::new(&ts, 60);
    let w = LeafId(1);
    let t = prompt(62, 10, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.decode(r(1), 48).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // The prompt-end window, pages 8 and 9, stays `Default`; the
    // generation-end window, pages 11 and 12, goes first.
    let buckets: Vec<Bucket> = s.eng.pool().evictable_pages(w).map(|k| k.bucket).collect();
    assert_eq!(buckets.iter().filter(|b| **b == Bucket::Default).count(), 2);
    assert_eq!(buckets.iter().filter(|b| **b == Bucket::Demoted).count(), 2);
    let keys = s.eng.chain_keys(&t, &[], 10);
    let kept = |s: &Sim, p: usize| {
        let node = s.eng.chain().lookup(keys[p]).expect("published");
        s.eng.chain().node(node).local_page(w).expect("kept")
    };
    let (page8, page9) = (kept(&s, 8), kept(&s, 9));

    // A page past the prompt end, the drafter reads from page 9: the turn
    // restores it and passes page 8.
    let short = [t.clone(), prompt(63, 1, 0)].concat();
    let adm = s.admit(r(2), &short, &[], short.len() as u32).unwrap();
    assert_eq!((adm.cached_tokens, adm.replays_window), (160, false));
    let req = s.eng.request(r(2)).unwrap();
    assert!(req.slots[w.index()].pages[8].is_null());
    assert_eq!(req.slots[w.index()].pages[9], page9);
    assert_eq!(s.eng.pool().meta(w, page8).bucket, Bucket::Demoted);
    s.prefill(r(2), 16).unwrap();
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();

    // A whole window past the hit, the drafter reads nothing below it, and
    // the turn passes the rest of the kept window.
    let long = [t.clone(), prompt(64, 2, 4)].concat();
    let adm = s.admit(r(3), &long, &[], 16).unwrap();
    assert_eq!((adm.cached_tokens, adm.replays_window), (160, false));
    let req = s.eng.request(r(3)).unwrap();
    assert!(req.slots[w.index()].pages[..10].iter().all(|p| p.is_null()));
    assert_eq!(s.eng.pool().meta(w, page9).bucket, Bucket::Demoted);
    s.release(r(3), Release::Cancel);
    s.drop_all_leases();

    // No window is kept at 96 tokens, so a fork there stops at page 5, where
    // its prompt end starts reading, and computes the rest.
    let fork = [t[..6 * PAGE].to_vec(), prompt(65, 1, 0)].concat();
    let adm = s.admit(r(4), &fork, &[], 16).unwrap();
    assert_eq!((adm.cached_tokens, adm.replays_window), (80, false));
    s.check().unwrap();
}

/// A hit the full leaf holds deeper than the drafter's window charges the
/// pages it stopped short of to the drafter's leaf.
#[test]
fn a_hit_capped_by_a_missing_window_page_is_charged_to_the_window_leaf() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window();
    let mut s = Sim::new(&ts, 60);
    let t = prompt(62, 10, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.decode(r(1), 48).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert!(s.eng.stats().prefix_hit_tokens_lost.is_empty());
    // The fork's prompt end reads the window from page 5, which nothing
    // kept: the full leaf holds 6 pages, the joint hit stops at 5.
    let fork = [t[..6 * PAGE].to_vec(), prompt(65, 1, 0)].concat();
    let adm = s.admit(r(2), &fork, &[], 16).unwrap();
    assert_eq!(adm.cached_tokens, 80);
    let lost: Vec<_> = s
        .eng
        .stats()
        .prefix_hit_tokens_lost
        .clone()
        .into_iter()
        .collect();
    assert_eq!(lost, vec![(LeafId(1), PAGE as u64)]);
    s.check().unwrap();
}

/// A kept prompt-end window page that a live request still holds, and that a
/// longer turn passes, ranks `Demoted` in place, so it stays `Demoted` once its
/// holder decodes on and lets it go.
#[test]
fn a_passed_replayed_window_page_a_live_request_holds_demotes_at_release() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window();
    let mut s = Sim::new(&ts, 60);
    let w = LeafId(1);
    let t = prompt(62, 10, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let keys = s.eng.chain_keys(&t, &[], 10);
    let node = s.eng.chain().lookup(keys[8]).expect("published");
    let page8 = s.eng.chain().node(node).local_page(w).expect("kept");
    let short = [t.clone(), prompt(63, 1, 0)].concat();
    s.admit(r(2), &short, &[], short.len() as u32).unwrap();
    let meta = s.eng.pool().meta(w, page8);
    assert_eq!(
        (meta.state, meta.bucket),
        (PageState::Active, Bucket::Demoted)
    );
    s.decode(r(1), 48).unwrap();
    s.release(r(1), Release::Finish);
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    let meta = s.eng.pool().meta(w, page8);
    assert_eq!(
        (meta.state, meta.bucket),
        (PageState::Evictable, Bucket::Demoted)
    );
    s.check().unwrap();
}

/// A request alone in a pool of the boot minimum keeps its whole hit on a kept
/// replayed window: the pages its hit claims there are part of its own window,
/// so they count once, not both as held and as demand. A 48-token window at
/// ratio 2 fills its huge pages with no spare slot.
#[test]
fn a_lone_request_keeps_its_hit_on_a_kept_replayed_window_at_the_minimum_pool() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 48, 1)
        .replayed_window();
    let plan = Sim::new(&ts, 60).eng.plan().clone();
    let need =
        super::accounting::huge_pages_needed(&plan, &super::accounting::max_request_demand(&plan));
    // `Sim::new` adds each leaf's pinned huge page to the ones it is given.
    let mut s = Sim::new(&ts, need - plan.leaves.len() as u64);
    assert_eq!(u64::from(s.eng.plan().huge_pages), need);
    let t = prompt(62, 10, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // The drafter reads from page 8, so the hit claims kept pages 8 and 9.
    let next = [t.clone(), prompt(63, 1, 0)].concat();
    let adm = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(adm.cached_tokens, 160);
    s.check().unwrap();
}

#[test]
fn window_pages_outside_anchor_windows_are_demoted_when_they_slide_out() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .max_seq_len(1024);
    let mut s = Sim::new(&ts, 80);
    let w = LeafId(1);
    // Long enough that the first stride anchor (pages 14, 15) slides out too.
    let t = prompt(61, 30, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    // page 0 slid out first. Anchor windows (W = 2 pages, S = 16): pages with p mod 16 >= 14.
    // Reclaimed published pages: p mod 16 < 14 are Demoted; 14 and 15 stay Default.
    let (mut demoted, mut default) = (0, 0);
    for k in s.eng.pool().evictable_pages(w) {
        match k.bucket {
            Bucket::Demoted => demoted += 1,
            Bucket::Default => default += 1,
            Bucket::Dead => panic!("unexpected dead bucket"),
        }
    }
    assert!(
        demoted > 0 && default > 0,
        "demoted {demoted}, default {default}"
    );
    s.check().unwrap();
}

#[test]
fn a_demoted_window_hit_becomes_the_new_prompts_retained_tail() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .max_seq_len(1024);
    let mut s = Sim::new(&ts, 80);
    let long = prompt(62, 30, 4);
    run_and_finish(&mut s, r(1), &long, 16);
    let short = &long[..=6 * PAGE];
    let keys = s.eng.chain_keys(short, &[], 6);
    let leaf = LeafId(1);
    let node = s.eng.chain().lookup(keys[4]).unwrap();
    let page = s.eng.chain().node(node).local_page(leaf).unwrap();
    assert_eq!(s.eng.pool().meta(leaf, page).bucket, Bucket::Demoted);
    let admitted = s.admit(r(2), short, &[], 16).unwrap();
    assert_eq!(admitted.cached_tokens, 6 * PAGE as u32);
    s.prefill(r(2), 16).unwrap();
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    assert_eq!(s.eng.pool().meta(leaf, page).bucket, Bucket::Default);
    assert_eq!(s.eng.pool().evictable_pages(leaf).last().unwrap().id, page);
    s.check().unwrap();
}

#[test]
fn an_unstamped_private_window_copy_survives_loss_on_release_or_reclaim() {
    for reclaim in [false, true] {
        let ts = TestSpec::new().full("kv", 2).window("window", 32, 1);
        let mut s = Sim::new(&ts, 80);
        let t = prompt(73, 6, 1);
        let leaf = LeafId(1);
        s.admit(r(1), &t, &[], 16).unwrap();
        s.admit(r(2), &t, &[], 16).unwrap();
        s.prefill(r(1), 16).unwrap();
        prefill_unstamped(&mut s, r(2), 16);
        let private = s.eng.request(r(2)).unwrap().slots[leaf.index()].pages[4];
        assert!(s.eng.pool().meta(leaf, private).node.is_none());
        s.release(r(1), Release::Finish);
        s.drop_all_leases();
        let keys = s.eng.chain_keys(&t, &[], 6);
        for key in &keys[4..6] {
            let node = s.eng.chain().lookup(*key).unwrap();
            let original = s.eng.chain().node(node).local_page(leaf).unwrap();
            assert_ne!(original, private);
            s.eng.evict_cached(leaf, original);
        }
        assert_eq!(s.eng.pool().meta(leaf, private).state, PageState::Active);
        assert_eq!(
            s.eng.request(r(2)).unwrap().slots[leaf.index()].pages[4],
            private
        );
        if reclaim {
            s.decode(r(2), 32).unwrap();
            s.decode(r(2), 16).unwrap();
        } else {
            s.release(r(2), Release::Finish);
            s.drop_all_leases();
        }
        let node = s.eng.chain().lookup(keys[4]).unwrap();
        assert_eq!(s.eng.chain().node(node).local_page(leaf), Some(private));
        // Slid out while the request decodes, the page is in its prompt
        // checkpoint's window, which it holds (`hold.rs`).
        let state = if reclaim {
            PageState::Active
        } else {
            PageState::Evictable
        };
        assert_eq!(s.eng.pool().meta(leaf, private).state, state);
        assert_eq!(s.eng.pool().meta(leaf, private).bucket, Bucket::Default);
        assert_eq!(s.eng.hit_pages(&t, &[]), 6);
        s.check().unwrap();
    }
}

#[test]
fn checkpoint_windows_survive_reuse_under_a_different_prompt_end() {
    let ts = TestSpec::new()
        .full("full", 1)
        .window("window", 32, 1)
        .max_seq_len(1024);
    let mut s = Sim::new(&ts, 200);
    let long = prompt(75, 30, 4);
    run_and_finish(&mut s, r(1), &long, 16);
    let leaf = LeafId(1);
    let keys = s.eng.chain_keys(&long, &[], 30);
    let node = s.eng.chain().lookup(keys[4]).unwrap();
    let checkpoint = s.eng.chain().node(node).local_page(leaf).unwrap();
    assert!(!s.eng.pool().meta(leaf, checkpoint).window_checkpoint);
    let short = &long[..=6 * PAGE];
    run_and_finish(&mut s, r(2), short, 16);
    assert!(s.eng.pool().meta(leaf, checkpoint).window_checkpoint);
    for key in &keys[6..12] {
        let node = s.eng.chain().lookup(*key).unwrap();
        let id = s.eng.chain().node(node).local_page(leaf).unwrap();
        s.eng.evict_cached(leaf, id);
    }
    let medium = &long[..=12 * PAGE];
    assert_eq!(
        s.admit(r(3), medium, &[], 16).unwrap().cached_tokens,
        6 * PAGE as u32
    );
    s.prefill(r(3), 16).unwrap();
    assert_eq!(s.eng.pool().meta(leaf, checkpoint).bucket, Bucket::Default);
    assert!(s.eng.pool().meta(leaf, checkpoint).window_checkpoint);
    s.eng.evict_cached(leaf, checkpoint);
    assert!(!s.eng.pool().meta(leaf, checkpoint).window_checkpoint);
    let reused = s.eng.pool.alloc_pristine(leaf).unwrap();
    assert_eq!(reused, checkpoint);
    assert!(!s.eng.pool().meta(leaf, reused).window_checkpoint);
    s.eng.release_page(leaf, reused);
    s.sync();
    s.check().unwrap();
}

#[test]
fn an_unstamped_private_window_checkpoint_marks_its_existing_canonical_copy() {
    let ts = TestSpec::new()
        .full("full", 1)
        .window("window", 32, 1)
        .max_seq_len(1024);
    let mut s = Sim::new(&ts, 200);
    let long = prompt(76, 30, 4);
    let short = &long[..=6 * PAGE];
    let leaf = LeafId(1);
    s.admit(r(1), &long, &[], 16).unwrap();
    s.admit(r(2), short, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let keys = s.eng.chain_keys(short, &[], 6);
    let node = s.eng.chain().lookup(keys[4]).unwrap();
    let canonical = s.eng.chain().node(node).local_page(leaf).unwrap();
    assert!(!s.eng.pool().meta(leaf, canonical).window_checkpoint);
    prefill_unstamped(&mut s, r(2), 16);
    let private = s.eng.request(r(2)).unwrap().slots[leaf.index()].pages[4];
    assert_ne!(canonical, private);
    assert_eq!(s.eng.pool().meta(leaf, private).state, PageState::Active);
    assert!(s.eng.pool().meta(leaf, private).node.is_none());
    assert!(s.eng.pool().meta(leaf, canonical).window_checkpoint);
    assert_eq!(s.eng.pool().meta(leaf, canonical).bucket, Bucket::Default);
    s.check().unwrap();
}

#[test]
fn window_demand_counts_the_window_plus_the_chunk() {
    let ts = TestSpec::new().full("kv", 2).window("w", 32, 1);
    let s = Sim::new(&ts, 60);
    let e = &s.eng;
    // 64-token chunk from a cold start: 4 pages in both leaves.
    let d = e.demand_for_admit(64, 0, false);
    assert_eq!(d.pages.to_vec(), vec![4, 4]);
    // After a 5-page hit, chunk through 8 pages: kv needs 3; the window starts at
    // max(held_end = 5, ws(q = 80) = floor((80 - 32 + 1) / 16) = 3) = 5: 3 pages.
    let d = e.demand_for_admit(128, 5, false);
    assert_eq!(d.pages.to_vec(), vec![3, 3]);
    // The decode reserve adds one page per Full leaf and one turnover page per window.
    let d = e.demand_for_admit(128, 5, true);
    assert_eq!(d.pages.to_vec(), vec![4, 4]);
}

#[test]
fn a_paged_scratch_leaf_stages_its_block_in_lut_column_zero() {
    // The V4.1 compressor-state ring: a Paged-bound scratch leaf (one block
    // a request, addressed by its own kernels through LUT column zero, see
    // pool/spec.rs). The step must stage a LUT for it like every paged leaf,
    // or a unified batch's grouping dies with "step has no lookup table for
    // leaf".
    let ts = TestSpec::new()
        .full("kv", 1)
        .paged_scratch("ring", 2)
        .max_batch(3);
    let mut s = Sim::new(&ts, 30);
    let (kv, ring) = (LeafId(0), LeafId(1));
    let t1 = prompt(70, 2, 1);
    let t2 = prompt(71, 2, 1);
    s.admit(r(1), &t1, &[], 33).unwrap();
    s.admit(r(2), &t2, &[], 33).unwrap();
    s.prefill(r(1), 33).unwrap();
    s.prefill(r(2), 33).unwrap();
    let batch = [(r(1), 33), (r(2), 33)];
    let m = s.eng.step_metadata(0, &batch, 4);
    let width = m.lut_width as usize;
    let lut = m
        .luts
        .iter()
        .find(|l| l.leaf == ring)
        .expect("the paged scratch leaf stages a LUT");
    for (b, id) in [(0usize, r(1)), (1usize, r(2))] {
        let page = s.eng.request(id).unwrap().slots[ring.index()].pages[0];
        assert!(!page.is_null(), "row {b} holds a real scratch block");
        assert_eq!(lut.rows[b * width], page.0, "column zero names it");
        assert!(
            lut.rows[b * width + 1..(b + 1) * width]
                .iter()
                .all(|&x| x == s.eng.plan.null_id(ring).0),
            "one block a request: the rest of the row is the null page"
        );
    }
    // Padded rows stay the null page everywhere.
    let null = s.eng.plan.null_id(ring).0;
    assert!(lut.rows[2 * width..4 * width].iter().all(|&x| x == null));
    // The full leaf keeps its own LUT; the ring stages no row table.
    assert!(m.luts.iter().any(|l| l.leaf == kv));
    assert!(m.rows.iter().all(|t| t.leaf != ring));
    s.check().unwrap();
}

#[test]
fn scratch_pages_are_per_request_and_never_cached() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .scratch_zeroed("ring", 2)
        .max_batch(3);
    let mut s = Sim::new(&ts, 30);
    let (kv, ring) = (LeafId(0), LeafId(1));
    let t1 = prompt(70, 3, 1);
    let t2 = prompt(71, 3, 1);
    s.admit(r(1), &t1, &[], 49).unwrap();
    s.admit(r(2), &t2, &[], 49).unwrap();
    let (p1, p2) = (s.eng.request(r(1)).unwrap(), s.eng.request(r(2)).unwrap());
    let (s1, s2) = (
        p1.slots[ring.index()].pages[0],
        p2.slots[ring.index()].pages[0],
    );
    assert!(!s1.is_null() && !s2.is_null() && s1 != s2);
    s.prefill(r(1), 49).unwrap();
    s.prefill(r(2), 49).unwrap();
    // scratch pages are never in a chain node or a bucket
    assert!(s.eng.pool().evictable_pages(ring).next().is_none());
    assert!(
        s.eng
            .chain()
            .iter()
            .all(|(_, n)| n.local().iter().all(|(l, _)| *l != ring))
    );
    assert_eq!(s.eng.pool().meta(ring, s1).node, None);
    // ZeroInit scratch: a zero op per admission was replayed.
    assert_eq!(s.mem.tag(ring, s1), super::testing::Tag::Empty);
    // After release the page stays with the lease and is not reusable until it drops.
    let before = s.eng.usage().leaves[ring.index()];
    let lease = s.release(r(1), Release::Finish).unwrap();
    assert_eq!(
        s.eng.usage().leaves[ring.index()].active,
        before.active,
        "still held by the lease"
    );
    assert!(s.eng.lease_pages(lease).unwrap().contains(&(ring, s1)));
    s.drop_all_leases();
    assert_eq!(s.eng.usage().leaves[ring.index()].active, before.active - 1);
    s.check().unwrap();
    let _ = kv;
}

#[test]
fn a_huge_page_typed_to_scratch_returns_to_pristine_and_can_be_retyped() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .scratch("ring", 2)
        .max_batch(2)
        .max_seq_len(160);
    let mut s = Sim::new(&ts, 12);
    let t = prompt(72, 2, 1);
    s.admit(r(1), &t, &[], 33).unwrap();
    let pristine_before = s.eng.usage().pristine;
    s.release(r(1), Release::Cancel);
    s.drop_all_leases();
    assert!(
        s.eng.usage().pristine > pristine_before,
        "scratch and kv huge pages came back"
    );
    // Now the freed pages are usable by another leaf mix.
    let t2 = prompt(73, 9, 1);
    s.admit(r(2), &t2, &[], 145).unwrap();
    s.check().unwrap();
}

#[test]
fn an_import_does_not_zero_a_handoff_row() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .paged_scratch("ring", 2)
        .zero_fresh()
        .max_batch(2);
    let mut s = Sim::new(&ts, 12);
    let tokens = prompt(41, 1, 3);
    let asked = Admit {
        id: r(1),
        tokens: &tokens,
        media: &[],
        through: 18,
        presence: None,
        peer: None,
    };
    s.eng
        .try_admit(&asked, AdmitCtx::import(false))
        .expect("admit import");
    let row = s.eng.request(r(1)).unwrap().slots[1].pages[0];
    assert!(!row.is_null());
    assert!(
        !s.eng.take_ops().iter().any(|op| matches!(
            op,
            super::ops::Op::Zero { leaf: LeafId(1), id } if *id == row
        )),
        "the pending zero would race the transfer"
    );
}

#[test]
fn a_spec_shadow_is_not_a_handoff_row() {
    let ts = TestSpec::new().full("kv", 1).scratch("verify", 1);
    let plan = ts.plan(60);
    assert!(!plan.leaves[1].handoff_row());
}

#[test]
fn an_import_lands_the_live_pair_without_restoring() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(2);
    let mut s = Sim::new(&ts, 40);
    let tokens = prompt(42, 2, 1);
    let asked = Admit {
        id: r(1),
        tokens: &tokens,
        media: &[],
        through: 33,
        presence: None,
        peer: None,
    };
    s.eng
        .try_admit(&asked, AdmitCtx::import(true))
        .expect("admit import");
    let rec = &s.eng.request(r(1)).unwrap().rec[0];
    assert_eq!(rec.depth_tokens, 33);
    assert_eq!(rec.retired_tokens, 33);
    let live = rec.live.clone();
    assert!(live.iter().all(|id| !id.is_null()));
    let ops = s.eng.take_ops();
    assert!(!ops.iter().any(|op| match op {
        super::ops::Op::Zero { leaf, id } => {
            [LeafId(1), LeafId(2)].contains(leaf) && live.contains(id)
        }
        super::ops::Op::Copy { leaf, dst, .. } => {
            [LeafId(1), LeafId(2)].contains(leaf) && live.contains(dst)
        }
        super::ops::Op::PeerCopy { .. } => false,
    }));
}

#[test]
fn padded_rows_are_inert() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent("state", 2)
        .scratch("ring", 2)
        .max_batch(3);
    let mut s = Sim::new(&ts, 40);
    for i in 0..3 {
        let t = prompt(100 + i, 2, 1);
        s.admit(r(i + 1), &t, &[], 33).unwrap();
        s.prefill(r(i + 1), 33).unwrap();
    }
    let batch = [(r(1), 33), (r(2), 33), (r(3), 33)];
    let m = s.eng.step_metadata(0, &batch, 6);
    // Padded rows carry no live id: every LUT entry and row id of a padded
    // row is its leaf's null page.
    let n = m.cache_lengths.len();
    let width = m.lut_width as usize;
    for lut in &m.luts {
        let null = s.eng.plan.null_id(lut.leaf).0;
        assert!(
            lut.rows[m.real_rows * width..n * width]
                .iter()
                .all(|v| *v == null)
        );
    }
    for t in &m.rows {
        let null = s.eng.plan.null_id(t.leaf);
        for b in m.real_rows..n {
            for layer in 0..t.layers {
                let want = super::metadata::row_id(null, t.layers, layer);
                assert_eq!(
                    t.rows[layer as usize * n + b],
                    want,
                    "row {b} layer {layer}"
                );
            }
        }
    }
    assert_eq!(m.real_rows, 3);
    assert_eq!(m.cache_lengths, vec![33, 33, 33, 0, 0, 0]);
    // Every real row has a live id; no scratch id equals a live id in the same leaf.
    let state_rows = &m.rows[0];
    let ring_rows = &m.rows[1];
    for b in 0..3 {
        assert_ne!(state_rows.rows[b], 0);
        assert_ne!(ring_rows.rows[b], 0);
    }
    // Row-id columns do not depend on the batch order.
    let permuted = [(r(3), 33), (r(1), 33), (r(2), 33)];
    let m2 = s.eng.step_metadata(0, &permuted, 6);
    for (b, id) in [(0usize, r(3)), (1, r(1)), (2, r(2))] {
        let orig = batch.iter().position(|(i, _)| *i == id).unwrap();
        for layer in 0..4usize {
            assert_eq!(
                m2.rows[1].rows[layer * 6 + b],
                m.rows[1].rows[layer * 6 + orig]
            );
            assert_eq!(
                m2.rows[0].rows[layer * 6 + b],
                m.rows[0].rows[layer * 6 + orig]
            );
        }
    }
}

#[test]
fn preempt_commits_full_pages_and_resume_is_a_normal_admission() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(110, 5, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.decode(r(1), 3).unwrap();
    let (lease, tokens) = s.preempt(r(1)).unwrap();
    // Everything but the partial tail is committed; the lease keeps pages pinned.
    s.eng.drop_lease(lease);
    s.leases.clear();
    s.sync();
    s.check().unwrap();
    assert_eq!(
        s.eng.usage().leaves.iter().map(|l| l.active).sum::<u64>(),
        0,
        "no private pages remain"
    );
    assert_eq!(s.eng.seated(), 0);
    // Resume: a hit on everything committed, recompute the rest.
    let adm = s.admit(r(1), &tokens, &[], 16 * 6 + 7).unwrap();
    assert_eq!(
        adm.cached_tokens, 80,
        "5 committed pages (the tail is below one page)"
    );
    assert_eq!(s.eng.stats().preempts, 1);
}

#[test]
fn a_preempted_request_whose_pages_were_evicted_recomputes_from_the_last_hit() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(111, 5, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let (_, tokens) = s.preempt(r(1)).unwrap();
    s.drop_all_leases();
    // Evict the whole cache: resume starts cold.
    let n = s.reset();
    assert!(n > 0);
    let adm = s.admit(r(1), &tokens, &[], 16).unwrap();
    assert_eq!(adm.cached_tokens, 0);
    s.check().unwrap();
}

#[test]
fn grow_is_atomic_and_reports_the_leaf_that_ran_out() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_seq_len(112);
    let mut s = Sim::new(&ts, 12);
    s.admit(r(1), &prompt(120, 1, 1), &[], 17).unwrap();
    s.admit(r(2), &prompt(121, 1, 1), &[], 17).unwrap();
    // r1 grows to the full length; the pool (12 huge pages) cannot also grow r2.
    s.eng.grow(r(1), 96, 17).unwrap();
    let before = s.eng.usage();
    let err = s.eng.grow(r(2), 112, 17).unwrap_err();
    assert!(matches!(err, super::request::GrowError::Oom(_)), "{err:?}");
    assert_eq!(s.eng.usage(), before, "a failed grow allocates nothing");
    s.check().unwrap();
}

#[test]
fn unknown_and_loading_requests_cannot_grow() {
    let mut s = Sim::new(&one_full(), 30);
    assert!(matches!(
        s.eng.grow(r(1), 16, 0),
        Err(super::request::GrowError::Unknown(_))
    ));
}

#[test]
fn reset_prefix_cache_drops_everything_cached() {
    let mut s = Sim::new(&one_full(), 40);
    run_and_finish(&mut s, r(1), &prompt(130, 4, 1), 80);
    assert!(!s.eng.chain().is_empty());
    let n = s.reset();
    assert_eq!(n, 8, "4 pages in each of two leaves");
    assert!(s.eng.chain().is_empty());
    s.check().unwrap();
    assert_eq!(s.eng.usage().pristine, 40);
}

#[test]
fn a_released_request_cannot_be_hit_through_its_lease_pages_until_published() {
    // Unpublished tail pages return to the free list on drop, never the cache.
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(131, 3, 5);
    s.admit(r(1), &t, &[], 53).unwrap();
    s.prefill(r(1), 53).unwrap();
    s.release(r(1), Release::Cancel);
    let before = s.eng.usage();
    s.drop_all_leases();
    let after = s.eng.usage();
    // 3 pages cached per leaf; the partial tail page freed.
    assert_eq!(after.leaves[0].evictable, 3);
    assert!(
        after.leaves[0].pristine + after.leaves[0].evictable + after.leaves[0].active
            >= before.leaves[0].evictable
    );
    s.check().unwrap();
}

#[test]
fn pins_keep_pages_from_being_evicted_or_retyped() {
    let mut s = Sim::new(&one_full(), 40);
    run_and_finish(&mut s, r(1), &prompt(132, 3, 1), 49);
    let victim = s.eng.pool().lowest_evictable(LeafId(0)).unwrap().id;
    s.eng
        .pool
        .add_pin(LeafId(0), victim, super::tier::TierBits::SAVING);
    assert!(
        s.eng
            .pool()
            .evictable_pages(LeafId(0))
            .all(|k| k.id != victim),
        "a pinned page is not a candidate"
    );
    let h = s.eng.pool.locate(LeafId(0), victim).0;
    assert!(
        !s.eng.pool().is_evictable(h),
        "a huge page with a pinned page is never evictable"
    );
}

#[test]
fn can_satisfy_never_overpromises_against_the_real_allocator() {
    // Randomised over small fixed pools: whenever `can_satisfy` says yes, a clone of
    // the engine allocates the demand in leaf order without an Oom.
    let ts = TestSpec::new()
        .full("a", 1)
        .full("b", 2)
        .full("c", 4)
        .max_seq_len(112);
    for seed in 0..40u64 {
        let mut s = Sim::new(&ts, 14);
        // Build some state: a few finished requests (cached) and a few live ones (held).
        for (k, id) in (0..(2 + seed % 4)).zip(1u64..) {
            let t = family_prompt(
                seed % 3,
                32,
                1000 + seed * 10 + k,
                16 * (1 + (seed % 4) as usize) + 3,
            );
            if s.admit(r(id), &t, &[], 16 * 6).is_ok() {
                s.prefill(r(id), 48).ok();
                if k % 2 == 0 {
                    s.release(r(id), Release::Finish);
                }
            }
        }
        s.drop_all_leases();
        let toks = gen_tokens(seed, 3);
        let d = Demand {
            pages: [
                u32::from(toks[0] as u8 % 9),
                u32::from(toks[1] as u8 % 7),
                u32::from(toks[2] as u8 % 5),
            ]
            .into_iter()
            .collect(),
        };
        let promised = s.eng.can_satisfy(&d);
        let mut c = s.eng.clone();
        let mut ok = true;
        'outer: for leaf in 0..3u16 {
            for _ in 0..d.pages[leaf as usize] {
                if c.alloc_page(LeafId(leaf)).is_err() {
                    ok = false;
                    break 'outer;
                }
            }
        }
        assert!(
            !promised || ok,
            "seed {seed}: can_satisfy({d:?}) promised but the allocator ran out"
        );
        s.check().unwrap();
    }
}

#[test]
fn memory_is_conserved_across_a_churn() {
    let mut s = Sim::new(
        &TestSpec::new()
            .full("kv", 1)
            .full("pad", 2)
            .max_seq_len(112),
        24,
    );
    let m = u64::from(s.eng.plan().huge_pages);
    for i in 0..30u64 {
        let t = prompt(200 + i % 5, 3 + (i % 4) as usize, 2);
        if s.admit(r(i + 1), &t, &[], 64).is_ok() {
            s.prefill(r(i + 1), 64).ok();
            if i % 3 != 0 {
                s.release(r(i + 1), Release::Finish);
            }
        }
        if i % 4 == 3 {
            s.drop_all_leases();
        }
        s.check().unwrap();
        let u = s.eng.usage();
        assert_eq!(u.pristine + u.typed, m);
    }
}

#[test]
fn eviction_chooses_the_cheaper_of_a_little_page_and_an_evictable_huge_page() {
    // leaf a: ratio 2 (1 MiB pages), leaf b: ratio 1 (2 MiB). H = 2 MiB.
    let ts = TestSpec::new().full("a", 1).full("b", 2).max_seq_len(64);
    let mut s = Sim::new(&ts, 6);
    let (a, b) = (LeafId(0), LeafId(1));
    // Hold the free page beside a's null page, which is never evictable.
    let spare = s.eng.alloc_page(a).unwrap();
    let _spare = s.eng.new_lease(vec![(a, spare)]);
    // Fill the pool so every huge page is typed and cached: 4 prompts of 2 pages.
    for i in 0..4u64 {
        run_and_finish(&mut s, r(i + 1), &prompt(300 + i, 2, 1), 33);
    }
    // Take the pristine pages so eviction is the only way to get more.
    let mut hog = Vec::new();
    while s.eng.usage().pristine > 0 {
        hog.push((b, s.eng.alloc_page(b).unwrap()));
    }
    let lease = s.eng.new_lease(hog);
    s.leases.push(lease);
    let u = s.eng.usage();
    assert_eq!(u.pristine, 0, "{u:?}");
    // The head page of a, priced by its huge page's best page while evictable,
    // and the cheapest evictable huge page by its best page.
    let pool = s.eng.pool();
    let head = pool.front(a).unwrap();
    let h = pool.locate(a, head).0;
    let little = if pool.is_evictable(h) {
        pool.max_evictable(h)
    } else {
        pool.evict_key(a, head)
    };
    let cheapest = pool.cheapest_evictable().unwrap();
    let evictable = pool.max_evictable(cheapest);
    let foreign = pool.huge[cheapest as usize].leaf != Some(a);
    // Allocating for `a` takes the cheaper: when a foreign evictable page is
    // cheaper than the head page, the whole huge page is retyped (a retype is
    // counted), else one little page is evicted.
    let before_retypes: u64 = s.eng.stats().retypes.values().sum();
    let before_evict: u64 = s.eng.stats().evictions.values().sum();
    let id = s.eng.alloc_page(a).unwrap();
    s.eng.pool.meta_mut(a, id).node = None;
    let retyped = s.eng.stats().retypes.values().sum::<u64>() > before_retypes;
    let evicted = s.eng.stats().evictions.values().sum::<u64>() - before_evict;
    if evictable < little && foreign {
        assert!(
            retyped,
            "the evictable page ({evictable:?}) is cheaper than the head page ({little:?})"
        );
        assert!(evicted >= 1);
    } else {
        assert!(
            !retyped,
            "the head page ({little:?}) is no dearer than the evictable page ({evictable:?})"
        );
        // A leaf block frees every leaf's page at once.
        assert!(evicted <= 2);
    }
    let lease = s.eng.new_lease(vec![(a, id)]);
    s.leases.push(lease);
    s.check().unwrap();
    let _ = b;
}

/// A leaf with no shared grant must reclaim its oldest eligible page in an
/// active huge page, even if another leaf has an older evictable huge page.
/// Shared pages remain available for the leaves whose grants require them.
#[test]
fn packing_uses_active_lru_without_spending_shared_grants() {
    let ts = TestSpec::new().full("a", 1).full("b", 4).max_seq_len(64);
    let a = LeafId(0);
    let mut checked = 0;
    for seed in 0..60u64 {
        let mut s = Sim::new(&ts, 10);
        let steps = gen_tokens(seed, 14);
        for (step, x) in (0..14u64).zip(steps) {
            let tokens = prompt(1000 * seed + step, 1 + (x % 3) as usize, 1);
            let id = r(step + 1);
            if s.admit(id, &tokens, &[], 33).is_ok() && s.prefill(id, 33).is_ok() {
                if x % 3 == 0 {
                    s.check().unwrap();
                    continue;
                }
                s.release(id, Release::Finish);
                s.drop_all_leases();
            }
            s.check().unwrap();
            let pool = s.eng.pool();
            let Some(own) = pool.active_front(a) else {
                continue;
            };
            let mut copy = s.eng.clone();
            let h = copy.pool().locate(a, own).0;
            let mut grant = super::accounting::Grant {
                budget: std::iter::repeat_n(0, ts.spec().leaves.len()).collect(),
                ..super::accounting::Grant::default()
            };
            let id = copy.alloc_granted(a, &mut grant).unwrap();
            assert_eq!(
                copy.pool().locate(a, id).0,
                h,
                "grant-free allocation must reuse the selected active huge page"
            );
            assert_eq!(grant.units(a), 0);
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "the trace must reach cached capacity in active huge pages"
    );
}

#[test]
fn alternating_demand_phases_strand_no_huge_pages() {
    // Gemma-like window + global and Qwen-like kv + state, alternating heavy phases.
    for ts in [
        TestSpec::new()
            .window("sliding", 32, 4)
            .full("global", 1)
            .max_seq_len(160),
        TestSpec::new()
            .full("kv", 1)
            .recurrent_pair("conv", 1, "state", 2)
            .max_seq_len(128),
    ] {
        let m = super::testing::min_huge_pages(&ts) + 8;
        let mut s = Sim::new(&ts, m);
        for round in 0..6u64 {
            // A phase that wants the first leaf's pages (short prompts, many requests) then one
            // that wants the other's (long prompts).
            let (pages, n) = if round % 2 == 0 { (1, 4) } else { (7, 1) };
            for k in 0..n {
                let id = r(round * 10 + k + 1);
                let t = prompt(400 + round * 10 + k, pages, 1);
                if s.admit(id, &t, &[], 16).is_ok() {
                    s.prefill(id, 16).ok();
                    s.release(id, Release::Finish);
                }
            }
            s.drop_all_leases();
            s.check().unwrap();
            let u = s.eng.usage();
            // Every huge page but the pinned ones.
            assert_eq!(
                u.pristine + u.evictable + s.eng.plan().leaves.len() as u64,
                u64::from(s.eng.plan().huge_pages),
                "round {round}: a huge page is stranded (held or partial) with nothing running: {u:?}"
            );
            assert_eq!(u.leaves.iter().map(|l| l.active).sum::<u64>(), 0);
        }
    }
}

#[test]
fn an_export_lease_pins_a_running_requests_pages() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(500, 3, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let held_before: u64 = s.eng.usage().leaves.iter().map(|l| l.active).sum();
    let lease = s.eng.pin_request(r(1)).unwrap();
    s.check().unwrap();
    // The request finishes, but the export lease keeps every page it saw.
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let held_after: u64 = s.eng.usage().leaves.iter().map(|l| l.active).sum();
    assert!(
        held_after >= held_before - 2,
        "pages pinned by the export lease: {held_after} < {held_before}"
    );
    assert!(held_after > 0);
    s.check().unwrap();
    s.eng.drop_lease(lease);
    s.sync();
    assert_eq!(
        s.eng.usage().leaves.iter().map(|l| l.active).sum::<u64>(),
        0
    );
    s.check().unwrap();
}

#[test]
fn a_coordinator_engine_built_from_an_agreed_plan_shares_window_prefixes() {
    // PP: the coordinator has no data_bytes, only the agreed ratios and M.
    let ts = TestSpec::new()
        .window("sliding", 32, 4)
        .full("global", 1)
        .max_seq_len(160);
    // The logical plan `Plan::from_agreed` gives for two stages of 40 and 30.
    let agreed = ts.plan(40).truncated(30).logical();
    assert!(agreed.layout.is_none());
    assert_eq!(agreed.huge_pages, 30);
    let mut s = Sim::with_engine(Engine::new(
        agreed,
        super::EngineConfig {
            record_events: true,
            ..super::EngineConfig::default()
        },
    ));
    let a = family_prompt(1, 64, 1, 112);
    let b = family_prompt(1, 64, 2, 112);
    s.admit(r(1), &a, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // The second request shares the 4-page prefix through the absolute-LUT window leaf.
    let adm = s.admit(r(2), &b, &[], 16).unwrap();
    assert_eq!(
        adm.cached_tokens, 64,
        "the 4-page prefix is shared through the window leaf's tail"
    );
    s.prefill(r(2), 16).unwrap();
    s.check().unwrap();
    let c = family_prompt(1, 64, 1, 112);
    // The very same prompt hits the whole committed prefix, window tail included.
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    let adm = s.admit(r(3), &c, &[], 16).unwrap();
    assert_eq!(
        adm.cached_tokens, 96,
        "a full hit through the window tail on an agreed (byte-less) plan"
    );
    s.check().unwrap();
}

#[test]
fn a_kvless_model_admits_everything_and_holds_nothing() {
    // FLUX: a spec with zero leaves. Every claim succeeds and holds nothing.
    let mut s = Sim::new(&TestSpec::new().max_batch(3), 0);
    for i in 0..3 {
        s.admit(r(i + 1), &prompt(600 + i, 2, 3), &[], 16).unwrap();
    }
    assert_eq!(
        s.admit(r(9), &prompt(9, 1, 1), &[], 16),
        Err(Refusal::Seats)
    );
    s.prefill(r(1), 16).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    assert!(s.eng.chain().is_empty());
    assert_eq!(s.eng.usage().pristine, 0);
}

#[test]
fn plan_offsets_address_every_block_of_every_leaf_inside_the_arena() {
    let ts = TestSpec::new()
        .full("a", 1)
        .full("b", 2)
        .full("c", 4)
        .max_seq_len(64);
    let plan = ts.plan(30);
    let layout = plan.layout.as_ref().unwrap();
    let pool = plan.pool_bytes().unwrap();
    for l in &plan.leaves {
        let stride = layout.leaves[l.id.index()].stride;
        // block 0 is at arena byte 0, the last block ends at M*H
        assert_eq!(plan.block_offset(l.id, 0).unwrap(), 0);
        let last = u32::try_from(plan.block_count(l.id) - 1).unwrap();
        assert_eq!(
            plan.block_offset(l.id, last).unwrap() + stride,
            pool,
            "{}",
            l.name
        );
        // a huge page holds exactly `ratio` blocks of the leaf: huge page 0
        // holds ids 0..ratio and huge page 1 starts at `ratio`
        assert_eq!(plan.block_offset(l.id, l.ratio).unwrap(), layout.huge_bytes);
    }
}

/// The drafter's pages of `id`, in slot order, without the null head.
fn draft_pages(s: &Sim, id: ReqId, leaf: LeafId) -> Vec<LittleId> {
    s.eng.request(id).expect("seated").slots[leaf.index()]
        .pages
        .iter()
        .copied()
        .filter(|p| !p.is_null())
        .collect()
}

/// A forward that does not run the drafter never writes its leaf, and the
/// drafter's window then reads those positions. So a draft leaf's page taken
/// fresh reads as zeros, at admission and on growth, even when the pool hands
/// back a slot another request just filled.
#[test]
fn a_draft_leaf_takes_recycled_pages_zeroed_at_admission_and_growth() {
    const DRAFT: LeafId = LeafId(1);
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("draft", 64, 1)
        .draft()
        .zero_fresh()
        .prefix_caching(false);
    let mut s = Sim::new(&ts, 40);

    // A fills its draft pages (a drafter forward), then frees them.
    let a = prompt(1, 4, 3);
    s.admit(r(1), &a, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    let a_pages = draft_pages(&s, r(1), DRAFT);
    assert!(
        a_pages
            .iter()
            .all(|&id| matches!(s.mem.tag(DRAFT, id), Tag::Page(_) | Tag::Partial)),
        "A's forwards wrote its draft pages"
    );
    s.release(r(1), Release::Finish);
    s.drop_all_leases();

    // B's base-graph forwards write nothing to the drafter's leaf: each page
    // it takes must read zeros before the first forward that could read it.
    let b = prompt(2, 4, 3);
    s.admit(r(2), &b, &[], 32).unwrap();
    let mut taken = Vec::new();
    for (start, end) in [(0, 32), (32, 48), (48, 64), (64, 80)] {
        if start > 0 {
            s.eng.grow(r(2), end, start).unwrap();
            s.sync();
        }
        for id in draft_pages(&s, r(2), DRAFT) {
            assert_eq!(
                s.mem.tag(DRAFT, id),
                Tag::Empty,
                "draft page {id:?} handed out dirty by step to {end}"
            );
            if !taken.contains(&id) {
                taken.push(id);
            }
        }
    }
    assert!(
        taken.iter().any(|id| a_pages.contains(id)),
        "the scenario must recycle one of A's slots: A {a_pages:?}, B {taken:?}"
    );
    s.check().unwrap();
}

/// A huge page that held another leaf's bytes (fp32 recurrent state, read as
/// bf16 K/V, can be NaN) and is retyped to an attention leaf hands its pages
/// out zeroed: the attention kernel loads the masked tail of a partial page,
/// and a NaN there survives the mask.
#[test]
fn a_page_retyped_from_another_leaf_is_zeroed_before_its_first_forward() {
    const KV: LeafId = LeafId(0);
    const OTHER: LeafId = LeafId(1);
    // kv 1 MiB, other 2 MiB: H = 2 MiB, ratios 2 and 1.
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("other", 2)
        .prefix_caching(false);
    let mut s = Sim::new(&ts, 40);
    // Huge pages 0 and 1 are kv's and other's pinned ones. A takes kv's free
    // slot of huge page 0 and types huge page 2 to other, then frees both.
    let a = prompt(1, 1, 0);
    s.admit(r(1), &a, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let other_page = s.eng.request(r(1)).unwrap().slots[OTHER.index()].pages[0];
    assert_eq!(s.eng.pool.locate(OTHER, other_page).0, 2);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // The kv slot of huge page 2 holds other's bytes: mark it dirty.
    let foreign = s.eng.pool.id_at(KV, 2, 0);
    s.mem.write(KV, foreign, Tag::Partial);
    let own = s.eng.pool.id_at(KV, 0, 1);
    s.mem.write(KV, own, Tag::Partial);
    // B needs three kv pages: the free slot of huge page 0, then huge page 2.
    let b = prompt(2, 2, 3);
    s.admit(r(2), &b, &[], 35).unwrap();
    let pages = s.eng.request(r(2)).unwrap().slots[KV.index()].pages.clone();
    assert!(
        pages.contains(&foreign),
        "B lands on the retyped page: {pages:?}"
    );
    assert_eq!(
        s.mem.tag(KV, foreign),
        Tag::Empty,
        "a page retyped from another leaf is zeroed before B's first forward"
    );
    assert_eq!(
        s.mem.tag(KV, own),
        Tag::Partial,
        "a page of the same leaf keeps its bytes (no zero)"
    );
    s.check().unwrap();
}

/// A disaggregated import lands its KV into the fresh pages before the first
/// forward, so no zero may be queued for them, whether the page holds another
/// leaf bytes (retyped huge page) or its leaf is zero-on-fresh (a draft leaf).
#[test]
fn an_import_landing_into_retyped_or_draft_pages_is_not_zeroed_after_it() {
    const KV: LeafId = LeafId(0);
    const OTHER: LeafId = LeafId(1);
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("other", 2)
        .prefix_caching(false);
    let mut s = Sim::new(&ts, 40);
    let a = prompt(1, 1, 0);
    s.admit(r(1), &a, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    // B imports three kv pages: the free slot of huge page 0, then the
    // retyped huge page 2 (it held "other" bytes).
    let b = prompt(2, 2, 3);
    let asked = crate::pool::Admit {
        id: r(2),
        tokens: &b,
        media: &[],
        through: 35,
        presence: None,
        peer: None,
    };
    s.eng.try_admit(&asked, AdmitCtx::import(false)).unwrap();
    let pages = s.eng.request(r(2)).unwrap().slots[KV.index()].pages.clone();
    let retyped = s.eng.pool.id_at(KV, 2, 0);
    assert!(pages.contains(&retyped), "B lands on the retyped page");
    let _ = OTHER;
    // The transfer lands, then the first forward runs the queued ops.
    for &id in &pages {
        s.mem.write(KV, id, Tag::Partial);
    }
    s.sync();
    for &id in &pages {
        assert_eq!(s.mem.tag(KV, id), Tag::Partial, "landed KV of {id:?} wiped");
    }

    // A draft leaf (zero on fresh) is a transferred paged leaf too.
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("draft", 64, 1)
        .draft()
        .zero_fresh()
        .prefix_caching(false);
    let mut s = Sim::new(&ts, 40);
    let c = prompt(3, 4, 3);
    let asked = crate::pool::Admit {
        id: r(3),
        tokens: &c,
        media: &[],
        through: 32,
        presence: None,
        peer: None,
    };
    s.eng.try_admit(&asked, AdmitCtx::import(false)).unwrap();
    let dp = draft_pages(&s, r(3), LeafId(1));
    assert!(!dp.is_empty());
    for &id in &dp {
        s.mem.write(LeafId(1), id, Tag::Partial);
    }
    s.sync();
    for &id in &dp {
        assert_eq!(s.mem.tag(LeafId(1), id), Tag::Partial, "draft page wiped");
    }
}

/// An import that fails is released (its pages never landed or were never
/// zeroed), and the local prefill that follows takes them through `admit`: a
/// page retyped from another leaf is zeroed then.
#[test]
fn a_released_import_hands_its_retyped_pages_out_zeroed_to_a_local_prefill() {
    const KV: LeafId = LeafId(0);
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("other", 2)
        .prefix_caching(false);
    let mut s = Sim::new(&ts, 40);
    let a = prompt(1, 1, 0);
    s.admit(r(1), &a, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let b = prompt(2, 2, 3);
    let asked = crate::pool::Admit {
        id: r(2),
        tokens: &b,
        media: &[],
        through: 35,
        presence: None,
        peer: None,
    };
    s.eng.try_admit(&asked, AdmitCtx::import(false)).unwrap();
    let pages = s.eng.request(r(2)).unwrap().slots[KV.index()].pages.clone();
    s.sync();
    for &id in &pages {
        s.mem.write(KV, id, Tag::Partial);
    }
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    let c = prompt(3, 2, 3);
    s.admit(r(3), &c, &[], 35).unwrap();
    let taken = s.eng.request(r(3)).unwrap().slots[KV.index()].pages.clone();
    let retyped = s.eng.pool.id_at(KV, 2, 0);
    assert!(taken.contains(&retyped), "the retyped page is reused");
    assert_eq!(
        s.mem.tag(KV, retyped),
        Tag::Empty,
        "retyped page not zeroed"
    );
}

#[test]
fn keyed_resident_pages_answer_as_hashed_ones() {
    // A window leaf beside a full one, so the joint hit is not just the
    // chain depth: the keyed lookup must apply the same rules.
    let ts = TestSpec::new()
        .page_size(4)
        .window("win", 8, 1)
        .full("kv", 1)
        .max_seq_len(256)
        .max_batch(4);
    let mut s = Sim::new(&ts, 256);
    let t = gen_tokens(7, 41);
    run_and_finish(&mut s, r(1), &t, 41);
    assert!(
        s.eng
            .resident_prefix_pages(&s.eng.keys_of(&t, &[]), t.len())
            > 0,
        "the prompt is cached"
    );
    for len in [0, 1, 4, 5, 16, 17, 40, 41] {
        let toks = &t[..len];
        let i64s: Vec<i64> = toks.iter().map(|x| i64::from(*x)).collect();
        let keys = page_hash::hash_pages_with_media(&i64s, 4, &[]);
        assert_eq!(
            s.eng.resident_prefix_pages(&keys, len),
            s.eng.hit_pages(toks, &[]),
            "len {len}"
        );
    }
    // Too few keys for the sequence: the hit stops at the keys.
    let i64s: Vec<i64> = t.iter().map(|x| i64::from(*x)).collect();
    let keys = page_hash::hash_pages_with_media(&i64s[..20], 4, &[]);
    assert_eq!(s.eng.resident_prefix_pages(&keys, 41), 5);
}

/// A lone request served to `max_seq_len` on the smallest pool that passes
/// boot check B must not run dry, however the cache was warmed. Packing that
/// yields to an evictable page spends a shared unit the request's own cached
/// pages would have saved.
#[test]
fn a_lone_max_length_request_fits_a_pool_warmed_by_multi_turn_traffic() {
    let specs = [(1, 2), (1, 4), (1, 8), (2, 4), (1, 1)];
    let mut failures = Vec::new();
    for (si, (a_mib, b_mib)) in specs.into_iter().enumerate() {
        let ts = TestSpec::new()
            .full("a", a_mib)
            .full("b", b_mib)
            .max_seq_len(128);
        let m = super::testing::min_huge_pages(&ts);
        for seed in 0..4000u64 {
            let rnd = gen_tokens(seed * 7 + si as u64, 64);
            let mut pick = rnd.iter().map(|x| *x as usize);
            let mut s = Sim::new(&ts, m);
            let mut id = 0;
            let convs = 3 + pick.next().unwrap() % 12;
            let mut bases = Vec::new();
            for conv in 0..convs {
                let base = gen_tokens(10_000 * (si as u64 + 1) + 31 * seed + conv as u64, 160);
                for turn in 0..=pick.next().unwrap() % 4 {
                    let t = &base[..PAGE * (1 + 2 * turn) + 3];
                    id += 1;
                    if s.admit(r(id), t, &[], 16).is_ok() && s.prefill(r(id), 16).is_ok() {
                        s.release(r(id), Release::Finish);
                    }
                    s.drop_all_leases();
                }
                bases.push(base);
            }
            let base = &bases[pick.next().unwrap() % bases.len()];
            let prompt_len = PAGE * (1 + pick.next().unwrap() % 6) + 3;
            id += 1;
            let served = s
                .admit(r(id), &base[..prompt_len], &[], 16)
                .ok()
                .and_then(|_| s.prefill(r(id), 16).ok())
                .and_then(|()| (prompt_len..128).try_for_each(|_| s.decode(r(id), 1)).ok());
            if served.is_none() {
                failures.push((si, seed));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} lone requests ran dry at the floor, first (spec, seed): {:?}",
        failures.len(),
        failures.first()
    );
}

/// A retype empties an evictable huge page so the allocation can take it; the
/// page must not be left pristine while the leaf's own cached page goes too.
/// One allocation never adds to the pristine pool.
#[test]
fn an_allocation_that_retypes_consumes_the_page_it_emptied() {
    let mut retype_calls = 0;
    for (a_mib, b_mib) in [(1, 4), (1, 2), (2, 4)] {
        let ts = TestSpec::new()
            .full("a", a_mib)
            .full("b", b_mib)
            .max_seq_len(128);
        let m = super::testing::min_huge_pages(&ts);
        for seed in 0..1000u64 {
            let mut s = Sim::new(&ts, m + seed % 6);
            for conv in 0..(4 + seed % 8) {
                let base = gen_tokens(1_000 * seed + conv, 160);
                for turn in 0..=(seed + conv) % 3 {
                    let t = &base[..PAGE * (1 + 2 * turn as usize) + 3];
                    let id = r(100 * conv + turn + 1);
                    if s.admit(id, t, &[], 16).is_ok() && s.prefill(id, 16).is_ok() {
                        s.release(id, Release::Finish);
                    }
                    s.drop_all_leases();
                }
            }
            for n in 0..64u64 {
                let leaf = LeafId(u16::from(gen_tokens(seed * 64 + n, 1)[0].is_multiple_of(2)));
                let before = s.eng.pool().pristine_count();
                let retypes = s.eng.stats().retypes.values().sum::<u64>();
                if s.eng.alloc_page(leaf).is_err() {
                    break;
                }
                if s.eng.stats().retypes.values().sum::<u64>() > retypes {
                    retype_calls += 1;
                    assert!(
                        s.eng.pool().pristine_count() <= before,
                        "seed {seed}: an allocation that retyped left a page pristine"
                    );
                }
            }
        }
    }
    assert!(retype_calls > 0, "the workloads never retyped");
}

/// Losing a reachable full-attention page demotes everything published below
/// it, a bounded number of entries per allocation: descendants that no lookup
/// can reach go before reachable pages without a subtree walk.
#[test]
fn a_lost_prefix_demotes_its_descendants_a_few_per_allocation() {
    let mut s = Sim::new(&one_full().max_seq_len(512), 80);
    let t = prompt(9, 20, 1);
    run_and_finish(&mut s, r(1), &t, 336);
    let (a, b) = (LeafId(0), LeafId(1));
    let keys = s.eng.chain_keys(&t, &[], 20);
    let page = |s: &Sim, i: usize, l: LeafId| {
        let n = s.eng.chain().lookup(keys[i]).unwrap();
        s.eng.chain().node(n).local_page(l).unwrap()
    };
    let dead = |s: &Sim, i: usize| {
        [a, b]
            .into_iter()
            .all(|l| s.eng.pool().meta(l, page(s, i, l)).bucket == Bucket::Dead)
    };
    let victim = page(&s, 1, a);
    s.eng.evict_cached(a, victim);
    assert!(
        (2..20).all(|i| !dead(&s, i)),
        "nothing is walked at the loss"
    );
    let held = s.eng.alloc_page(a).unwrap();
    assert!(
        (2..10).all(|i| dead(&s, i)),
        "one allocation demotes eight entries"
    );
    assert!((10..20).all(|i| !dead(&s, i)));
    let more = s.eng.alloc_page(a).unwrap();
    assert!((2..18).all(|i| dead(&s, i)));
    let lease = s.eng.new_lease(vec![(a, held), (a, more)]);
    s.leases.push(lease);
    s.check().unwrap();
}

fn entry(s: &Sim, t: &[u32], depth: usize) -> super::prefix_index::NodeIdx {
    let keys = s.eng.chain_keys(t, &[], depth as u32);
    s.eng.chain().lookup(keys[depth - 1]).unwrap()
}

/// A released entry links into the leaf-block LRU at once, and only once:
/// with pristine pages left nothing is buffered for the first eviction,
/// however many times the prefix is hit and released.
#[test]
fn releases_with_pristine_pages_left_link_each_block_once() {
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(9, 4, 1);
    for i in 0..50 {
        run_and_finish(&mut s, r(i + 1), &t, 64);
    }
    assert!(s.eng.pool().pristine_count() > 0);
    assert_eq!(s.eng.chain().lru_order(), vec![entry(&s, &t, 4)]);
}

/// A parent pruned by page-level eviction, whose slot a newer entry then
/// reuses, does not move that entry ahead of older leaf blocks.
#[test]
fn a_reused_slot_does_not_jump_the_leaf_block_lru() {
    let (kv, pad) = (LeafId(0), LeafId(1));
    let mut s = Sim::new(&one_full(), 40);
    let old = prompt(21, 1, 1);
    run_and_finish(&mut s, r(1), &old, 64);
    let pair = prompt(22, 2, 1);
    run_and_finish(&mut s, r(2), &pair, 64);
    // Child first: its parent is left childless, then goes too.
    for depth in [2, 1] {
        let n = entry(&s, &pair, depth);
        for l in [kv, pad] {
            let id = s.eng.chain().node(n).local_page(l).unwrap();
            s.eng.evict_cached(l, id);
        }
    }
    let new = prompt(23, 1, 1);
    run_and_finish(&mut s, r(3), &new, 64);
    assert_eq!(
        s.eng.chain().lru_order(),
        vec![entry(&s, &old, 1), entry(&s, &new, 1)]
    );
}

/// An admission that finds a Full ancestor missing leaves alone the held
/// pages of a running request below it: that request republishes the
/// ancestor from its own copy when it finishes, and its pages stay live.
#[test]
fn a_held_path_below_a_privately_held_ancestor_stays_live() {
    let kv = LeafId(0);
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(41, 4, 1);
    run_and_finish(&mut s, r(1), &t, 64);
    s.admit(r(2), &t, &[], 64).unwrap();
    s.prefill(r(2), 64).unwrap();
    let ancestor = s.eng.chain().node(entry(&s, &t, 2)).local_page(kv).unwrap();
    s.eng.drop_published(kv, ancestor);
    s.admit(r(3), &t, &[], 64).unwrap();
    s.release(r(3), Release::Cancel);
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    assert_eq!(
        s.eng.chain().node(entry(&s, &t, 2)).local_page(kv),
        Some(ancestor),
        "the finished request republished its copy"
    );
    for depth in [3, 4] {
        let id = s
            .eng
            .chain()
            .node(entry(&s, &t, depth))
            .local_page(kv)
            .unwrap();
        assert_eq!(
            s.eng.pool().meta(kv, id).bucket,
            Bucket::Default,
            "depth {depth}"
        );
    }
    s.check().unwrap();
}

/// A window-only pool caches only recent windows. Its prefix index keeps an
/// entry per resident page, not one per page of history.
#[test]
fn a_window_only_history_keeps_the_prefix_index_bounded() {
    for pages in [128, 1024, 4096] {
        let ts = TestSpec::new()
            .window("kv", 16, 1)
            .max_seq_len(((pages + 1) * PAGE) as u32);
        let mut s = Sim::new(&ts, 40);
        let t = prompt(51, pages, 1);
        s.admit(r(1), &t, &[], 16).unwrap();
        s.prefill(r(1), 16).unwrap();
        s.release(r(1), Release::Finish);
        s.drop_all_leases();
        let resident: u64 = s
            .eng
            .usage()
            .leaves
            .iter()
            .map(|l| l.evictable + l.active)
            .sum();
        let entries = s.eng.chain().len() as u64;
        assert!(
            entries <= resident,
            "{pages} pages: {entries} entries, {resident} resident"
        );
        s.check().unwrap();
    }
}

/// An entry below a lost prefix whose own `Full` page goes while it is
/// already `Dead` queues its children under its own loss: the lost prefix
/// above coming back drops only that prefix's records.
#[test]
fn a_dead_entry_losing_its_full_page_still_demotes_below_it() {
    let kv = LeafId(0);
    let mut s = Sim::new(&one_full(), 40);
    let t = prompt(61, 4, 1);
    run_and_finish(&mut s, r(1), &t, 64);
    let (a, b, d) = (entry(&s, &t, 1), entry(&s, &t, 2), entry(&s, &t, 4));
    let page = |s: &Sim, n| s.eng.chain().node(n).local_page(kv).unwrap();
    s.eng.evict_cached(kv, page(&s, a));
    s.eng.demote_lost(1);
    assert_eq!(s.eng.pool().meta(kv, page(&s, b)).bucket, Bucket::Dead);
    s.eng.evict_cached(kv, page(&s, b));
    // The lost prefix above comes back before anything drains the queue
    // (`a`'s pad page keeps its entry); `b`'s own loss still demotes `d`.
    let id = s.eng.pool.alloc_pristine(kv).unwrap();
    s.eng.chain.attach(a, kv, id);
    s.eng.pool.meta_mut(kv, id).node = Some(a);
    s.eng.release_page(kv, id);
    s.eng.demote_lost(usize::MAX);
    assert_eq!(s.eng.pool().meta(kv, page(&s, d)).bucket, Bucket::Dead);
}

/// An anchor whose only page was the lost `Full` one goes with it, so the
/// lost records name it by key: once republished, in whatever slot, the
/// branches below it are reachable again and are not demoted.
#[test]
fn a_republished_lost_anchor_stops_demotion_in_a_new_slot() {
    let kv = LeafId(0);
    let ts = TestSpec::new().full("kv", 1).max_seq_len(128);
    let mut s = Sim::new(&ts, 60);
    let branches = 40u64;
    let branch = |b| family_prompt(7, PAGE, b, 2 * PAGE + 1);
    for b in 0..branches {
        run_and_finish(&mut s, r(b + 1), &branch(b), 64);
    }
    let root_t = family_prompt(7, PAGE, 0, PAGE + 1);
    let root_key = s.eng.chain_keys(&root_t, &[], 1)[0];
    let root = s.eng.chain().lookup(root_key).unwrap();
    let root_page = s.eng.chain().node(root).local_page(kv).unwrap();
    s.eng.evict_cached(kv, root_page);
    assert!(
        s.eng.chain().lookup(root_key).is_none(),
        "the root entry went"
    );
    assert_eq!(s.eng.lost.len(), 1, "one cursor, whatever the fanout");
    // Allocations before the root is back demote some branches, rightly.
    run_and_finish(&mut s, r(100), &root_t, 64);
    assert!(!s.eng.lost.is_empty(), "some branches are still queued");
    let reachable_dead = |s: &Sim| {
        (0..branches)
            .filter(|b| {
                let t = branch(*b);
                let n = s.eng.chain().lookup(s.eng.chain_keys(&t, &[], 2)[1]);
                n.and_then(|n| s.eng.chain().node(n).local_page(kv))
                    .is_some_and(|id| s.eng.pool().meta(kv, id).bucket == Bucket::Dead)
                    && s.eng.hit_pages(&t, &[]) == 2
            })
            .count()
    };
    let before = reachable_dead(&s);
    s.eng.demote_lost(usize::MAX);
    assert_eq!(reachable_dead(&s), before, "no branch is demoted after it");
    s.check().unwrap();
}

/// The tree `a ─ b ─┬ c ─ d` / `└ x ─ y` in two `Full` leaves, from two
/// released requests sharing `a b`. Returns the two prompts.
fn shared_tree(s: &mut Sim, family: u64) -> (Vec<u32>, Vec<u32>) {
    let abcd = family_prompt(family, 2 * PAGE, 0, 4 * PAGE + 1);
    let abxy = family_prompt(family, 2 * PAGE, 1, 4 * PAGE + 1);
    run_and_finish(s, r(1), &abcd, 128);
    run_and_finish(s, r(2), &abxy, 128);
    (abcd, abxy)
}

/// Both leaves' buckets at `depth` of `t`, or `None` where nothing is cached.
fn buckets_at(s: &Sim, t: &[u32], depth: usize) -> [Option<Bucket>; 2] {
    let n = entry(s, t, depth);
    [LeafId(0), LeafId(1)].map(|l| {
        let id = s.eng.chain().node(n).local_page(l)?;
        Some(s.eng.pool().meta(l, id).bucket)
    })
}

fn full_page(s: &Sim, t: &[u32], depth: usize) -> LittleId {
    s.eng
        .chain()
        .node(entry(s, t, depth))
        .local_page(LeafId(0))
        .unwrap()
}

const DEAD: [Option<Bucket>; 2] = [Some(Bucket::Dead); 2];

/// Losing `c` demotes only what descends from it: `c`'s other page and `d`.
#[test]
fn losing_a_branch_point_child_demotes_only_its_subtree() {
    let mut s = Sim::new(&one_full(), 40);
    let (abcd, abxy) = shared_tree(&mut s, 81);
    let before: Vec<_> = (1..=4).map(|d| buckets_at(&s, &abxy, d)).collect();
    s.eng.evict_cached(LeafId(0), full_page(&s, &abcd, 3));
    s.eng.demote_lost(usize::MAX);
    assert_eq!(buckets_at(&s, &abcd, 3)[1], Some(Bucket::Dead));
    assert_eq!(buckets_at(&s, &abcd, 4), DEAD);
    let after: Vec<_> = (1..=4).map(|d| buckets_at(&s, &abxy, d)).collect();
    assert_eq!(after, before, "a, b, x and y are untouched");
    assert_eq!(s.eng.hit_pages(&abxy, &[]), 4);
}

/// Losing the shared `b` demotes both branches below it, not `a`.
#[test]
fn losing_a_shared_prefix_demotes_every_branch_below_it() {
    let mut s = Sim::new(&one_full(), 40);
    let (abcd, abxy) = shared_tree(&mut s, 82);
    let a = buckets_at(&s, &abcd, 1);
    s.eng.evict_cached(LeafId(0), full_page(&s, &abcd, 2));
    s.eng.demote_lost(usize::MAX);
    for t in [&abcd, &abxy] {
        assert_eq!(buckets_at(&s, t, 3), DEAD);
        assert_eq!(buckets_at(&s, t, 4), DEAD);
    }
    assert_eq!(buckets_at(&s, &abcd, 1), a, "a is untouched");
}

/// A shared prefix lost and published again before the queue drains (an
/// allocation would drain part of it first, rightly, while `b` is still
/// gone): the drain demotes nothing below it, and `a b c d` hits whole.
#[test]
fn a_shared_prefix_republished_before_the_drain_keeps_its_branches() {
    let mut s = Sim::new(&one_full(), 40);
    let (abcd, abxy) = shared_tree(&mut s, 83);
    let before: Vec<_> = [3, 4]
        .map(|d| [buckets_at(&s, &abcd, d), buckets_at(&s, &abxy, d)])
        .to_vec();
    s.eng.evict_cached(LeafId(0), full_page(&s, &abcd, 2));
    let b = entry(&s, &abcd, 2);
    let id = s.eng.pool.alloc_pristine(LeafId(0)).unwrap();
    s.eng.chain.attach(b, LeafId(0), id);
    s.eng.pool.meta_mut(LeafId(0), id).node = Some(b);
    s.eng.release_page(LeafId(0), id);
    s.eng.demote_lost(usize::MAX);
    let after: Vec<_> = [3, 4]
        .map(|d| [buckets_at(&s, &abcd, d), buckets_at(&s, &abxy, d)])
        .to_vec();
    assert_eq!(after, before, "c, d, x and y stay live");
    assert_eq!(s.eng.hit_pages(&abcd, &[]), 4);
    assert_eq!(s.eng.hit_pages(&abxy, &[]), 4);
}

/// A running request holding `a b x y` keeps all of it live while `c` is
/// lost, and its held `b` cannot be lost at all.
#[test]
fn losing_a_sibling_branch_spares_a_running_request() {
    let mut s = Sim::new(&one_full(), 40);
    let (abcd, abxy) = shared_tree(&mut s, 84);
    s.admit(r(3), &abxy, &[], 128).unwrap();
    s.eng.evict_cached(LeafId(0), full_page(&s, &abcd, 3));
    s.eng.demote_lost(usize::MAX);
    for d in 1..=4 {
        for l in [LeafId(0), LeafId(1)] {
            let id = s
                .eng
                .chain()
                .node(entry(&s, &abxy, d))
                .local_page(l)
                .unwrap();
            let m = s.eng.pool().meta(l, id);
            assert_eq!(m.state, PageState::Active);
            assert!(!m.dead_pending, "depth {d} {l:?}");
        }
    }
    s.check().unwrap();
}

/// Ten branches below `b`: losing one child demotes that subtree alone,
/// and losing `b` demotes all ten, eight entries per allocation's budget.
#[test]
fn a_wide_fanout_demotes_exactly_the_lost_subtree() {
    let mut s = Sim::new(&one_full(), 80);
    let branches: Vec<Vec<u32>> = (0..10)
        .map(|u| family_prompt(85, 2 * PAGE, u, 4 * PAGE + 1))
        .collect();
    for (i, t) in branches.iter().enumerate() {
        run_and_finish(&mut s, r(i as u64 + 1), t, 128);
    }
    s.eng
        .evict_cached(LeafId(0), full_page(&s, &branches[0], 3));
    s.eng.demote_lost(usize::MAX);
    assert_eq!(buckets_at(&s, &branches[0], 4), DEAD);
    for t in &branches[1..] {
        for d in 1..=4 {
            assert_eq!(buckets_at(&s, t, d), [Some(Bucket::Default); 2]);
        }
    }
    s.eng
        .evict_cached(LeafId(0), full_page(&s, &branches[0], 2));
    assert_eq!(s.eng.lost.len(), 1, "one cursor for ten branches");
    let mut calls = 0;
    while !s.eng.lost.is_empty() {
        s.eng.demote_lost(8);
        calls += 1;
    }
    assert!(calls <= 4, "{calls} budgets of 8 for 20 entries");
    assert_eq!(buckets_at(&s, &branches[0], 3), [None, Some(Bucket::Dead)]);
    for t in &branches[1..] {
        assert_eq!(buckets_at(&s, t, 3), DEAD);
        assert_eq!(buckets_at(&s, t, 4), DEAD);
    }
    assert_ne!(buckets_at(&s, &branches[0], 1), DEAD);
}

/// The pages a real publish logs, as 0-based indexes into the prompt's
/// `keys[]`: every logged entry's key is the key at its page index, and
/// every full page is logged (once per leaf it attaches).
#[test]
fn published_pages_log_a_page_index_that_matches_their_key() {
    let mut s = Sim::new(&one_full(), 80);
    s.eng.watch_residency(true);
    let tokens = prompt(700, 6, 3);
    run_and_finish(&mut s, r(1), &tokens, 64);
    let mut log = Vec::new();
    s.eng.take_residency_changes(&mut log);
    let keys = s.eng.chain_keys(&tokens, &[], 6);
    let mut pages: Vec<u32> = log.iter().map(|c| c.page_index).collect();
    pages.sort_unstable();
    pages.dedup();
    assert_eq!(pages, vec![0, 1, 2, 3, 4, 5], "every full page logged");
    for change in &log {
        assert_eq!(keys[change.page_index as usize], change.key);
    }
}

/// Each node's resident pages, keyed by (key, leaf) — the key its presence
/// changes are logged under — with every node's contribution counted
/// separately, so a node detaching while another holds the same leaf still
/// demands a log entry. Tails are not logged, so they contribute none.
fn local_presence(e: &Engine) -> HashMap<(PageKey, LeafId), usize> {
    let mut presence: HashMap<(PageKey, LeafId), usize> = HashMap::new();
    for (_, n) in e.chain().iter() {
        if n.tail != 0 {
            continue;
        }
        for (leaf, _) in n.local() {
            *presence.entry((n.key, *leaf)).or_default() += 1;
        }
    }
    presence
}

/// The presence oracle across a residency-log workload: the net presence
/// by (logged key, leaf) for the net-change check, and the page events
/// since the last drain, so a transition that cancels out within a step —
/// a tail replaced by another tail under the same parent — still demands
/// its log entry.
struct PresenceOracle {
    name: &'static str,
    presence: HashMap<(PageKey, LeafId), usize>,
    key_pages: HashMap<PageKey, u32>,
    log: Vec<ResidencyChange>,
    /// The log key every page event since the last drain requires; a tail's
    /// event names none, since the log does not carry its change.
    required: Vec<PageKey>,
    logged: usize,
    vanished: usize,
}

impl PresenceOracle {
    fn new(name: &'static str, s: &mut Sim, key_pages: HashMap<PageKey, u32>) -> Self {
        s.eng.watch_residency(true);
        let presence = local_presence(&s.eng);
        Self {
            name,
            presence,
            key_pages,
            log: Vec::new(),
            required: Vec::new(),
            logged: 0,
            vanished: 0,
        }
    }

    /// Drain the log and check it against every transition since the last
    /// drain: each page event's key must appear in it, and each net
    /// presence change must appear too.
    fn drain(&mut self, s: &mut Sim) {
        // Direct engine calls (an eviction, a reset) skip the Sim's sync,
        // so flush the page events the reference model has not applied
        // yet before this drain claims them.
        s.sync();
        self.required.extend(
            s.take_page_events_seen()
                .into_iter()
                .filter_map(|e| match e {
                    super::PageEvent::Published { log_key, .. }
                    | super::PageEvent::Evicted { log_key, .. } => log_key,
                }),
        );
        self.log.clear();
        s.eng.take_residency_changes(&mut self.log);
        self.logged += self.log.len();
        for c in &self.log {
            // Every logged entry names a prompt key at its own depth.
            assert_eq!(
                self.key_pages.get(&c.key),
                Some(&c.page_index),
                "{}: {c:?} is no prompt key at that page",
                self.name
            );
        }
        let after = local_presence(&s.eng);
        for key in &self.required {
            assert!(
                self.log.iter().any(|c| c.key == *key),
                "{}: {key:?} missing",
                self.name
            );
        }
        for (k, now) in &after {
            let was = self.presence.get(k).copied().unwrap_or(0);
            if &was != now {
                assert!(
                    self.log.iter().any(|c| c.key == k.0),
                    "{}: {k:?} missing",
                    self.name
                );
            }
        }
        for (k, was) in &self.presence {
            if after.get(k) != Some(was) {
                assert!(
                    self.log.iter().any(|c| c.key == k.0),
                    "{}: {k:?} missing",
                    self.name
                );
                if !after.contains_key(k) {
                    self.vanished += 1;
                }
            }
        }
        self.required.clear();
        self.presence = after;
    }
}

/// Every node whose local presence changed between two drains appears in
/// the drained log, across real pool operations: publish, hit admission,
/// eviction under pressure, a tier save and restore, and a prefix-cache
/// reset. Run on a full-attention pool and on a hybrid one with exact-end
/// tails, so a node touched by a second leaf is covered too.
#[test]
fn every_presence_change_appears_in_the_residency_log() {
    let hybrid = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    for (name, spec) in [("full", one_full()), ("hybrid", hybrid)] {
        presence_log_workload(name, &spec);
    }
}

fn presence_log_workload(name: &'static str, spec: &TestSpec) {
    let mut s = Sim::with_engine(spec.engine_with(
        40,
        super::EngineConfig {
            exact_end_tails: Some(true),
            record_events: true,
            ..super::EngineConfig::default()
        },
    ));
    assert!(s.eng.tails_enabled(), "{name}: tails off");
    s.attach_tier();
    // A hybrid's joint hit needs a recurrent rung, and the default tier
    // takes none, so the restore phase below asks for every rung.
    s.eng.set_tier_rung_saves(super::RungSaves::Every);
    let shared = prompt(700, 6, 1);
    let other = prompt(701, 6, 1);
    // Every key the workload can log an entry for, at its page index.
    let mut key_pages: HashMap<PageKey, u32> = HashMap::new();
    for t in [&shared, &other] {
        for (i, k) in s.eng.chain_keys(t, &[], 6).iter().enumerate() {
            key_pages.insert(*k, i as u32);
        }
    }
    s.retain_page_events();
    let mut o = PresenceOracle::new(name, &mut s, key_pages);

    run_and_finish(&mut s, r(1), &shared, 64);
    o.drain(&mut s);
    // A second family, then a full hit on the first: neither changes the
    // first family's presence, but the hit path runs anyway.
    run_and_finish(&mut s, r(2), &other, 64);
    o.drain(&mut s);
    run_and_finish(&mut s, r(3), &shared, 64);
    o.drain(&mut s);
    assert!(
        s.eng.stats().tails_published > 0,
        "{name}: the workload never published a tail"
    );
    // The releases posted tier saves; the pages only become evictable
    // once the saves complete.
    s.finish_saves(true);
    o.drain(&mut s);
    // Evict the shared prefix page by page, as pressure would: each
    // eviction detaches a leaf's page and must be logged.
    for d in 1..=6 {
        let node = s.eng.chain().node(entry(&s, &shared, d));
        let pages: Vec<(LeafId, LittleId)> = node.local().to_vec();
        for (leaf, id) in pages {
            // A coupled sibling may already have gone with an earlier page.
            if s.eng.pool().meta(leaf, id).state == PageState::Evictable {
                s.eng.evict_cached(leaf, id);
            }
        }
        o.drain(&mut s);
    }
    s.finish_saves(true);
    o.drain(&mut s);
    // The tier restores what was evicted, which re-attaches pages.
    let shared_keys = s.eng.chain_keys(&shared, &[], 6);
    let has_pages =
        |m: &HashMap<(PageKey, LeafId), usize>, k: &PageKey| m.keys().any(|(key, _)| key == k);
    let snap = local_presence(&s.eng);
    let missing: Vec<PageKey> = shared_keys
        .iter()
        .filter(|k| !has_pages(&snap, k))
        .copied()
        .collect();
    assert!(
        !missing.is_empty(),
        "{name}: the eviction never removed a shared page"
    );
    s.admit(r(90), &shared, &[], 64).expect("admit");
    s.finish_loads(true);
    // The restored request carries on and finishes, which republishes the
    // identical tail under the restored parent.
    s.prefill(r(90), 64).expect("prefill");
    o.drain(&mut s);
    s.release(r(90), Release::Finish);
    s.drop_all_leases();
    o.drain(&mut s);
    let snap = local_presence(&s.eng);
    assert!(
        missing.iter().any(|k| has_pages(&snap, k)),
        "{name}: the tier restore re-attached no evicted page"
    );
    // The tails go while their parents hold pages; a tail's eviction logs
    // nothing, since no consumer walks its slot key.
    let tails: Vec<Vec<(LeafId, LittleId)>> = s
        .eng
        .chain()
        .iter()
        .filter(|(_, n)| n.tail > 0)
        .map(|(_, n)| n.local().to_vec())
        .collect();
    assert!(!tails.is_empty(), "{name}: no tail left to evict");
    for pages in &tails {
        for (leaf, id) in pages {
            if s.eng.pool().meta(*leaf, *id).state == PageState::Evictable {
                s.eng.evict_cached(*leaf, *id);
            }
        }
    }
    o.drain(&mut s);
    // A prefix-cache reset drops every cached page: it evicts page by
    // page, so every presence change must still be logged.
    s.eng.reset_prefix_cache();
    o.drain(&mut s);
    assert!(
        o.logged > 0,
        "{name}: the workload never logged a presence change"
    );
    assert!(
        o.vanished > 0,
        "{name}: the workload never evicted a published page"
    );
    s.check().expect("invariants");
}

/// One request live beside the two cached pages of a finished one, which fill
/// its kv huge page (four pages each; pad has one). Nine huge pages are
/// pristine and two more hold only cached pad pages.
fn live_beside_cached() -> Sim {
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("pad", 4)
        .max_seq_len(112);
    let mut s = Sim::new(&ts, 12);
    s.admit(r(2), &prompt(141, 4, 0), &[], 16).unwrap();
    run_and_finish(&mut s, r(1), &prompt(140, 2, 0), 32);
    assert_eq!(cached_in(&s.eng, LeafId(0)), 2);
    assert_eq!(s.eng.pool().active_free(LeafId(0)), 0);
    let usage = s.eng.usage();
    assert_eq!((usage.pristine, usage.evictable), (9, 2));
    s
}

fn demand_of(kv: u32, pad: u32) -> Demand {
    let mut d = Demand::zeros(2);
    d.add(LeafId(0), kv);
    d.add(LeafId(1), pad);
    d
}

/// The row's two new kv pages fit in the cached slots of its huge page. With
/// huge pages nobody is promised, the grow opens one and the cached prefix
/// still serves a hit.
#[test]
fn a_reserved_grow_keeps_cached_pages_while_spare_huge_pages_remain() {
    let mut s = live_beside_cached();
    let mut outstanding = demand_of(2, 3);
    s.eng
        .grow_reserved(r(2), 48, 0, Some(&mut outstanding))
        .unwrap();
    assert_eq!(cached_in(&s.eng, LeafId(0)), 2, "{:?}", s.eng.usage());
    assert_eq!(outstanding, demand_of(0, 1), "less the pages it took");
    let hit = s.admit(r(3), &prompt(140, 3, 0), &[], 48).unwrap();
    assert_eq!(hit.cached_tokens, 32);
    s.check().unwrap();
}

/// The same grow when the seated requests are promised every shared huge
/// page or more, or when nothing prices the promise: it takes the cached
/// slots, and what is left of the promise still fits. A plain grow opens a
/// huge page for kv and breaks it.
#[test]
fn a_reserved_grow_evicts_when_every_shared_huge_page_is_promised() {
    let mut s = live_beside_cached();
    let mut promised = demand_of(2, 11);
    assert!(s.eng.can_satisfy(&promised));
    assert!(!s.eng.can_satisfy(&demand_of(2, 12)));
    let mut plain = s.eng.clone();
    plain.grow(r(2), 48, 0).unwrap();
    assert!(!plain.can_satisfy(&demand_of(0, 9)));

    let mut unpriced = s.eng.clone();
    unpriced.grow_reserved(r(2), 48, 0, None).unwrap();
    assert_eq!(cached_in(&unpriced, LeafId(0)), 0);

    // A demand that runs high until it no longer fits spares nothing, not
    // even the huge page it needs for kv.
    let mut high = s.eng.clone();
    let mut over = demand_of(4, 11);
    assert!(!high.can_satisfy(&over));
    high.grow_reserved(r(2), 48, 0, Some(&mut over)).unwrap();
    assert_eq!(cached_in(&high, LeafId(0)), 0);

    s.eng
        .grow_reserved(r(2), 48, 0, Some(&mut promised))
        .unwrap();
    assert_eq!(cached_in(&s.eng, LeafId(0)), 0);
    assert_eq!(promised, demand_of(0, 9));
    assert!(s.eng.can_satisfy(&promised));
    s.check().unwrap();
}
