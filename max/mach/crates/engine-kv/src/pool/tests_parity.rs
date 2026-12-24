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
//! Principles MAX's Python Jenga KV tests check that the other pool test
//! files did not: LRU eviction order of released prefixes, free pages
//! before cached ones, reset beside a running request, duplicate
//! publication, long requests through a small
//! window pool, sequence-length ceilings, oversize arithmetic, miss
//! accounting, chunk alignment, placeholder tokens, write-through order,
//! scratch pages across checkpoints, state pages across forwards that
//! publish nothing, a cancelled request's rung, failed or oversized tier
//! loads, and a tier hit whose landing evicts a drafter page it passes.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use super::{
    Admit, AdmitCtx, Demand, Engine,
    geometry::plan,
    hit::RuleKind,
    invariants::check_invariants,
    request::{Refusal, Release},
    spec::LeafId,
    testing::{Sim, TestSpec, gen_tokens},
    tests_engine::{PAGE, prompt, r, run_and_finish},
};

/// One full leaf, one page per huge page: every page is its own huge page, so
/// the pool of `m` huge pages holds exactly `m` little pages.
fn single() -> TestSpec {
    TestSpec::new().full("kv", 1).max_seq_len(96)
}

fn evictions(e: &Engine) -> u64 {
    e.stats().evictions.values().sum()
}

// ---- LRU order (free-list tests of MAX: recycle order, tail first) ---------

/// A released request's tail pages are reused first, so the head of its
/// prefix is the last thing overwritten and still serves the next request
/// that shares it.
#[test]
fn a_released_prefix_is_evicted_tail_first() {
    let mut s = Sim::new(&single(), 8);
    let a = prompt(1, 4, 1);
    run_and_finish(&mut s, r(1), &a, 80);
    assert_eq!(s.eng.hit_pages(&a, &[]), 4);
    // 4 cached + 4 pristine: five pages for an unrelated request cost one
    // cached page, and it must be the deepest one.
    let b = prompt(2, 4, 1);
    s.admit(r(2), &b, &[], 80).unwrap();
    assert_eq!(evictions(&s.eng), 1);
    assert_eq!(
        s.eng.hit_pages(&a, &[]),
        3,
        "the tail went, the head stayed"
    );
    s.check().unwrap();
    // 3 cached + 5 pristine: six pages cost one more, again the deepest left.
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    let c = prompt(3, 5, 1);
    s.admit(r(3), &c, &[], 96).unwrap();
    assert_eq!(evictions(&s.eng), 2);
    assert_eq!(
        s.eng.hit_pages(&a, &[]),
        2,
        "pages 3 then 2 went, 0 and 1 stay"
    );
    s.check().unwrap();
}

/// The queue is least-recently-released first across requests: the older
/// prefix goes before the newer one.
#[test]
fn the_least_recently_released_prefix_is_evicted_first() {
    let mut s = Sim::new(&single(), 8);
    let (a, b) = (prompt(4, 3, 1), prompt(5, 3, 1));
    run_and_finish(&mut s, r(1), &a, 64);
    run_and_finish(&mut s, r(2), &b, 64);
    assert_eq!((s.eng.hit_pages(&a, &[]), s.eng.hit_pages(&b, &[])), (3, 3));
    // 6 cached + 2 pristine: a 4-page request evicts two cached pages.
    let c = prompt(6, 3, 1);
    s.admit(r(3), &c, &[], 64).unwrap();
    assert_eq!(evictions(&s.eng), 2);
    assert_eq!(s.eng.hit_pages(&b, &[]), 3, "the newer prefix is untouched");
    assert!(s.eng.hit_pages(&a, &[]) < 3, "the older one paid");
    s.check().unwrap();
}

/// Pristine and free pages are handed out before any cached page is evicted:
/// a request that fits beside the cache does not cost it anything.
#[test]
fn cached_pages_are_kept_while_free_pages_remain() {
    let mut s = Sim::new(&single(), 8);
    let a = prompt(7, 3, 1);
    run_and_finish(&mut s, r(1), &a, 64);
    let b = prompt(8, 2, 1);
    s.admit(r(2), &b, &[], 48).unwrap();
    s.prefill(r(2), 48).unwrap();
    assert_eq!(evictions(&s.eng), 0);
    assert_eq!(s.eng.hit_pages(&a, &[]), 3);
    s.check().unwrap();
}

/// Each leaf has its own eviction queue: taking a page out of one leaf's queue
/// leaves every page of the other cached and queued.
#[test]
fn evicting_a_page_of_one_leaf_keeps_the_other_leaf_queue_intact() {
    let ts = TestSpec::new().full("a", 1).full("b", 1).max_seq_len(96);
    let mut s = Sim::new(&ts, 20);
    let (a, b) = (LeafId(0), LeafId(1));
    run_and_finish(&mut s, r(1), &prompt(26, 3, 1), 64);
    let queued = |s: &Sim, l: LeafId| s.eng.pool().evictable_pages(l).count();
    assert_eq!((queued(&s, a), queued(&s, b)), (3, 3));
    let tail = s.eng.pool().evictable_pages(a).last().unwrap();
    s.eng.evict_cached(a, tail.id);
    assert_eq!(queued(&s, a), 2);
    assert_eq!(queued(&s, b), 3, "b's queue is intact");
    assert!(
        s.eng
            .pool()
            .evictable_pages(b)
            .all(|k| { s.eng.pool().meta(b, k.id).state == super::slab::PageState::Evictable })
    );
    s.check().unwrap();
}

// ---- reset beside a running request ---------------------------------------

/// A reset drops every cached page no request holds (MAX's "drop every commit
/// no request is holding"): what a running request holds stays published and
/// hit-able, and the request keeps running.
#[test]
fn reset_prefix_cache_leaves_a_running_requests_pages_alone() {
    let mut s = Sim::new(&single(), 12);
    let t = prompt(9, 3, 1);
    s.admit(r(1), &t, &[], 49).unwrap();
    s.prefill(r(1), 49).unwrap();
    assert_eq!(s.eng.hit_pages(&t, &[]), 3);
    let held: Vec<_> = s.eng.request(r(1)).unwrap().slots[0].held().collect();
    // A finished request's pages beside it are cached and go.
    let other = prompt(19, 2, 1);
    s.admit(r(2), &other, &[], 33).unwrap();
    s.prefill(r(2), 33).unwrap();
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    assert_eq!(s.eng.hit_pages(&other, &[]), 2);
    assert_eq!(
        s.reset(),
        2,
        "only the released request's pages were cached"
    );
    assert_eq!(s.eng.hit_pages(&other, &[]), 0, "the cached prefix is gone");
    assert_eq!(
        s.eng.hit_pages(&t, &[]),
        3,
        "the held prefix stays hit-able"
    );
    let after: Vec<_> = s.eng.request(r(1)).unwrap().slots[0].held().collect();
    assert_eq!(held, after, "the running request keeps its pages");
    s.check().unwrap();
    // It keeps running, and a second reset changes nothing.
    s.decode(r(1), 1).unwrap();
    assert_eq!(s.reset(), 0);
    assert_eq!(s.eng.hit_pages(&t, &[]), 3);
    s.check().unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert_eq!(s.eng.hit_pages(&t, &[]), 3);
    s.check().unwrap();
    assert!(s.reset() > 0);
    assert!(s.eng.chain().is_empty());
    s.check().unwrap();
}

/// A new request shares the prefix a running request still holds after a reset.
#[test]
fn a_reset_prefix_still_serves_a_new_request() {
    let mut s = Sim::new(&single(), 12);
    let t = prompt(9, 3, 1);
    s.admit(r(1), &t, &[], 49).unwrap();
    s.prefill(r(1), 49).unwrap();
    s.reset();
    let adm = s.admit(r(2), &t, &[], 49).unwrap();
    assert!(adm.cached_tokens > 0, "the held prefix is a hit");
    s.check().unwrap();
}

/// With a window leaf the held pages are the window tail and the full leaf's
/// prefix; the reset evicts what slid out, keeps the chain path to every held
/// page (nodes whose own pages are gone stay for their descendants), and the
/// invariants hold.
#[test]
fn reset_beside_a_running_request_on_a_hybrid_window_model() {
    let ts = TestSpec::new().full("kv", 2).window("w", 32, 1);
    let mut s = Sim::new(&ts, 60);
    let t = prompt(60, 10, 4);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let before = s.eng.hit_pages(&t, &[]);
    assert!(before > 0);
    let held: Vec<_> = (0..2)
        .map(|l| {
            s.eng.request(r(1)).unwrap().slots[l]
                .held()
                .collect::<Vec<_>>()
        })
        .collect();
    let n = s.reset();
    assert!(n > 0, "the slid-out window pages were cached");
    s.check().unwrap();
    assert_eq!(s.eng.hit_pages(&t, &[]), before, "the hit is unchanged");
    for (l, h) in held.iter().enumerate() {
        let now: Vec<_> = s.eng.request(r(1)).unwrap().slots[l].held().collect();
        assert_eq!(h, &now);
    }
    // Every window page the request still holds is published under a node,
    // without retaining empty prefix entries.
    let keys = s.eng.chain_keys(&t, &[], 10);
    let path = s.eng.chain().path(&keys);
    assert_eq!(path.len(), 10, "lookup preserves page positions");
    for (l, pages) in held.iter().enumerate() {
        for (p, id) in pages {
            if let Some(node) = s
                .eng
                .pool()
                .meta(LeafId(u16::try_from(l).unwrap()), *id)
                .node
            {
                assert_eq!(path[*p as usize], Some(node));
            }
        }
    }
    assert!(
        s.eng.usage().leaves.iter().all(|l| l.evictable == 0),
        "nothing unheld stays cached"
    );
    s.decode(r(1), 20).unwrap();
    s.check().unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    assert!(s.reset() > 0);
    assert!(s.eng.chain().is_empty());
    s.check().unwrap();
}

/// A window-only model has no full leaf to anchor a path: a reset beside a
/// running request still leaves a consistent chain.
#[test]
fn reset_beside_a_running_request_on_a_window_only_model() {
    let ts = TestSpec::new().window("w", 32, 1).max_seq_len(512);
    let m = super::testing::min_huge_pages(&ts) + 8;
    let mut s = Sim::new(&ts, m);
    let t = prompt(12, 12, 3);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    let held: Vec<_> = s.eng.request(r(1)).unwrap().slots[0].held().collect();
    assert!(!held.is_empty());
    let nodes = s.eng.chain().len();
    s.reset();
    s.check().unwrap();
    let after: Vec<_> = s.eng.request(r(1)).unwrap().slots[0].held().collect();
    assert_eq!(held, after);
    assert!(s.eng.usage().leaves.iter().all(|l| l.evictable == 0));
    assert!(
        s.eng.chain().iter().all(|(_, n)| !n.local().is_empty()),
        "reset removes empty entries independently of later held pages"
    );
    assert!(s.eng.chain().len() <= nodes);
    // A published held page keeps its node.
    for (p, id) in &after {
        let m = s.eng.pool().meta(LeafId(0), *id);
        if let Some(n) = m.node {
            assert_eq!(s.eng.chain().node(n).local_page(LeafId(0)), Some(*id));
            assert_eq!(s.eng.chain().node(n).depth, p + 1);
        }
    }
    s.decode(r(1), 10).unwrap();
    s.check().unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
}

/// A held recurrent rung page and its KV prefix survive a reset.
#[test]
fn reset_beside_a_running_request_on_a_recurrent_model() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_seq_len(128);
    let mut s = Sim::new(&ts, 40);
    let t = prompt(14, 4, 1);
    s.admit(r(1), &t, &[], 33).unwrap();
    s.prefill(r(1), 33).unwrap();
    s.reset();
    s.check().unwrap();
    s.decode(r(1), 8).unwrap();
    s.check().unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
    assert!(s.eng.usage().leaves.iter().all(|l| l.active == 0));
}

// ---- duplicate publication -------------------------------------------------

/// Two requests that both missed and computed the same pages publish one copy;
/// retired immutable pages share canonical IDs; partial pages remain private.
#[test]
fn identical_prompts_computed_side_by_side_publish_one_copy() {
    let mut s = Sim::new(&single(), 12);
    let t = prompt(10, 3, 1);
    s.admit(r(1), &t, &[], 49).unwrap();
    s.admit(r(2), &t, &[], 49).unwrap();
    s.prefill(r(1), 49).unwrap();
    s.prefill(r(2), 49).unwrap();
    for k in s.eng.chain_keys(&t, &[], 3) {
        let n = s.eng.chain().lookup(k).expect("published");
        assert_eq!(s.eng.chain().node(n).local().len(), 1, "one page per node");
    }
    let (p1, p2) = (s.eng.request(r(1)).unwrap(), s.eng.request(r(2)).unwrap());
    let canonical = p1.slots[0].pages[..3].to_vec();
    assert_eq!(canonical, p2.slots[0].pages[..3]);
    for id in &canonical {
        assert_eq!(s.eng.pool().meta(LeafId(0), *id).refcnt, 2);
    }
    assert_ne!(p1.slots[0].pages[3], p2.slots[0].pages[3]);
    s.check().unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    for id in &canonical {
        assert_eq!(s.eng.pool().meta(LeafId(0), *id).refcnt, 1);
    }
    s.check().unwrap();
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    let u = s.eng.usage();
    assert_eq!(
        u.leaves[0].evictable, 3,
        "only the published copy is cached"
    );
    assert_eq!(u.leaves[0].active, 0);
    s.check().unwrap();
}

// ---- a window leaf recycles what it slid past -------------------------------

/// The window walks forward through a pool far smaller than the sequence.
#[test]
fn a_window_leaf_carries_a_long_request_through_a_small_pool() {
    let ts = TestSpec::new().window("w", 32, 1).max_seq_len(512);
    let m = super::testing::min_huge_pages(&ts);
    let mut s = Sim::new(&ts, m);
    let t = prompt(11, 28, 3); // 451 tokens: far more pages than the pool has
    assert!(28 > m, "the sequence outgrows the pool ({m} pages)");
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    for _ in 0..20 {
        s.decode(r(1), 1).unwrap();
    }
    let held = s.eng.request(r(1)).unwrap().slots[0].held().count();
    assert!(
        held <= 4,
        "the window leaf holds its window, not {held} pages"
    );
    s.check().unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
}

// ---- sequence-length ceilings (boot check B) --------------------------------

fn fits(ts: &TestSpec, m: u64) -> bool {
    plan(&ts.spec(), ts.pool_bytes(m)).is_ok()
}

/// A sliding-window-only model saturates: its demand stops growing with the
/// sequence, so no maximum length can outgrow the pool.
#[test]
fn a_window_only_model_has_no_sequence_ceiling() {
    let ts = TestSpec::new().window("w", 32, 1).max_seq_len(1 << 20);
    let min = super::testing::min_huge_pages(&ts);
    assert!(fits(&ts, min));
    let longer = TestSpec::new().window("w", 32, 1).max_seq_len(1 << 24);
    assert_eq!(super::testing::min_huge_pages(&longer), min);
}

/// Once the window caps, the full leaf alone sets the bound: pages it needs
/// grow with the sequence and the window's do not.
#[test]
fn the_full_leaf_bounds_the_sequence_once_the_window_caps() {
    let short = TestSpec::new()
        .window("w", 32, 1)
        .full("g", 1)
        .max_seq_len(16 * 10);
    let long = TestSpec::new()
        .window("w", 32, 1)
        .full("g", 1)
        .max_seq_len(16 * 20);
    let (ms, ml) = (
        super::testing::min_huge_pages(&short),
        super::testing::min_huge_pages(&long),
    );
    // Ten more pages of sequence cost ten more huge pages (the full leaf's
    // ratio is 1) and nothing for the window.
    assert_eq!(ml - ms, 10);
}

/// Below its saturation point a window leaf still grows like a full one: a
/// sequence shorter than the window needs every page of it.
#[test]
fn a_window_leaf_below_its_window_grows_like_a_full_leaf() {
    let demand = |max_seq_len| {
        let ts = TestSpec::new()
            .window("w", 160, 1)
            .full("g", 1)
            .max_seq_len(max_seq_len);
        let plan = ts.plan(super::testing::min_huge_pages(&ts));
        super::accounting::max_request_demand(&plan).pages.to_vec()
    };
    // Window of 160 tokens reserves ceil(159 / 16) + 1 = 11 pages, and a
    // prefill chunk keeps one more.
    assert_eq!(demand(16 * 5), vec![5, 5], "below the window: like full");
    assert_eq!(demand(16 * 12), vec![12, 12], "at the window");
    assert_eq!(demand(16 * 20), vec![12, 20], "past it the window caps");
}

/// Huge pages are weighted by ratio: a leaf of ratio 10 needs a tenth of a
/// huge page per sequence page.
#[test]
fn a_higher_ratio_grows_leaf_capacity_faster_per_huge_page() {
    // a: 10 MiB pages (ratio 1), b: 1 MiB pages (ratio 10), H = 10 MiB.
    let ts = TestSpec::new()
        .full("a", 10)
        .full("b", 1)
        .max_seq_len(16 * 20);
    // 20 pages of a take 20 huge pages; 20 pages of b take ceil(20 / 10) = 2.
    let min = super::testing::min_huge_pages(&ts);
    assert_eq!(min, 22);
    assert!(!fits(&ts, 21) && fits(&ts, 22));
}

// ---- arithmetic past the integer width -------------------------------------

/// Pages whose LCM does not fit a `u64` are refused, never wrapped into a
/// small geometry.
#[test]
fn an_lcm_past_u64_is_refused_not_wrapped() {
    use super::spec::{KvSpec, LeafKind, LeafRole, LeafSpec, ScratchInit};
    let leaf = |name, bytes: u64, i| LeafSpec {
        name,
        class: super::testing::class_of(LeafKind::Full, i, 1),
        role: LeafRole::Target,
        scratch_init: ScratchInit::None,
        data_bytes: bytes,
        row_bytes: 16,
        align_bytes: 16,
        stride_alignment: None,
        replicated_across_tp: false,
    };
    // 16 * 3^30 and 16 * 5^20 are coprime past 16: the LCM is about 3e29.
    let a = 16 * 3u64.pow(30);
    let b = 16 * 5u64.pow(20);
    let spec = KvSpec {
        page_size: 16,
        leaves: [leaf("a", a, 0), leaf("b", b, 1)].into_iter().collect(),
        max_seq_len: 64,
        max_batch_size: 8,
        prefix_caching: true,
        dp_degree: 1,
    };
    assert!(plan(&spec, u64::MAX).is_err());
}

// ---- admission, accounting and hits -----------------------------------------

/// A miss caches nothing and counts no hit, however much is cached for others.
#[test]
fn a_miss_admits_with_nothing_cached_and_counts_no_hit() {
    let mut s = Sim::new(&single(), 12);
    run_and_finish(&mut s, r(1), &prompt(12, 3, 1), 64);
    let hits = s.eng.stats().prefix_hit_tokens_local;
    let adm = s.admit(r(2), &prompt(13, 3, 1), &[], 64).unwrap();
    assert_eq!(adm.cached_tokens, 0);
    assert!(adm.load.is_none());
    assert_eq!(s.eng.stats().prefix_hit_tokens_local, hits);
    s.check().unwrap();
}

/// A forward is never cut to a state boundary, and where no state can
/// publish (an attention-only pool, or caching off) none does: every forward
/// ends where it was asked to and publishes no rung.
#[test]
fn chunks_ask_for_no_alignment_when_nothing_can_publish() {
    let hybrid = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .prefix_caching(false);
    for (spec, m) in [(single(), 12), (hybrid, 40)] {
        let mut s = Sim::new(&spec, m);
        let t = prompt(14, 4, 5);
        s.admit(r(1), &t, &[], 17).unwrap();
        for want in [17, 31, 33, 48, 69] {
            assert_eq!(s.forward_to(r(1), want).unwrap(), want);
            s.retire_all(r(1));
        }
        assert_eq!(s.eng.stats().rungs_published, 0);
        s.check().unwrap();
    }
}

/// A placeholder in the not-yet-sampled slot never reaches a published key:
/// only pages whose every token is computed are hashed.
#[test]
fn tokens_past_the_computed_boundary_never_reach_a_published_key() {
    let ts = single();
    let t = prompt(15, 3, 1); // 49 tokens; 48 computed, the 49th is newest
    let mut real = ts.engine(12);
    let mut placeholder = ts.engine(12);
    let first = Admit {
        id: r(1),
        tokens: &t,
        media: &[],
        through: 49,
        presence: None,
        peer: None,
    };
    for e in [&mut real, &mut placeholder] {
        e.try_admit(&first, AdmitCtx::default()).unwrap();
    }
    let mut ph = t.clone();
    ph[48] = u32::MAX; // the placeholder
    real.commit(r(1), &t, 48);
    placeholder.commit(r(1), &ph, 48);
    assert_eq!(
        real.chain_keys(&t, &[], 3),
        placeholder.chain_keys(&t, &[], 3)
    );
    assert_eq!(real.hit_pages(&t, &[]), 3);
    assert_eq!(placeholder.hit_pages(&t, &[]), 3, "the same prompt hits");
    check_invariants(&placeholder).unwrap();
}

// ---- write-through order -----------------------------------------------------

/// Saves leave in commit order: each leaf's pages go down the chain, so a
/// failure or an eviction never strands a deep page without its ancestors.
#[test]
fn saves_are_posted_in_commit_order() {
    let mut s = Sim::new(&TestSpec::new().full("kv", 1).max_seq_len(128), 20);
    s.attach_tier();
    let t = prompt(16, 5, 1);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    let posted: Vec<u32> = s.saves_in_flight().iter().map(|x| x.page_index).collect();
    assert_eq!(posted, vec![0, 1, 2, 3, 4]);
    s.finish_saves(true);
    s.check().unwrap();
}

// ---- scratch and state pages across forwards -------------------------------

/// The ring is the one thing that does not move when a checkpoint moves the
/// state onto a successor, and growing again draws no second one.
#[test]
fn a_scratch_page_stays_put_across_checkpoints() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 2)
        .max_seq_len(160);
    let ring = LeafId(3);
    let mut s = Sim::new(&ts, 50);
    let t = prompt(17, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    let before = s.eng.request(r(1)).unwrap().slots[ring.index()]
        .pages
        .clone();
    assert_eq!(before.len(), 1);
    let live0 = s.eng.request(r(1)).unwrap().rec[0].live.clone();
    s.prefill(r(1), 32).unwrap();
    s.decode(r(1), 40).unwrap();
    let req = s.eng.request(r(1)).unwrap();
    assert!(s.eng.stats().rungs_published >= 2, "checkpoints happened");
    assert_ne!(req.rec[0].live, live0, "the state moved onto a successor");
    assert_eq!(req.slots[ring.index()].pages, before, "the ring did not");
    assert_eq!(s.eng.usage().leaves[ring.index()].active, 1);
    s.check().unwrap();
}

/// A forward that publishes nothing leaves the request in the pages it runs
/// in: the live state moves only at a rung.
#[test]
fn state_pages_stay_put_across_forwards_that_publish_nothing() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let mut s = Sim::new(&ts, 40);
    let t = prompt(18, 8, 5);
    s.admit(r(1), &t, &[], 16).unwrap();
    let live = s.eng.request(r(1)).unwrap().rec[0].live.clone();
    // Ends at 16 (page 1), 25 (mid page 1), 31 (mid page 1): none a rung (R = 3).
    for end in [16, 25, 31] {
        s.forward(r(1), end).unwrap();
        s.retire_all(r(1));
        assert_eq!(s.eng.request(r(1)).unwrap().rec[0].live, live);
        assert_eq!(s.eng.stats().rungs_published, 0);
    }
    s.check().unwrap();
}

/// A cancelled request gives its state back unpublished: only a finished (or
/// preempted-at-a-boundary) one leaves a terminal rung. (A decode step that
/// fills a page publishes its rung as it lands, cancelled or not, so the
/// cancelled request stops a step short of the page.)
#[test]
fn a_cancelled_request_publishes_no_terminal_rung() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let state = LeafId(2);
    let rung_at = |s: &Sim, t: &[u32], d: usize| {
        let keys = s.eng.chain_keys(t, &[], d as u32);
        // Too short to fill page `d`: nothing to publish there.
        keys.get(d - 1)
            .and_then(|k| s.eng.chain().lookup(*k))
            .is_some_and(|n| s.eng.chain().node(n).local_page(state).is_some())
    };
    let t = prompt(19, 4, 3); // 67 tokens; decode to 80 (page 5), off the ladder
    for (why, steps, expect) in [(Release::Cancel, 12, false), (Release::Finish, 13, true)] {
        let mut s = Sim::new(&ts, 40);
        s.admit(r(1), &t, &[], 32).unwrap();
        s.prefill(r(1), 32).unwrap();
        s.decode(r(1), steps).unwrap();
        let all = s.reqs[&r(1)].tokens.clone();
        s.release(r(1), why);
        s.drop_all_leases();
        assert_eq!(rung_at(&s, &all, 5), expect, "{why:?}");
        s.check().unwrap();
    }
}

// ---- tier loads that fail or do not fit --------------------------------------

/// A window leaf that was loaded and then lost the copy recomputes like the
/// others and leaves nothing behind.
#[test]
fn a_failed_load_through_a_window_leaf_recomputes_and_leaks_nothing() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .max_seq_len(256);
    let mut s = Sim::new(&ts, 60);
    s.attach_tier();
    let t = prompt(20, 8, 3);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.reset();
    let adm = s.admit(r(2), &t, &[], 16).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    s.finish_loads(false);
    s.check().unwrap();
    // The request is active again and recomputes the whole prompt.
    s.prefill(r(2), 16).unwrap();
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.check().unwrap();
    let u = s.eng.usage();
    assert_eq!(u.leaves.iter().map(|l| l.active).sum::<u64>(), 0);
    assert_eq!(s.eng.tier_in_flight(), (0, 0));
}

/// A hit that claimed a kept replayed window, with the full leaf's pages
/// below it landing from the tier, lets the window go when the load fails:
/// the recompute from the surviving depth writes those slots, which must not
/// hold the shared pages it claimed. A load that reports a failure but landed
/// every page loses nothing, so the claim stays. Nothing leaks.
fn a_claimed_replayed_window_after_a_failed_load(landed_all: bool) {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window()
        .max_seq_len(256);
    let (kv, w) = (LeafId(0), LeafId(1));
    let mut s = Sim::new(&ts, 60);
    s.attach_tier();
    let t = prompt(22, 8, 3);
    s.admit(r(1), &t, &[], t.len() as u32).unwrap();
    s.prefill(r(1), t.len() as u32).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    // The full leaf keeps only its first two pages here; the tier holds the
    // rest, and the prompt-end window stays resident.
    let keys = s.eng.chain_keys(&t, &[], 8);
    for key in &keys[2..] {
        let n = s.eng.chain().lookup(*key).unwrap();
        let id = s.eng.chain().node(n).local_page(kv).unwrap();
        s.eng.evict_cached(kv, id);
    }
    s.sync();
    s.eng.tier_tick(100);
    let adm = s.admit(r(2), &t, &[], 16).unwrap();
    assert_eq!(adm.cached_tokens, 8 * PAGE as u32);
    assert!(!adm.replays_window, "the hit claims the kept window");
    assert!(adm.load.is_some());
    let surviving = if landed_all {
        s.finish_loads_short(&[(kv, 8)]);
        8
    } else {
        s.finish_loads(false);
        2
    };
    s.check().unwrap();
    let req = s.eng.request(r(2)).unwrap();
    assert_eq!(req.computed, surviving * PAGE as u32);
    let window = &req.slots[w.index()];
    assert!(
        (6..8)
            .all(|p| window.pages[p].is_null() != landed_all && window.published[p] == landed_all),
        "a claim survives only a load that landed every page"
    );
    // The request resumes at the surviving depth and has a page for every
    // token it writes.
    let floor = surviving * PAGE as u32;
    let st = s.reqs.get_mut(&r(2)).unwrap();
    (st.stamped, st.retired) = (floor, floor);
    let mut end = floor;
    while end < t.len() as u32 {
        end = (end + 16).min(t.len() as u32);
        s.forward_to(r(2), end).unwrap();
        let p = (end - 1) / PAGE as u32;
        let req = s.eng.request(r(2)).unwrap();
        assert!(!req.slots[w.index()].pages[p as usize].is_null());
        s.retire_all(r(2));
    }
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    s.finish_loads(true);
    s.finish_saves(true);
    s.check().unwrap();
    let u = s.eng.usage();
    assert_eq!(u.leaves.iter().map(|l| l.active).sum::<u64>(), 0);
}

#[test]
fn a_failed_load_releases_a_claimed_replayed_window() {
    a_claimed_replayed_window_after_a_failed_load(false);
}

#[test]
fn a_failed_load_that_landed_every_page_keeps_a_claimed_replayed_window() {
    a_claimed_replayed_window_after_a_failed_load(true);
}

/// No tier holds a replayed window (a drafter's), so a tier hit stops where
/// the drafter starts reading, page 6 here. When the load fails, misses its
/// deadline or lands short, the request recomputes from the surviving depth,
/// and that leaf must hold every page the recompute writes.
fn replayed_window_recomputes_after_a_lost_load(timeout: bool, landed: u32) {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window()
        .max_seq_len(256);
    let w = LeafId(1);
    let mut s = Sim::new(&ts, 60);
    s.attach_tier();
    let t = prompt(21, 8, 3);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.finish_saves(true);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    s.reset();
    s.eng.tier_tick(100);
    let adm = s.admit(r(2), &t, &[], 16).unwrap();
    assert_eq!(adm.cached_tokens, 6 * PAGE as u32);
    if timeout {
        s.eng.tier_tick(1_000);
        s.sync();
    } else {
        s.finish_loads_short(&[(LeafId(0), landed)]);
    }
    s.check().unwrap();
    let floor = landed * PAGE as u32;
    assert_eq!(s.eng.request(r(2)).unwrap().computed, floor);
    let st = s.reqs.get_mut(&r(2)).unwrap();
    (st.stamped, st.retired) = (floor, floor);
    let mut end = floor;
    while end < t.len() as u32 {
        end = (end + 16).min(t.len() as u32);
        s.forward_to(r(2), end).unwrap();
        let p = (end - 1) / PAGE as u32;
        let req = s.eng.request(r(2)).unwrap();
        assert!(
            !req.slots[w.index()].pages[p as usize].is_null(),
            "the replayed window has no page {p} to write through token {end}"
        );
        s.retire_all(r(2));
    }
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    s.finish_loads(true);
    s.finish_saves(true);
    s.check().unwrap();
    let u = s.eng.usage();
    assert_eq!(u.leaves.iter().map(|l| l.active).sum::<u64>(), 0);
    assert_eq!(s.eng.tier_in_flight(), (0, 0));
}

#[test]
fn a_failed_load_recomputes_a_replayed_window_from_the_landed_depth() {
    replayed_window_recomputes_after_a_lost_load(false, 0);
}

#[test]
fn a_timed_out_load_recomputes_a_replayed_window_from_the_landed_depth() {
    replayed_window_recomputes_after_a_lost_load(true, 0);
}

#[test]
fn a_short_load_recomputes_a_replayed_window_from_the_landed_depth() {
    replayed_window_recomputes_after_a_lost_load(false, 5);
}

// ---- state and ring pages are drawn whole or not at all ----------------------

/// A state or ring page is drawn with the first chunk: a request whose
/// attention pages fit but whose state or ring does not is refused whole, and
/// nothing is drawn on the way out.
#[test]
fn a_request_that_cannot_draw_its_state_or_ring_is_refused_whole() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 2)
        .max_batch(16)
        .max_seq_len(128);
    let m = super::testing::min_huge_pages(&ts);
    let mut s = Sim::new(&ts, m);
    let mut id = 1;
    let refusal = loop {
        let t = prompt(100 + id, 1, 1);
        let before = s.eng.usage();
        match s.admit(r(id), &t, &[], 17) {
            Ok(_) => id += 1,
            Err(e) => {
                assert_eq!(s.eng.usage(), before, "a refusal draws nothing");
                break e;
            }
        }
        assert!(id < 40, "the pool never filled");
    };
    assert_eq!(refusal, Refusal::NoRoom);
    // Every seated request holds its state and its ring.
    for req in s.eng.requests() {
        assert_eq!(req.rec[0].live.len(), 2);
        assert_eq!(req.slots[3].held().count(), 1);
    }
    s.check().unwrap();
}

// ---- leaf kinds, hit rules, spec validation ---------------------------------

/// Each leaf kind selects its own hit rule: full attention a run from the root,
/// a window its tail (without the query token), a state an exact checkpoint,
/// and a scratch leaf nothing at all.
#[test]
fn each_leaf_kind_selects_its_hit_rule() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("w", 33, 1)
        .recurrent("state", 1)
        .scratch("ring", 1);
    let e = ts.engine(40);
    let kinds: Vec<RuleKind> = e.rules.iter().map(|r| r.kind).collect();
    assert_eq!(
        kinds,
        vec![
            RuleKind::Full,
            RuleKind::Window { pages: 2 },
            RuleKind::Recurrent,
            RuleKind::Always
        ]
    );
}

/// Scratch leaves are never cacheable and recurrent leaves always are; a
/// replayed window (a pipeline prefill's draft leaf) is cached on the device
/// alone, never in a tier.
#[test]
fn a_scratch_leaf_is_not_cacheable_and_a_recurrent_one_is() {
    let flags = |s: TestSpec| {
        let s = s.spec();
        assert_eq!(s.validate(), Ok(()));
        (s.leaves.iter())
            .map(|l| (l.class.cacheable(), l.class.tiered()))
            .collect::<Vec<_>>()
    };
    let base = || TestSpec::new().full("kv", 1).scratch("ring", 1);
    assert_eq!(
        flags(base().recurrent("rec", 1)),
        [(true, true), (false, false), (true, true)]
    );
    assert_eq!(
        flags(base().window("draft", 32, 1).replayed_window()),
        [(true, true), (false, false), (true, false)]
    );
}

// ---- pricing is read-only ----------------------------------------------------

/// Asking what a prompt would hit, or what it would cost, claims nothing,
/// evicts nothing and does not touch recency.
#[test]
fn pricing_a_prompt_touches_nothing() {
    let mut s = Sim::new(&TestSpec::new().full("kv", 1).full("pad", 2), 40);
    let t = prompt(24, 4, 1);
    run_and_finish(&mut s, r(1), &t, 80);
    let queue = |s: &Sim| {
        (0..2)
            .map(|l| s.eng.pool().unreferenced(LeafId(l)).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let counters = |s: &Sim| {
        let st = s.eng.stats();
        (st.evictions.clone(), st.prefix_hit_tokens_local, st.admits)
    };
    let (before, usage, hits) = (queue(&s), s.eng.usage(), counters(&s));
    for _ in 0..3 {
        assert_eq!(s.eng.hit_pages(&t, &[]), 4);
        assert_eq!(s.eng.hit_pages_with(&t, &[], None), (4, 4));
        assert_eq!(
            s.eng
                .resident_prefix_pages(&s.eng.keys_of(&t, &[]), t.len()),
            4
        );
        let d: Demand = s.eng.demand_for_admit(80, 4, true);
        assert!(s.eng.can_satisfy(&d));
    }
    assert_eq!(queue(&s), before, "recency is untouched");
    assert_eq!(s.eng.usage(), usage, "no page was claimed");
    assert_eq!(counters(&s), hits, "no hit was counted");
    s.check().unwrap();
}

// ---- a state that lands from the tier --------------------------------------

/// A lone request whose full hit would pin pages a maximum-length request
/// needs is served from a shallower hit instead of being refused: hit pages
/// are pinned (and their huge pages typed) by the claim, which can leave a
/// hybrid pool without the room it must always have.
#[test]
fn a_lone_request_degrades_to_a_shallower_hit_when_the_full_hit_pins_too_much() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_seq_len(128);
    // At the floor, the full hit leaves no room.
    let m = super::testing::min_huge_pages(&ts);
    let mut s = Sim::new(&ts, m);
    let a = prompt(71, 1, 1);
    s.admit(r(1), &a, &[], 128).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let mut b = a.clone();
    b.extend(gen_tokens(77, 1));
    assert_eq!(s.eng.hit_pages(&b, &[]), 1, "the prefix is resident");
    let adm = s
        .admit(r(3), &b, &[], 128)
        .expect("a lone request is never refused");
    assert_eq!(adm.cached_tokens, 0, "the full hit would not leave room");
    s.check().unwrap();
    s.prefill(r(3), 32).unwrap();
    s.release(r(3), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
}

/// A tier hit whose landing pages evict the drafter page it passes admits.
/// The prompt's full pages are only in the tier, so the entry the hit passes
/// holds only its replayed-window page. That page is cached, and the pool is
/// full enough that landing the tier pages evicts it and prunes its entry,
/// before the admission demotes the window pages it passes.
#[test]
fn a_tier_hit_that_evicts_the_drafter_page_it_passes_admits() {
    let ts = TestSpec::new()
        .full("kv", 2)
        .window("w", 32, 1)
        .replayed_window()
        .max_batch(64)
        .max_seq_len(256);
    let kv = LeafId(0);
    let mut s = Sim::new(&ts, 40);
    s.attach_tier();
    let t = prompt(21, 10, 0);
    s.admit(r(1), &t, &[], 16).unwrap();
    s.prefill(r(1), 16).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.finish_saves(true);
    let full: Vec<_> = s.eng.pool().evictable_pages(kv).map(|k| k.id).collect();
    for id in full {
        s.eng.evict_cached(kv, id);
    }
    s.check().unwrap();
    let keys = s.eng.chain_keys(&t, &[], 10);
    // A page past the prompt end, the drafter reads from page 9: the hit
    // passes page 8, whose entry holds the drafter's page alone.
    let passed = s
        .eng
        .chain()
        .lookup(keys[8])
        .expect("the drafter keeps page 8");
    assert_eq!(s.eng.chain().node(passed).local().len(), 1);
    // Leave the landing pages too little room without the passed page.
    let mut id = 100;
    while s.eng.usage().pristine > 10 {
        let f = prompt(1000 + id, 1, 0);
        s.admit(r(id), &f, &[], 16).unwrap();
        s.prefill(r(id), 16).unwrap();
        id += 1;
    }
    let short = [t.clone(), prompt(63, 1, 0)].concat();
    let adm = s.admit(r(2), &short, &[], short.len() as u32).unwrap();
    assert_eq!(adm.cached_tokens, 10 * PAGE as u32);
    assert!(
        s.eng.chain().lookup(keys[8]).is_none(),
        "landing evicted the passed page"
    );
    s.check().unwrap();
}
