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
//! Prompt checkpoint holds (`hold.rs`): what a running request holds, that
//! the next turn hits it after eviction pressure, and that a hold gives way to
//! any allocation that needs its pages.
#![allow(clippy::cast_possible_truncation)]

use super::{
    Demand,
    accounting::{self, Held},
    evict::Bucket,
    request::{Admit, AdmitCtx, Release},
    slab::PageState,
    spec::{LeafId, LittleId, ReqId},
    testing::{Sim, TestSpec},
    tests_engine::{PAGE, prompt, r},
};

const W: LeafId = LeafId(1);
const STATE: LeafId = LeafId(2);

/// A full leaf and a 32-token window over 16-token pages: a checkpoint holds
/// two window pages, and prompts of 8 pages and more hold it.
fn windowed() -> TestSpec {
    TestSpec::new().full("kv", 1).window("w", 32, 1)
}

/// A full leaf and a coupled conv + state pair: prompts of 12 pages and more
/// hold their rung (`HOLD_SHARE` x 1.5 / 0.5 full pages).
fn hybrid() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_seq_len(1024)
}

fn held(s: &Sim, id: ReqId) -> Vec<(LeafId, LittleId)> {
    s.eng
        .holds
        .get(&id)
        .map(|h| h.pages.to_vec())
        .unwrap_or_default()
}

/// Run `id` through its prompt (cut at the checkpoint, as the scheduler
/// does) and `decoded` decode steps of one token.
fn run(s: &mut Sim, id: ReqId, tokens: &[u32], decoded: u32) {
    s.admit(id, tokens, &[], tokens.len() as u32).unwrap();
    s.prefill(id, tokens.len() as u32).unwrap();
    for _ in 0..decoded {
        s.decode(id, 1).unwrap();
    }
    s.check().unwrap();
}

/// Evict every cached page of `leaf`, as a long decode under pressure does.
fn evict_all(s: &mut Sim, leaf: LeafId) {
    let cached: Vec<LittleId> = s.eng.pool().evictable_pages(leaf).map(|k| k.id).collect();
    for id in cached {
        if s.eng.pool().meta(leaf, id).state == PageState::Evictable {
            s.eng.evict_cached(leaf, id);
        }
    }
    s.check().unwrap();
}

/// A decoding request holds the window its prompt checkpoint needs, plain or
/// replayed (a drafter's), as each page slides out of its window, and its
/// release caches them again.
#[test]
fn a_decoding_request_holds_its_checkpoint_window_until_it_ends() {
    for spec in [windowed(), windowed().replayed_window()] {
        let mut s = Sim::new(&spec, 60);
        // 133 tokens: the checkpoint is at 8 pages, its window pages 6 and 7.
        let tokens = prompt(993, 8, 5);
        run(&mut s, r(1), &tokens, 0);
        assert!(held(&s, r(1)).is_empty(), "still in the window");
        run_decode(&mut s, r(1), 40);
        let pages = held(&s, r(1));
        let keys = s.eng.chain_keys(&tokens, &[], 8);
        let want: Vec<(LeafId, LittleId)> = [6, 7]
            .iter()
            .map(|p| {
                let n = s.eng.chain().lookup(keys[*p]).unwrap();
                (W, s.eng.chain().node(n).local_page(W).unwrap())
            })
            .collect();
        assert_eq!(pages, want);
        for (leaf, id) in &pages {
            assert_eq!(s.eng.pool().meta(*leaf, *id).state, PageState::Active);
        }
        assert_eq!(s.eng.stats().checkpoint_holds, 1);
        s.release(r(1), Release::Finish);
        s.drop_all_leases();
        for (leaf, id) in &pages {
            assert_eq!(s.eng.pool().meta(*leaf, *id).state, PageState::Evictable);
        }
        assert!(s.eng.holds.is_empty());
        s.check().unwrap();
    }
}

fn run_decode(s: &mut Sim, id: ReqId, n: u32) {
    for _ in 0..n {
        s.decode(id, 1).unwrap();
    }
    s.check().unwrap();
}

/// Preemption drops the hold with the request's other references; the
/// re-admitted request holds its own checkpoint, which ends where it was
/// preempted.
#[test]
fn a_preempted_request_drops_its_hold() {
    let mut s = Sim::new(&windowed().max_seq_len(1024), 100);
    run(&mut s, r(1), &prompt(994, 8, 5), 40);
    let pages = held(&s, r(1));
    assert_eq!(pages.len(), 2);
    let (_, resubmit) = s.preempt(r(1)).unwrap();
    s.drop_all_leases();
    for (leaf, id) in &pages {
        assert_eq!(s.eng.pool().meta(*leaf, *id).state, PageState::Evictable);
    }
    assert!(s.eng.holds.is_empty());
    s.check().unwrap();
    s.admit(r(1), &resubmit, &[], resubmit.len() as u32)
        .unwrap();
    assert!(held(&s, r(1)).is_empty());
    s.check().unwrap();
}

/// The point of the hold: eviction while the request decodes takes every
/// cached window page but the held ones, and a next turn that diverges right
/// after the prompt (a re-rendered reply) resumes at the checkpoint.
#[test]
fn a_held_window_survives_pressure_for_the_next_turn() {
    let mut s = Sim::new(&windowed(), 60);
    let tokens = prompt(995, 8, 5);
    run(&mut s, r(1), &tokens, 40);
    evict_all(&mut s, W);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let mut next = tokens.clone();
    next.extend(prompt(3000, 2, 0));
    let adm = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(
        adm.cached_tokens,
        8 * PAGE as u32,
        "resumes at the checkpoint"
    );
    assert_eq!(s.eng.stats().checkpoint_hold_hits, 1, "a held hit");
    s.check().unwrap();
}

/// The recurrent analogue: the rung at the prompt checkpoint stays held
/// through the decode, survives eviction of every cached rung, and the next
/// turn restores it.
#[test]
fn a_held_rung_survives_pressure_for_the_next_turn() {
    let mut s = Sim::new(&hybrid(), 80);
    // 13 pages and 5 tokens: the prefill is cut at 13 pages, where the rung
    // lands; the next forward moves the live state off it.
    let tokens = prompt(996, 13, 5);
    run(&mut s, r(1), &tokens, 20);
    let pages = held(&s, r(1));
    assert_eq!(pages.len(), 2, "the rung's conv and state pages");
    let keys = s.eng.chain_keys(&tokens, &[], 13);
    let node = s.eng.chain().lookup(keys[12]).unwrap();
    assert_eq!(s.eng.chain().node(node).local_page(STATE), Some(pages[1].1));
    evict_all(&mut s, STATE);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    let mut next = tokens.clone();
    next.extend(prompt(3001, 2, 0));
    let adm = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(
        adm.cached_tokens,
        13 * PAGE as u32,
        "restores the held rung"
    );
    assert_eq!(s.eng.stats().checkpoint_hold_hits, 1, "a held hit");
    assert_eq!(
        s.eng.stats().hold_eligible_admits,
        2,
        "both 13-page prompts may hold"
    );
    s.check().unwrap();
}

/// A checkpoint that would cost more than a quarter of the prompt's KV is not
/// held: a 9-page prompt on the hybrid plan holds nothing.
#[test]
fn a_short_prompt_holds_nothing() {
    let mut s = Sim::new(&hybrid(), 80);
    run(&mut s, r(1), &prompt(997, 9, 5), 20);
    assert!(s.eng.holds.is_empty());
    assert_eq!(s.eng.stats().checkpoint_holds, 0);
    assert_eq!(s.eng.stats().hold_eligible_admits, 0);
}

/// The smallest demand of `leaf` pages that the pool as it stands cannot
/// allocate.
fn first_short(s: &Sim, leaf: LeafId) -> Demand {
    (1..10_000)
        .map(|n| {
            let mut d = Demand::zeros(s.eng.plan().leaves.len());
            d.add(leaf, n);
            d
        })
        .find(|d| accounting::plan(&s.eng.pool, d, &[], &Held::new()).is_err())
        .expect("a pool runs out")
}

/// A hold is spare memory: every fit check prices the pool with it dropped
/// ([`super::Engine::can_satisfy`] agrees with the pool after the drop), and
/// an allocation that needs its pages drops holds oldest first, one request's
/// at a time, until it fits. A request whose hold gave way holds nothing more.
#[test]
fn holds_give_way_oldest_first_and_only_as_needed() {
    let mut s = Sim::new(&hybrid(), 48);
    run(&mut s, r(1), &prompt(998, 13, 5), 20);
    run(&mut s, r(2), &prompt(999, 13, 5), 20);
    let (old, young) = (held(&s, r(1)), held(&s, r(2)));
    assert_eq!((old.len(), young.len()), (2, 2));
    let d = first_short(&s, STATE);
    // The verdict is the pool's once every hold is dropped.
    let mut dropped = s.eng.clone();
    dropped.drop_all_holds();
    assert!(dropped.can_satisfy(&d));
    assert!(s.eng.can_satisfy(&d), "the holds count as cached");
    let _grant = s.eng.room_for(&d, &[]).expect("fits");
    assert_eq!(s.eng.stats().checkpoint_holds_given_way, 1, "one is enough");
    assert!(held(&s, r(1)).is_empty(), "the oldest gave way");
    assert_eq!(held(&s, r(2)), young);
    assert!(accounting::plan(&s.eng.pool, &d, &[], &Held::new()).is_ok());
    s.check().unwrap();
    // r1 holds nothing more, even past its next turn's worth of decode.
    run_decode(&mut s, r(1), 20);
    assert!(held(&s, r(1)).is_empty());
    s.check().unwrap();
}

/// What fits beyond the pool with every hold dropped is refused, and drops
/// no hold.
#[test]
fn a_demand_past_the_dropped_pool_drops_nothing() {
    let mut s = Sim::new(&hybrid(), 48);
    run(&mut s, r(1), &prompt(998, 13, 5), 20);
    let mut dropped = s.eng.clone();
    dropped.drop_all_holds();
    let mut d = Demand::zeros(s.eng.plan().leaves.len());
    d.add(STATE, 1);
    while dropped.can_satisfy(&d) {
        d.add(STATE, 1);
    }
    assert!(!s.eng.can_satisfy(&d));
    assert!(s.eng.room_for(&d, &[]).is_err());
    assert_eq!(s.eng.stats().checkpoint_holds_given_way, 0);
    assert_eq!(held(&s, r(1)).len(), 2);
    s.check().unwrap();
}

/// An admission that fits only once a hold is dropped is admitted, and
/// claims what it hits: the hold gives way first, not after.
#[test]
fn an_admission_that_needs_held_pages_is_admitted() {
    let mut s = Sim::new(&windowed(), 40);
    run(&mut s, r(1), &prompt(1000, 8, 5), 40);
    assert_eq!(held(&s, r(1)).len(), 2);
    // The longest fresh prompt the pool admits, as it stands and with the
    // hold dropped: the hold's pages make the difference.
    let longest = |e: &super::Engine| {
        (1..64)
            .take_while(|&pages| {
                let t = prompt(5000 + pages as u64, pages, 1);
                let a = Admit {
                    id: r(9),
                    tokens: &t,
                    media: &[],
                    through: t.len() as u32,
                    presence: None,
                    peer: None,
                };
                e.clone().try_admit(&a, AdmitCtx::default()).is_ok()
            })
            .last()
            .unwrap_or(0)
    };
    let mut dropped = s.eng.clone();
    dropped.drop_all_holds();
    let fits = longest(&dropped);
    assert_eq!(fits, longest(&s.eng), "the hold costs no admission a page");
    let t = prompt(5000 + fits as u64, fits, 1);
    s.admit(r(3), &t, &[], t.len() as u32).expect("admitted");
    assert_eq!(
        s.eng.stats().checkpoint_holds_given_way,
        1,
        "the longest admission needs the held pages"
    );
    assert!(held(&s, r(1)).is_empty());
    s.check().unwrap();
}

/// A finish whose reply runs pages past the prompt supersedes the prompt-end
/// rung for a next turn that extends the reply, but a held checkpoint stays
/// `Default`: a next turn whose history drops the reply resumes there.
#[test]
fn a_finish_leaves_the_held_checkpoint_undemoted() {
    let mut s = Sim::new(&hybrid(), 80);
    let tokens = prompt(996, 13, 5);
    run(&mut s, r(1), &tokens, 10 * PAGE as u32);
    let pages = held(&s, r(1));
    assert_eq!(pages.len(), 2);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    for (leaf, id) in pages {
        let m = s.eng.pool().meta(leaf, id);
        assert_eq!((m.state, m.bucket), (PageState::Evictable, Bucket::Default));
    }
    let mut next = tokens.clone();
    next.extend(prompt(3001, 2, 0));
    let adm = s.admit(r(2), &next, &[], next.len() as u32).unwrap();
    assert_eq!(adm.cached_tokens, 13 * PAGE as u32);
    s.check().unwrap();
}

/// Two requests decoding the same prompt share its checkpoint: each holds the
/// same window pages, a page only their holds reference counts as cached once,
/// and an allocation that needs it drops both.
#[test]
fn shared_holds_count_as_cached_and_give_way_together() {
    let mut s = Sim::new(&windowed(), 60);
    let tokens = prompt(990, 8, 5);
    s.admit(r(1), &tokens, &[], tokens.len() as u32).unwrap();
    s.prefill(r(1), tokens.len() as u32).unwrap();
    s.admit(r(2), &tokens, &[], tokens.len() as u32).unwrap();
    s.prefill(r(2), tokens.len() as u32).unwrap();
    run_decode(&mut s, r(1), 40);
    run_decode(&mut s, r(2), 40);
    let pages = held(&s, r(1));
    assert_eq!(pages.len(), 2);
    assert_eq!(held(&s, r(2)), pages, "the same checkpoint");
    for (leaf, id) in &pages {
        let m = s.eng.pool().meta(*leaf, *id);
        assert_eq!((m.refcnt, m.holds), (2, 2));
    }
    let d = first_short(&s, W);
    let mut dropped = s.eng.clone();
    dropped.drop_all_holds();
    assert_eq!(s.eng.can_satisfy(&d), dropped.can_satisfy(&d));
    assert!(s.eng.can_satisfy(&d), "the shared pages count as cached");
    let _grant = s.eng.room_for(&d, &[]).expect("fits");
    assert_eq!(s.eng.stats().checkpoint_holds_given_way, 2);
    assert!(held(&s, r(1)).is_empty() && held(&s, r(2)).is_empty());
    s.check().unwrap();
}

/// An identical resubmission restores the prompt checkpoint and holds it as
/// the request that published it did: that boundary is not published again,
/// so without the hold a long decode could see it evicted.
#[test]
fn an_identical_resubmission_holds_the_checkpoint_it_restored() {
    let mut s = Sim::new(&hybrid(), 80);
    let tokens = prompt(986, 13, 5);
    run(&mut s, r(1), &tokens, 4);
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    run(&mut s, r(2), &tokens, 4);
    assert!(
        s.eng.stats().rungs_restored > 0,
        "the resubmission restored"
    );
    assert_eq!(
        held(&s, r(2)).len(),
        2,
        "the restored rung's conv and state"
    );
    s.check().unwrap();
}

/// A drain of one leaf's huge page drops the whole hold of a request with a
/// held page there: a coupled rung's conv and state live in different
/// leaves and huge pages, and neither is left held without the other.
#[test]
fn a_drain_drops_a_coupled_rung_whole() {
    let mut s = Sim::new(&hybrid(), 80);
    run(&mut s, r(1), &prompt(985, 13, 5), 20);
    let pages = held(&s, r(1));
    assert_eq!(pages.len(), 2, "the rung's conv and state pages");
    let (conv, id) = *pages
        .iter()
        .find(|(l, _)| *l != STATE)
        .expect("a conv page");
    let h = s.eng.pool().locate(conv, id).0;
    assert_eq!(s.eng.drop_holds_in(conv, h), 2, "both pages of the rung");
    assert!(held(&s, r(1)).is_empty());
    assert_eq!(s.eng.held_pages(), 0);
    s.check().unwrap();
}

/// `only_held`, which keeps a huge page out of compaction's candidates,
/// says yes exactly when every active page of the huge page is hold-only.
#[test]
fn only_held_matches_a_scan_of_the_huge_page() {
    // The conv leaf packs two pages per huge page, so a held rung page
    // shares its huge page with a live page (not only held) or with none.
    let mut s = Sim::new(&hybrid(), 80);
    run(&mut s, r(1), &prompt(984, 13, 5), 40);
    run(&mut s, r(2), &prompt(983, 14, 5), 40);
    run(&mut s, r(3), &prompt(982, 15, 5), 40);
    s.release(r(2), Release::Finish);
    s.drop_all_leases();
    let (mut only, mut mixed) = (0, 0);
    let pool = s.eng.pool();
    for h in 0..pool.huge.len() as u32 {
        let Some(leaf) = pool.huge[h as usize].leaf else {
            continue;
        };
        let mut active = pool.active_in(leaf, h).peekable();
        let scan = active.peek().is_some() && active.all(|p| pool.is_hold_only(leaf, p));
        assert_eq!(s.eng.only_held(h), scan, "huge page {h}");
        if scan {
            only += 1;
        } else if pool.active_in(leaf, h).any(|p| pool.is_hold_only(leaf, p)) {
            mixed += 1;
        }
    }
    assert!(only > 0, "a huge page only holds keep");
    assert!(mixed > 0, "a held page beside a live one");
    s.check().unwrap();
}

/// A compaction drain or a prefix-cache reset drops the holds it meets: a
/// reset leaves no hold behind.
#[test]
fn a_prefix_cache_reset_drops_every_hold() {
    let mut s = Sim::new(&windowed(), 60);
    run(&mut s, r(1), &prompt(989, 8, 5), 40);
    assert_eq!(held(&s, r(1)).len(), 2);
    s.eng.reset_prefix_cache();
    s.sync();
    assert!(held(&s, r(1)).is_empty());
    assert_eq!(s.eng.held_pages(), 0);
    s.check().unwrap();
}

/// A tier that saves rungs as they publish pins the prompt-end rung with its
/// save while the live state moves on: the request holds it anyway, and the
/// page counts as reclaimable only once the save ends.
#[test]
fn a_rung_under_a_save_pin_is_held() {
    let mut s = Sim::new(&hybrid(), 80);
    s.attach_tier();
    s.eng.set_tier_rung_saves(super::RungSaves::Every);
    let tokens = prompt(988, 13, 5);
    run(&mut s, r(1), &tokens, 20);
    let pages = held(&s, r(1));
    assert_eq!(pages.len(), 2, "the rung's conv and state pages");
    assert!(
        pages
            .iter()
            .any(|(l, id)| s.eng.pool().meta(*l, *id).pins > 0),
        "taken under the save's pin"
    );
    // A pinned held page is not reclaimable: not hold-only, and not in the
    // supply a fit check counts.
    for (leaf, id) in &pages {
        if s.eng.pool().meta(*leaf, *id).pins > 0 {
            assert!(!s.eng.pool().is_hold_only(*leaf, *id));
            let h = s.eng.pool().locate(*leaf, *id).0;
            assert!(s.eng.pool().hold_only().get(&h).is_none_or(|n| *n == 0));
        }
    }
    s.finish_saves(true);
    s.check().unwrap();
    for (leaf, id) in &pages {
        assert!(
            s.eng.pool().is_hold_only(*leaf, *id),
            "reclaimable once saved"
        );
    }
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    s.check().unwrap();
}
