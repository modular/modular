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
//! Import admission with prefix reuse (`Engine::try_admit`): which slots a
//! reused hit claims, which a transfer lands, and which stay null. Also the
//! import gate (`Engine::admit_fits`) against what admission takes.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use super::{
    Admit, AdmitCtx, DECODE_RESERVE_PAGES, Demand, DemandQuery,
    request::{Admitted, Refusal, Release},
    spec::{LeafId, LittleId, ReqId},
    testing::{Sim, TestSpec},
    tests_engine::{PAGE, prompt, r, run_and_finish},
    window_start_page,
};

const KV: LeafId = LeafId(0);
const WIN: LeafId = LeafId(1);

/// A full leaf and a 64-token (four-page) window leaf.
fn hybrid() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("win", 64, 1)
        .max_batch(4)
}

/// An import of all of `tokens` but the last, which the row decodes itself.
fn whole(id: ReqId, tokens: &[u32]) -> Admit<'_> {
    Admit {
        id,
        tokens,
        media: &[],
        through: tokens.len() as u32 - 1,
        presence: None,
        peer: None,
    }
}

fn import(s: &mut Sim, id: ReqId, tokens: &[u32], reuse: bool) -> Admitted {
    let a = s
        .eng
        .try_admit(&whole(id, tokens), AdmitCtx::import(reuse))
        .expect("admit the import");
    s.sync();
    s.check().expect("invariants");
    a
}

fn slots(s: &Sim, id: ReqId, leaf: LeafId) -> Vec<LittleId> {
    s.eng.request(id).unwrap().slots[leaf.index()].pages.clone()
}

/// Whether slot `p` of `id`'s `leaf` holds the page the prefix cache holds
/// for the same chain page.
fn is_cached_page(s: &Sim, id: ReqId, tokens: &[u32], leaf: LeafId, p: usize) -> bool {
    let keys = s.eng.chain_keys(tokens, &[], p as u32 + 1);
    let held = slots(s, id, leaf)[p];
    // A partial page has no key.
    let Some(&key) = keys.get(p) else {
        return false;
    };
    s.eng
        .chain()
        .lookup(key)
        .and_then(|n| s.eng.chain().node(n).local_page(leaf))
        .is_some_and(|cached| cached == held)
}

/// A conversation's second turn: the first turn (five pages and 3 tokens)
/// ran here, and the second extends it to `pages` pages and `extra` tokens.
fn second_turn(ts: &TestSpec, pages: usize, extra: usize) -> (Sim, Vec<u32>) {
    let mut s = Sim::new(ts, 40);
    let first = prompt(1, 5, 3);
    run_and_finish(&mut s, r(1), &first, first.len() as u32);
    (s, prompt(1, pages, extra))
}

#[test]
fn a_full_leaf_import_claims_the_resident_prefix_and_lands_the_rest() {
    let (mut s, t) = second_turn(&TestSpec::new().full("kv", 1).full("pad", 2), 8, 5);
    // N = 8 pages + 4 tokens: E = 9, and the five cached pages hit.
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 5 * PAGE as u32);
    let req = s.eng.request(r(2)).unwrap();
    assert_eq!(req.hit_pages, 5);
    assert_eq!(req.computed, 5 * PAGE as u32);
    let kv = slots(&s, r(2), KV);
    assert_eq!(kv.len(), 9);
    assert!(kv.iter().all(|p| !p.is_null()));
    for p in 0..9 {
        assert_eq!(is_cached_page(&s, r(2), &t, KV, p), p < 5, "slot {p}");
    }
    let published = &s.eng.request(r(2)).unwrap().slots[KV.index()].published;
    assert_eq!(published[..5], [true; 5], "the hit is the cache's");
    assert!(
        published[5..].iter().all(|p| !p),
        "landing pages are private"
    );
}

#[test]
fn a_fully_resident_page_aligned_import_still_lands_its_last_page() {
    // The first turn is five pages and 3 tokens; this prompt is 5 pages and
    // 1 token, so N = 5 pages exactly, all cached.
    let (mut s, t) = second_turn(&TestSpec::new().full("kv", 1).full("pad", 2), 5, 1);
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 4 * PAGE as u32, "capped at (N - 1) / page");
    let kv = slots(&s, r(2), KV);
    assert_eq!(kv.len(), 5);
    assert!(
        !is_cached_page(&s, r(2), &t, KV, 4),
        "the last slot is landed"
    );
}

#[test]
fn a_window_leaf_claims_only_its_window_of_the_hit() {
    // N = 7 pages + 4 tokens = 116: W = (117 - 64) / 16 = 3 < h = 5.
    let (mut s, t) = second_turn(&hybrid(), 7, 5);
    let n = t.len() as u32 - 1;
    let w = window_start_page(64, n, PAGE as u32);
    assert_eq!(w, 3);
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 5 * PAGE as u32);
    let win = slots(&s, r(2), WIN);
    assert_eq!(win.len(), 8);
    assert!(win[..3].iter().all(|p| p.is_null()), "below W stays null");
    for p in 3..8 {
        assert!(!win[p].is_null());
        assert_eq!(is_cached_page(&s, r(2), &t, WIN, p), p < 5, "slot {p}");
    }
    assert_eq!(s.eng.request(r(2)).unwrap().slots[WIN.index()].reclaimed, 3);
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    s.check().expect("invariants after release");
}

#[test]
fn a_window_leaf_starting_past_the_hit_claims_none_of_it() {
    // N = 12 pages + 4 tokens = 196: W = (197 - 64) / 16 = 8 > h = 5.
    let (mut s, t) = second_turn(&hybrid(), 12, 5);
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 5 * PAGE as u32);
    let win = slots(&s, r(2), WIN);
    assert_eq!(win.len(), 13);
    assert!(win[..8].iter().all(|p| p.is_null()));
    for p in 8..13 {
        assert!(!win[p].is_null());
        assert!(!is_cached_page(&s, r(2), &t, WIN, p), "slot {p} is landed");
    }
    assert_eq!(s.eng.request(r(2)).unwrap().slots[WIN.index()].reclaimed, 8);
}

/// Without reuse, or without prefix caching, an import is today's: no hit,
/// and the same slots null and held as an import without reuse.
#[test]
fn an_import_without_reuse_is_a_fresh_admission() {
    let shape = |s: &Sim, id| -> Vec<Vec<bool>> {
        let req = s.eng.request(id).unwrap();
        req.slots
            .iter()
            .map(|l| l.pages.iter().map(|p| p.is_null()).collect())
            .collect()
    };
    let (mut s, t) = second_turn(&hybrid(), 7, 5);
    let a = import(&mut s, r(2), &t, false);
    assert_eq!(a.cached_tokens, 0);
    let off = shape(&s, r(2));
    for p in 3..8 {
        assert!(!is_cached_page(&s, r(2), &t, WIN, p));
    }
    s.eng
        .try_admit(&whole(r(3), &t), AdmitCtx::import(false))
        .unwrap();
    assert_eq!(shape(&s, r(3)), off);

    let (mut s, t) = second_turn(&hybrid().prefix_caching(false), 7, 5);
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 0, "no cache, nothing to reuse");
    assert_eq!(shape(&s, r(2)), off);
}

/// A page evicted before the import is admitted is simply not in its hit:
/// the hit shrinks to the pages still resident and the slots past it land.
#[test]
fn a_prefix_page_evicted_before_admission_shrinks_the_hit() {
    let (mut s, t) = second_turn(&TestSpec::new().full("kv", 1).full("pad", 2), 8, 5);
    let keys = s.eng.chain_keys(&t, &[], 5);
    let node = s.eng.chain().lookup(keys[3]).unwrap();
    let page = s.eng.chain().node(node).local_page(KV).unwrap();
    s.eng.drop_published(KV, page);
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 3 * PAGE as u32);
    for p in 0..9 {
        assert_eq!(is_cached_page(&s, r(2), &t, KV, p), p < 3, "slot {p}");
    }
    s.release(r(2), Release::Cancel);
    s.drop_all_leases();
    s.check().expect("invariants after release");
}

/// Pages of `leaf` held or cached.
fn occupied(s: &Sim, leaf: LeafId) -> u64 {
    let u = s.eng.usage().leaves[leaf.index()];
    u.active + u.evictable
}

/// The gate prices an import at the pages admitting it takes plus a reserve
/// page a leaf: cold or warm, reusing its prefix or not, over a shared and a
/// private window leaf.
#[test]
fn the_import_gate_prices_the_pages_admission_takes() {
    for ts in [hybrid(), hybrid().private_window()] {
        for (warm, reuse) in [(false, false), (false, true), (true, false), (true, true)] {
            let (mut s, second) = second_turn(&ts, 7, 5);
            let t = if warm { second } else { prompt(2, 7, 5) };
            let gate = s.eng.import_gate_demand(&whole(r(2), &t), reuse);
            let before = [KV, WIN].map(|leaf| occupied(&s, leaf));
            import(&mut s, r(2), &t, reuse);
            for (leaf, before) in [KV, WIN].into_iter().zip(before) {
                assert_eq!(
                    u64::from(gate.get(leaf)),
                    occupied(&s, leaf) - before + u64::from(DECODE_RESERVE_PAGES),
                    "{leaf:?}, warm {warm}, reuse {reuse}"
                );
            }
        }
    }
}

/// A running row holding a conversation's first turn (five pages and 3
/// tokens) in a pool of `m` huge pages, and the second turn of nine pages.
fn second_turn_beside_the_first(ts: &TestSpec, m: u64) -> (Sim, Vec<u32>) {
    let mut s = Sim::new(ts, m);
    let first = prompt(1, 5, 3);
    s.admit(r(1), &first, &[], first.len() as u32).unwrap();
    s.prefill(r(1), first.len() as u32).unwrap();
    (s, prompt(1, 8, 5))
}

/// Without reuse an import claims no hit, so a prefix a running row holds
/// does not discount it as it discounts a local admission of the same prompt.
#[test]
fn an_import_without_reuse_is_gated_on_its_whole_prompt() {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(160).max_batch(4);
    // The row holds six pages, five of them the prefix. Eight are free:
    // enough for the four pages past the prefix and a reserve page, not for
    // all nine.
    let (mut s, t) = second_turn_beside_the_first(&ts, 14);
    let a = whole(r(2), &t);
    assert!(s.eng.admit_fits(&a, &AdmitCtx::default()));
    assert!(s.eng.admit_fits(&a, &AdmitCtx::import(true)));
    assert!(!s.eng.admit_fits(&a, &AdmitCtx::import(false)));
    assert_eq!(
        s.eng.try_admit(&a, AdmitCtx::import(false)),
        Err(Refusal::NoRoom)
    );
}

/// A pool with recurrent state reuses the paged prefix too: the transfer
/// writes the live rows, so the gate discounts the held prefix with reuse
/// and prices the whole prompt without it, as for a pool without recurrent
/// leaves.
#[test]
fn an_import_into_a_recurrent_pool_is_gated_on_its_suffix() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent("state", 1)
        .max_seq_len(160)
        .max_batch(4);
    // Room for the pages past the prefix the row holds, not for all nine.
    let (mut s, t) = second_turn_beside_the_first(&ts, 16);
    let a = whole(r(2), &t);
    assert!(s.eng.admit_fits(&a, &AdmitCtx::default()));
    assert!(s.eng.admit_fits(&a, &AdmitCtx::import(true)));
    assert!(!s.eng.admit_fits(&a, &AdmitCtx::import(false)));
    assert_eq!(
        s.eng.try_admit(&a, AdmitCtx::import(false)),
        Err(Refusal::NoRoom)
    );
    let got = s
        .eng
        .try_admit(&a, AdmitCtx::import(true))
        .expect("the gate passed");
    assert_eq!(got.cached_tokens, 5 * PAGE as u32);
    s.sync();
    s.check().expect("invariants");
}

// ---- recurrent pools ------------------------------------------------------------

const CONV: LeafId = LeafId(1);
const STATE: LeafId = LeafId(2);

/// kv 1 MiB beside a coupled conv and state pair: a rung period of three
/// pages.
fn recurrent() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(4)
}

/// Whether the chain of `t` holds a rung at `depth` pages.
fn rung_at(s: &Sim, t: &[u32], depth: u32) -> bool {
    let keys = s.eng.chain_keys(t, &[], depth);
    s.eng
        .chain()
        .lookup(keys[depth as usize - 1])
        .is_some_and(|n| s.eng.chain().node(n).local_page(STATE).is_some())
}

/// A finished ten-page request in one prefill forward: its KV pages are
/// cached, and its only rung sits at the aligned prompt end, ten pages.
fn ten_pages_cached() -> (Sim, Vec<u32>) {
    let mut s = Sim::new(&recurrent(), 40);
    let first = prompt(1, 10, 0);
    run_and_finish(&mut s, r(1), &first, first.len() as u32);
    for depth in 1..10 {
        assert!(!rung_at(&s, &first, depth), "no rung at {depth}");
    }
    assert!(rung_at(&s, &first, 10));
    (s, first)
}

/// An import into a recurrent pool claims the paged prefix it holds, eight
/// pages with no rung among them: the transfer writes the live rows, so the
/// hit need not end on a rung. The live rows are neither zeroed nor
/// restored, and no rung page is referenced.
#[test]
fn a_recurrent_pool_import_reuses_the_paged_prefix_without_a_rung() {
    let (mut s, _) = ten_pages_cached();
    let restored = s.eng.stats().rungs_restored;
    // N = 8 pages + 4 tokens: E = 9, and the eight cached pages hit.
    let t = prompt(1, 8, 5);
    let seen = s.ops_seen.len();
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 8 * PAGE as u32);
    let req = s.eng.request(r(2)).unwrap();
    assert_eq!(req.hit_pages, 8);
    let rec = &req.rec[0];
    assert_eq!((rec.depth_tokens, rec.retired_tokens), (132, 132));
    assert!(rec.restore_from.is_none() && rec.fallback.is_none());
    assert!(rec.successor.is_none() && rec.pending.is_empty());
    let live = rec.live.clone();
    assert!(live.iter().all(|id| !id.is_null()));
    for p in 0..9 {
        assert_eq!(is_cached_page(&s, r(2), &t, KV, p), p < 8, "slot {p}");
    }
    assert!(
        !s.ops_seen[seen..].iter().any(|op| match op {
            super::ops::Op::Zero { leaf, id } => [CONV, STATE].contains(leaf) && live.contains(id),
            super::ops::Op::Copy { leaf, dst, .. } => {
                [CONV, STATE].contains(leaf) && live.contains(dst)
            }
            super::ops::Op::PeerCopy { .. } => false,
        }),
        "the transfer writes the live rows"
    );
    assert_eq!(s.eng.stats().rungs_restored, restored);
    // Of the recurrent leaves the request references its live rows alone:
    // no rung is claimed.
    let mut held = Vec::new();
    s.eng.rec_refs(s.eng.request(r(2)).unwrap(), |leaf, id| {
        held.push((leaf, id));
    });
    assert_eq!(held, [(CONV, live[0]), (STATE, live[1])]);
    // Without reuse the same pool lands the whole prompt.
    let (mut s, _) = ten_pages_cached();
    assert_eq!(import(&mut s, r(2), &t, false).cached_tokens, 0);
}

/// After a reusing import lands, the row decodes and finishes: every rung it
/// publishes holds the state at its own depth (`Sim::check` compares each
/// cached page with what its key promises), none sits inside the imported
/// prompt, and a later turn resumes only from a rung this decoder wrote.
#[test]
fn a_recurrent_reusing_import_publishes_only_rungs_it_computed() {
    let (mut s, _) = ten_pages_cached();
    let t = prompt(1, 8, 5);
    let through = t.len() as u32 - 1;
    let a = s.import_landed(r(2), &t, through, true).unwrap();
    assert_eq!(a.cached_tokens, 8 * PAGE as u32);
    s.check()
        .expect("the landed pages publish with their content");
    assert!(
        !rung_at(&s, &t, 8),
        "nothing checkpoints the imported depth"
    );
    // The prompt's last token, then decode to the ninth page boundary.
    s.decode(r(2), 1).unwrap();
    s.decode(r(2), 9 * PAGE as u32 - through - 1).unwrap();
    let reply = s.reqs[&r(2)].tokens.clone();
    assert_eq!(reply.len(), 9 * PAGE);
    assert!(rung_at(&s, &reply, 9), "a decode rung at its own boundary");
    s.check()
        .expect("the decode rung holds the state at nine pages");
    s.decode(r(2), 3).unwrap();
    let reply = s.reqs[&r(2)].tokens.clone();
    s.release(r(2), Release::Finish).unwrap();
    s.drop_all_leases();
    s.check().expect("invariants after release");
    for depth in 1..=8 {
        assert!(!rung_at(&s, &reply, depth), "no rung at {depth}");
    }

    // The next turn resumes from the decode rung, the state the decoder
    // computed at nine pages.
    let mut next = reply.clone();
    next.extend(super::testing::gen_tokens(77, 2 * PAGE));
    let got = s
        .admit(r(3), &next, &[], next.len() as u32)
        .expect("admit the next turn");
    assert!(
        got.cached_tokens == 9 * PAGE as u32 || got.cached_tokens == reply.len() as u32,
        "a rung or the exact-end tail, got {}",
        got.cached_tokens
    );
    s.check().expect("the hit agrees with the reference model");
    s.prefill(r(3), next.len() as u32).unwrap();
    s.release(r(3), Release::Finish).unwrap();
    s.drop_all_leases();
    s.check().expect("invariants");

    // A prompt that shares the imported pages and leaves the reply before
    // the ninth page finds no rung inside them: its hit is 0, not the eight
    // pages the import reused.
    let mut branch = t[..through as usize].to_vec();
    branch.extend(super::testing::gen_tokens(78, 2 * PAGE));
    let got = s
        .admit(r(4), &branch, &[], branch.len() as u32)
        .expect("admit the branch");
    assert_eq!(got.cached_tokens, 0);
    s.check().expect("the hit agrees with the reference model");
}

/// A group the hand-off leaves unwritten (a drafter's) is zeroed below the
/// slot the transfer writes from, except the reused prefix, and the zero
/// never reaches a live recurrent row.
#[test]
fn a_recurrent_reusing_import_zeroes_only_its_unwritten_landing_slots() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .full("draft", 1)
        .max_batch(4);
    let draft = LeafId(3);
    let mut s = Sim::new(&ts, 40);
    let first = prompt(1, 10, 0);
    run_and_finish(&mut s, r(1), &first, first.len() as u32);
    let t = prompt(1, 8, 5);
    let a = import(&mut s, r(2), &t, true);
    assert_eq!(a.cached_tokens, 8 * PAGE as u32);
    let seen = s.ops_seen.len();
    s.eng.zero_leaf_pages(r(2), draft, usize::MAX);
    s.sync();
    let req = s.eng.request(r(2)).unwrap();
    let pages = &req.slots[draft.index()].pages;
    let zeroed: Vec<LittleId> = s.ops_seen[seen..]
        .iter()
        .filter_map(|op| match op {
            super::ops::Op::Zero { leaf, id } if *leaf == draft => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(zeroed, [pages[8]], "the reused slots 0..8 stay cached");
    assert!(
        !s.ops_seen[seen..].iter().any(
            |op| matches!(op, super::ops::Op::Zero { leaf, .. } if [CONV, STATE].contains(leaf))
        )
    );
    s.check().expect("invariants");
}

/// A full leaf of eight pages to a huge page beside a private window leaf
/// whose page fills one.
fn wide_window() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("win", 32, 8)
        .private_window()
}

/// Two decode rows in a pool of `m` huge pages, with their decode reserves.
/// Each row's two full-leaf pages share a huge page with six cached pages of
/// a finished request, so the full leaf has cache to evict in huge pages in
/// use and no free page.
fn rows_beside_cache(m: u64) -> (Sim, Demand) {
    let mut s = Sim::new(&wide_window(), m);
    let mut reserves = Demand::default();
    for i in 0..2 {
        let (finished, row) = (r(10 + i), r(1 + i));
        let cached = prompt(100 + i, 6, 0);
        s.admit(finished, &cached, &[], PAGE as u32).expect("admit");
        s.prefill(finished, PAGE as u32).expect("prefill");
        let t = prompt(200 + i, 1, 4);
        s.admit(row, &t, &[], t.len() as u32).expect("admit");
        s.prefill(row, t.len() as u32).expect("prefill");
        s.decode(row, 1).expect("decode");
        s.release(finished, Release::Finish).expect("release");
        s.drop_all_leases();
        reserves.merge(&s.eng.demand_for(&DemandQuery::Decode {
            id: row,
            cache_len: s.reqs[&row].stamped,
            spec: None,
        }));
    }
    s.check().expect("invariants");
    (s, reserves)
}

/// `reserves` and a newly admitted import's own decode reserve.
fn with_its_own(reserves: &Demand) -> Demand {
    let mut all = reserves.clone();
    for leaf in [KV, WIN] {
        all.add(leaf, DECODE_RESERVE_PAGES);
    }
    all
}

/// An import admitted beside running rows evicts the full leaf's own cache
/// for its landing pages. Planned alone it would take pristine huge pages
/// instead, the ones the gate counted for the rows' window reserves.
#[test]
fn an_import_leaves_the_running_rows_their_decode_reserves() {
    // Five pristine huge pages: two for the import's window pages, one for
    // its decode reserve and one for each row's.
    let (mut s, reserves) = rows_beside_cache(11);
    assert_eq!(s.eng.usage().pristine, 5);
    let t = prompt(300, 10, 0);
    let a = whole(r(9), &t);
    let ctx = AdmitCtx {
        reserves: Some(&reserves),
        ..AdmitCtx::import(false)
    };
    assert!(s.eng.admit_fits(&a, &ctx));
    s.eng.try_admit(&a, ctx).expect("the gate passed");
    s.sync();
    s.check().expect("invariants");
    assert!(
        s.eng.can_satisfy(&with_its_own(&reserves)),
        "the rows and the import can still take their next step"
    );
}

/// Whatever the gate passes is admitted and leaves the rows' reserves and
/// the import's own room. Not the converse: with no reserve to leave room
/// for, the claim plans alone and can take an import the gate holds back.
#[test]
fn an_import_the_gate_passes_is_admitted_beside_the_reserves() {
    let (mut passed, mut held) = (0, 0);
    for m in [10, 11, 14] {
        // Family 100 extends a cached prompt, family 300 is cold.
        for (family, pages, reuse) in [
            (100, 10, true),
            (100, 10, false),
            (100, 14, true),
            (300, 4, false),
            (300, 10, false),
            (300, 14, true),
        ] {
            let (mut s, reserves) = rows_beside_cache(m);
            let t = prompt(family, pages, 0);
            let a = whole(r(9), &t);
            let ctx = AdmitCtx {
                reserves: Some(&reserves),
                ..AdmitCtx::import(reuse)
            };
            if !s.eng.admit_fits(&a, &ctx) {
                held += 1;
                continue;
            }
            passed += 1;
            let what = format!("{m} huge pages, family {family}, {pages} pages, reuse {reuse}");
            s.eng
                .try_admit(&a, ctx)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            s.sync();
            s.check().expect("invariants");
            assert!(s.eng.can_satisfy(&with_its_own(&reserves)), "{what}");
        }
    }
    assert!(passed > 0 && held > 0, "{passed} passed, {held} held");
}
