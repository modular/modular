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
//! A reusing disaggregated import that loads part of its prefix from the
//! tier (`Engine::try_admit` with `AdmitCtx::import` and `a.presence`): the
//! load fills the slots
//! below the hit while the transfer may read the rest into landing pages
//! taken at admission, a load that does not fully land releases only its own
//! pages, a peer and the tier can serve one import together, and a pool with
//! recurrent leaves loads only paged pages and checkpoints only the depths it
//! computed.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use super::{
    Engine,
    ops::Op,
    probe_peers,
    request::{Release, ReqState},
    spec::{LeafId, LittleId, ReqId},
    testing::{PeerSim, Sim, TestSpec},
    tests_engine::{PAGE, prompt, r, run_and_finish},
    tests_tier::{saved_then_wiped, tiered},
    tier::{Event, RungSaves},
    window_start_page,
};

const KV: LeafId = LeafId(0);
const PAD: LeafId = LeafId(1);

/// Two full leaves, so a short load can keep a joint depth below what one
/// leaf landed.
fn two_full() -> TestSpec {
    TestSpec::new().full("kv", 1).full("pad", 2).max_batch(4)
}

/// Six pages computed, saved to the tier and wiped from the device; the
/// second turn's 8 pages and 5 tokens import `N = 132` tokens, of which the
/// tier holds the first six pages.
fn six_pages_in_the_tier(ts: &TestSpec) -> (Sim, Vec<u32>) {
    let mut s = tiered(ts, 40);
    saved_then_wiped(&mut s, &prompt(7, 6, 0));
    assert!(s.eng.chain().is_empty(), "the device holds nothing");
    (s, prompt(7, 8, 5))
}

fn through(t: &[u32]) -> u32 {
    t.len() as u32 - 1
}

/// The pages `id` holds in `leaf`, by slot.
fn slots(s: &Sim, id: ReqId, leaf: LeafId) -> Vec<LittleId> {
    s.eng.request(id).unwrap().slots[leaf.index()].pages.clone()
}

/// Ops seen since `from` that zero one of `pages` of `leaf`.
fn zeroes(s: &Sim, from: usize, leaf: LeafId, pages: &[LittleId]) -> usize {
    s.ops_seen[from..]
        .iter()
        .filter(|op| matches!(op, Op::Zero { leaf: l, id } if *l == leaf && pages.contains(id)))
        .count()
}

/// The tier's six pages load into the import's own pinned pages first; the
/// transfer reads only the slots past them, into pages admission took, which
/// are never zeroed. The loaded pages publish when the load lands, and the
/// transferred ones when the import commits.
#[test]
fn a_tier_hit_import_loads_then_reads_only_the_suffix() {
    let (mut s, t) = six_pages_in_the_tier(&two_full());
    let seen = s.ops_seen.len();
    let a = s.import_from_tier(r(2), &t, through(&t), None).unwrap();
    assert_eq!(a.cached_tokens, 6 * PAGE as u32);
    let plan = a.load.clone().expect("a tier hit plans a load");
    assert_eq!(plan.items.len(), 12, "six pages of each full leaf");
    assert!(plan.items.iter().all(|it| it.page_index < 6));
    let req = s.eng.request(r(2)).unwrap();
    assert_eq!(req.state, ReqState::Loading);
    assert_eq!(req.hit_pages, 6);
    let landing = slots(&s, r(2), KV);
    assert_eq!(landing.len(), 9);
    assert!(landing.iter().all(|p| !p.is_null()));
    assert_eq!(
        zeroes(&s, seen, KV, &landing),
        0,
        "nothing zeroes a landing page"
    );
    assert!(
        s.eng.chain().is_empty(),
        "nothing publishes before the load lands"
    );

    s.finish_loads(true);
    assert_eq!(s.events, vec![Event::LoadLanded { req: r(2) }]);
    assert_eq!(s.eng.request(r(2)).unwrap().state, ReqState::Active);
    assert_eq!(
        s.eng.hit_pages(&t, &[]),
        6,
        "the loaded pages are published"
    );
    // The read lands into the pages admission took: no refill.
    s.land_import(r(2), &t, through(&t));
    assert_eq!(slots(&s, r(2), KV), landing);
    assert_eq!(s.eng.request(r(2)).unwrap().hit_pages, 6);
    s.check().expect("every published page holds its content");
    assert_eq!(s.eng.stats().prefix_hit_tokens_tier, 6 * PAGE as u64);

    s.decode(r(2), 4).unwrap();
    s.release(r(2), Release::Finish).unwrap();
    s.drop_all_leases();
    s.check().expect("invariants after release");
    assert_eq!(s.eng.hit_pages(&t, &[]), 8);
}

/// A full leaf and a 64-token (four-page) window leaf.
fn full_and_window() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("win", 64, 1)
        .max_batch(4)
}

/// Under a window leaf the tier is asked for, and loads, only the window
/// ending at the hit: the window's slots below the import's window start stay
/// null, as for an import without a tier, and the full leaf loads every page
/// of the hit.
#[test]
fn a_window_leaf_loads_only_its_window_of_the_tier_hit() {
    const WIN: LeafId = LeafId(1);
    let (mut s, t) = six_pages_in_the_tier(&full_and_window());
    let n = through(&t);
    // N = 8 pages + 4 tokens = 132: W = (133 - 64) / 16 = 4 < h = 6.
    let w = window_start_page(64, n, PAGE as u32) as usize;
    assert_eq!(w, 4);
    let a = s.import_from_tier(r(2), &t, n, None).unwrap();
    assert_eq!(a.cached_tokens, 6 * PAGE as u32);
    let plan = a.load.clone().expect("a tier hit plans a load");
    let pages = |leaf| -> Vec<u32> {
        (plan.items.iter().filter(|it| it.leaf == leaf))
            .map(|it| it.page_index)
            .collect()
    };
    assert_eq!(pages(KV), [0, 1, 2, 3, 4, 5]);
    assert_eq!(pages(WIN), [4, 5], "only the window's pages of the hit");
    let win = slots(&s, r(2), WIN);
    assert_eq!(win.len(), 9);
    assert!(win[..w].iter().all(|p| p.is_null()), "below W stays null");
    assert!(win[w..].iter().all(|p| !p.is_null()));

    s.finish_loads(true);
    assert_eq!(s.events, vec![Event::LoadLanded { req: r(2) }]);
    // The loaded pages publish per leaf: every KV page of the hit, and of the
    // window leaf only the two loaded. A later prompt's hit is joint, so the
    // window below this import's start never counts for it.
    let keys = s.eng.chain_keys(&t, &[], 6);
    let published = |leaf: LeafId, p: usize| {
        let chain = s.eng.chain();
        (chain.lookup(keys[p])).is_some_and(|n| chain.node(n).local_page(leaf).is_some())
    };
    assert!((0..6).all(|p| published(KV, p)));
    assert_eq!(
        (0..6).map(|p| published(WIN, p)).collect::<Vec<_>>(),
        [false, false, false, false, true, true]
    );
    s.land_import(r(2), &t, n);
    s.check().expect("every published page holds its content");
    s.decode(r(2), 4).unwrap();
    s.release(r(2), Release::Finish).unwrap();
    s.drop_all_leases();
    s.check().expect("invariants after release");
    assert_eq!(s.eng.hit_pages(&t, &[]), 8);
}

/// However the load ends short, it releases only its own pages below the
/// hit: the read's landing pages past it, taken at admission, stay held and
/// are never zeroed, so a read in flight never writes a freed page. A short
/// load keeps the joint depth of what landed, a failed one the local depth,
/// and a doomed one (whose transfer may still write its landing pages) the
/// local depth with those pages still pinned. The import then fails, and its
/// request is released.
#[test]
fn a_short_or_failed_tier_load_keeps_the_read_landing_pages() {
    for case in ["short", "failed", "doomed"] {
        let (mut s, t) = six_pages_in_the_tier(&two_full());
        let a = s.import_from_tier(r(2), &t, through(&t), None).unwrap();
        let plan = a.load.clone().expect("a load");
        let read: Vec<Vec<LittleId>> = [KV, PAD]
            .into_iter()
            .map(|leaf| slots(&s, r(2), leaf)[6..].to_vec())
            .collect();
        assert!(read.iter().flatten().all(|p| !p.is_null()));
        let seen = s.ops_seen.len();
        let kept = match case {
            "short" => {
                s.finish_loads_short(&[(KV, 6), (PAD, 3)]);
                3
            }
            "failed" => {
                s.finish_loads(false);
                0
            }
            _ => {
                s.eng.load_doomed(plan.id);
                s.sync();
                0
            }
        };
        assert_eq!(
            s.events,
            vec![Event::LoadFailed {
                req: r(2),
                cached_tokens: kept * PAGE as u32
            }],
            "{case}"
        );
        assert_eq!(s.eng.request(r(2)).unwrap().hit_pages, kept, "{case}");
        for (leaf, pages) in [KV, PAD].into_iter().zip(&read) {
            assert_eq!(
                &slots(&s, r(2), leaf)[6..],
                &pages[..],
                "{case}: {leaf:?} keeps the read's pages"
            );
            assert_eq!(zeroes(&s, seen, leaf, pages), 0, "{case}: {leaf:?}");
        }
        if case == "doomed" {
            // The doomed load drains: it may have written its old landing
            // pages, which the import no longer holds.
            s.finish_loads(true);
        }
        s.release(r(2), Release::Cancel).unwrap();
        s.drop_all_leases();
        s.check().expect("invariants after release");
    }
}

/// A peer replica holds the first three pages and this replica's tier the
/// first six: the import copies three pages from the peer, loads the next
/// three from the tier, which is asked only for the pages no peer holds, and
/// the transfer reads the rest.
#[test]
fn a_peer_and_the_tier_serve_one_import_together() {
    let ts = two_full();
    let mut ps = PeerSim::new(&ts, 40, 2);
    ps.sims[0].attach_tier();
    saved_then_wiped(&mut ps.sims[0], &prompt(7, 6, 0));
    run_and_finish(&mut ps.sims[1], r(50), &prompt(7, 3, 0), 48);
    let t = prompt(7, 8, 5);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 8);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let peer = probe_peers(&engines, 0, &keys);
    let a = ps.sims[0]
        .import_from_tier(r(2), &t, through(&t), Some(&peer))
        .unwrap();
    for c in &a.peer_copies {
        ps.sims[c.src.replica as usize]
            .eng
            .pin_peer_read(c.leaf, c.src.id);
    }
    assert_eq!(a.cached_tokens, 6 * PAGE as u32);
    assert_eq!(a.peer_tokens, 3 * PAGE as u32);
    assert_eq!(
        a.peer_copies.len(),
        6,
        "three pages of each leaf from the peer"
    );
    let plan = a.load.clone().expect("the tier serves the rest");
    assert!(
        plan.items.iter().all(|it| (3..6).contains(&it.page_index)),
        "the tier loads only the pages no peer holds"
    );
    assert_eq!(plan.items.len(), 6);
    ps.apply_step(0);
    ps.complete_fences();
    ps.sims[0].finish_loads(true);
    assert_eq!(ps.sims[0].events, vec![Event::LoadLanded { req: r(2) }]);
    ps.sims[0].land_import(r(2), &t, through(&t));
    assert_eq!(ps.sims[0].eng.request(r(2)).unwrap().hit_pages, 6);
    ps.check().unwrap();
    ps.sims[0].decode(r(2), 4).unwrap();
    ps.sims[0].release(r(2), Release::Finish).unwrap();
    ps.sims[0].drop_all_leases();
    ps.check().unwrap();
}

// ---- recurrent pools ------------------------------------------------------------

const CONV: LeafId = LeafId(1);
const STATE: LeafId = LeafId(2);

/// kv 1 MiB beside a coupled conv and state pair, with a tier that holds
/// recurrent state, as the host tier does.
fn recurrent_tiered() -> Sim {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(4);
    let mut s = Sim::new(&ts, 40);
    s.attach_tier();
    s.eng.set_tier_rung_saves(RungSaves::Every);
    s
}

fn rung_at(s: &Sim, t: &[u32], depth: u32) -> bool {
    let keys = s.eng.chain_keys(t, &[], depth);
    s.eng
        .chain()
        .lookup(keys[depth as usize - 1])
        .is_some_and(|n| s.eng.chain().node(n).local_page(STATE).is_some())
}

/// A recurrent pool's import asks the tier, and loads, its paged leaves
/// alone, though the tier holds rungs: the transfer writes the live rows,
/// which neither the load nor its settling zeroes, restores or moves off the
/// imported depth, whether the load lands or fails. No rung is published for
/// a depth the import did not compute: the first is the decode rung.
#[test]
fn a_recurrent_pool_import_loads_only_paged_pages_and_checkpoints_only_what_it_computed() {
    for ok in [true, false] {
        let mut s = recurrent_tiered();
        saved_then_wiped(&mut s, &prompt(1, 10, 0));
        let t = prompt(1, 8, 5);
        let n = through(&t);
        let imported = &t[..n as usize];
        let q = s
            .eng
            .import_tier_query(&s.eng.keys_of(imported, &[]), imported.len());
        assert!(
            q.asks.iter().all(|ask| ask.leaf == KV),
            "no rung is asked for"
        );
        let restored = s.eng.stats().rungs_restored;
        let seen = s.ops_seen.len();
        let a = s.import_from_tier(r(2), &t, n, None).unwrap();
        assert_eq!(a.cached_tokens, 8 * PAGE as u32);
        let plan = a.load.clone().expect("a load");
        assert!(plan.items.iter().all(|it| it.leaf == KV));
        let live = s.eng.request(r(2)).unwrap().rec[0].live.clone();
        s.finish_loads(ok);
        let rec = &s.eng.request(r(2)).unwrap().rec[0];
        assert_eq!((rec.depth_tokens, rec.retired_tokens), (n, n), "ok {ok}");
        assert!(rec.restore_from.is_none());
        assert_eq!(rec.live, live);
        let touched = s.ops_seen[seen..].iter().any(|op| match op {
            Op::Zero { leaf, id } => [CONV, STATE].contains(leaf) && live.contains(id),
            Op::Copy { leaf, dst, .. } => [CONV, STATE].contains(leaf) && live.contains(dst),
            Op::PeerCopy { .. } => false,
        });
        assert!(!touched, "ok {ok}: the transfer writes the live rows");
        assert_eq!(s.eng.stats().rungs_restored, restored);
        if !ok {
            // The import fails into a local prefill.
            s.release(r(2), Release::Cancel).unwrap();
            s.drop_all_leases();
            s.check().expect("invariants after release");
            continue;
        }
        s.land_import(r(2), &t, n);
        s.check().expect("every published page holds its content");
        // The prompt's last token, then decode to the ninth page boundary.
        s.decode(r(2), 1).unwrap();
        s.decode(r(2), 9 * PAGE as u32 - n - 1).unwrap();
        let reply = s.reqs[&r(2)].tokens.clone();
        assert!(rung_at(&s, &reply, 9), "ok {ok}: the decode rung");
        s.release(r(2), Release::Finish).unwrap();
        s.drop_all_leases();
        s.check().expect("every rung holds the state at its depth");
        for depth in 1..=8 {
            assert!(!rung_at(&s, &reply, depth), "ok {ok}: no rung at {depth}");
        }
    }
}
