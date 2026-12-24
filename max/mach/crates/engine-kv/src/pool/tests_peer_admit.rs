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
//! Admission with peer presence over several replicas (`PeerSim`): the joint
//! hit over local, peer and tier pages, the copies it queues and what the
//! device does with them, plus the lifecycle cases (zeros, rungs, a dKV
//! failure, a third replica).
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::match_wildcard_for_single_variants,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::too_many_lines
)]

use page_hash::PageKey;

use super::{
    Admit, AdmitCtx, Engine, EngineConfig, Op, PeerPresence, check_invariants, choose_holder,
    ops::CopyDir,
    probe_peers,
    request::Release,
    slab::PageState,
    spec::{LeafId, LittleId},
    testing::{PeerSim, Recorder, Sim, Tag, TestSpec, min_huge_pages},
    tests_engine::{PAGE, prompt, r, run_and_finish},
    tests_peer::spec2,
    tier::{Event, TierBits},
    union_hit_pages,
};

const KV: LeafId = LeafId(0);
const PAD: LeafId = LeafId(1);

fn two() -> PeerSim {
    PeerSim::new(&spec2(), 30, 2)
}

/// Replica `at` computes and finishes `t`.
fn seed(ps: &mut PeerSim, at: usize, t: &[u32]) {
    run_and_finish(&mut ps.sims[at], r(100 + at as u64), t, 48);
}

// ---- hits ------------------------------------------------------------------------

#[test]
fn a_remote_hit_is_copied_in_published_and_kept_for_the_next_request() {
    let mut ps = two();
    let t = prompt(1, 5, 3);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.cached_tokens, 80, "five pages, no 100% hit");
    assert!(a.load.is_none(), "a peer hit never waits");
    assert_eq!(a.peer_copies.len(), 10, "five pages of each of two leaves");
    assert!(a.peer_copies.iter().all(|c| c.src.replica == 1));
    let st = ps.sims[0].eng.stats().clone();
    assert_eq!(
        (st.prefix_hit_tokens_local, st.prefix_hit_tokens_peer),
        (0, 80)
    );
    check_invariants(&ps.sims[0].eng).unwrap();
    // The sources cannot move until the copies ran.
    assert!(ps.sims[1].eng.pool().meta(KV, a.peer_copies[0].src.id).pins >= 1);
    ps.apply_step(0);
    ps.check()
        .expect("the copied pages hold their keys' content");
    // The copies stay local: the next request hits here with nothing to copy.
    let b = ps.admit(0, r(2), &t, &[], 48).unwrap();
    assert_eq!(b.cached_tokens, 80);
    assert!(
        b.peer_copies.is_empty(),
        "a local page never sources a copy"
    );
    assert_eq!(ps.sims[0].eng.stats().prefix_hit_tokens_local, 80);
    ps.check().unwrap();
}

#[test]
fn with_the_flag_off_a_remote_prefix_stays_remote() {
    let mut ps = two();
    ps.enabled = false;
    let t = prompt(2, 5, 3);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.cached_tokens, 0);
    assert!(a.peer_copies.is_empty());
    ps.apply_step(0);
    assert!(
        ps.sims[0]
            .ops_seen
            .iter()
            .all(|o| !matches!(o, Op::PeerCopy { .. }))
    );
    assert_eq!(ps.sims[0].eng.stats().prefix_hit_tokens_peer, 0);
}

#[test]
fn only_the_remote_half_moves_and_the_local_half_stays() {
    let mut ps = two();
    let t = prompt(3, 5, 3);
    seed(&mut ps, 0, &t[..2 * PAGE + 1]);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.cached_tokens, 80);
    assert_eq!(a.peer_copies.len(), 6, "pages 2..5 of two leaves");
    let st = ps.sims[0].eng.stats();
    assert_eq!(
        (st.prefix_hit_tokens_local, st.prefix_hit_tokens_peer),
        (32, 48)
    );
    ps.apply_step(0);
    ps.check().unwrap();
}

#[test]
fn a_copy_reads_the_page_the_key_lives_on() {
    let mut ps = two();
    let t = prompt(4, 5, 3);
    seed(&mut ps, 1, &t);
    let keys = ps.sims[1].eng.chain_keys(&t, &[], 5);
    let theirs = ps.sims[1].eng.resident_pages(&keys);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    let mut srcs: Vec<LittleId> = Vec::new();
    for c in a.peer_copies.iter().filter(|c| c.leaf == KV) {
        srcs.push(c.src.id);
    }
    srcs.sort();
    srcs.dedup();
    assert_eq!(srcs.len(), 5, "one distinct source page per key");
    for p in 0..5 {
        let dst_page = ps.sims[0].eng.request(r(1)).unwrap().slots[KV.index()].pages[p];
        let c = a
            .peer_copies
            .iter()
            .find(|c| c.leaf == KV && c.dst == dst_page)
            .unwrap();
        assert_eq!(Some(c.src.id), theirs[KV.index()][p]);
    }
    ps.apply_step(0);
    ps.check().unwrap();
}

#[test]
fn a_page_missing_in_one_leaf_is_filled_from_the_peer() {
    let mut ps = two();
    let t = prompt(5, 5, 3);
    seed(&mut ps, 0, &t);
    seed(&mut ps, 1, &t);
    // Replica 0 lost the last page of one leaf only.
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    let id = ps.sims[0].eng.resident_pages(&keys)[PAD.index()][4].unwrap();
    ps.sims[0].eng.drop_published(PAD, id);
    ps.sims[0].sync();
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.cached_tokens, 80);
    assert_eq!(a.peer_copies.len(), 1, "only the missing leaf's page moves");
    assert_eq!(a.peer_copies[0].leaf, PAD);
    ps.apply_step(0);
    ps.check().unwrap();
}

#[test]
fn a_hit_needs_every_leaf_of_the_group() {
    let mut ps = two();
    let t = prompt(6, 5, 3);
    seed(&mut ps, 1, &t);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let full = probe_peers(&engines, 0, &keys);
    // Only one of the two leaves is offered: the lockstep group misses.
    let mut half = PeerPresence::default();
    for p in 0..5 {
        half.set(KV, p, full.get(KV, p).unwrap());
    }
    let a = ps.sims[0]
        .admit_peer(r(1), &t, &[], 48, Some(&half))
        .unwrap();
    assert_eq!(a.cached_tokens, 0);
    assert!(a.peer_copies.is_empty());
    let b = ps.sims[0]
        .admit_peer(r(2), &t, &[], 48, Some(&full))
        .unwrap();
    assert_eq!(b.cached_tokens, 80);
    assert_eq!(b.peer_copies.len(), 10);
}

// ---- source choice (the coordinator) ---------------------------------------------

#[test]
fn a_page_held_locally_never_sources_a_copy() {
    let mut ps = two();
    let t = prompt(7, 5, 3);
    seed(&mut ps, 0, &t);
    seed(&mut ps, 1, &t);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    assert!(probe_peers(&engines, 0, &keys).is_empty());
    assert!(probe_peers(&engines, 1, &keys).is_empty());
}

#[test]
fn a_peer_serves_a_local_miss_and_an_absent_page_stays_a_miss() {
    let mut ps = two();
    let t = prompt(8, 5, 3);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    {
        let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
        assert!(
            probe_peers(&engines, 0, &keys).is_empty(),
            "nobody holds it"
        );
    }
    seed(&mut ps, 1, &t);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let p = probe_peers(&engines, 0, &keys);
    assert_eq!(p.get(KV, 0).map(|x| x.replica), Some(1));
}

#[test]
fn peer_reads_spread_across_holders() {
    // Two replicas ask for the same pages, held by replicas 0 and 1: each key
    // goes to a different holder for the two askers.
    let keys: Vec<PageKey> = (0..8u64).map(PageKey::from).collect();
    for key in &keys {
        let a = choose_holder(*key, 2, &[0, 1]).unwrap();
        let b = choose_holder(*key, 3, &[0, 1]).unwrap();
        assert_ne!(a, b, "askers 2 and 3 read different holders of {key:?}");
    }
    assert_eq!(choose_holder(keys[1], 0, &[]), None);
    assert_eq!(choose_holder(keys[1], 0, &[3]), Some(3));
    // The same key and asker always read the same holder.
    assert_eq!(
        choose_holder(keys[5], 2, &[0, 1]),
        choose_holder(keys[5], 2, &[0, 1])
    );
}

// ---- room ------------------------------------------------------------------------

#[test]
fn a_peer_hit_is_never_less_admissible_than_without_it() {
    let ts = spec2();
    let m = min_huge_pages(&ts) + 1;
    let t = prompt(9, 5, 3);
    for hog_pages in 0..=8usize {
        let mut outcome = Vec::new();
        for enabled in [true, false] {
            let mut ps = PeerSim::new(&ts, m, 2);
            ps.enabled = enabled;
            seed(&mut ps, 1, &t);
            let hog = prompt(77, hog_pages, 1);
            if hog_pages > 0 && ps.sims[0].admit(r(9), &hog, &[], hog.len() as u32).is_err() {
                outcome.push(None);
                continue;
            }
            outcome.push(ps.admit(0, r(1), &t, &[], 48).ok().map(|a| a.cached_tokens));
            ps.apply_step(0);
            ps.sims[0].check().expect("invariants");
        }
        let (on, off) = (outcome[0], outcome[1]);
        assert_eq!(
            on.is_some(),
            off.is_some(),
            "hog of {hog_pages} pages: admitted with the peer {on:?}, without {off:?}"
        );
    }
}

#[test]
fn no_room_for_the_copies_falls_back_to_the_local_hit() {
    let ts = spec2();
    let m = min_huge_pages(&ts) + 1;
    let t = prompt(10, 5, 3);
    // Find a hog that leaves room for the plain admission but not the peer one.
    let mut saw = false;
    for hog_pages in 1..=10usize {
        let mut ps = PeerSim::new(&ts, m, 2);
        seed(&mut ps, 1, &t);
        let hog = prompt(78, hog_pages, 1);
        if ps.sims[0].admit(r(9), &hog, &[], hog.len() as u32).is_err() {
            break;
        }
        let Ok(a) = ps.admit(0, r(1), &t, &[], 48) else {
            continue;
        };
        if a.peer_copies.is_empty() && a.cached_tokens == 0 {
            saw = true;
            // Nothing is left pending or pinned by the refused plan.
            assert_eq!(ps.sims[0].eng.peer_copies_pending(), 0);
            ps.sims[0].check().unwrap();
            for s in &mut ps.sims {
                check_invariants(&s.eng).unwrap();
            }
            break;
        }
    }
    assert!(saw, "some pool size admits only without the peer pages");
}

// ---- dKV ---------------------------------------------------------------------------

fn tiered_pair(t: &[u32], peer_pages: usize) -> PeerSim {
    let mut ps = two();
    ps.sims[0].attach_tier();
    seed(&mut ps, 1, &t[..peer_pages * PAGE + 1]);
    let keys = ps.sims[0].eng.chain_keys(t, &[], 5);
    for leaf in [KV, PAD] {
        for (p, k) in keys.iter().enumerate() {
            ps.sims[0].tier.store.insert((leaf, *k), Tag::Page(*k));
            let _ = p;
        }
    }
    ps
}

#[test]
fn a_peer_page_is_preferred_over_dkv_and_dkv_serves_the_rest() {
    let t = prompt(11, 5, 3);
    let mut ps = tiered_pair(&t, 3);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.cached_tokens, 80);
    assert_eq!(
        a.peer_copies.len(),
        6,
        "pages 0..3 of two leaves come from the peer"
    );
    let load = a.load.as_ref().expect("pages 3 and 4 come from dKV");
    assert_eq!(load.items.len(), 4);
    assert!(load.items.iter().all(|i| i.page_index >= 3));
    let st = ps.sims[0].eng.stats();
    assert_eq!(
        (
            st.prefix_hit_tokens_local,
            st.prefix_hit_tokens_peer,
            st.prefix_hit_tokens_tier
        ),
        (0, 48, 32)
    );
    ps.apply_step(0);
    ps.sims[0].finish_loads(true);
    ps.check().unwrap();
}

#[test]
fn a_dkv_failure_keeps_the_pages_a_peer_copied() {
    let t = prompt(12, 5, 3);
    let mut ps = tiered_pair(&t, 3);
    ps.admit(0, r(1), &t, &[], 48).unwrap();
    ps.apply_step(0);
    ps.sims[0].finish_loads(false);
    let failed: Vec<_> = ps.sims[0]
        .events
        .iter()
        .filter_map(|e| match e {
            Event::LoadFailed { cached_tokens, .. } => Some(*cached_tokens),
            _ => None,
        })
        .collect();
    assert_eq!(
        failed,
        vec![48],
        "the surviving depth counts the peer pages"
    );
    let req = ps.sims[0].eng.request(r(1)).unwrap();
    assert_eq!(req.hit_pages, 3);
    ps.check().unwrap();
}

#[test]
fn a_peer_page_goes_to_dkv_when_copies_are_off() {
    let t = prompt(13, 5, 3);
    let mut ps = tiered_pair(&t, 5);
    ps.enabled = false;
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert!(a.peer_copies.is_empty());
    assert_eq!(a.load.as_ref().expect("the tier serves it").items.len(), 10);
    assert_eq!(ps.sims[0].eng.stats().prefix_hit_tokens_tier, 80);
}

#[test]
fn peer_pages_are_never_written_through_or_eviction_saved() {
    let t = prompt(14, 5, 3);
    let mut ps = two();
    ps.sims[0].attach_tier();
    seed(&mut ps, 1, &t);
    ps.admit(0, r(1), &t, &[], 48).unwrap();
    ps.apply_step(0);
    ps.sims[0].release(r(1), Release::Cancel);
    ps.sims[0].drop_all_leases();
    assert_eq!(
        ps.sims[0].eng.stats().saves_posted,
        0,
        "published at admission, so no write-through"
    );
    assert_eq!(ps.sims[0].eng.stage_eviction_saves(16), 0);
    ps.sims[0].sync();
    assert!(ps.sims[0].saves_in_flight().is_empty());
    ps.check().unwrap();
}

// ---- lifecycle ---------------------------------------------------------------------

#[test]
fn a_queued_zero_does_not_wipe_a_peer_copy() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .zero_fresh()
        .full("pad", 2)
        .max_seq_len(128);
    let mut ps = PeerSim::new(&ts, 30, 2);
    let t = prompt(15, 5, 3);
    seed(&mut ps, 1, &t);
    // A request on replica 0 takes zeroed pages and goes away before its step:
    // a page freed before its step drops its queued ops, so no zero it queued
    // survives to wipe the copy that takes the page.
    let x = prompt(79, 3, 1);
    let e0 = &mut ps.sims[0].eng;
    let adm = Admit {
        id: r(8),
        tokens: &x,
        media: &[],
        through: 48,
        presence: None,
        peer: None,
    };
    e0.try_admit(&adm, AdmitCtx::default()).unwrap();
    let lease = e0.release(r(8), Release::Cancel).unwrap();
    e0.drop_lease(lease);
    let keys = e0.chain_keys(&t, &[], 5);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let peer = probe_peers(&engines, 0, &keys);
    let e0 = &mut ps.sims[0].eng;
    let adm = Admit {
        id: r(1),
        tokens: &t,
        media: &[],
        through: 48,
        presence: None,
        peer: Some(&peer),
    };
    e0.try_admit(&adm, AdmitCtx::default()).unwrap();
    let ops = e0.take_ops();
    let last_zero = ops
        .iter()
        .rposition(|o| matches!(o, Op::Zero { .. }))
        .unwrap();
    let first_copy = ops
        .iter()
        .position(|o| matches!(o, Op::PeerCopy { .. }))
        .unwrap();
    assert!(
        last_zero < first_copy,
        "every zero runs before every peer copy"
    );
    let zeroed: Vec<_> = ops
        .iter()
        .filter_map(|o| match o {
            Op::Zero { leaf, id } => Some((*leaf, *id)),
            _ => None,
        })
        .collect();
    assert!(
        ops.iter().all(
            |o| !matches!(o, Op::PeerCopy { leaf, dst, .. } if zeroed.contains(&(*leaf, *dst)))
        ),
        "no zero queued for the cancelled request names a copy target"
    );
    let mut mem = Recorder::default();
    let theirs = &ps.sims[1].mem;
    mem.apply_with(&ops, &|_, l, id| theirs.tag(l, id));
    for o in &ops {
        if let Op::PeerCopy { leaf, dst, .. } = o {
            assert_ne!(mem.tag(*leaf, *dst), Tag::Empty, "the zero did not win");
        }
    }
}

#[test]
fn an_import_with_reuse_never_claims_a_page_a_peer_copy_is_filling() {
    let t = prompt(16, 5, 3);
    let import = |ps: &mut PeerSim, id: u64| {
        let adm = Admit {
            id: r(id),
            tokens: &t,
            media: &[],
            through: t.len() as u32,
            presence: None,
            peer: None,
        };
        ps.sims[0]
            .eng
            .try_admit(&adm, AdmitCtx::import(true))
            .unwrap()
    };
    let mut ps = two();
    seed(&mut ps, 1, &t);
    ps.hold = true;
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert!(!a.peer_copies.is_empty());
    ps.apply_step(0);
    assert!(
        ps.sims[0].eng.peer_copies_pending() > 0,
        "the fence is held"
    );
    // The published pages are the copy's destination: not the import's to
    // claim until the copy has executed.
    assert_eq!(import(&mut ps, 2).cached_tokens, 0);
    ps.check().unwrap();
    ps.sims[0].release(r(2), Release::Cancel);
    ps.sims[0].drop_all_leases();
    ps.complete_fences();
    assert_eq!(ps.sims[0].eng.peer_copies_pending(), 0);
    assert_eq!(
        import(&mut ps, 3).cached_tokens,
        80,
        "once the fence completed the copied pages are an ordinary hit"
    );
    ps.check().unwrap();
}

#[test]
fn a_recurrent_restore_reads_a_rung_copied_from_a_peer() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let (conv, state) = (LeafId(1), LeafId(2));
    let mut ps = PeerSim::new(&ts, 40, 2);
    let t = prompt(3, 8, 5);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(2), &t, &[], 133).unwrap();
    assert_eq!(a.cached_tokens, 128, "the rung at the deepest boundary");
    let on = |l| a.peer_copies.iter().filter(|c| c.leaf == l).count();
    assert_eq!((on(KV), on(conv), on(state)), (8, 1, 1));
    ps.apply_step(0);
    // The restore ran after the peer copy landed: the live state is the rung.
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 8);
    let rec = &ps.sims[0].eng.request(r(2)).unwrap().rec[0];
    assert_eq!(
        ps.sims[0].mem.tag(state, rec.live[1]),
        Tag::State {
            tokens: 128,
            key: keys[7]
        }
    );
    let ops = &ps.sims[0].ops_seen;
    let peer_at = ops
        .iter()
        .position(|o| matches!(o, Op::PeerCopy { leaf, .. } if *leaf == state))
        .unwrap();
    let restore_at = ops
        .iter()
        .position(|o| {
            matches!(
                o,
                Op::Copy {
                    dir: CopyDir::IntoLive,
                    ..
                }
            )
        })
        .unwrap();
    assert!(peer_at < restore_at);
    // The restore counts under the kind of a rung landed from a peer.
    let counts = ps.sims[0].eng.stats();
    let loaded = super::recurrent::RungKind::Loaded.index();
    assert_eq!(counts.rungs_restored_by_kind[loaded], counts.rungs_restored);
    assert!(counts.rungs_restored > 0);
    ps.check().unwrap();
}

#[test]
fn a_remote_window_copies_only_the_window_it_reads() {
    let ts = TestSpec::new()
        .window("sliding", 32, 4)
        .full("global", 1)
        .max_seq_len(160);
    let (window, full) = (LeafId(0), LeafId(1));
    let mut ps = PeerSim::new(&ts, 40, 2);
    let t = prompt(5, 8, 5);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.cached_tokens, 128);
    let on = |l| a.peer_copies.iter().filter(|c| c.leaf == l).count();
    assert_eq!(on(full), 8);
    assert_eq!(on(window), 2, "the two pages the window still reads");
    ps.apply_step(0);
    ps.check().unwrap();
}

#[test]
fn a_source_pins_only_the_pages_the_admission_copies() {
    // The source holds the whole window leaf, but a reader needs the last
    // window only: those are the pages the copy pins.
    let ts = TestSpec::new()
        .window("sliding", 32, 4)
        .full("global", 1)
        .max_seq_len(160);
    let (window, full) = (LeafId(0), LeafId(1));
    let mut ps = PeerSim::new(&ts, 40, 2);
    let t = prompt(5, 8, 5);
    seed(&mut ps, 1, &t);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 8);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let peer = probe_peers(&engines, 0, &keys);
    let held = (0..8).filter(|p| peer.get(window, *p).is_some()).count();
    assert!(held > 2, "the source holds {held} window pages");
    let len = u32::try_from(t.len()).expect("len");
    let copied = ps.sims[0]
        .eng
        .peer_pages_copied(&keys, len, None, &peer, false);
    let on = |l| copied.iter().filter(|(leaf, _)| *leaf == l).count();
    assert_eq!((on(full), on(window)), (8, 2));
}

#[test]
fn the_connector_only_mode_has_no_union_hit_and_probes_no_peer() {
    // A device-resident page serves no hit there, so a peer's page is neither
    // a placement hit nor a copy.
    let ts = spec2();
    let cfg = EngineConfig {
        only_tier_hits: true,
        ..EngineConfig::default()
    };
    let mut ps = two();
    for s in &mut ps.sims {
        *s = Sim::with_engine(ts.engine_with(30, cfg.clone()));
    }
    let t = prompt(23, 5, 3);
    seed(&mut ps, 1, &t);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    assert_eq!(union_hit_pages(&engines, &keys, t.len()), None);
    assert!(probe_peers(&engines, 0, &keys).is_empty());
}

#[test]
fn a_first_chunk_sized_from_a_deeper_hit_starts_at_the_hit_the_admission_gets() {
    // The scheduler sizes `through` from the union hit (5 pages, a 1-token
    // chunk). When the peer's pages are not copied after all, the admission is
    // priced as the one-token chunk it is, not as 5 pages more.
    let t = prompt(24, 5, 8);
    let filler = prompt(25, 5, 8);
    // A pool mostly held by another request: room for the one-token chunk,
    // not for the union depth's pages on top.
    let fits = |through: u32, assumed: Option<u32>| {
        let mut e = spec2().engine(12);
        let adm = Admit {
            id: r(2),
            tokens: &filler,
            media: &[],
            through: filler.len() as u32,
            presence: None,
            peer: None,
        };
        e.try_admit(&adm, AdmitCtx::default())
            .expect("the filler fits");
        e.admit_fits(
            &Admit {
                id: r(1),
                tokens: &t,
                media: &[],
                through,
                presence: None,
                peer: None,
            },
            &AdmitCtx {
                assumed_hit: assumed,
                ..AdmitCtx::default()
            },
        )
    };
    let through = (5 * PAGE + 1) as u32;
    assert!(fits(1, None), "the one-token chunk fits beside the filler");
    assert!(!fits(through, None), "priced from the union depth");
    assert!(fits(through, Some(5)), "priced from the hit it gets");
    // A caller that did not size `through` from the hit is left alone.
    assert!(!fits(through, Some(9)));
}

#[test]
fn a_third_replica_cannot_source_a_page_before_its_copy_executed() {
    let mut ps = PeerSim::new(&spec2(), 30, 3);
    ps.hold = true;
    let t = prompt(16, 5, 3);
    seed(&mut ps, 2, &t);
    ps.admit(0, r(1), &t, &[], 48).unwrap();
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    // Queued, not yet enqueued (and so not yet fenced).
    {
        let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
        let p = probe_peers(&engines, 1, &keys);
        assert!((0..5).all(|i| p.get(KV, i).unwrap().replica == 2));
    }
    ps.apply_step(0);
    // Enqueued, the fence pending: still hidden.
    {
        let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
        let p = probe_peers(&engines, 1, &keys);
        assert!((0..5).all(|i| p.get(KV, i).unwrap().replica == 2));
    }
    ps.complete_fences();
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let p = probe_peers(&engines, 1, &keys);
    assert!(
        (0..5).any(|i| p.get(KV, i).unwrap().replica == 0),
        "the executed copy now sources some pages"
    );
}

#[test]
fn the_source_page_is_not_recycled_until_the_fence_completes() {
    let mut ps = two();
    ps.hold = true;
    let t = prompt(17, 5, 3);
    seed(&mut ps, 1, &t);
    ps.admit(0, r(1), &t, &[], 48).unwrap();
    ps.apply_step(0);
    // Replica 1 is under memory pressure: nothing it holds for the copy goes.
    assert_eq!(ps.sims[1].eng.reset_prefix_cache(), 0);
    ps.complete_fences();
    assert_eq!(ps.sims[1].eng.reset_prefix_cache(), 10);
    check_invariants(&ps.sims[1].eng).unwrap();
}

#[test]
fn a_prefix_cache_reset_leaves_pending_pages_and_finds_them_after() {
    let mut ps = two();
    ps.hold = true;
    let t = prompt(19, 5, 3);
    seed(&mut ps, 1, &t);
    ps.admit(0, r(1), &t, &[], 48).unwrap();
    ps.apply_step(0);
    ps.sims[0].release(r(1), Release::Cancel);
    ps.sims[0].drop_all_leases();
    assert_eq!(ps.sims[0].reset(), 0, "pending pages stay published");
    ps.complete_fences();
    assert_eq!(ps.sims[0].reset(), 10, "executed copies are ordinary cache");
    ps.check().unwrap();
}

#[test]
fn every_published_pending_page_has_its_copy_queued() {
    let mut ps = two();
    let t = prompt(20, 5, 3);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    for c in &a.peer_copies {
        let m = ps.sims[0].eng.pool().meta(c.leaf, c.dst);
        assert!(m.tier.contains(TierBits::PEER_PENDING));
        assert_eq!(m.state, PageState::Active);
        assert!(m.node.is_some(), "published at admission");
    }
    let queued = ps.sims[0].deferred_peer_copies();
    assert_eq!(queued, a.peer_copies.len());
}

#[test]
fn with_the_flag_off_the_op_stream_is_that_of_a_single_replica() {
    let t = prompt(21, 5, 3);
    let run = |sim_of: &mut dyn FnMut(&[u32], u64)| {
        sim_of(&t, 1);
        sim_of(&t, 2);
    };
    let mut solo = Sim::new(&spec2(), 30);
    run(&mut |t, n| {
        let id = r(n);
        solo.admit(id, t, &[], 48).unwrap();
        solo.prefill(id, 48).unwrap();
        solo.release(id, Release::Finish);
        solo.drop_all_leases();
    });
    let mut ps = two();
    ps.enabled = false;
    seed(&mut ps, 1, &t);
    run(&mut |t, n| {
        let id = r(n);
        ps.admit(0, id, t, &[], 48).unwrap();
        ps.sims[0].prefill(id, 48).unwrap();
        ps.sims[0].release(id, Release::Finish);
        ps.sims[0].drop_all_leases();
    });
    ps.apply_step(0);
    assert_eq!(ps.sims[0].ops_seen, solo.ops_seen);
    assert_eq!(
        ps.sims[0].eng.stats().prefix_hit_tokens_local,
        solo.eng.stats().prefix_hit_tokens_local
    );
}

#[test]
fn the_union_hit_lets_replicas_complete_each_others_leaves() {
    let mut ps = two();
    let t = prompt(22, 5, 3);
    seed(&mut ps, 0, &t);
    seed(&mut ps, 1, &t);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    // Each replica lost the last page of a different leaf: neither alone has
    // all five pages of both, but together they do.
    let id = ps.sims[0].eng.resident_pages(&keys)[PAD.index()][4].unwrap();
    ps.sims[0].eng.drop_published(PAD, id);
    let id = ps.sims[1].eng.resident_pages(&keys)[KV.index()][4].unwrap();
    ps.sims[1].eng.drop_published(KV, id);
    let local = |s: &Sim| s.eng.resident_prefix_pages(&keys, t.len());
    assert_eq!((local(&ps.sims[0]), local(&ps.sims[1])), (4, 4));
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    assert_eq!(union_hit_pages(&engines, &keys, t.len()), Some(5));
    // A hit never reaches past the keys.
    assert_eq!(union_hit_pages(&engines, &keys[..3], t.len()), Some(3));
    // And admission really reaches five pages on either replica.
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.cached_tokens, 80);
    assert_eq!(
        a.peer_copies.len(),
        1,
        "only replica 0's missing leaf moves"
    );
}

#[test]
fn a_local_rung_below_the_peer_rung_is_not_claimed_and_leaks_nothing() {
    // A local rung below the peer hit (0 < L < P) retains no unowned
    // reference: the page at L-1 is neither the restore target (P) nor the
    // fallback, so it is not claimed.
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let mut ps = PeerSim::new(&ts, 40, 2);
    let t = prompt(3, 8, 5);
    seed(&mut ps, 0, &t[..4 * PAGE + 3]);
    seed(&mut ps, 1, &t);
    let local = ps.sims[0]
        .eng
        .resident_prefix_pages(&ps.sims[0].eng.keys_of(&t, &[]), t.len());
    assert!(
        (1..8).contains(&local),
        "replica 0 holds a rung below the peer's deepest ({local} pages)"
    );
    let a = ps.admit(0, r(2), &t, &[], 133).unwrap();
    assert_eq!(
        a.cached_tokens, 128,
        "the peer's rung at the deepest boundary"
    );
    check_invariants(&ps.sims[0].eng).expect("every claimed reference is stored");
    ps.apply_step(0);
    ps.check().unwrap();
    let lease = ps.sims[0].eng.release(r(2), Release::Cancel).unwrap();
    ps.sims[0].eng.drop_lease(lease);
    let _ = ps.sims[0].eng.reset_prefix_cache();
    check_invariants(&ps.sims[0].eng).unwrap();
    let u = ps.sims[0].eng.usage();
    assert!(
        u.leaves.iter().all(|l| l.active == 0),
        "no page is left held by a reference nobody owns: {u:?}"
    );
}

#[test]
fn the_retry_without_the_peer_asks_dkv_for_the_pages_the_peer_held() {
    // The tier is not asked for pages a peer holds. When the plan with the
    // peer's pages does not fit, the retry still sees what dKV holds of them,
    // as an admission with no peer would.
    let ts = spec2();
    let m = min_huge_pages(&ts) + 1;
    let t = prompt(13, 5, 3);
    let mut saw = false;
    for hog_pages in 1..=10usize {
        let mut ps = PeerSim::new(&ts, m, 2);
        ps.sims[0].attach_tier();
        seed(&mut ps, 1, &t);
        let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
        for leaf in [KV, PAD] {
            for k in &keys[..3] {
                ps.sims[0].tier.store.insert((leaf, *k), Tag::Page(*k));
            }
        }
        let hog = prompt(79, hog_pages, 1);
        if ps.sims[0].admit(r(9), &hog, &[], hog.len() as u32).is_err() {
            break;
        }
        let Ok(a) = ps.admit(0, r(1), &t, &[], 48) else {
            continue;
        };
        if a.peer_copies.is_empty() && a.cached_tokens > 0 {
            saw = true;
            assert_eq!(a.cached_tokens, 48, "dKV's three pages, not a shorter hit");
            assert!(a.load.is_some());
            check_invariants(&ps.sims[0].eng).unwrap();
            break;
        }
    }
    assert!(saw, "some pool size fits dKV's hit but not the peer's");
}

// ---- disaggregated imports ----------------------------------------------------

/// Import `t` on `at` with prefix reuse, through all but its last token.
fn import(ps: &mut PeerSim, at: usize, id: u64, t: &[u32]) -> super::request::Admitted {
    let through = t.len() as u32 - 1;
    ps.admit_import(at, r(id), t, through, true).unwrap()
}

/// The transfer lands every page of import `id` from page `from` on, and the
/// import commits.
fn land(ps: &mut PeerSim, at: usize, id: u64, t: &[u32], from: usize) {
    let through = t.len() as u32 - 1;
    let keys = ps.sims[at].eng.chain_keys(t, &[], through / PAGE as u32);
    let slots = ps.sims[at].eng.request(r(id)).unwrap().slots.clone();
    for (l, slot) in slots.iter().enumerate() {
        for (p, &page) in slot.pages.iter().enumerate().take(keys.len()) {
            if p >= from && !page.is_null() {
                ps.sims[at]
                    .mem
                    .write(LeafId(l as u16), page, Tag::Page(keys[p]));
            }
        }
    }
    ps.sims[at].eng.commit(r(id), t, through);
}

#[test]
fn an_import_copies_the_pages_a_peer_holds_and_lands_only_the_rest() {
    let mut ps = two();
    ps.hold = true;
    let first = prompt(30, 4, 3);
    let t = prompt(30, 6, 5);
    seed(&mut ps, 1, &first);
    let a = import(&mut ps, 0, 2, &t);
    assert_eq!((a.cached_tokens, a.peer_tokens), (64, 64));
    assert_eq!(a.peer_copies.len(), 8, "four pages of each of two leaves");
    assert!(a.load.is_none(), "an import asks no tier");
    let req = ps.sims[0].eng.request(r(2)).unwrap();
    assert_eq!((req.hit_pages, req.computed), (4, 64));
    let pending: Vec<(LeafId, LittleId)> = a.peer_copies.iter().map(|c| (c.leaf, c.dst)).collect();
    for leaf in [KV, PAD] {
        let slots = &req.slots[leaf.index()];
        assert_eq!(slots.pages.len(), 7);
        for p in 0..7 {
            // The hit is published and pending its copy; the transfer's
            // landing pages are private and never a copy's destination.
            let id = slots.pages[p];
            assert_eq!(pending.contains(&(leaf, id)), p < 4, "slot {p}");
            assert_eq!(slots.published[p], p < 4, "slot {p}");
        }
    }
    assert_eq!(ps.sims[0].eng.stats().prefix_hit_tokens_peer, 64);
    ps.apply_step(0);
    // The sources stay put until the fence completes.
    assert_eq!(ps.sims[1].eng.reset_prefix_cache(), 0);
    ps.complete_fences();
    land(&mut ps, 0, 2, &t, 4);
    ps.check().expect("copied and landed pages hold their keys");
    // The next import hits the settled pages here and copies nothing.
    ps.sims[0].release(r(2), Release::Finish);
    ps.sims[0].drop_all_leases();
    let b = import(&mut ps, 0, 3, &t);
    assert_eq!((b.cached_tokens, b.peer_copies.len()), (96, 0));
    assert_eq!(ps.sims[1].eng.reset_prefix_cache(), 8);
    ps.check().unwrap();
}

#[test]
fn an_import_claims_the_local_pages_and_copies_the_rest() {
    let mut ps = two();
    let first = prompt(31, 4, 3);
    let t = prompt(31, 6, 5);
    seed(&mut ps, 0, &first[..2 * PAGE + 1]);
    seed(&mut ps, 1, &first);
    let a = import(&mut ps, 0, 2, &t);
    assert_eq!((a.cached_tokens, a.peer_tokens), (64, 32));
    assert_eq!(a.peer_copies.len(), 4, "pages 2..4 of two leaves");
    let st = ps.sims[0].eng.stats();
    assert_eq!(
        (st.prefix_hit_tokens_local, st.prefix_hit_tokens_peer),
        (32, 32)
    );
    ps.apply_step(0);
    land(&mut ps, 0, 2, &t, 4);
    ps.check().unwrap();
}

#[test]
fn an_import_copies_only_the_window_it_reads() {
    let ts = TestSpec::new()
        .window("sliding", 32, 4)
        .full("global", 1)
        .max_seq_len(160);
    let (window, full) = (LeafId(0), LeafId(1));
    let mut ps = PeerSim::new(&ts, 40, 2);
    let t = prompt(32, 8, 5);
    seed(&mut ps, 1, &t);
    let a = import(&mut ps, 0, 1, &t);
    assert_eq!(a.cached_tokens, 128);
    let on = |l| a.peer_copies.iter().filter(|c| c.leaf == l).count();
    // ws(132) = (133 - 32) / 16 = 6: the window's two pages, none below.
    assert_eq!((on(full), on(window)), (8, 2));
    let w = &ps.sims[0].eng.request(r(1)).unwrap().slots[window.index()];
    assert!(
        w.pages[..6].iter().all(|p| p.is_null()),
        "below ws stays null"
    );
    ps.apply_step(0);
    land(&mut ps, 0, 1, &t, 8);
    ps.check().unwrap();
}

#[test]
fn an_import_never_copies_over_or_from_a_page_whose_copy_is_pending() {
    let mut ps = PeerSim::new(&spec2(), 30, 3);
    ps.hold = true;
    let first = prompt(33, 4, 3);
    let t = prompt(33, 6, 5);
    seed(&mut ps, 2, &first);
    ps.admit(0, r(1), &first, &[], 48).unwrap();
    ps.apply_step(0);
    assert!(
        ps.sims[0].eng.peer_copies_pending() > 0,
        "the fence is held"
    );
    // Replica 0 holds the pages as pending destinations: its own import
    // neither claims them nor copies over them, and replica 1's import reads
    // the settled copy on replica 2 only.
    let own = import(&mut ps, 0, 2, &t);
    assert_eq!((own.cached_tokens, own.peer_copies.len()), (0, 0));
    let other = import(&mut ps, 1, 3, &t);
    assert_eq!(other.cached_tokens, 64);
    assert!(other.peer_copies.iter().all(|c| c.src.replica == 2));
    ps.apply_step(1);
    ps.complete_fences();
    ps.check().unwrap();
}

#[test]
fn an_import_copies_nothing_with_the_flag_off() {
    let t = prompt(35, 6, 5);
    let first = prompt(35, 4, 3);
    let mut ps = two();
    ps.enabled = false;
    seed(&mut ps, 1, &first);
    let a = import(&mut ps, 0, 1, &t);
    assert_eq!((a.cached_tokens, a.peer_copies.len()), (0, 0));
}

/// In a recurrent pool an import copies a peer's paged pages and never a
/// rung: the transfer writes the live rows, so the copied prefix need not end
/// on one, and the peer's rungs stay where they are.
#[test]
fn an_import_into_a_recurrent_pool_copies_paged_pages_and_no_rung() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let mut ps = PeerSim::new(&ts, 40, 2);
    let t = prompt(36, 8, 5);
    seed(&mut ps, 1, &t);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 8);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let peer = probe_peers(&engines, 0, &keys);
    assert!(
        (1..=2).any(|l| (0..8).any(|p| peer.present(LeafId(l), p))),
        "the peer holds rungs an import could have copied"
    );
    let len = u32::try_from(t.len()).expect("len");
    let copied = ps.sims[0]
        .eng
        .peer_pages_copied(&keys, len, None, &peer, true);
    assert_eq!(copied.len(), 8);
    assert!(copied.iter().all(|(leaf, _)| *leaf == KV));
    let a = import(&mut ps, 0, 1, &t);
    assert_eq!(a.cached_tokens, 8 * PAGE as u32);
    assert_eq!(a.peer_copies.len(), 8);
    assert!(a.peer_copies.iter().all(|c| c.leaf == KV));
    let rec = &ps.sims[0].eng.request(r(1)).unwrap().rec[0];
    assert!(rec.restore_from.is_none());
    ps.apply_step(0);
    ps.complete_fences();
    ps.check().unwrap();
}

#[test]
fn import_placement_prices_a_peer_page_as_a_hit_and_a_local_one_as_held() {
    let mut ps = two();
    let first = prompt(37, 4, 3);
    let t = prompt(37, 6, 5);
    seed(&mut ps, 1, &first);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 6);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let peer = probe_peers(&engines, 0, &keys);
    let a = |peer| Admit {
        id: r(9),
        tokens: &t,
        media: &[],
        through: t.len() as u32 - 1,
        presence: None,
        peer,
    };
    let (e0, e1) = (&ps.sims[0].eng, &ps.sims[1].eng);
    let with = e0.import_placement(&a(Some(&peer)), None, true);
    let without = e0.import_placement(&a(None), None, true);
    let holder = e1.import_placement(&a(None), None, true);
    assert_eq!((with.hit, with.local), (4, 0), "four copied pages");
    assert_eq!((without.hit, without.local), (0, 0));
    assert_eq!((holder.hit, holder.local), (4, 4), "the holder's own pages");
    assert!(
        with.free_huge_pages <= without.free_huge_pages,
        "a landed copy costs a page as any landing page does"
    );
}

#[test]
fn a_peer_copied_page_is_touched_for_dkv_recency_when_its_request_is_released() {
    let mut ps = two();
    ps.sims[0].attach_tier();
    let t = prompt(38, 5, 3);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert_eq!(a.peer_copies.len(), 10);
    ps.apply_step(0);
    ps.sims[0].release(r(1), Release::Finish);
    ps.sims[0].drop_all_leases();
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    let touches = ps.sims[0].eng.take_touches();
    let has_all = |leaf| {
        touches
            .iter()
            .flat_map(|t| &t.leaves)
            .filter(|(l, _)| *l == leaf)
            .any(|(_, ks)| keys.iter().all(|k| ks.contains(k)))
    };
    assert!(has_all(KV) && has_all(PAD), "the keys of the copied pages");
}

#[test]
fn a_peer_page_is_copied_only_for_the_media_it_was_computed_with() {
    use page_hash::MediaHashSpan;
    let span = |content_key| MediaHashSpan {
        start: 4,
        content_key,
    };
    let mut ps = two();
    let t = prompt(39, 5, 3);
    ps.sims[1].admit(r(7), &t, &[span(11)], 48).unwrap();
    ps.sims[1].prefill(r(7), 48).unwrap();
    ps.sims[1].release(r(7), Release::Finish);
    ps.sims[1].drop_all_leases();
    // Another image under the same placeholder tokens hashes differently: the
    // peer's pages are not its own.
    let other = ps.admit(0, r(1), &t, &[span(12)], 48).unwrap();
    assert_eq!((other.cached_tokens, other.peer_copies.len()), (0, 0));
    let same = ps.admit(0, r(2), &t, &[span(11)], 48).unwrap();
    assert_eq!((same.cached_tokens, same.peer_copies.len()), (80, 10));
    ps.apply_step(0);
    ps.check().unwrap();
}

/// Every leaf mix of the spec zoo (plain, sliding window, recurrent hybrid,
/// scratch, draft, MLA): a peer's prefix is hit as deep as the same
/// replica's own would be, the copied pages hold their keys' content, and a
/// scratch or draft-only state is never copied.
#[test]
fn every_leaf_mix_hits_a_peer_as_deep_as_a_local_hit() {
    for (name, ts) in super::testing::spec_zoo() {
        let m = min_huge_pages(&ts) + 12;
        let t = prompt(40, 7, 3);
        let mut solo = Sim::new(&ts, m);
        run_and_finish(&mut solo, r(100), &t, 48);
        let local = solo.eng.hit_pages(&t, &[]);
        assert!(local > 0, "{name}: the prompt hits locally");
        let mut ps = PeerSim::new(&ts, m, 2);
        seed(&mut ps, 1, &t);
        let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
        assert_eq!(a.cached_tokens, local * PAGE as u32, "{name}");
        assert_eq!(a.peer_tokens, a.cached_tokens, "{name}: all of it copied");
        for l in &ps.sims[0].eng.plan().leaves {
            if l.class.kind() == super::spec::LeafKind::Scratch {
                assert!(a.peer_copies.iter().all(|c| c.leaf != l.id), "{name}");
            }
        }
        ps.apply_step(0);
        ps.check().unwrap_or_else(|v| panic!("{name}: {v:?}"));
    }
}
