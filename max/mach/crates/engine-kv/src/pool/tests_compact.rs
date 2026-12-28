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
//! Huge-page compaction under the device model: moved pages keep their
//! contents, published entries keep promising them, hits keep their depth,
//! and a window leaf gets huge pages it would otherwise wait for.

use super::{
    Demand, EngineConfig, Op, PeerPresence, ReqId,
    peer::probe_peers,
    recurrent::{Phase, Stamp, WARMUP_FORWARD_BASE},
    request::{Admit, AdmitCtx, Refusal, Release},
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId},
    testing::{Sim, Tag, TestSpec, gen_tokens, holders},
    tier::TierBits,
};

/// A window leaf one page to a huge page beside a full leaf sixteen to one.
fn spec() -> TestSpec {
    TestSpec::new()
        .window_bytes("swa", 32, 64 << 10)
        .full_bytes("kv", 4 << 10)
        .max_seq_len(512)
        .max_batch(8)
}

fn xorshift(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Two full leaves, one four times the other's page bytes: the larger has a
/// quarter of the pages per huge page, so it runs out of its own room first
/// while the smaller sits on cache spread over every huge page it has.
fn two_full() -> TestSpec {
    TestSpec::new()
        .full_bytes("small", 4 << 10)
        .full_bytes("large", 16 << 10)
        .max_seq_len(512)
        .max_batch(8)
}

/// A window leaf sixteen pages to a huge page beside a full leaf one to one:
/// the full leaf needs whole huge pages, and the window leaf's held pages are
/// spread over huge pages it could give up.
fn window_donor() -> TestSpec {
    TestSpec::new()
        .window_bytes("swa", 32, 4 << 10)
        .full_bytes("kv", 64 << 10)
        .max_seq_len(512)
        .max_batch(8)
}

/// Every published page of a full or window leaf, except a peer copy's
/// destination (pinned until its fence), holds the bytes its entry promises
/// right now, before the step's queued ops run: a peer replica's copy, a tier
/// save, an export and an import's reuse may read it off the compute stream,
/// unordered after those ops.
fn published_pages_hold_bytes(sim: &Sim) -> Result<(), String> {
    for (idx, node) in sim.eng.chain().iter() {
        if node.tail != 0 {
            continue;
        }
        for &(leaf, id) in node.local() {
            if !matches!(
                sim.eng.plan().leaf(leaf).class.kind(),
                LeafKind::Full | LeafKind::Window { .. }
            ) || sim
                .eng
                .pool()
                .meta(leaf, id)
                .tier
                .contains(TierBits::PEER_PENDING)
            {
                continue;
            }
            let tag = sim.mem.tag(leaf, id);
            if tag != Tag::Page(node.key) {
                return Err(format!(
                    "entry {idx:?} offers {leaf:?}/{id:?}, which holds {tag:?} until the queued ops run"
                ));
            }
        }
    }
    Ok(())
}

/// The last move a step queued: its copy's leaf, source and destination.
fn last_move(sim: &Sim) -> Option<(LeafId, LittleId, LittleId)> {
    match sim.eng.compactor.copies.last() {
        Some(&Op::Copy { leaf, src, dst, .. }) => Some((leaf, src, dst)),
        _ => None,
    }
}

/// [`run_spec_with`] calling `probe` only on the steps that queued moves.
fn on_moves(spec: &TestSpec, huge: u64, seed: u64, probe: &mut dyn FnMut(&mut Sim) -> bool) {
    let mut moved = 0;
    run_spec_with(spec, huge, 2, seed, &mut |sim| {
        let now = sim.eng.stats().compaction_moved_small_blocks;
        if now == moved || sim.eng.compactor.copies.is_empty() {
            return false;
        }
        moved = now;
        probe(sim)
    });
}

/// Agent sessions returning in random order, each turn extending what the
/// last generated, on a pool small enough to fill. Returns the admissions
/// refused for room and the pages compaction moved; checks the device model
/// after every step, and that compaction moves a huge page's held pages all
/// or none.
fn run(compact: u32, seed: u64) -> (u64, u64) {
    run_spec(&spec(), 24, compact, seed)
}

fn run_spec(spec: &TestSpec, huge: u64, compact: u32, seed: u64) -> (u64, u64) {
    run_spec_with(spec, huge, compact, seed, &mut |_| false)
}

/// [`run_spec`], calling `probe` right after each step's compaction; the run
/// stops, unchecked, at the first step `probe` returns true.
fn run_spec_with(
    spec: &TestSpec,
    huge: u64,
    compact: u32,
    seed: u64,
    probe: &mut dyn FnMut(&mut Sim) -> bool,
) -> (u64, u64) {
    let cfg = EngineConfig {
        record_events: true,
        max_huge_blocks_compacted_per_step: compact,
        ..EngineConfig::default()
    };
    let mut sim = Sim::with_engine(spec.engine_with(huge, cfg));
    run_sim(&mut sim, seed, probe)
}

/// [`run_spec_with`] on `sim` as it stands.
fn run_sim(sim: &mut Sim, seed: u64, probe: &mut dyn FnMut(&mut Sim) -> bool) -> (u64, u64) {
    let sessions = 40;
    let mut history: Vec<Vec<u32>> = (0..sessions).map(|_| Vec::new()).collect();
    let mut busy = vec![false; sessions];
    let mut running: Vec<(ReqId, usize, u32)> = Vec::new();
    let (mut next, mut refused) = (1_u64, 0_u64);
    let mut x = seed | 1;
    for step in 0..400 {
        sim.eng
            .begin_step(&Demand::zeros(sim.eng.plan().leaves.len()));
        sim.eng.end_step();
        published_pages_hold_bytes(sim).unwrap_or_else(|v| panic!("seed {seed} step {step}: {v}"));
        if probe(sim) {
            return (refused, sim.eng.stats().compaction_moved_small_blocks);
        }
        // Concurrency ramps from two rows to eight halfway through.
        let target = if step < 200 { 2 } else { 8 };
        while running.len() < target {
            let s = usize::try_from(xorshift(&mut x) % sessions as u64).expect("fits");
            if busy[s] {
                break;
            }
            if history[s].len() > 320 {
                history[s].clear();
            }
            let extra = if history[s].is_empty() { 96 } else { 40 };
            let mut tokens = history[s].clone();
            tokens.extend(gen_tokens(xorshift(&mut x), extra));
            let id = ReqId(next);
            next += 1;
            let through = u32::try_from(tokens.len()).expect("fits");
            if sim.admit(id, &tokens, &[], through).is_err() {
                refused += 1;
                break;
            }
            sim.prefill(id, 64).expect("a prefill within its admission");
            busy[s] = true;
            running.push((id, s, 16 + (xorshift(&mut x) % 48) as u32));
        }
        let mut i = 0;
        while i < running.len() {
            let (id, s, left) = running[i];
            if left == 0 || sim.decode(id, 1).is_err() {
                history[s] = sim.reqs[&id].tokens.clone();
                sim.release(id, Release::Finish);
                sim.drop_all_leases();
                busy[s] = false;
                running.swap_remove(i);
                continue;
            }
            running[i].2 -= 1;
            i += 1;
        }
        sim.check()
            .unwrap_or_else(|v| panic!("seed {seed} step {step}: {v}"));
    }
    (refused, sim.eng.stats().compaction_moved_small_blocks)
}

#[test]
fn compaction_keeps_page_contents_and_hits() {
    let mut moved = 0;
    for seed in 1..=6 {
        moved += run(2, seed).1;
    }
    assert!(
        moved > 0,
        "the workload never compacted, so it tests nothing"
    );
}

#[test]
fn compaction_admits_what_scattered_pages_refuse() {
    let (mut off, mut on) = (0, 0);
    for seed in 1..=6 {
        off += run(0, seed).0;
        on += run(2, seed).0;
    }
    assert!(
        on <= off,
        "compaction refused {on} admissions, {off} without"
    );
}

/// A full leaf out of its own room asks for compaction, and gets huge pages
/// emptied from the other full leaf: with only fixed-size leaves asking, this
/// workload never compacted. Refusing about as many as without it is all it
/// checks of the outcome: a drained huge page becomes evictable a forward
/// after the refusal that asked (its copies land first), which shifts this
/// small pool's refusals by under 1% either way.
#[test]
fn compaction_feeds_a_full_leaf_from_another() {
    let (mut off, mut on, mut moved) = (0, 0, 0);
    for seed in 1..=6 {
        off += run_spec(&two_full(), 48, 0, seed).0;
        let (refused, m) = run_spec(&two_full(), 48, 2, seed);
        on += refused;
        moved += m;
    }
    assert!(
        moved > 0,
        "the workload never compacted, so it tests nothing"
    );
    assert!(
        on <= off + off / 100,
        "compaction refused {on} admissions, {off} without"
    );
}

/// A window leaf's huge pages are emptied for a full leaf out of room, and
/// the moved window pages keep their contents ([`Sim::check`] every step).
/// With only full leaves donating, this plan never compacts. Refusal counts on
/// a pool this small swing about 2% between seed sets, so the outcome check
/// allows 5%.
#[test]
fn compaction_takes_huge_pages_from_a_window_leaf() {
    let (mut off, mut on, mut moved) = (0, 0, 0);
    for seed in 10..=19 {
        off += run_spec(&window_donor(), 48, 0, seed).0;
        let (refused, m) = run_spec(&window_donor(), 48, 2, seed);
        on += refused;
        moved += m;
    }
    assert!(
        moved > 0,
        "the workload never compacted, so it tests nothing"
    );
    assert!(
        on <= off + off / 20,
        "compaction refused {on} admissions, {off} without"
    );
}

/// A drain leaves a page only checkpoint holds keep where it is and drops
/// those holds, so no held page ever sits in a huge page being drained. The
/// window donor plan holds its prompt-end windows, which the drains meet.
#[test]
fn a_drain_drops_the_checkpoint_holds_in_its_huge_page() {
    let (mut dropped, mut moved) = (0, 0);
    for seed in 10..=19 {
        let cfg = EngineConfig {
            record_events: true,
            max_huge_blocks_compacted_per_step: 2,
            ..EngineConfig::default()
        };
        let mut sim = Sim::with_engine(window_donor().engine_with(48, cfg));
        let mut probe = |sim: &mut Sim| {
            for d in &sim.eng.compactor.drains {
                for (req, leaf, id) in sim.eng.held_list() {
                    assert!(
                        leaf != d.leaf || sim.eng.pool().locate(leaf, id).0 != d.h,
                        "seed {seed}: {req:?} holds {leaf:?}/{id:?} in draining huge page {}",
                        d.h
                    );
                }
            }
            false
        };
        moved += run_sim(&mut sim, seed, &mut probe).1;
        dropped += sim.eng.stats().compaction_dropped_held_pages;
    }
    assert!(
        moved > 0,
        "the workload never compacted, so it tests nothing"
    );
    assert!(dropped > 0, "no drain met a held page, so it tests nothing");
}

/// Only a "no" that turns an admission away, and that compaction can
/// answer, asks a step to compact: not a peer plan's gate (the gate retries
/// without the peer and passes if either plan fits), and not a refusal, or a
/// gate's "no", of a prompt that never fits the pool.
#[test]
fn only_a_refusal_compaction_can_answer_asks_for_it() {
    let cfg = EngineConfig {
        max_huge_blocks_compacted_per_step: 2,
        ..EngineConfig::default()
    };
    let zeros = Demand::zeros(spec().engine(6).plan().leaves.len());
    let asks = |sim: &mut Sim| {
        sim.eng.begin_step(&zeros);
        sim.eng.end_step();
        sim.eng.missing_free_huge_blocks()
    };
    // A chunk writes a window page per page it covers, one huge page each
    // here: six huge pages, the boot floor, never hold a 500-token one.
    let mut sim = Sim::with_engine(spec().engine_with(6, cfg.clone()));
    let long = gen_tokens(7, 500);
    assert_eq!(
        sim.admit(ReqId(1), &long, &[], 500).err(),
        Some(Refusal::NeverFits)
    );
    assert_eq!(asks(&mut sim), 0, "a prompt that never fits asked");
    let a = Admit {
        id: ReqId(1),
        tokens: &long,
        media: &[],
        through: 500,
        presence: None,
        peer: None,
    };
    assert!(!sim.eng.admit_fits(&a, &AdmitCtx::default()));
    assert_eq!(
        asks(&mut sim),
        0,
        "the gate of a prompt that never fits asked"
    );

    // Rows of 48 tokens fill eight huge pages until one is turned away.
    let mut sim = Sim::with_engine(spec().engine_with(8, cfg));
    let mut id = 1;
    loop {
        let t = gen_tokens(id, 48);
        match sim.admit(ReqId(id), &t, &[], 48) {
            Ok(_) => sim.prefill(ReqId(id), 48).expect("within its admission"),
            Err(r) => {
                assert_eq!(r, Refusal::NoRoom, "row {id}");
                break;
            }
        }
        id += 1;
        assert!(id < 16, "the pool never filled");
    }
    asks(&mut sim);
    let tokens = gen_tokens(id, 48);
    let peer = PeerPresence::default();
    let a = Admit {
        id: ReqId(id),
        tokens: &tokens,
        media: &[],
        through: 48,
        presence: None,
        peer: Some(&peer),
    };
    assert!(!sim.eng.fits_from(&a, &AdmitCtx::default()));
    assert_eq!(asks(&mut sim), 0, "a peer plan's gate asked");
    let local = Admit { peer: None, ..a };
    assert!(!sim.eng.fits_from(&local, &AdmitCtx::default()));
    assert!(asks(&mut sim) > 0, "the local plan's gate did not ask");
}

/// The three plans the workload compacts on: a window leaf fed by a full
/// leaf, a full leaf fed by another, and a full leaf fed by a window leaf.
fn plans() -> [(TestSpec, u64); 3] {
    [(spec(), 24), (two_full(), 48), (window_donor(), 48)]
}

/// The request a moved page belongs to, whichever side of the move holds it.
fn holder_of(sim: &Sim, leaf: LeafId, src: LittleId, dst: LittleId) -> Option<ReqId> {
    holders(&sim.eng, leaf, src)
        .into_iter()
        .chain(holders(&sim.eng, leaf, dst))
        .next()
}

/// DP>1: another replica probes this one for a moved page's prefix in the
/// step that queued the move, and its step's ops (its peer copies) reach the
/// device before this replica's: the copy reads this replica's memory as it
/// is then. It must be offered a page that already holds the bytes, never
/// the destination of a copy that has not run.
#[test]
fn a_peer_replica_is_never_offered_a_destination_before_its_copy() {
    let mut probed = 0;
    for seed in 1..=6 {
        let (ts, huge) = (spec(), 24);
        let cfg = EngineConfig {
            record_events: true,
            ..EngineConfig::default()
        };
        let mut b = Sim::with_engine(ts.engine_with(huge, cfg));
        let mut next = 1_000_000;
        on_moves(&ts, huge, seed, &mut |a| {
            let Some((leaf, src, dst)) = last_move(a) else {
                return false;
            };
            let Some(owner) = holder_of(a, leaf, src, dst) else {
                return false;
            };
            let tokens = a.reqs[&owner].tokens.clone();
            let page = a.eng.plan().page_size as usize;
            let cap = u32::try_from((tokens.len() - 1) / page).expect("fits");
            let keys = b.eng.chain_keys(&tokens, &[], cap);
            // `b` is replica 0, `a` replica 1.
            let peer = probe_peers(&[&b.eng, &a.eng], 0, &keys);
            if peer.is_empty() {
                return false;
            }
            next += 1;
            let through = u32::try_from(tokens.len()).expect("fits");
            let Ok(adm) = b.admit_peer(ReqId(next), &tokens, &[], through, Some(&peer)) else {
                return false;
            };
            for c in &adm.peer_copies {
                a.eng.pin_peer_read(c.leaf, c.src.id);
            }
            b.sync();
            let ops = std::mem::take(&mut b.deferred);
            let theirs = a.mem.clone();
            b.mem.apply_with(&ops, &|_, l, id| theirs.tag(l, id));
            let dsts: Vec<_> = ops
                .iter()
                .filter_map(|o| match *o {
                    Op::PeerCopy { leaf, dst, .. } => Some((leaf, dst)),
                    _ => None,
                })
                .collect();
            b.eng.claim_peer_copies(&dsts);
            b.eng.peer_copies_done(&dsts);
            for c in &adm.peer_copies {
                a.eng.release_peer_read(c.leaf, c.src.id);
            }
            b.check().unwrap_or_else(|v| {
                panic!("seed {seed}: a peer copied a page before its bytes: {v}")
            });
            probed += usize::from(!adm.peer_copies.is_empty());
            !adm.peer_copies.is_empty()
        });
    }
    assert!(probed > 0, "no peer ever copied a moved page's prefix");
}

/// A tier attaches, every holder of a moved page lets go, and the step stages
/// saves of everything cached and unsaved before its queued ops run: a save's
/// transfer reads its page off the compute stream, so the page must already
/// hold its bytes.
#[test]
fn a_tier_save_never_reads_a_destination_before_its_copy() {
    let mut probed = 0;
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            on_moves(&ts, huge, seed, &mut |a| {
                let Some((leaf, src, dst)) = last_move(a) else {
                    return false;
                };
                for owner in holders(&a.eng, leaf, src)
                    .into_iter()
                    .chain(holders(&a.eng, leaf, dst))
                {
                    if let Some(lease) = a.eng.release(owner, Release::Finish) {
                        a.eng.drop_lease(lease);
                    }
                    a.reqs.remove(&owner);
                }
                a.eng.set_tier(true, true);
                a.eng.stage_eviction_saves(usize::MAX);
                for save in a.eng.take_saves() {
                    let tag = a.mem.tag(save.leaf, save.src);
                    assert_eq!(
                        tag,
                        Tag::Page(save.key),
                        "seed {seed}: a save of {:?}/{:?} reads it before the copy filling it ran",
                        save.leaf,
                        save.src
                    );
                    probed += 1;
                }
                true
            });
        }
    }
    assert!(probed > 0, "no save was ever staged");
}

/// A refused import types the huge page a move empties and lands its pages
/// there off the compute stream, before the copy out of it has run: anything
/// that can take a moved page's source before its copy executed overwrites
/// the bytes the copy reads. The source must stay held until then.
#[test]
fn an_import_never_lands_over_a_source_before_its_copy() {
    let mut probed = 0;
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            on_moves(&ts, huge, seed, &mut |a| {
                let Some((leaf, src, _)) = last_move(a) else {
                    return false;
                };
                if a.eng.pool.meta(leaf, src).state == PageState::Pristine {
                    // What a landing does: take the free page, write it.
                    a.eng.pool.take(leaf, src);
                    a.mem.write(leaf, src, Tag::Partial);
                    a.eng.release_page(leaf, src);
                }
                a.check().unwrap_or_else(|v| {
                    panic!("seed {seed}: a landing overwrote a move's source: {v}")
                });
                assert_ne!(a.eng.pool.meta(leaf, src).state, PageState::Pristine);
                probed += 1;
                true
            });
        }
    }
    assert!(
        probed > 0,
        "the workload never compacted, so it tests nothing"
    );
}

/// The huge page a move empties stays active, so no leaf can type it, until
/// its copies have executed and every reader of its pages has retired; then
/// it becomes evictable (or regains pages the leaf put there meanwhile).
#[test]
fn a_drained_huge_page_becomes_evictable_only_after_its_copies_land() {
    let mut drained = std::collections::BTreeSet::new();
    let mut evictable = 0;
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            run_spec_with(&ts, huge, 2, seed, &mut |a| {
                for op in &a.eng.compactor.copies {
                    let Op::Copy { leaf, src, .. } = *op else {
                        continue;
                    };
                    let h = a.eng.pool.locate(leaf, src).0;
                    assert!(
                        a.eng.pool.huge[h as usize].leaf == Some(leaf)
                            && !a.eng.pool.is_evictable(h),
                        "seed {seed}: huge page {h} is free to retype before its copies ran",
                    );
                    drained.insert((seed, h));
                }
                evictable += a
                    .eng
                    .compactor
                    .drains
                    .iter()
                    .filter(|d| a.eng.pool.is_evictable(d.h))
                    .count();
                false
            });
        }
    }
    assert!(!drained.is_empty(), "the workload never compacted");
    assert_eq!(
        evictable, 0,
        "a huge page with moves in flight became evictable"
    );
}

/// A drain runs to the end: every switched source frees once its readers
/// retire, and the huge page it emptied ends up holding nothing of the leaf.
#[test]
fn switched_sources_release_and_drained_huge_pages_empty() {
    let (mut switched, mut released, mut drains, mut emptied) = (0, 0, 0, 0);
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            let mut last = None;
            run_spec_with(&ts, huge, 2, seed, &mut |a| {
                last = Some(a.eng.stats().clone());
                false
            });
            let s = last.expect("the workload ran a step");
            switched += s.compaction_switched_small_blocks;
            released += s.compaction_released_small_blocks;
            drains += s.compaction_moved_huge_blocks;
            emptied += s.compaction_emptied_huge_blocks;
            assert!(
                s.compaction_released_small_blocks <= s.compaction_switched_small_blocks,
                "seed {seed}: more sources released than switched"
            );
        }
    }
    assert!(switched > 0, "the workload never switched a move");
    assert!(released > 0, "no switched source was ever released");
    assert!(emptied > 0, "no drained huge page ever emptied");
    assert!(emptied <= drains, "more huge pages emptied than drained");
}

/// Overlap: the step's copies ride forward G, and forward H (stamped after
/// them, before the switch) is still in flight when G retires. Nothing sees
/// the destination before G retires; the holders switch when it does; the
/// source stays pinned, and its huge page active, until H retires too.
#[test]
fn moves_switch_after_their_forward_and_release_after_older_readers() {
    let mut probed = 0;
    for seed in 1..=6 {
        on_moves(&spec(), 24, seed, &mut |a| {
            let Some((leaf, src, dst)) = last_move(a) else {
                return false;
            };
            let Some(owner) = holders(&a.eng, leaf, src).into_iter().next() else {
                return false;
            };
            let pinned = |a: &Sim, id, bit| a.eng.pool.meta(leaf, id).tier.contains(bit);
            let g = a.next_forward();
            let ops = a.eng.take_ops_carried_by(g);
            a.mem.apply(&ops);
            assert!(
                pinned(a, dst, TierBits::MOVE_PENDING) && a.eng.pool.meta(leaf, dst).node.is_none()
            );
            assert!(
                holders(&a.eng, leaf, dst).is_empty(),
                "seed {seed}: a holder sees the destination early"
            );
            let start = a.reqs[&owner].stamped;
            if a.forward_to(owner, start + 1).is_err() || a.forward_to(owner, start + 2).is_err() {
                return false;
            }
            a.eng.service_compaction();
            assert!(
                pinned(a, dst, TierBits::MOVE_PENDING),
                "seed {seed}: switched before G retired"
            );
            assert!(a.retire(owner), "G retires");
            assert!(
                !pinned(a, dst, TierBits::MOVE_PENDING) && holders(&a.eng, leaf, src).is_empty(),
                "seed {seed}: the holders did not switch once G retired"
            );
            assert!(
                pinned(a, src, TierBits::MOVE_SOURCE),
                "seed {seed}: the source was released while H may still read it"
            );
            let h = a.eng.pool.locate(leaf, src).0;
            assert!(!a.eng.pool.is_evictable(h));
            assert!(a.retire(owner), "H retires");
            assert!(
                !pinned(a, src, TierBits::MOVE_SOURCE),
                "seed {seed}: the source outlived its readers"
            );
            a.check().unwrap_or_else(|v| panic!("seed {seed}: {v}"));
            probed += 1;
            true
        });
    }
    assert!(
        probed > 0,
        "the workload never compacted, so it tests nothing"
    );
}

/// A peer replica's copy reads the moved page when the step's copy lands: the
/// holders switch only once that read's pin ends, and the bytes are intact.
#[test]
fn a_source_a_peer_still_reads_switches_after_the_read() {
    let mut probed = 0;
    for seed in 1..=6 {
        on_moves(&spec(), 24, seed, &mut |a| {
            let Some((leaf, src, dst)) = last_move(a) else {
                return false;
            };
            a.eng.pin_peer_read(leaf, src);
            a.sync();
            a.eng.service_compaction();
            assert!(
                a.eng
                    .pool
                    .meta(leaf, dst)
                    .tier
                    .contains(TierBits::MOVE_PENDING),
                "seed {seed}: switched while a peer reads the source"
            );
            a.eng.release_peer_read(leaf, src);
            a.eng.service_compaction();
            assert!(
                !a.eng
                    .pool
                    .meta(leaf, dst)
                    .tier
                    .contains(TierBits::MOVE_PENDING)
            );
            a.check().unwrap_or_else(|v| panic!("seed {seed}: {v}"));
            probed += 1;
            true
        });
    }
    assert!(
        probed > 0,
        "the workload never compacted, so it tests nothing"
    );
}

/// Host cost: a search that found nothing movable does not run again on the
/// next refused step while nothing it depends on changed; a pin ending lets
/// it run again.
#[test]
fn a_search_that_found_nothing_waits_for_the_pool_to_change() {
    let cfg = EngineConfig {
        record_events: true,
        max_huge_blocks_compacted_per_step: 2,
        ..EngineConfig::default()
    };
    let mut sim = Sim::with_engine(spec().engine_with(8, cfg));
    // Saves stay in flight: every published page is pinned, so nothing moves.
    sim.attach_tier();
    let zeros = Demand::zeros(sim.eng.plan().leaves.len());
    let mut id = 1;
    let refuse = |sim: &mut Sim, id: u64| {
        let t = gen_tokens(id, 48);
        assert_eq!(
            sim.admit(ReqId(id), &t, &[], 48).err(),
            Some(Refusal::NoRoom)
        );
        sim.eng.begin_step(&zeros);
        sim.eng.end_step();
        (
            sim.eng.stats().compaction_scans,
            sim.eng.stats().compaction_scans_with_no_candidates,
        )
    };
    loop {
        let t = gen_tokens(id, 48);
        match sim.admit(ReqId(id), &t, &[], 48) {
            Ok(_) => sim.prefill(ReqId(id), 48).expect("within its admission"),
            Err(_) => break,
        }
        id += 1;
        assert!(id < 16, "the pool never filled");
    }
    assert_eq!(refuse(&mut sim, id), (1, 1), "the first refusal searches");
    for _ in 0..5 {
        assert_eq!(
            refuse(&mut sim, id),
            (1, 1),
            "a refusal over an unchanged pool searched again"
        );
    }
    sim.finish_saves(true);
    let (scans, _) = refuse(&mut sim, id);
    assert_eq!(scans, 2, "the pins ended, so the next refusal searches");
    sim.check().expect("invariants");
}

/// A prefix-cache reset drops every page only the cache holds. A move's
/// source whose holders all let go is held by the move's pin alone: the
/// reset must not leave it, nor the copy its entry switches to, offering the
/// old bytes to the next request.
#[test]
fn a_reset_drops_a_moved_page_only_its_move_holds() {
    let mut probed = 0;
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            on_moves(&ts, huge, seed, &mut |a| {
                let Some((leaf, src, dst)) = last_move(a) else {
                    return false;
                };
                for owner in holders(&a.eng, leaf, src) {
                    a.release(owner, Release::Finish);
                }
                a.drop_all_leases();
                if a.eng.pool.meta(leaf, src).refcnt != 1 {
                    // A lease or another pin still holds it: not only cache.
                    return false;
                }
                a.reset();
                for _ in 0..3 {
                    a.eng.service_compaction();
                }
                let offered: Vec<_> = a
                    .eng
                    .chain()
                    .iter()
                    .filter(|(_, n)| {
                        n.local()
                            .iter()
                            .any(|&(l, id)| l == leaf && (id == src || id == dst))
                    })
                    .map(|(idx, _)| idx)
                    .collect();
                assert!(
                    offered.is_empty(),
                    "seed {seed}: the reset left {offered:?} offering a moved page's old bytes"
                );
                a.check().unwrap_or_else(|v| panic!("seed {seed}: {v}"));
                probed += 1;
                true
            });
        }
    }
    assert!(probed > 0, "no moved page was ever held by its move alone");
}

/// Host cost: a drain reads each cached page at most once while it looks for
/// destinations to evict, not once per page it moves: the huge pages it
/// avoids (its own and the other draining ones) hold the leaf's oldest cache,
/// so a search per move that restarts at the head of the cache rereads them
/// all for every move, O(moves x their cached pages).
#[test]
fn a_drain_reads_each_cached_page_once_for_its_destinations() {
    use super::compact::DEST_READS;
    DEST_READS.with(|r| r.set((0, 0)));
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            run_spec(&ts, huge, 2, seed);
        }
    }
    let (reads, again) = DEST_READS.with(std::cell::Cell::get);
    assert!(reads > 0, "no drain ever evicted a destination");
    assert_eq!(
        again, 0,
        "{again} of {reads} cached-page reads reread a page"
    );
}

/// Host cost: a switch finds a moved page's holders by reading every seated
/// request's slot at the page's index. A page no request holds any more (its
/// holders finished while the copy ran) reads none, and a scan stops at the
/// last holder its reference count promises.
#[test]
fn a_switch_reads_no_slot_once_nothing_holds_the_page() {
    use super::compact::SWITCH_READS;
    SWITCH_READS.with(|s| s.borrow_mut().clear());
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            run_spec(&ts, huge, 2, seed);
        }
    }
    let attempts = SWITCH_READS.with(|s| s.borrow().clone());
    let unheld: Vec<usize> = attempts
        .iter()
        .filter(|(held, _)| !held)
        .map(|(_, reads)| *reads)
        .collect();
    assert!(!unheld.is_empty(), "no switch ever found its page unheld");
    assert!(
        unheld.iter().all(|r| *r == 0),
        "switches of unheld pages read {} slots",
        unheld.iter().sum::<usize>()
    );
}

/// Boot warmup stamps its claims with forwards numbered from
/// [`WARMUP_FORWARD_BASE`] and releases them without a retire. Those forwards
/// are not readers a move's source must outlive: once the served forwards
/// that may read it retire, the source frees and its huge page can park.
#[test]
fn a_boot_warmup_never_pins_a_moved_source() {
    let mut moved = 0;
    for seed in 1..=6 {
        for (ts, huge) in plans() {
            let cfg = EngineConfig {
                record_events: true,
                max_huge_blocks_compacted_per_step: 2,
                ..EngineConfig::default()
            };
            let mut sim = Sim::with_engine(ts.engine_with(huge, cfg));
            // A warmup claim: stamped, its forward run, released uncommitted.
            let warm = ReqId(u64::MAX / 2);
            let tokens = gen_tokens(seed, 96);
            let warm_admit = Admit {
                id: warm,
                tokens: &tokens,
                media: &[],
                through: 96,
                presence: None,
                peer: None,
            };
            sim.eng
                .try_admit(&warm_admit, AdmitCtx::default())
                .expect("a warmup claim on an empty pool");
            sim.eng.grow(warm, 96, 0).expect("within its admission");
            sim.eng.stamp(&Stamp {
                id: warm,
                forward: WARMUP_FORWARD_BASE,
                start_tokens: 0,
                end_tokens: 96,
                phase: Phase::Prefill,
                speculative: false,
            });
            if let Some(lease) = sim.eng.release(warm, Release::Cancel) {
                sim.eng.drop_lease(lease);
            }
            sim.sync();
            run_sim(&mut sim, seed, &mut |_| false);
            moved += sim.eng.stats().compaction_moved_small_blocks;
            let seated: Vec<ReqId> = sim.reqs.keys().copied().collect();
            for id in seated {
                sim.release(id, Release::Finish);
            }
            sim.drop_all_leases();
            sim.eng.service_compaction();
            assert_eq!(
                sim.eng.compactions_in_flight(),
                0,
                "seed {seed}: a drain still waits for a warmup forward to retire"
            );
            sim.check().unwrap_or_else(|v| panic!("seed {seed}: {v}"));
        }
    }
    assert!(
        moved > 0,
        "the workload never compacted, so it tests nothing"
    );
}
