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
//! Cross-replica peer copies on the side stream (`PeerSim::with_side_stream`):
//! an admission's copies leave the step's ops, and the request waits
//! `Loading`, its pages private and pinned, until their fence completes; then
//! it lands (its pages publish) and the pins end.
#![allow(clippy::too_many_lines)]

use super::{
    Engine, Op, check_invariants,
    ops::CopyDir,
    probe_peers,
    request::{Release, ReqState},
    spec::LeafId,
    testing::{PeerSim, Tag, TestSpec},
    tests_engine::{PAGE, prompt, r, run_and_finish},
    tests_peer::spec2,
    tier::{Event, TierBits},
};

const KV: LeafId = LeafId(0);
const PAD: LeafId = LeafId(1);

fn two() -> PeerSim {
    PeerSim::new(&spec2(), 30, 2).with_side_stream()
}

/// Replica `at` computes and finishes `t`.
fn seed(ps: &mut PeerSim, at: usize, t: &[u32]) {
    run_and_finish(&mut ps.sims[at], r(100 + at as u64), t, 48);
}

fn peer_ops(ops: &[Op]) -> usize {
    ops.iter()
        .filter(|o| matches!(o, Op::PeerCopy { .. }))
        .count()
}

fn landed(ps: &PeerSim, at: usize) -> Vec<u64> {
    ps.sims[at]
        .events
        .iter()
        .filter_map(|e| match e {
            Event::LoadLanded { req } => Some(req.0),
            Event::LoadFailed { .. } => None,
        })
        .collect()
}

#[test]
fn a_side_copy_holds_its_request_out_of_the_step_and_lands_when_handed_out() {
    let mut ps = two();
    ps.hold = true;
    let t = prompt(1, 5, 3);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert!(a.peer_loading, "the copies run on the side stream");
    assert!(a.load.is_none());
    assert_eq!(a.cached_tokens, 80);
    assert_eq!(a.peer_copies.len(), 10);
    ps.sims[0].sync();
    assert_eq!(
        peer_ops(&ps.sims[0].ops_seen) + peer_ops(&ps.sims[0].deferred),
        0,
        "no copy rides the step's ops"
    );
    let req = ps.sims[0].eng.request(r(1)).unwrap();
    assert_eq!(req.state, ReqState::Loading);
    assert!(
        ps.sims[0].eng.grow(r(1), 81, 80).is_err(),
        "not schedulable yet"
    );
    // Unpublished until the copies land: a second admission here copies too.
    let b = ps.admit(0, r(2), &t, &[], 48).unwrap();
    assert_eq!(b.peer_copies.len(), 10);
    check_invariants(&ps.sims[0].eng).unwrap();

    ps.apply_step(0);
    assert_eq!(
        ps.sims[0].side_seen.len(),
        20,
        "both loads' copies go out once"
    );
    // Handed out but not executed: still loading, private and pinned.
    assert!(landed(&ps, 0).is_empty());
    assert_eq!(
        ps.sims[0].eng.request(r(1)).unwrap().state,
        ReqState::Loading
    );
    let dst = a.peer_copies[0].dst;
    let meta = ps.sims[0].eng.pool().meta(a.peer_copies[0].leaf, dst);
    assert!(meta.node.is_none() && meta.tier.contains(TierBits::PEER_PENDING));
    check_invariants(&ps.sims[0].eng).unwrap();
    // Nothing more goes out on a later step.
    ps.apply_step(0);
    assert_eq!(ps.sims[0].side_seen.len(), 20);

    ps.complete_fences();
    assert_eq!(landed(&ps, 0), vec![1, 2]);
    for key in ps.sims[0].eng.chain_keys(&t, &[], 5) {
        let chain = ps.sims[0].eng.chain();
        let node = chain.lookup(key).expect("landed peer prefix");
        assert_eq!(chain.node(node).placement_key, 1);
    }
    assert_eq!(
        ps.sims[0].eng.request(r(1)).unwrap().state,
        ReqState::Active
    );
    assert!(
        !ps.sims[0]
            .eng
            .pool()
            .meta(a.peer_copies[0].leaf, dst)
            .tier
            .contains(TierBits::PEER_PENDING),
        "the pins end with the fence"
    );
    // Published: a third request hits them with nothing to copy.
    let c = ps.admit(0, r(3), &t, &[], 48).unwrap();
    assert!(c.peer_copies.is_empty() && !c.peer_loading);
    assert_eq!(c.cached_tokens, 80);
    ps.check()
        .expect("the copied pages hold their keys' content");
    ps.sims[0].forward_to(r(1), 81).unwrap();
    ps.check().unwrap();
}

#[test]
fn a_request_released_before_its_copies_go_out_leaks_nothing() {
    let mut ps = two();
    ps.hold = true;
    let t = prompt(2, 5, 3);
    seed(&mut ps, 1, &t);
    ps.admit(0, r(37), &t, &[], 48).unwrap();
    ps.sims[0].release(r(37), Release::Cancel);
    ps.sims[0].drop_all_leases();
    check_invariants(&ps.sims[0].eng).unwrap();
    assert_eq!(ps.sims[0].eng.peer_loads_in_flight(), 1);
    // The orphaned copies still go out and stay pinned until the fence; then
    // their pages publish for the next request.
    ps.apply_step(0);
    assert_eq!(ps.sims[0].reset(), 0, "pending pages are pinned");
    ps.complete_fences();
    assert_eq!(ps.sims[0].eng.peer_loads_in_flight(), 0);
    assert!(landed(&ps, 0).is_empty(), "no request to land");
    for key in ps.sims[0].eng.chain_keys(&t, &[], 5) {
        let chain = ps.sims[0].eng.chain();
        let node = chain.lookup(key).expect("orphaned peer prefix");
        assert_eq!(chain.node(node).placement_key, 37);
    }
    let b = ps.admit(0, r(2), &t, &[], 48).unwrap();
    assert!(b.peer_copies.is_empty());
    assert_eq!(b.cached_tokens, 80);
    ps.sims[0].release(r(2), Release::Cancel);
    ps.sims[0].drop_all_leases();
    assert_eq!(ps.sims[0].reset(), 10, "executed copies are ordinary cache");
    // The sources' read pins ended with the fence.
    assert_eq!(ps.sims[1].eng.reset_prefix_cache(), 10);
    ps.check().unwrap();
}

#[test]
fn a_preempted_request_readmitted_before_its_copies_go_out_keeps_one_load_each() {
    let mut ps = two();
    ps.hold = true;
    let t = prompt(3, 5, 3);
    seed(&mut ps, 1, &t);
    ps.admit(0, r(1), &t, &[], 48).unwrap();
    ps.sims[0].preempt(r(1)).unwrap();
    // The same id comes back while the first load is still queued.
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert!(a.peer_loading);
    assert_eq!(ps.sims[0].eng.peer_loads_in_flight(), 2);
    check_invariants(&ps.sims[0].eng).unwrap();
    ps.apply_step(0);
    ps.complete_fences();
    assert_eq!(
        landed(&ps, 0),
        vec![1],
        "only the live load lands its request"
    );
    assert_eq!(
        ps.sims[0].eng.request(r(1)).unwrap().state,
        ReqState::Active
    );
    ps.sims[0].release(r(1), Release::Cancel);
    ps.sims[0].drop_all_leases();
    assert_eq!(
        ps.sims[0].reset(),
        10,
        "one copy of each page is cached, the duplicate freed"
    );
    ps.check().unwrap();
}

#[test]
fn an_admission_that_also_loads_from_the_tier_copies_inline() {
    let mut ps = two();
    let t = prompt(4, 5, 3);
    ps.sims[0].attach_tier();
    seed(&mut ps, 1, &t[..=3 * PAGE]);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 5);
    for leaf in [KV, PAD] {
        for k in &keys {
            ps.sims[0].tier.store.insert((leaf, *k), Tag::Page(*k));
        }
    }
    let a = ps.admit(0, r(1), &t, &[], 48).unwrap();
    assert!(a.load.is_some(), "pages 3 and 4 come from the tier");
    assert!(!a.peer_loading, "the tier landing keeps its own rules");
    assert_eq!(a.peer_copies.len(), 6);
    ps.apply_step(0);
    assert_eq!(peer_ops(&ps.sims[0].ops_seen), 6, "inline copies");
    assert!(ps.sims[0].side_seen.is_empty());
    ps.sims[0].finish_loads(true);
    ps.check().unwrap();
}

#[test]
fn an_import_copies_inline() {
    let mut ps = two();
    let t = prompt(5, 5, 3);
    seed(&mut ps, 1, &t);
    let a = ps.admit_import(0, r(1), &t, 80, true).unwrap();
    assert!(!a.peer_loading);
    assert!(!a.peer_copies.is_empty());
    ps.apply_step(0);
    assert!(peer_ops(&ps.sims[0].ops_seen) > 0);
    assert!(ps.sims[0].side_seen.is_empty());
    ps.check().unwrap();
}

#[test]
fn a_recurrent_restore_runs_after_the_side_copy_lands() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let state = LeafId(2);
    let mut ps = PeerSim::new(&ts, 40, 2).with_side_stream();
    let t = prompt(6, 8, 5);
    seed(&mut ps, 1, &t);
    let a = ps.admit(0, r(2), &t, &[], 133).unwrap();
    assert!(a.peer_loading);
    ps.sims[0].sync();
    assert!(
        !ps.sims[0].ops_seen.iter().any(|o| matches!(
            o,
            Op::Copy {
                dir: CopyDir::IntoLive,
                ..
            }
        )),
        "no restore before the rung is copied"
    );
    ps.apply_step(0);
    let keys = ps.sims[0].eng.chain_keys(&t, &[], 8);
    let rec = &ps.sims[0].eng.request(r(2)).unwrap().rec[0];
    assert_eq!(
        ps.sims[0].mem.tag(state, rec.live[1]),
        Tag::State {
            tokens: 128,
            key: keys[7]
        }
    );
    ps.check().unwrap();
}

#[test]
fn a_third_replica_never_sources_a_side_copy_before_its_fence() {
    let mut ps = PeerSim::new(&spec2(), 30, 3).with_side_stream();
    ps.hold = true;
    let t = prompt(7, 5, 3);
    seed(&mut ps, 1, &t);
    ps.admit(0, r(1), &t, &[], 48).unwrap();
    ps.apply_step(0);
    let keys = ps.sims[2].eng.chain_keys(&t, &[], 5);
    let engines: Vec<&Engine> = ps.sims.iter().map(|s| &s.eng).collect();
    let p = probe_peers(&engines, 2, &keys);
    assert!(
        (0..5).all(|i| p.get(KV, i).unwrap().replica == 1),
        "replica 0's pages stay private until their fence"
    );
    ps.complete_fences();
    ps.check().unwrap();
}
