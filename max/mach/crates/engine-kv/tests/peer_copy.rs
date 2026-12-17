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
//! Cross-DP-replica prefix copies through `UnifiedKvCache` over a `FakeBridge`:
//! the fence that ends a copy's pins and
//! what the copy does on the device.
#![allow(
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::redundant_closure_for_method_calls,
    clippy::too_many_lines
)]

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

use engine_core::{
    BatchRow, BatchView, CommitPhase, KvAdmit, KvOp, KvRelease, RequestId, StepPhase,
    test_util::FakeBridge,
};
use engine_kv::{
    TierBackend, TierCompletion, UnifiedKvCache,
    manager::{peer_copy_active, peer_copy_off_reason},
    pool::{
        LeafId as PoolLeaf, LoadPlan, SaveItem, TierPresence, TierQuery,
        testing::{TestSpec, family_prompt},
    },
};

const PAGE: usize = 16;

fn spec() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_batch(4)
        .max_seq_len(128)
}

fn dp2() -> (UnifiedKvCache, FakeBridge) {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 2;
    let kv = UnifiedKvCache::for_test(s, ts.pool_bytes(30));
    let mut rt = FakeBridge::new();
    kv.allocate(&mut rt).expect("the fake arena allocates");
    (kv, rt)
}

fn prompt(family: u64, pages: usize, extra: usize) -> Vec<u32> {
    family_prompt(family, usize::MAX / 2, 0, pages * PAGE + extra)
}

fn admit(tokens: &[u32], id: u64, replica: u32) -> KvAdmit<'_> {
    KvAdmit {
        id: RequestId(id),
        tokens,
        media: &[],
        through: 48,
        replica,
        tier: None,
        hint: None,
    }
}

/// `UnifiedKvCache::try_admit` of `a` with its first chunk ending at `a.through`.
fn try_admit(
    kv: &UnifiedKvCache,
    a: &KvAdmit<'_>,
    reserves: &[engine_core::KvDemand],
    source_reserves: &[Vec<engine_core::KvDemand>],
) -> Result<engine_core::Admitted, engine_core::KvRefusal> {
    let ctx = engine_core::KvAdmitCtx {
        reserves,
        source_reserves,
        ..Default::default()
    };
    kv.try_admit(a, &ctx).map(|(admitted, _)| admitted)
}

fn step_of(kv: &UnifiedKvCache, id: u64, replica: u32, forward: u64, query_len: u32) -> Vec<KvOp> {
    let _ = kv.build_step_for(
        replica,
        &BatchView {
            forward,
            rows: &[BatchRow {
                id: RequestId(id),
                cache_len: 0,
                query_len,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    kv.take_pending_ops(replica)
}

/// Replica 1 computes `t` as request `id` (its step is `forward`) and
/// finishes: its full pages stay cached there.
fn seed_replica_1(kv: &UnifiedKvCache, t: &[u32], id: u64, forward: u64) {
    let len = t.len() as u32;
    kv.admit(&admit(t, id, 1)).expect("admit");
    kv.grow(RequestId(id), len, 0).expect("grow");
    let _ = step_of(kv, id, 1, forward, len);
    kv.commit(RequestId(id), t, len, CommitPhase::Retired { forward });
    drop(kv.release(RequestId(id), KvRelease::Finish));
}

/// Replica 0 admits `t`: the pages replica 1 holds become peer copies, and
/// the sources are pinned. Returns the admission.
fn adopt_on_replica_0(kv: &UnifiedKvCache, t: &[u32]) -> engine_core::Admitted {
    kv.admit(&admit(t, 2, 0)).expect("admit")
}

#[test]
fn peer_copies_cross_devices_and_their_pins_hold_until_the_fence_completes() {
    let (kv, mut rt) = dp2();
    rt.hold_fences(true);
    let t = prompt(1, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    let ops = step_of(&kv, 2, 0, 2, 3);
    let copies: Vec<_> = ops
        .iter()
        .filter(|o| matches!(o, KvOp::PeerCopy { .. }))
        .collect();
    assert_eq!(copies.len(), 6, "three pages of two leaves");
    assert!(
        copies
            .iter()
            .all(|o| matches!(o, KvOp::PeerCopy { src_replica: 1, .. }))
    );
    kv.apply_ops(&mut rt, 0, &ops);
    // One copy per page, from replica 1's arena (device 1) into replica 0's
    // (device 0): two tensors.
    let calls = rt.copy_tensor_range_calls();
    assert_eq!(calls.len(), 6);
    assert!(calls.iter().all(|c| c.src_id != c.dst_id));
    assert_eq!(
        rt.fence_devices(),
        vec![0],
        "one fence per device of the replica"
    );
    // The copies are enqueued, not executed: every pin holds.
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 6));
    drop(kv.poll());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 6));
    // The source page cannot be evicted while a reader pin holds it.
    let freed = kv.with_engine(1, |e| e.reset_prefix_cache());
    assert_eq!(freed, 0, "all six source pages are read-pinned");
    // The fence completes (the device runs the copies): the pins end.
    rt.complete_fences();
    drop(kv.poll());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 6);
    assert!(kv.export(RequestId(2), &t).is_some());
}

#[test]
fn a_page_awaiting_its_copy_is_not_exported() {
    let (kv, mut rt) = dp2();
    rt.hold_fences(true);
    let t = prompt(21, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    kv.apply_ops(&mut rt, 0, &step_of(&kv, 2, 0, 2, 3));
    kv.grow(RequestId(2), t.len() as u32, 48).expect("grow");
    let len = t.len() as u32;
    kv.commit(RequestId(2), &t, len, CommitPhase::Retired { forward: 2 });
    assert!(
        kv.export(RequestId(2), &t).is_none(),
        "the copy has not executed: its bytes are not there yet"
    );
    rt.complete_fences();
    assert!(kv.export(RequestId(2), &t).is_some());
}

#[test]
fn applying_one_steps_ops_twice_enqueues_fences_and_releases_each_copy_once() {
    // An overlap launch that falls back to a synchronous one applies the same
    // step's ops twice.
    let (kv, mut rt) = dp2();
    rt.hold_fences(true);
    let t = prompt(7, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    let ops = step_of(&kv, 2, 0, 2, 3);
    kv.apply_ops(&mut rt, 0, &ops);
    kv.apply_ops(&mut rt, 0, &ops);
    assert_eq!(rt.copy_tensor_range_calls().len(), 6, "each copy once");
    assert_eq!(rt.fence_devices(), vec![0], "one fence");
    assert_eq!(kv.stats().cross_replica_pages_copied, 6, "counted once");
    rt.complete_fences();
    drop(kv.poll());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 6);
}

#[test]
fn a_forward_retired_without_a_device_runtime_settles_and_counts_its_peer_copies() {
    // No device runtime applies the step's ops: the forward retires with its
    // peer copies still pending, and the retire drops them.
    let (kv, _rt) = dp2();
    let t = prompt(9, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    let len = t.len() as u32;
    let _ = kv.build_step_for(
        0,
        &BatchView {
            forward: 2,
            rows: &[BatchRow {
                id: RequestId(2),
                cache_len: 0,
                query_len: 3,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 6));
    kv.grow(RequestId(2), len, 48).expect("grow");
    kv.commit(RequestId(2), &t, len, CommitPhase::Retired { forward: 2 });
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(kv.peer_copies_unsettled(), 0);
    assert_eq!(kv.stats().cross_replica_pages_copied, 6, "counted as run");
    assert!(kv.stats().cross_replica_bytes_copied > 0);
    assert_eq!(
        kv.with_engine(1, |e| e.reset_prefix_cache()),
        6,
        "no source page is still read-pinned"
    );
}

fn dp3() -> (UnifiedKvCache, FakeBridge) {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 3;
    let kv = UnifiedKvCache::for_test(s, ts.pool_bytes(30));
    let mut rt = FakeBridge::new();
    kv.allocate(&mut rt).expect("the fake arena allocates");
    (kv, rt)
}

#[test]
fn a_double_apply_never_drops_another_readers_pin_on_a_shared_source() {
    // Two replicas read one source page (DP3): the first one's double apply
    // must release only its own pin.
    let (kv, mut rt) = dp3();
    rt.hold_fences(true);
    let t = prompt(8, 3, 5);
    // Replica 2 holds the prefix.
    kv.admit(&admit(&t, 1, 2)).expect("admit");
    kv.grow(RequestId(1), t.len() as u32, 0).expect("grow");
    let _ = step_of(&kv, 1, 2, 1, t.len() as u32);
    kv.commit(
        RequestId(1),
        &t,
        t.len() as u32,
        CommitPhase::Retired { forward: 1 },
    );
    drop(kv.release(RequestId(1), KvRelease::Finish));
    // Replicas 0 and 1 both copy from it.
    kv.admit(&admit(&t, 2, 0)).expect("admit");
    kv.admit(&admit(&t, 3, 1)).expect("admit");
    let ops0 = step_of(&kv, 2, 0, 2, 3);
    let ops1 = step_of(&kv, 3, 1, 3, 3);
    for ops in [&ops0, &ops1] {
        assert!(
            ops.iter()
                .any(|o| matches!(o, KvOp::PeerCopy { src_replica: 2, .. }))
        );
    }
    kv.apply_ops(&mut rt, 0, &ops0);
    kv.apply_ops(&mut rt, 0, &ops0);
    rt.complete_fences();
    drop(kv.poll());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(
        kv.with_engine(2, |e| e.reset_prefix_cache()),
        0,
        "replica 1's copy has not run: its pin on the source holds"
    );
    kv.apply_ops(&mut rt, 1, &ops1);
    kv.apply_ops(&mut rt, 1, &ops1);
    drop(kv.poll());
    kv.with_engine(1, |e| assert_eq!(e.peer_copies_pending(), 6));
    assert_eq!(kv.with_engine(2, |e| e.reset_prefix_cache()), 0);
    rt.complete_fences();
    drop(kv.poll());
    kv.with_engine(1, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(
        kv.with_engine(2, |e| e.reset_prefix_cache()),
        6,
        "both pins ended, each once"
    );
}

/// DP2 with two devices per replica (tensor parallelism): replica 0 owns
/// devices 0 and 1, replica 1 devices 2 and 3.
fn dp2_tp2() -> (UnifiedKvCache, FakeBridge) {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 2;
    let kv = UnifiedKvCache::for_test_devices(s, ts.pool_bytes(30), 4);
    let mut rt = FakeBridge::new();
    kv.allocate(&mut rt).expect("the fake arena allocates");
    (kv, rt)
}

#[test]
fn a_batch_settles_only_once_none_of_its_fences_is_pending() {
    // One device's fence fails while the other device's copy is still running.
    // Nothing may be released (a recycled page could be overwritten by the copy
    // still in flight) until both have settled.
    let (kv, mut rt) = dp2_tp2();
    rt.hold_fences(true);
    rt.fail_fences_on_device(Some(0));
    let t = prompt(9, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    let ops = step_of(&kv, 2, 0, 2, 3);
    kv.apply_ops(&mut rt, 0, &ops);
    assert_eq!(rt.fence_devices(), vec![0, 1], "one fence per device");
    // Device 0 reports an error, device 1 is still pending: not settled.
    assert_eq!(kv.settle_peer_fences_for_test(), 0);
    assert!(kv.peer_fences_outstanding());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 6));
    assert_eq!(
        kv.with_engine(1, |e| e.reset_prefix_cache()),
        0,
        "the source pins still hold"
    );
    // Order must not matter: the pending fence is on the other device.
    rt.fail_fences_on_device(Some(1));
    assert_eq!(kv.settle_peer_fences_for_test(), 0);
    assert!(kv.peer_fences_outstanding());
    // Device 1's copy finishes: the batch settles, as failed (the caller
    // exits the process; the pages are not released).
    rt.fail_fences_on_device(Some(0));
    rt.complete_fences();
    assert_eq!(kv.settle_peer_fences_for_test(), 1);
    assert!(!kv.peer_fences_outstanding());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 6));
}

#[test]
fn a_batch_of_done_fences_settles_across_devices() {
    let (kv, mut rt) = dp2_tp2();
    rt.hold_fences(true);
    let t = prompt(13, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    let ops = step_of(&kv, 2, 0, 2, 3);
    kv.apply_ops(&mut rt, 0, &ops);
    assert_eq!(kv.settle_peer_fences_for_test(), 0);
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 6));
    rt.complete_fences();
    assert_eq!(kv.settle_peer_fences_for_test(), 0);
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 6);
}

#[test]
fn peer_pages_never_reach_dkv_pending_or_settled() {
    // Under overlap a save reads the page on another stream: a page whose copy
    // has not executed must never be staged, and a settled peer page is held
    // by its source replica or the tier already.
    let (kv, mut rt) = dp2();
    rt.hold_fences(true);
    let t = prompt(22, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    let tier = Arc::new(FakeTier::default());
    kv.attach_tier(tier.clone());
    adopt_on_replica_0(&kv, &t);
    kv.apply_ops(&mut rt, 0, &step_of(&kv, 2, 0, 2, 3));
    kv.with_engine(0, |e| assert!(e.peer_copies_pending() > 0));
    assert_eq!(kv.with_engine(0, |e| e.stage_eviction_saves(64)), 0);
    kv.flush_saves();
    drop(kv.poll());
    assert!(
        tier.saves.lock().unwrap().is_empty(),
        "nothing while pending"
    );
    rt.complete_fences();
    drop(kv.poll());
    kv.commit(
        RequestId(2),
        &t,
        t.len() as u32,
        CommitPhase::Retired { forward: 2 },
    );
    drop(kv.release(RequestId(2), KvRelease::Finish));
    assert_eq!(kv.with_engine(0, |e| e.stage_eviction_saves(64)), 0);
    kv.flush_saves();
    drop(kv.poll());
    // Replica 1's own pages are saved once its copy pins ended; the copies on
    // replica 0 never are.
    let saves = tier.saves.lock().unwrap();
    assert!(!saves.is_empty(), "the source's pages are saveable again");
    assert!(
        saves.iter().all(|(replica, _)| *replica == 1),
        "a settled peer page is never saved"
    );
}

#[test]
fn a_source_whose_decode_reserve_would_starve_is_not_copied_from() {
    // A copy pins the source's cached pages, which the source's own running
    // rows may be counting on.
    let (kv, _rt) = dp2();
    let t = prompt(10, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    // The largest per-leaf reserve replica 1 can still satisfy: its cached
    // pages are part of that supply.
    let leaves = kv.with_engine(1, |e| e.plan().leaves.len());
    let fits = |n: u32, pins: &[(PoolLeaf, engine_kv::pool::LittleId)]| {
        kv.with_engine(1, |e| {
            let mut d = engine_kv::pool::Demand::zeros(leaves);
            for l in 0..leaves {
                d.add(PoolLeaf(l as u16), n);
            }
            e.plan_demand(&d, pins).is_some()
        })
    };
    let mut n = 1;
    while fits(n + 1, &[]) {
        n += 1;
    }
    let reserve = engine_core::KvDemand {
        pages: (0..leaves).map(|_| n).collect(),
    };
    let source = [Vec::new(), vec![reserve]];
    let a = try_admit(&kv, &admit(&t, 2, 0), &[], &source).expect("admit");
    assert_eq!(
        (a.cached_tokens, a.peer_tokens),
        (0, 0),
        "the copy would take the source's reserve: recompute instead"
    );
    kv.with_engine(1, |e| {
        assert_eq!(e.reset_prefix_cache(), 6, "no source page was pinned");
    });
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    // Seed again (the reset emptied replica 1) and let the reserve be small.
    seed_replica_1(&kv, &t, 3, 9);
    let small = engine_core::KvDemand {
        pages: (0..leaves).map(|_| 1).collect(),
    };
    let source = [Vec::new(), vec![small]];
    let a = try_admit(&kv, &admit(&t, 4, 0), &[], &source).expect("admit");
    assert_eq!(a.peer_tokens, 48, "a reserve that still fits copies");
}

#[test]
fn a_request_refused_for_the_reserves_claims_and_pins_nothing() {
    let (kv, _rt) = dp2();
    let t = prompt(11, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    let leaves = kv.with_engine(1, |e| e.plan().leaves.len());
    let huge = engine_core::KvDemand {
        pages: (0..leaves).map(|_| 10_000).collect(),
    };
    let refused = try_admit(&kv, &admit(&t, 2, 1), &[huge], &[]);
    assert!(
        matches!(refused, Err(engine_core::KvRefusal::Reserves)),
        "{refused:?}"
    );
    kv.with_engine(1, |e| {
        assert_eq!(
            e.reset_prefix_cache(),
            6,
            "the refusal pinned no cached page"
        );
    });
    try_admit(&kv, &admit(&t, 2, 1), &[], &[]).expect("the id was never seated");
}

// ---- admission through the manager -------------------------------------------------

fn row(id: u64, cache_len: u32, query_len: u32) -> BatchRow {
    BatchRow {
        id: RequestId(id),
        cache_len,
        query_len,
        phase: StepPhase::Prefill,
        speculative: false,
        discarded_tail: 0,
    }
}

#[test]
fn gating_needs_the_flag_a_second_replica_and_prefix_caching() {
    assert!(peer_copy_active(true, 2, true));
    assert!(!peer_copy_active(false, 2, true), "off by the flag");
    assert!(
        !peer_copy_active(true, 1, true),
        "one replica has nowhere to copy from"
    );
    assert!(!peer_copy_active(true, 2, false), "no prefix pages to copy");
    let (kv, _rt) = dp2();
    assert!(kv.cross_replica_prefix_copy_active());
    kv.set_cross_replica_prefix_copy(false);
    assert!(!kv.cross_replica_prefix_copy_active());
    let ts = spec();
    let one = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(30));
    assert!(!one.cross_replica_prefix_copy_active());
    // The boot log names why a DP engine is not probing its peers.
    let off = |flag, replicas, caching, tier_only| {
        peer_copy_off_reason(flag, replicas, caching, tier_only)
    };
    assert_eq!(off(true, 2, true, false), None);
    assert!(off(false, 2, true, false).is_some_and(|w| w.contains("disabled")));
    assert!(off(true, 1, true, false).is_some_and(|w| w.contains("one replica")));
    assert!(off(true, 2, false, false).is_some_and(|w| w.contains("prefix caching")));
    assert!(off(true, 2, true, true).is_some_and(|w| w.contains("connector-only")));
}

/// Shard `i` of a TP2 replica is copied from shard `i` of the source replica.
#[test]
fn a_tp2_replica_copies_each_shard_from_the_same_shard_of_the_source() {
    let (kv, mut rt) = dp2_tp2();
    rt.hold_fences(true);
    let t = prompt(16, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    kv.apply_ops(&mut rt, 0, &step_of(&kv, 2, 0, 2, 3));
    let calls = rt.copy_tensor_range_calls();
    assert_eq!(calls.len(), 12, "six pages on each of two devices");
    let mut pairs: Vec<_> = calls.iter().map(|c| (c.dst_id, c.src_id)).collect();
    pairs.sort();
    pairs.dedup();
    assert_eq!(pairs.len(), 2, "one source tensor per destination shard");
    assert!(
        pairs[0].0 < pairs[1].0 && pairs[0].1 < pairs[1].1,
        "shard 0 from shard 0, shard 1 from shard 1: {pairs:?}"
    );
    assert!(calls.iter().all(|c| c.dst_offset == c.src_offset));
}

/// A padded leaf's copy moves its data bytes at the page's block offset, the
/// same on both sides, and leaves the pad.
#[test]
fn a_padded_leaf_copies_its_data_bytes_at_the_same_block_offset() {
    const PADDED: u64 = 7_360_512;
    let ts = TestSpec::new()
        .full("packed", 5)
        .full_bytes("padded", PADDED)
        .stride_aligned()
        .padding(0.1)
        .max_batch(4)
        .max_seq_len(128);
    let mut s = ts.spec();
    s.dp_degree = 2;
    let kv = UnifiedKvCache::for_test_padded(s, ts.pool_bytes(60), 0.1);
    let mut rt = FakeBridge::new();
    kv.allocate(&mut rt).expect("a padded arena allocates");
    rt.hold_fences(true);
    let t = prompt(17, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    adopt_on_replica_0(&kv, &t);
    kv.apply_ops(&mut rt, 0, &step_of(&kv, 2, 0, 2, 3));
    let stride = kv.arena_layout().leaves[1].stride;
    assert!(stride > PADDED, "the leaf is padded");
    let calls = rt.copy_tensor_range_calls();
    let padded: Vec<_> = calls
        .iter()
        .filter(|c| c.byte_len as u64 == PADDED)
        .collect();
    assert_eq!(padded.len(), 3, "one copy per page of the padded leaf");
    assert!(padded.iter().all(|c| c.src_offset == c.dst_offset));
}

#[test]
fn an_admission_copies_the_remote_prefix_and_runs_in_the_same_step() {
    let (kv, mut rt) = dp2();
    rt.hold_fences(true);
    let t = prompt(3, 5, 3);
    seed_replica_1(&kv, &t, 1, 1);
    let a = kv.admit(&admit(&t, 2, 0)).expect("admit");
    assert_eq!(
        a.cached_tokens, 80,
        "the peer's five pages are cached tokens"
    );
    assert!(
        a.load.is_none(),
        "no Loading state: the first chunk runs now"
    );
    kv.grow(RequestId(2), 83, 80).expect("grow");
    let _ = kv.build_step_for(
        0,
        &BatchView {
            forward: 5,
            rows: &[row(2, 80, 3)],
            pad_to: 1,
            decode_width: 1,
        },
    );
    let n = kv
        .pending_ops(0)
        .iter()
        .filter(|o| matches!(o, KvOp::PeerCopy { src_replica: 1, .. }))
        .count();
    assert_eq!(n, 10);
    kv.apply_pending_ops(&mut rt, 0);
    assert_eq!(rt.copy_tensor_range_calls().len(), 10);
    assert_eq!(
        rt.copy_tensor_ranges_batches(),
        vec![10],
        "one batched submit for the step's copies onto the device"
    );
    // The source replica holds its pages until the fence completes.
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 0);
    rt.complete_fences();
    drop(kv.poll());
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 10);
    let stats = kv.stats();
    assert_eq!(stats.prefix_hit_tokens_local, 0);
}

#[test]
fn copies_run_when_the_replica_has_no_rows() {
    let (kv, mut rt) = dp2();
    let t = prompt(4, 5, 3);
    seed_replica_1(&kv, &t, 1, 1);
    kv.admit(&admit(&t, 2, 0)).expect("admit");
    // The step of replica 0 carries no row (the request waits for a later
    // batch), but its admission's copies still go out.
    let _ = kv.build_step_for(
        0,
        &BatchView {
            forward: 3,
            rows: &[],
            pad_to: 0,
            decode_width: 1,
        },
    );
    assert_eq!(
        kv.pending_ops(0)
            .iter()
            .filter(|o| matches!(o, KvOp::PeerCopy { .. }))
            .count(),
        10
    );
    kv.apply_pending_ops(&mut rt, 0);
    assert_eq!(rt.copy_tensor_range_calls().len(), 10);
}

#[test]
fn with_the_flag_off_nothing_is_probed_or_copied() {
    let (kv, mut rt) = dp2();
    kv.set_cross_replica_prefix_copy(false);
    let t = prompt(5, 5, 3);
    seed_replica_1(&kv, &t, 1, 1);
    let a = kv.admit(&admit(&t, 2, 0)).expect("admit");
    assert_eq!(a.cached_tokens, 0);
    kv.grow(RequestId(2), 48, 0).expect("grow");
    let ops = step_of(&kv, 2, 0, 4, 48);
    assert!(ops.iter().all(|o| !matches!(o, KvOp::PeerCopy { .. })));
    kv.apply_ops(&mut rt, 0, &ops);
    assert!(rt.fence_devices().is_empty());
}

fn hybrid_dp2(pages: u64) -> (UnifiedKvCache, FakeBridge) {
    let ts = TestSpec::new()
        .full("kv", 1)
        .window("w", 32, 1)
        .max_batch(4)
        .max_seq_len(208);
    let mut s = ts.spec();
    s.dp_degree = 2;
    let kv = UnifiedKvCache::for_test(s, ts.pool_bytes(pages));
    let mut rt = FakeBridge::new();
    kv.allocate(&mut rt).expect("the fake arena allocates");
    (kv, rt)
}

#[test]
fn the_reserve_gate_prices_the_copied_pages_as_admission_does() {
    // A 12-page remote hit, a 2-page window, a 1-page first chunk and a running
    // decoder on the destination, in a pool with room for the copied window
    // and one fresh page but not for every window page fresh.
    let (kv, _rt) = hybrid_dp2(28);
    let t = prompt(30, 12, 8);
    let len = t.len() as u32;
    kv.admit(&admit(&t, 1, 1)).expect("admit");
    kv.grow(RequestId(1), len, 0).expect("grow");
    let _ = step_of(&kv, 1, 1, 1, len);
    kv.commit(RequestId(1), &t, len, CommitPhase::Retired { forward: 1 });
    drop(kv.release(RequestId(1), KvRelease::Finish));
    let d = prompt(31, 2, 4);
    let dlen = d.len() as u32;
    kv.admit(&admit(&d, 9, 0)).expect("admit");
    kv.grow(RequestId(9), dlen, 0).expect("grow");
    let _ = step_of(&kv, 9, 0, 2, dlen);
    kv.commit(RequestId(9), &d, dlen, CommitPhase::Retired { forward: 2 });
    let reserve = engine_core::KvDemand {
        pages: (0..2).map(|_| 1).collect(),
    };
    let hit = kv.admit_prefix_pages(0, &t, &[]).min(12) as usize;
    assert_eq!(
        hit, 12,
        "the destination's first chunk starts after the union hit"
    );
    let through = ((hit + 1) * PAGE).min(t.len()) as u32;
    let adm = KvAdmit {
        through,
        ..admit(&t, 2, 0)
    };
    let blind = kv.with_engine(0, |e| {
        e.admit_fits(
            &engine_kv::pool::Admit {
                id: engine_kv::pool::ReqId(2),
                tokens: &t,
                media: &[],
                through,
                presence: None,
                peer: None,
            },
            &engine_kv::pool::AdmitCtx {
                reserves: Some(&engine_kv::pool::Demand {
                    pages: reserve.pages.clone(),
                }),
                ..Default::default()
            },
        )
    });
    assert!(!blind, "without the peer every window page is priced fresh");
    // The gate prices the copied window, as admission does, and the
    // admission fits with the copies.
    let a = try_admit(&kv, &adm, &[reserve], &[]).expect("the gate and admission fit");
    assert_eq!(a.peer_tokens, 192);
}

#[test]
fn a_source_reserve_is_checked_against_the_pages_dkv_completes_the_hit_with() {
    // Replica 1 keeps every full page of the prompt but lost the first page of
    // the second leaf: its own pages reach no hit (the joint hit over peer
    // pages alone is zero). dKV holds the lost page and completes the hit,
    // and the admission would then copy every page replica 1 still holds, out
    // of the supply its own rows' reserves count on.
    let (kv, _rt) = dp2();
    let t = prompt(40, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    kv.with_engine(1, |e| {
        let keys = e.chain_keys(&t, &[], 3);
        let id = e.resident_pages(&keys)[1][0].expect("the page is held");
        e.drop_published_for_test(PoolLeaf(1), id);
    });
    let _tier = tiered(&kv, &t);
    let leaves = kv.with_engine(1, |e| e.plan().leaves.len());
    let fits = |n: u32| {
        kv.with_engine(1, |e| {
            let mut d = engine_kv::pool::Demand::zeros(leaves);
            for l in 0..leaves {
                d.add(PoolLeaf(l as u16), n);
            }
            e.plan_demand(&d, &[]).is_some()
        })
    };
    let mut n = 1;
    while fits(n + 1) {
        n += 1;
    }
    let reserve = engine_core::KvDemand {
        pages: (0..leaves).map(|_| n).collect(),
    };
    let a = try_admit(&kv, &admit(&t, 2, 0), &[], &[Vec::new(), vec![reserve]]).expect("admit");
    assert_eq!(a.peer_tokens, 0, "no page of the starved source is copied");
    assert_eq!(a.cached_tokens, 48, "dKV serves the whole hit instead");
    kv.with_engine(1, |e| {
        assert_eq!(e.reset_prefix_cache(), 5, "no source page was pinned");
    });
}

// ---- the tier --------------------------------------------------------------------

#[derive(Default)]
struct FakeTier {
    store: Mutex<HashSet<(PoolLeaf, page_hash::PageKey)>>,
    loads: Mutex<Vec<LoadPlan>>,
    lookups: Mutex<Vec<TierQuery>>,
    saves: Mutex<Vec<(u32, SaveItem)>>,
    /// Per flush, how many saves had been staged.
    flushes: Mutex<Vec<usize>>,
}

impl TierBackend for FakeTier {
    fn lookup(&self, _replica: u32, q: &TierQuery) -> TierPresence {
        self.lookups.lock().unwrap().push(q.clone());
        let store = self.store.lock().unwrap();
        let mut out = TierPresence::default();
        for ask in &q.asks {
            for p in &ask.pages {
                if q.keys
                    .get(*p as usize)
                    .is_some_and(|k| store.contains(&(ask.leaf, *k)))
                {
                    out.set(ask.leaf, *p);
                }
            }
        }
        out
    }

    fn start_load(&self, _replica: u32, plan: &LoadPlan) {
        self.loads.lock().unwrap().push(plan.clone());
    }

    fn start_save(&self, replica: u32, item: &SaveItem) {
        self.saves.lock().unwrap().push((replica, *item));
    }

    fn flush_saves(&self, _replica: u32) {
        let staged = self.saves.lock().unwrap().len();
        self.flushes.lock().unwrap().push(staged);
    }

    fn poll(&self) -> Vec<TierCompletion> {
        Vec::new()
    }
}

fn tiered(kv: &UnifiedKvCache, t: &[u32]) -> Arc<FakeTier> {
    let tier = Arc::new(FakeTier::default());
    let keys = kv.with_engine(0, |e| e.chain_keys(t, &[], 5));
    for k in keys {
        for l in [PoolLeaf(0), PoolLeaf(1)] {
            tier.store.lock().unwrap().insert((l, k));
        }
    }
    kv.attach_tier(tier.clone());
    tier
}

#[test]
fn a_peer_page_is_preferred_over_dkv_and_dkv_is_asked_only_for_the_rest() {
    let (kv, _rt) = dp2();
    let t = prompt(6, 5, 3);
    // Replica 1 holds three pages; the tier holds all five.
    kv.admit(&admit(&t[..49], 1, 1)).expect("admit");
    kv.grow(RequestId(1), 48, 0).expect("grow");
    let _ = step_of(&kv, 1, 1, 1, 48);
    kv.commit(
        RequestId(1),
        &t[..49],
        48,
        CommitPhase::Retired { forward: 1 },
    );
    drop(kv.release(RequestId(1), KvRelease::Finish));
    let tier = tiered(&kv, &t);
    let a = kv.admit(&admit(&t, 2, 0)).expect("admit");
    assert_eq!(a.cached_tokens, 80);
    let load = a.load.expect("pages 3 and 4 come from dKV");
    assert_eq!(load.items.len(), 4);
    assert!(load.items.iter().all(|i| i.page_index >= 3));
    let q = tier.lookups.lock().unwrap().pop().expect("a lookup round");
    assert!(
        q.asks.iter().all(|a| a.pages.iter().all(|p| *p >= 3)),
        "the tier is asked only for pages no peer holds: {q:?}"
    );
}

/// Every replica's saves reach the tier before any replica flushes, so a
/// flush sees a write-back another replica staged in the same step.
#[test]
fn every_replica_stages_its_saves_before_any_replica_flushes() {
    let (kv, _rt) = dp2();
    let tier = Arc::new(FakeTier::default());
    kv.attach_tier(tier.clone());
    for (id, replica) in [(1, 0), (2, 1)] {
        let t = prompt(10 + id, 3, 1);
        kv.admit(&admit(&t, id, replica)).expect("admit");
        kv.grow(RequestId(id), 48, 0).expect("grow");
        let _ = step_of(&kv, id, replica, 1, 48);
        kv.commit(RequestId(id), &t, 48, CommitPhase::Retired { forward: 1 });
    }
    kv.flush_saves();
    let saves = tier.saves.lock().unwrap();
    assert!(saves.iter().any(|(r, _)| *r == 0) && saves.iter().any(|(r, _)| *r == 1));
    assert_eq!(*tier.flushes.lock().unwrap(), vec![saves.len(); 2]);
}

// ---- placement --------------------------------------------------------------------

#[test]
fn placement_hits_are_per_replica_with_copies_off_and_a_union_with_them_on() {
    let (kv, _rt) = dp2();
    let t = prompt(8, 5, 3);
    seed_replica_1(&kv, &t, 1, 1);
    kv.set_cross_replica_prefix_copy(false);
    let off = kv.dp_prefix_hits(2, &t, &[]);
    assert_eq!((off.local.clone(), off.union), (vec![0, 5], None));
    kv.set_cross_replica_prefix_copy(true);
    let on = kv.dp_prefix_hits(2, &t, &[]);
    assert_eq!(on.local, vec![0, 5], "what each replica holds itself");
    assert_eq!(on.union, Some(5), "what any replica can reuse");
    // One replica never has a union: there is nobody to copy from.
    let ts = spec();
    let one = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(30));
    assert_eq!(one.dp_prefix_hits(1, &t, &[]).union, None);
}

#[test]
fn keyed_placement_hits_answer_as_hashed_ones() {
    let (kv, _rt) = dp2();
    let t = prompt(8, 5, 3);
    seed_replica_1(&kv, &t, 1, 1);
    let wide: Vec<i64> = t.iter().map(|&x| i64::from(x)).collect();
    let keys = page_hash::hash_pages(&wide, PAGE, page_hash::PageKey::UNCOMMITTED);
    for copies in [false, true] {
        kv.set_cross_replica_prefix_copy(copies);
        assert_eq!(
            kv.dp_prefix_hits_keyed(2, &keys, t.len()),
            Some(kv.dp_prefix_hits(2, &t, &[])),
            "cross-replica copies {copies}"
        );
    }
    // Keys that stop short of the pages a hit may cover cannot answer.
    assert_eq!(kv.dp_prefix_hits_keyed(2, &keys[..2], t.len()), None);
}
