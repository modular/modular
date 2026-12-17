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
//! Cross-DP-replica prefix copies on the side stream through `UnifiedKvCache`
//! over a `FakeBridge` with a copy engine: what goes out when, and the fence
//! that lands the request and ends the pins.
#![allow(
    clippy::cast_possible_truncation,
    clippy::redundant_closure_for_method_calls,
    clippy::too_many_lines
)]

use engine_core::{
    BatchRow, BatchView, CommitPhase, KvAdmit, KvOp, KvRelease, RequestId, StepPhase,
    test_util::FakeBridge,
};
use engine_kv::{
    UnifiedKvCache,
    pool::testing::{TestSpec, family_prompt},
};

const PAGE: usize = 16;

fn spec() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_batch(4)
        .max_seq_len(128)
}

fn dp2(side: bool) -> (UnifiedKvCache, FakeBridge) {
    let ts = spec();
    let mut s = ts.spec();
    s.dp_degree = 2;
    let kv = UnifiedKvCache::for_test(s, ts.pool_bytes(30));
    kv.set_cross_replica_copy_side_stream(side);
    let mut rt = FakeBridge::new()
        .with_peer_copy_engine()
        .with_tensor_addresses();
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

fn seed_replica_1(kv: &UnifiedKvCache, t: &[u32], id: u64, forward: u64) {
    let len = t.len() as u32;
    kv.admit(&admit(t, id, 1)).expect("admit");
    kv.grow(RequestId(id), len, 0).expect("grow");
    let _ = step_of(kv, id, 1, forward, len);
    kv.commit(RequestId(id), t, len, CommitPhase::Retired { forward });
    drop(kv.release(RequestId(id), KvRelease::Finish));
}

#[test]
fn without_the_flag_the_copies_stay_on_the_compute_stream() {
    let (kv, mut rt) = dp2(false);
    assert!(!kv.cross_replica_copy_side_stream());
    let t = prompt(1, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    let a = kv.admit(&admit(&t, 2, 0)).unwrap();
    assert!(!a.peer_loading);
    let ops = step_of(&kv, 2, 0, 2, 3);
    kv.apply_ops(&mut rt, 0, &ops);
    assert!(rt.peer_copy_submits().is_empty());
    assert!(!rt.copy_tensor_range_calls().is_empty());
}

#[test]
fn a_side_copy_goes_out_after_the_step_ops_and_lands_its_request_on_its_fence() {
    let (kv, mut rt) = dp2(true);
    assert!(kv.cross_replica_copy_side_stream());
    rt.hold_fences(true);
    let t = prompt(2, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    let a = kv.admit(&admit(&t, 2, 0)).unwrap();
    assert!(a.peer_loading, "the request waits for its copies");
    assert_eq!(a.cached_tokens, 48);
    // Held out of the step: grow refuses a loading request.
    assert!(kv.grow(RequestId(2), 49, 48).is_err());
    assert!(
        kv.peer_fences_outstanding(),
        "queued copies keep the driver polling"
    );

    // Another request's step on replica 0 carries no copy, and the copies go
    // out after its ops.
    let ops: Vec<KvOp> = Vec::new();
    kv.apply_ops(&mut rt, 0, &ops);
    assert!(
        rt.copy_tensor_range_calls().is_empty(),
        "nothing on the compute stream"
    );
    let submits = rt.peer_copy_submits();
    assert_eq!(submits.len(), 1, "one batch per device of the replica");
    assert_eq!(submits[0].dst_device, 0);
    let bytes: usize = submits[0].copies.iter().map(|c| c.len).sum();
    assert!(
        submits[0].copies.len() <= 6,
        "three pages of two leaves, adjacent ranges merged"
    );
    assert!(bytes > 0);

    // Handed out, not executed: the request still waits and the pins hold.
    assert!(kv.poll().landed.is_empty());
    assert!(kv.grow(RequestId(2), 49, 48).is_err());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 6));
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 0);
    // Other work on the replica never waits for the copy, and nothing goes
    // out twice.
    kv.apply_ops(&mut rt, 0, &[]);
    assert_eq!(rt.peer_copy_submits().len(), 1);

    // Executed: the next poll lands the request, and it grows.
    rt.complete_fences();
    assert_eq!(kv.poll().landed, vec![RequestId(2)]);
    kv.grow(RequestId(2), 49, 48).expect("active");
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert!(!kv.peer_fences_outstanding());
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 6);
}

#[test]
fn an_idle_engine_issues_queued_copies_when_it_parks() {
    let (kv, mut rt) = dp2(true);
    let t = prompt(3, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    assert!(kv.admit(&admit(&t, 2, 0)).unwrap().peer_loading);
    // No step: the park path hands the copies out.
    kv.issue_peer_copies();
    assert_eq!(rt.peer_copy_submits().len(), 1);
    assert_eq!(kv.poll().landed, vec![RequestId(2)]);
    assert!(!kv.peer_fences_outstanding(), "the fence completed at once");
    let _ = &mut rt;
}

#[test]
fn a_request_released_before_its_copies_go_out_leaks_no_pin() {
    let (kv, mut rt) = dp2(true);
    rt.hold_fences(true);
    let t = prompt(4, 3, 5);
    seed_replica_1(&kv, &t, 1, 1);
    assert!(kv.admit(&admit(&t, 2, 0)).unwrap().peer_loading);
    drop(kv.release(RequestId(2), KvRelease::Cancel));
    kv.apply_ops(&mut rt, 0, &[]);
    assert_eq!(
        rt.peer_copy_submits().len(),
        1,
        "orphaned copies still go out"
    );
    assert!(kv.poll().landed.is_empty());
    rt.complete_fences();
    drop(kv.poll());
    kv.with_engine(0, |e| assert_eq!(e.peer_copies_pending(), 0));
    assert_eq!(
        kv.with_engine(0, |e| e.reset_prefix_cache()),
        6,
        "the copied pages are ordinary cache"
    );
    assert_eq!(kv.with_engine(1, |e| e.reset_prefix_cache()), 6);
}
