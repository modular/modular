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
//! Cross-replica prefix copies in the connector-only hit mode
//! (`MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE`): a device-resident page
//! serves no hit there, so the default-on flag copies nothing and placement
//! prices no union hit. The mode is read from the process environment, so this
//! test has a binary of its own.

use engine_core::{
    BatchRow, BatchView, CommitPhase, KvAdmit, KvRelease, RequestId, StepPhase,
    test_util::FakeBridge,
};
use engine_kv::{
    UnifiedKvCache,
    pool::testing::{TestSpec, family_prompt},
};

fn admit(tokens: &[u32], id: u64, replica: u32) -> KvAdmit<'_> {
    KvAdmit {
        id: RequestId(id),
        tokens,
        media: &[],
        through: 48,
        replica,
        hint: None,
    }
}

#[test]
fn the_flag_on_copies_nothing_and_places_no_union_hit() {
    // SAFETY: the only test of this binary, so nothing else reads the
    // environment while it is set.
    unsafe { std::env::set_var("MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE", "1") };
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("pad", 2)
        .max_batch(4)
        .max_seq_len(128);
    let mut s = ts.spec();
    s.dp_degree = 2;
    let kv = UnifiedKvCache::for_test(s, ts.pool_bytes(30));
    kv.allocate(&mut FakeBridge::new()).expect("allocate");
    kv.set_cross_replica_prefix_copy(true);
    assert!(!kv.cross_replica_prefix_copy_active());
    let t = family_prompt(5, usize::MAX / 2, 0, 5 * 16 + 3);
    let len = u32::try_from(t.len()).expect("a short prompt");
    kv.admit(&admit(&t, 1, 1)).expect("admit");
    kv.grow(RequestId(1), len, 0).expect("grow");
    let step = kv.build_step_for(
        1,
        &BatchView {
            forward: 1,
            rows: &[BatchRow {
                id: RequestId(1),
                cache_len: 0,
                query_len: len,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        },
    );
    drop(step);
    kv.commit(RequestId(1), &t, len, CommitPhase::Retired { forward: 1 });
    drop(kv.release(RequestId(1), KvRelease::Finish));
    let id = RequestId(u64::MAX);
    let views = kv.refresh_prefix_views(vec![kv.prefix_ask_for_test(id, &t, &[], None, false)]);
    let view = views.get(id).expect("a view");
    assert_eq!(view.union(), None, "no union hit to place by");
    assert_eq!(view.start_on(0), 0);
    let a = kv.admit(&admit(&t, 2, 0)).expect("admit");
    assert_eq!((a.cached_tokens, a.peer_tokens), (0, 0));
}
