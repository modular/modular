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
//! What a fabric registers for the unified cache: the
//! arena range and one overlapping unit per leaf, and the per-step save flush
//! hook the dKV tier relies on.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::sync::Arc;

use engine_core::{
    BatchRow, BatchView, CommitPhase, KvAdmit, KvRelease, LeafDeclKind, RequestId, StepPhase,
};
use engine_kv::{
    LeafTier, UnifiedKvCache,
    pool::testing::{TestSpec, family_prompt},
    test_util::MemStore,
};

fn hybrid() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("win", 32, 2)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 1)
        .max_batch(3)
}

fn cache() -> UnifiedKvCache {
    let ts = hybrid();
    UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40))
}

#[test]
fn leaf_units_are_leaf_views_over_one_arena_and_overlap() {
    let kv = cache();
    let fl = kv.fabric_layout();
    let al = kv.arena_layout();
    assert_eq!(fl.arena_len, al.total_bytes);
    assert_eq!(fl.leaves.len(), kv.plan().leaves.len());
    let pool_end = al.pool_bytes;
    for (i, leaf) in fl.leaves.iter().enumerate() {
        // 0 .. M*H, packed: the connector addresses ptr + id * d_l.
        assert_eq!(leaf.offset, 0, "leaf {i}");
        assert_eq!(leaf.offset + leaf.len, pool_end, "leaf {i}");
        assert_eq!(
            leaf.blocks,
            u64::from(al.huge_pages) * u64::from(leaf.ratio)
        );
        assert_eq!(leaf.len, leaf.blocks * leaf.page_bytes);
        let base = 0x10_0000_usize;
        let unit = fl.leaf_unit(i, base);
        assert_eq!(unit.ptr, base + leaf.offset as usize);
        assert_eq!(unit.len, leaf.len as usize);
        // Every unit lies inside the arena, so registering the arena first
        // makes it a no-op; every pair covers the same [0, M*H).
        let arena = fl.arena(base);
        assert!(unit.ptr >= arena.ptr && unit.ptr + unit.len <= arena.ptr + arena.len);
        for other in &fl.leaves[i + 1..] {
            assert!(
                leaf.offset < other.offset + other.len && other.offset < leaf.offset + leaf.len
            );
        }
    }
    // The units of different leaves differ in page size where geometry does.
    let sizes: std::collections::BTreeSet<u64> = fl.leaves.iter().map(|l| l.page_bytes).collect();
    assert!(
        sizes.len() > 1,
        "the zoo spec has leaves of several page sizes"
    );
}

#[test]
fn only_cacheable_leaves_are_tier_units_and_kinds_are_carried() {
    let kv = cache();
    let fl = kv.fabric_layout();
    let kinds: Vec<_> = fl
        .leaves
        .iter()
        .map(|l| (l.name.as_str(), l.kind, l.cacheable))
        .collect();
    assert!(
        kinds
            .iter()
            .any(|(_, k, c)| matches!(k, LeafDeclKind::Window { tokens: 32 }) && *c)
    );
    let scratch: Vec<_> = kinds
        .iter()
        .filter(|(_, k, _)| matches!(k, LeafDeclKind::Scratch))
        .collect();
    assert_eq!(scratch.len(), 1);
    assert!(
        !scratch[0].2,
        "scratch leaves are never offloaded or exported"
    );
    // Without rung units, the default, recurrent leaves get no dKV unit.
    assert!(
        kinds
            .iter()
            .filter(|(_, k, _)| matches!(k, LeafDeclKind::Recurrent))
            .all(|(_, _, c)| !*c)
    );
    let units = kinds
        .iter()
        .filter(|(_, k, _)| !matches!(k, LeafDeclKind::Scratch | LeafDeclKind::Recurrent))
        .count();
    assert_eq!(fl.cacheable().count(), units);
    assert_eq!(fl.page_size, kv.plan().page_size);
}

#[test]
fn flush_saves_posts_the_staged_saves() {
    let kv = cache();
    let tier = Arc::new(LeafTier::new(MemStore::default(), vec![true; 5]));
    kv.attach_tier(tier.clone());
    let ps = kv.plan().page_size as usize;
    let t = family_prompt(3, usize::MAX / 2, 0, 3 * ps + 2);
    kv.ask_and_admit(&KvAdmit {
        id: RequestId(1),
        tokens: &t,
        media: &[],
        through: (3 * ps) as u32,
        replica: 0,
        hint: None,
    })
    .expect("admit");
    kv.grow(RequestId(1), (3 * ps) as u32, 0).expect("grow");
    kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 0,
            query_len: (3 * ps) as u32,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(
        RequestId(1),
        &t,
        (3 * ps) as u32,
        CommitPhase::Retired { forward: 1 },
    );
    drop(kv.release(RequestId(1), KvRelease::Finish));
    assert!(tier.store().saves.lock().unwrap().is_empty());
    kv.flush_saves();
    assert!(!tier.store().saves.lock().unwrap().is_empty());
}
