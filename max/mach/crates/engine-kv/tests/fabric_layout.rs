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
//! What a fabric registers for the unified cache (design 4.3, 8.3): the
//! arena range and one overlapping unit per leaf, and the per-step save flush
//! hook the dKV tier relies on.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering},
};

use engine_core::{
    BatchRow, BatchView, CommitPhase, KvAdmit, KvRelease, LeafDeclKind, RequestId, StepPhase,
};
use engine_kv::{
    TierBackend, TierCompletion, UnifiedKvCache,
    pool::{
        LoadPlan, SaveItem, TierPresence, TierQuery,
        testing::{TestSpec, family_prompt},
    },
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

#[derive(Default)]
struct Counting {
    flushes: AtomicU32,
    saves: Mutex<Vec<SaveItem>>,
}

impl TierBackend for Counting {
    fn lookup(&self, _r: u32, _q: &TierQuery) -> TierPresence {
        TierPresence::default()
    }
    fn start_load(&self, _r: u32, _p: &LoadPlan) {}
    fn start_save(&self, _r: u32, item: &SaveItem) {
        self.saves.lock().unwrap().push(*item);
    }
    fn flush_saves(&self, _r: u32) {
        // Every staged save was handed over before the flush.
        assert!(!self.saves.lock().unwrap().is_empty());
        self.flushes.fetch_add(1, Ordering::SeqCst);
    }
    fn poll(&self) -> Vec<TierCompletion> {
        Vec::new()
    }
}

#[test]
fn flush_saves_ends_with_one_backend_flush_per_replica() {
    let kv = cache();
    let tier = Arc::new(Counting::default());
    kv.attach_tier(tier.clone());
    let ps = kv.plan().page_size as usize;
    let t = family_prompt(3, usize::MAX / 2, 0, 3 * ps + 2);
    kv.admit(&KvAdmit {
        id: RequestId(1),
        tokens: &t,
        media: &[],
        through: (3 * ps) as u32,
        replica: 0,
        tier: None,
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
    kv.flush_saves();
    assert!(!tier.saves.lock().unwrap().is_empty());
    assert_eq!(tier.flushes.load(Ordering::SeqCst), 1);
}
