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
//! Tiny Full-only cache-retention controls; no device allocation or runtime.
use engine_kv::pool::{
    Release, ReqId,
    testing::{Sim, TestSpec},
};

const PAGE: u32 = 16;
const ROUNDS: usize = 12;

#[derive(Debug)]
struct Hits {
    parents: Vec<u32>,
    children: Vec<u32>,
    cold: Vec<u32>,
}

fn prompt(root: u32, complete_pages: u32) -> Vec<u32> {
    (0..=complete_pages * PAGE)
        .map(|offset| root * 10_000 + offset)
        .collect()
}

fn turn(sim: &mut Sim, next: &mut u64, tokens: &[u32]) -> u32 {
    *next += 1;
    let id = ReqId(*next);
    let prompt_len = u32::try_from(tokens.len()).expect("tiny prompt");
    let admitted = sim.admit(id, tokens, &[], prompt_len).unwrap();
    assert_eq!(admitted.cached_tokens % PAGE, 0);
    assert!(admitted.cached_tokens <= prompt_len / PAGE * PAGE);
    let hits = admitted.cached_tokens / PAGE;
    // Check tags/refcounts while the hit prefix and fresh output are held.
    sim.check().unwrap();
    sim.prefill(id, 64).unwrap();
    sim.release(id, Release::Finish).unwrap();
    sim.drop_all_leases();
    assert_eq!(sim.eng.seated(), 0);
    assert_eq!(sim.eng.outstanding_leases(), 0);
    // With no owners or pins, this also rejects orphaned held pages.
    sim.check().unwrap();
    hits
}

fn replay(shift: bool) -> Hits {
    // LCM=152 MiB gives generic Full-leaf packing ratios 19/1/8.
    // The fake recorder stores content tags, not MiB-sized KV allocations.
    let spec = TestSpec::new()
        .full("small", 8)
        .full("large", 152)
        .full("medium", 19)
        .max_seq_len(13 * PAGE)
        .max_batch(1);
    // Eight huge pages past the old 23 keep the replay out of the range where
    // a single huge page swings the hit counts.
    let mut sim = Sim::new(&spec, 31);
    assert_eq!(
        sim.eng
            .plan()
            .leaves
            .iter()
            .map(|leaf| leaf.ratio)
            .collect::<Vec<_>>(),
        [19, 1, 8]
    );
    let mut next = 0;
    let mut hits = Hits {
        parents: Vec::new(),
        children: Vec::new(),
        cold: Vec::new(),
    };
    for round in 0..if shift { 2 * ROUNDS } else { ROUNDS } {
        let hot = if shift && round >= ROUNDS { 4 } else { 1 };
        hits.parents
            .push(turn(&mut sim, &mut next, &prompt(hot, 8)));
        hits.children
            .push(turn(&mut sim, &mut next, &prompt(hot, 1)));
        hits.cold.push(turn(
            &mut sim,
            &mut next,
            &prompt(2 + u32::try_from(round % 2).expect("two roots"), 12),
        ));
    }
    hits
}

fn alternating_parents() -> Vec<u32> {
    let spec = TestSpec::new()
        .full("small", 8)
        .full("large", 152)
        .full("medium", 19)
        .max_seq_len(13 * PAGE)
        .max_batch(1);
    // Eight huge pages past the old 23 keep the replay out of the range where
    // a single huge page swings the hit counts.
    let mut sim = Sim::new(&spec, 31);
    let mut next = 0;
    (0..2 * ROUNDS)
        .map(|round| {
            let (root, pages) = if round % 2 == 0 { (1, 8) } else { (4, 12) };
            turn(&mut sim, &mut next, &prompt(root, pages))
        })
        .collect()
}

#[test]
fn short_child_preserves_reuse_of_its_warm_full_parent() {
    let hits = replay(false);
    assert_eq!(hits.parents[0], 0);
    assert_eq!(&hits.cold[..2], &[0, 0], "unseen scan roots must miss");
    assert!(hits.children.iter().all(|&hit| hit == 1), "{hits:?}");
    assert!(hits.parents.iter().sum::<u32>() >= 87, "{hits:?}");
}

#[test]
fn alternating_full_parents_reuse_without_short_children() {
    let hits = alternating_parents();
    assert_eq!(&hits[..2], &[0, 0]);
    assert!(hits.iter().sum::<u32>() >= 219, "{hits:?}");
}

#[test]
fn full_cache_adapts_after_the_hot_prefix_changes() {
    let hits = replay(true);
    assert_eq!(hits.parents[ROUNDS], 0, "new hot root must start cold");
    assert_eq!(&hits.cold[..2], &[0, 0], "unseen scan roots must miss");
    assert!(hits.children.iter().all(|&hit| hit == 1), "{hits:?}");
    assert!(hits.parents[ROUNDS..].iter().sum::<u32>() >= 87, "{hits:?}");
}
