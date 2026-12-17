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
//! Per-kind hit rules and the joint fixed point (design 3.8).
//!
//! The same algebra runs over local residency, over `local OR tier`, and over
//! the reconciled presence masks of several pipeline stages: callers pass a
//! residency predicate and get the deepest endpoint every leaf accepts.

use smallvec::SmallVec;

use super::spec::{LeafId, MAX_LEAVES};

/// How one leaf decides whether an endpoint (a count of pages) can hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleKind {
    /// All of `[0, e)` resident.
    Full,
    /// `[e - pages, e)` resident (clamped at 0); depth 0 always accepted.
    Window { pages: u32 },
    /// A checkpoint at exactly `e`, or depth 0 (the zero state).
    Recurrent,
    /// Neutral: no hash, never a hit, never blocks one.
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafRule {
    pub leaf: LeafId,
    pub kind: RuleKind,
}

/// Pages a leaf must hold for endpoint `e` to hit: `[start, e)`; recurrent
/// leaves hold the single rung page `e - 1`.
#[must_use]
pub fn needed_range(kind: RuleKind, e: u32) -> core::ops::Range<u32> {
    match kind {
        RuleKind::Full => 0..e,
        RuleKind::Window { pages } => e.saturating_sub(pages)..e,
        RuleKind::Recurrent => e.saturating_sub(1)..e,
        RuleKind::Always => 0..0,
    }
}

/// Whether `rule` accepts endpoint `e`, given per-page residency of its leaf.
fn accepts(kind: RuleKind, e: u32, resident: &[bool]) -> bool {
    if e == 0 {
        return true;
    }
    match kind {
        RuleKind::Always => true,
        RuleKind::Full | RuleKind::Window { .. } | RuleKind::Recurrent => {
            let range = needed_range(kind, e);
            range
                .into_iter()
                .all(|p| resident.get(p as usize).copied().unwrap_or(false))
        }
    }
}

/// The deepest endpoint `<= cap` accepted by every leaf. Full leaves first
/// bound the contiguous prefix; a single pass then checks every remaining
/// endpoint using window run lengths instead of rescanning window ranges.
#[must_use]
pub fn joint_hit<F: Fn(LeafId, u32) -> bool + ?Sized>(
    rules: &[LeafRule],
    cap: u32,
    resident: &F,
) -> u32 {
    let mut cap = cap;
    for rule in rules.iter().filter(|r| r.kind == RuleKind::Full) {
        cap = u32::try_from((0..cap).take_while(|p| resident(rule.leaf, *p)).count())
            .expect("run bounded by cap");
        if cap == 0 {
            return 0;
        }
    }
    if rules
        .iter()
        .all(|r| matches!(r.kind, RuleKind::Full | RuleKind::Always))
    {
        return cap;
    }
    let mut runs: SmallVec<[u32; MAX_LEAVES]> = SmallVec::from_elem(0, rules.len());
    let mut best = 0;
    for p in 0..cap {
        let endpoint = p + 1;
        let mut accepted = true;
        for (rule, run) in rules.iter().zip(&mut runs) {
            match rule.kind {
                RuleKind::Full | RuleKind::Always => {}
                RuleKind::Window { pages } => {
                    *run = if resident(rule.leaf, p) { *run + 1 } else { 0 };
                    accepted &= *run >= pages.min(endpoint);
                }
                RuleKind::Recurrent => accepted &= resident(rule.leaf, p),
            }
        }
        if accepted {
            best = endpoint;
        }
    }
    best
}

/// Reference implementation for tests: the deepest endpoint every leaf
/// accepts, by trying them all.
#[must_use]
pub fn brute_force_hit(
    rules: &[LeafRule],
    cap: u32,
    resident: &dyn Fn(LeafId, u32) -> bool,
) -> u32 {
    (0..=cap)
        .rev()
        .find(|e| {
            rules.iter().all(|r| {
                let t: Vec<bool> = (0..cap).map(|p| resident(r.leaf, p)).collect();
                accepts(r.kind, *e, &t)
            })
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn full(l: u16) -> LeafRule {
        LeafRule {
            leaf: LeafId(l),
            kind: RuleKind::Full,
        }
    }
    fn win(l: u16, pages: u32) -> LeafRule {
        LeafRule {
            leaf: LeafId(l),
            kind: RuleKind::Window { pages },
        }
    }
    fn rec(l: u16) -> LeafRule {
        LeafRule {
            leaf: LeafId(l),
            kind: RuleKind::Recurrent,
        }
    }
    fn resident(set: &[(u16, u32)]) -> impl Fn(LeafId, u32) -> bool + use<> {
        let s: HashSet<(u16, u32)> = set.iter().copied().collect();
        move |l, p| s.contains(&(l.0, p))
    }

    #[test]
    fn full_leaf_hits_its_resident_run() {
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 4)]);
        assert_eq!(joint_hit(&[full(0)], 6, &r), 3);
        assert_eq!(joint_hit(&[full(0)], 2, &r), 2, "capped");
        assert_eq!(joint_hit(&[full(0)], 6, &resident(&[])), 0);
    }

    #[test]
    fn two_full_leaves_take_the_min_run() {
        let r = resident(&[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]);
        assert_eq!(joint_hit(&[full(0), full(1)], 5, &r), 2);
    }

    #[test]
    fn window_leaf_needs_its_tail_only() {
        // window of 2 pages: endpoint 5 needs pages 3,4 resident.
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (1, 4)]);
        assert_eq!(joint_hit(&[full(0), win(1, 2)], 5, &r), 5);
        // window tail missing page 4: endpoint 5 rejected, 4 needs pages 2,3.
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 3)]);
        assert_eq!(joint_hit(&[full(0), win(1, 2)], 5, &r), 0);
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3)]);
        assert_eq!(joint_hit(&[full(0), win(1, 2)], 5, &r), 4);
    }

    /// "A min is not enough": lowering the candidate for one window leaf can
    /// invalidate another window leaf's endpoint.
    #[test]
    fn fixed_point_needs_more_than_a_min() {
        // Full resident through 6. Window A (2 pages) accepts endpoints 6 (pages 4,5) and 3 (pages 1,2).
        // Window B (2 pages) accepts endpoint 5 (pages 3,4) and 2 (pages 0,1).
        // Per-leaf deepest from 6: A -> 6, B -> 5. min = 5, but A rejects 5 (needs 3,4)...
        // The fixed point: cand=6 -> B lowers to 5 -> A lowers to 3 -> B lowers to 2 -> A: 2 needs pages 0,1: no -> 0.
        let r = resident(&[
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (1, 4),
            (1, 5),
            (1, 1),
            (1, 2),
            (2, 3),
            (2, 4),
            (2, 0),
            (2, 1),
        ]);
        let rules = [full(0), win(1, 2), win(2, 2)];
        let got = joint_hit(&rules, 6, &r);
        assert_eq!(got, brute_force_hit(&rules, 6, &r));
        assert_eq!(got, 0);
        // the single-pass min of per-leaf deepest endpoints would have answered 5 or 3
        let a = (0..=6u32).rev().find(|e| {
            let t: Vec<bool> = (0..6).map(|p| r(LeafId(1), p)).collect();
            accepts(RuleKind::Window { pages: 2 }, *e, &t)
        });
        assert_eq!(a, Some(6));
    }

    #[test]
    fn recurrent_lands_exactly_on_a_rung() {
        // KV through 8, rungs at 4 (page 3) and 6 (page 5).
        let cells: Vec<(u16, u32)> = (0..8).map(|p| (0u16, p)).chain([(1, 3), (1, 5)]).collect();
        let r = resident(&cells);
        assert_eq!(joint_hit(&[full(0), rec(1)], 8, &r), 6);
        assert_eq!(joint_hit(&[full(0), rec(1)], 5, &r), 4);
        assert_eq!(
            joint_hit(&[full(0), rec(1)], 3, &r),
            0,
            "zero state at depth 0"
        );
    }

    #[test]
    fn scratch_is_neutral() {
        let r = resident(&[(0, 0), (0, 1)]);
        let rules = [
            full(0),
            LeafRule {
                leaf: LeafId(9),
                kind: RuleKind::Always,
            },
        ];
        assert_eq!(joint_hit(&rules, 4, &r), 2);
    }

    #[test]
    fn no_full_leaf_starts_from_the_cap() {
        let r = resident(&[(1, 2), (1, 3)]);
        assert_eq!(joint_hit(&[win(1, 2)], 4, &r), 4);
    }

    #[test]
    fn streaming_hits_match_the_reference_for_all_small_residency_masks() {
        let cases = [
            vec![full(0), win(1, 2), rec(2)],
            vec![win(0, 2), win(1, 3), win(2, 0)],
            vec![full(0), full(1), win(2, 2)],
        ];
        for bits in 0..1u32 << 12 {
            let present =
                |leaf: LeafId, page: u32| bits & (1 << (u32::from(leaf.0) * 4 + page)) != 0;
            for rules in &cases {
                assert_eq!(
                    joint_hit(rules, 4, &present),
                    brute_force_hit(rules, 4, &present)
                );
            }
        }
    }

    #[test]
    fn residency_work_is_linear_and_stops_at_a_missing_full_anchor() {
        use std::cell::Cell;

        let calls = Cell::new(0);
        let present = |leaf: LeafId, p: u32| {
            calls.set(calls.get() + 1);
            leaf != LeafId(0) || p < 4096
        };
        assert_eq!(
            joint_hit(&[full(0), win(1, 2048), rec(2)], 8192, &present),
            4096
        );
        assert_eq!(calls.get(), 4097 + 2 * 4096);
        calls.set(0);
        assert_eq!(joint_hit(&[full(0)], 8192, &present), 4096);
        assert_eq!(calls.get(), 4097);
    }

    #[test]
    fn needed_ranges() {
        assert_eq!(needed_range(RuleKind::Full, 4), 0..4);
        assert_eq!(needed_range(RuleKind::Window { pages: 3 }, 2), 0..2);
        assert_eq!(needed_range(RuleKind::Window { pages: 3 }, 9), 6..9);
        assert_eq!(needed_range(RuleKind::Recurrent, 5), 4..5);
        assert_eq!(needed_range(RuleKind::Recurrent, 0), 0..0);
    }
}
