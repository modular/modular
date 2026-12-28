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
//! Per-kind hit rules and the joint fixed point.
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
    /// A window that the request reads only from its prompt end on (a
    /// drafter's): the part below `e` of the `tokens`-token window ending at
    /// the prompt end, `[min(s, e), e)` with `s = (len - tokens) / page` for a
    /// `len`-token request, resident. Nothing when the prompt ends a window or
    /// more past `e`.
    PromptEndWindow { tokens: u32, page: u32 },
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

/// Pages a leaf must hold for endpoint `e` of a `len`-token request to hit:
/// `[start, e)`; recurrent leaves hold the single rung page `e - 1`.
#[must_use]
pub fn needed_range(kind: RuleKind, e: u32, len: u32) -> core::ops::Range<u32> {
    match kind {
        RuleKind::Full => 0..e,
        RuleKind::Window { pages } => e.saturating_sub(pages)..e,
        RuleKind::PromptEndWindow { .. } => prompt_end_start(kind, len).min(e)..e,
        RuleKind::Recurrent => e.saturating_sub(1)..e,
        RuleKind::Always => 0..0,
    }
}

/// The first page of the window ending at a `len`-token request's prompt
/// end, for a [`RuleKind::PromptEndWindow`]; 0 for every other kind.
fn prompt_end_start(kind: RuleKind, len: u32) -> u32 {
    match kind {
        RuleKind::PromptEndWindow { tokens, page } => len.saturating_sub(tokens) / page,
        _ => 0,
    }
}

/// Whether `rule` accepts endpoint `e` of a `len`-token request, given
/// per-page residency of its leaf.
fn accepts(kind: RuleKind, e: u32, len: u32, resident: &[bool]) -> bool {
    if e == 0 {
        return true;
    }
    match kind {
        RuleKind::Always => true,
        RuleKind::Full
        | RuleKind::Window { .. }
        | RuleKind::PromptEndWindow { .. }
        | RuleKind::Recurrent => {
            let range = needed_range(kind, e, len);
            range
                .into_iter()
                .all(|p| resident.get(p as usize).copied().unwrap_or(false))
        }
    }
}

/// The deepest endpoint `<= cap` of a `len`-token request accepted by every
/// leaf. Full leaves first bound the contiguous prefix; a single pass then
/// checks every remaining endpoint using window run lengths instead of
/// rescanning window ranges. A prompt-end window reads no page below its
/// start, so when only full and prompt-end windows bound the hit the pass
/// starts at the lowest such start: O(window) pages, not O(cap).
#[must_use]
pub fn joint_hit<F: Fn(LeafId, u32) -> bool + ?Sized>(
    rules: &[LeafRule],
    cap: u32,
    len: u32,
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
    let starts: SmallVec<[u32; MAX_LEAVES]> = rules
        .iter()
        .map(|r| prompt_end_start(r.kind, len))
        .collect();
    // Every endpoint up to the lowest start of a leaf that bounds the hit
    // is accepted: full leaves hold it and prompt-end windows need nothing.
    let lo = (rules.iter().zip(&starts))
        .filter(|(r, _)| !matches!(r.kind, RuleKind::Full | RuleKind::Always))
        .map(|(_, &start)| start)
        .min()
        .unwrap_or(0)
        .min(cap);
    let mut runs: SmallVec<[u32; MAX_LEAVES]> = SmallVec::from_elem(0, rules.len());
    let mut best = lo;
    for p in lo..cap {
        let endpoint = p + 1;
        let mut accepted = true;
        for ((rule, run), &start) in rules.iter().zip(&mut runs).zip(&starts) {
            match rule.kind {
                RuleKind::Window { pages } => {
                    *run = if resident(rule.leaf, p) { *run + 1 } else { 0 };
                    accepted &= *run >= pages.min(endpoint);
                }
                // The run counts from `start`, so it covers `[start, endpoint)`
                // only when no page there is missing.
                RuleKind::PromptEndWindow { .. } if p >= start => {
                    *run = if resident(rule.leaf, p) { *run + 1 } else { 0 };
                    accepted &= *run > p - start;
                }
                RuleKind::Recurrent => accepted &= resident(rule.leaf, p),
                RuleKind::Full | RuleKind::Always | RuleKind::PromptEndWindow { .. } => {}
            }
        }
        if accepted {
            best = endpoint;
        }
    }
    best
}

/// The leaf that holds the joint hit of a `len`-token request below what its
/// full-attention leaves hold, with the pages it costs: how much deeper
/// [`joint_hit`] reaches, up to the full leaves' own hit, when that leaf's
/// rule alone accepts every page. Only a leaf that does not anchor the hit
/// (a window, prompt-end window or recurrent leaf) is charged. `None` when the
/// plan has no full leaf, when the joint hit reaches the full leaves' own, or
/// when no single leaf holds it back.
#[must_use]
pub fn capping_leaf<F: Fn(LeafId, u32) -> bool + ?Sized>(
    rules: &[LeafRule],
    cap: u32,
    len: u32,
    resident: &F,
) -> Option<(LeafId, u32)> {
    let full: SmallVec<[LeafRule; MAX_LEAVES]> = rules
        .iter()
        .filter(|r| r.kind == RuleKind::Full)
        .copied()
        .collect();
    if full.is_empty() {
        return None;
    }
    let anchored = joint_hit(&full, cap, len, resident);
    let hit = joint_hit(rules, anchored, len, resident);
    if hit >= anchored {
        return None;
    }
    let mut without: SmallVec<[LeafRule; MAX_LEAVES]> = rules.iter().copied().collect();
    let mut best: Option<(LeafId, u32)> = None;
    for i in 0..rules.len() {
        if matches!(rules[i].kind, RuleKind::Full | RuleKind::Always) {
            continue;
        }
        without[i].kind = RuleKind::Always;
        let lost = joint_hit(&without, anchored, len, resident) - hit;
        without[i].kind = rules[i].kind;
        if lost > best.map_or(0, |(_, l)| l) {
            best = Some((rules[i].leaf, lost));
        }
    }
    best
}

/// Reference implementation for tests: the deepest endpoint of a `len`-token
/// request every leaf accepts, by trying them all.
#[must_use]
pub fn brute_force_hit(
    rules: &[LeafRule],
    cap: u32,
    len: u32,
    resident: &dyn Fn(LeafId, u32) -> bool,
) -> u32 {
    (0..=cap)
        .rev()
        .find(|e| {
            rules.iter().all(|r| {
                let t: Vec<bool> = (0..cap).map(|p| resident(r.leaf, p)).collect();
                accepts(r.kind, *e, len, &t)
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
    fn end_win(l: u16, tokens: u32, page: u32) -> LeafRule {
        LeafRule {
            leaf: LeafId(l),
            kind: RuleKind::PromptEndWindow { tokens, page },
        }
    }
    fn resident(set: &[(u16, u32)]) -> impl Fn(LeafId, u32) -> bool + use<> {
        let s: HashSet<(u16, u32)> = set.iter().copied().collect();
        move |l, p| s.contains(&(l.0, p))
    }

    #[test]
    fn full_leaf_hits_its_resident_run() {
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 4)]);
        assert_eq!(joint_hit(&[full(0)], 6, 0, &r), 3);
        assert_eq!(joint_hit(&[full(0)], 2, 0, &r), 2, "capped");
        assert_eq!(joint_hit(&[full(0)], 6, 0, &resident(&[])), 0);
    }

    #[test]
    fn two_full_leaves_take_the_min_run() {
        let r = resident(&[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]);
        assert_eq!(joint_hit(&[full(0), full(1)], 5, 0, &r), 2);
    }

    #[test]
    fn window_leaf_needs_its_tail_only() {
        // window of 2 pages: endpoint 5 needs pages 3,4 resident.
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (1, 4)]);
        assert_eq!(joint_hit(&[full(0), win(1, 2)], 5, 0, &r), 5);
        // window tail missing page 4: endpoint 5 rejected, 4 needs pages 2,3.
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 3)]);
        assert_eq!(joint_hit(&[full(0), win(1, 2)], 5, 0, &r), 0);
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3)]);
        assert_eq!(joint_hit(&[full(0), win(1, 2)], 5, 0, &r), 4);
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
        let got = joint_hit(&rules, 6, 0, &r);
        assert_eq!(got, brute_force_hit(&rules, 6, 0, &r));
        assert_eq!(got, 0);
        // the single-pass min of per-leaf deepest endpoints would have answered 5 or 3
        let a = (0..=6u32).rev().find(|e| {
            let t: Vec<bool> = (0..6).map(|p| r(LeafId(1), p)).collect();
            accepts(RuleKind::Window { pages: 2 }, *e, 0, &t)
        });
        assert_eq!(a, Some(6));
    }

    #[test]
    fn recurrent_lands_exactly_on_a_rung() {
        // KV through 8, rungs at 4 (page 3) and 6 (page 5).
        let cells: Vec<(u16, u32)> = (0..8).map(|p| (0u16, p)).chain([(1, 3), (1, 5)]).collect();
        let r = resident(&cells);
        assert_eq!(joint_hit(&[full(0), rec(1)], 8, 0, &r), 6);
        assert_eq!(joint_hit(&[full(0), rec(1)], 5, 0, &r), 4);
        assert_eq!(
            joint_hit(&[full(0), rec(1)], 3, 0, &r),
            0,
            "zero state at depth 0"
        );
    }

    #[test]
    fn a_prompt_end_window_needs_only_what_the_prompt_end_reads() {
        // A 32-token window of 16-token pages. A 164-token prompt reads the
        // window from token 132, page 8: a 10-page hit needs pages 8 and 9.
        let kv: Vec<(u16, u32)> = (0..10).map(|p| (0, p)).collect();
        let with = |draft: &[u32]| {
            let cells: Vec<(u16, u32)> = kv
                .iter()
                .copied()
                .chain(draft.iter().map(|&p| (1, p)))
                .collect();
            resident(&cells)
        };
        let rules = [full(0), end_win(1, 32, 16)];
        assert_eq!(joint_hit(&rules, 10, 164, &with(&[8, 9])), 10);
        // Without page 8 the hit stops where the prompt end starts reading.
        assert_eq!(joint_hit(&rules, 10, 164, &with(&[9])), 8);
        // A prompt that ends a window past the hit needs no page of it.
        assert_eq!(joint_hit(&rules, 10, 200, &with(&[])), 10);
        assert_eq!(needed_range(rules[1].kind, 10, 164), 8..10);
        assert_eq!(needed_range(rules[1].kind, 10, 200), 10..10);
        assert_eq!(needed_range(rules[1].kind, 6, 164), 6..6);
    }

    #[test]
    fn a_missing_draft_window_page_is_charged_to_the_draft_leaf() {
        // Target pages 0..10 resident; the drafter's prompt-end window of a
        // 164-token prompt reads pages 8 and 9, and page 8 is gone.
        let cells: Vec<(u16, u32)> = (0..10).map(|p| (0, p)).chain([(1, 9)]).collect();
        let r = resident(&cells);
        let rules = [full(0), end_win(1, 32, 16)];
        assert_eq!(joint_hit(&rules, 10, 164, &r), 8);
        assert_eq!(capping_leaf(&rules, 10, 164, &r), Some((LeafId(1), 2)));
        // A short target run caps the hit itself: nothing is lost to a leaf.
        let cells: Vec<(u16, u32)> = (0..6).map(|p| (0, p)).chain([(1, 8), (1, 9)]).collect();
        assert_eq!(capping_leaf(&rules, 10, 164, &resident(&cells)), None);
        // Nor on a cold miss.
        assert_eq!(capping_leaf(&rules, 10, 164, &resident(&[])), None);
        // A hit that reaches the cap lost nothing.
        let cells: Vec<(u16, u32)> = (0..10).map(|p| (0, p)).chain([(1, 8), (1, 9)]).collect();
        assert_eq!(capping_leaf(&rules, 10, 164, &resident(&cells)), None);
    }

    #[test]
    fn two_windows_missing_the_same_page_cap_the_hit_together() {
        let r = resident(&[(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 0)]);
        let rules = [full(0), win(1, 2), win(2, 2)];
        assert_eq!(joint_hit(&rules, 4, 0, &r), 1);
        assert_eq!(capping_leaf(&rules, 4, 0, &r), None);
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
        assert_eq!(joint_hit(&rules, 4, 0, &r), 2);
    }

    #[test]
    fn no_full_leaf_starts_from_the_cap() {
        let r = resident(&[(1, 2), (1, 3)]);
        assert_eq!(joint_hit(&[win(1, 2)], 4, 0, &r), 4);
    }

    #[test]
    fn streaming_hits_match_the_reference_for_all_small_residency_masks() {
        let cases = [
            vec![full(0), win(1, 2), rec(2)],
            vec![win(0, 2), win(1, 3), win(2, 0)],
            vec![full(0), full(1), win(2, 2)],
            vec![full(0), end_win(1, 2, 1), rec(2)],
            vec![full(0), end_win(1, 3, 1), win(2, 2)],
            vec![end_win(0, 2, 1), end_win(1, 3, 1), full(2)],
        ];
        for bits in 0..1u32 << 12 {
            let present =
                |leaf: LeafId, page: u32| bits & (1 << (u32::from(leaf.0) * 4 + page)) != 0;
            for rules in &cases {
                for len in 0..8 {
                    assert_eq!(
                        joint_hit(rules, 4, len, &present),
                        brute_force_hit(rules, 4, len, &present)
                    );
                }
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
            joint_hit(&[full(0), win(1, 2048), rec(2)], 8192, 0, &present),
            4096
        );
        assert_eq!(calls.get(), 4097 + 2 * 4096);
        calls.set(0);
        assert_eq!(joint_hit(&[full(0)], 8192, 0, &present), 4096);
        assert_eq!(calls.get(), 4097);
        // A prompt-end window reads only the pages from its start up.
        calls.set(0);
        assert_eq!(
            joint_hit(&[full(0), end_win(1, 2048, 1)], 8192, 4196, &present),
            4096
        );
        assert_eq!(calls.get(), 4097 + (4096 - 2148));
    }

    #[test]
    fn needed_ranges() {
        assert_eq!(needed_range(RuleKind::Full, 4, 0), 0..4);
        assert_eq!(needed_range(RuleKind::Window { pages: 3 }, 2, 0), 0..2);
        assert_eq!(needed_range(RuleKind::Window { pages: 3 }, 9, 0), 6..9);
        assert_eq!(needed_range(RuleKind::Recurrent, 5, 0), 4..5);
        assert_eq!(needed_range(RuleKind::Recurrent, 0, 0), 0..0);
    }
}
