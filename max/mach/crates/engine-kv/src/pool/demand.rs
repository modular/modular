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
//! Demand queries: what the scheduler asks the pool to price (design 3.13,
//! 9.4 decision I5).
//!
//! The decode reserve is the headroom a running row needs to take its next
//! step without growing into an `Oom`: per `Full` leaf the pages the step
//! crosses into (one when the last page is full, `ceil((K+1)/page)` under
//! speculation, `ceil(2(K+1)/page)` under overlap), one turnover page per
//! `Window` leaf, and nothing for recurrent and scratch leaves (their pages
//! are taken at admission).

use super::{
    DECODE_RESERVE_PAGES, Demand, Engine,
    spec::{LeafKind, ReqId},
};

/// Speculative decode width: `k` draft tokens verify `k + 1` rows; under
/// overlap one more batch is in flight, so the width doubles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecWidth {
    pub k: u32,
    pub overlap: bool,
    /// Positions the drafter writes past the verify.
    pub reach: u32,
}

impl SpecWidth {
    /// Tokens one step may append: `K + 1`, or `2 (K + 1)` under overlap,
    /// plus the drafter's reach.
    #[must_use]
    pub fn tokens(self) -> u32 {
        (self.k + 1) * if self.overlap { 2 } else { 1 } + self.reach
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemandQuery {
    /// A new request: first chunk through `through` after `hit_pages`; with
    /// `reserve`, plus the decode reserve of its first decode step.
    Admit {
        through: u32,
        hit_pages: u32,
        reserve: bool,
    },
    /// What `grow(id, through, min_q)` would allocate.
    Grow { id: ReqId, through: u32, min_q: u32 },
    /// The decode reserve of a running row holding `cache_len` tokens.
    Decode {
        id: ReqId,
        cache_len: u32,
        spec: Option<SpecWidth>,
    },
}

impl Engine {
    /// Price `q`. A request the pool does not know costs nothing.
    #[must_use]
    pub fn demand_for(&self, q: &DemandQuery) -> Demand {
        match *q {
            DemandQuery::Admit {
                through,
                hit_pages,
                reserve,
            } => self.demand_for_admit(through, hit_pages, reserve),
            DemandQuery::Grow { id, through, min_q } => {
                let mut d = Demand::zeros(self.plan.leaves.len());
                if let Some(req) = self.reqs.get(&id) {
                    for (leaf, holes) in self.grow_holes(req, through, min_q) {
                        d.add(leaf, u32::try_from(holes.len()).expect("hole count"));
                    }
                }
                d
            }
            DemandQuery::Decode {
                id,
                cache_len,
                spec,
            } => self.decode_reserve(id, cache_len, spec),
        }
    }

    fn decode_reserve(&self, id: ReqId, cache_len: u32, spec: Option<SpecWidth>) -> Demand {
        let mut d = Demand::zeros(self.plan.leaves.len());
        let Some(req) = self.reqs.get(&id) else {
            return d;
        };
        let page = self.plan.page_size;
        let width = spec.map_or(1, SpecWidth::tokens);
        let through = (cache_len + width).min(self.plan.max_seq_len);
        let need_pages = through.div_ceil(page);
        for l in &self.plan.leaves {
            let slots = &req.slots[l.id.index()];
            // Pages the leaf already holds, to the top of its slot table.
            let top = slots
                .pages
                .iter()
                .rposition(|p| !p.is_null())
                .map_or(0, |i| u32::try_from(i + 1).expect("page index"));
            let crossing = need_pages.saturating_sub(top);
            let n = match l.class.kind() {
                LeafKind::Full => crossing,
                // One turnover page even before the step crosses a boundary.
                LeafKind::Window { .. } => crossing.max(DECODE_RESERVE_PAGES),
                LeafKind::Recurrent | LeafKind::Scratch | LeafKind::Embedding => 0,
            };
            d.add(l.id, n);
        }
        d
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::*;
    use crate::pool::{
        spec::{LeafId, LittleId},
        testing::{Sim, TestSpec, family_prompt},
    };

    const PAGE: usize = 16;

    fn spec() -> TestSpec {
        TestSpec::new()
            .full("kv", 2)
            .window("w", 32, 1)
            .recurrent("rec", 1)
            .scratch("ring", 1)
    }

    #[test]
    fn decode_reserve_is_one_page_only_when_the_last_page_is_full() {
        let mut s = Sim::new(&spec(), 80);
        let t = family_prompt(1, usize::MAX / 2, 0, 3 * PAGE + 5);
        s.admit(ReqId(1), &t, &[], 3 * PAGE as u32 + 5).unwrap();
        let (kv, w, rec, ring) = (LeafId(0), LeafId(1), LeafId(2), LeafId(3));
        // 53 tokens held in 4 pages: the next token fits the last page.
        let d = s.eng.demand_for(&DemandQuery::Decode {
            id: ReqId(1),
            cache_len: 53,
            spec: None,
        });
        assert_eq!((d.get(kv), d.get(rec), d.get(ring)), (0, 0, 0));
        assert_eq!(d.get(w), 1, "a turnover page per window leaf");
        // 64 tokens fill the 4 pages: the next token needs a fifth.
        let d = s.eng.demand_for(&DemandQuery::Decode {
            id: ReqId(1),
            cache_len: 64,
            spec: None,
        });
        assert_eq!(d.get(kv), 1);
        assert_eq!(d.get(w), 1);
    }

    #[test]
    fn spec_width_widens_the_reserve_and_overlap_doubles_it() {
        let mut s = Sim::new(&spec(), 80);
        let t = family_prompt(2, usize::MAX / 2, 0, 2 * PAGE);
        s.admit(ReqId(1), &t, &[], 2 * PAGE as u32).unwrap();
        let kv = LeafId(0);
        let at = |spec| {
            s.eng
                .demand_for(&DemandQuery::Decode {
                    id: ReqId(1),
                    cache_len: 32,
                    spec: Some(spec),
                })
                .get(kv)
        };
        // 2 pages held, 32 tokens in them: K = 7 verifies 8 rows = 1 page.
        assert_eq!(
            at(SpecWidth {
                k: 7,
                overlap: false,
                reach: 0,
            }),
            1
        );
        // Overlap doubles the width to 16 tokens = 1 page; K = 8 gives 18 = 2.
        assert_eq!(
            at(SpecWidth {
                k: 7,
                overlap: true,
                reach: 0,
            }),
            1
        );
        assert_eq!(
            at(SpecWidth {
                k: 8,
                overlap: true,
                reach: 0,
            }),
            2
        );
    }

    #[test]
    fn the_draft_loop_reach_widens_the_reserve_past_the_verify() {
        let w = |k, overlap, reach| SpecWidth { k, overlap, reach };
        assert_eq!(w(3, false, 2).tokens(), 6);
        assert_eq!(w(3, true, 2).tokens(), 10);
        assert_eq!(w(3, true, 0).tokens(), 8);

        let mut s = Sim::new(&spec(), 80);
        let t = family_prompt(3, usize::MAX / 2, 0, 2 * PAGE);
        s.admit(ReqId(1), &t, &[], 2 * PAGE as u32).unwrap();
        let kv = LeafId(0);
        let at = |spec| {
            s.eng
                .demand_for(&DemandQuery::Decode {
                    id: ReqId(1),
                    cache_len: 32,
                    spec: Some(spec),
                })
                .get(kv)
        };
        // The verify fits the next page; the draft loop's writes cross into a second.
        assert_eq!(at(w(9, false, 0)), 1);
        assert_eq!(at(w(9, false, 8)), 2);
        assert_eq!(at(w(7, true, 0)), 1);
        assert_eq!(at(w(7, true, 6)), 2);
    }

    /// The decode fast path's contract: a grow its reach covers allocates
    /// nothing, reclaims nothing and moves no slot, across full and window
    /// leaves (recurrent and scratch ones are never grown); a grow past the
    /// reach of the full leaf takes a page.
    #[test]
    fn a_grow_the_reach_covers_changes_nothing() {
        let mut s = Sim::new(&spec(), 200);
        let t = family_prompt(4, usize::MAX / 2, 0, 8 * PAGE);
        let start = 3 * PAGE as u32 + 5;
        s.admit(ReqId(1), &t, &[], start).unwrap();
        let slots = |s: &Sim| -> Vec<(Vec<LittleId>, u32, u32)> {
            s.eng
                .request(ReqId(1))
                .unwrap()
                .slots
                .iter()
                .map(|l| (l.pages.clone(), l.lo, l.reclaimed))
                .collect()
        };
        let (mut covered, mut crossed) = (0, 0);
        for q in start..start + 10 * PAGE as u32 {
            let reach = s.eng.grow_reach(ReqId(1)).unwrap();
            let before = (s.eng.usage(), slots(&s));
            s.eng.grow(ReqId(1), q + 1, q).unwrap();
            if reach.covers(q + 1, q) {
                covered += 1;
                assert_eq!((s.eng.usage(), slots(&s)), before, "covered grow at {q}");
            } else if q + 1 > reach.through {
                crossed += 1;
                let held = |u: &crate::pool::accounting::Usage| u.leaves[0].active;
                assert!(held(&s.eng.usage()) > held(&before.0), "crossing at {q}");
            }
        }
        assert!(
            covered > 0 && crossed > 0,
            "{covered} covered, {crossed} crossed"
        );
        assert_eq!(s.eng.grow_reach(ReqId(9)), None, "an unknown request");
    }

    /// The commit fast path's contract: a commit short of the reach publishes
    /// nothing and moves no key, and the reach is always 0 for a pool with
    /// recurrent rungs to retire.
    #[test]
    fn a_commit_short_of_the_reach_changes_nothing() {
        let mut s = Sim::new(&TestSpec::new().full("kv", 2), 80);
        let t = family_prompt(5, usize::MAX / 2, 0, 8 * PAGE);
        let prompt = 2 * PAGE + 3;
        s.admit(ReqId(1), &t[..prompt], &[], prompt as u32).unwrap();
        s.eng.commit(ReqId(1), &t[..prompt], prompt as u32);
        let state = |s: &Sim| {
            let r = s.eng.request(ReqId(1)).unwrap();
            let published: Vec<Vec<bool>> = r.slots.iter().map(|l| l.published.clone()).collect();
            (s.eng.usage(), r.keys.len(), r.commit_lo, published)
        };
        let (mut skipped, mut published) = (0, 0);
        // Decode: each step computes one more token of `t`.
        for c in prompt as u32..6 * PAGE as u32 {
            s.eng.grow(ReqId(1), c + 1, c).unwrap();
            let reach = s.eng.commit_reach(ReqId(1));
            let before = state(&s);
            s.eng.commit(ReqId(1), &t[..=c as usize], c);
            if c < reach {
                skipped += 1;
                assert_eq!(state(&s), before, "commit at {c} under reach {reach}");
            } else if state(&s).2 > before.2 {
                published += 1;
            }
        }
        assert!(
            skipped > 0 && published > 0,
            "{skipped} skipped, {published} published"
        );
        let mut s = Sim::new(&spec(), 80);
        s.admit(ReqId(1), &t, &[], 2 * PAGE as u32).unwrap();
        s.eng.commit(ReqId(1), &t, 2 * PAGE as u32);
        assert_eq!(
            s.eng.commit_reach(ReqId(1)),
            0,
            "recurrent rungs retire every forward"
        );
    }

    #[test]
    fn grow_demand_matches_what_grow_allocates() {
        let mut s = Sim::new(&spec(), 80);
        let t = family_prompt(3, usize::MAX / 2, 0, 6 * PAGE);
        s.admit(ReqId(1), &t, &[], 2 * PAGE as u32).unwrap();
        let before = s.eng.usage();
        let d = s.eng.demand_for(&DemandQuery::Grow {
            id: ReqId(1),
            through: 5 * PAGE as u32,
            min_q: 2 * PAGE as u32,
        });
        s.eng
            .grow(ReqId(1), 5 * PAGE as u32, 2 * PAGE as u32)
            .unwrap();
        let after = s.eng.usage();
        for l in [LeafId(0), LeafId(1)] {
            let held = |u: &crate::pool::accounting::Usage| u.leaves[l.index()].active;
            assert_eq!(held(&after) - held(&before), u64::from(d.get(l)), "{l:?}");
        }
        assert_eq!(d.get(LeafId(0)), 3, "pages 2..5 of the full leaf");
        // An unknown request costs nothing.
        let none = s.eng.demand_for(&DemandQuery::Grow {
            id: ReqId(9),
            through: 64,
            min_q: 0,
        });
        assert!(none.is_zero());
    }

    #[test]
    fn grown_admit_demand_matches_what_admit_then_grow_holds() {
        // Queries from page 11 start the 32-token window at page 9, so the grow
        // reclaims the window page the admission took.
        let mut s = Sim::new(&spec(), 80);
        let (through, min_q) = (12 * PAGE as u32, 11 * PAGE as u32);
        let t = family_prompt(4, usize::MAX / 2, 0, 12 * PAGE);
        let d = s.eng.demand_for_grown_admit(through, min_q, false);
        let before = s.eng.usage();
        s.admit(ReqId(1), &t, &[], 1).unwrap();
        s.eng.grow(ReqId(1), through, min_q).unwrap();
        let after = s.eng.usage();
        for l in [LeafId(0), LeafId(1), LeafId(2), LeafId(3)] {
            let held = |u: &crate::pool::accounting::Usage| u.leaves[l.index()].active;
            assert_eq!(held(&after) - held(&before), u64::from(d.get(l)), "{l:?}");
        }
        assert_eq!(d.get(LeafId(1)), 3, "window pages 9..12");
        let gate = s.eng.demand_for_grown_admit(through, min_q, true);
        assert_eq!(
            gate.get(LeafId(2)),
            2,
            "live and successor, as admission prices"
        );
    }
}
