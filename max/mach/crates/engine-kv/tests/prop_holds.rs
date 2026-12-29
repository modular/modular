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
//! Property: prompt checkpoint holds are priced exactly. At random points of
//! random runs (shared prompts, so holds share pages; decode, finish,
//! preempt, lease drops, fresh prompts), every fit verdict and admission gate
//! equals the verdict of the same pool with every hold dropped, and a yes
//! allocates or admits.
//!
//! Case count: `PROPTEST_CASES` (default 256).
#![allow(clippy::cast_possible_truncation)]

use std::collections::HashSet;

use engine_kv::pool::{
    Admit, AdmitCtx, Demand, Engine,
    request::Release,
    spec::{LeafId, ReqId},
    testing::{Sim, TestSpec, alloc_in_order, family_prompt, orders},
};
use proptest::{prelude::*, test_runner::FileFailurePersistence};

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}

/// A full leaf and a 32-token window: prompts of 8 pages and more hold the
/// two window pages their checkpoint reads.
fn windowed() -> TestSpec {
    TestSpec::new().full("kv", 1).window("w", 32, 1)
}

/// A full leaf and a coupled conv + state pair: prompts of 12 pages and more
/// hold their prompt-end rung.
fn hybrid() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_seq_len(1024)
}

fn one_leaf(e: &Engine, leaf: usize, n: u32) -> Demand {
    let mut d = Demand::zeros(e.plan().leaves.len());
    d.add(LeafId(leaf as u16), n);
    d
}

/// The fewest `leaf` pages `e` cannot fit, by bisection.
fn edge(e: &Engine, leaf: usize) -> u32 {
    let fits = |n: u32| e.can_satisfy(&one_leaf(e, leaf, n));
    let (mut lo, mut hi) = (0u32, 1u32);
    while fits(hi) {
        lo = hi;
        hi *= 2;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// The engine's verdict on every demand at the edge of each leaf, and on
/// `mix` (fractions of those edges across leaves), is the verdict of the pool
/// with every hold dropped, and a yes allocates. So are its admission gate
/// and admission on a next turn of each prompt family, which hits the held
/// checkpoint itself.
fn verdicts_match_dropped(e: &Engine, mix: &[u8]) -> Result<(), TestCaseError> {
    let mut dropped = e.clone();
    dropped.drop_all_holds();
    let n = e.plan().leaves.len();
    let edges: Vec<u32> = (0..n).map(|l| edge(&dropped, l)).collect();
    let mut demands = Vec::new();
    for (l, &x) in edges.iter().enumerate() {
        demands.push(one_leaf(e, l, x - 1));
        demands.push(one_leaf(e, l, x));
    }
    let mut d = Demand::zeros(n);
    for (l, &x) in edges.iter().enumerate() {
        d.add(LeafId(l as u16), x * u32::from(mix[l % mix.len()]) / 255);
    }
    demands.push(d);
    for d in &demands {
        let want = dropped.can_satisfy(d);
        prop_assert_eq!(e.can_satisfy(d), want, "demand {:?}", d.pages);
        if want {
            let (spec, rev) = orders(d);
            prop_assert!(
                alloc_in_order(e, d, &spec),
                "a yes allocates: {:?}",
                d.pages
            );
            prop_assert!(alloc_in_order(e, d, &rev), "in any order: {:?}", d.pages);
        }
    }
    let page = e.plan().page_size as usize;
    for fam in 0..3u64 {
        let pages = 12 + fam as usize + 2;
        let next = family_prompt(980 + fam, usize::MAX / 2, 0, pages * page + 3);
        let a = Admit {
            id: ReqId(99),
            tokens: &next,
            media: &[],
            through: next.len() as u32,
            presence: None,
            peer: None,
        };
        let want = dropped.admit_fits(&a, &AdmitCtx::default());
        prop_assert_eq!(
            e.admit_fits(&a, &AdmitCtx::default()),
            want,
            "family {}",
            fam
        );
        // The gate alone is not exact on a hybrid plan (it can say yes where
        // the admission refuses), with or without holds: compare outcomes.
        let got = e.clone().try_admit(&a, AdmitCtx::default()).is_ok();
        let base = dropped.clone().try_admit(&a, AdmitCtx::default()).is_ok();
        prop_assert_eq!(got, base, "admission outcome: family {}", fam);
    }
    Ok(())
}

/// What one run reached: a page two requests hold, a hold that gave way.
#[derive(Default)]
struct Reached {
    shared: bool,
    given_way: bool,
}

/// One random run on the hybrid or the windowed plan, checked after every
/// op. Ops: admit and prefill a prompt of one of three families (identical
/// prompts share their checkpoint), decode, finish, preempt, drop leases,
/// admit a fresh prompt (pressure that makes holds give way).
fn run_case(
    hybrid_plan: bool,
    m: u64,
    ops: &[(u8, u8, u8, u8)],
    mix: &[u8],
) -> Result<Reached, TestCaseError> {
    let (spec, m) = if hybrid_plan {
        (hybrid(), 48 + m)
    } else {
        (windowed(), 30 + m)
    };
    let mut s = Sim::new(&spec, m);
    let page = s.eng.plan().page_size as usize;
    let mut running = HashSet::new();
    let mut reached = Reached::default();
    for (k, &(op, who, fam, n)) in ops.iter().enumerate() {
        let id = ReqId(u64::from(who) + 1);
        match op {
            0 | 1 | 6 if !running.contains(&id) => {
                let t = if op == 6 {
                    family_prompt(
                        7000 + k as u64,
                        0,
                        k as u64,
                        (4 + usize::from(n) % 10) * page,
                    )
                } else {
                    let pages = 12 + usize::from(fam);
                    family_prompt(980 + u64::from(fam), usize::MAX / 2, 0, pages * page + 5)
                };
                if s.admit(id, &t, &[], t.len() as u32).is_ok() {
                    running.insert(id);
                    s.prefill(id, t.len() as u32).ok();
                }
            }
            0..=2 if running.contains(&id) => {
                for _ in 0..=n % 24 {
                    if s.decode(id, 1).is_err() {
                        break;
                    }
                }
            }
            3 if running.remove(&id) => {
                s.release(id, Release::Finish);
            }
            4 if running.remove(&id) => {
                s.preempt(id);
            }
            5 => s.drop_all_leases(),
            _ => {}
        }
        s.check()
            .map_err(|v| TestCaseError::fail(format!("{v:?}")))?;
        verdicts_match_dropped(&s.eng, mix)?;
        let held = s.eng.held_list();
        reached.shared |= held
            .iter()
            .any(|(r, l, p)| held.iter().any(|(q, k, x)| q != r && k == l && x == p));
    }
    reached.given_way = s.eng.stats().checkpoint_holds_given_way > 0;
    Ok(reached)
}

/// The random runs are not vacuous: a fixed set of them reaches a page two
/// requests hold, and a hold that gives way.
#[test]
fn the_runs_reach_shared_holds_and_give_way() {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = |k: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % k
    };
    let (mut shared, mut given_way) = (0, 0);
    for case in 0..64 {
        let ops: Vec<(u8, u8, u8, u8)> = (0..40)
            .map(|_| (next(7) as u8, next(6) as u8, next(3) as u8, next(64) as u8))
            .collect();
        let r = run_case(case % 2 == 0, next(50), &ops, &[next(256) as u8])
            .unwrap_or_else(|e| panic!("case {case}: {e}"));
        shared += usize::from(r.shared);
        given_way += usize::from(r.given_way);
    }
    assert!(shared > 0, "no run reached a page two requests hold");
    assert!(given_way > 0, "no run reached a hold giving way");
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/prop_holds.proptest-regressions"
        )))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn fit_equals_the_pool_with_holds_dropped(
        hybrid_plan in any::<bool>(),
        m in 0u64..50,
        ops in prop::collection::vec((0u8..7, 0u8..6, 0u8..3, 0u8..64), 10..60),
        mix in prop::collection::vec(any::<u8>(), 1..4),
    ) {
        run_case(hybrid_plan, m, &ops, &mix)?;
    }
}
