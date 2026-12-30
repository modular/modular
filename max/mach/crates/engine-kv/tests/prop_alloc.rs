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
//! Property: admission accounting is exact. On random
//! pool states (partial tail pages, live and released requests, evictable pages
//! with free slots) a `can_satisfy` yes allocates in spec order, reverse order
//! and a random interleaving, and on tiny pools `can_satisfy` equals a
//! brute-force search over every physical way of getting the pages.
//!
//! Case count: `PROPTEST_CASES` (default 256).
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::collections::HashSet;

use engine_kv::pool::{
    Demand,
    request::Release,
    spec::ReqId,
    testing::{
        Sim, TestSpec, alloc_in_order, family_prompt, huge_snapshot, min_huge_pages, orders,
        shuffled,
    },
};
use proptest::{prelude::*, test_runner::FileFailurePersistence};

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}

fn demand(v: &[u32]) -> Demand {
    Demand {
        pages: v.iter().copied().collect(),
    }
}

/// A pool state built from random admissions, partial tail pages, live and
/// released requests: evictable pages with free slots, pins aside.
fn build_state(ts: &TestSpec, m: u64, ops: &[(u8, u8, u8, u8)]) -> Sim {
    let mut s = Sim::new(ts, m);
    let page = s.eng.plan().page_size as usize;
    let max = s.eng.plan().max_seq_len as usize;
    for (k, (fam, shared, len, act)) in ops.iter().enumerate() {
        let id = ReqId(1 + k as u64);
        let total = 1 + usize::from(*len) % (max - 8);
        let t = family_prompt(
            u64::from(*fam % 3),
            page * usize::from(*shared % 3),
            7000 + k as u64,
            total,
        );
        let through = (2 * page).min(total) as u32;
        if s.admit(id, &t, &[], through).is_err() {
            continue;
        }
        match act % 4 {
            0 => {
                s.prefill(id, 2 * page as u32).ok();
                s.release(id, Release::Finish);
            }
            1 => {
                s.prefill(id, 2 * page as u32).ok();
            }
            2 => {
                s.prefill(id, 2 * page as u32).ok();
                s.release(id, Release::Cancel);
            }
            _ => {}
        }
        if act & 4 != 0 {
            s.drop_all_leases();
        }
    }
    s.drop_all_leases();
    s
}

fn zoo_spec(i: u8) -> TestSpec {
    match i % 3 {
        0 => TestSpec::new().full("a", 1).full("b", 4).max_seq_len(112),
        1 => TestSpec::new()
            .full("a", 1)
            .full("b", 2)
            .full("c", 4)
            .max_seq_len(112),
        _ => TestSpec::new().full("a", 2).full("b", 3).max_seq_len(112),
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: cases(), failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_alloc.proptest-regressions")))), ..ProptestConfig::default() })]

    /// `can_satisfy` yes implies the allocation succeeds, in spec order, in
    /// reverse order and in a random interleaving, on random pool states.
    #[test]
    fn a_promised_demand_allocates_in_any_order(
        spec in 0u8..3,
        extra_m in 0u64..8,
        ops in proptest::collection::vec((0u8..3, 0u8..3, 0u8..120, 0u8..8), 1..9),
        pages in proptest::collection::vec(0u32..14, 3),
        seed in any::<u64>(),
    ) {
        let ts = zoo_spec(spec);
        let n = ts.spec().leaves.len();
        let s = build_state(&ts, min_huge_pages(&ts) + extra_m, &ops);
        let d = demand(&pages[..n]);
        if s.eng.can_satisfy(&d) {
            let (fwd, rev) = orders(&d);
            prop_assert!(alloc_in_order(&s.eng, &d, &fwd), "spec order {:?}", s.eng.usage());
            prop_assert!(alloc_in_order(&s.eng, &d, &rev), "reverse order {:?}", s.eng.usage());
            let mixed = shuffled(fwd, seed);
            prop_assert!(alloc_in_order(&s.eng, &d, &mixed), "interleaved {:?}", s.eng.usage());
        }
    }
}

// ---- brute force on tiny pools ------------------------------------------------

type Page = (Option<u8>, u8, u8, u8); // (leaf, held, cached, free)

/// Whether some sequence of physical moves allocates `need` (little pages per
/// leaf): take a free slot of a typed page, evict a cached page, or retype a
/// page without held pages. The independent oracle for `can_satisfy`.
fn brute(
    pages: &mut Vec<Page>,
    need: &mut Vec<u32>,
    ratios: &[u8],
    seen: &mut HashSet<(Vec<Page>, Vec<u32>)>,
) -> bool {
    if need.iter().all(|n| *n == 0) {
        return true;
    }
    let mut key = pages.clone();
    key.sort_unstable();
    if !seen.insert((key, need.clone())) {
        return false;
    }
    let norm = |p: &mut Page| {
        if p.1 == 0 && p.2 == 0 {
            *p = (None, 0, 0, 0);
        }
    };
    for i in 0..pages.len() {
        let old = pages[i];
        for l in 0..need.len() {
            if need[l] == 0 {
                continue;
            }
            let leaf = l as u8;
            if old.0 == Some(leaf) && old.3 > 0 {
                pages[i] = (old.0, old.1 + 1, old.2, old.3 - 1);
                need[l] -= 1;
                let ok = brute(pages, need, ratios, seen);
                need[l] += 1;
                pages[i] = old;
                if ok {
                    return true;
                }
            }
            if old.0 == Some(leaf) && old.2 > 0 {
                let mut p = (old.0, old.1, old.2 - 1, old.3 + 1);
                norm(&mut p);
                pages[i] = p;
                let ok = brute(pages, need, ratios, seen);
                pages[i] = old;
                if ok {
                    return true;
                }
            }
            if old.1 == 0 && old.0 != Some(leaf) {
                pages[i] = (Some(leaf), 0, 0, ratios[l]);
                let ok = brute(pages, need, ratios, seen);
                pages[i] = old;
                if ok {
                    return true;
                }
            }
        }
    }
    false
}

proptest! {
    #![proptest_config(ProptestConfig { cases: cases(), failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_alloc.proptest-regressions")))), ..ProptestConfig::default() })]

    /// On tiny pools `can_satisfy` equals a brute-force search over every
    /// physical way of obtaining the pages.
    #[test]
    fn can_satisfy_equals_brute_force_on_tiny_pools(
        spec in 0u8..2,
        extra_m in 0u64..3,
        ops in proptest::collection::vec((0u8..3, 0u8..3, 0u8..120, 0u8..8), 1..7),
        pages in proptest::collection::vec(0u32..6, 2),
    ) {
        let ts = if spec == 0 {
            TestSpec::new().full("a", 1).full("b", 4).max_seq_len(32)
        } else {
            TestSpec::new().full("a", 2).full("b", 3).max_seq_len(32)
        };
        let s = build_state(&ts, min_huge_pages(&ts) + extra_m, &ops);
        let ratios: Vec<u8> = s.eng.plan().leaves.iter().map(|l| l.ratio as u8).collect();
        let mut state: Vec<Page> = huge_snapshot(&s.eng)
            .into_iter()
            .map(|(l, held, cached, free)| (l.map(|l| l.0 as u8), held as u8, cached as u8, free as u8))
            .collect();
        let d = demand(&pages);
        let want = brute(&mut state, &mut pages.clone(), &ratios, &mut HashSet::new());
        prop_assert_eq!(s.eng.can_satisfy(&d), want, "demand {:?} usage {:?}", d, s.eng.usage());
    }
}
