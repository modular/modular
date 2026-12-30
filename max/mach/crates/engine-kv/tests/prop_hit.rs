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
//! Property: the joint fixed point equals the brute-force deepest endpoint
//! every leaf accepts, for random leaf rules and residency.
//! Pure functions: needs only the `pool` module.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::collections::HashSet;

use engine_kv::pool::{
    hit::{LeafRule, RuleKind, brute_force_hit, joint_hit, needed_range},
    spec::{LeafId, window_pages},
    window_start_page,
};
use proptest::{prelude::*, test_runner::FileFailurePersistence};

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}

fn rule_kind() -> impl Strategy<Value = RuleKind> {
    prop_oneof![
        Just(RuleKind::Full),
        (0u32..5).prop_map(|pages| RuleKind::Window { pages }),
        (1u32..60, 1u32..8).prop_map(|(tokens, page)| RuleKind::PromptEndWindow { tokens, page }),
        Just(RuleKind::Recurrent),
        Just(RuleKind::Always),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_hit.proptest-regressions")))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn the_fixed_point_is_the_deepest_endpoint_all_leaves_accept(
        kinds in proptest::collection::vec(rule_kind(), 1..5),
        cap in 0u32..14,
        len in 0u32..120,
        cells in proptest::collection::hash_set((0u16..5, 0u32..14), 0..70),
    ) {
        let rules: Vec<LeafRule> = kinds
            .iter()
            .enumerate()
            .map(|(i, k)| LeafRule { leaf: LeafId(i as u16), kind: *k })
            .collect();
        let resident: HashSet<(u16, u32)> = cells;
        let r = |l: LeafId, p: u32| resident.contains(&(l.0, p));
        let got = joint_hit(&rules, cap, len, &r);
        prop_assert_eq!(got, brute_force_hit(&rules, cap, len, &r));
        prop_assert!(got <= cap);
    }

    #[test]
    fn residency_makes_the_hit_monotone(
        kinds in proptest::collection::vec(rule_kind(), 1..5),
        cap in 0u32..12,
        len in 0u32..100,
        base in proptest::collection::hash_set((0u16..5, 0u32..12), 0..40),
        extra in proptest::collection::hash_set((0u16..5, 0u32..12), 0..20),
    ) {
        // More resident pages (local OR tier) never lower the hit.
        let rules: Vec<LeafRule> = kinds
            .iter()
            .enumerate()
            .map(|(i, k)| LeafRule { leaf: LeafId(i as u16), kind: *k })
            .collect();
        let both: HashSet<(u16, u32)> = base.union(&extra).copied().collect();
        let lo = joint_hit(&rules, cap, len, &|l, p| base.contains(&(l.0, p)));
        let hi = joint_hit(&rules, cap, len, &|l, p| both.contains(&(l.0, p)));
        // Monotone only for rules without a window or exact-rung requirement coupling:
        // adding pages can only add accepted endpoints for every rule kind.
        prop_assert!(hi >= lo);
    }

    /// An import of `n` tokens reusing a joint hit at `h <= (n - 1) / page`
    /// claims a window leaf's `[ws(n), h)`: the window rule's acceptance of
    /// `h` must imply all of it is resident.
    #[test]
    fn an_import_hit_holds_the_window_below_it(
        page in 1u32..40,
        window in 1u32..300,
        n in 1u32..600,
        cells in proptest::collection::hash_set(0u32..40, 0..40),
    ) {
        let rules = [LeafRule {
            leaf: LeafId(0),
            kind: RuleKind::Window { pages: window_pages(window, page) },
        }];
        let cap = (n - 1) / page;
        let h = joint_hit(&rules, cap, n, &|_, p| cells.contains(&p));
        for p in window_start_page(window, n, page)..h {
            prop_assert!(cells.contains(&p), "slot {} of hit {} not resident", p, h);
        }
    }

    #[test]
    fn needed_ranges_end_at_the_endpoint(e in 0u32..50, pages in 0u32..8, len in 0u32..900) {
        let end_window = RuleKind::PromptEndWindow { tokens: pages * 16 + 1, page: 16 };
        for kind in [RuleKind::Full, RuleKind::Window { pages }, end_window, RuleKind::Recurrent] {
            let r = needed_range(kind, e, len);
            prop_assert!(r.end == e || r.is_empty());
            prop_assert!(r.start <= r.end);
        }
    }
}
