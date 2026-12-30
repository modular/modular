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
//! Property: exact geometry. For random leaf pages the planner's
//! output satisfies every constraint or refuses with a typed error.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use engine_kv::pool::{
    geometry::{GeometryError, SearchBounds, plan, plan_with_bounds},
    spec::{KvSpec, LeafKind, LeafRole, LeafSpec, ScratchInit},
    testing::class_of,
};
use proptest::{prelude::*, test_runner::FileFailurePersistence};
use smallvec::SmallVec;

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}

fn leaf(name: &'static str, d: u64, r: u64) -> LeafSpec {
    LeafSpec {
        name,
        class: class_of(LeafKind::Full, 0, 1),
        role: LeafRole::Target,
        scratch_init: ScratchInit::None,
        data_bytes: d,
        row_bytes: r,
        align_bytes: 16,
        stride_alignment: None,
        replicated_across_tp: false,
    }
}

const NAMES: [&str; 5] = ["a", "b", "c", "d", "e"];

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_geometry.proptest-regressions")))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn planned_geometry_is_exact_and_aligned(
        // pages: a row count times a row size, so d % r == 0 by construction.
        pages in proptest::collection::vec((1u64..600, prop_oneof![Just(256u64), Just(512), Just(768), Just(1024), Just(4096)]), 1..5),
        pool_mib in 64u64..4096,
    ) {
        let leaves: SmallVec<[LeafSpec; 8]> = pages
            .iter()
            .enumerate()
            .map(|(i, (rows, r))| leaf(NAMES[i], rows * r * 16, *r))
            .collect();
        let spec = KvSpec {
            page_size: 16,
            leaves,
            max_seq_len: 32,
            max_batch_size: 2,
            prefix_caching: true,
            dp_degree: 1,
        };
        match plan(&spec, pool_mib << 20) {
            Ok(p) => {
                let l = p.layout.as_ref().unwrap();
                // a huge page holds a page of every leaf, and the pool M of them
                prop_assert_eq!(l.huge_bytes % 16, 0);
                prop_assert!(l.huge_bytes >= spec.leaves.iter().map(|s| s.data_bytes).max().unwrap());
                prop_assert!(u64::from(p.huge_pages) * l.huge_bytes <= pool_mib << 20);
                prop_assert_eq!(p.pool_bytes(), Some(u64::from(p.huge_pages) * l.huge_bytes));
                for (s, (pl, b)) in spec.leaves.iter().zip(p.leaves.iter().zip(&l.leaves)) {
                    // exact: stride is the page, ratio * stride is H, every view packed
                    prop_assert_eq!(b.stride, s.data_bytes);
                    prop_assert_eq!(b.data_bytes, s.data_bytes);
                    prop_assert_eq!(b.stride * u64::from(pl.ratio), l.huge_bytes);
                    prop_assert_eq!(l.huge_bytes % s.data_bytes, 0);
                    // every leaf views the arena from 0; each huge page starts on a
                    // page, hence a row and 16-byte boundary of every leaf
                    prop_assert_eq!(l.huge_bytes % s.row_bytes, 0);
                    prop_assert_eq!(l.huge_bytes % 16, 0);
                    prop_assert_eq!(p.block_offset(pl.id, 0), Some(0));
                    prop_assert_eq!(p.block_offset(pl.id, pl.ratio), Some(l.huge_bytes));
                }
                // H is the *least* common multiple: no smaller multiple of every page.
                let h = l.huge_bytes;
                for div in [2u64, 3, 5, 7] {
                    if h % div == 0 {
                        let smaller = h / div;
                        prop_assert!(spec.leaves.iter().any(|s| smaller % s.data_bytes != 0));
                    }
                }
                prop_assert!(p.huge_pages as usize >= p.leaves.len());
            }
            Err(e) => {
                // Refusals are typed; none is a panic. A huge-page refusal names a leaf.
                if let GeometryError::HugeTooLarge { culprit, huge_bytes, .. } = &e {
                    prop_assert!(*huge_bytes > u128::from(u64::MAX));
                    prop_assert!(NAMES.contains(culprit));
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_geometry.proptest-regressions")))),
        ..ProptestConfig::default()
    })]

    /// With a pad budget, every leaf's stride covers its data within the cap,
    /// tiles H, and only a leaf that declared an alignment is padded.
    #[test]
    fn padded_geometry_tiles_within_the_cap(
        pages in proptest::collection::vec((1u64..600, prop_oneof![Just(256u64), Just(512), Just(768), Just(1024), Just(4096)], any::<bool>()), 1..5),
        pool_mib in 64u64..4096,
    ) {
        let leaves: SmallVec<[LeafSpec; 8]> = pages
            .iter()
            .enumerate()
            .map(|(i, (rows, r, opt))| {
                let mut l = leaf(NAMES[i], rows * r * 16, *r);
                l.stride_alignment = opt.then_some(*r);
                l
            })
            .collect();
        let spec = KvSpec {
            page_size: 16,
            leaves,
            max_seq_len: 32,
            max_batch_size: 2,
            prefix_caching: true,
            dp_degree: 1,
        };
        let bounds = SearchBounds { max_padding_fraction: 0.1, ..SearchBounds::default() };
        if let Ok(p) = plan_with_bounds(&spec, pool_mib << 20, None, &bounds) {
            let l = p.layout.as_ref().unwrap();
            prop_assert!(u64::from(p.huge_pages) * l.huge_bytes <= pool_mib << 20);
            for (s, (pl, b)) in spec.leaves.iter().zip(p.leaves.iter().zip(&l.leaves)) {
                prop_assert_eq!(b.stride * u64::from(pl.ratio), l.huge_bytes);
                prop_assert!(b.stride >= s.data_bytes);
                prop_assert!((b.stride - s.data_bytes) * 10 <= s.data_bytes);
                if let Some(a) = s.stride_alignment {
                    prop_assert!(b.stride == s.data_bytes || b.stride % a == 0);
                } else {
                    prop_assert_eq!(b.stride, s.data_bytes);
                }
                prop_assert_eq!(b.stride % 16, 0);
                prop_assert_eq!(b.stride % s.row_bytes, 0);
            }
            // Padding never makes H larger than the exact LCM when that fits.
            if let Ok(e) = plan(&spec, pool_mib << 20) {
                prop_assert!(l.huge_bytes <= e.layout.unwrap().huge_bytes || l.huge_bytes <= 128 << 20);
            }
        }
    }
}
