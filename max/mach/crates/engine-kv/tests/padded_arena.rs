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
//! A padded leaf in the arena (Jenga page padding): the layout's lengths and
//! strides, the `page_stride` binding, the packed alias view, the byte ranges a
//! tier or fabric moves, and the pad surviving a save and a restore, near the
//! end of the arena too. No graph, no GPU.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use engine_core::{KvOp, LeafGraph, LeafId};
use engine_kv::{UnifiedKvCache, pool::testing::TestSpec};

const MIB: u64 = 1 << 20;
const PADDED: u64 = 7_360_512;
const FRACTION: f64 = 0.1;

/// A packed 5 MiB leaf beside a 7,360,512-byte one that may pad: the exact
/// LCM is 9.4 GB, padding the second by 2.4% tiles a 115 MiB huge page.
fn coprime() -> TestSpec {
    TestSpec::new()
        .full("packed", 5)
        .full_bytes("padded", PADDED)
        .stride_aligned()
        .padding(FRACTION)
        .max_batch(3)
}

fn allocated(ts: &TestSpec, m: u64) -> (UnifiedKvCache, engine_core::test_util::FakeBridge) {
    let kv = UnifiedKvCache::for_test_padded(ts.spec(), ts.pool_bytes(m), FRACTION);
    let mut rt = engine_core::test_util::FakeBridge::new();
    kv.allocate(&mut rt).expect("a padded arena allocates");
    (kv, rt)
}

#[test]
fn a_padded_leaf_views_the_packed_alias_and_binds_its_stride() {
    let ts = coprime();
    let (kv, rt) = allocated(&ts, 20);
    let layout = kv.arena_layout();
    let plan = kv.plan();
    let l = plan.layout.as_ref().unwrap();
    assert_eq!(l.huge_bytes, 120_586_240, "padded H, not the 9.4 GB LCM");
    let views = rt.create_view_at_calls();
    let (packed, padded) = (&kv.leaf_bindings()[0], &kv.leaf_bindings()[1]);

    // The packed leaf is untouched.
    assert_eq!(packed.page_stride, -1);
    assert_eq!(layout.leaves[0].stride, 5 * MIB);

    // The padded leaf: stride in elements (uint8 here), data < stride, range
    // = blocks * stride, view = the packed alias of `blocks` pages.
    let stride = layout.leaves[1].stride;
    assert_eq!(stride, 7_536_640);
    assert_eq!(padded.page_stride, stride as i64);
    assert_eq!(padded.page_bytes, PADDED);
    assert_eq!(layout.leaves[1].len, padded.blocks * stride);
    assert_eq!(layout.leaves[1].len, layout.pool_bytes);
    let elems: i64 = views[1].new_shape.iter().product();
    assert_eq!(
        elems as u64,
        padded.blocks * PADDED,
        "alias holds data only"
    );
    assert_eq!(
        views[1].new_shape[0] as u64, padded.blocks,
        "dim0 = len/stride"
    );
    assert_eq!(
        l.leaves[1].data_bytes + (stride - PADDED),
        l.leaves[1].stride
    );
}

/// What a fabric registers and a tier moves: the whole stride, pad included,
/// at `page * stride`, every page inside its leaf unit and the arena.
#[test]
fn the_fabric_moves_whole_strides_inside_the_arena() {
    let ts = coprime();
    let kv = UnifiedKvCache::for_test_padded(ts.spec(), ts.pool_bytes(20), FRACTION);
    let f = kv.fabric_layout();
    for l in &f.leaves {
        assert_eq!(l.len, l.blocks * l.page_bytes, "{}", l.name);
        assert!(l.data_bytes <= l.page_bytes);
        assert!(l.offset + l.len <= f.arena_len, "{}", l.name);
    }
    let padded = &f.leaves[1];
    assert_eq!(padded.page_bytes, 7_536_640);
    assert_eq!(padded.data_bytes, PADDED);
    assert_eq!(f.leaves[0].page_bytes, f.leaves[0].data_bytes);
}

/// Save every page of the padded leaf the way a fabric tier does (the stride
/// bytes at `unit + page * stride`), wipe the arena, restore, and compare:
/// data and pad both survive, including the last page of the pool.
#[test]
fn a_padded_page_saves_and_restores_byte_for_byte_at_the_end_of_the_arena() {
    let ts = coprime();
    let kv = UnifiedKvCache::for_test_padded(ts.spec(), ts.pool_bytes(20), FRACTION);
    let f = kv.fabric_layout();
    let leaf = &f.leaves[1];
    let stride = leaf.page_bytes as usize;
    let data = leaf.data_bytes as usize;
    // A small stand-in arena: the first two pages and the last two.
    let blocks = leaf.blocks as usize;
    let pages = [1, 2, blocks - 2, blocks - 1];
    let mut arena = vec![0u8; leaf.len as usize];
    let tag = |p: usize, i: usize| ((p * 31 + i * 7) % 251) as u8 | 1;
    for &p in &pages {
        let at = p * stride;
        for i in 0..data {
            arena[at + i] = tag(p, i);
        }
        // The pad holds whatever the tier must round-trip too.
        for i in data..stride {
            arena[at + i] = 0xA5;
        }
    }
    let saved: Vec<Vec<u8>> = pages
        .iter()
        .map(|&p| arena[p * stride..(p + 1) * stride].to_vec())
        .collect();
    for &p in &pages {
        arena[p * stride..(p + 1) * stride].fill(0);
    }
    for (&p, s) in pages.iter().zip(&saved) {
        arena[p * stride..(p + 1) * stride].copy_from_slice(s);
    }
    for &p in &pages {
        for i in 0..data {
            assert_eq!(arena[p * stride + i], tag(p, i), "page {p} byte {i}");
        }
        assert!(
            arena[p * stride + data..(p + 1) * stride]
                .iter()
                .all(|b| *b == 0xA5)
        );
    }
    assert_eq!(
        (blocks * stride) as u64,
        leaf.len,
        "the last page ends the unit"
    );
}

/// Copy and zero ops move data bytes between pages that sit a stride apart.
#[test]
fn copy_and_zero_ops_address_pages_by_stride_and_move_data_bytes() {
    let ts = coprime();
    let (kv, mut rt) = allocated(&ts, 20);
    let plan = kv.plan();
    let (src, dst) = (plan.leaves[1].ratio + 1, plan.leaves[1].ratio + 2);
    kv.apply_ops(
        &mut rt,
        0,
        &[
            KvOp::Copy {
                leaf: LeafId(1),
                src,
                dst,
            },
            KvOp::Zero {
                leaf: LeafId(1),
                page: dst + 1,
            },
        ],
    );
    let stride = 7_536_640u64;
    let copies = rt.copy_tensor_range_calls();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].src_offset as u64, u64::from(src) * stride);
    assert_eq!(copies[0].dst_offset as u64, u64::from(dst) * stride);
    assert_eq!(
        copies[0].byte_len as u64, PADDED,
        "data bytes, not the stride"
    );
    let zeros = rt.zero_tensor_range_calls();
    assert_eq!(zeros[0].byte_offset as u64, u64::from(dst + 1) * stride);
    assert_eq!(zeros[0].byte_len as u64, PADDED);
    assert!(matches!(
        kv.leaf_binding(LeafId(1)).graph,
        LeafGraph::Paged { .. }
    ));
}
