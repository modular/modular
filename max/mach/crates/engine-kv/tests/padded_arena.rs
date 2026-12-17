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

use engine_core::{KvOp, LeafDeclCtx, LeafGraph, LeafId, model_registry};
use engine_kv::{
    UnifiedKvCache,
    derive::{DeriveInput, Derived, attention_geometry, derive},
    pool::{geometry::SearchBounds, testing::TestSpec},
};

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

/// With `MACH_KV_JENGA_FORCE_PAD` every registry family's paged leaves take a
/// positive `page_stride` through the binding and a view over the padded
/// arena; recurrent leaves stay packed. (Whether the family's graph honors the
/// input is the GPU forced-stride test's question.)
#[test]
fn forcing_a_pad_gives_every_registry_paged_leaf_a_positive_stride() {
    let forced = SearchBounds {
        force_pad: 0x5555,
        ..SearchBounds::default()
    };
    let mut padded_models = 0;
    for id in model_registry::registered_ids() {
        let model = model_registry::params_for_id(id).expect("registered");
        let derived = derive(&DeriveInput {
            model: &model,
            ctx: LeafDeclCtx::plain(1),
            max_seq_len: 8192,
            max_batch_size: 8,
            prefix_caching: true,
        });
        let Ok(derived) = derived else { continue };
        let derived = Derived {
            bounds: forced,
            ..derived
        };
        let aligns: Vec<_> = derived
            .spec
            .leaves
            .iter()
            .map(|l| l.stride_alignment)
            .collect();
        let attention = attention_geometry(&model, derived.n_devices);
        let kv = match UnifiedKvCache::from_derived(
            derived,
            Some(attention),
            1 << 37,
            engine_core::test_util::FakeBridge::SM_COUNT,
        ) {
            Ok(kv) => kv,
            // The pool is too small for the model: not this test's business.
            Err(e)
                if ["cannot hold", "boot check"]
                    .iter()
                    .any(|m| e.to_string().contains(m)) =>
            {
                continue;
            }
            Err(e) => panic!("{id}: {e}"),
        };
        let mut rt = engine_core::test_util::FakeBridge::new();
        kv.allocate(&mut rt).unwrap_or_else(|e| panic!("{id}: {e}"));
        let layout = kv.arena_layout();
        let mut any = false;
        for ((b, range), align) in kv.leaf_bindings().iter().zip(&layout.leaves).zip(aligns) {
            if let Some(a) = align.filter(|_| range.stride != b.page_bytes) {
                assert_eq!(
                    range.stride % a,
                    0,
                    "{id} {} stride {}",
                    b.name,
                    range.stride
                );
            }
            match b.graph {
                LeafGraph::Paged { .. } if range.stride != b.page_bytes => {
                    any = true;
                    assert_eq!(
                        b.page_stride as u64 * b.dtype.size_bytes() as u64,
                        range.stride,
                        "{id} {}",
                        b.name
                    );
                }
                _ => assert_eq!(b.page_stride, -1, "{id} {}", b.name),
            }
        }
        padded_models += usize::from(any);
    }
    assert!(padded_models >= 4, "{padded_models} models padded");
}

/// Forced padding that pads nothing (a mask that hits no opted-in leaf) refuses
/// instead of serving packed.
#[test]
fn a_forced_pad_that_pads_nothing_refuses() {
    let ts = coprime();
    let bounds = SearchBounds {
        force_pad: 1,
        ..SearchBounds::default()
    };
    let err =
        engine_kv::pool::geometry::plan_with_bounds(&ts.spec(), ts.pool_bytes(20), None, &bounds);
    assert!(err.unwrap_err().to_string().contains("pads no leaf"));
}
