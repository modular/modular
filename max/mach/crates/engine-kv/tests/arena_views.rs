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
//! The arena and its leaf views: packed offsets `N - d_l`,
//! strides equal to page bytes, `page_stride == -1`, base alignment, row-id
//! math, the null region, and one `create_view_at` per leaf per device
//! recorded on `FakeBridge`.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use engine_core::{
    Dtype, LeafDeclKind, LeafGraph, LeafId,
    pipeline_artifact::{KVCache, KVCacheLayout, test_support},
};
use engine_kv::{
    LayoutBounds, UnifiedKvCache,
    pool::{LittleId, metadata::row_id, testing::TestSpec},
};

fn allocated(
    spec: engine_kv::pool::KvSpec,
    pool_bytes: u64,
) -> (UnifiedKvCache, engine_core::test_util::FakeBridge) {
    let kv = UnifiedKvCache::for_test(spec, pool_bytes);
    let mut rt = engine_core::test_util::FakeBridge::new();
    kv.allocate(&mut rt).expect("the fake arena allocates");
    (kv, rt)
}

fn mixed() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("w", 32, 2)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 1)
        .max_batch(3)
}

#[test]
fn one_arena_per_device_and_one_view_per_leaf() {
    let ts = mixed();
    let (kv, rt) = allocated(ts.spec(), ts.pool_bytes(40));
    let allocs = rt.alloc_calls();
    assert_eq!(allocs.len(), 1, "a single allocation per device");
    let arena = &allocs[0];
    assert_eq!(arena.dtype, Dtype::Uint8);
    let layout = kv.arena_layout();
    assert_eq!(arena.shape, vec![layout.total_bytes as i64]);
    assert!(arena.zeroed_on_stream, "zeroed on the stream, no host sync");
    let views = rt.create_view_at_calls();
    assert_eq!(views.len(), kv.leaf_bindings().len());
    assert!(rt.create_view_calls().is_empty(), "no plain create_view");
    for v in &views {
        assert_eq!(v.src_id, Some(arena.id), "every view is over the arena");
    }
}

#[test]
fn leaf_views_are_packed_and_start_at_arena_offset_zero() {
    let ts = mixed();
    let (kv, rt) = allocated(ts.spec(), ts.pool_bytes(40));
    let layout = kv.arena_layout().clone();
    let plan = kv.plan();
    let l = plan.layout.as_ref().unwrap();
    let views = rt.create_view_at_calls();
    for (i, b) in kv.leaf_bindings().iter().enumerate() {
        let d = b.page_bytes;
        let call = &views[i];
        assert_eq!(
            call.byte_offset, 0,
            "{}: every leaf views from byte 0",
            b.name
        );
        assert_eq!(b.arena_offset, 0);
        assert_eq!(layout.leaves[i].offset, 0);
        assert_eq!(b.page_stride, -1, "views are packed");
        assert_eq!(
            b.null_id,
            plan.null_id(engine_kv::pool::spec::LeafId(i as u16)).0
        );
        // The view covers every huge page.
        let elems: i64 = call.new_shape.iter().product();
        let bytes = elems as u64 * call.dtype.size_bytes() as u64;
        assert_eq!(bytes, b.blocks * d);
        assert_eq!(
            call.byte_offset as u64 + bytes,
            layout.pool_bytes,
            "{}",
            b.name
        );
        assert_eq!(layout.leaves[i].stride, d, "stride equals page bytes");
        // Base alignment: a multiple of the row bytes and of 16.
        assert_eq!(call.byte_offset % 16, 0, "{}", b.name);
        assert_eq!(
            call.byte_offset as u64 % l.leaves[i].row_bytes,
            0,
            "{}: base is a multiple of its row bytes",
            b.name
        );
        assert!(l.huge_bytes >= d, "{}", b.name);
        assert_eq!(
            layout.pool_bytes,
            u64::from(layout.huge_pages) * l.huge_bytes
        );
    }
}

#[test]
fn little_ids_map_to_huge_pages_by_ratio() {
    let ts = mixed();
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40));
    let plan = kv.plan();
    let l = plan.layout.as_ref().unwrap();
    for pl in &plan.leaves {
        let d = l.leaves[pl.id.index()].stride;
        // LittleId(0) is at arena byte 0 in huge page 0.
        assert_eq!(plan.block_offset(pl.id, 0), Some(0), "{}", pl.name);
        // Huge page h holds ids h*ratio .. (h+1)*ratio, at h*H + j*d: every
        // id is at id * d.
        for (h, j) in [(1u64, 0u64), (1, 1), (4, 0), (8, u64::from(pl.ratio) - 1)] {
            let id = h * u64::from(pl.ratio) + j;
            let id = u32::try_from(id).unwrap();
            assert_eq!(
                plan.block_offset(pl.id, id),
                Some(h * l.huge_bytes + j * d),
                "{} huge {h} little {j}",
                pl.name
            );
        }
    }
}

#[test]
fn row_ids_are_page_major() {
    assert_eq!(row_id(LittleId(3), 4, 2), 14);
    assert_eq!(row_id(LittleId(0), 4, 3), 3, "null page rows are 0..layers");
    // A recurrent leaf's view spans `blocks * layers` rows.
    let ts = mixed();
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40));
    for b in kv.leaf_bindings() {
        if let LeafGraph::Rows { layers } = b.graph {
            assert_eq!(
                b.shape[0] as u64,
                b.blocks * u64::from(layers),
                "{}",
                b.name
            );
        }
    }
}

#[test]
fn a_kvless_model_allocates_nothing() {
    let spec = TestSpec::new().spec();
    let (kv, rt) = allocated(spec, 1 << 20);
    assert!(rt.alloc_calls().is_empty());
    assert!(rt.create_view_at_calls().is_empty());
    assert!(kv.leaf_bindings().is_empty());
}

// ---- pooled and sharded models ----------------------------------------------

/// The bounds of a run on `n_devices` devices: 32,768 tokens of context and
/// eight seats.
fn run(n_devices: usize) -> LayoutBounds {
    LayoutBounds {
        n_devices,
        ..LayoutBounds::for_test(32_768, 8)
    }
}

/// `layout`'s cache under `bounds` over `bytes`, allocated on a fake bridge.
fn model_cache(
    layout: &KVCacheLayout,
    bounds: &LayoutBounds,
    bytes: u64,
) -> (UnifiedKvCache, engine_core::test_util::FakeBridge) {
    let kv = UnifiedKvCache::from_layout(
        layout,
        bounds,
        bytes,
        engine_core::test_util::FakeBridge::SM_COUNT,
    )
    .unwrap();
    let mut rt = engine_core::test_util::FakeBridge::new();
    kv.allocate(&mut rt).unwrap();
    (kv, rt)
}

/// [`test_support::windowed_full_hybrid`] as one of `tp` devices holds it,
/// its caches at `dtype`: each page holds `1 / tp` of the KV heads.
fn windowed_full_hybrid(dtype: Dtype, tp: usize) -> KVCacheLayout {
    let mut layout = test_support::windowed_full_hybrid();
    for cache in &mut layout.caches {
        let KVCache::Mha(cache) = cache else {
            unreachable!("the hybrid holds MHA caches")
        };
        cache.dtype = dtype.max_dtype_name().expect("a named dtype").into();
        for leaf in &mut cache.leaves {
            leaf.bytes_per_page = leaf.bytes_per_page / 2 * dtype.size_bytes() / tp;
        }
    }
    layout
}

/// An FP8 KV cache (`--kv-cache-dtype float8_e4m3fn` at TP1) views every paged
/// leaf as fp8 over the arena, one byte per element. The fake mirrors the shim's
/// byte-size bounds check, so a mis-sized fp8 view fails `allocate`.
#[test]
fn an_fp8_kv_cache_views_every_paged_leaf_as_fp8() {
    let layout = windowed_full_hybrid(Dtype::Float8E4M3fn, 1);
    let (kv, rt) = model_cache(&layout, &run(1), 20 << 30);
    let views = rt.create_view_at_calls();
    let mut paged = 0;
    for (b, call) in kv.leaf_bindings().iter().zip(&views) {
        assert_eq!(call.dtype, b.dtype, "{}", b.name);
        if matches!(b.graph, LeafGraph::Paged { .. }) {
            paged += 1;
            assert_eq!(b.dtype, Dtype::Float8E4M3fn, "{}", b.name);
            let elements: i64 = call.new_shape.iter().product();
            assert_eq!(
                elements as u64,
                b.blocks * b.page_bytes,
                "{}: one byte per fp8 element",
                b.name
            );
        }
    }
    assert!(paged > 0, "the model has paged KV leaves");
}

#[test]
fn pooled_views_have_the_shapes_the_graph_declares() {
    let layout = test_support::glm_5_3_flash_nvfp4(1);
    let (kv, rt) = model_cache(&layout, &run(1), 160 << 30);
    let KVCache::Mla(latent) = &layout.caches[0] else {
        unreachable!("the latent leads")
    };
    let KVCache::Recurrent(rec) = &layout.caches[2] else {
        unreachable!("the KDA state follows the MLA caches")
    };
    let region = |id: &str| {
        let r = rec.regions.iter().find(|r| r.leaf_id == id).unwrap();
        (
            r.num_layers as i64,
            r.row_shape.iter().map(|&d| d as i64).collect::<Vec<_>>(),
        )
    };
    let by_name = |n: &str| {
        kv.leaf_bindings()
            .iter()
            .find(|b| b.name == n)
            .unwrap_or_else(|| panic!("{n}"))
    };
    // kv_blocks: [pages + 1, arity, layers, page, heads, head_dim].
    let g0 = by_name("g0.full");
    let pages = g0.blocks as i64;
    assert_eq!(
        g0.shape,
        [
            pages,
            1,
            latent.num_layers as i64,
            layout.page_size as i64,
            1,
            latent.head_dim as i64
        ]
    );
    assert_eq!(g0.dtype, Dtype::Bfloat16);
    // A pool: [M * ratio * layers, row shape...].
    let pooled = |b: &engine_core::LeafDeviceBinding, id: &str| {
        let (layers, row) = region(id);
        let mut shape = vec![b.blocks as i64 * layers];
        shape.extend(row);
        assert_eq!(b.shape, shape, "{id}");
    };
    let conv = by_name("rec.conv");
    pooled(conv, "rec.conv");
    let state = by_name("rec.state");
    pooled(state, "rec.state");
    // The ring is a scratch leaf with the ring pool's row shape, f32.
    let ring = by_name("rec.ring");
    assert_eq!(ring.kind, LeafDeclKind::Scratch);
    assert_eq!(ring.dtype, Dtype::Float32);
    pooled(ring, "rec.ring");
    assert_eq!(rt.create_view_at_calls().len(), kv.leaf_bindings().len());
    // The verify ring rides the state pool, so no draft leaf is declared.
    assert!(
        !kv.leaf_bindings()
            .iter()
            .any(|b| b.name.starts_with("draft"))
    );
    // Conv and state are coupled; their row tables are separate leaves.
    assert!(matches!(conv.graph, LeafGraph::Rows { .. }));
    assert_ne!(conv.leaf, state.leaf);
    let _ = LeafId(0);
}

#[test]
fn tp_shards_every_paged_leaf_per_device_and_allocates_one_arena_each() {
    let layout = windowed_full_hybrid(Dtype::Bfloat16, 2);
    let (kv, rt) = model_cache(&layout, &run(2), 8 << 30);
    assert_eq!(rt.alloc_calls().len(), 2, "one arena per device");
    let devices: Vec<_> = rt.alloc_calls().iter().map(|a| a.device_index).collect();
    assert_eq!(devices, [0, 1]);
    assert_eq!(
        rt.create_view_at_calls().len(),
        2 * kv.leaf_bindings().len()
    );
    // Under TP2 each device holds half the heads.
    // 12 layers of K and V, 4 of 8 heads at 128, bf16.
    let per_dev = (2 * 12 * 128 * 4 * 128 * 2) as u64;
    let global = kv
        .leaf_bindings()
        .iter()
        .find(|b| b.name == "g1.full")
        .unwrap();
    assert_eq!(global.page_bytes, per_dev);
}

/// A stand-in plans the whole offer's geometry but holds only its leaves'
/// pinned huge pages; the cache it is sized into keeps that geometry, passes
/// the boot check, and allocates its own arena, after which the stand-in's can
/// be released.
#[test]
fn a_stand_in_is_sized_at_its_own_geometry() {
    let layout = test_support::windowed_full_hybrid();
    let bounds = run(1);
    let offer: u64 = 20 << 30;
    let sm = engine_core::test_util::FakeBridge::SM_COUNT;
    let stand_in = UnifiedKvCache::stand_in_from_layout(&layout, &bounds, offer, sm).unwrap();
    assert!(stand_in.is_stand_in());
    assert_eq!(
        stand_in.plan().huge_pages as usize,
        stand_in.plan().leaves.len()
    );
    let mut rt = engine_core::test_util::FakeBridge::new();
    stand_in.allocate(&mut rt).unwrap();

    let sized = stand_in.sized_for(offer / 2).unwrap();
    assert!(!sized.is_stand_in());
    assert!(sized.plan().huge_pages > 1);
    assert_eq!(
        sized.plan().layout,
        stand_in.plan().layout,
        "same huge page and strides"
    );
    let direct = UnifiedKvCache::from_layout(&layout, &bounds, offer, sm).unwrap();
    assert!(sized.plan().huge_pages < direct.plan().huge_pages);

    sized.allocate_replacing(&mut rt, &stand_in).unwrap();
    assert!(sized.is_allocated() && stand_in.is_allocated());
    // SAFETY: nothing borrows or wired the stand-in's arena.
    unsafe { stand_in.release_arena() };
    assert!(!stand_in.is_allocated(), "the stand-in's arena is freed");
    assert!(sized.is_allocated());
    // The stand-in can never be sized below one page per leaf.
    assert!(stand_in.sized_for(1 << 20).is_err());
}
