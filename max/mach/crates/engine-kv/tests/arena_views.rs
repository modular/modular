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
//! The arena and its leaf views (design 3.5, 8.3): packed offsets `N - d_l`,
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
    Dtype, LeafDeclCtx, LeafDeclKind, LeafGraph, LeafId, ModelParams, SpecAlgorithm, SpecScratch,
    model_registry,
};
use engine_kv::{
    UnifiedKvCache,
    derive::{DeriveInput, attention_geometry, derive},
    pool::{LittleId, geometry::plan, metadata::row_id, testing::TestSpec},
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

// ---- real registry models ---------------------------------------------------

fn registry_cache(
    id: &str,
    algorithm: Option<SpecAlgorithm>,
    n_devices: usize,
    bytes: u64,
) -> (UnifiedKvCache, engine_core::test_util::FakeBridge) {
    let mut model = model_registry::params_for_id(id).unwrap();
    let mut ctx = LeafDeclCtx::plain(n_devices);
    if let Some(a) = algorithm {
        let draft = model_registry::spec_draft_kv_groups(id, a);
        ctx.draft_groups = draft.len();
        model.kv_cache_configs.extend(draft);
        let ring = model.state_pool.as_ref().is_some_and(|p| p.ring.is_some());
        ctx.scratch = SpecScratch::for_model(&model, ring);
    }
    model_cache(&model, ctx, bytes)
}

/// `model`'s cache over `bytes`, allocated on a fake bridge.
fn model_cache(
    model: &ModelParams,
    ctx: LeafDeclCtx,
    bytes: u64,
) -> (UnifiedKvCache, engine_core::test_util::FakeBridge) {
    let derived = derive(&DeriveInput {
        model,
        ctx,
        max_seq_len: 32_768,
        max_batch_size: 8,
        prefix_caching: true,
    })
    .unwrap();
    let attention = attention_geometry(model, derived.n_devices);
    let kv = UnifiedKvCache::from_derived(
        derived,
        Some(attention),
        bytes,
        engine_core::test_util::FakeBridge::SM_COUNT,
    )
    .unwrap();
    let mut rt = engine_core::test_util::FakeBridge::new();
    kv.allocate(&mut rt).unwrap();
    (kv, rt)
}

/// The GPU matrix's boot abort: an FP8 KV cache (`--kv-cache-dtype
/// float8_e4m3fn` at TP1) views every paged leaf as fp8 over the
/// arena, one byte per element. The fake mirrors the shim's byte-size bounds
/// check, so a mis-sized fp8 view fails `allocate`. (Mach has no f16 KV
/// dtype; the native shim's mapping of f16 and every float8 variant is
/// covered in max-sys-internal.)
#[test]
fn an_fp8_kv_cache_views_every_paged_leaf_as_fp8() {
    let mut model = engine_core::test_models::windowed_full_hybrid();
    model.apply_kv_cache_dtype_override(Dtype::Float8E4M3fn);
    let (kv, rt) = model_cache(&model, LeafDeclCtx::plain(1), 20 << 30);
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
    let id = model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY;
    let (kv, rt) = registry_cache(id, Some(SpecAlgorithm::Mtp), 1, 160 << 30);
    let model = model_registry::params_for_id(id).unwrap();
    let kvc = &model.kv_cache_configs[0];
    let sp = model.state_pool.as_ref().unwrap();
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
            kvc.arity as i64,
            kvc.num_layers as i64,
            model.page_size as i64,
            kvc.num_kv_heads as i64,
            kvc.head_dim as i64
        ]
    );
    assert_eq!(g0.dtype, kvc.dtype);
    // The conv pool: [M * ratio * layers, conv_dim, conv_span].
    let conv = by_name("rec.conv");
    assert_eq!(
        conv.shape,
        [
            conv.blocks as i64 * sp.num_layers as i64,
            sp.conv_dim as i64,
            sp.conv_span as i64
        ]
    );
    let state = by_name("rec.state");
    assert_eq!(
        state.shape,
        [
            state.blocks as i64 * sp.num_layers as i64,
            sp.num_heads as i64,
            sp.head_dim as i64,
            sp.state_dim as i64
        ]
    );
    // The ring is a scratch leaf with the ring pool's row shape, f32.
    let ring = by_name("rec.ring");
    assert_eq!(ring.kind, LeafDeclKind::Scratch);
    assert_eq!(ring.dtype, Dtype::Float32);
    let r = sp.ring.unwrap();
    assert_eq!(
        ring.shape,
        [
            ring.blocks as i64 * sp.num_layers as i64,
            r.num_key_heads as i64,
            r.ring_len as i64,
            r.record_stride as i64
        ]
    );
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
    let m = engine_core::test_models::windowed_full_hybrid();
    let (kv, rt) = model_cache(&m, LeafDeclCtx::plain(2), 8 << 30);
    assert_eq!(rt.alloc_calls().len(), 2, "one arena per device");
    let devices: Vec<_> = rt.alloc_calls().iter().map(|a| a.device_index).collect();
    assert_eq!(devices, [0, 1]);
    assert_eq!(
        rt.create_view_at_calls().len(),
        2 * kv.leaf_bindings().len()
    );
    // Under TP2 each device holds half the heads.
    let per_dev = m.kv_cache_configs[1].bytes_per_page_on_device(m.page_size, 2) as u64;
    let global = kv
        .leaf_bindings()
        .iter()
        .find(|b| b.name == "g1.full")
        .unwrap();
    assert_eq!(global.page_bytes, per_dev);
}

/// A model's declared recurrent leaves size from their own geometry: a page
/// is `num_layers` rows of the leaf's row, and only a split leaf's row halves
/// at two devices. Bytes per page are `conv_state_regions`' for
/// Inkling-Small at `tp_size` 1 and 2.
#[test]
fn declared_recurrent_leaves_size_per_device() {
    let model = engine_core::test_models::short_conv_hybrid();
    for (n_devices, kv_width, page_bytes) in [
        (
            1,
            1024,
            [
                86_016, 86_016, 344_064, 344_064, 430_080, 430_080, 1_720_320, 1_720_320,
            ],
        ),
        (
            2,
            512,
            [
                43_008, 43_008, 344_064, 344_064, 215_040, 215_040, 1_720_320, 1_720_320,
            ],
        ),
    ] {
        let derived = derive(&DeriveInput {
            model: &model,
            ctx: LeafDeclCtx::plain(n_devices),
            max_seq_len: 8192,
            max_batch_size: 8,
            prefix_caching: true,
        })
        .unwrap();
        let rec = &derived.leaves[2..];
        assert_eq!(rec.len(), 8);
        for (k, (leaf, decl)) in rec.iter().zip(&derived.decls[2..]).enumerate() {
            assert_eq!(decl.shape.kind(), LeafDeclKind::Recurrent);
            assert_eq!(leaf.page_bytes, page_bytes[k], "{}", decl.name);
            assert_eq!(leaf.rows_per_page, if k < 4 { 7 } else { 35 });
            assert_eq!(leaf.dtype, Dtype::Float32);
            let width = if k % 4 < 2 { kv_width } else { 4096 };
            assert_eq!(leaf.tail, vec![3, width], "{}", decl.name);
        }
        let p = plan(&derived.spec, 64 << 30).unwrap();
        assert_eq!(p.leaves.len(), 10);
    }
}

/// A stand-in plans the whole offer's geometry but holds only its leaves'
/// pinned huge pages; the cache it is sized into keeps that geometry, passes
/// the boot check, and allocates its own arena, after which the stand-in's can
/// be released.
#[test]
fn a_stand_in_is_sized_at_its_own_geometry() {
    let model = engine_core::test_models::windowed_full_hybrid();
    let config = engine_core::Config {
        max_batch_size: 8,
        max_seq_len: 32_768,
        ..engine_core::Config::default()
    };
    let offer: u64 = 20 << 30;
    let sm = engine_core::test_util::FakeBridge::SM_COUNT;
    let stand_in = UnifiedKvCache::stand_in(&config, &model, offer, sm).unwrap();
    assert!(stand_in.is_stand_in());
    assert_eq!(
        stand_in.plan().huge_pages as usize,
        stand_in.plan().leaves.len()
    );
    let mut rt = engine_core::test_util::FakeBridge::new();
    stand_in.allocate(&mut rt).unwrap();

    let sized = stand_in.sized(&config, offer / 2).unwrap();
    assert!(!sized.is_stand_in());
    assert!(sized.plan().huge_pages > 1);
    assert_eq!(
        sized.plan().layout,
        stand_in.plan().layout,
        "same huge page and strides"
    );
    let direct = UnifiedKvCache::new(&config, &model, offer, sm).unwrap();
    assert!(sized.plan().huge_pages < direct.plan().huge_pages);

    sized.allocate_replacing(&mut rt, &stand_in).unwrap();
    assert!(sized.is_allocated() && stand_in.is_allocated());
    // SAFETY: nothing borrows or wired the stand-in's arena.
    unsafe { stand_in.release_arena() };
    assert!(!stand_in.is_allocated(), "the stand-in's arena is freed");
    assert!(sized.is_allocated());
    // The stand-in can never be sized smaller than one maximum-length request.
    assert!(stand_in.sized(&config, 1 << 20).is_err());
}
