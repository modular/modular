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
//! The unified cache's leaf views as dKV buffers, and `kv_config_hash` v5
//! over a real cache layout. No network, no GPU.
#![allow(clippy::cast_possible_truncation)]

use engine_core::Dtype;
use engine_dkv::{
    DkvControlPlane, RECENCY_FULL_SEQUENCE, RECENCY_RECURRENT, RECENCY_SLIDING_WINDOW,
    fabric_glue::{
        cacheable_mask, choose_page_manager_page_bytes, control_plane, hash_input,
        kv_config_hash_for_layout, leaf_units, page_manager_page_bytes_for_layout,
        replica_geometry,
    },
    to_connector_config,
};
use engine_kv::{UnifiedKvCache, pool::testing::TestSpec};

fn zoo() -> TestSpec {
    // leaf 0 window, 1 full, 2+3 coupled recurrent, 4 scratch: a scratch leaf
    // sits after cacheable ones and group order skips it.
    TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 2)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 1)
        .max_batch(3)
}

fn plane() -> DkvControlPlane {
    DkvControlPlane::new_with(
        "ipc:///tmp/dkv.sock".to_owned(),
        "tenant-test".to_owned(),
        std::collections::HashMap::new(),
        vec![0],
    )
}

fn cache(ts: &TestSpec, m: u64) -> UnifiedKvCache {
    UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(m))
}

#[test]
fn leaf_views_become_one_connector_group_per_cacheable_leaf() {
    let kv = cache(&zoo(), 40);
    let layout = kv.fabric_layout();
    let base = 0x40_0000_0000_usize;
    let bufs = replica_geometry(&layout, &[(0, base)], false).expect("buffers");
    let units = leaf_units(&layout);
    assert_eq!(layout.leaves.len(), 5);
    assert_eq!(
        bufs.groups.len(),
        2,
        "recurrent and scratch leaves have no connector"
    );
    assert_eq!(
        cacheable_mask(&layout),
        vec![true, true, false, false, false]
    );
    assert_eq!(bufs.arenas.len(), 1);
    assert_eq!(bufs.arenas[0].ptr, base);
    assert_eq!(bufs.arenas[0].len as u64, layout.arena_len);

    let cp = control_plane(&layout, plane());
    assert_eq!(cp.group_ids, vec![1, 2]);
    assert_eq!(
        cp.group_recencies,
        vec![RECENCY_SLIDING_WINDOW, RECENCY_FULL_SEQUENCE]
    );
    bufs.validate(&cp).expect("valid geometry");
    let advertised: Vec<u64> = units.iter().map(|u| u.page_bytes).collect();
    for (gi, (u, g)) in units.iter().zip(&bufs.groups).enumerate() {
        let unit = g.shards[0].units[0];
        assert_eq!(
            unit.ptr,
            base + u.offset as usize,
            "ptr = arena base + offset"
        );
        assert_eq!(unit.len as u64, u.len, "len = leaf bytes");
        assert_eq!(g.total_num_pages as u64, u.blocks);
        assert_eq!(unit.len / g.total_num_pages, u.page_bytes as usize);
        let cfg = to_connector_config(&bufs, &cp, gi).expect("connector config");
        assert_eq!(cfg.owner_group_id, i32::from(u.leaf) + 1);
        assert_eq!(
            cfg.groups.iter().map(|g| g.block_bytes).collect::<Vec<_>>(),
            advertised,
            "every handshake advertises every leaf's block size"
        );
        assert_eq!(cfg.total_num_pages as u64, u.blocks);
    }
    // The units overlap one another: each spans [N - d_l, N + M*H).
    let end = |i: usize| units[i].offset + units[i].len;
    assert!((1..units.len()).all(|i| end(i) == end(0)));
}

/// A layout with rungs gives each coupled recurrent leaf a recurrent-recency
/// group of its own, after the paged ones and still skipping scratch: the
/// share is keyed apart from a rung-less one, every handshake advertises the
/// rung blocks, and the control plane marks the rung groups.
#[test]
fn a_layout_with_rungs_gives_each_recurrent_leaf_a_group() {
    let kv = cache(&zoo(), 40);
    let plain = kv.fabric_layout();
    let layout = kv.fabric_layout_with_rungs();
    assert_eq!(cacheable_mask(&layout), vec![true, true, true, true, false]);
    let units = leaf_units(&layout);
    assert_eq!(
        units.iter().map(|u| u.leaf).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    let bufs = replica_geometry(&layout, &[(0, 0x40_0000_0000)], false).expect("buffers");
    let cp = control_plane(&layout, plane());
    assert_eq!(cp.group_ids, vec![1, 2, 3, 4]);
    assert_eq!(
        cp.group_recencies,
        vec![
            RECENCY_SLIDING_WINDOW,
            RECENCY_FULL_SEQUENCE,
            RECENCY_RECURRENT,
            RECENCY_RECURRENT
        ]
    );
    assert_eq!(
        (0..4).map(|i| cp.group_is_recurrent(i)).collect::<Vec<_>>(),
        vec![false, false, true, true]
    );
    assert_eq!(
        cp.rung_saves(),
        engine_kv::RungSaves::PromptAndDeepestGenerated,
        "the store's save policy follows the rung groups"
    );
    assert_eq!(
        control_plane(&plain, plane()).rung_saves(),
        engine_kv::RungSaves::None,
        "no rung group without rungs"
    );
    bufs.validate(&cp).expect("valid geometry");
    let advertised: Vec<u64> = units.iter().map(|u| u.page_bytes).collect();
    for (gi, u) in units.iter().enumerate() {
        let cfg = to_connector_config(&bufs, &cp, gi).expect("connector config");
        assert_eq!(cfg.owner_group_id, i32::from(u.leaf) + 1);
        assert_eq!(
            cfg.groups.iter().map(|g| g.block_bytes).collect::<Vec<_>>(),
            advertised
        );
    }
    assert_ne!(
        kv_config_hash_for_layout(&layout, 1, None, None),
        kv_config_hash_for_layout(&plain, 1, None, None),
        "a share with rungs is not the rung-less share"
    );
    assert_eq!(
        page_manager_page_bytes_for_layout(&layout),
        page_manager_page_bytes_for_layout(&plain),
        "rung blocks do not steer the declared page"
    );
}

/// Asking for rungs on a model with no recurrent leaf changes nothing: the
/// same units, so the same share.
#[test]
fn a_layout_with_rungs_matches_without_on_a_model_with_no_recurrence() {
    let ts = TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 2)
        .scratch("ring", 1)
        .max_batch(3);
    let kv = cache(&ts, 40);
    assert_eq!(kv.fabric_layout_with_rungs(), kv.fabric_layout());
    assert_eq!(
        kv_config_hash_for_layout(&kv.fabric_layout_with_rungs(), 1, None, None),
        kv_config_hash_for_layout(&kv.fabric_layout(), 1, None, None)
    );
}

/// Without prefix caching no rung is published, so even a layout that asks
/// for rungs gives the recurrent leaves no unit.
#[test]
fn a_layout_with_rungs_has_none_without_prefix_caching() {
    let kv = cache(&zoo().prefix_caching(false), 40);
    assert_eq!(
        cacheable_mask(&kv.fabric_layout_with_rungs()),
        cacheable_mask(&kv.fabric_layout())
    );
}

#[test]
fn tensor_parallel_replicas_get_one_arena_and_shard_per_device() {
    let kv = cache(&zoo(), 40);
    let layout = kv.fabric_layout();
    let bufs =
        replica_geometry(&layout, &[(0, 0x40_0000_0000), (1, 0x80_0000_0000)], true).unwrap();
    assert_eq!(bufs.arenas.len(), 2);
    assert!(bufs.arenas.iter().all(|a| a.single_allocation));
    for (g, u) in bufs.groups.iter().zip(leaf_units(&layout)) {
        assert_eq!(g.shards.len(), 2);
        assert_eq!(
            g.shards[1].units[0].ptr - g.shards[0].units[0].ptr,
            0x40_0000_0000
        );
        assert_eq!(g.shards[0].units[0].len as u64, u.len);
    }
    let cp = control_plane(&layout, DkvControlPlane::default());
    bufs.validate(&cp).expect("valid");
}

#[test]
fn kv_config_hash_v5_follows_leaf_geometry_and_ignores_pool_size() {
    let h = |ts: &TestSpec, m: u64, tp: usize| {
        kv_config_hash_for_layout(&cache(ts, m).fabric_layout(), tp, None, None)
    };
    let base = h(&zoo(), 40, 1);
    assert_eq!(base, h(&zoo(), 40, 1), "deterministic");
    assert_eq!(
        base,
        h(&zoo(), 80, 1),
        "the pool size M is not part of the layout"
    );
    assert_ne!(base, h(&zoo(), 40, 2), "tp");
    // A leaf's page bytes change: d_l and with it ratio_l.
    let bigger_full = TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 4)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 1)
        .max_batch(3);
    assert_ne!(base, h(&bigger_full, 40, 1), "leaf geometry");
    // A different window.
    let other_window = TestSpec::new()
        .window("win", 64, 1)
        .full("kv", 2)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 1)
        .max_batch(3);
    assert_ne!(base, h(&other_window, 40, 1), "window tokens");
    // A leaf added or dropped.
    let second_full = TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 2)
        .full("kv2", 2)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch("ring", 1)
        .max_batch(3);
    assert_ne!(base, h(&second_full, 40, 1), "leaf list");
    // Recurrent leaves are not stored without rung units, so they are not
    // part of the fingerprint.
    let no_recurrent = TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 2)
        .scratch("ring", 1)
        .max_batch(3);
    assert_eq!(
        base,
        h(&no_recurrent, 40, 1),
        "recurrent leaves are not hashed"
    );
    // A scratch leaf is never stored, so it is not part of the fingerprint.
    let no_scratch = TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 2)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    assert_eq!(base, h(&no_scratch, 40, 1), "scratch leaves are not hashed");
    // The input exposes exactly the cacheable leaves.
    assert_eq!(
        hash_input(&cache(&zoo(), 40).fabric_layout(), 1, None, None)
            .leaves
            .len(),
        2
    );
    // v5 folds identity beside the layout: one layout, another drafter,
    // another share — the block drafter's context pages never ride a store
    // keyed for a different drafter.
    let identified = |drafter: &str| {
        kv_config_hash_for_layout(
            &cache(&zoo(), 40).fabric_layout(),
            1,
            None,
            Some(&engine_dkv::IdentityHashInput {
                model: "XiaomiMiMo/MiMo-V2.6-Flash-RL".to_owned(),
                target_checkpoint: "deadbeef".to_owned(),
                drafter: drafter.to_owned(),
                vision_checkpoint: engine_dkv::IdentityHashInput::NO_VISION.to_owned(),
            }),
        )
    };
    assert_ne!(base, identified("feedface"), "identity beside layout");
    assert_ne!(
        identified("feedface"),
        identified("0badf00d"),
        "a revised drafter rekeys"
    );
}

const FRACTION: f64 = 0.1;
/// `kv_config_hash` of [`zoo`] at 40 huge pages, TP1, and of a two-leaf full
/// spec. A layout without page padding must keep these so stores stay warm.
const MAIN_ZOO_HASH: u64 = 0x8e11_d6d5_d099_869d;
const MAIN_PAIR_HASH: u64 = 0x5bd0_af54_5ba5_1dda;

/// A packed 5 MiB leaf beside a 7,360,512-byte one that pads by 2.4% to tile a
/// 115 MiB huge page (its exact LCM with the first is 9.4 GB).
fn coprime() -> TestSpec {
    TestSpec::new()
        .full("packed", 5)
        .full_bytes("padded", 7_360_512)
        .stride_aligned()
        .padding(FRACTION)
        .max_batch(3)
}

fn padded_cache(ts: &TestSpec, m: u64) -> UnifiedKvCache {
    UnifiedKvCache::for_test_padded(ts.spec(), ts.pool_bytes(m), FRACTION)
}

/// The slab unit of a padded leaf is its whole stride: the connector's block
/// size, `len = blocks * stride`, so a save moves the pad with the page.
#[test]
fn a_padded_leaf_connector_group_is_whole_strides() {
    let kv = padded_cache(&coprime(), 20);
    let layout = kv.fabric_layout();
    let bufs = replica_geometry(&layout, &[(0, 0x40_0000_0000)], false).expect("buffers");
    let cp = control_plane(&layout, plane());
    bufs.validate(&cp).expect("valid geometry");
    let padded = &layout.leaves[1];
    assert_eq!(
        (padded.data_bytes, padded.page_bytes),
        (7_360_512, 7_536_640)
    );
    let g = &bufs.groups[1];
    let unit = g.shards[0].units[0];
    assert_eq!(unit.len as u64, padded.blocks * 7_536_640);
    assert_eq!(unit.len / g.total_num_pages, 7_536_640, "unit = stride");
    let cfg = to_connector_config(&bufs, &cp, 1).expect("connector config");
    assert_eq!(
        cfg.groups.iter().map(|g| g.block_bytes).collect::<Vec<_>>(),
        [5 << 20, 7_536_640],
        "the handshake advertises the stride"
    );
}

/// The fingerprint folds the stride: a leaf with nothing to pad hashes
/// unchanged (stores stay warm with the flag off), a padded leaf hashes new.
#[test]
fn the_fingerprint_is_unchanged_without_padding_and_new_with_it() {
    let hash = |kv: &UnifiedKvCache| kv_config_hash_for_layout(&kv.fabric_layout(), 1, None, None);
    // Flag off: opting a leaf in changes nothing, and the zoo's hash is its
    // golden value.
    let off = coprime().padding(0.0);
    let unaligned = TestSpec::new()
        .full("packed", 5)
        .full_bytes("padded", 7_360_512)
        .max_batch(3);
    let packed = UnifiedKvCache::for_test(off.spec(), off.pool_bytes(8));
    let plain = UnifiedKvCache::for_test(unaligned.spec(), unaligned.pool_bytes(8));
    assert_eq!(hash(&packed), hash(&plain));
    assert_eq!(hash(&cache(&zoo(), 40)), MAIN_ZOO_HASH);
    let pair = TestSpec::new()
        .full("packed", 5)
        .full("other", 7)
        .max_batch(3);
    assert_eq!(hash(&cache(&pair, 40)), MAIN_PAIR_HASH);
    // Flag on: the padded leaf's page bytes, ratio and H changed.
    assert_ne!(hash(&padded_cache(&coprime(), 20)), hash(&packed));
    // The stride, not the data, is what is folded.
    let input = hash_input(&padded_cache(&coprime(), 20).fabric_layout(), 1, None, None);
    assert_eq!(input.leaves[1].page_bytes, 7_536_640);
}

/// An E8M0 leaf — a quantized group's scale rows — folds its own dtype tag,
/// so a store keyed for it rekeys against the same leaf in bf16.
#[test]
fn an_e8m0_scale_leaf_folds_its_own_dtype_tag() {
    let mut layout = cache(&zoo(), 40).fabric_layout();
    let bf16 = kv_config_hash_for_layout(&layout, 1, None, None);
    layout.leaves[1].dtype = Dtype::Float8E8M0fnu;
    let input = hash_input(&layout, 1, None, None);
    assert_eq!(input.leaves[1].dtype, "float8_e8m0fnu");
    assert_ne!(
        kv_config_hash_for_layout(&layout, 1, None, None),
        bf16,
        "the scale dtype rekeys the store"
    );
}

const DEEPSEEK_WIRE_GROUPS: [(i32, u64, i32); 4] = [
    (2, 55_296, RECENCY_FULL_SEQUENCE),
    (4, 13_824, RECENCY_FULL_SEQUENCE),
    (5, 36_864, RECENCY_FULL_SEQUENCE),
    (6, 9_216, RECENCY_FULL_SEQUENCE),
];

/// The page computed from DeepSeek-V4.1's advertised padded block strides.
const DEEPSEEK_PAGE_BYTES: u64 = 4_608;

/// The declared page tiles every wire group, the K = [12, 3, 8, 2] the
/// server lays them out on, with no padding.
#[test]
fn the_declared_deepseek_page_tiles_every_wire_group() {
    let pages: Vec<u64> = DEEPSEEK_WIRE_GROUPS
        .iter()
        .map(|&(_, bytes, _)| {
            assert_eq!(bytes % DEEPSEEK_PAGE_BYTES, 0, "{bytes}");
            bytes / DEEPSEEK_PAGE_BYTES
        })
        .collect();
    assert_eq!(pages, [12, 3, 8, 2]);
}

fn model_page_layout(
    layout: &engine_core::pipeline_artifact::KVCacheLayout,
    devices: usize,
) -> engine_kv::FabricLayout {
    let bounds = engine_kv::LayoutBounds {
        n_devices: devices,
        prefix_caching: true,
        ..engine_kv::LayoutBounds::for_test(16_384, 8)
    };
    let (derived, _) =
        engine_kv::artifact::derive_layout(layout, &bounds).expect("derive model layout");
    let plan =
        engine_kv::pool::geometry::plan_with_bounds(&derived.spec, 16 << 30, None, &derived.bounds)
            .expect("plan model layout");
    let arena = engine_kv::arena::ArenaLayout::new(&plan).expect("arena layout");
    engine_kv::FabricLayout::new(&arena, &derived, &plan)
}

#[test]
fn computed_page_uses_glm_advertised_strides() {
    let glm = model_page_layout(
        &engine_core::pipeline_artifact::test_support::glm_5_3_nvfp4(1, 1),
        8,
    );
    let glm_groups: Vec<_> = leaf_units(&glm)
        .iter()
        .map(|unit| unit.page_bytes)
        .collect();
    assert!(!glm_groups.is_empty());
    assert_eq!(
        page_manager_page_bytes_for_layout(&glm),
        choose_page_manager_page_bytes(&glm_groups),
        "page computation consumes the same advertised padded strides as the wire"
    );
    assert_eq!(
        page_manager_page_bytes_for_layout(&glm),
        Some(12_288),
        "the 78/21 NVFP4 layout minimizes aggregate padding"
    );
}
