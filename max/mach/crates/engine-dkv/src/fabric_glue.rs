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
//! Glue from the unified cache's [`FabricLayout`] to the dKV descriptors:
//! leaf views become buffer units (`ptr = arena base + offset`, `len = leaf
//! bytes`), the arena rides along so it is registered first, and the same
//! layout plus the caller's identity terms feed `kv_config_hash` v5.

use engine_core::Dtype;
use engine_kv::{FabricLayout, FabricLeaf};

use crate::{
    ArenaMemory, DkvArena, DkvControlPlane, DkvDeviceBuffers, DkvGroupMirrors, DkvLeafKind,
    DkvLeafUnit, DkvMirrorUnit,
    kv_hash::{DcpHashInput, IdentityHashInput, KvConfigHashInput, LeafHashInput, kv_config_hash},
};

fn kind(l: &FabricLeaf) -> Option<DkvLeafKind> {
    use engine_core::LeafDeclKind as K;
    if !l.cacheable {
        return None;
    }
    // A recurrent leaf is cacheable only in a layout that asked for rung
    // units (`UnifiedKvCache::fabric_layout_with_rungs`): the units change
    // the share's hash, and a state block of tens of MB sets dKV's LCM page,
    // which an arena share pages by and a paged one sizes its reserve floors
    // and pool in. An embedding leaf is keyed by content, not by prefix, so no
    // dKV unit could serve a hit on it.
    match l.kind {
        K::Full => Some(DkvLeafKind::Full),
        K::Window { .. } => Some(DkvLeafKind::Window),
        K::Recurrent => Some(DkvLeafKind::Recurrent),
        K::Scratch | K::Embedding => None,
    }
}

// Mirrors dkv/dkv-server/src/store/pagemgr/page_size.rs::MIN_PAGE_BYTES.
const MIN_DKV_PAGE_BYTES: u64 = 4 * 1024;
// Mach's selector upper bound; the server imposes no maximum page size.
const MAX_DKV_PAGE_BYTES: u64 = 16 * 1024;
const PAGE_CANDIDATE_ALIGNMENT_BYTES: u64 = 512;

/// Selects a page size from the exact padded block strides dKV advertises.
/// The input contains one `block_bytes` per cacheable Full/Window wire group.
///
/// Candidates are every 512-byte multiple from 4 KiB through 16 KiB. The
/// selected size minimizes total padding divided by total bytes occupied
/// after rounding blocks up to whole pages; comparisons are exact, and equal
/// waste chooses the larger page. Blocks smaller than the page occupy one
/// padded page. The page choice does not affect connector memory pinning:
/// registration layout uses advertised block strides and copies split at
/// registration boundaries.
#[must_use]
pub fn choose_page_manager_page_bytes(block_bytes: &[u64]) -> Option<u64> {
    if block_bytes.is_empty() {
        return None;
    }

    let mut best: Option<(u64, (u128, u128))> = None;
    for page in (MIN_DKV_PAGE_BYTES..=MAX_DKV_PAGE_BYTES)
        .step_by(usize::try_from(PAGE_CANDIDATE_ALIGNMENT_BYTES).expect("512 fits in usize"))
    {
        let waste = aggregate_waste(page, block_bytes);
        match best {
            None => best = Some((page, waste)),
            Some((best_page, best_waste)) => match compare_waste(waste, best_waste) {
                std::cmp::Ordering::Less => best = Some((page, waste)),
                std::cmp::Ordering::Equal if page > best_page => best = Some((page, waste)),
                _ => {}
            },
        }
    }
    best.map(|(page, _)| page)
}

fn compare_waste(a: (u128, u128), b: (u128, u128)) -> std::cmp::Ordering {
    (a.0 * b.1).cmp(&(b.0 * a.1))
}

fn aggregate_waste(page: u64, block_bytes: &[u64]) -> (u128, u128) {
    block_bytes
        .iter()
        .fold((0_u128, 0_u128), |(waste, occupied), &block| {
            let rounded = block.div_ceil(page) * page;
            (
                waste + u128::from(rounded - block),
                occupied + u128::from(rounded),
            )
        })
}

/// The attention blocks the declared page is chosen from. A rung block pads
/// by at most one page in tens of MB, so it would only pull the page away
/// from what fits the attention blocks.
fn advertised_blocks(layout: &FabricLayout) -> Vec<u64> {
    layout
        .leaves
        .iter()
        .filter(|leaf| matches!(kind(leaf), Some(DkvLeafKind::Full | DkvLeafKind::Window)))
        .map(|leaf| leaf.page_bytes)
        .collect()
}

/// Computes the page declared at dKV bring-up from the layout's exact padded
/// strides and the same Full/Window leaves put on the wire. This is pure; call
/// it only on a dKV bring-up path and log after the tier comes up.
#[must_use]
pub fn page_manager_page_bytes_for_layout(layout: &FabricLayout) -> Option<u64> {
    choose_page_manager_page_bytes(&advertised_blocks(layout))
}

/// Logs the selected page and its advertised group geometry after a dKV tier
/// has successfully come up. Group IDs match the wire contract (`leaf + 1`).
pub fn log_page_manager_page_choice(layout: &FabricLayout, page: u64) {
    let details = layout
        .leaves
        .iter()
        .filter(|leaf| kind(leaf).is_some())
        .map(|leaf| {
            let block = leaf.page_bytes;
            let pages = block.div_ceil(page);
            let padding = pages * page - block;
            let group_id = u32::from(leaf.leaf.0) + 1;
            format!("group {group_id}: {block} B, {pages} pages, {padding} B padding")
        })
        .collect::<Vec<_>>();
    tracing::info!(
        page_bytes = page,
        block_pages_and_padding = ?details,
        "computed dKV page-manager page size from cache layout"
    );
}

/// One unit per paged leaf the fabric serves, in connector group order.
#[must_use]
pub fn leaf_units(layout: &FabricLayout) -> Vec<DkvLeafUnit> {
    layout
        .leaves
        .iter()
        .filter_map(|l| {
            Some(DkvLeafUnit {
                leaf: l.leaf.0,
                kind: kind(l)?,
                replicated_across_tp: l.replicated_across_tp,
                page_bytes: l.page_bytes,
                blocks: l.blocks,
                offset: l.offset,
                len: l.len,
            })
        })
        .collect()
}

/// Per pool leaf: whether it has a dKV connector.
#[must_use]
pub fn cacheable_mask(layout: &FabricLayout) -> Vec<bool> {
    layout.leaves.iter().map(|l| kind(l).is_some()).collect()
}

/// One replica's buffers: `devices` are `(cuda ordinal, arena buffer)` in TP
/// order, `single_allocation` whether the runtime reports each arena as one
/// CUDA allocation. Each arena's base address is read from its buffer, for the
/// fabric's registration, and the buffer goes with the arena to the
/// connector, which copies through it.
///
/// # Errors
/// A unit that leaves its arena.
pub fn replica_buffers(
    layout: &FabricLayout,
    devices: &[(u64, ArenaMemory)],
    single_allocation: bool,
) -> Result<DkvDeviceBuffers, String> {
    let bases = devices
        .iter()
        .map(|(device_id, memory)| {
            usize::try_from(memory.address())
                .map(|base| (*device_id, base))
                .map_err(|e| format!("arena of device {device_id}: {e}"))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut buffers = replica_geometry(layout, &bases, single_allocation)?;
    for (arena, (_, memory)) in buffers.arenas.iter_mut().zip(devices) {
        arena.memory = Some(memory.clone());
    }
    Ok(buffers)
}

/// [`replica_buffers`] for arenas at `devices`' `(cuda ordinal, arena base)`
/// with no buffer, which only lays out the geometry: a connector built from
/// it cannot copy on the driver backend.
///
/// # Errors
/// A unit that leaves its arena.
pub fn replica_geometry(
    layout: &FabricLayout,
    devices: &[(u64, usize)],
    single_allocation: bool,
) -> Result<DkvDeviceBuffers, String> {
    let arenas: Vec<DkvArena> = devices
        .iter()
        .map(|&(device_id, base)| DkvArena {
            device_id,
            ptr: layout.arena(base).ptr,
            len: layout.arena(base).len,
            single_allocation,
            memory: None,
        })
        .collect();
    DkvDeviceBuffers::from_leaf_views(layout.page_size as usize, &leaf_units(layout), &arenas)
}

/// Takes ownership of `handle`, a driver buffer handle to an arena tensor's
/// memory such as `engine_rt::tensor_driver_buffer_handle` returns, as the
/// buffer the arena crosses to dKV as.
///
/// # Errors
/// A handle the driver C API cannot read, or a process where it does not load.
///
/// # Safety
/// `handle` has to be a live `M_DriverBuffer *` of the libmax this process
/// links, and nothing else may release it.
pub unsafe fn arena_memory(handle: u64) -> Result<ArenaMemory, String> {
    // SAFETY: the caller's guarantee is the one the device crate asks for
    unsafe { ArenaMemory::from_driver_handle(handle) }.map_err(|e| e.to_string())
}

/// How many of a replica's `devices` hold a distinct shard of a store block:
/// a decode context parallel group's ranks when DCP splits positions
/// (`dcp_size > 1`), else every device. A group smaller than the replica
/// leaves `devices / dcp_size` groups that each hold every page, of which
/// the store keeps only the first (the rest are [`replica_mirrors`]).
///
/// # Errors
/// A DCP group that does not tile the replica.
pub fn store_shards(devices: usize, dcp_size: usize) -> Result<usize, String> {
    if dcp_size <= 1 {
        return Ok(devices);
    }
    if devices == 0 || !devices.is_multiple_of(dcp_size) {
        return Err(format!(
            "a decode context parallel group of {dcp_size} must divide a replica's {devices} devices"
        ));
    }
    Ok(dcp_size)
}

/// One replica's mirrors, one entry per connector group in group order
/// (that of [`leaf_units`]). `devices` are runtime device indices in TP
/// order, the whole replica: device `i` past the first DCP
/// group mirrors shard `i % dcp_size`, the rank holding the same positions
/// in the first group. Every entry is empty when the store shards are every
/// device ([`store_shards`]).
///
/// # Errors
/// A DCP group that does not tile the replica.
pub fn replica_mirrors(
    layout: &FabricLayout,
    devices: &[usize],
    dcp_size: usize,
) -> Result<Vec<DkvGroupMirrors>, String> {
    let shards = store_shards(devices.len(), dcp_size)?;
    Ok(leaf_units(layout)
        .iter()
        .map(|leaf| DkvGroupMirrors {
            page_bytes: usize::try_from(leaf.page_bytes).expect("a page fits usize"),
            units: devices
                .iter()
                .enumerate()
                .skip(shards)
                .map(|(i, &device_index)| DkvMirrorUnit {
                    device_index,
                    src_device: devices[i % shards],
                    offset: leaf.offset,
                })
                .collect(),
        })
        .collect())
}

/// The control plane's per-leaf fields over `base`.
#[must_use]
pub fn control_plane(layout: &FabricLayout, base: DkvControlPlane) -> DkvControlPlane {
    base.for_leaves(&leaf_units(layout))
}

fn dtype_tag(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::Unknown => "unknown",
        Dtype::Int64 => "int64",
        Dtype::Int32 => "int32",
        Dtype::Uint64 => "uint64",
        Dtype::Uint32 => "uint32",
        Dtype::Int8 => "int8",
        Dtype::Int16 => "int16",
        Dtype::Uint16 => "uint16",
        Dtype::Uint8 => "uint8",
        Dtype::Bool => "bool",
        Dtype::Bfloat16 => "bfloat16",
        Dtype::Float16 => "float16",
        Dtype::Float32 => "float32",
        Dtype::Float8E4M3fn => "float8_e4m3fn",
        Dtype::Float8E8M0fnu => "float8_e8m0fnu",
    }
}

/// The v5 hash input of a layout plus identity.
#[must_use]
pub fn hash_input(
    layout: &FabricLayout,
    tp_degree: usize,
    pipeline_layers: Option<(usize, usize)>,
    identity: Option<&IdentityHashInput>,
) -> KvConfigHashInput {
    let leaves = layout
        .leaves
        .iter()
        .filter_map(|l| {
            Some(LeafHashInput {
                leaf: l.leaf.0,
                kind: kind(l)?,
                window_tokens: l.window_tokens,
                page_bytes: l.page_bytes,
                ratio: l.ratio,
                row_bytes: l.row_bytes,
                rows_per_page: l.rows_per_page,
                dtype: dtype_tag(l.dtype).to_owned(),
                replicated_across_tp: l.replicated_across_tp,
            })
        })
        .collect();
    KvConfigHashInput {
        page_size: layout.page_size,
        tp_degree,
        pipeline_layers,
        leaves,
        identity: identity.cloned(),
        dcp: None,
    }
}

/// The decode context parallel split a model folds into its hash, `None`
/// without one. `interleave` is the model's
/// [`dcp_interleave`](engine_core::ModelParams::dcp_interleave); the default
/// layout is [`DCP_POSITION_INTERLEAVE`](engine_core::DCP_POSITION_INTERLEAVE).
#[must_use]
pub fn dcp_hash_input(dcp_size: usize, interleave: usize) -> Option<DcpHashInput> {
    (dcp_size > 1).then_some(DcpHashInput {
        size: dcp_size,
        interleave,
    })
}

/// The identity terms of an engine serving a pipeline artifact, which
/// records no weight-registry contract: `export_digest` digests the export
/// whole, every graph it carries (a drafter or vision encoder's among them)
/// and the checkpoint revisions it names, and is folded as the target term.
/// An engine that encodes images folds the unrecorded vision marker, so its
/// share stays apart from a text engine's.
#[must_use]
pub fn artifact_identity(model_id: &str, export_digest: &str, images: bool) -> IdentityHashInput {
    IdentityHashInput {
        model: model_id.to_owned(),
        target_checkpoint: export_digest.to_owned(),
        drafter: IdentityHashInput::NO_DRAFTER.to_owned(),
        vision_checkpoint: if images {
            IdentityHashInput::UNRECORDED_VISION
        } else {
            IdentityHashInput::NO_VISION
        }
        .to_owned(),
    }
}

/// `kv_config_hash` v5 of a layout plus identity. `identity` is `None` for a
/// caller that has no identity to fold; it folds a distinguished
/// `identity=none` term, never a vacuous one.
#[must_use]
pub fn kv_config_hash_for_layout(
    layout: &FabricLayout,
    tp_degree: usize,
    pipeline_layers: Option<(usize, usize)>,
    identity: Option<&IdentityHashInput>,
) -> u64 {
    kv_config_hash(&hash_input(layout, tp_degree, pipeline_layers, identity))
}

#[cfg(test)]
mod tests {
    use engine_core::PageCaching;

    use super::*;

    #[test]
    fn page_size_selection_minimizes_exact_aggregate_padding() {
        for (name, blocks, expected) in [
            (
                "DeepSeek-V4.1-Flash",
                &[55_296, 13_824, 36_864, 9_216][..],
                4_608,
            ),
            ("one 12 MiB group", &[12_582_912][..], 16_384),
            ("GLM-5.3-Flash-FP8", &[1_622_016, 45_056, 5_632][..], 5_632),
            (
                "GLM-5.3-NVFP4 78/21",
                &[11_501_568, 344_064, 10_752][..],
                12_288,
            ),
            (
                "GLM-5.3 + MTP",
                &[11_501_568, 344_064, 10_752, 147_456, 16_384, 512][..],
                4_096,
            ),
            ("GLM-5.3-NVFP4-8L", &[1_179_648, 65_536, 2_048][..], 4_096),
            (
                "DeepSeek-V4.1-Flash-F1 (four cacheable real-layout groups)",
                &[36_864, 8_800, 36_864, 8_800][..],
                9_216,
            ),
            ("synthetic 16,385 B group", &[16_385][..], 5_632),
        ] {
            assert_eq!(
                choose_page_manager_page_bytes(blocks),
                Some(expected),
                "{name}: {blocks:?}"
            );
        }
        assert_eq!(choose_page_manager_page_bytes(&[]), None);
    }

    #[test]
    fn equal_waste_prefers_the_larger_page() {
        // 4,096, 5,120, and 10,240 divide 20,480; choose the largest.
        assert_eq!(
            aggregate_waste(4_096, &[20_480]),
            aggregate_waste(10_240, &[20_480])
        );
        assert_eq!(choose_page_manager_page_bytes(&[20_480]), Some(10_240));
    }

    /// The KV cache an engine lays out for a `model` the caller has already
    /// booted, such as one a KV cache format has packed, over the
    /// engine's `devices` devices: every replica of a data-parallel model,
    /// which splits them evenly.
    fn model_cache(
        model: &engine_core::ModelParams,
        devices: usize,
        max_seq_len: u32,
        max_batch_size: u32,
        pool_bytes: u64,
        draft: Option<engine_core::SpecAlgorithm>,
    ) -> engine_kv::UnifiedKvCache {
        let mut config = engine_core::Config {
            device_ordinals: (0..devices).collect(),
            ..engine_core::Config::default()
        };
        if let Some(algorithm) = draft {
            config.spec.enabled = true;
            config.spec.algorithm = algorithm;
        }
        let derived = engine_kv::derive::derive(&engine_kv::derive::DeriveInput {
            model,
            ctx: engine_core::LeafDeclCtx::for_run(&config, model),
            max_seq_len,
            max_batch_size,
            prefix_caching: true,
        })
        .expect("derives");
        engine_kv::UnifiedKvCache::from_derived(derived, None, pool_bytes, 0).expect("plans")
    }

    /// Rung groups get units but never steer the declared page: GLM 5.3 Flash
    /// at TP4 declares the page its attention blocks pick, though counting its
    /// rung blocks would pick another.
    #[test]
    fn glm53_flash_rungs_leave_the_declared_page_unchanged() {
        let cache = model_cache(
            &reg::params_for_id(reg::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY).expect("registered"),
            4,
            16_384,
            8,
            64 << 30,
            None,
        );
        let plain = cache.fabric_layout();
        let rungs = cache.fabric_layout_with_rungs();
        assert_eq!(leaf_units(&rungs).len(), leaf_units(&plain).len() + 3);
        let page = page_manager_page_bytes_for_layout(&plain);
        assert!(page.is_some(), "the attention blocks declare a page");
        assert_eq!(page_manager_page_bytes_for_layout(&rungs), page);
        let every: Vec<u64> = leaf_units(&rungs).iter().map(|u| u.page_bytes).collect();
        assert_ne!(
            choose_page_manager_page_bytes(&every),
            page,
            "counting the rung blocks would move the page"
        );
    }

    /// A request-private (`private_pages`) leaf gets no cacheable bit, no
    /// buffer unit and no hash entry, so no prefix hit through the store
    /// reads the pages a replay step leaves unwritten. A windowed hybrid with
    /// its first KV group marked private stands in for DeepSeek-V4.1's
    /// 128-token window.
    #[test]
    fn private_window_has_no_tier_unit_or_hash_entry() {
        let shared = engine_core::test_models::windowed_full_hybrid();
        let mut private = shared.clone();
        private.kv_cache_configs[0].storage = private.kv_cache_configs[0]
            .storage
            .with_caching(PageCaching::Private);
        let plan = |model| model_cache(model, 1, 16_384, 8, 4_000_000_000, None).fabric_layout();
        let (shared, layout) = (plan(&shared), plan(&private));
        let private_leaves: Vec<u16> = (shared.leaves.iter().zip(&layout.leaves))
            .enumerate()
            .filter(|(_, (s, p))| s.cacheable && !p.cacheable)
            .map(|(i, _)| u16::try_from(i).expect("leaf id"))
            .collect();
        assert!(!private_leaves.is_empty(), "the private group has a leaf");
        let mask = cacheable_mask(&layout);
        assert!(private_leaves.iter().all(|&l| !mask[usize::from(l)]));
        assert!(
            leaf_units(&layout)
                .iter()
                .all(|unit| !private_leaves.contains(&unit.leaf))
        );
        let hashed = hash_input(&layout, 1, None, None).leaves;
        assert!(
            hashed
                .iter()
                .all(|leaf| !private_leaves.contains(&leaf.leaf))
        );
        assert!(!hashed.is_empty(), "the shared leaves still hash");
    }

    use engine_core::{model_registry as reg, test_models};

    /// One serving layout: the model, the devices of one replica (its
    /// attention TP degree), its DCP degree, and the context, batch and pool
    /// its pages are planned at.
    struct Shape {
        name: &'static str,
        model: fn() -> engine_core::ModelParams,
        replica_devices: usize,
        dcp: usize,
        max_seq_len: u32,
        pool_bytes: u64,
        /// What one logical page of this model's layout costs the store per
        /// token, before a DCP split divides the positions between ranks.
        bytes_per_token: u64,
    }

    /// GLM-5.3 NVFP4's four legacy layouts at the page geometry its model page
    /// documented.
    const SHAPES: [Shape; 4] = [
        Shape {
            name: "GLM TP8",
            model: test_models::glm_5_3_nvfp4,
            replica_devices: 8,
            dcp: 1,
            max_seq_len: 16_384,
            pool_bytes: 4_000_000_000,
            bytes_per_token: 92_628,
        },
        Shape {
            name: "GLM TP8xDCP8",
            model: || test_models::glm_5_3_nvfp4_dcp(8, 128),
            replica_devices: 8,
            dcp: 8,
            max_seq_len: 16_384,
            pool_bytes: 4_000_000_000,
            bytes_per_token: 92_628,
        },
        Shape {
            name: "GLM TP8xDCP4",
            model: || test_models::glm_5_3_nvfp4_dcp(4, 1),
            replica_devices: 8,
            dcp: 4,
            max_seq_len: 16_384,
            pool_bytes: 4_000_000_000,
            bytes_per_token: 92_628,
        },
        Shape {
            name: "GLM DP8xTP1",
            model: test_models::glm_5_3_nvfp4_dp8,
            replica_devices: 1,
            dcp: 1,
            max_seq_len: 16_384,
            pool_bytes: 4_000_000_000,
            bytes_per_token: 92_628,
        },
    ];

    /// The fabric layout an engine serves `shape` over.
    fn shape_layout(shape: &Shape) -> FabricLayout {
        let model = (shape.model)();
        assert_eq!(model.dcp_size(), shape.dcp, "{}", shape.name);
        model_cache(
            &model,
            shape.replica_devices,
            shape.max_seq_len,
            8,
            shape.pool_bytes,
            None,
        )
        .fabric_layout()
    }

    /// Device `d`'s arena base in these tests.
    fn base(d: usize) -> usize {
        0x10_0000_0000 * (d + 1)
    }

    /// Bytes the store keeps for one logical page: each cacheable leaf's
    /// device page once per store shard, or once for a leaf every device
    /// replicates.
    fn stored_bytes_per_page(layout: &FabricLayout, shards: usize) -> u64 {
        leaf_units(layout)
            .iter()
            .map(|l| {
                l.page_bytes
                    * if l.replicated_across_tp {
                        1
                    } else {
                        shards as u64
                    }
            })
            .sum()
    }

    /// Under DCP every leaf splits its positions over a DCP group, so none is
    /// replicated across TP, and the store keeps one group's device pages per
    /// logical page: one page per rank of the first group, the rest of the
    /// replica only mirroring it. Per token that is exactly what the TP
    /// layout stores, where the latent is one replicated copy, so no DCP
    /// layout of a model stores a byte twice. Storing every device's pages, as
    /// the sharded flag alone would, costs `tp / dcp` times as much.
    #[test]
    fn a_dcp_layout_stores_one_dcp_group_per_logical_page() {
        let tp_page = shape_layout(&SHAPES[0]).page_size;
        for shape in &SHAPES {
            let layout = shape_layout(shape);
            let units = leaf_units(&layout);
            assert!(!units.is_empty(), "{}", shape.name);
            // the logical (scheduler) page is `dcp` device pages of rows
            assert_eq!(
                layout.page_size as usize,
                tp_page as usize * shape.dcp,
                "{}",
                shape.name
            );
            // A one-device replica (DP8xTP1) has no TP peer to share the latent.
            let mla_replicated = shape.dcp == 1 && shape.replica_devices > 1;
            assert!(
                units
                    .iter()
                    .all(|u| u.replicated_across_tp == mla_replicated),
                "{}: replicated across TP only without DCP",
                shape.name
            );
            let shards = store_shards(shape.replica_devices, shape.dcp).expect("tiles");
            assert_eq!(
                shards,
                if shape.dcp > 1 {
                    shape.dcp
                } else {
                    shape.replica_devices
                }
            );
            let stored = stored_bytes_per_page(&layout, shards);
            let naive = stored_bytes_per_page(&layout, shape.replica_devices);
            if shape.dcp > 1 {
                assert_eq!(
                    naive,
                    stored * (shape.replica_devices / shape.dcp) as u64,
                    "{}",
                    shape.name
                );
            }
            eprintln!(
                "{:>13}: page {:>4} tokens, {} store shard(s), {:>9} B stored per logical \
                 page ({:>6} B/token), {:>9} B if every device were stored",
                shape.name,
                layout.page_size,
                shards,
                stored,
                stored / u64::from(layout.page_size),
                naive,
            );
            // A DCP split moves positions between ranks; it does not change
            // what one logical page of the model costs, so every shape stores
            // the per-token bytes that model's layout must.
            assert_eq!(
                stored / u64::from(layout.page_size),
                shape.bytes_per_token,
                "{}",
                shape.name
            );
        }
    }

    /// MiniMax-M3.1 at EP8/DP2 with the `DSpark` drafter under the NVFP4 KV
    /// format, as a staging deployment serves it. The index cache and its
    /// scales are one copy a block, so the store keeps 14 keys and
    /// 6,287,360 bytes per logical page, as MAX's connector does for the same
    /// model, rather than one copy per device of the four-device replica.
    #[test]
    fn minimax_m31_stores_its_index_cache_once_a_block() {
        let id = "modular/MiniMax-M3.1-preview-ep8-dp8";
        let dspark = engine_core::SpecAlgorithm::Dspark;
        let mut base = reg::params_for_id(id).expect("registered");
        base.data_parallel = 2;
        let mut model = engine_core::test_spec_boot::spec_booted_model(id, &base, dspark);
        model.apply_kv_cache_format("float4_e2m1fn").expect("packs");
        // Eight devices, two replicas of four.
        let layout = model_cache(&model, 8, 32_768, 8, 64 << 30, Some(dspark)).fabric_layout();
        let units = leaf_units(&layout);
        let leaves: Vec<(u64, bool)> = units
            .iter()
            .map(|u| (u.page_bytes, u.replicated_across_tp))
            .collect();
        // The MSA cache, the index cache, their scales, then the drafter.
        assert_eq!(
            leaves,
            [
                (983_040, false),
                (491_520, true),
                (122_880, false),
                (61_440, true),
                (327_680, false),
            ]
        );
        // Each leaf's connector takes the flag the boot hands it.
        assert_eq!(
            control_plane(&layout, DkvControlPlane::default()).group_replicated,
            [false, true, false, true, false]
        );
        let shards = store_shards(model.attention_tp_degree(8), 1).expect("tiles");
        let keys: usize = units
            .iter()
            .map(|u| if u.replicated_across_tp { 1 } else { shards })
            .sum();
        assert_eq!(keys, 14);
        assert_eq!(stored_bytes_per_page(&layout, shards), 6_287_360);
    }

    /// One logical page is one device page per store rank: the connector
    /// addresses block `p` of a leaf at `unit + p * stride` on each shard,
    /// the stride is the leaf's device page, and each mirror's copy of page
    /// `p` lands at the same slot of the same leaf on its own device, read
    /// from the rank of the first group that holds the same positions.
    #[test]
    fn a_logical_page_is_one_device_page_per_rank_and_mirrors_copy_the_same_slot() {
        for shape in &SHAPES {
            let layout = shape_layout(shape);
            let units = leaf_units(&layout);
            let shards = store_shards(shape.replica_devices, shape.dcp).expect("tiles");
            // replica 1 when there are two, to catch replica-local indexing
            let first = 8 - shape.replica_devices;
            let replica: Vec<(usize, usize)> = (first..8).map(|d| (d, base(d))).collect();
            let store: Vec<(u64, usize)> = replica[..shards]
                .iter()
                .map(|&(d, b)| (d as u64, b))
                .collect();
            let bufs = replica_geometry(&layout, &store, true).expect("buffers");
            let cp = control_plane(
                &layout,
                DkvControlPlane {
                    tp_degree: shards,
                    tenant_id: "t".to_owned(),
                    ..DkvControlPlane::default()
                },
            );
            bufs.validate(&cp).expect("valid geometry");
            let indices: Vec<usize> = replica.iter().map(|&(d, _)| d).collect();
            let mirrors = replica_mirrors(&layout, &indices, shape.dcp).expect("tiles");
            assert_eq!(mirrors.len(), units.len());
            for (gi, (unit, g)) in units.iter().zip(&bufs.groups).enumerate() {
                let off = usize::try_from(unit.offset).expect("offset fits");
                assert_eq!(g.shards.len(), shards, "{}", shape.name);
                let cfg = crate::to_connector_config(&bufs, &cp, gi).expect("config");
                assert_eq!(cfg.page_size, layout.page_size as usize, "logical page");
                assert_eq!(cfg.total_num_pages as u64, unit.blocks);
                assert_eq!(cfg.tp_degree, shards);
                assert_eq!(
                    cfg.is_mla,
                    shape.dcp == 1 && shape.replica_devices > 1,
                    "{}",
                    shape.name
                );
                // the advertised block is one device page of this leaf
                assert_eq!(cfg.groups[gi].block_bytes, unit.page_bytes);
                for (s, shard) in g.shards.iter().enumerate() {
                    let u = shard.units[0];
                    assert_eq!(u.ptr, base(first + s) + off);
                    assert_eq!((u.len / g.total_num_pages) as u64, unit.page_bytes);
                }
                let m = &mirrors[gi];
                assert_eq!(m.page_bytes as u64, unit.page_bytes);
                assert_eq!(
                    m.units.len(),
                    shape.replica_devices - shards,
                    "{}",
                    shape.name
                );
                for (k, mu) in m.units.iter().enumerate() {
                    let i = shards + k;
                    assert_eq!(mu.device_index, first + i);
                    assert_eq!(mu.src_device, first + i % shards);
                    assert_eq!(mu.offset, unit.offset);
                }
                // a load of pages [3, 4, 9] fills those slots on every mirror
                let pages = [3_u32, 4, 9];
                let stride = unit.page_bytes;
                for (device, copies) in m.copies(&pages) {
                    let mu = m.units.iter().find(|u| u.device_index == device).unwrap();
                    assert_eq!(copies.len(), 2, "pages 3-4 are one run");
                    assert_eq!(copies[0].src_device, mu.src_device);
                    assert_eq!(copies[0].src_offset, mu.offset + 3 * stride);
                    assert_eq!(copies[0].dst_offset, mu.offset + 3 * stride);
                    assert_eq!(copies[0].len as u64, 2 * stride);
                    assert_eq!(copies[1].dst_offset, mu.offset + 9 * stride);
                    assert_eq!(copies[1].len as u64, stride);
                }
            }
        }
    }

    /// No two layouts share a `kv_config_hash`: TP8, DCP8, DCP4, DCP2 and the
    /// DP2 layouts each key their own store. The split is folded on its own,
    /// so it rekeys even a layout whose page geometry happened to agree, and
    /// the interleave is part of it.
    #[test]
    fn every_dcp_layout_keys_its_own_store() {
        let hashes: Vec<(&str, u64)> = SHAPES
            .iter()
            .map(|shape| {
                let layout = shape_layout(shape);
                let input = hash_input(&layout, shape.replica_devices, None, None).with_dcp(
                    dcp_hash_input(shape.dcp, engine_core::DCP_POSITION_INTERLEAVE),
                );
                (shape.name, kv_config_hash(&input))
            })
            .collect();
        let distinct: std::collections::HashSet<u64> = hashes.iter().map(|h| h.1).collect();
        assert_eq!(distinct.len(), hashes.len(), "{hashes:?}");
        assert_eq!(
            dcp_hash_input(1, engine_core::DCP_POSITION_INTERLEAVE),
            None
        );
        let dcp4 = shape_layout(&SHAPES[2]);
        let plain = hash_input(&dcp4, 8, None, None);
        let split = plain
            .clone()
            .with_dcp(dcp_hash_input(4, engine_core::DCP_POSITION_INTERLEAVE));
        assert_ne!(kv_config_hash(&plain), kv_config_hash(&split));
        let mut other_interleave = split.clone();
        other_interleave.dcp = Some(DcpHashInput {
            size: 4,
            interleave: engine_core::DCP_POSITION_INTERLEAVE + 1,
        });
        assert_ne!(kv_config_hash(&split), kv_config_hash(&other_interleave));
    }

    #[test]
    fn a_dcp_group_must_tile_the_replica() {
        assert_eq!(store_shards(8, 1), Ok(8));
        assert_eq!(store_shards(8, 8), Ok(8));
        assert_eq!(store_shards(8, 4), Ok(4));
        assert_eq!(store_shards(4, 4), Ok(4));
        assert!(store_shards(8, 3).is_err());
        assert!(store_shards(0, 2).is_err());
    }

    /// A leaf's dtype tag is engine-core's own name for the dtype (plus a
    /// tag for `Unknown`), so two engine builds hash the same leaf the same.
    /// A variant added to `Dtype` breaks this match's exhaustiveness until
    /// the arm here spells it identically.
    #[test]
    fn dtype_tag_spells_the_engine_names() {
        assert_eq!(dtype_tag(Dtype::Unknown), "unknown");
        for d in [
            Dtype::Int64,
            Dtype::Int32,
            Dtype::Uint64,
            Dtype::Uint32,
            Dtype::Int16,
            Dtype::Uint8,
            Dtype::Bool,
            Dtype::Bfloat16,
            Dtype::Float32,
            Dtype::Float8E4M3fn,
            Dtype::Float8E8M0fnu,
        ] {
            assert_eq!(dtype_tag(d), d.max_dtype_name().expect("a named dtype"));
        }
    }

    /// An artifact engine's share keys on the export: the same export over
    /// the same layout shares, and a re-export, a different served model or
    /// an engine that encodes images keys a share of its own.
    #[test]
    fn an_artifact_share_keys_on_its_export_and_its_images() {
        let layout = shape_layout(&SHAPES[0]);
        let hash = |model: &str, digest: &str, images: bool| {
            kv_config_hash_for_layout(
                &layout,
                8,
                None,
                Some(&artifact_identity(model, digest, images)),
            )
        };
        let served = hash("zai-org/GLM-5.3", "a1", false);
        assert_eq!(served, hash("zai-org/GLM-5.3", "a1", false));
        assert_ne!(served, hash("zai-org/GLM-5.3", "b2", false), "a re-export");
        assert_ne!(
            served,
            hash("zai-org/GLM-5.3-FP8", "a1", false),
            "another model"
        );
        assert_ne!(
            served,
            hash("zai-org/GLM-5.3", "a1", true),
            "an image engine"
        );
        assert_ne!(
            served,
            kv_config_hash_for_layout(&layout, 8, None, None),
            "an identity is folded"
        );
        let identity = artifact_identity("m", "a1", false);
        assert_eq!(identity.drafter, IdentityHashInput::NO_DRAFTER);
        assert_eq!(identity.vision_checkpoint, IdentityHashInput::NO_VISION);
    }
}
