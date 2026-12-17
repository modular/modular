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
//! PP prefill to an independent complete decoder (`--disagg-export` on the
//! pipeline, `--disagg-pipeline-manifest` on the decoder), over the unified
//! pool. A PP-only path (design 3.15, Appendix C) ported from the class-based
//! one: each stage mints a handle fragment over its own arena's leaf views,
//! the coordinator joins the fragments, and the decoder scatters each stage's
//! layers into its own leaf pages.
//!
//! Both legs digest the hand-off over the complete model's TP1 geometry in
//! the class-era form ([`class_layout`]): a leaf of a KV group holds the same
//! bytes a class page did, plane-major then layer-major, which is what the
//! decoder's per-layer scatter relies on.

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use engine_core::{
    Dcp, Dtype, KVCacheConfig, KvStorage, ModelParams, RequestId,
    disagg::{DisaggCapabilities, KvTransferError},
};
/// The contract a pipeline's KV hand-off binds to, which this module's
/// export config and hand-offs carry.
pub use engine_disagg::pipeline::PipelineContract;
use engine_disagg::{DisaggConnector, KvHandle, pipeline::PIPELINE_SCHEMA_VERSION};
use engine_kv::{ExportSnapshot, GroupPages, KVGroupLayout, KVLayout, KvTransferConnector};
use engine_pp::{manifest::PipelineManifest, tier::WireTable};
use serde::Deserialize;

use super::artifacts::apply_manifest_kv_format;

/// How long past its lease deadline a stage holds an export no reader
/// settled. It covers only the clock skew between prefill and decode nodes
/// (see `DisaggConnector::hold_exports_past_lease`).
pub const UNREAD_EXPORT_GRACE: Duration = Duration::from_secs(30);

/// The class-era KV layout of `model` on `n_devices`: one group per KV
/// config, with each config's planes, layers and heads. `pages` names each
/// group's logical page count when a caller has one (the transfer checks page
/// ids against it); the digest ignores it.
#[must_use]
pub fn class_layout(
    model: &ModelParams,
    n_devices: usize,
    pages: &[usize],
) -> (KVLayout, Vec<Option<usize>>) {
    let (mut layout, mut windows) =
        class_layout_of(&model.kv_cache_configs, model.page_size, n_devices, pages);
    // A recurrent model's state rows follow its paged and ring groups, as the
    // leaf layout orders them: one stand-in group per row leaf whose "layers" are
    // the rows one request holds and whose page is that request's row set.
    if let Some(pool) = &model.state_pool {
        let pool = pool.per_device(n_devices);
        let mut rows: Vec<(usize, usize, Dtype)> = vec![(
            pool.num_layers,
            pool.conv_dim * pool.conv_span * pool.dtype.size_bytes(),
            pool.dtype,
        )];
        if pool.has_recurrence() {
            rows.push((
                pool.num_layers,
                pool.num_heads * pool.head_dim * pool.state_dim * pool.dtype.size_bytes(),
                pool.dtype,
            ));
        }
        if let Some(ring) = &pool.tail {
            rows.push((ring.num_layers, ring.bytes_per_row(), ring.dtype));
        }
        for (layers, row_bytes, dtype) in rows {
            let group_index = layout.groups.len();
            layout.groups.push(KVGroupLayout {
                group_index,
                arity: 1,
                num_layers: layers,
                slots_per_page: layers,
                page_size: model.page_size,
                kv_heads_per_device: 1,
                head_dim: row_bytes / dtype.size_bytes().max(1),
                dtype,
                pages: pages.get(group_index).copied().unwrap_or(0),
                null_page_id: 0,
                bytes_per_page_per_device: layers * row_bytes,
                scales: None,
            });
            windows.push(None);
        }
    }
    (layout, windows)
}

/// The class geometry a TP1 decoder whose KV groups are `configs`, over
/// `page_size`-token pages and laid out as `leaf`, imports a pipeline's
/// hand-off in, when the stages hand off `stage_rows` per-request row
/// leaves: its paged groups and KV group rings in class geometry
/// ([`class_layout_of`]), then its recurrent state rows
/// ([`row_class_groups`]), with each group's window.
///
/// The decoder's rows follow its paged groups in the leaf layout: its KV
/// groups' rings (scratch rows, in group order), then a recurrent decoder's
/// state rows. The stages hand them off exactly when they hold as many rows,
/// each stage its layers of each. A speculative artifact's verify ring, a
/// scratch row after the state rows, follows them in the transfer layout and
/// takes no imported page.
///
/// A DCP decoder passes one rank's view of its configs ([`rank_view`]),
/// which is a TP1 stage's geometry.
///
/// # Errors
/// The decoder's ring leaves are not its KV groups' rings, it holds a
/// different number of rows than the stages hand off, or a leaf's data is
/// not its group's class page.
pub fn import_class_layout(
    configs: &[KVCacheConfig],
    page_size: usize,
    leaf: &engine_disagg::LeafLayout,
    stage_rows: usize,
) -> Result<(KVLayout, Vec<Option<usize>>), String> {
    let pages: Vec<usize> = leaf.kv_layout.groups.iter().map(|g| g.pages).collect();
    let (mut kv_layout, mut windows) = class_layout_of(configs, page_size, 1, &pages);
    let rings = ring_groups(configs);
    if rings != ring_row_leaves(leaf)? {
        return Err("the decoder's ring leaves are not its KV groups' rings".into());
    }
    let rows = row_class_groups(leaf);
    if rings + rows.len() != stage_rows {
        return Err(format!(
            "pipeline stages hand off {stage_rows} per-request row leaves, but this decoder \
             holds {} ({rings} KV group rings, {} recurrent state rows)",
            rings + rows.len(),
            rows.len()
        ));
    }
    let paged_groups = leaf.rows.iter().filter(|&&row| !row).count();
    kv_layout.groups.truncate(paged_groups + rings);
    windows.truncate(kv_layout.groups.len());
    for mut group in rows {
        group.group_index = kv_layout.groups.len();
        kv_layout.groups.push(group);
        windows.push(None);
    }
    if kv_layout
        .groups
        .iter()
        .zip(&leaf.transfer.groups)
        .any(|(class, leaf)| class.bytes_per_page_per_device != leaf.data_bytes)
    {
        // A padded decoder leaf's stride exceeds its data, which is the class page.
        return Err("a decoder leaf's data is not its KV group's class page".into());
    }
    Ok((kv_layout, windows))
}

/// The recurrent row-leaf stand-in groups of a decoder's own leaf layout, in
/// leaf order, in the class geometry [`class_layout`] gives them: a page is
/// the rows one request holds, with no padding. A KV group's ring, a scratch
/// row, takes its class geometry from its config ([`class_layout_of`]).
#[must_use]
pub fn row_class_groups(leaf: &engine_disagg::LeafLayout) -> Vec<KVGroupLayout> {
    leaf.kv_layout
        .groups
        .iter()
        .zip(&leaf.transfer.groups)
        .zip(leaf.rows.iter().zip(&leaf.scratch))
        .filter(|&(_, (&row, &scratch))| row && !scratch)
        .map(|((group, transfer), _)| KVGroupLayout {
            bytes_per_page_per_device: transfer.data_bytes,
            ..group.clone()
        })
        .collect()
}

/// The KV group rings among a decoder's row leaves: the scratch rows that
/// lead them, before its recurrent state rows. A scratch row after the state
/// rows is a speculative artifact's verify ring (`linear_attn/ring`), the
/// verify's own record, which a pipeline hand-off never carries, as
/// [`row_class_groups`] skips it.
///
/// # Errors
/// A scratch row between the recurrent state rows, which is neither.
pub fn ring_row_leaves(leaf: &engine_disagg::LeafLayout) -> Result<usize, String> {
    let scratch: Vec<bool> = (leaf.rows.iter().zip(&leaf.scratch))
        .filter(|&(&row, _)| row)
        .map(|(_, &scratch)| scratch)
        .collect();
    let rings = scratch.iter().take_while(|&&scratch| scratch).count();
    if scratch[rings..]
        .iter()
        .skip_while(|&&scratch| !scratch)
        .any(|&scratch| !scratch)
    {
        return Err("a decoder scratch row sits among its recurrent state rows".into());
    }
    Ok(rings)
}

/// Cuts a stage's leaf layout to the first `held` leaves, the ones its
/// contract hands off. A self-drafting last stage also holds the verify ring,
/// a scratch row after the hand-off's leaves, which no stage hands off, so
/// the export's groups stay the fragment's.
///
/// # Errors
/// Fewer leaves than `held`, or a leaf past them that is not a scratch row.
pub fn keep_handed_off_leaves(
    leaf: &mut engine_disagg::LeafLayout,
    held: usize,
) -> Result<(), String> {
    let total = leaf.transfer.groups.len();
    if total < held
        || (held..total).any(|i| !leaf.rows.get(i).copied().unwrap_or(false))
        || (held..total).any(|i| !leaf.scratch.get(i).copied().unwrap_or(false))
    {
        return Err(format!(
            "the stage holds {total} leaves, but its contract hands off {held} and only a \
             trailing scratch row may sit past them"
        ));
    }
    leaf.transfer.groups.truncate(held);
    leaf.kv_layout.groups.truncate(held);
    leaf.windows.truncate(held);
    leaf.leaves.truncate(held);
    leaf.rows.truncate(held);
    leaf.scratch.truncate(held);
    Ok(())
}

/// The index into `configs` of each of a decoder's KV groups, in leaf
/// order: the paged groups in config order, then the per-request ring
/// groups ([`KVCacheConfig::ring_rows`]) in config order, since a ring is a
/// row leaf. A config's position is its leaf only when no ring precedes it.
pub fn leaf_order(configs: &[KVCacheConfig]) -> impl Iterator<Item = usize> + '_ {
    let ring = |i: &usize| configs[*i].ring_rows().is_some();
    (0..configs.len())
        .filter(move |i| !ring(i))
        .chain((0..configs.len()).filter(move |i| ring(i)))
}

/// [`class_layout`] over `configs` with `page_size`-token pages, for a
/// decoder whose KV groups come from a pipeline artifact rather than the
/// registry.
///
/// The groups follow [`leaf_order`], the order the leaf layout gives them:
/// a ring is a row leaf of the hand-off, one page a request whose layers
/// scatter as a paged group's do.
#[must_use]
pub fn class_layout_of(
    configs: &[KVCacheConfig],
    page_size: usize,
    n_devices: usize,
    pages: &[usize],
) -> (KVLayout, Vec<Option<usize>>) {
    let ordered: Vec<&KVCacheConfig> = leaf_order(configs).map(|i| &configs[i]).collect();
    let groups = ordered
        .iter()
        .enumerate()
        .map(|(group_index, kv)| KVGroupLayout {
            group_index,
            arity: kv.arity,
            num_layers: kv.num_layers,
            slots_per_page: kv.slots_per_page(page_size),
            page_size,
            kv_heads_per_device: kv.kv_heads_per_device(n_devices),
            head_dim: kv.head_dim,
            dtype: kv.dtype,
            pages: pages.get(group_index).copied().unwrap_or(0),
            null_page_id: 0,
            bytes_per_page_per_device: kv.bytes_per_page_on_device(page_size, n_devices),
            scales: None,
        })
        .collect();
    let windows = ordered.iter().map(|kv| kv.sliding_window()).collect();
    (KVLayout { groups, n_devices }, windows)
}

/// One rank's view of a decoder whose `dcp` ranks each own whole device
/// pages: its `configs` read unsharded, over the device page of
/// `page_size / dcp` tokens. That is a TP1 pipeline stage's geometry, so a
/// DCP decoder imports a stage's pages through this view unchanged. A DCP
/// config's slots already count one rank's rows. `dcp` of 0 or 1 returns
/// `configs` and `page_size` as they are.
#[must_use]
pub fn rank_view(
    configs: &[KVCacheConfig],
    page_size: usize,
    dcp: usize,
) -> (Vec<KVCacheConfig>, usize) {
    if dcp <= 1 {
        return (configs.to_vec(), page_size);
    }
    let unsharded = configs
        .iter()
        .map(|kv| {
            let mut kv = kv.clone();
            if let KvStorage::Full { dcp, .. } = &mut kv.storage {
                *dcp = Dcp::Off;
            }
            kv
        })
        .collect();
    (unsharded, page_size / dcp)
}

/// The per-request ring groups among `configs` ([`KVCacheConfig::ring_rows`]),
/// which [`class_layout_of`] places after the paged groups.
#[must_use]
pub fn ring_groups(configs: &[KVCacheConfig]) -> usize {
    configs.iter().filter(|kv| kv.ring_rows().is_some()).count()
}

#[derive(Clone)]
pub struct PipelineExportConfig {
    pub capabilities: DisaggCapabilities,
    pub contract: PipelineContract,
}

/// The export a pipeline advertises: `contract`, keyed on the hand-off
/// `digest` a decoder's pipeline import must match, over `page_size`-token
/// pages.
///
/// # Errors
/// A page size past `u32`.
pub fn export_config(
    contract: PipelineContract,
    digest: Vec<u8>,
    page_size: usize,
    mut backend: String,
) -> Result<PipelineExportConfig, String> {
    backend.make_ascii_uppercase();
    Ok(PipelineExportConfig {
        capabilities: DisaggCapabilities {
            kv_export: true,
            kv_import: false,
            schema_version: PIPELINE_SCHEMA_VERSION,
            transport: backend,
            compat_digest: digest,
            tp_degree: 1,
            page_size: u32::try_from(page_size).map_err(|e| e.to_string())?,
            media: false,
            ..DisaggCapabilities::default()
        },
        contract,
    })
}

/// The pipeline's contract and the hand-off digest its export advertises,
/// which a decoder's pipeline import must match. `layout` is the complete
/// model's TP1 class layout ([`class_layout`]).
///
/// # Errors
/// A layout that is not the pipeline's, or a manifest the contract refuses.
pub fn handoff_digest(
    manifest: &PipelineManifest,
    mut layout: KVLayout,
    windows: &[Option<usize>],
) -> Result<(PipelineContract, Vec<u8>), String> {
    let architecture = manifest.stage_architecture()?;
    let mut leaves = manifest.leaf_classes()?;
    leaves.extend(manifest.row_leaf_classes()?);
    if layout.groups.len() < leaves.len() || layout.n_devices != 1 {
        return Err("export layout is not the pipeline's complete TP1 layout".into());
    }
    // A draft layer in the target's own leaves (Flash's MTP layer) is one
    // more layer of its class on the complete model.
    let draft_class = manifest.draft_layer_class();
    for (group, &class) in layout.groups.iter_mut().zip(&leaves) {
        let count = manifest
            .attention_types
            .iter()
            .filter(|attention| architecture.cache_classes(attention).contains(&class))
            .count()
            + usize::from(draft_class == Some(class));
        group.bytes_per_page_per_device =
            group.bytes_per_page_per_device / group.num_layers * count;
        group.num_layers = count;
    }
    let contract = PipelineContract::from_manifest(manifest)?;
    let digest = contract.handoff_digest(&contract.physical_digest(&layout, windows));
    Ok((contract, digest))
}

/// One per-request row leaf a pipeline artifact stage hands off: a recurrent
/// state, a row per layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageRows {
    /// The layers the stage holds, in its first slots.
    pub layers: usize,
    /// The layer slots the stage's row reserves, the widest stage's layers.
    pub slots: usize,
    /// The bytes of one layer's row on one device.
    pub row_bytes: usize,
    pub dtype: Dtype,
}

/// What one pipeline artifact stage hands off: its attention `groups` in leaf
/// order, each sized for the stage's slots of it, the layers it holds of
/// each (`held`), and its per-request row leaves after them, in leaf order.
#[derive(Clone, Debug)]
pub struct StageKv {
    pub groups: Vec<KVCacheConfig>,
    pub held: Vec<usize>,
    pub rows: Vec<StageRows>,
}

impl StageKv {
    /// Each leaf's layers and slots: the attention groups', then the rows'.
    fn split(&self) -> (Vec<usize>, Vec<usize>) {
        let layers = (self.held.iter().copied())
            .chain(self.rows.iter().map(|row| row.layers))
            .collect();
        let slots = (self.groups.iter().map(|kv| kv.num_layers))
            .chain(self.rows.iter().map(|row| row.slots))
            .collect();
        (layers, slots)
    }
}

/// A row leaf's stand-in group over `layers` rows, as a decoder's leaf layout
/// gives a recurrent state row ([`row_class_groups`]): a page is the rows one
/// request holds.
fn row_group(
    group_index: usize,
    row: &StageRows,
    layers: usize,
    page_size: usize,
) -> KVGroupLayout {
    KVGroupLayout {
        group_index,
        arity: 1,
        num_layers: layers,
        slots_per_page: layers,
        page_size,
        kv_heads_per_device: 1,
        head_dim: row.row_bytes / row.dtype.size_bytes().max(1),
        dtype: row.dtype,
        pages: 0,
        null_page_id: 0,
        bytes_per_page_per_device: row.row_bytes * layers,
        scales: None,
    }
}

/// What a pipeline artifact's stages hand their KV off under, built from the
/// artifact alone, as the supervisor and every stage build it. Every hand-off
/// carries the stages' split, so a decoder builds the contract from it.
pub struct ArtifactHandoff {
    pub contract: PipelineContract,
    /// The hand-off digest every stage's export advertises and a decoder's
    /// pipeline import must match: the model and the complete TP1 layout the
    /// stages' leaves make, which a decoder computes from its own artifact.
    pub digest: Vec<u8>,
}

impl ArtifactHandoff {
    /// The hand-off of the stages `stages` lists, in stage order, over
    /// `page_size`-token pages. `model` names the model the artifact records.
    /// The complete layout the digest covers holds each leaf's layers summed
    /// over the stages: the attention groups as a whole decoder's, then each
    /// row leaf as its leaf layout gives it.
    ///
    /// # Errors
    /// Stages that hand off different row leaves, or stages the contract
    /// refuses.
    pub fn new(model: String, stages: &[StageKv], page_size: usize) -> Result<Self, String> {
        let first = stages.first().ok_or("a pipeline has stages")?;
        if stages.iter().any(|stage| {
            stage.rows.len() != first.rows.len()
                || (stage.rows.iter().zip(&first.rows))
                    .any(|(a, b)| (a.row_bytes, a.dtype) != (b.row_bytes, b.dtype))
        }) {
            return Err("the pipeline's stages hand off different row leaves".into());
        }
        let (layers, slots): (Vec<_>, Vec<_>) = stages.iter().map(StageKv::split).unzip();
        let contract =
            PipelineContract::from_stage_leaves(model, &layers, Some(&slots), first.rows.len())?;
        let total = |leaf: usize| -> usize {
            (contract.layers.iter())
                .map(|layers| layers[leaf].len())
                .sum()
        };
        // One export builds every stage from one model, so the stages lay
        // out a leaf alike but for its layer count.
        let paged = contract.leaves.len() - first.rows.len();
        let complete: Vec<KVCacheConfig> = (0..paged)
            .map(|leaf| {
                let mut kv = (stages.iter().find_map(|stage| stage.groups.get(leaf)))
                    .expect("some stage holds every leaf")
                    .clone();
                kv.num_layers = total(leaf);
                kv
            })
            .collect();
        let (mut layout, mut windows) = class_layout_of(&complete, page_size, 1, &[]);
        for (index, row) in first.rows.iter().enumerate() {
            let group = row_group(layout.groups.len(), row, total(paged + index), page_size);
            layout.groups.push(group);
            windows.push(None);
        }
        let digest = engine_disagg::pipeline::carried_handoff_digest(
            &contract.physical_digest(&layout, &windows),
        );
        Ok(Self { contract, digest })
    }
}

/// A pipeline artifact stage's class layout, each leaf's window beside it,
/// over no pages: its attention groups in leaf order over `page_size`-token
/// pages, then its row leaves over their slots, as its export advertises
/// them.
#[must_use]
pub fn artifact_stage_layout(stage: &StageKv, page_size: usize) -> (KVLayout, Vec<Option<usize>>) {
    let (mut layout, mut windows) = class_layout_of(&stage.groups, page_size, 1, &[]);
    for row in &stage.rows {
        layout
            .groups
            .push(row_group(layout.groups.len(), row, row.slots, page_size));
        windows.push(None);
    }
    (layout, windows)
}

/// Refuses a decoder whose target cache would receive pages of another dtype.
pub(crate) fn validate_decode_kv_dtype(
    manifest: &PipelineManifest,
    model: &ModelParams,
) -> Result<(), String> {
    validate_decode_rows(manifest, model)?;
    validate_decode_kv_configs(manifest, &model.kv_cache_configs)
}

/// [`validate_decode_kv_dtype`] over a decoder's KV groups alone: refuses
/// groups that would receive pages of another dtype. A group's per-request
/// ring rows travel as a row leaf, which the import connector checks
/// against the stages' row leaves. The caller refuses recurrent state, which
/// has no KV group.
///
/// A group derived from a pipeline artifact carries no pin, so a leaf whose
/// dtype the architecture fixes
/// ([`engine_pp::manifest::StageArchitecture::leaf_dtype_pinned`]) is exempt
/// on either boot.
pub(crate) fn validate_decode_kv_configs(
    manifest: &PipelineManifest,
    configs: &[KVCacheConfig],
) -> Result<(), String> {
    // A packed group pins its dtype, so the dense scan below cannot see it:
    // the two sides must agree on packed or not first.
    let packed = configs.iter().any(KVCacheConfig::is_packed_fp4);
    if packed != (manifest.kv_dtype == engine_pp::manifest::FP4_KV_DTYPE) {
        return Err(format!(
            "decoder KV cache is {}, PP manifest exports {}",
            if packed {
                engine_core::FP4_KV_CACHE_FORMAT
            } else {
                "dense"
            },
            manifest.kv_dtype
        ));
    }
    if packed {
        return Ok(());
    }
    let expected = Dtype::parse_kv_cache_format(&manifest.kv_dtype)
        .ok_or_else(|| format!("unsupported PP KV dtype {}", manifest.kv_dtype))?;
    // A ring is a row leaf, so a group's leaf is its place in `leaf_order`.
    let pinned_leaves = manifest.stage_architecture()?.leaf_dtype_pinned();
    let mut groups = leaf_order(configs).map(|i| &configs[i]).enumerate();
    // A group whose dtype is no KV cache format (an indexer's f32 scales)
    // follows no --kv-cache-dtype, whether or not its source pinned it.
    if let Some((_, kv)) = groups.find(|&(leaf, kv)| {
        !(kv.dtype_pinned || pinned_leaves.get(leaf).is_some_and(|&pinned| pinned))
            && kv.dtype.kv_cache_format_name().is_some()
            && kv.dtype != expected
    }) {
        return Err(format!(
            "decoder --kv-cache-dtype is {}, PP manifest exports {}",
            kv.dtype.kv_cache_format_name().unwrap_or("unknown"),
            manifest.kv_dtype
        ));
    }
    Ok(())
}

/// A pipeline fragment carries a decoder's per-request rows (recurrent state
/// or a KV group's ring) only when its stages hold rows too (GLM-5.3-Flash's
/// KDA state and tail ring); for any other family the rows would be left
/// unwritten. The import connector matches the rows one for one.
pub(crate) fn validate_decode_rows(
    manifest: &PipelineManifest,
    model: &ModelParams,
) -> Result<(), String> {
    let stages_hold_rows = !manifest.row_leaf_classes()?.is_empty();
    let decoder_holds_rows =
        model.has_recurrent_state() || ring_groups(&model.kv_cache_configs) > 0;
    if decoder_holds_rows != stages_hold_rows {
        return Err(if stages_hold_rows {
            "pipeline stages hand off per-request rows this decoder does not hold".into()
        } else {
            "pipeline stages hand off none of this decoder's per-request rows (recurrent \
             state or a KV group's ring), which its first step would read unwritten"
                .into()
        });
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecodeProvenance {
    mef_sha256: String,
    checkpoint_revision: String,
    config_sha256: String,
    max_build: String,
    kv_dtype: String,
    checkpoint_weights_sha256: BTreeMap<String, String>,
    /// The `config.json` digest of the `DSpark` drafter the graph was
    /// compiled from; `gen_mef` writes it only for a manifest with a draft.
    #[serde(default)]
    dspark_draft_config_sha256: Option<String>,
    /// Set only by a `--self-draft --speculative-method mtp` export, whose
    /// graph fuses the checkpoint's own `NextN` draft: it decodes on the
    /// draft caches only a self-drafting last stage writes.
    #[serde(default)]
    self_draft: bool,
}

/// The decoder artifact `gen_mef --disagg-pipeline-manifest` wrote names the
/// pipeline's checkpoint, configuration and MAX build, for a manifest with
/// a `DSpark` draft the drafter config its graph was compiled from, and
/// whether the graph self-drafts its MTP.
pub(crate) fn validate_decode_artifact(
    manifest: &PipelineManifest,
    mef: &str,
    weights: &str,
    shards_verified_this_boot: bool,
) -> Result<(), String> {
    let sidecar = Path::new(mef).with_extension("dp.json");
    let provenance: DecodeProvenance = serde_json::from_slice(
        &std::fs::read(&sidecar).map_err(|e| format!("{}: {e}", sidecar.display()))?,
    )
    .map_err(|e| e.to_string())?;
    if provenance.kv_dtype != manifest.kv_dtype {
        return Err(format!(
            "decoder artifact KV dtype is {}, PP manifest exports {}",
            provenance.kv_dtype, manifest.kv_dtype
        ));
    }
    // A self-draft decoder's fused MTP reads the NextN caches only a
    // self-drafting last stage writes over the prompt, and a self-drafting
    // stage hands caches only a self-draft decoder has a group for, so the
    // two sides of the hand-off must agree on who drafts.
    let stage_self_drafts = manifest.speculation().is_some_and(|spec| spec.self_draft);
    if provenance.self_draft != stage_self_drafts {
        return Err(format!(
            "decoder artifact {} its MTP, but the PP manifest's last stage \
             speculation {} self-draft",
            if provenance.self_draft {
                "self-drafts"
            } else {
                "does not self-draft"
            },
            if stage_self_drafts {
                "does"
            } else {
                "does not"
            },
        ));
    }
    if manifest.checkpoint_weights_sha256.is_empty()
        || provenance.checkpoint_revision != manifest.checkpoint_revision
        || provenance.config_sha256 != manifest.config_sha256
        || provenance.max_build != manifest.max_build
        || provenance.checkpoint_weights_sha256 != manifest.checkpoint_weights_sha256
        || provenance.mef_sha256 != engine_core::mef_hash::mef_sha256(mef)?
    {
        return Err("decoder artifact identity disagrees with the PP checkpoint".into());
    }
    // validate_decode_draft checks the drafter the decoder loads; this checks
    // the one its graph was compiled for, which may be another checkpoint.
    if let Some(draft) = &manifest.dspark_draft
        && provenance.dspark_draft_config_sha256.as_ref() != Some(&draft.config_sha256)
    {
        return Err("decoder artifact was not compiled for the PP DSpark draft config".into());
    }
    let config_path = Path::new(mef).with_extension("checkpoint-config.json");
    if engine_core::mef_hash::mef_sha256(config_path.to_str().ok_or("config path is not UTF8")?)?
        != manifest.config_sha256
    {
        return Err("decoder configuration identity disagrees with PP".into());
    }
    let root = Path::new(weights);
    if !root.is_dir() {
        return Err("PP imports require the original checkpoint directory".into());
    }
    // `shards_verified_this_boot` covers the same digests against the same
    // bytes (the decoder's own load hashed them under the dKV gate and
    // the records agree); only an unverified boot pays the pass below.
    if shards_verified_this_boot {
        return Ok(());
    }
    check_decoder_shards(root, &manifest.checkpoint_weights_sha256, "the PP manifest")
}

/// Checks a decoder booted from a pipeline artifact against the PP
/// `manifest` at `manifest_path` by content, since the manifest's revision
/// and MAX build are labels the artifact does not carry: the checkpoint at
/// `weights` must hold exactly the manifest's shards, and its effective
/// configuration must equal the one the manifest verified.
///
/// A manifest with a `DSpark` draft also checks the drafter at
/// `draft_weights`, as on a registry decoder.
///
/// The decoder's KV layout is checked separately, against the manifest's
/// classes, as on a registry decoder.
///
/// # Errors
/// A manifest that records no shards, a checkpoint configuration that differs
/// from the manifest's, shards that differ from its record, or a `DSpark`
/// draft the decoder was given no drafter for or another drafter than.
pub(crate) fn validate_artifact_decoder(
    manifest: &PipelineManifest,
    manifest_path: &Path,
    weights: &str,
    draft_weights: Option<&str>,
) -> Result<(), String> {
    if manifest.dspark_draft.is_some() {
        let draft = draft_weights.ok_or(
            "the PP manifest carries a DSpark draft, and the decoder was given no \
             --spec-model-path",
        )?;
        validate_decode_draft(manifest, draft)?;
    }
    if manifest.checkpoint_weights_sha256.is_empty() {
        return Err(
            "the PP manifest records no checkpoint shards to check the decoder against".into(),
        );
    }
    let manifest_dir = manifest_path
        .parent()
        .ok_or("the PP manifest has no directory")?;
    manifest.checkpoint_config.verify(manifest_dir)?;
    let recorded = read_json(&manifest_dir.join(&manifest.checkpoint_config.path))?;
    let root = Path::new(weights);
    if !root.is_dir() {
        return Err("PP imports require the original checkpoint directory".into());
    }
    if effective_checkpoint_config(root)? != recorded {
        return Err(format!(
            "{}'s configuration differs from the one the PP manifest recorded",
            root.display()
        ));
    }
    check_decoder_shards(root, &manifest.checkpoint_weights_sha256, "the PP manifest")
}

/// The configuration `gen_mef_pp` records for the checkpoint at `root`:
/// `config.json`, with the EOS ids of `generation_config.json` when it sets
/// them. Compared as JSON values, so formatting does not matter.
fn effective_checkpoint_config(root: &Path) -> Result<serde_json::Value, String> {
    let mut config = read_json(&root.join("config.json"))?;
    let generation = root.join("generation_config.json");
    if generation.exists()
        && let Some(eos) = read_json(&generation)?.get("eos_token_id")
    {
        config
            .as_object_mut()
            .ok_or("the checkpoint configuration is not an object")?
            .insert("eos_token_id".to_owned(), eos.clone());
    }
    Ok(config)
}

fn read_json(path: &Path) -> Result<serde_json::Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Whether the decoder's own load already verified, this boot, the exact
/// shard record the PP manifest carries — the skip that saves the
/// import's re-hash of the same bytes.
///
/// The decision reads the verified shard MAP the load captured, never a
/// re-read of the sidecar: a sidecar republished in place after the load
/// (shards untouched) must not answer for what the load actually hashed,
/// or the skip would defeat the import's own check — the one that would
/// catch it. `gated` is the dKV tier attaching (the gate the load's
/// verification ran under); an ungated boot never verified a shard, and
/// an unrecorded or refused capture never verified this manifest's. A
/// verified capture of an EMPTY map (a sidecar recording no shards) never
/// skips: it hashed nothing, so `==` with a manifest that records shards
/// fails and the import verifies for itself.
#[cfg(feature = "dkv")]
pub(crate) fn decoder_shards_already_verified(
    gated: bool,
    target: &engine_core::CheckpointIdentity,
    manifest_shards: &BTreeMap<String, String>,
) -> bool {
    gated
        && match target {
            engine_core::CheckpointIdentity::Verified {
                verified_shards, ..
            } => verified_shards == manifest_shards,
            engine_core::CheckpointIdentity::Unrecorded
            | engine_core::CheckpointIdentity::Refused(_) => false,
        }
}

/// Checks the decoder's `DSpark` drafter (`spec_model_path`) against the
/// draft checkpoint a manifest with a draft records: its `config.json`, which
/// sets the taps and rotary embedding the draft reads its context with, and
/// its shards.
/// The contract digest binds the draft on both legs from the same manifest, so
/// without this a decoder serving another drafter of the same geometry would
/// import context KV its drafter cannot use, silently lowering acceptance.
pub(crate) fn validate_decode_draft(
    manifest: &PipelineManifest,
    spec_model_path: &str,
) -> Result<(), String> {
    let Some(draft) = &manifest.dspark_draft else {
        return Ok(());
    };
    let root = Path::new(spec_model_path);
    if spec_model_path.is_empty() || !root.is_dir() {
        return Err(
            "a PP manifest with a DSpark draft imports only into a decoder whose \
             --spec-model-path is the draft checkpoint directory"
                .into(),
        );
    }
    let config = root.join("config.json");
    if engine_core::mef_hash::mef_sha256(config.to_str().ok_or("draft config path is not UTF8")?)?
        != draft.config_sha256
    {
        return Err("decoder DSpark draft config.json differs from PP".into());
    }
    check_decoder_shards(
        root,
        &draft.checkpoint_weights_sha256,
        "the PP manifest's DSpark draft",
    )
}

/// Checks that `root` holds exactly `digests`' safetensors shards, each at
/// its digest, through the one rule every shard record shares.
fn check_decoder_shards(
    root: &Path,
    digests: &BTreeMap<String, String>,
    what: &str,
) -> Result<(), String> {
    engine_safetensors::verify_shards(root, digests, what).map(|_| ())
}

/// The NIXL fabric a stage's export brought up, which other NIXL users in its
/// process post on instead of building agents of their own.
#[cfg(feature = "dkv")]
pub type StageFabric = Arc<engine_disagg::nixl::Fabric>;
/// A build without `dkv` brings up no fabric.
#[cfg(not(feature = "dkv"))]
pub type StageFabric = std::convert::Infallible;

/// A read-only transport on stage 0's export `fabric`, which encoder pulls
/// READ an encoder's rows through, as a regular engine's pulls read through
/// its `media_transport`: it adds no agents and registers no KV, and it never
/// drains the fabric's notifications, which stay the export connector's.
///
/// # Errors
/// A fabric with no transport backend, or a failed metadata read.
#[cfg(feature = "dkv")]
pub fn media_importer(fabric: StageFabric) -> Result<Arc<dyn engine_disagg::KvTransport>, String> {
    Ok(Arc::new(engine_disagg::NixlTransport::importer(fabric)?))
}

/// Where stage 0 hands its export fabric to the rest of its process, which
/// lends encoder pulls a transport on it once the replica serves.
pub type ExportFabric = Published<StageFabric>;

/// A value one thread publishes and another takes once.
pub struct Published<T>(Mutex<Option<T>>);

impl<T> Default for Published<T> {
    fn default() -> Self {
        Self(Mutex::new(None))
    }
}

impl<T> Published<T> {
    pub fn publish(&self, value: T) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(value);
    }

    /// Takes the value, leaving none, so the slot never keeps it alive.
    #[must_use]
    pub fn take(&self) -> Option<T> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

/// One stage's export side: the connector over its arena and the fragment it
/// minted for each request still exported.
pub struct StageExport {
    connector: Arc<DisaggConnector>,
    handles: HashMap<u64, Vec<u8>>,
    page_size: usize,
    /// The leaves the stage holds and exports: a prefix of the pipeline's
    /// (the last stage alone holds a `DSpark` draft's).
    leaves: usize,
    /// Per leaf, whether it is a per-request row (a recurrent model's state
    /// or a KV group's ring) rather than pages over positions.
    row_leaves: Vec<bool>,
    /// Per leaf, the pool leaf whose table the coordinator sends for it.
    /// The leaf layout puts rows after the paged leaves, while the pool
    /// declares a KV group's ring among them, so the two orders can differ.
    /// Empty when they agree.
    pool_leaves: Vec<u32>,
}

impl StageExport {
    #[must_use]
    pub fn new(connector: Arc<DisaggConnector>, page_size: usize, leaves: usize) -> Self {
        Self::with_row_leaves(connector, page_size, leaves, Vec::new())
    }

    /// [`Self::new`] over a contract whose leaves `row_leaves[leaf]` says are
    /// rows.
    #[must_use]
    pub fn with_row_leaves(
        connector: Arc<DisaggConnector>,
        page_size: usize,
        leaves: usize,
        row_leaves: Vec<bool>,
    ) -> Self {
        Self {
            connector,
            handles: HashMap::new(),
            page_size,
            leaves,
            row_leaves,
            pool_leaves: Vec::new(),
        }
    }

    /// The pool leaf behind each exported leaf, in leaf order: whose table
    /// the coordinator sends for it.
    #[must_use]
    pub fn with_pool_leaves(mut self, pool_leaves: Vec<u32>) -> Self {
        self.pool_leaves = pool_leaves;
        self
    }

    /// Mints the fragment over `tables` (the coordinator's per-pool-leaf
    /// tables: the pages a reader of the whole prompt reads); each held leaf
    /// takes the table of its pool leaf, and the rest are ignored. A leaf
    /// outside the prefix cache (a `DSpark` draft's) holds no pages below
    /// the tokens the request computed, so its fragment starts at its first
    /// page. A replay returns the fragment minted first.
    ///
    /// # Errors
    /// Tables that do not cover the prompt, or the connector's refusal.
    pub fn export(
        &mut self,
        request: u64,
        tokens: &[i64],
        tables: &[WireTable],
        reservation: &[u8],
        lease_ms: u64,
        media_digest: &[u8],
    ) -> Result<Vec<u8>, String> {
        if let Some(bytes) = self.handles.get(&request) {
            return Ok(bytes.clone());
        }
        let n = tokens.len();
        let page = self.page_size.max(1);
        let groups = (0..self.leaves)
            .map(|group_index| {
                let leaf = match self.pool_leaves.get(group_index) {
                    Some(&leaf) => leaf,
                    None => u32::try_from(group_index).map_err(|e| e.to_string())?,
                };
                let table = tables
                    .iter()
                    .find(|table| table.leaf == leaf)
                    .ok_or("stage export tables miss a leaf the stage holds")?;
                let start = table.start_position as usize / page;
                // A row leaf's table is the request's one live row.
                let row = self.row_leaves.get(group_index).copied().unwrap_or(false);
                let covered = if row {
                    start == 0 && table.pages.len() == 1
                } else {
                    table.pages.len() == n.div_ceil(page).saturating_sub(start)
                };
                if !(table.start_position as usize).is_multiple_of(page) || !covered {
                    return Err("invalid stage export page coverage".to_string());
                }
                // Little id 0 is never a live page. The coordinator starts each
                // table at the leaf's first held page and never sends it.
                if table.pages.contains(&0) {
                    return Err("invalid stage export page coverage".to_string());
                }
                Ok(GroupPages {
                    group_index,
                    first_slot: start,
                    pages: table.pages.iter().map(|&p| p as usize).collect(),
                    origins: vec![engine_kv::PageOrigin::default(); table.pages.len()],
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let id = RequestId(request);
        let lease = (lease_ms != 0).then(|| Duration::from_millis(lease_ms));
        let raw = self
            .connector
            .export(
                id,
                &ExportSnapshot {
                    num_tokens: n,
                    replica: 0,
                    groups,
                },
                tokens,
                lease,
                &[],
            )
            .map_err(|e: KvTransferError| e.to_string())?;
        let mut handle = KvHandle::decode_checked(&raw).map_err(|e| e.to_string())?;
        handle.reservation = reservation.to_vec();
        // The coordinator holds the request's images; a stage holds only
        // their digest, which binds them to every stage's fragment.
        handle.media_digest = media_digest.to_vec();
        let bytes = handle.encode_to_bytes();
        // The coordinator owns the pages; the connector keeps the export
        // until a reader settles it.
        if !self.connector.on_release(id) {
            return Err("stage export did not retain its source pages".into());
        }
        self.handles.insert(request, bytes.clone());
        Ok(bytes)
    }

    /// Applies the coordinator's releases and reports the requests whose
    /// exports settled since the last poll.
    pub fn poll(&mut self, releases: &[Vec<u8>], unpublished: &[Vec<u8>]) -> Vec<u64> {
        for handle in releases {
            self.connector.release_export(handle);
        }
        for handle in unpublished {
            self.connector.release_unpublished_export(handle);
        }
        let settled: Vec<u64> = self
            .connector
            .poll()
            .released
            .into_iter()
            .map(|id| id.0)
            .collect();
        for id in &settled {
            self.handles.remove(id);
        }
        settled
    }

    /// Exports a reader may still read.
    #[must_use]
    pub fn pending(&self) -> bool {
        self.connector.pending()
    }
}

/// Brings up stage `stage`'s export connector over its arena's leaf views,
/// on a NIXL fabric of its own (`dkv` builds only), and returns that fabric
/// too. The connector is bound to the pipeline's `contract` and advertises
/// `layout`, the stage's class layout with each leaf's window, over each
/// leaf's pages. A stage holds no context-parallel ranks, so its pages are
/// TP1 pages of `page_size` tokens.
///
/// # Errors
/// A transport failure, or a stage leaf whose page is not its class page.
#[cfg(feature = "dkv")]
pub fn bring_up_stage_export(
    rt: &dyn engine_core::RuntimeBridge,
    cache: &engine_kv::UnifiedKvCache,
    contract: &PipelineContract,
    layout: (KVLayout, Vec<Option<usize>>),
    page_size: usize,
    stage: u32,
) -> Result<(StageExport, StageFabric), String> {
    use engine_core::disagg::{DisaggConfig, DisaggRole};
    use engine_disagg::{
        ConnectorSetup, LeafLayout,
        nixl::{Fabric, FabricConfig, Topology},
    };

    let fabric_layout = cache.fabric_layout();
    // SAFETY: a read-only address query, stored as an integer.
    let base = unsafe { rt.tensor_data(cache.arena_tensor(0)) } as usize;
    let mut leaf = LeafLayout::from_fabric(
        &fabric_layout,
        &[base],
        1,
        crate::unified_boot::arena_single_allocation(),
    );
    keep_handed_off_leaves(&mut leaf, contract.stage_leaves(stage as usize))?;
    let (mut kv_layout, windows) = layout;
    for (class, held) in kv_layout.groups.iter_mut().zip(&leaf.kv_layout.groups) {
        class.pages = held.pages;
    }
    kv_layout.groups.truncate(leaf.transfer.groups.len());
    if kv_layout
        .groups
        .iter()
        .zip(&leaf.transfer.groups)
        .any(|(class, leaf)| class.bytes_per_page_per_device != leaf.page_bytes)
    {
        return Err(
            "a stage leaf's page is not its KV group's class page (a padded stage \
             leaf cannot be handed off: run with --kv-jenga-max-padding-fraction 0)"
                .into(),
        );
    }
    let pool_leaves: Vec<u32> = leaf.leaves.iter().map(|id| u32::from(id.0)).collect();
    let fabric = Fabric::new(FabricConfig {
        name_prefix: "mach-pp-export".to_owned(),
        backend: None,
        devices: vec![0],
        topology: Topology::PerDevice,
        listen: false,
        libfabric_post_queue_size: None,
    })
    .map_err(|e| format!("building the NIXL fabric: {e}"))?;
    let transport = engine_disagg::NixlTransport::new(Arc::clone(&fabric), &leaf.transfer)?;
    let connector = DisaggConnector::new(
        ConnectorSetup {
            role: DisaggRole::Export,
            config: DisaggConfig {
                role: Some(DisaggRole::Export),
                ..DisaggConfig::default()
            },
            model_id: contract.model.clone(),
            kv_layout,
            windows: windows[..leaf.transfer.groups.len().min(windows.len())].to_vec(),
            transfer: leaf.transfer,
        },
        Arc::new(transport),
    )
    .hold_exports_past_lease(UNREAD_EXPORT_GRACE)
    .with_pipeline_stage(contract.digest.clone(), stage);
    let mut connector = connector;
    if engine_core::disagg::sim_kv_export_sink() {
        connector = connector.settle_exports_on_mint();
    }
    Ok((
        StageExport::with_row_leaves(
            Arc::new(connector),
            page_size,
            contract.stage_leaves(stage as usize),
            contract.row_leaves.clone(),
        )
        .with_pool_leaves(pool_leaves),
        fabric,
    ))
}

/// The complete model a decoder of `manifest` serves, by registry id: what
/// the advertised hand-off layout describes.
///
/// # Errors
/// A Gemma 4 or GLM-5.3 manifest, or an unregistered model.
#[expect(
    clippy::disallowed_methods,
    reason = "an export's registry fallback still reads the model registry"
)]
pub fn complete_model(manifest: &PipelineManifest) -> Result<ModelParams, String> {
    let id = match manifest.stage_architecture()? {
        engine_pp::manifest::StageArchitecture::Gemma4 => {
            return Err(
                "Gemma 4 has no registry entry, so its manifest pipeline has no decoder \
                 hand-off layout; serve the stages from their `max export` pipeline artifact \
                 with `engine-cli pipeline --model` instead"
                    .into(),
            );
        }
        engine_pp::manifest::StageArchitecture::MiniMaxM3 => {
            super::startup::MINIMAX_M3_1_REGISTRY_ID
        }
        engine_pp::manifest::StageArchitecture::GlmMoeDsa => {
            return Err(
                "GLM-5.3 has no registry entry, so its manifest pipeline has no decoder \
                 hand-off layout; serve the stages from their `max export` pipeline artifact \
                 with `engine-cli pipeline --model` instead"
                    .into(),
            );
        }
        engine_pp::manifest::StageArchitecture::Glm5Next => {
            engine_core::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY
        }
    };
    let mut model = engine_core::model_registry::params_for_id(id)
        .ok_or_else(|| format!("unregistered pipeline export model {id}"))?;
    model.page_size = manifest.page_size;
    // A self-drafting last stage hands off its draft layer's caches as well.
    // Only Flash reaches here self-drafting, and its MTP layer is one more
    // layer of the target's own groups and tail ring.
    if manifest.speculation().is_some_and(|spec| spec.self_draft) {
        engine_core::model_registry::grow_spec_target_layers(
            &mut model,
            engine_core::SpecAlgorithm::Mtp,
        );
    }
    apply_manifest_kv_format(&mut model, manifest)?;
    if let Some(draft) = &manifest.dspark_draft {
        model
            .kv_cache_configs
            .push(super::startup::dspark_draft_group(draft)?);
    }
    Ok(model)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, reason = "registry fixtures")]
mod tests {
    use super::*;

    /// Stages padded to the widest stage's slots, which hold a recurrent
    /// state row, hand off under the digest a whole decoder of the same model
    /// advertises: each leaf's layers sum over the stages, and the row leaf
    /// takes the geometry the decoder's leaf layout gives it.
    #[test]
    fn padded_stages_hand_their_state_rows_to_a_whole_decoder() {
        use engine_core::disagg::{DisaggConfig, DisaggRole};

        let model = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
            .expect("registered paged model");
        let (complete, page) = (&model.kv_cache_configs, model.page_size);
        let row = |layers, slots| StageRows {
            layers,
            slots,
            row_bytes: 64,
            dtype: Dtype::Float32,
        };
        // Stage 0 holds the larger half of each group, and stage 1 pads to it.
        let halves = |kv: &KVCacheConfig| (kv.num_layers.div_ceil(2), kv.num_layers / 2);
        let stages: Vec<StageKv> = [0, 1]
            .into_iter()
            .map(|stage| {
                let groups: Vec<KVCacheConfig> = (complete.iter())
                    .map(|kv| KVCacheConfig {
                        num_layers: halves(kv).0,
                        ..kv.clone()
                    })
                    .collect();
                let held = (complete.iter())
                    .map(|kv| {
                        if stage == 0 {
                            halves(kv).0
                        } else {
                            halves(kv).1
                        }
                    })
                    .collect();
                StageKv {
                    groups,
                    held,
                    rows: vec![if stage == 0 { row(3, 3) } else { row(2, 3) }],
                }
            })
            .collect();
        let handoff = ArtifactHandoff::new("pipeline/test".into(), &stages, page)
            .expect("the stages' hand-off");
        assert_eq!(handoff.contract.trailing_rows(), 1);
        assert_eq!(
            handoff.contract.split_slots(),
            [0, 1].map(|_| {
                let mut slots: Vec<usize> = complete.iter().map(|kv| halves(kv).0).collect();
                slots.push(3);
                slots
            })
        );

        // The decoder's leaf layout: its paged groups, then its state row of
        // five layers, a page being one request's rows.
        let (mut kv_layout, mut windows) = class_layout_of(complete, page, 1, &[]);
        kv_layout.groups.push(KVGroupLayout {
            group_index: kv_layout.groups.len(),
            arity: 1,
            num_layers: 5,
            slots_per_page: 5,
            page_size: page,
            kv_heads_per_device: 1,
            head_dim: 16,
            dtype: Dtype::Float32,
            pages: 0,
            null_page_id: 0,
            bytes_per_page_per_device: 5 * 64,
            scales: None,
        });
        windows.push(None);
        let n = kv_layout.groups.len();
        let leaf = engine_disagg::LeafLayout {
            transfer: engine_disagg::TransferLayout {
                groups: (kv_layout.groups.iter())
                    .map(|g| engine_disagg::GroupTransferLayout {
                        page_bytes: g.bytes_per_page_per_device,
                        data_bytes: g.bytes_per_page_per_device,
                        tensor_bytes: 0,
                        bases: vec![0],
                    })
                    .collect(),
                arenas: Vec::new(),
            },
            kv_layout,
            windows,
            leaves: (0..n)
                .map(|i| engine_core::LeafId(u16::try_from(i).unwrap()))
                .collect(),
            rows: (0..n).map(|i| i + 1 == n).collect(),
            scratch: vec![false; n],
        };
        let facts = crate::TransferFacts {
            model_id: "pipeline/test".into(),
            page_size: page,
            dcp: (1, 1),
        };
        let fabric = engine_disagg::LoopbackFabric::new();
        // SAFETY: nothing is read or written.
        let transport: Arc<dyn engine_disagg::KvTransport> =
            Arc::new(unsafe { engine_disagg::LoopbackTransport::new(fabric, 1) });
        let ordinary =
            crate::connector_setup(DisaggRole::Import, DisaggConfig::default(), &facts, &leaf);
        let connector =
            crate::carried_pipeline_connector(complete, page, (1, 1), ordinary, &leaf, &transport)
                .expect("the decoder's pipeline import");
        assert_eq!(connector.capabilities().compat_digest, handoff.digest);

        // A stage's own layout reserves its slots, row included.
        let (own, _) = artifact_stage_layout(&stages[1], page);
        let own_row = own.groups.last().expect("the stage's row group");
        assert_eq!(
            (own_row.num_layers, own_row.bytes_per_page_per_device),
            (3, 3 * 64)
        );
    }

    /// A paged decoder whose first KV group is a per-request scratch ring, as
    /// a compressor state is: eight fp32 rows a request, never published.
    fn ring_model() -> engine_core::ModelParams {
        let mut model = engine_core::test_models::windowed_full_hybrid();
        model.kv_cache_configs.insert(
            0,
            KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 1,
                head_dim: 1024,
                arity: 1,
                dtype: Dtype::Float32,
                dtype_pinned: true,
                storage: KvStorage::ring(8),
                ..KVCacheConfig::default()
            },
        );
        model
    }

    /// A pipeline artifact's decoder imports under the split each hand-off
    /// carries: it advertises the hand-off digest the stages' export does,
    /// and refuses a split that does not cover each of its groups' layers.
    #[test]
    fn a_carried_import_checks_the_split_a_hand_off_carries() {
        use engine_core::{
            RequestId,
            disagg::{DisaggConfig, DisaggRole},
        };
        use engine_disagg::pipeline::{PIPELINE_SCHEMA_VERSION, PipelineKvHandle, StageSplit};

        let model = engine_core::test_models::windowed_full_hybrid();
        let (complete, page) = (&model.kv_cache_configs, model.page_size);
        let stages: Vec<StageKv> = [0, 1]
            .into_iter()
            .map(|stage| {
                let groups: Vec<KVCacheConfig> = (complete.iter())
                    .map(|kv| KVCacheConfig {
                        num_layers: kv.num_layers / 2 + stage * (kv.num_layers % 2),
                        ..kv.clone()
                    })
                    .collect();
                StageKv {
                    held: groups.iter().map(|kv| kv.num_layers).collect(),
                    groups,
                    rows: Vec::new(),
                }
            })
            .collect();
        let handoff = ArtifactHandoff::new("pipeline/test".into(), &stages, page)
            .expect("the stages' hand-off");
        let (kv_layout, windows) = class_layout_of(complete, page, 1, &[]);
        let n = kv_layout.groups.len();
        let leaf = engine_disagg::LeafLayout {
            transfer: engine_disagg::TransferLayout {
                groups: (kv_layout.groups.iter())
                    .map(|g| engine_disagg::GroupTransferLayout {
                        page_bytes: g.bytes_per_page_per_device,
                        data_bytes: g.bytes_per_page_per_device,
                        tensor_bytes: 0,
                        bases: vec![0],
                    })
                    .collect(),
                arenas: Vec::new(),
            },
            kv_layout,
            windows,
            leaves: (0..n)
                .map(|i| engine_core::LeafId(u16::try_from(i).unwrap()))
                .collect(),
            rows: vec![false; n],
            scratch: vec![false; n],
        };
        let facts = crate::TransferFacts {
            model_id: "pipeline/test".into(),
            page_size: page,
            dcp: (1, 1),
        };
        let fabric = engine_disagg::LoopbackFabric::new();
        // SAFETY: nothing is read or written.
        let transport: Arc<dyn engine_disagg::KvTransport> =
            Arc::new(unsafe { engine_disagg::LoopbackTransport::new(fabric, 1) });
        let ordinary =
            crate::connector_setup(DisaggRole::Import, DisaggConfig::default(), &facts, &leaf);
        let connector =
            crate::carried_pipeline_connector(complete, page, (1, 1), ordinary, &leaf, &transport)
                .expect("the decoder's pipeline import");
        assert_eq!(connector.capabilities().compat_digest, handoff.digest);

        let mut split = handoff.contract.split();
        split[1][0] -= 1;
        let forged = PipelineKvHandle {
            schema_version: PIPELINE_SCHEMA_VERSION,
            contract_digest: handoff.contract.digest.clone(),
            compat_digest: handoff.digest.clone(),
            num_tokens: 1,
            token_digest: 0,
            stages: vec![Vec::new(); 2],
            reservation: Vec::new(),
            split: (split.iter())
                .map(|held| StageSplit {
                    leaf_layers: held.iter().map(|&n| u32::try_from(n).unwrap()).collect(),
                    leaf_slots: Vec::new(),
                })
                .collect(),
        };
        assert_eq!(
            connector.plan_import(RequestId(1), &forged.encode_to_bytes(), &[1, 2], &[]),
            Err(KvTransferError::LayoutMismatch)
        );
    }

    /// Stages that hold no rows refuse a decoder with rows of any kind, since
    /// its first step would read them unwritten.
    #[test]
    fn a_pipeline_import_refuses_a_decoder_with_rows_its_stages_lack() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest};

        let mut manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let ring = ring_model();
        assert!(
            ring.kv_cache_configs
                .iter()
                .any(|kv| kv.ring_rows().is_some())
        );
        manifest.kv_dtype = "bfloat16".into();
        let ring_error = validate_decode_kv_dtype(&manifest, &ring).unwrap_err();
        assert!(ring_error.contains("per-request rows"), "{ring_error}");

        let pooled = engine_core::model_registry::params_for_id(
            engine_core::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
        )
        .expect("registered state-pool model");
        assert!(pooled.state_pool.is_some());
        let pooled_error = validate_decode_kv_dtype(&manifest, &pooled).unwrap_err();
        assert!(pooled_error.contains("per-request rows"), "{pooled_error}");

        let paged = engine_core::test_models::windowed_full_hybrid();
        assert_eq!(validate_decode_kv_dtype(&manifest, &paged), Ok(()));

        let mut leaves = paged;
        leaves
            .recurrent_leaves
            .push(engine_core::config::RecurrentLeafConfig {
                id: "conv/global/k",
                num_layers: 2,
                row_shape: smallvec::smallvec![4, 8],
                dtype: Dtype::Bfloat16,
                tp_split_axis: Some(1),
            });
        assert!(leaves.state_pool.is_none());
        let leaves_error = validate_decode_kv_dtype(&manifest, &leaves).unwrap_err();
        assert!(leaves_error.contains("per-request rows"), "{leaves_error}");
    }

    /// Stages that hold rows pair with a decoder whose rows are a KV group's
    /// ring as with one whose rows are recurrent state; the import connector
    /// then matches them one for one. A decoder with no rows is refused.
    #[test]
    fn stages_with_rows_pair_with_a_ring_decoder() {
        use engine_pp::testing::glm_manifest;

        let mut manifest = glm_manifest(128, false);
        manifest.architecture = "glm5_next".into();
        assert!(!manifest.row_leaf_classes().unwrap().is_empty());
        let ring = ring_model();
        assert_eq!(validate_decode_rows(&manifest, &ring), Ok(()));
        let paged = engine_core::test_models::windowed_full_hybrid();
        let error = validate_decode_rows(&manifest, &paged).unwrap_err();
        assert!(error.contains("this decoder does not hold"), "{error}");
    }

    /// A ring group is a row leaf of the hand-off: the class layout places it
    /// after every paged group, as the leaf layout places the ring's leaf,
    /// with its window, and keeps the paged groups in config order.
    #[test]
    fn the_leaf_order_moves_a_ring_past_the_paged_groups_after_it() {
        let ring = ring_model();
        let configs = &ring.kv_cache_configs;
        let order: Vec<usize> = leaf_order(configs).collect();
        let at = configs
            .iter()
            .position(|kv| kv.ring_rows().is_some())
            .expect("a ring group");
        assert!(
            at + 1 < configs.len(),
            "the ring sits among the paged groups"
        );
        let mut expected: Vec<usize> = (0..configs.len()).filter(|&i| i != at).collect();
        expected.push(at);
        assert_eq!(order, expected);
    }

    #[test]
    fn the_class_layout_places_ring_groups_after_the_paged_groups() {
        let ring = ring_model();
        let configs = &ring.kv_cache_configs;
        let at = configs
            .iter()
            .position(|kv| kv.ring_rows().is_some())
            .expect("a ring group");
        assert!(at + 1 < configs.len(), "the ring is not already last");
        assert_eq!(ring_groups(configs), 1);
        let (layout, windows) = class_layout_of(configs, ring.page_size, 1, &[]);
        assert_eq!(layout.groups.len(), configs.len());
        let paged: Vec<&KVCacheConfig> = configs
            .iter()
            .filter(|kv| kv.ring_rows().is_none())
            .collect();
        for (group, kv) in layout.groups.iter().zip(&paged) {
            assert_eq!(group.num_layers, kv.num_layers);
            assert_eq!(
                group.bytes_per_page_per_device,
                kv.bytes_per_page_on_device(ring.page_size, 1)
            );
        }
        let last = layout.groups.last().unwrap();
        assert_eq!(last.group_index, configs.len() - 1);
        assert_eq!(
            last.slots_per_page,
            configs[at].slots_per_page(ring.page_size)
        );
        assert_eq!(
            last.bytes_per_page_per_device,
            configs[at].bytes_per_page_on_device(ring.page_size, 1)
        );
        let expected: Vec<Option<usize>> = paged
            .iter()
            .map(|kv| kv.sliding_window())
            .chain([configs[at].sliding_window()])
            .collect();
        assert_eq!(windows, expected);
    }

    /// The import connector counts a decoder's KV group rings, its scratch
    /// row leaves, among the rows the stages hand off. M3.1's stages hand
    /// off none: its own decoder pairs, a ring decoder is refused, and so is
    /// a decoder whose ring leaf is not a scratch leaf.
    #[test]
    fn a_ring_decoder_imports_its_ring_between_its_paged_groups_and_state_rows() {
        const STATE_BYTES: usize = 4096;
        let ring = ring_model();
        let (configs, page) = (&ring.kv_cache_configs, ring.page_size);
        let ring_config = configs
            .iter()
            .find(|kv| kv.ring_rows().is_some())
            .expect("a ring group");
        // The decoder's pool: its paged groups, its ring, then one recurrent
        // state row, each leaf's data from its own config rather than from
        // the class layout under test.
        let paged: Vec<&KVCacheConfig> = configs
            .iter()
            .filter(|kv| kv.ring_rows().is_none())
            .collect();
        let data: Vec<usize> = paged
            .iter()
            .chain([&ring_config])
            .map(|kv| kv.bytes_per_page_on_device(page, 1))
            .chain([STATE_BYTES])
            .collect();
        let n = data.len();
        let leaf = |data: &[usize]| {
            let (mut kv_layout, mut windows) = class_layout_of(configs, page, 1, &[]);
            let state = KVGroupLayout {
                group_index: n - 1,
                ..kv_layout.groups[0].clone()
            };
            kv_layout.groups.push(state);
            windows.push(None);
            engine_disagg::LeafLayout {
                transfer: engine_disagg::TransferLayout {
                    groups: data
                        .iter()
                        .map(|&bytes| engine_disagg::GroupTransferLayout {
                            page_bytes: bytes,
                            data_bytes: bytes,
                            tensor_bytes: 0,
                            bases: vec![0],
                        })
                        .collect(),
                    arenas: Vec::new(),
                },
                kv_layout,
                windows,
                leaves: (0..n)
                    .map(|i| engine_core::LeafId(u16::try_from(i).unwrap()))
                    .collect(),
                rows: (0..n).map(|i| i >= paged.len()).collect(),
                scratch: (0..n).map(|i| i == paged.len()).collect(),
            }
        };

        let (layout, windows) =
            import_class_layout(configs, page, &leaf(&data), 2).expect("ring plus state row");
        assert_eq!(layout.groups.len(), n);
        assert_eq!(windows.len(), n);
        for (i, (group, &bytes)) in layout.groups.iter().zip(&data).enumerate() {
            assert_eq!(group.group_index, i);
            assert_eq!(group.bytes_per_page_per_device, bytes, "group {i}");
        }
        let ring_group = &layout.groups[paged.len()];
        assert_eq!(ring_group.num_layers, ring_config.num_layers);
        assert_eq!(windows[paged.len()], ring_config.sliding_window());
        assert_eq!(windows[n - 1], None);

        let error = import_class_layout(configs, page, &leaf(&data), 1)
            .expect_err("one row short of the decoder's");
        assert!(
            error.contains("hand off 1 per-request row leaves")
                && error.contains("holds 2 (1 KV group rings, 1 recurrent state rows)"),
            "{error}"
        );

        let mut padded = data.clone();
        padded[paged.len()] += 64;
        let error = import_class_layout(configs, page, &leaf(&padded), 2)
            .expect_err("a ring leaf whose data is not the ring's class page");
        assert!(error.contains("not its KV group's class page"), "{error}");
    }

    #[test]
    fn a_pipeline_import_counts_the_decoders_rings_as_row_leaves() {
        use engine_core::disagg::{DisaggConfig, DisaggRole};
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest};

        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let fabric = engine_disagg::LoopbackFabric::new();
        // SAFETY: nothing is read or written.
        let transport: Arc<dyn engine_disagg::KvTransport> =
            Arc::new(unsafe { engine_disagg::LoopbackTransport::new(fabric, 1) });
        // The decoder's leaf layout over `configs`, its rings marked scratch
        // when `rings_scratch` is set.
        let leaf = |configs: &[KVCacheConfig], page: usize, rings_scratch: bool| {
            let (kv_layout, windows) = class_layout_of(configs, page, 1, &[]);
            let n = kv_layout.groups.len();
            let paged = n - ring_groups(configs);
            engine_disagg::LeafLayout {
                transfer: engine_disagg::TransferLayout {
                    groups: kv_layout
                        .groups
                        .iter()
                        .map(|g| engine_disagg::GroupTransferLayout {
                            page_bytes: g.bytes_per_page_per_device,
                            data_bytes: g.bytes_per_page_per_device,
                            tensor_bytes: 0,
                            bases: vec![0],
                        })
                        .collect(),
                    arenas: Vec::new(),
                },
                kv_layout,
                windows,
                leaves: (0..n)
                    .map(|i| engine_core::LeafId(u16::try_from(i).unwrap()))
                    .collect(),
                rows: (0..n).map(|i| i >= paged).collect(),
                scratch: (0..n).map(|i| rings_scratch && i >= paged).collect(),
            }
        };
        let connect = |configs: &[KVCacheConfig], page: usize, leaf: &engine_disagg::LeafLayout| {
            let facts = crate::TransferFacts {
                model_id: "pipeline/test".into(),
                page_size: page,
                dcp: (1, 1),
            };
            let ordinary =
                crate::connector_setup(DisaggRole::Import, DisaggConfig::default(), &facts, leaf);
            crate::pipeline_connector(
                PipelineContract::from_manifest(&manifest).expect("the test manifest"),
                manifest.dspark_draft.as_ref().map(|draft| draft.window),
                configs,
                page,
                (1, 1),
                ordinary,
                leaf,
                &transport,
                None,
            )
            .err()
        };

        let own = complete_model(&manifest).expect("the M3.1 model");
        assert_eq!(ring_groups(&own.kv_cache_configs), 0);
        let own_leaf = leaf(&own.kv_cache_configs, own.page_size, true);
        assert_eq!(
            connect(&own.kv_cache_configs, own.page_size, &own_leaf),
            None
        );

        let ring = ring_model();
        let configs = &ring.kv_cache_configs;
        assert_eq!(ring_groups(configs), 1);
        let error = connect(
            configs,
            ring.page_size,
            &leaf(configs, ring.page_size, true),
        )
        .expect("a ring the stages do not hand off is refused");
        assert!(
            error.contains("hand off 0 per-request row leaves")
                && error.contains("1 KV group rings"),
            "{error}"
        );
        let error = connect(
            configs,
            ring.page_size,
            &leaf(configs, ring.page_size, false),
        )
        .expect("a ring leaf that is not scratch is refused");
        assert!(error.contains("not its KV groups' rings"), "{error}");
    }

    /// A speculative artifact's verify ring is a scratch row after its
    /// recurrent state rows, which no stage hands off: it is not a KV
    /// group's ring, so a GLM-5.3-Flash `.m` decoder counts none. A KV
    /// group's ring leads the rows, and a scratch row among the state rows
    /// is refused.
    #[test]
    fn a_verify_ring_after_the_state_rows_is_not_a_kv_group_ring() {
        // Two paged leaves, then `kinds` row leaves: `r` a KV group's ring
        // or verify ring (scratch), `s` a recurrent state row.
        let leaf = |kinds: &str| {
            let rows: Vec<bool> = [false, false]
                .into_iter()
                .chain(kinds.chars().map(|_| true))
                .collect();
            let scratch = [false, false]
                .into_iter()
                .chain(kinds.chars().map(|kind| kind == 'r'))
                .collect();
            engine_disagg::LeafLayout {
                transfer: engine_disagg::TransferLayout {
                    groups: Vec::new(),
                    arenas: Vec::new(),
                },
                kv_layout: KVLayout {
                    groups: Vec::new(),
                    n_devices: 1,
                },
                windows: Vec::new(),
                leaves: Vec::new(),
                rows,
                scratch,
            }
        };
        // Flash's conv, recurrent state and tail ring, then the verify ring.
        assert_eq!(ring_row_leaves(&leaf("sssr")), Ok(0));
        assert_eq!(ring_row_leaves(&leaf("sss")), Ok(0));
        assert_eq!(ring_row_leaves(&leaf("r")), Ok(1));
        assert_eq!(ring_row_leaves(&leaf("rsssr")), Ok(1));
        assert_eq!(ring_row_leaves(&leaf("")), Ok(0));
        let error = ring_row_leaves(&leaf("srs")).unwrap_err();
        assert!(error.contains("among its recurrent state rows"), "{error}");
    }

    /// A self-drafting last stage holds the verify ring past the leaves its
    /// contract hands off, so its export covers only the handed-off leaves.
    #[test]
    fn a_stage_export_keeps_only_the_leaves_it_hands_off() {
        // Two paged leaves, then `kinds` row leaves: `r` a scratch row, `s`
        // a recurrent state row.
        let leaf = |kinds: &str| {
            let rows: Vec<bool> = [false, false]
                .into_iter()
                .chain(kinds.chars().map(|_| true))
                .collect();
            let n = rows.len();
            engine_disagg::LeafLayout {
                transfer: engine_disagg::TransferLayout {
                    groups: (0..n)
                        .map(|_| engine_disagg::GroupTransferLayout {
                            page_bytes: 1,
                            data_bytes: 1,
                            tensor_bytes: 0,
                            bases: vec![0],
                        })
                        .collect(),
                    arenas: Vec::new(),
                },
                kv_layout: KVLayout {
                    groups: Vec::new(),
                    n_devices: 1,
                },
                windows: vec![None; n],
                leaves: (0..n)
                    .map(|i| engine_core::LeafId(u16::try_from(i).unwrap()))
                    .collect(),
                scratch: [false, false]
                    .into_iter()
                    .chain(kinds.chars().map(|kind| kind == 'r'))
                    .collect(),
                rows,
            }
        };
        // Flash's last stage: conv, recurrent state and tail ring, then the
        // verify ring.
        let mut last = leaf("sssr");
        keep_handed_off_leaves(&mut last, 5).expect("the verify ring is dropped");
        assert_eq!(last.transfer.groups.len(), 5);
        assert_eq!(last.leaves.len(), 5);
        assert_eq!(last.rows, [false, false, true, true, true]);
        assert_eq!(last.scratch, [false; 5]);
        assert_eq!(last.windows.len(), 5);
        // A stage without one keeps every leaf.
        let mut earlier = leaf("sss");
        keep_handed_off_leaves(&mut earlier, 5).expect("nothing to drop");
        assert_eq!(earlier.transfer.groups.len(), 5);
        // Only a trailing scratch row may sit past the handed-off leaves.
        assert!(keep_handed_off_leaves(&mut leaf("sss"), 4).is_err());
        assert!(keep_handed_off_leaves(&mut leaf("ss"), 5).is_err());
    }

    #[test]
    fn an_artifact_decoder_is_checked_by_its_checkpoints_content() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest, with_m31_dspark_draft};

        let root =
            std::env::temp_dir().join(format!("mach-pp-artifact-decoder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (pp, weights) = (root.join("pp"), root.join("weights"));
        std::fs::create_dir_all(&pp).unwrap();
        std::fs::create_dir_all(&weights).unwrap();
        let hash = |path: &Path| engine_core::mef_hash::mef_sha256(path.to_str().unwrap()).unwrap();
        // gen_mef_pp re-serializes the config with the generation EOS ids
        // merged in, so the decoder's files never match it byte for byte.
        std::fs::write(
            pp.join("checkpoint-config.json"),
            "{\n  \"hidden_size\": 64,\n  \"eos_token_id\": [1, 2]\n}",
        )
        .unwrap();
        std::fs::write(
            weights.join("config.json"),
            r#"{"eos_token_id":1,"hidden_size":64}"#,
        )
        .unwrap();
        std::fs::write(
            weights.join("generation_config.json"),
            r#"{"eos_token_id":[1,2]}"#,
        )
        .unwrap();
        std::fs::write(weights.join("model.safetensors"), b"weights").unwrap();
        let mut manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        manifest.checkpoint_config = engine_pp::manifest::Artifact {
            path: "checkpoint-config.json".into(),
            sha256: hash(&pp.join("checkpoint-config.json")),
        };
        manifest.checkpoint_weights_sha256 = [(
            "model.safetensors".to_owned(),
            hash(&weights.join("model.safetensors")),
        )]
        .into_iter()
        .collect();
        let path = pp.join("pipeline.json");
        let check = |manifest: &PipelineManifest| {
            validate_artifact_decoder(manifest, &path, weights.to_str().unwrap(), None)
        };

        assert_eq!(check(&manifest), Ok(()));

        std::fs::write(
            weights.join("generation_config.json"),
            r#"{"eos_token_id":[1]}"#,
        )
        .unwrap();
        let error = check(&manifest).unwrap_err();
        assert!(error.contains("configuration differs"), "{error}");
        std::fs::write(
            weights.join("generation_config.json"),
            r#"{"eos_token_id":[1,2]}"#,
        )
        .unwrap();

        std::fs::write(
            weights.join("config.json"),
            r#"{"eos_token_id":1,"hidden_size":32}"#,
        )
        .unwrap();
        let error = check(&manifest).unwrap_err();
        assert!(error.contains("configuration differs"), "{error}");
        std::fs::write(
            weights.join("config.json"),
            r#"{"eos_token_id":1,"hidden_size":64}"#,
        )
        .unwrap();

        std::fs::write(weights.join("model.safetensors"), b"other weights").unwrap();
        assert!(check(&manifest).is_err());
        std::fs::write(weights.join("model.safetensors"), b"weights").unwrap();

        // A DSpark manifest checks the drafter as a registry decoder does.
        let dspark_manifest = with_m31_dspark_draft(manifest.clone());
        let error = check(&dspark_manifest).unwrap_err();
        assert!(error.contains("no --spec-model-path"), "{error}");
        let drafter = root.join("drafter");
        std::fs::create_dir_all(&drafter).unwrap();
        std::fs::write(drafter.join("model.safetensors"), b"draft").unwrap();
        std::fs::write(drafter.join("config.json"), b"other taps").unwrap();
        let with_drafter = |manifest: &PipelineManifest| {
            validate_artifact_decoder(manifest, &path, weights.to_str().unwrap(), drafter.to_str())
        };
        let error = with_drafter(&dspark_manifest).unwrap_err();
        assert!(error.contains("config.json differs"), "{error}");
        std::fs::write(drafter.join("config.json"), b"draft config").unwrap();
        assert_eq!(with_drafter(&dspark_manifest), Ok(()));
        let mut unrecorded = manifest;
        unrecorded.checkpoint_weights_sha256.clear();
        let error = check(&unrecorded).unwrap_err();
        assert!(error.contains("records no checkpoint shards"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_artifact_decoders_groups_are_checked_like_a_registry_decoders() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest};

        let mut manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        manifest.kv_dtype = "bfloat16".into();
        let paged = engine_core::test_models::windowed_full_hybrid();
        assert_eq!(
            validate_decode_kv_configs(&manifest, &paged.kv_cache_configs),
            validate_decode_kv_dtype(&manifest, &paged),
        );
        // A ring group passes the group check: its rows travel as a row
        // leaf, which the import connector matches against the stages'.
        let mut ring = paged.kv_cache_configs.clone();
        ring[0].storage = KvStorage::ring(4);
        assert_eq!(validate_decode_kv_configs(&manifest, &ring), Ok(()));
        let (layout, windows) = class_layout_of(&paged.kv_cache_configs, paged.page_size, 1, &[]);
        assert_eq!((layout, windows), class_layout(&paged, 1, &[]));
    }

    /// A stage whose pool declares a KV group's ring between its paged
    /// leaves exports each leaf from the coordinator's table for its pool
    /// leaf: the ring, last in leaf order, is the request's one row however
    /// long the prompt.
    #[test]
    fn a_stage_exports_each_leaf_from_its_pool_leaves_table() {
        use engine_core::disagg::{DisaggConfig, DisaggRole};
        const PAGE: usize = 16;
        const PAGE_BYTES: usize = 64;
        const PAGES: usize = 8;

        let tensor = (PAGES + 1) * PAGE_BYTES;
        let arena = vec![0u8; 2 * tensor];
        let base = arena.as_ptr() as usize;
        let group = |group_index| engine_kv::KVGroupLayout {
            group_index,
            arity: 1,
            num_layers: 1,
            page_size: PAGE,
            slots_per_page: PAGE,
            kv_heads_per_device: 1,
            head_dim: 32,
            dtype: Dtype::Bfloat16,
            pages: PAGES,
            null_page_id: 0,
            bytes_per_page_per_device: PAGE_BYTES,
            scales: None,
        };
        let fabric = engine_disagg::LoopbackFabric::new();
        // SAFETY: the arena outlives the connector, and nothing reads it.
        let transport = Arc::new(unsafe { engine_disagg::LoopbackTransport::new(fabric, 1) });
        let connector = DisaggConnector::new(
            engine_disagg::ConnectorSetup {
                role: DisaggRole::Export,
                config: DisaggConfig {
                    role: Some(DisaggRole::Export),
                    ..DisaggConfig::default()
                },
                model_id: "pipeline/test".into(),
                kv_layout: KVLayout {
                    groups: vec![group(0), group(1)],
                    n_devices: 1,
                },
                windows: vec![None, None],
                transfer: engine_disagg::TransferLayout {
                    groups: (0..2)
                        .map(|g| engine_disagg::GroupTransferLayout {
                            page_bytes: PAGE_BYTES,
                            data_bytes: PAGE_BYTES,
                            tensor_bytes: tensor,
                            bases: vec![base + g * tensor],
                        })
                        .collect(),
                    arenas: Vec::new(),
                },
            },
            transport,
        )
        .with_pipeline_stage(vec![7; 32], 0);
        // Pool leaf 0 is paged and leaf 2 the ring; leaf 1, another paged
        // leaf the hand-off does not carry here, sits between them.
        let mut export =
            StageExport::with_row_leaves(Arc::new(connector), PAGE, 2, vec![false, true])
                .with_pool_leaves(vec![0, 2]);
        let tokens: Vec<i64> = (0..40).collect();
        let tables = [
            WireTable {
                leaf: 0,
                start_position: 0,
                pages: vec![3, 4, 5],
            },
            WireTable {
                leaf: 1,
                start_position: 0,
                pages: vec![6, 7, 8],
            },
            WireTable {
                leaf: 2,
                start_position: 0,
                pages: vec![2],
            },
        ];
        let bytes = export
            .export(1, &tokens, &tables, &[], 0, &[])
            .expect("the stage exports its leaves");
        let handle = KvHandle::decode_checked(&bytes).unwrap();
        let pages: Vec<Vec<u32>> = handle.groups.iter().map(|g| g.page_ids.clone()).collect();
        assert_eq!(pages, vec![vec![3, 4, 5], vec![2]]);

        // A ring table of more than its one row is refused, as is a missing
        // one.
        let mut export =
            StageExport::with_row_leaves(export.connector.clone(), PAGE, 2, vec![false, true])
                .with_pool_leaves(vec![0, 2]);
        let mut wide = tables.clone();
        wide[2].pages = vec![2, 6];
        assert!(export.export(2, &tokens, &wide, &[], 0, &[]).is_err());
        let error = export
            .export(3, &tokens, &tables[..2], &[], 0, &[])
            .unwrap_err();
        assert!(error.contains("miss a leaf"), "{error}");
        drop(export);
        drop(arena);
    }

    #[test]
    fn an_artifact_decoder_keeps_the_dtype_of_a_leaf_the_graph_fixes() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest};

        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        assert_eq!(manifest.kv_dtype, "float8_e4m3fn");
        let mut model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
                .expect("registered");
        model.apply_kv_cache_dtype_override(Dtype::Float8E4M3fn);
        // An artifact records each cache's dtype and no pin.
        let mut groups = model.kv_cache_configs.clone();
        for kv in &mut groups {
            kv.dtype_pinned = false;
        }
        assert_eq!(
            groups.iter().map(|kv| kv.dtype).collect::<Vec<_>>(),
            [Dtype::Float8E4M3fn, Dtype::Bfloat16]
        );
        assert_eq!(validate_decode_kv_configs(&manifest, &groups), Ok(()));

        groups[0].dtype = Dtype::Bfloat16;
        let error = validate_decode_kv_configs(&manifest, &groups).unwrap_err();
        assert!(
            error.contains("is bfloat16, PP manifest exports float8_e4m3fn"),
            "{error}"
        );
    }

    #[test]
    fn a_ring_group_takes_no_paged_leaf_in_the_dtype_check() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest};

        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let mut model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
                .expect("registered");
        model.apply_kv_cache_dtype_override(Dtype::Float8E4M3fn);
        let mut groups = model.kv_cache_configs.clone();
        for kv in &mut groups {
            kv.dtype_pinned = false;
        }
        // A ring ahead of the index-K group, which stays leaf 1.
        let mut ring = groups[0].clone();
        ring.storage = KvStorage::ring(8);
        groups.insert(1, ring);
        assert_eq!(validate_decode_kv_configs(&manifest, &groups), Ok(()));

        // The ring is a row leaf, past the leaves the architecture fixes.
        groups[1].dtype = Dtype::Bfloat16;
        groups[2].dtype_pinned = true;
        let error = validate_decode_kv_configs(&manifest, &groups).unwrap_err();
        assert!(
            error.contains("is bfloat16, PP manifest exports float8_e4m3fn"),
            "{error}"
        );
    }

    #[test]
    fn the_pinned_leaves_are_the_ones_each_stage_registry_entry_pins() {
        use engine_core::model_registry::{GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY, params_for_id};
        use engine_pp::manifest::StageArchitecture;

        for (architecture, id) in [
            (
                StageArchitecture::MiniMaxM3,
                "modular/MiniMax-M3.1-preview-tp",
            ),
            (
                StageArchitecture::Glm5Next,
                GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
            ),
        ] {
            let model = params_for_id(id).expect("registered");
            let pinned = architecture.leaf_dtype_pinned();
            assert_eq!(pinned.len(), architecture.num_leaves(), "{id}");
            assert_eq!(
                model.kv_cache_configs[..pinned.len()]
                    .iter()
                    .map(|kv| kv.dtype_pinned)
                    .collect::<Vec<_>>(),
                pinned,
                "{id}"
            );
        }
    }

    #[test]
    fn the_class_layout_is_one_group_per_kv_config() {
        let mut model = engine_core::test_models::windowed_full_hybrid();
        model.page_size = 256;
        let (layout, windows) = class_layout(&model, 1, &[7]);
        assert_eq!(layout.groups.len(), model.kv_cache_configs.len());
        assert_eq!(layout.groups[0].pages, 7);
        assert_eq!(windows.len(), layout.groups.len());
        for (group, kv) in layout.groups.iter().zip(&model.kv_cache_configs) {
            assert_eq!(
                group.bytes_per_page_per_device,
                kv.bytes_per_page_on_device(256, 1)
            );
        }
    }

    #[test]
    fn a_decoder_serves_the_drafter_a_draft_manifest_records() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest, with_m31_dspark_draft};

        let root =
            std::env::temp_dir().join(format!("mach-pp-decode-draft-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let dir = root.to_str().unwrap();
        let plain = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        assert_eq!(validate_decode_draft(&plain, ""), Ok(()));
        let manifest = with_m31_dspark_draft(plain);
        assert!(validate_decode_draft(&manifest, "").is_err());
        assert!(validate_decode_draft(&manifest, root.join("missing").to_str().unwrap()).is_err());
        std::fs::write(root.join("model.safetensors"), b"draft").unwrap();
        assert!(validate_decode_draft(&manifest, dir).is_err());
        std::fs::write(root.join("config.json"), b"draft config").unwrap();
        assert_eq!(validate_decode_draft(&manifest, dir), Ok(()));
        std::fs::write(root.join("config.json"), b"other taps").unwrap();
        let error = validate_decode_draft(&manifest, dir).unwrap_err();
        assert!(error.contains("config.json differs"), "{error}");
        std::fs::write(root.join("config.json"), b"draft config").unwrap();
        std::fs::write(root.join("model.safetensors"), b"another draft").unwrap();
        let error = validate_decode_draft(&manifest, dir).unwrap_err();
        assert!(
            error.contains("does not match the sha256 that the PP manifest's DSpark draft"),
            "{error}"
        );
        std::fs::write(root.join("model.safetensors"), b"draft").unwrap();
        std::fs::write(root.join("extra.safetensors"), b"extra").unwrap();
        let error = validate_decode_draft(&manifest, dir).unwrap_err();
        assert!(error.contains("does not record exactly"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_boot_that_verified_the_checkpoint_skips_the_imports_rehash() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest};

        let root = std::env::temp_dir().join(format!("mach-pp-decode-skip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let weights = root.join("weights");
        std::fs::create_dir_all(&weights).unwrap();
        // A record whose digest disagrees with the bytes on disk: the skip
        // is the only way this validates, which is the point — a load that
        // already verified an equal record this boot must not pay the
        // import's re-hash.
        std::fs::write(weights.join("model.safetensors"), b"other bytes").unwrap();
        let mut manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        manifest.checkpoint_weights_sha256 = [("model.safetensors".to_owned(), "0".repeat(64))]
            .into_iter()
            .collect();
        let mef = root.join("decode.mef");
        std::fs::write(&mef, b"graph").unwrap();
        std::fs::write(root.join("decode.checkpoint-config.json"), b"config").unwrap();
        let provenance = serde_json::json!({
            "mef_sha256": engine_core::mef_hash::mef_sha256(mef.to_str().unwrap()).unwrap(),
            "checkpoint_revision": manifest.checkpoint_revision,
            "config_sha256": manifest.config_sha256,
            "max_build": manifest.max_build,
            "kv_dtype": manifest.kv_dtype,
            "checkpoint_weights_sha256": manifest.checkpoint_weights_sha256,
        });
        std::fs::write(
            root.join("decode.dp.json"),
            serde_json::to_string(&provenance).unwrap(),
        )
        .unwrap();
        let (mef, weights) = (mef.to_str().unwrap(), weights.to_str().unwrap());
        assert!(validate_decode_artifact(&manifest, mef, weights, false).is_err());
        assert_eq!(
            validate_decode_artifact(&manifest, mef, weights, true),
            Ok(())
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The skip's DECISION, not its consumer: only the verified map the
    /// load hashed equals the manifest's record on a gated boot — a
    /// capture that verified nothing (`Ok(0)` record, unrecorded or
    /// refused), a map that disagrees (the sidecar republished in place
    /// after the load, shards untouched), or an ungated boot all keep
    /// the import's own verification.
    #[cfg(feature = "dkv")]
    #[test]
    fn only_the_maps_the_load_verified_decides_the_imports_rehash_skip() {
        use std::collections::BTreeMap;

        use engine_core::CheckpointIdentity;

        let manifest_shards: BTreeMap<String, String> =
            [("model.safetensors".to_owned(), "a".repeat(64))]
                .into_iter()
                .collect();
        let verified = |shards: BTreeMap<String, String>| CheckpointIdentity::Verified {
            identity: "identity".to_owned(),
            verified_shards: shards,
        };
        let same = verified(manifest_shards.clone());
        assert!(
            decoder_shards_already_verified(true, &same, &manifest_shards),
            "the map the load hashed, equal to the manifest's, skips the rehash"
        );
        // The load read the sidecar BEFORE a republish in place changed
        // the recorded digests (shards untouched): the disk record would
        // now match the manifest, but the load never verified it.
        let republished = verified(
            [("model.safetensors".to_owned(), "b".repeat(64))]
                .into_iter()
                .collect(),
        );
        assert!(!decoder_shards_already_verified(
            true,
            &republished,
            &manifest_shards
        ));
        // A sidecar that records no shards verifies nothing (`Ok(0)`), so
        // it must not answer for a manifest that records shards.
        assert!(!decoder_shards_already_verified(
            true,
            &verified(BTreeMap::new()),
            &manifest_shards
        ));
        assert!(!decoder_shards_already_verified(
            true,
            &CheckpointIdentity::Unrecorded,
            &manifest_shards
        ));
        assert!(!decoder_shards_already_verified(
            true,
            &CheckpointIdentity::Refused("moved".to_owned()),
            &manifest_shards
        ));
        assert!(
            !decoder_shards_already_verified(false, &same, &manifest_shards),
            "an ungated boot never hashed a shard; the import verifies"
        );
    }

    /// Gemma 4 and GLM-5.3 have no registry entry to describe a decoder's KV
    /// layout, so their manifest pipelines refuse to export or to read a
    /// decoder's share.
    #[test]
    fn a_gemma4_or_glm_pipeline_has_no_decoder_handoff_layout() {
        let mut manifest = engine_pp::testing::glm_manifest(128, false);
        let error = complete_model(&manifest).unwrap_err();
        assert!(error.contains("GLM-5.3 has no registry entry"), "{error}");
        assert!(error.contains("engine-cli pipeline --model"), "{error}");
        manifest.architecture = "gemma4".into();
        let error = complete_model(&manifest).unwrap_err();
        assert!(error.contains("Gemma 4 has no registry entry"), "{error}");
        assert!(error.contains("engine-cli pipeline --model"), "{error}");
    }

    #[test]
    fn a_self_draft_decoder_pairs_only_with_a_self_drafting_last_stage() {
        use engine_pp::{
            manifest::{Artifact, Speculation, digest_hex},
            testing::{M31_STAGE_LAYERS, minimax_m3_manifest},
        };

        let root =
            std::env::temp_dir().join(format!("mach-pp-decode-self-draft-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let weights = root.join("weights");
        std::fs::create_dir_all(&weights).unwrap();
        let hash = |path: &Path| engine_core::mef_hash::mef_sha256(path.to_str().unwrap()).unwrap();
        std::fs::write(weights.join("model.safetensors"), b"weights").unwrap();
        let mef = root.join("decode.mef");
        std::fs::write(&mef, b"graph").unwrap();
        std::fs::write(root.join("decode.checkpoint-config.json"), b"config").unwrap();
        let mut manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        manifest.checkpoint_weights_sha256 = [(
            "model.safetensors".to_owned(),
            hash(&weights.join("model.safetensors")),
        )]
        .into_iter()
        .collect();
        let speculation = |self_draft| {
            Some(Speculation {
                self_draft,
                method: "mtp".into(),
                draft_tokens: 5,
                acceptance: "greedy".into(),
                draft_weights: Artifact {
                    path: "stage-7.draft-weights.json".into(),
                    sha256: digest_hex(b"fixture"),
                },
                checkpoint_weights_sha256: BTreeMap::default(),
                config_sha256: digest_hex(b"draft config"),
            })
        };
        manifest.stages.last_mut().unwrap().speculation = speculation(false);
        let write_sidecar = |manifest: &PipelineManifest, self_draft: bool| {
            let sidecar = serde_json::json!({
                "mef_sha256": hash(&mef),
                "checkpoint_revision": manifest.checkpoint_revision,
                "config_sha256": manifest.config_sha256,
                "max_build": manifest.max_build,
                "kv_dtype": manifest.kv_dtype,
                "checkpoint_weights_sha256": manifest.checkpoint_weights_sha256,
                "self_draft": self_draft,
            });
            std::fs::write(root.join("decode.dp.json"), sidecar.to_string()).unwrap();
        };
        let check = |manifest: &PipelineManifest| {
            validate_decode_artifact(
                manifest,
                mef.to_str().unwrap(),
                weights.to_str().unwrap(),
                false,
            )
        };

        // A plain decoder pairs with a drafting stage that does not
        // self-draft, and with no speculation at all.
        write_sidecar(&manifest, false);
        assert_eq!(check(&manifest), Ok(()));
        manifest.stages.last_mut().unwrap().speculation = None;
        assert_eq!(check(&manifest), Ok(()));
        // A self-draft decoder has no stage writing its NextN caches:
        // refused with both sides named, speculation or not.
        write_sidecar(&manifest, true);
        let error = check(&manifest).unwrap_err();
        assert!(error.contains("self-drafts its MTP"), "{error}");
        assert!(
            error.contains("last stage speculation does not self-draft"),
            "{error}"
        );
        manifest.stages.last_mut().unwrap().speculation = speculation(false);
        let error = check(&manifest).unwrap_err();
        assert!(
            error.contains("last stage speculation does not self-draft"),
            "{error}"
        );
        // A self-drafting stage pairs with a self-draft decoder only.
        manifest.stages.last_mut().unwrap().speculation = speculation(true);
        assert_eq!(check(&manifest), Ok(()));
        write_sidecar(&manifest, false);
        let error = check(&manifest).unwrap_err();
        assert!(error.contains("does not self-draft its MTP"), "{error}");
        assert!(
            error.contains("last stage speculation does self-draft"),
            "{error}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_draft_manifest_requires_a_decoder_compiled_for_its_draft_config() {
        use engine_pp::testing::{M31_STAGE_LAYERS, minimax_m3_manifest, with_m31_dspark_draft};

        let root =
            std::env::temp_dir().join(format!("mach-pp-decode-artifact-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let weights = root.join("weights");
        std::fs::create_dir_all(&weights).unwrap();
        let hash = |path: &Path| engine_core::mef_hash::mef_sha256(path.to_str().unwrap()).unwrap();
        std::fs::write(weights.join("model.safetensors"), b"weights").unwrap();
        let mef = root.join("decode.mef");
        std::fs::write(&mef, b"graph").unwrap();
        std::fs::write(root.join("decode.checkpoint-config.json"), b"config").unwrap();
        std::fs::write(root.join("draft-config.json"), b"draft config").unwrap();
        let mut plain = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        plain.checkpoint_weights_sha256 = [(
            "model.safetensors".to_owned(),
            hash(&weights.join("model.safetensors")),
        )]
        .into_iter()
        .collect();
        let manifest = with_m31_dspark_draft(plain.clone());
        let write_sidecar = |draft_config: Option<String>| {
            let mut sidecar = serde_json::json!({
                "mef_sha256": hash(&mef),
                "checkpoint_revision": plain.checkpoint_revision,
                "config_sha256": plain.config_sha256,
                "max_build": plain.max_build,
                "kv_dtype": plain.kv_dtype,
                "checkpoint_weights_sha256": plain.checkpoint_weights_sha256,
            });
            if let Some(digest) = draft_config {
                sidecar["dspark_draft_config_sha256"] = digest.into();
            }
            std::fs::write(root.join("decode.dp.json"), sidecar.to_string()).unwrap();
        };
        let check = |manifest: &PipelineManifest| {
            validate_decode_artifact(
                manifest,
                mef.to_str().unwrap(),
                weights.to_str().unwrap(),
                false,
            )
        };

        write_sidecar(None);
        assert_eq!(check(&plain), Ok(()));
        let error = check(&manifest).unwrap_err();
        assert!(error.contains("DSpark draft config"), "{error}");
        write_sidecar(Some(hash(&mef)));
        assert!(check(&manifest).is_err());
        write_sidecar(Some(hash(&root.join("draft-config.json"))));
        assert_eq!(check(&manifest), Ok(()));
        std::fs::remove_dir_all(root).unwrap();
    }
}
