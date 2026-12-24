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
//! pipeline, `--disagg-pipeline-artifact` on the decoder), over the unified
//! pool. A PP-only path: each stage mints a
//! handle fragment over its own arena's leaf views,
//! the coordinator joins the fragments, and the decoder scatters each stage's
//! layers into its own leaf pages.
//!
//! Both legs digest the hand-off over the complete model's TP1 geometry in
//! the class-era form ([`class_layout_of`]): a leaf of a KV group holds the same
//! bytes a class page did, plane-major then layer-major, which is what the
//! decoder's per-layer scatter relies on.

use std::{collections::HashMap, sync::Arc, time::Duration};

use engine_core::{
    Dcp, Dtype, KVCacheConfig, KvStorage, RequestId,
    disagg::{DisaggCapabilities, KvTransferError},
};
/// The contract a pipeline's KV hand-off binds to, which this module's
/// export config and hand-offs carry.
pub use engine_disagg::pipeline::PipelineContract;
use engine_disagg::{DisaggConnector, KvHandle, pipeline::PIPELINE_SCHEMA_VERSION};
use engine_kv::{ExportSnapshot, GroupPages, KVGroupLayout, KVLayout, KvTransferConnector};
use engine_pp::tier::WireTable;

/// How long past its lease deadline a stage holds an export no reader
/// settled. It covers only the clock skew between prefill and decode nodes
/// (see `DisaggConnector::hold_exports_past_lease`).
pub const UNREAD_EXPORT_GRACE: Duration = Duration::from_secs(30);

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
/// leaf order, in the class geometry [`class_layout_of`] gives them: a page is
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

/// The class-era layout over `configs` with `page_size`-token pages, for a
/// decoder whose KV groups come from a pipeline artifact.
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
/// order ([`leaf_order`]: the paged groups, then the per-request ring
/// groups), each sized for the stage's slots of it, the layers it holds of
/// each (`held`), and its recurrent state rows after them, in leaf order.
/// `leaf_ids` names the pool leaf of each of those leaves, the groups' then
/// the rows', by which the stages' leaves match.
#[derive(Clone, Debug)]
pub struct StageKv {
    pub groups: Vec<KVCacheConfig>,
    pub held: Vec<usize>,
    pub rows: Vec<StageRows>,
    pub leaf_ids: Vec<String>,
}

impl StageKv {
    /// The leaves that are per-request rows: the ring groups, then the
    /// state rows.
    fn row_leaves(&self) -> usize {
        ring_groups(&self.groups) + self.rows.len()
    }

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
    /// The pipeline's leaves are the last stage's, in its leaf order, which
    /// is a decoder's of the same model. An earlier stage's leaf is the last
    /// stage's leaf of the same pool leaf id ([`stage_leaf_positions`]), so a
    /// leaf only the last stage holds, a `DSpark` draft's, takes no layers
    /// from the earlier stages. The complete layout the digest covers holds
    /// each leaf's layers summed over the stages: the attention groups as a
    /// whole decoder's, then each row leaf as its leaf layout gives it.
    ///
    /// # Errors
    /// Stages that hand off different row leaves, a stage leaf the last stage
    /// does not hold, or stages the contract refuses.
    pub fn new(model: String, stages: &[StageKv], page_size: usize) -> Result<Self, String> {
        let last = stages.last().ok_or("a pipeline has stages")?;
        if stages.iter().any(|stage| {
            stage.row_leaves() != last.row_leaves()
                || (stage.rows.iter().zip(&last.rows))
                    .any(|(a, b)| (a.row_bytes, a.dtype) != (b.row_bytes, b.dtype))
        }) {
            return Err("the pipeline's stages hand off different row leaves".into());
        }
        let positions = stage_leaf_positions(stages)?;
        let (layers, slots): (Vec<_>, Vec<_>) = (stages.iter().zip(&positions))
            .map(|(stage, at)| {
                let (own_layers, own_slots) = stage.split();
                let span = at.last().map_or(0, |&leaf| leaf + 1);
                let (mut layers, mut slots) = (vec![0; span], vec![0; span]);
                for ((&leaf, l), s) in at.iter().zip(own_layers).zip(own_slots) {
                    (layers[leaf], slots[leaf]) = (l, s);
                }
                (layers, slots)
            })
            .unzip();
        let contract =
            PipelineContract::from_stage_leaves(model, &layers, Some(&slots), last.row_leaves())?;
        let total = |leaf: usize| -> usize {
            (contract.layers.iter())
                .map(|layers| layers[leaf].len())
                .sum()
        };
        // One export builds every stage from one model, so the stages lay
        // out a leaf alike but for its layer count.
        let complete: Vec<KVCacheConfig> = (last.groups.iter().enumerate())
            .map(|(leaf, kv)| KVCacheConfig {
                num_layers: total(leaf),
                ..kv.clone()
            })
            .collect();
        let (mut layout, mut windows) = class_layout_of(&complete, page_size, 1, &[]);
        for (index, row) in last.rows.iter().enumerate() {
            let leaf = last.groups.len() + index;
            let group = row_group(layout.groups.len(), row, total(leaf), page_size);
            layout.groups.push(group);
            windows.push(None);
        }
        let digest = engine_disagg::pipeline::carried_handoff_digest(
            &contract.physical_digest(&layout, &windows),
        );
        Ok(Self { contract, digest })
    }
}

/// Each stage's leaves as the pipeline's: for each leaf of each stage, the
/// position among the last stage's leaves of the leaf with its pool leaf
/// id. The last stage holds every leaf of the pipeline. An earlier stage
/// may lack some, such as a `DSpark` draft's leaf, which a decoder keeps
/// among its paged groups, before its rings: a stage's leaves are matched by
/// id, not by place.
///
/// # Errors
/// A stage that does not name each of its leaves once, that holds a leaf
/// the last stage does not, or that orders its leaves unlike the last stage.
fn stage_leaf_positions(stages: &[StageKv]) -> Result<Vec<Vec<usize>>, String> {
    let last = stages.last().ok_or("a pipeline has stages")?;
    (stages.iter().enumerate())
        .map(|(index, stage)| {
            if stage.leaf_ids.len() != stage.groups.len() + stage.rows.len() {
                return Err(format!(
                    "pipeline stage {index} names {} leaves but hands off {}",
                    stage.leaf_ids.len(),
                    stage.groups.len() + stage.rows.len()
                ));
            }
            let at = (stage.leaf_ids.iter())
                .map(|id| {
                    let mut matches = (last.leaf_ids.iter().enumerate())
                        .filter(|(_, last_id)| *last_id == id)
                        .map(|(leaf, _)| leaf);
                    match (matches.next(), matches.next()) {
                        (Some(leaf), None) => Ok(leaf),
                        (None, _) => Err(format!(
                            "pipeline stage {index} holds the {id} leaf, which the last stage \
                             does not; only the last stage may hold a leaf the others lack"
                        )),
                        (Some(_), Some(_)) => {
                            Err(format!("the last pipeline stage names the {id} leaf twice"))
                        }
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            if at.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(format!(
                    "pipeline stage {index} orders its leaves unlike the last stage"
                ));
            }
            Ok(at)
        })
        .collect()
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

/// One stage's export side: the connector over its arena and the fragment it
/// minted for each request still exported.
pub struct StageExport {
    connector: Arc<DisaggConnector>,
    handles: HashMap<u64, Vec<u8>>,
    page_size: usize,
    /// The leaves the stage holds and exports, its own in its leaf order
    /// ([`PipelineContract::held_leaves`]; the last stage alone holds a
    /// `DSpark` draft's).
    leaves: usize,
    /// Per leaf of the stage's own, whether it is a per-request row (a
    /// recurrent model's state or a KV group's ring) rather than pages over
    /// positions.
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

    /// [`Self::new`] over a stage whose own leaves `row_leaves[leaf]` says
    /// are rows.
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
/// on a NIXL fabric of its own (`dkv` builds only). The connector is bound to the pipeline's `contract` and advertises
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
    share: Option<engine_disagg::DkvShare>,
) -> Result<StageExport, String> {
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
             leaf cannot be handed off)"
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
    .with_pipeline_stage(contract.digest.clone(), stage)
    .with_dkv_share(share);
    Ok(StageExport::with_row_leaves(
        Arc::new(connector),
        page_size,
        contract.stage_leaves(stage as usize),
        (contract.held_leaves(stage as usize).into_iter())
            .map(|leaf| contract.is_row_leaf(leaf))
            .collect(),
    )
    .with_pool_leaves(pool_leaves))
}

#[cfg(test)]
mod tests {
    use engine_core::pipeline_artifact::{KVCacheLayout, test_support};

    use super::*;

    /// The attention groups the KV manager pages `layout` into on one
    /// device, and the layout's page size.
    fn groups_of(layout: &KVCacheLayout) -> (Vec<KVCacheConfig>, usize) {
        let bounds = engine_kv::LayoutBounds::for_test(4096, 4);
        let (_, attention) = engine_kv::artifact::derive_layout(layout, &bounds)
            .expect("the fixture layout derives");
        (attention.groups, layout.page_size)
    }

    /// Stages padded to the widest stage's slots, which hold a recurrent
    /// state row, hand off under the digest a whole decoder of the same model
    /// advertises: each leaf's layers sum over the stages, and the row leaf
    /// takes the geometry the decoder's leaf layout gives it.
    #[test]
    fn padded_stages_hand_their_state_rows_to_a_whole_decoder() {
        use engine_core::disagg::{DisaggConfig, DisaggRole};

        let (complete, page) = groups_of(&test_support::glm_5_3_flash_nvfp4(1));
        let complete = &complete;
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
                    leaf_ids: (0..=groups.len())
                        .map(|leaf| format!("leaf{leaf}"))
                        .collect(),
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
    fn ring_model() -> (Vec<KVCacheConfig>, usize) {
        let (mut configs, page) = groups_of(&test_support::windowed_full_hybrid());
        configs.insert(
            0,
            KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 1,
                head_dim: 1024,
                arity: 1,
                dtype: Dtype::Float32,
                storage: KvStorage::ring(8),
                ..KVCacheConfig::default()
            },
        );
        (configs, page)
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

        let (complete, page) = groups_of(&test_support::windowed_full_hybrid());
        let complete = &complete;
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
                    leaf_ids: (0..groups.len())
                        .map(|leaf| format!("leaf{leaf}"))
                        .collect(),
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

    /// A ring group is a row leaf of the hand-off: the class layout places it
    /// after every paged group, as the leaf layout places the ring's leaf,
    /// with its window, and keeps the paged groups in config order.
    #[test]
    fn the_leaf_order_moves_a_ring_past_the_paged_groups_after_it() {
        let (configs, _) = ring_model();
        let configs = &configs;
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
        let (configs, page) = ring_model();
        let configs = &configs;
        let at = configs
            .iter()
            .position(|kv| kv.ring_rows().is_some())
            .expect("a ring group");
        assert!(at + 1 < configs.len(), "the ring is not already last");
        assert_eq!(ring_groups(configs), 1);
        let (layout, windows) = class_layout_of(configs, page, 1, &[]);
        assert_eq!(layout.groups.len(), configs.len());
        let paged: Vec<&KVCacheConfig> = configs
            .iter()
            .filter(|kv| kv.ring_rows().is_none())
            .collect();
        for (group, kv) in layout.groups.iter().zip(&paged) {
            assert_eq!(group.num_layers, kv.num_layers);
            assert_eq!(
                group.bytes_per_page_per_device,
                kv.bytes_per_page_on_device(page, 1)
            );
        }
        let last = layout.groups.last().unwrap();
        assert_eq!(last.group_index, configs.len() - 1);
        assert_eq!(last.slots_per_page, configs[at].slots_per_page(page));
        assert_eq!(
            last.bytes_per_page_per_device,
            configs[at].bytes_per_page_on_device(page, 1)
        );
        let expected: Vec<Option<usize>> = paged
            .iter()
            .map(|kv| kv.sliding_window())
            .chain([configs[at].sliding_window()])
            .collect();
        assert_eq!(windows, expected);
    }

    #[test]
    fn a_ring_decoder_imports_its_ring_between_its_paged_groups_and_state_rows() {
        const STATE_BYTES: usize = 4096;
        let (configs, page) = ring_model();
        let configs = &configs;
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
    fn the_class_layout_is_one_group_per_kv_config() {
        let (configs, _) = groups_of(&test_support::windowed_full_hybrid());
        let (layout, windows) = class_layout_of(&configs, 256, 1, &[7]);
        assert_eq!(layout.groups.len(), configs.len());
        assert_eq!(layout.groups[0].pages, 7);
        assert_eq!(windows.len(), layout.groups.len());
        for (group, kv) in layout.groups.iter().zip(&configs) {
            assert_eq!(
                group.bytes_per_page_per_device,
                kv.bytes_per_page_on_device(256, 1)
            );
        }
    }
}
