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
//! Check a hand-maintained slot map against the MEF that will consume it.
//!
//! The engine wires graph inputs by index, from tables written by hand in
//! [`crate::model_registry`]. MAX derives a graph's input order from its
//! `tree.dataclass` field order, so a field reorder there invalidates those
//! tables without changing anything the compiler can see. The engine keeps
//! loading and starts handing the graph the wrong buffer for a slot, which is
//! not a crash: attention reads a row-id table as if it were a pool and the
//! model answers fluently and wrongly.
//!
//! Two such reorders shipped unnoticed (`page_stride` moving from second to
//! sixth within a KV group, and the pooled recurrent tail interleaving each
//! pool with its own row-id table), so this exists to make the next one a
//! startup error that names the field.
//!
//! # Why this verifies rather than derives
//!
//! Deriving the map from the sidecar would be better still, and it cannot be
//! done for every slot: a region's pool and its row-id table are distinguished
//! by dtype, but the two row-id tables are `uint32 [num_layers, batch]`
//! apiece — identical signatures. Nothing in the manifest says which is the
//! conv region's, so a matcher would have to fall back on declaration order,
//! which is the thing in doubt. Verification keeps the registry as the single
//! source of truth and is honest about what the manifest can settle.

use std::collections::BTreeMap;

use crate::mixed_step_split::{
    MIXED_STEP_SPLIT_FIELD, MIXED_STEP_SPLIT_SHAPE, declared_record_fits,
};

/// One slot the engine intends to wire, and the dtype the graph must declare
/// there.
#[derive(Clone, Copy, Debug)]
pub struct SlotExpectation {
    /// Index the engine will wire.
    pub slot: usize,
    /// MAX dtype spelling without the `DType.` prefix, e.g. `"uint32"`.
    pub dtype: &'static str,
    /// The field's name in the graph, for the error message. This is what a
    /// reader needs: "`page_stride` moved", not "slot 5 changed".
    pub field: &'static str,
}

/// A slot whose declared dtype disagrees with what the engine expects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotMismatch {
    pub slot: usize,
    pub field: String,
    pub expected: String,
    pub declared: String,
}

/// MAX dtype spelling without the `DType.` prefix, as a `gen_mef` input
/// spec declares it — the per-group spelling `check_kv_block_shapes` needs,
/// which the coarse `SlotExpectation::dtype` table cannot express (a pinned
/// FP32 leaf beside BF16 leaves).
#[must_use]
pub(crate) fn dtype_sidecar_str(dtype: crate::Dtype) -> &'static str {
    match dtype {
        crate::Dtype::Int64 => "int64",
        crate::Dtype::Int32 => "int32",
        crate::Dtype::Uint64 => "uint64",
        crate::Dtype::Uint32 => "uint32",
        crate::Dtype::Int8 => "int8",
        crate::Dtype::Int16 => "int16",
        crate::Dtype::Uint16 => "uint16",
        crate::Dtype::Uint8 => "uint8",
        crate::Dtype::Bool => "bool",
        crate::Dtype::Bfloat16 => "bfloat16",
        crate::Dtype::Float16 => "float16",
        crate::Dtype::Float32 => "float32",
        crate::Dtype::Float8E4M3fn => "float8_e4m3fn",
        crate::Dtype::Float8E8M0fnu => "float8_e8m0fnu",
        crate::Dtype::Unknown => "unknown",
    }
}

/// Why a slot map could not be confirmed against a manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotMapError {
    /// The manifest could not be read as the expected shape.
    Unreadable(String),
    /// The graph declares fewer inputs than the engine wires.
    Arity {
        declared: usize,
        wired_past_end: Vec<usize>,
    },
    /// At least one slot's dtype disagrees.
    Mismatched(Vec<SlotMismatch>),
}

impl std::fmt::Display for SlotMapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreadable(why) => write!(f, "cannot check the slot map: {why}"),
            Self::Arity {
                declared,
                wired_past_end,
            } => write!(
                f,
                "the graph declares {declared} inputs but the engine wires \
                 {wired_past_end:?}, past its arity; the MEF and this engine \
                 describe different graphs"
            ),
            Self::Mismatched(v) => {
                write!(
                    f,
                    "the graph's input order does not match this engine's slot \
                     map, so a step would hand it the wrong buffer:"
                )?;
                for m in v {
                    write!(
                        f,
                        "\n  slot {}: engine wires {} ({}), graph declares {}",
                        m.slot, m.field, m.expected, m.declared
                    )?;
                }
                write!(
                    f,
                    "\nRe-export the MEF at this commit, or re-read the \
                     sidecar and correct the slot map."
                )
            }
        }
    }
}

/// Confirm every expectation against a `gen_mef --input-spec` manifest.
///
/// Slots the engine does not wire are not checked: a graph may legitimately
/// declare inputs this engine leaves to a default.
///
/// # Errors
/// [`SlotMapError`] naming each disagreeing field, or the arity gap.
pub fn check_slot_map(
    manifest: &serde_json::Value,
    expectations: &[SlotExpectation],
) -> Result<(), SlotMapError> {
    let inputs = manifest
        .get("inputs")
        .and_then(|v| v.as_array())
        .ok_or_else(|| SlotMapError::Unreadable("no `inputs` array".to_owned()))?;

    let declared: BTreeMap<usize, (&str, &serde_json::Value)> = inputs
        .iter()
        .filter_map(|slot| {
            let idx = usize::try_from(slot.get("index")?.as_u64()?).ok()?;
            Some((idx, (slot.get("dtype")?.as_str()?, slot)))
        })
        .collect();
    if declared.is_empty() {
        return Err(SlotMapError::Unreadable(
            "`inputs` carries no index/dtype pairs".to_owned(),
        ));
    }

    let past_end: Vec<usize> = expectations
        .iter()
        .map(|e| e.slot)
        .filter(|s| !declared.contains_key(s))
        .collect();
    if !past_end.is_empty() {
        return Err(SlotMapError::Arity {
            declared: declared.len(),
            wired_past_end: past_end,
        });
    }

    let mismatched: Vec<SlotMismatch> = expectations
        .iter()
        .filter_map(|e| {
            let (got, entry) = declared[&e.slot];
            let want = format!("DType.{}", e.dtype);
            if got != want {
                return Some(SlotMismatch {
                    slot: e.slot,
                    field: e.field.to_owned(),
                    expected: want,
                    declared: got.to_owned(),
                });
            }
            // The engine stages the split record at a fixed size, so a
            // record of another length must stop the boot, not the first step.
            (e.field == MIXED_STEP_SPLIT_FIELD && !declared_record_fits(entry)).then(|| {
                SlotMismatch {
                    slot: e.slot,
                    field: e.field.to_owned(),
                    expected: format!("{want}{MIXED_STEP_SPLIT_SHAPE:?}"),
                    declared: format!("{got}{}", entry["shape"]),
                }
            })
        })
        .collect();
    if mismatched.is_empty() {
        Ok(())
    } else {
        Err(SlotMapError::Mismatched(mismatched))
    }
}

/// The dispatch-metadata width one group's MEF declares, read from its
/// input-spec sidecar: a schema with no decode view is returned unchanged,
/// else the schema narrowed to the width the sidecar's
/// `attention_dispatch_metadata` row declares, or kept when the row names
/// the schema's own width. The host `mla_num_partitions` row must match
/// the narrowed schema's scalar width. A row that is missing, records no
/// one-integer `shape` or `symbolic_shape`, or declares a width the engine
/// cannot serve stops the boot.
///
/// # Errors
/// A message naming the field, the group, the declared width and the
/// widths the engine accepts.
pub fn declared_dispatch_schema(
    manifest: &serde_json::Value,
    schema: &crate::config::DispatchMetadataSchema,
    dispatch_slot: usize,
    scalar_slot: Option<usize>,
    group: usize,
) -> Result<crate::config::DispatchMetadataSchema, String> {
    let inputs = manifest
        .get("inputs")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "no `inputs` array".to_owned())?;
    let declared: BTreeMap<usize, &serde_json::Value> = inputs
        .iter()
        .filter_map(|slot| {
            let idx = usize::try_from(slot.get("index")?.as_u64()?).ok()?;
            Some((idx, slot))
        })
        .collect();
    let row = |slot: usize| declared.get(&slot).copied();
    let shape = |group: usize, field: &'static str, slot: usize| -> Result<Vec<usize>, String> {
        let entry = row(slot).ok_or_else(|| {
            format!(
                "KV group {group}: the input-spec sidecar declares no row at slot {slot} for {field}"
            )
        })?;
        let width = row_dispatch_width(entry).ok_or_else(|| {
            format!(
                "KV group {group}: {field}: the sidecar row at slot {slot} records no \
                 one-integer shape or symbolic_shape"
            )
        })?;
        Ok(vec![width])
    };
    let Some(view_start) = schema.decode_view_start() else {
        // A schema with no decode view serves one width only, so the
        // registry schema binds without a sidecar row.
        return Ok(schema.clone());
    };
    let accepted = format!("{} or {}", view_start, schema.len());
    let field = "attention_dispatch_metadata";
    let width = shape(group, field, dispatch_slot)?[0];
    let narrowed = schema.with_declared_len(width).ok_or_else(|| {
        format!(
            "KV group {group}: {field} declares [{width}], but this engine serves \
             records of {accepted} entries; re-export the MEF"
        )
    })?;
    if let Some(slot) = scalar_slot {
        let want = narrowed.host_num_partitions_len();
        let field = "mla_num_partitions";
        let got = shape(group, field, slot)?[0];
        if got != want {
            return Err(format!(
                "KV group {group}: {field} declares [{got}], but the engine stages \
                 [{want}] beside a [{width}]-entry dispatch record; re-export the MEF"
            ));
        }
    }
    Ok(narrowed)
}

/// The width one sidecar row's own `attention_dispatch_metadata` record
/// declares: its `shape` when it records one, else its `symbolic_shape`.
/// The single reader both the base and spec boots take the width from.
///
/// # Errors
/// Names the row the width was not read from.
pub fn declared_dispatch_width(
    manifest: &serde_json::Value,
    dispatch_slot: usize,
) -> Result<usize, String> {
    let inputs = manifest
        .get("inputs")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "no `inputs` array".to_owned())?;
    let entry = inputs
        .iter()
        .find(|entry| {
            entry.get("index").and_then(serde_json::Value::as_u64) == Some(dispatch_slot as u64)
        })
        .ok_or_else(|| format!("the sidecar records no input {dispatch_slot}"))?;
    row_dispatch_width(entry)
        .ok_or_else(|| format!("input {dispatch_slot} records no dispatch width"))
}

/// The MLA dispatch record's width and the host `mla_num_partitions`
/// scalar's, one accepted export generation each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchWidths {
    /// The `attention_dispatch_metadata` record's entry count.
    pub dispatch: usize,
    /// The host scalar's entry count, one partition count per view.
    pub scalar: usize,
}

impl DispatchWidths {
    /// The widths this engine exports.
    pub const CURRENT: Self = {
        let (dispatch, scalar) = crate::config::DispatchMetadataSchema::mla_widths();
        Self { dispatch, scalar }
    };

    /// The widths a pre-decode-view export declares.
    pub const PRE_DECODE_VIEW: Self = {
        let (dispatch, scalar) =
            crate::config::DispatchMetadataSchema::mla_pre_decode_view_widths();
        Self { dispatch, scalar }
    };

    /// The widths an export declaring a `dispatch`-wide record binds, or
    /// `None` for a width the engine cannot serve.
    #[must_use]
    pub fn with_dispatch_len(dispatch: usize) -> Option<Self> {
        if dispatch == Self::CURRENT.dispatch {
            Some(Self::CURRENT)
        } else if dispatch == Self::PRE_DECODE_VIEW.dispatch {
            Some(Self::PRE_DECODE_VIEW)
        } else {
            None
        }
    }

    /// The widths a sidecar declaring a `width`-entry dispatch record for KV
    /// group `group` binds.
    ///
    /// # Errors
    /// A width the engine cannot serve, with the re-export message.
    pub fn for_declared(width: usize, group: usize) -> Result<Self, String> {
        Self::with_dispatch_len(width).ok_or_else(|| {
            format!(
                "KV group {group}: attention_dispatch_metadata declares [{width}], but this \
                 engine serves records of {} or {} entries; re-export the MEF",
                Self::PRE_DECODE_VIEW.dispatch,
                Self::CURRENT.dispatch,
            )
        })
    }
}

/// The one-integer width a sidecar row declares, `None` when it records
/// neither a one-integer `shape` nor a one-integer `symbolic_shape`.
fn row_dispatch_width(entry: &serde_json::Value) -> Option<usize> {
    for key in ["shape", "symbolic_shape"] {
        if let Some(width) = entry
            .get(key)
            .and_then(serde_json::Value::as_array)
            .filter(|shape| shape.len() == 1)
            .and_then(|shape| shape.first())
            .and_then(serde_json::Value::as_u64)
            .and_then(|width| usize::try_from(width).ok())
        {
            return Some(width);
        }
    }
    None
}

/// One dispatch-metadata schema per KV group, each bound to the width its
/// sidecar row declares through [`declared_dispatch_schema`].
///
/// # Errors
/// The first group whose schema [`declared_dispatch_schema`] refuses.
pub fn dispatch_metadata_for_sidecar(
    model: &crate::config::ModelParams,
    manifest: &serde_json::Value,
) -> Result<Vec<crate::config::DispatchMetadataSchema>, String> {
    let starts = &model.input_slots.kv_cache_group_start;
    if starts.len() > model.kv_cache_configs.len() {
        return Err(format!(
            "{} KV cache groups but only {} allocation configs",
            starts.len(),
            model.kv_cache_configs.len()
        ));
    }
    starts
        .iter()
        .zip(&model.kv_cache_configs)
        .enumerate()
        .map(|(g, (_, kv))| {
            declared_dispatch_schema(
                manifest,
                &kv.dispatch_metadata,
                model.input_slots.dispatch_metadata(g, 0),
                model.input_slots.mla_num_partitions(g, 0),
                g,
            )
        })
        .collect()
}

/// One KV pool input whose declared axes disagree with the geometry the
/// engine allocates from the registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvAxisMismatch {
    /// The graph input's index.
    pub slot: usize,
    /// `kv_blocks` or `kv_scales`, for the error message.
    pub field: &'static str,
    /// The disagreeing axes as `(name, engine_allocates, graph_declares)`;
    /// a `None` declared value means the graph declared no number there.
    pub axes: Vec<(&'static str, u64, Option<u64>)>,
}

/// Why a manifest's KV pool geometry could not be confirmed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvAxisError {
    /// The manifest or the model could not be read as the expected shape.
    Unreadable(String),
    /// At least one pool input's declared axes disagree.
    Mismatched(Vec<KvAxisMismatch>),
}

impl std::fmt::Display for KvAxisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreadable(why) => write!(f, "cannot check the KV pool axes: {why}"),
            Self::Mismatched(v) => {
                write!(
                    f,
                    "the graph's declared KV or state pool geometry disagrees \
                     with this engine's registry, so the first forward would \
                     stage a pool the graph rejects:"
                )?;
                for m in v {
                    write!(f, "\n  slot {} ({}):", m.slot, m.field)?;
                    for (name, expected, declared) in &m.axes {
                        match declared {
                            Some(d) => write!(
                                f,
                                " {name}: engine allocates {expected}, graph declares {d}"
                            )?,
                            None => write!(
                                f,
                                " {name}: engine allocates {expected}, graph declares no number"
                            )?,
                        }
                    }
                }
                write!(
                    f,
                    "\nRe-export the MEF from a tree whose KV cache and state \
                     pool configs match this engine, or correct the registry \
                     for this model."
                )
            }
        }
    }
}

/// Axis names of the pool layout both sides declare, past the leading
/// dynamic page count: `[pages, arity, layers, page_size, kv_heads, head_dim]`.
const POOL_AXES: [&str; 5] = ["arity", "layers", "page_size", "kv_heads", "head_dim"];

/// Axis names of a pooled conv and recurrent state input past the leading
/// dynamic row count: `[rows, conv_dim, conv_span]` and
/// `[rows, num_heads, head_dim, state_dim]`.
const CONV_POOL_AXES: [&str; 2] = ["conv_dim", "conv_span"];
const STATE_POOL_AXES: [&str; 3] = ["num_heads", "head_dim", "state_dim"];
const TAIL_POOL_AXES: [&str; 3] = ["planes", "kpool", "head_dim"];
/// A declared recurrent leaf's row axes, by position.
const LEAF_ROW_AXES: [&str; crate::RecurrentLeafConfig::MAX_ROW_RANK] =
    ["row_0", "row_1", "row_2", "row_3"];

/// Confirm each KV record's declared pool geometry against the engine's.
///
/// The engine sizes every group's leaf from the registry
/// ([`crate::config::ModelParams::kv_cache_configs`]); the graph declares the
/// pool it expects at the `kv_blocks` and `kv_scales` slots. A disagreement
/// is invisible to [`check_slot_map`], since the dtypes and order can all
/// agree while the layer axis differs. It leaves the boot at `listening` and
/// kills the first request inside the forward's input check, for example a
/// 78-layer registry pool staged against a 21-layer indexer export.
///
/// Only the input-slot map's own records are checked, zipped with
/// `kv_cache_configs` by index: spec decode appends drafter groups the base
/// graph does not declare. A record's scales are checked against the group
/// that holds them ([`crate::config::InputSlotMap::scales_group`]). The
/// leading pages axis is dynamic and not compared, and a slot the manifest
/// does not list is skipped.
///
/// A pooled recurrent state's conv and recurrent pools are checked the same
/// way against the per-device geometry the engine allocates
/// ([`crate::config::StatePoolConfig::per_device`]), past their dynamic row
/// axis: a hand-typed `state_dim` or head split that disagrees with the export
/// would otherwise size every slot wrong and read past it.
///
/// # Errors
/// [`KvAxisError`] naming each disagreeing axis, or an unreadable manifest.
pub fn check_kv_group_axes(
    manifest: &serde_json::Value,
    model: &crate::config::ModelParams,
    n_devices: usize,
) -> Result<(), KvAxisError> {
    let declared = declared_inputs(manifest)?;
    let s = &model.input_slots;
    let n_devices = n_devices.max(1);
    let tp = model.attention_tp_degree(n_devices);
    let config = |group: usize| {
        model.kv_cache_configs.get(group).ok_or_else(|| {
            KvAxisError::Unreadable(format!("KV group {group} has no allocation config"))
        })
    };
    let pool_axes = |kv: &crate::config::KVCacheConfig| pool_axes(model, tp, kv);
    let mut mismatched = Vec::new();
    for group in 0..s.kv_cache_group_start.len() {
        let blocks = pool_axes(config(group)?);
        let scales = s
            .scales_group(group)
            .map(|physical| config(physical).map(pool_axes))
            .transpose()?;
        for device in 0..n_devices {
            mismatched.extend(axes_mismatch(
                &declared,
                s.kv_blocks(group, device),
                "kv_blocks",
                &POOL_AXES,
                &blocks,
            ));
            if let (Some(slot), Some(scales)) = (s.kv_scales(group, device), &scales) {
                mismatched.extend(axes_mismatch(
                    &declared,
                    slot,
                    "kv_scales",
                    &POOL_AXES,
                    scales,
                ));
            }
        }
    }
    mismatched.extend(state_pool_axis_mismatches(&declared, model));
    if mismatched.is_empty() {
        Ok(())
    } else {
        Err(KvAxisError::Mismatched(mismatched))
    }
}

/// The pooled state leaves' axes past their row axis, per device: conv,
/// recurrent and, under [`crate::config::StatePoolLayout::PooledTail`], the
/// k-pool tail ring.
fn state_pool_axis_mismatches(
    declared: &BTreeMap<usize, &serde_json::Value>,
    model: &crate::config::ModelParams,
) -> Vec<KvAxisMismatch> {
    let mut out = Vec::new();
    if let Some(pool) = model.input_slots.state_pool
        && !model.recurrent_leaves.is_empty()
    {
        let n = pool.n_devices.max(1);
        for (k, leaf) in model.recurrent_leaves.iter().enumerate() {
            let leaf = leaf.per_device(n);
            let row: Vec<u64> = leaf.row_shape.iter().map(|&axis| axis as u64).collect();
            for device in 0..n {
                out.extend(axes_mismatch(
                    declared,
                    pool.pool_on(device, k),
                    leaf.id,
                    &LEAF_ROW_AXES[..row.len()],
                    &row,
                ));
                out.extend(row_ids_layers_mismatch(
                    declared,
                    pool.rows_on(device, k),
                    leaf.num_layers,
                ));
            }
        }
    }
    if let (Some(pool), Some(geometry)) = (model.input_slots.state_pool, model.state_pool.as_ref())
        && pool.is_pooled()
    {
        let n = pool.n_devices.max(1);
        let per_device = geometry.per_device(n);
        let past_rows = |shape: &[i64]| -> Vec<u64> {
            shape[1..]
                .iter()
                .map(|&axis| u64::try_from(axis).expect("pool axes are non-negative"))
                .collect()
        };
        let conv = past_rows(&per_device.conv_shape(0));
        let state = pool
            .has_state()
            .then(|| past_rows(&per_device.state_shape(0)));
        let tail: Option<Vec<u64>> = per_device.tail.filter(|_| pool.has_tail()).map(|ring| {
            ring.row_shape()
                .iter()
                .map(|&axis| u64::try_from(axis).expect("tail axes fit in u64"))
                .collect()
        });
        for device in 0..n {
            out.extend(axes_mismatch(
                declared,
                pool.conv_pool_on(device),
                "conv state pool",
                &CONV_POOL_AXES,
                &conv,
            ));
            if let Some(state) = &state {
                out.extend(axes_mismatch(
                    declared,
                    pool.state_pool_on(device),
                    "recurrent state pool",
                    &STATE_POOL_AXES,
                    state,
                ));
            }
            if let Some(tail) = &tail {
                out.extend(axes_mismatch(
                    declared,
                    pool.tail_pool_on(device),
                    "k-pool tail ring",
                    &TAIL_POOL_AXES,
                    tail,
                ));
            }
        }
    }
    out
}

/// A `[layers, batch]` row-id input's static layer axis against the leaf's
/// layer count: `None` when it agrees or the manifest leaves it unrecorded.
fn row_ids_layers_mismatch(
    declared: &BTreeMap<usize, &serde_json::Value>,
    slot: usize,
    layers: usize,
) -> Option<KvAxisMismatch> {
    let got = declared.get(&slot)?.get("shape")?.get(0)?.as_u64()?;
    let want = layers as u64;
    (got != want).then(|| KvAxisMismatch {
        slot,
        field: "recurrent leaf row ids",
        axes: vec![("layers", want, Some(got))],
    })
}

/// [`check_kv_group_axes`]'s `kv_blocks` comparison for a graph that lays its
/// KV records out other than the base slot map does, such as a fused spec
/// graph: `config_groups[record]` is the `kv_cache_configs` group the record
/// covers, and `kv_blocks(record, device)` the slot of that record's blocks on
/// each device. The two differ wherever a record folds a group that has none
/// of its own — a quantization scales group lives in its owner's record, so the
/// records are one shorter than the config's groups.
///
/// # Errors
/// [`KvAxisError`] naming each disagreeing axis, or an unreadable manifest.
pub fn check_kv_blocks_axes(
    manifest: &serde_json::Value,
    model: &crate::config::ModelParams,
    n_devices: usize,
    config_groups: &[usize],
    kv_blocks: impl Fn(usize, usize) -> usize,
) -> Result<(), KvAxisError> {
    let declared = declared_inputs(manifest)?;
    let n_devices = n_devices.max(1);
    let tp = model.attention_tp_degree(n_devices);
    let mut mismatched = Vec::new();
    for (record, &group) in config_groups.iter().enumerate() {
        let kv = model.kv_cache_configs.get(group).ok_or_else(|| {
            KvAxisError::Unreadable(format!("KV group {group} has no allocation config"))
        })?;
        let blocks = pool_axes(model, tp, kv);
        for device in 0..n_devices {
            mismatched.extend(axes_mismatch(
                &declared,
                kv_blocks(record, device),
                "kv_blocks",
                &POOL_AXES,
                &blocks,
            ));
        }
    }
    if mismatched.is_empty() {
        Ok(())
    } else {
        Err(KvAxisError::Mismatched(mismatched))
    }
}

/// [`check_kv_blocks_axes`]'s `kv_scales` half, for the same graphs: each
/// `records` entry pairs a record index with the `kv_cache_configs` group that
/// holds the record's scales, and `kv_scales(record, device)` is the slot the
/// record folds those scale pages into. The scales group is its own leaf of the
/// cache, so its pool geometry — not its owner's — is what the manifest must
/// declare there, exactly as [`check_kv_group_axes`] requires of the base map.
///
/// # Errors
/// [`KvAxisError`] naming each disagreeing axis, or an unreadable manifest.
pub fn check_kv_scales_axes(
    manifest: &serde_json::Value,
    model: &crate::config::ModelParams,
    n_devices: usize,
    records: &[(usize, usize)],
    kv_scales: impl Fn(usize, usize) -> usize,
) -> Result<(), KvAxisError> {
    let declared = declared_inputs(manifest)?;
    let n_devices = n_devices.max(1);
    let tp = model.attention_tp_degree(n_devices);
    let mut mismatched = Vec::new();
    for &(record, scales) in records {
        let kv = model.kv_cache_configs.get(scales).ok_or_else(|| {
            KvAxisError::Unreadable(format!("KV group {scales} has no allocation config"))
        })?;
        let axes = pool_axes(model, tp, kv);
        for device in 0..n_devices {
            mismatched.extend(axes_mismatch(
                &declared,
                kv_scales(record, device),
                "kv_scales",
                &POOL_AXES,
                &axes,
            ));
        }
    }
    if mismatched.is_empty() {
        Ok(())
    } else {
        Err(KvAxisError::Mismatched(mismatched))
    }
}

/// The manifest's inputs by slot index.
fn declared_inputs(
    manifest: &serde_json::Value,
) -> Result<BTreeMap<usize, &serde_json::Value>, KvAxisError> {
    let inputs = manifest
        .get("inputs")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KvAxisError::Unreadable("no `inputs` array".to_owned()))?;
    let declared: BTreeMap<usize, &serde_json::Value> = inputs
        .iter()
        .filter_map(|slot| {
            let idx = usize::try_from(slot.get("index")?.as_u64()?).ok()?;
            Some((idx, slot))
        })
        .collect();
    if declared.is_empty() {
        return Err(KvAxisError::Unreadable(
            "`inputs` carries no index entries".to_owned(),
        ));
    }
    Ok(declared)
}

/// The pool axes past the page count the engine allocates for `kv`:
/// [`POOL_AXES`] at `tp` attention devices.
fn pool_axes(
    model: &crate::config::ModelParams,
    tp: usize,
    kv: &crate::config::KVCacheConfig,
) -> [u64; 5] {
    [
        kv.arity,
        kv.num_layers,
        // The pool's third axis counts storage slots, not tokens: a
        // compressed group packs `tokens_per_slot` tokens into one slot, so
        // its page holds `page_size / tokens_per_slot` of them, the same
        // allocation the engine sizes and `check_kv_block_shapes` checks.
        kv.slots_per_page(model.page_size),
        kv.kv_heads_per_device(tp),
        kv.head_dim,
    ]
    .map(|axis| axis as u64)
}

/// One pool input's axis comparison past its leading dynamic axis, which
/// `names` and `expected` describe: `None` when it agrees or the manifest
/// does not list the slot, else the mismatch to report.
fn axes_mismatch(
    declared: &BTreeMap<usize, &serde_json::Value>,
    slot: usize,
    field: &'static str,
    names: &[&'static str],
    expected: &[u64],
) -> Option<KvAxisMismatch> {
    let rank = names.len() + 1;
    let rank_u64 = u64::try_from(rank).expect("pool rank fits in u64");
    let recorded = declared.get(&slot)?.get("shape")?;
    let Some(shape) = recorded.as_array() else {
        return Some(KvAxisMismatch {
            slot,
            field,
            axes: vec![("rank", rank_u64, None)],
        });
    };
    let mut axes: Vec<(&'static str, u64, Option<u64>)> = names
        .iter()
        .zip(expected)
        .enumerate()
        .filter_map(|(axis, (name, want))| {
            let got = shape.get(axis + 1).and_then(serde_json::Value::as_u64);
            (got != Some(*want)).then_some((*name, *want, got))
        })
        .collect();
    if shape.len() != rank {
        axes.push(("rank", rank_u64, u64::try_from(shape.len()).ok()));
    }
    (!axes.is_empty()).then_some(KvAxisMismatch { slot, field, axes })
}

/// Verify every wired `kv_blocks` input's declared dtype and static shape
/// against the group that will fill it.
///
/// `check_slot_map` pins the DTYPE of every slot the graph declares — but
/// only the scalar tables it knows by name; it does not compare a
/// `kv_blocks` record against the group the engine allocates, and the coarse
/// runtime `kv_cache_dtype` cannot describe a pinned FP32 leaf beside BF16
/// leaves. Six heterogeneous groups make a layout disagreement a likely
/// silent out-of-bounds rather than a one-in-a-generation reorder. This
/// check compares each wired `kv_blocks[g][d]` record — resolved through its
/// DECLARED index, exactly like `check_slot_map`'s dtype map, never by array
/// position — against the allocation geometry `[pages, arity, num_layers,
/// slots_per_page, kv_heads_per_device, head_dim]` (pages dynamic, so axis 0
/// is skipped) and against the group's own [`crate::Dtype`], so a state leaf
/// exported BF16 where the registry pins FP32 (or any other per-group dtype
/// disagreement) is refused at boot, naming the group and device. Duplicate
/// or missing declared indices are refused rather than guessed through.
/// The model's slot map must already be the device-major expansion the
/// executor wires (`InputSlotMap::device_major`); the boot path expands
/// before this runs.
///
/// A shape entry the sidecar does not record (no sidecar, or `inputs` absent)
/// is silence, not disagreement: the caller decides whether that is
/// acceptable.
///
/// # Errors
/// A message per disagreeing group, naming the group index, the device, the
/// axis (and the declared and expected dims), or the dtype disagreement, or
/// a malformed index map.
pub fn check_kv_block_shapes(
    manifest: &serde_json::Value,
    model: &crate::config::ModelParams,
    n_devices: usize,
) -> Result<(), String> {
    let Some(inputs) = manifest.get("inputs").and_then(|v| v.as_array()) else {
        return Err("cannot check kv_blocks shapes: no `inputs` array".to_owned());
    };
    // Resolve by DECLARED index, like `check_slot_map` does for dtypes: the
    // array's order is the exporter's, not the graph's, and the two gates
    // must validate the same records when they diverge.
    let mut by_index: BTreeMap<usize, &serde_json::Value> = BTreeMap::new();
    for (pos, record) in inputs.iter().enumerate() {
        let Some(idx) = record
            .get("index")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
        else {
            return Err(format!(
                "the sidecar's input record at array position {pos} declares \
                 no parseable `index`",
            ));
        };
        if by_index.insert(idx, record).is_some() {
            return Err(format!(
                "the sidecar declares index {idx} more than once; each \
                 graph input occupies one slot",
            ));
        }
    }
    let slots = &model.input_slots;
    let tp = model.attention_tp_degree(n_devices);
    let mut mismatches = Vec::new();
    for (g, kv) in model.kv_cache_configs.iter().enumerate() {
        if g >= slots.kv_cache_group_start.len() {
            // An appended spec-drafter group the base map does not wire.
            break;
        }
        let expected = [
            kv.arity,
            kv.num_layers,
            kv.slots_per_page(model.page_size),
            kv.kv_heads_per_device(tp),
            kv.head_dim,
        ];
        for d in 0..n_devices.max(1) {
            let slot = slots.kv_blocks(g, d);
            let Some(declared) = by_index.get(&slot).copied() else {
                mismatches.push(format!(
                    "KV group {g} device {d}: the sidecar declares no input at \
                     slot {slot}, where the engine wires kv_blocks",
                ));
                continue;
            };
            // The group's own dtype: a pinned FP32 state leaf must be
            // exported FP32; an overridable group carries the effective
            // dtype the allocation actually uses. The coarse runtime
            // `kv_cache_dtype` cannot express this per-group pin.
            let want_dtype = format!("DType.{}", dtype_sidecar_str(kv.dtype));
            let got_dtype = declared
                .get("dtype")
                .and_then(|v| v.as_str())
                .unwrap_or("<no dtype>");
            if got_dtype != want_dtype {
                mismatches.push(format!(
                    "KV group {g} device {d}: kv_blocks slot {slot} declares \
                     dtype {got_dtype}, the group allocates {want_dtype}",
                ));
            }
            let Some(shape) = declared.get("shape").and_then(|s| s.as_array()) else {
                mismatches.push(format!(
                    "KV group {g} device {d}: kv_blocks slot {slot} declares no shape",
                ));
                continue;
            };
            if shape.len() != expected.len() + 1 {
                mismatches.push(format!(
                    "KV group {g} device {d}: kv_blocks declares {} axes, the \
                     engine allocates {}",
                    shape.len(),
                    expected.len() + 1,
                ));
                continue;
            }
            for (axis, want) in expected.iter().enumerate() {
                let got = shape[axis + 1]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok());
                if got != Some(*want) {
                    mismatches.push(format!(
                        "KV group {g} device {d}: kv_blocks axis {} (0 = pages) \
                         declares {:?}, the engine allocates {want}",
                        axis + 1,
                        shape[axis + 1].as_u64(),
                    ));
                }
            }
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the exported kv_blocks shapes do not match the model's KV groups:\n{}",
            mismatches.join("\n")
        ))
    }
}

/// Every slot the base graph's wiring depends on, with the dtype the graph
/// must declare there.
///
/// `n_devices` is the caller's shard count: the slot map itself does not carry
/// one, and a KV record is replicated per device.
///
/// Deliberately not exhaustive: it covers the slots whose index this crate
/// *computes* (the KV record's fields and the state pools), because
/// those are the ones a MAX field reorder moves. A slot at a fixed position
/// cannot drift relative to itself.
///
/// The two row-id tables are checked against `uint32` like any other slot,
/// which catches them swapping with the pools beside them. It cannot catch
/// them swapping with each other -- see this module's header.
#[allow(clippy::too_many_lines)] // one table of the slots the engine wires
#[must_use]
pub fn base_slot_expectations(
    model: &crate::config::ModelParams,
    n_devices: usize,
) -> Vec<SlotExpectation> {
    let s = &model.input_slots;
    let mut out = vec![
        SlotExpectation {
            slot: s.tokens,
            dtype: "int64",
            field: "tokens",
        },
        SlotExpectation {
            slot: s.row_offsets,
            dtype: "uint32",
            field: "input_row_offsets",
        },
    ];
    // The slot map's own group count, not `kv_cache_configs`: spec decode
    // appends the drafter's KV group to the model's caches, but the BASE graph
    // declares only the target's, so the config count runs past this map.
    for group in 0..s.kv_cache_group_start.len() {
        for device in 0..n_devices.max(1) {
            out.extend([
                SlotExpectation {
                    slot: s.cache_lengths(group, device),
                    dtype: "uint32",
                    field: "cache_lengths",
                },
                SlotExpectation {
                    slot: s.lookup_table(group, device),
                    dtype: "uint32",
                    field: "lookup_table",
                },
                SlotExpectation {
                    slot: s.max_prompt_length(group, device),
                    dtype: "uint32",
                    field: "max_prompt_length",
                },
                SlotExpectation {
                    slot: s.max_cache_length(group, device),
                    dtype: "uint32",
                    field: "max_cache_length",
                },
                SlotExpectation {
                    slot: s.page_stride(group, device),
                    dtype: "int64",
                    field: "page_stride",
                },
                SlotExpectation {
                    slot: s.dispatch_metadata(group, device),
                    dtype: "int64",
                    field: "attention_dispatch_metadata",
                },
            ]);
            // The scales group names the dtype its inputs carry: float32 for
            // a per-token scale, float8_e4m3fn for a packed NVFP4 block scale.
            let scales_dtype = s
                .scales_group(group)
                .and_then(|g| model.kv_cache_configs.get(g))
                .and_then(|kv| kv.dtype.max_dtype_name())
                .unwrap_or("float32");
            out.extend(
                kv_scale_expectations(s, group, device, scales_dtype)
                    .into_iter()
                    .flatten(),
            );
            out.extend(
                s.mixed_step_split(group, device)
                    .map(|slot| SlotExpectation {
                        slot,
                        dtype: "uint32",
                        field: MIXED_STEP_SPLIT_FIELD,
                    }),
            );
        }
    }
    for (kind, dtype, field) in [
        (
            crate::config::ExtraInputKind::DataParallelSplits,
            "int64",
            "data_parallel_splits",
        ),
        (
            crate::config::ExtraInputKind::HostRowOffsets,
            "uint32",
            "host_input_row_offsets",
        ),
    ] {
        if let Some(slot) = s.dp_input_slot(kind, n_devices) {
            out.push(SlotExpectation { slot, dtype, field });
        }
    }
    out.extend(state_slot_expectations(model));
    if s.has_slot(s.batch_context_length) {
        let width = s.field_cardinality.batch_context_length.count(n_devices);
        out.extend((0..width).map(|d| SlotExpectation {
            slot: s.batch_context_length + d,
            dtype: "int32",
            field: "batch_context_length",
        }));
    }
    if s.has_slot(s.token_positions) {
        out.push(SlotExpectation {
            slot: s.token_positions,
            dtype: "uint32",
            field: "token_positions",
        });
    }
    // Per-device signal buffers: uint8 at `signal_buffer + d`, one per
    // device — the same per-device pattern the indexer scratch uses below.
    out.extend(indexer_slot_expectations(model, n_devices));
    // All 9 real sidecars declare uint8 at every signal slot, so this
    // strengthens V2 checking without breaking fixtures. Gated on
    // `has_slot` so a map without the field (text-only graphs, a V3 map at
    // N == 1 where the graph declares no signal input) adds nothing.
    if s.has_slot(s.signal_buffer) {
        out.extend((0..n_devices.max(1)).map(|d| SlotExpectation {
            slot: s.signal_buffer + d,
            dtype: "uint8",
            field: "signal_buffers",
        }));
    }
    out
}

/// A quantized cache's scale inputs in `group`'s record on `device`: its
/// scale pages, their page stride and their page table, shared with the
/// values'. `None` when the record carries no scales.
fn kv_scale_expectations(
    s: &crate::config::InputSlotMap,
    group: usize,
    device: usize,
    scales_dtype: &'static str,
) -> Option<[SlotExpectation; 3]> {
    Some([
        SlotExpectation {
            slot: s.kv_scales(group, device)?,
            dtype: scales_dtype,
            field: "kv_scales",
        },
        SlotExpectation {
            slot: s.scales_page_stride(group, device)?,
            dtype: "int64",
            field: "scales_page_stride",
        },
        SlotExpectation {
            slot: s.scales_lookup_table(group, device)?,
            dtype: "uint32",
            field: "scales_lookup_table",
        },
    ])
}

/// The declared `float32` indexer scratch and host `uint32` summed context
/// length inputs, one of each per device. Their slot positions come from the
/// model's input-slot map and must match the compiled graph.
fn indexer_slot_expectations(
    model: &crate::config::ModelParams,
    n_devices: usize,
) -> Vec<SlotExpectation> {
    let s = &model.input_slots;
    let mut out = Vec::new();
    if s.indexer_score_scratch != crate::config::InputSlotMap::UNUSED {
        out.extend((0..n_devices.max(1)).map(|d| SlotExpectation {
            slot: s.indexer_score_scratch + d,
            dtype: "float32",
            field: "indexer_score_scratch",
        }));
    }
    if let Some((idx, _)) = s.extra_input_of_kind(crate::config::ExtraInputKind::TotalContextLength)
    {
        let base = s.extra_input_slot(idx, n_devices);
        out.extend((0..n_devices.max(1)).map(|d| SlotExpectation {
            slot: base + d,
            dtype: "uint32",
            field: "total_context_length",
        }));
    }
    out
}

/// The tail ring and its row ids on `device`, for a
/// [`StatePoolLayout::PooledTail`](crate::config::StatePoolLayout::PooledTail) run.
fn push_tail_expectations(
    out: &mut Vec<SlotExpectation>,
    pool: &crate::config::StatePoolSlots,
    device: usize,
    dtype: Option<&'static str>,
) {
    if let Some(dtype) = dtype {
        out.push(SlotExpectation {
            slot: pool.tail_pool_on(device),
            dtype,
            field: "k-pool tail ring",
        });
    }
    out.push(SlotExpectation {
        slot: pool.tail_rows_on(device),
        dtype: "uint32",
        field: "tail ring row ids",
    });
}

/// Each declared recurrent leaf's pool and row ids, per device.
fn declared_leaf_expectations(
    model: &crate::config::ModelParams,
    pool: &crate::config::StatePoolSlots,
) -> Vec<SlotExpectation> {
    let mut out = Vec::new();
    for device in 0..pool.n_devices.max(1) {
        for (k, leaf) in model.recurrent_leaves.iter().enumerate() {
            if let Some(dtype) = leaf.dtype.max_dtype_name() {
                out.push(SlotExpectation {
                    slot: pool.pool_on(device, k),
                    dtype,
                    field: leaf.id,
                });
            }
            out.push(SlotExpectation {
                slot: pool.rows_on(device, k),
                dtype: "uint32",
                field: "recurrent leaf row ids",
            });
        }
    }
    out
}

fn state_slot_expectations(model: &crate::config::ModelParams) -> Vec<SlotExpectation> {
    let s = &model.input_slots;
    let mut out = Vec::new();
    if let Some(pool) = s.state_pool.filter(|_| !model.recurrent_leaves.is_empty()) {
        return declared_leaf_expectations(model, &pool);
    }
    if let Some(pool) = s.state_pool {
        let geometry = model.state_pool.as_ref();
        let pool_dtype = geometry.and_then(|g| g.dtype.max_dtype_name());
        let tail_dtype = geometry.and_then(|g| g.tail?.dtype.max_dtype_name());
        for device in 0..pool.n_devices.max(1) {
            if !pool.is_pooled() {
                out.push(SlotExpectation {
                    slot: pool.slot_idx_on(device),
                    dtype: "uint32",
                    field: "state slot indices",
                });
                for layer in 0..pool.num_layers {
                    if let Some(dtype) = pool_dtype {
                        out.push(SlotExpectation {
                            slot: pool.conv(device, layer),
                            dtype,
                            field: "conv state pool",
                        });
                    }
                    if let Some(dtype) = pool_dtype {
                        out.push(SlotExpectation {
                            slot: pool.state(device, layer),
                            dtype,
                            field: "recurrent state pool",
                        });
                    }
                }
                continue;
            }
            if let Some(dtype) = pool_dtype {
                out.push(SlotExpectation {
                    slot: pool.conv_pool_on(device),
                    dtype,
                    field: "conv state pool",
                });
            }
            out.push(SlotExpectation {
                slot: pool.conv_rows_on(device),
                dtype: "uint32",
                field: "conv pool row ids",
            });
            if !pool.has_state() {
                continue;
            }
            if let Some(dtype) = pool_dtype {
                out.push(SlotExpectation {
                    slot: pool.state_pool_on(device),
                    dtype,
                    field: "recurrent state pool",
                });
            }
            out.push(SlotExpectation {
                slot: pool.state_rows_on(device),
                dtype: "uint32",
                field: "recurrent pool row ids",
            });
            if pool.has_tail() {
                push_tail_expectations(&mut out, &pool, device, tail_dtype);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(slots: &[(usize, &str)]) -> serde_json::Value {
        serde_json::json!({
            "inputs": slots
                .iter()
                .map(|(i, d)| serde_json::json!({"index": i, "dtype": d}))
                .collect::<Vec<_>>(),
        })
    }

    #[test]
    fn an_agreeing_map_passes() {
        let m = manifest(&[(0, "DType.int64"), (1, "DType.uint32")]);
        let exp = [
            SlotExpectation {
                slot: 0,
                dtype: "int64",
                field: "tokens",
            },
            SlotExpectation {
                slot: 1,
                dtype: "uint32",
                field: "row_offsets",
            },
        ];
        assert_eq!(check_slot_map(&m, &exp), Ok(()));
    }

    /// The `page_stride` reorder, which moved an int64 scalar to where the
    /// graph now declares a uint32 vector.
    #[test]
    fn a_reordered_field_is_named_not_just_its_slot() {
        let m = manifest(&[(5, "DType.uint32")]);
        let exp = [SlotExpectation {
            slot: 5,
            dtype: "int64",
            field: "page_stride",
        }];
        let err = check_slot_map(&m, &exp).expect_err("must not pass");
        let SlotMapError::Mismatched(v) = &err else {
            panic!("expected a dtype mismatch, got {err:?}");
        };
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].field, "page_stride");
        // The message has to carry the field, or a reader learns only that
        // some index changed.
        assert!(err.to_string().contains("page_stride"), "{err}");
    }

    /// A split record of another length passes the dtype check but not the
    /// boot: the engine stages seven slots.
    #[test]
    fn a_split_record_of_another_size_is_refused() {
        let record = |shape: serde_json::Value| {
            serde_json::json!({
                "inputs": [{"index": 3, "dtype": "DType.uint32", "shape": shape}],
            })
        };
        let exp = [SlotExpectation {
            slot: 3,
            dtype: "uint32",
            field: MIXED_STEP_SPLIT_FIELD,
        }];
        assert_eq!(
            check_slot_map(&record(serde_json::json!([7])), &exp),
            Ok(())
        );
        let err = check_slot_map(&record(serde_json::json!([8])), &exp)
            .expect_err("a record of eight slots must not boot");
        let SlotMapError::Mismatched(v) = &err else {
            panic!("expected a shape mismatch, got {err:?}");
        };
        assert_eq!(v[0].declared, "DType.uint32[8]");
        assert_eq!(v[0].expected, "DType.uint32[7]");
    }

    /// The pooled-tail reorder: a row-id table where a pool was.
    #[test]
    fn a_pool_swapped_with_its_row_ids_is_caught() {
        let m = manifest(&[(12, "DType.uint32"), (13, "DType.bfloat16")]);
        let exp = [
            SlotExpectation {
                slot: 12,
                dtype: "bfloat16",
                field: "recurrent pool",
            },
            SlotExpectation {
                slot: 13,
                dtype: "uint32",
                field: "conv row ids",
            },
        ];
        let err = check_slot_map(&m, &exp).expect_err("must not pass");
        let SlotMapError::Mismatched(v) = err else {
            panic!("expected dtype mismatches");
        };
        assert_eq!(v.len(), 2, "both halves of a swap are reported");
    }

    /// A graph narrower than the engine's map is an arity error, which reads
    /// differently from a reorder and deserves its own message.
    #[test]
    fn wiring_past_the_declared_arity_is_its_own_error() {
        let m = manifest(&[(0, "DType.int64")]);
        let exp = [SlotExpectation {
            slot: 7,
            dtype: "int64",
            field: "page_stride",
        }];
        assert_eq!(
            check_slot_map(&m, &exp),
            Err(SlotMapError::Arity {
                declared: 1,
                wired_past_end: vec![7],
            })
        );
    }

    /// Slots the engine does not wire are the graph's business, not ours.
    #[test]
    fn unwired_slots_are_not_checked() {
        let m = manifest(&[(0, "DType.int64"), (1, "DType.float32")]);
        let exp = [SlotExpectation {
            slot: 0,
            dtype: "int64",
            field: "tokens",
        }];
        assert_eq!(check_slot_map(&m, &exp), Ok(()));
    }

    /// A short-conv hybrid's declared leaves export, per device, each f32
    /// pool `[rows, 3, width]` then its uint32 `[layers, batch]` row ids.
    fn declared_leaves_manifest(model: &crate::ModelParams, n: usize) -> serde_json::Value {
        let pool = model.input_slots.state_pool.expect("a pooled run");
        let mut inputs = Vec::new();
        for device in 0..n {
            for (k, leaf) in model.recurrent_leaves.iter().enumerate() {
                let leaf = leaf.per_device(n);
                inputs.push(serde_json::json!({
                    "index": pool.pool_on(device, k),
                    "dtype": "DType.float32",
                    "shape": [null, leaf.row_shape[0], leaf.row_shape[1]],
                }));
                inputs.push(serde_json::json!({
                    "index": pool.rows_on(device, k),
                    "dtype": "DType.uint32",
                    "shape": [leaf.num_layers, null],
                }));
            }
        }
        serde_json::json!({ "inputs": inputs })
    }

    /// The declared leaves are checked like the conv and state pools: dtype
    /// and row axes per device (only the K and V widths halve at two), and
    /// each row-id table's layer axis against its own leaf.
    #[test]
    fn declared_recurrent_leaves_are_checked_per_device() {
        let base = crate::test_models::short_conv_hybrid();
        for n in [1, 2] {
            let mut model = base.clone();
            model.input_slots = base.input_slots.device_major(n).expect("expands");
            let manifest = declared_leaves_manifest(&model, n);
            let exp = state_slot_expectations(&model);
            assert_eq!(
                exp.len(),
                16 * n,
                "a pool and its row ids per leaf per device"
            );
            assert_eq!(check_slot_map(&manifest, &exp), Ok(()));
            assert_eq!(check_kv_group_axes(&manifest, &model, n), Ok(()));
            let pool = model.input_slots.state_pool.expect("a pooled run");
            let width = |k: usize| manifest["inputs"][2 * k]["shape"][2].as_u64();
            assert_eq!(pool.pool_on(0, 1), manifest["inputs"][2]["index"]);
            assert_eq!(width(1), Some(1024 / n as u64), "global V splits");
            assert_eq!(width(3), Some(4096), "the MLP residual does not");
        }

        // `conv/local/k`'s row ids exported over the global layer count.
        let model = base;
        let mut manifest = declared_leaves_manifest(&model, 1);
        let rows = model
            .input_slots
            .state_pool
            .expect("a pooled run")
            .rows_on(0, 4);
        manifest["inputs"][9]["shape"][0] = 7.into();
        assert_eq!(manifest["inputs"][9]["index"], rows);
        assert_eq!(
            check_kv_group_axes(&manifest, &model, 1),
            Err(KvAxisError::Mismatched(vec![KvAxisMismatch {
                slot: rows,
                field: "recurrent leaf row ids",
                axes: vec![("layers", 35, Some(7))],
            }]))
        );
    }

    #[test]
    fn indexer_scratch_and_context_length_are_checked_per_device() {
        use crate::{
            DispatchMetadataSchema,
            config::{ExtraInputKind, ExtraInputSpec, InputSlotMap, KVCacheConfig, ModelParams},
        };

        let model = ModelParams {
            kv_cache_configs: smallvec::smallvec![KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 32,
                dispatch_metadata: DispatchMetadataSchema::device_batch_cache_length(),
                ..Default::default()
            }],
            input_slots: InputSlotMap {
                indexer_score_scratch: 0,
                tokens: 1,
                row_offsets: 2,
                return_n_logits: 3,
                kv_cache_group_start: smallvec::SmallVec::from_slice(&[4]),
                extra_inputs: smallvec::smallvec![ExtraInputSpec {
                    name: "total_context_length",
                    kind: ExtraInputKind::TotalContextLength,
                }],
                ..InputSlotMap::default()
            }
            .device_major(2)
            .expect("compact"),
            ..ModelParams::default()
        };
        let exp = base_slot_expectations(&model, 2);
        let wanted = |field: &str| -> Vec<(usize, &str)> {
            exp.iter()
                .filter(|e| e.field == field)
                .map(|e| (e.slot, e.dtype))
                .collect()
        };
        // Scratch 0..2, tokens 2, offsets 3, logits 4, KV 5..19, context 19..21.
        assert_eq!(
            wanted("indexer_score_scratch"),
            [(0, "float32"), (1, "float32")]
        );
        assert_eq!(
            wanted("total_context_length"),
            [(19, "uint32"), (20, "uint32")]
        );

        let declared = |swap: bool| {
            let slots: Vec<(usize, String)> = exp
                .iter()
                .map(|e| {
                    let dtype = if swap && e.slot == 0 {
                        "int64"
                    } else {
                        e.dtype
                    };
                    (e.slot, format!("DType.{dtype}"))
                })
                .collect();
            let refs: Vec<(usize, &str)> = slots.iter().map(|(i, d)| (*i, d.as_str())).collect();
            manifest(&refs)
        };
        assert_eq!(check_slot_map(&declared(false), &exp), Ok(()));
        let err = check_slot_map(&declared(true), &exp).expect_err("must not pass");
        assert!(err.to_string().contains("indexer_score_scratch"), "{err}");
    }

    #[test]
    fn a_manifest_without_inputs_is_unreadable_rather_than_passing() {
        let m = serde_json::json!({"num_inputs": 3});
        assert!(matches!(
            check_slot_map(&m, &[]),
            Err(SlotMapError::Unreadable(_))
        ));
    }
}
