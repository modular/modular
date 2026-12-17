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
//! Step adapter for fused block-drafting graphs. Each [`BlockSpecModel`] describes
//! the graph inputs and weight bindings that its export requires.
//!
//! This adapter serves N target KV groups plus the drafter's own group as the
//! tail. A pooled target's graph also takes the live conv and recurrent-state
//! pools, one pair per device, between the target's groups and the drafter's. It verifies on them with
//! their update flag clear and replays the accepted rows into them itself
//! (`recurrent_state_rollback = "replay"`), so the adapter binds the live
//! pools only: no ring and no shadow ([`engine_core::SpecScratch::None`]).
//! The drafter drafts a block of its trained width and the target verifies
//! `K + 1` rows of it: the `K` drafts plus the anchor row it samples, which is
//! the target's own last token. So `K <= block`, or `K <= block - 1` for a
//! drafter that leaves its anchor row undrafted — the bound the fused graph's
//! exported width obeys (`max/mach/docs/speculative-decoding.md`, "`DFlash` block
//! drafting").
//!
//! The input layout is the fused graph's ([`BlockSlotLayout`]): one
//! `input_row_offsets` on device 0, `return_n_logits` after it, one KV record
//! per `kv_cache_configs` group that owns one — a quantization scales group
//! folds into its owner's record — with the state tail before the drafter's
//! record, then the drafts, the sampling inputs and the grammar bitmask
//! triple. The signal buffers trail every input, as a `ModuleV3` trace
//! appends its mesh's own. It is not the base MEF's layout with inputs appended, so
//! it is its own table.
//!
//! A data-parallel export (one attention replica per device group)
//! declares more, and only it does: the host
//! `data_parallel_splits` it splits the global batch by, the host copy of the
//! row offsets, one host context length per device and the EP tail, all
//! between the batch inputs and the spec tail as the MiniMax-M3.1 `DSpark`
//! contract orders them. The TP-only ABI is unchanged, so a DP export is its
//! own sidecar check. Every device stages its replica's slice of the step's
//! metadata — cache lengths, lookup tables, bounds and dispatch records over
//! its rows — while the tokens, drafts and sampling rows stay global on
//! device 0 and the graph splits them itself.
//!
//! The fused graph is the only forward that writes the drafter's context, so
//! it serves every step: prefill chunks, prefix-hit suffixes and mixed
//! batches as K = 0 context steps, decode as verify steps.
//!
//! Decode steps replay captured graphs keyed on what the fused graph bakes
//! in ([`BlockCaptureShape`]): the rows every attention replica holds, each
//! KV group's split-K partitions per replica, and the drafts verified per
//! row. On SM100 that key carries every host-side kernel choice this graph
//! makes, as long as the drafter's block attention stays below a full wave;
//! see [`BlockSpecStepExecutor::capturable_batch`]. Warmup buys the key's
//! own runs at dp > 1 — the engine ladder enumerates the global batch's
//! partition curve, which a per-replica key never asks for — through
//! [`BlockSpecStepExecutor::boot_capture_plan`]. Prefill runs eager.
//!
//! Above two replicas a captured step pads every replica with inert rows up
//! to the widest one, exactly as the MiniMax-M3.1 `DSpark` adapter's does
//! ([`dp_spec::pad_replicas`]): imports and finishes move one replica's row
//! count at a time, and keying on all eight counts captured a new shape on
//! about a fifth of decode steps, while equal counts key one shape per
//! width. A padded capture sizes its split-K uniformly from the widest
//! replica and the furthest reach in the batch, so the key holds one row
//! count instead of a mix of replica contexts. Padding rows' outputs drop;
//! the overlap launch pads the same way, translating the fed row map
//! through both steps' padding (see `launch_overlap_with`).
//!
//! Under `--overlap` a verify step launches without waiting: the in-place
//! feed (`spec_realize_inplace`, built `--kv-groups 3`) scatters the step in
//! flight's tokens, drafts and accepted counts into this step's inputs, and
//! the readback lands in alternating page-locked pads. A replay shares its
//! capture's one input map with the step still in flight, which is safe
//! because every device input is rewritten by a copy on the stream the
//! replay runs on, and the host scalars are baked at capture. The one host
//! buffer a replay reads while it runs is the grammar bitmask, which the
//! graph copies behind a host-wait gate just before acceptance. A launch
//! that would rewrite it under the same capture hands the write to a gated
//! host worker that starts once that step is done (see
//! `launch_overlap_with`), and so does a step that takes gated masks
//! ([`GrammarMaskGate`]), whose worker writes them once the scheduler
//! publishes them. A data-parallel export's feed is the DP
//! build of the same helper (`gen_overlap_helpers --dp`, named
//! `spec_realize_inplace_dp{dp}_kv{kv}_narrow`): its destinations keep this
//! adapter's order, each device's cache lengths take its own replica's
//! rows-portion of the increment, and the engine wires the launched batch's
//! replica bounds as the feed's last input.

use std::{
    any::Any,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use engine_core::{
    CompiledModelHandle, Config, DeviceEventToken, DispatchMetadataField, DispatchMetadataSchema,
    Dtype, GrammarMaskGate, HostPadToken, HostTask, InputSlotMap, ModelHandle, ModelParams,
    PartitionPolicy, ReadyBatch, RuntimeBridge, TensorHandle, TensorMapHandle,
    mixed_step_split::{
        MIXED_STEP_SPLIT_FIELD, MIXED_STEP_SPLIT_SHAPE, MixedStepSplitInputs, MixedStepSplitRecord,
    },
    phase,
    phase::Phase,
    slot_map_check::{
        KvAxisError, SlotExpectation, SlotMapError, check_kv_blocks_axes, check_kv_scales_axes,
        check_slot_map,
    },
};
use engine_kv::UnifiedKvCache;
use engine_safetensors::{AdaptedWeight, WeightLoader};
use engine_spec_step::{SpecSamplingParams, SpecStepError, SpecStepInputs, SpecStepOutputs};
use smallvec::SmallVec;

use crate::{
    WarmupCapture,
    dp_spec::{self, MAX_REPLICAS, ReplicaPadding},
    executor::load_draft_checkpoint,
    gemma_mtp_spec_step_executor::{
        GemmaMtpSpecStepExecutor, RuntimeSpecInputs, SPEC_SIGNAL_BYTES, SpecCapturedReadback,
        SpecKVMetadata, SpecPrevOutputs, SpecReadback, SpecSyncReadback, fed_reach_margin,
        make_spec_kv_metadata, parse_replayed_outputs, parse_spec_outputs, per_device_spec_name,
        refresh_pinned_bitmask, spec_absolute_max_cache_len, spec_absolute_max_cache_len_over,
        stage_readback,
    },
    graph_input_stager::{DeviceBacking, GraphInputStager, Input, as_bytes},
    kv_leaves::{KvSrc, RowLeaf, UnifiedKv},
    pinned_host::{BITMASK_FLAG_VALUE, BitmaskFill, BitmaskGate},
    sampler::SampleableMask,
    spec_capture::{
        Candidate, CaptureCtx, LegacyPolicy, SpecCaptureAdapter, SpecCaptureManager, Unit, UnitKey,
    },
    spec_context_overlap::run_context_step,
    spec_runtime::{
        ContextStaging, ContextSubmit, PromptRows, RuntimeSpecStepExecutor, SpecContextForward,
        SpecOverlapHelpers, drain_submitted_step,
    },
};

/// The weight registry a fused block graph binds: the bridge's target
/// bindings and the drafter's checkpoint, checked against the spec MEF's
/// weight contract. The registry carries the binding identity the
/// verified contract keys — the dKV target term.
type SpecWeightsFn = fn(
    &str,
    &[AdaptedWeight<'_>],
    &WeightLoader,
    &Config,
) -> Result<crate::runtime_bridge::SpecRegistry, String>;

/// The per-model half of the block adapter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockSpecModel {
    /// The exported graph's name.
    pub(crate) graph_name: &'static str,
    /// Whether the graph takes the target's live state pools
    /// ([`BlockSlotLayout::state`]).
    pub(crate) state_tail: bool,
    /// Opens the drafter's checkpoint from `--spec-model-path`.
    pub(crate) load_draft: fn(&Config) -> WeightLoader,
    pub(crate) spec_weights: SpecWeightsFn,
    /// Whether the drafter's block attention split-K count is independent of
    /// the cache length at a fixed batch shape, which lifts the one-wave
    /// capture limit ([`BlockSpecStepExecutor::capture_batch_limit`]).
    pub(crate) drafter_split_from_rows: bool,
    /// Each KV group's query heads per KV head, in group order with the
    /// drafter's last, when SM100 FA4 serves every group at depth 128 on its
    /// BM=32 Layout-G tile ([`BlockGraphShape::fa4_d128_groups`]); empty
    /// otherwise.
    pub(crate) fa4_d128_gqa: &'static [usize],
}

/// Laguna S-2.1's `DFlash` graph (named by
/// `architectures/laguna_modulev3/arch.py`), a `ModuleV3` trace whose
/// drafter's tensors bind under `draft.` with their checkpoint names. Its windowed and full layers attend with 72 and 48 query
/// heads over 8 KV heads, and the drafter with 72.
pub(crate) const LAGUNA_BLOCK_SPEC: BlockSpecModel = BlockSpecModel {
    graph_name: "unified_dflash_laguna",
    state_tail: false,
    load_draft: |config| load_draft_checkpoint(config, |name| format!("draft.{name}")),
    spec_weights: crate::runtime_bridge::contract_bound_spec_weights,
    drafter_split_from_rows: true,
    fa4_d128_gqa: &[9, 6, 9],
};

impl BlockSpecModel {
    /// The fused block graph `model` exports, if any.
    // TODO(MXSERV-1269): no registry entry serves a block graph since Laguna
    // S-2.1 moved to its pipeline artifact, so this executor has no users;
    // delete it with its tests.
    pub(crate) fn for_model(_model: &ModelParams) -> Option<&'static Self> {
        None
    }
}

/// A record's quantization scales: the `kv_cache_configs` group holding the
/// paged `kv_scales` tensor and its dtype. The scales group never gets a record
/// of its own — the base MEF's [`InputSlotMap::kv_group_scales`] folds it into
/// its owner's record — and the spec graph's target records are laid out the
/// same way, so the fused graph's target tree matches the base graph's leaf for
/// leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockKvScales {
    /// The `kv_cache_configs` index the three scale slots read their pages,
    /// page stride and lookup table from.
    pub(crate) group: usize,
    pub(crate) dtype: Dtype,
}

/// Each KV record's per-device layout: how many slots it claims, what its
/// dispatch record is, and whether it folds a scales group. One record per
/// `kv_cache_configs` group *that owns one* — a scales group owns none — so the
/// graph's KV leaves are one short of the config's groups wherever a group is
/// quantized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockKvRecord {
    /// The `kv_cache_configs` group whose `kv_blocks`, page stride and lookup
    /// table this record reads.
    pub(crate) group: usize,
    /// The group's dispatch record: the field list both of this adapter's
    /// records are built from (the eager one and the block-width copy), and
    /// the width of the host partition scalar that stands beside an MLA one.
    ///
    /// The policy and the field order are the **registry's**
    /// ([`BlockGraphShape::of`] reads them off [`ModelParams`]); only the
    /// *width* is bound, from the spec MEF's sidecar at boot
    /// ([`bind_block_spec_dispatch_schemas`] narrows this schema to the rows
    /// the export declares). An export that reordered fields at the same width
    /// would bind here and be staged in the registry's order, which is why the
    /// records are read by name rather than assumed to match a hand-kept copy.
    ///
    /// It is the registry's schema rather than the base MEF's because a block
    /// model only boots spec-only: `Config::executable_load` returns
    /// `SpecOnly` whenever spec is enabled and `loads_block_spec` requires it,
    /// so `bind_pre_decode_view_dispatch` and `bind_decoder_plan` never narrow
    /// a block model's groups before this. A base-MEF or decoder-plan path for
    /// a block model would have to bind from the registry's schema, kept
    /// before that narrowing, not from `model.kv_cache_configs`.
    pub(crate) dispatch: DispatchMetadataSchema,
    /// Query heads one device runs, which MLA's split-K fan-out reads (the
    /// latent is replicated, so `num_kv_heads` cannot drive it).
    pub(crate) q_heads_per_device: usize,
    /// The scales group this record folds, if the group is quantized.
    pub(crate) scales: Option<BlockKvScales>,
}

impl BlockKvRecord {
    /// The slots one device's record claims: the base MEF's group record, the
    /// three scale slots a quantized group folds
    /// ([`InputSlotMap::KV_SCALES_WIDTH`]), and this adapter's copy of the
    /// dispatch, which the block attention reads at the block's width. A
    /// split-K group's record is the MHA layout plus those; an MLA group's is
    /// [`InputSlotMap::MLA_KV_GROUP_WIDTH`] plus the device record and the host
    /// partition scalars ([`kv_field::DRAFT_MLA_NUM_PARTITIONS`], one count per
    /// view the schema declares), because a device-resident record cannot carry
    /// its counts from the host too.
    pub(crate) fn width(&self) -> usize {
        let scales = self.scales.map_or(0, |_| InputSlotMap::KV_SCALES_WIDTH);
        if self.mla() {
            InputSlotMap::MLA_KV_GROUP_WIDTH + 2 + scales
        } else {
            InputSlotMap::MHA_KV_GROUP_WIDTH + 1 + scales
        }
    }

    /// The group's attention is MLA decode, whose record is
    /// [`DispatchMetadataSchema::mla`]: device-resident, with the partition
    /// count repeated on the host beside it.
    pub(crate) fn mla(&self) -> bool {
        self.dispatch.claims_num_partitions_slot()
    }

    /// Whether the group's kernels read this record at all
    /// ([`DispatchMetadataSchema::unread`]). Such a group stages a constant
    /// partition count of 1, the value `engine_kv`'s eager builder stages for
    /// it (`build_per_group_metadata`), so an eager step and a replay feed the
    /// graph the same bytes wherever the model's own kernels ignore the slot.
    pub(crate) fn unread(&self) -> bool {
        self.dispatch.unread
    }

    /// Whether the group's kernel sizes its own split-K count
    /// ([`PartitionPolicy::SelfSized`]), so the host stages no partition count
    /// for it: `np = 1` is legal at every split, only slower, and nothing in a
    /// replay's launch then moves with the cache length.
    pub(crate) fn self_sized(&self) -> bool {
        self.dispatch.partition_policy == PartitionPolicy::SelfSized
    }

    /// The slot `field` ([`DispatchMetadataField`]) holds in this record, or
    /// `None` when the schema does not declare it. A reader of a record goes
    /// through this rather than an index, so a field the registry's schema does
    /// not declare — or declares somewhere else than it used to — answers here
    /// instead of yielding another field's value.
    fn dispatch_index(&self, field: DispatchMetadataField) -> Option<usize> {
        self.dispatch
            .fields
            .iter()
            .position(|declared| *declared == field)
    }

    /// One dispatch record over the group's field list: the registry's order
    /// at the width the export declares.
    fn dispatch_record(&self, values: DispatchValues) -> Vec<i64> {
        self.dispatch
            .fields
            .iter()
            .map(|field| match field {
                DispatchMetadataField::BatchSize => values.batch,
                DispatchMetadataField::QMaxSeqLen => values.width,
                // An unread record stages the constant eager staging does,
                // so a capture never keys a count its graph ignores.
                DispatchMetadataField::NumPartitions if self.unread() => 1,
                DispatchMetadataField::NumPartitions => values.partitions,
                DispatchMetadataField::MaxCacheValidLen => values.reach,
                DispatchMetadataField::DecodeBatchSize => values.decode[0],
                DispatchMetadataField::DecodeQMaxSeqLen => values.decode[1],
                DispatchMetadataField::DecodeNumPartitions => values.decode[2],
            })
            .collect()
    }

    /// The host partition scalar one of this record's dispatch records stages:
    /// its partition count, then its decode view's when the schema carries
    /// one. Returned inline: a replayed step refills this buffer on every
    /// replica, so it must not allocate there.
    fn partition_scalar(&self, dispatch: &[i64]) -> SmallVec<[i64; 2]> {
        let at = |field| {
            self.dispatch_index(field)
                .and_then(|index| dispatch.get(index).copied())
                .unwrap_or(1)
        };
        let views = self.dispatch.host_num_partitions_len();
        let scalar = engine_kv::dispatch::mla_partition_scalar(
            views,
            at(DispatchMetadataField::NumPartitions),
            at(DispatchMetadataField::DecodeNumPartitions),
        );
        debug_assert_eq!(
            scalar.len(),
            views,
            "a host partition scalar carries one count per view its schema declares",
        );
        scalar
    }
}

/// The values one replica's dispatch record carries, named by the field each
/// fills rather than by position: [`BlockKvRecord::dispatch_record`] lays them
/// out at the width the export declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DispatchValues {
    /// The replica's rows.
    batch: i64,
    /// The replica's widest query window.
    width: i64,
    /// Its split-K fan-out.
    partitions: i64,
    /// Its furthest cache reach, which a split-K record carries and an MLA one
    /// does not.
    reach: i64,
    /// The mixed-step split's decode view `[rows, max width, partitions]`,
    /// zeros when the replica's step does not split.
    decode: [i64; 3],
}

/// The inputs one export of a block graph declares: its model's layout at a
/// device count, each KV group's `kv_blocks` dtype and KV heads per
/// attention-replica device, the drafter's last, and the conv and recurrent
/// pools' dtypes when the graph takes them.
#[derive(Clone, Debug)]
pub(crate) struct BlockGraphShape {
    pub(crate) model: &'static BlockSpecModel,
    pub(crate) n_devices: usize,
    /// Attention replicas the export splits its rows over
    /// ([`ModelParams::data_parallel_degree`]). 1 is the TP-only ABI, which
    /// declares no data-parallel inputs; a DP export adds the splits, the
    /// host row offsets and per-device context lengths. Whether the graph
    /// declares the EP tail follows the deployment's EP flag
    /// ([`Self::declares_ep_tail`]), not the replica count.
    pub(crate) data_parallel_degree: usize,
    /// The deployment's EP flag. Whether the graph declares the EP tail — the
    /// atomic-counter run and the symmetric-heap pointer tables — is
    /// [`Self::declares_ep_tail`].
    pub(crate) expert_parallel: bool,
    /// One entry per KV **record**, which is one per `kv_cache_configs` group
    /// that owns a record: a quantization scales group owns none (its owner's
    /// record folds it), so this is shorter than `kv_cache_configs` wherever a
    /// group is quantized. The drafter's record is last.
    pub(crate) kv_dtypes: SmallVec<[Dtype; 4]>,
    /// Each record's KV heads on one attention replica's device: the group's
    /// heads over the TP degree, not the device count.
    pub(crate) kv_heads: SmallVec<[usize; 4]>,
    /// Each record's layout: its dispatch schema, its folded scales group and
    /// the slots it claims.
    pub(crate) kv_records: SmallVec<[BlockKvRecord; 4]>,
    pub(crate) state_dtypes: Option<[Dtype; 2]>,
    /// The split mode every KV group declares
    /// ([`Self::with_kv_mixed_step_split`]).
    pub(crate) kv_mixed_step_split: MixedStepSplitInputs,
    /// A depth-128 capture must match the split FA4 chooses for each group.
    pub(crate) fa4_d128_groups: Option<SmallVec<[Fa4D64Group; 3]>>,
}

impl BlockGraphShape {
    /// `params`' graph at `n_devices`: `params` carries the drafter's
    /// appended group. `expert_parallel` is the deployment's EP flag
    /// ([`Self::declares_ep_tail`]).
    ///
    /// The records follow [`InputSlotMap::kv_group_scales`]: a scales group
    /// holds no record of its own and its owner folds it, so the fused graph's
    /// target records are exactly the base MEF's groups, widened where a group
    /// is quantized.
    pub(crate) fn of(
        model: &'static BlockSpecModel,
        n_devices: usize,
        expert_parallel: bool,
        params: &ModelParams,
    ) -> Self {
        let n_devices = n_devices.max(1);
        let tp = params.attention_tp_degree(n_devices);
        let groups = params.kv_cache_configs.len();
        let scales_of: SmallVec<[Option<usize>; 4]> = (0..groups)
            .map(|group| params.input_slots.scales_group(group))
            .collect();
        let owns_record: SmallVec<[bool; 4]> = (0..groups)
            .map(|group| !scales_of.contains(&Some(group)))
            .collect();
        let record_groups = (0..groups).filter(|&group| owns_record[group]);
        Self {
            model,
            n_devices,
            data_parallel_degree: params.data_parallel_degree().max(1),
            expert_parallel,
            kv_dtypes: record_groups
                .clone()
                .map(|group| params.kv_cache_configs[group].dtype)
                .collect(),
            kv_heads: record_groups
                .clone()
                .map(|group| params.kv_cache_configs[group].kv_heads_per_device(tp))
                .collect(),
            kv_records: record_groups
                .map(|group| {
                    let kv = &params.kv_cache_configs[group];
                    BlockKvRecord {
                        group,
                        // The export's own record layout; the boot narrows it
                        // to the width this spec MEF declares.
                        dispatch: kv.dispatch_metadata.clone(),
                        q_heads_per_device: kv.q_heads_per_device(tp).map_or(1, |q| q.max(1)),
                        scales: scales_of[group].map(|scales| BlockKvScales {
                            group: scales,
                            dtype: params.kv_cache_configs[scales].dtype,
                        }),
                    }
                })
                .collect(),
            state_dtypes: params
                .state_pool
                .as_ref()
                .filter(|_| model.state_tail)
                .map(|pool| [pool.dtype; 2]),
            kv_mixed_step_split: MixedStepSplitInputs::Absent,
            fa4_d128_groups: (!model.fa4_d128_gqa.is_empty()
                && model.fa4_d128_gqa.len() == params.kv_cache_configs.len()
                && params.kv_cache_configs.iter().all(|kv| kv.head_dim == 128))
            .then(|| {
                params
                    .kv_cache_configs
                    .iter()
                    .zip(model.fa4_d128_gqa)
                    .map(|(kv, &gqa)| {
                        (
                            kv.sliding_window(),
                            kv.kv_heads_per_device(n_devices.max(1)),
                            gqa,
                        )
                    })
                    .collect()
            }),
        }
    }

    /// Declares the mixed-step split record as each KV group's last input,
    /// as an export whose sidecar says so does.
    #[must_use]
    pub(crate) fn with_kv_mixed_step_split(
        mut self,
        mixed_step_split: MixedStepSplitInputs,
    ) -> Self {
        self.kv_mixed_step_split = mixed_step_split;
        self
    }

    /// The attention replica `device` serves. A DP export splits its rows
    /// over `data_parallel_degree` replicas of `n_devices / dp` devices
    /// each; the TP-only ABI is one replica over every device.
    pub(crate) fn replica_of(&self, device: usize) -> usize {
        device / (self.n_devices / self.data_parallel_degree.max(1)).max(1)
    }

    /// Whether the export's graph declares the EP tail: whenever the
    /// deployment runs EP, at any data-parallel degree.
    pub(crate) fn declares_ep_tail(&self) -> bool {
        self.expert_parallel
    }
}

/// Fields of one device's KV-group record, as `KVCacheInputsPerDevice` declares
/// them (`max/python/max/nn/kv_cache/input_types.py`): the base MEF's
/// six, a quantized group's three scale slots, then this adapter's dispatch
/// pair and an MLA group's two host partition scalars. Not the base MEF's input
/// map: the dispatch records close the run, and the partition scalars follow
/// them.
///
/// These are field *ids*, not offsets: [`BlockSlotLayout::kv_slot`] offsets a
/// record's dispatch fields by the three scale slots a quantized record folds,
/// so a constant here stays valid whether or not the group carries scales.
mod kv_field {
    /// The group's paged cache blocks.
    pub const BLOCKS: usize = 0;
    pub const CACHE_LENGTHS: usize = 1;
    pub const LOOKUP_TABLE: usize = 2;
    pub const MAX_PROMPT_LENGTH: usize = 3;
    pub const MAX_CACHE_LENGTH: usize = 4;
    pub const PAGE_STRIDE: usize = 5;
    /// A quantized group's paged scales, its page-to-page distance and its page
    /// table: [`InputSlotMap::KV_SCALES_WIDTH`] slots the record folds in for
    /// the scales group it owns.
    pub const SCALES: usize = 6;
    pub const SCALES_PAGE_STRIDE: usize = 7;
    pub const SCALES_LOOKUP: usize = 8;
    /// The eager attention dispatch record: four `i64` on the host for the
    /// split-K schema; MLA's is device-resident at the width the export
    /// declares (six with the mixed-step decode view, three without it).
    pub const DISPATCH: usize = 9;
    /// The same record rebuilt at the block's width for the drafter's block
    /// attention. Every block export declares it, as the `DFlash` graphs do;
    /// a graph that rebuilds the record in-graph simply ignores the slot.
    pub const DRAFT_DISPATCH: usize = 10;
    /// MLA only: the record's `NumPartitions`, which a device-resident record
    /// cannot also serve from the host.
    pub const MLA_NUM_PARTITIONS: usize = 11;
    /// MLA only, at the block's width. The same note as
    /// [`Self::DRAFT_DISPATCH`] applies: uniform across the block exports,
    /// ignored where the graph rebuilds it.
    pub const DRAFT_MLA_NUM_PARTITIONS: usize = 12;
}

/// The offset of `field` ([`kv_field`]) inside one device's record, given
/// whether that record folds a scales group. A field id is the offset a
/// quantized record uses, since the scale triple sits between `page_stride` and
/// the dispatch pair; a record that folds no scales shifts everything past the
/// triple down by [`InputSlotMap::KV_SCALES_WIDTH`].
fn field_offset(record: &BlockKvRecord, field: usize) -> usize {
    let scales = record.scales.map_or(0, |_| InputSlotMap::KV_SCALES_WIDTH);
    if field <= kv_field::SCALES_LOOKUP {
        return field;
    }
    field - (InputSlotMap::KV_SCALES_WIDTH - scales)
}

/// State-tail inputs per device: the conv pool and its `[layers, batch]` row
/// ids, then the recurrent pool and its row ids.
const STATE_SLOTS_PER_DEVICE: usize = 4;

/// Static preconditions of the block adapter. `drafter_block` is the
/// registry's trained block ([`engine_core::model_registry::spec_draft_block_size`]),
/// `samples_from_anchor` whether every slot of it drafts, the drafter's anchor
/// included ([`engine_core::model_registry::spec_draft_samples_from_anchor`]),
/// and
/// `model_kv_groups` counts the drafter's appended group.
pub(crate) fn validate_block_spec_adapter_config(
    model: &BlockSpecModel,
    model_kv_groups: usize,
    spec_k: usize,
    drafter_block: Option<usize>,
    samples_from_anchor: bool,
    has_state_pool: bool,
) -> Result<(), String> {
    if spec_k == 0 {
        return Err("DFlash spec adapter requires --num-speculative-tokens > 0".to_owned());
    }
    let Some(block) = drafter_block else {
        return Err(
            "DFlash spec adapter needs the drafter's trained block from the model \
             registry, which declares none for this model"
                .to_owned(),
        );
    };
    // A drafter that samples its anchor slot drafts `block` proposals, so K may
    // reach the block and the target verifies `K + 1 = block + 1` rows: the
    // draft width and the verify width differ by one. One that leaves its
    // anchor slot undrafted spends it on the target's own last token instead,
    // so `K + 1` must fit the block.
    let proposals = if samples_from_anchor {
        block
    } else {
        block - 1
    };
    if spec_k > proposals {
        return Err(format!(
            "DFlash spec adapter verifies K + 1 = {} rows, more than the block of \
             {block} proposes: {proposals} {}",
            spec_k + 1,
            if samples_from_anchor {
                "(the drafter samples its anchor slot too)"
            } else {
                "(the drafter's anchor row drafts nothing)"
            },
        ));
    }
    if model_kv_groups < 2 {
        return Err(format!(
            "DFlash spec adapter expects the target's KV groups plus the drafter's \
             appended under --spec, got {model_kv_groups}"
        ));
    }
    if has_state_pool != model.state_tail {
        return Err(format!(
            "the {} block graph {} state-pool inputs, but the model declares {} \
             recurrent state pool",
            model.graph_name,
            if model.state_tail { "takes" } else { "has no" },
            if has_state_pool { "a" } else { "no" },
        ));
    }
    Ok(())
}

/// Device-major input layout of a fused block graph export
/// ([`BlockGraphShape`]). The data-parallel inputs exist only in a DP
/// export's tree (dp > 1), ordered as the MiniMax-M3.1 `DSpark` contract
/// orders them. The EP tail follows the sampling run, ahead of the signal
/// buffers, at any data-parallel degree ([`BlockGraphShape::declares_ep_tail`]).
#[derive(Clone, Debug)]
struct BlockSlotLayout {
    n_devices: usize,
    tokens: usize,
    input_row_offsets: usize,
    /// The host copy of the row offsets a DP export reads on the CPU.
    host_input_row_offsets: Option<usize>,
    return_n_logits: usize,
    /// The replica row bounds a DP export splits the global batch by.
    data_parallel_splits: Option<usize>,
    /// The first signal buffer; `None` for a one-device `ModuleV3` trace,
    /// whose mesh has no peer to signal.
    signal_buffer: Option<usize>,
    kv_group_start: SmallVec<[usize; 4]>,
    /// Each KV record, which carries its per-device slot width.
    kv_records: SmallVec<[BlockKvRecord; 4]>,
    /// Whether the export declares the mixed-step split record, which every KV
    /// record then carries as its last input.
    kv_mixed_step_split: bool,
    /// Each record's `kv_blocks` dtype, as the sidecar spells it.
    kv_dtypes: SmallVec<[&'static str; 4]>,
    /// Each record's `kv_scales` dtype, for the records that fold a scales
    /// group.
    kv_scales_dtypes: SmallVec<[Option<&'static str>; 4]>,
    /// The first state-tail slot, right before the drafter's group, and the
    /// conv and recurrent pools' dtypes.
    state: Option<(usize, [&'static str; 2])>,
    /// The first of `nd` per-device host context lengths a DP export reads.
    batch_context_lengths: Option<usize>,
    /// The EP tail: the first of `EP_NUM_GROUPS x nd` atomic counters, and
    /// the symmetric-heap pointer tables after them.
    ep_atomic_counters: Option<usize>,
    ep_pointer_tensors: Option<usize>,
    draft_tokens: usize,
    seed: usize,
    temperature: usize,
    top_k: usize,
    max_k: usize,
    top_p: usize,
    min_top_p: usize,
    pinned_bitmask: usize,
    bitmask_wait_payload: usize,
    device_bitmask_scratch: usize,
    total_slots: usize,
}

impl BlockSlotLayout {
    fn new(shape: &BlockGraphShape) -> Self {
        let nd = shape.n_devices.max(1);
        let dp = shape.data_parallel_degree.max(1);
        let name = |d: Dtype| d.max_dtype_name().expect("a declared dtype");
        let kv_groups = shape.kv_dtypes.len();
        assert_eq!(
            shape.kv_records.len(),
            kv_groups,
            "a block export declares one record per group that owns one"
        );
        let kv_mixed_step_split = shape.kv_mixed_step_split.declared();
        let mut base = 0usize;
        let mut take = |width: usize| -> usize {
            let start = base;
            base += width;
            start
        };
        let tokens = take(1);
        let input_row_offsets = take(1);
        let host_input_row_offsets = (dp > 1).then(|| take(1));
        let return_n_logits = take(1);
        let data_parallel_splits = (dp > 1).then(|| take(1));
        let mut state = None;
        let mut kv_group_start = SmallVec::new();
        for (group, record) in shape.kv_records.iter().enumerate() {
            if group + 1 == kv_groups
                && let Some(dtypes) = shape.state_dtypes
            {
                state = Some((take(nd * STATE_SLOTS_PER_DEVICE), dtypes.map(name)));
            }
            let mut width = record.width();
            if kv_mixed_step_split {
                width += 1;
            }
            kv_group_start.push(take(nd * width));
        }
        let batch_context_lengths = (dp > 1).then(|| take(nd));
        let ep_tail = shape.declares_ep_tail();
        let ep_widths = (
            engine_core::EP_NUM_GROUPS * nd,
            crate::ep_init::EP_NUM_POINTER_TABLES,
        );
        let [
            draft_tokens,
            seed,
            temperature,
            top_k,
            max_k,
            top_p,
            min_top_p,
            pinned_bitmask,
            bitmask_wait_payload,
            device_bitmask_scratch,
        ] = std::array::from_fn(|_| take(1));
        // A `ModuleV3` trace appends its EP exchange's buffers after the
        // driver's inputs.
        let (ep_atomic_counters, ep_pointer_tensors) = ep_tail
            .then(|| (take(ep_widths.0), take(ep_widths.1)))
            .unzip();
        let signal_buffer = (nd > 1).then(|| take(nd));
        Self {
            n_devices: nd,
            tokens,
            input_row_offsets,
            host_input_row_offsets,
            return_n_logits,
            data_parallel_splits,
            signal_buffer,
            kv_group_start,
            kv_records: shape.kv_records.clone(),
            kv_mixed_step_split,
            kv_dtypes: shape.kv_dtypes.iter().map(|&d| name(d)).collect(),
            kv_scales_dtypes: shape
                .kv_records
                .iter()
                .map(|r| r.scales.map(|s| name(s.dtype)))
                .collect(),
            state,
            batch_context_lengths,
            ep_atomic_counters,
            ep_pointer_tensors,
            draft_tokens,
            seed,
            temperature,
            top_k,
            max_k,
            top_p,
            min_top_p,
            pinned_bitmask,
            bitmask_wait_payload,
            device_bitmask_scratch,
            total_slots: take(0),
        }
    }

    /// Slot of `device`'s state-tail record at `offset`: 0 the conv pool,
    /// 1 its row ids, 2 the recurrent pool, 3 its row ids.
    fn state_slot(&self, device: usize, offset: usize) -> usize {
        let (start, _) = self.state.expect("a graph with a state tail");
        start + device * STATE_SLOTS_PER_DEVICE + offset
    }

    /// Slots one device's copy of `record` claims, the mixed-step split record
    /// included when the export declares it.
    fn record_width(&self, record: usize) -> usize {
        self.kv_records[record].width() + usize::from(self.kv_mixed_step_split)
    }

    /// Slot of `record`'s `device`-th copy at `field` ([`kv_field`]): the
    /// record's start plus its device stride, then the field's own offset
    /// inside the record. A quantized record's scale slots sit between
    /// `page_stride` and its dispatch pair, so the field id is not the offset
    /// ([`field_offset`]).
    fn kv_slot(&self, record: usize, device: usize, field: usize) -> usize {
        self.kv_group_start[record]
            + device * self.record_width(record)
            + field_offset(&self.kv_records[record], field)
    }

    /// `record`'s per-device layout.
    fn kv_record(&self, record: usize) -> &BlockKvRecord {
        &self.kv_records[record]
    }

    /// The mixed-step split record's slot in `record`'s `device`-th copy, when
    /// the export declares it: after that record's own fields.
    fn mixed_step_split_slot(&self, record: usize, device: usize) -> Option<usize> {
        self.kv_mixed_step_split.then(|| {
            self.kv_group_start[record]
                + device * self.record_width(record)
                + self.kv_records[record].width()
        })
    }

    /// The record a `kv_cache_configs` group's pages belong to, and whether
    /// that group is the record's scales — its pages then fill the record's
    /// own layout nowhere, only its three scale slots.
    fn record_of_group(&self, group: usize) -> (usize, bool) {
        self.kv_records
            .iter()
            .position(|record| record.group == group)
            .map(|record| (record, false))
            .or_else(|| {
                self.kv_records
                    .iter()
                    .position(|record| record.scales.is_some_and(|s| s.group == group))
                    .map(|record| (record, true))
            })
            .unwrap_or_else(|| panic!("KV group {group} belongs to no record"))
    }

    /// The dtype the graph declares at every slot.
    fn expectations(&self) -> Vec<SlotExpectation> {
        let mut out = vec![
            expect(self.tokens, "int64", "tokens"),
            expect(self.input_row_offsets, "uint32", "input_row_offsets"),
        ];
        if let Some(slot) = self.host_input_row_offsets {
            out.push(expect(slot, "uint32", "host_input_row_offsets"));
        }
        out.push(expect(self.return_n_logits, "int64", "return_n_logits"));
        if let Some(slot) = self.data_parallel_splits {
            out.push(expect(slot, "int64", "data_parallel_splits"));
        }
        if let Some(signal) = self.signal_buffer {
            for d in 0..self.n_devices {
                out.push(expect(signal + d, "uint8", "signal_buffers"));
            }
        }
        self.kv_expectations(&mut out);
        if let Some((_, [conv, state])) = self.state {
            for d in 0..self.n_devices {
                out.extend([
                    expect(self.state_slot(d, 0), conv, "conv_pool"),
                    expect(self.state_slot(d, 1), "uint32", "conv_row_ids"),
                    expect(self.state_slot(d, 2), state, "state_pool"),
                    expect(self.state_slot(d, 3), "uint32", "state_row_ids"),
                ]);
            }
        }
        self.tail_expectations(&mut out);
        out
    }

    /// Each KV record's slots, device-major: the six page fields every record
    /// declares, the three a quantized record folds for its scales group, the
    /// dispatch pair, and an MLA record's two host partition scalars — thirteen
    /// slots for a quantized MLA record, ten for an unquantized one
    /// ([`BlockKvRecord::width`]).
    fn kv_expectations(&self, out: &mut Vec<SlotExpectation>) {
        for g in 0..self.kv_group_start.len() {
            let record = self.kv_record(g);
            for d in 0..self.n_devices {
                let slot = |field| self.kv_slot(g, d, field);
                out.extend([
                    expect(slot(kv_field::BLOCKS), self.kv_dtypes[g], "kv_blocks"),
                    expect(slot(kv_field::CACHE_LENGTHS), "uint32", "cache_lengths"),
                    expect(slot(kv_field::LOOKUP_TABLE), "uint32", "lookup_table"),
                    expect(
                        slot(kv_field::MAX_PROMPT_LENGTH),
                        "uint32",
                        "max_prompt_length",
                    ),
                    expect(
                        slot(kv_field::MAX_CACHE_LENGTH),
                        "uint32",
                        "max_cache_length",
                    ),
                    expect(slot(kv_field::PAGE_STRIDE), "int64", "page_stride"),
                ]);
                // A quantized record folds its scales group's pages, page
                // stride and page table between `page_stride` and the dispatch
                // pair, exactly where the base MEF's map puts them.
                if let Some(scales_dtype) = self.kv_scales_dtypes[g] {
                    out.extend([
                        expect(slot(kv_field::SCALES), scales_dtype, "kv_scales"),
                        expect(
                            slot(kv_field::SCALES_PAGE_STRIDE),
                            "int64",
                            "scales_page_stride",
                        ),
                        expect(
                            slot(kv_field::SCALES_LOOKUP),
                            "uint32",
                            "scales_lookup_table",
                        ),
                    ]);
                }
                out.extend([
                    expect(
                        slot(kv_field::DISPATCH),
                        "int64",
                        "attention_dispatch_metadata",
                    ),
                    expect(
                        slot(kv_field::DRAFT_DISPATCH),
                        "int64",
                        "draft_attention_dispatch_metadata",
                    ),
                ]);
                if record.mla() {
                    out.extend([
                        expect(
                            slot(kv_field::MLA_NUM_PARTITIONS),
                            "int64",
                            "mla_num_partitions",
                        ),
                        expect(
                            slot(kv_field::DRAFT_MLA_NUM_PARTITIONS),
                            "int64",
                            "draft_mla_num_partitions",
                        ),
                    ]);
                }
                if let Some(slot) = self.mixed_step_split_slot(g, d) {
                    out.push(expect(slot, "uint32", MIXED_STEP_SPLIT_FIELD));
                }
            }
        }
    }

    /// The inputs after the KV tree: the DP context lengths, the EP tail, the
    /// sampling and bitmask run.
    fn tail_expectations(&self, out: &mut Vec<SlotExpectation>) {
        if let Some(base) = self.batch_context_lengths {
            for d in 0..self.n_devices {
                out.push(expect(base + d, "int32", "batch_context_length"));
            }
        }
        if let Some(counters) = self.ep_atomic_counters {
            for i in 0..engine_core::EP_NUM_GROUPS * self.n_devices {
                out.push(expect(counters + i, "int32", "ep_atomic_counters"));
            }
        }
        if let Some(pointers) = self.ep_pointer_tensors {
            for i in 0..crate::ep_init::EP_NUM_POINTER_TABLES {
                out.push(expect(pointers + i, "uint64", "ep_pointer_tensors"));
            }
        }
        out.extend([
            expect(self.draft_tokens, "int64", "draft_tokens"),
            expect(self.seed, "uint64", "seed"),
            expect(self.temperature, "float32", "temperature"),
            expect(self.top_k, "int64", "top_k"),
            expect(self.max_k, "int64", "max_k"),
            expect(self.top_p, "float32", "top_p"),
            expect(self.min_top_p, "float32", "min_top_p"),
            expect(self.pinned_bitmask, "int32", "pinned_bitmask"),
            expect(self.bitmask_wait_payload, "int64", "bitmask_wait_payload"),
            expect(
                self.device_bitmask_scratch,
                "int32",
                "device_bitmask_scratch",
            ),
        ]);
    }
}

/// One slot's expected dtype, as the sidecar spells it.
fn expect(slot: usize, dtype: &'static str, field: &'static str) -> SlotExpectation {
    SlotExpectation { slot, dtype, field }
}

/// A staged `i64` record's shape: its own width, so a record is wired at the
/// length its schema gave it rather than at a literal kept beside it.
fn record_shape(values: &[i64]) -> [i64; 1] {
    [i64::try_from(values.len()).expect("record width fits i64")]
}

/// Bind each KV record's dispatch schema to the width the fused spec MEF
/// declares for it, read from the export's own `--input-spec` sidecar.
///
/// A spec-only boot loads no base MEF, so nothing else binds the spec graph's
/// record width: `DispatchMetadataSchema::mla` grew a decode view
/// (`DecodeBatchSize`/`DecodeQMaxSeqLen`/`DecodeNumPartitions`, MAX #109987)
/// while an export may still predate it, and the two declare 6 and 3 entries
/// of the same slot. The records this adapter stages are built from the schema
/// this binds ([`BlockKvRecord::dispatch_record`]), so a mismatch is this
/// error at boot rather than the graph refusing the first launch with a shape
/// it did not expect.
///
/// Both of a record's dispatch slots must declare the same width, and both of
/// an MLA record's partition scalars must, since one schema feeds the pair.
///
/// # Errors
/// A width this engine cannot serve, a pair of rows that disagree with each
/// other, or a host scalar that disagrees with the record beside it. Each names
/// the KV group, the sidecar's input and the field it was read for, so an
/// operator can tell which row of which MEF to re-export.
pub(crate) fn bind_block_spec_dispatch_schemas(
    manifest: &serde_json::Value,
    shape: &mut BlockGraphShape,
) -> Result<(), String> {
    let layout = BlockSlotLayout::new(shape);
    for record in 0..shape.kv_records.len() {
        let declared = shape.kv_records[record].clone();
        let group = declared.group;
        // The KV layer sizes a `Ladder512` group on the ladder whatever its
        // kernel, while an MLA record's kernel launches on its own curve: such
        // a record would stage a count its graph does not launch with.
        if declared.mla() && declared.dispatch.partition_policy == PartitionPolicy::Ladder512 {
            return Err(format!(
                "KV group {group}: an MLA dispatch record cannot use the Ladder512 partition \
                 policy; the KV layer would size it on the split-K ladder"
            ));
        }
        // Each dispatch slot, the host scalar beside it, and the sidecar field
        // names of both: one schema feeds the pair, and a refusal has to say
        // which of the two rows the operator should look at.
        let slots = [
            (
                kv_field::DISPATCH,
                kv_field::MLA_NUM_PARTITIONS,
                "attention_dispatch_metadata",
            ),
            (
                kv_field::DRAFT_DISPATCH,
                kv_field::DRAFT_MLA_NUM_PARTITIONS,
                "draft_attention_dispatch_metadata",
            ),
        ];
        let bind = |dispatch: usize, scalar: usize, name: &str| {
            let slot = layout.kv_slot(record, 0, dispatch);
            let scalar = declared.mla().then(|| layout.kv_slot(record, 0, scalar));
            engine_core::slot_map_check::declared_dispatch_schema(
                manifest,
                &declared.dispatch,
                slot,
                scalar,
                group,
            )
            // `declared_dispatch_schema` names the group; the slot and the
            // field it was read for are this loop's to add.
            .map_err(|err| {
                if err.starts_with("KV group") {
                    format!("{err} (input {slot}, {name})")
                } else {
                    format!("KV group {group}: {name} at input {slot}: {err}")
                }
            })
        };
        let eager = bind(slots[0].0, slots[0].1, slots[0].2)?;
        let draft = bind(slots[1].0, slots[1].1, slots[1].2)?;
        // A schema with no decode view serves one width only, which the
        // sidecar's row still has to be. The width it has to be is the one this
        // boot bound, which a base graph's own sidecar may have narrowed
        // (`Executor::check_slot_map` reads `model_path`'s and binds each group
        // through `dispatch_metadata_for_sidecar`), so the message names the
        // slot, its field and where the width came from rather than assuming
        // this MEF set it.
        if declared.dispatch.decode_view_start().is_none() {
            let record_width = declared.dispatch.len();
            let scalar_width = declared.dispatch.host_num_partitions_len();
            for (field, scalar_field, name) in slots {
                let slot = layout.kv_slot(record, 0, field);
                let got = engine_core::slot_map_check::declared_dispatch_width(manifest, slot)
                    .map_err(|err| format!("KV group {group}: {name} at input {slot}: {err}"))?;
                if got != record_width {
                    return Err(format!(
                        "KV group {group}: the spec MEF's input {slot} ({name}) declares a \
                         [{got}]-entry record, but the schema this boot bound for the pair \
                         stages [{record_width}] there (a base MEF's sidecar narrows it when \
                         one is loaded); re-export the MEF whose width is wrong"
                    ));
                }
                // `declared_dispatch_schema` reads the scalar only where the
                // schema carries a decode view, so a no-view record leaves its
                // host scalar unchecked: a [3]-entry record with a [2]-entry
                // scalar would bind and refuse the first launch one slot over.
                if declared.mla() {
                    let scalar_slot = layout.kv_slot(record, 0, scalar_field);
                    let got = engine_core::slot_map_check::declared_dispatch_width(
                        manifest,
                        scalar_slot,
                    )
                    .map_err(|err| {
                        format!(
                            "KV group {group}: {name}'s host scalar at input {scalar_slot}: {err}"
                        )
                    })?;
                    if got != scalar_width {
                        return Err(format!(
                            "KV group {group}: the spec MEF's input {scalar_slot} beside {name} \
                             declares a [{got}]-entry host partition scalar, but the schema this \
                             boot bound stages [{scalar_width}]; re-export the MEF whose width \
                             is wrong"
                        ));
                    }
                }
            }
        }
        // One schema stages both slots, so the two agree unless the export's
        // rows disagree; comparing the schemas covers the width and the
        // fields at once.
        if eager != draft {
            return Err(format!(
                "KV group {group}: the spec MEF declares [{}, {}] for the record's two slots, \
                 whose rows disagree with each other; one schema stages both, so re-export the \
                 MEF",
                eager.len(),
                draft.len(),
            ));
        }
        shape.kv_records[record].dispatch = eager;
    }
    Ok(())
}

/// Check the spec MEF's `--input-spec` sidecar against the layout the adapter
/// wires: its arity, and the dtype at every slot.
///
/// # Errors
/// An arity other than the layout's, or the fields whose dtype disagrees.
pub(crate) fn check_block_spec_inputs(
    manifest: &serde_json::Value,
    shape: &BlockGraphShape,
) -> Result<(), SlotMapError> {
    let layout = BlockSlotLayout::new(shape);
    let declared = manifest
        .get("num_inputs")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());
    if declared != Some(layout.total_slots) {
        return Err(SlotMapError::Unreadable(format!(
            "the spec MEF declares {declared:?} inputs; the block adapter wires {} for \
             {} at {} device(s), {} KV groups and data-parallel degree {}",
            layout.total_slots,
            shape.model.graph_name,
            shape.n_devices,
            shape.kv_dtypes.len(),
            shape.data_parallel_degree.max(1),
        )));
    }
    check_slot_map(manifest, &layout.expectations())
}

/// Check the pool axes the spec MEF's target groups declare (`kv_blocks` past
/// the page count, and `kv_scales` for a record that folds a scales group)
/// against the pools `params` allocates, as the base MEF's boot check does: a
/// spec MEF exported with another cache geometry (a padded export under a
/// split-cache entry, an indexer's scales staged at another layer count)
/// agrees on every dtype. The drafter's record, the last, is the spec graph's
/// own and is not checked.
///
/// # Errors
/// [`KvAxisError`] naming each disagreeing axis.
pub(crate) fn check_block_spec_kv_axes(
    manifest: &serde_json::Value,
    shape: &BlockGraphShape,
    params: &ModelParams,
) -> Result<(), KvAxisError> {
    let layout = BlockSlotLayout::new(shape);
    // The target records are the ones before the drafter's. Each names the
    // `kv_cache_configs` group whose pools it reads, so a record that folds a
    // scales group is checked against its own group rather than the index the
    // folded group would have had.
    let targets = &layout.kv_records[..layout.kv_records.len().saturating_sub(1)];
    let groups: Vec<usize> = targets.iter().map(|record| record.group).collect();
    check_kv_blocks_axes(
        manifest,
        params,
        shape.n_devices,
        &groups,
        |record, device| layout.kv_slot(record, device, kv_field::BLOCKS),
    )?;
    // The folded scales are a leaf of their own, so their pool is checked
    // against the scales group, not its owner's.
    let scaled: Vec<(usize, usize)> = targets
        .iter()
        .enumerate()
        .filter_map(|(record, r)| r.scales.map(|scales| (record, scales.group)))
        .collect();
    check_kv_scales_axes(
        manifest,
        params,
        shape.n_devices,
        &scaled,
        |record, device| layout.kv_slot(record, device, kv_field::SCALES),
    )
}

/// One EP counter buffer's bytes, which an export with the EP tail declares
/// statically in its sidecar: a spec-only boot's EP handshake sizes its
/// counters from it.
/// `None` for an export without the EP tail.
///
/// # Errors
/// The sidecar does not size the counters as one positive int32 run.
pub(crate) fn block_spec_ep_counter_bytes(
    manifest: &serde_json::Value,
    shape: &BlockGraphShape,
) -> Result<Option<u64>, String> {
    let Some(slot) = BlockSlotLayout::new(shape).ep_atomic_counters else {
        return Ok(None);
    };
    let elems = manifest
        .get("inputs")
        .and_then(serde_json::Value::as_array)
        .and_then(|inputs| {
            inputs.iter().find(|input| {
                input.get("index").and_then(serde_json::Value::as_u64) == u64::try_from(slot).ok()
            })
        })
        .and_then(|input| input.get("shape"))
        .and_then(serde_json::Value::as_array)
        .and_then(|shape| {
            let dims: Vec<_> = shape.iter().filter_map(serde_json::Value::as_i64).collect();
            match dims.as_slice() {
                [elems] if *elems > 0 => Some(*elems),
                _ => None,
            }
        })
        .and_then(|elems| u64::try_from(elems).ok())
        .ok_or("the spec MEF does not size its EP counters statically")?;
    Ok(Some(
        elems * u64::try_from(Dtype::Int32.size_bytes()).expect("a dtype size fits u64"),
    ))
}

/// A fixed-shape slot the MEF's arity is read through, and whether it is the
/// device-0 signal buffer, whose size the read also returns. A one-device
/// `ModuleV3` trace declares none, so the bitmask wait payload stands in.
pub(crate) fn block_spec_probe_slot(shape: &BlockGraphShape) -> (usize, bool) {
    let layout = BlockSlotLayout::new(shape);
    layout
        .signal_buffer
        .map_or((layout.bitmask_wait_payload, false), |slot| (slot, true))
}

/// The KV reach past a row's verified positions that `group`'s metadata must
/// cover. The target groups write only the verified rows; the drafter's
/// group, the last, also holds the block the graph drafts at
/// `cache_length + commit`, and the graph rebuilds that block's dispatch
/// metadata at the block's width from this group's entries 0 and 3.
fn group_reach(group: usize, kv_groups: usize, block: usize) -> usize {
    if group + 1 == kv_groups { block } else { 0 }
}

/// The batch's replica row bounds: its `data_parallel_splits` at dp > 1, the
/// whole batch as one replica at dp 1. The DP invariants are the entry
/// points' to check ([`BlockSpecStepExecutor::validate_batch`]); the
/// padded-replica cases the scheduler also sends fall out as plain ranges.
fn replica_splits(batch: &ReadyBatch, dp: usize) -> SmallVec<[usize; 9]> {
    if dp > 1 {
        SmallVec::from_slice(&batch.data_parallel_splits)
    } else {
        smallvec::smallvec![0, batch.batch_size()]
    }
}

/// [`dp_spec::batch_context_length`] as the block graphs' `int32` input.
fn context_i32(total: usize) -> i32 {
    i32::try_from(total).expect("a replica's context fits the graph's int32")
}

/// The boot captures a data-parallel block adapter keys its graphs by, as
/// `(global rows, the KV length the claim's long rows hold, run start)` in
/// sweep order: the per-replica partition runs its own replay key walks,
/// each built at its run's last length.
///
/// The key's split-K axis follows each replica's own rows — a padded step's
/// are the widest replica's rows at the batch's furthest reach — while the
/// engine's ladder enumerates the GLOBAL batch's curve, whose only
/// difference is the occupancy term's wider rows; that alone lands every
/// rung's build in a higher partition bucket than the ladder believes and
/// leaves the buckets below it — the one every conversation starts in —
/// with no capture at any width. So the adapter nominates its own targets:
/// the walk below steps `count`, the per-record count the key stages
/// ([`kv_partitions`] at the record's group), over the verify reach `X` a
/// claim at `cache_length` C stages as
/// `C + 1 + k + margin` (one active token and k verified drafts past the
/// cache, plus the margin a fed step's capture builds for), and each KV
/// group reads `X + its reach past the verified rows` keys.
///
/// The tuple of per-replica, per-group partition counts is constant between
/// the points where any group's KV budget crosses a 512-token chunk (the
/// split-K curves step only there; an MLA record's curve also steps inside a
/// chunk, at its split page size, and no data-parallel block export carries
/// one), so one
/// probe per interval collects every distinct run, and a graph built at a
/// run's last X covers the whole run: the replay reach gate admits every
/// step whose reach lands at or below the build's, and the run's key holds
/// all of them. Both policies keep that true — the legacy budget's powers
/// of two and the `Ladder512` rungs both sit at whole 512-key multiples,
/// and a windowed group's count never moves. The runs past `max_cache_len`
/// need a row cached past the build bound, so the walk stops there. Sweep
/// order is the ladder's own philosophy — the bottom run of every width
/// first (the start of every conversation), then the top run of every width
/// (the longest contexts), then the transited bands between, cheapest width
/// first within a tier.
// One walk parameterized by one cohesive input set: the engine-passed trio
// (max_batch, k, max_cache_len) plus the adapter-owned key model. `count` is
// `(record, rows, keys, query width) -> partitions` over `records` records.
#[allow(clippy::too_many_arguments)]
fn block_dp_boot_targets(
    dp: usize,
    max_batch: usize,
    k: usize,
    max_cache_len: usize,
    records: usize,
    count: impl Fn(usize, usize, usize, usize) -> usize,
    block: usize,
    padded: bool,
    reach_margin: u32,
) -> Vec<(usize, usize, usize)> {
    let groups = records.max(1);
    let reach_of = |group: usize| group_reach(group, groups, block);
    let count = &count;
    let margin = usize::try_from(reach_margin).expect("margin fits usize");
    // What a claim's long rows stage past the cache they hold.
    let overhead = 1 + k + margin;
    // The last reachable verify reach: a claim at `max_cache_len - 1` cached
    // tokens. Runs past it would key shapes only rows cached past the build
    // bound can ask for.
    let x_cap = max_cache_len.saturating_add(k).saturating_add(margin);
    // Every X where the joint partition tuple can flip: a group's KV budget
    // crosses a 512-token chunk at 512m keys, which lands at
    // `512m - the group's reach past the verified rows`. m = 1 flips nothing
    // — 512 keys and 513 both count one partition — but the walk dedups it,
    // so probing it costs nothing.
    let mut flips: Vec<usize> = Vec::new();
    for m in 1..=(x_cap.saturating_add(block)) / 512 + 2 {
        for group in 0..groups {
            let at = (m * 512).saturating_sub(reach_of(group));
            if at > 0 && at < x_cap {
                flips.push(at);
            }
        }
    }
    flips.sort_unstable();
    flips.dedup();
    // The spread each target claims, with its global batch size. A padded
    // step keys `[w; dp]` rows whatever spread produced that width, so one
    // even batch per width covers the key space; unpadded, every batch size
    // is its own spread and each is claimed at its own runs. The last
    // width's even claim would sit up to `dp - 1` rows past `max_batch`, so
    // it is clamped: the claim stays inside the cap while the padding rows
    // it stages still key `[w; dp]`, covering every width the cap permits.
    let spreads: Vec<(usize, SmallVec<[usize; MAX_REPLICAS]>)> = if padded {
        (1..=max_batch.div_ceil(dp))
            .map(|w| ((w * dp).min(max_batch), SmallVec::from_elem(w, dp)))
            .collect()
    } else {
        (1..=max_batch)
            .map(|b| {
                let counts: SmallVec<[usize; MAX_REPLICAS]> =
                    (0..dp).map(|r| b / dp + usize::from(r < b % dp)).collect();
                (b, counts)
            })
            .collect()
    };
    // The per-replica, per-group partition tuple at verify reach `x`: each
    // non-empty replica reads `x + the group's reach past the verified
    // rows` keys over its own rows at the verify width, while an empty
    // replica stages only the bookkeeping reach past no rows, one query wide,
    // at every `x`.
    let np_at = |x: usize, counts: &SmallVec<[usize; MAX_REPLICAS]>| -> Vec<usize> {
        counts
            .iter()
            .flat_map(|&rows| {
                (0..groups).map(move |group| {
                    let (keys, width) = if rows > 0 {
                        (x + reach_of(group), 1 + k)
                    } else {
                        (1 + reach_of(group), 1)
                    };
                    count(group, rows, keys, width)
                })
            })
            .collect()
    };
    let runs_of: Vec<Vec<(usize, Vec<usize>)>> = spreads
        .iter()
        .map(|(_, counts)| partition_runs(&flips, x_cap, |x| np_at(x, counts)))
        .collect();
    // The claim's cache length for a run built at its last X.
    let claim_of = |last: usize| last.saturating_sub(overhead).max(1);
    // Run `i > 0`'s first claim whose unmargined reach keys it: one X past
    // the run below.
    let start_of =
        |runs: &[(usize, Vec<usize>)], i: usize| (runs[i - 1].0 + 1).saturating_sub(1 + k);
    let mut targets: Vec<(usize, usize, usize)> = Vec::new();
    // The bottom run of every width first — the all-np-1 bucket every
    // conversation starts in — then every width's top run, then the
    // transited bands between: the end runs are the shapes measured traffic
    // asks for, and a floor that stops the sweep early still leaves the
    // bottom bucket covered at every width.
    for ((batch_size, _), runs) in spreads.iter().zip(&runs_of) {
        if let Some((last, _)) = runs.first() {
            targets.push((*batch_size, claim_of(*last), 0));
        }
    }
    for ((batch_size, _), runs) in spreads.iter().zip(&runs_of) {
        if runs.len() > 1
            && let Some((last, _)) = runs.last()
        {
            targets.push((*batch_size, claim_of(*last), start_of(runs, runs.len() - 1)));
        }
    }
    for ((batch_size, _), runs) in spreads.iter().zip(&runs_of) {
        if runs.len() > 2 {
            for (i, (last, _)) in runs.iter().enumerate().take(runs.len() - 1).skip(1) {
                targets.push((*batch_size, claim_of(*last), start_of(runs, i)));
            }
        }
    }
    targets
}

/// The runs of equal partition tuples up to `x_cap`, as `(last X, tuple)`:
/// the tuple is constant from one flip to the next, a run closes one below
/// the flip that opens the next, and a tuple that did not move extends the
/// run it repeats.
fn partition_runs(
    flips: &[usize],
    x_cap: usize,
    np_at: impl Fn(usize) -> Vec<usize>,
) -> Vec<(usize, Vec<usize>)> {
    let mut runs: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut push = |last: usize, tuple: Vec<usize>| {
        if let Some((prev_last, prev_tuple)) = runs.last_mut()
            && *prev_tuple == tuple
        {
            *prev_last = last;
        } else {
            runs.push((last, tuple));
        }
    };
    let mut start = 0;
    for &flip in flips {
        push(flip - 1, np_at(start));
        start = flip;
    }
    push(x_cap, np_at(start));
    runs
}

/// The batch's grammar masks, or `None` when no position is masked: a grammar
/// row in its free phase sends a mask for every position, all `None`, and
/// treating that as a mask would refill the bitmask and wait for the step in
/// flight on every launch.
pub(crate) fn masked_positions(batch: &ReadyBatch) -> Option<&[Vec<Option<Vec<u32>>>]> {
    batch
        .spec_bitmasks
        .as_deref()
        .filter(|rows| rows.iter().flatten().any(Option::is_some))
}

/// The device inputs of a block step, as the stager keys them: device 0 only,
/// or one copy per device (a replica's devices share its rows' copy) for the
/// KV metadata and the state pools' row ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BlockInput {
    Tokens,
    RowOffsets,
    DraftTokens,
    Seed,
    Temperature,
    TopK,
    TopP,
    /// The replica's `cache_lengths` of the record's own group.
    CacheLengths {
        record: usize,
        replica: usize,
    },
    /// The replica's page table of the record's own group.
    LookupTable {
        record: usize,
        replica: usize,
    },
    /// The page table of the scales group a quantized record folds. Its owner
    /// reads the scales group's own table (the base MEF's map wires it the same
    /// way), so this stages that group's table into the owner's
    /// [`kv_field::SCALES_LOOKUP`] slot.
    ScalesLookup {
        record: usize,
        replica: usize,
    },
    /// One replica's eager attention dispatch record of an MLA record, which
    /// the kernel reads on the device. The split-K record stays a host scalar
    /// ([`BlockInput::CacheLengths`]'s neighbours), so only MLA records stage
    /// these.
    Dispatch {
        record: usize,
        replica: usize,
        draft: bool,
    },
    Rows(RowLeaf),
}

/// A built input map and the host buffers its borrowed slots point into:
/// dropped after the step's outputs are read on an eager step, and kept for
/// the engine's lifetime by a captured graph, which holds device references
/// into every buffer.
struct BlockInputMap {
    map: TensorMapHandle,
    /// The per-step device inputs: `Stable` for a captured map, `Fresh` for
    /// an eager step's. Small inputs share one arena per destination list, so
    /// a step copies device 0's inputs once and each replica's KV metadata
    /// once.
    stager: GraphInputStager<BlockInput>,
    /// The replica each device belongs to.
    replica_of_device: SmallVec<[usize; 8]>,
    _device_bitmask_scratch: TensorHandle,
    i64s: Vec<Vec<i64>>,
    u32s: Vec<Vec<u32>>,
    i32s: Vec<Vec<i32>>,
    f32s: Vec<Vec<f32>>,
    slots: BlockMapSlots,
    /// The pinned bitmask holds grammar rows, which the next refresh must
    /// reset to the baseline.
    bitmask_dirty: bool,
    /// The grammar bitmask's page-locked buffer for a captured map under
    /// overlap: an in-graph copy of a pageable bitmask holds the replay's
    /// launch behind the step in flight, which would serialize the pipeline
    /// overlap exists to build.
    staging: Option<PinnedStaging>,
}

/// Whether every replica's mixed-step split record is all zeros, i.e. the
/// batch stages no decode view. Captures are minted from and replayed on such
/// batches ([`BlockCaptureShape`]), and a split step's view is not part of the
/// key.
fn stages_no_decode_view(batch: &ReadyBatch) -> bool {
    (0..batch.kv_steps.len()).all(|replica| {
        batch
            .mixed_step_split_record(replica)
            .iter()
            .all(|&value| value == 0)
    })
}

/// A captured map's page-locked grammar bitmask.
struct PinnedStaging {
    /// The bitmask slot's buffer, which the graph copies from at a baked
    /// address. `None` when the backend has no page-locked allocator: the
    /// slot then borrows the heap buffer.
    bitmask: Option<HostPadToken>,
}

/// Where each per-step host input lives in a [`BlockInputMap`]: indices into
/// the host vectors for borrowed slots. The device inputs are its stager's.
struct BlockMapSlots {
    max_k: usize,
    min_top_p: usize,
    pinned_bitmask: usize,
    groups: SmallVec<[BlockGroupSlots; 4]>,
    /// The DP export's host inputs: the replica row bounds (`i64s`), the
    /// host row offsets (`u32s`) and each device's context length (`i32s`).
    /// `None` in a TP-only map, whose ABI declares none of them.
    data_parallel_splits: Option<usize>,
    host_input_row_offsets: Option<usize>,
    batch_context_lengths: Option<SmallVec<[usize; 8]>>,
}

struct BlockGroupSlots {
    /// One per replica: the host buffers of its bounds and both dispatch
    /// records, shared by the replica's devices.
    replicas: SmallVec<[BlockReplicaSlots; 1]>,
}

/// One replica's scalar buffers in a built map: indices into `BlockInputMap`'s
/// host vectors.
struct BlockReplicaSlots {
    /// `[max_prompt_length, max_cache_length]` in `u32s`.
    max_lengths: usize,
    /// A split-K group's host records: the four-field verification record and
    /// its block-width form, as `i64s` indices. `None` for an MLA group, whose
    /// records are device inputs.
    dispatch: Option<(usize, usize)>,
    /// An MLA group's host partition scalars, as `i64s` indices: the
    /// verification record's
    /// [`kv_field::MLA_NUM_PARTITIONS`] and the block's
    /// [`kv_field::DRAFT_MLA_NUM_PARTITIONS`]. `None` for a split-K group,
    /// whose host record already carries the count.
    partitions: Option<(usize, usize)>,
    /// The replica's mixed-step split record in `u32s`, when the export
    /// declares it.
    mixed_step_split: Option<usize>,
}

/// The split-K count the KV layer stages in `group`'s record for `rows` rows of
/// `width` queries that reach `reach` keys: the per-group derivation every
/// scheduled step's records and [`UnifiedKvCache::aligned_row_records`] stage
/// (`num_partitions_for` over the cache's attention geometry, and 1 for a group
/// whose record carries no count a kernel reads), taken at the reach the caller
/// names.
///
/// The aligned records themselves are not the entry point: they take the prefix
/// the rows hold and add the cache's own draft reach and fed margin on top,
/// while a block reach already counts its drafts, its drafter's block and the
/// margin a fed step builds for. An empty replica sizes as one row: its reach is
/// only the bookkeeping past no rows, well under one split-K chunk, so every
/// curve gives it 1.
///
/// # Panics
/// When the cache carries no attention geometry. Every cache a model boots
/// (`UnifiedKvCache::new`, `stand_in`, `from_layout`) carries one; only a bare
/// test cache does not.
fn kv_partitions(
    cache: &UnifiedKvCache,
    group: usize,
    rows: usize,
    reach: usize,
    width: usize,
) -> usize {
    let attention = cache
        .attention()
        .expect("a model's cache carries its attention geometry");
    let kv = &attention.groups[group];
    let schema = &kv.dispatch_metadata;
    if schema.unread
        || !schema
            .fields
            .contains(&DispatchMetadataField::NumPartitions)
    {
        return 1;
    }
    engine_kv::dispatch::num_partitions_for(
        kv,
        attention.tp_degree,
        cache.sm_count(),
        rows.max(1),
        u32::try_from(reach).expect("reach fits u32"),
        u32::try_from(width).expect("query width fits u32"),
    )
}

/// Sizes one KV `record`'s per-replica records: its schema and the KV layer
/// whose records it mirrors. Keyed by record, not by `kv_cache_configs` group:
/// a scales group owns no record, so the two spaces differ wherever a group is
/// quantized.
struct RecordSizer<'a> {
    record: &'a BlockKvRecord,
    /// The cache the executor stages over. Every count this sizer derives is
    /// the one the KV layer stages at the record's group ([`kv_partitions`]),
    /// so a block record and a scheduled step's record of the same shape
    /// cannot disagree about a fan-out.
    cache: &'a UnifiedKvCache,
    /// The count the batch's dispatch record for the record's own config group
    /// carries, for a TP step ([`BlockKvRecord::group`]).
    scheduler_np: i64,
    /// `true` at TP, where that record is already the batch's.
    use_scheduler: bool,
}

impl RecordSizer<'_> {
    /// The group's partition count over `rows` rows seeing `reach` keys at
    /// `width` query rows. A self-sizing kernel reads the record's count only as
    /// the split to launch, so 1 is correct at every shape, and an unread
    /// record's count is 1 because no kernel reads it at all.
    fn partitions(&self, rows: usize, reach: usize, width: usize) -> i64 {
        if self.record.self_sized() || self.record.unread() {
            return 1;
        }
        if self.use_scheduler {
            return self.scheduler_np;
        }
        self.sized(rows, reach, width)
    }

    /// [`Self::partitions`] without the scheduler's whole-batch count: the
    /// fan-out the KV layer stages for `rows` rows of `width` queries that
    /// reach `reach` keys ([`kv_partitions`]). A TP-only batch's record is the
    /// scheduler's, but a decode view inside that record is not, so it sizes
    /// here.
    fn sized(&self, rows: usize, reach: usize, width: usize) -> i64 {
        let np = kv_partitions(self.cache, self.record.group, rows, reach, width);
        i64::try_from(np).expect("partition count fits i64")
    }

    /// One replica's record over `geometry`'s rows, with the draft record
    /// packed at the block's width. `spread` is a padded step's shared count
    /// and reach ([`Self::padded_spread`]), which a non-empty replica stages in
    /// place of its own. Both records are laid out over the record's own
    /// schema, so the graph's declared width and field order are the ones
    /// staged.
    fn replica(
        &self,
        geometry: ReplicaGeometry,
        block: i64,
        spread: Option<(i64, u32)>,
    ) -> ReplicaRecord {
        let ReplicaGeometry {
            rows,
            target_width,
            reach,
            decode,
            mixed_step_split,
        } = geometry;
        let (np, reach) = match spread {
            Some(shared) if !rows.is_empty() => shared,
            _ => (
                self.partitions(
                    rows.len(),
                    usize::try_from(reach).expect("reach fits usize"),
                    target_width,
                ),
                reach,
            ),
        };
        let local_b = i64::try_from(rows.len()).expect("local batch fits i64");
        let width = i64::try_from(target_width).expect("target width fits i64");
        let values = DispatchValues {
            batch: local_b,
            width,
            partitions: np,
            reach: i64::from(reach),
            decode,
        };
        let dispatch = self.record.dispatch_record(values);
        // A draft forward never splits: its record carries the target's
        // bounds at the block's query width and a zero decode view.
        let draft_dispatch = self.record.dispatch_record(DispatchValues {
            width: block,
            decode: [0; 3],
            ..values
        });
        ReplicaRecord {
            rows,
            max_lengths: vec![
                u32::try_from(target_width).expect("target width fits u32"),
                reach,
            ],
            dispatch,
            draft_dispatch,
            mixed_step_split,
        }
    }

    /// The count and reach bound a padded step stages on every replica: the
    /// widest replica's rows at the furthest reach in the batch, sized as one
    /// aligned shape. `None` for a batch carrying no replicas at all.
    ///
    /// A padded *batch* has no empty replica — padding grows each one to the
    /// widest — but the replay key is derived from the real batch, which can
    /// hold one (`order_data_parallel_rows` produces those), so the two readers
    /// apply this spread differently: [`Self::replica`] leaves an empty
    /// replica's own record alone, and
    /// [`BlockSpecStepExecutor::replay_shape`] stamps the shared count into
    /// every replica's key slot.
    fn padded_spread(&self, replicas: &[ReplicaGeometry]) -> Option<(i64, u32)> {
        let widest = replicas.iter().max_by_key(|r| r.rows.len())?;
        // A record that declares no query-width field — `[batch, cache]`,
        // which no block model declares today (MiniMax M3's sparse and indexer
        // groups do, and M3 has no block spec) — has no width to size this
        // count from, so it sizes at 1.
        let widest_width = self
            .record
            .dispatch_index(DispatchMetadataField::QMaxSeqLen)
            .map_or(1, |_| widest.target_width);
        let furthest = replicas.iter().map(|r| r.reach).max().unwrap_or(0);
        let shared = self.partitions(
            widest.rows.len().max(1),
            usize::try_from(furthest).expect("reach fits usize"),
            widest_width,
        );
        Some((shared, furthest))
    }
}

/// One replica's shape for one record, before it is laid out: its rows, its
/// widest query window, the keys it reaches, and its mixed-step split.
struct ReplicaGeometry {
    rows: Range<usize>,
    target_width: usize,
    reach: u32,
    /// The mixed-step split's decode view, zeros when the step does not split.
    decode: [i64; 3],
    mixed_step_split: Option<MixedStepSplitRecord>,
}

/// The `[rows, max query width, split count]` a replica's mixed-step split
/// routes to the decode kernels, zeros when its record does not split: the
/// view's rows and its widest query window, read through
/// [`engine_core::mixed_step_split::decode_view_rows`] (the rule MAX's
/// `_mixed_step_decode_view` mirrors), then the split-K count `partitions`
/// derives for a launch over them.
///
/// Not [`engine_core::mixed_step_split::decode_view_triple`]: that one returns
/// the view's `(rows, width, max reach)` for callers with their own row types,
/// and the record stages the count its kernels launch instead of the reach the
/// count is sized from. `partitions` sizes it from the record's own curve over
/// the view's shape rather than the scheduler's whole-batch count, which is
/// right for the batch and not for a view inside it.
fn replica_decode_view(
    batch: &ReadyBatch,
    rows: &Range<usize>,
    inputs: &BlockStepInputs<'_>,
    next_draft_width: usize,
    split: &MixedStepSplitRecord,
    partitions: &impl Fn(usize, usize, usize) -> i64,
) -> [i64; 3] {
    let Some(view) = engine_core::mixed_step_split::decode_view_rows(split, rows.len()) else {
        return [0; 3];
    };
    let view = rows.start + view.start..rows.start + view.end;
    let width = |row: usize| batch.sequences[row].active_tokens.len() + inputs.draft_width;
    let max_width = view.clone().map(width).max().unwrap_or(0);
    let reach = view
        .clone()
        .map(|row| row_reach(batch, row, inputs.draft_width))
        .max()
        .unwrap_or(0)
        + next_draft_width
        + usize::try_from(inputs.reach_margin).expect("reach margin fits usize");
    [
        i64::try_from(view.len()).expect("view rows fit i64"),
        i64::try_from(max_width).expect("view width fits i64"),
        partitions(view.len(), reach, max_width),
    ]
}

/// How far one row's KV writes reach: its cache, its active window and the
/// drafts a step writes past them — the per-row sum
/// [`spec_absolute_max_cache_len_over`] takes the maximum of over a replica.
fn row_reach(batch: &ReadyBatch, row: usize, draft_width: usize) -> usize {
    usize::try_from(batch.kv_inputs.class0().cache_lengths[row]).expect("cache length fits usize")
        + batch.sequences[row].active_tokens.len()
        + draft_width
}

/// One replica's slice of a KV group's step metadata: its rows, and the
/// bounds and both dispatch records staged over just them. A TP-only batch
/// has one record, over the whole batch.
struct ReplicaRecord {
    /// The replica's rows, global batch indices.
    rows: Range<usize>,
    /// `[max_prompt_length, max_cache_length]` over the replica's rows.
    max_lengths: Vec<u32>,
    /// The replica's rows over the record's field list: the split-K schema's
    /// `[batch, target_width, num_partitions, max_cache_length]`, or MLA's
    /// `[batch, target_width, num_partitions]` followed by the mixed-step
    /// decode view where the export declares one — whatever the group's schema
    /// holds, in its order.
    dispatch: Vec<i64>,
    /// The dispatch record packed at the drafter's block width.
    draft_dispatch: Vec<i64>,
    /// The replica's mixed-step split record, when the export declares it.
    mixed_step_split: Option<MixedStepSplitRecord>,
}

/// Capture keys this adapter mints, distinct from other adapters' ordinals:
/// the graph keys a captured map was recorded with, not a packed shape.
const BLOCK_CAPTURE_KEY_TAG: u64 = 0x626c_6f63_0000_0000;

/// The env var that overrides replica padding for this adapter.
const PAD_REPLICAS_ENV: &str = "MACH_BLOCK_SPEC_PAD_REPLICAS";

/// Retired eager steps' bitmask pads kept for reuse: one per launch parity.
const SPARE_BITMASK_PADS: usize = 2;

/// Abandons the gated masks of a step whose bitmask is pageable: its copy
/// holds the graph's launch until the gate opens, and under gated masks the
/// gate waits on the engine loop that is launching, so the step would stall
/// for `GRAMMAR_MASK_GATE_TIMEOUT` and lose its masks anyway.
fn drop_pageable_mask_gate(late: Option<Arc<GrammarMaskGate>>) {
    let Some(late) = late else {
        return;
    };
    late.abandon();
    if !PAGEABLE_BITMASK_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            "block spec grammar bitmask is pageable because its pinned host allocation \
             failed; steps on it drop their gated grammar masks and the scheduler discards \
             their grammar rows"
        );
    }
}

static PAGEABLE_BITMASK_WARNED: AtomicBool = AtomicBool::new(false);

/// What a captured block graph bakes in, and so what keys it: the rows every
/// attention replica holds, each KV record's split-K partition count per
/// replica — as [`BlockSpecStepExecutor::replica_records`] stages them, sized
/// from each replica's own rows and reach or, on a padded step, uniformly
/// from the widest replica and the furthest reach — and the drafts verified
/// per row. A TP-only batch is one replica over the whole batch, its
/// partitions the scheduler's per-config-group records, so the shape carries
/// what the MTP adapters' packed key does.
///
/// The key carries no decode view (`DecodeBatchSize`/`DecodeQMaxSeqLen`/
/// `DecodeNumPartitions`) on purpose, and only because of one invariant: a
/// capture is minted from a pure-decode stand-in and replayed only where
/// [`ReadyBatch::is_width_one_decode`] holds ([`BlockSpecStepExecutor::replay_index`]),
/// and a width-one decode batch's mixed-step split record is all zeros, so
/// every replayed step stages an empty view and the graph it replays was baked
/// without one. MAX's `MLAAttnKey` keys on those fields because its graph
/// serves the mixed route; this adapter runs a split step eager instead, so
/// the fields would key nothing. [`stages_no_decode_view`] is what both ends
/// assert.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BlockCaptureShape {
    /// Rows per attention replica; replicas past the served degree stay 0.
    rows: [usize; MAX_REPLICAS],
    /// Drafts verified per row: 0 for a context forward.
    k: usize,
    /// One per KV group, in the batch's group order: that group's split-K
    /// partitions per replica.
    partitions: SmallVec<[[usize; MAX_REPLICAS]; 2]>,
    /// Without [`BlockGraphShape::fa4_d128_groups`] the key needs no FA4 splits.
    /// A missing split prevents capture.
    fa4_splits: Option<SmallVec<[usize; 3]>>,
}

/// A KV group's `(sliding_window, kv_heads_per_device, gqa_group)`, which with
/// the batch and the bound fix the split FA4 picks for it.
type Fa4D64Group = (Option<usize>, usize, usize);

/// A captured block graph's unit key for the capture manager, or a step's
/// need: the shape it bakes and the drafter group's `max_cache_length` it
/// was built with, or the step reaches. A capture covers a step of its own
/// shape that reaches no further than its build; a step reaching past it
/// runs eager.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BlockUnitKey {
    shape: BlockCaptureShape,
    reach: u32,
}

impl UnitKey for BlockUnitKey {
    fn covers(&self, need: &Self) -> bool {
        self.shape == need.shape && need.reach <= self.reach
    }
}

/// A captured fused-graph step's own state: the map whose buffers the graph
/// reads, and the output map its replays write. Its graph key is a minted
/// ordinal, since the keyed shape is too wide to pack.
struct CapturedBlockSpec {
    map: BlockInputMap,
    output_map: TensorMapHandle,
}

/// A retained block capture.
type BlockCapture = Unit<BlockUnitKey, CapturedBlockSpec>;

/// What one step feeds the graph: `draft_width` drafts per row (K on decode,
/// 0 on prefill).
struct BlockStepInputs<'a> {
    batch_size: usize,
    draft_width: usize,
    /// The logits the step requests, from the shared step rule.
    logits_slots: usize,
    draft_tokens: &'a SmallVec<[SmallVec<[i64; 4]>; 32]>,
    sampling: &'a SpecSamplingParams,
    /// Added to every group's `max_cache_length` and dispatch bound. An
    /// overlap step fed by the step in flight reaches up to `K + 1` positions
    /// past the host's cache lengths, which that step has not committed.
    reach_margin: u32,
    /// Whether every replica holds the same rows — a padded step's — so its
    /// split-K is sized uniformly from the widest replica and the furthest
    /// reach rather than per replica. Never set on a step that did not pad.
    padded_replicas: bool,
}

/// One launched overlap step, held until its retire.
struct BlockInFlight {
    /// Recorded after the step's readback is enqueued, so waiting on it waits
    /// for this step and not for whatever was submitted after it.
    event: DeviceEventToken,
    /// This launch's ordinal.
    serial: u64,
    /// The ordinal of the step whose outputs the feed scattered into this
    /// step's inputs.
    fed_from: Option<u64>,
    /// The replayed capture's key; `None` on the eager arm.
    key: Option<u64>,
    /// Whether a captured graph served this step, as the launch answered.
    replayed: bool,
    outputs: SpecPrevOutputs,
    readback: SpecCapturedReadback,
    inputs: SpecStepInputs,
    /// Each real row's row in the launched step, and the launched step's row
    /// count: the next step's feed maps through both when either step
    /// padded, and the retire reads the launched rows back to the real ones.
    rows: Vec<usize>,
    launched_rows: usize,
    prev_to_curr: Vec<i64>,
    _feed_map: Option<TensorMapHandle>,
    _tensors: Vec<TensorHandle>,
    /// The feed's CPU replica bounds, which its scalar slot borrows for the
    /// step's life.
    _splits: Vec<i64>,
    /// The eager arm's map: the forward may read its host scalars, and a gate
    /// worker write its bitmask, until the step completes.
    eager_inputs: Option<BlockInputMap>,
}

impl crate::spec_runtime::SpecPredecessor for BlockInFlight {
    fn view(&self) -> crate::spec_runtime::PredecessorView<'_> {
        crate::spec_runtime::PredecessorView {
            num_accepted: &self.outputs.num_accepted,
            next_tokens: &self.outputs.next_tokens,
            next_draft: &self.outputs.next_draft,
            rows: Some(&self.rows),
            launched_rows: self.launched_rows,
            capture_key: self.key,
        }
    }
}

/// The block adapter. Field order is drop order: the model before the
/// compiled program it references, and both before the weight storage the
/// model reads host-origin constants from at execute time.
pub struct BlockSpecStepExecutor {
    model_handle: Option<ModelHandle>,
    compiled_handle: Option<CompiledModelHandle>,
    n_devices: usize,
    /// The export's inputs ([`Self::configure`]).
    shape: BlockGraphShape,
    /// The drafter's trained block, 8 for Laguna S-2.1.
    block: usize,
    /// The drafter group's KV heads per device, which with the batch size
    /// sets its attention's grid.
    drafter_kv_heads: usize,
    /// The deployment's batch limit, which no DP replica may exceed its
    /// share of ([`Self::validate_batch`]).
    max_batch_size: usize,
    /// One EP counter buffer's bytes, which a spec-only boot's EP handshake
    /// sizes its counters from ([`Self::ep_counter_bytes`]).
    ep_counter_bytes: Option<u64>,
    /// The EP handshake's buffers, wired by every map of an export with the
    /// EP tail ([`Self::configure_ep`]). `None` until then.
    ep: Option<BlockEpTail>,
    captured: SpecCaptureManager<BlockUnitKey, CapturedBlockSpec>,
    signal_buffers: SmallVec<[TensorHandle; 2]>,
    signal_buffer_bytes: i64,
    /// Shared with the gate workers' bitmask fills.
    sampleable: Arc<SampleableMask>,
    /// `CompletionFlag` object pointer, as `usize` to stay `Send`.
    completion_flag: Option<usize>,
    /// Page-locked bitmask pads retired eager steps returned, for the next
    /// eager step that takes gated masks ([`Self::take_bitmask_pad`]).
    spare_bitmask_pads: Vec<HostPadToken>,
    /// The target's and drafter's mmaps, and the adaptation's owned bytes,
    /// which the model reads for its life.
    weight_loaders: Vec<WeightLoader>,
    owned_weights: Vec<Vec<u8>>,
    /// The unified KV cache, when the executor was built over it
    /// ([`RuntimeSpecStepExecutor::set_unified_kv`]).
    unified: Option<UnifiedKv>,
    /// Whether captures stage from page-locked memory
    /// ([`Self::pin_captured_inputs`]).
    pin_captures: bool,
    /// Whether captures are built wide enough for a fed step
    /// ([`Self::capture_for_fed_steps`]).
    fed_captures: bool,
    /// K, the drafts every step proposes whatever width it verifies
    /// ([`Self::set_proposal_width`]); 0 until set, when a step proposes the
    /// width it verifies.
    proposal_width: usize,
    /// Whether captured steps pad replicas to equal rows
    /// ([`Self::configure`], [`Self::padded`]).
    padding: ReplicaPadding,
    /// Two output pads, alternating per launch: `launch(N+1)` enqueues its
    /// readback before `retire(N)` reads N's.
    readbacks: [SpecReadback; 2],
    /// Where a synchronously replayed step's outputs land, and the event its
    /// copies fire at ([`parse_replayed_outputs`]).
    sync_readback: SpecSyncReadback,
    /// Overlap launches so far; its parity picks the readback pad.
    launches: u64,
    readback_fallback_warned: bool,
    /// The last retired step's ordinal and outputs. Its drafts are the ones
    /// the next fed step verified.
    previous: Option<(u64, SpecStepOutputs)>,
}

/// The EP tail an export wires into every map: the handshake's counter
/// views and pointer tables, owned by the adapter so every map — a capture's
/// included — borrows them for its life.
struct BlockEpTail {
    /// One int32 view per atomic counter, group-major
    /// (`EP_NUM_GROUPS * n_devices`).
    counters: Vec<TensorHandle>,
    /// The symmetric-heap pointer tables in forward-slot order.
    pointers: Vec<Box<[u64]>>,
}

impl BlockSpecStepExecutor {
    /// Create a scaffold with no backend wired; every runtime path reports
    /// [`SpecStepError::BackendUnavailable`] until `set_handles` is called.
    #[must_use]
    pub fn new_unavailable() -> Self {
        Self {
            model_handle: None,
            compiled_handle: None,
            n_devices: 1,
            shape: BlockGraphShape {
                model: &LAGUNA_BLOCK_SPEC,
                n_devices: 1,
                data_parallel_degree: 1,
                expert_parallel: false,
                kv_dtypes: SmallVec::new(),
                kv_heads: SmallVec::new(),
                kv_records: SmallVec::new(),
                state_dtypes: None,
                kv_mixed_step_split: MixedStepSplitInputs::Absent,
                fa4_d128_groups: None,
            },
            block: 0,
            drafter_kv_heads: 1,
            max_batch_size: 0,
            ep_counter_bytes: None,
            ep: None,
            // Captures happen only at warmup and are never evicted.
            captured: SpecCaptureManager::new(LegacyPolicy::new(usize::MAX)),
            signal_buffers: SmallVec::new(),
            signal_buffer_bytes: SPEC_SIGNAL_BYTES,
            sampleable: Arc::new(SampleableMask::new(0, 0)),
            completion_flag: None,
            spare_bitmask_pads: Vec::new(),
            weight_loaders: Vec::new(),
            owned_weights: Vec::new(),
            unified: None,
            pin_captures: false,
            fed_captures: false,
            proposal_width: 0,
            padding: ReplicaPadding::Off,
            readbacks: [SpecReadback::new(), SpecReadback::new()],
            sync_readback: SpecSyncReadback::new(),
            launches: 0,
            readback_fallback_warned: false,
            previous: None,
        }
    }

    /// Stage captured maps from page-locked memory, for an engine that
    /// overlaps. A synchronous step waits for its outputs anyway, so it keeps
    /// the heap buffers.
    pub(crate) fn pin_captured_inputs(&mut self, pinned: bool) {
        self.pin_captures = pinned;
    }

    /// Build captured graphs wide enough for a step fed by the step in
    /// flight, for an engine that overlaps. A synchronous step reaches only
    /// as far as the host's lengths, so its graphs are built at those.
    pub(crate) fn capture_for_fed_steps(&mut self, fed: bool) {
        self.fed_captures = fed;
    }

    /// Sets K, the drafts every step proposes, which a step verifying fewer
    /// (`--num-speculative-tokens-per-batch-size`) still reads back in full.
    pub(crate) fn set_proposal_width(&mut self, k: usize) {
        self.proposal_width = k;
    }

    /// The drafts a step verifying `k` proposes for the next step.
    /// The reach a capture builds past its lengths: a fed step's margin when
    /// the engine overlaps, none otherwise.
    fn capture_reach_margin(&self, k: usize) -> u32 {
        if self.fed_captures {
            fed_reach_margin(self.next_k(k))
        } else {
            0
        }
    }

    fn next_k(&self, k: usize) -> usize {
        if self.proposal_width == 0 {
            k
        } else {
            self.proposal_width
        }
    }

    /// The drafter's trained block, which sets the drafter group's reach, its
    /// KV heads per device, the signal-buffer size the MEF declares, and the
    /// export's inputs — plus the batch limit the DP replicas split and the
    /// EP counter size the handshake reads. The export's replica count also
    /// settles replica padding: on by default above two replicas, overridable
    /// through `MACH_BLOCK_SPEC_PAD_REPLICAS`.
    pub(crate) fn configure(
        &mut self,
        block: usize,
        drafter_kv_heads: usize,
        signal_buffer_bytes: i64,
        shape: BlockGraphShape,
        max_batch_size: usize,
        ep_counter_bytes: Option<u64>,
    ) {
        assert_eq!(shape.n_devices, self.n_devices, "the export's device count");
        let dp = shape.data_parallel_degree.max(1);
        let pads = dp_spec::pad_replicas_from_env(dp, PAD_REPLICAS_ENV);
        self.padding = if pads {
            ReplicaPadding::Unreserved
        } else {
            ReplicaPadding::Off
        };
        self.shape = shape;
        self.block = block;
        self.drafter_kv_heads = drafter_kv_heads.max(1);
        self.max_batch_size = max_batch_size;
        self.ep_counter_bytes = ep_counter_bytes;
        self.signal_buffer_bytes = signal_buffer_bytes;
    }

    /// The batch invariants the staging leans on, the MiniMax-M3.1 `DSpark`
    /// adapter's own: the cache lengths and row offsets cover exactly the
    /// batch's rows — the per-replica slicing and the row-offsets copy both
    /// index them by row — and a DP export splits the global batch by
    /// `data_parallel_splits`, which must carry one bound per replica edge,
    /// start at 0, end at the batch, stay monotonic, and give no replica
    /// more than its share of the batch limit. A TP-only batch declares no
    /// splits and needs none of those.
    fn validate_batch(&self, batch: &ReadyBatch) -> Result<(), SpecStepError> {
        let b = batch.batch_size();
        if batch.kv_inputs.class0().cache_lengths.len() != b || batch.row_offsets.len() != b + 1 {
            tracing::error!(
                "block spec step refused: cache lengths or row offsets disagree with the batch"
            );
            return Err(SpecStepError::BackendUnavailable);
        }
        let dp = self.shape.data_parallel_degree;
        if dp <= 1 {
            return Ok(());
        }
        if !dp_spec::replica_row_bounds_valid(
            &batch.data_parallel_splits,
            b,
            dp,
            self.max_batch_size,
        ) {
            tracing::error!("block spec step refused: invalid data-parallel row bounds");
            return Err(SpecStepError::BackendUnavailable);
        }
        Ok(())
    }

    /// FA4 chooses its split from the staged cache bound for each group.
    /// Replay requires the same split as capture.
    fn fa4_splits_at(
        &self,
        batch_size: usize,
        draft_width: usize,
        sm_count: usize,
        bound: impl Fn(usize) -> usize,
    ) -> Option<SmallVec<[usize; 3]>> {
        let Some(groups) = &self.shape.fa4_d128_groups else {
            return Some(SmallVec::new());
        };
        groups
            .iter()
            .enumerate()
            .map(|(group, &(window, kv_heads, gqa))| {
                // The drafter attends at its block's width, the target at the
                // verify's.
                let width = if group_reach(group, groups.len(), self.block) > 0 {
                    self.block
                } else {
                    draft_width + 1
                };
                engine_kv::dispatch::ws_g_d128_partitions(
                    width,
                    gqa,
                    bound(group),
                    window,
                    batch_size,
                    kv_heads,
                    sm_count,
                )
            })
            .collect()
    }

    /// [`Self::fa4_splits_at`] for a step whose longest row verifies up to
    /// `verified` keys: each group's record stages `verified` plus the group's
    /// [`group_reach`], the bound [`Self::replica_records`] stages for it. Warmup
    /// plans its bands with this before any batch exists.
    pub(crate) fn fa4_splits(
        &self,
        batch_size: usize,
        draft_width: usize,
        verified: usize,
        sm_count: usize,
    ) -> Option<SmallVec<[usize; 3]>> {
        let groups = self.shape.fa4_d128_groups.as_ref().map_or(0, SmallVec::len);
        self.fa4_splits_at(batch_size, draft_width, sm_count, |group| {
            verified + group_reach(group, groups, self.block)
        })
    }

    /// Whether a decode batch may replay a captured graph: its WIDEST
    /// replica's rows stay within the per-replica capture limit. A drafter
    /// whose split-K count does not depend on the cache length has no
    /// wave-based limit; any other must keep its grid below one full wave.
    ///
    /// Every host-side choice the SM100 kernels make in this graph is fixed by
    /// the per-replica rows, except one: the drafter's block attention (d128,
    /// the 1,024-key non-causal window, 8 query rows) sizes its split-K count
    /// from the cache length once its grid, one query tile per KV head and
    /// row, fills every SM (`_bucket_ws` in
    /// `max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo`). Below
    /// that the count is 2 at every length, and the target's verify takes no
    /// length-dependent split at all — so at TP the key needs nothing past the
    /// rows, while at DP the key does carry that split-K axis and warmup buys
    /// its runs ([`block_dp_boot_targets`]). A replica at or above the limit
    /// would replay a stale split, so the step runs eager. A padded batch's
    /// widest replica is the real batch's, so either keys the same verdict.
    ///
    /// That grid is an MHA drafter's. An MLA drafter's block attention
    /// launches one CTA per (row, head group, partition) over a replicated
    /// latent and never multiplies by KV heads — at 3 query rows, a 2,048-token
    /// window and a self-sized count, nothing in its launch moves with the
    /// cache length or the batch, so the whole range the engine sizes is
    /// capturable and the limit is the batch bound itself. Both halves are
    /// required: an MLA record on a host-picked partition policy (a latent
    /// drafter that keeps [`PartitionPolicy::Legacy`]) bakes the split into
    /// the graph, so its grid moves with the same host choice an MHA one's
    /// does and it takes that branch.
    ///
    /// A causal sliding-window drafter whose window sits under the first
    /// split-K rung (Laguna's 512 keys at d128) has no limit: the window mask
    /// turns off the kernel's oversubscription and caps the keys it sizes the
    /// split from, so the count follows the rows at every length.
    fn capturable_batch(&self, batch: &ReadyBatch, sm_count: usize) -> bool {
        let widest = batch.widest_replica_row_count();
        widest <= self.capture_batch_limit(sm_count)
    }

    /// The largest per-replica row count whose drafter grid stays below a
    /// full wave; the batch bound for an MLA drafter, whose grid does not
    /// scale with KV heads, and `usize::MAX` for a drafter whose split-K
    /// count does not depend on the cache length (see
    /// [`Self::capturable_batch`]).
    fn capture_batch_limit(&self, sm_count: usize) -> usize {
        if self.shape.model.drafter_split_from_rows {
            return usize::MAX;
        }
        let record = self.shape.kv_records.last();
        match record {
            Some(record) if record.mla() && record.self_sized() => self.max_batch_size.max(1),
            _ => sm_count.saturating_sub(1) / self.drafter_kv_heads,
        }
    }

    /// The drafter group's `max_cache_length` for this step: the reach a
    /// graph is built with, and that a replay may not exceed.
    fn reach(&self, batch: &ReadyBatch, draft_width: usize) -> u32 {
        spec_absolute_max_cache_len(batch, draft_width, self.block)
    }

    /// `batch` with every replica grown to equal rows, when padding is on and
    /// the batch is a width-one decode the captured path serves. The padded
    /// batch is what a capture builds its map from and a replay refreshes, so
    /// the key space holds one row count instead of one per replica mix.
    fn padded(
        &self,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
    ) -> Option<dp_spec::ReplicaPadded> {
        if !self.pads_batch(batch) {
            return None;
        }
        let ReplicaPadding::On(scratch) = &self.padding else {
            return None; // `pads_batch` is false for every other arm.
        };
        Some(dp_spec::pad_replicas(
            batch,
            inputs,
            scratch,
            self.unified.as_ref(),
        ))
    }

    /// Whether [`Self::padded`] would pad `batch`: padding armed, and a
    /// width-one decode whose splits carry one bound per replica edge. The
    /// replay path derives a padded step's key from the real batch and pays
    /// for the padded batch itself only once a capture answers that key, so
    /// both must agree on when padding applies.
    fn pads_batch(&self, batch: &ReadyBatch) -> bool {
        match &self.padding {
            ReplicaPadding::On(scratch) => {
                batch.data_parallel_splits.len() == scratch.len() + 1 && batch.is_width_one_decode()
            }
            ReplicaPadding::Off | ReplicaPadding::Unreserved => false,
        }
    }

    /// The shape this serving step keys, and whether a capture for that
    /// shape replays over a padded batch. A padded step's rows are the
    /// widest replica's count on every replica, and its split-K is uniform
    /// from those rows at the batch's furthest reach — both of which the
    /// real batch already carries — so the key is derived here without
    /// building the padded batch, and [`Self::padded`] runs only once a
    /// capture is found for it.
    ///
    /// The padded counts come from the same sizer a padded step's own records
    /// are staged with ([`RecordSizer::padded_spread`]), so the key and the
    /// graph's records cannot disagree about a count. Unlike a padded batch —
    /// whose replicas all hold rows — the real batch may hold an empty replica,
    /// and the padded step grows it to the widest like any other, so its key
    /// slot takes the shared count too.
    fn replay_shape(
        &self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        cache: &UnifiedKvCache,
    ) -> (BlockCaptureShape, bool) {
        if !self.pads_batch(batch) {
            return (self.capture_shape(inputs, batch, cache), false);
        }
        let dp = self.shape.data_parallel_degree.max(1);
        let splits = replica_splits(batch, dp);
        let widest = splits
            .windows(2)
            .map(|bounds| bounds[1] - bounds[0])
            .max()
            .unwrap_or(0)
            .max(1);
        let mut rows = [0; MAX_REPLICAS];
        for row in &mut rows[..dp] {
            *row = widest;
        }
        let partitions = (0..self.shape.kv_records.len())
            .map(|record| {
                let shared = self.padded_partitions(inputs, batch, cache, record);
                let mut counts = [0; MAX_REPLICAS];
                for count in &mut counts[..dp] {
                    *count = shared;
                }
                counts
            })
            .collect();
        (
            BlockCaptureShape {
                rows,
                k: inputs.draft_width,
                partitions,
                // A padded step runs under DP, where no FA4 split is read
                // off the records ([`Self::staged_fa4_splits`]).
                fa4_splits: self.staged_fa4_splits(inputs, &[], cache.sm_count()),
            },
            true,
        )
    }

    /// The count a padded step stages on `record`'s every replica, derived from
    /// the real batch's records: padding grows each replica to the widest one's
    /// rows and caches nothing, so every replica ends up with the widest's
    /// count at the batch's furthest reach.
    fn padded_partitions(
        &self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        cache: &UnifiedKvCache,
        record: usize,
    ) -> usize {
        let (sizer, replicas) = self.replica_geometry(inputs, batch, cache, record);
        let (shared, _) = sizer
            .padded_spread(&replicas)
            .expect("a batch has at least one replica");
        usize::try_from(shared).expect("np fits usize")
    }

    /// The shape `batch` verifying `inputs.draft_width` drafts keys: the
    /// replicas' rows and each record's per-replica split-K counts exactly as
    /// [`Self::replica_records`] stages them, plus the draft width. `batch`
    /// is the padded step's where one padded.
    fn capture_shape(
        &self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        cache: &UnifiedKvCache,
    ) -> BlockCaptureShape {
        let dp = self.shape.data_parallel_degree.max(1);
        let splits = replica_splits(batch, dp);
        let mut rows = [0; MAX_REPLICAS];
        for (replica, bounds) in splits.windows(2).enumerate() {
            rows[replica] = bounds[1] - bounds[0];
        }
        let records: Vec<Vec<ReplicaRecord>> = (0..self.shape.kv_records.len())
            .map(|record| self.replica_records(inputs, batch, cache, record))
            .collect();
        let partitions = records
            .iter()
            .zip(&self.shape.kv_records)
            .map(|(staged, record)| {
                let np_at = record.dispatch_index(DispatchMetadataField::NumPartitions);
                let mut counts = [0; MAX_REPLICAS];
                for (replica, staged) in staged.iter().enumerate() {
                    counts[replica] = np_at.map_or(1, |at| {
                        usize::try_from(staged.dispatch[at]).expect("np fits usize")
                    });
                }
                counts
            })
            .collect();
        BlockCaptureShape {
            rows,
            k: inputs.draft_width,
            partitions,
            fa4_splits: self.staged_fa4_splits(inputs, &records, cache.sm_count()),
        }
    }

    /// A single replica stages the cache bounds for the whole batch.
    /// Per-replica splits under DP cannot use that bound.
    fn staged_fa4_splits(
        &self,
        inputs: &BlockStepInputs<'_>,
        records: &[Vec<ReplicaRecord>],
        sm_count: usize,
    ) -> Option<SmallVec<[usize; 3]>> {
        if self.shape.fa4_d128_groups.is_none() {
            return Some(SmallVec::new());
        }
        if self.shape.data_parallel_degree > 1 {
            return None;
        }
        assert!(
            !records.is_empty(),
            "a TP step's FA4 split reads its records"
        );
        // The one replica's record of the KV record that owns `group`.
        let staged = |group: usize| {
            let record = self
                .shape
                .kv_records
                .iter()
                .position(|record| record.group == group)
                .expect("every FA4 group owns a record");
            &records[record][0]
        };
        self.fa4_splits_at(
            staged(0).rows.len(),
            inputs.draft_width,
            sm_count,
            |group| staged(group).max_lengths[1] as usize,
        )
    }

    /// The capture whose shape keys this step, if one was retained: the shape
    /// carries the per-replica rows and partitions the map's buffers were
    /// sized for, so a step that moved them keys a different shape and runs
    /// eager rather than refreshing the wrong rows into the captured tensors.
    ///
    /// The lookup gates on [`ReadyBatch::is_width_one_decode`] because the key
    /// holds no decode view: a mixed step would replay a graph baked without
    /// its decode rows, and its split record is the witness
    /// ([`BlockCaptureShape`]), so the assertion below checks it here.
    fn replay_index(
        &self,
        batch: &ReadyBatch,
        shape: &BlockCaptureShape,
        reach: u32,
    ) -> Option<usize> {
        debug_assert!(
            !batch.is_width_one_decode() || stages_no_decode_view(batch),
            "a replayed step stages no decode view",
        );
        if !batch.is_width_one_decode() {
            return None;
        }
        self.captured.find(&BlockUnitKey {
            shape: shape.clone(),
            reach,
        })
    }

    /// The retained captures, leaving none in `self` until they are put
    /// back: a replay refreshes a capture's map through the adapter. The
    /// stand-in mints from zero, so nothing may capture while they are out;
    /// captures happen only at warmup.
    fn take_captures(&mut self) -> SpecCaptureManager<BlockUnitKey, CapturedBlockSpec> {
        let policy = self.captured.policy();
        std::mem::replace(&mut self.captured, SpecCaptureManager::new(policy))
    }

    /// Keeps the weight memory the model reads alive for its lifetime: the
    /// MEF reads its host-origin pointers at every execute.
    pub(crate) fn retain_weight_storage(
        &mut self,
        loaders: Vec<WeightLoader>,
        owned: Vec<Vec<u8>>,
    ) {
        self.weight_loaders = loaders;
        self.owned_weights = owned;
    }

    fn ensure_runtime_state(&mut self, rt: &mut dyn RuntimeBridge) {
        if self.signal_buffers.is_empty()
            && BlockSlotLayout::new(&self.shape).signal_buffer.is_some()
        {
            for d in 0..self.n_devices {
                let name = per_device_spec_name("_block_spec_signal_buffer", d, self.n_devices);
                self.signal_buffers.push(rt.alloc_signal_buffer_on(
                    &name,
                    self.signal_buffer_bytes,
                    d,
                ));
            }
        }
        if self.completion_flag.is_none() {
            let flag = rt.alloc_completion_flag();
            assert!(
                !flag.is_null(),
                "alloc_completion_flag returned null (grammar-bitmask gate unavailable)"
            );
            // Open the graph's grammar-bitmask wait once. Only gate workers
            // close and reopen it from here on: a host signal at launch could
            // release a step whose worker still owes its write.
            rt.signal_completion_flag(flag, BITMASK_FLAG_VALUE);
            self.completion_flag = Some(flag as usize);
        }
    }

    /// Hands `fill` to a host worker that starts once device 0's stream has
    /// finished the step in flight, with the gate closed until the write
    /// lands. A bridge that cannot run host work hands the fill back as a task
    /// the caller runs itself once that step is done.
    fn defer(&self, rt: &mut dyn RuntimeBridge, fill: BitmaskFill) -> Result<(), HostTask> {
        let flag = self.completion_flag.expect("allocated before a launch");
        BitmaskGate::new(flag).defer(rt, fill)
    }

    /// A page-locked bitmask pad of `len` bytes for an eager overlapped step,
    /// reusing one a retired step returned.
    fn take_bitmask_pad(&mut self, len: usize) -> Option<HostPadToken> {
        let at = self
            .spare_bitmask_pads
            .iter()
            .position(|p| p.len() == len)?;
        Some(self.spare_bitmask_pads.swap_remove(at))
    }

    fn run(
        &mut self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
    ) -> Result<TensorMapHandle, SpecStepError> {
        let mut built = self.eager_inputs(inputs, batch, rt, kv_cache)?;
        let model = self.model_handle.as_ref().expect("checked by eager_inputs");
        let output = rt.execute_model_with(batch.batch_id, model, &mut built.map);
        drop(built);
        Ok(output)
    }

    /// An eager step's inputs, in a map of the step's own.
    fn eager_inputs(
        &mut self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
    ) -> Result<BlockInputMap, SpecStepError> {
        if self.model_handle.is_none() || self.compiled_handle.is_none() || self.block == 0 {
            return Err(SpecStepError::BackendUnavailable);
        }
        self.ensure_runtime_state(rt);
        Ok(self.build_input_map(
            inputs,
            batch,
            rt,
            kv_cache,
            false,
            None,
            DeviceBacking::Fresh,
        ))
    }

    /// One `kv_cache_configs` group's step metadata and its replicas' rows. The
    /// metadata is global — every device uploads its replica's slice of it —
    /// and is built per config group because a scales group's page table is
    /// read through its owner's record.
    fn group_metadata<'b>(
        &self,
        inputs: &BlockStepInputs<'_>,
        batch: &'b ReadyBatch,
        kv_cache: KvSrc<'_>,
        group: usize,
    ) -> (SpecKVMetadata<'b>, SmallVec<[Range<usize>; 8]>) {
        let config_groups = batch.kv_inputs.per_group_dispatch_metadata.len();
        let next_draft_width = group_reach(group, config_groups, self.block);
        let group_inputs = RuntimeSpecInputs {
            batch_size: inputs.batch_size,
            draft_width: inputs.draft_width,
            next_draft_width,
            draft_tokens: inputs.draft_tokens,
            sampling: inputs.sampling,
        };
        let meta = make_spec_kv_metadata(batch, &group_inputs, kv_cache, group);
        let dp = self.shape.data_parallel_degree.max(1);
        let rows = replica_splits(batch, dp)
            .windows(2)
            .map(|bounds| bounds[0]..bounds[1])
            .collect();
        (meta, rows)
    }

    /// One record's per-replica records: each holds the bounds and both
    /// dispatch records over one replica's rows. The draft record is packed
    /// at the block's width, as the MAX harness does; a graph that does not
    /// dispatch on it reads none of it. The capture key is derived from these, so what a graph
    /// bakes and what keys it cannot drift apart.
    ///
    /// `record` indexes [`BlockGraphShape::kv_records`], the graph's KV leaves:
    /// a quantization scales group owns none of its own, so this is not the
    /// `kv_cache_configs` index. A TP-only batch has one record over the whole
    /// batch, its partition count the scheduler's own; at dp > 1 the batch's
    /// per-group record covers replica 0 alone, so every replica's count is
    /// the one the KV layer stages for its own rows and reach
    /// ([`kv_partitions`]). A padded step stages one
    /// aligned shape — the widest replica's rows at the furthest reach in the
    /// batch — on every non-empty replica instead, so a batch padded to equal
    /// replica rows keys one shape per row count rather than one per mix of
    /// replica contexts; a larger bound only leaves a shorter row's later
    /// partitions empty, as it already does within a replica.
    ///
    /// # Panics
    /// At dp > 1, when the batch's splits do not cover it — the entry points
    /// check the invariants first ([`Self::validate_batch`]).
    fn replica_records(
        &self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        cache: &UnifiedKvCache,
        record: usize,
    ) -> Vec<ReplicaRecord> {
        self.replica_records_with(inputs, batch, cache, record, inputs.padded_replicas)
    }

    /// [`Self::replica_records`] with the padding decision injected, so the
    /// replay gate can ask for a padded step's records without building the
    /// padded batch: the real batch's padded spread is the same set of counts
    /// ([`Self::replay_shape`]).
    ///
    /// `record` indexes [`BlockGraphShape::kv_records`] — the graph's KV leaves,
    /// which are one per `kv_cache_configs` group that owns a record — while the
    /// batch's per-group dispatch metadata is keyed by config group, so anything
    /// read from it goes through [`BlockKvRecord::group`].
    fn replica_records_with(
        &self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        cache: &UnifiedKvCache,
        record: usize,
        equalised: bool,
    ) -> Vec<ReplicaRecord> {
        let (sizer, replicas) = self.replica_geometry(inputs, batch, cache, record);
        let spread = if equalised {
            sizer.padded_spread(&replicas)
        } else {
            None
        };
        let block = i64::try_from(self.block).expect("block fits i64");
        replicas
            .into_iter()
            .map(|geometry| sizer.replica(geometry, block, spread))
            .collect()
    }

    /// `record`'s sizer and each replica's shape for it, in replica order.
    ///
    /// # Panics
    /// When the batch's splits do not cover every replica.
    fn replica_geometry<'a>(
        &'a self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        cache: &'a UnifiedKvCache,
        record: usize,
    ) -> (RecordSizer<'a>, Vec<ReplicaGeometry>) {
        let records = self.shape.kv_records.len();
        let dp = self.shape.data_parallel_degree.max(1);
        let splits = replica_splits(batch, dp);
        assert_eq!(splits.len(), dp + 1, "the batch splits into every replica");
        // The drafter's record is the last one, and its rows reach the block
        // past the verified tokens; every other record reaches only them.
        let next_draft_width = group_reach(record, records, self.block);
        let sizer = self.record_sizer(batch, cache, record);
        let replicas = splits
            .windows(2)
            .enumerate()
            .map(|(replica, bounds)| {
                let rows = bounds[0]..bounds[1];
                let target_width = rows
                    .clone()
                    .map(|r| batch.sequences[r].active_tokens.len() + inputs.draft_width)
                    .max()
                    .unwrap_or(1)
                    .max(1);
                // The reach rule the replay gate shares, widened by the
                // positions a fed step's rows have not committed yet.
                let reach = spec_absolute_max_cache_len_over(
                    batch,
                    rows.clone(),
                    inputs.draft_width,
                    next_draft_width,
                )
                .checked_add(inputs.reach_margin)
                .expect("reach fits u32");
                let split = self
                    .shape
                    .kv_mixed_step_split
                    .declared()
                    .then(|| batch.mixed_step_split_record(replica));
                // The mixed-step split's decode view: only an export that
                // declares the record routes rows through it, and only a
                // schema that carries the view's fields stages it. A split-K
                // record, or an MLA one exported before #109987, would pay for
                // the scan and the split sizing here and then drop the values.
                let decode = split
                    .filter(|_| sizer.record.dispatch.decode_view_start().is_some())
                    .map_or([0; 3], |split| {
                        replica_decode_view(
                            batch,
                            &rows,
                            inputs,
                            next_draft_width,
                            &split,
                            &|rows, reach, width| sizer.sized(rows, reach, width),
                        )
                    });
                ReplicaGeometry {
                    rows,
                    target_width,
                    reach,
                    decode,
                    mixed_step_split: split,
                }
            })
            .collect();
        (sizer, replicas)
    }

    /// One record's sizer over `cache`, the cache the step stages over: its
    /// schema and the KV layer its counts come from. Every caller holds the
    /// step's cache, so no record is sized before one is wired.
    /// The single place a record's partition count is derived, so a staged
    /// record, a padded step's count and the capture key cannot disagree about
    /// it.
    ///
    /// `record` indexes [`BlockGraphShape::kv_records`], the same space as
    /// [`Self::replica_records`]; the batch's dispatch metadata is per config
    /// group, so the scheduler's count is read at the record's own group.
    ///
    /// # Panics
    /// A `record` past the shape's records, which no caller can produce: the
    /// sizer and the records are built over the same range.
    fn record_sizer<'a>(
        &'a self,
        batch: &ReadyBatch,
        cache: &'a UnifiedKvCache,
        record: usize,
    ) -> RecordSizer<'a> {
        let kv = &self.shape.kv_records[record];
        RecordSizer {
            record: kv,
            cache,
            // Read by name, like every other reader of a dispatch record: the
            // scheduler stages this group's record over the same schema, so a
            // field the export moves answers here instead of returning another
            // field's value.
            scheduler_np: kv
                .dispatch_index(DispatchMetadataField::NumPartitions)
                .and_then(|at| {
                    batch.kv_inputs.per_group_dispatch_metadata[kv.group]
                        .get(at)
                        .copied()
                })
                .unwrap_or(1)
                .max(1),
            // `true` at TP, where the batch carries one record per config group
            // over the whole batch rather than one per replica, so that
            // record's count is every replica's.
            use_scheduler: self.shape.data_parallel_degree.max(1) <= 1,
        }
    }

    /// Every device input of one step, with its bytes. `metadata` holds each
    /// `kv_cache_configs` group's step metadata and each replica's rows of it —
    /// a replica's devices read just those rows, and a scales group appears here
    /// for its page table alone. `records` holds the records' dispatch records,
    /// which an MLA record stages on the device.
    fn staged_inputs<'a>(
        &self,
        inputs: &BlockStepInputs<'a>,
        batch: &'a ReadyBatch,
        metadata: &'a [(SpecKVMetadata<'a>, SmallVec<[Range<usize>; 8]>)],
        records: &[&'a [ReplicaRecord]],
        kv_cache: KvSrc<'_>,
        layout: &BlockSlotLayout,
    ) -> Vec<Input<'a, BlockInput>> {
        let b = i64::try_from(inputs.batch_size).expect("batch size fits i64");
        let k = i64::try_from(inputs.draft_width).expect("draft width fits i64");
        let drafts: Vec<i64> = inputs.draft_tokens.iter().flatten().copied().collect();
        let p = inputs.sampling;
        let mut staged = vec![
            Input::new(BlockInput::Tokens, &[0], &batch.tokens),
            Input::new(BlockInput::RowOffsets, &[0], &batch.row_offsets),
            Input::copied(BlockInput::DraftTokens, &[0], &drafts).shaped(&[b, k]),
            Input::new(BlockInput::Seed, &[0], &p.per_row_seed),
            Input::new(BlockInput::Temperature, &[0], &p.per_row_temperature),
            Input::new(BlockInput::TopK, &[0], &p.per_row_top_k),
            Input::new(BlockInput::TopP, &[0], &p.per_row_top_p),
        ];
        for (group, (meta, rows)) in metadata.iter().enumerate() {
            let width = meta.lut_width;
            let (record, scales) = layout.record_of_group(group);
            for (replica, rows) in rows.iter().enumerate() {
                let devices: SmallVec<[usize; 8]> = (0..self.n_devices)
                    .filter(|&d| self.shape.replica_of(d) == replica)
                    .collect();
                let table = &meta.lookup_table[rows.start * width..rows.end * width];
                let local = i64::try_from(rows.len()).expect("local batch size fits i64");
                let shaped = &[local, i64::try_from(width).expect("LUT width fits i64")];
                if scales {
                    // A scales group owns no record: only its page table is
                    // read, through its owner's SCALES_LOOKUP slot, shaped like
                    // the owner's own table.
                    staged.push(
                        Input::new(
                            BlockInput::ScalesLookup { record, replica },
                            &devices,
                            table,
                        )
                        .shaped(shaped),
                    );
                    continue;
                }
                staged.push(Input::new(
                    BlockInput::CacheLengths { record, replica },
                    &devices,
                    &meta.cache_lengths[rows.clone()],
                ));
                staged.push(
                    Input::new(BlockInput::LookupTable { record, replica }, &devices, table)
                        .shaped(shaped),
                );
                if layout.kv_record(record).mla() {
                    let replica_record = &records[record][replica];
                    for (draft, dispatch) in [
                        (false, &replica_record.dispatch),
                        (true, &replica_record.draft_dispatch),
                    ] {
                        staged.push(Input::new(
                            BlockInput::Dispatch {
                                record,
                                replica,
                                draft,
                            },
                            &devices,
                            dispatch,
                        ));
                    }
                }
            }
        }
        if layout.state.is_some() {
            let kv = kv_cache.unified();
            let step = batch
                .kv_step(0)
                .expect("an adapter over the unified cache needs the batch's KV step");
            let all: SmallVec<[usize; 8]> = (0..layout.n_devices).collect();
            for role in [RowLeaf::Conv, RowLeaf::State] {
                let table = kv
                    .rows(step, role)
                    .unwrap_or_else(|| panic!("the step has no {role:?} row table"));
                let layers = i64::from(table.layers);
                let shape = [
                    layers,
                    i64::try_from(table.rows.len()).expect("rows fit i64") / layers,
                ];
                staged
                    .push(Input::copied(BlockInput::Rows(role), &all, &table.rows).shaped(&shape));
            }
        }
        staged
    }

    /// `pinned` builds a map for capture under overlap, or for an eager step
    /// that takes gated masks ([`BlockInputMap::staging`]); `spare` is a pad of
    /// the bitmask's size to stage it in rather than allocate one. `backing`
    /// is [`DeviceBacking::Stable`] for a map a capture keeps and restages,
    /// and [`DeviceBacking::Fresh`] for an eager step's.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn build_input_map(
        &self,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
        pinned: bool,
        spare: Option<HostPadToken>,
        backing: DeviceBacking,
    ) -> BlockInputMap {
        let n_devices = self.n_devices;
        let dp = self.shape.data_parallel_degree.max(1);
        let splits = replica_splits(batch, dp);
        let layout = BlockSlotLayout::new(&self.shape);
        let kv_records = layout.kv_group_start.len();
        let config_groups = batch.kv_inputs.per_group_dispatch_metadata.len();
        assert_eq!(
            kv_records + layout.kv_scales_dtypes.iter().flatten().count(),
            config_groups,
            "the export's records plus the scales groups they fold are the batch's KV \
             groups",
        );
        assert_eq!(splits.len(), dp + 1, "the batch splits into every replica");
        let batch_size = inputs.batch_size;
        let batch_i64 = i64::try_from(batch_size).expect("batch size fits i64");
        let slots_i64 = i64::try_from(inputs.logits_slots).expect("logits slots fit i64");
        let mut i64s: Vec<Vec<i64>> = Vec::new();
        let mut u32s: Vec<Vec<u32>> = Vec::new();
        let mut i32s: Vec<Vec<i32>> = Vec::new();
        let mut f32s: Vec<Vec<f32>> = Vec::new();

        // Every CPU buffer a slot borrows is pushed before any slot is wired.
        // Growing an outer vec moves only the inner vecs' headers, never the
        // heap buffers the slots point into.
        i64s.push(vec![slots_i64]);
        let return_n_logits = i64s.len() - 1;
        let page_strides: Vec<usize> = (0..kv_records)
            .map(|record| {
                i64s.push(vec![kv_cache.page_stride(layout.kv_record(record).group)]);
                i64s.len() - 1
            })
            .collect();
        // A quantized record's scale pages page themselves, like the base
        // MEF's `scales_page_stride`.
        let scales_page_strides: Vec<Option<usize>> = (0..kv_records)
            .map(|record| {
                layout.kv_record(record).scales.map(|scales| {
                    i64s.push(vec![kv_cache.page_stride(scales.group)]);
                    i64s.len() - 1
                })
            })
            .collect();
        let data_parallel_splits = layout.data_parallel_splits.map(|slot| {
            i64s.push(
                splits
                    .iter()
                    .map(|&v| i64::try_from(v).expect("row bound fits i64"))
                    .collect(),
            );
            (slot, i64s.len() - 1)
        });
        let host_input_row_offsets = layout.host_input_row_offsets.map(|slot| {
            u32s.push(batch.row_offsets.to_vec());
            (slot, u32s.len() - 1)
        });
        let batch_context_lengths = layout.batch_context_lengths.map(|base| {
            let lengths: SmallVec<[usize; 8]> = (0..n_devices)
                .map(|d| {
                    let replica = self.shape.replica_of(d);
                    let rows = splits[replica]..splits[replica + 1];
                    i32s.push(vec![context_i32(dp_spec::batch_context_length(
                        batch,
                        rows,
                        inputs.draft_width,
                        self.block,
                    ))]);
                    i32s.len() - 1
                })
                .collect();
            (base, lengths)
        });
        // One metadata set per `kv_cache_configs` group: a scales group needs
        // its own, because its owner's record reads the scales group's page
        // table. The records, and every slot they own, are per record.
        let metadata: Vec<(SpecKVMetadata<'_>, SmallVec<[Range<usize>; 8]>)> = (0..config_groups)
            .map(|group| self.group_metadata(inputs, batch, kv_cache, group))
            .collect();
        let mut groups = Vec::with_capacity(kv_records);
        let mut group_records: Vec<Vec<ReplicaRecord>> = Vec::with_capacity(kv_records);
        for record in 0..kv_records {
            let layout_record = layout.kv_record(record);
            let mla = layout_record.mla();
            let records = self.replica_records(inputs, batch, kv_cache.unified().cache(), record);
            let mut replicas = SmallVec::with_capacity(records.len());
            let mut rows: SmallVec<[Range<usize>; 8]> = SmallVec::with_capacity(records.len());
            for replica in &records {
                rows.push(replica.rows.clone());
                u32s.push(replica.max_lengths.clone());
                let max_lengths = u32s.len() - 1;
                let (dispatch, partitions) = if mla {
                    // The host scalar carries one partition count per view,
                    // as the record's schema does.
                    i64s.push(layout_record.partition_scalar(&replica.dispatch).to_vec());
                    let np = i64s.len() - 1;
                    i64s.push(
                        layout_record
                            .partition_scalar(&replica.draft_dispatch)
                            .to_vec(),
                    );
                    (None, Some((np, i64s.len() - 1)))
                } else {
                    i64s.push(replica.dispatch.clone());
                    let dispatch = i64s.len() - 1;
                    i64s.push(replica.draft_dispatch.clone());
                    (Some((dispatch, i64s.len() - 1)), None)
                };
                let mixed_step_split = replica.mixed_step_split.as_ref().map(|split| {
                    u32s.push(split.to_vec());
                    u32s.len() - 1
                });
                replicas.push(BlockReplicaSlots {
                    max_lengths,
                    dispatch,
                    partitions,
                    mixed_step_split,
                });
            }
            groups.push(replicas);
            group_records.push(records);
        }
        i64s.push(vec![inputs.sampling.max_k]);
        let max_k = i64s.len() - 1;
        f32s.push(vec![inputs.sampling.min_top_p]);
        let min_top_p = f32s.len() - 1;
        let num_positions = inputs.draft_width + 1;
        let mut bitmask = self.sampleable.filled_rows(batch_size * num_positions);
        let bitmask_dirty = refresh_pinned_bitmask(
            &mut bitmask,
            masked_positions(batch),
            batch_size,
            num_positions,
            &self.sampleable,
            false,
        );
        let bitmask_pad = if pinned {
            let len = std::mem::size_of_val(bitmask.as_slice());
            spare
                .filter(|pad| pad.len() == len)
                .or_else(|| rt.alloc_host_pad(len, 0))
        } else {
            None
        };
        if let Some(pad) = &bitmask_pad {
            let bytes = as_bytes(&bitmask);
            // SAFETY: the pad holds `bytes.len()` bytes and no copy reads it
            // before the map exists.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), pad.host_ptr(), bytes.len()) };
            bitmask = Vec::new();
        }
        u32s.push(bitmask);
        let pinned_bitmask = u32s.len() - 1;
        let flag = self
            .completion_flag
            .expect("allocated before the map is built");
        i64s.push(vec![
            i64::try_from(flag).expect("flag pointer fits i64"),
            i64::try_from(BITMASK_FLAG_VALUE).expect("flag value fits i64"),
        ]);
        let wait_payload = i64s.len() - 1;
        let step_inputs = self.staged_inputs(
            inputs,
            batch,
            &metadata,
            &group_records.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            kv_cache,
            &layout,
        );
        let mut stager = GraphInputStager::for_inputs(rt, "_block_spec", &step_inputs, backing);
        let _sent = stager.send(rt, &step_inputs);

        let mut map = rt.create_input_map(layout.total_slots);
        stager.wire(rt, &mut map, &step_inputs, |id, d| match id {
            BlockInput::Tokens => layout.tokens,
            BlockInput::RowOffsets => layout.input_row_offsets,
            BlockInput::DraftTokens => layout.draft_tokens,
            BlockInput::Seed => layout.seed,
            BlockInput::Temperature => layout.temperature,
            BlockInput::TopK => layout.top_k,
            BlockInput::TopP => layout.top_p,
            BlockInput::CacheLengths { record, .. } => {
                layout.kv_slot(record, d, kv_field::CACHE_LENGTHS)
            }
            BlockInput::LookupTable { record, .. } => {
                layout.kv_slot(record, d, kv_field::LOOKUP_TABLE)
            }
            BlockInput::ScalesLookup { record, .. } => {
                layout.kv_slot(record, d, kv_field::SCALES_LOOKUP)
            }
            BlockInput::Dispatch { record, draft, .. } => {
                let field = if draft {
                    kv_field::DRAFT_DISPATCH
                } else {
                    kv_field::DISPATCH
                };
                layout.kv_slot(record, d, field)
            }
            BlockInput::Rows(RowLeaf::Conv) => layout.state_slot(d, 1),
            BlockInput::Rows(_) => layout.state_slot(d, 3),
        });
        drop(step_inputs);
        let offsets_len =
            i64::try_from(batch.row_offsets.len()).expect("row offset count fits i64");
        if let Some(signal) = layout.signal_buffer {
            for d in 0..n_devices {
                rt.wire_slot(&mut map, signal + d, &self.signal_buffers[d]);
            }
        }
        let bitmask_shape = [
            batch_i64,
            i64::try_from(num_positions).expect("positions fit i64"),
            i64::try_from(self.sampleable.packed_len()).expect("packed vocab fits i64"),
        ];
        let scratch = rt.alloc_gpu_tensor(
            "_block_spec_device_bitmask_scratch",
            &bitmask_shape,
            Dtype::Int32,
        );
        rt.wire_slot(&mut map, layout.device_bitmask_scratch, &scratch);

        let mut group_slots = SmallVec::with_capacity(kv_records);
        // SAFETY (every `wire_scalar_slot` below): each borrowed buffer lives
        // in the returned `BlockInputMap` until the step's outputs are read.
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                layout.return_n_logits,
                i64s[return_n_logits].as_mut_ptr().cast(),
                &[1],
                Dtype::Int64,
            );
            rt.wire_scalar_slot(
                &mut map,
                layout.max_k,
                i64s[max_k].as_mut_ptr().cast(),
                &[],
                Dtype::Int64,
            );
            rt.wire_scalar_slot(
                &mut map,
                layout.min_top_p,
                f32s[min_top_p].as_mut_ptr().cast(),
                &[],
                Dtype::Float32,
            );
            rt.wire_scalar_slot(
                &mut map,
                layout.pinned_bitmask,
                bitmask_pad.as_ref().map_or_else(
                    || u32s[pinned_bitmask].as_mut_ptr().cast(),
                    HostPadToken::host_ptr,
                ),
                &bitmask_shape,
                Dtype::Int32,
            );
            rt.wire_scalar_slot(
                &mut map,
                layout.bitmask_wait_payload,
                i64s[wait_payload].as_mut_ptr().cast(),
                &[2],
                Dtype::Int64,
            );
            if let Some((slot, idx)) = data_parallel_splits {
                rt.wire_scalar_slot(
                    &mut map,
                    slot,
                    i64s[idx].as_mut_ptr().cast(),
                    &[i64::try_from(dp + 1).expect("replica count fits i64")],
                    Dtype::Int64,
                );
            }
            if let Some((slot, idx)) = host_input_row_offsets {
                rt.wire_scalar_slot(
                    &mut map,
                    slot,
                    u32s[idx].as_mut_ptr().cast(),
                    // The device copy of the same data is shaped
                    // `offsets_len`; the host copy must match it or the
                    // graph over reads the host buffer.
                    &[offsets_len],
                    Dtype::Uint32,
                );
            }
            if let Some((base, lengths)) = &batch_context_lengths {
                for (d, idx) in lengths.iter().enumerate() {
                    rt.wire_scalar_slot(
                        &mut map,
                        base + d,
                        i32s[*idx].as_mut_ptr().cast(),
                        &[1],
                        Dtype::Int32,
                    );
                }
            }
            if let (Some(counters), Some(pointers)) =
                (layout.ep_atomic_counters, layout.ep_pointer_tensors)
            {
                // Boot binds the handshake's buffers into every export whose
                // layout declares the tail, before any map is built; an
                // eager step with the tail unwired would fault far from the
                // cause, so refuse here instead.
                let ep = self
                    .ep
                    .as_ref()
                    .expect("an EP-tail export binds its EP tail before staging");
                for (i, counter) in ep.counters.iter().enumerate() {
                    rt.wire_slot(&mut map, counters + i, counter);
                }
                for (i, table) in ep.pointers.iter().enumerate() {
                    // SAFETY: the adapter owns the tables for its life —
                    // every map's, a capture's included — and each holds one
                    // pointer per device.
                    rt.wire_scalar_slot(
                        &mut map,
                        pointers + i,
                        table.as_ptr() as *mut u8,
                        &[i64::try_from(n_devices).expect("device count fits i64")],
                        Dtype::Uint64,
                    );
                }
            }
            for (record, replicas) in groups.into_iter().enumerate() {
                let layout_record = layout.kv_record(record);
                let slots = BlockGroupSlots { replicas };
                for d in 0..n_devices {
                    let replica = self.shape.replica_of(d);
                    let scalars = &slots.replicas[replica];
                    rt.wire_slot(
                        &mut map,
                        layout.kv_slot(record, d, kv_field::BLOCKS),
                        kv_cache.kv_blocks_tensor_on(layout_record.group, d),
                    );
                    let lengths = u32s[scalars.max_lengths].as_mut_ptr();
                    rt.wire_scalar_slot(
                        &mut map,
                        layout.kv_slot(record, d, kv_field::MAX_PROMPT_LENGTH),
                        lengths.cast(),
                        &[1],
                        Dtype::Uint32,
                    );
                    rt.wire_scalar_slot(
                        &mut map,
                        layout.kv_slot(record, d, kv_field::MAX_CACHE_LENGTH),
                        lengths.add(1).cast(),
                        &[1],
                        Dtype::Uint32,
                    );
                    rt.wire_scalar_slot(
                        &mut map,
                        layout.kv_slot(record, d, kv_field::PAGE_STRIDE),
                        i64s[page_strides[record]].as_mut_ptr().cast(),
                        &[1],
                        Dtype::Int64,
                    );
                    // The scales group's pages and page stride, which its
                    // owner's record reads beside its own; the scales lookup
                    // table is the stager's ([`BlockInput::ScalesLookup`]).
                    if let (Some(scales), Some(stride)) =
                        (layout_record.scales, scales_page_strides[record])
                    {
                        rt.wire_slot(
                            &mut map,
                            layout.kv_slot(record, d, kv_field::SCALES),
                            kv_cache.kv_blocks_tensor_on(scales.group, d),
                        );
                        rt.wire_scalar_slot(
                            &mut map,
                            layout.kv_slot(record, d, kv_field::SCALES_PAGE_STRIDE),
                            i64s[stride].as_mut_ptr().cast(),
                            &[1],
                            Dtype::Int64,
                        );
                    }
                    // A split-K group's records are host scalars the graph
                    // bakes at capture; an MLA group's are the device inputs
                    // the stager sent, and only their partition counts stay
                    // on the host.
                    if let Some((dispatch, draft_dispatch)) = scalars.dispatch {
                        rt.wire_scalar_slot(
                            &mut map,
                            layout.kv_slot(record, d, kv_field::DISPATCH),
                            i64s[dispatch].as_mut_ptr().cast(),
                            &record_shape(&i64s[dispatch]),
                            Dtype::Int64,
                        );
                        rt.wire_scalar_slot(
                            &mut map,
                            layout.kv_slot(record, d, kv_field::DRAFT_DISPATCH),
                            i64s[draft_dispatch].as_mut_ptr().cast(),
                            &record_shape(&i64s[draft_dispatch]),
                            Dtype::Int64,
                        );
                    }
                    if let Some((np, draft_np)) = scalars.partitions {
                        rt.wire_scalar_slot(
                            &mut map,
                            layout.kv_slot(record, d, kv_field::MLA_NUM_PARTITIONS),
                            i64s[np].as_mut_ptr().cast(),
                            &record_shape(&i64s[np]),
                            Dtype::Int64,
                        );
                        rt.wire_scalar_slot(
                            &mut map,
                            layout.kv_slot(record, d, kv_field::DRAFT_MLA_NUM_PARTITIONS),
                            i64s[draft_np].as_mut_ptr().cast(),
                            &record_shape(&i64s[draft_np]),
                            Dtype::Int64,
                        );
                    }
                    if let Some((slot, idx)) = layout
                        .mixed_step_split_slot(record, d)
                        .zip(scalars.mixed_step_split)
                    {
                        rt.wire_scalar_slot(
                            &mut map,
                            slot,
                            u32s[idx].as_mut_ptr().cast(),
                            &MIXED_STEP_SPLIT_SHAPE,
                            Dtype::Uint32,
                        );
                    }
                }
                group_slots.push(slots);
            }
        }
        if layout.state.is_some() {
            Self::wire_state_pools(&layout, rt, kv_cache, &mut map);
        }

        let staging = pinned.then(|| PinnedStaging {
            bitmask: bitmask_pad,
        });
        BlockInputMap {
            map,
            stager,
            replica_of_device: (0..n_devices).map(|d| self.shape.replica_of(d)).collect(),
            _device_bitmask_scratch: scratch,
            i64s,
            u32s,
            i32s,
            f32s,
            slots: BlockMapSlots {
                max_k,
                min_top_p,
                pinned_bitmask,
                groups: group_slots,
                data_parallel_splits: data_parallel_splits.map(|(_, idx)| idx),
                host_input_row_offsets: host_input_row_offsets.map(|(_, idx)| idx),
                batch_context_lengths: batch_context_lengths.map(|(_, lengths)| lengths),
            },
            bitmask_dirty,
            staging,
        }
    }
}

impl BlockSpecStepExecutor {
    /// Wire the live conv and recurrent pools of every device, each a view
    /// over its leaf. The step's row-id tables, built by the manager from each
    /// request's own pages, are the stager's.
    fn wire_state_pools(
        layout: &BlockSlotLayout,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
        map: &mut TensorMapHandle,
    ) {
        let kv = kv_cache.unified();
        // The block graph's state run is the 4-slot pooled form.
        assert!(
            !kv.has(RowLeaf::Tail),
            "the block adapter does not wire a k-pool tail ring",
        );
        for (offset, role) in [(0, RowLeaf::Conv), (2, RowLeaf::State)] {
            for d in 0..layout.n_devices {
                let pool = kv.pool(role, d).expect("a pooled model declares the leaf");
                rt.wire_slot(map, layout.state_slot(d, offset), pool);
            }
        }
    }

    /// Refresh and replay `entry`'s capture for one synchronous step — over
    /// `padded`'s batch when the step padded, its rows mapped back to the
    /// real batch's outputs — reading the step's outputs from the capture's
    /// output map. `next_k` is the drafts the next step proposes.
    #[allow(clippy::too_many_arguments)]
    fn replay_captured(
        &mut self,
        entry: &mut BlockCapture,
        padded: Option<&dp_spec::ReplicaPadded>,
        step: &BlockStepInputs<'_>,
        next_k: usize,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let model = self.model_handle.as_ref().expect("captured with a model");
        if let Some(p) = padded {
            let padded_step = BlockStepInputs {
                batch_size: p.inputs.batch_size,
                draft_width: p.inputs.k,
                logits_slots: p.inputs.logits_slots(),
                draft_tokens: &p.inputs.draft_tokens,
                sampling: &p.inputs.sampling,
                reach_margin: 0,
                padded_replicas: true,
            };
            entry
                .payload
                .map
                .update_in_place(self, &padded_step, &p.batch, rt, kv_cache, false);
            rt.replay_graph_with(
                p.batch.batch_id,
                model,
                entry.graph,
                &mut entry.payload.map.map,
            );
            parse_replayed_outputs(
                rt,
                &mut self.sync_readback,
                &mut entry.payload.output_map,
                p.inputs.batch_size,
                p.inputs.k,
                p.inputs.next_k,
            )
            .map(|outputs| dp_spec::real_spec_outputs(&outputs, &p.rows))
            .map(|outputs| outputs.captured(true))
        } else {
            entry
                .payload
                .map
                .update_in_place(self, step, batch, rt, kv_cache, false);
            rt.replay_graph_with(
                batch.batch_id,
                model,
                entry.graph,
                &mut entry.payload.map.map,
            );
            parse_replayed_outputs(
                rt,
                &mut self.sync_readback,
                &mut entry.payload.output_map,
                step.batch_size,
                step.draft_width,
                next_k,
            )
            .map(|outputs| outputs.captured(true))
        }
    }
}

impl BlockInputMap {
    /// Refresh a captured map's per-step inputs in place: the graph reads
    /// these exact buffers, so nothing is reallocated or rewired, and every
    /// shape is the one the capture recorded. With `defer_bitmask` the
    /// bitmask is left as it is, for a gate worker to write
    /// ([`Self::bitmask_fill`]).
    fn update_in_place(
        &mut self,
        executor: &BlockSpecStepExecutor,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
        defer_bitmask: bool,
    ) {
        let p = inputs.sampling;
        // One metadata set per `kv_cache_configs` group (a scales group's page
        // table is read through its owner's record) and one record set per
        // record.
        let config_groups = batch.kv_inputs.per_group_dispatch_metadata.len();
        let metadata: Vec<(SpecKVMetadata, SmallVec<[Range<usize>; 8]>)> = (0..config_groups)
            .map(|group| executor.group_metadata(inputs, batch, kv_cache, group))
            .collect();
        let layout = BlockSlotLayout::new(&executor.shape);
        let records: Vec<Vec<ReplicaRecord>> = (0..self.slots.groups.len())
            .map(|record| {
                executor.replica_records(inputs, batch, kv_cache.unified().cache(), record)
            })
            .collect();
        let group_records: Vec<&[ReplicaRecord]> = records.iter().map(Vec::as_slice).collect();
        let step_inputs =
            executor.staged_inputs(inputs, batch, &metadata, &group_records, kv_cache, &layout);
        let _sent = self.stager.send(rt, &step_inputs);
        drop(step_inputs);

        self.i64s[self.slots.max_k][0] = p.max_k;
        self.f32s[self.slots.min_top_p][0] = p.min_top_p;
        for (index, (records, gs)) in records.iter().zip(&self.slots.groups).enumerate() {
            let record_layout = layout.kv_record(index);
            for (record, scalars) in records.iter().zip(&gs.replicas) {
                self.u32s[scalars.max_lengths].copy_from_slice(&record.max_lengths);
                if let Some((dispatch, draft_dispatch)) = scalars.dispatch {
                    self.i64s[dispatch].copy_from_slice(&record.dispatch);
                    self.i64s[draft_dispatch].copy_from_slice(&record.draft_dispatch);
                }
                if let Some((np, draft_np)) = scalars.partitions {
                    self.i64s[np]
                        .copy_from_slice(&record_layout.partition_scalar(&record.dispatch));
                    self.i64s[draft_np]
                        .copy_from_slice(&record_layout.partition_scalar(&record.draft_dispatch));
                }
                if let Some((idx, split)) = scalars.mixed_step_split.zip(record.mixed_step_split) {
                    self.u32s[idx].copy_from_slice(&split);
                }
            }
        }
        self.refresh_dp_host_inputs(executor, inputs, batch);

        if defer_bitmask {
            return;
        }
        let was_dirty = self.bitmask_dirty;
        self.bitmask_dirty = refresh_pinned_bitmask(
            self.bitmask_words(),
            masked_positions(batch),
            inputs.batch_size,
            inputs.draft_width + 1,
            &executor.sampleable,
            was_dirty,
        );
    }

    /// The DP export's host inputs, which move with the batch like the device
    /// ones do: the splits, the row offsets' copy, and each device's context
    /// length. Nothing to do in a TP-only map.
    fn refresh_dp_host_inputs(
        &mut self,
        executor: &BlockSpecStepExecutor,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
    ) {
        let dp = executor.shape.data_parallel_degree.max(1);
        if let Some(idx) = self.slots.data_parallel_splits {
            let bounds: Vec<i64> = replica_splits(batch, dp)
                .iter()
                .map(|&v| i64::try_from(v).expect("row bound fits i64"))
                .collect();
            self.i64s[idx].copy_from_slice(&bounds);
        }
        if let Some(idx) = self.slots.host_input_row_offsets {
            self.u32s[idx].copy_from_slice(&batch.row_offsets);
        }
        if let Some(lengths) = &self.slots.batch_context_lengths {
            let splits = replica_splits(batch, dp);
            for (d, idx) in lengths.iter().enumerate() {
                let replica = executor.shape.replica_of(d);
                // Written in place: the map borrows the buffer's address.
                self.i32s[*idx][0] = context_i32(dp_spec::batch_context_length(
                    batch,
                    splits[replica]..splits[replica + 1],
                    inputs.draft_width,
                    executor.block,
                ));
            }
        }
    }

    /// The grammar bitmask slot's buffer.
    fn bitmask_words(&mut self) -> &mut [u32] {
        if let Some(pad) = self.staging.as_ref().and_then(|s| s.bitmask.as_ref()) {
            // SAFETY: the pad holds the bitmask's bytes for the map's
            // lifetime, `&mut self` excludes every other host access, and any
            // bit pattern is a valid word.
            let bytes = unsafe { std::slice::from_raw_parts_mut(pad.host_ptr(), pad.len()) };
            let (head, words, tail) = unsafe { bytes.align_to_mut::<u32>() };
            assert!(head.is_empty() && tail.is_empty(), "bitmask pad misaligned");
            return words;
        }
        &mut self.u32s[self.slots.pinned_bitmask]
    }

    /// Whether a refresh for `batch` writes the bitmask, which the graph
    /// copies from its baked address while it runs.
    fn rewrites_bitmask(&self, batch: &ReadyBatch) -> bool {
        self.bitmask_dirty || masked_positions(batch).is_some()
    }

    /// Whether the bitmask lives in page-locked memory. The graph's copy from
    /// a heap bitmask holds its launch until the gate opens, and under late
    /// masks only the launching loop's publication opens it.
    fn bitmask_pinned(&self) -> bool {
        self.staging.as_ref().is_some_and(|s| s.bitmask.is_some())
    }

    /// The bitmask write for `batch`, held back for a gate worker: `late`'s
    /// masks once published, or the batch's own. `rows` places each published
    /// row at its row in a padded map.
    fn bitmask_fill(
        &mut self,
        executor: &BlockSpecStepExecutor,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        late: Option<Arc<GrammarMaskGate>>,
        rows: Option<Vec<usize>>,
    ) -> BitmaskFill {
        let masks = match late {
            Some(_) => None,
            None => masked_positions(batch).map(<[_]>::to_vec),
        };
        // The worker refills the whole slot, and a published mask leaves
        // grammar rows the next refresh must reset.
        self.bitmask_dirty = late.is_some() || masks.is_some();
        let mut fill = BitmaskFill::new(
            self.bitmask_words(),
            masks,
            late,
            inputs.batch_size,
            inputs.draft_width + 1,
            Arc::clone(&executor.sampleable),
        );
        if let Some(rows) = rows {
            fill.set_rows(rows.into());
        }
        fill
    }

    /// The buffers `spec_realize_inplace` writes, in its input order: tokens,
    /// drafts, then each record's cache lengths on each device, record-major.
    fn feed_destinations(&self) -> Vec<&TensorHandle> {
        let view = |id, device| {
            self.stager
                .staged_view(id, device)
                .expect("staged and wired")
        };
        let mut dests = vec![
            view(BlockInput::Tokens, 0),
            view(BlockInput::DraftTokens, 0),
        ];
        for record in 0..self.slots.groups.len() {
            for (device, &replica) in self.replica_of_device.iter().enumerate() {
                dests.push(view(BlockInput::CacheLengths { record, replica }, device));
            }
        }
        dests
    }
}

impl SpecContextForward for BlockSpecStepExecutor {
    /// The eager forward of a context step, over a fresh map. The map takes
    /// nothing from `staging`: its bitmask copy and gate stay as they were.
    fn submit(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        _: &mut ContextStaging,
    ) -> Result<ContextSubmit, SpecStepError> {
        // The scheduler gives gated masks to verify steps only.
        if let Some(late) = &batch.grammar_mask_gate {
            late.abandon();
        }
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        inputs.validate()?;
        self.validate_batch(batch)?;
        let step = BlockStepInputs {
            batch_size: inputs.batch_size,
            draft_width: 0,
            logits_slots: inputs.logits_slots(),
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
            reach_margin: 0,
            padded_replicas: false,
        };
        let mut built = self.eager_inputs(&step, batch, rt, KvSrc::new(&unified))?;
        let model = self.model_handle.as_ref().expect("checked by eager_inputs");
        let forward = rt.execute_model_async_with(model, &mut built.map);
        Ok(ContextSubmit {
            forward,
            keep: Box::new(built),
            rows: inputs.batch_size,
        })
    }
}

/// The DP boot plan ([`block_dp_boot_targets`]); at dp 1 the engine ladder
/// plans instead, so the adapter declares no candidates there.
impl SpecCaptureAdapter for BlockSpecStepExecutor {
    type Exact = ();

    fn candidates(&self, ctx: &CaptureCtx) -> Vec<Candidate<()>> {
        let dp = self.shape.data_parallel_degree;
        if dp <= 1 {
            return Vec::new();
        }
        // The margin a capture builds with, which the target's build length
        // has to leave room for.
        let reach_margin = self.capture_reach_margin(ctx.k);
        // An adapter with no unified cache is unavailable and captures
        // nothing ([`RuntimeSpecStepExecutor::set_unified_kv`]).
        let Some(unified) = self.unified.as_ref() else {
            return Vec::new();
        };
        let cache = unified.cache();
        let records = &self.shape.kv_records;
        block_dp_boot_targets(
            dp,
            ctx.max_batch,
            ctx.k,
            ctx.max_cache_len,
            records.len(),
            |record, rows, keys, width| {
                kv_partitions(cache, records[record].group, rows, keys, width)
            },
            self.block,
            matches!(self.padding, ReplicaPadding::On(_)),
            reach_margin,
        )
        .into_iter()
        .map(|(rows, bound, run_start)| Candidate {
            exact: (),
            rows,
            bound,
            run_start,
            claim: bound,
        })
        .collect()
    }
}

impl BlockSpecStepExecutor {
    fn execute_verify<const REPLAY_ONLY: bool>(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv_cache = KvSrc::new(&unified);
        inputs.validate()?;
        self.validate_batch(batch)?;
        let step = BlockStepInputs {
            batch_size: inputs.batch_size,
            draft_width: inputs.k,
            logits_slots: inputs.logits_slots(),
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
            reach_margin: 0,
            padded_replicas: false,
        };
        let reach = self.reach(batch, inputs.k);
        let sm_count = kv_cache.gpu_sm_count();
        // Looking up the unpadded rows avoids padding an eager miss.
        let replay = if self.captured.is_empty() {
            None
        } else {
            let idx = self
                .capturable_batch(batch, sm_count)
                .then(|| {
                    let (shape, pads) = self.replay_shape(&step, batch, kv_cache.unified().cache());
                    self.replay_index(batch, &shape, reach)
                        .map(|idx| (idx, pads))
                })
                .flatten();
            engine_telemetry::metrics::record_graph_capture_replay_outcome("spec", idx.is_some());
            idx
        };
        let padded = match &replay {
            Some((_, true)) => self.padded(batch, inputs),
            _ => None,
        };
        let Some((idx, _)) = replay else {
            if REPLAY_ONLY {
                return Err(SpecStepError::BackendUnavailable);
            }
            let mut output = self.run(&step, batch, rt, kv_cache)?;
            return parse_spec_outputs(
                rt,
                &mut output,
                inputs.batch_size,
                inputs.k,
                inputs.next_k,
                None,
            );
        };
        // Graph replay must retain the input addresses used during capture.
        let mut captured = self.take_captures();
        let outputs = self.replay_captured(
            &mut captured[idx],
            padded.as_ref(),
            &step,
            inputs.next_k,
            batch,
            rt,
            kv_cache,
        );
        self.captured = captured;
        outputs
    }
}

impl RuntimeSpecStepExecutor for BlockSpecStepExecutor {
    /// The block graph takes a prompt row in its mixed step; a pooled export's
    /// sidecar must declare `verify_commits_long_rows` (`check_mixed_verify_spec_mef`).
    fn prompt_rows(_: &engine_core::ModelParams) -> PromptRows {
        PromptRows::Taken
    }

    fn supports_overlap() -> bool {
        true
    }

    /// One EP counter buffer's bytes, which an EP-tail export declares statically
    /// and a spec-only boot's EP handshake sizes its counters from.
    fn ep_counter_bytes(&self) -> Option<u64> {
        self.ep_counter_bytes
    }

    /// Binds the EP handshake's buffers, which the export's EP tail wires
    /// into every map. The adapter owns them, so a capture's map can borrow
    /// them for its life. An export without the tail binds nothing.
    fn configure_ep(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ep: Option<&crate::ep_init::EpHandshake>,
    ) -> Result<(), String> {
        if !self.shape.declares_ep_tail() {
            return Ok(());
        }
        let ep = ep.ok_or("an EP block spec export needs the EP handshake's buffers")?;
        dp_spec::ep_handshake_covers_tail(ep, self.n_devices)?;
        self.ep = Some(BlockEpTail {
            counters: dp_spec::ep_counter_views(rt, ep),
            pointers: ep.pointer_tables.to_vec(),
        });
        Ok(())
    }

    fn overlap_capable(&self) -> bool {
        self.model_handle.is_some()
            && self.compiled_handle.is_some()
            && self.block > 0
            && self.unified.is_some()
    }

    fn context_forward(&mut self) -> Option<&mut dyn SpecContextForward> {
        Some(self)
    }

    fn feeds_in_place_only(&self) -> bool {
        true
    }

    /// The graph copies its bitmask behind the gate just before acceptance,
    /// and an engine that overlaps stages the bitmask of every map an
    /// overlapped launch late-fills in page-locked memory.
    fn grammar_mask_gate(&self) -> bool {
        self.pin_captures
    }

    fn release_weight_pages(&self) -> usize {
        self.weight_loaders
            .iter()
            .map(WeightLoader::release_all_pages)
            .sum()
    }

    fn set_handles(
        &mut self,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        vocab_size: usize,
        sampleable_vocab: usize,
        _hidden_size: usize,
        n_devices: usize,
    ) {
        self.n_devices = n_devices.max(1);
        self.model_handle = Some(model);
        self.compiled_handle = Some(compiled);
        self.sampleable = Arc::new(SampleableMask::new(vocab_size, sampleable_vocab));
    }

    fn replay_boot_probe(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        self.execute_verify::<true>(inputs, batch, rt)
    }

    fn execute_step(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        // Its masks would be published after this call returns, so the step
        // runs without them and the scheduler discards its grammar rows.
        if let Some(late) = &batch.grammar_mask_gate {
            late.abandon();
        }
        if inputs.k == 0 {
            return run_context_step(self, inputs, batch, rt, &mut ContextStaging::default());
        }
        self.execute_verify::<false>(inputs, batch, rt)
    }

    /// A verify step on the in-place feed: replayed when `execute_step` would
    /// replay it, eager otherwise, fed by `prev` when a step is in flight.
    #[allow(clippy::too_many_lines)]
    fn launch_overlap_with(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        helpers: &SpecOverlapHelpers<'_>,
        prev: Option<&(dyn Any + Send)>,
        prev_to_curr: &[i64],
    ) -> Result<(Box<dyn Any + Send>, bool), SpecStepError> {
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv_cache = KvSrc::new(&unified);
        if self.model_handle.is_none() || self.compiled_handle.is_none() || self.block == 0 {
            return Err(SpecStepError::BackendUnavailable);
        }
        inputs.validate()?;
        self.validate_batch(batch)?;
        // The feed scatters one token per row. A context step launches through
        // `SpecContextForward::submit`.
        if inputs.k == 0 || !batch.is_width_one_decode() {
            return Err(SpecStepError::BackendUnavailable);
        }
        let feed_model = helpers
            .spec_realize_inplace
            .ok_or(SpecStepError::BackendUnavailable)?;
        // Another adapter's state would leave rows in flight unfed.
        let prev = crate::spec_runtime::own_predecessor::<BlockInFlight>(prev)
            .map_err(|_| SpecStepError::BackendUnavailable)?;
        self.ensure_runtime_state(rt);
        // The step in flight commits up to its own width + 1, at most K + 1.
        let reach_margin = if prev.is_some() {
            fed_reach_margin(inputs.next_k)
        } else {
            0
        };
        // A captured step pads every replica to the widest's rows, so the
        // launch keys the padded step the way `execute_step` does: the key
        // comes from the real batch ([`Self::replay_shape`]), and the padded
        // batch is built only once a capture answers that key — a padding
        // miss runs the real batch eager, spending no pad rows' compute on
        // it. The fed row map is translated through both steps' padding
        // below, so either arm can feed the next launch.
        // Padding rows hold no cached tokens, so the padded batch's reach is
        // the real batch's.
        let reach = self.reach(batch, inputs.k);
        let sm_count = kv_cache.gpu_sm_count();
        let real_step = BlockStepInputs {
            batch_size: inputs.batch_size,
            draft_width: inputs.k,
            logits_slots: inputs.logits_slots(),
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
            reach_margin,
            padded_replicas: false,
        };
        let replay = if self.captured.is_empty() {
            None
        } else {
            let idx = self
                .capturable_batch(batch, sm_count)
                .then(|| {
                    // The shape walk reads every replica's records per KV
                    // group, so it waits for the cheap checks and runs only
                    // once a replay is possible, still ahead of the lookup
                    // that consumes it.
                    let (shape, pads) =
                        self.replay_shape(&real_step, batch, kv_cache.unified().cache());
                    self.replay_index(batch, &shape, reach.saturating_add(reach_margin))
                        .map(|idx| (idx, pads))
                })
                .flatten();
            engine_telemetry::metrics::record_graph_capture_replay_outcome("spec", idx.is_some());
            idx
        };
        let padded = match &replay {
            Some((_, true)) => self.padded(batch, inputs),
            _ => None,
        };
        let replay = replay.map(|(idx, _)| idx);
        // The step that runs: the padded batch when its capture covers this
        // step, the real batch otherwise.
        let (run_batch, run_inputs, rows, launched_rows) = match (&padded, replay) {
            (Some(p), Some(_)) => (&p.batch, &p.inputs, p.rows.clone(), p.inputs.batch_size),
            _ => (
                batch,
                inputs,
                (0..batch.batch_size()).collect(),
                inputs.batch_size,
            ),
        };
        let step = BlockStepInputs {
            batch_size: run_inputs.batch_size,
            draft_width: run_inputs.k,
            logits_slots: run_inputs.logits_slots(),
            draft_tokens: &run_inputs.draft_tokens,
            sampling: &run_inputs.sampling,
            reach_margin,
            padded_replicas: padded.is_some() && replay.is_some(),
        };

        // Masks the scheduler publishes once the step in flight commits: a
        // gate worker writes them while this step's target forward runs.
        let mut late = run_batch
            .grammar_mask_gate
            .clone()
            .filter(|late| !late.abandoned());
        let padded_rows = (rows.len() != launched_rows).then(|| rows.clone());

        // Host state first: the feed scatters over it, and it is already right
        // for a row the step in flight does not carry. A bitmask write that
        // must wait — gated masks, or a rewrite of the bitmask the step in
        // flight still copies from — comes back as a fill for a gate worker.
        let mut captured = self.take_captures();
        let mut eager_inputs = None;
        let mut fill = None;
        if let Some(idx) = replay {
            let entry = &mut captured[idx];
            if late.is_some() && !entry.payload.map.bitmask_pinned() {
                drop_pageable_mask_gate(late.take());
            }
            let in_flight = prev.is_some_and(|p| p.key == Some(entry.graph));
            let defer =
                late.is_some() || (in_flight && entry.payload.map.rewrites_bitmask(run_batch));
            entry
                .payload
                .map
                .update_in_place(self, &step, run_batch, rt, kv_cache, defer);
            if defer {
                fill = Some(entry.payload.map.bitmask_fill(
                    self,
                    &step,
                    run_batch,
                    late.clone(),
                    padded_rows,
                ));
            }
        } else {
            // Only a step that takes gated masks pins its fresh bitmask: its
            // copy waits on the gate, which a heap copy would hold the launch
            // behind.
            let pinned = late.is_some();
            let spare = if pinned {
                let words = step.batch_size * (step.draft_width + 1) * self.sampleable.packed_len();
                self.take_bitmask_pad(words * std::mem::size_of::<u32>())
            } else {
                None
            };
            let mut map = self.build_input_map(
                &step,
                run_batch,
                rt,
                kv_cache,
                pinned,
                spare,
                DeviceBacking::Fresh,
            );
            if late.is_some() {
                if map.bitmask_pinned() {
                    fill = Some(map.bitmask_fill(self, &step, run_batch, late.clone(), None));
                } else {
                    drop_pageable_mask_gate(late.take());
                }
            }
            eager_inputs = Some(map);
        }

        let mut feed_map = None;
        let mut splits_host = Vec::new();
        let mut tensors = Vec::new();
        if let Some(previous) = prev {
            let dests = match (replay, &eager_inputs) {
                (Some(idx), _) => captured[idx].payload.map.feed_destinations(),
                (None, Some(eager)) => eager.feed_destinations(),
                (None, None) => unreachable!("an arm above built the inputs"),
            };
            // The fed row map in launched rows: a padded step's destinations
            // sit at its padded rows, and a padded step in flight holds its
            // outputs there, so both steps' padding is mapped through.
            // Padding rows map to none, so the feed scatters nothing from
            // them and bumps no padding row's cache length.
            let mapping = dp_spec::padded_mapping(
                prev_to_curr,
                &previous.rows,
                previous.launched_rows,
                &rows,
                launched_rows,
            );
            let p2c = rt.upload_to_gpu(
                "_block_spec_prev_to_curr",
                as_bytes(&mapping),
                &[i64::try_from(mapping.len()).expect("row map fits i64")],
                Dtype::Int64,
            );
            let tails = dests.len();
            let dp = self.shape.data_parallel_degree.max(1);
            // The DP build of the feed takes the launched batch's replica
            // bounds after the row map, slicing each device's increment by
            // them; the TP build stops at the row map.
            let mut map = rt.create_input_map(tails + 4 + usize::from(dp > 1));
            for (slot, tensor) in dests.into_iter().enumerate() {
                rt.wire_slot(&mut map, slot, tensor);
            }
            let view = crate::spec_runtime::SpecPredecessor::view(previous);
            rt.wire_slot(&mut map, tails, view.num_accepted);
            rt.wire_slot(&mut map, tails + 1, view.next_tokens);
            rt.wire_slot(&mut map, tails + 2, view.next_draft);
            rt.wire_slot(&mut map, tails + 3, &p2c);
            if dp > 1 {
                splits_host = replica_splits(run_batch, dp)
                    .iter()
                    .map(|&v| i64::try_from(v).expect("row bound fits i64"))
                    .collect();
                // SAFETY: the buffer is borrowed, not staged — the feed's
                // dispatch reads it after this returns, so it lives with
                // the in-flight step until it retires.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut map,
                        tails + 4,
                        splits_host.as_mut_ptr().cast(),
                        &[i64::try_from(dp + 1).expect("replica count fits i64")],
                        Dtype::Int64,
                    );
                }
            }
            let feed = rt.execute_model_async_with(feed_model, &mut map);
            // A replay submits straight to the stream, with no edge to the
            // feed's worker-side enqueue: awaiting the submission orders them.
            {
                phase!(Phase::ExecGpuWait);
                let _ = rt.await_async_results(feed);
            }
            feed_map = Some(map);
            tensors.push(p2c);
        }

        if let Some(fill) = fill {
            // Behind the feed and the step in flight: the worker starts once
            // that step is done, and the graph waits for it at acceptance.
            if let Err(write) = self.defer(rt, fill) {
                // Without stream host tasks the step takes the baseline, since
                // its masks come only after this launch returns.
                if let Some(late) = &late {
                    late.abandon();
                }
                if let Some(previous) = prev {
                    phase!(Phase::ExecGpuWait);
                    rt.event_synchronize(&previous.event);
                }
                write();
            }
        }
        let model = self.model_handle.as_ref().expect("checked above");
        let mut eager_output = None;
        {
            phase!(Phase::SpecExecute);
            if let Some(idx) = replay {
                let entry = &mut captured[idx];
                rt.replay_graph_with(
                    run_batch.batch_id,
                    model,
                    entry.graph,
                    &mut entry.payload.map.map,
                );
            } else {
                let map = &mut eager_inputs.as_mut().expect("built above").map;
                eager_output = Some(rt.execute_model_with(run_batch.batch_id, model, map));
            }
        }
        let outputs = {
            let map = match (&mut eager_output, replay) {
                (Some(map), _) => map,
                (None, Some(idx)) => &mut captured[idx].payload.output_map,
                (None, None) => unreachable!("an arm above ran the step"),
            };
            SpecPrevOutputs {
                num_accepted: rt.get_tensor_from_map(map, "output0"),
                next_tokens: rt.get_tensor_from_map(map, "output1"),
                next_draft: rt.get_tensor_from_map(map, "output2"),
                next_draft_scores: None,
                _map: eager_output,
            }
        };
        let key = replay.map(|idx| captured[idx].graph);
        self.captured = captured;
        if outputs.num_accepted.is_null()
            || outputs.next_tokens.is_null()
            || outputs.next_draft.is_null()
        {
            drain_submitted_step(rt, late.as_deref());
            return Err(SpecStepError::BackendUnavailable);
        }

        let parity = usize::from(self.launches % 2 == 1);
        // The readback covers the launched rows: a padded step's outputs are
        // padded-sized, and its retire reads the real rows back out of them.
        let readback = stage_readback(
            rt,
            &mut self.readbacks[parity],
            parity,
            &outputs,
            launched_rows,
            inputs.next_k,
            late.as_deref(),
        );
        if matches!(readback, SpecCapturedReadback::Host(_)) && !self.readback_fallback_warned {
            self.readback_fallback_warned = true;
            tracing::warn!(
                "DFlash block overlap reads its outputs blocking: no page-locked pads, so \
                 every launch drains the stream and overlap does not hide GPU wait"
            );
        }
        let event = rt.event_create();
        rt.event_record(&event);
        let serial = self.launches;
        self.launches = self.launches.wrapping_add(1);
        Ok((
            Box::new(BlockInFlight {
                event,
                serial,
                fed_from: prev.map(|p| p.serial),
                key,
                replayed: replay.is_some(),
                outputs,
                readback,
                inputs: inputs.clone(),
                rows,
                launched_rows,
                prev_to_curr: prev_to_curr.to_vec(),
                _feed_map: feed_map,
                _tensors: tensors,
                _splits: splits_host,
                eager_inputs,
            }),
            replay.is_some(),
        ))
    }

    /// Wait for the step, then read it. Every failure comes after the wait,
    /// so a failed retire never frees pages under a running forward.
    fn retire_overlap(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        inflight: Box<dyn Any + Send>,
    ) -> Result<(SpecStepOutputs, SpecStepInputs), SpecStepError> {
        let inflight = inflight
            .downcast::<BlockInFlight>()
            .map_err(|_| SpecStepError::BackendUnavailable)?;
        {
            phase!(Phase::ExecGpuWait);
            rt.event_synchronize(&inflight.event);
        }
        let BlockInFlight {
            serial,
            fed_from,
            replayed,
            readback,
            mut inputs,
            rows,
            launched_rows,
            prev_to_curr,
            eager_inputs,
            ..
        } = *inflight;
        // The step is done, so its gate worker is too: an eager step's
        // page-locked bitmask serves the next eager step that takes gated masks.
        if let Some(pad) = eager_inputs
            .and_then(|map| map.staging)
            .and_then(|staging| staging.bitmask)
            && self.spare_bitmask_pads.len() < SPARE_BITMASK_PADS
        {
            self.spare_bitmask_pads.push(pad);
        }
        let mut outputs = match readback {
            SpecCapturedReadback::Pad(parity) => {
                self.readbacks[parity].decode_outputs(launched_rows, inputs.next_k)
            }
            SpecCapturedReadback::Host(outputs) => outputs.map(|outputs| *outputs),
        }?;
        // The readback constructors leave the captured flag false; the
        // launch's own answer is what the retire reports.
        outputs.replayed_captured = replayed;
        // A padded step's outputs are its launched rows'; the real rows sit
        // at `rows` of them.
        let outputs = if rows.len() == launched_rows {
            outputs
        } else {
            dp_spec::real_spec_outputs(&outputs, &rows)
        };
        let previous = self.previous.take();
        if let Some(fed_from) = fed_from {
            // The step verified the drafts the feed scattered from the step
            // before, not the host's placeholders.
            let Some((_, previous)) = previous.filter(|(s, _)| *s == fed_from) else {
                return Err(SpecStepError::BackendUnavailable);
            };
            crate::spec_runtime::feed_verified_drafts(
                &previous.next_draft_tokens,
                &prev_to_curr,
                &mut inputs,
            );
        }
        self.previous = Some((serial, outputs.clone()));
        Ok((outputs, inputs))
    }

    fn warmup_spec_capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        k: usize,
    ) -> WarmupCapture {
        let Some(unified) = self.unified.clone() else {
            return WarmupCapture::Refused;
        };
        let kv_cache = KvSrc::new(&unified);
        if self.model_handle.is_none() || self.compiled_handle.is_none() || self.block == 0 {
            return WarmupCapture::Refused;
        }
        if self.validate_batch(batch).is_err() {
            return WarmupCapture::Refused;
        }
        if !self.capturable_batch(batch, kv_cache.gpu_sm_count()) {
            return WarmupCapture::Refused;
        }
        // A capture pads the batch the way a replayed step does, so its shape
        // is the padded step's and a serving step with any replica mix at
        // that width replays it.
        let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch);
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..batch.batch_size())
            .map(|_| smallvec::smallvec![0; k])
            .collect();
        let real = SpecStepInputs {
            batch_size: batch.batch_size(),
            k,
            next_k: self.next_k(k),
            draft_tokens: drafts,
            sampling,
            per_row: None,
        };
        let padded = self.padded(batch, &real);
        // Warmup builds a partition run's graph at the run's last decode
        // length, where a verify's `K + 1` query tokens key it `K` lengths
        // earlier. A fed step reaches `K + 1` past those, so a graph built
        // without that margin is one short of the run's last fed verify.
        let reach_margin = self.capture_reach_margin(k);
        let (capture_batch, capture_inputs) = match &padded {
            Some(p) => (&p.batch, &p.inputs),
            None => (batch, &real),
        };
        // The graph is baked without a decode view, so the stand-in must stage
        // none: a split here would key a capture by the field it left out.
        debug_assert!(
            stages_no_decode_view(capture_batch),
            "a capture is minted from a batch with no decode view",
        );
        let step = BlockStepInputs {
            batch_size: capture_inputs.batch_size,
            draft_width: k,
            logits_slots: capture_inputs.logits_slots(),
            draft_tokens: &capture_inputs.draft_tokens,
            sampling: &capture_inputs.sampling,
            reach_margin,
            padded_replicas: padded.is_some(),
        };
        let shape = self.capture_shape(&step, capture_batch, kv_cache.unified().cache());
        if shape.fa4_splits.is_none() {
            return WarmupCapture::Refused;
        }
        if self.captured.iter().any(|c| c.shape.shape == shape) {
            return WarmupCapture::Engaged;
        }
        self.ensure_runtime_state(rt);
        let mut map = self.build_input_map(
            &step,
            capture_batch,
            rt,
            kv_cache,
            self.pin_captures,
            None,
            DeviceBacking::Stable,
        );
        let slots = rt.input_map_slot_count(&map.map);
        let expected = BlockSlotLayout::new(&self.shape).total_slots;
        assert_eq!(
            slots, expected,
            "block spec capture map has {slots} slots, expected {expected}: an unwired \
             slot faults inside capture"
        );
        // A refused capture spends its key too.
        let key = self.captured.mint_graph_key(BLOCK_CAPTURE_KEY_TAG);
        let model = self.model_handle.as_ref().expect("checked above");
        let output_map = rt.capture_graph_with(capture_batch.batch_id, model, key, &mut map.map);
        if output_map.is_null() {
            return WarmupCapture::Failed;
        }
        self.captured.insert(
            BlockUnitKey {
                shape,
                reach: self
                    .reach(batch, k)
                    .checked_add(reach_margin)
                    .expect("reach plus margin fits u32"),
            },
            key,
            CapturedBlockSpec { map, output_map },
        );
        WarmupCapture::Engaged
    }

    fn spec_captured_count(&self) -> usize {
        self.captured.len()
    }

    /// The boot captures at dp > 1, keyed by the adapter's own per-replica
    /// curve ([`block_dp_boot_targets`]). `None` at dp 1 keeps the engine's
    /// ladder, whose global-batch partition runs are the key there.
    fn boot_capture_plan(&self, ctx: &CaptureCtx) -> Option<Vec<Candidate<()>>> {
        if self.shape.data_parallel_degree <= 1 {
            return None;
        }
        Some(self.captured.plan(self, ctx))
    }

    fn capture_split_at(
        &self,
        batch_size: usize,
        cache_length: usize,
        k: usize,
        sm_count: usize,
    ) -> SmallVec<[usize; 3]> {
        // The warmup row's one active token and its drafts, at the margin its
        // capture builds with, so a band's capture keys the band's own split.
        let margin = self.capture_reach_margin(k) as usize;
        self.fa4_splits(batch_size, k, cache_length + 1 + k + margin, sm_count)
            .unwrap_or_default()
    }

    /// The largest global decode batch whose even spread keeps every replica
    /// under the wave: warmup claims its rows across the replicas.
    fn max_capture_batch(&self, sm_count: usize) -> usize {
        self.capture_batch_limit(sm_count)
            .saturating_mul(self.shape.data_parallel_degree.max(1))
    }

    fn set_unified_kv(&mut self, kv: UnifiedKv) -> bool {
        self.unified = Some(kv);
        if matches!(self.padding, ReplicaPadding::Unreserved) {
            // Padded rows of the unified cache are inert by construction (each
            // leaf's null page): nothing is claimed for them.
            let ids = (0..self.shape.data_parallel_degree.max(1))
                .map(dp_spec::pad_scratch_id)
                .collect();
            self.padding = ReplicaPadding::On(ids);
            tracing::info!("block spec captured steps pad replicas to equal rows");
        }
        true
    }
}

/// The logits a block step of `draft_width` drafts requests, taken from the
/// shared step rule so a fixture cannot drift from production.
#[cfg(test)]
fn block_logits_slots(draft_width: usize) -> usize {
    SpecStepInputs {
        batch_size: 0,
        k: draft_width,
        next_k: draft_width,
        draft_tokens: SmallVec::new(),
        sampling: SpecSamplingParams {
            per_row_seed: SmallVec::new(),
            per_row_temperature: SmallVec::new(),
            per_row_top_k: SmallVec::new(),
            per_row_top_p: SmallVec::new(),
            max_k: 0,
            min_top_p: 1.0,
        },
        per_row: None,
    }
    .logits_slots()
}

#[cfg(test)]
mod tests {
    // Fixture ids and token values are small loop indices.
    #![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

    use engine_core::{KvAttn, KvStorage, ready_batch::SequenceInfo, test_util::FakeBridge};

    use super::*;

    /// A synthetic vocabulary: 152,576 `lm_head` rows, 151,675 sampleable.
    const VOCAB: usize = 152_576;
    const SAMPLEABLE: usize = 151_675;
    const BLOCK: usize = 8;
    const GROUPS: usize = 3;

    /// A synthetic `ModuleV3` block graph: Laguna's placements (trailing
    /// signals, the EP tail after the driver's inputs) without its FA4 and
    /// split-from-rows capture rules, so the split-K key stays the legacy one.
    pub(super) const SYNTHETIC_BLOCK_SPEC: BlockSpecModel = BlockSpecModel {
        graph_name: "unified_dflash_synthetic",
        drafter_split_from_rows: false,
        fa4_d128_gqa: &[],
        ..LAGUNA_BLOCK_SPEC
    };

    /// A synthetic export's inputs: bf16 `kv_blocks` in every group.
    pub(super) fn block_shape(n_devices: usize, groups: usize) -> BlockGraphShape {
        block_shape_dp(n_devices, groups, 1, false)
    }

    /// [`block_shape`] of an export that splits `dp` attention replicas, `ep`
    /// naming the EP tail.
    pub(super) fn block_shape_dp(
        n_devices: usize,
        groups: usize,
        dp: usize,
        ep: bool,
    ) -> BlockGraphShape {
        // The groups hold 8, 4 and 8 KV heads over their replica's TP
        // degree; two devices at dp 1 shard them to 4, 2 and 4.
        let tp = (n_devices / dp).max(1);
        BlockGraphShape {
            model: &SYNTHETIC_BLOCK_SPEC,
            n_devices,
            data_parallel_degree: dp,
            expert_parallel: ep,
            kv_dtypes: smallvec::smallvec![Dtype::Bfloat16; groups],
            kv_heads: [8, 4, 8][..groups]
                .iter()
                .map(|&heads| (heads / tp).max(1))
                .collect(),
            // An MHA drafter: the split-K record, on the host.
            kv_records: (0..groups)
                .map(|group| BlockKvRecord {
                    group,
                    dispatch: DispatchMetadataSchema::split_k(),
                    q_heads_per_device: 1,
                    scales: None,
                })
                .collect(),
            state_dtypes: None,
            kv_mixed_step_split: MixedStepSplitInputs::Absent,
            fa4_d128_groups: None,
        }
    }

    fn wired_adapter() -> BlockSpecStepExecutor {
        let mut ex = BlockSpecStepExecutor::new_unavailable();
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            VOCAB,
            SAMPLEABLE,
            4096,
            2,
        );
        ex.configure(BLOCK, 4, 294_387_728, block_shape(2, GROUPS), 4, None);
        attach_cache(&mut ex, synthetic_params(GROUPS, 1), 148);
        ex
    }

    /// `b` with the KV metadata a real step carries: one dispatch record per
    /// group and one cache length per row, which the capture key reads off
    /// every record.
    fn with_kv_metadata(mut b: ReadyBatch, groups: usize, cached: u32) -> ReadyBatch {
        let rows = i64::try_from(b.sequences.len()).expect("row count fits i64");
        b.kv_inputs.per_group_dispatch_metadata = (0..groups)
            .map(|_| smallvec::smallvec![rows, 1, 1, i64::from(cached)])
            .collect();
        b.kv_inputs.class0_mut().cache_lengths = (0..b.sequences.len()).map(|_| cached).collect();
        b.kv_inputs.class0_mut().lut_width = 4;
        b
    }

    /// A sidecar as `gen_mef` writes one for `shape`: every slot's dtype, with
    /// the EP counters sized statically when `size_counters` is set.
    fn sidecar_of(shape: &BlockGraphShape, size_counters: bool) -> serde_json::Value {
        let inputs: Vec<_> = BlockSlotLayout::new(shape)
            .expectations()
            .iter()
            .map(|e| {
                let shape = if size_counters && e.field == "ep_atomic_counters" {
                    serde_json::json!([400])
                } else {
                    serde_json::json!([])
                };
                serde_json::json!({
                    "index": e.slot,
                    "dtype": format!("DType.{}", e.dtype),
                    "shape": shape,
                })
            })
            .collect();
        serde_json::json!({"num_inputs": inputs.len(), "inputs": inputs})
    }

    /// `manifest` with input `slot`'s declared dtype replaced.
    fn with_dtype(manifest: &serde_json::Value, slot: usize, dtype: &str) -> serde_json::Value {
        let mut manifest = manifest.clone();
        for row in manifest["inputs"].as_array_mut().expect("inputs") {
            if row["index"] == serde_json::json!(slot) {
                row["dtype"] = dtype.into();
            }
        }
        manifest
    }

    /// The TP2 layout at every slot, K 3 and 7 alike: the KV tree after
    /// `return_n_logits`, the spec tail, then the signal buffers a `ModuleV3`
    /// trace appends. A sidecar for another device count or group count is
    /// refused, and a wrong dtype names its field.
    #[test]
    fn the_tp2_layout_pins_every_slot() {
        let shape = block_shape(2, GROUPS);
        let l = BlockSlotLayout::new(&shape);
        assert_eq!(l.total_slots, 63);
        assert_eq!(
            (l.tokens, l.input_row_offsets, l.return_n_logits),
            (0, 1, 2)
        );
        assert_eq!(l.kv_group_start.as_slice(), [3, 19, 35]);
        assert_eq!(
            (
                l.draft_tokens,
                l.max_k,
                l.pinned_bitmask,
                l.device_bitmask_scratch
            ),
            (51, 55, 58, 60)
        );
        assert_eq!(l.signal_buffer, Some(61));
        assert_eq!(block_spec_probe_slot(&shape), (61, true));

        let manifest = sidecar_of(&shape, false);
        assert_eq!(check_block_spec_inputs(&manifest, &shape), Ok(()));
        assert!(check_block_spec_inputs(&manifest, &block_shape(1, GROUPS)).is_err());
        assert!(check_block_spec_inputs(&manifest, &block_shape(2, 2)).is_err());
        let swapped = with_dtype(&manifest, l.kv_slot(0, 0, kv_field::BLOCKS), "DType.uint32");
        let err = check_block_spec_inputs(&swapped, &shape).expect_err("reordered");
        assert!(err.to_string().contains("kv_blocks"), "{err}");
    }

    /// An export that declares the record widens every group by one slot, the
    /// record last, and shifts what follows; one that does not keeps the
    /// layout it had.
    #[test]
    fn the_mixed_step_split_record_is_each_groups_last_input() {
        let old = BlockSlotLayout::new(&block_shape(2, GROUPS));
        let new = BlockSlotLayout::new(
            &block_shape(2, GROUPS).with_kv_mixed_step_split(MixedStepSplitInputs::Split),
        );
        assert_eq!(old.mixed_step_split_slot(0, 0), None);
        assert_eq!(old.total_slots, 63);
        let per_group = 2 * (old.record_width(0) + 1);
        assert_eq!(
            new.kv_group_start.as_slice(),
            [3, 3 + per_group, 3 + 2 * per_group]
        );
        assert_eq!(new.total_slots, old.total_slots + 2 * GROUPS);
        assert_eq!(new.draft_tokens, old.draft_tokens + 2 * GROUPS);
        for group in 0..GROUPS {
            for device in 0..2 {
                let slot = new.mixed_step_split_slot(group, device).expect("declared");
                assert_eq!(slot, new.kv_slot(group, device, 8));
                assert_eq!(slot, new.kv_slot(group, device, 7) + 1);
            }
        }
        let expectations = new.expectations();
        let at = |slot| {
            expectations
                .iter()
                .find(|e| e.slot == slot)
                .expect("checked")
        };
        let record = at(new.kv_slot(1, 1, 8));
        assert_eq!((record.dtype, record.field), ("uint32", "mixed_step_split"));
        assert_eq!(at(new.kv_slot(2, 0, 0)).field, "kv_blocks");
        assert_eq!(
            new.expectations().len(),
            old.expectations().len() + 2 * GROUPS
        );
    }

    /// A DP export's layout adds only the DP tree's slots, in the
    /// MiniMax-M3.1 `DSpark` contract's order: the host row offsets and the
    /// splits around `return_n_logits`, per-device context lengths after the
    /// KV tree, then the EP tail. A TP export's sidecar is refused against
    /// it, and the reverse.
    #[test]
    fn a_dp_export_declares_its_own_tree_the_tp_abi_does_not() {
        let dp8 = block_shape_dp(8, GROUPS, 8, true);
        let l = BlockSlotLayout::new(&dp8);
        assert_eq!(
            (
                l.tokens,
                l.input_row_offsets,
                l.host_input_row_offsets,
                l.return_n_logits,
                l.data_parallel_splits,
            ),
            (0, 1, Some(2), 3, Some(4))
        );
        assert_eq!(l.kv_group_start.as_slice(), [5, 69, 133]);
        assert_eq!(l.batch_context_lengths, Some(197));
        assert_eq!((l.draft_tokens, l.device_bitmask_scratch), (205, 214));
        assert_eq!(l.ep_atomic_counters, Some(215));
        assert_eq!(l.ep_pointer_tensors, Some(231));
        assert_eq!(l.signal_buffer, Some(237));
        assert_eq!(l.total_slots, 245);
        assert_eq!(block_spec_probe_slot(&dp8), (237, true));

        assert_eq!(
            check_block_spec_inputs(&sidecar_of(&dp8, true), &dp8),
            Ok(())
        );
        assert_eq!(
            block_spec_ep_counter_bytes(&sidecar_of(&dp8, true), &dp8),
            Ok(Some(1600))
        );
        // The TP export neither declares the DP tree nor sizes counters.
        let tp = block_shape(2, GROUPS);
        assert_eq!(
            block_spec_ep_counter_bytes(&sidecar_of(&tp, true), &tp),
            Ok(None)
        );
        assert!(check_block_spec_inputs(&sidecar_of(&tp, true), &dp8).is_err());
        assert!(check_block_spec_inputs(&sidecar_of(&dp8, true), &tp).is_err());
        // A DP export without EP declares no tail, so its sidecar checks
        // against the DP tree without one.
        let dp_no_ep = block_shape_dp(8, GROUPS, 8, false);
        assert_eq!(
            check_block_spec_inputs(&sidecar_of(&dp_no_ep, true), &dp_no_ep),
            Ok(())
        );
        assert_eq!(
            block_spec_ep_counter_bytes(&sidecar_of(&dp_no_ep, true), &dp_no_ep),
            Ok(None)
        );
        // An EP deployment at one attention replica takes the tail after the
        // driver's inputs with no DP tree.
        let ep_tp = block_shape_dp(2, GROUPS, 1, true);
        let ep_l = BlockSlotLayout::new(&ep_tp);
        assert!(ep_tp.declares_ep_tail());
        assert_eq!(ep_l.data_parallel_splits, None);
        assert_eq!(
            ep_l.ep_atomic_counters,
            Some(ep_l.device_bitmask_scratch + 1)
        );
        assert_eq!(
            block_spec_ep_counter_bytes(&sidecar_of(&ep_tp, true), &ep_tp),
            Ok(Some(1600))
        );
        // An EP export the sidecar does not size is a boot error.
        assert!(block_spec_ep_counter_bytes(&sidecar_of(&dp8, false), &dp8).is_err());
        // A wrong dtype names its field.
        let swapped = with_dtype(&sidecar_of(&dp8, true), 2, "DType.int64");
        let err = check_block_spec_inputs(&swapped, &dp8).expect_err("host offsets dtype");
        assert!(err.to_string().contains("host_input_row_offsets"), "{err}");
        let counters = l.ep_atomic_counters.expect("an EP tail");
        let swapped = with_dtype(&sidecar_of(&dp8, true), counters, "DType.uint8");
        let err = check_block_spec_inputs(&swapped, &dp8).expect_err("counter dtype");
        assert!(err.to_string().contains("ep_atomic_counters"), "{err}");
    }

    /// Each group's KV heads sit on one attention replica's devices, so the
    /// drafter's grid is sized by the TP degree and not the device count:
    /// at DP8/TP1 a replica's one device holds all eight of the drafter's
    /// heads, where dividing by the devices would leave it one.
    #[test]
    fn a_groups_kv_heads_follow_the_tp_degree_not_the_device_count() {
        let laguna = engine_core::test_models::windowed_full_hybrid_with_block_drafter();
        let full: Vec<usize> = laguna
            .kv_cache_configs
            .iter()
            .map(|kv| kv.kv_heads_per_device(1))
            .collect();
        let at = |n_devices: usize, params: &ModelParams| {
            BlockGraphShape::of(&LAGUNA_BLOCK_SPEC, n_devices, false, params)
                .kv_heads
                .into_vec()
        };
        let sharded = |tp: usize| full.iter().map(|&h| (h / tp).max(1)).collect::<Vec<_>>();
        assert_eq!(at(2, &laguna), sharded(2));
        assert_eq!(at(4, &laguna), sharded(4));
        // The DP degree is the entry's; under an EP8/DP8 entry's id the same
        // groups hold every head on each one-device replica.
        let mut dp8 = laguna.clone();
        dp8.data_parallel = 8;
        let shape = BlockGraphShape::of(&LAGUNA_BLOCK_SPEC, 8, true, &dp8);
        assert_eq!(shape.kv_heads.as_slice(), full.as_slice());
        assert_eq!(shape.data_parallel_degree, 8);
        assert!(shape.expert_parallel);
    }

    /// A DP export splits its rows by `data_parallel_splits`, so a batch that
    /// does not carry one bound per replica edge — or that gives one replica
    /// more than its share of the batch limit — is refused before staging.
    /// The staged metadata is indexed by row, so a batch whose cache lengths
    /// or row offsets do not cover exactly its rows is refused the same way.
    /// A TP batch declares no splits and needs none of those.
    #[test]
    fn a_dp_batch_must_split_into_every_replica() {
        let mut ex = BlockSpecStepExecutor::new_unavailable();
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            VOCAB,
            SAMPLEABLE,
            4096,
            8,
        );
        ex.configure(
            BLOCK,
            8,
            294_387_728,
            block_shape_dp(8, GROUPS, 8, true),
            16,
            None,
        );
        let batch = |splits: &[usize], rows: usize| {
            let mut b = ReadyBatch {
                data_parallel_splits: splits.iter().copied().collect(),
                ..ReadyBatch::default()
            };
            b.row_offsets.push(0);
            for id in 1..=rows as u64 {
                b.sequences.push(SequenceInfo {
                    id: engine_core::RequestId(id),
                    ..SequenceInfo::default()
                });
                b.row_offsets.push(id as u32);
                b.kv_inputs.class0_mut().cache_lengths.push(0);
            }
            b
        };
        assert_eq!(
            ex.validate_batch(&batch(&[0, 1, 1, 1, 1, 1, 3, 3, 3], 3)),
            Ok(())
        );
        // A replica may hold its full share: 16 / 8 = 2 rows.
        assert_eq!(
            ex.validate_batch(&batch(&[0, 2, 2, 2, 2, 2, 2, 2, 2], 2)),
            Ok(())
        );
        let refusals = [
            // Too few bounds.
            (&[0, 3][..], "short"),
            // Not starting at zero.
            (&[1, 1, 1, 1, 1, 1, 1, 1, 3][..], "starts"),
            // Not ending at the batch.
            (&[0, 1, 1, 1, 1, 1, 3, 3, 2][..], "ends"),
            // Running backwards.
            (&[0, 3, 3, 3, 3, 3, 1, 1, 3][..], "monotonic"),
            // A replica over its share of the limit.
            (&[0, 3, 3, 3, 3, 3, 3, 3, 3][..], "share"),
        ];
        for (splits, why) in refusals {
            assert!(
                ex.validate_batch(&batch(splits, 3)).is_err(),
                "{why}: {splits:?}"
            );
        }
        // Cache lengths or row offsets that do not cover exactly the batch's
        // rows: the per-replica slicing and the row-offsets copy index both
        // by row.
        let mut short_lengths = batch(&[0, 1, 1, 1, 1, 1, 3, 3, 3], 3);
        short_lengths.kv_inputs.class0_mut().cache_lengths.pop();
        assert!(ex.validate_batch(&short_lengths).is_err(), "cache lengths");
        let mut short_offsets = batch(&[0, 1, 1, 1, 1, 1, 3, 3, 3], 3);
        short_offsets.row_offsets.pop();
        assert!(ex.validate_batch(&short_offsets).is_err(), "row offsets");
        // A TP batch declares no splits and is never refused here.
        let mut ex = BlockSpecStepExecutor::new_unavailable();
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            VOCAB,
            SAMPLEABLE,
            4096,
            2,
        );
        ex.configure(BLOCK, 4, 294_387_728, block_shape(2, GROUPS), 4, None);
        let tp = batch(&[], 1);
        assert_eq!(ex.validate_batch(&tp), Ok(()));
    }

    /// Wires `ex` over a cache of `params` at `ex`'s device count, sized for
    /// `sm_count` SMs, whose groups carry the schemas `ex`'s records bind: a
    /// boot builds both from one registry entry, so a test that edits a
    /// record's schema edits the cache's group with it.
    pub(super) fn attach_cache(
        ex: &mut BlockSpecStepExecutor,
        params: ModelParams,
        sm_count: usize,
    ) {
        attach_cache_with(ex, params, sm_count, None);
    }

    /// [`attach_cache`] over a cache sized for `drafts`, as a speculative
    /// export's layout sizes its cache (`UnifiedKvCache::from_layout` keeps the
    /// export's drafts; a registry boot's cache has none).
    pub(super) fn attach_cache_with(
        ex: &mut BlockSpecStepExecutor,
        mut params: ModelParams,
        sm_count: usize,
        drafts: Option<engine_kv::Drafts>,
    ) {
        for record in &ex.shape.kv_records {
            params.kv_cache_configs[record.group].dispatch_metadata = record.dispatch.clone();
        }
        let config = Config {
            device_ordinals: (0..ex.shape.n_devices).collect(),
            max_batch_size: 64,
            max_seq_len: 8_192,
            ..Config::default()
        };
        let derived = engine_kv::derive::derive(&engine_kv::derive::DeriveInput::for_config(
            &config, &params,
        ))
        .expect("the registry's groups derive");
        let attention = engine_kv::AttentionGeometry {
            drafts,
            ..engine_kv::derive::attention_geometry(&params, derived.n_devices)
        };
        let cache = UnifiedKvCache::from_derived(derived, Some(attention), 8 << 30, sm_count)
            .expect("the cache plans");
        ex.unified = Some(UnifiedKv::new(cache));
    }

    /// The cache [`attach_cache`] wired into `ex`.
    pub(super) fn cache_of(ex: &BlockSpecStepExecutor) -> &UnifiedKvCache {
        ex.unified.as_ref().expect("a cache is attached").cache()
    }

    /// The model [`block_shape_dp`] describes: Laguna S-2.1's groups holding 8,
    /// 4 and 8 KV heads on the split-K record, unwindowed, served over `dp`
    /// attention replicas.
    pub(super) fn synthetic_params(groups: usize, dp: usize) -> ModelParams {
        let mut m = engine_core::test_models::windowed_full_hybrid_with_block_drafter();
        m.kv_cache_configs.truncate(groups);
        for (kv, heads) in m.kv_cache_configs.iter_mut().zip([8, 4, 8]) {
            kv.num_kv_heads = heads;
            kv.attn = KvAttn::MHA;
            kv.storage = KvStorage::FULL.with_caching(kv.caching());
            kv.dispatch_metadata = DispatchMetadataSchema::split_k();
        }
        if dp == 8 {
            m.data_parallel = 8;
        } else {
            assert_eq!(dp, 1, "the synthetic model serves DP1 or DP8");
        }
        m
    }

    /// The parent's `RecordSizer::sized` (`ef2ba60f4bb`), verbatim but for
    /// reading each record's policy and window off `params` where the parent's
    /// shape kept a copy of them: the reference the identity tests compare the
    /// KV layer's derivation against.
    pub(super) fn legacy_sized(
        shape: &BlockGraphShape,
        params: &ModelParams,
        record: usize,
        rows: usize,
        reach: usize,
        width: usize,
        sm_count: usize,
    ) -> i64 {
        let kv = &shape.kv_records[record];
        if kv.self_sized() || kv.unread() {
            return 1;
        }
        let np = if kv.mla() {
            engine_kv::dispatch::mla_num_partitions(
                rows.max(1),
                reach,
                width,
                kv.q_heads_per_device,
                sm_count,
            )
        } else {
            let config = &params.kv_cache_configs[kv.group];
            engine_kv::dispatch::replica_num_partitions(
                config.dispatch_metadata.partition_policy,
                config.sliding_window(),
                rows,
                reach,
                shape.kv_heads[record].max(1),
                sm_count,
            )
        };
        i64::try_from(np).unwrap()
    }

    /// The parent's records for `record` (`ef2ba60f4bb`): its
    /// `replica_records_with`, `RecordSizer::partitions` and `equalise`
    /// rebuilt from its own geometry rules — no part read from the records
    /// under test — as `(dispatch, draft dispatch, max lengths)` per replica,
    /// with the padded step's shared count. Ported for an export that declares
    /// no mixed-step split, the DP export this is compared on.
    #[allow(clippy::type_complexity)]
    pub(super) fn legacy_records(
        ex: &BlockSpecStepExecutor,
        params: &ModelParams,
        inputs: &BlockStepInputs<'_>,
        batch: &ReadyBatch,
        record: usize,
        equalised: bool,
        sm_count: usize,
    ) -> (Vec<(Vec<i64>, Vec<i64>, Vec<u32>)>, i64) {
        assert!(
            !ex.shape.kv_mixed_step_split.declared(),
            "the port covers no decode view"
        );
        let kv = &ex.shape.kv_records[record];
        let scheduler = kv
            .dispatch_index(DispatchMetadataField::NumPartitions)
            .and_then(|at| {
                batch.kv_inputs.per_group_dispatch_metadata[kv.group]
                    .get(at)
                    .copied()
            })
            .unwrap_or(1)
            .max(1);
        let partitions = |rows: usize, reach: usize, width: usize| -> i64 {
            if kv.self_sized() || kv.unread() {
                1
            } else if ex.shape.data_parallel_degree.max(1) <= 1 {
                scheduler
            } else {
                legacy_sized(&ex.shape, params, record, rows, reach, width, sm_count)
            }
        };
        let dp = ex.shape.data_parallel_degree.max(1);
        let splits = replica_splits(batch, dp);
        let next_draft_width = group_reach(record, ex.shape.kv_records.len(), ex.block);
        let block = i64::try_from(ex.block).unwrap();
        // (rows, dispatch, draft dispatch, max lengths)
        let mut records: Vec<(Range<usize>, Vec<i64>, Vec<i64>, Vec<u32>)> = splits
            .windows(2)
            .map(|bounds| {
                let rows = bounds[0]..bounds[1];
                let target_width = rows
                    .clone()
                    .map(|r| batch.sequences[r].active_tokens.len() + inputs.draft_width)
                    .max()
                    .unwrap_or(1)
                    .max(1);
                let reach = spec_absolute_max_cache_len_over(
                    batch,
                    rows.clone(),
                    inputs.draft_width,
                    next_draft_width,
                )
                .checked_add(inputs.reach_margin)
                .unwrap();
                let np = partitions(rows.len(), reach as usize, target_width);
                let values = DispatchValues {
                    batch: i64::try_from(rows.len()).unwrap(),
                    width: i64::try_from(target_width).unwrap(),
                    partitions: np,
                    reach: i64::from(reach),
                    decode: [0; 3],
                };
                let dispatch = kv.dispatch_record(values);
                let draft = kv.dispatch_record(DispatchValues {
                    width: block,
                    decode: [0; 3],
                    ..values
                });
                (
                    rows,
                    dispatch,
                    draft,
                    vec![u32::try_from(target_width).unwrap(), reach],
                )
            })
            .collect();
        let widest = records.iter().max_by_key(|r| r.0.len()).unwrap();
        let widest_width = kv
            .dispatch_index(DispatchMetadataField::QMaxSeqLen)
            .map_or(1, |at| usize::try_from(widest.1[at]).unwrap_or(1));
        let furthest = records.iter().map(|r| r.3[1]).max().unwrap_or(0);
        let shared = partitions(widest.0.len().max(1), furthest as usize, widest_width);
        if equalised {
            let np_at = kv.dispatch_index(DispatchMetadataField::NumPartitions);
            let bound_at = kv.dispatch_index(DispatchMetadataField::MaxCacheValidLen);
            for r in records.iter_mut().filter(|r| !r.0.is_empty()) {
                for dispatch in [&mut r.1, &mut r.2] {
                    if let Some(at) = np_at {
                        dispatch[at] = shared;
                    }
                    if let Some(at) = bound_at {
                        dispatch[at] = i64::from(furthest);
                    }
                }
                r.3[1] = furthest;
            }
        }
        let bytes = records.into_iter().map(|r| (r.1, r.2, r.3)).collect();
        (bytes, shared)
    }

    /// The device counts `m`'s groups shard evenly over, inside one MLA head
    /// group.
    fn servable_device_counts(m: &ModelParams) -> Vec<usize> {
        [1, 2, 4, 8]
            .into_iter()
            .filter(|&n| {
                let dp = m.data_parallel_degree();
                let tp = m.attention_tp_degree(n);
                n.is_multiple_of(dp)
                    && m.kv_cache_configs.iter().all(|kv| {
                        let heads = kv.num_kv_heads.max(1);
                        (heads.is_multiple_of(tp) || tp.is_multiple_of(heads))
                            && kv.num_q_heads().is_none_or(|q| {
                                q.is_multiple_of(tp)
                                    && q / tp * kv.dcp().size()
                                        <= engine_kv::dispatch::MLA_HEAD_GROUP
                            })
                    })
            })
            .collect()
    }

    /// Forcing each policy also exercises computed splits on groups with a fixed count.
    #[test]
    fn the_block_graph_sizes_its_records_as_its_own_curve_did() {
        let entries = [engine_core::test_models::windowed_full_hybrid_with_block_drafter()];
        let widths = [1usize, 2, 4, 8, 9, 16, 17];
        let reaches = [
            1usize, 9, 64, 100, 511, 512, 513, 1_000, 1_024, 1_025, 2_048, 3_000, 4_096, 8_192,
            16_384, 32_768, 65_536, 131_072,
        ];
        let rows = [1usize, 2, 3, 4, 7, 8, 16, 31, 32, 33, 64];
        let mut checked = 0usize;
        for params in &entries {
            for n_devices in servable_device_counts(params) {
                for policy in [
                    None,
                    Some(PartitionPolicy::Legacy),
                    Some(PartitionPolicy::Ladder512),
                ] {
                    let mut m = params.clone();
                    if let Some(policy) = policy {
                        // An MLA record on the ladder is refused at boot
                        // (`an_mla_record_on_the_ladder_is_refused_at_boot`).
                        for kv in m.kv_cache_configs.iter_mut().filter(|kv| {
                            policy != PartitionPolicy::Ladder512 || kv.num_q_heads().is_none()
                        }) {
                            kv.dispatch_metadata.partition_policy = policy;
                        }
                    }
                    let shape = BlockGraphShape::of(
                        &LAGUNA_BLOCK_SPEC,
                        n_devices,
                        m.declares(engine_batch::Field::AtomicCounters),
                        &m,
                    );
                    for (sm_count, k) in [(132, None), (148, None), (148, Some(7)), (132, Some(15))]
                    {
                        let mut ex = BlockSpecStepExecutor::new_unavailable();
                        ex.shape = shape.clone();
                        let drafts = k.map(|k| engine_kv::Drafts {
                            num_draft_tokens: k,
                            draft_query_len: 0,
                        });
                        attach_cache_with(&mut ex, m.clone(), sm_count, drafts);
                        // Under overlap the cache widens every later step by
                        // the k + 1 positions the step in flight commits.
                        let fed = k.map_or(0, |k| k + 1);
                        cache_of(&ex).set_fed_margin(fed);
                        let batch = ReadyBatch {
                            kv_inputs: engine_core::KVCacheInputs {
                                per_group_dispatch_metadata: m
                                    .kv_cache_configs
                                    .iter()
                                    .map(|_| SmallVec::new())
                                    .collect(),
                                ..Default::default()
                            },
                            ..Default::default()
                        };
                        for record in 0..shape.kv_records.len() {
                            let sizer = ex.record_sizer(&batch, cache_of(&ex), record);
                            for &width in &widths {
                                for &reach in reaches.iter().filter(|&&r| r >= width) {
                                    for &n in &rows {
                                        assert_eq!(
                                            sizer.sized(n, reach, width),
                                            legacy_sized(
                                                &shape, &m, record, n, reach, width, sm_count
                                            ),
                                            "{} at {n_devices} devices, policy {policy:?}, \
                                             {sm_count} SMs, drafts {k:?}, fed {fed}, record \
                                             {record}: {n} rows of {width} reaching {reach}",
                                            m.name,
                                        );
                                        checked += 1;
                                    }
                                }
                                // An empty replica reaches only its bookkeeping
                                // past no rows.
                                assert_eq!(
                                    sizer.sized(0, width + 8, width),
                                    legacy_sized(&shape, &m, record, 0, width + 8, width, sm_count),
                                    "{} record {record}: an empty replica",
                                    m.name,
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 150_000, "the grid ran: {checked}");
    }

    /// A sidecar declaring `widths[record]`'s dispatch and host-scalar widths at
    /// device 0's slots: the rows the bind reads.
    fn bound_manifest(shape: &BlockGraphShape, widths: &[(usize, usize)]) -> serde_json::Value {
        let l = BlockSlotLayout::new(shape);
        let mut inputs = Vec::new();
        for (record, &(width, scalar)) in widths.iter().enumerate() {
            for (field, entries) in [
                (kv_field::DISPATCH, width),
                (kv_field::DRAFT_DISPATCH, width),
                (kv_field::MLA_NUM_PARTITIONS, scalar),
                (kv_field::DRAFT_MLA_NUM_PARTITIONS, scalar),
            ] {
                inputs.push(serde_json::json!({
                    "index": l.kv_slot(record, 0, field),
                    "dtype": "DType.int64",
                    "shape": [entries],
                }));
            }
        }
        serde_json::json!({"num_inputs": l.total_slots, "inputs": inputs})
    }

    /// `manifest` with input `slot`'s declared width replaced.
    fn with_row(manifest: serde_json::Value, slot: usize, entries: usize) -> serde_json::Value {
        let mut manifest = manifest;
        for row in manifest["inputs"].as_array_mut().expect("inputs") {
            if row["index"] == serde_json::json!(slot) {
                row["shape"] = serde_json::json!([entries]);
            }
        }
        manifest
    }

    /// The exports already pinned in this module bind their dispatch widths
    /// unchanged. The bind's one-integer-row requirement is new strictness for
    /// every spec boot, so each of these is asserted rather than assumed, and a
    /// split-K export whose row is some other width is refused naming its group.
    #[test]
    fn the_pinned_split_k_exports_bind_their_widths() {
        let shape = block_shape(2, GROUPS);
        let mut bound = shape.clone();
        bind_block_spec_dispatch_schemas(&bound_manifest(&shape, &[(4, 1); GROUPS]), &mut bound)
            .expect("a four-entry split-K record binds");
        for record in &bound.kv_records {
            assert_eq!(record.dispatch, DispatchMetadataSchema::split_k());
        }

        // A three-entry split-K row is an export this adapter cannot stage,
        // and the refusal comes from the no-decode-view branch, naming the
        // group and the field.
        let l = BlockSlotLayout::new(&shape);
        let edited = with_row(
            bound_manifest(&shape, &[(4, 1); GROUPS]),
            l.kv_slot(0, 0, kv_field::DISPATCH),
            3,
        );
        let err = bind_block_spec_dispatch_schemas(&edited, &mut shape.clone())
            .expect_err("a three-entry split-K row");
        assert!(err.contains("KV group 0"), "{err}");
        assert!(err.contains("attention_dispatch_metadata"), "{err}");
    }

    /// A pooled target needs the state tail and a stateless one refuses it.
    #[test]
    fn the_state_tail_follows_the_model() {
        const STATE_TAIL: BlockSpecModel = BlockSpecModel {
            state_tail: true,
            ..SYNTHETIC_BLOCK_SPEC
        };
        let ok = validate_block_spec_adapter_config(&STATE_TAIL, 2, 7, Some(8), false, true);
        assert_eq!(ok, Ok(()));
        let err = validate_block_spec_adapter_config(&STATE_TAIL, 2, 7, Some(8), false, false)
            .expect_err("no pool to bind");
        assert!(err.contains("takes state-pool inputs"), "{err}");
    }

    /// The drafter's block attention keeps a split of 2 at every cache
    /// length while its grid, 4 heads per row at TP2, is under the SM count;
    /// a batch that fills a wave would need the length in the key. Laguna
    /// S-2.1's drafter, causal over a 512-key window, splits by rows alone,
    /// so every batch replays, past its 18-row wave at TP1 too.
    #[test]
    fn only_a_batch_below_a_full_wave_of_drafter_tiles_replays() {
        use engine_core::{RequestId, SequenceInfo};

        let ex = wired_adapter();
        let rows = |n: usize| ReadyBatch {
            sequences: (0..n)
                .map(|i| SequenceInfo {
                    id: RequestId(u64::try_from(i).unwrap()),
                    active_tokens: smallvec::smallvec![0],
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        assert!(ex.capturable_batch(&rows(1), 148));
        assert!(ex.capturable_batch(&rows(32), 148));
        assert!(ex.capturable_batch(&rows(36), 148));
        assert!(!ex.capturable_batch(&rows(37), 148));
        assert_eq!(
            ex.max_capture_batch(148),
            36,
            "warmup stops where replay does"
        );

        let mut laguna = BlockSpecStepExecutor::new_unavailable();
        laguna.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            100_352,
            100_352,
            3072,
            1,
        );
        let shape = BlockGraphShape::of(
            &LAGUNA_BLOCK_SPEC,
            1,
            false,
            &engine_core::test_models::windowed_full_hybrid_with_block_drafter(),
        );
        laguna.configure(8, 8, 0, shape, 128, None);
        for n in [1, 18, 19, 32, 64, 128] {
            assert!(laguna.capturable_batch(&rows(n), 148), "{n} rows");
        }
        assert_eq!(laguna.max_capture_batch(148), usize::MAX);
    }

    /// The capturable bound is per replica: at DP8 a global batch of 37 rows
    /// spread evenly holds five per replica, well under the wave a
    /// 37-row-wide single replica would fill, while one replica at 37 rows
    /// exceeds it and runs eager. Warmup's ladder nominates global sizes, so
    /// its ceiling is the per-replica limit times the replicas.
    #[test]
    fn the_capturable_bound_is_per_replica() {
        use engine_core::{RequestId, SequenceInfo};

        let mut ex = BlockSpecStepExecutor::new_unavailable();
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            VOCAB,
            SAMPLEABLE,
            4096,
            8,
        );
        ex.configure(
            BLOCK,
            8,
            294_387_728,
            block_shape_dp(8, GROUPS, 8, true),
            37 * 8,
            None,
        );
        let batch = |rows: &[usize]| {
            let size = rows.iter().sum::<usize>();
            let mut splits = vec![0];
            for &n in rows {
                splits.push(splits.last().unwrap() + n);
            }
            ReadyBatch {
                sequences: (0..size)
                    .map(|i| SequenceInfo {
                        id: RequestId(u64::try_from(i).unwrap()),
                        active_tokens: smallvec::smallvec![0],
                        ..Default::default()
                    })
                    .collect(),
                data_parallel_splits: splits.into(),
                ..Default::default()
            }
        };
        assert!(
            ex.capturable_batch(&batch(&[5, 4, 4, 4, 4, 4, 4, 4]), 148),
            "no replica fills a wave"
        );
        assert!(
            !ex.capturable_batch(&batch(&[37, 0, 0, 0, 0, 0, 0, 0]), 148),
            "the widest replica fills a wave"
        );
        assert_eq!(ex.capture_batch_limit(148), 18);
        assert_eq!(ex.max_capture_batch(148), 18 * 8);
    }

    /// The DP boot targets walk the adapter's own per-replica key curve,
    /// not the engine ladder's global-batch one: every width's bottom run —
    /// the all-np-1 bucket a conversation starts in, which the ladder's own
    /// shortest build keyed past — gets a claim whose staged tuple counts
    /// one partition everywhere, the bottom run of every width comes before
    /// any width's top run and every end run before the transited bands, a
    /// padded enumeration claims one batch per width (the last clamped to
    /// the seat cap), and an unpadded one claims every batch size.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn dp_boot_targets_follow_the_per_replica_key_curve() {
        let heads = [8_usize, 4, 8];
        // The KV layer's counts over the synthetic DP8 model, whose groups sit
        // on the legacy curve this test's expectations are derived from.
        let mut ex = BlockSpecStepExecutor::new_unavailable();
        ex.shape = block_shape_dp(8, GROUPS, 8, true);
        attach_cache(&mut ex, synthetic_params(GROUPS, 8), 148);
        let cache = cache_of(&ex);
        let count = |record, rows, keys, width| kv_partitions(cache, record, rows, keys, width);
        let k = 7;
        let max_cache_len = 16_384;
        let padded_runs =
            block_dp_boot_targets(8, 64, k, max_cache_len, GROUPS, count, BLOCK, true, 0);
        let pairs = |targets: &[(usize, usize, usize)]| -> Vec<(usize, usize)> {
            targets.iter().map(|&(b, c, _)| (b, c)).collect()
        };
        let padded = pairs(&padded_runs);
        assert_eq!(
            padded
                .iter()
                .map(|&(b, _)| b)
                .collect::<std::collections::BTreeSet<_>>(),
            (1..=8)
                .map(|w| w * 8)
                .collect::<std::collections::BTreeSet<_>>(),
            "padded: one even batch per width",
        );
        // The bottom run of every width first, each claim staging every
        // group's split-K at one partition, then every width's top run at
        // the build bound.
        assert_eq!(
            padded[..8],
            (1..=8).map(|w| (w * 8, 1007)).collect::<Vec<_>>(),
            "the bottom run's build stays inside the np-1 bucket",
        );
        assert_eq!(
            padded[8..16],
            (1..=8)
                .map(|w| (w * 8, max_cache_len - 1))
                .collect::<Vec<_>>(),
            "the top run builds at the cache-length bound",
        );
        // The bottom claim stages the reach the claim's long rows carry:
        // one active token and the k drafts past the cache, the drafter's
        // group reaching its block past those.
        let staged_np = |rows: usize, c: usize| -> Vec<usize> {
            heads
                .iter()
                .enumerate()
                .map(|(group, &group_heads)| {
                    let reach = if group + 1 == heads.len() {
                        c + 1 + k + BLOCK
                    } else {
                        c + 1 + k
                    };
                    engine_kv::dispatch::compute_num_partitions(rows, reach, group_heads, 148)
                })
                .collect()
        };
        assert_eq!(
            staged_np(1, 1007),
            vec![1, 1, 1],
            "the old ladder's shortest build (1022 cached) already keyed np 2",
        );
        assert!(
            staged_np(1, max_cache_len - 1).iter().any(|&np| np > 1),
            "the top run sits past the np-1 bucket",
        );
        // A run's start claim stages its own partitions and the claim below
        // it the run beneath; only the bottom runs start at 0.
        for &(b, c, start) in &padded_runs[8..] {
            let rows = b / 8;
            assert!(start > 0, "({b}, {c}) is above its bottom run");
            assert_eq!(
                staged_np(rows, start),
                staged_np(rows, c),
                "({b}, {c}, {start})"
            );
            assert_ne!(
                staged_np(rows, start - 1),
                staged_np(rows, c),
                "({b}, {c}, {start})"
            );
        }
        assert!(padded_runs[..8].iter().all(|&(_, _, start)| start == 0));
        for &(b, c) in &padded {
            assert!(
                (1..max_cache_len).contains(&c),
                "every claim sits inside the build bound: ({b}, {c})",
            );
        }
        // One target per distinct run: no batch buys the same key twice.
        for b in (1..=8).map(|w| w * 8) {
            let claims: Vec<usize> = padded
                .iter()
                .filter(|&&(x, _)| x == b)
                .map(|&(_, c)| c)
                .collect();
            let distinct: std::collections::BTreeSet<usize> = claims.iter().copied().collect();
            assert_eq!(claims.len(), distinct.len(), "one target per run at {b}");
        }
        // Unpadded, every batch size is its own spread, the batches below
        // the replica count included, and their bottoms stage one partition
        // per group too.
        let unpadded = pairs(&block_dp_boot_targets(
            8,
            64,
            k,
            max_cache_len,
            GROUPS,
            count,
            BLOCK,
            false,
            0,
        ));
        assert_eq!(
            unpadded
                .iter()
                .map(|&(b, _)| b)
                .collect::<std::collections::BTreeSet<_>>(),
            (1..=64).collect::<std::collections::BTreeSet<_>>(),
            "unpadded: every batch size is its own key",
        );
        assert_eq!(&unpadded[..3], &[(1, 1007), (2, 1007), (3, 1007)]);
        // A cap the replica count does not divide clamps the last width's
        // claim to the cap instead of claiming past it: 20 seats at dp 8
        // would otherwise claim 24 rows, and the 20-row claim's padding
        // still keys the width-3 shape those rows serve.
        let clamped = pairs(&block_dp_boot_targets(
            8,
            20,
            k,
            max_cache_len,
            GROUPS,
            count,
            BLOCK,
            true,
            0,
        ));
        assert_eq!(
            clamped
                .iter()
                .map(|&(b, _)| b)
                .collect::<std::collections::BTreeSet<_>>(),
            [8, 16, 20]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
            "the last width claims at the cap, never past it",
        );
    }

    /// A capture's map with nothing wired or allocated, for tests that never
    /// refresh it.
    fn vacant_map() -> BlockInputMap {
        BlockInputMap {
            map: TensorMapHandle::null(),
            stager: GraphInputStager::for_inputs(
                &mut FakeBridge::new(),
                "_vacant",
                &[] as &[Input<'_, BlockInput>],
                DeviceBacking::Fresh,
            ),
            replica_of_device: SmallVec::new(),
            _device_bitmask_scratch: TensorHandle::default(),
            i64s: Vec::new(),
            u32s: Vec::new(),
            i32s: Vec::new(),
            f32s: Vec::new(),
            slots: BlockMapSlots {
                max_k: 0,
                min_top_p: 0,
                pinned_bitmask: 0,
                groups: SmallVec::new(),
                data_parallel_splits: None,
                host_input_row_offsets: None,
                batch_context_lengths: None,
            },
            bitmask_dirty: false,
            staging: None,
        }
    }

    /// A mixed batch or a narrower mixed step with a matching shape runs
    /// eager.
    #[test]
    fn replay_needs_a_width_one_decode_batch_at_the_captured_k() {
        use engine_core::{RequestId, SequenceInfo};

        fn shape_of(
            ex: &BlockSpecStepExecutor,
            sampling: &SpecSamplingParams,
            width: usize,
            b: &ReadyBatch,
        ) -> BlockCaptureShape {
            let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
                (0..2).map(|_| smallvec::smallvec![0; width]).collect();
            let inputs = BlockStepInputs {
                batch_size: 2,
                draft_width: width,
                logits_slots: block_logits_slots(width),
                draft_tokens: &drafts,
                sampling,
                reach_margin: 0,
                padded_replicas: false,
            };
            ex.capture_shape(&inputs, b, cache_of(ex))
        }
        let k = 7;
        let mut ex = wired_adapter();
        let step = with_kv_metadata(
            ReadyBatch {
                sequences: (1..=2)
                    .map(|id| SequenceInfo {
                        id: RequestId(id),
                        active_tokens: smallvec::smallvec![7],
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            },
            GROUPS,
            126,
        );
        let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&step);
        let shape = shape_of(&ex, &sampling, k, &step);
        ex.captured.insert(
            BlockUnitKey {
                shape: shape.clone(),
                reach: u32::MAX,
            },
            BLOCK_CAPTURE_KEY_TAG | 1,
            CapturedBlockSpec {
                map: vacant_map(),
                output_map: TensorMapHandle::null(),
            },
        );

        assert_eq!(ex.replay_index(&step, &shape, 0), Some(0));
        assert_ne!(
            shape_of(&ex, &sampling, 3, &step),
            shape,
            "narrower k keys its own shape"
        );
        let mut mixed = step.clone();
        mixed.sequences[1].is_prefilling = true;
        mixed.sequences[1].active_tokens.push(5);
        assert_eq!(
            shape_of(&ex, &sampling, k, &mixed),
            shape,
            "the shape cannot tell"
        );
        assert_eq!(ex.replay_index(&mixed, &shape, 0), None, "mixed batch");
    }

    /// The keyed shape carries each replica's rows and each group's
    /// per-replica split-K count, so a capture replays only the batch it was
    /// sized for: with padding off, a batch that moved rows between replicas
    /// keys a different shape and runs eager, rather than letting its refresh
    /// copy one replica's rows into another's tensors.
    #[test]
    fn a_replay_keys_the_per_replica_rows_and_partitions() {
        use engine_core::{RequestId, SequenceInfo};

        let mut ex = BlockSpecStepExecutor::new_unavailable();
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            VOCAB,
            SAMPLEABLE,
            4096,
            8,
        );
        ex.configure(
            BLOCK,
            8,
            294_387_728,
            block_shape_dp(8, GROUPS, 8, true),
            16,
            None,
        );
        attach_cache(&mut ex, synthetic_params(GROUPS, 8), 148);
        // DP8 defaults padding on; this is the unpadded keying rule.
        ex.padding = ReplicaPadding::Off;
        let batch = |splits: &[usize]| {
            let mut b = ReadyBatch {
                data_parallel_splits: splits.iter().copied().collect(),
                ..ReadyBatch::default()
            };
            for id in 1..=3u64 {
                b.sequences.push(SequenceInfo {
                    id: RequestId(id),
                    active_tokens: smallvec::smallvec![7],
                    ..SequenceInfo::default()
                });
            }
            with_kv_metadata(b, GROUPS, 126)
        };
        let same = batch(&[0, 1, 1, 1, 1, 1, 3, 3, 3]);
        let moved = batch(&[0, 2, 2, 2, 2, 2, 3, 3, 3]);
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            (0..3).map(|_| smallvec::smallvec![0; 7]).collect();
        let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&same);
        let step = BlockStepInputs {
            batch_size: 3,
            draft_width: 7,
            logits_slots: block_logits_slots(7),
            draft_tokens: &drafts,
            sampling: &sampling,
            reach_margin: 0,
            padded_replicas: false,
        };
        let shape = ex.capture_shape(&step, &same, cache_of(&ex));
        let moved_shape = ex.capture_shape(&step, &moved, cache_of(&ex));
        assert_ne!(
            moved_shape, shape,
            "the keyed shape tells the moved rows apart"
        );
        ex.captured.insert(
            BlockUnitKey {
                shape: shape.clone(),
                reach: u32::MAX,
            },
            BLOCK_CAPTURE_KEY_TAG | 1,
            CapturedBlockSpec {
                map: vacant_map(),
                output_map: TensorMapHandle::null(),
            },
        );
        assert_eq!(ex.replay_index(&same, &shape, 0), Some(0));
        assert_eq!(
            ex.replay_index(&moved, &moved_shape, 0),
            None,
            "the moved batch's own key misses the capture the unmoved one hits"
        );
        // The miss is the keying, not the lookup: a capture bought for the
        // moved rows' key answers it, so the moved batch routes to its own
        // capture rather than being unlookup-able.
        ex.captured.insert(
            BlockUnitKey {
                shape: moved_shape.clone(),
                reach: u32::MAX,
            },
            BLOCK_CAPTURE_KEY_TAG | 2,
            CapturedBlockSpec {
                map: vacant_map(),
                output_map: TensorMapHandle::null(),
            },
        );
        assert_eq!(ex.replay_index(&moved, &moved_shape, 0), Some(1));
    }

    /// Unwired, the adapter reports itself unavailable instead of executing.
    #[test]
    fn an_unwired_adapter_is_unavailable() {
        let mut bridge = FakeBridge::new();
        let mut ex = BlockSpecStepExecutor::new_unavailable();
        let mut b = ReadyBatch::default();
        b.sequences.push(SequenceInfo::default());
        assert!(matches!(
            ex.execute_step(
                &crate::spec_runtime::spec_step_inputs(&b, 0, 7).unwrap(),
                &b,
                &mut bridge
            ),
            Err(SpecStepError::BackendUnavailable)
        ));
    }

    /// A retired step as `launch_overlap_with` leaves it, reading `readback`.
    fn in_flight(
        rt: &mut FakeBridge,
        serial: u64,
        fed_from: Option<u64>,
        readback: Result<SpecStepOutputs, SpecStepError>,
    ) -> BlockInFlight {
        let event = rt.event_create();
        rt.event_record(&event);
        BlockInFlight {
            event,
            serial,
            fed_from,
            key: None,
            replayed: false,
            outputs: SpecPrevOutputs {
                num_accepted: TensorHandle::default(),
                next_tokens: TensorHandle::default(),
                next_draft: TensorHandle::default(),
                next_draft_scores: None,
                _map: None,
            },
            readback: SpecCapturedReadback::Host(readback.map(Box::new)),
            inputs: SpecStepInputs {
                batch_size: 2,
                k: 3,
                next_k: 3,
                draft_tokens: smallvec::smallvec![smallvec::smallvec![0; 3]; 2],
                sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(
                    &ReadyBatch::default(),
                ),
                per_row: None,
            },
            prev_to_curr: vec![1, 0],
            rows: vec![0, 1],
            launched_rows: 2,
            _feed_map: None,
            _tensors: Vec::new(),
            _splits: Vec::new(),
            eager_inputs: None,
        }
    }

    fn outputs(base: i64) -> SpecStepOutputs {
        SpecStepOutputs {
            num_accepted: smallvec::smallvec![1, 2],
            next_tokens: smallvec::smallvec![base, base + 1],
            next_draft_tokens: smallvec::smallvec![
                (base..base + 3).collect(),
                (base + 10..base + 13).collect()
            ],
            next_draft_scores: None,
            verify_lengths: None,
            replayed_captured: false,
        }
    }

    /// A retire that fails does so only after the step's event synchronized:
    /// the scheduler frees the abandoned rows' pages once it returns.
    #[test]
    fn a_failed_retire_comes_after_the_sync() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let mut ex = wired_adapter();
        let state = in_flight(&mut rt, 0, None, Err(SpecStepError::BackendUnavailable));
        assert!(ex.retire_overlap(&mut rt, Box::new(state)).is_err());
        assert_eq!(rt.execution_order(), ["record", "synchronize"]);
    }

    /// A fed step verified the drafts the feed scattered from the step before
    /// it, row-mapped, not the host's placeholders; its retire reports those.
    /// Drafts from any other step are refused rather than reported.
    #[test]
    fn a_fed_retire_reports_the_drafts_the_feed_verified() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let mut ex = wired_adapter();
        let first = in_flight(&mut rt, 4, None, Ok(outputs(100)));
        ex.retire_overlap(&mut rt, Box::new(first))
            .expect("retires");
        let second = in_flight(&mut rt, 5, Some(4), Ok(outputs(200)));
        let (out, verified) = ex
            .retire_overlap(&mut rt, Box::new(second))
            .expect("retires");
        // Rows swapped places between the steps.
        assert_eq!(verified.draft_tokens[0].as_slice(), [110, 111, 112]);
        assert_eq!(verified.draft_tokens[1].as_slice(), [100, 101, 102]);
        assert_eq!(out.next_tokens.as_slice(), [200, 201]);

        let stale = in_flight(&mut rt, 7, Some(6), Ok(outputs(300)));
        assert!(matches!(
            ex.retire_overlap(&mut rt, Box::new(stale)),
            Err(SpecStepError::BackendUnavailable)
        ));
    }

    /// A fed step that verified fewer drafts than the step before proposed
    /// reports the leading ones the feed scattered, and still reads back K
    /// proposals for the next step.
    #[test]
    fn a_narrow_fed_retire_reports_the_leading_drafts() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let mut ex = wired_adapter();
        let first = in_flight(&mut rt, 4, None, Ok(outputs(100)));
        ex.retire_overlap(&mut rt, Box::new(first))
            .expect("retires");
        let mut second = in_flight(&mut rt, 5, Some(4), Ok(outputs(200)));
        second.inputs.k = 2;
        second.inputs.draft_tokens = smallvec::smallvec![smallvec::smallvec![0; 2]; 2];
        let (out, verified) = ex
            .retire_overlap(&mut rt, Box::new(second))
            .expect("retires");
        assert_eq!(verified.draft_tokens[0].as_slice(), [110, 111]);
        assert_eq!(verified.draft_tokens[1].as_slice(), [100, 101]);
        assert_eq!(out.next_draft_tokens[0].as_slice(), [200, 201, 202]);
    }

    /// Laguna S-2.1's `DFlash` graph's block of 8 verifies K = 7, and at one
    /// device the graph takes the two target groups, the drafter's, then the
    /// spec tail, and no signal buffer.
    #[test]
    fn laguna_dflash_lays_out_its_one_device_graph() {
        assert_eq!(
            validate_block_spec_adapter_config(&LAGUNA_BLOCK_SPEC, 3, 7, Some(BLOCK), false, false),
            Ok(())
        );
        let l = BlockSlotLayout::new(&BlockGraphShape::of(
            &LAGUNA_BLOCK_SPEC,
            1,
            false,
            &engine_core::test_models::windowed_full_hybrid_with_block_drafter(),
        ));
        assert_eq!(l.kv_group_start.as_slice(), [3, 11, 19]);
        assert_eq!((l.draft_tokens, l.total_slots), (27, 37));
        assert_eq!(l.signal_buffer, None);
    }

    /// At TP1 the fused Laguna S-2.1 graph's GPU export takes the two target
    /// groups and the drafter's, each with its mixed-step split record, then
    /// the spec tail with the bitmask triple: 40 inputs, no signal buffer.
    #[test]
    fn the_laguna_tp1_layout_matches_the_exported_spec_mef() {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../engine-core/tests/testdata/laguna_s_2_1_tp1_dflash_spec_input_spec.json"
        ))
        .expect("fixture parses");
        let split = engine_core::mixed_step_split::sidecar_declares_mixed_step_split(&manifest);
        assert!(split, "the export declares the mixed-step split record");
        let params = engine_core::test_models::windowed_full_hybrid_with_block_drafter();
        let shape = BlockGraphShape::of(&LAGUNA_BLOCK_SPEC, 1, false, &params)
            .with_kv_mixed_step_split(MixedStepSplitInputs::for_kv_leaves(split));
        let l = BlockSlotLayout::new(&shape);
        assert_eq!(l.kv_group_start.as_slice(), [3, 12, 21]);
        assert_eq!(
            (l.draft_tokens, l.device_bitmask_scratch, l.total_slots),
            (30, 39, 40)
        );
        assert_eq!(l.signal_buffer, None);
        assert_eq!(check_block_spec_inputs(&manifest, &shape), Ok(()));
        assert_eq!(check_block_spec_kv_axes(&manifest, &shape, &params), Ok(()));
        // A spec MEF exported with another head width for a target group is
        // refused by name.
        let mut padded = manifest.clone();
        let slot = l.kv_slot(0, 0, kv_field::BLOCKS);
        let head_dim = padded["inputs"][slot]["shape"][5].clone();
        padded["inputs"][slot]["shape"][5] =
            (head_dim.as_u64().expect("a static head_dim") * 2).into();
        let message = check_block_spec_kv_axes(&padded, &shape, &params)
            .expect_err("another head_dim")
            .to_string();
        assert!(message.contains("head_dim"), "{message}");
        // Every record binds at the four entries this export declares.
        let mut bound = shape.clone();
        assert_eq!(
            bind_block_spec_dispatch_schemas(&manifest, &mut bound),
            Ok(())
        );
        for record in &bound.kv_records {
            assert_eq!(record.dispatch, DispatchMetadataSchema::split_k());
        }
    }

    /// FA4 sizes Laguna S-2.1's split from the bound a capture bakes, so the
    /// key carries it: at one row the full group (48 query heads, no window)
    /// launches 2 partitions below 1,536 keys and 3 from there, and warmup
    /// cuts its band there. The windowed groups stay at 2, and from two rows
    /// nothing splits.
    #[test]
    fn laguna_captures_key_the_split_fa4_picks() {
        let mut ex = BlockSpecStepExecutor::new_unavailable();
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            100_352,
            100_352,
            3072,
            1,
        );
        let shape = BlockGraphShape::of(
            &LAGUNA_BLOCK_SPEC,
            1,
            false,
            &engine_core::test_models::windowed_full_hybrid_with_block_drafter(),
        );
        ex.configure(8, 8, 0, shape, 128, None);
        let at = |batch, len| ex.capture_split_at(batch, len, 7, 148).into_vec();
        // The verified bound is the cache plus the active token and 7 drafts.
        assert_eq!(at(1, 1_000), [2, 2, 2]);
        assert_eq!(at(1, 1_527), [2, 2, 2]);
        assert_eq!(at(1, 1_528), [2, 3, 2]);
        assert_eq!(at(1, 200_000), [2, 3, 2]);
        for len in [1, 1_528, 200_000] {
            assert_eq!(at(2, len), [1, 1, 1]);
            assert_eq!(at(128, len), [1, 1, 1]);
        }
        assert_eq!(
            ex.fa4_splits(1, 7, 1_535, 148).expect("ported").into_vec(),
            [2, 2, 2]
        );
    }

    /// A drafter trained on an 8-wide block that leaves its anchor row
    /// undrafted verifies `K + 1 <= 8` of it; each other precondition names
    /// itself.
    #[test]
    fn adapter_config_gate_names_each_missing_precondition() {
        for k in [3, 7] {
            assert_eq!(
                validate_block_spec_adapter_config(
                    &SYNTHETIC_BLOCK_SPEC,
                    3,
                    k,
                    Some(8),
                    false,
                    false
                ),
                Ok(())
            );
        }
        let refusals = [
            (
                validate_block_spec_adapter_config(
                    &SYNTHETIC_BLOCK_SPEC,
                    3,
                    0,
                    Some(8),
                    false,
                    false,
                ),
                "> 0",
            ),
            (
                validate_block_spec_adapter_config(
                    &SYNTHETIC_BLOCK_SPEC,
                    3,
                    8,
                    Some(8),
                    false,
                    false,
                ),
                "K + 1 = 9",
            ),
            (
                validate_block_spec_adapter_config(&SYNTHETIC_BLOCK_SPEC, 3, 7, None, false, false),
                "trained block",
            ),
            (
                validate_block_spec_adapter_config(
                    &SYNTHETIC_BLOCK_SPEC,
                    1,
                    7,
                    Some(8),
                    false,
                    false,
                ),
                "got 1",
            ),
            (
                validate_block_spec_adapter_config(
                    &SYNTHETIC_BLOCK_SPEC,
                    3,
                    7,
                    Some(8),
                    false,
                    true,
                ),
                "has no state-pool inputs",
            ),
        ];
        for (result, needle) in refusals {
            let err = result.expect_err(needle);
            assert!(err.contains(needle), "{err}");
        }
    }

    /// A drafter that samples its anchor slot proposes its whole block: a
    /// block of 3 proposes 3 and verifies 4 rows, so K = 3 is the trained
    /// width, not one past it, and K = 4 is the first refusal.
    #[test]
    fn an_anchor_sampling_drafter_proposes_the_whole_block() {
        let gate = |k| {
            validate_block_spec_adapter_config(&SYNTHETIC_BLOCK_SPEC, 5, k, Some(3), true, false)
        };
        assert_eq!(gate(3), Ok(()), "a block of 3 yields 3 proposals");
        assert_eq!(gate(1), Ok(()), "a shorter verify width still fits");
        let err = gate(4).expect_err("past the block");
        assert!(
            err.contains("more than the block of 3 proposes: 3")
                && err.contains("samples its anchor slot"),
            "{err}"
        );
        // The same block without anchor sampling proposes two, which is what
        // the coupled rule refuses.
        let err =
            validate_block_spec_adapter_config(&SYNTHETIC_BLOCK_SPEC, 5, 3, Some(3), false, false)
                .expect_err("no anchor proposal");
        assert!(err.contains("proposes: 2"), "{err}");
    }
}

#[cfg(test)]
#[path = "block_spec_unified_tests.rs"]
mod unified_tests;
