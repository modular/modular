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
//! Input slots of MiniMax-M3.1's fused `DSpark` graph
//! (`UnifiedDSparkMiniMaxM3SparseForConditionalGeneration`, submodel
//! [`SUBMODEL`]).
//!
//! MAX orders the graph's inputs by `build_spec_decode_input_types` for M3's
//! spec (distributed, vision, thinking phase, structured output) with the
//! indexer score scratch as the leading group. That is neither the base M3
//! layout nor the `MiMo` block graph's, so the slots are derived here from the
//! device count and checked twice: against the graph staged by
//! `//max/mach/tools/gen-mef:record_m31_dspark_contract`
//! (`tests/testdata/m31_dspark_contract.json`), and at startup against the
//! export's input-spec sidecar ([`check_inputs`]).
//!
//! Each KV group carries eight inputs per device: the base record's seven
//! plus `draft_attention_dispatch_metadata`, which every leaf declares once
//! the KV params name a speculative method. The target's two groups use M3's
//! device-resident `[batch_size, max_cache_valid_len]` dispatch record; the
//! drafter's group uses the host split-K record `[bs, q_max, np, max_cache]`.
//!
//! Under a packed NVFP4 KV cache (`kv_cache_format float4_e2m1fn`) the
//! target's two groups hold `uint8` values and each record gains
//! [`KV_SCALE_SLOTS`] inputs between `page_stride` and the dispatch records:
//! the `float8_e4m3fn` scale pages, their page stride and their page table.
//! The drafter's group is unchanged.
//!
//! On an export whose sidecar declares it, every KV record ends with its
//! mixed-step split record ([`DsparkSlots::kv_mixed_step_split`]).

use crate::{
    mixed_step_split::sidecar_declares_mixed_step_split,
    sampled_proposals::{ProbsLayout, declares_sampled_proposals},
    slot_map_check::{SlotExpectation, SlotMapError, check_slot_map},
};

/// The `target_kv_dtype` of a packed NVFP4 cache: its values are `uint8`.
pub const PACKED_KV_DTYPE: &str = "uint8";

/// The fused graph's name inside the spec MEF
/// (`minimax_m3_dspark.model.GRAPH_NAME`).
pub const SUBMODEL: &str = "dspark_minimax_m3_graph";

/// Inputs per KV group and device, without scales.
pub const KV_SLOTS_PER_GROUP: usize = 8;

/// Inputs a packed NVFP4 group's record adds.
pub const KV_SCALE_SLOTS: usize = 3;

/// Fields of the scales a packed group's record carries, in order.
pub const KV_SCALE_FIELDS: [&str; KV_SCALE_SLOTS] =
    ["kv_scales", "scales_page_stride", "scales_lookup_table"];

/// Index into [`KV_FIELDS`] of the first field after the scales: the scales
/// sit between `page_stride` and `attention_dispatch_metadata`.
const KV_SCALES_AT: usize = 6;

/// Groups of the target, which a packed cache gives scales; the drafter's
/// cache stays bf16 whatever the target stores.
const TARGET_KV_GROUPS: usize = 2;

/// The KV groups in signature order: the target's sparse cache, its
/// index-K cache, then the drafter's.
pub const KV_GROUPS: [&str; 3] = ["target.sparse", "target.sparse_indexer", "draft"];

/// The drafter's KV group, the last.
pub const DRAFT_KV_GROUP: usize = 2;

/// Fields of one KV group's per-device record, in order.
pub const KV_FIELDS: [&str; KV_SLOTS_PER_GROUP] = [
    "kv_blocks",
    "cache_lengths",
    "lookup_table",
    "max_prompt_length",
    "max_cache_length",
    "page_stride",
    "attention_dispatch_metadata",
    "draft_attention_dispatch_metadata",
];

/// Where an input lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Cpu,
    Gpu(usize),
}

/// Whether the graph reads an input as a value or writes it in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Tensor,
    Buffer,
}

/// One input the graph declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedInput {
    /// The recorder's name, e.g. `kv.draft[1].cache_lengths`.
    pub name: String,
    /// The field name alone, for slot-map errors.
    pub field: &'static str,
    pub kind: Kind,
    /// MAX dtype spelling without the `DType.` prefix.
    pub dtype: &'static str,
    pub placement: Placement,
}

/// The fused graph's slot indices at `n_devices` tensor-parallel shards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsparkSlots {
    pub n_devices: usize,
    pub indexer_score_scratch: usize,
    pub tokens: usize,
    pub image_embeddings: usize,
    pub image_token_indices: usize,
    pub input_row_offsets: usize,
    pub host_input_row_offsets: usize,
    pub return_n_logits: usize,
    pub data_parallel_splits: usize,
    pub signal_buffer: usize,
    pub kv_group_start: [usize; 3],
    /// Whether the target's groups are packed NVFP4, each with
    /// [`KV_SCALE_SLOTS`] more inputs per device.
    pub packed_kv: bool,
    pub batch_context_lengths: usize,
    pub ep_atomic_counters: Option<usize>,
    pub ep_pointer_tensors: Option<usize>,
    /// The first of one EPLB expert-load tally per device, after the pointer
    /// tables, in an export that counts ([`counts_expert_load`]).
    pub eplb_expert_load: Option<usize>,
    pub draft_tokens: usize,
    /// `draft_probs_full`, declared by a sampled-proposal export: the
    /// distribution each draft was drawn from, `[batch, K, vocab]`. Under
    /// [`ProbsLayout::PerReplica`] it is [`Self::draft_probs_count`] slots,
    /// one per replica, and this is the first.
    pub draft_probs: Option<usize>,
    /// Where the distributions live; `None` without sampled proposals.
    pub probs_layout: Option<ProbsLayout>,
    pub seed: usize,
    pub temperature: usize,
    pub top_k: usize,
    pub max_k: usize,
    pub top_p: usize,
    pub min_top_p: usize,
    pub in_thinking_phase: usize,
    /// The first of the per-row verify pair, `draft_scores` then
    /// `draft_score_coeffs`, declared by a per-row export; `None` otherwise.
    pub draft_scores: Option<usize>,
    pub pinned_bitmask: usize,
    pub bitmask_wait_payload: usize,
    pub device_bitmask_scratch: usize,
    /// The per-row width read's `merged_rows` host marker, declared by a
    /// per-row export after the bitmask triple: a zeroed `uint8` extent on
    /// gpu 0 whose length pins the merged rows. `None` without per-row.
    pub merged_rows: Option<usize>,
    /// Whether every KV record ends with its CPU `uint32[7]` mixed-step
    /// split record.
    pub kv_mixed_step_split: bool,
    pub total: usize,
}

impl DsparkSlots {
    #[must_use]
    pub fn new(n_devices: usize) -> Self {
        Self::with_ep(n_devices, false)
    }

    #[must_use]
    pub fn with_ep(n_devices: usize, expert_parallel: bool) -> Self {
        Self::with_layout(n_devices, expert_parallel, false)
    }

    /// The slots of an export with or without EP, and with argmax or sampled
    /// draft proposals.
    #[must_use]
    pub fn with_layout(n_devices: usize, expert_parallel: bool, sampled_proposals: bool) -> Self {
        Self::with_kv_layout(n_devices, expert_parallel, sampled_proposals, false)
    }

    /// [`Self::with_layout`] for an export whose target KV cache is packed
    /// NVFP4 (`packed_kv`) or not.
    #[must_use]
    pub fn with_kv_layout(
        n_devices: usize,
        expert_parallel: bool,
        sampled_proposals: bool,
        packed_kv: bool,
    ) -> Self {
        Self::with_probs_layout(
            n_devices,
            expert_parallel,
            sampled_proposals.then_some(ProbsLayout::Device0),
            packed_kv,
        )
    }

    /// [`Self::with_kv_layout`] with the proposal distributions' layout named:
    /// `None` for an argmax export.
    ///
    /// # Panics
    /// If a per-replica layout names a replica count that does not divide
    /// `n_devices`.
    #[must_use]
    pub fn with_probs_layout(
        n_devices: usize,
        expert_parallel: bool,
        probs_layout: Option<ProbsLayout>,
        packed_kv: bool,
    ) -> Self {
        Self::build(
            n_devices,
            expert_parallel,
            probs_layout,
            packed_kv,
            false,
            false,
            false,
        )
    }

    /// [`Self::with_probs_layout`] for an EP export that counts EPLB expert
    /// load (`counts`) or not.
    ///
    /// # Panics
    /// As [`Self::with_probs_layout`].
    #[must_use]
    pub fn with_expert_load(
        n_devices: usize,
        expert_parallel: bool,
        probs_layout: Option<ProbsLayout>,
        packed_kv: bool,
        counts: bool,
    ) -> Self {
        Self::build(
            n_devices,
            expert_parallel,
            probs_layout,
            packed_kv,
            false,
            counts,
            false,
        )
    }

    #[allow(
        clippy::fn_params_excessive_bools,
        reason = "each flag adds or widens a run of graph inputs"
    )]
    fn build(
        n_devices: usize,
        expert_parallel: bool,
        probs_layout: Option<ProbsLayout>,
        packed_kv: bool,
        kv_mixed_step_split: bool,
        counts: bool,
        per_row: bool,
    ) -> Self {
        let nd = n_devices.max(1);
        if let Some(ProbsLayout::PerReplica { replicas }) = probs_layout {
            assert!(
                replicas > 0 && nd.is_multiple_of(replicas),
                "{replicas} replicas do not divide {nd} devices"
            );
        }
        let width = |group: usize| Self::group_width(packed_kv, kv_mixed_step_split, group);
        let mut next = 0usize;
        let mut take = |width: usize| {
            let start = next;
            next += width;
            start
        };
        let indexer_score_scratch = take(nd);
        let tokens = take(1);
        let image_embeddings = take(nd);
        let image_token_indices = take(nd);
        let input_row_offsets = take(1);
        let host_input_row_offsets = take(1);
        let return_n_logits = take(1);
        let data_parallel_splits = take(1);
        let signal_buffer = take(nd);
        let kv_group_start = [
            take(nd * width(0)),
            take(nd * width(1)),
            take(nd * width(2)),
        ];
        let batch_context_lengths = take(nd);
        let ep_atomic_counters = expert_parallel.then(|| take(crate::EP_NUM_GROUPS * nd));
        let ep_pointer_tensors = expert_parallel.then(|| take(3 * crate::EP_NUM_GROUPS));
        let eplb_expert_load = (expert_parallel && counts).then(|| take(nd));
        Self {
            n_devices: nd,
            indexer_score_scratch,
            tokens,
            image_embeddings,
            image_token_indices,
            input_row_offsets,
            host_input_row_offsets,
            return_n_logits,
            data_parallel_splits,
            signal_buffer,
            kv_group_start,
            packed_kv,
            batch_context_lengths,
            ep_atomic_counters,
            ep_pointer_tensors,
            eplb_expert_load,
            draft_tokens: take(1),
            draft_probs: probs_layout.map(|layout| take(layout.slots())),
            probs_layout,
            seed: take(1),
            temperature: take(1),
            top_k: take(1),
            max_k: take(1),
            top_p: take(1),
            min_top_p: take(1),
            in_thinking_phase: take(1),
            draft_scores: per_row.then(|| take(2)),
            pinned_bitmask: take(1),
            bitmask_wait_payload: take(1),
            device_bitmask_scratch: take(1),
            merged_rows: per_row.then(|| take(1)),
            kv_mixed_step_split,
            total: take(0),
        }
    }

    /// Slots `draft_probs_full` takes: one, or one per replica.
    #[must_use]
    pub fn draft_probs_count(&self) -> usize {
        self.probs_layout.map_or(0, ProbsLayout::slots)
    }

    /// The same layout with each KV record one slot wider for its split
    /// record, when `declared`.
    #[must_use]
    pub fn with_mixed_step_split(self, declared: bool) -> Self {
        Self::build(
            self.n_devices,
            self.ep_atomic_counters.is_some(),
            self.probs_layout,
            self.packed_kv,
            declared,
            self.eplb_expert_load.is_some(),
            self.draft_scores.is_some(),
        )
    }

    /// The same layout with the KV records' split records when the sidecar
    /// declares them.
    #[must_use]
    pub fn with_declared_mixed_step_split(self, manifest: &serde_json::Value) -> Self {
        self.with_mixed_step_split(sidecar_declares_mixed_step_split(manifest))
    }

    /// The same layout with the per-row verify's score pair, which a
    /// per-row export declares after the thinking flag.
    #[must_use]
    pub fn with_per_row_verify(self) -> Self {
        Self::build(
            self.n_devices,
            self.ep_atomic_counters.is_some(),
            self.probs_layout,
            self.packed_kv,
            self.kv_mixed_step_split,
            self.eplb_expert_load.is_some(),
            true,
        )
    }

    /// The same layout with the score pair when the sidecar declares the
    /// per-row verify.
    #[must_use]
    pub fn with_declared_per_row_verify(self, manifest: &serde_json::Value) -> Self {
        if crate::config::sidecar_per_row_verify(manifest).unwrap_or(false) {
            self.with_per_row_verify()
        } else {
            self
        }
    }

    /// Inputs in one device's record of `group`.
    fn group_width(packed_kv: bool, kv_mixed_step_split: bool, group: usize) -> usize {
        let scales = if packed_kv && group < TARGET_KV_GROUPS {
            KV_SCALE_SLOTS
        } else {
            0
        };
        KV_SLOTS_PER_GROUP + scales + usize::from(kv_mixed_step_split)
    }

    /// The pool leaf holding contract group `group`'s values. The registry
    /// lists the target's groups, then their scales groups under a packed
    /// cache ([`ModelParams::pack_kv_cache_fp4`]), then the drafter's, so the
    /// drafter's leaf moves past the scales.
    ///
    /// [`ModelParams::pack_kv_cache_fp4`]: crate::config::ModelParams::pack_kv_cache_fp4
    #[must_use]
    pub fn pool_leaf(&self, group: usize) -> usize {
        if group == DRAFT_KV_GROUP && self.packed_kv {
            DRAFT_KV_GROUP + TARGET_KV_GROUPS
        } else {
            group
        }
    }

    /// Pool leaves the registry declares for this graph: one per contract
    /// group, plus the target's scales leaves under a packed cache.
    #[must_use]
    pub fn pool_leaves(&self) -> usize {
        self.pool_leaf(DRAFT_KV_GROUP) + 1
    }

    /// The pool leaf holding `group`'s scales, for a packed target group.
    #[must_use]
    pub fn scales_leaf(&self, group: usize) -> Option<usize> {
        (self.packed_kv && group < TARGET_KV_GROUPS).then_some(TARGET_KV_GROUPS + group)
    }

    /// Inputs in one device's record of `group`, scales included.
    #[must_use]
    pub fn kv_group_width(&self, group: usize) -> usize {
        Self::group_width(self.packed_kv, self.kv_mixed_step_split, group)
    }

    /// Whether `group`'s record carries scales.
    fn scaled(&self, group: usize) -> bool {
        self.packed_kv && group < TARGET_KV_GROUPS
    }

    /// Slot of `group`'s split record on `device`, last in its record, or
    /// `None` for an export without the records.
    #[must_use]
    pub fn mixed_step_split_slot(&self, group: usize, device: usize) -> Option<usize> {
        self.kv_mixed_step_split
            .then(|| self.kv_group_start[group] + (device + 1) * self.kv_group_width(group) - 1)
    }

    /// Slot of `group`'s record on `device`, field `offset` of [`KV_FIELDS`].
    /// A packed group's fields from the dispatch record on sit
    /// [`KV_SCALE_SLOTS`] later than the unscaled layout puts them, so the
    /// same offsets name the same fields whatever the format.
    #[must_use]
    pub fn kv_slot(&self, group: usize, device: usize, offset: usize) -> usize {
        let shift = if self.scaled(group) && offset >= KV_SCALES_AT {
            KV_SCALE_SLOTS
        } else {
            0
        };
        self.kv_group_start[group] + device * self.kv_group_width(group) + offset + shift
    }

    /// Slot of `group`'s scale input `field` of [`KV_SCALE_FIELDS`] on
    /// `device`, or `None` for a group without scales.
    #[must_use]
    pub fn kv_scale_slot(&self, group: usize, device: usize, field: usize) -> Option<usize> {
        (self.scaled(group) && field < KV_SCALE_SLOTS).then(|| {
            self.kv_group_start[group] + device * self.kv_group_width(group) + KV_SCALES_AT + field
        })
    }

    /// Every input in slot order. `target_kv_dtype` is the target's main
    /// cache dtype (`--kv-cache-dtype`); the index-K and drafter caches are
    /// bf16 whatever it is, except that a packed NVFP4 target
    /// ([`Self::packed_kv`]) packs the index-K cache too.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn expected_inputs(&self, target_kv_dtype: &'static str) -> Vec<ExpectedInput> {
        let nd = self.n_devices;
        let mut out = Vec::with_capacity(self.total);
        let mut push = |name: String, field, kind, dtype, placement| {
            out.push(ExpectedInput {
                name,
                field,
                kind,
                dtype,
                placement,
            });
        };
        let gpu0 = Placement::Gpu(0);
        for d in 0..nd {
            push(
                format!("indexer_score_scratch[{d}]"),
                "indexer_score_scratch",
                Kind::Buffer,
                "float32",
                Placement::Gpu(d),
            );
        }
        push("tokens".into(), "tokens", Kind::Tensor, "int64", gpu0);
        for d in 0..nd {
            push(
                format!("image_embeddings[{d}]"),
                "image_embeddings",
                Kind::Tensor,
                "bfloat16",
                Placement::Gpu(d),
            );
        }
        for d in 0..nd {
            push(
                format!("image_token_indices[{d}]"),
                "image_token_indices",
                Kind::Tensor,
                "int32",
                Placement::Gpu(d),
            );
        }
        for (name, dtype, placement) in [
            ("input_row_offsets", "uint32", gpu0),
            ("host_input_row_offsets", "uint32", Placement::Cpu),
            ("return_n_logits", "int64", Placement::Cpu),
            ("data_parallel_splits", "int64", Placement::Cpu),
        ] {
            push(name.into(), name, Kind::Tensor, dtype, placement);
        }
        for d in 0..nd {
            push(
                format!("signal_buffer[{d}]"),
                "signal_buffer",
                Kind::Buffer,
                "uint8",
                Placement::Gpu(d),
            );
        }
        for (g, group) in KV_GROUPS.iter().enumerate() {
            let blocks = match (g, self.packed_kv) {
                (0, false) => target_kv_dtype,
                (0 | 1, true) => "uint8",
                _ => "bfloat16",
            };
            for d in 0..nd {
                let gpu = Placement::Gpu(d);
                // M3's MSA groups stage their dispatch record on the device;
                // the drafter's MHA group keeps the host split-K record.
                let dispatch = if g == DRAFT_KV_GROUP {
                    Placement::Cpu
                } else {
                    gpu
                };
                let mut fields: Vec<(&'static str, Kind, &'static str, Placement)> = vec![
                    (KV_FIELDS[0], Kind::Buffer, blocks, gpu),
                    (KV_FIELDS[1], Kind::Tensor, "uint32", gpu),
                    (KV_FIELDS[2], Kind::Tensor, "uint32", gpu),
                    (KV_FIELDS[3], Kind::Tensor, "uint32", Placement::Cpu),
                    (KV_FIELDS[4], Kind::Tensor, "uint32", Placement::Cpu),
                    (KV_FIELDS[5], Kind::Tensor, "int64", Placement::Cpu),
                ];
                if self.scaled(g) {
                    fields.extend([
                        (KV_SCALE_FIELDS[0], Kind::Buffer, "float8_e4m3fn", gpu),
                        (KV_SCALE_FIELDS[1], Kind::Tensor, "int64", Placement::Cpu),
                        (KV_SCALE_FIELDS[2], Kind::Tensor, "uint32", gpu),
                    ]);
                }
                fields.extend([
                    (KV_FIELDS[6], Kind::Tensor, "int64", dispatch),
                    (KV_FIELDS[7], Kind::Tensor, "int64", dispatch),
                ]);
                if self.kv_mixed_step_split {
                    fields.push(("mixed_step_split", Kind::Tensor, "uint32", Placement::Cpu));
                }
                for (field, kind, dtype, placement) in fields {
                    push(
                        format!("kv.{group}[{d}].{field}"),
                        field,
                        kind,
                        dtype,
                        placement,
                    );
                }
            }
        }
        for d in 0..nd {
            push(
                format!("batch_context_length[{d}]"),
                "batch_context_length",
                Kind::Tensor,
                "uint32",
                Placement::Cpu,
            );
        }
        if self.ep_atomic_counters.is_some() {
            for group in 0..crate::EP_NUM_GROUPS {
                for d in 0..nd {
                    push(
                        format!("ep_input[{}]", group * nd + d),
                        "ep_atomic_counters",
                        Kind::Buffer,
                        "int32",
                        Placement::Gpu(d),
                    );
                }
            }
            for i in 0..3 * crate::EP_NUM_GROUPS {
                push(
                    format!("ep_input[{}]", crate::EP_NUM_GROUPS * nd + i),
                    "ep_pointer_tensors",
                    Kind::Tensor,
                    "uint64",
                    Placement::Cpu,
                );
            }
        }
        if self.eplb_expert_load.is_some() {
            for d in 0..nd {
                push(
                    format!("ep_input[{}]", crate::EP_NUM_GROUPS * (nd + 3) + d),
                    "eplb_expert_load",
                    Kind::Buffer,
                    "uint64",
                    Placement::Gpu(d),
                );
            }
        }
        push(
            "draft_tokens".into(),
            "draft_tokens",
            Kind::Tensor,
            "int64",
            gpu0,
        );
        match self.probs_layout {
            None => {}
            Some(ProbsLayout::Device0) => push(
                "draft_probs_full".into(),
                "draft_probs_full",
                Kind::Tensor,
                "float32",
                gpu0,
            ),
            Some(layout @ ProbsLayout::PerReplica { replicas }) => {
                for replica in 0..replicas {
                    push(
                        format!("draft_probs_full[{replica}]"),
                        "draft_probs_full",
                        Kind::Tensor,
                        "float32",
                        Placement::Gpu(layout.leader(replica, nd)),
                    );
                }
            }
        }
        for (name, kind, dtype, placement) in [
            ("seed", Kind::Tensor, "uint64", gpu0),
            ("temperature", Kind::Tensor, "float32", gpu0),
            ("top_k", Kind::Tensor, "int64", gpu0),
            ("max_k", Kind::Tensor, "int64", Placement::Cpu),
            ("top_p", Kind::Tensor, "float32", gpu0),
            ("min_top_p", Kind::Tensor, "float32", Placement::Cpu),
            ("in_thinking_phase", Kind::Tensor, "bool", gpu0),
        ] {
            push(name.into(), name, kind, dtype, placement);
        }
        if self.draft_scores.is_some() {
            // The per-row verify pair: the previous step's scores and the
            // calibrator's coefficients, both float32 on gpu 0.
            push(
                "draft_scores".into(),
                "draft_scores",
                Kind::Tensor,
                "float32",
                gpu0,
            );
            push(
                "draft_score_coeffs".into(),
                "draft_score_coeffs",
                Kind::Tensor,
                "float32",
                gpu0,
            );
        }
        for (name, kind, dtype, placement) in [
            ("pinned_bitmask", Kind::Tensor, "int32", Placement::Cpu),
            (
                "bitmask_wait_payload",
                Kind::Buffer,
                "int64",
                Placement::Cpu,
            ),
            ("device_bitmask_scratch", Kind::Buffer, "int32", gpu0),
        ] {
            push(name.into(), name, kind, dtype, placement);
        }
        if self.merged_rows.is_some() {
            // Host marker for the per-row width read: only its shape pins
            // the merged rows, so the bytes stay zeroed.
            push(
                "merged_rows".into(),
                "merged_rows",
                Kind::Tensor,
                "uint8",
                gpu0,
            );
        }
        debug_assert_eq!(out.len(), self.total);
        out
    }
}

/// The input count an export's sidecar declares.
fn declared_inputs(manifest: &serde_json::Value) -> Option<usize> {
    manifest
        .get("num_inputs")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
}

/// Where the export keeps its proposal distributions: `None` for argmax
/// proposals, else the layout its sidecar records
/// (`m31_dspark_contract.draft_probs_layout` and `draft_probs_replicas`,
/// absent on a device-0 export).
///
/// # Errors
/// A layout this adapter does not know, or a per-replica layout without a
/// usable replica count.
pub fn declared_probs_layout(
    manifest: &serde_json::Value,
    n_devices: usize,
) -> Result<Option<ProbsLayout>, SlotMapError> {
    let contract = manifest.get("m31_dspark_contract");
    let field = |name| contract.and_then(|c| c.get(name));
    let layout = field("draft_probs_layout").and_then(serde_json::Value::as_str);
    if !declares_sampled_proposals(manifest) {
        return match layout {
            None => Ok(None),
            Some(layout) => Err(SlotMapError::Unreadable(format!(
                "the spec MEF records draft_probs_layout {layout:?} without sampled proposals"
            ))),
        };
    }
    match layout {
        None | Some("device0") => Ok(Some(ProbsLayout::Device0)),
        Some("replica") => {
            let replicas = field("draft_probs_replicas")
                .and_then(serde_json::Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n >= 2 && n_devices.is_multiple_of(n))
                .ok_or_else(|| {
                    SlotMapError::Unreadable(format!(
                        "the spec MEF's per-replica draft_probs_replicas {:?} does not split \
                         {n_devices} device(s) into replicas",
                        field("draft_probs_replicas")
                    ))
                })?;
            Ok(Some(ProbsLayout::PerReplica { replicas }))
        }
        Some(other) => Err(SlotMapError::Unreadable(format!(
            "the spec MEF records draft_probs_layout {other:?}; this engine knows \
             \"device0\" and \"replica\""
        ))),
    }
}

/// Whether the export counts EPLB expert load: `gen_mef` records it in the
/// contract (`m31_dspark_contract.eplb_expert_load`) for a profiled EP export.
#[must_use]
pub fn counts_expert_load(manifest: &serde_json::Value) -> bool {
    manifest
        .get("m31_dspark_contract")
        .and_then(|c| c.get("eplb_expert_load"))
        .and_then(serde_json::Value::as_bool)
        == Some(true)
}

/// Checks a spec MEF's input-spec sidecar against the slots the `DSpark`
/// adapter wires: the submodel, the arity, and the dtype at every slot.
///
/// # Errors
/// The first disagreement: another submodel, another arity, or the slots
/// whose dtype differs.
pub fn check_inputs(
    manifest: &serde_json::Value,
    n_devices: usize,
    target_kv_dtype: &'static str,
) -> Result<(), SlotMapError> {
    let submodel = manifest.get("submodel").and_then(serde_json::Value::as_str);
    if submodel != Some(SUBMODEL) {
        return Err(SlotMapError::Unreadable(format!(
            "the spec MEF exports submodel {submodel:?}, not the MiniMax-M3 DSpark \
             graph {SUBMODEL:?}"
        )));
    }
    let probs_layout = declared_probs_layout(manifest, n_devices)?;
    let contract = |key| {
        manifest
            .get("m31_dspark_contract")
            .and_then(|v| v.get(key))
            .and_then(serde_json::Value::as_u64)
    };
    if let Some(ProbsLayout::PerReplica { replicas }) = probs_layout
        && contract("data_parallel_degree").and_then(|n| usize::try_from(n).ok()) != Some(replicas)
    {
        return Err(SlotMapError::Unreadable(format!(
            "the spec MEF keeps proposal distributions on {replicas} replicas, but its \
             data-parallel degree is {:?}",
            contract("data_parallel_degree")
        )));
    }
    let slots = DsparkSlots::with_expert_load(
        n_devices,
        contract("ep_size").unwrap_or(1) > 1,
        probs_layout,
        target_kv_dtype == PACKED_KV_DTYPE,
        counts_expert_load(manifest),
    )
    .with_declared_mixed_step_split(manifest)
    .with_declared_per_row_verify(manifest);
    let declared = declared_inputs(manifest);
    if declared != Some(slots.total) {
        return Err(SlotMapError::Unreadable(format!(
            "the spec MEF declares {declared:?} inputs; the MiniMax-M3 DSpark graph \
             has {} at {n_devices} device(s)",
            slots.total
        )));
    }
    let expectations: Vec<SlotExpectation> = slots
        .expected_inputs(target_kv_dtype)
        .into_iter()
        .enumerate()
        .map(|(slot, input)| SlotExpectation {
            slot,
            dtype: input.dtype,
            field: input.field,
        })
        .collect();
    check_slot_map(manifest, &expectations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_contiguous_and_device_major_within_a_group() {
        let s = DsparkSlots::new(2);
        assert_eq!(s.tokens, 2);
        assert_eq!(s.signal_buffer, 11);
        assert_eq!(s.kv_group_start, [13, 29, 45]);
        assert_eq!(s.kv_slot(DRAFT_KV_GROUP, 1, 6), 59);
        assert_eq!(s.batch_context_lengths, 61);
        assert_eq!(s.total, 74);
        assert_eq!(s.expected_inputs("float8_e4m3fn").len(), 74);
        let sampled = DsparkSlots::with_layout(2, false, true);
        assert_eq!(sampled.draft_probs, Some(s.draft_tokens + 1));
        assert_eq!(sampled.seed, s.seed + 1);
        assert_eq!(sampled.total, 75);
        let inputs = sampled.expected_inputs("float8_e4m3fn");
        assert_eq!(inputs[s.draft_tokens + 1].field, "draft_probs_full");
        assert_eq!(inputs[s.draft_tokens + 1].dtype, "float32");
    }

    /// A per-row export appends the score pair after the thinking flag,
    /// before the bitmask triple, and the merged-rows host marker after
    /// the bitmask triple, mirroring the graph's input order.
    #[test]
    fn a_per_row_export_appends_the_score_pair_to_the_sampling_tail() {
        let plain = DsparkSlots::new(2);
        let (total, thinking, bitmask) =
            (plain.total, plain.in_thinking_phase, plain.pinned_bitmask);
        let per_row = plain.with_per_row_verify();
        assert_eq!(per_row.total, total + 3);
        let slots = per_row.expected_inputs("float8_e4m3fn");
        let scores = per_row.draft_scores.expect("the per-row pair");
        assert_eq!(slots[scores].field, "draft_scores");
        assert_eq!(slots[scores].dtype, "float32");
        assert_eq!(slots[scores].placement, Placement::Gpu(0));
        assert_eq!(slots[scores + 1].field, "draft_score_coeffs");
        assert_eq!(slots[scores + 1].dtype, "float32");
        assert_eq!(slots[scores + 1].placement, Placement::Gpu(0));
        assert_eq!(scores, thinking + 1);
        assert_eq!(per_row.pinned_bitmask, bitmask + 2);
        // The merged-rows marker follows the bitmask triple: a zeroed
        // uint8 extent on gpu 0 whose length pins the merged rows.
        let merged = per_row.merged_rows.expect("the per-row marker");
        assert_eq!(slots[merged].field, "merged_rows");
        assert_eq!(slots[merged].dtype, "uint8");
        assert_eq!(slots[merged].placement, Placement::Gpu(0));
        assert_eq!(merged, per_row.pinned_bitmask + 3);
        // The per-row layout declares the pair and the marker; the plain
        // one declares neither.
        assert!(DsparkSlots::new(2).draft_scores.is_none());
        assert!(DsparkSlots::new(2).merged_rows.is_none());
    }

    /// A per-replica export takes one distribution input per replica, each on
    /// its replica's leader device, where the device-0 export takes one.
    #[test]
    fn per_replica_proposals_take_one_input_per_leader_device() {
        let one = DsparkSlots::with_layout(8, true, true);
        let per = DsparkSlots::with_probs_layout(
            8,
            true,
            Some(ProbsLayout::PerReplica { replicas: 4 }),
            false,
        );
        assert_eq!(per.draft_probs, one.draft_probs);
        assert_eq!(per.draft_probs_count(), 4);
        assert_eq!(per.seed, one.seed + 3);
        assert_eq!(per.total, one.total + 3);
        let at = per.draft_probs.unwrap();
        let inputs = per.expected_inputs("float8_e4m3fn");
        assert_eq!(inputs.len(), per.total);
        for (replica, device) in [0, 2, 4, 6].into_iter().enumerate() {
            let input = &inputs[at + replica];
            assert_eq!(input.field, "draft_probs_full");
            assert_eq!(input.dtype, "float32");
            assert_eq!(input.placement, Placement::Gpu(device));
        }
        assert_eq!(inputs[per.seed].field, "seed");
    }

    /// A sidecar whose runtime shapes name the proposal mode and whose
    /// contract carries the layout keys.
    fn sidecar(proposal: &str, contract: &serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "runtime_shapes": {"draft_proposal": proposal},
            "m31_dspark_contract": contract,
        })
    }

    #[test]
    fn the_sidecar_names_where_the_distributions_live() {
        let layout = |proposal, contract: serde_json::Value| {
            declared_probs_layout(&sidecar(proposal, &contract), 8)
        };
        let none = serde_json::json!({});
        assert_eq!(layout("argmax", none.clone()).unwrap(), None);
        assert_eq!(layout("sampled", none).unwrap(), Some(ProbsLayout::Device0));
        assert_eq!(
            layout(
                "sampled",
                serde_json::json!({"draft_probs_layout": "device0"})
            )
            .unwrap(),
            Some(ProbsLayout::Device0)
        );
        assert_eq!(
            layout(
                "sampled",
                serde_json::json!({"draft_probs_layout": "replica", "draft_probs_replicas": 8})
            )
            .unwrap(),
            Some(ProbsLayout::PerReplica { replicas: 8 })
        );
        // Without a usable count, an unknown layout, or argmax proposals,
        // the export is refused rather than guessed at.
        for (proposal, contract) in [
            (
                "sampled",
                serde_json::json!({"draft_probs_layout": "replica"}),
            ),
            (
                "sampled",
                serde_json::json!({"draft_probs_layout": "replica", "draft_probs_replicas": 3}),
            ),
            (
                "sampled",
                serde_json::json!({"draft_probs_layout": "shard"}),
            ),
            (
                "argmax",
                serde_json::json!({"draft_probs_layout": "replica"}),
            ),
        ] {
            assert!(
                layout(proposal, contract.clone()).is_err(),
                "{proposal} {contract}"
            );
        }
    }

    #[test]
    fn a_per_replica_export_must_match_the_engines_replicas() {
        let manifest = serde_json::json!({
            "submodel": SUBMODEL,
            "num_inputs": 0,
            "runtime_shapes": {"draft_proposal": "sampled"},
            "m31_dspark_contract": {
                "ep_size": 8,
                "data_parallel_degree": 8,
                "draft_probs_layout": "replica",
                "draft_probs_replicas": 4
            }
        });
        let err = check_inputs(&manifest, 8, "float8_e4m3fn").unwrap_err();
        assert!(err.to_string().contains("4 replicas"), "{err}");
    }

    #[test]
    fn a_packed_target_widens_two_records_and_keeps_the_drafters() {
        let plain = DsparkSlots::new(2);
        let packed = DsparkSlots::with_kv_layout(2, false, false, true);
        assert_eq!(
            [0, 1, 2].map(|g| packed.kv_group_width(g)),
            [11, 11, KV_SLOTS_PER_GROUP]
        );
        // Two devices, two scaled groups, three scale inputs each.
        assert_eq!(packed.kv_group_start, [13, 35, 57]);
        assert_eq!(packed.batch_context_lengths, 73);
        assert_eq!(packed.total, plain.total + 2 * 2 * KV_SCALE_SLOTS);

        // The same field offsets name the same fields in either layout.
        assert_eq!(packed.kv_slot(0, 0, 5), 13 + 5);
        assert_eq!(packed.kv_slot(0, 0, 6), 13 + 6 + KV_SCALE_SLOTS);
        assert_eq!(packed.kv_slot(1, 1, 7), 35 + 11 + 7 + KV_SCALE_SLOTS);
        assert_eq!(packed.kv_slot(DRAFT_KV_GROUP, 1, 6), 57 + 8 + 6);
        assert_eq!(packed.kv_scale_slot(0, 0, 0), Some(13 + 6));
        assert_eq!(packed.kv_scale_slot(1, 1, 2), Some(35 + 11 + 6 + 2));
        assert_eq!(packed.kv_scale_slot(DRAFT_KV_GROUP, 0, 0), None);
        assert_eq!(plain.kv_scale_slot(0, 0, 0), None);

        let inputs = packed.expected_inputs("uint8");
        assert_eq!(inputs.len(), packed.total);
        for group in 0..2 {
            for d in 0..2 {
                let at = |field| &inputs[packed.kv_slot(group, d, field)];
                assert_eq!((at(0).field, at(0).dtype), ("kv_blocks", "uint8"));
                assert_eq!(at(6).field, "attention_dispatch_metadata");
                assert_eq!(at(7).field, "draft_attention_dispatch_metadata");
                let scales: Vec<_> = (0..KV_SCALE_SLOTS)
                    .map(|k| &inputs[packed.kv_scale_slot(group, d, k).unwrap()])
                    .collect();
                assert_eq!(
                    scales
                        .iter()
                        .map(|i| (i.field, i.dtype))
                        .collect::<Vec<_>>(),
                    [
                        ("kv_scales", "float8_e4m3fn"),
                        ("scales_page_stride", "int64"),
                        ("scales_lookup_table", "uint32"),
                    ]
                );
                assert_eq!(scales[0].kind, Kind::Buffer);
                assert_eq!(scales[1].placement, Placement::Cpu);
            }
        }
        let draft = &inputs[packed.kv_slot(DRAFT_KV_GROUP, 0, 0)];
        assert_eq!(draft.dtype, "bfloat16", "the drafter's cache stays bf16");
    }

    #[test]
    fn a_packed_sidecar_is_checked_against_the_packed_layout_only() {
        let manifest = |packed: bool| {
            let slots = DsparkSlots::with_kv_layout(2, false, false, packed);
            let target = if packed { "uint8" } else { "float8_e4m3fn" };
            let inputs: Vec<_> = slots
                .expected_inputs(target)
                .iter()
                .enumerate()
                .map(|(i, input)| serde_json::json!({"index": i, "dtype": format!("DType.{}", input.dtype)}))
                .collect();
            serde_json::json!({"submodel": SUBMODEL, "num_inputs": inputs.len(), "inputs": inputs})
        };
        assert!(check_inputs(&manifest(true), 2, "uint8").is_ok());
        // A dense export served with a packed cache, and the reverse: the
        // input counts differ.
        assert!(check_inputs(&manifest(false), 2, "uint8").is_err());
        assert!(check_inputs(&manifest(true), 2, "float8_e4m3fn").is_err());
    }

    fn sidecar_of(slots: &DsparkSlots, dtype: &'static str) -> serde_json::Value {
        let inputs: Vec<_> = slots
            .expected_inputs(dtype)
            .iter()
            .enumerate()
            .map(|(i, input)| serde_json::json!({"index": i, "dtype": format!("DType.{}", input.dtype)}))
            .collect();
        serde_json::json!({
            "submodel": SUBMODEL,
            "num_inputs": inputs.len(),
            "inputs": inputs,
            "kv_mixed_step_split": slots.kv_mixed_step_split,
            "m31_dspark_contract": {"ep_size": 8},
        })
    }

    #[test]
    fn split_records_end_every_kv_record() {
        let base = DsparkSlots::with_ep(8, true);
        let slots = base.clone().with_mixed_step_split(true);
        assert_eq!(slots.total, base.total + KV_GROUPS.len() * 8);
        assert_eq!(base.clone().with_mixed_step_split(false), base);
        assert_eq!(base.mixed_step_split_slot(0, 0), None);
        let inputs = slots.expected_inputs("float8_e4m3fn");
        for (g, group) in KV_GROUPS.iter().enumerate() {
            for d in 0..8 {
                let slot = slots.mixed_step_split_slot(g, d).unwrap();
                assert_eq!(slot + 1, slots.kv_slot(g, d, 0) + slots.kv_group_width(g));
                let input = &inputs[slot];
                assert_eq!(input.name, format!("kv.{group}[{d}].mixed_step_split"));
                assert_eq!(
                    (input.dtype, input.kind, input.placement),
                    ("uint32", Kind::Tensor, Placement::Cpu)
                );
            }
        }
        // Every other input keeps its name and order.
        let names = |inputs: Vec<ExpectedInput>| -> Vec<String> {
            inputs
                .into_iter()
                .map(|input| input.name)
                .filter(|name| !name.ends_with(".mixed_step_split"))
                .collect()
        };
        assert_eq!(names(inputs), names(base.expected_inputs("float8_e4m3fn")));
    }

    #[test]
    fn split_records_follow_per_replica_distributions() {
        let per = DsparkSlots::with_probs_layout(
            8,
            true,
            Some(ProbsLayout::PerReplica { replicas: 8 }),
            false,
        );
        let split = per.clone().with_mixed_step_split(true);
        assert!(split.kv_mixed_step_split);
        let mut manifest = sidecar_of(&split, "float8_e4m3fn");
        manifest["runtime_shapes"] = serde_json::json!({"draft_proposal": "sampled"});
        manifest["m31_dspark_contract"] = serde_json::json!({
            "ep_size": 8,
            "data_parallel_degree": 8,
            "draft_probs_layout": "replica",
            "draft_probs_replicas": 8
        });
        assert_eq!(per.with_declared_mixed_step_split(&manifest), split);
        check_inputs(&manifest, 8, "float8_e4m3fn").unwrap();
    }

    #[test]
    fn the_sidecar_key_decides_the_split_records() {
        let plain = DsparkSlots::with_ep(8, true);
        let split = plain.clone().with_mixed_step_split(true);
        for slots in [&plain, &split] {
            let manifest = sidecar_of(slots, "float8_e4m3fn");
            assert_eq!(
                &plain.clone().with_declared_mixed_step_split(&manifest),
                slots
            );
            check_inputs(&manifest, 8, "float8_e4m3fn").unwrap();
        }
        // A record slot of the wrong dtype is refused.
        let mut other = sidecar_of(&split, "float8_e4m3fn");
        let slot = split.mixed_step_split_slot(0, 0).unwrap();
        other["inputs"][slot]["dtype"] = "DType.int64".into();
        let err = check_inputs(&other, 8, "float8_e4m3fn").expect_err("not a record");
        assert!(err.to_string().contains("mixed_step_split"), "{err}");
        // Records the sidecar does not declare are refused, whatever the count.
        let mut unnamed = sidecar_of(&split, "float8_e4m3fn");
        unnamed["kv_mixed_step_split"] = false.into();
        assert!(check_inputs(&unnamed, 8, "float8_e4m3fn").is_err());
    }

    fn manifest(n_devices: usize, dtype: &'static str) -> serde_json::Value {
        let mut manifest = sidecar_of(&DsparkSlots::new(n_devices), dtype);
        manifest
            .as_object_mut()
            .expect("an object")
            .remove("m31_dspark_contract");
        manifest
    }

    #[test]
    fn a_sidecar_from_another_graph_or_layout_is_refused() {
        let ok = manifest(2, "float8_e4m3fn");
        assert!(check_inputs(&ok, 2, "float8_e4m3fn").is_ok());
        // A TP1 export served at TP2.
        assert!(matches!(
            check_inputs(&manifest(1, "float8_e4m3fn"), 2, "float8_e4m3fn"),
            Err(SlotMapError::Unreadable(_))
        ));
        // A bf16-KV export served with an fp8 cache.
        assert!(matches!(
            check_inputs(&manifest(2, "bfloat16"), 2, "float8_e4m3fn"),
            Err(SlotMapError::Mismatched(_))
        ));
        let mut other = ok.clone();
        other["submodel"] = "unified_dflash_mimo_v2".into();
        assert!(check_inputs(&other, 2, "float8_e4m3fn").is_err());
        // Two neighbouring inputs swapped.
        let mut swapped = ok;
        let inputs = swapped["inputs"].as_array_mut().expect("array");
        let s = DsparkSlots::new(2);
        inputs[s.kv_slot(0, 0, 1)]["dtype"] = "DType.int64".into();
        let err = check_inputs(&swapped, 2, "float8_e4m3fn").expect_err("swap");
        assert!(err.to_string().contains("cache_lengths"), "{err}");
    }
}
