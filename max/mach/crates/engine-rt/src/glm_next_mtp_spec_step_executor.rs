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
//! Runtime adapter for GLM-5.3-Flash's fused MTP graph
//! (`glm5_next_with_mtp_graph`): TP2 attention with EP2 experts at DP1, and
//! an argmax self-draft from the checkpoint's MTP layer.
//!
//! The graph owns every text forward: a context step (no drafts) prefills the
//! target and seeds the first drafts, and a verify step checks `K` drafts and
//! proposes the next `K`. No other MTP adapter fits it. It reads MLA and
//! indexer records that carry both dispatch records, and the EP tail; like
//! Qwen3.8's (`qwen_mtp_spec_step_executor`) it verifies on the live
//! recurrent pools and records each KDA token's update in the verify ring,
//! folding the accepted prefix into the pools once the count is known. The MTP layer is a twelfth
//! layer of the target's MLA, indexer and tail-ring caches rather than a draft
//! KV group of its own (`model_registry::grow_spec_target_layers`).
//!
//! Context steps run eager; verify steps replay a captured graph when device
//! graph capture is on, keyed on `[rows, draft width, context bound]`
//! (`glm_mtp_shared`): boot captures every batch size at every power-of-two KV
//! bound up to the context limit, and a shape boot could not buy is captured
//! on demand. A captured map stages the bound's extents and partition counts,
//! which the graph bakes, and restages its device inputs, the KDA row-id
//! tables included, into the buffers the graph holds. A capture records the
//! forward without running it, so the replay that follows is the step's only
//! forward, which the live KDA pools need: a verify folds the accepted prefix
//! into them, and a second run would fold it twice. Overlap is not taken.
//!
//! The graph is MAX's `ModuleV3` export (`glm5_next` paired with
//! `mtp_glm5_next`). Its input layout is MAX's canonical spec
//! signature (`max/python/max/pipelines/speculative/spec_input_types.py`),
//! distributed (with the image inputs when the export declares them), whose KV tree is GLM-5.3-Flash's
//! `{mla, indexer, state}` (`glm5_next/state_cache.py`), each leaf
//! device-major; the trace appends the signal buffers after every input.

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use engine_core::{
    CompiledModelHandle, Config, Dtype, ModelHandle, ModelParams, ReadyBatch, RuntimeBridge,
    TensorHandle, TensorMapHandle,
    mixed_step_split::{
        MIXED_STEP_SPLIT_FIELD, MIXED_STEP_SPLIT_SHAPE, MixedStepSplitInputs, declared_record_fits,
        zero_split_records,
    },
    phase,
    phase::Phase,
};
use engine_safetensors::WeightLoader;
use engine_spec_step::{SpecStepError, SpecStepInputs, SpecStepOutputs};
use smallvec::smallvec;
use tracing::info;

use crate::{
    WarmupCapture, dp_spec,
    ep_init::{EP_NUM_POINTER_TABLES, EpHandshake},
    gemma_mtp_spec_step_executor::{
        RuntimeSpecInputs, make_spec_kv_metadata, parse_spec_outputs, refresh_pinned_bitmask,
    },
    glm_mtp_shared::{
        GlmVerifyShape, RETAINED_LAZY_CAPTURES, glm_boot_capture_targets, glm_candidates,
        glm_step_kv_span, mla_verify_partitions,
    },
    graph_input_stager::{DeviceBacking, GraphInputStager, Input, Sent, elements, send_inputs},
    kv_leaves::{KvSrc, RowLeaf, UnifiedKv},
    persistent_input_map::dp_capture_context_bound,
    pinned_host::{BITMASK_FLAG_VALUE, PinnedHost},
    sampler::SampleableMask,
    spec_capture::{
        Attempt, Candidate, CaptureCtx, FloorCheck, LegacyPolicy, SpecCaptureAdapter,
        SpecCaptureManager,
    },
    spec_runtime::RuntimeSpecStepExecutor,
};

/// The fused graph's submodel name (`glm5_next/arch.py`'s
/// `spec_decode_graph_names`).
pub const GLM_NEXT_MTP_MODEL_NAME: &str = "glm5_next_with_mtp_graph";

/// The checkpoint's MTP layer, `num_hidden_layers` past the 45 target layers.
const MTP_LAYER: &str = "model.language_model.layers.45.";

/// Per-device record of the MLA leaf: the six paged fields, then the target
/// and draft dispatch records and their partition scalars. An export that
/// declares the mixed-step split record adds it last, to this record and the
/// indexer's.
const MLA_WIDTH: usize = 10;
/// The indexer's record: the six paged fields, its three scale inputs, then
/// the four dispatch inputs.
const INDEXER_WIDTH: usize = 13;
/// Per-device state record: each pool followed by its row-id table.
const STATE_WIDTH: usize = 8;
/// GLM-5.3-Flash's hidden size.
pub const GLM_NEXT_MTP_HIDDEN: usize = 4_096;
/// EP atomic-counter buffers per device (`EP_NUM_GROUPS`).
const EP_COUNTERS_PER_DEVICE: usize = 2;

/// Field offsets inside a KV record.
pub(crate) mod kv_field {
    pub const BLOCKS: usize = 0;
    pub const CACHE_LENGTHS: usize = 1;
    pub const LOOKUP: usize = 2;
    pub const MAX_PROMPT: usize = 3;
    pub const MAX_CACHE: usize = 4;
    pub const PAGE_STRIDE: usize = 5;
    pub const SCALES: usize = 6;
    pub const SCALES_PAGE_STRIDE: usize = 7;
    pub const SCALES_LOOKUP: usize = 8;
}

/// Field offsets inside a device's state record, in `STATE_LEAF_ORDER` then
/// the verify ring (`glm5_next/state_cache.py`).
mod state_field {
    pub const CONV: usize = 0;
    pub const STATE: usize = 2;
    pub const TAIL: usize = 4;
    pub const RING: usize = 6;
    /// A pool's row-id table follows it.
    pub const ROWS: usize = 1;
}

/// Offsets of the canonical spec tail, from its first input.
mod tail {
    pub const DRAFT_TOKENS: usize = 0;
    pub const SEED: usize = 1;
    pub const TEMPERATURE: usize = 2;
    pub const TOP_K: usize = 3;
    pub const MAX_K: usize = 4;
    pub const TOP_P: usize = 5;
    pub const MIN_TOP_P: usize = 6;
    pub const THINKING_PHASE: usize = 7;
    pub const PINNED_BITMASK: usize = 8;
    pub const BITMASK_FLAG: usize = 9;
    pub const DEVICE_BITMASK: usize = 10;
    pub const END: usize = 11;
}

/// Where the fused graph declares its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlmNextMtpLayout {
    n_devices: usize,
    /// Whether the MLA and indexer leaves end with the mixed-step split
    /// record.
    kv_mixed_step_split: MixedStepSplitInputs,
    /// Whether the decoder declares the image embeddings and their token
    /// indices, one of each per device, right after the tokens.
    images: bool,
    /// Whether the graph declares the expert-parallel tail (the atomic
    /// counters and pointer tables). A one-GPU pipeline stage runs its
    /// experts on its own device and declares none.
    ep_inputs: bool,
    /// The stage boundary tensors a pipeline stage's graph takes after every
    /// other input, and their width: the previous stage's residual streams.
    boundary_inputs: usize,
    boundary_width: usize,
    /// The signal buffers the trace appends after the declared inputs, one
    /// per device of a multi-device export; a one-device pipeline stage's
    /// graph appends none.
    signal_buffers: usize,
}

impl GlmNextMtpLayout {
    /// The layout of an export whose leaves declare no split record.
    #[must_use]
    pub fn new(n_devices: usize) -> Self {
        assert!(n_devices > 0, "the fused graph runs on at least one device");
        Self {
            n_devices,
            kv_mixed_step_split: MixedStepSplitInputs::Absent,
            images: false,
            ep_inputs: true,
            boundary_inputs: 0,
            boundary_width: 0,
            signal_buffers: n_devices,
        }
    }

    /// The layout of an export whose trace appends `count` signal buffers
    /// after the declared inputs, in place of one per device.
    #[must_use]
    pub const fn with_signal_buffers(mut self, count: usize) -> Self {
        self.signal_buffers = count;
        self
    }

    /// The signal buffers the graph takes after its declared inputs.
    #[must_use]
    pub const fn signal_buffers(self) -> usize {
        self.signal_buffers
    }

    /// The layout of an export without the expert-parallel tail: a one-GPU
    /// pipeline stage, whose `MoE` layers run on their own device.
    #[must_use]
    pub const fn with_ep_inputs(mut self, ep_inputs: bool) -> Self {
        self.ep_inputs = ep_inputs;
        self
    }

    /// The layout of a pipeline stage's graph, which takes `count` boundary
    /// tensors of `width` BF16 columns after every other input.
    #[must_use]
    pub const fn with_stage_boundary(mut self, count: usize, width: usize) -> Self {
        self.boundary_inputs = count;
        self.boundary_width = width;
        self
    }

    /// The stage boundary tensors the graph takes, zero off a pipeline.
    #[must_use]
    pub const fn boundary_inputs(self) -> usize {
        self.boundary_inputs
    }

    /// Slot of stage boundary tensor `index`.
    #[must_use]
    pub fn boundary(self, index: usize) -> usize {
        assert!(index < self.boundary_inputs);
        self.signals() + self.signal_buffers + index
    }

    /// The layout of an export whose decoder declares the image inputs, which
    /// moves every input after the tokens by two per device.
    #[must_use]
    pub const fn with_images(mut self, images: bool) -> Self {
        self.images = images;
        self
    }

    /// Whether the decoder declares the image inputs.
    #[must_use]
    pub const fn takes_images(self) -> bool {
        self.images
    }

    /// Slot of device `device`'s image embeddings, when the decoder takes
    /// images.
    #[must_use]
    pub fn image_embeddings(self, device: usize) -> Option<usize> {
        assert!(device < self.n_devices);
        self.images.then_some(1 + device)
    }

    /// Slot of device `device`'s image token indices, when the decoder takes
    /// images.
    #[must_use]
    pub fn image_token_indices(self, device: usize) -> Option<usize> {
        assert!(device < self.n_devices);
        self.images.then_some(1 + self.n_devices + device)
    }

    /// Inputs between the tokens and the row offsets.
    fn image_slots(self) -> usize {
        if self.images { 2 * self.n_devices } else { 0 }
    }

    /// The layout of an export whose MLA and indexer leaves declare the
    /// mixed-step split record last, which moves every later input by one
    /// per leaf and device.
    #[must_use]
    pub const fn with_kv_mixed_step_split(
        mut self,
        mixed_step_split: MixedStepSplitInputs,
    ) -> Self {
        self.kv_mixed_step_split = mixed_step_split;
        self
    }

    fn mla_width(self) -> usize {
        MLA_WIDTH + usize::from(self.kv_mixed_step_split.declared())
    }

    fn indexer_width(self) -> usize {
        INDEXER_WIDTH + usize::from(self.kv_mixed_step_split.declared())
    }

    /// Slots of the MLA and indexer split records on `device`, when the
    /// export declares them.
    #[must_use]
    pub fn mixed_step_split_slots(self, device: usize) -> Option<[usize; 2]> {
        self.kv_mixed_step_split.declared().then(|| {
            [
                self.mla(device, MLA_WIDTH),
                self.indexer(device, INDEXER_WIDTH),
            ]
        })
    }

    pub const TOKENS: usize = 0;

    #[must_use]
    pub fn row_offsets(self) -> usize {
        1 + self.image_slots()
    }

    #[must_use]
    pub fn host_row_offsets(self) -> usize {
        2 + self.image_slots()
    }

    #[must_use]
    pub fn return_n_logits(self) -> usize {
        3 + self.image_slots()
    }

    #[must_use]
    pub fn data_parallel_splits(self) -> usize {
        4 + self.image_slots()
    }

    /// The first KV input, device 0's MLA record.
    fn kv(self) -> usize {
        5 + self.image_slots()
    }

    /// Slot of `field` in the MLA record of `device`.
    #[must_use]
    pub fn mla(self, device: usize, field: usize) -> usize {
        assert!(device < self.n_devices && field < self.mla_width());
        self.kv() + device * self.mla_width() + field
    }

    /// Slot of `field` in the indexer record of `device`.
    #[must_use]
    pub fn indexer(self, device: usize, field: usize) -> usize {
        assert!(device < self.n_devices && field < self.indexer_width());
        self.mla(0, 0) + self.n_devices * self.mla_width() + device * self.indexer_width() + field
    }

    /// Slot of `field` in the state record of `device`.
    #[must_use]
    pub fn state(self, device: usize, field: usize) -> usize {
        assert!(device < self.n_devices && field < STATE_WIDTH);
        self.indexer(0, 0) + self.n_devices * self.indexer_width() + device * STATE_WIDTH + field
    }

    /// The first per-device host batch context length.
    #[must_use]
    pub fn batch_context_lengths(self) -> usize {
        self.state(0, 0) + self.n_devices * STATE_WIDTH
    }

    /// The first EP atomic-counter buffer.
    #[must_use]
    pub fn ep_counters(self) -> usize {
        self.batch_context_lengths() + self.n_devices
    }

    /// The first EP pointer table.
    #[must_use]
    pub fn ep_pointers(self) -> usize {
        self.ep_counters()
            + if self.ep_inputs {
                EP_COUNTERS_PER_DEVICE * self.n_devices
            } else {
                0
            }
    }

    /// Slot of the canonical tail input `offset` ([`tail`]).
    fn tail(self, offset: usize) -> usize {
        self.ep_pointers()
            + if self.ep_inputs {
                EP_NUM_POINTER_TABLES
            } else {
                0
            }
            + offset
    }

    /// The draft tokens, the first input of the canonical tail.
    #[must_use]
    pub fn draft_tokens(self) -> usize {
        self.tail(tail::DRAFT_TOKENS)
    }

    /// The first signal buffer, device 0's, which the trace appends after
    /// every declared input.
    #[must_use]
    pub fn signals(self) -> usize {
        self.tail(tail::END)
    }

    /// Inputs the graph takes, its signal buffers and any stage boundary
    /// included.
    #[must_use]
    pub fn inputs(self) -> usize {
        self.signals() + self.signal_buffers + self.boundary_inputs
    }
}

/// One slot the adapter wires: its field, dtype, and the dims the graph
/// declares, `None` for a dynamic one. `dims` is `None` where the extent is
/// sized by something other than the model (a signal or EP counter buffer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotSpec {
    pub slot: usize,
    pub field: &'static str,
    pub dtype: Dtype,
    pub dims: Dims,
}

type Dims = Option<Vec<Option<usize>>>;

#[allow(clippy::unnecessary_wraps)] // fills `SlotSpec::dims` as is
fn fixed(dims: &[usize]) -> Dims {
    Some(dims.iter().copied().map(Some).collect())
}

#[allow(clippy::unnecessary_wraps)] // fills `SlotSpec::dims` as is
fn dynamic(rank: usize) -> Dims {
    Some(vec![None; rank])
}

/// The six paged fields every KV record opens with.
fn paged_record(
    at: &dyn Fn(usize) -> usize,
    kv: &engine_core::KVCacheConfig,
    blocks: Dims,
) -> [SlotSpec; 6] {
    let spec = |field: usize, name, dtype, dims| SlotSpec {
        slot: at(field),
        field: name,
        dtype,
        dims,
    };
    [
        spec(kv_field::BLOCKS, "kv_blocks", kv.dtype, blocks),
        spec(
            kv_field::CACHE_LENGTHS,
            "cache_lengths",
            Dtype::Uint32,
            dynamic(1),
        ),
        spec(kv_field::LOOKUP, "lookup_table", Dtype::Uint32, dynamic(2)),
        spec(
            kv_field::MAX_PROMPT,
            "max_prompt_length",
            Dtype::Uint32,
            fixed(&[1]),
        ),
        spec(
            kv_field::MAX_CACHE,
            "max_cache_length",
            Dtype::Uint32,
            fixed(&[1]),
        ),
        spec(
            kv_field::PAGE_STRIDE,
            "page_stride",
            Dtype::Int64,
            fixed(&[1]),
        ),
    ]
}

/// The target and draft dispatch records and their partition scalars that
/// close every KV record under spec decode, at the widths the spec MEF
/// declares.
fn dispatch_record(
    at: &dyn Fn(usize) -> usize,
    dispatch_width: usize,
    scalar_width: usize,
) -> [SlotSpec; 4] {
    let spec = |field: usize, name, dims: Dims| SlotSpec {
        slot: at(field),
        field: name,
        dtype: Dtype::Int64,
        dims,
    };
    let record = || fixed(&[dispatch_width]);
    let scalar = || fixed(&[scalar_width]);
    [
        spec(0, "attention_dispatch_metadata", record()),
        spec(1, "draft_attention_dispatch_metadata", record()),
        spec(2, "mla_num_partitions", scalar()),
        spec(3, "draft_mla_num_partitions", scalar()),
    ]
}

/// Every slot of `layout`, as a spec boot of `model` over `n_devices` wires
/// it: the registry's caches grown by the MTP layer, the state pools split by
/// head.
///
/// # Panics
/// When `model` is not the GLM-5.3-Flash MTP entry's shape: three KV groups
/// and a state pool with the tail and verify rings.
#[must_use]
#[allow(clippy::too_many_lines)] // one table, in graph order
pub fn glm_next_mtp_slots(
    layout: GlmNextMtpLayout,
    model: &ModelParams,
    n_devices: usize,
    dispatch_width: usize,
    scalar_width: usize,
) -> Vec<SlotSpec> {
    let [mla, indexer, scales] = &model.kv_cache_configs[..] else {
        panic!(
            "GLM-5.3-Flash MTP reads three KV groups, not {}",
            model.kv_cache_configs.len()
        );
    };
    let pool = model
        .state_pool
        .as_ref()
        .expect("GLM-5.3-Flash MTP reads the state pool")
        .per_device(n_devices);
    let tail_ring = pool.tail.expect("GLM-5.3-Flash keeps the tail ring");
    let ring = pool
        .ring
        .expect("GLM-5.3-Flash MTP verifies through the ring");
    let page = model.page_size;
    let paged = |kv: &engine_core::KVCacheConfig| {
        Some(vec![
            None,
            Some(kv.arity),
            Some(kv.num_layers),
            Some(page),
            Some(kv.num_kv_heads),
            Some(kv.head_dim),
        ])
    };
    let mut out = Vec::with_capacity(layout.inputs());
    let mut push = |slot, field, dtype, dims| {
        out.push(SlotSpec {
            slot,
            field,
            dtype,
            dims,
        });
    };
    push(GlmNextMtpLayout::TOKENS, "tokens", Dtype::Int64, dynamic(1));
    for d in 0..n_devices {
        if let Some(slot) = layout.image_embeddings(d) {
            push(
                slot,
                "image_embeddings",
                Dtype::Bfloat16,
                Some(vec![None, Some(model.hidden_size)]),
            );
        }
    }
    for d in 0..n_devices {
        if let Some(slot) = layout.image_token_indices(d) {
            push(slot, "image_token_indices", Dtype::Int32, dynamic(1));
        }
    }
    push(
        layout.row_offsets(),
        "input_row_offsets",
        Dtype::Uint32,
        dynamic(1),
    );
    push(
        layout.host_row_offsets(),
        "host_input_row_offsets",
        Dtype::Uint32,
        dynamic(1),
    );
    push(
        layout.return_n_logits(),
        "return_n_logits",
        Dtype::Int64,
        dynamic(1),
    );
    push(
        layout.data_parallel_splits(),
        "data_parallel_splits",
        Dtype::Int64,
        fixed(&[2]),
    );
    for d in 0..n_devices {
        let at = |f| layout.mla(d, f);
        for spec in paged_record(&at, mla, paged(mla)) {
            push(spec.slot, spec.field, spec.dtype, spec.dims);
        }
        for spec in dispatch_record(
            &|f| at(kv_field::PAGE_STRIDE + 1 + f),
            dispatch_width,
            scalar_width,
        ) {
            push(spec.slot, spec.field, spec.dtype, spec.dims);
        }
        if let Some([split, _]) = layout.mixed_step_split_slots(d) {
            push(split, MIXED_STEP_SPLIT_FIELD, Dtype::Uint32, None);
        }
    }
    for d in 0..n_devices {
        let at = |f| layout.indexer(d, f);
        for spec in paged_record(&at, indexer, paged(indexer)) {
            push(spec.slot, spec.field, spec.dtype, spec.dims);
        }
        push(
            at(kv_field::SCALES),
            "kv_scales",
            scales.dtype,
            paged(scales),
        );
        push(
            at(kv_field::SCALES_PAGE_STRIDE),
            "scales_page_stride",
            Dtype::Int64,
            fixed(&[1]),
        );
        push(
            at(kv_field::SCALES_LOOKUP),
            "scales_lookup_table",
            Dtype::Uint32,
            dynamic(2),
        );
        for spec in dispatch_record(
            &|f| at(kv_field::SCALES_LOOKUP + 1 + f),
            dispatch_width,
            scalar_width,
        ) {
            push(spec.slot, spec.field, spec.dtype, spec.dims);
        }
        if let Some([_, split]) = layout.mixed_step_split_slots(d) {
            push(split, MIXED_STEP_SPLIT_FIELD, Dtype::Uint32, None);
        }
    }
    let rows = |layers: usize| Some(vec![Some(layers), None]);
    for d in 0..n_devices {
        let at = |f| layout.state(d, f);
        push(
            at(state_field::CONV),
            "conv_pool",
            pool.dtype,
            Some(vec![None, Some(pool.conv_dim), Some(pool.conv_span)]),
        );
        push(
            at(state_field::CONV + state_field::ROWS),
            "conv_rows",
            Dtype::Uint32,
            rows(pool.num_layers),
        );
        push(
            at(state_field::STATE),
            "recurrent_pool",
            pool.dtype,
            Some(vec![
                None,
                Some(pool.num_heads),
                Some(pool.head_dim),
                Some(pool.state_dim),
            ]),
        );
        push(
            at(state_field::STATE + state_field::ROWS),
            "recurrent_rows",
            Dtype::Uint32,
            rows(pool.num_layers),
        );
        let [planes, kpool, head_dim] = tail_ring.row_shape();
        push(
            at(state_field::TAIL),
            "tail_ring",
            tail_ring.dtype,
            Some(vec![None, Some(planes), Some(kpool), Some(head_dim)]),
        );
        push(
            at(state_field::TAIL + state_field::ROWS),
            "tail_rows",
            Dtype::Uint32,
            rows(tail_ring.num_layers),
        );
        push(
            at(state_field::RING),
            "verify_ring",
            Dtype::Float32,
            Some(vec![
                None,
                Some(ring.num_key_heads),
                Some(ring.ring_len),
                Some(ring.record_stride),
            ]),
        );
        push(
            at(state_field::RING + state_field::ROWS),
            "ring_rows",
            Dtype::Uint32,
            rows(pool.num_layers),
        );
    }
    for d in 0..n_devices {
        push(
            layout.batch_context_lengths() + d,
            "batch_context_lengths",
            Dtype::Int32,
            fixed(&[1]),
        );
    }
    if layout.ep_inputs {
        for i in 0..EP_COUNTERS_PER_DEVICE * n_devices {
            push(
                layout.ep_counters() + i,
                "ep_atomic_counters",
                Dtype::Int32,
                None,
            );
        }
        for i in 0..EP_NUM_POINTER_TABLES {
            push(
                layout.ep_pointers() + i,
                "ep_pointer_tensors",
                Dtype::Uint64,
                fixed(&[n_devices]),
            );
        }
    }
    let at = |offset| layout.tail(offset);
    push(
        at(tail::DRAFT_TOKENS),
        "draft_tokens",
        Dtype::Int64,
        dynamic(2),
    );
    push(at(tail::SEED), "seed", Dtype::Uint64, dynamic(1));
    push(
        at(tail::TEMPERATURE),
        "temperature",
        Dtype::Float32,
        dynamic(1),
    );
    push(at(tail::TOP_K), "top_k", Dtype::Int64, dynamic(1));
    push(at(tail::MAX_K), "max_k", Dtype::Int64, fixed(&[]));
    push(at(tail::TOP_P), "top_p", Dtype::Float32, dynamic(1));
    push(at(tail::MIN_TOP_P), "min_top_p", Dtype::Float32, fixed(&[]));
    push(
        at(tail::THINKING_PHASE),
        "in_thinking_phase",
        Dtype::Bool,
        dynamic(1),
    );
    push(
        at(tail::PINNED_BITMASK),
        "pinned_bitmask",
        Dtype::Int32,
        dynamic(3),
    );
    push(
        at(tail::BITMASK_FLAG),
        "bitmask_wait_payload",
        Dtype::Int64,
        fixed(&[2]),
    );
    push(
        at(tail::DEVICE_BITMASK),
        "device_bitmask_scratch",
        Dtype::Int32,
        dynamic(3),
    );
    for d in 0..layout.signal_buffers {
        push(layout.signals() + d, "signal_buffers", Dtype::Uint8, None);
    }
    for i in 0..layout.boundary_inputs {
        push(
            layout.boundary(i),
            "stage_boundary",
            Dtype::Bfloat16,
            Some(vec![None, Some(layout.boundary_width)]),
        );
    }
    out
}

/// Where a spec MEF's input-spec sidecar departs from the slots
/// [`glm_next_mtp_slots`] wires, or `None` when it matches slot for slot: the
/// input count, then each slot's dtype and declared dims. A layer count off
/// by the MTP layer shows up as a KV block's dims, a ring padded for another
/// stride as the verify ring's, and a split record of another size by its
/// shape.
#[must_use]
pub fn glm_next_mtp_layout_mismatch(
    manifest: &serde_json::Value,
    layout: GlmNextMtpLayout,
    model: &ModelParams,
    n_devices: usize,
    dispatch_width: usize,
    scalar_width: usize,
) -> Option<String> {
    let declared = manifest
        .get("num_inputs")
        .and_then(serde_json::Value::as_u64);
    if declared != u64::try_from(layout.inputs()).ok() {
        return Some(format!(
            "it declares {} inputs; the GLM-5.3-Flash MTP adapter wires {}",
            declared.map_or_else(|| "no".to_owned(), |n| n.to_string()),
            layout.inputs()
        ));
    }
    glm_next_mtp_slots(layout, model, n_devices, dispatch_width, scalar_width)
        .into_iter()
        .find_map(|spec| {
            let input = &manifest["inputs"][spec.slot];
            let expected = format!(
                "DType.{}",
                spec.dtype
                    .max_dtype_name()
                    .expect("the adapter wires only named dtypes")
            );
            let dtype = input["dtype"].as_str();
            if dtype != Some(expected.as_str()) {
                return Some(format!(
                    "input {} ({}) is {}; the adapter wires {expected}",
                    spec.slot,
                    spec.field,
                    dtype.unwrap_or("undeclared")
                ));
            }
            if spec.field == MIXED_STEP_SPLIT_FIELD && !declared_record_fits(input) {
                return Some(format!(
                    "input {} ({}) has shape {}; the adapter stages {MIXED_STEP_SPLIT_SHAPE:?}",
                    spec.slot, spec.field, input["shape"]
                ));
            }
            let dims = spec.dims?;
            let declared: Option<Vec<Option<usize>>> = input["shape"].as_array().map(|shape| {
                shape
                    .iter()
                    .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
                    .collect()
            });
            (declared.as_ref() != Some(&dims)).then(|| {
                format!(
                    "input {} ({}) declares dims {declared:?}; the adapter wires {dims:?}",
                    spec.slot, spec.field
                )
            })
        })
}

/// The fused graph's names for what the checkpoint names: the target under
/// `target.` with the base graph's names (the entry's renames), and the MTP
/// layer under `draft.` -- its decoder block as `decoder_layer` with the same
/// in-layer renames, its embedding projection and norms bare
/// (`glm5_next`'s `glm5_next_mtp_weight_rules`). The draft shares the
/// target's embedding and `lm_head` inside the graph.
pub fn glm_next_mtp_spec_weight_name(model: &ModelParams) -> impl Fn(&str) -> String + use<> {
    let prefixes = model.weight_name_prefixes.clone();
    let replacements = model.weight_name_replacements.clone();
    move |name: &str| {
        let Some(rest) = name.strip_prefix(MTP_LAYER) else {
            let target =
                crate::runtime_bridge::transform_weight_name(name, &prefixes, &replacements);
            return format!("target.{target}");
        };
        match rest {
            "eh_proj.weight" | "enorm.weight" | "hnorm.weight" => format!("draft.{rest}"),
            "shared_head.norm.weight" => "draft.shared_head_norm.weight".to_owned(),
            _ => {
                // The replacements are written against a dotted interior.
                let block = replacements
                    .iter()
                    .fold(format!(".{rest}"), |acc, (from, to)| acc.replace(from, to));
                format!("draft.decoder_layer{block}")
            }
        }
    }
}

/// A host value a scalar slot borrows; the vector's heap buffer stays put
/// while the map holds its pointer.
enum Host {
    I64(Vec<i64>),
    U64(Vec<u64>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
}

impl Host {
    fn pointer(&mut self) -> *mut u8 {
        match self {
            Self::I64(v) => v.as_mut_ptr().cast(),
            Self::U64(v) => v.as_mut_ptr().cast(),
            Self::U32(v) => v.as_mut_ptr().cast(),
            Self::I32(v) => v.as_mut_ptr().cast(),
            Self::F32(v) => v.as_mut_ptr().cast(),
        }
    }

    fn dtype(&self) -> Dtype {
        match self {
            Self::I64(_) => Dtype::Int64,
            Self::U64(_) => Dtype::Uint64,
            Self::U32(_) => Dtype::Uint32,
            Self::I32(_) => Dtype::Int32,
            Self::F32(_) => Dtype::Float32,
        }
    }

    /// Copies `source` into this value's storage, keeping its address: a
    /// captured graph reads the pointer it was captured with.
    fn overwrite(&mut self, source: Self) {
        match (self, source) {
            (Self::I64(a), Self::I64(b)) => a.copy_from_slice(&b),
            (Self::U64(a), Self::U64(b)) => a.copy_from_slice(&b),
            (Self::U32(a), Self::U32(b)) => a.copy_from_slice(&b),
            (Self::I32(a), Self::I32(b)) => a.copy_from_slice(&b),
            (Self::F32(a), Self::F32(b)) => a.copy_from_slice(&b),
            _ => panic!("GLM-5.3-Flash MTP input dtype changed under a reused map"),
        }
    }
}

/// Engine-lifetime buffers every step's map borrows: the signal buffers, the
/// EP handshake's counters and pointer tables, and the grammar-bitmask gate.
struct GlmNextMtpConstants {
    signals: Vec<TensorHandle>,
    counters: Vec<TensorHandle>,
    pointers: Vec<Vec<u64>>,
    flag: usize,
    /// Zero-row image inputs, one of each per device, for a step that
    /// carries no images; empty when the decoder takes none.
    images: Vec<TensorHandle>,
    image_indices: Vec<TensorHandle>,
}

/// A device input the map stages: a slot read on device 0 only, or an input
/// every device reads its own copy of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GlmNextInput {
    Slot(usize),
    /// The image rows every device scatters into the token embeddings.
    ImageEmbeddings,
    /// The batch token each image row replaces.
    ImageTokenIndices,
    /// The per-row cache lengths, which the MLA and indexer records alias.
    Lengths,
    /// A KV group's lookup table.
    Lookup(usize),
    /// The target (`true`) or draft dispatch record, which both records
    /// alias.
    Dispatch(bool),
    /// A state leaf's row-id table.
    Rows(RowLeaf),
}

/// The state record's leaves, each at its field, in graph order.
const STATE_LEAVES: [(usize, RowLeaf); 4] = [
    (state_field::CONV, RowLeaf::Conv),
    (state_field::STATE, RowLeaf::State),
    (state_field::TAIL, RowLeaf::Tail),
    (state_field::RING, RowLeaf::Ring),
];

fn state_field_of(role: RowLeaf) -> usize {
    STATE_LEAVES
        .iter()
        .find(|(_, leaf)| *leaf == role)
        .map_or_else(
            || panic!("the state record has no {role:?} leaf"),
            |(field, _)| *field,
        )
}

fn dim(n: usize) -> i64 {
    i64::try_from(n).expect("extent fits i64")
}

/// An input map for one batch shape. Host values are vectors the map
/// borrows, so the map must not outlive this struct. Restaging reuses every
/// buffer in place, which is what lets a captured graph replay against it.
///
/// The device inputs ride a [`GraphInputStager`] laid out at the first
/// staging, which fixes the shape: `Stable` for a captured map, `Fresh` for
/// an eager step's map built per forward. The row-id tables ride it with the
/// rest: a verify reads the pools through them, so a replay that left them
/// stale would run against another request's state.
struct GlmNextMtpInputMap {
    map: TensorMapHandle,
    host: HashMap<usize, Host>,
    /// The device bitmask scratch the graph writes, which no host copy fills.
    device: HashMap<usize, TensorHandle>,
    backing: DeviceBacking,
    stager: Option<GraphInputStager<GlmNextInput>>,
    /// The grammar bitmask the graph copies to device 0 behind its gate,
    /// page-locked for a map a captured graph replays against.
    bitmask: Option<PinnedHost>,
    /// Whether the bitmask holds the unconstrained baseline, so an
    /// unconstrained step skips refilling it.
    bitmask_baseline: bool,
    pinned: bool,
    sampleable: Arc<SampleableMask>,
    layout: GlmNextMtpLayout,
    page_size: usize,
    /// The record and scalar widths the spec MEF declares.
    dispatch_width: usize,
    partition_scalar_width: usize,
}

impl GlmNextMtpInputMap {
    fn new(
        rt: &mut dyn RuntimeBridge,
        sampleable: Arc<SampleableMask>,
        layout: GlmNextMtpLayout,
        backing: DeviceBacking,
        page_size: usize,
        widths: engine_core::slot_map_check::DispatchWidths,
    ) -> Self {
        Self {
            map: rt.create_input_map(layout.inputs()),
            host: HashMap::new(),
            device: HashMap::new(),
            backing,
            stager: None,
            bitmask: None,
            bitmask_baseline: false,
            pinned: false,
            sampleable,
            layout,
            page_size,
            dispatch_width: widths.dispatch,
            partition_scalar_width: widths.scalar,
        }
    }

    /// Page-locks the bitmask, for a map that outlives the step it stages.
    #[must_use]
    fn with_pinned_host(mut self, pinned: bool) -> Self {
        self.pinned = pinned;
        self
    }

    fn host(&mut self, rt: &mut dyn RuntimeBridge, slot: usize, value: Host, shape: &[i64]) {
        if let Some(previous) = self.host.get_mut(&slot) {
            previous.overwrite(value);
            return;
        }
        let mut value = value;
        // SAFETY: the vector is moved into `self.host` below without
        // reallocating, so the pointer outlives every use of the map.
        unsafe {
            rt.wire_scalar_slot(&mut self.map, slot, value.pointer(), shape, value.dtype());
        }
        self.host.insert(slot, value);
    }

    fn alloc(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        slot: usize,
        shape: &[i64],
        dtype: Dtype,
        device: usize,
    ) {
        if let Some(tensor) = self.device.get(&slot) {
            assert_eq!(
                rt.tensor_num_elements(tensor),
                elements(shape),
                "slot {slot} changed shape under a reused map"
            );
            return;
        }
        let tensor = rt.alloc_gpu_tensor_on("_glm_next_mtp_input", shape, dtype, device);
        rt.wire_slot(&mut self.map, slot, &tensor);
        self.device.insert(slot, tensor);
    }

    /// The engine-lifetime blocks and the host extents of one KV record.
    fn kv_record(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        at: &dyn Fn(usize) -> usize,
        group: usize,
        device: usize,
        max_lengths: [u32; 2],
    ) {
        rt.wire_slot(
            &mut self.map,
            at(kv_field::BLOCKS),
            kv.kv_blocks_tensor_on(group, device),
        );
        self.host(
            rt,
            at(kv_field::MAX_PROMPT),
            Host::U32(vec![max_lengths[0]]),
            &[1],
        );
        self.host(
            rt,
            at(kv_field::MAX_CACHE),
            Host::U32(vec![max_lengths[1]]),
            &[1],
        );
        self.host(
            rt,
            at(kv_field::PAGE_STRIDE),
            Host::I64(vec![kv.page_stride(group)]),
            &[1],
        );
    }

    /// The partition scalars that close a dispatch record at `first`.
    fn partitions(&mut self, rt: &mut dyn RuntimeBridge, first: usize, np: [i64; 2]) {
        let width = self.partition_scalar_width;
        let scalar =
            |np| Host::I64(engine_kv::dispatch::mla_partition_scalar(width, np, 0).into_vec());
        let shape = [dim(width)];
        self.host(rt, first + 2, scalar(np[0]), &shape);
        self.host(rt, first + 3, scalar(np[1]), &shape);
    }

    /// Stages, sends and wires `inputs`; the indexer record aliases the
    /// lengths and dispatch records the MLA record staged.
    fn stage_device(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        inputs: &[Input<'_, GlmNextInput>],
    ) -> Sent {
        let layout = self.layout;
        let sent = send_inputs(
            &mut self.stager,
            rt,
            "_glm_next_mtp",
            self.backing,
            &mut self.map,
            inputs,
            |id, device| match id {
                GlmNextInput::Slot(slot) => slot,
                GlmNextInput::ImageEmbeddings => layout
                    .image_embeddings(device)
                    .expect("image rows are staged only for a decoder that takes images"),
                GlmNextInput::ImageTokenIndices => layout
                    .image_token_indices(device)
                    .expect("image rows are staged only for a decoder that takes images"),
                GlmNextInput::Lengths => layout.mla(device, kv_field::CACHE_LENGTHS),
                GlmNextInput::Lookup(0) => layout.mla(device, kv_field::LOOKUP),
                GlmNextInput::Lookup(1) => layout.indexer(device, kv_field::LOOKUP),
                GlmNextInput::Lookup(_) => layout.indexer(device, kv_field::SCALES_LOOKUP),
                GlmNextInput::Dispatch(target) => {
                    layout.mla(device, kv_field::PAGE_STRIDE + 1 + usize::from(!target))
                }
                GlmNextInput::Rows(role) => {
                    layout.state(device, state_field_of(role) + state_field::ROWS)
                }
            },
        );
        let stager = self.stager.as_ref().expect("staged above");
        for device in 0..layout.n_devices {
            for (id, field) in [
                (GlmNextInput::Lengths, kv_field::CACHE_LENGTHS),
                (GlmNextInput::Dispatch(true), kv_field::SCALES_LOOKUP + 1),
                (GlmNextInput::Dispatch(false), kv_field::SCALES_LOOKUP + 2),
            ] {
                let view = stager.staged_view(id, device).expect("wired above");
                rt.wire_slot(&mut self.map, layout.indexer(device, field), view);
            }
        }
        sent
    }

    /// Stages every input for one forward of `batch`.
    ///
    /// `context_bound` is a captured shape's KV reach. A replayed graph bakes
    /// the dispatch fan-out and the host extents it was captured with, so a
    /// captured map stages the bound's values, which cover every live row;
    /// an eager step (`None`) stages the live ones.
    #[allow(clippy::too_many_lines)]
    fn stage(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        constants: &GlmNextMtpConstants,
        context_bound: Option<usize>,
    ) -> Sent {
        let layout = self.layout;
        let n_devices = layout.n_devices;
        let rows = batch.batch_size();
        let b = dim(rows);
        let k = inputs.k;
        self.host(
            rt,
            layout.host_row_offsets(),
            Host::U32(batch.row_offsets.to_vec()),
            &[b + 1],
        );
        self.host(
            rt,
            layout.return_n_logits(),
            Host::I64(vec![dim(k + 1)]),
            &[1],
        );
        self.host(
            rt,
            layout.data_parallel_splits(),
            Host::I64(vec![0, b]),
            &[2],
        );
        for (d, signal) in constants.signals.iter().enumerate() {
            rt.wire_slot(&mut self.map, layout.signals() + d, signal);
        }

        let runtime_inputs = RuntimeSpecInputs {
            batch_size: rows,
            draft_width: k,
            next_draft_width: inputs.next_k,
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
        };
        // The cache lengths are per row, so every group's record aliases
        // group 0's; each group's lookup table is its own leaf's.
        let metadata = make_spec_kv_metadata(batch, &runtime_inputs, kv, 0);
        let max_cache_valid = context_bound.unwrap_or_else(|| {
            metadata
                .cache_lengths
                .iter()
                .copied()
                .max()
                .map_or(0, |len| {
                    usize::try_from(len).expect("cache length fits usize")
                })
        });
        let max_cache_length = context_bound.map_or(metadata.max_lengths[1], |bound| {
            u32::try_from(bound).expect("context bound fits u32")
        });
        // `KVCacheParams.build_runtime_inputs`: the target key spans the
        // verify window, the draft key one draft token per step.
        let partitions = |width| dim(mla_verify_partitions(kv, rows, max_cache_valid, width));
        let np = [partitions(metadata.target_width), partitions(1)];
        // This graph runs the decode-only op, which reads the whole batch's
        // values only, so the decode triple stays zero.
        let target_record = engine_kv::dispatch::mla_dispatch_record(
            self.dispatch_width,
            [b, dim(metadata.target_width), np[0]],
            [0, 0, 0],
        );
        let draft_record =
            engine_kv::dispatch::mla_dispatch_record(self.dispatch_width, [b, 1, np[1]], [0, 0, 0]);
        let lut_shape = [b, dim(metadata.lut_width)];
        let tables: Vec<Cow<'_, [u32]>> = (0..3)
            .map(|group| {
                if group == 0 {
                    metadata.lookup_table.clone()
                } else {
                    make_spec_kv_metadata(batch, &runtime_inputs, kv, group).lookup_table
                }
            })
            .collect();
        let (all, first): (Vec<usize>, &[usize]) = ((0..n_devices).collect(), &[0]);
        // Pulled host rows are left out of the batch buffer, so assemble them.
        let host_embeddings = batch
            .vision
            .as_ref()
            .map(engine_core::VisionBatchInputs::host_embeddings)
            .unwrap_or_default();
        let mut staged = Vec::new();
        if let Some(vision) = &batch.vision {
            assert!(
                layout.takes_images(),
                "this export's decoder declares no image inputs"
            );
            // Indices address the batch's packed tokens, which only a context
            // step carries images in.
            assert_eq!(inputs.k, 0, "image rows ride a context step");
            assert_eq!(
                vision.hidden as usize, GLM_NEXT_MTP_HIDDEN,
                "vision hidden width"
            );
            assert_eq!(
                vision.rows as usize,
                vision.image_token_indices.len(),
                "vision index count"
            );
            assert_eq!(
                host_embeddings.len(),
                vision.rows as usize * GLM_NEXT_MTP_HIDDEN * Dtype::Bfloat16.size_bytes(),
                "vision BF16 byte count"
            );
            assert!(
                vision.image_token_indices.iter().all(|&index| {
                    index == engine_core::MM_OOB_INDEX
                        || usize::try_from(index).is_ok_and(|index| index < batch.tokens.len())
                }),
                "vision scatter index outside packed tokens"
            );
            // Every device scatters the same rows: attention is TP at DP1.
            let shape = [i64::from(vision.rows), dim(GLM_NEXT_MTP_HIDDEN)];
            staged.push(
                Input::new(GlmNextInput::ImageEmbeddings, &all, &host_embeddings)
                    .typed(Dtype::Bfloat16)
                    .shaped(&shape),
            );
            staged.push(Input::new(
                GlmNextInput::ImageTokenIndices,
                &all,
                &vision.image_token_indices,
            ));
        } else if layout.takes_images() {
            for d in 0..n_devices {
                rt.wire_slot(
                    &mut self.map,
                    layout.image_embeddings(d).expect("takes images"),
                    &constants.images[d],
                );
                rt.wire_slot(
                    &mut self.map,
                    layout.image_token_indices(d).expect("takes images"),
                    &constants.image_indices[d],
                );
            }
        }
        staged.extend([
            Input::new(
                GlmNextInput::Slot(GlmNextMtpLayout::TOKENS),
                first,
                &batch.tokens,
            ),
            Input::new(
                GlmNextInput::Slot(layout.row_offsets()),
                first,
                &batch.row_offsets,
            ),
            Input::new(GlmNextInput::Lengths, &all, &metadata.cache_lengths),
            Input::new(GlmNextInput::Dispatch(true), &all, &target_record),
            Input::new(GlmNextInput::Dispatch(false), &all, &draft_record),
        ]);
        for (group, table) in tables.iter().enumerate() {
            staged.push(Input::new(GlmNextInput::Lookup(group), &all, table).shaped(&lut_shape));
        }
        let max_lengths = [metadata.max_lengths[0], max_cache_length];
        for d in 0..n_devices {
            self.kv_record(rt, kv, &|f| layout.mla(d, f), 0, d, max_lengths);
            self.partitions(rt, layout.mla(d, kv_field::PAGE_STRIDE + 1), np);
            self.kv_record(rt, kv, &|f| layout.indexer(d, f), 1, d, max_lengths);
            rt.wire_slot(
                &mut self.map,
                layout.indexer(d, kv_field::SCALES),
                kv.kv_blocks_tensor_on(2, d),
            );
            self.host(
                rt,
                layout.indexer(d, kv_field::SCALES_PAGE_STRIDE),
                Host::I64(vec![kv.page_stride(2)]),
                &[1],
            );
            self.partitions(rt, layout.indexer(d, kv_field::SCALES_LOOKUP + 1), np);
            // A zero record splits nothing: every row runs the batch's route,
            // as before the record existed.
            for split in layout.mixed_step_split_slots(d).into_iter().flatten() {
                self.host(
                    rt,
                    split,
                    Host::U32(zero_split_records(1)[0].to_vec()),
                    &MIXED_STEP_SPLIT_SHAPE,
                );
            }
        }

        // The pools are the unified cache's leaves, each row-id table built
        // from the request's own page in that leaf: the ring's is its scratch
        // page, the tail ring's runs over the indexer's twelve layers.
        let unified = kv.unified();
        let step = batch
            .kv_step(0)
            .expect("an adapter over the unified cache needs the batch's KV step");
        for (field, role) in STATE_LEAVES {
            let table = unified
                .rows(step, role)
                .unwrap_or_else(|| panic!("the step has no {role:?} row table"));
            for d in 0..n_devices {
                let pool = unified
                    .pool(role, d)
                    .unwrap_or_else(|| panic!("the unified cache declares no {role:?} leaf"));
                rt.wire_slot(&mut self.map, layout.state(d, field), pool);
            }
            staged.push(
                Input::new(GlmNextInput::Rows(role), &all, &table.rows)
                    .shaped(&[i64::from(table.layers), b]),
            );
        }

        // DP1: every device reads the one replica's page-aligned context. The
        // MLA plan covers each row with its drafts, or a captured graph's reach.
        let context = context_bound.map_or_else(
            || batch.summed_page_aligned_context_length(0..rows, self.page_size, k),
            |bound| i32::try_from(rows * bound).expect("captured context fits i32"),
        );
        for d in 0..n_devices {
            self.host(
                rt,
                layout.batch_context_lengths() + d,
                Host::I32(vec![context]),
                &[1],
            );
        }
        for (i, counter) in constants.counters.iter().enumerate() {
            rt.wire_slot(&mut self.map, layout.ep_counters() + i, counter);
        }
        for (i, pointers) in constants.pointers.iter().enumerate() {
            self.host(
                rt,
                layout.ep_pointers() + i,
                Host::U64(pointers.clone()),
                &[dim(n_devices)],
            );
        }

        let drafts: Vec<i64> = inputs
            .draft_tokens
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        let sampling = &inputs.sampling;
        // Mach has no thinking-mode knob, and the export's acceptance is not
        // relaxed, so no row is in its thinking phase.
        let thinking = vec![0_u8; rows];
        staged.extend([
            Input::new(GlmNextInput::Slot(layout.draft_tokens()), first, &drafts)
                .shaped(&[b, dim(k)]),
            Input::new(
                GlmNextInput::Slot(layout.tail(tail::SEED)),
                first,
                &sampling.per_row_seed,
            ),
            Input::new(
                GlmNextInput::Slot(layout.tail(tail::TEMPERATURE)),
                first,
                &sampling.per_row_temperature,
            ),
            Input::new(
                GlmNextInput::Slot(layout.tail(tail::TOP_K)),
                first,
                &sampling.per_row_top_k,
            ),
            Input::new(
                GlmNextInput::Slot(layout.tail(tail::TOP_P)),
                first,
                &sampling.per_row_top_p,
            ),
            Input::new(
                GlmNextInput::Slot(layout.tail(tail::THINKING_PHASE)),
                first,
                &thinking,
            )
            .typed(Dtype::Bool),
        ]);
        self.host(
            rt,
            layout.tail(tail::MAX_K),
            Host::I64(vec![sampling.max_k]),
            &[],
        );
        self.host(
            rt,
            layout.tail(tail::MIN_TOP_P),
            Host::F32(vec![sampling.min_top_p]),
            &[],
        );

        self.stage_bitmask(rt, batch, inputs);
        self.host(
            rt,
            layout.tail(tail::BITMASK_FLAG),
            Host::I64(vec![
                i64::try_from(constants.flag).expect("flag address fits i64"),
                i64::try_from(BITMASK_FLAG_VALUE).expect("flag value fits i64"),
            ]),
            &[2],
        );
        let mask_shape = [b, dim(k + 1), dim(self.sampleable.packed_len())];
        self.alloc(
            rt,
            layout.tail(tail::DEVICE_BITMASK),
            &mask_shape,
            Dtype::Int32,
            0,
        );
        let sent = self.stage_device(rt, &staged);
        // Rows a pull landed on the GPU copy in after the staged host rows,
        // on the same stream.
        if let Some(vision) = &batch.vision {
            let landed = self.stager.as_ref().expect("staged above");
            for device in 0..n_devices {
                let view = landed
                    .staged_view(GlmNextInput::ImageEmbeddings, device)
                    .expect("image embeddings staged above");
                crate::vision_landing::copy_rows(rt, view, &vision.device_rows);
            }
        }
        sent
    }

    /// Writes the per-position grammar masks. The sampleable baseline keeps
    /// the padded `lm_head` rows out of every sampled position, a context
    /// step's first token included; a map already holding it keeps it for an
    /// unconstrained step, sparing a `rows x (K + 1)` vocabulary refill.
    fn stage_bitmask(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
    ) {
        let rows = batch.batch_size();
        let positions = inputs.k + 1;
        let context_masks: Vec<_> = batch
            .sequences
            .iter()
            .map(|row| vec![row.token_mask.clone()])
            .collect();
        let row_masks = batch
            .spec_bitmasks
            .as_deref()
            .or_else(|| (inputs.k == 0).then_some(context_masks.as_slice()));
        let fresh = self.bitmask.is_none();
        if fresh {
            let words = self.sampleable.filled_rows(rows * positions);
            let mut host = PinnedHost::new(rt, words, 0, self.pinned);
            let shape = [rows, positions, self.sampleable.packed_len()].map(dim);
            // SAFETY: the pad, or the heap words, live in `self.bitmask` with
            // the map and never change extent. The unsigned words are
            // byte-identical to the slot's int32 ABI.
            unsafe {
                rt.wire_scalar_slot(
                    &mut self.map,
                    self.layout.tail(tail::PINNED_BITMASK),
                    host.pointer(),
                    &shape,
                    Dtype::Int32,
                );
            }
            self.bitmask = Some(host);
            self.bitmask_baseline = true;
        }
        let masked = row_masks.is_some_and(|rows| rows.iter().flatten().any(Option::is_some));
        if !masked && self.bitmask_baseline {
            return;
        }
        self.bitmask_baseline = !masked;
        refresh_pinned_bitmask(
            self.bitmask.as_mut().expect("allocated above").words_mut(),
            row_masks,
            rows,
            positions,
            &self.sampleable,
            !fresh,
        );
    }
}

/// A captured verify shape's own state. Boot captures are pinned: never
/// evicted, so a shape the ladder bought is not recaptured mid-serve after
/// a burst of off-ladder shapes.
struct CapturedGlmNextStep {
    inputs: GlmNextMtpInputMap,
    outputs: TensorMapHandle,
}

/// The high bits of every capture key, over the model's own key space.
const CAPTURE_KEY_BASE: u64 = 0x474c_4e00_0000_0000;

/// Drives the fused GLM-5.3-Flash MTP graph: context steps eager, verify
/// steps replayed from captures when capture is on.
pub struct GlmNextMtpSpecStepExecutor {
    /// Drops first: must not outlive `compiled` or the weights it reads.
    model: Option<ModelHandle>,
    compiled: Option<CompiledModelHandle>,
    /// Host weights the initialized model reads at every execute.
    weights: Option<WeightLoader>,
    owned_weights: Vec<Vec<u8>>,
    layout: GlmNextMtpLayout,
    page_size: usize,
    /// The dispatch-record and host-scalar widths the spec MEF declares.
    dispatch_width: usize,
    partition_scalar_width: usize,
    sampleable: Arc<SampleableMask>,
    constants: Option<GlmNextMtpConstants>,
    ep_counter_bytes: Option<u64>,
    unified: Option<UnifiedKv>,
    k: usize,
    max_seq_len: usize,
    capture_enabled: bool,
    /// The retained captures, and the verify shapes whose mid-serve capture
    /// failed: those run eager from then on rather than pay a failed capture
    /// every step.
    captures: SpecCaptureManager<GlmVerifyShape, CapturedGlmNextStep>,
    /// Verify steps no retained capture covered, and those of them that ran
    /// eager rather than replay a capture made on the spot.
    replay_misses: u64,
    eager_verify_steps: u64,
    /// A pipeline stage's boundary tensors for the next forward, in boundary
    /// order, which the stage sets before every step.
    stage_boundary: Vec<TensorHandle>,
}

impl GlmNextMtpSpecStepExecutor {
    /// A scaffold whose model and EP inputs are installed at startup.
    ///
    /// # Panics
    /// When `model` declares no MLA query heads.
    #[must_use]
    pub fn new_unavailable(config: &Config, model: &ModelParams, layout: GlmNextMtpLayout) -> Self {
        // The KV layer sizes the verify records off the MLA query heads; a
        // group without them would take the flash-attention curve.
        assert!(
            model.kv_cache_configs[0].num_q_heads().is_some(),
            "the MLA group declares its query heads"
        );
        Self {
            model: None,
            compiled: None,
            weights: None,
            owned_weights: Vec::new(),
            layout,
            page_size: model.page_size,
            dispatch_width: model.kv_cache_configs[0].dispatch_metadata.len(),
            partition_scalar_width: model.kv_cache_configs[0]
                .dispatch_metadata
                .host_num_partitions_len(),
            sampleable: Arc::new(SampleableMask::new(
                model.vocab_size,
                model.sampleable_vocab(),
            )),
            constants: None,
            ep_counter_bytes: None,
            unified: None,
            k: config.spec.k,
            max_seq_len: config.max_seq_len,
            capture_enabled: config.enable_graph_capture,
            // No in-flight steps to register: this adapter has no overlap
            // path, so every step retires before the next eviction.
            captures: SpecCaptureManager::new(
                LegacyPolicy::new(RETAINED_LAZY_CAPTURES)
                    .with_floor_check(FloorCheck::BeforeEachEviction),
            ),
            replay_misses: 0,
            eager_verify_steps: 0,
            stage_boundary: Vec::new(),
        }
    }

    /// A scaffold for the last stage of a pipeline, whose graph takes the
    /// previous stage's residual streams as its last inputs: never captured,
    /// since a stage runs eagerly.
    ///
    /// # Panics
    /// When `layout` declares no boundary input.
    #[must_use]
    pub fn new_pipeline_stage(
        config: &Config,
        model: &ModelParams,
        layout: GlmNextMtpLayout,
    ) -> Self {
        assert!(
            layout.boundary_inputs > 0,
            "a pipeline stage takes a boundary"
        );
        let mut executor = Self::new_unavailable(config, model, layout);
        executor.capture_enabled = false;
        executor
    }

    /// Sets the boundary tensors the next forward reads, in boundary order.
    pub fn set_stage_boundary(&mut self, boundary: Vec<TensorHandle>) {
        self.stage_boundary = boundary;
    }

    fn wire_stage_boundary(&self, rt: &mut dyn RuntimeBridge, map: &mut GlmNextMtpInputMap) {
        assert_eq!(
            self.stage_boundary.len(),
            self.layout.boundary_inputs,
            "stage boundary set for forward"
        );
        for (index, boundary) in self.stage_boundary.iter().enumerate() {
            rt.wire_slot(&mut map.map, self.layout.boundary(index), boundary);
        }
    }

    /// The dispatch-record and host-scalar widths the spec MEF's sidecar
    /// declares, bound at boot.
    #[must_use]
    pub const fn with_dispatch_widths(
        mut self,
        dispatch_width: usize,
        partition_scalar_width: usize,
    ) -> Self {
        self.dispatch_width = dispatch_width;
        self.partition_scalar_width = partition_scalar_width;
        self
    }

    /// Records one EP counter buffer's bytes, as the loaded graph declares
    /// them.
    pub fn set_ep_counter_bytes(&mut self, bytes: Option<u64>) {
        self.ep_counter_bytes = bytes;
    }

    /// Keeps the host-origin weights alive for the model's lifetime.
    pub fn retain_weight_storage(&mut self, loader: WeightLoader, owned: Vec<Vec<u8>>) {
        self.weights = Some(loader);
        self.owned_weights = owned;
    }

    /// The unified cache the adapter was built over.
    fn unified(&self) -> Result<UnifiedKv, SpecStepError> {
        self.unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)
    }

    fn new_map(&self, rt: &mut dyn RuntimeBridge, backing: DeviceBacking) -> GlmNextMtpInputMap {
        GlmNextMtpInputMap::new(
            rt,
            Arc::clone(&self.sampleable),
            self.layout,
            backing,
            self.page_size,
            engine_core::slot_map_check::DispatchWidths {
                dispatch: self.dispatch_width,
                scalar: self.partition_scalar_width,
            },
        )
    }

    /// The captured shape covering `batch`'s verify step: its rows, draft
    /// width and the KV reach of its widest row (cached plus active plus
    /// verified drafts plus the next drafts), rounded up to a power of two
    /// so nearby lengths share one capture.
    fn verify_shape(&self, batch: &ReadyBatch, k: usize) -> Result<[usize; 3], SpecStepError> {
        let reach = batch
            .sequences
            .iter()
            .enumerate()
            .map(|(row, seq)| {
                usize::try_from(batch.kv_inputs.class0().cache_lengths[row])
                    .expect("cache length fits usize")
                    + glm_step_kv_span(seq.active_tokens.len(), k, self.k)
            })
            .max()
            .unwrap_or(0);
        if reach > self.max_seq_len {
            return Err(SpecStepError::BackendUnavailable);
        }
        Ok([
            batch.batch_size(),
            k,
            dp_capture_context_bound(reach, self.max_seq_len),
        ])
    }

    /// The smallest retained capture of `shape`'s rows and width whose bound
    /// covers it.
    fn covering_capture(&self, shape: [usize; 3]) -> Option<usize> {
        self.captures.find(&GlmVerifyShape(shape))
    }

    /// Evicts lazy captures, least recently used first, until one more fits
    /// under `RETAINED_LAZY_CAPTURES` and every device is above the memory
    /// floor. Returns whether a device is still below the floor, which only
    /// boot captures are left to explain.
    fn trim_captures(&mut self, rt: &mut dyn RuntimeBridge) -> bool {
        // Read live: serving lowers the bridge's floor after bring-up.
        let floor = rt.capture_headroom().to_vec();
        let model = &self.model;
        self.captures
            .evict_to_policy(
                rt,
                // Evicting releases memory only once the devices drain.
                |rt| {
                    floor.iter().any(|&bytes| bytes > 0) && {
                        rt.synchronize_devices();
                        dp_spec::below_capture_floor(rt, &floor)
                    }
                },
                |rt, capture, short| {
                    rt.release_captured_graph(
                        model.as_ref().expect("a captured model is loaded"),
                        capture.graph,
                    );
                    engine_telemetry::metrics::record_graph_capture_event("spec", "evicted");
                    info!(
                        key = capture.graph,
                        shape = ?capture.shape.0,
                        below_memory_floor = short,
                        "GLM-5.3-Flash MTP capture released"
                    );
                },
            )
            .floor_short
    }

    /// Stages `batch` into a new map at `shape`'s bound and captures the
    /// graph against it, returning the capture's index.
    ///
    /// The capture records the forward without running it, so the replay
    /// that follows is the step's only forward: a verify folds the accepted
    /// prefix into the live KDA pools, and a second run would fold it twice.
    /// A mid-serve capture that fails is recorded failed in the manager,
    /// which declines the shape for the process.
    fn capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        shape: [usize; 3],
        pinned: bool,
    ) -> Result<usize, SpecStepError> {
        let mut map = self
            .new_map(rt, DeviceBacking::Stable)
            .with_pinned_host(true);
        let key = self.captures.mint_graph_key(CAPTURE_KEY_BASE);
        let (Some(constants), Some(model)) = (self.constants.as_ref(), self.model.as_ref()) else {
            return Err(SpecStepError::BackendUnavailable);
        };
        let _sent = map.stage(rt, kv, batch, inputs, constants, Some(shape[2]));
        rt.signal_completion_flag(constants.flag as *mut core::ffi::c_void, BITMASK_FLAG_VALUE);
        let outputs = rt.capture_graph_with(batch.batch_id, model, key, &mut map.map);
        if outputs.is_null() {
            if !pinned {
                self.captures
                    .record(&GlmVerifyShape(shape), false, Attempt::Failed);
            }
            return Err(SpecStepError::BackendUnavailable);
        }
        if !pinned {
            engine_telemetry::metrics::record_graph_capture_event("spec", "captured");
        }
        let capture = CapturedGlmNextStep {
            inputs: map,
            outputs,
        };
        let index = if pinned {
            self.captures
                .insert_pinned(GlmVerifyShape(shape), key, capture)
        } else {
            self.captures.insert(GlmVerifyShape(shape), key, capture)
        };
        engine_telemetry::metrics::record_graph_captured_count("spec", self.captures.len() as u64);
        info!(
            key,
            ?shape,
            pinned,
            retained = self.captures.len(),
            "GLM-5.3-Flash MTP verify shape captured"
        );
        Ok(index)
    }

    /// Records whether a retained capture covered a verify step.
    fn note_replay(&mut self, hit: bool) {
        if !hit {
            self.replay_misses += 1;
        }
        engine_telemetry::metrics::record_graph_capture_replay_outcome("spec", hit);
    }

    /// Counts a verify step that runs eager for want of a capture, logging at
    /// each power of two so a load that keeps missing shows up without a line
    /// per step.
    fn note_eager_verify(&mut self, shape: Option<[usize; 3]>) {
        self.eager_verify_steps += 1;
        if self.eager_verify_steps.is_power_of_two() {
            info!(
                eager_verify_steps = self.eager_verify_steps,
                ?shape,
                retained = self.captures.len(),
                "GLM-5.3-Flash MTP verify step ran eager: no retained capture covers its shape"
            );
        }
    }

    /// Runs one step eagerly and parses it. `context_bound` stages a verify
    /// as a capture of that bound would be, so it commits what a replay of
    /// its shape would.
    fn run_eager(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        context_bound: Option<usize>,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        // A map per eager step: its device inputs are fresh memory, so the
        // next step never writes buffers this forward may still read.
        let mut map = self.new_map(rt, DeviceBacking::Fresh);
        let constants = self
            .constants
            .as_ref()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let model = self
            .model
            .as_ref()
            .ok_or(SpecStepError::BackendUnavailable)?;
        {
            phase!(Phase::SpecBuildInput);
            let _sent = map.stage(rt, kv, batch, inputs, constants, context_bound);
        }
        self.wire_stage_boundary(rt, &mut map);
        let mut outputs = {
            phase!(Phase::SpecExecute);
            rt.signal_completion_flag(constants.flag as *mut core::ffi::c_void, BITMASK_FLAG_VALUE);
            rt.execute_model_with(batch.batch_id, model, &mut map.map)
        };
        phase!(Phase::SpecParseOutput);
        parse_spec_outputs(
            rt,
            &mut outputs,
            inputs.batch_size,
            inputs.k,
            inputs.next_k,
            None,
        )
    }

    /// Runs one verify step through its captured graph, capturing the shape
    /// first if no retained one covers it. A shape whose capture failed runs
    /// eager at its bound instead, and a reach past the context, which no
    /// capture can hold, runs eager at its live extents.
    fn replay<const REPLAY_ONLY: bool>(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let Ok(shape) = self.verify_shape(batch, inputs.k) else {
            if REPLAY_ONLY {
                return Err(SpecStepError::BackendUnavailable);
            }
            self.note_replay(false);
            self.note_eager_verify(None);
            return self.run_eager(rt, kv, batch, inputs, None);
        };
        let covering = self.covering_capture(shape);
        self.note_replay(covering.is_some());
        let index = if let Some(index) = covering {
            index
        } else if REPLAY_ONLY {
            return Err(SpecStepError::BackendUnavailable);
        } else {
            let captured =
                if self.captures.hard_declined(&GlmVerifyShape(shape)) || self.trim_captures(rt) {
                    None
                } else {
                    // A failed capture is never retried, so drain the deferred
                    // releases first: only a shape that cannot fit should fail.
                    {
                        phase!(Phase::ExecGpuWait);
                        rt.synchronize_devices();
                    }
                    self.capture(rt, kv, batch, inputs, shape, false)
                        .inspect_err(|err| {
                            tracing::warn!(
                                ?err,
                                ?shape,
                                "GLM-5.3-Flash MTP capture failed; the shape runs eager"
                            );
                        })
                        .ok()
                };
            let Some(index) = captured else {
                self.note_eager_verify(Some(shape));
                return self.run_eager(rt, kv, batch, inputs, Some(shape[2]));
            };
            index
        };
        self.captures.touch(index);
        let constants = self
            .constants
            .as_ref()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let model = self
            .model
            .as_ref()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let capture = &mut self.captures[index];
        {
            phase!(Phase::SpecBuildInput);
            let _sent = capture.payload.inputs.stage(
                rt,
                kv,
                batch,
                inputs,
                constants,
                Some(capture.shape.0[2]),
            );
        }
        {
            phase!(Phase::SpecExecute);
            rt.signal_completion_flag(constants.flag as *mut core::ffi::c_void, BITMASK_FLAG_VALUE);
            rt.replay_graph_with(
                batch.batch_id,
                model,
                capture.graph,
                &mut capture.payload.inputs.map,
            );
        }
        phase!(Phase::SpecParseOutput);
        Ok(parse_spec_outputs(
            rt,
            &mut capture.payload.outputs,
            inputs.batch_size,
            inputs.k,
            inputs.next_k,
            None,
        )?
        .captured(true))
    }
}

impl RuntimeSpecStepExecutor for GlmNextMtpSpecStepExecutor {
    fn ep_counter_bytes(&self) -> Option<u64> {
        self.ep_counter_bytes
    }

    fn release_weight_pages(&self) -> usize {
        self.weights
            .as_ref()
            .map_or(0, WeightLoader::release_all_pages)
    }

    fn set_handles(
        &mut self,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        vocab_size: usize,
        sampleable_vocab: usize,
        hidden_size: usize,
        n_devices: usize,
    ) {
        assert_eq!(
            (hidden_size, n_devices),
            (GLM_NEXT_MTP_HIDDEN, self.layout.n_devices),
            "the GLM-5.3-Flash MTP adapter was built for this export's hidden size and devices"
        );
        self.model = Some(model);
        self.compiled = Some(compiled);
        self.sampleable = Arc::new(SampleableMask::new(vocab_size, sampleable_vocab));
    }

    fn configure_ep(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ep: Option<&EpHandshake>,
    ) -> Result<(), String> {
        let ep = match (ep, self.layout.ep_inputs) {
            (Some(ep), true) => Some(ep),
            (None, false) => None,
            (None, true) => return Err("GLM-5.3-Flash MTP requires EP inputs".to_owned()),
            (Some(_), false) => {
                return Err("this GLM-5.3-Flash MTP graph declares no EP inputs".to_owned());
            }
        };
        let compiled = self
            .compiled
            .as_ref()
            .ok_or("GLM-5.3-Flash MTP model is not loaded")?;
        // A graph without signal buffers is inspected at a fixed-shape input
        // (the extent read must not be a dynamic one), whose extent is then
        // not a signal's.
        let signal_slot = if self.layout.signal_buffers() == 0 {
            self.layout.batch_context_lengths()
        } else {
            self.layout.signals()
        };
        let (count, signal_bytes) = rt
            .named_submodel_input_info(compiled, GLM_NEXT_MTP_MODEL_NAME, signal_slot)
            .ok_or("cannot inspect GLM-5.3-Flash MTP compiled inputs")?;
        if count != self.layout.inputs() || (signal_bytes == 0 && self.layout.signal_buffers() > 0)
        {
            return Err(format!(
                "GLM-5.3-Flash MTP compiled input signature does not match the adapter: \
                 {count} inputs, expected {}",
                self.layout.inputs()
            ));
        }
        let n_devices = self.layout.n_devices;
        if ep.is_some_and(|ep| {
            ep.atomic_counters.len() != EP_COUNTERS_PER_DEVICE * n_devices
                || ep.pointer_tables.len() != EP_NUM_POINTER_TABLES
        }) {
            return Err(format!(
                "the EP handshake has {} counters and {} pointer tables; the fused graph \
                 reads {} and {EP_NUM_POINTER_TABLES}",
                ep.map_or(0, |ep| ep.atomic_counters.len()),
                ep.map_or(0, |ep| ep.pointer_tables.len()),
                EP_COUNTERS_PER_DEVICE * n_devices,
            ));
        }
        let flag = rt.alloc_completion_flag() as usize;
        if flag == 0 {
            return Err("the grammar-bitmask completion flag is unavailable".to_owned());
        }
        let signal_bytes =
            i64::try_from(signal_bytes).map_err(|_| "signal extent exceeds i64".to_owned())?;
        let signals = (0..self.layout.signal_buffers())
            .map(|d| rt.alloc_signal_buffer_on("_glm_next_mtp_signal", signal_bytes, d))
            .collect();
        let counters = ep
            .map(|ep| ep.atomic_counters.as_slice())
            .unwrap_or_default()
            .iter()
            .map(|counter| {
                rt.create_view(
                    counter,
                    &[dim(rt.tensor_num_elements(counter))],
                    Dtype::Int32,
                )
            })
            .collect();
        let (mut images, mut image_indices) = (Vec::new(), Vec::new());
        if self.layout.takes_images() {
            for d in 0..n_devices {
                images.push(rt.alloc_gpu_tensor_on(
                    "_glm_next_mtp_empty_images",
                    &[0, dim(GLM_NEXT_MTP_HIDDEN)],
                    Dtype::Bfloat16,
                    d,
                ));
                image_indices.push(rt.alloc_gpu_tensor_on(
                    "_glm_next_mtp_empty_image_indices",
                    &[0],
                    Dtype::Int32,
                    d,
                ));
            }
        }
        self.constants = Some(GlmNextMtpConstants {
            signals,
            counters,
            pointers: ep
                .map(|ep| ep.pointer_tables.as_slice())
                .unwrap_or_default()
                .iter()
                .map(|p| p.to_vec())
                .collect(),
            flag,
            images,
            image_indices,
        });
        Ok(())
    }

    fn replay_boot_probe(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let unified = self.unified()?;
        self.replay::<true>(rt, KvSrc::new(&unified), batch, inputs)
    }

    fn execute_step(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        if self.model.is_none() || self.constants.is_none() {
            return Err(SpecStepError::BackendUnavailable);
        }
        inputs.validate()?;
        let state_rows = batch
            .kv_step(0)
            .map_or(0, engine_core::KvStepInputs::rows_total);
        if state_rows != inputs.batch_size {
            return Err(SpecStepError::BatchSizeMismatch {
                expected: inputs.batch_size,
                got: state_rows,
            });
        }
        let unified = self.unified()?;
        let kv = KvSrc::new(&unified);
        if inputs.k == 0 {
            // A context step allocates larger transient buffers; drain the
            // deferred releases first.
            {
                phase!(Phase::ExecGpuWait);
                rt.synchronize_devices();
            }
            return self.run_eager(rt, kv, batch, inputs, None);
        }
        if self.capture_enabled && batch.is_width_one_decode() {
            return self.replay::<false>(rt, kv, batch, inputs);
        }
        self.run_eager(rt, kv, batch, inputs, None)
    }

    /// Captures `batch`'s verify shape at boot, pinned against eviction.
    ///
    /// The rows are made greedy, the sampling verify serves by default, so
    /// the sampling scalars a boot capture records are the ones a capture
    /// from live greedy traffic would.
    fn warmup_spec_capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        k: usize,
    ) -> WarmupCapture {
        if !self.capture_enabled || k == 0 || self.model.is_none() || self.constants.is_none() {
            return WarmupCapture::Refused;
        }
        let Ok(unified) = self.unified() else {
            return WarmupCapture::Refused;
        };
        let kv = KvSrc::new(&unified);
        let mut batch = batch.clone();
        for seq in &mut batch.sequences {
            seq.sampling.temperature = 0.0;
        }
        let Ok(shape) = self.verify_shape(&batch, k) else {
            return WarmupCapture::Refused;
        };
        if self.captures.iter().any(|c| c.shape.0 == shape) {
            return WarmupCapture::Engaged;
        }
        let inputs = SpecStepInputs {
            batch_size: batch.batch_size(),
            k,
            next_k: k,
            draft_tokens: batch.sequences.iter().map(|_| smallvec![0; k]).collect(),
            sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch),
            per_row: None,
        };
        match self.capture(rt, kv, &batch, &inputs, shape, true) {
            Ok(_) => WarmupCapture::Engaged,
            Err(err) => {
                tracing::warn!(?err, ?shape, "GLM-5.3-Flash MTP boot capture failed");
                WarmupCapture::Failed
            }
        }
    }

    fn boot_capture_plan(&self, ctx: &CaptureCtx) -> Option<Vec<Candidate<()>>> {
        Some(self.captures.plan(self, ctx))
    }

    fn spec_captured_count(&self) -> usize {
        self.captures.len()
    }

    fn set_unified_kv(&mut self, kv: UnifiedKv) -> bool {
        self.unified = Some(kv);
        true
    }
}

impl SpecCaptureAdapter for GlmNextMtpSpecStepExecutor {
    /// Nothing beyond the row count and length: the draft width is the
    /// boot's own `k`.
    type Exact = ();

    /// The GLM ladder: every batch size at every power-of-two bound up to
    /// the context limit, so a lazy capture's bound is one boot bought.
    // TODO(DISTINF-814): The default-change PR plans these as
    // `Bounds::Pow2From` in `Descending` order.
    fn candidates(&self, ctx: &CaptureCtx) -> Vec<Candidate<()>> {
        glm_candidates(glm_boot_capture_targets(
            ctx.max_batch,
            ctx.k,
            self.k,
            ctx.max_cache_len,
        ))
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{
        SpecAlgorithm,
        model_registry::{
            GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY, grow_spec_target_layers, params_for_id,
        },
        ready_batch::SequenceInfo,
        test_util::FakeBridge,
    };

    use super::*;

    const K: usize = 3;

    fn split(n_devices: usize) -> GlmNextMtpLayout {
        GlmNextMtpLayout::new(n_devices).with_kv_mixed_step_split(MixedStepSplitInputs::Zeros)
    }

    fn spec_model() -> ModelParams {
        let mut model = params_for_id(GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY).expect("registered");
        grow_spec_target_layers(&mut model, SpecAlgorithm::Mtp);
        model
    }

    /// A capture-enabled spec config at the TP2 export's batch cap.
    fn capture_config(max_seq_len: usize) -> Config {
        let mut config = Config {
            max_seq_len,
            max_batch_size: 8,
            enable_graph_capture: true,
            ..Config::default()
        };
        config.spec.k = K;
        config
    }

    fn adapter(config: &Config) -> GlmNextMtpSpecStepExecutor {
        GlmNextMtpSpecStepExecutor::new_unavailable(config, &spec_model(), GlmNextMtpLayout::new(2))
    }

    /// Retains a capture of `shape` under graph key `key`, last used at
    /// `key`, with nothing staged into its map.
    fn retain(
        rt: &mut FakeBridge,
        adapter: &mut GlmNextMtpSpecStepExecutor,
        shape: [usize; 3],
        pinned: bool,
        key: u64,
    ) {
        let inputs = adapter.new_map(rt, DeviceBacking::Stable);
        let outputs = rt.create_input_map(1);
        let capture = CapturedGlmNextStep { inputs, outputs };
        let shape = GlmVerifyShape(shape);
        let index = if pinned {
            adapter.captures.insert_pinned(shape, key, capture)
        } else {
            adapter.captures.insert(shape, key, capture)
        };
        adapter.captures[index].last_used = key;
    }

    /// A verify step of `rows` whose widest row reaches `reach` (row 0 there,
    /// the rest one token each).
    fn reach_batch(rows: usize, reach: usize) -> ReadyBatch {
        let length = reach - 1 - 2 * K;
        let mut batch = crate::graph_capture_manager::build_synthetic_batch(rows, length);
        batch.kv_inputs.class0_mut().cache_lengths = std::iter::once(length)
            .chain(std::iter::repeat_n(1, rows - 1))
            .map(|len| u32::try_from(len).unwrap())
            .collect();
        batch
    }

    #[test]
    fn the_layout_names_every_input_of_the_tp2_export() {
        let layout = GlmNextMtpLayout::new(2);
        assert_eq!(layout.row_offsets(), 1);
        assert_eq!(layout.with_images(true).row_offsets(), 5);
        assert_eq!(layout.mla(0, 0), 5);
        assert_eq!(layout.mla(1, 0), 15);
        assert_eq!(layout.indexer(0, 0), 25);
        assert_eq!(layout.indexer(1, 0), 38);
        assert_eq!(layout.state(0, 0), 51);
        assert_eq!(layout.state(1, 0), 59);
        assert_eq!(layout.batch_context_lengths(), 67);
        assert_eq!(layout.ep_counters(), 69);
        assert_eq!(layout.ep_pointers(), 73);
        assert_eq!(layout.draft_tokens(), 79);
        assert_eq!(layout.signals(), 90);
        assert_eq!(layout.inputs(), 92);
        let slots = glm_next_mtp_slots(layout, &spec_model(), 2, 3, 1);
        let mut seen: Vec<usize> = slots.iter().map(|s| s.slot).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..92).collect::<Vec<_>>(), "each slot wired once");
    }

    /// The image inputs follow the tokens, all embeddings then all indices,
    /// and move every later input by two per device.
    #[test]
    fn the_image_inputs_follow_the_tokens() {
        for n_devices in [2, 4] {
            let base = split(n_devices);
            let l = base.with_images(true);
            assert_eq!(l.inputs(), base.inputs() + 2 * n_devices);
            assert_eq!(l.image_embeddings(0), Some(1));
            assert_eq!(l.image_token_indices(0), Some(1 + n_devices));
            assert_eq!(l.row_offsets(), 1 + 2 * n_devices);
            assert_eq!(l.mla(0, 0), base.mla(0, 0) + 2 * n_devices);
            assert_eq!(base.image_embeddings(0), None);
            let slots = glm_next_mtp_slots(l, &spec_model(), n_devices, 6, 2);
            let mut seen: Vec<usize> = slots.iter().map(|s| s.slot).collect();
            seen.sort_unstable();
            assert_eq!(
                seen,
                (0..l.inputs()).collect::<Vec<_>>(),
                "each slot wired once"
            );
        }
    }

    /// The split record adds one input to the MLA and the indexer record of
    /// each device, last in each, and moves every later input.
    #[test]
    fn the_split_record_ends_the_mla_and_indexer_records() {
        for (n_devices, plain, with_split) in [(2, 92, 96), (4, 162, 170)] {
            let base = GlmNextMtpLayout::new(n_devices);
            let l = split(n_devices);
            assert_eq!(base.inputs(), plain);
            assert_eq!(l.inputs(), with_split);
            assert_eq!(base.mixed_step_split_slots(0), None);
            for d in 0..n_devices {
                let [mla, indexer] = l.mixed_step_split_slots(d).unwrap();
                assert_eq!(mla, l.mla(d, kv_field::PAGE_STRIDE + 5));
                assert_eq!(indexer, l.indexer(d, kv_field::SCALES_LOOKUP + 5));
            }
            assert_eq!(l.indexer(0, 0), l.mla(n_devices - 1, 0) + MLA_WIDTH + 1);
            assert_eq!(
                l.state(0, 0),
                l.indexer(n_devices - 1, 0) + INDEXER_WIDTH + 1
            );
            assert_eq!(l.signals(), base.signals() + 2 * n_devices);
            let slots = glm_next_mtp_slots(l, &spec_model(), n_devices, 6, 2);
            let mut seen: Vec<usize> = slots.iter().map(|s| s.slot).collect();
            seen.sort_unstable();
            assert_eq!(
                seen,
                (0..with_split).collect::<Vec<_>>(),
                "each slot wired once"
            );
        }
    }

    /// A one-device pipeline stage's graph appends no signal buffer: its
    /// boundary follows the tail directly.
    #[test]
    fn a_stage_without_signal_buffers_puts_its_boundary_after_the_tail() {
        let base = GlmNextMtpLayout::new(1).with_ep_inputs(false);
        let stage = base.with_signal_buffers(0).with_stage_boundary(1, 16384);
        assert_eq!(base.inputs(), base.signals() + 1);
        assert_eq!(stage.boundary(0), stage.signals());
        assert_eq!(stage.inputs(), stage.signals() + 1);
        let slots = glm_next_mtp_slots(stage, &spec_model(), 1, 6, 2);
        assert!(slots.iter().all(|s| s.field != "signal_buffers"));
        assert_eq!(
            slots.iter().filter(|s| s.field == "stage_boundary").count(),
            1
        );
    }

    #[test]
    fn weight_names_split_the_checkpoint_into_target_and_draft() {
        let model = params_for_id(GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY).expect("registered");
        let name = glm_next_mtp_spec_weight_name(&model);
        for (checkpoint, graph) in [
            (
                "model.language_model.embed_tokens.weight",
                "target.language_model.embed_tokens.weight",
            ),
            ("lm_head.weight", "target.language_model.lm_head.weight"),
            (
                "model.language_model.layers.0.hc_attn_fn",
                "target.language_model.layers.0.hc_attn.hc_fn",
            ),
            (
                "model.language_model.layers.0.self_attn.q_conv1d.weight",
                "target.language_model.layers.0.self_attn.q_conv1d",
            ),
            (
                "model.language_model.layers.45.eh_proj.weight",
                "draft.eh_proj.weight",
            ),
            (
                "model.language_model.layers.45.enorm.weight",
                "draft.enorm.weight",
            ),
            (
                "model.language_model.layers.45.shared_head.norm.weight",
                "draft.shared_head_norm.weight",
            ),
            (
                "model.language_model.layers.45.mlp.experts.7.up_proj.weight_scale_inv",
                "draft.decoder_layer.mlp.experts.7.up_proj.weight_scale_inv",
            ),
            (
                "model.language_model.layers.45.mlp.gate.weight",
                "draft.decoder_layer.mlp.gate.gate_score.weight",
            ),
            (
                "model.language_model.layers.45.self_attn.kv_b_proj.weight",
                "draft.decoder_layer.self_attn.kv_b_proj",
            ),
            (
                "model.language_model.layers.45.self_attn.kv_a_layernorm.weight",
                "draft.decoder_layer.self_attn.kv_a_proj_layernorm",
            ),
        ] {
            assert_eq!(name(checkpoint), graph, "{checkpoint}");
        }
    }

    /// A verify shape rounds the widest row's reach (cached + active +
    /// verified drafts + next drafts) up to a power of two, refuses a reach
    /// past the context, and replays the smallest retained capture of the
    /// same rows and width that covers it.
    #[test]
    fn verify_shapes_reuse_the_smallest_covering_capture() {
        let mut adapter = adapter(&capture_config(4096));
        let mut batch = ReadyBatch {
            sequences: smallvec![SequenceInfo {
                active_tokens: smallvec![1],
                ..SequenceInfo::default()
            }],
            ..ReadyBatch::default()
        };
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![100];
        assert_eq!(adapter.verify_shape(&batch, K).unwrap(), [1, K, 128]);
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![121];
        assert_eq!(adapter.verify_shape(&batch, K).unwrap(), [1, K, 128]);
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![122];
        assert_eq!(adapter.verify_shape(&batch, K).unwrap(), [1, K, 256]);
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![4090];
        assert!(adapter.verify_shape(&batch, K).is_err());

        let mut rt = FakeBridge::new();
        for shape in [[1, K, 512], [1, K, 256], [2, K, 128]] {
            retain(&mut rt, &mut adapter, shape, false, 0);
        }
        assert_eq!(adapter.covering_capture([1, K, 200]), Some(1));
        assert_eq!(adapter.covering_capture([1, K, 300]), Some(0));
        assert_eq!(adapter.covering_capture([1, K, 1024]), None);
        assert_eq!(adapter.covering_capture([1, 2, 128]), None);
    }

    /// Boot climbs the GLM power-of-two ladder to the context limit, every
    /// batch size at each bound, and row 0's length puts the verify reach
    /// exactly on its bound; one token past it is the next rung's step.
    #[test]
    fn boot_targets_land_every_batch_size_on_every_ladder_bound() {
        let config = capture_config(16_384);
        let adapter = adapter(&config);
        let bounds = [512, 1024, 2048, 4096, 8192, 16_384];
        let targets =
            crate::unified_test_rig::planned_targets(&adapter, 8, 256, K, config.max_seq_len)
                .unwrap();
        assert_eq!(targets.len(), 8 * bounds.len());
        for (i, &(rows, length)) in targets.iter().enumerate() {
            let bound = bounds[i / 8];
            assert_eq!(rows, i % 8 + 1);
            assert_eq!(length, bound - 1 - 2 * K);
            let mut batch = reach_batch(rows, bound);
            assert_eq!(adapter.verify_shape(&batch, K).unwrap(), [rows, K, bound]);
            batch.kv_inputs.class0_mut().cache_lengths[0] += 1;
            match adapter.verify_shape(&batch, K) {
                Ok(shape) => assert_eq!(shape[2], 2 * bound),
                Err(_) => assert_eq!(bound, config.max_seq_len),
            }
        }
    }

    /// Golden boot plan, recorded at `252894311eb` before the GLM-5.3-Flash
    /// MTP capture policy moves onto the capture manager (DISTINF-814): per
    /// `(max_batch, k, max_cache_len)`, the target count and the fingerprint
    /// of the ordered list.
    #[test]
    fn golden_boot_targets_match_main() {
        const CONFIGS: [(usize, usize, usize); 5] = [
            (1, 3, 512),
            (4, 3, 4096),
            (8, 3, 16_384),
            (8, 3, 100_000),
            (4, 300, 512),
        ];
        let adapter = adapter(&capture_config(16_384));
        let plan: Vec<(usize, u64)> = CONFIGS
            .iter()
            .map(|&(max_batch, k, max_cache_len)| {
                let targets = crate::unified_test_rig::planned_targets(
                    &adapter,
                    max_batch,
                    256,
                    k,
                    max_cache_len,
                )
                .expect("GLM-5.3-Flash MTP always plans");
                (targets.len(), crate::dp_spec::target_fingerprint(&targets))
            })
            .collect();
        assert_eq!(
            plan,
            [
                (1, 0xdc42_5ae4_f3b8_ea22),
                (16, 0xdd8c_be12_ab0e_ad0d),
                (48, 0x077e_b61d_471f_322d),
                (72, 0x2d95_cc6e_5798_e50d),
                (4, 0xb262_c6c2_2e45_dd21),
            ]
        );
        // A width below the export's K plans at that width's own reach.
        assert_eq!(
            crate::unified_test_rig::planned_targets(&adapter, 2, 256, 1, 1024),
            Some(vec![(1, 507), (2, 507), (1, 1019), (2, 1019)])
        );
        assert_eq!(adapter.boot_capture_sampling(), None);
    }

    /// Eviction releases only lazy captures, least recently used first.
    #[test]
    fn eviction_spares_boot_captures() {
        let mut rt = FakeBridge::new().with_graph_recording();
        let mut adapter = adapter(&capture_config(4096));
        adapter.model = Some(ModelHandle::test_sentinel(1));
        for key in 0..(RETAINED_LAZY_CAPTURES as u64 + 4) {
            retain(&mut rt, &mut adapter, [1, K, 2048], key < 4, key);
        }
        adapter.trim_captures(&mut rt);
        assert_eq!(adapter.captures.len(), RETAINED_LAZY_CAPTURES + 3);
        assert_eq!(rt.graph_calls(), vec![("release", 4)]);
        assert!((0..4).all(|key| adapter.captures.iter().any(|c| c.graph == key)));
    }

    /// Below the memory floor, eviction releases lazy captures down to it and
    /// reports a shortfall that only boot captures are left to explain.
    #[test]
    fn eviction_frees_down_to_the_memory_floor() {
        let mut rt = FakeBridge::new().with_graph_recording();
        let mut adapter = adapter(&capture_config(4096));
        adapter.model = Some(ModelHandle::test_sentinel(1));
        let n_devices = adapter.layout.n_devices;
        rt.set_capture_headroom(&vec![1000; n_devices]);
        for key in 0..4 {
            retain(&mut rt, &mut adapter, [1, K, 2048], key < 2, key);
        }
        rt.set_device_memory(vec![(4000, 2000); n_devices]);
        assert!(!adapter.trim_captures(&mut rt));
        assert_eq!(
            adapter.captures.len(),
            4,
            "above the floor nothing is evicted"
        );
        rt.set_device_memory(vec![(4000, 500); n_devices]);
        assert!(adapter.trim_captures(&mut rt));
        let kept: Vec<_> = adapter.captures.iter().map(|c| c.graph).collect();
        assert_eq!(kept, vec![0, 1], "boot captures stay pinned");
        assert_eq!(rt.graph_calls(), vec![("release", 2), ("release", 3)]);
    }

    /// The dispatch slot specs follow the declared widths: a 6-wide schema
    /// with a 2-value scalar wires `[6]` records and `[2]` scalars, a
    /// 3-wide schema wires today's `[3]` and `[1]`.
    #[test]
    fn dispatch_slot_specs_follow_the_declared_widths() {
        let layout = GlmNextMtpLayout::new(2);
        let model = spec_model();
        let dims_of = |slots: Vec<SlotSpec>, field: &str| {
            slots
                .iter()
                .find(|s| s.field == field)
                .expect("the dispatch slot exists")
                .dims
                .clone()
                .unwrap()
        };
        let six = glm_next_mtp_slots(layout, &model, 2, 6, 2);
        assert_eq!(
            dims_of(six.clone(), "attention_dispatch_metadata"),
            vec![Some(6)]
        );
        assert_eq!(dims_of(six, "mla_num_partitions"), vec![Some(2)]);
        let three = glm_next_mtp_slots(layout, &model, 2, 3, 1);
        assert_eq!(
            dims_of(three.clone(), "attention_dispatch_metadata"),
            vec![Some(3)]
        );
        assert_eq!(dims_of(three, "mla_num_partitions"), vec![Some(1)]);
    }
}
