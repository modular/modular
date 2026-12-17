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
//! Persistent inputs for MiniMax-M3.1's fused `DSpark` graph.
//!
//! One map per capture shape keeps every device buffer and host scalar at a
//! fixed address, so a captured graph replays against it after
//! [`DsparkInputMap::stage`] rewrites the values in place. An eager step uses
//! the same staging on a fresh map, so the two paths feed the graph the same
//! values.
//!
//! What a replay may change and what it may not:
//!
//! - Device buffers (tokens, drafts, cache lengths, page tables, sampling
//!   rows) ride a [`GraphInputStager`]: every one is staged each step into
//!   fresh pinned host memory and copied through the pad handle, so the
//!   driver holds each pad until its copy has run. A capture's map is
//!   `Stable` (laid out at its first stage, never moved); an eager step's is
//!   `Fresh`.
//! - The grammar bitmask the graph copies itself is page-locked host memory
//!   at a baked address. A copy from pageable memory blocks the host until it
//!   runs: the bitmask node held device 0's graph launch until the graph
//!   reached it, about 25 ms into a 28 ms step at 32 rows. Only a capture's
//!   map, which outlives its steps, pins it, and it is never dropped under
//!   its in-flight step. The slot's address is baked into the graph, so a
//!   stage on the in-flight step's map leaves the slot alone and hands its
//!   write to a host worker the stream starts once that step is done; the
//!   graph's host-wait gate holds the next step's copy until the write lands
//!   (see [`BitmaskFill`]).
//! - Host scalars a kernel reads at launch (query widths, the drafter's
//!   split-K record, `max_k`, `min_top_p`) are baked at capture, so the key
//!   carries what they depend on ([`DsparkShape`]).
//! - The target's MSA groups take a device record `[batch, max_cache_valid]`
//!   that M3's kernels do not read, and a host `max_cache_length` pinned to
//!   the deployment ceiling, so neither moves with the batch.
//! - All three KV groups advance by the same committed count, so one
//!   cache-length buffer per device serves them, and the M3 DP feed helper
//!   bumps each buffer once.
//! - An export with the mixed-step split records takes one host record per device.
//!   A captured step is a decode step, whose record is zeros and which the
//!   ops never read, so the record does not key a capture.

use std::{collections::HashMap, sync::Arc};

use engine_core::{
    Dtype, HostTask, ReadyBatch, RuntimeBridge, TensorHandle, TensorMapHandle,
    minimax_m3_dspark_contract::{DRAFT_KV_GROUP, DsparkSlots, KV_GROUPS},
    mixed_step_split::{
        MIXED_STEP_SPLIT_SHAPE, MixedStepSplitInputs, replica_split_records, zero_split_records,
    },
};
use engine_spec_step::SpecStepInputs;

use crate::{
    dp_spec,
    gemma_mtp_spec_step_executor::{
        RuntimeSpecInputs, make_spec_kv_metadata, refresh_pinned_bitmask,
    },
    graph_input_stager::{DeviceBacking, GraphInputStager, Input, Sent, send_inputs},
    kv_leaves::KvSrc,
    pinned_host::{BITMASK_FLAG_VALUE, BitmaskFill, BitmaskGate, PinnedHost},
    sampler::SampleableMask,
    spec_context_overlap::ContextMapStaging,
    spec_probability_store::{ProposalStores, SpecProbabilityStore, ZeroedRows},
};

/// The split-K count the KV layer stages in KV group `group`'s dispatch
/// record for `rows` rows of `width` queries that reach `reach` keys: the
/// record `dispatch_at_batch_size` derives from the cache's own attention
/// geometry for the group's paged leaf, the derivation every scheduled step's
/// records come from. The reach is taken as given: unlike the row records,
/// this adds no draft reach or fed margin, since a caller's reach already
/// counts its drafts, the drafter's block and the step in flight's lag.
///
/// # Panics
/// When the cache carries no attention geometry, when `group` is not bound to
/// a paged leaf, or when the group's record carries no split-K count a
/// kernel reads: a caller that stages a count needs one the KV layer derived.
pub(crate) fn kv_layer_partitions(
    kv: KvSrc<'_>,
    group: usize,
    rows: usize,
    width: usize,
    reach: u32,
) -> usize {
    let unified = kv.unified();
    let cache = unified.cache();
    let leaf = unified.group_leaf(group);
    // The schema belongs to the config group the leaf's lookup table serves.
    let engine_core::kv_manager::LeafGraph::Paged { group_index } = cache.leaf_binding(leaf).graph
    else {
        panic!("KV group {group} is bound to a paged leaf");
    };
    let config = usize::try_from(group_index).expect("group index fits usize");
    let attention = (cache.attention()).expect("a model's cache carries its attention geometry");
    assert!(
        !attention.groups[config].dispatch_metadata.unread,
        "KV group {group}'s kernels size their own split"
    );
    let width = u32::try_from(width).expect("query width fits u32");
    let record = cache
        .dispatch_at_batch_size([width, reach], rows)
        .into_iter()
        .find(|record| record.leaf == leaf)
        .expect("the KV layer stages a record for every paged leaf");
    let count = attention
        .num_partitions(config, &record.fields)
        .expect("the group's record carries a split-K count");
    usize::try_from(count).expect("partitions fit usize")
}

/// A device input the map stages: a slot read on device 0 only, a
/// per-device run of slots from `base` every device reads the same bytes
/// from, or a KV group field a replica's devices read their rows of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum M3Input {
    Slot(usize),
    PerDevice(usize),
    Group {
        group: usize,
        field: usize,
        replica: usize,
    },
    /// A quantized group's scales field.
    GroupScale {
        group: usize,
        field: usize,
        replica: usize,
    },
}

/// Engine-lifetime buffers shared by every map.
pub(crate) struct DsparkConstants {
    pub(crate) scratch: Vec<TensorHandle>,
    pub(crate) signals: Vec<TensorHandle>,
    images: Vec<TensorHandle>,
    image_indices: Vec<TensorHandle>,
    pub(crate) counters: Vec<TensorHandle>,
    pub(crate) pointers: Vec<Box<[u64]>>,
    /// The EPLB expert-load tallies, one per device, on an export that counts.
    pub(crate) expert_load: Vec<TensorHandle>,
    pub(crate) flag: usize,
    hidden_size: usize,
    image_row_capacity: usize,
    /// Rows the largest captured batch stages: every capture's map views a
    /// prefix of one buffer per device input instead of holding its own.
    capture_rows: usize,
    shared: std::sync::Mutex<HashMap<(usize, usize), SharedInput>>,
}

/// A device input every captured map views. Captured steps run in order on
/// the stream, so a map's stage cannot overtake the step before it, the same
/// ordering one map already relies on when a shape replays back to back.
struct SharedInput {
    tensor: TensorHandle,
    rows: usize,
    row_shape: Vec<i64>,
    dtype: Dtype,
    zeroed: Arc<std::sync::Mutex<ZeroedRows>>,
}

impl DsparkConstants {
    pub(crate) fn new(
        rt: &mut dyn RuntimeBridge,
        n_devices: usize,
        scratch_shape: &[i64; 3],
        signal_bytes: i64,
        hidden_size: usize,
        image_row_capacity: usize,
        capture_rows: usize,
    ) -> Result<Self, String> {
        let flag = rt.alloc_completion_flag();
        if flag.is_null() {
            return Err("grammar completion flag unavailable".to_owned());
        }
        let hidden = i64::try_from(hidden_size).expect("hidden fits i64");
        let mut constants = Self {
            scratch: Vec::with_capacity(n_devices),
            signals: Vec::with_capacity(n_devices),
            images: Vec::with_capacity(n_devices),
            image_indices: Vec::with_capacity(n_devices),
            counters: Vec::new(),
            pointers: Vec::new(),
            expert_load: Vec::new(),
            flag: flag as usize,
            hidden_size,
            image_row_capacity,
            capture_rows,
            shared: std::sync::Mutex::new(HashMap::new()),
        };
        for d in 0..n_devices {
            constants.scratch.push(rt.alloc_gpu_tensor_on(
                &format!("_m3_dspark_indexer_score_scratch_d{d}"),
                scratch_shape,
                Dtype::Float32,
                d,
            ));
            constants.signals.push(rt.alloc_signal_buffer_on(
                &format!("_m3_dspark_signal_d{d}"),
                signal_bytes,
                d,
            ));
            constants.images.push(rt.alloc_gpu_tensor_on(
                "_m3_dspark_empty_images",
                &[0, hidden],
                Dtype::Bfloat16,
                d,
            ));
            constants.image_indices.push(rt.alloc_gpu_tensor_on(
                "_m3_dspark_empty_image_indices",
                &[0],
                Dtype::Int32,
                d,
            ));
        }
        // Only workers may reopen the gate after initialization, so a graph
        // cannot finish while its worker still owes a signal that could
        // release a later fill.
        rt.signal_completion_flag(flag, BITMASK_FLAG_VALUE);
        Ok(constants)
    }

    /// Whether a captured map has allocated the shared inputs yet.
    pub(crate) fn shared_allocated(&self) -> bool {
        !self.shared.lock().expect("shared inputs lock").is_empty()
    }

    /// A view of `shape` at the front of the shared buffer for `slot` on
    /// `device` and the buffer's zeroed rows, or `None` when the shape
    /// exceeds it. `replicas` divides the captured rows for an input holding
    /// one replica's rows.
    fn shared_view(
        &self,
        rt: &mut dyn RuntimeBridge,
        replicas: usize,
        slot: usize,
        shape: &[i64],
        dtype: Dtype,
        device: usize,
    ) -> Option<(TensorHandle, Arc<std::sync::Mutex<ZeroedRows>>)> {
        let (&rows, row_shape) = shape.split_first()?;
        let rows = usize::try_from(rows).ok()?;
        let mut shared = self.shared.lock().expect("shared inputs lock");
        let input = shared.entry((slot, device)).or_insert_with(|| {
            let capacity = self.capture_rows.div_ceil(replicas);
            let mut full = vec![i64::try_from(capacity).expect("rows fit i64")];
            full.extend_from_slice(row_shape);
            SharedInput {
                tensor: rt.alloc_gpu_tensor_zeroed_on(
                    "_m3_dspark_shared_input",
                    &full,
                    dtype,
                    device,
                ),
                rows: capacity,
                row_shape: row_shape.to_vec(),
                dtype,
                zeroed: Arc::new(std::sync::Mutex::new(ZeroedRows::all_zero(
                    capacity,
                    row_bytes(row_shape, dtype),
                ))),
            }
        });
        (rows <= input.rows && input.row_shape == row_shape && input.dtype == dtype).then(|| {
            (
                rt.create_view_at(&input.tensor, 0, shape, dtype),
                Arc::clone(&input.zeroed),
            )
        })
    }

    /// Hands `fill` to a host worker that starts once device 0's stream has
    /// finished the step in flight, with the gate closed until the write
    /// lands. A bridge that cannot run host work hands the fill back as a task
    /// the caller runs itself once that step is done.
    pub(crate) fn defer(
        &self,
        rt: &mut dyn RuntimeBridge,
        fill: BitmaskFill,
    ) -> Result<(), HostTask> {
        BitmaskGate::new(self.flag).defer(rt, fill)
    }
}

/// Most attention replicas a map serves: one per device at EP8/DP8. Fixed
/// arrays keep [`DsparkShape`] `Copy`; replicas past the served degree stay
/// empty.
pub(crate) use crate::dp_spec::MAX_REPLICAS;

/// What a captured graph bakes in, and so what keys it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DsparkShape {
    /// Rows per DP replica.
    pub(crate) rows: [usize; MAX_REPLICAS],
    /// Drafts verified per row: 0 for a context forward.
    pub(crate) k: usize,
    /// The drafter group's split-K partitions per replica.
    pub(crate) partitions: [usize; MAX_REPLICAS],
    pub(crate) max_k: i64,
    pub(crate) min_top_p_bits: u32,
}

/// Per-step values the staging derives from the batch.
pub(crate) struct DsparkStepPlan {
    /// Replica row bounds. Entries past the served degree repeat the batch
    /// size, so every later replica is empty.
    pub(crate) splits: [usize; MAX_REPLICAS + 1],
    /// Each replica's widest query: cached-free tokens plus drafts.
    pub(crate) target_width: [usize; MAX_REPLICAS],
    /// Each replica's furthest drafter write: cache, query, drafts, block.
    pub(crate) draft_reach: [u32; MAX_REPLICAS],
    pub(crate) partitions: [usize; MAX_REPLICAS],
}

impl DsparkStepPlan {
    /// Derives the plan for `batch` verifying `k` drafts, with `extra` added
    /// to every row's cache length (the in-flight step's reach under overlap).
    ///
    /// `uniform` sizes every replica's drafter split-K from the widest
    /// replica and the furthest reach in the batch, so a batch padded to equal
    /// replica rows keys one shape per row count rather than one per mix of
    /// replica contexts. A larger bound only leaves a shorter row's later
    /// partitions empty, as it already does within a replica.
    ///
    /// `partitions_of(rows, width, reach)` is the drafter group's split-K count
    /// for `rows` rows of `width` queries reaching `reach` keys, the one the
    /// KV layer stages
    /// ([`kv_layer_partitions`]),
    /// so the capture key and the drafter's records carry the KV layer's
    /// count.
    pub(crate) fn new(
        batch: &ReadyBatch,
        k: usize,
        block: usize,
        extra: u32,
        partitions_of: impl Fn(usize, usize, u32) -> usize,
        uniform: bool,
    ) -> Self {
        let rows = batch.batch_size();
        let mut splits = [rows; MAX_REPLICAS + 1];
        match batch.data_parallel_splits.as_slice() {
            bounds @ [_, _, ..] => {
                assert!(
                    bounds.len() <= splits.len(),
                    "M3 DSpark serves at most {MAX_REPLICAS} replicas"
                );
                splits[..bounds.len()].copy_from_slice(bounds);
            }
            _ => splits[0] = 0,
        }
        let mut target_width = [0; MAX_REPLICAS];
        let mut draft_reach = [0; MAX_REPLICAS];
        let mut partitions = [1; MAX_REPLICAS];
        for replica in 0..MAX_REPLICAS {
            let rows = splits[replica]..splits[replica + 1];
            target_width[replica] = batch.sequences[rows.clone()]
                .iter()
                .map(|seq| seq.active_tokens.len() + k)
                .max()
                .unwrap_or(1)
                .max(1);
            draft_reach[replica] = batch.kv_inputs.class0().cache_lengths[rows.clone()]
                .iter()
                .zip(&batch.sequences[rows.clone()])
                .map(|(&cached, seq)| {
                    cached
                        + extra
                        + u32::try_from(seq.active_tokens.len() + k + block)
                            .expect("width fits u32")
                })
                .max()
                .unwrap_or(0);
            if !rows.is_empty() {
                partitions[replica] =
                    partitions_of(rows.len(), target_width[replica], draft_reach[replica]);
            }
        }
        if uniform {
            let widest = (0..MAX_REPLICAS)
                .map(|r| splits[r + 1] - splits[r])
                .max()
                .unwrap_or(0);
            let reach = draft_reach.iter().copied().max().unwrap_or(0);
            let width = target_width.iter().copied().max().unwrap_or(1);
            let shared = partitions_of(widest.max(1), width, reach);
            for replica in (0..MAX_REPLICAS).filter(|&r| splits[r + 1] > splits[r]) {
                partitions[replica] = shared;
                draft_reach[replica] = reach;
            }
        }
        Self {
            splits,
            target_width,
            draft_reach,
            partitions,
        }
    }

    pub(crate) fn shape(&self, inputs: &SpecStepInputs) -> DsparkShape {
        DsparkShape {
            rows: std::array::from_fn(|r| self.splits[r + 1] - self.splits[r]),
            k: inputs.k,
            partitions: self.partitions,
            max_k: crate::dp_spec::capture_sampling(&inputs.sampling).0,
            min_top_p_bits: crate::dp_spec::capture_sampling(&inputs.sampling).1,
        }
    }
}

enum CpuValue {
    I64(Vec<i64>),
    U64(Vec<u64>),
    U32(Vec<u32>),
    F32(Vec<f32>),
    /// The grammar bitmask, which the captured graph copies to device 0.
    PackedMask(PinnedHost),
}

impl CpuValue {
    fn pointer(&mut self) -> *mut u8 {
        match self {
            Self::I64(v) => v.as_mut_ptr().cast(),
            Self::U64(v) => v.as_mut_ptr().cast(),
            Self::U32(v) => v.as_mut_ptr().cast(),
            Self::PackedMask(v) => v.pointer(),
            Self::F32(v) => v.as_mut_ptr().cast(),
        }
    }

    fn dtype(&self) -> Dtype {
        match self {
            Self::I64(_) => Dtype::Int64,
            Self::U64(_) => Dtype::Uint64,
            Self::U32(_) => Dtype::Uint32,
            Self::PackedMask(_) => Dtype::Int32,
            Self::F32(_) => Dtype::Float32,
        }
    }

    fn overwrite(&mut self, source: &Self) {
        match (self, source) {
            (Self::I64(a), Self::I64(b)) => a.copy_from_slice(b),
            (Self::U64(a), Self::U64(b)) => a.copy_from_slice(b),
            (Self::U32(a), Self::U32(b)) => a.copy_from_slice(b),
            (Self::F32(a), Self::F32(b)) => a.copy_from_slice(b),
            _ => panic!("M3 DSpark input dtype changed under a capture"),
        }
    }
}

struct DeviceValue {
    tensor: TensorHandle,
    shape: Vec<i64>,
    dtype: Dtype,
    /// Shared with every captured map that views the same buffer.
    zeroed: Arc<std::sync::Mutex<ZeroedRows>>,
}

fn row_bytes(row_shape: &[i64], dtype: Dtype) -> usize {
    row_shape
        .iter()
        .map(|&d| usize::try_from(d).expect("dims are non-negative"))
        .product::<usize>()
        * dtype.size_bytes()
}

/// One stable input map for a [`DsparkShape`].
pub(crate) struct DsparkInputMap {
    pub(crate) map: TensorMapHandle,
    slots: DsparkSlots,
    cpu: HashMap<usize, CpuValue>,
    /// Device buffers no host copy fills: the draft probabilities and the
    /// device bitmask scratch.
    device: HashMap<usize, DeviceValue>,
    stager: Option<GraphInputStager<M3Input>>,
    splits: [usize; MAX_REPLICAS + 1],
    /// Data-parallel replicas: 1, or the EP layout's degree.
    dp: usize,
    k: usize,
    vocab: usize,
    sampleable: Arc<SampleableMask>,
    /// The pinned bitmask holds the sampleable baseline in every row and no
    /// grammar mask has been written since.
    bitmask_baseline: bool,
    /// A capture's map, which outlives its steps: its bitmask is page-locked
    /// and its device inputs `Stable` (see the module docs).
    pinned: bool,
    mixed_step_split: MixedStepSplitInputs,
    /// A context step's own completion flag and bitmask pad; `None` stages
    /// the shared flag, which only gate workers reopen.
    context: Option<ContextMapStaging>,
    /// The per-row score pair's declared width; `None` on a plain layout.
    score_width: Option<usize>,
}

impl DsparkInputMap {
    pub(crate) fn new(
        rt: &mut dyn RuntimeBridge,
        slots: &DsparkSlots,
        splits: [usize; MAX_REPLICAS + 1],
        dp: usize,
        k: usize,
        vocab: usize,
        sampleable_vocab: usize,
    ) -> Self {
        assert!(
            (1..=MAX_REPLICAS).contains(&dp) && slots.n_devices.is_multiple_of(dp),
            "M3 DSpark replicas must divide the devices, at most {MAX_REPLICAS}"
        );
        Self {
            dp,
            map: rt.create_input_map(slots.total),
            slots: slots.clone(),
            cpu: HashMap::new(),
            device: HashMap::new(),
            stager: None,
            splits,
            k,
            vocab,
            sampleable: Arc::new(SampleableMask::new(vocab, sampleable_vocab)),
            bitmask_baseline: false,
            pinned: false,
            // Zeros keep the unsplit routes until the owner enables the split.
            mixed_step_split: MixedStepSplitInputs::for_graph(slots.kv_mixed_step_split, false),
            context: None,
            score_width: None,
        }
    }

    /// Stages a context step's map from its own leases (see
    /// [`ContextMapStaging`]).
    #[must_use]
    pub(crate) fn with_context(mut self, context: Option<ContextMapStaging>) -> Self {
        self.context = context;
        self
    }

    /// The per-row score pair's declared width, which a per-row layout's
    /// every step stages at; a plain layout carries none.
    #[must_use]
    pub(crate) fn with_score_width(mut self, width: Option<usize>) -> Self {
        assert_eq!(
            width.is_some(),
            self.slots.draft_scores.is_some(),
            "M3 DSpark score width binds only a per-row layout"
        );
        self.score_width = width;
        self
    }

    /// A new bitmask slot holding `words`: in a context step's pooled pad, or
    /// page-locked for a capture's map.
    fn bitmask_host(&self, rt: &mut dyn RuntimeBridge, words: Vec<u32>) -> PinnedHost {
        match &self.context {
            Some(context) => context.bitmask(rt, words),
            None => PinnedHost::new(rt, words, 0, self.pinned),
        }
    }

    /// Fills the mixed-step split records each step, or keeps them zero.
    #[must_use]
    pub(crate) fn with_mixed_step_split_inputs(
        mut self,
        mixed_step_split: MixedStepSplitInputs,
    ) -> Self {
        assert_eq!(
            mixed_step_split.declared(),
            self.slots.kv_mixed_step_split,
            "the split mode must match the graph's inputs"
        );
        self.mixed_step_split = mixed_step_split;
        self
    }

    /// Marks a capture's map, which outlives its steps: its bitmask is
    /// page-locked and its device inputs keep their addresses (see the module
    /// docs). Otherwise the map is an eager step's, with fresh device inputs.
    #[must_use]
    pub(crate) fn with_pinned_host(mut self, pinned: bool) -> Self {
        self.pinned = pinned;
        self
    }

    /// The buffers the M3 DP feed writes: global tokens, global drafts,
    /// then each device's cache lengths. Takes the staging's [`Sent`]: the
    /// feed overwrites staged inputs in place, so it must follow their copies.
    /// A per-row layout's scores destination sits right after the drafts
    /// one, the helper's declared order.
    pub(crate) fn feed_destinations(&self, _sent: &Sent) -> Vec<&TensorHandle> {
        let stager = self.stager.as_ref().expect("a sent map was staged");
        let view = |id, device| stager.staged_view(id, device).expect("staged and wired");
        let mut result = vec![
            view(M3Input::Slot(self.slots.tokens), 0),
            view(M3Input::Slot(self.slots.draft_tokens), 0),
        ];
        if let Some(scores) = self.slots.draft_scores {
            result.push(view(M3Input::Slot(scores), 0));
        }
        result.extend((0..self.slots.n_devices).map(|d| view(self.lengths(d), d)));
        result
    }

    /// Group 0's cache lengths on `device`, which every group aliases.
    fn lengths(&self, device: usize) -> M3Input {
        let replica = device / (self.slots.n_devices / self.dp);
        M3Input::Group {
            group: 0,
            field: 1,
            replica,
        }
    }

    /// Stages, sends and wires `inputs`; every group aliases group 0's
    /// lengths, since all three advance by the same committed count.
    fn stage_device(&mut self, rt: &mut dyn RuntimeBridge, inputs: &[Input<'_, M3Input>]) -> Sent {
        let backing = if self.pinned {
            DeviceBacking::Stable
        } else {
            DeviceBacking::Fresh
        };
        let s = &self.slots;
        let sent = send_inputs(
            &mut self.stager,
            rt,
            "_m3_dspark",
            backing,
            &mut self.map,
            inputs,
            |id, device| match id {
                M3Input::Slot(slot) => slot,
                M3Input::PerDevice(base) => base + device,
                M3Input::Group { group, field, .. } => s.kv_slot(group, device, field),
                M3Input::GroupScale { group, field, .. } => s
                    .kv_scale_slot(group, device, field)
                    .expect("a scaled group"),
            },
        );
        let stager = self.stager.as_ref().expect("staged above");
        for device in 0..s.n_devices {
            let lengths = stager
                .staged_view(self.lengths(device), device)
                .expect("wired above");
            for group in 1..KV_GROUPS.len() {
                rt.wire_slot(&mut self.map, s.kv_slot(group, device, 1), lengths);
            }
        }
        sent
    }

    fn cpu(&mut self, rt: &mut dyn RuntimeBridge, slot: usize, value: CpuValue, shape: &[i64]) {
        if let Some(previous) = self.cpu.get_mut(&slot) {
            previous.overwrite(&value);
        } else {
            let mut value = value;
            // SAFETY: the vector's allocation outlives the map and never
            // changes extent, so the slot's pointer stays valid.
            unsafe {
                rt.wire_scalar_slot(&mut self.map, slot, value.pointer(), shape, value.dtype());
            }
            self.cpu.insert(slot, value);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        constants: &DsparkConstants,
        replicas: usize,
        slot: usize,
        shape: &[i64],
        dtype: Dtype,
        device: usize,
    ) {
        let pinned = self.pinned;
        let value = self.device.entry(slot).or_insert_with(|| {
            // A capture's map views the shared buffer; an eager step's gets its
            // own, zeroed on the stream: a map is built while a step is in
            // flight, and an upload of host zeros would wait for it to finish.
            let (tensor, zeroed) = pinned
                .then(|| constants.shared_view(rt, replicas, slot, shape, dtype, device))
                .flatten()
                .unwrap_or_else(|| {
                    let (&rows, row_shape) = shape.split_first().expect("a batched input");
                    let rows = usize::try_from(rows).expect("rows are non-negative");
                    let zeroed = ZeroedRows::all_zero(rows, row_bytes(row_shape, dtype));
                    (
                        rt.alloc_gpu_tensor_zeroed_on("_m3_dspark_input", shape, dtype, device),
                        Arc::new(std::sync::Mutex::new(zeroed)),
                    )
                });
            rt.wire_slot(&mut self.map, slot, &tensor);
            DeviceValue {
                tensor,
                shape: shape.to_vec(),
                dtype,
                zeroed,
            }
        });
        assert_eq!(value.shape, shape, "M3 DSpark input shape changed in place");
        assert_eq!(value.dtype, dtype);
    }

    /// Stages `batch` without moving any buffer a captured graph references.
    /// A device feed, if any, must run after this and before the launch.
    ///
    /// `in_flight` says the step still running uses this map, so a bitmask
    /// write comes back as a [`BitmaskFill`] instead of landing in the slot
    /// that step copies.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn stage(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        plan: &DsparkStepPlan,
        block: usize,
        indexer_ceiling: u32,
        constants: &DsparkConstants,
        probabilities: Option<&ProposalStores>,
        in_flight: bool,
    ) -> (Sent, Option<BitmaskFill>) {
        assert_eq!(
            plan.splits, self.splits,
            "M3 DSpark map replica split changed"
        );
        assert_eq!(inputs.k, self.k);
        assert_eq!(batch.batch_size(), self.splits[MAX_REPLICAS]);
        if let Some(vision) = &batch.vision {
            // Image indices address global packed tokens before the graph's DP split.
            assert_eq!(self.k, 0, "DSpark vision requires an eager context step");
            assert!(!self.pinned, "DSpark vision cannot enter a captured map");
            assert_eq!(
                vision.hidden as usize, constants.hidden_size,
                "vision hidden width"
            );
            assert_eq!(
                vision.rows as usize,
                vision.image_token_indices.len(),
                "vision index count"
            );
            assert!(
                vision.rows as usize <= constants.image_row_capacity,
                "vision row capacity exceeded"
            );
            let bytes = (vision.rows as usize)
                .checked_mul(constants.hidden_size)
                .and_then(|n| n.checked_mul(Dtype::Bfloat16.size_bytes()))
                .expect("vision byte count overflow");
            assert_eq!(vision.embeddings.len(), bytes, "vision BF16 byte count");
            // Chunked prefill retains rows outside the active window as sentinels.
            assert!(
                vision.image_token_indices.iter().all(|&index| {
                    index == engine_core::MM_OOB_INDEX
                        || usize::try_from(index).is_ok_and(|index| index < batch.tokens.len())
                }),
                "vision scatter index outside packed tokens"
            );
        }
        let nd = self.slots.n_devices;
        let devices_per_replica = nd / self.dp;
        let replica_of = |d: usize| d / devices_per_replica;
        let dp = self.dp;
        let b = i64::try_from(batch.batch_size()).expect("batch fits i64");
        let k = i64::try_from(inputs.k).expect("K fits i64");
        let s = self.slots.clone();
        let (all, first): (Vec<usize>, &[usize]) = ((0..nd).collect(), &[0]);
        // Pulled host rows are left out of the batch buffer; this map stages
        // one contiguous buffer, so it assembles them.
        let host_embeddings = batch
            .vision
            .as_ref()
            .map(|v| v.host_embeddings())
            .unwrap_or_default();
        let mut staged = Vec::new();
        if let Some(vision) = &batch.vision {
            // Every device scatters the same rows.
            let rows = i64::from(vision.rows);
            let shape = [rows, i64::from(vision.hidden)];
            let embeddings = Input::new(
                M3Input::PerDevice(s.image_embeddings),
                &all,
                &host_embeddings,
            );
            staged.push(embeddings.typed(Dtype::Bfloat16).shaped(&shape));
            staged.push(Input::new(
                M3Input::PerDevice(s.image_token_indices),
                &all,
                &vision.image_token_indices,
            ));
        }
        for d in 0..nd {
            rt.wire_slot(
                &mut self.map,
                s.indexer_score_scratch + d,
                &constants.scratch[d],
            );
            if batch.vision.is_none() {
                rt.wire_slot(&mut self.map, s.image_embeddings + d, &constants.images[d]);
                rt.wire_slot(
                    &mut self.map,
                    s.image_token_indices + d,
                    &constants.image_indices[d],
                );
            }
            rt.wire_slot(&mut self.map, s.signal_buffer + d, &constants.signals[d]);
        }
        staged.push(Input::new(M3Input::Slot(s.tokens), first, &batch.tokens));
        // The graph recovers the verify budget from the marker's extent.
        if let Some(slot) = s.merged_rows {
            let merged = if inputs.per_row.is_some() && inputs.k > 0 {
                batch.tokens.len() + inputs.batch_size * inputs.k
            } else {
                batch.tokens.len()
                    + inputs
                        .draft_tokens
                        .iter()
                        .map(smallvec::SmallVec::len)
                        .sum::<usize>()
            };
            staged.push(Input::copied(
                M3Input::Slot(slot),
                first,
                &vec![0u8; merged],
            ));
        }
        staged.push(Input::new(
            M3Input::Slot(s.input_row_offsets),
            first,
            &batch.row_offsets,
        ));
        self.cpu(
            rt,
            s.host_input_row_offsets,
            CpuValue::U32(batch.row_offsets.to_vec()),
            &[b + 1],
        );
        // The sampler wants one verify logit per staged draft plus the
        // bonus, so the scalar is one past the drafts' staged width.
        let drafts_width = i64::try_from(inputs.drafts_width()).expect("drafts width fits i64");
        self.cpu(
            rt,
            s.return_n_logits,
            CpuValue::I64(vec![drafts_width + 1]),
            &[1],
        );
        self.cpu(
            rt,
            s.data_parallel_splits,
            CpuValue::I64(
                self.splits[..=dp]
                    .iter()
                    .map(|&v| i64::try_from(v).expect("rows fit i64"))
                    .collect(),
            ),
            &[i64::try_from(dp + 1).expect("replicas fit i64")],
        );
        for group in 0..KV_GROUPS.len() {
            let draft = group == DRAFT_KV_GROUP;
            let step = RuntimeSpecInputs {
                batch_size: batch.batch_size(),
                draft_width: inputs.k,
                next_draft_width: if draft { block } else { 0 },
                draft_tokens: &inputs.draft_tokens,
                sampling: &inputs.sampling,
            };
            let leaf = s.pool_leaf(group);
            let scales_leaf = s.scales_leaf(group);
            let meta = make_spec_kv_metadata(batch, &step, kv, leaf);
            // A scales leaf has its own page ids over its own arena view.
            let scales_meta = scales_leaf.map(|l| make_spec_kv_metadata(batch, &step, kv, l));
            for d in 0..nd {
                let replica = replica_of(d);
                let rows = self.splits[replica]..self.splits[replica + 1];
                let local_b = i64::try_from(rows.len()).expect("local batch fits i64");
                let width = plan.target_width[replica];
                rt.wire_slot(
                    &mut self.map,
                    s.kv_slot(group, d, 0),
                    kv.kv_blocks_tensor_on(leaf, d),
                );
                // A replica's devices read the same rows: stage them once,
                // from its first device, to all of them.
                let leader = d % devices_per_replica == 0;
                let replica_devices: Vec<usize> =
                    (replica * devices_per_replica..(replica + 1) * devices_per_replica).collect();
                // `meta` is per group: the bytes are copied out.
                let id = |field| M3Input::Group {
                    group,
                    field,
                    replica,
                };
                let lut = meta.lut_width;
                if leader && group == 0 {
                    let lengths = &meta.cache_lengths[rows.clone()];
                    staged.push(Input::copied(id(1), &replica_devices, lengths));
                }
                if leader {
                    let table = &meta.lookup_table[rows.start * lut..rows.end * lut];
                    let shape = [local_b, i64::try_from(lut).expect("LUT fits i64")];
                    staged.push(Input::copied(id(2), &replica_devices, table).shaped(&shape));
                }
                self.cpu(
                    rt,
                    s.kv_slot(group, d, 3),
                    CpuValue::U32(vec![u32::try_from(width).expect("width fits u32")]),
                    &[1],
                );
                let max_cache_length = if draft {
                    plan.draft_reach[replica]
                } else {
                    indexer_ceiling
                };
                self.cpu(
                    rt,
                    s.kv_slot(group, d, 4),
                    CpuValue::U32(vec![max_cache_length]),
                    &[1],
                );
                self.cpu(
                    rt,
                    s.kv_slot(group, d, 5),
                    CpuValue::I64(vec![kv.page_stride(group)]),
                    &[1],
                );
                if let (Some(scales_leaf), Some(scales_meta)) = (scales_leaf, &scales_meta) {
                    let slot = |field| s.kv_scale_slot(group, d, field).expect("a scaled group");
                    rt.wire_slot(
                        &mut self.map,
                        slot(0),
                        kv.kv_blocks_tensor_on(scales_leaf, d),
                    );
                    self.cpu(
                        rt,
                        slot(1),
                        CpuValue::I64(vec![kv.page_stride(scales_leaf)]),
                        &[1],
                    );
                    if leader {
                        let width = scales_meta.lut_width;
                        let table = &scales_meta.lookup_table[rows.start * width..rows.end * width];
                        let shape = [local_b, i64::try_from(width).expect("LUT fits i64")];
                        staged.push(
                            Input::copied(
                                M3Input::GroupScale {
                                    group,
                                    field: 2,
                                    replica,
                                },
                                &replica_devices,
                                table,
                            )
                            .shaped(&shape),
                        );
                    }
                }
                if draft {
                    let partitions =
                        i64::try_from(plan.partitions[replica]).expect("partitions fit i64");
                    let reach = i64::from(plan.draft_reach[replica]);
                    self.cpu(
                        rt,
                        s.kv_slot(group, d, 6),
                        CpuValue::I64(vec![
                            local_b,
                            i64::try_from(width).expect("width fits i64"),
                            partitions,
                            reach,
                        ]),
                        &[4],
                    );
                    self.cpu(
                        rt,
                        s.kv_slot(group, d, 7),
                        CpuValue::I64(vec![
                            local_b,
                            i64::try_from(block).expect("block fits i64"),
                            partitions,
                            reach,
                        ]),
                        &[4],
                    );
                } else {
                    // M3's MSA kernels do not read this record; it only has to
                    // be shaped right.
                    let record = [local_b, i64::from(indexer_ceiling)];
                    if leader {
                        for f in [6, 7] {
                            staged.push(Input::copied(id(f), &replica_devices, &record));
                        }
                    }
                }
            }
        }
        for d in 0..nd {
            let replica = replica_of(d);
            let rows = self.splits[replica]..self.splits[replica + 1];
            // MAX's `cache_valid_length_for_context`; only prefill planning
            // reads it.
            self.cpu(
                rt,
                s.batch_context_lengths + d,
                CpuValue::U32(vec![
                    u32::try_from(dp_spec::batch_context_length(batch, rows, inputs.k, block))
                        .expect("a replica's context fits the graph's uint32"),
                ]),
                &[1],
            );
        }
        if s.kv_mixed_step_split {
            // Not the KV manager's record: its prefill context must match
            // the summed context above, whose reaches this map defines.
            let records = if self.mixed_step_split == MixedStepSplitInputs::Split {
                replica_split_records(&batch.row_offsets, &self.splits[..=dp], inputs.k, |row| {
                    dp_spec::row_context_length(batch, row, inputs.k, block)
                })
            } else {
                zero_split_records(dp)
            };
            for g in 0..KV_GROUPS.len() {
                for d in 0..nd {
                    self.cpu(
                        rt,
                        s.mixed_step_split_slot(g, d).expect(
                            "kv_mixed_step_split set: every group's record carries the split slot",
                        ),
                        CpuValue::U32(records[replica_of(d)].to_vec()),
                        &MIXED_STEP_SPLIT_SHAPE,
                    );
                }
            }
        }
        if let (Some(counters), Some(pointers)) = (s.ep_atomic_counters, s.ep_pointer_tensors) {
            for (i, counter) in constants.counters.iter().enumerate() {
                rt.wire_slot(&mut self.map, counters + i, counter);
            }
            for (i, table) in constants.pointers.iter().enumerate() {
                self.cpu(
                    rt,
                    pointers + i,
                    CpuValue::U64(table.to_vec()),
                    &[i64::try_from(nd).expect("devices fit i64")],
                );
            }
        }
        if let Some(first) = s.eplb_expert_load {
            for (d, tally) in constants.expert_load.iter().enumerate() {
                rt.wire_slot(&mut self.map, first + d, tally);
            }
        }
        let drafts: Vec<i64> = inputs.draft_tokens.iter().flatten().copied().collect();
        // Drafts stage at the width the scheduler fed them, not the
        // step's verify width.
        staged.push(
            Input::new(M3Input::Slot(s.draft_tokens), first, &drafts).shaped(&[b, drafts_width]),
        );
        if let (Some(slot), Some(store)) = (s.draft_probs, probabilities) {
            let vocab = i64::try_from(self.vocab).expect("vocab fits i64");
            // One `[rows, K, vocab]` tensor on device 0, or each replica's
            // rows on its leader device.
            let count = s.draft_probs_count();
            let layout = s.probs_layout.expect("slots with a draft_probs slot");
            for r in 0..count {
                let rows = if count > 1 {
                    self.splits[r + 1] - self.splits[r]
                } else {
                    batch.batch_size()
                };
                let rows = i64::try_from(rows).expect("rows fit i64");
                self.gpu(
                    rt,
                    constants,
                    count,
                    slot + r,
                    &[rows, k, vocab],
                    Dtype::Float32,
                    layout.leader(r, nd),
                );
            }
            if inputs.k > 0 {
                let ids = SpecProbabilityStore::rows_to_restore(&batch.sequences);
                if inputs.k == inputs.next_k {
                    let values: Vec<_> = (0..count).map(|r| &self.device[&(slot + r)]).collect();
                    let targets: Vec<_> = values.iter().map(|v| &v.tensor).collect();
                    let mut guards: Vec<_> = values
                        .iter()
                        .map(|v| v.zeroed.lock().expect("zeroed rows lock"))
                        .collect();
                    let mut zeroed: Vec<_> = guards.iter_mut().map(|g| &mut **g).collect();
                    store.restore_rows_skipping_zeroed(
                        rt,
                        &ids,
                        &self.splits[..=count],
                        &targets,
                        &mut zeroed,
                    );
                } else {
                    // A narrowed step restores only the leading positions it
                    // verifies; the store keeps the full K-wide rows.
                    for r in 0..count {
                        let rows = if count > 1 {
                            &ids[self.splits[r]..self.splits[r + 1]]
                        } else {
                            &ids[..]
                        };
                        let value = &self.device[&(slot + r)];
                        let mut zeroed = value.zeroed.lock().expect("zeroed rows lock");
                        store.restore_store_rows_skipping_zeroed(
                            rt,
                            r,
                            rows,
                            &value.tensor,
                            inputs.k,
                            &mut zeroed,
                        );
                    }
                }
            }
        }
        let sampling = &inputs.sampling;
        // Relaxed acceptance is not exported, so no row is in its thinking
        // phase as far as the graph is concerned.
        let thinking = vec![0_u8; batch.batch_size()];
        staged.extend([
            Input::new(M3Input::Slot(s.seed), first, &sampling.per_row_seed),
            Input::new(
                M3Input::Slot(s.temperature),
                first,
                &sampling.per_row_temperature,
            ),
            Input::new(M3Input::Slot(s.top_k), first, &sampling.per_row_top_k),
            Input::new(M3Input::Slot(s.top_p), first, &sampling.per_row_top_p),
            Input::new(M3Input::Slot(s.in_thinking_phase), first, &thinking).typed(Dtype::Bool),
        ]);
        self.cpu(
            rt,
            s.max_k,
            CpuValue::I64(vec![crate::dp_spec::capture_sampling(sampling).0]),
            &[],
        );
        self.cpu(
            rt,
            s.min_top_p,
            CpuValue::F32(vec![f32::from_bits(
                crate::dp_spec::capture_sampling(sampling).1,
            )]),
            &[],
        );
        // The previous step's readback scores rank this step's drafts;
        // a step without a carrier stages zeros at the declared width.
        if let (Some(slot), Some(width)) = (s.draft_scores, self.score_width) {
            let rows = usize::try_from(b).expect("rows fit usize");
            let (scores, coeffs): (Vec<f32>, Vec<f32>) = match inputs.per_row.as_deref() {
                Some(carrier) => {
                    let scores: Vec<f32> = carrier.draft_scores.iter().flatten().copied().collect();
                    assert_eq!(
                        scores.len(),
                        rows * width,
                        "the score carrier's rows must hold the graph's declared width"
                    );
                    let coeffs = carrier.score_coeffs.to_vec();
                    assert_eq!(
                        coeffs.len(),
                        width + 1,
                        "the score carrier's coefficients must hold one past the declared width"
                    );
                    (scores, coeffs)
                }
                None => (vec![0.0; rows * width], vec![0.0; width + 1]),
            };
            staged.push(
                Input::copied(M3Input::Slot(slot), first, &scores)
                    .shaped(&[b, i64::try_from(width).expect("width fits i64")]),
            );
            staged.push(
                Input::copied(M3Input::Slot(slot + 1), first, &coeffs)
                    .shaped(&[i64::try_from(width + 1).expect("width fits i64")]),
            );
        }
        let fill = self.stage_bitmask(rt, batch, inputs, in_flight);
        let flag = self
            .context
            .as_ref()
            .and_then(ContextMapStaging::flag)
            .unwrap_or(constants.flag);
        self.cpu(
            rt,
            s.bitmask_wait_payload,
            CpuValue::I64(vec![
                i64::try_from(flag).expect("flag fits i64"),
                i64::try_from(BITMASK_FLAG_VALUE).expect("flag fits i64"),
            ]),
            &[2],
        );
        // The graph trims the scratch to one past the staged drafts
        // width, so it must hold that many positions per row.
        let positions = i64::try_from(inputs.drafts_width() + 1).expect("positions fit i64");
        let packed = i64::try_from(self.sampleable.packed_len()).expect("packed vocab fits i64");
        self.gpu(
            rt,
            constants,
            1,
            s.device_bitmask_scratch,
            &[b, positions, packed],
            Dtype::Int32,
            0,
        );
        let sent = self.stage_device(rt, &staged);
        // Rows a pull landed on the GPU copy in after the staged host rows, on
        // the same stream.
        if let Some(vision) = &batch.vision {
            let views = self.stager.as_ref().expect("staged above");
            for d in 0..nd {
                let view = views
                    .staged_view(M3Input::PerDevice(s.image_embeddings), d)
                    .expect("vision embeddings staged above");
                crate::vision_landing::copy_rows(rt, view, &vision.device_rows);
            }
        }
        (sent, fill)
    }

    /// Writes the per-position grammar masks. With no mask on any row, a map
    /// already holding the baseline keeps it, which spares refilling
    /// `batch x (K + 1)` vocabulary rows every step. With `defer` an existing
    /// slot is left as it is and the write comes back to run later.
    fn stage_bitmask(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        defer: bool,
    ) -> Option<BitmaskFill> {
        // The bitmask stages one past the staged drafts width so the
        // graph's trim slices in-bounds.
        let positions = inputs.drafts_width() + 1;
        let context_masks: Vec<_>;
        let row_masks = if inputs.k == 0 {
            context_masks = batch
                .sequences
                .iter()
                .map(|seq| vec![seq.token_mask.clone()])
                .collect();
            Some(context_masks.as_slice())
        } else {
            batch.spec_bitmasks.as_deref()
        };
        let late = batch
            .grammar_mask_gate
            .as_ref()
            .filter(|late| inputs.k > 0 && !late.abandoned());
        let masked = late.is_some()
            || row_masks.is_some_and(|rows| rows.iter().flatten().any(Option::is_some));
        let slot = self.slots.pinned_bitmask;
        if !masked && self.bitmask_baseline && self.cpu.contains_key(&slot) {
            return None;
        }
        self.bitmask_baseline = !masked;
        let shape = [
            i64::try_from(batch.batch_size()).expect("batch fits i64"),
            i64::try_from(positions).expect("positions fit i64"),
            i64::try_from(self.sampleable.packed_len()).expect("packed vocab fits i64"),
        ];
        let rows = batch.batch_size() * positions;
        if let Some(late) = late {
            // The slot is written once the masks are published; until then it
            // only has to exist, at its baked address, for the graph to wait on.
            if !self.cpu.contains_key(&slot) {
                let words = self.sampleable.filled_rows(rows);
                let host = self.bitmask_host(rt, words);
                self.cpu(rt, slot, CpuValue::PackedMask(host), &shape);
            }
            let Some(CpuValue::PackedMask(buffer)) = self.cpu.get_mut(&slot) else {
                unreachable!("the bitmask slot holds a packed mask");
            };
            return Some(BitmaskFill::new(
                buffer.words_mut(),
                None,
                Some(Arc::clone(late)),
                batch.batch_size(),
                positions,
                Arc::clone(&self.sampleable),
            ));
        }
        if let Some(CpuValue::PackedMask(buffer)) = self.cpu.get_mut(&slot) {
            if defer {
                return Some(BitmaskFill::new(
                    buffer.words_mut(),
                    row_masks.map(<[_]>::to_vec),
                    None,
                    batch.batch_size(),
                    positions,
                    Arc::clone(&self.sampleable),
                ));
            }
            refresh_pinned_bitmask(
                buffer.words_mut(),
                row_masks,
                batch.batch_size(),
                positions,
                &self.sampleable,
                true,
            );
        } else {
            let mut buffer = self.sampleable.filled_rows(rows);
            refresh_pinned_bitmask(
                &mut buffer,
                row_masks,
                batch.batch_size(),
                positions,
                &self.sampleable,
                false,
            );
            let host = self.bitmask_host(rt, buffer);
            self.cpu(rt, slot, CpuValue::PackedMask(host), &shape);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{
        GrammarMaskGate, ReadyBatch, RequestId, SequenceInfo,
        minimax_m3_dspark_contract::DsparkSlots, test_util::FakeBridge,
    };
    use engine_spec_step::{SpecSamplingParams, SpecStepInputs};
    use smallvec::smallvec;

    use super::*;

    const K: usize = 2;
    /// 96 ids in three words, of which the first 64 are sampleable.
    const BASELINE: [u32; 3] = [u32::MAX, u32::MAX, 0];

    fn map(rt: &mut FakeBridge) -> DsparkInputMap {
        let splits = [0, 2, 2, 2, 2, 2, 2, 2, 2];
        DsparkInputMap::new(rt, &DsparkSlots::new(1), splits, 1, K, 96, 64).with_pinned_host(true)
    }

    /// Two decode rows; the second carries `mask` at every position.
    fn step(mask: Option<u32>) -> (ReadyBatch, SpecStepInputs) {
        let mut batch = ReadyBatch::default();
        for id in 1..=2 {
            batch.sequences.push(SequenceInfo {
                id: RequestId(id),
                ..Default::default()
            });
        }
        batch.spec_bitmasks = Some(vec![
            vec![None; K + 1],
            vec![mask.map(|word| vec![word]); K + 1],
        ]);
        let inputs = SpecStepInputs {
            batch_size: 2,
            k: K,
            next_k: K,
            draft_tokens: smallvec![smallvec![0; K]; 2],
            sampling: SpecSamplingParams {
                per_row_seed: smallvec![0; 2],
                per_row_temperature: smallvec![0.0; 2],
                per_row_top_k: smallvec![1; 2],
                per_row_top_p: smallvec![1.0; 2],
                max_k: 1,
                min_top_p: 1.0,
            },
            per_row: None,
        };
        (batch, inputs)
    }

    fn slot(map: &mut DsparkInputMap) -> Vec<u32> {
        let Some(CpuValue::PackedMask(buffer)) = map.cpu.get_mut(&map.slots.pinned_bitmask) else {
            panic!("bitmask slot unallocated");
        };
        buffer.words_mut().to_vec()
    }

    /// The second row's positions hold `word` in the first id word and deny
    /// the rest; the first row keeps the baseline.
    fn masked(word: u32) -> Vec<u32> {
        let mut words = BASELINE.repeat(K + 1);
        for _ in 0..=K {
            words.extend([word, 0, 0]);
        }
        words
    }

    fn constants(rt: &mut FakeBridge) -> DsparkConstants {
        DsparkConstants::new(rt, 1, &[1, 1, 1], 16, 8, 0, 8).expect("flag allocated")
    }

    #[test]
    fn captured_maps_view_one_buffer_per_input() {
        let mut rt = FakeBridge::new().with_completion_flags();
        let constants = constants(&mut rt);
        let shared = |rt: &mut FakeBridge| {
            rt.alloc_calls()
                .iter()
                .filter(|a| a.name == "_m3_dspark_shared_input")
                .map(|a| a.shape.clone())
                .collect::<Vec<_>>()
        };
        let trackers: Vec<_> = [2, 8, 5]
            .into_iter()
            .map(|rows| {
                constants
                    .shared_view(&mut rt, 1, 7, &[rows, 3], Dtype::Float32, 0)
                    .expect("fits the captured rows")
                    .1
            })
            .collect();
        assert_eq!(
            shared(&mut rt),
            [vec![8, 3]],
            "one buffer at the captured rows"
        );
        assert!(
            trackers.iter().all(|t| Arc::ptr_eq(t, &trackers[0])),
            "every map over the buffer shares its zeroed rows"
        );
        assert!(
            constants
                .shared_view(&mut rt, 1, 7, &[9, 3], Dtype::Float32, 0)
                .is_none()
        );
        assert!(
            constants
                .shared_view(&mut rt, 1, 7, &[2, 4], Dtype::Float32, 0)
                .is_none()
        );
        // A replica's input holds its share of the rows.
        assert!(
            constants
                .shared_view(&mut rt, 2, 8, &[4, 3], Dtype::Float32, 0)
                .is_some()
        );
        assert!(
            constants
                .shared_view(&mut rt, 2, 8, &[5, 3], Dtype::Float32, 0)
                .is_none()
        );
        assert_eq!(shared(&mut rt)[1], [4, 3]);
    }

    #[test]
    fn a_write_under_the_step_in_flight_comes_back_unapplied() {
        let mut rt = FakeBridge::new().with_host_pads();
        let mut map = map(&mut rt);
        let (batch, inputs) = step(Some(0b101));
        assert!(map.stage_bitmask(&mut rt, &batch, &inputs, false).is_none());
        assert_eq!(slot(&mut map), masked(0b101));

        let (batch, inputs) = step(Some(0b110));
        let fill = map
            .stage_bitmask(&mut rt, &batch, &inputs, true)
            .expect("deferred");
        assert_eq!(
            slot(&mut map),
            masked(0b101),
            "the step in flight copies it"
        );
        fill.write();
        assert_eq!(slot(&mut map), masked(0b110));

        // Restoring the baseline is a write too, and once it lands an
        // unmasked step leaves the slot alone.
        let (batch, inputs) = step(None);
        let fill = map
            .stage_bitmask(&mut rt, &batch, &inputs, true)
            .expect("deferred");
        fill.write();
        assert_eq!(slot(&mut map), BASELINE.repeat(2 * (K + 1)));
        assert!(map.stage_bitmask(&mut rt, &batch, &inputs, true).is_none());
    }

    #[test]
    fn a_pending_fill_leaves_the_gate_to_its_worker() {
        let mut rt = FakeBridge::new()
            .with_completion_flags()
            .with_host_pads()
            .with_gated_host_tasks();
        let constants = constants(&mut rt);
        let mut map = map(&mut rt);
        let (batch, inputs) = step(Some(0b101));
        assert!(map.stage_bitmask(&mut rt, &batch, &inputs, false).is_none());
        let flag = constants.flag as *mut core::ffi::c_void;
        assert_eq!(rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);

        let (batch, inputs) = step(Some(0b110));
        let fill = map
            .stage_bitmask(&mut rt, &batch, &inputs, true)
            .expect("deferred");
        assert!(constants.defer(&mut rt, fill).is_ok());
        assert_eq!(slot(&mut map), masked(0b101));
        let signal = rt.run_host_task_until_signal().expect("fill reached");
        assert_eq!(slot(&mut map), masked(0b110));
        assert_eq!(rt.completion_flag_value(flag), 0);
        signal();
        assert_eq!(rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
        assert_eq!(rt.execution_order(), ["signal", "gated_task", "task_ran"]);
    }

    #[test]
    fn a_bridge_without_host_tasks_hands_the_fill_back() {
        let mut rt = FakeBridge::new().with_completion_flags().with_host_pads();
        let constants = constants(&mut rt);
        let mut map = map(&mut rt);
        let (batch, inputs) = step(Some(0b101));
        assert!(map.stage_bitmask(&mut rt, &batch, &inputs, false).is_none());
        let (batch, inputs) = step(Some(0b110));
        let fill = map
            .stage_bitmask(&mut rt, &batch, &inputs, true)
            .expect("deferred");
        let Err(task) = constants.defer(&mut rt, fill) else {
            panic!("the fake bridge has no host tasks");
        };
        let flag = constants.flag as *mut core::ffi::c_void;
        assert_eq!(rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
        task();
        assert_eq!(rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
        assert_eq!(slot(&mut map), masked(0b110));
    }

    /// A step whose masks the scheduler publishes after launch.
    fn late_step() -> (ReadyBatch, SpecStepInputs, Arc<GrammarMaskGate>) {
        let (mut batch, inputs) = step(None);
        batch.spec_bitmasks = None;
        let late = Arc::new(GrammarMaskGate::default());
        batch.grammar_mask_gate = Some(Arc::clone(&late));
        (batch, inputs, late)
    }

    #[test]
    fn late_masks_reach_the_slot_once_published() {
        let mut rt = FakeBridge::new().with_host_pads();
        let mut map = map(&mut rt);
        let (batch, inputs, late) = late_step();
        // Late even on a map no step uses: the masks do not exist yet.
        let fill = map
            .stage_bitmask(&mut rt, &batch, &inputs, false)
            .expect("a gated fill");
        assert_eq!(slot(&mut map), BASELINE.repeat(2 * (K + 1)));
        assert!(late.publish(vec![vec![None; K + 1], vec![Some(vec![0b110]); K + 1]]));
        fill.write();
        assert_eq!(slot(&mut map), masked(0b110));
    }

    #[test]
    fn late_masks_land_in_the_map_rows_of_a_padded_step() {
        let mut rt = FakeBridge::new().with_host_pads();
        let mut map = map(&mut rt);
        let (batch, inputs, late) = late_step();
        let mut fill = map
            .stage_bitmask(&mut rt, &batch, &inputs, false)
            .expect("a gated fill");
        // One published row, padded into the map's second row.
        fill.set_rows(Arc::from(vec![1]));
        assert!(late.publish(vec![vec![Some(vec![0b110]); K + 1]]));
        fill.write();
        assert_eq!(slot(&mut map), masked(0b110));
    }

    #[test]
    fn an_abandoned_late_fill_writes_the_baseline() {
        let mut rt = FakeBridge::new().with_host_pads();
        let mut map = map(&mut rt);
        let (batch, inputs) = step(Some(0b101));
        assert!(map.stage_bitmask(&mut rt, &batch, &inputs, false).is_none());
        let (batch, inputs, late) = late_step();
        let fill = map
            .stage_bitmask(&mut rt, &batch, &inputs, true)
            .expect("a gated fill");
        late.abandon();
        fill.write();
        assert_eq!(slot(&mut map), BASELINE.repeat(2 * (K + 1)));
        // Staged again once abandoned, the step is an unmasked one.
        let fill = map.stage_bitmask(&mut rt, &batch, &inputs, true);
        assert!(fill.is_some_and(|fill| fill.late().is_none()));
    }
}
