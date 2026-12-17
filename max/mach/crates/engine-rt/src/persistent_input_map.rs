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
//! Executor-owned persistent GPU input map.
//!
//! [`PersistentInputMap`] owns the per-step tensor map that gets handed
//! to [`engine_core::RuntimeBridge::execute_model`]. It allocates the
//! max-sized GPU buffers once at engine init, wires fixed slots
//! permanently, and re-slices the variable-size buffers each step to
//! match the current batch's shape. The owning [`crate::Executor`] holds it
//! exclusively on the engine loop thread; the scheduler
//! never touches it.
//!
//! Send / !Sync: `PersistentInputMap` is auto-`Send` (every field is
//! `Send`) but `!Sync`. `CAPIHandle` is `!Sync` by design (see the
//! T12 narrowing), so the owned `TensorHandle`s + `TensorMapHandle`
//! make the whole struct `!Sync` automatically. That matches the
//! actual invariant — only the engine loop, which owns the map
//! ever calls `update`/`map`.

use engine_core::{
    Cardinality, Config, DispatchMetadataField, Dtype, ExtraInputKind, InputSlotMap,
    MetadataResidency, ModelParams, ReadyBatch, RuntimeBridge, TensorHandle, TensorMapHandle,
    config::KVCacheConfig,
    mixed_step_split::{MIXED_STEP_SPLIT_SHAPE, MixedStepSplitRecord, zero_split_records},
    phase,
    phase::Phase,
};
use smallvec::SmallVec;

use crate::{
    ep_init::{EP_NUM_POINTER_TABLES, EpHandshake},
    graph_input_stager::{DeviceBacking, GraphInputStager, InputDescriptor},
    kv_leaves::{RowLeaf, UnifiedKv},
};

/// FALLBACK signal-buffer size in bytes, used only when MEF introspection is
/// unavailable (test fakes / non-introspectable bridges). The actual size comes
/// from the MEF's declared signal input
/// ([`RuntimeBridge::input_size_bytes`](engine_core::RuntimeBridge::input_size_bytes));
/// this matches `Signals.NUM_BYTES` (`max.nn.legacy.comm.allreduce`): 1 MB for the
/// `Signal` struct + 256 MB comm scratch.
pub const SIGNAL_BYTES: i64 = (1 + 256) * 1024 * 1024;

/// `max_lengths` is a one-step `[1, 2]` `u32` buffer, allocated with room to
/// spare; the wired pointer is refreshed any time the vec reallocates.
const MAX_LENGTHS_INITIAL_CAPACITY: usize = 16;

/// The per-step device inputs a [`MutableInputSet`] stages. Per-class and
/// per-replica inputs are keyed by both, since a DP replica's devices read
/// their own rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PimInput {
    Tokens,
    DecoderPositionIds,
    TokenPositions,
    RowOffsets,
    CacheLengths { class: usize, replica: usize },
    LookupTable { class: usize, replica: usize },
    RowIds { leaf: usize, replica: usize },
    ImageEmbeddings,
    ImageTokenIndices,
    DispatchRecord { group: usize, replica: usize },
}

/// Persistent GPU buffer + tensor-map owner.
///
/// Constructed once at engine init via [`PersistentInputMap::new`];
/// [`update`](Self::update) is called per step to H2D-copy variable
/// inputs and re-slice the map's variable-size views.
///
/// The bridge and KV cache are passed at use time (constructor +
/// each `update`) rather than stored. C++ stores `KVCacheManager&`
/// as a member; Rust threads it through the call site to avoid a
/// long-lived borrow into the owning `Executor`'s KV cache — see the
/// T13 divergence note. Callers retain ownership of the bridge and
/// the KV cache and pass them in by mut/shared reference per step.
///
/// CPU scalar buffers are heap-allocated (`Box` / `Vec`) so the
/// addresses passed to
/// [`RuntimeBridge::wire_scalar_slot`](engine_core::RuntimeBridge::wire_scalar_slot)
/// stay stable even if `PersistentInputMap` itself moves.
pub struct PersistentInputMap {
    /// The complete mutable-input set, one under overlap too: `launch(N+1)`
    /// rewrites the buffers `forward(N)` may still be reading on the stream.
    ///
    /// That is safe because the overlap launch returns only once every kernel
    /// of step N is submitted (`finish_overlap_launch` in `executor.rs`). Every
    /// device input is written by an H2D copy (`copy_to_tensor`) or a realize
    /// scatter enqueued on the stream the forward runs on, so it lands after
    /// step N's kernels. A host scalar is read by the routine that consumes it
    /// when that routine submits its kernel, which the same barrier orders
    /// before the rewrite. A second set bought nothing the barrier does not,
    /// and doubled the graph captures.
    set: Box<MutableInputSet>,

    // `model` is read from `update()` (slot lookups). No external
    // borrow risk, so drop order is unconstrained.
    model: ModelParams,
}

/// One complete set of mutable per-step input buffers plus the tensor map that
/// wires them. See [`PersistentInputMap::set`] for why overlap needs only one.
///
/// This set owns its own `cache_lengths` / `lookup_table` GPU tensors rather
/// than viewing the KV cache's persistent metadata tensors: nothing outside
/// this map reads the KV cache's copies.
struct MutableInputSet {
    /// The persistent input tensor map (reused every step).
    ///
    /// Declared first so it drops first: the map holds wired pointers
    /// into the persistent GPU tensors and the CPU scalar buffers
    /// below it. Releasing the map before the wired storage matches
    /// the C++ destruction order and avoids depending on whatever
    /// refcounting MAX may or may not do internally.
    map: TensorMapHandle,

    /// Every per-step device input of this set: tokens, positions, row
    /// offsets, the per-class KV metadata, the state pool's row ids, the
    /// vision inject rows and the device-resident dispatch records. Dropped
    /// after the map, which borrows its views.
    stager: GraphInputStager<PimInput>,
    /// Devices the graph runs on, the attention replicas they form, and the
    /// KV classes (one per paged leaf) whose tables are staged.
    n_devices: usize,
    dp: usize,
    n_classes: usize,
    /// Copies of `row_offsets` the graph declares (`count(n_devices)`).
    n_row_offsets: usize,
    /// One `[layers, max_batch]` row-id table per device for each coupled
    /// recurrent leaf. Zero on a model with no pool.
    n_row_id_devices: usize,
    /// Per KV group: whether its dispatch record is device-resident (MLA
    /// decode, sparse attention, indexer), and so staged every step.
    device_records: SmallVec<[bool; 2]>,
    /// Executor-produced vision output view wired directly into the language
    /// graph for the single-device fresh-miss fast path. Owned by the input set
    /// so the map never holds the only reference to a local view that drops
    /// when `update()` returns.
    transient_device_image_embeddings_view: TensorHandle,
    image_embedding_copies: usize,
    image_token_index_copies: usize,
    /// The unified cache this set is wired to.
    unified: UnifiedKv,
    /// KV group → the index of its own lookup-table tensors (every paged leaf
    /// has its own, so this is the identity), so `update` wires each group's
    /// slots from its tensors.
    group_class: SmallVec<[usize; 2]>,
    /// Row capacity of the staged vision inputs
    /// (`config.max_image_embedding_rows`). A batch's `vision.rows` must not
    /// exceed it — checked in `update` before re-slicing.
    image_embedding_row_capacity: usize,
    /// Per-device text-only image placeholders + comm signal buffers, laid
    /// out device-major. A graph can require, per registered device,
    /// one zero-row image-embedding tensor and one zero-length
    /// image-token-index tensor even on text-only steps. Wired in `new` and
    /// re-wired by `update`'s `None` (text) path after a vision step re-slices
    /// device 0's slot. One entry each on the single-device default.
    empty_image_embeddings: SmallVec<[TensorHandle; 1]>,
    empty_image_token_indices: SmallVec<[TensorHandle; 1]>,
    #[allow(dead_code)]
    signal_buffers: SmallVec<[TensorHandle; 1]>,
    /// [`InputSlotMap::token_positions`]' host rows, rebuilt every step.
    token_positions_host: Vec<u32>,
    /// Decode indexer score scratch, one per device. Allocated
    /// once and never replaced: a captured graph replays against these
    /// addresses. The kernel writes before it reads, so it is not zeroed.
    #[allow(dead_code)]
    indexer_score_scratch: SmallVec<[TensorHandle; 1]>,

    /// Owned copies of the ep-init handshake's host pointer tables (one
    /// `u64[n_devices]` per table, forward-slot order send×G, recv×G,
    /// recv-count×G). Wired once via `wire_scalar_slot`; the map borrows into
    /// them, so they live here. Empty for a model without EP inputs.
    #[allow(dead_code)]
    ep_pointer_tables: SmallVec<[Box<[u64]>; EP_NUM_POINTER_TABLES]>,
    /// Host replica of `row_offsets` for a model declaring
    /// [`ExtraInputKind::HostRowOffsets`]. Capacity is fixed at
    /// `max_batch + 1` so per-step `extend_from_slice` never reallocates
    /// (the wired pointer must stay stable within a step); the slot is
    /// rewired each step because its shape varies with the batch.
    host_row_offsets_buf: Vec<u32>,
    /// Cumulative replica row bounds, wired once and refreshed in place.
    data_parallel_splits: Box<[i64]>,
    dp_dispatch_metadata: Vec<Vec<Box<[i64]>>>,
    /// Stable replica-local query/cache maxima, shared within each TP group.
    dp_max_lengths: Box<[[u32; 2]]>,
    /// Each replica's mixed-step split record, wired to the `mixed_step_split`
    /// slot of every group on the replica's devices; empty for an export
    /// whose leaves do not declare it.
    split_records: Box<[MixedStepSplitRecord]>,
    /// Indexer allocation width is derived on the host and frozen by capture.
    dp_indexer_capture_bound: Option<u32>,
    /// SMs the KV cache sizes its split-K dispatch for; the replica-local
    /// records rebuilt here have to agree with the cache's.
    sm_count: usize,
    /// Constant-0 thinking-phase context length for a model declaring
    /// [`ExtraInputKind::BatchContextLengths`]. Wired once.
    #[allow(dead_code)]
    batch_context_lengths: Box<i32>,
    /// [`InputSlotMap::batch_context_length`]'s values, refreshed every
    /// step: one whole-batch sum, or one per attention replica when the field
    /// is per device.
    summed_page_aligned_context_length: Box<[i32]>,
    /// [`ExtraInputKind::TotalContextLength`]: one value per attention replica,
    /// shared only by the devices in that replica.
    /// Refreshed in place per step.
    total_context_length: Box<[u32]>,

    /// CPU scalar buffer: rank-0 `i64`. `Box`ed so the address stays
    /// stable across moves of the outer struct and across `update()`
    /// in-place writes through the wired pointer.
    return_n_logits: Box<i64>,
    /// CPU scalar buffer for `max_lengths`, two `u32`s. The wired pointer is
    /// refreshed whenever the vec reallocates.
    max_lengths_buf: Vec<u32>,
    cached_max_lengths_steps: i64,
    /// One dispatch-metadata record per KV cache group. Length is the
    /// group's model-defined schema (`KVCacheConfig::dispatch_metadata`; 4
    /// for the default split-K schema). Boxed for the same address-stability
    /// reason as `return_n_logits`.
    dispatch_metadata_bufs: SmallVec<[Box<[i64]>; 2]>,
    /// MLA's eighth slot: the split-K fan-out per view, one entry per view.
    /// One buffer per replica: under DP each replica's decode view has its
    /// own fan-out.
    mla_num_partitions_bufs: SmallVec<[Vec<Box<[i64]>>; 2]>,
    /// Where `NumPartitions` and `DecodeNumPartitions` sit in each group's
    /// record, so the eighth slot is filled from the record rather than
    /// recomputed. `None` for a group with no eighth slot, or whose schema
    /// omits the field.
    mla_np_field_index: SmallVec<[Option<usize>; 2]>,
    mla_decode_np_field_index: SmallVec<[Option<usize>; 2]>,
    /// Page-to-page distance per KV cache group (and its scales group's):
    /// `int64[1]` CPU scalar, -1 for contiguously packed pages. A boxed stable
    /// address, like the dispatch metadata buffers. The fields are kept alive
    /// to keep wired pointers valid; the layout never changes them per step.
    #[allow(dead_code)]
    page_stride_bufs: SmallVec<[Box<[i64]>; 2]>,
    #[allow(dead_code)]
    scales_page_stride_bufs: SmallVec<[Box<[i64]>; 2]>,
}

/// Wires every slot of `map` that reads the unified KV arena: each KV group's
/// `kv_blocks` on every device (a quantized group's scales group too), and
/// each coupled recurrent leaf's pool. Called when a set is built and again
/// when the arena moves ([`PersistentInputMap::rewire_kv`]), so the two
/// cannot disagree.
fn wire_kv_views(
    rt: &mut dyn RuntimeBridge,
    map: &mut TensorMapHandle,
    slots: &InputSlotMap,
    unified: &UnifiedKv,
    n_devices: usize,
) {
    for g in 0..slots.kv_cache_group_start.len() {
        for d in 0..n_devices {
            rt.wire_slot(map, slots.kv_blocks(g, d), unified.kv_blocks(g, d));
            // A quantized group's scales live in their own KV group.
            if let (Some(scales_group), Some(scales_slot), Some(_)) = (
                slots.scales_group(g),
                slots.kv_scales(g, d),
                slots.scales_page_stride(g, d),
            ) {
                rt.wire_slot(map, scales_slot, unified.kv_blocks(scales_group, d));
            }
        }
    }
    // One pool per coupled leaf per device at fixed slots; the row-id tables
    // are staged per step in `update`.
    if let Some(pool_slots) = slots.state_pool {
        for device in 0..pool_slots.n_devices {
            for (leaf, &id) in unified.coupled().iter().enumerate() {
                rt.wire_slot(
                    map,
                    pool_slots.pool_on(device, leaf),
                    unified.leaf_pool(id, device),
                );
            }
        }
    }
}

impl PersistentInputMap {
    /// Allocate the persistent input set and wire fixed slots.
    ///
    /// Over the unified KV cache: every KV group's `kv_blocks` is its own
    /// leaf's view, each paged leaf has its own lookup table, and the conv and
    /// recurrent pools are their leaves' views with a row-id table each (built
    /// by the manager from each request's own pages). Requires
    /// `kv.cache().allocate` to have run first. The step inputs come from
    /// [`ReadyBatch::kv_steps`](engine_core::ReadyBatch::kv_steps). `ep` is the
    /// ep-init handshake result, required when the model declares EP extra
    /// inputs (its counter tensors are borrowed into the map, so the
    /// handshake must outlive this map); `None` for every dense model.
    pub fn new(
        config: &Config,
        model: &ModelParams,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        ep: Option<&EpHandshake>,
    ) -> Self {
        Self {
            set: Box::new(MutableInputSet::new(config, model, rt, kv, ep, true)),
            model: model.clone(),
        }
    }

    /// H2D-copy variable inputs into the set (non-overlap path). See
    /// [`update_overlap`](Self::update_overlap) for the overlap path. The
    /// step inputs ride `batch.kv_steps`.
    ///
    /// # Panics
    /// When the batch carries no KV steps.
    pub fn update(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        let Self { set, model } = self;
        set.update(rt, batch, model);
    }

    /// The DP dispatch record `update` last staged for group `g` on device
    /// `d`, for tests that check what the eager path bakes against what the
    /// capture key hashes.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn staged_dp_dispatch_record(&self, g: usize, d: usize) -> &[i64] {
        &self.set.dp_dispatch_metadata[g][d]
    }

    /// Overlap path: H2D-copy variable inputs into the set and return its map
    /// for the launch dispatch. The decode-token slot is wired with the
    /// normal host-token H2D as a placeholder; the overlap launch chain then
    /// realizes the true decode tokens on-device by scattering into this set's
    /// token buffer in place (the in-place helper: a replay cannot rewire a
    /// slot).
    pub fn update_overlap(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
    ) -> &mut TensorMapHandle {
        let Self { set, model } = self;
        set.update(rt, batch, model);
        &mut set.map
    }

    /// The currently wired decode-token tensor — the token feed's
    /// destination. `None` before the first `update` wires a view.
    #[must_use]
    pub fn tokens_tensor(&self) -> Option<&TensorHandle> {
        self.set.stager.staged_view(PimInput::Tokens, 0)
    }

    /// Wires every KV slot again from the unified cache's
    /// current views: the sized cache's once a stand-in was sized
    /// (`UnifiedKv::size`). Nothing may be in flight, and nothing captured
    /// against the old views.
    pub fn rewire_kv(&mut self, rt: &mut dyn RuntimeBridge) {
        let Self { set, model } = self;
        set.rewire_kv(rt, model);
    }

    /// The persistent input tensor map, without touching its contents. Graph
    /// capture replays against this, having staged through
    /// [`update_overlap`](Self::update_overlap) first.
    pub fn map(&mut self) -> &mut TensorMapHandle {
        &mut self.set.map
    }

    /// Read-only access to the persistent input tensor map.
    #[must_use]
    pub fn map_ref(&self) -> &TensorMapHandle {
        &self.set.map
    }
}

impl MutableInputSet {
    /// Allocate one set's persistent GPU buffers and wire its fixed slots.
    ///
    /// Requires `kv_cache.allocate(&mut rt)` to have run first — wires the
    /// KV cache's `kv_blocks` tensors (shared, read-only).
    // Capacity/shape sizes are cast to i64 to match the MAX C ABI's int64 shape
    // elements; each is bounded by config limits, so the wrap is intentional.
    #[allow(
        clippy::cast_possible_wrap,
        clippy::too_many_lines,
        clippy::too_many_arguments
    )]
    fn new(
        config: &Config,
        model: &ModelParams,
        rt: &mut dyn RuntimeBridge,
        unified: &UnifiedKv,
        ep: Option<&EpHandshake>,
        vision_inject_capable: bool,
    ) -> Self {
        let slots = &model.input_slots;
        slots.validate().expect(
            "InputSlotMap fails validate() (incl. field_cardinality) — call it before constructing PersistentInputMap",
        );

        // Max-sized backings for the variable-size inputs, declared to the
        // stager below. Tokens and positions ride one shared copy on device 0
        // (the TP graph declares a single copy — `ExtraInputKind::width` is 1
        // at every device count); `[3, max_tokens]` bounds any step's view.
        let max_tokens = (config.max_batch_size * config.max_seq_len) as i64;

        let n_devices = config.effective_device_ordinals().len();
        let dp = model.data_parallel_degree();
        // The devices of replica `r`, which read only that replica's rows.
        let replica_devices = |r: usize| -> SmallVec<[usize; 2]> {
            (r * (n_devices / dp)..(r + 1) * (n_devices / dp)).collect()
        };
        let mut inputs: Vec<InputDescriptor<PimInput>> = Vec::new();
        inputs.push(InputDescriptor::new(
            PimInput::Tokens,
            Dtype::Int64,
            &[max_tokens],
            &[0],
            "_tokens_gpu",
        ));
        if slots
            .extra_input_of_kind(ExtraInputKind::DecoderPositionIds)
            .is_some()
        {
            inputs.push(InputDescriptor::new(
                PimInput::DecoderPositionIds,
                Dtype::Int64,
                &[3, max_tokens],
                &[0],
                "_pim_decoder_position_ids",
            ));
        }
        if slots.has_slot(slots.token_positions) {
            inputs.push(InputDescriptor::new(
                PimInput::TokenPositions,
                Dtype::Uint32,
                &[max_tokens],
                &[0],
                "_pim_token_positions",
            ));
        }

        // `row_offsets` is per-device for a model whose TP graph declares it
        // (Gemma 4 consumes one per device); otherwise one shared copy. The copy
        // count is its cardinality `count(n_devices)` — 1 on the single-device /
        // shared default, `n_devices` when per-device. Under TP the data is
        // replicated, so one host buffer fans out to every copy, each on its own
        // device (the shim rejects device-mismatched inputs).
        let max_row_offsets = (config.max_batch_size as i64) + 1;
        let n_row_offsets = model
            .input_slots
            .field_cardinality
            .row_offsets
            .count(n_devices)
            .max(1);
        let row_offset_devices: SmallVec<[usize; 2]> = (0..n_row_offsets).collect();
        inputs.push(InputDescriptor::new(
            PimInput::RowOffsets,
            Dtype::Uint32,
            &[max_row_offsets],
            &row_offset_devices,
            "_row_offsets_gpu",
        ));

        // Set-owned per-device KV metadata, mirroring the KV page table's
        // allocation (`page_table.rs::allocate`): cache_lengths is
        // `[max_batch]`, lookup_table is `[max_batch, effective_lut_width]`,
        // both u32. Each device gets its own copy (the shim rejects
        // device-mismatched inputs); a replica's devices share its rows.
        let max_batch_i64 = config.max_batch_size as i64;
        // The unified cache has no allocation classes: every paged leaf (target
        // and draft groups) gets its own tables, keyed by its group.
        let n_classes = unified.n_groups().max(1);
        // The base MEF may declare fewer KV groups than the model carries:
        // under spec decode the draft head's group is appended to
        // `kv_cache_configs` for the fused spec MEF alone (the spec adapter
        // wires it there), and the base graph has no slot for it. Wire the
        // slot map's prefix; appended groups are tail-only by construction.
        let num_base_groups = model.input_slots.kv_cache_group_start.len();
        assert!(
            num_base_groups <= model.kv_cache_configs.len(),
            "the input slot map declares {num_base_groups} KV groups but the model \
             carries only {}",
            model.kv_cache_configs.len(),
        );
        let group_class: SmallVec<[usize; 2]> = (0..num_base_groups).collect();
        let lut_width_i64 = unified.lut_width() as i64;
        for class in 0..n_classes {
            for replica in 0..dp {
                inputs.push(InputDescriptor::new(
                    PimInput::CacheLengths { class, replica },
                    Dtype::Uint32,
                    &[max_batch_i64],
                    &replica_devices(replica),
                    "_pim_cache_lengths",
                ));
                inputs.push(InputDescriptor::new(
                    PimInput::LookupTable { class, replica },
                    Dtype::Uint32,
                    &[max_batch_i64, lut_width_i64],
                    &replica_devices(replica),
                    "_pim_lookup_table",
                ));
            }
        }

        // Unified: each coupled recurrent leaf gets a row-id table of its own.
        // The contents change every step, so they are set-owned: overlap must
        // not let `launch(N+1)` overwrite what `forward(N)` still reads.
        let mut n_row_id_devices = 0;
        if let Some(pool_slots) = slots.state_pool {
            let kv = unified;
            assert!(
                pool_slots.is_pooled(),
                "the unified KV cache binds only the pooled recurrent ABI",
            );
            assert_eq!(
                kv.layers(),
                pool_slots.num_layers,
                "the leaf geometry and the slot map disagree on the layer count",
            );
            assert_eq!(
                kv.layers_of(RowLeaf::Tail),
                pool_slots.has_tail().then(|| pool_slots.num_tail_layers()),
                "the tail leaf and the slot map disagree on the tail layer count",
            );
            assert_eq!(
                kv.coupled().len(),
                pool_slots.pooled_leaves(),
                "the leaf geometry and the slot map disagree on the pooled leaves",
            );
            assert_eq!(
                pool_slots.n_devices,
                kv.n_devices(),
                "the leaf device count and the slot map disagree",
            );
            n_row_id_devices = kv.n_devices();
            let pool_dp = dp.min(n_row_id_devices);
            let pool_replica = |r: usize| -> SmallVec<[usize; 2]> {
                (r * (n_row_id_devices / pool_dp)..(r + 1) * (n_row_id_devices / pool_dp)).collect()
            };
            for replica in 0..pool_dp {
                for (leaf, &id) in kv.coupled().iter().enumerate() {
                    let layers = kv.leaf_layers(id);
                    inputs.push(InputDescriptor::new(
                        PimInput::RowIds { leaf, replica },
                        Dtype::Uint32,
                        &[
                            i64::try_from(layers).expect("layer count fits in i64"),
                            max_batch_i64,
                        ],
                        &pool_replica(replica),
                        &format!("_pim_row_ids_{leaf}"),
                    ));
                }
            }
        }

        // Per-device text-only image placeholders + comm signal buffers, laid
        // out device-major (`[image_embeddings × N][image_token_indices × N]
        // [signal_buffers × N]`). Each device `d`'s buffer is allocated ON
        // device `d`: the execution shim rejects a dispatch whose input tensor's
        // device doesn't match the MEF-declared input device. Each per-device
        // input type occupies N device-major slots `[base, base + N)`, validated
        // for this device count by `validate_device_major` at executor init. At
        // N == 1 this reduces to the single-slot, device-0 layout,
        // byte-identical to the pre-multi-device path. The image inputs follow
        // their declared cardinality instead: a graph that declares them once
        // gets one copy, on device 0.
        let image_embedding_copies = slots.field_cardinality.image_embeddings.count(n_devices);
        let image_token_index_copies = slots.field_cardinality.image_token_indices.count(n_devices);
        let mut empty_image_embeddings: SmallVec<[TensorHandle; 1]> = SmallVec::new();
        let mut empty_image_token_indices: SmallVec<[TensorHandle; 1]> = SmallVec::new();
        let mut signal_buffers: SmallVec<[TensorHandle; 1]> = SmallVec::new();
        if slots.has_slot(slots.image_embeddings) {
            assert!(
                model.hidden_size > 0,
                "hidden_size required for image embedding placeholder"
            );
            for d in 0..image_embedding_copies {
                let name = per_device_name("_empty_img_emb", d, n_devices);
                empty_image_embeddings.push(rt.alloc_gpu_tensor_on(
                    &name,
                    &[0, model.hidden_size as i64],
                    Dtype::Bfloat16,
                    d,
                ));
            }
        }
        if slots.has_slot(slots.image_token_indices) {
            for d in 0..image_token_index_copies {
                let name = per_device_name("_empty_img_idx", d, n_devices);
                empty_image_token_indices.push(rt.alloc_gpu_tensor_on(
                    &name,
                    &[0],
                    Dtype::Int32,
                    d,
                ));
            }
        }
        if slots.has_slot(slots.signal_buffer) {
            for d in 0..n_devices {
                let bytes = signal_buffer_bytes(rt.input_size_bytes(slots.signal_buffer + d));
                let name = per_device_name("_signal_buffer", d, n_devices);
                signal_buffers.push(rt.alloc_signal_buffer_on(&name, bytes, d));
            }
        }

        let mut indexer_score_scratch: SmallVec<[TensorHandle; 1]> = SmallVec::new();
        if let Some(shape) = indexer_scratch_shape(config, model, rt)
            .unwrap_or_else(|why| panic!("{why}; `Engine::initialize` checks this first"))
        {
            for d in 0..n_devices {
                let name = per_device_name("_pim_indexer_score_scratch", d, n_devices);
                indexer_score_scratch.push(rt.alloc_gpu_tensor_on(
                    &name,
                    &shape,
                    Dtype::Float32,
                    d,
                ));
            }
        }

        // Max-sized persistent vision-inject buffers, re-sliced per step whenever
        // a batch ships precomputed image embeddings. One per wired image slot,
        // like the text-only placeholders above: the graph-API TP language graph
        // declares the vision inputs per device at full hidden size, so `update`
        // replicates the same host rows into every device's buffer. Guarded by
        // the `image_embeddings` slot and sized by
        // `config.max_image_embedding_rows` (`0` → zero-row buffers, so only the
        // placeholders are ever wired and the text path is unaffected). A set
        // that can never receive vision rows (`!vision_inject_capable`) gets
        // zero-row buffers too; the capacity assert in `update` keeps a
        // misrouted vision batch loud.
        let image_embedding_row_capacity =
            if vision_inject_capable && slots.has_slot(slots.image_embeddings) {
                config.max_image_embedding_rows
            } else {
                0
            };
        if slots.has_slot(slots.image_embeddings) {
            assert!(
                model.hidden_size > 0,
                "hidden_size required for persistent image embeddings"
            );
            let devices: SmallVec<[usize; 2]> = (0..image_embedding_copies).collect();
            inputs.push(InputDescriptor::new(
                PimInput::ImageEmbeddings,
                Dtype::Bfloat16,
                &[
                    image_embedding_row_capacity as i64,
                    model.hidden_size as i64,
                ],
                &devices,
                "_pim_image_embeddings",
            ));
        }
        if slots.has_slot(slots.image_token_indices) {
            let devices: SmallVec<[usize; 2]> = (0..image_token_index_copies).collect();
            inputs.push(InputDescriptor::new(
                PimInput::ImageTokenIndices,
                Dtype::Int32,
                &[image_embedding_row_capacity as i64],
                &devices,
                "_pim_image_token_indices",
            ));
        }

        // Device-resident dispatch records: the kernel reads them on the
        // accelerator, so each device owns a buffer `update` refreshes. A
        // replica's devices share its record.
        let device_records: SmallVec<[bool; 2]> = (0..num_base_groups)
            .map(|g| {
                model.kv_cache_configs[g].dispatch_metadata.residency == MetadataResidency::Device
            })
            .collect();
        for (g, _) in device_records.iter().enumerate().filter(|(_, d)| **d) {
            let record_len = i64::try_from(model.kv_cache_configs[g].dispatch_metadata.len())
                .expect("dispatch metadata record len fits in i64");
            for replica in 0..dp {
                inputs.push(InputDescriptor::new(
                    PimInput::DispatchRecord { group: g, replica },
                    Dtype::Int64,
                    &[record_len],
                    &replica_devices(replica),
                    &format!("device_dispatch_metadata_g{g}"),
                ));
            }
        }
        let mut stager = GraphInputStager::with_layout(
            rt,
            "_pim",
            inputs,
            DeviceBacking::Stable,
            config.per_input_staging.into(),
        );

        // Build the persistent input map. Production callers reach
        // here via `model_registry::params_for_id`, which validates
        // the map at lookup time; if a hand-built map slipped past
        // that check (test fixture, custom registry), surface the
        // failure here instead of silently sizing the map to 0.
        let num_slots = slots.total_slots(n_devices).expect(
            "InputSlotMap claims no slots — call validate() before constructing PersistentInputMap",
        );
        let mut map = rt.create_input_map(num_slots);

        // `return_n_logits` is a CPU scalar: wired once, value updated
        // in-place each step.
        let mut return_n_logits = Box::new(0i64);
        // SAFETY: `return_n_logits` is heap-allocated; the pointer
        // stays valid for as long as the box (i.e. the whole
        // `PersistentInputMap`) lives.
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                slots.return_n_logits,
                std::ptr::from_mut::<i64>(&mut *return_n_logits).cast::<u8>(),
                &[1],
                Dtype::Int64,
            );
        }

        // Wire the per-device placeholders device-major: input type `T`'s
        // device `d` lands at `slots.T + d`. At N == 1 this is a single wire
        // per slot, identical to the pre-multi-device layout.
        for (d, t) in empty_image_embeddings.iter().enumerate() {
            rt.wire_slot(&mut map, slots.image_embeddings + d, t);
        }
        for (d, t) in empty_image_token_indices.iter().enumerate() {
            rt.wire_slot(&mut map, slots.image_token_indices + d, t);
        }
        for (d, t) in signal_buffers.iter().enumerate() {
            rt.wire_slot(&mut map, slots.signal_buffer + d, t);
        }
        for (d, t) in indexer_score_scratch.iter().enumerate() {
            rt.wire_slot(&mut map, slots.indexer_score_scratch + d, t);
        }

        // Per-KV-cache-group fixed slots, device-major: for each device the
        // group's `kv_blocks` (the per-device tensor on that device, storage-
        // wired), `page_stride` (a CPU scalar, `-1` when packed), and
        // `dispatch_metadata` (a CPU scalar; the record is replicated across
        // devices, so every device's slot borrows the one group buffer). At
        // N == 1 this is one wire per slot, identical to the pre-multi-device
        // layout.
        let num_groups = slots.kv_cache_group_start.len();
        let mut dispatch_metadata_bufs: SmallVec<[Box<[i64]>; 2]> =
            SmallVec::with_capacity(num_groups);
        let mut mla_num_partitions_bufs: SmallVec<[Vec<Box<[i64]>>; 2]> =
            SmallVec::with_capacity(num_groups);
        let mut mla_decode_np_field_index: SmallVec<[Option<usize>; 2]> =
            SmallVec::with_capacity(num_groups);
        let mut mla_np_field_index: SmallVec<[Option<usize>; 2]> =
            SmallVec::with_capacity(num_groups);
        let mut page_stride_bufs: SmallVec<[Box<[i64]>; 2]> = SmallVec::with_capacity(num_groups);
        let mut scales_page_stride_bufs: SmallVec<[Box<[i64]>; 2]> =
            SmallVec::with_capacity(num_groups);
        for g in 0..num_groups {
            // Record length is the group's model-defined schema; the default
            // split-K schema is 4, byte-identical to the pre-schema `[i64; 4]`.
            let schema = &model.kv_cache_configs[g].dispatch_metadata;
            let record_len = schema.len();
            dispatch_metadata_bufs.push(vec![0i64; record_len].into_boxed_slice());
            mla_num_partitions_bufs.push(
                (0..dp)
                    .map(|_| vec![0i64; schema.host_num_partitions_len()].into_boxed_slice())
                    .collect(),
            );
            page_stride_bufs.push(vec![unified.group_page_stride(g)].into_boxed_slice());
            scales_page_stride_bufs.push(
                vec![
                    slots
                        .scales_group(g)
                        .map_or(-1, |s| unified.group_page_stride(s)),
                ]
                .into_boxed_slice(),
            );
            // SAFETY: each `dispatch_metadata_bufs[g]` is heap-allocated and
            // stays alive for the lifetime of `self`; the box address survives
            // moves of the outer struct.
            let buf_ptr = dispatch_metadata_bufs[g].as_mut_ptr().cast::<u8>();
            let np_shape = [schema.host_num_partitions_len() as i64];
            let ps_ptr = page_stride_bufs[g].as_mut_ptr().cast::<u8>();
            let scales_ps_ptr = scales_page_stride_bufs[g].as_mut_ptr().cast::<u8>();
            let record_shape =
                [i64::try_from(record_len).expect("dispatch metadata record len fits in i64")];
            for d in 0..n_devices {
                let replica = d / (n_devices / dp);
                // SAFETY: same address-stability argument as `buf_ptr`.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut map,
                        slots.page_stride(g, d),
                        ps_ptr,
                        &[1],
                        Dtype::Int64,
                    );
                }
                // A quantized group's scales live in their own KV group with
                // their own page stride.
                if let (Some(_), Some(_), Some(stride_slot)) = (
                    slots.scales_group(g),
                    slots.kv_scales(g, d),
                    slots.scales_page_stride(g, d),
                ) {
                    // SAFETY: same address-stability argument as `buf_ptr`.
                    unsafe {
                        rt.wire_scalar_slot(
                            &mut map,
                            stride_slot,
                            scales_ps_ptr,
                            &[1],
                            Dtype::Int64,
                        );
                    }
                }
                match schema.residency {
                    // The host buffer IS the input; nothing is copied per step.
                    MetadataResidency::Host => unsafe {
                        rt.wire_scalar_slot(
                            &mut map,
                            slots.dispatch_metadata(g, d),
                            buf_ptr,
                            &record_shape,
                            Dtype::Int64,
                        );
                    },
                    // The kernel reads it on the accelerator, so each device
                    // owns a real buffer that `update` refreshes. Unlike the
                    // host record, this cannot be shared across devices: the
                    // shim rejects an input whose device disagrees with the
                    // MEF's declared one.
                    MetadataResidency::Device => {
                        let view =
                            stager.view_full(rt, PimInput::DispatchRecord { group: g, replica }, d);
                        rt.wire_slot(&mut map, slots.dispatch_metadata(g, d), view);
                    }
                }
                if let Some(slot) = slots.mla_num_partitions(g, d) {
                    // SAFETY: same address-stability argument as `buf_ptr`.
                    unsafe {
                        rt.wire_scalar_slot(
                            &mut map,
                            slot,
                            mla_num_partitions_bufs[g][replica]
                                .as_mut_ptr()
                                .cast::<u8>(),
                            &np_shape,
                            Dtype::Int64,
                        );
                    }
                }
            }
            mla_np_field_index.push(slots.mla_num_partitions(g, 0).and_then(|_| {
                schema
                    .fields
                    .iter()
                    .position(|f| *f == DispatchMetadataField::NumPartitions)
            }));
            mla_decode_np_field_index.push(slots.mla_num_partitions(g, 0).and_then(|_| {
                schema
                    .fields
                    .iter()
                    .position(|f| *f == DispatchMetadataField::DecodeNumPartitions)
            }));
        }

        // Every KV group's blocks (and its scales group's) and the state
        // pools: the arena's views, wired once here and again only when the
        // arena moves (`rewire_kv`).
        wire_kv_views(rt, &mut map, slots, unified, n_devices);
        // Extra-input tail (max/mach/docs/expert-parallelism.md, contract 2), fixed slots.
        // EP counters and pointer tables are engine-lifetime constants; the
        // DP scaffolding scalars are wired once here and refreshed in-place
        // per step (host_row_offsets is the exception — its shape varies, so
        // it is rewired in `update`).
        let mut ep_pointer_tables: SmallVec<[Box<[u64]>; EP_NUM_POINTER_TABLES]> = SmallVec::new();
        let mut data_parallel_splits = vec![0i64; dp + 1].into_boxed_slice();
        let mut dp_max_lengths = vec![[0u32; 2]; if dp > 1 { dp } else { 0 }].into_boxed_slice();
        if dp > 1 {
            for replica in 0..dp {
                let bounds = &mut dp_max_lengths[replica];
                for g in 0..num_base_groups {
                    for d in replica * (n_devices / dp)..(replica + 1) * (n_devices / dp) {
                        // SAFETY: boxed bounds remain owned by this input set;
                        // each scalar points at one of its two initialized values.
                        unsafe {
                            rt.wire_scalar_slot(
                                &mut map,
                                slots.max_prompt_length(g, d),
                                std::ptr::from_mut(&mut bounds[0]).cast::<u8>(),
                                &[1],
                                Dtype::Uint32,
                            );
                            rt.wire_scalar_slot(
                                &mut map,
                                slots.max_cache_length(g, d),
                                std::ptr::from_mut(&mut bounds[1]).cast::<u8>(),
                                &[1],
                                Dtype::Uint32,
                            );
                        }
                    }
                }
            }
        }
        let mut split_records: Box<[MixedStepSplitRecord]> =
            if slots.mixed_step_split(0, 0).is_some() {
                zero_split_records(dp).into_boxed_slice()
            } else {
                Box::new([])
            };
        for (replica, record) in split_records.iter_mut().enumerate() {
            for g in 0..slots.kv_cache_group_start.len() {
                for d in replica * (n_devices / dp)..(replica + 1) * (n_devices / dp) {
                    let slot = slots
                        .mixed_step_split(g, d)
                        .expect("every group of the export declares the record");
                    // SAFETY: the boxed records stay owned by this input set
                    // and never move; each slot points at its replica's one.
                    unsafe {
                        rt.wire_scalar_slot(
                            &mut map,
                            slot,
                            record.as_mut_ptr().cast::<u8>(),
                            &MIXED_STEP_SPLIT_SHAPE,
                            Dtype::Uint32,
                        );
                    }
                }
            }
        }
        let mut dp_dispatch_metadata: Vec<Vec<Box<[i64]>>> = Vec::new();
        if dp > 1 {
            for (g, kv) in model
                .kv_cache_configs
                .iter()
                .take(num_base_groups)
                .enumerate()
            {
                let mut records = Vec::new();
                for d in 0..n_devices {
                    let mut record = vec![0i64; kv.dispatch_metadata.len()].into_boxed_slice();
                    if kv.dispatch_metadata.residency == engine_core::MetadataResidency::Host {
                        // The input map borrows stable per-device storage.
                        unsafe {
                            rt.wire_scalar_slot(
                                &mut map,
                                slots.dispatch_metadata(g, d),
                                record.as_mut_ptr().cast::<u8>(),
                                &[record.len() as i64],
                                Dtype::Int64,
                            );
                        }
                    }
                    records.push(record);
                }
                dp_dispatch_metadata.push(records);
            }
        }
        let mut batch_context_lengths = Box::new(0i32);
        let per_replica_context =
            slots.field_cardinality.batch_context_length == Cardinality::PerDevice && n_devices > 1;
        let mut summed_page_aligned_context_length =
            vec![0i32; if per_replica_context { dp } else { 1 }].into_boxed_slice();
        if slots.has_slot(slots.batch_context_length) {
            let width = slots
                .field_cardinality
                .batch_context_length
                .count(n_devices);
            for d in 0..width {
                let value = if per_replica_context {
                    d / (n_devices / dp)
                } else {
                    0
                };
                // SAFETY: boxed, lives for the lifetime of `self`; each
                // device borrows its attention replica's scalar.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut map,
                        slots.batch_context_length + d,
                        std::ptr::from_mut::<i32>(&mut summed_page_aligned_context_length[value])
                            .cast::<u8>(),
                        &[1],
                        Dtype::Int32,
                    );
                }
            }
        }
        let mut total_context_length = vec![0u32; dp].into_boxed_slice();
        if let Some((idx, _)) = slots.extra_input_of_kind(ExtraInputKind::EpAtomicCounters) {
            let handshake = ep.expect(
                "model declares EP atomic counters but no EpHandshake was provided — \
                 the EP gate must run ep-init before constructing PersistentInputMap",
            );
            let base = slots.extra_input_slot(idx, n_devices);
            let width = ExtraInputKind::EpAtomicCounters.width(n_devices);
            assert_eq!(
                handshake.atomic_counters.len(),
                width,
                "EP handshake counter count != declared counter slots",
            );
            for (i, counter) in handshake.atomic_counters.iter().enumerate() {
                rt.wire_slot(&mut map, base + i, counter);
            }
        }
        if let Some((idx, _)) = slots.extra_input_of_kind(ExtraInputKind::EplbExpertLoad) {
            let handshake = ep
                .expect("model declares EPLB expert-load tallies but no EpHandshake was provided");
            let base = slots.extra_input_slot(idx, n_devices);
            assert_eq!(
                handshake.expert_load.len(),
                ExtraInputKind::EplbExpertLoad.width(n_devices),
                "EP handshake tally count != declared tally slots (was --eplb resolved?)",
            );
            for (i, tally) in handshake.expert_load.iter().enumerate() {
                rt.wire_slot(&mut map, base + i, tally);
            }
        }
        if let Some((idx, _)) = slots.extra_input_of_kind(ExtraInputKind::EpPointerTensors) {
            let handshake = ep.expect(
                "model declares EP pointer tensors but no EpHandshake was provided — \
                 the EP gate must run ep-init before constructing PersistentInputMap",
            );
            let base = slots.extra_input_slot(idx, n_devices);
            assert_eq!(
                handshake.pointer_tables.len(),
                EP_NUM_POINTER_TABLES,
                "EP handshake pointer-table count != declared pointer slots",
            );
            // Own a copy per set: the map borrows CPU pointers, and tying the
            // wired pointer to set-owned storage keeps the drop-order story
            // identical to every other CPU scalar in this struct.
            ep_pointer_tables.clone_from(&handshake.pointer_tables);
            for (i, table) in ep_pointer_tables.iter_mut().enumerate() {
                assert_eq!(
                    table.len(),
                    n_devices,
                    "EP pointer table {i} must have one entry per device",
                );
                // SAFETY: each boxed table is heap-allocated and lives for
                // the lifetime of `self`; the address survives moves of the
                // outer struct. The length check above backs the `[n_devices]`
                // shape, so the runtime cannot read past the table.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut map,
                        base + i,
                        table.as_mut_ptr().cast::<u8>(),
                        &[n_devices as i64],
                        Dtype::Uint64,
                    );
                }
            }
        }
        if let Some(slot) = slots.dp_input_slot(ExtraInputKind::DataParallelSplits, n_devices) {
            // SAFETY: boxed, lives for the lifetime of `self`.
            unsafe {
                rt.wire_scalar_slot(
                    &mut map,
                    slot,
                    data_parallel_splits.as_mut_ptr().cast::<u8>(),
                    &[data_parallel_splits.len() as i64],
                    Dtype::Int64,
                );
            }
        }
        if let Some((idx, _)) = slots.extra_input_of_kind(ExtraInputKind::BatchContextLengths) {
            let slot = slots.extra_input_slot(idx, n_devices);
            // SAFETY: boxed, lives for the lifetime of `self`.
            unsafe {
                rt.wire_scalar_slot(
                    &mut map,
                    slot,
                    std::ptr::from_mut::<i32>(&mut *batch_context_lengths).cast::<u8>(),
                    &[1],
                    Dtype::Int32,
                );
            }
        }
        if let Some((idx, _)) = slots.extra_input_of_kind(ExtraInputKind::TotalContextLength) {
            let base = slots.extra_input_slot(idx, n_devices);
            for d in 0..n_devices {
                // SAFETY: boxed, lives for the lifetime of `self`; each
                // device borrows its attention replica's scalar.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut map,
                        base + d,
                        std::ptr::from_mut::<u32>(&mut total_context_length[d / (n_devices / dp)])
                            .cast::<u8>(),
                        &[1],
                        Dtype::Uint32,
                    );
                }
            }
        }

        Self {
            map,
            stager,
            n_devices,
            dp,
            n_classes,
            n_row_offsets,
            n_row_id_devices,
            device_records,
            transient_device_image_embeddings_view: TensorHandle::default(),
            image_embedding_copies,
            image_token_index_copies,
            token_positions_host: Vec::new(),
            unified: unified.clone(),
            group_class,
            image_embedding_row_capacity,
            empty_image_embeddings,
            empty_image_token_indices,
            signal_buffers,
            indexer_score_scratch,
            ep_pointer_tables,
            host_row_offsets_buf: Vec::with_capacity(config.max_batch_size + 1),
            data_parallel_splits,
            dp_dispatch_metadata,
            dp_max_lengths,
            split_records,
            dp_indexer_capture_bound: engine_kv::dispatch::dp_indexer_capture_bound(config, model),
            sm_count: unified.cache().sm_count(),
            batch_context_lengths,
            summed_page_aligned_context_length,
            total_context_length,
            return_n_logits,
            max_lengths_buf: Vec::with_capacity(MAX_LENGTHS_INITIAL_CAPACITY),
            cached_max_lengths_steps: -1,
            dispatch_metadata_bufs,
            mla_num_partitions_bufs,
            mla_np_field_index,
            mla_decode_np_field_index,
            page_stride_bufs,
            scales_page_stride_bufs,
        }
    }

    /// Wires this set's KV slots again from [`Self::unified`]'s views, after
    /// the arena moved ([`PersistentInputMap::rewire_kv`]).
    fn rewire_kv(&mut self, rt: &mut dyn RuntimeBridge, model: &ModelParams) {
        wire_kv_views(
            rt,
            &mut self.map,
            &model.input_slots,
            &self.unified,
            self.n_devices,
        );
    }

    /// H2D copy variable inputs and update per-step CPU scalars.
    /// Must be called once per step before [`map`](Self::map) is
    /// passed to
    /// [`RuntimeBridge::execute_model`](engine_core::RuntimeBridge::execute_model).
    ///
    /// `model` is passed in (it lives on the owning [`PersistentInputMap`]) for
    /// slot lookups. The overlap path uses the same body — its launch chain
    /// replaces the wired token slot by name with the realize output, so the
    /// host-token H2D here is just a placeholder on that path.
    // Token/row/batch lengths are cast to i64 to match the MAX C ABI's int64
    // shape elements; each is bounded by the batch, so the wrap is intentional.
    #[allow(
        clippy::cast_possible_wrap,
        clippy::similar_names,
        clippy::too_many_lines
    )] // the sparse tables are named host and hot
    fn update(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch, model: &ModelParams) {
        let slots = &model.input_slots;
        let kv_inputs = &batch.kv_inputs;

        let n_tokens = batch.tokens.len() as i64;
        let n_row_offsets = batch.row_offsets.len() as i64;
        let dp = self.dp;
        let n_devices = self.n_devices;
        let splits: Vec<usize> = if dp == 1 {
            vec![0, batch.batch_size()]
        } else {
            assert_eq!(
                batch.data_parallel_splits.len(),
                dp + 1,
                "DP batches need replica row bounds"
            );
            batch.data_parallel_splits.to_vec()
        };
        assert_eq!(splits[0], 0);
        assert_eq!(splits[dp], batch.batch_size());
        assert!(splits.windows(2).all(|w| w[0] <= w[1]));
        let device_rows = |d: usize| {
            let r = d / (n_devices / dp);
            splits[r]..splits[r + 1]
        };

        if slots.has_slot(slots.batch_context_length) {
            if let [whole] = &mut *self.summed_page_aligned_context_length {
                *whole = batch.summed_page_aligned_context_length(
                    0..batch.sequences.len(),
                    model.page_size,
                    0,
                );
            } else {
                for (r, value) in self
                    .summed_page_aligned_context_length
                    .iter_mut()
                    .enumerate()
                {
                    *value = batch.summed_page_aligned_context_length(
                        splits[r]..splits[r + 1],
                        model.page_size,
                        0,
                    );
                }
            }
        }
        let sm_count = self.sm_count;

        // return_n_logits — CPU scalar updated in place; pointer in
        // the map is unchanged. Prefill asks for the final logit per
        // sequence; using batch_size here asks Gemma to gather too many
        // logits per row and can trip the batched-prefill gather path.
        *self.return_n_logits = batch.return_n_logits();

        // max_prompt_length + max_cache_length — two rank-1 `[1]` u32 scalars
        // per group. MAX #89632 split the old packed `max_lengths [num_steps, 2]`
        // input into these two self-describing scalars; they are elements [0] and
        // [1] of the two-element CPU buffer (the old `max_lengths[0,0]` /
        // `max_lengths[0,1]`). Wired once; a realloc would rewire both slot
        // pointers before dropping the old buffer.
        if dp == 1 {
            // One step: the `[1, 2]` prompt and cache bounds.
            let needed = 2;
            // The scalars are replicated across devices; each group's device-`d`
            // record borrows the one shared buffer. N == 1 wires once per group.
            let n_devices = self.n_devices;
            // `max_lengths` are per-sequence (max active tokens / max valid KV
            // length), so they are identical across allocation classes; class 0
            // is correct for every group. (The cache_lengths / lookup_table
            // above are wired per-class because only the LUT — page-ID space and
            // out-of-window nulls — genuinely differs per class.) Assert the
            // invariance so a future per-class divergence trips here instead of
            // silently feeding one class's bounds to another class's group.
            debug_assert!(
                kv_inputs
                    .classes
                    .iter()
                    .all(|c| c.max_lengths == kv_inputs.class0().max_lengths),
                "max_lengths must be class-invariant (per-sequence-derived)",
            );
            let src = &kv_inputs.class0().max_lengths;
            assert!(
                src.len() >= needed,
                "kv_inputs.class0().max_lengths has {len} entries, need {needed}",
                len = src.len(),
            );

            if self.max_lengths_buf.capacity() < needed {
                // Grow via fresh allocation; rewire while both buffers are alive,
                // then drop the old one by replacement.
                let mut new_buf: Vec<u32> = Vec::with_capacity(needed);
                new_buf.extend_from_slice(&src[..needed]);
                let prompt_ptr = new_buf.as_mut_ptr().cast::<u8>();
                // SAFETY: `needed == 2`, so element 1 is in bounds.
                let cache_ptr = unsafe { new_buf.as_mut_ptr().add(1).cast::<u8>() };
                for g in 0..slots.kv_cache_group_start.len() {
                    for d in 0..n_devices {
                        // SAFETY: `new_buf` is alive until the assignment below;
                        // the previously wired `self.max_lengths_buf` is also
                        // still alive.
                        unsafe {
                            rt.wire_scalar_slot(
                                &mut self.map,
                                slots.max_prompt_length(g, d),
                                prompt_ptr,
                                &[1],
                                Dtype::Uint32,
                            );
                            rt.wire_scalar_slot(
                                &mut self.map,
                                slots.max_cache_length(g, d),
                                cache_ptr,
                                &[1],
                                Dtype::Uint32,
                            );
                        }
                    }
                }
                self.max_lengths_buf = new_buf;
            } else {
                // Capacity already sufficient — `extend_from_slice` cannot
                // reallocate, so the wired element-0 / element-1 pointers stay
                // valid. Wire only on first use (sentinel `< 0`); thereafter just
                // refresh the data in place.
                self.max_lengths_buf.clear();
                self.max_lengths_buf.extend_from_slice(&src[..needed]);
                if self.cached_max_lengths_steps < 0 {
                    let prompt_ptr = self.max_lengths_buf.as_mut_ptr().cast::<u8>();
                    // SAFETY: `needed >= 2`, so element 1 is in bounds; the buffer
                    // did not reallocate (capacity sufficient pre-check), so both
                    // pointers stay stable until the next grow.
                    let cache_ptr =
                        unsafe { self.max_lengths_buf.as_mut_ptr().add(1).cast::<u8>() };
                    for g in 0..slots.kv_cache_group_start.len() {
                        for d in 0..n_devices {
                            unsafe {
                                rt.wire_scalar_slot(
                                    &mut self.map,
                                    slots.max_prompt_length(g, d),
                                    prompt_ptr,
                                    &[1],
                                    Dtype::Uint32,
                                );
                                rt.wire_scalar_slot(
                                    &mut self.map,
                                    slots.max_cache_length(g, d),
                                    cache_ptr,
                                    &[1],
                                    Dtype::Uint32,
                                );
                            }
                        }
                    }
                }
            }
            self.cached_max_lengths_steps = 1;
        } else {
            for (replica, bounds) in self.dp_max_lengths.iter_mut().enumerate() {
                *bounds = [0, 0];
                for (context, active) in batch
                    .row_contexts()
                    .skip(splits[replica])
                    .take(splits[replica + 1] - splits[replica])
                {
                    bounds[0] =
                        bounds[0].max(u32::try_from(active).expect("replica query width fits u32"));
                    bounds[1] = bounds[1]
                        .max(u32::try_from(context).expect("replica cache length fits u32"));
                }
                if batch.is_width_one_decode()
                    && splits[replica] != splits[replica + 1]
                    && let Some(bound) = self.dp_indexer_capture_bound
                {
                    bounds[1] = bound;
                }
            }
        }

        // A replica without KV steps stages zeros; no split applies to it.
        for (replica, record) in self.split_records.iter_mut().enumerate() {
            *record = batch.mixed_step_split_record(replica);
        }

        // dispatch_metadata — CPU scalars updated in place per group;
        // map pointers are unchanged. Copy exactly the group's schema-length
        // prefix into its fixed-length buffer. A device-resident record is
        // staged below from this host copy.
        for g in 0..slots.kv_cache_group_start.len() {
            let src = &kv_inputs.per_group_dispatch_metadata[g];
            let record_len = self.dispatch_metadata_bufs[g].len();
            assert!(
                src.len() >= record_len,
                "per_group_dispatch_metadata[{g}] has {} entries, schema needs {record_len}",
                src.len()
            );
            self.dispatch_metadata_bufs[g].copy_from_slice(&src[..record_len]);
        }

        if dp > 1 {
            for (g, records) in self.dp_dispatch_metadata.iter_mut().enumerate() {
                for (d, record) in records.iter_mut().enumerate() {
                    let rows = device_rows(d);
                    let local_contexts: Vec<_> = batch
                        .row_contexts()
                        .skip(rows.start)
                        .take(rows.len())
                        .collect();
                    let decode_range = engine_core::mixed_step_split::decode_view_rows(
                        &batch.mixed_step_split_record(d / (n_devices / dp)),
                        rows.len(),
                    );
                    for (i, field) in model.kv_cache_configs[g]
                        .dispatch_metadata
                        .fields
                        .iter()
                        .enumerate()
                    {
                        record[i] = match field {
                            engine_core::DispatchMetadataField::BatchSize => rows.len() as i64,
                            engine_core::DispatchMetadataField::QMaxSeqLen => {
                                local_contexts.iter().map(|v| v.1).max().unwrap_or(0) as i64
                            }
                            engine_core::DispatchMetadataField::MaxCacheValidLen => {
                                let live = local_contexts.iter().map(|v| v.0).max().unwrap_or(0);
                                if batch.is_width_one_decode()
                                    && !rows.is_empty()
                                    && model.kv_cache_configs[g].dispatch_metadata.residency
                                        == engine_core::MetadataResidency::Host
                                    && let Some(bound) = self.dp_indexer_capture_bound
                                {
                                    // FA4 derives its split count from this host input,
                                    // independently of NumPartitions; replay runs no host code.
                                    dp_capture_context_bound(live, bound as usize) as i64
                                } else {
                                    live as i64
                                }
                            }
                            engine_core::DispatchMetadataField::NumPartitions
                                if model.kv_cache_configs[g].dispatch_metadata.unread =>
                            {
                                1
                            }
                            engine_core::DispatchMetadataField::NumPartitions => {
                                // The one derivation the plain DP key hashes
                                // (`replica_capture_num_partitions`), with
                                // this batch's own answers: the record is
                                // what the key identifies.
                                replica_capture_num_partitions(
                                    &model.kv_cache_configs[g],
                                    n_devices / dp,
                                    sm_count,
                                    rows.len(),
                                    local_contexts.iter().map(|v| v.0).max().unwrap_or(0),
                                    batch.is_width_one_decode(),
                                    self.dp_indexer_capture_bound,
                                ) as i64
                            }
                            // The mixed-step split's decode view of this
                            // replica's rows; a split step is never a
                            // width-one decode, so no capture bound applies.
                            engine_core::DispatchMetadataField::DecodeBatchSize => {
                                decode_range.clone().map_or(0, |r| r.len() as i64)
                            }
                            engine_core::DispatchMetadataField::DecodeQMaxSeqLen => {
                                decode_range.clone().map_or(0, |r| {
                                    local_contexts[r].iter().map(|v| v.1).max().unwrap_or(0) as i64
                                })
                            }
                            // Nothing reads a record a `SelfSized` group or
                            // an unread one holds, so no curve applies.
                            engine_core::DispatchMetadataField::DecodeNumPartitions
                                if model.kv_cache_configs[g].dispatch_metadata.unread
                                    || model.kv_cache_configs[g]
                                        .dispatch_metadata
                                        .partition_policy
                                        == engine_core::PartitionPolicy::SelfSized =>
                            {
                                1
                            }
                            // The single-replica rule, so MLA fans out on
                            // its own curve.
                            engine_core::DispatchMetadataField::DecodeNumPartitions => {
                                decode_range.clone().map_or(0, |r| {
                                    let view = &local_contexts[r];
                                    let cache = view.iter().map(|v| v.0).max().unwrap_or(0);
                                    let query = view.iter().map(|v| v.1).max().unwrap_or(0);
                                    engine_kv::dispatch::num_partitions_for(
                                        &model.kv_cache_configs[g],
                                        n_devices / dp,
                                        sm_count,
                                        view.len(),
                                        u32::try_from(cache).expect("fits u32"),
                                        u32::try_from(query).expect("fits u32"),
                                    ) as i64
                                })
                            }
                        };
                    }
                }
            }
        }

        // The host scalar mirrors its replica's device record: element 0
        // the replica's whole-batch fan-out, element 1 the decode view's
        // (zero when the schema has no decode field).
        for g in 0..slots.kv_cache_group_start.len() {
            let Some(np_idx) = self.mla_np_field_index[g] else {
                continue;
            };
            for (replica, buf) in self.mla_num_partitions_bufs[g].iter_mut().enumerate() {
                let record = if dp == 1 {
                    &self.dispatch_metadata_bufs[g]
                } else {
                    &self.dp_dispatch_metadata[g][replica * (n_devices / dp)]
                };
                buf[0] = record[np_idx];
                if let Some(idx) = self.mla_decode_np_field_index[g] {
                    buf[1] = record[idx];
                }
            }
        }

        // Per-step extra-input scalars. The EP counters / pointer tables are
        // engine-lifetime constants wired in `new`; the DP scaffolding varies
        // with the batch.
        {
            let n_devices = self.n_devices;
            if let Some(slot) = slots.dp_input_slot(ExtraInputKind::HostRowOffsets, n_devices) {
                // The unified spec graphs and the M3 trunk declare uint32 and
                // cast to int64 in-graph.
                assert!(
                    batch.row_offsets.len() <= self.host_row_offsets_buf.capacity(),
                    "row_offsets exceed the host replica's max_batch capacity",
                );
                // Capacity is fixed at max_batch + 1, so this never
                // reallocates; the rewire below is for the SHAPE, which
                // varies with the batch.
                self.host_row_offsets_buf.clear();
                self.host_row_offsets_buf
                    .extend_from_slice(&batch.row_offsets);
                // SAFETY: the buffer is owned by `self` and never reallocates
                // (capacity pre-check above), so the pointer stays valid
                // until the next rewire.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut self.map,
                        slot,
                        self.host_row_offsets_buf.as_mut_ptr().cast::<u8>(),
                        &[n_row_offsets],
                        Dtype::Uint32,
                    );
                }
            }
            if slots
                .dp_input_slot(ExtraInputKind::DataParallelSplits, n_devices)
                .is_some()
            {
                for (dst, &bound) in self.data_parallel_splits.iter_mut().zip(&splits) {
                    *dst = bound as i64;
                }
            }
            if slots
                .extra_input_of_kind(ExtraInputKind::TotalContextLength)
                .is_some()
            {
                if dp == 1 {
                    self.total_context_length[0] =
                        batch.total_context_length(0..batch.sequences.len());
                } else {
                    for r in 0..dp {
                        self.total_context_length[r] = u32::try_from(
                            batch
                                .row_contexts()
                                .skip(splits[r])
                                .take(splits[r + 1] - splits[r])
                                .map(|v| v.0)
                                .sum::<usize>(),
                        )
                        .expect("replica context fits u32");
                    }
                }
            }
        }

        let vision = batch.vision.as_ref();
        if let Some(vision) = vision {
            // Full assert (not debug_assert): wiring a UNUSED (usize::MAX)
            // slot would be an out-of-bounds index into the real bridge's
            // input map, so a misconfigured model with only one vision slot
            // must fail loudly in release too — matching the sibling asserts
            // below.
            assert!(
                slots.has_slot(slots.image_embeddings) && slots.has_slot(slots.image_token_indices),
                "batch carries vision inputs but the model has no vision slots",
            );
            assert_eq!(
                vision.hidden as usize, model.hidden_size,
                "vision hidden size must match the model's hidden size",
            );
            assert_eq!(
                vision.rows as usize,
                vision.image_token_indices.len(),
                "vision rows must equal the scatter-index count",
            );
            assert_eq!(
                vision.embeddings.len(),
                vision.rows as usize * vision.hidden as usize * 2, // bf16 = 2 bytes
                "vision embedding bytes must be rows * hidden * 2 (bf16)",
            );
            assert!(
                vision.rows as usize <= self.image_embedding_row_capacity,
                "vision rows {} exceed persistent capacity {} \
                 (config.max_image_embedding_rows): the scheduler bounds \
                 a batch's vision rows to that config at admission \
                 (deferring or failing over-capacity claims), so a batch \
                 built through the scheduler indicates scheduler/executor \
                 drift; a caller bypassing scheduler admission must bound \
                 its batches to the configured capacity itself",
                vision.rows,
                self.image_embedding_row_capacity,
            );
        }
        // The single-device fresh-miss fast path wires the encoder's own output
        // and stages no embedding rows.
        let device_embeddings = vision.and_then(|v| {
            v.device_embeddings.as_ref().filter(|_| {
                self.image_embedding_copies == 1
                    && v.device_rows.is_empty()
                    && v.host_rows.is_empty()
            })
        });
        let positions = slots.extra_input_of_kind(ExtraInputKind::DecoderPositionIds);
        if positions.is_some() {
            // Every producer of an executed batch on such a model must fill the
            // field (scheduler `prepare_batch_inputs`, graph-capture synthetic
            // batches); the assert keeps an unfilled batch a mach-level failure
            // instead of a stale-view forward.
            assert_eq!(
                batch.decoder_position_ids.len(),
                3 * batch.tokens.len(),
                "this model's graph consumes M-RoPE positions; the batch \
                 producer must fill decoder_position_ids ([3, n_tokens])",
            );
        }
        assert_eq!(
            kv_inputs.classes.len(),
            self.n_classes,
            "KVCacheInputs class count != allocated class count",
        );

        // Stage every device input into this step's host staging, then send
        // them at once: one copy per run of each arena, per destination.
        let mut st = self.stager.begin(rt);
        {
            phase!(Phase::ExecH2dTokens);
            st.put(PimInput::Tokens, &[n_tokens], &batch.tokens);
            // Under overlap, positions depend only on token COUNTS (cached +
            // index), so the host-side fill is correct even when the token
            // VALUES are realized on-device.
            if positions.is_some() {
                st.put(
                    PimInput::DecoderPositionIds,
                    &[3, n_tokens],
                    &batch.decoder_position_ids,
                );
            }
            if slots.has_slot(slots.token_positions) {
                self.token_positions_host.clear();
                for seq in &batch.sequences {
                    let start = u32::try_from(seq.cached_token_count)
                        .expect("a sequence position fits u32");
                    let len = u32::try_from(seq.active_tokens.len())
                        .expect("a row's token count fits u32");
                    self.token_positions_host.extend(start..start + len);
                }
                st.put(
                    PimInput::TokenPositions,
                    &[n_tokens],
                    &self.token_positions_host,
                );
            }
        }
        {
            phase!(Phase::ExecH2dRowOffsets);
            st.put(PimInput::RowOffsets, &[n_row_offsets], &batch.row_offsets);
        }
        if let Some(vision) = vision {
            phase!(Phase::ExecH2dImageEmbeds);
            let rows = i64::from(vision.rows);
            if device_embeddings.is_none() {
                st.put_bytes(
                    PimInput::ImageEmbeddings,
                    &[rows, i64::from(vision.hidden)],
                    &vision.host_embeddings(),
                );
            }
            st.put(
                PimInput::ImageTokenIndices,
                &[rows],
                &vision.image_token_indices,
            );
        }
        // cache_lengths / lookup_table — per class, one host copy per replica
        // fanned out to its devices.
        {
            phase!(Phase::ExecH2dCacheLengths);
            for (class, inputs) in kv_inputs.classes.iter().enumerate() {
                for replica in 0..dp {
                    let rows = splits[replica]..splits[replica + 1];
                    let n = rows.len() as i64;
                    st.put(
                        PimInput::CacheLengths { class, replica },
                        &[n],
                        &inputs.cache_lengths[rows],
                    );
                }
            }
        }
        {
            phase!(Phase::ExecH2dLookupTable);
            for (class, inputs) in kv_inputs.classes.iter().enumerate() {
                let width = inputs.lut_width;
                for replica in 0..dp {
                    let rows = splits[replica]..splits[replica + 1];
                    st.put(
                        PimInput::LookupTable { class, replica },
                        &[rows.len() as i64, width as i64],
                        &inputs.lookup_table[rows.start * width..rows.end * width],
                    );
                }
            }
        }
        // Unified: each coupled leaf's row-id table (and the PLE workspace
        // slots) come from the replica's step inputs, built from each
        // request's own pages, never from the batch position.
        let pool_dp = dp.min(self.n_row_id_devices.max(1));
        if slots.state_pool.is_some() {
            assert_eq!(
                batch.kv_steps.len(),
                dp,
                "a unified batch carries one KV step per DP replica",
            );
            for replica in 0..pool_dp {
                let step = &batch.kv_steps[replica];
                let rows = step.rows_total();
                for (leaf, &id) in self.unified.coupled().iter().enumerate() {
                    let table = step
                        .rows_of(id)
                        .unwrap_or_else(|| panic!("the step has no row table for leaf {id:?}"));
                    let layers = table.layers as usize;
                    assert_eq!(table.rows.len(), layers * rows);
                    let shape = [
                        i64::try_from(layers).expect("layer count fits in i64"),
                        i64::try_from(rows).expect("rows fit in i64"),
                    ];
                    st.put(PimInput::RowIds { leaf, replica }, &shape, &table.rows);
                }
            }
        }
        // Device-resident dispatch records. Under DP every device's record is
        // its replica's, so the devices of one replica stage the same value
        // once (a disagreement would panic rather than keep one silently).
        for (g, _) in self.device_records.iter().enumerate().filter(|(_, d)| **d) {
            let len = [self.dispatch_metadata_bufs[g].len() as i64];
            if dp == 1 {
                st.put(
                    PimInput::DispatchRecord {
                        group: g,
                        replica: 0,
                    },
                    &len,
                    &self.dispatch_metadata_bufs[g],
                );
            } else {
                for (d, record) in self.dp_dispatch_metadata[g].iter().enumerate() {
                    let replica = d / (n_devices / dp);
                    st.put(PimInput::DispatchRecord { group: g, replica }, &len, record);
                }
            }
        }
        let _sent = {
            phase!(Phase::ExecH2dSend);
            st.send()
        };

        // Wire this step's views. A view is recreated only when its shape
        // changes, and the slot is rewired right after, before any dispatch.
        let view = self.stager.view(rt, PimInput::Tokens, 0);
        rt.wire_slot(&mut self.map, slots.tokens, view);
        if let Some((idx, _)) = positions {
            let view = self.stager.view(rt, PimInput::DecoderPositionIds, 0);
            rt.wire_slot(&mut self.map, slots.extra_input_slot(idx, n_devices), view);
        }
        if slots.has_slot(slots.token_positions) {
            let view = self.stager.view(rt, PimInput::TokenPositions, 0);
            rt.wire_slot(&mut self.map, slots.token_positions, view);
        }
        // row_offsets — copy `d` wires to device-major slot base+d. One copy
        // => one wire at `slots.row_offsets`.
        for d in 0..self.n_row_offsets {
            let view = self.stager.view(rt, PimInput::RowOffsets, d);
            rt.wire_slot(&mut self.map, slots.row_offsets + d, view);
        }
        // image embeddings + scatter indices (vision). `None` is the
        // byte-identical text path: re-wire the per-device zero-length
        // placeholders a prior vision step replaced.
        match vision {
            None => {
                for (d, t) in self.empty_image_embeddings.iter().enumerate() {
                    rt.wire_slot(&mut self.map, slots.image_embeddings + d, t);
                }
                for (d, t) in self.empty_image_token_indices.iter().enumerate() {
                    rt.wire_slot(&mut self.map, slots.image_token_indices + d, t);
                }
                self.transient_device_image_embeddings_view = TensorHandle::default();
            }
            Some(vision) => {
                let rows = i64::from(vision.rows);
                let hidden = i64::from(vision.hidden);
                if let Some(device_embeddings) = device_embeddings {
                    assert!(
                        !device_embeddings.tensor.is_null(),
                        "device vision embedding fast path carried a null tensor",
                    );
                    assert_eq!(
                        device_embeddings.rows, vision.rows,
                        "device vision embedding rows must match host metadata",
                    );
                    assert_eq!(
                        device_embeddings.hidden, vision.hidden,
                        "device vision embedding hidden must match host metadata",
                    );
                    assert_eq!(
                        rt.tensor_dtype(&device_embeddings.tensor),
                        Dtype::Bfloat16,
                        "device vision embeddings must be bf16",
                    );
                    assert_eq!(
                        rt.tensor_num_elements(&device_embeddings.tensor),
                        vision.rows as usize * vision.hidden as usize,
                        "device vision embedding tensor must be [rows, hidden]",
                    );
                    self.transient_device_image_embeddings_view =
                        rt.create_view(&device_embeddings.tensor, &[rows, hidden], Dtype::Bfloat16);
                    rt.wire_slot(
                        &mut self.map,
                        slots.image_embeddings,
                        &self.transient_device_image_embeddings_view,
                    );
                } else {
                    self.transient_device_image_embeddings_view = TensorHandle::default();
                    for d in 0..self.image_embedding_copies {
                        let view = self.stager.view(rt, PimInput::ImageEmbeddings, d);
                        // Rows a pull landed on the GPU copy in after the
                        // staged host rows, on the same stream.
                        crate::vision_landing::copy_rows(rt, view, &vision.device_rows);
                        rt.wire_slot(&mut self.map, slots.image_embeddings + d, view);
                    }
                }
                for d in 0..self.image_token_index_copies {
                    let view = self.stager.view(rt, PimInput::ImageTokenIndices, d);
                    rt.wire_slot(&mut self.map, slots.image_token_indices + d, view);
                }
            }
        }
        // KV group `g`'s device-`d` slots read group `g`'s class tables for
        // `d`'s replica (`group_class`).
        for (g, &class) in self.group_class.iter().enumerate() {
            for d in 0..n_devices {
                let replica = d / (n_devices / dp);
                let view = self
                    .stager
                    .view(rt, PimInput::CacheLengths { class, replica }, d);
                rt.wire_slot(&mut self.map, slots.cache_lengths(g, d), view);
            }
        }
        for (g, &class) in self.group_class.iter().enumerate() {
            for d in 0..n_devices {
                let replica = d / (n_devices / dp);
                let view = self
                    .stager
                    .view(rt, PimInput::LookupTable { class, replica }, d);
                rt.wire_slot(&mut self.map, slots.lookup_table(g, d), view);
                // The scales group is its own leaf with its own pages, so
                // its record reads that leaf's table.
                if let (Some(slot), Some(scales)) =
                    (slots.scales_lookup_table(g, d), slots.scales_group(g))
                {
                    // The scales group has no input group, so it is absent from
                    // `group_class`; tables are keyed by leaf.
                    let view = self.stager.view(
                        rt,
                        PimInput::LookupTable {
                            class: scales,
                            replica,
                        },
                        d,
                    );
                    rt.wire_slot(&mut self.map, slot, view);
                }
            }
        }
        if let Some(pool_slots) = slots.state_pool {
            let per_replica = (self.n_row_id_devices / pool_dp).max(1);
            for device in 0..self.n_row_id_devices {
                let replica = device / per_replica;
                for leaf in 0..pool_slots.pooled_leaves() {
                    let view = self
                        .stager
                        .view(rt, PimInput::RowIds { leaf, replica }, device);
                    rt.wire_slot(&mut self.map, pool_slots.rows_on(device, leaf), view);
                }
            }
        }
    }
}

/// Keeps dense host launch geometry fixed inside a capture bucket while the
/// device row cache lengths remain exact. The final bucket ends at the MEF limit.
pub(crate) fn dp_capture_context_bound(live_context: usize, max_seq_len: usize) -> usize {
    if live_context == 0 {
        0
    } else {
        live_context.next_power_of_two().min(max_seq_len)
    }
}

/// The replica partition count a DP capture keys and records on: the one
/// derivation shared by the plain decode key (`GraphCaptureManager`'s
/// `decode_key`) and the record this map stages (`update`'s `NumPartitions`
/// arm), called with identical arguments so the two cannot disagree — the
/// key is the record's identity, and a replay whose key hashed a different
/// count than the record baked would read a stale one.
///
/// `width_one_decode` is the batch's own answer on the record side and a
/// constant `true` on the key side, whose caller asserts the batch is a
/// width-one decode first. `live_context` is the replica's live context
/// (cached plus active rows); `indexer_capture_bound` is the context limit
/// an indexer-scratch capture pins its chunk grid to (this map's
/// `dp_indexer_capture_bound`), which the count keys on — bucketed to that
/// limit — instead of the live context when set. Keeping the record's curve
/// (`replica_num_partitions`, not `num_partitions_for`) also keeps
/// `compute_num_partitions` for an MLA group's DP fan-out, where the two
/// curves differ.
pub(crate) fn replica_capture_num_partitions(
    kv: &KVCacheConfig,
    devices_per_replica: usize,
    sm_count: usize,
    rows: usize,
    live_context: usize,
    width_one_decode: bool,
    indexer_capture_bound: Option<u32>,
) -> usize {
    let bound = if width_one_decode && rows != 0 {
        indexer_capture_bound.map_or(live_context, |bound| {
            dp_capture_context_bound(live_context, bound as usize)
        })
    } else {
        live_context
    };
    engine_kv::dispatch::replica_num_partitions(
        kv.dispatch_metadata.partition_policy,
        kv.sliding_window(),
        rows,
        bound,
        kv.kv_heads_per_device(devices_per_replica),
        sm_count,
    )
}

/// The shape of one device's indexer score scratch, or `None` for a model
/// without the slot. Heads and blocks come from Mach's geometry; the row count
/// comes from the MEF's declared size because admission can cap
/// `max_batch_size` below the compiled batch. The bridge reports bytes only,
/// so a `--max-length` or device count that disagrees with the export is
/// caught by the size not dividing into whole rows or holding too few.
///
/// # Errors
/// The MEF's declared size is unreadable, is not a whole number of rows, or
/// holds fewer rows than `max_batch_size`.
pub fn indexer_scratch_shape(
    config: &Config,
    model: &ModelParams,
    rt: &dyn RuntimeBridge,
) -> Result<Option<[i64; 3]>, String> {
    let n_devices = config.effective_device_ordinals().len();
    let Some(mut shape) =
        model.indexer_score_scratch_shape(config.max_batch_size, config.max_seq_len, n_devices)
    else {
        return Ok(None);
    };
    let base = model.input_slots.indexer_score_scratch;
    let mut rows = 0;
    for device in 0..n_devices {
        let slot = base + device;
        let declared = rt.input_size_bytes(slot).ok_or_else(|| {
            format!(
                "cannot read the MEF's indexer score scratch size (input {slot}); the \
                 scratch must be sized from the compiled batch"
            )
        })?;
        let device_rows = compiled_scratch_rows(
            declared,
            shape,
            config.max_batch_size.div_ceil(model.data_parallel_degree()),
        )
        .map_err(|e| format!("indexer score scratch input {slot}: {e}"))?;
        if device > 0 && device_rows != rows {
            return Err(format!(
                "indexer score scratch input {slot} declares {device_rows} rows, \
                 but input {base} declares {rows}"
            ));
        }
        rows = device_rows;
    }
    shape[1] = rows;
    Ok(Some(shape))
}

/// The row count of the indexer score scratch as the MEF declares it
/// (`[heads, rows, blocks]` f32), given Mach's own `shape` for the heads and
/// blocks.
///
/// # Errors
/// A declared size that is not a whole number of rows, or that holds fewer
/// rows than `max_batch_size`: `--max-length`, the device count or
/// `--max-batch-size` disagrees with the export.
fn compiled_scratch_rows(
    declared_bytes: u64,
    shape: [i64; 3],
    max_batch_size: usize,
) -> Result<i64, String> {
    let row_bytes = shape[0]
        .checked_mul(shape[2])
        .and_then(|bytes| bytes.checked_mul(4))
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| "indexer scratch row dimensions overflow or are not positive".to_string())?;
    let declared = i64::try_from(declared_bytes).map_err(|e| e.to_string())?;
    let rows = declared / row_bytes;
    let batch = i64::try_from(max_batch_size).map_err(|e| e.to_string())?;
    if declared % row_bytes != 0 || rows < batch {
        return Err(format!(
            "the MEF declares a {declared} B indexer score scratch, which is not \
             [{}, >= {batch}, {}] f32; --max-length, --devices or --max-batch-size \
             disagrees with the export",
            shape[0], shape[2],
        ));
    }
    Ok(rows)
}

/// Pick the signal/comm-scratch buffer size: the MEF's declared size when
/// introspection yields a positive value, else the [`SIGNAL_BYTES`] fallback
/// (test fakes / non-introspectable bridges). Splitting this out keeps the
/// MEF-vs-fallback decision unit-testable without constructing a full
/// [`PersistentInputMap`].
fn signal_buffer_bytes(mef_declared: Option<u64>) -> i64 {
    mef_declared
        .and_then(|b| i64::try_from(b).ok())
        .filter(|&b| b > 0)
        .unwrap_or(SIGNAL_BYTES)
}

/// Name a per-device persistent tensor: the bare `base` on the single-device
/// default (byte-identical to the pre-multi-device layout) and `base_d{device}`
/// for a multi-device set, so the N buffers are distinguishable.
fn per_device_name(base: &str, device: usize, n_devices: usize) -> String {
    if n_devices == 1 {
        base.to_owned()
    } else {
        format!("{base}_d{device}")
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{ready_batch::SequenceInfo, request::RequestId};
    use smallvec::smallvec;

    use super::*;

    /// Admission can cap the batch below the MEF's compiled batch; the
    /// indexer scratch retains the compiled rows.
    #[test]
    fn the_indexer_scratch_keeps_the_compiled_rows_under_an_admission_cap() {
        let declared = 2 * 32 * 257 * 4;
        assert_eq!(compiled_scratch_rows(declared, [2, 4, 257], 4), Ok(32));
        assert_eq!(compiled_scratch_rows(declared, [2, 6, 257], 6), Ok(32));
        assert_eq!(compiled_scratch_rows(declared, [2, 32, 257], 32), Ok(32));
        // A longer --max-length than the export, or a batch past the
        // compiled one, is refused.
        assert!(compiled_scratch_rows(declared, [2, 32, 513], 32).is_err());
        assert!(compiled_scratch_rows(declared, [2, 64, 257], 64).is_err());
    }

    #[test]
    fn signal_buffer_sizes_from_mef_when_available() {
        // A MEF declaring a larger signal input (e.g. the bs16/4096 Gemma4
        // build) must be honored exactly instead of the hardcoded fallback.
        assert_eq!(signal_buffer_bytes(Some(293_650_448)), 293_650_448);
        assert_eq!(signal_buffer_bytes(Some(SIGNAL_BYTES as u64)), SIGNAL_BYTES);
    }

    #[test]
    fn signal_buffer_falls_back_without_introspection() {
        // No introspection (test fakes / non-introspectable bridge) → fallback.
        assert_eq!(signal_buffer_bytes(None), SIGNAL_BYTES);
        // A nonsensical zero size also falls back rather than allocating empty.
        assert_eq!(signal_buffer_bytes(Some(0)), SIGNAL_BYTES);
    }

    #[test]
    fn prefill_returns_one_logit_per_sequence() {
        let mut batch = ReadyBatch::default();
        batch.sequences.push(test_sequence(1, true));
        batch.sequences.push(test_sequence(2, true));

        assert_eq!(batch.return_n_logits(), 1);
    }

    #[test]
    fn decode_returns_one_logit_per_batch_row() {
        let mut batch = ReadyBatch::default();
        batch.sequences.push(test_sequence(1, false));
        batch.sequences.push(test_sequence(2, false));

        assert_eq!(batch.return_n_logits(), 2);
    }

    fn test_sequence(id: u64, is_prefilling: bool) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            active_tokens: smallvec![1],
            cached_token_count: 0,
            page_ids: smallvec![],
            is_prefilling,
            token_mask: None,
            images: smallvec![],
            ..Default::default()
        }
    }
}

#[cfg(test)]
#[path = "persistent_input_map_unified_tests.rs"]
mod unified_tests;

#[cfg(test)]
#[path = "persistent_input_map_wiring_tests.rs"]
mod wiring_tests;
