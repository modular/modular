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
//! [`PersistentInputMap`] wiring over a real [`UnifiedKvCache`] on a
//! [`FakeBridge`], ported from the legacy fake-bridge suite that drove
//! `KVCacheManager`. `new` and `update` run against the unified rig
//! ([`crate::unified_test_rig`]): the KV inputs of every batch come from the
//! manager's own `build_step_for`, so the recorded wire-slot, view and copy calls
//! are asserted against the step the executor would see.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::items_after_statements,
    clippy::too_many_lines
)]

use engine_core::{
    Cardinality, Config, DeviceVisionEmbeddings, Dtype, ExtraInputKind, ExtraInputSpec,
    FieldCardinality, InputSlotMap, KVCacheConfig, KvAttn, KvStorage, ModelParams, PartitionPolicy,
    ReadyBatch, StatePoolConfig, StatePoolSlots, TensorHandle,
    ready_batch::VisionBatchInputs,
    test_util::{AllocCall, CreateViewCall, FakeBridge, FakeTensorMeta},
};
use smallvec::{SmallVec, smallvec};

use super::{PersistentInputMap, PimInput};
use crate::{
    kv_leaves::RowLeaf,
    unified_test_rig::{POOL, Rig, Row},
};

/// Every view created so far through either call, in creation order: the
/// stager views an input with an arena of its own off that allocation
/// (`create_view`) and a small one at its offset in a shared arena
/// (`create_view_at`).
fn all_views(rt: &FakeBridge) -> Vec<CreateViewCall> {
    let mut views = rt.create_view_calls();
    views.extend(
        rt.create_view_at_calls()
            .into_iter()
            .map(|c| CreateViewCall {
                src_id: c.src_id,
                new_shape: c.new_shape,
                dtype: c.dtype,
                view_id: c.view_id,
            }),
    );
    views.sort_by_key(|v| v.view_id);
    views
}

/// The allocation tensor `id` resolves to, and its byte offset there.
fn placed(rt: &FakeBridge, id: u32) -> (AllocCall, usize) {
    let (root, offset) = rt.view_root_id(id);
    let alloc = rt
        .alloc_calls()
        .into_iter()
        .find(|a| a.id == root)
        .unwrap_or_else(|| panic!("tensor {id} resolves to no allocation"));
    (alloc, offset)
}

/// The tensor last wired at `slot`.
fn last_wired(rt: &FakeBridge, slot: usize) -> u32 {
    rt.wire_slot_calls()
        .into_iter()
        .rev()
        .find(|w| w.slot_idx == slot)
        .and_then(|w| w.tensor_id)
        .unwrap_or_else(|| panic!("slot {slot} is wired"))
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn i64s(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn config() -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: 64,
        // page_size is on ModelParams; everything else can take defaults.
        ..Config::default()
    }
}

fn model() -> ModelParams {
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 4,
        head_dim: 32,
        ..Default::default()
    });
    ModelParams {
        kv_cache_configs,
        input_slots: InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            kv_cache_group_start: SmallVec::from_slice(&[3]),
            ..InputSlotMap::default()
        },
        page_size: 16,
        ..ModelParams::default()
    }
}

/// A decode-shaped batch over rows `1..=n`: `cache_lengths[i]` tokens resident
/// before the forward, the tokens split evenly over the rows (so one per row,
/// or a chunk each), KV step built by the manager. `_lut_width` is kept from
/// the old signature: the width is the manager's now.
fn decode_batch(
    rig: &mut Rig,
    tokens: &[i64],
    cache_lengths: &[u32],
    _lut_width: usize,
) -> ReadyBatch {
    let n = cache_lengths.len();
    let q = tokens.len() / n;
    let rows: Vec<Row> = cache_lengths
        .iter()
        .enumerate()
        .map(|(i, &c)| Row::decode(i as u64 + 1, c as usize).queries(q))
        .collect();
    let mut batch = rig.batch(&rows);
    batch.tokens = SmallVec::from_slice(tokens);
    for (i, seq) in batch.sequences.iter_mut().enumerate() {
        seq.active_tokens = SmallVec::from_slice(&tokens[i * q..(i + 1) * q]);
    }
    batch
}

/// A fully-initialized [`PersistentInputMap`] over a fresh unified cache on a
/// [`FakeBridge`]: the rig (keep driving `update` against `the bridge`) and the map.
/// Give every KV group the per-step `[q_max, max_cache]` pairs of an
/// `n_steps` replay: the manager builds one step, a multi-step launch repeats it.
fn replay_bounds(batch: &mut ReadyBatch, bound: u32) {
    for class in &mut batch.kv_inputs.classes {
        class.max_lengths = smallvec![bound; 2];
    }
}

fn setup() -> (Rig, PersistentInputMap) {
    let cfg = config();
    let m = model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    (rig, pim)
}

#[test]
fn new_wires_one_kv_blocks_slot_per_group() {
    let (rig, _pim) = setup();
    let wires = rig.rt.wire_slot_calls();
    // slot 3 is kv_blocks(0). One group → exactly one wire to slot 3.
    let kv_block_wires: Vec<_> = wires.iter().filter(|w| w.slot_idx == 3).collect();
    assert_eq!(
        kv_block_wires.len(),
        1,
        "exactly one kv_blocks wire for the single configured KV group; saw {wires:?}",
    );
}

#[test]
fn dispatch_metadata_slot_wired_with_default_split_k_shape() {
    // Default group → 4-element split-K record: the dispatch_metadata scalar
    // is wired as an Int64 `[4]` buffer (byte-identical to pre-schema).
    let (rig, ..) = setup();
    // group_start 3 → dispatch_metadata(0) = 3 + 6 = 9.
    let calls: Vec<_> = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .filter(|c| c.slot_idx == 9)
        .collect();
    assert_eq!(calls.len(), 1, "dispatch_metadata wired once");
    assert_eq!(calls[0].shape, vec![4]);
    assert_eq!(calls[0].dtype, Dtype::Int64);
}

#[test]
fn dispatch_metadata_slot_honors_alternate_schema_length() {
    // A group whose schema is a 2-element record wires an Int64 `[2]` buffer.
    let cfg = config();
    let mut m = model();
    m.kv_cache_configs[0].dispatch_metadata = engine_core::DispatchMetadataSchema {
        fields: smallvec![
            engine_core::DispatchMetadataField::BatchSize,
            engine_core::DispatchMetadataField::MaxCacheValidLen,
        ],
        ..Default::default()
    };
    let mut rig = Rig::of(&cfg, &m, POOL);
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    let calls: Vec<_> = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .filter(|c| c.slot_idx == 9)
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].shape, vec![2]);
    assert_eq!(calls[0].dtype, Dtype::Int64);
}

/// Under spec decode the draft head's KV group is appended to
/// `kv_cache_configs` for the fused spec MEF's benefit; the BASE slot map
/// still declares one group. The base wiring must take the slot map's prefix
/// rather than indexing a group slot that does not exist — pins the boot
/// panic (`kv_cache_group_start[1]` with len 1) the first spec serve hit.
#[test]
fn an_appended_spec_draft_kv_group_is_not_wired_into_the_base_map() {
    let cfg = config();
    let mut m = model();
    m.kv_cache_configs.push(KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 4,
        head_dim: 32,
        ..Default::default()
    });
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
    pim.update(&mut rig.rt, &batch);

    // Only the declared group's slots are wired: kv_blocks(0) at slot 3 once,
    // and nothing past the single-group map's last slot (dispatch_metadata(0)
    // at 9).
    let wires = rig.rt.wire_slot_calls();
    assert_eq!(wires.iter().filter(|w| w.slot_idx == 3).count(), 1);
    assert!(
        wires.iter().all(|w| w.slot_idx <= 9),
        "a wire escaped the base map's slots: {wires:?}",
    );
}

#[test]
fn update_wires_tokens_row_offsets_cache_lengths_lookup_table_once_each() {
    let (mut rig, mut pim) = setup();
    let wires_before = rig.rt.wire_slot_calls().len();
    let batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
    pim.update(&mut rig.rt, &batch);
    let wires_after = rig.rt.wire_slot_calls();

    // Slots wired by `update`: tokens (0), row_offsets (1), and one
    // (cache_lengths, lookup_table) pair per KV group. We configured
    // a single group, so it's 1 + 1 + 1 + 1 = 4 new wires.
    let new_wires: Vec<_> = wires_after.iter().skip(wires_before).collect();
    let slot_indices: Vec<usize> = new_wires.iter().map(|w| w.slot_idx).collect();

    // Order in the source: tokens, row_offsets, cache_lengths(g),
    // lookup_table(g). The Rust port emits them in this exact order.
    // `page_stride` (MAX #99209) sits at KV-group offset 5, not 1, so
    // cache_lengths/lookup_table are offsets 1/2, not 2/3.
    assert_eq!(
        slot_indices,
        vec![
            0, 1, /*cache_lengths(0)=*/ 4, /*lookup_table(0)=*/ 5
        ],
    );
}

#[test]
fn max_length_scalars_wire_once() {
    let (mut rig, mut pim) = setup();

    // Group 0 starts at slot 3, so (post #89632 scalar split, and post
    // #99209's page_stride landing at offset 5 rather than 1)
    // max_prompt_length(0) = 6 and max_cache_length(0) = 7.
    const PROMPT_SLOT: usize = 6;
    const CACHE_SLOT: usize = 7;
    let count = |b: &FakeBridge, slot: usize| {
        b.wire_scalar_slot_calls()
            .into_iter()
            .filter(|c| c.slot_idx == slot)
            .count()
    };

    // First update: both scalars wired exactly once, each [1].
    let batch = decode_batch(&mut rig, &[10, 20], &[1, 2], 1);
    pim.update(&mut rig.rt, &batch);
    assert_eq!(
        count(&rig.rt, PROMPT_SLOT),
        1,
        "max_prompt_length wired once"
    );
    assert_eq!(count(&rig.rt, CACHE_SLOT), 1, "max_cache_length wired once");
    let first_prompt: Vec<_> = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .filter(|c| c.slot_idx == PROMPT_SLOT)
        .collect();
    assert_eq!(first_prompt[0].shape, vec![1], "scalar shape is [1]");

    // Second update: pointer stable → no rewire.
    pim.update(&mut rig.rt, &batch);
    assert_eq!(
        count(&rig.rt, PROMPT_SLOT),
        1,
        "a stable buffer must not rewire"
    );
    assert_eq!(count(&rig.rt, CACHE_SLOT), 1);
}

#[test]
fn max_length_scalar_replication_uses_device_count_not_class_count() {
    let cfg = config();
    let mut m = model();
    m.kv_cache_configs.push(KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 4,
        head_dim: 32,
        ..Default::default()
    });
    m.input_slots.kv_cache_group_start = smallvec![3, 10];

    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    let batch = decode_batch(&mut rig, &[10], &[1], 1);
    pim.update(&mut rig.rt, &batch);

    let scalar_calls = rig.rt.wire_scalar_slot_calls();
    for slot in [8, 9, 14, 15] {
        assert_eq!(
            scalar_calls
                .iter()
                .filter(|call| call.slot_idx == slot)
                .count(),
            1,
            "single-device scalar slot {slot} must be wired exactly once",
        );
    }
    assert!(
        scalar_calls.iter().all(|call| call.slot_idx < 17),
        "single-device input map must not wire a synthetic second-device record",
    );
}

#[test]
fn update_reuses_view_on_identical_shape_recreates_on_change() {
    let (mut rig, mut pim) = setup();
    let views_before = all_views(&rig.rt).len();

    // First update: 2 tokens, batch_size=2, lut_width=1 → four fresh
    // views (tokens, row_offsets, cache_lengths, lookup_table).
    {
        let batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
        pim.update(&mut rig.rt, &batch);
    }
    let after_first = all_views(&rig.rt).len();
    assert_eq!(
        after_first - views_before,
        4,
        "first update creates one view per variable-shape slot",
    );

    // Second update with identical shapes → no new views.
    {
        let batch = decode_batch(&mut rig, &[11, 22], &[3, 4], /*lut_width=*/ 1);
        pim.update(&mut rig.rt, &batch);
    }
    assert_eq!(
        all_views(&rig.rt).len(),
        after_first,
        "identical-shape update must not recreate any view",
    );

    // Third update changes tokens length (1 token instead of 2) and
    // lookup-table shape — those two views must be recreated; the
    // cache_lengths view depends on batch_size, which dropped from 2
    // to 1, so it's also recreated.
    {
        let batch = decode_batch(&mut rig, &[33], &[5], /*lut_width=*/ 1);
        pim.update(&mut rig.rt, &batch);
    }
    let final_view_count = all_views(&rig.rt).len();
    assert!(
        final_view_count > after_first,
        "shape change must trigger view recreation (saw {final_view_count} vs after_first \
         {after_first})",
    );
}

// ---- Multimodal slots (Gemma-4-shaped) -----------------------------------

/// Gemma-4-style `ModelParams`: dual KV groups, all three multimodal
/// slots assigned (`image_embeddings`, `image_token_indices`,
/// `signal_buffer`). Mirrors the C++ `Gemma4GPUTest::EmptyImageTensorsAccepted`
/// shape contract on the CPU side — verifying that
/// `PersistentInputMap::new` allocates the empty placeholders and
/// wires each multimodal slot exactly once, without touching a real
/// GPU.
fn multimodal_model() -> ModelParams {
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 4,
        head_dim: 32,
        ..Default::default()
    });
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 2,
        head_dim: 64,
        ..Default::default()
    });
    ModelParams {
        kv_cache_configs,
        // hidden_size must be > 0 for the image-embedding placeholder
        // to allocate (asserted in PersistentInputMap::new).
        hidden_size: 64,
        input_slots: InputSlotMap {
            tokens: 0,
            return_n_logits: 1,
            row_offsets: 2,
            image_embeddings: 3,
            image_token_indices: 4,
            signal_buffer: 5,
            kv_cache_group_start: SmallVec::from_slice(&[6, 13]),
            ..InputSlotMap::default()
        },
        page_size: 16,
        ..ModelParams::default()
    }
}

#[test]
fn new_allocates_and_wires_multimodal_placeholders() {
    let cfg = config();
    let m = multimodal_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    // Three zero-element placeholder tensors get allocated for the
    // multimodal slots. The names mirror what `PersistentInputMap::new`
    // passes to `alloc_gpu_tensor`.
    let alloc_names: Vec<String> = rig.rt.alloc_calls().into_iter().map(|c| c.name).collect();
    assert!(
        alloc_names.iter().any(|n| n == "_empty_img_emb"),
        "image-embedding placeholder must be allocated; saw {alloc_names:?}",
    );
    assert!(
        alloc_names.iter().any(|n| n == "_empty_img_idx"),
        "image-token-index placeholder must be allocated; saw {alloc_names:?}",
    );
    assert!(
        alloc_names.iter().any(|n| n == "_signal_buffer"),
        "signal-buffer placeholder must be allocated; saw {alloc_names:?}",
    );

    // Each multimodal slot index gets wired exactly once during
    // construction. (The per-step `update` path re-wires slots 3/4 — either
    // back to these placeholders on the text path or to a fresh view on the
    // vision path; see the `update_vision_*` tests below.)
    let wires = rig.rt.wire_slot_calls();
    let count_at = |slot_idx: usize| wires.iter().filter(|w| w.slot_idx == slot_idx).count();
    let s = &m.input_slots;
    assert_eq!(
        count_at(s.image_embeddings),
        1,
        "image_embeddings wired once"
    );
    assert_eq!(
        count_at(s.image_token_indices),
        1,
        "image_token_indices wired once",
    );
    assert_eq!(count_at(s.signal_buffer), 1, "signal_buffer wired once");
}

/// Two-device `ModelParams` whose multimodal slots are spaced device-major
/// for `N = 2`: the M3 language graph expects `[image_embeddings × N]`
/// then `[image_token_indices × N]` then `[signal_buffers × N]` before the
/// KV groups (see `max_private/minimax_m3/model.py::MiniMaxM3Inputs.buffers`).
/// So with `image_embeddings` at 3 the next input type starts `N` slots
/// later.
fn multimodal_model_n2_device_major() -> ModelParams {
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 4,
        head_dim: 32,
        ..Default::default()
    });
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 2,
        head_dim: 64,
        ..Default::default()
    });
    ModelParams {
        kv_cache_configs,
        hidden_size: 64,
        input_slots: InputSlotMap {
            tokens: 0,
            return_n_logits: 1,
            row_offsets: 2,
            // image_embeddings occupies {3, 4}, image_token_indices {5, 6},
            // signal_buffers {7, 8} — device-major for N = 2.
            image_embeddings: 3,
            image_token_indices: 5,
            signal_buffer: 7,
            kv_cache_group_start: SmallVec::from_slice(&[9, 16]),
            ..InputSlotMap::default()
        },
        page_size: 16,
        ..ModelParams::default()
    }
}

/// FALLBACK signal-buffer size the `FakeBridge` (no MEF introspection) produces:
/// mirrors `persistent_input_map::SIGNAL_BYTES` (1 MB Signal + 256 MB scratch).
const SIGNAL_BYTES_FALLBACK: i64 = (1 + 256) * 1024 * 1024;

/// Assert exactly one `alloc_gpu_tensor(_on)` recorded `name` with the given
/// `(shape, dtype, device_index)`, and that its returned handle was wired to
/// `expected_slot` exactly once. Proves the per-device buffer lands on its own
/// device and at its device-major slot, end to end.
fn assert_placeholder(
    bridge: &FakeBridge,
    name: &str,
    shape: &[i64],
    dtype: engine_core::Dtype,
    device_index: usize,
    expected_slot: usize,
) {
    let allocs: Vec<_> = bridge
        .alloc_calls()
        .into_iter()
        .filter(|c| c.name == name)
        .collect();
    assert_eq!(
        allocs.len(),
        1,
        "exactly one alloc named {name}: {allocs:?}"
    );
    let a = &allocs[0];
    assert_eq!(a.shape, shape, "{name} shape");
    assert_eq!(a.dtype, dtype, "{name} dtype");
    assert_eq!(a.device_index, device_index, "{name} device index");

    let wires: Vec<_> = bridge
        .wire_slot_calls()
        .into_iter()
        .filter(|w| w.tensor_id == Some(a.id))
        .collect();
    assert_eq!(
        wires.len(),
        1,
        "{name} (alloc id {}) wired exactly once: {wires:?}",
        a.id,
    );
    assert_eq!(wires[0].slot_idx, expected_slot, "{name} wired slot");
}

#[test]
fn new_lays_out_per_device_placeholders_device_major_for_n_devices() {
    // Register two accelerators; each device's image placeholders + signal
    // buffer must be allocated ON that device and wired at its device-major
    // slot. This path is hardware-gated (this box has 1 GPU) — the assertions
    // exercise pure input-map assembly against the FakeBridge, no GPU exec.
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len: 64,
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let m = multimodal_model_n2_device_major();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    // Exact per-allocation records: name, shape, dtype, device index, and the
    // device-major slot each handle is wired to. image_embeddings → {3, 4},
    // image_token_indices → {5, 6}, signal_buffers → {7, 8}; d0 → device 0,
    // d1 → device 1.
    let emb_shape = [0, 64];
    let idx_shape = [0];
    let sig_shape = [SIGNAL_BYTES_FALLBACK];
    assert_placeholder(
        &rig.rt,
        "_empty_img_emb_d0",
        &emb_shape,
        Dtype::Bfloat16,
        0,
        3,
    );
    assert_placeholder(
        &rig.rt,
        "_empty_img_emb_d1",
        &emb_shape,
        Dtype::Bfloat16,
        1,
        4,
    );
    assert_placeholder(&rig.rt, "_empty_img_idx_d0", &idx_shape, Dtype::Int32, 0, 5);
    assert_placeholder(&rig.rt, "_empty_img_idx_d1", &idx_shape, Dtype::Int32, 1, 6);
    assert_placeholder(&rig.rt, "_signal_buffer_d0", &sig_shape, Dtype::Uint8, 0, 7);
    assert_placeholder(&rig.rt, "_signal_buffer_d1", &sig_shape, Dtype::Uint8, 1, 8);

    // Exact allocation count for the per-device set: 3 input types × 2 devices.
    let per_device_allocs = rig
        .rt
        .alloc_calls()
        .into_iter()
        .filter(|c| {
            c.name.starts_with("_empty_img_emb")
                || c.name.starts_with("_empty_img_idx")
                || c.name.starts_with("_signal_buffer")
        })
        .count();
    assert_eq!(per_device_allocs, 6, "3 input types × 2 devices");
}

#[test]
fn update_wires_row_offsets_per_device_when_declared() {
    // A model whose TP graph declares row_offsets per-device: after
    // device_major(2) the field occupies two device-major slots, so PIM must
    // allocate one row_offsets tensor per device (ON that device) and wire each
    // one per step — not a single primary-device tensor. Drives `update` and
    // inspects the recorded per-device wires.
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len: 64,
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let mut m = model();
    m.input_slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: SmallVec::from_slice(&[3]),
        field_cardinality: FieldCardinality {
            row_offsets: Cardinality::PerDevice,
            ..FieldCardinality::default()
        },
        ..InputSlotMap::default()
    };
    // Executor applies this before PIM; do the same here. row_offsets -> {1, 2}.
    m.input_slots = m.input_slots.device_major(2).unwrap();
    assert_eq!(m.input_slots.row_offsets, 1);

    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let batch = decode_batch(&mut rig, &[1, 2], &[0, 0], /*lut_width=*/ 1);
    pim.update(&mut rig.rt, &batch);

    // One row_offsets copy per device, each ON its own device and max-sized
    // at `[max_batch + 1]` = `[5]`, not a single primary-device tensor; both
    // hold this step's offsets, from one host buffer.
    let stager = &pim.set.stager;
    assert_eq!(
        stager.destinations(PimInput::RowOffsets),
        vec![0, 1],
        "one row_offsets tensor per device"
    );
    assert_eq!(
        stager.descriptor(PimInput::RowOffsets),
        (Dtype::Uint32, vec![5])
    );
    for (slot, device) in [(1, 0), (2, 1)] {
        let view = last_wired(&rig.rt, slot);
        assert_eq!(placed(&rig.rt, view).0.device_index, device, "slot {slot}");
        assert_eq!(rig.rt.device_bytes_id(view), u32s(&batch.row_offsets));
    }

    // `update` wired row_offsets at both device-major slots (1 = device 0,
    // 2 = device 1); no other field occupies those slots after expansion.
    let ro_slots: Vec<usize> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .map(|w| w.slot_idx)
        .filter(|&s| s == 1 || s == 2)
        .collect();
    assert_eq!(ro_slots, vec![1, 2], "row_offsets wired per device");
}

#[test]
fn new_n1_placeholder_records_are_byte_exact() {
    // Locks N == 1 byte-invariance: the single-device default must produce the
    // exact pre-multi-device records — unsuffixed names, device 0, and the base
    // slot for each placeholder (no device suffix, no `+d` slot shift).
    let cfg = config(); // device_ordinals empty → single device.
    let m = multimodal_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let s = &m.input_slots;

    assert_placeholder(
        &rig.rt,
        "_empty_img_emb",
        &[0, 64],
        Dtype::Bfloat16,
        0,
        s.image_embeddings,
    );
    assert_placeholder(
        &rig.rt,
        "_empty_img_idx",
        &[0],
        Dtype::Int32,
        0,
        s.image_token_indices,
    );
    assert_placeholder(
        &rig.rt,
        "_signal_buffer",
        &[SIGNAL_BYTES_FALLBACK],
        Dtype::Uint8,
        0,
        s.signal_buffer,
    );

    // No device-suffixed names leak onto the single-device path.
    let alloc_names: Vec<String> = rig.rt.alloc_calls().into_iter().map(|c| c.name).collect();
    assert!(
        !alloc_names
            .iter()
            .any(|n| n.ends_with("_d0") || n.ends_with("_d1")),
        "single-device layout must use unsuffixed names; saw {alloc_names:?}",
    );
}

#[test]
fn new_skips_multimodal_placeholders_when_slots_are_unused() {
    // The default `model()` fixture has all three multimodal slots
    // left UNUSED. The constructor must NOT allocate the
    // `_empty_img_emb` / `_empty_img_idx` / `_signal_buffer`
    // placeholders in that case.
    let cfg = config();
    let m = model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    let alloc_names: Vec<String> = rig.rt.alloc_calls().into_iter().map(|c| c.name).collect();
    for placeholder in ["_empty_img_emb", "_empty_img_idx", "_signal_buffer"] {
        assert!(
            !alloc_names.iter().any(|n| n == placeholder),
            "{placeholder} must not be allocated when its slot is UNUSED; saw {alloc_names:?}",
        );
    }
}

/// EP extra-input tail (max/mach/docs/expert-parallelism.md, contract 2): with a model
/// declaring the EP tail and a handshake supplied, `new` wires the counter
/// buffers device-major after the KV group and the six pointer tables as
/// CPU uint64 `[n_devices]` scalars — the layout the EP2 spec tests pin at
/// N=2 in engine-core; this pins the N=1 wiring shape end-to-end.
#[test]
fn ep_extra_tail_wires_counters_and_pointer_tables() {
    use engine_core::{ExtraInputKind, ExtraInputSpec, RuntimeBridge};

    use crate::ep_init::EpHandshake;

    let cfg = config();
    let mut m = model();
    m.input_slots.extra_inputs = smallvec![
        ExtraInputSpec {
            name: "ep_atomic_counters",
            kind: ExtraInputKind::EpAtomicCounters,
        },
        ExtraInputSpec {
            name: "ep_pointer_tensors",
            kind: ExtraInputKind::EpPointerTensors,
        },
    ];
    let mut rig = Rig::of(&cfg, &m, POOL);

    // Fake single-device handshake: 2 counter tensors + 6 one-entry tables.
    let handshake = EpHandshake {
        atomic_counters: (0..2)
            .map(|i| {
                rig.rt.alloc_zeroed_gpu_tensor_on(
                    &format!("_ep_atomic_counters_{i}"),
                    &[8],
                    Dtype::Int32,
                    0,
                )
            })
            .collect(),
        pointer_tables: (0..6u64)
            .map(|t| vec![0x1000 + t].into_boxed_slice())
            .collect(),
        expert_load: Vec::new(),
    };
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, Some(&handshake));

    // Base map: tokens 0, row_offsets 1, return_n_logits 2, KV group [3, 10).
    // Extras at N=1: counters [10, 12), pointer tables [12, 18).
    let wire_slots: Vec<usize> = rig
        .rt
        .wire_slot_calls()
        .iter()
        .map(|w| w.slot_idx)
        .collect();
    assert!(
        wire_slots.contains(&10) && wire_slots.contains(&11),
        "both counter slots wired; saw {wire_slots:?}",
    );
    let scalar_calls = rig.rt.wire_scalar_slot_calls();
    for slot in 12..18 {
        let calls: Vec<_> = scalar_calls.iter().filter(|c| c.slot_idx == slot).collect();
        assert_eq!(calls.len(), 1, "pointer table slot {slot} wired once");
        assert_eq!(calls[0].shape, vec![1], "one u64 per device at N=1");
        assert_eq!(calls[0].dtype, Dtype::Uint64);
    }
}

/// A counting export's tally: bound from its sidecar shape alone, it lands
/// right after the pointer tables and wires the handshake's zeroed buffer.
#[test]
fn ep_tail_wires_the_expert_load_tally_after_the_pointer_tables() {
    use engine_core::{ExtraInputKind, ExtraInputSpec, RuntimeBridge, eplb::ExpertLoadShape};

    use crate::ep_init::EpHandshake;

    let cfg = config();
    let mut m = model();
    m.input_slots.extra_inputs = smallvec![
        ExtraInputSpec {
            name: "ep_atomic_counters",
            kind: ExtraInputKind::EpAtomicCounters,
        },
        ExtraInputSpec {
            name: "ep_pointer_tensors",
            kind: ExtraInputKind::EpPointerTensors,
        },
    ];
    let shape = ExpertLoadShape {
        rows: 4,
        slots_per_gpu: 33,
    };
    m.bind_expert_load_tally(Some(shape)).unwrap();
    let mut rig = Rig::of(&cfg, &m, POOL);

    let mut handshake = EpHandshake {
        atomic_counters: (0..2)
            .map(|i| {
                rig.rt.alloc_zeroed_gpu_tensor_on(
                    &format!("_ep_atomic_counters_{i}"),
                    &[8],
                    Dtype::Int32,
                    0,
                )
            })
            .collect(),
        pointer_tables: (0..6u64)
            .map(|t| vec![0x1000 + t].into_boxed_slice())
            .collect(),
        expert_load: Vec::new(),
    };
    handshake.alloc_expert_load(&mut rig.rt, 1, shape);
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, Some(&handshake));

    let tally = rig
        .rt
        .alloc_calls()
        .into_iter()
        .find(|a| a.name == "_eplb_expert_load_d0")
        .expect("the tally is allocated");
    assert_eq!(tally.shape, vec![4, 33]);
    assert_eq!(tally.dtype, Dtype::Uint64);
    // Counters [10, 12), pointer tables [12, 18), tally 18.
    let wired: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .filter(|w| w.slot_idx == 18)
        .collect();
    assert_eq!(wired.len(), 1, "the tally slot is wired once");
    assert_eq!(wired[0].tensor_id, Some(tally.id));
}

/// DP-scaffold extra inputs (GLM-class graphs): `data_parallel_splits` and
/// `batch_context_lengths` wire once at `new`; `host_input_row_offsets` is
/// rewired each `update` with the batch's shape.
#[test]
fn dp_scaffold_extra_inputs_wire_and_update() {
    use engine_core::{ExtraInputKind, ExtraInputSpec};

    let cfg = config();
    let mut m = model();
    m.input_slots.extra_inputs = smallvec![
        ExtraInputSpec {
            name: "host_input_row_offsets",
            kind: ExtraInputKind::HostRowOffsets,
        },
        ExtraInputSpec {
            name: "data_parallel_splits",
            kind: ExtraInputKind::DataParallelSplits,
        },
        ExtraInputSpec {
            name: "batch_context_lengths",
            kind: ExtraInputKind::BatchContextLengths,
        },
    ];
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    // Extras base 10: host_row_offsets 10, dp_splits 11, batch_context_lengths 12.
    let at = |b: &FakeBridge, slot: usize| -> Vec<engine_core::test_util::WireScalarSlotCall> {
        b.wire_scalar_slot_calls()
            .into_iter()
            .filter(|c| c.slot_idx == slot)
            .collect()
    };
    let dps = at(&rig.rt, 11);
    assert_eq!(dps.len(), 1, "data_parallel_splits wired once at new");
    assert_eq!(dps[0].shape, vec![2]);
    assert_eq!(dps[0].dtype, Dtype::Int64);
    let bcl = at(&rig.rt, 12);
    assert_eq!(bcl.len(), 1, "batch_context_lengths wired once at new");
    assert_eq!(bcl[0].shape, vec![1]);
    assert_eq!(bcl[0].dtype, Dtype::Int32);
    assert!(
        at(&rig.rt, 10).is_empty(),
        "host row offsets wait for update"
    );

    // Two updates -> the host row-offset replica is rewired per step with
    // the batch's `[batch + 1]` shape.
    let batch = decode_batch(&mut rig, &[10, 20], &[1, 2], 1);
    pim.update(&mut rig.rt, &batch);
    let hro = at(&rig.rt, 10);
    assert_eq!(hro.len(), 1);
    assert_eq!(hro[0].shape, vec![3]);
    assert_eq!(hro[0].dtype, Dtype::Uint32);
    pim.update(&mut rig.rt, &batch);
    assert_eq!(at(&rig.rt, 10).len(), 2, "rewired on the second update");
    assert_eq!(
        host_i32(&bcl[0], &pim),
        0,
        "thinking-phase scalar stays zero"
    );
}

fn host_i32(call: &engine_core::test_util::WireScalarSlotCall, _owner: &PersistentInputMap) -> i32 {
    assert_eq!(call.dtype, Dtype::Int32);
    assert_eq!(call.shape, [1]);
    // SAFETY: these calls borrow an int32 box owned by the still-live map.
    unsafe { (call.ptr_addr as *const i32).read() }
}

/// A batch whose rows take `row_offsets[i+1] - row_offsets[i]` query tokens:
/// chunked prefill rows (more than one token) and decode rows mixed.
fn ragged_batch(
    rig: &mut Rig,
    tokens: &[i64],
    cache_lengths: &[u32],
    row_offsets: &[u32],
) -> ReadyBatch {
    let rows: Vec<Row> = cache_lengths
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let q = (row_offsets[i + 1] - row_offsets[i]) as usize;
            if q > 1 {
                Row::prefill(i as u64 + 1, c as usize, q)
            } else {
                Row::decode(i as u64 + 1, c as usize)
            }
        })
        .collect();
    let mut batch = rig.batch(&rows);
    batch.tokens = SmallVec::from_slice(tokens);
    for (i, seq) in batch.sequences.iter_mut().enumerate() {
        let (a, z) = (row_offsets[i] as usize, row_offsets[i + 1] as usize);
        seq.active_tokens = SmallVec::from_slice(&tokens[a..z]);
    }
    batch
}

/// Single-KV-group `ModelParams` with the two vision slots assigned, used to
/// exercise the per-step image-embedding injection path. Kept single-group so
/// the `decode_batch` fixture (which builds one group's KV metadata) drives it,
/// and drops `signal_buffer` since the vision path never touches it.
fn vision_model() -> ModelParams {
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 4,
        head_dim: 32,
        ..Default::default()
    });
    ModelParams {
        kv_cache_configs,
        // hidden_size must be > 0 for the persistent vision buffers to allocate.
        hidden_size: 8,
        input_slots: InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            image_embeddings: 3,
            image_token_indices: 4,
            kv_cache_group_start: SmallVec::from_slice(&[5]),
            ..InputSlotMap::default()
        },
        page_size: 16,
        ..ModelParams::default()
    }
}

/// [`Config`] for the vision path with the persistent image-embedding buffers
/// sized to hold `max_image_embedding_rows` rows.
fn vision_config(max_image_embedding_rows: usize) -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: 64,
        max_image_embedding_rows,
        ..Config::default()
    }
}

fn vision_setup(max_image_embedding_rows: usize) -> (Rig, PersistentInputMap) {
    let cfg = vision_config(max_image_embedding_rows);
    let m = vision_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    (rig, pim)
}

/// A batch with no vision inputs (`vision == None`) must re-wire the two vision
/// slots back to the zero-length placeholders `new` allocated — the
/// byte-identical text path — and issue no image-embedding view or H2D copy.
#[test]
fn update_vision_none_wires_empty_placeholders() {
    let (mut rig, mut pim) = vision_setup(4);

    // Sentinel ids of the zero-length placeholders allocated in `new`.
    let alloc = rig.rt.alloc_calls();
    let emb_placeholder = alloc
        .iter()
        .find(|c| c.name == "_empty_img_emb")
        .expect("emb placeholder allocated")
        .id;
    let idx_placeholder = alloc
        .iter()
        .find(|c| c.name == "_empty_img_idx")
        .expect("idx placeholder allocated")
        .id;

    let wires_before = rig.rt.wire_slot_calls().len();
    let batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
    assert!(batch.vision.is_none(), "fixture batch is text-only");
    pim.update(&mut rig.rt, &batch);

    let new_wires: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .skip(wires_before)
        .collect();
    let emb_wire = new_wires
        .iter()
        .find(|w| w.slot_idx == 3)
        .expect("image_embeddings (slot 3) re-wired");
    assert_eq!(
        emb_wire.tensor_id,
        Some(emb_placeholder),
        "text path wires the empty image-embedding placeholder",
    );
    let idx_wire = new_wires
        .iter()
        .find(|w| w.slot_idx == 4)
        .expect("image_token_indices (slot 4) re-wired");
    assert_eq!(
        idx_wire.tensor_id,
        Some(idx_placeholder),
        "text path wires the empty image-token-index placeholder",
    );

    // No image-embedding view is created on the text path (a `[rows, hidden]`
    // bf16 view is the vision-only signature).
    assert!(
        !rig.rt
            .create_view_calls()
            .iter()
            .any(|v| v.dtype == Dtype::Bfloat16 && v.new_shape.len() == 2),
        "text path must not create a 2-D bf16 image-embedding view",
    );
}

/// A batch mixing rows encoded here, rows a pull landed on the GPU and pulled
/// host rows: each crosses `PCIe` at most once and from where it lives. The
/// batch buffer's own rows and the pulled host rows are uploaded by range from
/// their own memory; the GPU row is copied from the landing, at its batch
/// offset, after them.
#[test]
fn update_vision_copies_each_row_from_where_it_lives() {
    use engine_core::RuntimeBridge;

    let (mut rig, mut pim) = vision_setup(8);
    let hidden: u32 = 8; // must match vision_model().hidden_size
    let row = hidden as usize * 2;
    let landing = rig
        .rt
        .alloc_gpu_tensor_on("landing", &[1024], Dtype::Bfloat16, 0);
    let landing_id = rig.rt.sentinel_id_of(&landing);
    crate::vision_landing::install_for_tests(landing);
    let pulled: std::sync::Arc<[u8]> = std::sync::Arc::from(vec![0x33u8; row]);
    let mut batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    batch.vision = Some(VisionBatchInputs {
        // Row 0 was encoded here; rows 1 and 2 were left out of the buffer.
        embeddings: [vec![0x11; row], vec![0; row], vec![0; row]].concat(),
        rows: 3,
        hidden,
        image_token_indices: smallvec![0, 1, 2],
        device_rows: vec![engine_core::device_rows::DeviceRowsCopy {
            dst_offset: row,
            src_offset: 4 * row,
            len: row,
            rows: engine_core::device_rows::DeviceRows::new(4 * row, row, std::sync::Arc::new(())),
        }],
        host_rows: vec![engine_core::ready_batch::HostRowsCopy {
            dst_offset: 2 * row,
            src_offset: 0,
            len: row,
            source: engine_core::EmbeddingSource::HostBytes(std::sync::Arc::clone(&pulled)),
        }],
        ..Default::default()
    });

    pim.update(&mut rig.rt, &batch);

    // The batch's own rows and the pulled host rows are staged into one
    // buffer and sent to every device; the landed row is copied over it.
    let devices = pim.set.image_embedding_copies;
    assert!(devices >= 1);
    for d in 0..devices {
        let view = pim
            .set
            .stager
            .staged_view(super::PimInput::ImageEmbeddings, d)
            .expect("embeddings staged");
        let bytes = rig.rt.device_bytes(view);
        assert_eq!(bytes[..row], vec![0x11; row], "device {d} encoded row");
        assert_eq!(
            bytes[2 * row..3 * row],
            vec![0x33; row],
            "device {d} pulled host row"
        );
    }
    let from_landing: Vec<_> = rig
        .rt
        .copy_tensor_range_calls()
        .into_iter()
        .filter(|c| c.src_id == landing_id)
        .collect();
    assert_eq!(from_landing.len(), devices);
    for copy in from_landing {
        assert_eq!(
            (copy.dst_offset, copy.src_offset, copy.byte_len),
            (row, 4 * row, row)
        );
    }
}

/// A batch carrying vision inputs (`vision == Some`) must re-slice the
/// persistent buffers to `[rows, hidden]` bf16 / `[rows]` i32, H2D-copy the
/// rows and their scatter indices, and wire both views into slots 3 and 4.
#[test]
fn update_vision_some_wires_image_embedding_views() {
    let (mut rig, mut pim) = vision_setup(8);
    let rows: u32 = 2;
    let hidden: u32 = 8; // must match vision_model().hidden_size

    let mut batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    batch.vision = Some(VisionBatchInputs {
        embeddings: (0..rows * hidden * 2).map(|b| b as u8).collect(), // bf16
        rows,
        hidden,
        image_token_indices: smallvec![0, 1],
        pulls: smallvec![],
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
        device_embeddings: None,
    });

    let views_before = all_views(&rig.rt).len();
    let wires_before = rig.rt.wire_slot_calls().len();
    pim.update(&mut rig.rt, &batch);

    // Two fresh views: [rows, hidden] bf16 for embeddings, [rows] i32 for the
    // scatter indices.
    let new_views: Vec<_> = all_views(&rig.rt).into_iter().skip(views_before).collect();
    let emb_view = new_views
        .iter()
        .find(|v| {
            v.dtype == Dtype::Bfloat16 && v.new_shape == vec![i64::from(rows), i64::from(hidden)]
        })
        .expect("image-embedding view [rows, hidden] bf16");
    let idx_view = new_views
        .iter()
        .find(|v| v.dtype == Dtype::Int32 && v.new_shape == vec![i64::from(rows)])
        .expect("image-token-index view [rows] i32");

    // Both views are wired into their slots.
    let new_wires: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .skip(wires_before)
        .collect();
    assert_eq!(
        new_wires
            .iter()
            .find(|w| w.slot_idx == 3)
            .expect("image_embeddings wired")
            .tensor_id,
        Some(emb_view.view_id),
    );
    assert_eq!(
        new_wires
            .iter()
            .find(|w| w.slot_idx == 4)
            .expect("image_token_indices wired")
            .tensor_id,
        Some(idx_view.view_id),
    );

    // Both views hold the step's bytes.
    let vision = batch.vision.as_ref().expect("set above");
    assert_eq!(
        rig.rt.device_bytes_id(emb_view.view_id),
        vision.embeddings,
        "image-embedding view must be H2D-copied",
    );
    assert_eq!(
        rig.rt.device_bytes_id(idx_view.view_id),
        i32s(&[0, 1]),
        "image-token-index view must be H2D-copied",
    );
}

#[test]
fn update_vision_device_embeddings_wires_direct_on_single_device() {
    let (mut rig, mut pim) = vision_setup(8);
    let rows: u32 = 2;
    let hidden: u32 = 8;
    let device_tensor_id = 4242;
    rig.rt.set_tensor_meta(
        device_tensor_id,
        FakeTensorMeta {
            dtype: Dtype::Bfloat16,
            num_elements: rows as usize * hidden as usize,
            data: Vec::new(),
        },
    );

    let mut batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    batch.vision = Some(VisionBatchInputs {
        embeddings: vec![0u8; rows as usize * hidden as usize * 2],
        rows,
        hidden,
        image_token_indices: smallvec![0, 1],
        pulls: smallvec![],
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
        device_embeddings: Some(DeviceVisionEmbeddings {
            tensor: TensorHandle::test_sentinel(device_tensor_id),
            rows,
            hidden,
        }),
    });

    let copies_before = rig.rt.range_copy_calls().len();
    let wires_before = rig.rt.wire_slot_calls().len();
    pim.update(&mut rig.rt, &batch);

    let device_view = rig
        .rt
        .create_view_calls()
        .into_iter()
        .find(|v| v.src_id == Some(device_tensor_id) && v.new_shape == vec![2, 8])
        .expect("device embedding tensor viewed as [rows, hidden]");
    let new_wires: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .skip(wires_before)
        .collect();
    assert_eq!(
        new_wires
            .iter()
            .find(|w| w.slot_idx == 3)
            .expect("image_embeddings wired")
            .tensor_id,
        Some(device_view.view_id),
        "image_embeddings slot should wire the shaped device view",
    );
    // Nothing lands in the staged embeddings' region, nor in the encoder's
    // own tensor.
    let (backing, at) = pim.set.stager.backing(PimInput::ImageEmbeddings, 0);
    let (root, base) = rig.rt.view_root(backing).expect("a buffer");
    let (start, end) = (base + at, base + at + 8 * 8 * 2);
    assert!(
        !rig.rt
            .range_copy_calls()
            .into_iter()
            .skip(copies_before)
            .any(|c| c.root_id == Some(device_tensor_id)
                || (c.root_id == Some(root)
                    && c.root_offset < end
                    && start < c.root_offset + c.byte_len)),
        "direct device input must not H2D-copy embedding bytes",
    );
}

/// The `[rows * hidden * 2]` byte-length invariant is enforced: a mismatched
/// embedding buffer trips the assert rather than silently reading past the end.
#[test]
#[should_panic(expected = "vision embedding bytes must be")]
fn update_vision_rejects_wrong_embedding_byte_len() {
    let (mut rig, mut pim) = vision_setup(8);
    let mut batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    batch.vision = Some(VisionBatchInputs {
        // rows=2, hidden=8 → must be 32 bytes; 3 is wrong.
        embeddings: vec![0u8; 3],
        rows: 2,
        hidden: 8,
        image_token_indices: smallvec![0, 1],
        pulls: smallvec![],
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
        device_embeddings: None,
    });
    pim.update(&mut rig.rt, &batch);
}

/// More rows than the persistent buffer holds trips the capacity assert rather
/// than re-slicing past the allocation. Sizing the buffer to 1 row and feeding
/// 2 also covers the "vision slot present but `max_image_embedding_rows` too
/// small" foot-gun (the default is 0).
#[test]
#[should_panic(expected = "exceed persistent capacity")]
fn update_vision_rejects_rows_over_capacity() {
    let (mut rig, mut pim) = vision_setup(1); // room for 1 row
    let mut batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    batch.vision = Some(VisionBatchInputs {
        embeddings: vec![0u8; 2 * 8 * 2], // rows=2 (> capacity 1), bytes valid
        rows: 2,
        hidden: 8,
        image_token_indices: smallvec![0, 1],
        pulls: smallvec![],
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
        device_embeddings: None,
    });
    pim.update(&mut rig.rt, &batch);
}

/// A `Some` step followed by a `None` step must rewire slots 3/4 back to the
/// empty placeholders. Without the unconditional `None`-branch rewire, the
/// prior step's real image embeddings would leak into the later text-only
/// forward pass (the cached view is not torn down between steps).
#[test]
fn update_vision_some_then_none_rewires_placeholders() {
    let (mut rig, mut pim) = vision_setup(8);
    let alloc = rig.rt.alloc_calls();
    let emb_placeholder = alloc
        .iter()
        .find(|c| c.name == "_empty_img_emb")
        .expect("emb placeholder allocated")
        .id;
    let idx_placeholder = alloc
        .iter()
        .find(|c| c.name == "_empty_img_idx")
        .expect("idx placeholder allocated")
        .id;

    // Step 1: inject real embeddings into slots 3/4.
    let mut some_batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    some_batch.vision = Some(VisionBatchInputs {
        embeddings: vec![0u8; 2 * 8 * 2],
        rows: 2,
        hidden: 8,
        image_token_indices: smallvec![0, 1],
        pulls: smallvec![],
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
        device_embeddings: None,
    });
    pim.update(&mut rig.rt, &some_batch);

    // Step 2: text-only. Slots 3/4 must be rewired back to the placeholders.
    let wires_before = rig.rt.wire_slot_calls().len();
    let none_batch = decode_batch(&mut rig, &[30, 40], &[3, 5], /*lut_width=*/ 1);
    pim.update(&mut rig.rt, &none_batch);

    let new_wires: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .skip(wires_before)
        .collect();
    assert_eq!(
        new_wires
            .iter()
            .find(|w| w.slot_idx == 3)
            .expect("image_embeddings rewired")
            .tensor_id,
        Some(emb_placeholder),
        "text step after a vision step must rewire slot 3 back to the placeholder",
    );
    assert_eq!(
        new_wires
            .iter()
            .find(|w| w.slot_idx == 4)
            .expect("image_token_indices rewired")
            .tensor_id,
        Some(idx_placeholder),
        "text step after a vision step must rewire slot 4 back to the placeholder",
    );
}

/// Locks N == 1 byte-invariance of the persistent vision-inject buffers: the
/// single-device default must keep the unsuffixed pre-multi-device names, land
/// on device 0, and size to `max_image_embedding_rows`.
#[test]
fn new_n1_vision_buffer_records_are_byte_exact() {
    let (rig, pim) = vision_setup(8);
    let stager = &pim.set.stager;
    assert_eq!(
        stager.descriptor(PimInput::ImageEmbeddings),
        (Dtype::Bfloat16, vec![8, 8]),
    );
    assert_eq!(stager.destinations(PimInput::ImageEmbeddings), vec![0]);
    assert_eq!(
        stager.descriptor(PimInput::ImageTokenIndices),
        (Dtype::Int32, vec![8]),
    );
    assert_eq!(stager.destinations(PimInput::ImageTokenIndices), vec![0]);
    let allocs = rig.rt.alloc_calls();
    assert!(
        allocs
            .iter()
            .filter(|c| c.name.starts_with("_pim_"))
            .all(|c| !c.name.ends_with("_d0") && c.device_index == 0),
        "single-device layout must not suffix the vision buffers: {allocs:?}",
    );
}

/// Two-device vision fixture: `vision_model`'s slot map expanded device-major
/// for N = 2 (`image_embeddings` → {3, 4}, `image_token_indices` → {5, 6},
/// the KV group re-based past them), the way `Executor::initialize` does it.
fn vision_setup_n2(max_image_embedding_rows: usize) -> (Rig, PersistentInputMap) {
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len: 64,
        max_image_embedding_rows,
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let mut m = vision_model();
    m.input_slots = m.input_slots.device_major(2).unwrap();
    assert_eq!(m.input_slots.image_embeddings, 3);
    assert_eq!(m.input_slots.image_token_indices, 5);

    let mut rig = Rig::of(&cfg, &m, POOL);
    let pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    (rig, pim)
}

/// At N = 2 a vision batch must fan the SAME embeddings and the SAME scatter
/// indices out to BOTH devices: each device owns a max-sized persistent buffer
/// ON that device, gets its own `[rows, hidden]` / `[rows]` view, its own H2D
/// copy from the one host buffer, and its own device-major slot wire. A missed
/// device here corrupts every rank's output through the first allreduce.
#[test]
fn update_vision_some_fans_out_to_every_device() {
    let (mut rig, mut pim) = vision_setup_n2(8);
    let rows: u32 = 2;
    let hidden: u32 = 8;

    // One persistent buffer per device: both inputs go to both devices.
    let stager = &pim.set.stager;
    assert_eq!(stager.destinations(PimInput::ImageEmbeddings), vec![0, 1]);
    assert_eq!(stager.destinations(PimInput::ImageTokenIndices), vec![0, 1]);

    let mut batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    batch.vision = Some(VisionBatchInputs {
        embeddings: (0..rows * hidden * 2).map(|b| b as u8).collect(), // bf16
        rows,
        hidden,
        image_token_indices: smallvec![0, 1],
        pulls: smallvec![],
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
        device_embeddings: Some(DeviceVisionEmbeddings {
            tensor: TensorHandle::test_sentinel(4242),
            rows,
            hidden,
        }),
    });
    let views_before = all_views(&rig.rt).len();
    pim.update(&mut rig.rt, &batch);

    // Each device's view lives in a buffer ON that device and wires at its
    // device-major slot: embeddings d0 → 3, d1 → 4; indices d0 → 5, d1 → 6.
    let new_views: Vec<_> = all_views(&rig.rt).into_iter().skip(views_before).collect();
    let wires = rig.rt.wire_slot_calls();
    let view_of = |device: usize, shape: &[i64], dtype: Dtype| {
        new_views
            .iter()
            .find(|v| {
                v.new_shape == shape
                    && v.dtype == dtype
                    && placed(&rig.rt, v.view_id).0.device_index == device
            })
            .unwrap_or_else(|| panic!("{dtype:?} view on device {device} shaped {shape:?}"))
            .view_id
    };
    let wired_at = |slot: usize, view_id: u32| {
        assert!(
            wires
                .iter()
                .any(|w| w.slot_idx == slot && w.tensor_id == Some(view_id)),
            "view {view_id} wired at slot {slot}",
        );
    };
    let emb_shape = [i64::from(rows), i64::from(hidden)];
    let idx_shape = [i64::from(rows)];
    let emb_view_d0 = view_of(0, &emb_shape, Dtype::Bfloat16);
    let emb_view_d1 = view_of(1, &emb_shape, Dtype::Bfloat16);
    let idx_view_d0 = view_of(0, &idx_shape, Dtype::Int32);
    let idx_view_d1 = view_of(1, &idx_shape, Dtype::Int32);
    wired_at(3, emb_view_d0);
    wired_at(4, emb_view_d1);
    wired_at(5, idx_view_d0);
    wired_at(6, idx_view_d1);

    // Both devices hold the same bytes, the batch's — the replication
    // invariant that keeps the shared symbolic row dim consistent.
    let vision = batch.vision.as_ref().expect("set above");
    for view in [emb_view_d0, emb_view_d1] {
        assert_eq!(
            rig.rt.device_bytes_id(view),
            vision.embeddings,
            "both devices receive the same embedding bytes",
        );
    }
    for view in [idx_view_d0, idx_view_d1] {
        assert_eq!(
            rig.rt.device_bytes_id(view),
            i32s(&[0, 1]),
            "both devices receive the same scatter indices",
        );
    }
}

/// N = 2 vision step followed by a text step: BOTH devices' vision slots must
/// be rewired back to their own zero-length placeholders, or the second
/// device's forward would replay the prior step's embeddings.
#[test]
fn update_vision_some_then_none_restores_every_devices_placeholder() {
    let (mut rig, mut pim) = vision_setup_n2(8);
    let allocs = rig.rt.alloc_calls();
    let placeholder = |name: &str| {
        allocs
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("{name} allocated"))
            .id
    };

    let mut some_batch = decode_batch(&mut rig, &[10, 20], &[1, 2], /*lut_width=*/ 1);
    some_batch.vision = Some(VisionBatchInputs {
        embeddings: vec![0u8; 2 * 8 * 2],
        rows: 2,
        hidden: 8,
        image_token_indices: smallvec![0, 1],
        pulls: smallvec![],
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
        device_embeddings: None,
    });
    pim.update(&mut rig.rt, &some_batch);

    let wires_before = rig.rt.wire_slot_calls().len();
    let none_batch = decode_batch(&mut rig, &[30, 40], &[3, 5], /*lut_width=*/ 1);
    pim.update(&mut rig.rt, &none_batch);

    let new_wires: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .skip(wires_before)
        .collect();
    for (slot, name) in [
        (3, "_empty_img_emb_d0"),
        (4, "_empty_img_emb_d1"),
        (5, "_empty_img_idx_d0"),
        (6, "_empty_img_idx_d1"),
    ] {
        assert_eq!(
            new_wires
                .iter()
                .find(|w| w.slot_idx == slot)
                .unwrap_or_else(|| panic!("slot {slot} rewired on the text step"))
                .tensor_id,
            Some(placeholder(name)),
            "text step must restore {name} at slot {slot}",
        );
    }
}

/// A hybrid model whose pool tail follows the graph's declaration order:
/// `[tokens, row_offsets, return_n_logits, signal_buffer]`, one KV group, then
/// `[slot_idx, conv x layers, state x layers]` packed from slot 11. Total
/// slots are therefore `11 + 2 * num_layers`.
fn pooled_model(num_layers: usize) -> ModelParams {
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 4,
        head_dim: 32,
        ..Default::default()
    });
    ModelParams {
        name: "test/pooled".to_string(),
        kv_cache_configs,
        input_slots: InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            signal_buffer: 3,
            kv_cache_group_start: SmallVec::from_slice(&[4]),
            state_pool: Some(StatePoolSlots::packed_from(11, num_layers)),
            ..InputSlotMap::default()
        },
        state_pool: Some(StatePoolConfig {
            num_layers,
            conv_dim: 96,
            conv_span: 3,
            num_heads: 4,
            head_dim: 16,
            state_dim: 16,
            dtype: Dtype::Bfloat16,
            ring: None,
            tail: None,
        }),
        page_size: 16,
        ..ModelParams::default()
    }
}

/// A model with no state pool must be untouched by any of this.
#[test]
fn an_attention_only_model_wires_no_state_pool() {
    let (rig, ..) = setup();
    assert!(model().input_slots.state_pool.is_none());
    // The Llama-shaped fixture claims 10 slots; nothing may reach past them.
    assert!(
        rig.rt.wire_slot_calls().iter().all(|w| w.slot_idx < 10),
        "an attention-only model must not wire a pool slot",
    );
}

/// An MLA group's `[tokens, row_offsets, return_n_logits]` head, then an
/// eight-slot KV group from slot 3: `kv_blocks`, `page_stride`, `cache_lengths`,
/// `lookup_table`, `max_prompt_length`, `max_cache_length`,
/// `dispatch_metadata`, `mla_num_partitions`.
fn mla_model() -> ModelParams {
    let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
    kv_cache_configs.push(KVCacheConfig {
        num_layers: 2,
        // One latent is cached per token, so the KV head count is 1 and the
        // split-K fan-out comes off the Q heads instead.
        num_kv_heads: 1,
        head_dim: 576,
        dispatch_metadata: engine_core::DispatchMetadataSchema::mla(),
        attn: KvAttn::mla(64),
        ..Default::default()
    });
    ModelParams {
        name: "test/mla".to_string(),
        kv_cache_configs,
        input_slots: InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            kv_cache_group_start: SmallVec::from_slice(&[3]),
            kv_group_width: InputSlotMap::MLA_KV_GROUP_WIDTH,
            ..InputSlotMap::default()
        },
        page_size: 16,
        ..ModelParams::default()
    }
}

/// The MLA input ABI, end to end against the `FakeBridge` — no GPU, no MEF.
///
/// Two things differ from an MHA group and both are silent when wrong. The
/// record is device-resident, so it is a real per-device buffer wired with
/// `wire_slot` and refreshed by an H2D copy every step — not a borrowed host
/// pointer. And the group claims a seventh slot carrying the split-K fan-out
/// per view as a host `int64[2]`, filled FROM the record's `NumPartitions`
/// and `DecodeNumPartitions` fields rather than recomputed, so it can go
/// stale without anything noticing.
#[test]
fn mla_group_wires_a_device_record_and_a_host_partition_scalar() {
    let cfg = config();
    let m = mla_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    assert_eq!(
        rig.rt.create_input_map_calls().first().map(|c| c.num_slots),
        Some(11),
        "three head slots plus an eight-slot MLA group",
    );

    // Slot 9 is the record. It must be a real tensor (`wire_slot`), NOT the
    // borrowed host pointer an MHA group wires.
    assert_eq!(
        rig.rt
            .wire_slot_calls()
            .iter()
            .filter(|w| w.slot_idx == 9)
            .count(),
        1,
        "the device-resident record wires once as a tensor",
    );
    assert!(
        rig.rt
            .wire_scalar_slot_calls()
            .iter()
            .all(|c| c.slot_idx != 9),
        "a device-resident record must not be wired as a borrowed host scalar",
    );

    // Slot 10 is the eighth slot: a host int64[2] on the 6-value schema.
    let np_wires: Vec<_> = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .filter(|c| c.slot_idx == 10)
        .collect();
    assert_eq!(np_wires.len(), 1, "mla_num_partitions wires once");
    assert_eq!(np_wires[0].shape, vec![2]);
    assert_eq!(np_wires[0].dtype, Dtype::Int64);
    let np_addr = np_wires[0].ptr_addr;

    // Drive a step whose record carries a distinctive NumPartitions and a
    // distinctive decode-view triple.
    let mut batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
    batch.kv_inputs.per_group_dispatch_metadata = smallvec![smallvec![11_i64, 22, 33, 44, 55, 66]];
    pim.update(&mut rig.rt, &batch);

    assert_eq!(
        rig.rt.device_bytes_id(last_wired(&rig.rt, 9)),
        i64s(&[11, 22, 33, 44, 55, 66]),
        "the device record must be refreshed by an H2D copy each step; an \
         MHA group copies nothing here",
    );

    // `mla()` is [BatchSize, QMaxSeqLen, NumPartitions, ...], so element 0
    // takes the THIRD field and element 1 the decode view's fan-out; either
    // misread would still look plausible and launch wrong.
    // SAFETY: the address was wired from a `Box<[i64; 2]>` owned by `pim`,
    // which is still alive and holds it at a stable address by construction.
    let np = unsafe { std::slice::from_raw_parts(np_addr as *const i64, 2) };
    assert_eq!(
        np,
        &[33, 66],
        "the eighth slot mirrors the record's two views"
    );
}

/// An export narrowed to the pre-decode-view record keeps a one-value host
/// scalar: the wired shape must follow the bound schema, not the engine's.
#[test]
fn a_narrowed_mla_record_wires_a_one_value_host_scalar() {
    let cfg = config();
    let mut m = mla_model();
    m.kv_cache_configs[0].dispatch_metadata = m.kv_cache_configs[0]
        .dispatch_metadata
        .with_declared_len(3)
        .expect("the pre-decode-view width binds");
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    let np_wires: Vec<_> = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .filter(|c| c.slot_idx == 10)
        .collect();
    assert_eq!(np_wires.len(), 1, "mla_num_partitions wires once");
    assert_eq!(np_wires[0].shape, vec![1]);

    let mut batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
    batch.kv_inputs.per_group_dispatch_metadata = smallvec![smallvec![11_i64, 22, 33]];
    pim.update(&mut rig.rt, &batch);
    // SAFETY: the address was wired from a `Box<[i64; 1]>` owned by `pim`,
    // which is still alive and holds it at a stable address by construction.
    let np = unsafe { *(np_wires[0].ptr_addr as *const i64) };
    assert_eq!(np, 33, "the narrowed record still fills element 0");
}

/// A split step's element 1 is the decode view's own fan-out, which differs
/// from the whole batch's; a step that does not split keeps it zero.
#[test]
fn the_host_scalar_element_1_tracks_the_decode_view() {
    let cfg = Config {
        max_seq_len: 8192,
        ..config()
    };
    let m = mla_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let np_addr = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .find(|c| c.slot_idx == 10)
        .expect("the eighth slot is wired")
        .ptr_addr;
    let read = || {
        // SAFETY: the address was wired from a `Box<[i64; 2]>` owned by `pim`,
        // which is still alive and holds it at a stable address.
        unsafe { std::slice::from_raw_parts(np_addr as *const i64, 2) }.to_vec()
    };

    // One decode row over a long cache and one wide prefill row: the record
    // splits, and the decode view's fan-out exceeds the whole batch's.
    let rows = [Row::decode(1, 5000), Row::prefill(2, 2000, 300)];
    let batch = rig.batch(&rows);
    assert_eq!(
        batch.mixed_step_split_record(0)[0],
        1,
        "the decode row leads"
    );
    pim.update(&mut rig.rt, &batch);
    assert_eq!(
        read(),
        vec![1, 16],
        "element 0 keeps the whole batch's count, element 1 the decode view's"
    );

    // A decode-only step does not split: element 1 falls back to zero.
    let plain = rig.batch(&[Row::decode(3, 5000)]);
    pim.update(&mut rig.rt, &plain);
    assert_eq!(read()[1], 0, "a step that does not split stages zero");
}

// A device record without NumPartitions must not shift later input slots.
#[test]
fn a_device_record_without_fan_out_uses_no_partition_slot() {
    let cfg = config();
    let mut m = mla_model();
    m.name = "test/device-record".to_string();
    m.kv_cache_configs[0] = KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 4,
        head_dim: 32,
        dispatch_metadata: engine_core::DispatchMetadataSchema::device_batch_cache_length(),
        ..Default::default()
    };
    // Take the width from the schema, as the registry asserts it must be, so
    // a schema that wrongly claimed MLA's eighth slot fails here.
    m.input_slots.kv_group_width = m.kv_cache_configs[0].dispatch_metadata.kv_group_width();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    assert_eq!(
        rig.rt.create_input_map_calls().first().map(|c| c.num_slots),
        Some(10),
        "three head slots plus a seven-slot group; no eighth slot",
    );

    // Slot 9 is the record: one int64[2] device input, wired as a tensor.
    let stager = &pim.set.stager;
    let record = PimInput::DispatchRecord {
        group: 0,
        replica: 0,
    };
    assert_eq!(
        stager.destinations(record),
        vec![0],
        "one device record for one group on one device"
    );
    assert_eq!(stager.descriptor(record), (Dtype::Int64, vec![2]));
    let record_wires: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .filter(|w| w.slot_idx == 9)
        .collect();
    assert_eq!(record_wires.len(), 1, "the record wires once");
    let record_id = record_wires[0].tensor_id.expect("a tensor");
    let (record_root, record_at) = rig.rt.view_root_id(record_id);
    assert!(
        rig.rt
            .wire_scalar_slot_calls()
            .iter()
            .all(|c| c.slot_idx < 9),
        "neither the record nor a partition scalar may be wired as a host scalar",
    );

    for record in [[2_i64, 103], [2, 205]] {
        let mut batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
        batch.kv_inputs.per_group_dispatch_metadata = smallvec![smallvec![record[0], record[1]]];
        let copies_before = rig.rt.range_copy_calls().len();
        pim.update(&mut rig.rt, &batch);

        let record_copies: Vec<_> = rig
            .rt
            .range_copy_calls()
            .into_iter()
            .skip(copies_before)
            .filter(|c| {
                c.root_id == Some(record_root)
                    && c.root_offset <= record_at
                    && record_at + 16 <= c.root_offset + c.byte_len
            })
            .collect();
        assert_eq!(record_copies.len(), 1, "one H2D refresh per step");
        assert_eq!(
            rig.rt.device_bytes_id(record_id),
            i64s(&record),
            "the step's [batch_size, max_cache_valid_len]",
        );
    }
    assert!(
        rig.rt.wire_slot_calls().iter().all(|w| w.slot_idx < 10),
        "nothing may be wired past the seven-slot group",
    );
}

// ---- Pooled recurrent state (post-modular#98902) ---------------------------

/// The same fixture in the form MAX declares since modular#98902: four slots
/// per device from 11 -- conv pool, recurrent pool, then their two
/// `[num_layers, batch]` row-id tensors -- so the map is 15 slots.
fn row_id_model(num_layers: usize) -> ModelParams {
    let base = pooled_model(num_layers);
    ModelParams {
        input_slots: InputSlotMap {
            state_pool: Some(StatePoolSlots::pooled_from_devices(11, num_layers, 1)),
            ..base.input_slots
        },
        ..base
    }
}

// ---- M-RoPE position input (Qwen3.5-shaped) --------------------------------

/// The base fixture plus the M-RoPE extra input: base map claims slots
/// `[0, 10)` (tokens, `row_offsets`, `return_n_logits`, one KV group), so the
/// position tensor lands at slot 10 and the map is 11 slots.
fn mrope_model() -> ModelParams {
    use engine_core::{ExtraInputKind, ExtraInputSpec};
    let mut m = model();
    m.input_slots.extra_inputs = smallvec![ExtraInputSpec {
        name: "decoder_position_ids",
        kind: ExtraInputKind::DecoderPositionIds,
    }];
    m
}

/// `new` allocates one shared max-sized `[3, max_tokens]` int64 buffer for
/// the position input (like `tokens`, not per-device) and leaves the slot for
/// `update` — the shape varies per step.
#[test]
fn new_allocates_one_shared_decoder_position_buffer() {
    let cfg = config();
    let m = mrope_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    assert_eq!(
        rig.rt.create_input_map_calls().first().map(|c| c.num_slots),
        Some(11),
        "base 10 slots + the position tensor",
    );
    let stager = &pim.set.stager;
    assert_eq!(
        stager.destinations(PimInput::DecoderPositionIds),
        vec![0],
        "one shared buffer, not per-device"
    );
    // max_tokens = max_batch_size (4) * max_seq_len (64).
    assert_eq!(
        stager.descriptor(PimInput::DecoderPositionIds),
        (Dtype::Int64, vec![3, 256]),
    );
    assert!(
        rig.rt.wire_slot_calls().iter().all(|w| w.slot_idx != 10),
        "the per-step slot waits for update",
    );
}

/// A model without the extra input must not gain the buffer — the existing
/// models' allocation set is byte-identical.
#[test]
fn models_without_the_extra_gain_no_position_buffer() {
    let (rig, ..) = setup();
    assert!(
        !rig.rt
            .alloc_calls()
            .iter()
            .any(|c| c.name == "_pim_decoder_position_ids"),
    );
}

/// `update` re-slices the buffer to this step's `[3, n_tokens]`, H2D-copies
/// the batch's positions, and wires the extra slot — the tokens block's shape,
/// one slot later.
#[test]
fn update_wires_decoder_positions_like_tokens() {
    let cfg = config();
    let m = mrope_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    let mut batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
    batch.fill_decoder_position_ids();
    // Two decode rows at cached 3 and 5: [3, 2] row-major, all axes flat.
    assert_eq!(batch.decoder_position_ids, vec![3, 5, 3, 5, 3, 5]);
    pim.update(&mut rig.rt, &batch);

    let position_view = last_wired(&rig.rt, 10);
    let view = all_views(&rig.rt)
        .into_iter()
        .find(|v| v.view_id == position_view)
        .expect("per-step position view");
    assert_eq!(view.new_shape, vec![3, 2]);
    assert_eq!(view.dtype, Dtype::Int64);
    assert_eq!(
        rig.rt.device_bytes_id(view.view_id),
        i64s(&batch.decoder_position_ids),
        "positions must be H2D-copied each step",
    );
    let wires: Vec<_> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .filter(|w| w.slot_idx == 10)
        .collect();
    assert_eq!(wires.len(), 1, "extra slot wired once per update");
    assert_eq!(wires[0].tensor_id, Some(view.view_id));
}

/// An unfilled batch on an M-RoPE model is a loud failure, not a stale-view
/// forward: every producer of an executed batch must fill the field.
#[test]
#[should_panic(expected = "must fill decoder_position_ids")]
fn update_rejects_an_unfilled_position_batch() {
    let cfg = config();
    let m = mrope_model();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let batch = decode_batch(&mut rig, &[100, 200], &[3, 5], /*lut_width=*/ 1);
    assert!(batch.decoder_position_ids.is_empty());
    pim.update(&mut rig.rt, &batch);
}

// ---- Per-token positions (Inkling-shaped) -----------------------------------

/// `update` writes each row's cached length plus the token's index in the row
/// into the positioned `token_positions` slot, a uint32 `[n_tokens]` view.
#[test]
fn update_wires_each_rows_token_positions() {
    let cfg = config();
    let mut m = model();
    m.input_slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        token_positions: 2,
        return_n_logits: 3,
        kv_cache_group_start: SmallVec::from_slice(&[4]),
        ..InputSlotMap::default()
    };
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    // A fresh three-token prefill row, then a decode row with 5 cached.
    let batch = ragged_batch(&mut rig, &[10, 11, 12, 13], &[0, 5], &[0, 3, 4]);
    pim.update(&mut rig.rt, &batch);

    let view = all_views(&rig.rt)
        .into_iter()
        .find(|v| v.view_id == last_wired(&rig.rt, 2))
        .expect("per-step position view");
    assert_eq!(
        (view.dtype, view.new_shape.as_slice()),
        (Dtype::Uint32, [4].as_slice())
    );
    assert_eq!(rig.rt.device_bytes_id(view.view_id), u32s(&[0, 1, 2, 5]));
}

/// Two-device layout with indexer scratch before tokens and context in the tail.
fn indexer_two_devices() -> (Config, ModelParams) {
    use engine_core::{DispatchMetadataSchema, ExtraInputKind, ExtraInputSpec};

    let cfg = Config {
        device_ordinals: vec![0, 1],
        ..config()
    };
    let m = ModelParams {
        name: "test/indexer".to_string(),
        kv_cache_configs: smallvec![KVCacheConfig {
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
            kv_cache_group_start: SmallVec::from_slice(&[4]),
            extra_inputs: smallvec![ExtraInputSpec {
                name: "total_context_length",
                kind: ExtraInputKind::TotalContextLength,
            }],
            ..InputSlotMap::default()
        }
        .device_major(2)
        .expect("compact"),
        page_size: 16,
        indexer_scratch_geometry: Some(engine_core::IndexerScratchGeometry {
            index_heads: 4,
            block_size: 16,
        }),
        ..ModelParams::default()
    };
    (cfg, m)
}

/// A fake bridge whose MEF declares [`indexer_two_devices`]'s scratch for a
/// compiled batch of 8, twice the admission-capped `max_batch_size` of 4:
/// `[2 heads, 8 rows, 5 blocks]` f32 per device.
fn indexer_bridge() -> FakeBridge {
    let bridge = FakeBridge::new();
    bridge.set_input_size_bytes(0, 2 * 8 * 5 * 4);
    bridge.set_input_size_bytes(1, 2 * 8 * 5 * 4);
    bridge
}

// Scratch addresses stay stable; both devices share the updated host scalar.
#[test]
fn indexer_scratch_and_context_length_wire_per_device() {
    let (cfg, m) = indexer_two_devices();
    // Scratch 0..2, tokens 2, offsets 3, logits 4, KV 5..19, context 19..21.
    assert_eq!(m.input_slots.tokens, 2);
    let mut rig = Rig::of_on(&cfg, &m, POOL, indexer_bridge());
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    assert_eq!(
        rig.rt.create_input_map_calls().first().map(|c| c.num_slots),
        Some(21),
    );

    // 4 heads / 2 devices, the compiled batch of 8 rather than the
    // capped max_batch_size of 4, ceil((64 + 1) / 16).
    let scratch: Vec<_> = rig
        .rt
        .alloc_calls()
        .into_iter()
        .filter(|a| a.name.starts_with("_pim_indexer_score_scratch"))
        .collect();
    assert_eq!(scratch.len(), 2, "one scratch per device");
    for (d, a) in scratch.iter().enumerate() {
        assert_eq!(a.shape, vec![2, 8, 5]);
        assert_eq!(a.dtype, Dtype::Float32);
        assert_eq!(a.device_index, d);
        let wires: Vec<_> = rig
            .rt
            .wire_slot_calls()
            .into_iter()
            .filter(|w| w.slot_idx == d)
            .collect();
        assert_eq!(wires.len(), 1);
        assert_eq!(wires[0].tensor_id, Some(a.id));
    }

    let context_wires = |b: &FakeBridge| -> Vec<engine_core::test_util::WireScalarSlotCall> {
        b.wire_scalar_slot_calls()
            .into_iter()
            .filter(|c| c.slot_idx == 19 || c.slot_idx == 20)
            .collect()
    };
    let wired = context_wires(&rig.rt);
    assert_eq!(wired.len(), 2, "one context-length slot per device");
    for c in &wired {
        assert_eq!(c.shape, vec![1]);
        assert_eq!(c.dtype, Dtype::Uint32);
    }

    let scratch_wires_before = rig
        .rt
        .wire_slot_calls()
        .iter()
        .filter(|w| w.slot_idx < 2)
        .count();
    for (cached, want) in [([3u32, 5], 10u32), ([40, 7], 49)] {
        let batch = decode_batch(&mut rig, &[100, 200], &cached, 1);
        pim.update(&mut rig.rt, &batch);
        for c in &wired {
            // SAFETY: wired from a `Box<u32>` owned by `pim`, which is alive.
            let value = unsafe { *(c.ptr_addr as *const u32) };
            assert_eq!(value, want, "cached {cached:?} plus one fed token per row");
        }
    }
    assert_eq!(
        rig.rt
            .wire_slot_calls()
            .iter()
            .filter(|w| w.slot_idx < 2)
            .count(),
        scratch_wires_before,
        "update must never re-wire the scratch",
    );
    assert_eq!(
        context_wires(&rig.rt).len(),
        2,
        "the context length is refreshed in place"
    );
}

/// Without the MEF's declared scratch size there is no compiled batch to size
/// the scratch from; falling back to the admission-capped `max_batch_size`
/// would hand a bs8 graph a bs4 scratch, so startup fails instead.
#[test]
#[should_panic(expected = "cannot read the MEF's indexer score scratch size")]
fn indexer_scratch_without_a_declared_size_fails_at_startup() {
    let (cfg, m) = indexer_two_devices();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let _ = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
}

/// A `--max-length` that disagrees with the export changes the blocks per row,
/// so the declared size no longer divides into whole rows. That is a startup
/// error `Engine::initialize` reports, not a panic in `PersistentInputMap::new`.
#[test]
fn a_max_length_the_export_disagrees_with_is_an_error() {
    use crate::persistent_input_map::indexer_scratch_shape;

    let (cfg, m) = indexer_two_devices();
    let bridge = indexer_bridge();
    assert_eq!(
        indexer_scratch_shape(&cfg, &m, &bridge),
        Ok(Some([2, 8, 5]))
    );

    // 129 positions need 9 blocks per row: 72 B, and 320 B is not a whole
    // number of them.
    let longer = Config {
        max_seq_len: 128,
        ..cfg
    };
    let err = indexer_scratch_shape(&longer, &m, &bridge).expect_err("ragged rows");
    assert!(err.contains("disagrees with the export"), "{err}");
}

#[test]
fn indexer_scratch_sizes_must_agree_across_devices() {
    use crate::persistent_input_map::indexer_scratch_shape;

    let (cfg, model) = indexer_two_devices();
    let bridge = indexer_bridge();
    bridge.set_input_size_bytes(1, 2 * 2 * 5 * 4);
    let error = indexer_scratch_shape(&cfg, &model, &bridge)
        .expect_err("device 1 cannot hold the configured batch");
    assert!(error.contains("input 1"), "{error}");
}

// KV metadata can lead host accounting during overlap; size for device state.
#[test]
fn total_context_length_follows_the_device_cache_lengths() {
    let (cfg, m) = indexer_two_devices();
    let mut rig = Rig::of_on(&cfg, &m, POOL, indexer_bridge());
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let mut batch = decode_batch(&mut rig, &[100, 200], &[40, 7], 1);
    for s in &mut batch.sequences {
        s.cached_token_count -= 1;
    }
    pim.update(&mut rig.rt, &batch);
    for c in rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .filter(|c| c.slot_idx == 19 || c.slot_idx == 20)
    {
        // SAFETY: wired from a `Box<u32>` owned by `pim`, which is alive.
        let value = unsafe { *(c.ptr_addr as *const u32) };
        assert_eq!(value, 49, "40 + 7 cached on the device, one fed token each");
    }
}

// Replay writes independently to verify the planner's allocation bound.
#[test]
fn total_context_length_covers_every_draft() {
    let (cfg, m) = indexer_two_devices();
    let mut rig = Rig::of_on(&cfg, &m, POOL, indexer_bridge());
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    // Row 0 prefills 3 tokens after 8 cached; rows 1 and 2 decode.
    let cache_lengths = [8u32, 20, 33];
    let mut batch = decode_batch(&mut rig, &[1, 2, 3, 4, 5], &cache_lengths, 1);
    batch.row_offsets = smallvec![0, 3, 4, 5];
    batch.sequences[0].active_tokens = smallvec![1, 2, 3];
    batch.sequences[0].is_prefilling = true;
    replay_bounds(&mut batch, 7);
    batch.spec_draft_tokens = Some(smallvec![smallvec![], smallvec![9, 9], smallvec![]]);

    let mut replayed = 0usize;
    for (row, &cached) in cache_lengths.iter().enumerate() {
        let mut highest = cached as usize;
        let fed = (batch.row_offsets[row + 1] - batch.row_offsets[row]) as usize;
        for p in 0..fed {
            highest = highest.max(cached as usize + p);
        }
        if !batch.sequences[row].is_prefilling {
            // The decode token, then each draft.
            let drafts = batch.spec_draft_tokens.as_ref().unwrap()[row].len();
            highest = highest.max(cached as usize + drafts);
        }
        replayed += highest + 1;
    }
    assert_eq!(replayed, 11 + 23 + 34);

    pim.update(&mut rig.rt, &batch);
    for c in rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .filter(|c| c.slot_idx == 19 || c.slot_idx == 20)
    {
        // SAFETY: wired from a `Box<u32>` owned by `pim`, which is alive.
        let value = unsafe { *(c.ptr_addr as *const u32) };
        assert_eq!(value as usize, replayed);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn dp2_slices_metadata_and_contexts_per_attention_replica() {
    let cfg = Config {
        device_ordinals: (0..8).collect(),
        max_batch_size: 4,
        max_seq_len: 64,
        ..config()
    };
    let mut m = model();
    m.data_parallel = 2;
    m.input_slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        data_parallel_splits: 3,
        host_row_offsets: 4,
        kv_cache_group_start: smallvec![5],
        extra_inputs: smallvec![ExtraInputSpec {
            name: "context",
            kind: ExtraInputKind::TotalContextLength
        }],
        ..InputSlotMap::default()
    }
    .device_major(8)
    .unwrap();
    let slots = m.input_slots.clone();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let mut batch = decode_batch(&mut rig, &[10, 20, 21, 22, 30, 31], &[4, 8, 12], 1);
    batch.row_offsets = smallvec![0, 1, 4, 6];
    batch.sequences[1].active_tokens = smallvec![20, 21, 22];
    batch.sequences[1].is_prefilling = true;
    batch.sequences[2].active_tokens = smallvec![30, 31];
    batch.sequences[2].is_prefilling = true;
    batch.data_parallel_splits = smallvec![0, 1, 3];
    pim.update(&mut rig.rt, &batch);
    let scalar = |b: &FakeBridge, slot| {
        b.wire_scalar_slot_calls()
            .into_iter()
            .rev()
            .find(|c| c.slot_idx == slot)
            .unwrap()
    };
    let split = scalar(&rig.rt, slots.data_parallel_splits);
    assert_eq!(split.shape, [3]);
    // SAFETY: the input map still owns the three-element split buffer.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(split.ptr_addr as *const i64, 3) },
        &[0, 1, 3]
    );
    let context_base = slots.extra_input_slot(0, 8);
    for d in 0..8 {
        let context = scalar(&rig.rt, context_base + d);
        // SAFETY: the per-replica scalar buffer remains owned by pim.
        assert_eq!(
            unsafe { (context.ptr_addr as *const u32).read() },
            if d < 4 { 5 } else { 25 }
        );
        let wired = rig
            .rt
            .wire_slot_calls()
            .into_iter()
            .rev()
            .find(|w| w.slot_idx == slots.cache_lengths(0, d))
            .unwrap();
        let range = if d < 4 { 0..1 } else { 1..3 };
        assert_eq!(
            rig.rt.device_bytes_id(wired.tensor_id.unwrap()),
            u32s(&batch.kv_inputs.class0().cache_lengths[range.clone()])
        );
        assert_eq!(
            placed(&rig.rt, wired.tensor_id.unwrap()).0.device_index,
            d,
            "each device reads its own copy of its replica's lengths",
        );
        let view = all_views(&rig.rt)
            .into_iter()
            .find(|v| Some(v.view_id) == wired.tensor_id)
            .unwrap();
        assert_eq!(view.new_shape, [i64::try_from(range.len()).unwrap()]);
        let prompt = scalar(&rig.rt, slots.max_prompt_length(0, d));
        let cache = scalar(&rig.rt, slots.max_cache_length(0, d));
        // SAFETY: each scalar borrows a boxed replica bound owned by pim.
        assert_eq!(
            unsafe { (prompt.ptr_addr as *const u32).read() },
            if d < 4 { 1 } else { 3 }
        );
        // SAFETY: pim owns this replica's cache bound for the whole test.
        assert_eq!(
            unsafe { (cache.ptr_addr as *const u32).read() },
            if d < 4 { 5 } else { 14 }
        );
        let dispatch = scalar(&rig.rt, slots.dispatch_metadata(0, d));
        // SAFETY: each host record has schema length four and pim owns it.
        assert_eq!(
            unsafe { (dispatch.ptr_addr as *const i64).read() },
            if d < 4 { 1 } else { 2 }
        );
        // SAFETY: this host record has all four split-K fields, owned by pim.
        assert_eq!(
            unsafe { (dispatch.ptr_addr as *const i64).add(2).read() },
            1
        );
    }
    let prompt_before = scalar(&rig.rt, slots.max_prompt_length(0, 0));
    let cache_before = scalar(&rig.rt, slots.max_cache_length(0, 0));
    batch.data_parallel_splits = smallvec![0, 0, 3];
    pim.update(&mut rig.rt, &batch);
    let context = scalar(&rig.rt, context_base);
    // SAFETY: pim still owns this scalar, refreshed in place for an empty replica.
    assert_eq!(unsafe { (context.ptr_addr as *const u32).read() }, 0);
    let prompt_after = scalar(&rig.rt, slots.max_prompt_length(0, 0));
    let cache_after = scalar(&rig.rt, slots.max_cache_length(0, 0));
    assert_eq!(prompt_before.ptr_addr, prompt_after.ptr_addr);
    assert_eq!(cache_before.ptr_addr, cache_after.ptr_addr);
    // SAFETY: both scalars remain owned by pim, and the empty replica resets them.
    assert_eq!(unsafe { (prompt_after.ptr_addr as *const u32).read() }, 0);
    // SAFETY: pim owns the cache scalar and remains live.
    assert_eq!(unsafe { (cache_after.ptr_addr as *const u32).read() }, 0);
}

/// GLM-5.3's DP8 graph takes one positioned host context length per replica
/// (`DecoderInputs.batch_context_lengths`, after the KV tree): each slot holds
/// its own replica's page-aligned sum, refreshed in place, and the host row
/// offsets arrive as uint32 for the graph to cast.
#[test]
fn dp8_batch_context_lengths_are_per_replica() {
    let cfg = Config {
        device_ordinals: (0..8).collect(),
        max_batch_size: 4,
        max_seq_len: 64,
        ..config()
    };
    let mut m = model();
    m.data_parallel = 8;
    m.input_slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        host_row_offsets: 2,
        return_n_logits: 3,
        data_parallel_splits: 4,
        kv_cache_group_start: smallvec![5],
        batch_context_length: 12,
        field_cardinality: FieldCardinality {
            batch_context_length: Cardinality::PerDevice,
            ..FieldCardinality::default()
        },
        ..InputSlotMap::default()
    }
    .device_major(8)
    .unwrap();
    let slots = m.input_slots.clone();
    assert_eq!((slots.host_row_offsets, slots.data_parallel_splits), (2, 4));
    assert_eq!(slots.batch_context_length, 5 + 8 * slots.group_width(0));
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let mut batch = decode_batch(&mut rig, &[10, 20, 21, 22, 30, 31], &[4, 8, 12], 1);
    batch.row_offsets = smallvec![0, 1, 4, 6];
    batch.sequences[1].active_tokens = smallvec![20, 21, 22];
    batch.sequences[1].is_prefilling = true;
    batch.sequences[2].active_tokens = smallvec![30, 31];
    batch.sequences[2].is_prefilling = true;
    batch.data_parallel_splits = smallvec![0, 1, 1, 1, 1, 1, 1, 1, 3];
    pim.update(&mut rig.rt, &batch);
    let scalar = |b: &FakeBridge, slot| {
        b.wire_scalar_slot_calls()
            .into_iter()
            .rev()
            .find(|c| c.slot_idx == slot)
            .unwrap()
    };
    let contexts: Vec<_> = (0..8)
        .map(|d| scalar(&rig.rt, slots.batch_context_length + d))
        .collect();
    let read = |d: usize| {
        assert_eq!(contexts[d].dtype, Dtype::Int32);
        // SAFETY: each scalar borrows a boxed replica sum owned by pim.
        unsafe { (contexts[d].ptr_addr as *const i32).read() }
    };
    // Contexts 5, 11 and 14 each round up to one 16-token page.
    assert_eq!(
        (0..8).map(read).collect::<Vec<_>>(),
        [16, 0, 0, 0, 0, 0, 0, 32]
    );
    let host = scalar(&rig.rt, slots.host_row_offsets);
    assert_eq!(
        (host.dtype, host.shape.as_slice()),
        (Dtype::Uint32, &[4][..])
    );
    // SAFETY: the host replica's buffer is owned by pim until the next rewire.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(host.ptr_addr as *const u32, 4) },
        &[0, 1, 4, 6]
    );

    batch.data_parallel_splits = smallvec![0, 0, 0, 1, 1, 1, 1, 1, 3];
    pim.update(&mut rig.rt, &batch);
    assert_eq!(
        (0..8).map(read).collect::<Vec<_>>(),
        [0, 0, 16, 0, 0, 0, 0, 32]
    );
    for (d, context) in contexts.iter().enumerate() {
        assert_eq!(
            scalar(&rig.rt, slots.batch_context_length + d).ptr_addr,
            context.ptr_addr,
            "wired once, refreshed in place"
        );
    }
}

/// A replica's split-K count follows its group's partition policy: on
/// `Ladder512` a 128-key window holds it at one partition and an unwindowed
/// group snaps down to the ladder, where a `Legacy` group keeps the next power
/// of two whatever its window.
#[test]
fn dp2_replica_partitions_follow_the_groups_policy() {
    for (policy, window, expected) in [
        (PartitionPolicy::Ladder512, Some(128), 1),
        (PartitionPolicy::Ladder512, None, 6),
        (PartitionPolicy::Legacy, Some(128), 8),
    ] {
        let cfg = Config {
            device_ordinals: (0..8).collect(),
            max_seq_len: 8192,
            ..config()
        };
        let mut m = model();
        m.data_parallel = 2;
        m.kv_cache_configs[0].storage =
            KvStorage::paged(window).with_caching(m.kv_cache_configs[0].caching());
        m.kv_cache_configs[0].dispatch_metadata.partition_policy = policy;
        m.input_slots = InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            data_parallel_splits: 3,
            host_row_offsets: 4,
            kv_cache_group_start: smallvec![5],
            ..InputSlotMap::default()
        }
        .device_major(8)
        .unwrap();
        let slots = m.input_slots.clone();
        let mut rig = Rig::of(&cfg, &m, POOL);
        let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
        // Each replica's rows see 3,501 keys on one KV head per device.
        let mut batch = decode_batch(&mut rig, &[10, 20, 30], &[3500, 3500, 3500], 1);
        batch.data_parallel_splits = smallvec![0, 1, 3];
        pim.update(&mut rig.rt, &batch);
        for d in 0..8 {
            let dispatch = rig
                .rt
                .wire_scalar_slot_calls()
                .into_iter()
                .rev()
                .find(|c| c.slot_idx == slots.dispatch_metadata(0, d))
                .unwrap();
            // SAFETY: this host record has all four split-K fields, owned by pim.
            let np = unsafe { (dispatch.ptr_addr as *const i64).add(2).read() };
            assert_eq!(np, expected, "{policy:?} window {window:?} device {d}");
        }
    }
}

/// Under DP each replica's host scalar buffer mirrors its own dispatch
/// record: element 0 the replica's whole-batch fan-out, element 1 its
/// decode view's.
#[test]
fn dp2_host_scalar_is_per_replica() {
    let cfg = Config {
        device_ordinals: (0..8).collect(),
        max_seq_len: 8192,
        ..config()
    };
    let mut m = mla_model();
    m.data_parallel = 2;
    m.input_slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        data_parallel_splits: 3,
        host_row_offsets: 4,
        kv_cache_group_start: smallvec![5],
        kv_group_width: InputSlotMap::MLA_KV_GROUP_WIDTH,
        ..InputSlotMap::default()
    }
    .device_major(8)
    .unwrap();
    let slots = m.input_slots.clone();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    // Replica 0 splits (a decode row over a long cache plus a wide prefill
    // row); replica 1 runs one decode row and does not split.
    let batch = rig.batch_dp(&[
        &[Row::decode(1, 5000), Row::prefill(2, 2000, 300)],
        &[Row::decode(3, 5000).on(1)],
    ]);
    pim.update(&mut rig.rt, &batch);
    for d in 0..8 {
        let scalar = rig
            .rt
            .wire_scalar_slot_calls()
            .into_iter()
            .rev()
            .find(|c| c.slot_idx == slots.mla_num_partitions(0, d).expect("declared"))
            .unwrap();
        assert_eq!(scalar.shape, [2], "device {d}");
        // SAFETY: the wired buffer is a boxed slice owned by the live map.
        let np = unsafe { std::slice::from_raw_parts(scalar.ptr_addr as *const i64, 2) }.to_vec();
        let wired = rig
            .rt
            .wire_slot_calls()
            .into_iter()
            .rev()
            .find(|w| w.slot_idx == slots.dispatch_metadata(0, d))
            .expect("the device record is wired");
        let record: Vec<i64> = rig
            .rt
            .device_bytes_id(wired.tensor_id.expect("a device record"))
            .chunks(8)
            .map(|w| i64::from_ne_bytes(w.try_into().expect("an i64 record word")))
            .collect();
        // Values 3-5 are the decode view's rows, max width and fan-out.
        let decode = if d < 4 { [1, 1, 16] } else { [0, 0, 0] };
        assert_eq!(record[3..6], decode, "device {d}");
        assert_eq!(np, [record[2], record[5]], "device {d}");
    }
}

/// A replica's decode view fans out on the MLA curve, not the MHA one.
#[test]
fn dp2_decode_view_fans_out_on_the_mla_curve() {
    let cfg = Config {
        device_ordinals: (0..8).collect(),
        max_seq_len: 8192,
        ..config()
    };
    let mut m = mla_model();
    m.data_parallel = 2;
    m.input_slots = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        data_parallel_splits: 3,
        host_row_offsets: 4,
        kv_cache_group_start: smallvec![5],
        kv_group_width: InputSlotMap::MLA_KV_GROUP_WIDTH,
        ..InputSlotMap::default()
    }
    .device_major(8)
    .unwrap();
    let slots = m.input_slots.clone();
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    // Each replica splits a decode row from a wide prefill row, so each
    // decode view is its own decode row over a curve-disagreeing cache.
    let batch = rig.batch_dp(&[
        &[Row::decode(1, 5000), Row::prefill(2, 2000, 300)],
        &[Row::decode(3, 1000).on(1), Row::prefill(4, 2000, 300).on(1)],
    ]);
    pim.update(&mut rig.rt, &batch);
    let kv = &m.kv_cache_configs[0];
    let sm_count = FakeBridge::SM_COUNT;
    let dp = batch.data_parallel_splits.len() - 1;
    let n_devices_per_replica = cfg.device_ordinals.len() / dp;
    let replica = dp - 1;
    let rows = batch.data_parallel_splits[replica]..batch.data_parallel_splits[replica + 1];
    let contexts: Vec<_> = batch
        .row_contexts()
        .skip(rows.start)
        .take(rows.len())
        .collect();
    let view = engine_core::mixed_step_split::decode_view_rows(
        &batch.mixed_step_split_record(replica),
        rows.len(),
    )
    .expect("the replica splits");
    let decode: Vec<_> = contexts[view].to_vec();
    let mla = engine_kv::dispatch::num_partitions_for(
        kv,
        n_devices_per_replica,
        sm_count,
        decode.len(),
        u32::try_from(decode.iter().map(|v| v.0).max().unwrap_or(0)).expect("fits u32"),
        u32::try_from(decode.iter().map(|v| v.1).max().unwrap_or(0)).expect("fits u32"),
    );
    // The MHA curve on the same decode view, which the arm must not use.
    let mha = engine_kv::dispatch::replica_num_partitions(
        kv.dispatch_metadata.partition_policy,
        kv.sliding_window(),
        decode.len(),
        decode.iter().map(|v| v.0).max().unwrap_or(0),
        kv.kv_heads_per_device(n_devices_per_replica),
        sm_count,
    );
    assert_ne!(
        mla, mha,
        "the two curves must disagree at this cache length"
    );
    // The whole-batch field follows the NumPartitions arm's own rule.
    let whole = engine_kv::dispatch::replica_num_partitions(
        kv.dispatch_metadata.partition_policy,
        kv.sliding_window(),
        rows.len(),
        contexts.iter().map(|v| v.0).max().unwrap_or(0),
        kv.kv_heads_per_device(n_devices_per_replica),
        sm_count,
    );
    for d in n_devices_per_replica..cfg.device_ordinals.len() {
        let wired = rig
            .rt
            .wire_slot_calls()
            .into_iter()
            .rev()
            .find(|w| w.slot_idx == slots.dispatch_metadata(0, d))
            .expect("the device record is wired");
        let record: Vec<i64> = rig
            .rt
            .device_bytes_id(wired.tensor_id.expect("a device record"))
            .chunks(8)
            .map(|w| i64::from_ne_bytes(w.try_into().expect("an i64 record word")))
            .collect();
        assert_eq!(
            record[2],
            i64::try_from(whole).expect("fits i64"),
            "device {d}"
        );
        assert_eq!(
            record[5],
            i64::try_from(mla).expect("fits i64"),
            "device {d}"
        );
    }
}

#[test]
fn dp2_captured_decode_pins_indexer_host_bound_and_keeps_live_row_lengths() {
    let (mut cfg, mut m) = indexer_two_devices();
    cfg.device_ordinals = (0..8).collect();
    cfg.enable_graph_capture = true;
    m.data_parallel = 2;
    m.kv_cache_configs[0].dispatch_metadata = engine_core::DispatchMetadataSchema::split_k();
    m.input_slots = InputSlotMap {
        indexer_score_scratch: 0,
        tokens: 1,
        row_offsets: 2,
        return_n_logits: 3,
        data_parallel_splits: 4,
        host_row_offsets: 5,
        kv_cache_group_start: smallvec![6],
        ..InputSlotMap::default()
    }
    .device_major(8)
    .unwrap();
    let bridge = FakeBridge::new();
    for device in 0..8 {
        bridge.set_input_size_bytes(device, 2 * 5 * 4);
    }
    let mut rig = Rig::of_on(&cfg, &m, POOL, bridge);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let mut batch = decode_batch(&mut rig, &[10, 20], &[4, 12], 1);
    batch.data_parallel_splits = smallvec![0, 1, 2];
    let scalar = |b: &FakeBridge, slot| {
        b.wire_scalar_slot_calls()
            .into_iter()
            .rev()
            .find(|c| c.slot_idx == slot)
            .unwrap()
    };
    pim.update(&mut rig.rt, &batch);
    for device in 0..8 {
        let bound = scalar(&rig.rt, m.input_slots.max_cache_length(0, device));
        // SAFETY: this scalar borrows the input map's owned replica bound.
        assert_eq!(unsafe { (bound.ptr_addr as *const u32).read() }, 64);
        let dispatch = scalar(&rig.rt, m.input_slots.dispatch_metadata(0, device));
        // SAFETY: the split-K host record has four i64 fields owned by pim.
        assert_eq!(
            unsafe { (dispatch.ptr_addr as *const i64).add(3).read() },
            if device < 4 { 8 } else { 16 }
        );
    }
    assert_eq!(
        batch.kv_inputs.classes[0].cache_lengths.as_slice(),
        &[4, 12]
    );
    for (lengths, bounds) in [([7, 15], [8, 16]), ([8, 16], [16, 32])] {
        batch.kv_inputs.classes[0].cache_lengths = SmallVec::from_slice(&lengths);
        pim.update(&mut rig.rt, &batch);
        for device in 0..8 {
            let dispatch = scalar(&rig.rt, m.input_slots.dispatch_metadata(0, device));
            // SAFETY: the host record remains owned by pim across updates.
            assert_eq!(
                unsafe { (dispatch.ptr_addr as *const i64).add(3).read() },
                bounds[device / 4]
            );
        }
        assert_eq!(
            batch.kv_inputs.classes[0].cache_lengths.as_slice(),
            &lengths
        );
    }
    batch.kv_inputs.classes[0].cache_lengths = smallvec![4, 12];
    batch.data_parallel_splits = smallvec![0, 0, 2];
    pim.update(&mut rig.rt, &batch);
    for device in 0..8 {
        let bound = scalar(&rig.rt, m.input_slots.max_cache_length(0, device));
        // SAFETY: the map and its stable bounds remain live.
        assert_eq!(
            unsafe { (bound.ptr_addr as *const u32).read() },
            if device < 4 { 0 } else { 64 }
        );
    }
    let dispatch = scalar(&rig.rt, m.input_slots.dispatch_metadata(0, 0));
    // SAFETY: the empty replica's host record is owned by pim.
    assert_eq!(
        unsafe { (dispatch.ptr_addr as *const i64).add(3).read() },
        0
    );
    batch.sequences[0].is_prefilling = true;
    pim.update(&mut rig.rt, &batch);
    let bound = scalar(&rig.rt, m.input_slots.max_cache_length(0, 4));
    // SAFETY: the scalar remains owned by pim, and prefill uses the live bound.
    assert_eq!(unsafe { (bound.ptr_addr as *const u32).read() }, 13);
}

// ---- Pooled recurrent state, over the unified leaves -----------------------

/// The sentinel id a fake handle carries.
fn id_of(t: &TensorHandle) -> u32 {
    (t.as_ptr() as usize >> 3) as u32
}

fn pooled_cfg() -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: 256,
        ..Config::default()
    }
}

fn in_pool_range(slots: StatePoolSlots) -> impl Fn(&usize) -> bool {
    move |&x| x >= slots.start() && x < slots.end()
}

/// The pooled form wires the conv and recurrent pools once, each at its own
/// leaf view, and leaves the per-step row-id tensors to `update`.
#[test]
fn pooled_state_wires_two_buffers_and_leaves_the_row_ids_to_update() {
    let cfg = pooled_cfg();
    let m = row_id_model(6);
    let mut rig = Rig::of(&cfg, &m, POOL);
    let _pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);

    assert_eq!(
        rig.rt.create_input_map_calls().first().map(|c| c.num_slots),
        Some(15),
        "11 base slots plus the pooled run's four",
    );
    let slots = m.input_slots.state_pool.expect("declared");
    let wired: std::collections::BTreeMap<usize, Option<u32>> = rig
        .rt
        .wire_slot_calls()
        .iter()
        .filter(|w| in_pool_range(slots)(&w.slot_idx))
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    let want: std::collections::BTreeMap<usize, Option<u32>> = [
        (
            slots.conv_pool_on(0),
            Some(id_of(rig.kv.pool(RowLeaf::Conv, 0).unwrap())),
        ),
        (
            slots.state_pool_on(0),
            Some(id_of(rig.kv.pool(RowLeaf::State, 0).unwrap())),
        ),
    ]
    .into();
    assert_eq!(wired, want, "only the two pools wire at construction");
    // One view per leaf, not one per layer: the pool is addressed by row id.
    let binding = rig.kv.row_binding(RowLeaf::Conv).expect("conv leaf");
    assert_eq!(binding.page_stride, -1);
}

/// `update` stages the manager's row-id table of each pooled leaf as its own
/// `[num_layers, batch]` tensor and wires it at that leaf's row slot.
#[test]
fn update_publishes_row_ids_to_both_leaves() {
    const LAYERS: usize = 6;
    let cfg = pooled_cfg();
    let m = row_id_model(LAYERS);
    let mut rig = Rig::of(&cfg, &m, POOL);
    let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
    let slots = m.input_slots.state_pool.expect("declared");
    let wires_before = rig.rt.wire_slot_calls().len();

    let batch = decode_batch(&mut rig, &[100, 200], &[3, 5], 1);
    pim.update(&mut rig.rt, &batch);

    let row_wires: std::collections::BTreeSet<usize> = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .skip(wires_before)
        .map(|w| w.slot_idx)
        .filter(|&x| x == slots.conv_rows_on(0) || x == slots.state_rows_on(0))
        .collect();
    assert_eq!(
        row_wires,
        [slots.conv_rows_on(0), slots.state_rows_on(0)].into(),
        "the conv and recurrent row-id slots both take a staged tensor",
    );
    let step = batch.kv_step(0).expect("a step");
    for (leaf, slot) in [
        (RowLeaf::Conv, slots.conv_rows_on(0)),
        (RowLeaf::State, slots.state_rows_on(0)),
    ] {
        let table = rig.kv.rows(step, leaf).expect("a row table");
        assert_eq!(
            rig.rt.device_bytes_id(last_wired(&rig.rt, slot)),
            u32s(&table.rows),
            "the row ids are staged H2D before the wire",
        );
    }
    // `[num_layers, batch]`: one row per layer, one column per sequence. A flat
    // `[batch * num_layers]` view would wire silently and index wrongly.
    let view = all_views(&rig.rt)
        .into_iter()
        .rev()
        .find(|c| c.new_shape == vec![LAYERS as i64, 2])
        .expect("a [num_layers, batch] row-id view is created");
    assert_eq!(view.dtype, Dtype::Uint32);
}

/// Every device's row tensors wire to its own slots: one staged copy per device
/// and leaf, never one shared across devices.
#[test]
fn update_refreshes_row_ids_per_device_on_a_pooled_batch() {
    for n_devices in [1usize, 2] {
        let cfg = Config {
            device_ordinals: (0..n_devices).collect(),
            ..pooled_cfg()
        };
        let base = row_id_model(6);
        let m = ModelParams {
            input_slots: base
                .input_slots
                .device_major(n_devices)
                .expect("the pooled template expands"),
            ..base
        };
        let mut rig = Rig::of(&cfg, &m, POOL);
        let mut pim = PersistentInputMap::new(&cfg, &m, &mut rig.rt, &rig.kv, None);
        let pool_slots = m.input_slots.state_pool.expect("declared");
        let wires_before = rig.rt.wire_slot_calls().len();

        let batch = decode_batch(&mut rig, &[100, 200], &[3, 5], 1);
        pim.update(&mut rig.rt, &batch);

        let row_wires: std::collections::BTreeSet<usize> = rig
            .rt
            .wire_slot_calls()
            .into_iter()
            .skip(wires_before)
            .map(|w| w.slot_idx)
            .filter(|s| {
                (0..n_devices)
                    .any(|d| pool_slots.conv_rows_on(d) == *s || pool_slots.state_rows_on(d) == *s)
            })
            .collect();
        let expected: std::collections::BTreeSet<usize> = (0..n_devices)
            .flat_map(|d| [pool_slots.conv_rows_on(d), pool_slots.state_rows_on(d)])
            .collect();
        assert_eq!(row_wires, expected, "n_devices={n_devices}");
        let step = batch.kv_step(0).expect("a step");
        for d in 0..n_devices {
            for (leaf, slot) in [
                (RowLeaf::Conv, pool_slots.conv_rows_on(d)),
                (RowLeaf::State, pool_slots.state_rows_on(d)),
            ] {
                let view = last_wired(&rig.rt, slot);
                assert_eq!(
                    placed(&rig.rt, view).0.device_index,
                    d,
                    "n_devices={n_devices}: device {d} reads its own {leaf:?} copy",
                );
                let table = rig.kv.rows(step, leaf).expect("a row table");
                assert_eq!(
                    rig.rt.device_bytes_id(view),
                    u32s(&table.rows),
                    "n_devices={n_devices}: device {d}'s {leaf:?} rows",
                );
            }
        }
    }
}
