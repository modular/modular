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
//! The block adapter (Laguna S-2.1's `DFlash` groups) over a real unified KV
//! cache: three KV groups (the target's SWA and full layers, then the drafter's
//! context group), each its own paged leaf with its own lookup table. Ported
//! from the legacy suite that drove a hand-built per-group page table.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::{any::Any, collections::BTreeMap, ffi::c_void};

use engine_core::{
    Config, SpecBitmaskRows,
    mixed_step_split::{MIXED_STEP_SPLIT_SIZE, MixedStepSplitInputs},
    ready_batch::ReadyBatch,
    test_util::{FakeBridge, FakeTensorMeta, UploadToGpuCall},
};
use smallvec::smallvec;

use super::*;
use crate::unified_test_rig::{Rig, Row, htod_copies, recorded_htod_copies};

const LAGUNA: &str = engine_core::test_models::WINDOWED_FULL_HYBRID;
const VOCAB: usize = 152_576;
const SAMPLEABLE: usize = 151_675;
const BLOCK: usize = 8;
const GROUPS: usize = 3;

/// `entry`'s model with the drafter's group, as a spec boot builds it. Every
/// entry here serves Laguna S-2.1's groups.
fn spec_model(entry: &str) -> ModelParams {
    ModelParams {
        name: entry.to_owned(),
        ..engine_core::test_models::windowed_full_hybrid_with_block_drafter()
    }
}

/// `entry`'s graph over `devices` as a spec boot builds it; an entry that
/// declares the EP tail runs its experts expert-parallel.
fn spec_shape(entry: &str, devices: usize) -> BlockGraphShape {
    let m = spec_model(entry);
    BlockGraphShape::of(
        &LAGUNA_BLOCK_SPEC,
        devices,
        m.declares(engine_batch::Field::AtomicCounters),
        &m,
    )
}

/// The adapter a spec boot wires for `entry` over `devices`, for up to
/// `rows` rows.
fn adapter_of(rig: &Rig, shape: BlockGraphShape, rows: usize) -> BlockSpecStepExecutor {
    let mut ex = BlockSpecStepExecutor::new_unavailable();
    ex.set_handles(
        CompiledModelHandle::test_sentinel(1),
        ModelHandle::test_sentinel(2),
        VOCAB,
        SAMPLEABLE,
        4096,
        shape.n_devices,
    );
    ex.configure(
        BLOCK,
        shape.kv_heads[GROUPS - 1],
        294_387_728,
        shape,
        rows,
        None,
    );
    assert!(ex.set_unified_kv(rig.kv.clone()));
    ex
}

/// [`adapter_of`] over `entry`'s own boot shape.
fn spec_adapter(rig: &Rig, entry: &str, devices: usize, rows: usize) -> BlockSpecStepExecutor {
    adapter_of(rig, spec_shape(entry, devices), rows)
}

/// The run [`tp_rig`] serves: `entry`'s target at TP over `devices`, with the
/// drafter's group.
fn tp_run(entry: &str, devices: usize) -> (Config, ModelParams) {
    let cfg = Config {
        max_batch_size: 4,
        max_seq_len: 1024,
        device_ordinals: (0..devices).collect(),
        ..Config::default()
    };
    (cfg, spec_model(entry))
}

fn tp_rig(entry: &str, devices: usize) -> Rig {
    let (cfg, m) = tp_run(entry, devices);
    Rig::of(&cfg, &m, 8 << 30)
}

/// Laguna S-2.1's groups at TP2. The entry serves one device; two shard its
/// groups so every per-device path runs twice.
fn tp2_rig() -> Rig {
    tp_rig(LAGUNA, 2)
}

fn wired_adapter(rig: &Rig) -> BlockSpecStepExecutor {
    adapter_of(rig, super::tests::block_shape(2, GROUPS), 4)
}

/// Two rows of `rows` tokens each, cached to `cached` (ids 1 and 2).
fn batch_at(rig: &mut Rig, rows: usize, prefilling: bool, cached: [usize; 2]) -> ReadyBatch {
    let spec: Vec<Row> = cached
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            if prefilling {
                Row::prefill(i as u64 + 1, c, rows)
            } else {
                Row::decode(i as u64 + 1, c).queries(rows)
            }
        })
        .collect();
    let mut b = rig.batch(&spec);
    let base = 0;
    b.tokens.clear();
    for (i, s) in b.sequences.iter_mut().enumerate() {
        let tokens: Vec<i64> = (0..rows).map(|t| base + (100 * i + t) as i64).collect();
        s.active_tokens = tokens.iter().copied().collect();
        b.tokens.extend(tokens);
    }
    b
}

fn id_of(t: &TensorHandle) -> u32 {
    (t.as_ptr() as usize >> 3) as u32
}

fn drafts(k: usize, base: i64) -> SmallVec<[SmallVec<[i64; 4]>; 32]> {
    (0..2)
        .map(|r| (0..k).map(|t| base + (10 * r + t) as i64).collect())
        .collect()
}

/// Every slot a built map wired, and each scalar slot's values, read from the
/// host buffer it borrows while the map is alive.
struct Wiring {
    tensors: BTreeMap<usize, Option<u32>>,
    scalars: BTreeMap<usize, (Vec<i64>, Dtype, Vec<i64>)>,
}

fn wiring(bridge: &FakeBridge) -> Wiring {
    let mut tensors = BTreeMap::new();
    for w in bridge.wire_slot_calls() {
        assert!(
            tensors.insert(w.slot_idx, w.tensor_id).is_none(),
            "slot {} wired twice",
            w.slot_idx
        );
    }
    let mut scalars = BTreeMap::new();
    for c in bridge.wire_scalar_slot_calls() {
        let n = usize::try_from(c.shape.iter().product::<i64>()).unwrap();
        // SAFETY: the map that borrows these buffers is still alive, and each
        // holds its declared element count.
        let values: Vec<i64> = unsafe {
            match c.dtype {
                Dtype::Int64 => {
                    std::slice::from_raw_parts(c.ptr_addr as *const i64, n.max(1)).to_vec()
                }
                Dtype::Uint32 => std::slice::from_raw_parts(c.ptr_addr as *const u32, n.max(1))
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect(),
                Dtype::Int32 => std::slice::from_raw_parts(c.ptr_addr as *const i32, n.max(1))
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect(),
                Dtype::Uint64 => std::slice::from_raw_parts(c.ptr_addr as *const u64, n.max(1))
                    .iter()
                    .map(|&v| v as i64)
                    .collect(),
                Dtype::Float32 => std::slice::from_raw_parts(c.ptr_addr as *const f32, n.max(1))
                    .iter()
                    .map(|&v| i64::from(v.to_bits()))
                    .collect(),
                _ => Vec::new(),
            }
        };
        assert!(
            scalars
                .insert(c.slot_idx, (c.shape.clone(), c.dtype, values))
                .is_none(),
            "slot {} wired twice",
            c.slot_idx
        );
        assert!(
            !tensors.contains_key(&c.slot_idx),
            "slot {} wired as a tensor and a scalar",
            c.slot_idx
        );
    }
    Wiring { tensors, scalars }
}

fn build(rig: &mut Rig, ex: &mut BlockSpecStepExecutor, b: &ReadyBatch, k: usize) -> BlockInputMap {
    let drafts = drafts(k, 0);
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(b);
    ex.completion_flag = Some(0x1000);
    ex.signal_buffers = smallvec![
        TensorHandle::test_sentinel(8_000),
        TensorHandle::test_sentinel(8_001)
    ];
    ex.ensure_runtime_state(&mut rig.rt);
    let inputs = BlockStepInputs {
        batch_size: 2,
        draft_width: k,
        logits_slots: block_logits_slots(k),
        draft_tokens: &drafts,
        sampling: &sampling,
        reach_margin: 0,
        padded_replicas: false,
    };
    let kv = rig.kv.clone();
    ex.build_input_map(
        &inputs,
        b,
        &mut rig.rt,
        KvSrc::new(&kv),
        false,
        None,
        DeviceBacking::Stable,
    )
}

/// A TP2 decode step at K 7 wires each of the 63 slots once, every KV record
/// to its own group's leaf view on its own device, packs the target groups at
/// the verify width over the verified rows, and extends the drafter's group,
/// and only it, by the 8-wide block.
#[test]
fn a_tp2_decode_step_reaches_the_block_only_in_the_drafter_group() {
    let mut rig = tp2_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let map = build(&mut rig, &mut ex, &b, 7);
    let w = wiring(&rig.rt);
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    let all: Vec<usize> = w.tensors.keys().chain(w.scalars.keys()).copied().collect();
    let mut sorted = all.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..63).collect::<Vec<_>>());

    for g in 0..GROUPS {
        for d in 0..2 {
            assert_eq!(
                w.tensors[&layout.kv_slot(g, d, 0)],
                Some(id_of(rig.kv.kv_blocks(g, d))),
                "group {g} device {d} reads its own leaf view"
            );
            let reach = if g == GROUPS - 1 { 8 } else { 0 };
            // The split count is the manager's own dispatch record of the group.
            let split = b.kv_inputs.per_group_dispatch_metadata[g][2];
            // Rows verify 1 + 7 positions past caches of 126 and 130.
            let max_cache = 130 + 8 + reach;
            assert_eq!(w.scalars[&layout.kv_slot(g, d, 3)].2, [8]);
            assert_eq!(w.scalars[&layout.kv_slot(g, d, 4)].2, [max_cache]);
            assert_eq!(w.scalars[&layout.kv_slot(g, d, 5)].2, [-1]);
            assert_eq!(
                w.scalars[&layout.kv_slot(g, d, 6)].2,
                [2, 8, split, max_cache]
            );
            assert_eq!(
                w.scalars[&layout.kv_slot(g, d, 7)].2,
                [2, 8, split, max_cache]
            );
        }
    }
    // The three groups are three different leaves.
    assert_ne!(
        w.tensors[&layout.kv_slot(0, 0, 0)],
        w.tensors[&layout.kv_slot(1, 0, 0)]
    );
    assert_ne!(
        w.tensors[&layout.kv_slot(1, 0, 0)],
        w.tensors[&layout.kv_slot(2, 0, 0)]
    );
    assert_eq!(w.scalars[&layout.return_n_logits].2, [8]);
    let (shape, dtype, _) = &w.scalars[&layout.pinned_bitmask];
    assert_eq!(
        (shape.as_slice(), *dtype),
        ([2, 8, 4768].as_slice(), Dtype::Int32)
    );
    assert_eq!(w.scalars[&layout.bitmask_wait_payload].2, [0x1000, 1]);
    assert_eq!(w.tensors[&(layout.signal_buffer.unwrap() + 1)], Some(8_001));

    // Each group's lookup table is its own leaf's, at the manager's one width,
    // one copy on each device.
    let width = i64::from(b.kv_step(0).unwrap().lut_width);
    let step = b.kv_step(0).unwrap();
    for g in 0..GROUPS {
        let lut = BlockInput::LookupTable {
            record: g,
            replica: 0,
        };
        assert_eq!(map.stager.descriptor(lut), (Dtype::Uint32, vec![2, width]));
        assert_eq!(map.stager.destinations(lut), vec![0, 1]);
        let rows = &step.lut_of(rig.kv.group_leaf(g)).unwrap().rows;
        for d in 0..2 {
            let wired = w.tensors[&layout.kv_slot(g, d, 2)].unwrap();
            let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_ne_bytes()).collect();
            assert_eq!(rig.rt.device_bytes_id(wired), bytes, "group {g} device {d}");
        }
    }
    assert_ne!(
        step.lut_of(rig.kv.group_leaf(0)).unwrap().rows,
        step.lut_of(rig.kv.group_leaf(2)).unwrap().rows,
        "the drafter's group pages from its own leaf"
    );
    assert_eq!(
        map.stager.descriptor(BlockInput::DraftTokens),
        (Dtype::Int64, vec![2, 7])
    );
}

/// A spec prefill verifies no drafts: one logit row per request and a
/// `[batch, 0]` draft input, with the drafter's reach past the chunk.
#[test]
fn a_spec_prefill_reaches_the_block_past_the_chunk() {
    let mut rig = tp2_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 5, true, [126, 130]);
    let map = build(&mut rig, &mut ex, &b, 0);
    let w = wiring(&rig.rt);
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    assert_eq!(w.scalars[&layout.return_n_logits].2, [1]);
    assert_eq!(w.scalars[&layout.kv_slot(0, 0, 4)].2, [135]);
    assert_eq!(w.scalars[&layout.kv_slot(2, 1, 4)].2, [143]);
    let split = b.kv_inputs.per_group_dispatch_metadata[2][2];
    assert_eq!(w.scalars[&layout.kv_slot(2, 1, 6)].2, [2, 5, split, 143]);
    // The draft dispatch record is packed at the block's width, not the
    // verify width.
    assert_eq!(w.scalars[&layout.kv_slot(2, 1, 7)].2, [2, 8, split, 143]);
    let (shape, _, _) = &w.scalars[&layout.pinned_bitmask];
    assert_eq!(shape.as_slice(), [2, 1, 4768]);
    assert_eq!(
        map.stager.descriptor(BlockInput::DraftTokens),
        (Dtype::Int64, vec![2, 0])
    );
}

/// A narrow block step binds its own width: k-wide drafts and k + 1
/// logits, whatever the export's K.
#[test]
fn a_narrow_step_stages_its_own_width() {
    let mut rig = tp2_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let map = build(&mut rig, &mut ex, &b, 3);
    assert_eq!(
        map.stager.descriptor(BlockInput::DraftTokens),
        (Dtype::Int64, vec![2, 3])
    );
    let w = wiring(&rig.rt);
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    assert_eq!(w.scalars[&layout.return_n_logits].2, [4]);
}

/// A decode step reads the three outputs by name: `num_accepted`,
/// `next_tokens` and `next_draft_tokens` at `[batch, K]`.
#[test]
fn a_decode_step_parses_the_three_outputs() {
    let mut rig = tp2_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_execute_recording();
    let bytes = |v: &[i64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    for (name, id, values) in [
        ("output0", 7_001_u32, vec![3_i64, 0]),
        ("output1", 7_002, vec![41, 42]),
        ("output2", 7_003, (0..14).collect::<Vec<i64>>()),
    ] {
        rig.rt.set_map_lookup(name, id);
        rig.rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: values.len(),
                data: bytes(&values),
            },
        );
    }
    let mut ex = wired_adapter(&rig);
    ex.completion_flag = Some(0x1000);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let inputs = SpecStepInputs {
        batch_size: 2,
        k: 7,
        next_k: 7,
        draft_tokens: smallvec![(0..7).collect(), (0..7).collect()],
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&b),
        per_row: None,
    };
    let out = ex
        .execute_step(&inputs, &b, &mut rig.rt)
        .expect("step runs");
    assert!(
        !out.replayed_captured,
        "the eager decode step reports the eager branch"
    );
    assert_eq!(out.num_accepted.as_slice(), [3, 0]);
    assert_eq!(out.next_tokens.as_slice(), [41, 42]);
    assert_eq!(
        out.next_draft_tokens[1].as_slice(),
        [7, 8, 9, 10, 11, 12, 13]
    );
    assert_eq!(rig.rt.execute_model_with_calls().len(), 1);
}

/// A synchronously replayed verify step enqueues its three output copies and
/// waits once, on an event recorded after them, instead of reading them
/// blocking after the launch: the copies then ride the stream behind the
/// graph. The outputs are the same either way.
#[test]
fn a_replayed_step_reads_its_outputs_from_the_pads() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt)
        .with_host_pads()
        .with_host_pad_copies();
    let mut ex = wired_adapter(&rig);
    ex.completion_flag = Some(0x1000);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    let blocking_before = rig.rt.copy_tensor_to_host_calls();

    let out = ex
        .execute_step(&verify_inputs(&b), &b, &mut rig.rt)
        .expect("the step replays");
    assert!(
        out.replayed_captured,
        "the replaying step reports the replay branch"
    );
    assert_eq!(out.num_accepted.as_slice(), [3, 0]);
    assert_eq!(out.next_tokens.as_slice(), [41, 42]);
    assert_eq!(
        out.next_draft_tokens[1].as_slice(),
        [7, 8, 9, 10, 11, 12, 13]
    );
    assert_eq!(
        rig.rt.copy_tensor_to_host_calls(),
        blocking_before,
        "no readback blocks the host after the launch"
    );
    let order = rig.rt.execution_order();
    assert_eq!(order[order.len() - 2..], ["record", "synchronize"]);
}

/// Without a page-locked pad the same replay reads its outputs blocking; the
/// fallback is the read every step took before the pads existed.
#[test]
fn a_replayed_step_without_a_pad_reads_its_outputs_blocking() {
    let mut rig = overlap_rig();
    let mut ex = wired_adapter(&rig);
    ex.completion_flag = Some(0x1000);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    let blocking_before = rig.rt.copy_tensor_to_host_calls();

    let out = ex
        .execute_step(&verify_inputs(&b), &b, &mut rig.rt)
        .expect("the step replays");
    assert_eq!(out.next_tokens.as_slice(), [41, 42]);
    assert_eq!(
        rig.rt.copy_tensor_to_host_calls() - blocking_before,
        3,
        "the three outputs are read one at a time"
    );
}

/// A replayed verify step proposes the drafts the step after it verifies, so
/// its next drafts are `next_k` wide even when it verified `k`: the replayed
/// read takes the row width from the step, as the eager read does. The rig's
/// fake `next_draft_tokens` is the k=7 capture's own output, wider than this
/// step's `next_k`, so the rows are cut at 3 exactly as the eager read cuts
/// them.
#[test]
fn a_replayed_step_cuts_its_next_drafts_to_next_k() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt)
        .with_host_pads()
        .with_host_pad_copies();
    let mut ex = wired_adapter(&rig);
    ex.completion_flag = Some(0x1000);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());

    let mut inputs = verify_inputs(&b);
    inputs.next_k = 3;
    let out = ex
        .execute_step(&inputs, &b, &mut rig.rt)
        .expect("the step replays");
    assert_eq!(out.next_draft_tokens.len(), 2);
    assert_eq!(
        out.next_draft_tokens[0].as_slice(),
        [0, 1, 2],
        "the row is next_k wide, not k"
    );
    assert_eq!(out.next_draft_tokens[1].as_slice(), [3, 4, 5]);
}

/// A replay refreshes the captured map in place, and must leave every slot
/// holding what a fresh build of the new step would: the host scalars value
/// for value, and one copy into each per-step device tensor, the tensor wired
/// at that slot, carrying the new step's data. Anything it misses replays the
/// captured step's cache lengths, pages, drafts or per-row seeds and sampling
/// with no shape disagreeing.
#[test]
#[allow(clippy::too_many_lines)]
fn a_refresh_writes_what_a_fresh_build_of_the_step_writes() {
    let k = 7;
    let mut rig = tp2_rig();
    let mut ex = wired_adapter(&rig);
    let first = batch_at(&mut rig, 1, false, [126, 130]);
    let mut captured = build(&mut rig, &mut ex, &first, k);
    for c in rig.rt.alloc_calls() {
        let n = usize::try_from(c.shape.iter().product::<i64>().max(1)).unwrap();
        rig.rt.set_tensor_meta(
            c.id,
            FakeTensorMeta {
                dtype: c.dtype,
                num_elements: n,
                data: Vec::new(),
            },
        );
    }
    let wired = wiring(&rig.rt);

    // The next step: longer caches, other requests (so other pages), other
    // tokens and drafts.
    let spec = [Row::decode(3, 900), Row::decode(4, 5)];
    let mut next = rig.batch(&spec);
    next.tokens = smallvec![5_000, 5_100];
    next.sequences[0].sampling.seed = 3;
    let row = &mut next.sequences[1].sampling;
    (row.temperature, row.top_k, row.top_p, row.seed) = (1.0, 50, 0.9, 7);
    let next_drafts = drafts(k, 7_000);
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&next);
    let step = BlockStepInputs {
        batch_size: 2,
        draft_width: k,
        logits_slots: block_logits_slots(k),
        draft_tokens: &next_drafts,
        sampling: &sampling,
        reach_margin: 0,
        padded_replicas: false,
    };
    let kv = rig.kv.clone();
    let copies_before = rig.rt.range_copy_calls().len();
    captured.update_in_place(&ex, &step, &next, &mut rig.rt, KvSrc::new(&kv), false);
    let refreshed = wiring(&rig.rt);

    let mut fresh_bridge = FakeBridge::new();
    let _fresh = ex.build_input_map(
        &step,
        &next,
        &mut fresh_bridge,
        KvSrc::new(&kv),
        false,
        None,
        DeviceBacking::Fresh,
    );
    let fresh = wiring(&fresh_bridge);
    assert_eq!(
        refreshed.scalars.keys().collect::<Vec<_>>(),
        fresh.scalars.keys().collect::<Vec<_>>()
    );
    for (slot, (shape, dtype, values)) in &fresh.scalars {
        assert_eq!(
            &refreshed.scalars[slot],
            &(shape.clone(), *dtype, values.clone()),
            "slot {slot}"
        );
    }
    // The drafter group reaches 8 past the verified rows of the longer cache;
    // the target groups do not.
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    assert_eq!(refreshed.scalars[&layout.kv_slot(0, 1, 4)].2, [908]);
    assert_eq!(refreshed.scalars[&layout.kv_slot(2, 1, 4)].2, [916]);

    let i64_bytes = |v: &[i64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let u32_bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let u64_bytes = |v: &[u64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let f32_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let mut expected: Vec<(usize, Vec<u8>)> = vec![
        (layout.tokens, i64_bytes(&[5_000, 5_100])),
        (layout.input_row_offsets, u32_bytes(&[0, 1, 2])),
        (layout.draft_tokens, i64_bytes(&[7_000, 7_001])),
        (layout.seed, u64_bytes(&[3, 7])),
        (layout.temperature, f32_bytes(&[0.0, 1.0])),
        (layout.top_k, i64_bytes(&[1, 50])),
        (layout.top_p, f32_bytes(&[1.0, 0.9])),
    ];
    let kv_step = next.kv_step(0).unwrap();
    let width = kv_step.lut_width as usize;
    for g in 0..GROUPS {
        // Row 0 of this group's own leaf table.
        let row0 = kv_step.lut_of(rig.kv.group_leaf(g)).unwrap().rows[..width].to_vec();
        for d in 0..2 {
            expected.push((layout.kv_slot(g, d, 1), u32_bytes(&[900, 5])));
            expected.push((layout.kv_slot(g, d, 2), u32_bytes(&row0)));
        }
    }
    let copies = &rig.rt.range_copy_calls()[copies_before..];
    for (slot, bytes) in expected {
        // The tensor wired at the slot is the one refreshed, in place.
        let tensor = wired.tensors[&slot].unwrap();
        assert_eq!(
            refreshed.tensors[&slot],
            Some(tensor),
            "slot {slot} rewired"
        );
        let (root, at) = rig.rt.view_root_id(tensor);
        let len = rig.rt.device_bytes_id(tensor).len();
        let into = copies
            .iter()
            .filter(|c| {
                c.root_id == Some(root)
                    && c.root_offset <= at
                    && at + len <= c.root_offset + c.byte_len
            })
            .count();
        assert_eq!(into, 1, "slot {slot} refreshed {into} times");
        let held = rig.rt.device_bytes_id(tensor);
        assert_eq!(held[..bytes.len()], bytes[..], "slot {slot}");
    }
    // Device 0's own inputs (tokens, offsets, drafts, the four sampling rows)
    // share one arena and every device's KV metadata another: one copy of
    // the first, and one of the second per device.
    assert_eq!(copies.len(), 1 + 2);
}

/// Unwired, the adapter reports itself unavailable instead of executing.
#[test]
fn an_adapter_without_a_unified_cache_is_unavailable() {
    let mut rig = tp2_rig();
    let mut ex = BlockSpecStepExecutor::new_unavailable();
    let b = batch_at(&mut rig, 1, true, [126, 130]);
    assert!(matches!(
        ex.execute_step(
            &crate::spec_runtime::spec_step_inputs(&b, 0, 7).unwrap(),
            &b,
            &mut rig.rt
        ),
        Err(SpecStepError::BackendUnavailable)
    ));
}

const FEED_MODEL: u32 = 9_000;

/// A rig whose bridge executes, captures, hands out completion flags, and
/// returns two rows of outputs at K 7 under the graph's output names.
fn overlap_rig() -> Rig {
    with_overlap_outputs(tp2_rig())
}

/// `rig` recording what a launch does, with two rows' fused outputs staged.
fn with_overlap_outputs(mut rig: Rig) -> Rig {
    rig.rt = std::mem::take(&mut rig.rt)
        .with_execute_recording()
        .with_graph_recording()
        .with_completion_flags()
        .with_scalar_recording();
    let bytes = |v: &[i64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    for (name, id, values) in [
        ("output0", 7_001_u32, vec![3_i64, 0]),
        ("output1", 7_002, vec![41, 42]),
        ("output2", 7_003, (0..14).collect::<Vec<i64>>()),
    ] {
        rig.rt.set_map_lookup(name, id);
        rig.rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: values.len(),
                data: bytes(&values),
            },
        );
    }
    rig
}

/// The verify step `b` runs: K 7 over its own rows, one draft row each.
fn verify_inputs(b: &ReadyBatch) -> SpecStepInputs {
    let rows = b.batch_size();
    let draft_tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..rows)
        .map(|r| (0..7).map(|t| (10 * r + t) as i64).collect())
        .collect();
    SpecStepInputs {
        batch_size: rows,
        k: 7,
        next_k: 7,
        draft_tokens,
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(b),
        per_row: None,
    }
}

fn try_launch(
    rig: &mut Rig,
    ex: &mut BlockSpecStepExecutor,
    b: &ReadyBatch,
    inplace: bool,
    prev: Option<&(dyn Any + Send)>,
) -> Result<Box<dyn Any + Send>, SpecStepError> {
    try_launch_mapped(rig, ex, b, inplace, prev, &[0, 1])
}

/// [`try_launch`] with the previous-to-current real-row map the engine
/// hands the launch: which of this batch's rows each of the previous
/// step's rows continues as.
fn try_launch_mapped(
    rig: &mut Rig,
    ex: &mut BlockSpecStepExecutor,
    b: &ReadyBatch,
    inplace: bool,
    prev: Option<&(dyn Any + Send)>,
    prev_to_curr: &[i64],
) -> Result<Box<dyn Any + Send>, SpecStepError> {
    let feed = ModelHandle::test_sentinel(FEED_MODEL);
    let helpers = SpecOverlapHelpers {
        update_cache_lengths: &feed,
        realize_spec_tokens: &feed,
        realize_drafts: &feed,
        spec_realize_inplace: inplace.then_some(&feed),
    };
    ex.launch_overlap_with(
        &verify_inputs(b),
        b,
        &mut rig.rt,
        &helpers,
        prev,
        prev_to_curr,
    )
    .map(|(inflight, _)| inflight)
}

fn launch(
    rig: &mut Rig,
    ex: &mut BlockSpecStepExecutor,
    b: &ReadyBatch,
    prev: Option<&(dyn Any + Send)>,
) -> Box<dyn Any + Send> {
    launch_mapped(rig, ex, b, prev, &[0, 1])
}

fn launch_mapped(
    rig: &mut Rig,
    ex: &mut BlockSpecStepExecutor,
    b: &ReadyBatch,
    prev: Option<&(dyn Any + Send)>,
    prev_to_curr: &[i64],
) -> Box<dyn Any + Send> {
    try_launch_mapped(rig, ex, b, true, prev, prev_to_curr).expect("the step launches")
}

fn in_flight(state: &(dyn Any + Send)) -> &BlockInFlight {
    state.downcast_ref().expect("the block adapter's state")
}

/// The keyed shape of `b` verifying `k` drafts, as the adapter stages it:
/// per-replica split-K when `padded`, each replica's own otherwise.
fn staged_shape(
    ex: &BlockSpecStepExecutor,
    b: &ReadyBatch,
    k: usize,
    padded: bool,
) -> BlockCaptureShape {
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..b.batch_size())
        .map(|_| smallvec::smallvec![0; k])
        .collect();
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(b);
    let step = BlockStepInputs {
        batch_size: b.batch_size(),
        draft_width: k,
        logits_slots: block_logits_slots(k),
        draft_tokens: &drafts,
        sampling: &sampling,
        reach_margin: 0,
        padded_replicas: padded,
    };
    ex.capture_shape(&step, b, super::tests::cache_of(ex))
}

/// [`staged_shape`] of an unpadded step.
fn shape_of(ex: &BlockSpecStepExecutor, b: &ReadyBatch, k: usize) -> BlockCaptureShape {
    staged_shape(ex, b, k, false)
}
/// The value the most recent map wired at `slot`.
fn last_scalar(rig: &Rig, slot: usize) -> Vec<u8> {
    rig.rt
        .wire_scalar_slot_values()
        .into_iter()
        .rev()
        .find(|(s, _)| *s == slot)
        .map(|(_, bytes)| bytes)
        .expect("slot wired")
}

fn u32_at(bytes: &[u8]) -> u32 {
    u32::from_ne_bytes(bytes[..4].try_into().unwrap())
}

fn i64s_of(bytes: &[u8]) -> Vec<i64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_ne_bytes(*c))
        .collect()
}

/// Every `upload_to_gpu` staged under `name`, oldest first, with the full
/// payload the fake captured.
fn uploads_of(rig: &Rig, name: &str) -> Vec<UploadToGpuCall> {
    let ids: Vec<u32> = rig
        .rt
        .alloc_calls()
        .into_iter()
        .filter(|c| c.name == name)
        .map(|c| c.id)
        .collect();
    rig.rt
        .upload_to_gpu_calls()
        .into_iter()
        .filter(|c| c.tensor_id.is_some_and(|id| ids.contains(&id)))
        .collect()
}

/// The adapter can overlap once it has its graph and the unified cache.
#[test]
fn the_adapter_is_overlap_capable_once_wired_over_the_unified_cache() {
    assert!(!BlockSpecStepExecutor::new_unavailable().overlap_capable());
    let rig = tp2_rig();
    let ex = wired_adapter(&rig);
    assert!(ex.overlap_capable());
    assert!(ex.feeds_in_place_only(), "it has no eager feed chain");
}

/// The fed step's feed writes this step's tokens, drafts and every group's
/// cache lengths on each device, `2 + 3 x 2` buffers group-major, then reads
/// the step in flight's three outputs and the row map; its submission is
/// awaited before the forward is issued.
#[test]
fn a_fed_step_feeds_tokens_drafts_and_every_groups_cache_lengths() {
    let mut rig = overlap_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let first = launch(&mut rig, &mut ex, &b, None);
    assert!(
        rig.rt
            .create_input_map_calls()
            .iter()
            .all(|c| c.num_slots == 63),
        "an unfed step runs no feed"
    );
    let wires_before = rig.rt.wire_slot_calls().len();
    let _second = launch(&mut rig, &mut ex, &b, Some(&*first));

    let feeds: Vec<_> = rig
        .rt
        .create_input_map_calls()
        .into_iter()
        .filter(|c| c.num_slots != 63)
        .collect();
    assert_eq!(feeds.len(), 1);
    assert_eq!(feeds[0].num_slots, 2 + GROUPS * 2 + 4);
    let wires = rig.rt.wire_slot_calls();
    let feed = &wires[wires.len() - feeds[0].num_slots..];
    // The feed writes the buffers the step's own map wired: the staged
    // views of the tokens, the drafts, and each group's cache lengths,
    // group-major and device-minor.
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    let step_map = &wires[wires_before..wires.len() - feeds[0].num_slots];
    let step_slot = |slot: usize| {
        step_map
            .iter()
            .rev()
            .find(|w| w.slot_idx == slot)
            .and_then(|w| w.tensor_id)
    };
    let mut expected = vec![step_slot(layout.tokens), step_slot(layout.draft_tokens)];
    for group in 0..GROUPS {
        for d in 0..2 {
            expected.push(step_slot(layout.kv_slot(group, d, 1)));
        }
    }
    assert!(expected.iter().all(Option::is_some), "{expected:?}");
    expected.extend([Some(7_001), Some(7_002), Some(7_003)]);
    let by_feed = feed
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect::<Vec<_>>();
    let n = expected.len();
    assert_eq!(
        by_feed[..n],
        expected.into_iter().enumerate().collect::<Vec<_>>()[..]
    );
    assert!(by_feed[n].1.is_some(), "the row map is wired last");

    let executed: Vec<_> = rig
        .rt
        .execute_model_with_calls()
        .iter()
        .map(|c| c.model_id)
        .collect();
    assert_eq!(executed, [Some(2), Some(FEED_MODEL), Some(2)]);
    let order = rig.rt.execution_order();
    assert_eq!(
        order[order.len() - 4..],
        ["execute", "await", "execute", "record"]
    );
}

/// The host's cache lengths lag a fed step by up to `K + 1` committed
/// tokens, so only a fed step widens every group's bounds by that much.
#[test]
fn only_a_fed_step_reaches_k_plus_one_past_the_host_lengths() {
    let mut rig = overlap_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    let first = launch(&mut rig, &mut ex, &b, None);
    let bounds = |rig: &Rig| -> Vec<(u32, i64)> {
        (0..GROUPS)
            .map(|g| {
                (
                    u32_at(&last_scalar(rig, layout.kv_slot(g, 1, 4))),
                    i64s_of(&last_scalar(rig, layout.kv_slot(g, 1, 6)))[3],
                )
            })
            .collect()
    };
    // 130 cached plus 1 + 7 verified, and the drafter's 8-wide block.
    assert_eq!(bounds(&rig), [(138, 138), (138, 138), (146, 146)]);
    let _second = launch(&mut rig, &mut ex, &b, Some(&*first));
    assert_eq!(bounds(&rig), [(146, 146), (146, 146), (154, 154)]);
}

/// A step that misses every capture runs eager on a fresh map, which the
/// step keeps until it retires: the forward may read its host scalars until
/// it completes. A replayed step reads its capture's map instead.
#[test]
fn an_eager_step_keeps_its_inputs_until_it_retires() {
    let mut rig = overlap_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let eager = launch(&mut rig, &mut ex, &b, None);
    let state = in_flight(&*eager);
    assert!(state.eager_inputs.is_some() && state.key.is_none());
    let (outputs, _) = ex.retire_overlap(&mut rig.rt, eager).expect("retires");
    assert_eq!(outputs.next_tokens.as_slice(), [41, 42]);

    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    let replayed = launch(&mut rig, &mut ex, &b, None);
    let state = in_flight(&*replayed);
    assert!(state.eager_inputs.is_none());
    assert_eq!(state.key, Some(ex.captured[0].graph));
}

/// The reference uses the verify reach to check splits derived from staged cache bounds.
fn legacy_fa4_splits(
    ex: &BlockSpecStepExecutor,
    batch_size: usize,
    draft_width: usize,
    verified: usize,
    sm_count: usize,
) -> Option<SmallVec<[usize; 3]>> {
    let Some(groups) = &ex.shape.fa4_d128_groups else {
        return Some(SmallVec::new());
    };
    groups
        .iter()
        .enumerate()
        .map(|(group, &(window, kv_heads, gqa))| {
            let reach = group_reach(group, groups.len(), ex.block);
            let width = if reach > 0 { ex.block } else { draft_width + 1 };
            engine_kv::dispatch::ws_g_d128_partitions(
                width,
                gqa,
                verified + reach,
                window,
                batch_size,
                kv_heads,
                sm_count,
            )
        })
        .collect()
}

/// Capture, replay and warmup must agree on the split across cache-length boundaries.
#[test]
fn the_fa4_split_a_capture_keys_is_the_parents() {
    let mut rig = tp_rig(LAGUNA, 1);
    let mut ex = spec_adapter(&rig, LAGUNA, 1, 4);
    assert!(ex.shape.fa4_d128_groups.is_some());
    let mut above_one = false;
    // Three requests reused at growing lengths: the rig seats each once.
    let mut lengths: Vec<usize> = (16..1_000usize)
        .step_by(37)
        .chain([494, 495, 496, 497, 752, 753, 759, 760])
        .collect();
    lengths.sort_unstable();
    for cached in lengths {
        for rows in 1..=3usize {
            let spec: Vec<Row> = (0..rows)
                .map(|i| Row::decode(i as u64 + 1, cached.saturating_sub(i * 5)))
                .collect();
            let batch = rig.batch(&spec);
            for (k, reach_margin) in [(7usize, 0u32), (7, 8), (3, 4)] {
                let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
                    (0..rows).map(|_| smallvec![0; k]).collect();
                let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
                let step = BlockStepInputs {
                    batch_size: rows,
                    draft_width: k,
                    logits_slots: k + 1,
                    draft_tokens: &drafts,
                    sampling: &sampling,
                    reach_margin,
                    padded_replicas: false,
                };
                let verified =
                    crate::gemma_mtp_spec_step_executor::spec_absolute_max_cache_len(&batch, k, 0)
                        + reach_margin;
                let legacy = legacy_fa4_splits(&ex, rows, k, verified as usize, SM_COUNT);
                let keyed = ex
                    .capture_shape(&step, &batch, super::tests::cache_of(&ex))
                    .fa4_splits;
                assert_eq!(
                    keyed, legacy,
                    "{}: {rows} rows at {cached}, k {k}, margin {reach_margin}",
                    ex.shape.model.graph_name,
                );
                above_one |= legacy.iter().flatten().any(|&split| split > 1);
            }
        }
    }
    for fed in [false, true] {
        ex.capture_for_fed_steps(fed);
        let margin = ex.capture_reach_margin(7) as usize;
        for rows in 1..=3 {
            for len in 1..1_000 {
                assert_eq!(
                    ex.capture_split_at(rows, len, 7, SM_COUNT),
                    legacy_fa4_splits(&ex, rows, 7, len + 1 + 7 + margin, SM_COUNT)
                        .unwrap_or_default(),
                    "{}: warmup at {rows} rows, {len}, fed {fed}",
                    ex.shape.model.graph_name,
                );
            }
        }
    }
    assert!(above_one, "a split above one is where the bound bites");
}

/// A fed step may reach `K + 1` past the host's lengths, so it replays only
/// a capture built that much wider; a narrower one sends it eager, where an
/// unfed step of the same batch still replays. Page-locked staging alone does
/// not widen a capture.
#[test]
fn a_fed_step_replays_only_a_capture_that_covers_its_margin() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_host_pads();
    let mut ex = wired_adapter(&rig);
    ex.pin_captured_inputs(true);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    // Built to 133 + 8 + 8 = 149: past the unfed reach of 146, short of the
    // fed one, 154.
    let capture = rig.batch(&[Row::decode(10, 133), Row::decode(11, 133)]);
    assert_eq!(shape_of(&ex, &capture, 7), shape_of(&ex, &b, 7));
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    let unfed = launch(&mut rig, &mut ex, &b, None);
    assert!(in_flight(&*unfed).key.is_some());
    let fed = launch(&mut rig, &mut ex, &b, Some(&*unfed));
    assert!(in_flight(&*fed).key.is_none());
}

/// Warmup builds a partition run's graph at the run's last decode length, but
/// a verify row's `K + 1` query tokens key it `K` positions earlier, so the
/// run's last fed verify reaches one past a capture built without the fed
/// margin. On an overlapping engine the capture carries the margin, and that
/// step replays.
#[test]
fn the_last_fed_verify_of_a_partition_run_replays_its_capture() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_host_pads();
    let mut ex = wired_adapter(&rig);
    ex.pin_captured_inputs(true);
    ex.capture_for_fed_steps(true);
    // Warmup builds the one-partition run's graph at the top the planner
    // reports for the run. A verify keys at `cache + 8`, so the run's last
    // verify is cached at `top - 7`.
    let (cfg, model) = tp_run(LAGUNA, 2);
    let top = engine_kv::CaptureGeometry::from_registry(&cfg, &model)
        .reachable_partition_shapes(FakeBridge::SM_COUNT, 2)[0]
        .max_cache_length;
    let capture = rig.batch(&[Row::decode(10, top), Row::decode(11, 1)]);
    let verify_at = |rig: &mut Rig, cache: usize| {
        let mut b = rig.batch(&[Row::verify(1, cache, 8), Row::verify(2, cache, 8)]);
        b.tokens.clear();
        for s in &mut b.sequences {
            s.active_tokens.truncate(1);
            b.tokens.push(s.active_tokens[0]);
        }
        b
    };
    let past = verify_at(&mut rig, top - 6);
    let last = verify_at(&mut rig, top - 7);
    assert_eq!(shape_of(&ex, &last, 7), shape_of(&ex, &capture, 7));
    assert_ne!(shape_of(&ex, &past, 7), shape_of(&ex, &capture, 7));
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    // Built at `top` cached, 1 + 7 verified and 8 fed, plus the drafter's
    // 8-wide block: past the `top + 17` the run's last fed verify reaches.
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    let baked: Vec<u32> = (0..GROUPS)
        .map(|g| u32_at(&last_scalar(&rig, layout.kv_slot(g, 1, 4))))
        .collect();
    let built = u32::try_from(top + 1 + 7 + 8).expect("fits u32");
    assert_eq!(baked, [built, built, built + 8]);
    let unfed = launch(&mut rig, &mut ex, &last, None);
    assert!(in_flight(&*unfed).key.is_some());
    let fed = launch(&mut rig, &mut ex, &last, Some(&*unfed));
    assert!(in_flight(&*fed).key.is_some(), "the fed step ran eager");
}

/// Consecutive replays of one capture refresh its inputs while the step
/// before may still be reading them, so on an overlapping engine each
/// refresh stages into fresh page-locked memory, and the bitmask slot the
/// graph copies from is page-locked too.
#[test]
fn consecutive_replays_of_one_capture_stage_through_pads() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_host_pads();
    let mut ex = wired_adapter(&rig);
    ex.pin_captured_inputs(true);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert_eq!(shape_of(&ex, &capture, 7), shape_of(&ex, &b, 7));
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    let pads = rig.rt.host_pad_addrs();
    let bitmask = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .find(|c| c.slot_idx == layout.pinned_bitmask)
        .expect("bitmask wired");
    assert!(pads.contains(&bitmask.ptr_addr));

    let copies = rig.rt.range_copy_calls().len();
    let first = launch(&mut rig, &mut ex, &b, None);
    let second = launch(&mut rig, &mut ex, &b, Some(&*first));
    ex.retire_overlap(&mut rig.rt, first).expect("retires");
    let _third = launch(&mut rig, &mut ex, &b, Some(&*second));
    let replays = rig
        .rt
        .graph_calls()
        .iter()
        .filter(|(op, _)| *op == "replay")
        .count();
    assert_eq!(replays, 3);
    // Every replay's refresh sends its staged inputs through the pad handle.
    let staged = &rig.rt.range_copy_calls()[copies..];
    assert!(staged.len() >= 3, "{staged:?}");
    assert!(staged.iter().all(|c| c.from_pad), "{staged:?}");
}

/// The graph copies the bitmask from its host address while it runs, so a
/// launch that would rewrite it under the capture still in flight hands the
/// write to a gate worker behind that step; a bridge without stream host
/// tasks waits for the step instead, after the feed and before the replay. A
/// launch that leaves it alone does neither, and neither does a grammar row
/// in its free phase, whose positions are all unmasked.
#[test]
fn rewriting_the_bitmask_under_the_capture_in_flight_waits_for_it() {
    let mut masked = vec![vec![None; 8]; 2];
    masked[1][2] = Some(vec![u32::MAX; 4]);
    for gated in [false, true] {
        for (masks, rewrites) in [
            (None, false),
            (Some(vec![vec![None; 8]; 2]), false),
            (Some(masked.clone()), true),
        ] {
            let mut rig = overlap_rig();
            if gated {
                rig.rt = std::mem::take(&mut rig.rt).with_gated_host_tasks();
            }
            let mut ex = wired_adapter(&rig);
            let b = batch_at(&mut rig, 1, false, [126, 130]);
            let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
            assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
            let first = launch(&mut rig, &mut ex, &b, None);
            let mut next = b.clone();
            next.spec_bitmasks = masks;
            let _second = launch(&mut rig, &mut ex, &next, Some(&*first));
            let order = rig.rt.execution_order();
            let waits = order.iter().filter(|op| **op == "synchronize").count();
            assert_eq!(waits, usize::from(rewrites && !gated), "{order:?}");
            let workers = order.iter().filter(|op| **op == "gated_task").count();
            assert_eq!(workers, usize::from(rewrites && gated), "{order:?}");
            let replay = order.iter().rposition(|op| *op == "replay").unwrap();
            let tail: &[&str] = match (rewrites, gated) {
                (false, _) => &["record", "execute", "await"],
                (true, false) => &["record", "execute", "await", "synchronize"],
                (true, true) => &["record", "execute", "await", "gated_task"],
            };
            assert!(
                order[..replay].ends_with(tail),
                "the write waits behind the feed, ahead of the replay: {order:?}"
            );
        }
    }
}

/// On an overlapping engine the capture's bitmask lives in a page-locked
/// pad, which a refresh writes in place: a masked position holds the
/// grammar's mask clamped to the sampleable ids, and the next unmasked step
/// puts the baseline back.
#[test]
fn a_grammar_refresh_writes_the_pinned_bitmask() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_host_pads();
    let mut ex = wired_adapter(&rig);
    ex.pin_captured_inputs(true);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    let layout = BlockSlotLayout::new(&super::tests::block_shape(2, GROUPS));
    let bitmask = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .find(|c| c.slot_idx == layout.pinned_bitmask)
        .expect("bitmask wired");
    assert!(rig.rt.host_pad_addrs().contains(&bitmask.ptr_addr));
    let packed = ex.sampleable.packed_len();
    let words = 2 * 8 * packed;
    let pad = || -> Vec<u32> {
        // SAFETY: the capture keeps its pad, which holds the batch's
        // `2 x 8` packed positions, for the adapter's lifetime.
        unsafe { std::slice::from_raw_parts(bitmask.ptr_addr as *const u32, words).to_vec() }
    };
    let baseline = ex.sampleable.filled_rows(2 * 8);
    assert_eq!(pad(), baseline);

    let mask = vec![0x5555_5555_u32; packed];
    let mut masked = b.clone();
    let mut masks = vec![vec![None; 8]; 2];
    masks[1][2] = Some(mask.clone());
    masked.spec_bitmasks = Some(masks);
    let first = launch(&mut rig, &mut ex, &masked, None);
    let mut want = baseline.clone();
    let at = (8 + 2) * packed;
    want[at..at + packed].copy_from_slice(&mask);
    ex.sampleable.clamp_row(&mut want[at..at + packed]);
    assert_ne!(want, baseline, "the mask denies ids the baseline allows");
    assert_eq!(pad(), want);

    let _second = launch(&mut rig, &mut ex, &b, Some(&*first));
    assert_eq!(pad(), baseline);
}

/// A fed launch refuses what it cannot feed: no in-place helper, a batch
/// with more than one token on a row, or another adapter's state.
#[test]
fn a_launch_refuses_what_the_in_place_feed_cannot_feed() {
    let mut rig = overlap_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    assert!(matches!(
        try_launch(&mut rig, &mut ex, &b, false, None),
        Err(SpecStepError::BackendUnavailable)
    ));
    let wide = batch_at(&mut rig, 2, false, [126, 130]);
    assert!(matches!(
        try_launch(&mut rig, &mut ex, &wide, true, None),
        Err(SpecStepError::BackendUnavailable)
    ));
    let foreign: Box<dyn Any + Send> = Box::new(());
    assert!(matches!(
        try_launch(&mut rig, &mut ex, &b, true, Some(&*foreign)),
        Err(SpecStepError::BackendUnavailable)
    ));
    assert!(rig.rt.execute_model_with_calls().is_empty());
}

// A synthetic EP8/DP8 export over Laguna S-2.1's groups: eight one-device
// attention replicas, the DP export the block adapter's per-replica capture
// serves. No registered block entry runs DP, and the DP degree is the
// entry's, so the model takes an EP8/DP8 entry's id.
/// `FakeBridge`'s SM count, which the per-replica split-K count is sized from.
const SM_COUNT: usize = engine_core::test_util::FakeBridge::SM_COUNT;

/// Laguna's groups, with the drafter's, under an EP8/DP8 entry's id.
fn dp8_model() -> ModelParams {
    ModelParams {
        data_parallel: 8,
        ..spec_model(LAGUNA)
    }
}

/// The DP export's shape as a spec boot builds it.
fn dp8_shape() -> BlockGraphShape {
    BlockGraphShape::of(&super::tests::SYNTHETIC_BLOCK_SPEC, 8, true, &dp8_model())
}

fn dp8_rig() -> Rig {
    let cfg = Config {
        max_batch_size: 32,
        max_seq_len: 8192,
        device_ordinals: (0..8).collect(),
        ..Config::default()
    };
    Rig::of(&cfg, &dp8_model(), 64 << 30)
}

fn dp8_adapter(rig: &Rig) -> BlockSpecStepExecutor {
    adapter_of(rig, dp8_shape(), 32)
}

/// Binds an EP8 handshake's buffers, as `Executor::initialize` does.
fn ep_tail(rig: &mut Rig, ex: &mut BlockSpecStepExecutor) {
    bind_ep(&mut rig.rt, ex);
}

fn bind_ep(rt: &mut FakeBridge, ex: &mut BlockSpecStepExecutor) {
    let ep = crate::ep_init::EpHandshake {
        atomic_counters: (0..engine_core::EP_NUM_GROUPS * 8)
            .map(|i| rt.alloc_gpu_tensor_on("counter", &[400], Dtype::Int32, i % 8))
            .collect(),
        pointer_tables: (0..crate::ep_init::EP_NUM_POINTER_TABLES)
            .map(|_| vec![1u64; 8].into_boxed_slice())
            .collect(),
        expert_load: Vec::new(),
    };
    ex.configure_ep(rt, Some(&ep)).expect("EP tail");
}

/// Six decode rows over two replicas: four on replica 0, two on replica 5;
/// the other six replicas run empty.
fn dp8_batch(rig: &mut Rig, cache: [usize; 6]) -> ReadyBatch {
    let rows = [
        Row::decode(1, cache[0]).on(0),
        Row::decode(2, cache[1]).on(0),
        Row::decode(3, cache[2]).on(0),
        Row::decode(4, cache[3]).on(0),
        Row::decode(5, cache[4]).on(5),
        Row::decode(6, cache[5]).on(5),
    ];
    let per_replica: [&[Row]; 8] = [&rows[..4], &[], &[], &[], &[], &rows[4..], &[], &[]];
    rig.batch_dp(&per_replica)
}

fn dp8_build(
    rig: &mut Rig,
    ex: &mut BlockSpecStepExecutor,
    b: &ReadyBatch,
    k: usize,
) -> BlockInputMap {
    let kv = rig.kv.clone();
    dp8_build_on(&mut rig.rt, ex, &kv, b, k)
}

fn dp8_build_on(
    rt: &mut FakeBridge,
    ex: &mut BlockSpecStepExecutor,
    kv: &UnifiedKv,
    b: &ReadyBatch,
    k: usize,
) -> BlockInputMap {
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..b.batch_size())
        .map(|r| (0..k).map(|t| (100 * r + t) as i64).collect())
        .collect();
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(b);
    ex.completion_flag = Some(0x1000);
    ex.signal_buffers = (0..8)
        .map(|d| TensorHandle::test_sentinel(8_000 + d))
        .collect();
    let inputs = BlockStepInputs {
        batch_size: b.batch_size(),
        draft_width: k,
        logits_slots: block_logits_slots(k),
        draft_tokens: &drafts,
        sampling: &sampling,
        reach_margin: 0,
        padded_replicas: false,
    };
    ex.build_input_map(
        &inputs,
        b,
        rt,
        KvSrc::new(kv),
        false,
        None,
        DeviceBacking::Stable,
    )
}

/// The `u32`s one upload staged into `tensor`, as far as the bridge recorded.
fn staged_u32(rt: &FakeBridge, tensor: Option<u32>) -> Vec<u32> {
    rt.device_bytes_id(tensor.expect("wired"))
        .chunks(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect()
}

/// The device a wired tensor's root allocation is on.
fn device_of(rt: &FakeBridge, tensor: Option<u32>) -> usize {
    let (root, _) = rt.view_root_id(tensor.expect("wired"));
    rt.alloc_calls()
        .into_iter()
        .find(|a| a.id == root)
        .expect("a root allocation")
        .device_index
}

/// The values staged for one replica, in the order the record fields carry
/// them: local rows, widest query, and one `[reach, split count]` per KV
/// group — sized by the group's own partition policy, KV heads and window and
/// the replica's own row count, so a wrong `drafter_kv_heads`, a group's
/// heads, or the global batch in place of the local rows all disagree.
struct Replica {
    rows: i64,
    width: i64,
    /// One `[reach, np]` per KV group.
    groups: [(i64, i64); GROUPS],
    /// Its rows' cache lengths, the slice of the global vector the device
    /// uploads.
    lengths: Vec<u32>,
    /// Its device's host context length.
    context: i64,
}

/// One replica's expected staging at K 7 over rows of `(cache, active
/// tokens)`, every reach widened by `margin`. A row verifies its active
/// tokens and 7 drafts past its cache, and the drafter's group reaches its
/// 8-wide block past those.
fn replica_staging(rows: &[(usize, usize)], margin: usize) -> Replica {
    let shape = dp8_shape();
    let span = rows.iter().map(|&(c, a)| c + a + 7).max().unwrap_or(1);
    Replica {
        rows: rows.len() as i64,
        width: rows.iter().map(|&(_, a)| a + 7).max().unwrap_or(1) as i64,
        groups: std::array::from_fn(|g| {
            let reach = span + usize::from(g == GROUPS - 1) * 8 + margin;
            let kv = &dp8_model().kv_cache_configs[g];
            let np = engine_kv::dispatch::replica_num_partitions(
                kv.dispatch_metadata.partition_policy,
                kv.sliding_window(),
                rows.len(),
                reach,
                shape.kv_heads[g],
                SM_COUNT,
            );
            (reach as i64, np as i64)
        }),
        lengths: rows.iter().map(|&(c, _)| c as u32).collect(),
        context: rows.iter().map(|&(c, a)| (c + a + 15) as i64).sum(),
    }
}

/// Every replica's expected staging at K 7 over the batch [`dp8_batch`]
/// builds, keyed by replica index, every reach widened by `margin`. The
/// occupied replicas' reaches sit where the split-K occupancy wins over the KV
/// budget, so the full and drafter groups' counts discriminate their real
/// heads and the replica's real rows; the sliding group's 128-key window holds
/// it at one partition. An empty replica still stages width 1 and the
/// drafter's 8-wide reach past it.
fn dp8_replicas(cache: [usize; 6], margin: usize) -> [Replica; 8] {
    let decode = |caches: &[usize]| caches.iter().map(|&c| (c, 1)).collect::<Vec<_>>();
    let mut replicas = std::array::from_fn(|_| Replica {
        rows: 0,
        width: 1,
        groups: [1, 1, 9].map(|reach| (reach + margin as i64, 1)),
        lengths: Vec::new(),
        context: 0,
    });
    replicas[0] = replica_staging(&decode(&cache[0..4]), margin);
    replicas[5] = replica_staging(&decode(&cache[4..6]), margin);
    replicas
}

/// One KV group's per-device wiring at DP8: each device's leaf view, its
/// replica's cache lengths, and the bounds and records over its rows.
fn assert_dp8_group(
    rig: &Rig,
    w: &Wiring,
    layout: &BlockSlotLayout,
    replicas: &[Replica; 8],
    group: usize,
) {
    for (d, replica) in replicas.iter().enumerate() {
        let (reach, np) = replica.groups[group];
        assert_eq!(
            w.tensors[&layout.kv_slot(group, d, 0)],
            Some(id_of(rig.kv.kv_blocks(group, d))),
            "group {group} device {d} reads its own leaf view"
        );
        assert_eq!(
            staged_u32(&rig.rt, w.tensors[&layout.kv_slot(group, d, 1)]),
            replica.lengths,
            "group {group} device {d} cache lengths"
        );
        assert_eq!(
            w.scalars[&layout.kv_slot(group, d, 3)].2,
            [replica.width],
            "group {group} device {d} max prompt"
        );
        assert_eq!(
            w.scalars[&layout.kv_slot(group, d, 4)].2,
            [reach],
            "group {group} device {d} max cache"
        );
        assert_eq!(
            w.scalars[&layout.kv_slot(group, d, 6)].2,
            [replica.rows, replica.width, np, reach],
            "group {group} device {d} target record"
        );
        assert_eq!(
            w.scalars[&layout.kv_slot(group, d, 7)].2,
            [replica.rows, 8, np, reach],
            "group {group} device {d} block record"
        );
    }
}

/// At EP8/DP8 every device is its own TP1 replica: the batch is split by the
/// host `data_parallel_splits` the graph reads, and each device stages only
/// its replica's rows — its cache lengths and pages, its bounds and its
/// dispatch records — while the tokens, drafts and sampling rows stay global
/// on device 0. The EP tail is the handshake's own buffers.
#[test]
fn an_ep8_dp8_step_stages_each_replicas_rows_and_the_global_batch() {
    let mut rig = dp8_rig();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    // Replica 0's 3,000-token caches and replica 5's 8,000-token ones put
    // each group's split-K count where the SM occupancy wins over the KV
    // budget, so the counts track the group's real heads and the replica's
    // real rows.
    let cache = [3000, 3000, 3000, 3000, 8000, 8000];
    let b = dp8_batch(&mut rig, cache);
    let _map = dp8_build(&mut rig, &mut ex, &b, 7);
    let w = wiring(&rig.rt);
    let layout = BlockSlotLayout::new(&dp8_shape());
    let mut all: Vec<usize> = w.tensors.keys().chain(w.scalars.keys()).copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..245).collect::<Vec<_>>());

    // The DP host inputs: the graph's own split, and the row offsets' copy.
    assert_eq!(
        w.scalars[&layout.data_parallel_splits.unwrap()],
        (vec![9], Dtype::Int64, vec![0, 4, 4, 4, 4, 4, 6, 6, 6])
    );
    assert_eq!(
        w.scalars[&layout.host_input_row_offsets.unwrap()],
        (vec![7], Dtype::Uint32, vec![0, 1, 2, 3, 4, 5, 6])
    );
    // Tokens, drafts and sampling stay global, on device 0.
    let tokens = w.tensors[&layout.tokens];
    assert_eq!(rig.rt.device_bytes_id(tokens.expect("wired")).len(), 6 * 8);
    assert_eq!(device_of(&rig.rt, tokens), 0);
    let drafts = w.tensors[&layout.draft_tokens];
    assert_eq!(
        rig.rt.device_bytes_id(drafts.expect("wired")).len(),
        6 * 7 * 8
    );
    assert_eq!(device_of(&rig.rt, drafts), 0);

    let replicas = dp8_replicas(cache, 0);
    // Every group runs the legacy count off its own heads and the replica's
    // own rows: Laguna's target groups hold 8 KV heads each (its sliding
    // window does not enter the legacy count), so four rows at 3,000 keys
    // split 4 ways and two at 8,000 split 8, as the drafter's group does.
    let target_np = |r: &Replica| [r.groups[0].1, r.groups[1].1];
    assert_eq!(target_np(&replicas[0]), [4, 4]);
    assert_eq!(target_np(&replicas[5]), [8, 8]);
    assert_eq!([replicas[0].groups[2].1, replicas[5].groups[2].1], [4, 8]);
    for group in 0..GROUPS {
        assert_dp8_group(&rig, &w, &layout, &replicas, group);
    }
    // Each replica's lookup table is its own step's, sliced to its rows: the
    // upload is shaped to the replica's rows, and its bytes are the replica's
    // own pages (the fake records only a bounded prefix of them).
    let width = b.kv_step(0).unwrap().lut_width as usize;
    for (d, replica) in replicas.iter().enumerate() {
        let Some(lut_id) = w.tensors[&layout.kv_slot(0, d, 2)] else {
            continue;
        };
        let lut = staged_u32(&rig.rt, Some(lut_id));
        assert_eq!(
            lut.len(),
            usize::try_from(replica.rows).unwrap() * width,
            "device {d} pages shape"
        );
        let step = b.kv_step(d).unwrap();
        assert_eq!(
            lut,
            step.lut_of(rig.kv.group_leaf(0)).unwrap().rows[..lut.len()],
            "device {d} pages"
        );
    }
    // One host context length per device, its replica's rows summed.
    let contexts = layout.batch_context_lengths.unwrap();
    for (d, replica) in replicas.iter().enumerate() {
        assert_eq!(
            w.scalars[&(contexts + d)].2,
            [replica.context],
            "device {d}"
        );
    }
    // The EP tail: the handshake's counter views and pointer tables.
    let counters = layout.ep_atomic_counters.unwrap();
    for i in 0..engine_core::EP_NUM_GROUPS * 8 {
        assert!(w.tensors[&(counters + i)].is_some(), "counter {i}");
    }
    let pointers = layout.ep_pointer_tensors.unwrap();
    for i in 0..crate::ep_init::EP_NUM_POINTER_TABLES {
        assert_eq!(
            w.scalars[&(pointers + i)],
            (vec![8], Dtype::Uint64, vec![1; 8]),
            "pointer table {i}"
        );
    }
    for d in 0..8 {
        assert_eq!(
            w.tensors[&(layout.signal_buffer.unwrap() + d)],
            Some((8_000 + d) as u32)
        );
    }
}

/// At EP8/DP8 a mixed step stages each replica's widest row and reach from
/// its own rows: replica 0's prompt chunk is wider, and reaches further, than
/// its decode row.
#[test]
fn an_ep8_dp8_mixed_step_stages_each_replicas_widest_row_and_reach() {
    let mut rig = dp8_rig();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    let rows = [
        Row::decode(1, 3000).on(0),
        Row::prefill(2, 3000, 4).on(0),
        Row::decode(5, 8000).on(5),
        Row::decode(6, 8000).on(5),
    ];
    let per_replica: [&[Row]; 8] = [&rows[..2], &[], &[], &[], &[], &rows[2..], &[], &[]];
    let b = rig.batch_dp(&per_replica);
    let _map = dp8_build(&mut rig, &mut ex, &b, 7);
    let w = wiring(&rig.rt);
    let layout = BlockSlotLayout::new(&dp8_shape());
    let mut replicas = dp8_replicas([1; 6], 0);
    replicas[0] = replica_staging(&[(3000, 1), (3000, 4)], 0);
    replicas[5] = replica_staging(&[(8000, 1), (8000, 1)], 0);
    assert_eq!(replicas[0].width, 11, "the prompt chunk is the widest row");
    for group in 0..GROUPS {
        assert_dp8_group(&rig, &w, &layout, &replicas, group);
    }
}

/// On an overlapping engine a DP capture bakes the fed margin into every
/// replica's bounds and both records, its split-K count sized from that
/// widened reach as a fed step's own refresh sizes it. Replica 5's caches put
/// its target groups' reach just short of two split-K chunks, which only the
/// margin crosses.
#[test]
fn a_dp8_fed_capture_widens_every_replicas_reach() {
    let mut rig = dp8_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_graph_recording();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    // This test pins each replica's own staged bounds; padded staging keys
    // one uniform shape instead, which the padding tests below cover.
    ex.padding = ReplicaPadding::Off;
    ex.capture_for_fed_steps(true);
    ex.completion_flag = Some(0x1000);
    let cache = [3000, 3000, 3000, 3000, 1010, 1010];
    let b = dp8_batch(&mut rig, cache);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &b, 7).engaged());
    let w = wiring(&rig.rt);
    let layout = BlockSlotLayout::new(&dp8_shape());
    let replicas = dp8_replicas(cache, 8);
    for group in 0..GROUPS {
        assert_dp8_group(&rig, &w, &layout, &replicas, group);
    }
    assert_eq!(ex.captured[0].shape.reach, 3000 + 8 + 8 + 8);
}

/// A refresh of a DP map rewrites each replica's slice in place: the host
/// bounds, the per-device context lengths and every group's per-replica
/// scalars hold exactly what a fresh build of the new step would.
#[test]
fn a_dp8_refresh_rewrites_each_replicas_rows_in_place() {
    let mut rig = dp8_rig();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    let first = dp8_batch(&mut rig, [40, 2000, 10, 20, 30, 40]);
    let mut captured = dp8_build(&mut rig, &mut ex, &first, 7);
    for c in rig.rt.alloc_calls() {
        // The true element count, including the empty replicas' zeros: a
        // refresh checks the captured shapes against it.
        let n = usize::try_from(c.shape.iter().product::<i64>()).unwrap();
        rig.rt.set_tensor_meta(
            c.id,
            FakeTensorMeta {
                dtype: c.dtype,
                num_elements: n,
                data: Vec::new(),
            },
        );
    }
    // The next step keeps the replicas' row counts but moves their caches.
    let next = dp8_batch(&mut rig, [50, 60, 20, 30, 100, 200]);
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..6)
        .map(|r: i64| (0..7).map(|t| 1000 * r + t).collect())
        .collect();
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&next);
    let step = BlockStepInputs {
        batch_size: 6,
        draft_width: 7,
        logits_slots: block_logits_slots(7),
        draft_tokens: &drafts,
        sampling: &sampling,
        reach_margin: 0,
        padded_replicas: false,
    };
    let kv = rig.kv.clone();
    captured.update_in_place(&ex, &step, &next, &mut rig.rt, KvSrc::new(&kv), false);
    let refreshed = wiring(&rig.rt);

    let mut fresh_bridge = FakeBridge::new();
    let mut fresh_ex = dp8_adapter(&rig);
    bind_ep(&mut fresh_bridge, &mut fresh_ex);
    let kv = rig.kv.clone();
    let _fresh = dp8_build_on(&mut fresh_bridge, &mut fresh_ex, &kv, &next, 7);
    let fresh = wiring(&fresh_bridge);
    assert_eq!(
        refreshed.scalars.keys().collect::<Vec<_>>(),
        fresh.scalars.keys().collect::<Vec<_>>()
    );
    for (slot, values) in &fresh.scalars {
        assert_eq!(&refreshed.scalars[slot], values, "slot {slot}");
    }
    // Each group's lengths and pages on each of the eight devices hold what a
    // fresh build of the new step stages.
    let layout = BlockSlotLayout::new(&dp8_shape());
    for group in 0..GROUPS {
        for d in 0..8 {
            for field in [1, 2] {
                let slot = layout.kv_slot(group, d, field);
                assert_eq!(
                    staged_u32(&rig.rt, refreshed.tensors[&slot]),
                    staged_u32(&fresh_bridge, fresh.tensors[&slot]),
                    "group {group} device {d} field {field}"
                );
            }
        }
    }
}

/// An export that declares the mixed-step split record binds each device's
/// copy of it on every group to its own replica's record, and a refresh
/// moves it with the batch; an export that does not wires no such slot.
#[test]
fn a_dp8_step_wires_each_replicas_mixed_step_split_record_on_every_group() {
    let record = |replica: u32| -> [u32; MIXED_STEP_SPLIT_SIZE] {
        std::array::from_fn(|i| 100 * (replica + 1) + i as u32)
    };
    let with_records = |batch: &mut ReadyBatch, shift: u32| {
        for replica in 0..8 {
            let step = std::sync::Arc::make_mut(&mut batch.kv_steps[replica]);
            step.mixed_step_split = record(replica as u32 + shift);
        }
    };
    let mut rig = dp8_rig();
    let shape = dp8_shape().with_kv_mixed_step_split(MixedStepSplitInputs::Split);
    let layout = BlockSlotLayout::new(&shape);
    let mut ex = adapter_of(&rig, shape, 32);
    ep_tail(&mut rig, &mut ex);
    let mut first = dp8_batch(&mut rig, [40, 2000, 10, 20, 30, 40]);
    assert_eq!(first.kv_steps.len(), 8, "one unified step per replica");
    with_records(&mut first, 0);
    let mut map = dp8_build(&mut rig, &mut ex, &first, 7);
    let w = wiring(&rig.rt);
    let check = |w: &Wiring, shift: u32| {
        for group in 0..GROUPS {
            for d in 0..8 {
                let slot = layout.mixed_step_split_slot(group, d).expect("declared");
                let (shape, dtype, values) = &w.scalars[&slot];
                assert_eq!(shape, &MIXED_STEP_SPLIT_SHAPE, "group {group} device {d}");
                assert_eq!(*dtype, Dtype::Uint32);
                let want: Vec<i64> = record(d as u32 + shift)
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect();
                assert_eq!(values, &want, "group {group} device {d}");
            }
        }
    };
    check(&w, 0);

    for c in rig.rt.alloc_calls() {
        let n = usize::try_from(c.shape.iter().product::<i64>()).unwrap();
        rig.rt.set_tensor_meta(
            c.id,
            FakeTensorMeta {
                dtype: c.dtype,
                num_elements: n,
                data: Vec::new(),
            },
        );
    }
    let mut next = dp8_batch(&mut rig, [50, 60, 20, 30, 100, 200]);
    with_records(&mut next, 3);
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..6)
        .map(|r: i64| (0..7).map(|t| 1000 * r + t).collect())
        .collect();
    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&next);
    let step = BlockStepInputs {
        batch_size: 6,
        draft_width: 7,
        logits_slots: block_logits_slots(7),
        draft_tokens: &drafts,
        sampling: &sampling,
        reach_margin: 0,
        padded_replicas: false,
    };
    let kv = rig.kv.clone();
    map.update_in_place(&ex, &step, &next, &mut rig.rt, KvSrc::new(&kv), false);
    check(&wiring(&rig.rt), 3);

    let mut old_rig = dp8_rig();
    let mut old_ex = dp8_adapter(&old_rig);
    ep_tail(&mut old_rig, &mut old_ex);
    let old_batch = dp8_batch(&mut old_rig, [40, 2000, 10, 20, 30, 40]);
    let _old_map = dp8_build(&mut old_rig, &mut old_ex, &old_batch, 7);
    let old_layout = BlockSlotLayout::new(&dp8_shape());
    assert_eq!(old_layout.mixed_step_split_slot(0, 0), None);
}

/// A DP8 batch with `per_replica` decode rows of `cache` cached tokens each,
/// on the replicas that hold them.
fn dp8_rows(rig: &mut Rig, per_replica: &[usize; 8], cache: usize, base: u64) -> ReadyBatch {
    let rows: Vec<Vec<Row>> = per_replica
        .iter()
        .enumerate()
        .map(|(replica, &n)| {
            (0..n)
                .map(|i| {
                    Row::decode(
                        base + u64::try_from(replica * 100 + i).expect("id fits u64"),
                        cache,
                    )
                    .on(u32::try_from(replica).expect("replica fits u32"))
                })
                .collect()
        })
        .collect();
    let per: Vec<&[Row]> = rows.iter().map(Vec::as_slice).collect();
    rig.batch_dp(&per)
}

/// Above two replicas a captured step pads every replica to the widest's
/// rows and sizes its split-K uniformly, so one capture keys every batch
/// whose widest replica is that width, whatever the mix: two batches whose
/// replicas differ pad to the same shape, and the second mix's warmup finds
/// the first's capture instead of building its own.
#[test]
fn a_padded_capture_keys_one_shape_across_differing_replica_widths() {
    let mut rig = dp8_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_graph_recording();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    // DP8 defaults padding on; pin it so the env cannot flip the test.
    ex.padding = ReplicaPadding::On((0..8).map(crate::dp_spec::pad_scratch_id).collect());
    ex.completion_flag = Some(0x1000);
    // Four rows on replica 0, none anywhere else: the widest replica is 4.
    let wide = dp8_rows(&mut rig, &[4, 0, 0, 0, 0, 0, 0, 0], 40, 1);
    // One row on replica 0 and four on replica 4: the same widest, a
    // different mix, with fresh request ids.
    let mixed = dp8_rows(&mut rig, &[1, 0, 0, 0, 4, 0, 0, 0], 40, 1_000);
    let pad = |b: &ReadyBatch| {
        let inputs = SpecStepInputs {
            batch_size: b.batch_size(),
            k: 7,
            next_k: 7,
            draft_tokens: smallvec![(0..7).collect::<SmallVec<[i64; 4]>>(); b.batch_size()],
            sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(b),
            per_row: None,
        };
        ex.padded(b, &inputs)
            .expect("the adapter pads a width-one decode at DP8")
    };
    let wide_padded = pad(&wide);
    let mixed_padded = pad(&mixed);
    assert_eq!(wide_padded.batch.batch_size(), 4 * 8);
    assert_eq!(mixed_padded.batch.batch_size(), 4 * 8);
    assert_eq!(
        mixed_padded.batch.data_parallel_splits.as_slice(),
        [0, 4, 8, 12, 16, 20, 24, 28, 32],
        "every replica grown to the widest"
    );
    // The unpadded batches disagree, so only the padding collapses them.
    assert_ne!(shape_of(&ex, &wide, 7), shape_of(&ex, &mixed, 7));
    let padded_shape = staged_shape(&ex, &wide_padded.batch, 7, true);
    assert_eq!(
        padded_shape,
        staged_shape(&ex, &mixed_padded.batch, 7, true),
        "both mixes pad to one uniform shape"
    );
    assert!(
        ex.warmup_spec_capture(&mut rig.rt, &wide, 7).engaged(),
        "the wide mix captures"
    );
    assert_eq!(ex.captured.len(), 1);
    assert_eq!(
        ex.captured[0].shape.shape, padded_shape,
        "the capture keys the padded shape"
    );
    assert!(
        ex.warmup_spec_capture(&mut rig.rt, &mixed, 7).engaged(),
        "the second mix engages"
    );
    assert_eq!(
        ex.captured.len(),
        1,
        "one padded shape keys both mixes; the second finds the first's capture"
    );
}

/// The DP boot targets key what the claims that buy them stage, so a
/// capture bought at one covers every claim whose rows sit inside its run:
/// a claim inside the run engages without minting a new graph, and the next
/// run's claim mints its own. The engine ladder's global-batch builds keyed
/// partition buckets no per-replica serving step ever asked for.
#[test]
fn dp8_boot_targets_capture_the_runs_serving_claims_key() {
    let mut rig = dp8_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_graph_recording();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    ex.completion_flag = Some(0x1000);

    let targets = crate::unified_test_rig::planned_targets(&ex, 64, SM_COUNT, 7, 8192)
        .expect("the DP adapter nominates its own targets");
    // The bottom run of every width first; width 1's is the first target.
    let (b, bottom) = targets[0];
    assert_eq!(b, 8, "width 1's global batch is one row per replica");
    assert_eq!(bottom, 1007, "the bottom run's build stays inside np 1");

    let buy = |ex: &mut BlockSpecStepExecutor, rig: &mut Rig, b: usize, c: usize| -> bool {
        let (batch, held) = crate::executor::claim_spec_capture_batch(&rig.kv, b, c)
            .expect("the pool holds the claim");
        rig.kv.apply_step_ops(&mut rig.rt, &batch.kv_steps);
        let engaged = ex.warmup_spec_capture(&mut rig.rt, &batch, 7).engaged();
        crate::unified_warmup::release(&rig.kv, &held);
        engaged
    };
    assert!(buy(&mut ex, &mut rig, b, bottom), "the bottom run captures");
    assert_eq!(ex.spec_captured_count(), 1);
    // A serving claim well inside the same run engages on the same shape
    // without minting another graph.
    assert!(buy(&mut ex, &mut rig, b, 400), "the in-run claim engages");
    assert_eq!(
        ex.spec_captured_count(),
        1,
        "the bottom capture covers every claim inside its run",
    );
    // The next run up needs its own graph, and so does the next width.
    assert!(buy(&mut ex, &mut rig, b, 1100), "the next run captures");
    assert_eq!(ex.spec_captured_count(), 2);
    assert!(buy(&mut ex, &mut rig, 16, bottom), "width 2 captures");
    assert_eq!(ex.spec_captured_count(), 3);
}

/// With padding off, a warmup claim keys each replica's split-K from its
/// own rows' reach, so the claim puts the shape's length on every
/// non-empty replica's first row: a serving batch whose replicas hold real
/// contexts at that length keys the same capture, where the claim that left
/// the length on row 0 alone keyed the other replicas at a one-page reach
/// no serving step matches.
#[test]
fn an_unpadded_dp_capture_keys_the_reach_serving_steps_key() {
    let mut rig = dp8_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_graph_recording();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    ex.completion_flag = Some(0x1000);
    // DP8 defaults padding on; the unpadded keying rule is the opt-out's.
    ex.padding = ReplicaPadding::Off;

    // One row on each of four replicas at cached 2400 and at 2100: both sit
    // in the same split-K run, 4 partitions at 4 heads over 148 SMs.
    let capture = dp8_rows(&mut rig, &[1, 1, 1, 1, 0, 0, 0, 0], 2400, 1);
    let serving = dp8_rows(&mut rig, &[1, 1, 1, 1, 0, 0, 0, 0], 2100, 1_000);
    assert!(
        ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged(),
        "the claim captures"
    );
    assert_eq!(ex.captured.len(), 1);
    let shape = shape_of(&ex, &serving, 7);
    assert_eq!(
        shape, ex.captured[0].shape.shape,
        "a serving batch inside the run keys the capture",
    );
    let reach = ex.reach(&serving, 7);
    assert_eq!(ex.replay_index(&serving, &shape, reach), Some(0));
    // A shorter serving batch falls in an earlier split-K run and runs
    // eager rather than replaying the 4-partition graph.
    let short = dp8_rows(&mut rig, &[1, 1, 1, 1, 0, 0, 0, 0], 900, 10_000);
    assert_ne!(shape_of(&ex, &short, 7), ex.captured[0].shape.shape);
    assert_eq!(
        ex.replay_index(&short, &shape_of(&ex, &short, 7), reach),
        None
    );
}

/// A padded DP batch grown from a real batch with an EMPTY replica: padding
/// fills that replica too, so the replay key must carry the shared padded count
/// in every replica's slot, empty ones included. An empty replica's own record
/// sizes for no rows, so a key read off the records would carry a smaller count
/// there and miss the capture the boot sweep pre-built for the padded tuple.
#[test]
fn a_padded_key_stamps_the_shared_count_into_an_empty_replica() {
    let mut rig = dp8_rig();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    // DP8 defaults padding on; pin it so the env cannot flip the test.
    ex.padding = ReplicaPadding::On((0..8).map(crate::dp_spec::pad_scratch_id).collect());

    // One row on each of replicas 0 and 4; the other six are empty. The cache
    // is deep enough (one key chunk per 512 keys) that the widest replica's
    // split is above one, which is where an empty replica's own count — sized
    // for no rows — diverges from the shared one.
    let mixed = dp8_rows(&mut rig, &[1, 0, 0, 0, 1, 0, 0, 0], 4_000, 20_000);
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        (0..mixed.batch_size()).map(|_| smallvec![0; 7]).collect();
    let step = BlockStepInputs {
        batch_size: mixed.batch_size(),
        draft_width: 7,
        logits_slots: block_logits_slots(7),
        draft_tokens: &drafts,
        sampling: &GemmaMtpSpecStepExecutor::sampling_params_from_batch(&mixed),
        reach_margin: 0,
        padded_replicas: false,
    };
    let inputs = SpecStepInputs {
        batch_size: mixed.batch_size(),
        k: 7,
        next_k: 7,
        draft_tokens: smallvec![(0..7).collect::<SmallVec<[i64; 4]>>(); mixed.batch_size()],
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&mixed),
        per_row: None,
    };
    let padded = ex
        .padded(&mixed, &inputs)
        .expect("the adapter pads a width-one decode at DP8");
    let (shape, pads) = ex.replay_shape(&step, &mixed, super::tests::cache_of(&ex));
    assert!(pads, "padding serves a width-one decode");
    assert_eq!(
        shape,
        staged_shape(&ex, &padded.batch, 7, true),
        "the key is the padded batch's own staged shape",
    );
    // Every replica's key slot is the shared count, empty ones included, and
    // at least one record's is above one — where an empty replica's own count
    // (sized for no rows) diverges from the shared one.
    let mut above_one = false;
    for partitions in &shape.partitions {
        let shared = partitions[0];
        above_one |= shared > 1;
        assert_eq!(
            partitions[..8],
            [shared; 8],
            "every replica, empty included"
        );
    }
    assert!(above_one, "the case only bites above one partition");
}

/// The DP export stages the bytes and keys it staged before its records were
/// read off the KV layer, padded or not: each replica's own count, the padded
/// step's one aligned shape on every non-empty replica, and the replay key's
/// shared count, over mixes that leave replicas empty, hold rows past several
/// split-K chunks, and feed the step in flight — with the cache's own fed
/// margin unset and set to the `k + 1` overlap sets, which a block reach
/// already counts. The reference is the parent's code rebuilt
/// ([`super::tests::legacy_records`]). No block-spec registry entry serves
/// data-parallel attention, so this is the DP export's fixture.
#[test]
#[allow(clippy::too_many_lines)]
fn the_dp_export_stages_the_bytes_and_keys_it_staged_before() {
    let mut rig = dp8_rig();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    ex.padding = ReplicaPadding::On((0..8).map(crate::dp_spec::pad_scratch_id).collect());
    // The last mix sits each replica just under a 512-key multiple, where a
    // count sized past the block reach (the cache's fed margin counted twice)
    // lands in the next chunk.
    let mixes: [([usize; 8], [usize; 8]); 6] = [
        ([1, 0, 0, 0, 1, 0, 0, 0], [4_000, 0, 0, 0, 300, 0, 0, 0]),
        (
            [3, 1, 2, 0, 4, 1, 1, 2],
            [100, 7_000, 2_500, 0, 513, 1_025, 6_000, 40],
        ),
        (
            [2, 2, 2, 2, 2, 2, 2, 2],
            [511, 512, 1_024, 2_048, 3_000, 4_096, 5_000, 7_500],
        ),
        ([1, 1, 1, 1, 1, 1, 1, 1], [7_000; 8]),
        ([4, 0, 0, 0, 0, 0, 0, 1], [1_500, 0, 0, 0, 0, 0, 0, 6_500]),
        (
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1_004, 1_014, 2_040, 2_044, 1_004, 1_014, 4_084, 4_092],
        ),
    ];
    let mut base = 30_000u64;
    let mut compared = 0;
    let mut above_one = false;
    for (per_replica, cache) in mixes {
        let rows: Vec<Vec<Row>> = per_replica
            .iter()
            .enumerate()
            .map(|(replica, &n)| {
                (0..n)
                    .map(|i| {
                        base += 1;
                        Row::decode(base, cache[replica] + i).on(replica as u32)
                    })
                    .collect()
            })
            .collect();
        let per: Vec<&[Row]> = rows.iter().map(Vec::as_slice).collect();
        let batch = rig.batch_dp(&per);
        for (k, reach_margin, fed) in [(7, 0, 0), (7, 8, 0), (7, 8, 8), (3, 4, 4), (3, 0, 4)] {
            super::tests::cache_of(&ex).set_fed_margin(fed);
            let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
                (0..batch.batch_size()).map(|_| smallvec![0; k]).collect();
            let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
            let step = BlockStepInputs {
                batch_size: batch.batch_size(),
                draft_width: k,
                logits_slots: k + 1,
                draft_tokens: &drafts,
                sampling: &sampling,
                reach_margin,
                padded_replicas: false,
            };
            let mut shared_counts = Vec::new();
            for record in 0..ex.shape.kv_records.len() {
                for equalised in [false, true] {
                    let staged: Vec<_> = ex
                        .replica_records_with(
                            &step,
                            &batch,
                            super::tests::cache_of(&ex),
                            record,
                            equalised,
                        )
                        .into_iter()
                        .map(|r| (r.dispatch, r.draft_dispatch, r.max_lengths))
                        .collect();
                    let (legacy, shared) = super::tests::legacy_records(
                        &ex,
                        &dp8_model(),
                        &step,
                        &batch,
                        record,
                        equalised,
                        SM_COUNT,
                    );
                    assert_eq!(
                        staged, legacy,
                        "{per_replica:?} at {cache:?}, k {k}, margin {reach_margin}, \
                         fed {fed}, record {record}, padded {equalised}",
                    );
                    if equalised {
                        above_one |= shared > 1;
                        shared_counts.push(usize::try_from(shared).unwrap());
                    }
                    compared += 1;
                }
            }
            let (shape, pads) = ex.replay_shape(&step, &batch, super::tests::cache_of(&ex));
            assert!(pads, "padding serves a width-one decode");
            for (record, partitions) in shape.partitions.iter().enumerate() {
                assert_eq!(
                    partitions[..8],
                    [shared_counts[record]; 8],
                    "{per_replica:?}: record {record}'s replay key",
                );
            }
        }
    }
    super::tests::cache_of(&ex).set_fed_margin(0);
    assert_eq!(compared, 6 * 5 * ex.shape.kv_records.len() * 2);
    assert!(
        above_one,
        "a padded count above one is where the spread bites"
    );
}

/// The padded replay key derives from the real batch alone, so an eager
/// step never builds the padded batch to learn its key: `replay_shape`
/// agrees with the padded step's own staged shape where padding serves,
/// and with the real batch's where it cannot.
#[test]
fn the_padded_replay_key_derives_from_the_real_batch() {
    let mut rig = dp8_rig();
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    // DP8 defaults padding on; pin it so the env cannot flip the test.
    ex.padding = ReplicaPadding::On((0..8).map(crate::dp_spec::pad_scratch_id).collect());

    // A width-one decode: the padded key, derived from the real batch.
    let mixed = dp8_rows(&mut rig, &[1, 0, 0, 0, 4, 0, 0, 0], 40, 1);
    let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        (0..mixed.batch_size()).map(|_| smallvec![0; 7]).collect();
    let step = BlockStepInputs {
        batch_size: mixed.batch_size(),
        draft_width: 7,
        logits_slots: block_logits_slots(7),
        draft_tokens: &drafts,
        sampling: &GemmaMtpSpecStepExecutor::sampling_params_from_batch(&mixed),
        reach_margin: 0,
        padded_replicas: false,
    };
    let inputs = SpecStepInputs {
        batch_size: mixed.batch_size(),
        k: 7,
        next_k: 7,
        draft_tokens: smallvec![(0..7).collect::<SmallVec<[i64; 4]>>(); mixed.batch_size()],
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&mixed),
        per_row: None,
    };
    let padded = ex
        .padded(&mixed, &inputs)
        .expect("the adapter pads a width-one decode at DP8");
    let (shape, pads) = ex.replay_shape(&step, &mixed, super::tests::cache_of(&ex));
    assert!(pads, "padding serves a width-one decode");
    assert_eq!(
        shape,
        staged_shape(&ex, &padded.batch, 7, true),
        "the real batch carries the padded key",
    );
    // A context step's rows are prefill chunks, which padding cannot serve:
    // the key is the real batch's own.
    let mut prefilling = mixed;
    for seq in &mut prefilling.sequences {
        seq.active_tokens = smallvec![7, 7];
        seq.is_prefilling = true;
    }
    let (shape, pads) = ex.replay_shape(&step, &prefilling, super::tests::cache_of(&ex));
    assert!(!pads, "padding cannot serve a context step");
    assert_eq!(shape, shape_of(&ex, &prefilling, 7));
}

/// Two decode rows on replicas 0 and 5 of the DP8 rig; the other six
/// replicas run empty.
fn dp8_two_replica_batch(rig: &mut Rig) -> ReadyBatch {
    let rows = [Row::decode(1, 300).on(0), Row::decode(2, 300).on(5)];
    let per_replica: [&[Row]; 8] = [&rows[..1], &[], &[], &[], &[], &rows[1..], &[], &[]];
    rig.batch_dp(&per_replica)
}

/// Three decode rows over two replicas — two on replica 0, one on replica
/// 5, the other six replicas empty — with `swap` trading the replica-0
/// rows' global order. Every row stays on its own replica, as a batch the
/// engine runs keeps them.
fn dp8_three_row_batch(rig: &mut Rig, swap: bool) -> ReadyBatch {
    let mut rows = [
        Row::decode(1, 300).on(0),
        Row::decode(2, 300).on(0),
        Row::decode(3, 300).on(5),
    ];
    if swap {
        rows.swap(0, 1);
    }
    let per_replica: [&[Row]; 8] = [&rows[..2], &[], &[], &[], &[], &rows[2..], &[], &[]];
    rig.batch_dp(&per_replica)
}

/// Outputs of `rows` rows at K 7: no test retires a step that launched more
/// rows than this, or its readback would read past them.
fn dp8_overlap_rig(rows: usize) -> Rig {
    let mut rig = dp8_rig();
    rig.rt = std::mem::take(&mut rig.rt)
        .with_execute_recording()
        .with_graph_recording()
        .with_completion_flags()
        .with_scalar_recording();
    for (name, id, len) in [
        ("output0", 7_001_u32, rows),
        ("output1", 7_002, rows),
        ("output2", 7_003, rows * 7),
    ] {
        rig.rt.set_map_lookup(name, id);
        let values: Vec<i64> = match name {
            "output0" => vec![1; rows],
            "output1" => (40..40 + rows as i64).collect(),
            _ => (0..(len) as i64).collect(),
        };
        rig.rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: values.len(),
                data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
    }
    rig
}

/// The feed a DP8 fed launch wires: the destination order the TP build
/// shares — tokens, drafts, every group's lengths per device — then the
/// previous step's three outputs, the row map, and the launched batch's
/// replica bounds the per-device increments are sliced by.
#[test]
fn a_fed_dp8_step_wires_the_replica_bounds_and_pads() {
    let mut rig = dp8_overlap_rig(8);
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    // DP8 defaults padding on; pin it so the env cannot flip the test.
    ex.padding = ReplicaPadding::On((0..8).map(crate::dp_spec::pad_scratch_id).collect());
    ex.capture_for_fed_steps(true);
    // Warmup captures the padded shape a fed verify replays.
    let warm = dp8_two_replica_batch(&mut rig);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &warm, 7).engaged());
    assert_eq!(ex.captured.len(), 1);
    let b = dp8_two_replica_batch(&mut rig);
    let first = launch(&mut rig, &mut ex, &b, None);
    let second = launch(&mut rig, &mut ex, &b, Some(&*first));

    // The unfed launch wired no feed; the fed one wires the DP build's
    // `2 + 3 x 8` destinations, four feed inputs and the replica bounds.
    let total_slots = BlockSlotLayout::new(&dp8_shape()).total_slots;
    let feeds: Vec<_> = rig
        .rt
        .create_input_map_calls()
        .into_iter()
        .filter(|c| c.num_slots != total_slots)
        .collect();
    assert_eq!(feeds.len(), 1);
    assert_eq!(feeds[0].num_slots, 2 + GROUPS * 8 + 4 + 1);
    // The launched batch is the padded one: one row per replica, so the
    // bounds run 0..8 and each device's slice is its replica's row.
    let splits = i64s_of(&last_scalar(&rig, 2 + GROUPS * 8 + 4));
    assert_eq!(splits, (0..=8_i64).collect::<Vec<_>>());
    // Both steps launched padded, at their real rows 0 and 5.
    let second_state = in_flight(&*second);
    assert_eq!(second_state.rows, [0, 5]);
    assert_eq!(second_state.launched_rows, 8);
    assert!(second_state.key.is_some(), "the fed step replayed");
    let first_state = in_flight(&*first);
    assert_eq!(first_state.rows, [0, 5]);
    assert_eq!(first_state.launched_rows, 8);

    // The row map the feed read, as the fake captured the upload: both
    // steps padded at their real rows 0 and 5, so each real row keeps its
    // padded row and every padding row maps to none, this step's launched
    // count — the eight-element translation the two-row real-row map the
    // retire remaps through could not feed.
    let maps = uploads_of(&rig, "_block_spec_prev_to_curr");
    assert_eq!(maps.len(), 1, "the fed launch uploaded its row map");
    assert_eq!(
        (maps[0].shape.as_slice(), maps[0].dtype),
        ([8].as_slice(), Dtype::Int64),
        "an entry per launched row"
    );
    assert_eq!(i64s_of(&maps[0].src), [0, 8, 8, 8, 8, 5, 8, 8]);

    // The retires follow the pipeline's order — step N retires before
    // step N+2 launches — so the first retire reports its real rows out of
    // the padded outputs, and the fed retire then maps the drafts the feed
    // scattered, in real rows.
    ex.retire_overlap(&mut rig.rt, first).expect("retires");
    let _third = launch(&mut rig, &mut ex, &b, Some(&*second));
    let (outputs, verified) = ex.retire_overlap(&mut rig.rt, second).expect("retires");
    assert_eq!(outputs.next_tokens.as_slice(), [40, 45]);
    assert_eq!(outputs.num_accepted.as_slice(), [1, 1]);
    assert_eq!(verified.batch_size, 2);
    // The previous step's real rows sit at its padded rows 0 and 5, so its
    // draft row 0 (padded row 0) and row 5 land on this step's real rows.
    let want: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![(0..7).collect(), (35..42).collect()];
    assert_eq!(
        verified.draft_tokens, want,
        "the fed step verified the previous step's padded-row drafts at its \
         real rows"
    );
}

/// An eager step in flight feeding a padded one translates the fed row map
/// through both steps' padding. The eager step's real rows are its launched
/// rows; the padded step's sit at its padded ones, so the uploaded map
/// carries the current step's padded rows — replica 5's row at 10, not at
/// its real row 2. The steps' real-row order also changed, the two rows on
/// replica 0 trading places, so the map disagrees with an identity
/// translation, while the retire still remaps the verified drafts through
/// the real-row map.
#[test]
fn an_eager_to_padded_dp8_launch_translates_the_row_map_through_both_steps() {
    let mut rig = dp8_overlap_rig(16);
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    // DP8 defaults padding on; pin it so the env cannot flip the test.
    ex.padding = ReplicaPadding::On((0..8).map(crate::dp_spec::pad_scratch_id).collect());
    ex.capture_for_fed_steps(true);
    // No capture exists yet, so the first step runs eager.
    let first_batch = dp8_three_row_batch(&mut rig, false);
    let first = launch_mapped(&mut rig, &mut ex, &first_batch, None, &[0, 1, 2]);
    let first_state = in_flight(&*first);
    assert!(first_state.key.is_none(), "no capture existed to replay");
    assert_eq!(first_state.rows, [0, 1, 2]);
    assert_eq!(first_state.launched_rows, 3);
    // Warmup captures the same mix's padded shape, so the fed step replays
    // it and pads: every replica grown to the widest's two rows.
    let warm = dp8_three_row_batch(&mut rig, false);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &warm, 7).engaged());
    // The fed step reorders the rows within replica 0 — the previous
    // rows 0 and 1 trade places — while replica 5's row keeps its real row.
    let second_batch = dp8_three_row_batch(&mut rig, true);
    let second = launch_mapped(&mut rig, &mut ex, &second_batch, Some(&*first), &[1, 0, 2]);
    let second_state = in_flight(&*second);
    assert!(second_state.key.is_some(), "the fed step replayed");
    assert_eq!(second_state.rows, [0, 1, 10]);
    assert_eq!(second_state.launched_rows, 16);

    // The uploaded map, over the eager step's three launched rows: each of
    // the previous step's rows lands at the current step's padded row of
    // the request it continues as — the reordered replica-0 rows at 1 and
    // 0, replica 5's at its padded row 10 — not at the real-row map
    // [1, 0, 2] the retire remaps through.
    let maps = uploads_of(&rig, "_block_spec_prev_to_curr");
    assert_eq!(maps.len(), 1, "the fed launch uploaded its row map");
    assert_eq!(
        (maps[0].shape.as_slice(), maps[0].dtype),
        ([3].as_slice(), Dtype::Int64),
        "an entry per previous launched row"
    );
    assert_eq!(i64s_of(&maps[0].src), [1, 0, 10]);

    // The retire reads the padded step's real rows back out of its
    // outputs, then remaps the drafts the previous step verified through
    // the real-row order — the untranslated map. A third step launches
    // between the retires, as the pipeline's order runs it.
    let (first_out, _) = ex.retire_overlap(&mut rig.rt, first).expect("retires");
    assert_eq!(first_out.next_tokens.as_slice(), [40, 41, 42]);
    let third_batch = dp8_three_row_batch(&mut rig, false);
    let _third = launch_mapped(&mut rig, &mut ex, &third_batch, Some(&*second), &[1, 0, 2]);
    let (outputs, verified) = ex.retire_overlap(&mut rig.rt, second).expect("retires");
    assert_eq!(outputs.next_tokens.as_slice(), [40, 41, 50]);
    let want: SmallVec<[SmallVec<[i64; 4]>; 32]> =
        smallvec![(7..14).collect(), (0..7).collect(), (14..21).collect()];
    assert_eq!(
        verified.draft_tokens, want,
        "the retire remapped the previous step's drafts through the real rows"
    );
}

/// With padding off the same launch runs unpadded: the destinations hold
/// each device's real rows, so the bounds it wires are the batch's own
/// splits, not the padded equal widths.
#[test]
fn an_unpadded_dp8_step_wires_the_batchs_own_replica_bounds() {
    let mut rig = dp8_overlap_rig(8);
    let mut ex = dp8_adapter(&rig);
    ep_tail(&mut rig, &mut ex);
    ex.padding = ReplicaPadding::Off;
    ex.capture_for_fed_steps(true);
    let warm = dp8_two_replica_batch(&mut rig);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &warm, 7).engaged());
    let b = dp8_two_replica_batch(&mut rig);
    let first = launch(&mut rig, &mut ex, &b, None);
    let second = launch(&mut rig, &mut ex, &b, Some(&*first));

    let total_slots = BlockSlotLayout::new(&dp8_shape()).total_slots;
    let feeds: Vec<_> = rig
        .rt
        .create_input_map_calls()
        .into_iter()
        .filter(|c| c.num_slots != total_slots)
        .collect();
    assert_eq!(feeds.len(), 1);
    assert_eq!(feeds[0].num_slots, 2 + GROUPS * 8 + 4 + 1);
    let splits = i64s_of(&last_scalar(&rig, 2 + GROUPS * 8 + 4));
    assert_eq!(splits, [0, 1, 1, 1, 1, 1, 2, 2, 2]);
    let state = in_flight(&*second);
    assert_eq!(state.rows, [0, 1]);
    assert_eq!(state.launched_rows, 2);
}

/// The block adapter takes prompt rows for an attention-only entry.
#[test]
fn the_block_adapter_takes_prompt_rows_for_attention_only_entries() {
    use crate::spec_runtime::PromptRows;

    let attention = engine_core::test_models::windowed_full_hybrid();
    assert_eq!(
        BlockSpecStepExecutor::prompt_rows(&attention),
        PromptRows::Taken
    );
}

/// One layout under the shared mixed verify suite: the entry, the device
/// count its export spans, and, for a data-parallel export, its attention
/// replicas and replica padding.
struct BlockLayout {
    entry: &'static str,
    devices: u32,
    replicas: u32,
    padded: bool,
}

/// Laguna S-2.1's groups sharded over two devices.
const TP2_LAYOUT: BlockLayout = BlockLayout {
    entry: LAGUNA,
    devices: 2,
    replicas: 1,
    padded: false,
};

/// Laguna S-2.1's served layout, one device.
const LAGUNA_TP1_LAYOUT: BlockLayout = BlockLayout {
    entry: LAGUNA,
    devices: 1,
    replicas: 1,
    padded: false,
};

/// The synthetic EP8/DP8 export ([`dp8_model`]); its entry is Laguna's, whose
/// groups it serves.
const EP8_DP8_LAYOUT: BlockLayout = BlockLayout {
    entry: LAGUNA,
    devices: 8,
    replicas: 8,
    padded: true,
};

/// With padding off, a retained capture can key the mixed step's shape, so
/// only the width gate keeps the step off it.
const EP8_DP8_UNPADDED_LAYOUT: BlockLayout = BlockLayout {
    entry: LAGUNA,
    devices: 8,
    replicas: 8,
    padded: false,
};

impl crate::mixed_verify_conformance::Fixture for BlockLayout {
    type Adapter = BlockSpecStepExecutor;

    fn entry(&self) -> &'static str {
        self.entry
    }

    fn model(&self) -> ModelParams {
        engine_core::test_models::windowed_full_hybrid()
    }

    fn k(&self) -> usize {
        7
    }

    fn replicas(&self) -> u32 {
        self.replicas
    }

    fn devices_per_replica(&self) -> usize {
        usize::try_from(self.devices / self.replicas).expect("a layout's devices")
    }

    fn build(&self) -> (Self::Adapter, Rig) {
        let devices = usize::try_from(self.devices).unwrap();
        let mut rig = if self.replicas == 1 {
            tp_rig(self.entry, devices)
        } else {
            dp8_rig()
        };
        rig.rt = std::mem::take(&mut rig.rt)
            .with_execute_recording()
            .with_graph_recording()
            .with_completion_flags()
            .with_scalar_recording();
        let ex = if self.replicas == 1 {
            spec_adapter(&rig, self.entry, devices, 4)
        } else {
            let mut ex = dp8_adapter(&rig);
            ep_tail(&mut rig, &mut ex);
            // Pinned, so `MACH_BLOCK_SPEC_PAD_REPLICAS` cannot change the layout.
            ex.padding = if self.padded {
                ReplicaPadding::On((0..8).map(crate::dp_spec::pad_scratch_id).collect())
            } else {
                ReplicaPadding::Off
            };
            ex
        };
        (ex, rig)
    }

    fn serve_outputs(&self, rt: &FakeBridge, rows: usize) {
        let bytes = |v: &[i64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
        for (name, id, values) in [
            ("output0", 7_001_u32, vec![1_i64; rows]),
            ("output1", 7_002, vec![41; rows]),
            (
                "output2",
                7_003,
                (0..i64::try_from(rows * self.k()).unwrap()).collect(),
            ),
        ] {
            rt.set_map_lookup(name, id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Int64,
                    num_elements: values.len(),
                    data: bytes(&values),
                },
            );
        }
    }

    fn syncs_before_a_mixed_step(&self) -> usize {
        0
    }

    fn device_contexts(&self, ex: &Self::Adapter, rig: &Rig, from: usize) -> Option<Vec<i32>> {
        let base = BlockSlotLayout::new(&ex.shape).batch_context_lengths?;
        let wired = &rig.rt.wire_scalar_slot_values()[from..];
        Some(
            (0..usize::try_from(self.devices).expect("a layout's device count"))
                .map(|device| {
                    let (_, bytes) = wired
                        .iter()
                        .rfind(|(slot, _)| *slot == base + device)
                        .expect("a context per device");
                    i32::from_ne_bytes(bytes[..4].try_into().unwrap())
                })
                .collect(),
        )
    }

    fn context_block(&self) -> usize {
        BLOCK
    }

    fn launch_mapping(&self) -> Option<&'static [i64]> {
        Some(&[0, 1])
    }

    fn launched_rows(&self, ex: &Self::Adapter, real: usize) -> usize {
        // A padded captured step widens every replica to the widest one.
        if matches!(ex.padding, ReplicaPadding::On(_)) {
            real * usize::try_from(self.replicas).unwrap()
        } else {
            real
        }
    }

    fn launches(&self, ex: &Self::Adapter) -> usize {
        usize::try_from(ex.launches).unwrap()
    }
}

mod conformance_tp2 {
    use super::TP2_LAYOUT;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        TP2_LAYOUT;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_laguna_tp1 {
    use super::LAGUNA_TP1_LAYOUT;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        LAGUNA_TP1_LAYOUT;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_ep8_dp8 {
    use super::EP8_DP8_LAYOUT;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        EP8_DP8_LAYOUT;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        plans_each_replicas_live_context,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_ep8_dp8_unpadded {
    use super::EP8_DP8_UNPADDED_LAYOUT;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        EP8_DP8_UNPADDED_LAYOUT;
        a_mixed_step_runs_eager,
    );
}

/// A sampled mixed step stages each row's own seed, temperature, top-k and
/// top-p, the prompt rows' beside the decode rows', and bounds the batch's
/// top-k and top-p over every row, whichever row kind holds the extremes.
#[test]
fn a_sampled_mixed_step_stages_each_rows_own_sampling() {
    use crate::mixed_verify_conformance::Fixture;

    let layouts = [&TP2_LAYOUT, &LAGUNA_TP1_LAYOUT, &EP8_DP8_LAYOUT];
    for (layout, prompt_extremes) in layouts.into_iter().flat_map(|l| [(l, true), (l, false)]) {
        let (mut ex, mut rig) = layout.build();
        let (mut mixed, _) = crate::mixed_verify_conformance::mixed_verify_batch(layout, &mut rig);
        let rows = mixed.batch_size();
        for (n, seq) in (1_u8..).zip(mixed.sequences.iter_mut()) {
            let row = &mut seq.sampling;
            row.seed = 100 + u64::from(n);
            row.temperature = 0.25 * f32::from(n);
            row.top_k = 10 * i64::from(n);
            row.top_p = 1.0 - 0.05 * f32::from(n);
            if seq.is_prefilling == prompt_extremes {
                (row.top_k, row.top_p) = (1_000, 0.125);
            }
        }
        assert!(mixed.sequences.iter().any(|seq| seq.is_prefilling));
        let k = layout.k();
        let inputs = crate::mixed_verify_conformance::verify_inputs(&mut mixed, k, k);
        layout.serve_outputs(&rig.rt, rows);
        ex.execute_step(&inputs, &mixed, &mut rig.rt)
            .expect("the mixed step runs");

        let slots = BlockSlotLayout::new(&ex.shape);
        let staged = |slot: usize| {
            let wired = rig.rt.wire_slot_calls();
            let tensor = wired.iter().rfind(|w| w.slot_idx == slot).expect("wired");
            rig.rt.device_bytes_id(tensor.tensor_id.expect("a tensor"))
        };
        let per_row = |field: fn(&engine_core::SamplerConfig) -> Vec<u8>| -> Vec<u8> {
            mixed
                .sequences
                .iter()
                .flat_map(|s| field(&s.sampling))
                .collect()
        };
        let what = layout.entry;
        assert_eq!(
            staged(slots.seed),
            per_row(|p| p.seed.to_ne_bytes().to_vec()),
            "{what}"
        );
        assert_eq!(
            staged(slots.temperature),
            per_row(|p| p.temperature.to_ne_bytes().to_vec()),
            "{what}"
        );
        assert_eq!(
            staged(slots.top_k),
            per_row(|p| p.top_k.to_ne_bytes().to_vec()),
            "{what}"
        );
        assert_eq!(
            staged(slots.top_p),
            per_row(|p| p.top_p.to_ne_bytes().to_vec()),
            "{what}"
        );
        assert_eq!(i64s_of(&last_scalar(&rig, slots.max_k)), [1_000], "{what}");
        assert_eq!(
            last_scalar(&rig, slots.min_top_p),
            0.125_f32.to_ne_bytes(),
            "{what}"
        );
    }
}

/// Distinct outputs per launched row, so a retire that reads a padding row
/// returns the wrong token and count.
fn serve_row_outputs(rt: &FakeBridge, rows: usize) {
    let rows = i64::try_from(rows).unwrap();
    for (name, id, values) in [
        ("output0", 7_001_u32, (0..rows).map(|i| 1 + i % 7).collect()),
        ("output1", 7_002, (40..40 + rows).collect::<Vec<i64>>()),
        ("output2", 7_003, (0..rows * 7).collect()),
    ] {
        rt.set_map_lookup(name, id);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: values.len(),
                data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
    }
}

/// A synchronous mixed step between two decode launches on a capture leaves
/// the next launch replaying it, padded when padding is on, and its retire
/// returns only the real rows, each from its own launched row.
#[test]
fn a_replayed_launch_after_a_synchronous_mixed_step_retires_its_real_rows() {
    use crate::mixed_verify_conformance::Fixture;

    for (layout, launched, real_rows) in [
        (&EP8_DP8_LAYOUT, 8, [0_usize, 5]),
        (&EP8_DP8_UNPADDED_LAYOUT, 2, [0, 1]),
        (&TP2_LAYOUT, 2, [0, 1]),
        (&LAGUNA_TP1_LAYOUT, 2, [0, 1]),
    ] {
        let (mut ex, mut rig) = layout.build();
        ex.capture_for_fed_steps(true);
        let decode = |rig: &mut Rig| {
            if layout.replicas == 1 {
                return rig.batch(&[Row::decode(21, 300), Row::decode(22, 300)]);
            }
            let rows = [Row::decode(21, 300).on(0), Row::decode(22, 300).on(5)];
            let per_replica: [&[Row]; 8] = [&rows[..1], &[], &[], &[], &[], &rows[1..], &[], &[]];
            rig.batch_dp(&per_replica)
        };
        let warm = decode(&mut rig);
        assert!(ex.warmup_spec_capture(&mut rig.rt, &warm, 7).engaged());
        let b = decode(&mut rig);
        let want_tokens: Vec<i64> = real_rows.iter().map(|&r| 40 + r as i64).collect();
        let want_accepted: Vec<u32> = real_rows.iter().map(|&r| 1 + r as u32 % 7).collect();

        serve_row_outputs(&rig.rt, launched);
        let first = launch(&mut rig, &mut ex, &b, None);
        assert!(in_flight(&*first).key.is_some(), "the first launch replays");
        assert_eq!(in_flight(&*first).launched_rows, launched);
        let (outputs, _) = ex.retire_overlap(&mut rig.rt, first).expect("retires");
        assert_eq!(outputs.next_tokens.as_slice(), want_tokens);
        let launches = ex.launches;

        let (mixed, mixed_inputs) =
            crate::mixed_verify_conformance::mixed_verify_batch(layout, &mut rig);
        assert!(!crate::executor::rides_the_spec_overlap_chain(
            &mixed, false
        ));
        layout.serve_outputs(&rig.rt, mixed.batch_size());
        ex.execute_step(&mixed_inputs, &mixed, &mut rig.rt)
            .expect("the mixed step runs synchronously");
        assert_eq!(ex.launches, launches, "the mixed step launched nothing");

        serve_row_outputs(&rig.rt, launched);
        let second = launch(&mut rig, &mut ex, &b, None);
        let state = in_flight(&*second);
        assert!(
            state.key.is_some(),
            "the launch after the mixed step replays"
        );
        assert_eq!(state.launched_rows, launched);
        assert_eq!(state.rows, real_rows);
        assert_eq!(ex.launches, launches + 1);
        let (outputs, verified) = ex.retire_overlap(&mut rig.rt, second).expect("retires");
        assert_eq!(
            outputs.next_tokens.as_slice(),
            want_tokens,
            "{} on {} devices, padded: {}",
            layout.entry,
            layout.devices,
            layout.padded
        );
        assert_eq!(outputs.num_accepted.as_slice(), want_accepted);
        assert_eq!(verified.batch_size, 2);
    }
}

/// An overlapping rig whose bridge runs gated host tasks and hands out
/// page-locked pads, as the MAX bridge does, with a capture of
/// [`batch_at`]'s two decode rows on an adapter that pins its maps.
fn late_rig() -> (Rig, BlockSpecStepExecutor, ReadyBatch) {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt)
        .with_gated_host_tasks()
        .with_host_pad_copies();
    let mut ex = wired_adapter(&rig);
    ex.pin_captured_inputs(true);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    (rig, ex, b)
}

/// The words of the one capture's bitmask, which its replay copies from.
fn captured_bitmask(ex: &mut BlockSpecStepExecutor) -> Vec<u32> {
    ex.captured[0].payload.map.bitmask_words().to_vec()
}

/// Position `p` of row `r` in a bitmask of `K + 1 = 8` positions per row.
fn position(ex: &BlockSpecStepExecutor, words: &[u32], r: usize, p: usize) -> Vec<u32> {
    let packed = ex.sampleable.packed_len();
    let at = (r * 8 + p) * packed;
    words[at..at + packed].to_vec()
}

/// Grammar masks on both rows: one position each, one row fully masked.
fn grammar_masks(ex: &BlockSpecStepExecutor) -> SpecBitmaskRows {
    let packed = ex.sampleable.packed_len();
    let mut masks = vec![vec![None; 8]; 2];
    masks[0][0] = Some(vec![0b101]);
    masks[1][2] = Some(vec![0x5555_5555; packed]);
    masks[1][7] = Some(vec![0; packed]);
    masks
}

/// Overlap only takes gated masks on an engine that stages its maps' bitmask
/// in page-locked memory.
#[test]
fn the_adapter_takes_late_masks_only_when_it_pins_its_maps() {
    let rig = overlap_rig();
    let mut ex = wired_adapter(&rig);
    assert!(!ex.grammar_mask_gate());
    ex.pin_captured_inputs(true);
    assert!(ex.grammar_mask_gate());
}

/// The gate opens once, when its flag is allocated: only gate workers close
/// and reopen it after that, so no launch signals it.
#[test]
fn only_gate_workers_signal_the_bitmask_gate_after_boot() {
    let (mut rig, mut ex, b) = late_rig();
    let flag = ex.completion_flag.expect("allocated at warmup") as *mut c_void;
    assert_eq!(rig.rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
    let from = rig.rt.execution_order().len();
    let first = launch(&mut rig, &mut ex, &b, None);
    let mut late = b.clone();
    late.grammar_mask_gate = Some(Arc::new(GrammarMaskGate::default()));
    let _second = launch(&mut rig, &mut ex, &late, Some(&*first));
    let order = rig.rt.execution_order()[from..].to_vec();
    assert!(!order.contains(&"signal"), "{order:?}");
}

/// A step launched before its predecessor commits takes its masks after launch: its
/// launch queues a gate worker behind the step in flight, which writes the
/// masks the scheduler publishes into the bitmask the replay reads, then
/// reopens the gate. Nothing waits on the device.
#[test]
fn late_masks_land_in_the_replayed_bitmask_once_published() {
    let (mut rig, mut ex, b) = late_rig();
    let flag = ex.completion_flag.expect("allocated at warmup") as *mut c_void;
    let first = launch(&mut rig, &mut ex, &b, None);
    assert_eq!(rig.rt.run_host_tasks(), 0, "a plain step queues no worker");
    let baseline = captured_bitmask(&mut ex);

    let late = Arc::new(GrammarMaskGate::default());
    let mut next = b.clone();
    next.grammar_mask_gate = Some(Arc::clone(&late));
    let from = rig.rt.execution_order().len();
    let second = launch(&mut rig, &mut ex, &next, Some(&*first));
    assert_eq!(in_flight(&*second).key, in_flight(&*first).key);
    let order = rig.rt.execution_order()[from..].to_vec();
    assert!(!order.contains(&"synchronize"), "{order:?}");
    let worker = order.iter().position(|op| *op == "gated_task").unwrap();
    let replay = order.iter().position(|op| *op == "replay").unwrap();
    assert!(worker < replay, "{order:?}");
    assert_eq!(
        captured_bitmask(&mut ex),
        baseline,
        "nothing is published yet"
    );

    let masks = grammar_masks(&ex);
    assert!(late.publish(masks.clone()));
    assert_eq!(rig.rt.run_host_tasks(), 1);
    assert_eq!(rig.rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
    assert!(!late.abandoned());
    let words = captured_bitmask(&mut ex);
    assert_eq!(position(&ex, &words, 0, 0)[0], 0b101);
    assert!(position(&ex, &words, 0, 0)[1..].iter().all(|&w| w == 0));
    assert!(position(&ex, &words, 1, 7).iter().all(|&w| w == 0));
    assert_eq!(position(&ex, &words, 0, 1), position(&ex, &baseline, 0, 1));
    assert_eq!(position(&ex, &words, 1, 1), position(&ex, &baseline, 1, 1));

    // The published masks leave grammar rows behind, so the next plain step
    // on the capture restores the baseline, behind the step in flight.
    let third = launch(&mut rig, &mut ex, &b, Some(&*second));
    assert_eq!(rig.rt.run_host_tasks(), 1);
    assert_eq!(captured_bitmask(&mut ex), baseline);
    ex.retire_overlap(&mut rig.rt, first).expect("retires");
    ex.retire_overlap(&mut rig.rt, second).expect("retires");
    let fourth = launch(&mut rig, &mut ex, &b, Some(&*third));
    assert_eq!(rig.rt.run_host_tasks(), 0, "the baseline already holds");
    ex.retire_overlap(&mut rig.rt, third).expect("retires");
    ex.retire_overlap(&mut rig.rt, fourth).expect("retires");
}

/// Gated masks are the masks the synchronous path writes, only written later:
/// the bitmask a gate worker fills from published masks is word for word the
/// one a step that carried the same masks at launch replays, on a capture
/// and on the eager arm alike.
#[test]
fn late_masks_write_the_bitmask_the_synchronous_path_writes() {
    for captured in [true, false] {
        let setup = || {
            let (mut rig, mut ex, b) = late_rig();
            if !captured {
                ex.captured.evict(
                    &mut 0_u8,
                    crate::spec_capture::Eviction::ReleaseAll,
                    |_| false,
                    |_, unit, _| drop(unit),
                );
            }
            let first = launch(&mut rig, &mut ex, &b, None);
            (rig, ex, b, first)
        };
        let bitmask_of = |ex: &mut BlockSpecStepExecutor, step: &(dyn Any + Send)| {
            in_flight(step)
                .eager_inputs
                .as_ref()
                .map_or_else(|| captured_bitmask(ex), map_bitmask)
        };

        let (mut rig, mut ex, b, first) = setup();
        let mut eager = b.clone();
        eager.spec_bitmasks = Some(grammar_masks(&ex));
        let sync = launch(&mut rig, &mut ex, &eager, Some(&*first));
        rig.rt.run_host_tasks();
        let want = bitmask_of(&mut ex, &*sync);

        let (mut rig, mut ex, b, first) = setup();
        let late = Arc::new(GrammarMaskGate::default());
        let mut next = b.clone();
        next.grammar_mask_gate = Some(Arc::clone(&late));
        let step = launch(&mut rig, &mut ex, &next, Some(&*first));
        assert_eq!(in_flight(&*step).key.is_some(), captured);
        assert!(late.publish(grammar_masks(&ex)));
        assert_eq!(rig.rt.run_host_tasks(), 1);
        assert_eq!(bitmask_of(&mut ex, &*step), want, "captured: {captured}");
        assert_ne!(want, ex.sampleable.filled_rows(16));
    }
}

/// Masks abandoned before publication — the worker's wait expired, or a
/// failed launch or retire gave them up — leave the step on the baseline,
/// and the gate still opens.
#[test]
fn abandoned_late_masks_leave_the_baseline() {
    let (mut rig, mut ex, b) = late_rig();
    let flag = ex.completion_flag.expect("allocated at warmup") as *mut c_void;
    let first = launch(&mut rig, &mut ex, &b, None);
    let baseline = captured_bitmask(&mut ex);
    let late = Arc::new(GrammarMaskGate::default());
    let mut next = b.clone();
    next.grammar_mask_gate = Some(Arc::clone(&late));
    let _second = launch(&mut rig, &mut ex, &next, Some(&*first));
    late.abandon();
    assert!(!late.publish(grammar_masks(&ex)));
    assert_eq!(rig.rt.run_host_tasks(), 1);
    assert_eq!(rig.rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
    assert_eq!(captured_bitmask(&mut ex), baseline);
}

/// A bridge that cannot run host work cannot take masks after launch: the
/// step abandons them, so the scheduler discards its grammar rows, and the
/// bitmask holds the baseline.
#[test]
fn without_host_tasks_a_late_step_runs_on_the_baseline() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt).with_host_pad_copies();
    let mut ex = wired_adapter(&rig);
    ex.pin_captured_inputs(true);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    let first = launch(&mut rig, &mut ex, &b, None);
    let baseline = captured_bitmask(&mut ex);
    let late = Arc::new(GrammarMaskGate::default());
    let mut next = b.clone();
    next.grammar_mask_gate = Some(Arc::clone(&late));
    let from = rig.rt.execution_order().len();
    let _second = launch(&mut rig, &mut ex, &next, Some(&*first));
    let order = rig.rt.execution_order()[from..].to_vec();
    let waited = order.iter().position(|op| *op == "synchronize");
    let replay = order.iter().rposition(|op| *op == "replay");
    assert!(
        waited.is_some() && waited < replay,
        "the step in flight reads this bitmask, so the write waits for it: {order:?}"
    );
    assert!(late.abandoned());
    assert_eq!(captured_bitmask(&mut ex), baseline);
}

/// A synchronous step runs after its masks could be published, so it
/// abandons them.
#[test]
fn a_synchronous_step_abandons_its_late_masks() {
    let (mut rig, mut ex, b) = late_rig();
    let late = Arc::new(GrammarMaskGate::default());
    let mut next = b.clone();
    next.grammar_mask_gate = Some(Arc::clone(&late));
    ex.execute_step(&verify_inputs(&next), &next, &mut rig.rt)
        .expect("runs");
    assert!(late.abandoned());
    assert_eq!(rig.rt.run_host_tasks(), 0);
}

/// A capture whose bitmask could not be page-locked never waits for late
/// masks: a pageable copy would hold the launch on a gate only the launching
/// loop can open. The step abandons them at staging and queues no worker.
#[test]
fn a_pageable_bitmask_abandons_late_masks_without_queueing_a_worker() {
    let mut rig = overlap_rig();
    rig.rt = std::mem::take(&mut rig.rt)
        .with_gated_host_tasks()
        .with_host_pad_copies();
    let mut ex = wired_adapter(&rig);
    ex.pin_captured_inputs(true);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let capture = rig.batch(&[Row::decode(10, 300), Row::decode(11, 300)]);
    rig.rt.refuse_host_pads(1);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &capture, 7).engaged());
    assert!(!ex.captured[0].payload.map.bitmask_pinned());
    let first = launch(&mut rig, &mut ex, &b, None);
    let late = Arc::new(GrammarMaskGate::default());
    let mut next = b.clone();
    next.grammar_mask_gate = Some(Arc::clone(&late));
    let _second = launch(&mut rig, &mut ex, &next, Some(&*first));
    assert!(late.abandoned());
    assert_eq!(rig.rt.run_host_tasks(), 0, "no worker waits on the masks");
}

/// An eager step that takes gated masks stages its bitmask in page-locked
/// memory, which goes back to the adapter when the step retires: the next
/// eager gated step of the same size reuses it rather than allocate one. A
/// plain eager step keeps its heap bitmask.
#[test]
fn an_eager_late_step_reuses_a_retired_steps_pad() {
    let (mut rig, mut ex, b) = late_rig();
    ex.captured.evict(
        &mut 0_u8,
        crate::spec_capture::Eviction::ReleaseAll,
        |_| false,
        |_, unit, _| drop(unit),
    );
    let pad_of = |step: &(dyn Any + Send)| {
        in_flight(step)
            .eager_inputs
            .as_ref()
            .and_then(|map| map.staging.as_ref())
            .and_then(|staging| staging.bitmask.as_ref())
            .map(|pad| pad.host_ptr() as usize)
    };
    let late_batch = || {
        let late = Arc::new(GrammarMaskGate::default());
        let mut next = b.clone();
        next.grammar_mask_gate = Some(Arc::clone(&late));
        (next, late)
    };
    let plain = launch(&mut rig, &mut ex, &b, None);
    assert_eq!(pad_of(&*plain), None);
    let (next, first_masks) = late_batch();
    let first = launch(&mut rig, &mut ex, &next, Some(&*plain));
    let first_pad = pad_of(&*first).expect("pinned");
    ex.retire_overlap(&mut rig.rt, plain).expect("retires");
    let (next, second_masks) = late_batch();
    let second = launch(&mut rig, &mut ex, &next, Some(&*first));
    assert_ne!(
        pad_of(&*second),
        Some(first_pad),
        "the first step still reads its pad"
    );
    first_masks.abandon();
    second_masks.abandon();
    assert_eq!(rig.rt.run_host_tasks(), 2);
    ex.retire_overlap(&mut rig.rt, first).expect("retires");
    let (next, _) = late_batch();
    let third = launch(&mut rig, &mut ex, &next, Some(&*second));
    assert_eq!(pad_of(&*third), Some(first_pad));
}

/// A map's bitmask words: its page-locked pad's, or the heap buffer's.
fn map_bitmask(map: &BlockInputMap) -> Vec<u32> {
    match map.staging.as_ref().and_then(|s| s.bitmask.as_ref()) {
        // SAFETY: the map keeps its pad, of `len` bytes, alive.
        Some(pad) => unsafe { std::slice::from_raw_parts(pad.host_ptr(), pad.len()) }
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_ne_bytes(*w))
            .collect(),
        None => map.u32s[map.slots.pinned_bitmask].clone(),
    }
}

/// Runs `with` over a warmup claim of `rows` rows reaching `cache`, then
/// releases it.
fn claimed<T>(
    rig: &mut Rig,
    rows: usize,
    cache: usize,
    with: impl FnOnce(&mut Rig, &ReadyBatch) -> T,
) -> T {
    let (batch, held) = crate::executor::claim_spec_capture_batch(&rig.kv, rows, cache)
        .expect("the pool holds the claim");
    rig.kv.apply_step_ops(&mut rig.rt, &batch.kv_steps);
    let out = with(rig, &batch);
    crate::unified_warmup::release(&rig.kv, &held);
    out
}

/// Golden DP boot targets from main's pre-refactor planner (DISTINF-814),
/// checked at `2c6216de16f`. Main's `52c0a1f0f73` replaced the `MiMo`
/// fixture with synthetic Laguna EP8/DP8, changing its partition curves.
/// Pins the ordered `(batch rows, cache length)` list, padded and not,
/// with fed captures off and on, at two engine limits, as a count and a
/// fingerprint; TP keeps the engine ladder.
#[test]
fn golden_dp_boot_targets_match_main() {
    use crate::mixed_verify_conformance::Fixture;
    let (tp, _) = TP2_LAYOUT.build();
    assert_eq!(
        crate::unified_test_rig::planned_targets(&tp, 4, SM_COUNT, 7, 1024),
        None
    );
    let mut actual = Vec::new();
    for layout in [EP8_DP8_LAYOUT, EP8_DP8_UNPADDED_LAYOUT] {
        for fed in [false, true] {
            let (mut ex, _) = layout.build();
            ex.capture_for_fed_steps(fed);
            for (max_batch, max_cache_len) in [(32, 8192), (64, 131_072)] {
                let targets = crate::unified_test_rig::planned_targets(
                    &ex,
                    max_batch,
                    SM_COUNT,
                    7,
                    max_cache_len,
                )
                .expect("the DP adapter nominates its own targets");
                actual.push((targets.len(), crate::dp_spec::target_fingerprint(&targets)));
            }
        }
    }
    assert_eq!(
        actual,
        [
            (28, 0xe985_9dd5_1bf0_18ed),
            (42, 0xa613_8c44_e90b_beed),
            (28, 0x57be_97d2_ece1_d74d),
            (42, 0xa887_9254_e27d_173d),
            (252, 0xf75f_928f_ea02_d8b5),
            (378, 0x5f8d_8631_4440_6d25),
            (252, 0x2173_9f64_1bf1_0315),
            (378, 0x352b_8267_cffb_2cf5),
        ]
    );
}

/// Golden lookup, recorded at `0d905e03adf` before the block adapter's
/// capture policy moves onto the capture manager (DISTINF-814): captures
/// warmed at seven claims, one of them a key another holds, then the lookup
/// of every claim of a row grid at six cache lengths, at the synchronous and
/// the fed reach, for `MiMo` TP2 and EP8/DP8 padded and not.
#[test]
fn golden_lookup_matches_main() {
    use crate::mixed_verify_conformance::Fixture;
    let mut actual = Vec::new();
    for (layout, rows_grid) in [
        (TP2_LAYOUT, &[1_usize, 2, 3, 4][..]),
        (EP8_DP8_LAYOUT, &[1, 3, 8, 9, 16, 20, 32][..]),
        (EP8_DP8_UNPADDED_LAYOUT, &[1, 3, 8, 9, 16, 20, 32][..]),
    ] {
        let (mut ex, mut rig) = layout.build();
        let top = rows_grid[rows_grid.len() - 1];
        let mut warmed = Vec::new();
        for (rows, cache) in [
            (1, 16),
            (2, 40),
            (top, 16),
            (top, 30),
            (3, 600),
            (1, 1000),
            (2, 3000),
        ] {
            if cache >= 1023 && layout.replicas == 1 {
                continue;
            }
            warmed.push(claimed(&mut rig, rows, cache, |rig, batch| {
                ex.warmup_spec_capture(&mut rig.rt, batch, 7).engaged()
            }));
        }
        let mut found = Vec::new();
        for &rows in rows_grid {
            for cache in [8, 16, 40, 600, 1000, 3000] {
                if cache >= 1023 && layout.replicas == 1 {
                    continue;
                }
                claimed(&mut rig, rows, cache, |_, batch| {
                    let drafts =
                        smallvec![(0..7).collect::<SmallVec<[i64; 4]>>(); batch.batch_size()];
                    let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch);
                    for margin in [0, 8] {
                        let step = BlockStepInputs {
                            batch_size: batch.batch_size(),
                            draft_width: 7,
                            logits_slots: block_logits_slots(7),
                            draft_tokens: &drafts,
                            sampling: &sampling,
                            reach_margin: margin,
                            padded_replicas: false,
                        };
                        let (shape, pads) =
                            ex.replay_shape(&step, batch, super::tests::cache_of(&ex));
                        let reach = ex.reach(batch, 7).saturating_add(margin);
                        let idx = ex
                            .capturable_batch(batch, SM_COUNT)
                            .then(|| ex.replay_index(batch, &shape, reach))
                            .flatten();
                        found.push((
                            rows * 100_000 + cache * 10 + margin as usize,
                            idx.map_or(0, |i| i + 1) * 10 + usize::from(pads),
                        ));
                    }
                });
            }
        }
        let keys: Vec<(usize, usize)> = ex
            .captured
            .iter()
            .map(|c| (c.graph as usize, c.shape.reach as usize))
            .collect();
        actual.push((
            warmed,
            (keys.len(), crate::dp_spec::target_fingerprint(&keys)),
            (found.len(), crate::dp_spec::target_fingerprint(&found)),
        ));
    }
    assert_eq!(
        actual,
        [
            (
                vec![true; 6],
                (4, 0x87a3_1542_43d7_4557),
                (40, 0x86e7_0522_a245_ade1),
            ),
            (
                vec![true; 7],
                (3, 0xf918_c36f_3c6e_dfbc),
                (84, 0xbd4e_ad9a_7669_d199),
            ),
            (
                vec![true; 7],
                (5, 0x11fd_9949_d40b_3943),
                (84, 0xf04d_682b_8cd4_a7f9),
            ),
        ],
        "{actual:?}"
    );
}

/// Golden retention, recorded at `0d905e03adf` before the block adapter's
/// capture policy moves onto the capture manager (DISTINF-814): warmup
/// captures, a refused capture and its retry (whose key the refusal spent),
/// a re-offered shape, then synchronous and overlapped steps that replay,
/// pad or miss, for `MiMo` TP2 and EP8/DP8 padded and not. Captures are boot
/// only: nothing is released and nothing a serving step misses is captured.
#[test]
fn golden_retention_trace_matches_main() {
    use crate::mixed_verify_conformance::{CaptureScript::*, capture_trace};
    let tp = [
        Warm(1, 16),
        Warm(2, 16),
        Refused(4, 16),
        Warm(2, 16),
        Warm(1, 600),
        Serve(1, 16),
        Serve(2, 10),
        Serve(3, 16),
        Serve(2, 600),
        Overlap(2, 12),
        Serve(4, 16),
        Overlap(2, 900),
        Serve(1, 16),
    ];
    let dp = [
        Warm(1, 16),
        Warm(8, 16),
        Refused(16, 16),
        Warm(8, 16),
        Warm(3, 2000),
        Serve(1, 16),
        Serve(8, 10),
        Serve(3, 16),
        Serve(9, 16),
        Serve(16, 100),
        Overlap(2, 12),
        Serve(3, 1500),
        Overlap(2, 3000),
        Serve(32, 16),
    ];
    let summaries: Vec<_> = [
        (TP2_LAYOUT, &tp[..]),
        (EP8_DP8_LAYOUT, &dp[..]),
        (EP8_DP8_UNPADDED_LAYOUT, &dp[..]),
    ]
    .into_iter()
    .map(|(layout, script)| {
        let trace = capture_trace(&layout, |_| {}, script);
        (trace.summary(), format!("{trace:?}"))
    })
    .collect();
    let only: Vec<_> = summaries.iter().map(|(s, _)| *s).collect();
    assert_eq!(
        only,
        [
            [
                (10, 0xe910_1816_5f32_b554),
                (6, 0x28b2_ed97_567a_2745),
                (10, 0xb9b5_8e43_221b_ff25),
                (3, 0),
            ],
            [
                (10, 0x5c24_9076_edc0_4b1c),
                (6, 0x28b2_ed97_567a_2745),
                (11, 0xbb91_c692_0284_97a4),
                (3, 0),
            ],
            [
                (7, 0x4f02_1216_cd1a_89f1),
                (6, 0x28b2_ed97_567a_2745),
                (11, 0x2b3b_41a7_8cd8_67a4),
                (4, 0),
            ],
        ],
        "{summaries:#?}"
    );
}

/// The `HtoD` copies a fed block overlap step issues at its staging, in issue
/// order, against the base tree's recording: the staged inputs ride the
/// stager's one submission per arena, and the feed row map uploads whole.
#[test]
fn a_fed_block_overlap_step_its_htod_copies() {
    let mut rig = overlap_rig();
    let mut ex = wired_adapter(&rig);
    let b = batch_at(&mut rig, 1, false, [126, 130]);
    let first = launch(&mut rig, &mut ex, &b, None);
    let before = htod_copies(&rig.rt);
    let second = launch(&mut rig, &mut ex, &b, Some(&*first));
    let copies = htod_copies(&rig.rt)[before.len()..].to_vec();
    drop(second);
    let _ = ex.retire_overlap(&mut rig.rt, first).unwrap();
    // To re-record, make the assert print `copies` and paste the array as `fed`.
    let want = recorded_htod_copies(
        include_str!("../tests/testdata/block_overlap_step_htod_copies.json"),
        "fed",
    );
    assert_eq!(copies, want, "fed block copies");
}
