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
//! [`GPUSampler`] coverage over [`FakeBridge`]: label scoring and the host
//! and device input wiring.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::sync::Arc;

use engine_core::{
    Dtype, LabelScoring, LabelScoringError, SampledToken, TensorMapHandle,
    ready_batch::{ReadyBatch, SequenceInfo},
    request::RequestId,
    test_util::{FakeBridge, FakeTensorMeta},
    traits::Sampler,
};
use engine_rt::sampler::{GPUSampler, SamplerPlacement};
use smallvec::smallvec;

fn batch_of_one() -> ReadyBatch {
    let mut batch = ReadyBatch::default();
    batch.sequences.push(SequenceInfo {
        id: RequestId(1),
        active_tokens: smallvec![10, 20, 30],
        cached_token_count: 0,
        page_ids: smallvec![],
        is_prefilling: false,
        token_mask: None,
        images: smallvec![],
        ..Default::default()
    });
    batch
}

/// Build a flat row of `cols` f32 logits, zero except a one at `max_idx`.
/// The samplers here read their tokens from the fake bridge's sampler output,
/// so where the one sits does not pick a token.
fn f32_row_max_at(cols: usize, max_idx: usize) -> Vec<u8> {
    assert!(max_idx < cols);
    let mut row = vec![0.0_f32; cols];
    row[max_idx] = 1.0;
    let mut bytes = Vec::with_capacity(cols * std::mem::size_of::<f32>());
    for v in row {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    bytes
}

/// A device sampler over rows of `vocab_size` logits, `sampleable_vocab` of
/// them real ids.
fn label_sampler(
    bridge: &mut FakeBridge,
    vocab_size: usize,
    sampleable_vocab: usize,
) -> GPUSampler {
    GPUSampler::new(
        vocab_size,
        sampleable_vocab,
        4,
        bridge,
        "/fake.mef",
        &engine_core::config::SamplerConfig::default(),
        SamplerPlacement::Device,
        None,
    )
}

/// `GPUSampler`'s logits-key fallback order (`LOGITS_NAME_CANDIDATES`).
const LOGITS_KEYS: [&str; 4] = ["output0", "next_token_logits", "logits", "output1"];

/// The logits keys `sampler.label_logits` probes on one call.
fn probes_of_one_lookup(bridge: &mut FakeBridge, sampler: &mut GPUSampler) -> (bool, Vec<String>) {
    let before = bridge.get_tensor_from_map_probes().len();
    let found = sampler
        .label_logits(bridge, &mut TensorMapHandle::null())
        .is_some();
    (
        found,
        bridge.get_tensor_from_map_probes()[before..].to_vec(),
    )
}

fn bridge_with_logits_under(name: &str) -> FakeBridge {
    let bridge = FakeBridge::new();
    bridge.set_map_lookup(name, 42);
    bridge.set_tensor_meta(
        42,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 8,
            data: f32_row_max_at(8, 5),
        },
    );
    bridge
}

#[test]
fn the_logits_lookup_probes_every_key_in_order_when_all_are_missing() {
    let mut bridge = FakeBridge::new();
    let mut sampler = label_sampler(&mut bridge, 8, 8);
    let (found, probes) = probes_of_one_lookup(&mut bridge, &mut sampler);
    assert!(!found);
    assert_eq!(probes, LOGITS_KEYS);
}

#[test]
fn the_logits_lookup_stops_at_the_first_hit() {
    let mut bridge = bridge_with_logits_under("logits");
    let mut sampler = label_sampler(&mut bridge, 8, 8);
    let (found, probes) = probes_of_one_lookup(&mut bridge, &mut sampler);
    assert!(found);
    assert_eq!(probes, LOGITS_KEYS[..3]);
}

#[test]
fn the_logits_lookup_probes_the_last_hit_first() {
    let mut bridge = bridge_with_logits_under("next_token_logits");
    let mut sampler = label_sampler(&mut bridge, 8, 8);
    let (found, first) = probes_of_one_lookup(&mut bridge, &mut sampler);
    assert!(found);
    assert_eq!(first, LOGITS_KEYS[..2]);
    let (found, second) = probes_of_one_lookup(&mut bridge, &mut sampler);
    assert!(found);
    assert_eq!(second, ["next_token_logits"]);
}

/// A two-row batch whose first row asks for `ids` to be scored.
fn scoring_batch(ids: &[i64]) -> (ReadyBatch, Arc<LabelScoring>) {
    let handle = Arc::new(LabelScoring::new(ids.to_vec()));
    let mut batch = batch_of_one();
    batch.sequences[0].label_scoring = Some(Arc::clone(&handle));
    batch.sequences.push(SequenceInfo {
        id: RequestId(2),
        ..Default::default()
    });
    (batch, handle)
}

/// Row 0 is `ln([1, 2, 4, 8, 16, 32])` over the six real ids, so id `j` scores
/// `ln(2^j / 63)`; a huge logit sits in the padding tail, which must take no
/// mass. Row 1 is another sequence's, unscored.
fn scoring_logits() -> Vec<f32> {
    let mut logits: Vec<f32> = (0..6).map(|j| (2.0_f32.powi(j)).ln()).collect();
    logits.extend([99.0, 99.0]);
    logits.extend([0.0; 8]);
    logits
}

#[test]
fn label_scores_are_full_vocab_log_probs_for_f32_and_bf16_logits() {
    let want = |j: u32| (f64::from(2_u32.pow(j)) / 63.0).ln();
    for (dtype, data) in [
        (Dtype::Float32, f32_row(&scoring_logits())),
        (
            Dtype::Bfloat16,
            // Rounded to bf16: the scores shift by its precision, so this case
            // checks the decode and the tolerance, not the f32 value.
            scoring_logits()
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes())
                .collect(),
        ),
    ] {
        let mut bridge = FakeBridge::new();
        bridge.set_map_lookup("output0", 1);
        bridge.set_tensor_meta(
            1,
            FakeTensorMeta {
                dtype,
                num_elements: 16,
                data,
            },
        );
        let mut sampler = label_sampler(&mut bridge, 8, 6);
        let (batch, handle) = scoring_batch(&[1, 5]);

        sampler.score_labels(&mut bridge, &mut TensorMapHandle::null(), &batch);

        let scores = handle.result().unwrap().as_ref().unwrap();
        let tolerance = if dtype == Dtype::Float32 { 1e-5 } else { 5e-2 };
        assert!(
            (f64::from(scores[0]) - want(1)).abs() < tolerance,
            "{scores:?}"
        );
        assert!(
            (f64::from(scores[1]) - want(5)).abs() < tolerance,
            "{scores:?}"
        );
    }
}

/// f16 bit patterns for the exact logits [0, 1, 2, 3, 4, 5] and 128.0 for
/// the padding tail: values whose bf16 reading is a different number
/// entirely ([0, 2^-7, 2, 32, 512, 2048]).
const F16_LOGITS: [u16; 8] = [
    0x0000, // 0.0
    0x3C00, // 1.0
    0x4000, // 2.0
    0x4200, // 3.0
    0x4400, // 4.0
    0x4500, // 5.0
    0x5800, // 128.0
    0x5800,
];

fn f16_row(patterns: &[u16]) -> Vec<u8> {
    patterns.iter().flat_map(|p| p.to_ne_bytes()).collect()
}

/// Label scoring's f16 arm decodes IEEE halves: the scores are the exact
/// log-probabilities of the logits [0, 1, 2, 3, 4, 5], where the same
/// bits read as bf16 ([0, 2^-7, 2, 32, 512, 2048]) score differently on
/// every id.
#[test]
fn label_scores_decode_f16_logits() {
    let total: f64 = (0..=5).map(f64::from).map(f64::exp).sum();
    let want = |j: usize| f64::from(u32::try_from(j).expect("a logit index")) - total.ln();
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("output0", 1);
    bridge.set_tensor_meta(
        1,
        FakeTensorMeta {
            dtype: Dtype::Float16,
            num_elements: 16,
            // Row 0: the logits plus a padding tail that takes no mass.
            // Row 1: another sequence's, unscored.
            data: f16_row(&[F16_LOGITS.to_vec(), vec![0_u16; 8]].concat()),
        },
    );
    let mut sampler = label_sampler(&mut bridge, 8, 6);
    let (batch, handle) = scoring_batch(&[1, 5]);

    sampler.score_labels(&mut bridge, &mut TensorMapHandle::null(), &batch);

    let scores = handle.result().unwrap().as_ref().unwrap();
    assert!((f64::from(scores[0]) - want(1)).abs() < 1e-5, "{scores:?}");
    assert!((f64::from(scores[1]) - want(5)).abs() < 1e-5, "{scores:?}");
}

/// Scoring reads the logits with one host copy of its own.
#[test]
fn scoring_costs_one_host_copy() {
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("output0", 1);
    bridge.set_tensor_meta(
        1,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 16,
            data: f32_row(&scoring_logits()),
        },
    );
    let mut sampler = label_sampler(&mut bridge, 8, 6);
    let (batch, _) = scoring_batch(&[0]);
    let copies_before = bridge.copy_tensor_to_host_calls();

    sampler.score_labels(&mut bridge, &mut TensorMapHandle::null(), &batch);

    assert_eq!(bridge.copy_tensor_to_host_calls(), copies_before + 1);
}

#[test]
fn a_missing_logits_tensor_fails_the_scoring_row() {
    let mut bridge = FakeBridge::new();
    let mut sampler = label_sampler(&mut bridge, 8, 6);
    let (batch, handle) = scoring_batch(&[1]);

    sampler.score_labels(&mut bridge, &mut TensorMapHandle::null(), &batch);

    assert_eq!(
        handle.result(),
        Some(&Err(LabelScoringError::UnusableLogits))
    );
}

fn f32_row(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(vals));
    for v in vals {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    bytes
}

fn batch_of(n: usize, token: i64) -> ReadyBatch {
    let mut batch = ReadyBatch::default();
    for i in 0..n {
        batch.sequences.push(SequenceInfo {
            id: RequestId(i as u64 + 1),
            active_tokens: smallvec![token],
            ..Default::default()
        });
    }
    batch
}

/// Slot 0 holds the host copy of the logits, which reuses the source's
/// sentinel id, and the `max_k` and `min_top_p` scalars are wired.
fn assert_host_wiring(bridge: &FakeBridge, logits_id: u32) {
    let slot0 = bridge
        .wire_slot_calls()
        .into_iter()
        .rfind(|call| call.slot_idx == 0)
        .expect("the logits slot is wired");
    assert_eq!(slot0.tensor_id, Some(logits_id));
    let scalar_slots: Vec<usize> = bridge
        .wire_scalar_slot_calls()
        .iter()
        .map(|call| call.slot_idx)
        .collect();
    assert!(
        scalar_slots.contains(&3) && scalar_slots.contains(&6),
        "max_k and min_top_p are wired"
    );
}

/// A host sampler at several batch sizes waits for its logits copy, reads
/// its output without a second copy, and wires every input at the live size.
#[test]
fn a_host_sampler_samples_every_batch_size_from_waited_host_logits() {
    use engine_core::config::SamplerConfig;

    let logits_id = 100;
    let tokens_id = 101;
    let mut bridge = FakeBridge::new()
        .with_execute_recording()
        .with_scalar_recording();
    bridge.set_map_lookup("logits", logits_id);
    bridge.set_tensor_meta(
        logits_id,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 64 * 8,
            data: f32_row_max_at(64 * 8, 6),
        },
    );
    bridge.set_map_lookup("output0", tokens_id);
    let token_bytes = |n: usize| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(n * 8);
        for i in 0..n {
            bytes.extend_from_slice(&i64::try_from(i).unwrap().to_ne_bytes());
        }
        bytes
    };
    bridge.set_tensor_meta(
        tokens_id,
        FakeTensorMeta {
            dtype: Dtype::Int64,
            num_elements: 64,
            data: token_bytes(64),
        },
    );
    let mut sampler = GPUSampler::new(
        8,
        8,
        64,
        &mut bridge,
        "/fake.mef",
        &SamplerConfig::default(),
        SamplerPlacement::Host,
        None,
    )
    .with_logits_output(Some("logits"));
    let mut output_map = TensorMapHandle::null();

    let mut copies_before = 0;
    let mut executes_before = 0;
    for n in [1_usize, 64, 1] {
        let tokens = sampler.sample(&mut bridge, &mut output_map, &batch_of(n, 7));

        // One copy per step, the logits. The output is host-resident, so the
        // decode reads it without a second copy.
        let copies = bridge.copy_tensor_to_host_ids();
        assert_eq!(
            &copies[copies_before..],
            &[logits_id],
            "step at {n} rows copies only the logits to the host"
        );
        copies_before = copies.len();
        // The copy is waited before the dispatch, so the sync position precedes
        // the sampler's execute.
        let syncs = bridge.device_sync_positions();
        assert_eq!(
            syncs.last(),
            Some(&(bridge.execution_order().len().saturating_sub(1))),
            "step at {n} rows waits the logits copy before its dispatch"
        );
        let executes = bridge
            .execution_order()
            .iter()
            .filter(|&&t| t == "execute")
            .count();
        assert_eq!(
            executes,
            executes_before + 1,
            "step at {n} rows dispatches the sampler once"
        );
        executes_before = executes;
        // Every per-row input is wired at the live size with that many rows
        // of bytes.
        let wired: std::collections::HashMap<usize, (Vec<i64>, Vec<u8>)> = bridge
            .wire_scalar_slot_values()
            .into_iter()
            .map(|(slot, bytes)| {
                let shape = bridge
                    .wire_scalar_slot_calls()
                    .iter()
                    .rev()
                    .find(|c| c.slot_idx == slot)
                    .map(|c| c.shape.clone())
                    .unwrap_or_default();
                (slot, (shape, bytes))
            })
            .collect();
        for (slot, width) in [(1_usize, 8_usize), (2, 8), (4, 4), (5, 4), (7, 4), (8, 8)] {
            let (shape, bytes) = wired
                .get(&slot)
                .unwrap_or_else(|| panic!("step at {n} rows never wired slot {slot}"));
            let rows = i64::try_from(n).unwrap();
            let expected: &[i64] = if slot == 1 { &[rows, 1] } else { &[rows] };
            assert_eq!(shape.as_slice(), expected, "slot {slot} shape at {n} rows");
            assert_eq!(bytes.len(), n * width, "slot {slot} bytes at {n} rows");
        }
        // The decoded tokens are the output tensor's first n ids.
        let expected: Vec<SampledToken> = (0..n).map(|i| SampledToken::new(i as i64)).collect();
        assert_eq!(tokens.as_slice(), expected.as_slice(), "tokens at {n} rows");
    }
    assert_host_wiring(&bridge, logits_id);
}

/// A device sampler wires the forward's device tensor straight into slot 0
/// and copies no logits to the host before its dispatch.
#[test]
fn a_device_sampler_wires_the_forward_logits_directly() {
    use engine_core::config::SamplerConfig;

    let logits_id = 100;
    let mut bridge = FakeBridge::new().with_execute_recording();
    bridge.set_map_lookup("output0", logits_id);
    bridge.set_tensor_meta(
        logits_id,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 8,
            data: f32_row_max_at(8, 6),
        },
    );
    let mut sampler = GPUSampler::new(
        8,
        8,
        4,
        &mut bridge,
        "/fake.mef",
        &SamplerConfig::default(),
        SamplerPlacement::Device,
        None,
    );
    let mut output_map = TensorMapHandle::null();

    // No D2H precedes the dispatch. The token readback after the dispatch
    // is the base path's own.
    let copied_before_dispatch = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = std::sync::Arc::clone(&copied_before_dispatch);
    bridge.set_device_wait_hook(move |order| {
        if order.is_empty() {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    let _ = sampler.sample(&mut bridge, &mut output_map, &batch_of_one());

    assert!(
        !copied_before_dispatch.load(std::sync::atomic::Ordering::Relaxed),
        "the device sampler copies no logits to the host before its dispatch"
    );
    // The map build wires slot 0 with a placeholder; the sample rewires it
    // with the forward's logits tensor.
    let slot0 = bridge
        .wire_slot_calls()
        .into_iter()
        .rfind(|call| call.slot_idx == 0)
        .expect("the logits slot is wired");
    assert_eq!(slot0.tensor_id, Some(logits_id));
}

/// Consecutive penalized steps at one batch size reuse the persistent map.
/// Each step wires buffers allocated while the last step's are still
/// borrowed, so no slot ever points at freed memory, and the map reads the
/// step's own values.
#[test]
fn a_host_sampler_rewires_penalties_on_consecutive_steps_at_one_size() {
    use engine_core::{
        config::SamplerConfig,
        penalty::{Penalties, PenaltyState},
    };

    // The plain sampler's nine inputs, then data, offsets, repetition data
    // and offsets, then the frequency, presence and repetition scalars.
    const PENALTY_SLOTS: std::ops::Range<usize> = 9..16;
    const FREQUENCY_SLOT: usize = 13;
    let logits_id = 100;
    let tokens_id = 101;
    let mut bridge = FakeBridge::new()
        .with_execute_recording()
        .with_scalar_recording()
        .with_model_input_count(PENALTY_SLOTS.end);
    bridge.set_map_lookup("logits", logits_id);
    bridge.set_tensor_meta(
        logits_id,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 2 * 8,
            data: f32_row_max_at(2 * 8, 6),
        },
    );
    bridge.set_map_lookup("output0", tokens_id);
    bridge.set_tensor_meta(
        tokens_id,
        FakeTensorMeta {
            dtype: Dtype::Int64,
            num_elements: 2,
            data: vec![0; 2 * 8],
        },
    );
    let mut sampler = GPUSampler::new(
        8,
        8,
        2,
        &mut bridge,
        "/fake.mef",
        &SamplerConfig::default(),
        SamplerPlacement::Host,
        None,
    )
    .with_logits_output(Some("logits"));
    assert!(sampler.penalty_capable());
    let mut output_map = TensorMapHandle::null();

    let penalized = |frequency: f32| {
        let mut batch = batch_of(2, 7);
        for seq in &mut batch.sequences {
            let mut state = PenaltyState::new(Penalties {
                presence: 0.0,
                frequency,
                repetition: 1.0,
            });
            state.add(3);
            seq.penalty = Some(Arc::new(state.row()));
        }
        batch
    };
    // `(slot, address, bytes at wiring)` per penalty wiring from call `from`.
    let penalty_wirings = |bridge: &FakeBridge, from: usize| -> Vec<(usize, usize, Vec<u8>)> {
        bridge.wire_scalar_slot_calls()[from..]
            .iter()
            .zip(&bridge.wire_scalar_slot_values()[from..])
            .filter(|(call, _)| PENALTY_SLOTS.contains(&call.slot_idx))
            .map(|(call, (_, bytes))| (call.slot_idx, call.ptr_addr, bytes.clone()))
            .collect()
    };

    let slots = |wirings: &[(usize, usize, Vec<u8>)]| -> Vec<usize> {
        wirings.iter().map(|w| w.0).collect()
    };
    let mut last: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    for step in 0_u8..8 {
        let frequency = 0.25 * f32::from(step + 1);
        let from = bridge.wire_scalar_slot_calls().len();
        let _ = sampler.sample(&mut bridge, &mut output_map, &penalized(frequency));
        let wirings = penalty_wirings(&bridge, from);
        assert_eq!(slots(&wirings), PENALTY_SLOTS.collect::<Vec<_>>());
        // A freed buffer's address can come back from the allocator. One that
        // is still live cannot, so a reused address means a slot was left
        // borrowing freed memory while the step rewired it.
        for (slot, address, _) in &wirings {
            assert!(
                last.iter().all(|w| w.1 != *address),
                "step {step} slot {slot} reuses an address the last step's buffers held"
            );
        }
        let wired_frequency = &wirings
            .iter()
            .find(|w| w.0 == FREQUENCY_SLOT)
            .expect("the frequency slot is wired")
            .2;
        assert_eq!(wired_frequency, &f32_row(&[frequency, frequency]));
        last = wirings;
    }
    assert_host_wiring(&bridge, logits_id);
}
