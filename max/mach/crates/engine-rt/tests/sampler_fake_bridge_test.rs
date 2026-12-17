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
//! [`ArgmaxSampler`] coverage previously blocked by the
//! [`CAPIHandle`] drop hazard. Verifies the output-name probe order
//! and the cache-hit fast-path using [`FakeBridge`].

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::sync::Arc;

use engine_core::{
    Dtype, LabelScoring, LabelScoringError, SampledToken, TensorMapHandle,
    ready_batch::{ReadyBatch, SequenceInfo},
    request::RequestId,
    test_util::{FakeBridge, FakeTensorMeta},
    traits::Sampler,
};
use engine_rt::ArgmaxSampler;
use smallvec::smallvec;

/// The Rust port's candidate list, copied here so the test fails
/// loudly if the order in `src/sampler.rs` ever drifts.
const LOGITS_NAME_CANDIDATES: &[&str] = &["output0", "next_token_logits", "logits", "output1"];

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

#[test]
fn argmax_sampler_probes_candidates_in_order_when_all_missing() {
    let mut bridge = FakeBridge::new();
    let mut sampler = ArgmaxSampler::new(/*vocab_size=*/ 8, /*sampleable_vocab=*/ 8);
    let mut output_map = TensorMapHandle::null();

    let tokens = sampler.sample(&mut bridge, &mut output_map, &batch_of_one());

    // No map entries means no logits, so no usable token rather than token 0.
    assert_eq!(tokens.as_slice(), &[SampledToken::unusable()]);
    assert_eq!(
        bridge.get_tensor_from_map_probes(),
        LOGITS_NAME_CANDIDATES,
        "ArgmaxSampler must probe LOGITS_NAME_CANDIDATES in declaration order",
    );
}

#[test]
fn argmax_sampler_stops_probing_after_first_hit() {
    // Install a handle under the *third* candidate ("logits"). The
    // sampler should stop probing once it finds a non-null entry, so
    // the fourth candidate is never asked for.
    let logits_id = 42;
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("logits", logits_id);
    bridge.set_tensor_meta(
        logits_id,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 8,
            // One row of 8 logits, max at index 5.
            data: f32_row_max_at(8, 5),
        },
    );

    let mut sampler = ArgmaxSampler::new(/*vocab_size=*/ 8, /*sampleable_vocab=*/ 8);
    let mut output_map = TensorMapHandle::null();

    let tokens = sampler.sample(&mut bridge, &mut output_map, &batch_of_one());

    assert_eq!(tokens.as_slice(), &[SampledToken::new(5)]);
    let probed = bridge.get_tensor_from_map_probes();
    assert_eq!(probed, ["output0", "next_token_logits", "logits"]);
    assert_eq!(
        bridge.copy_tensor_to_host_calls(),
        1,
        "exactly one host copy of the logits tensor",
    );
}

#[test]
fn argmax_sampler_caches_last_successful_name() {
    // First sample under "next_token_logits". The sampler caches the
    // hit, so the second sample probes the cached name first and
    // never falls back to the full candidate list.
    let logits_id = 7;
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("next_token_logits", logits_id);
    bridge.set_tensor_meta(
        logits_id,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 4,
            data: f32_row_max_at(4, 2),
        },
    );

    let mut sampler = ArgmaxSampler::new(/*vocab_size=*/ 4, /*sampleable_vocab=*/ 4);
    let mut output_map = TensorMapHandle::null();

    let first = sampler.sample(&mut bridge, &mut output_map, &batch_of_one());
    let second = sampler.sample(&mut bridge, &mut output_map, &batch_of_one());

    assert_eq!(first.as_slice(), &[SampledToken::new(2)]);
    assert_eq!(second.as_slice(), &[SampledToken::new(2)]);

    let probes = bridge.get_tensor_from_map_probes();
    // Round 1: ["output0", "next_token_logits"] — found on the second
    // probe and cached. Round 2: just ["next_token_logits"] thanks to
    // the cache fast-path.
    assert_eq!(
        probes,
        ["output0", "next_token_logits", "next_token_logits"],
    );
}

/// Build a flat row of `cols` f32 values where the maximum sits at
/// `max_idx`. Used to drive deterministic argmax outputs.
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

/// The Qwen3.8-27B padding-row bug, end to end through `Sampler::sample`:
/// the logits row maximum sits in the `lm_head` padding tail, and the
/// sampler must pick the best REAL token id instead of leaking an id the
/// tokenizer cannot decode.
#[test]
fn argmax_sampler_never_emits_a_padding_row_id() {
    let logits_id = 9;
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("output0", logits_id);
    bridge.set_tensor_meta(
        logits_id,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 8,
            // Ids 0..6 real, 6..8 padding; the padding entry at 7 holds the
            // row maximum (a live padding row, not -inf).
            data: f32_row(&[0.1, 0.5, 0.3, -1.0, 2.5, 0.0, 1.0, 9.0]),
        },
    );

    let mut sampler = ArgmaxSampler::new(/*vocab_size=*/ 8, /*sampleable_vocab=*/ 6);
    let mut output_map = TensorMapHandle::null();
    let tokens = sampler.sample(&mut bridge, &mut output_map, &batch_of_one());
    assert_eq!(tokens.as_slice(), &[SampledToken::new(4)]);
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
        let mut sampler = ArgmaxSampler::new(8, 6);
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

/// The host argmax's f16 arm decodes IEEE halves: a row holding f16's
/// infinity has no answer, where the same bits read as bf16 (2^121, a
/// finite number) would pick the infinity's index.
#[test]
fn argmax_sampler_decodes_f16_logits() {
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("output0", 1);
    bridge.set_tensor_meta(
        1,
        FakeTensorMeta {
            dtype: Dtype::Float16,
            num_elements: 2,
            // [inf, 1.0]: f16's infinity ends the row.
            data: f16_row(&[0x7C00, 0x3C00]),
        },
    );
    let mut sampler = ArgmaxSampler::new(2, 2);
    let tokens = sampler.sample(&mut bridge, &mut TensorMapHandle::null(), &batch_of_one());
    assert_eq!(tokens.as_slice(), &[SampledToken::unusable()]);

    // A finite f16 row picks its maximum.
    bridge.set_tensor_meta(
        1,
        FakeTensorMeta {
            dtype: Dtype::Float16,
            num_elements: 2,
            data: f16_row(&[0x3C00, 0x4000]), // [1.0, 2.0]
        },
    );
    let tokens = sampler.sample(&mut bridge, &mut TensorMapHandle::null(), &batch_of_one());
    assert_eq!(tokens.as_slice(), &[SampledToken::new(1)]);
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
    let mut sampler = ArgmaxSampler::new(8, 6);
    let (batch, handle) = scoring_batch(&[1, 5]);

    sampler.score_labels(&mut bridge, &mut TensorMapHandle::null(), &batch);

    let scores = handle.result().unwrap().as_ref().unwrap();
    assert!((f64::from(scores[0]) - want(1)).abs() < 1e-5, "{scores:?}");
    assert!((f64::from(scores[1]) - want(5)).abs() < 1e-5, "{scores:?}");
}

/// The logits dump's f16 arm widens halves, not bf16: the dumped f32 row is
/// the f16 decode, where the bf16 reading of the same bits is a different
/// number on every finite value.
#[test]
fn the_logits_dump_decodes_f16_rows() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("logits.bin");
    // The dump path is read per sample, and the record carries this
    // batch's request id, so a concurrent test's rows (if any) are skipped
    // by the parse below.
    // SAFETY: the env is process-global; the record's request id keeps
    // this test's row identifiable even if a concurrent sample dumps too.
    unsafe { std::env::set_var("MACH_ARGMAX_LOGITS_FILE", path.as_os_str()) };
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("output0", 1);
    bridge.set_tensor_meta(
        1,
        FakeTensorMeta {
            dtype: Dtype::Float16,
            num_elements: 8,
            data: f16_row(&F16_LOGITS),
        },
    );
    let mut sampler = ArgmaxSampler::new(8, 8);
    let _ = sampler.sample(&mut bridge, &mut TensorMapHandle::null(), &batch_of_one());
    // SAFETY: as above.
    unsafe { std::env::remove_var("MACH_ARGMAX_LOGITS_FILE") };

    let raw = std::fs::read(&path).expect("the dump wrote the row");
    let mut at = 0;
    let mut record = None;
    while at + 24 < raw.len() {
        assert_eq!(&raw[at..at + 4], b"MLG1", "the magic");
        let vocab = u32::from_le_bytes(raw[at + 4..at + 8].try_into().unwrap()) as usize;
        let id = u64::from_le_bytes(raw[at + 8..at + 16].try_into().unwrap());
        let _len = u64::from_le_bytes(raw[at + 16..at + 24].try_into().unwrap());
        let row = &raw[at + 24..at + 24 + vocab * 4];
        if id == 1 {
            record = Some(row.to_vec());
        }
        at += 24 + vocab * 4;
    }
    let row = record.expect("the batch's row");
    let values: Vec<f32> = row
        .as_chunks::<{ std::mem::size_of::<f32>() }>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 128.0, 128.0]);
}

/// Scoring reads the logits the sampler is about to consume and leaves the
/// sampled token alone; the host copy it costs is its own, so a batch the
/// executor does not score copies exactly once.
#[test]
fn scoring_adds_one_host_copy_and_does_not_change_the_sample() {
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
    let mut sampler = ArgmaxSampler::new(8, 6);
    let (batch, _) = scoring_batch(&[0]);
    let mut map = TensorMapHandle::null();

    let plain = sampler.sample(&mut bridge, &mut map, &batch);
    assert_eq!(bridge.copy_tensor_to_host_calls(), 1);
    sampler.score_labels(&mut bridge, &mut map, &batch);
    let scored = sampler.sample(&mut bridge, &mut map, &batch);

    assert_eq!(bridge.copy_tensor_to_host_calls(), 3);
    assert_eq!(plain, scored);
    assert_eq!(plain[0], SampledToken::new(5));
}

#[test]
fn a_missing_logits_tensor_fails_the_scoring_row() {
    let mut bridge = FakeBridge::new();
    let mut sampler = ArgmaxSampler::new(8, 6);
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
    use engine_rt::sampler::{GPUSampler, SamplerPlacement};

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
    use engine_rt::sampler::{GPUSampler, SamplerPlacement};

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
    use engine_rt::sampler::{GPUSampler, SamplerPlacement};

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
