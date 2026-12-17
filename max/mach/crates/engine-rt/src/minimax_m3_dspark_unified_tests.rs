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
//! The MiniMax-M3.1 `DSpark` adapter over a real unified KV cache: three KV
//! groups (the target's two MSA groups and the drafter's), one paged leaf and
//! one lookup table each, one pool and one step per DP replica. Ported from the
//! legacy suite that drove a `KVCacheManager` and hand-stamped `kv_inputs`:
//! slot wiring and dtypes, the per-deployment indexer ceiling, dispatch records,
//! pinned staging, captures (reuse, eviction, memory pressure), the overlap
//! feed and replica padding, and sampled proposals.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use engine_core::{
    Config, GrammarMaskGate,
    minimax_m3_dspark_contract::{DRAFT_KV_GROUP, Placement},
    mixed_step_split::{MIXED_STEP_SPLIT_SHAPE, MIXED_STEP_SPLIT_SIZE},
    model_registry::{params_for_id, spec_draft_kv_group},
    sampled_proposals::ProbsLayout,
    test_util::{FakeBridge, FakeTensorMeta},
};
use serde_json::json;
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::{
    GemmaMtpSpecStepExecutor,
    pinned_host::BITMASK_FLAG_VALUE,
    unified_test_rig::{Rig, Row, overlap_helpers},
};

const M31: &str = "modular/MiniMax-M3.1-preview-tp";
const EP8_DP8: &str = "modular/MiniMax-M3.1-preview-ep8-dp8";
/// The EP8/DP8 entry's graph over two attention replicas of four devices.
const EP8_DP2: &str = "test/m31-ep8-dp2";
const BS: usize = 4;
const MAX_SEQ_LEN: usize = 1024;
const K: usize = 7;
/// The cache's `max_seq_len`: the longest context any fixture seats.
const CACHE_SEQ_LEN: usize = 32_768;
const POOL: u64 = 256 << 30;

mod probability_recovery_tests {
    use std::time::Duration;

    use engine_core::{
        ExecutionResult, Request, RequestId, SampledToken, SamplerConfig, SpecDecodeConfig,
    };
    use engine_sched::{GrammarCache, Scheduler};
    use formatspec_engine::{
        Gate, GrammarPayload, TokenId, TokenSeqBackend, VocabSize, token_seq_spec,
    };

    use super::*;

    fn commit(sched: &mut Scheduler, batch: ReadyBatch, grammar_tokens: &[i64], draft: i64) {
        let sampled_tokens = batch
            .sequences
            .iter()
            .map(|seq| {
                let tokens = if seq.id == RequestId(1) {
                    grammar_tokens
                } else {
                    &[90]
                };
                tokens.iter().map(|&id| SampledToken::new(id)).collect()
            })
            .collect();
        let drafts = batch
            .sequences
            .iter()
            .map(|_| smallvec![draft; K])
            .collect();
        sched.advance(&ExecutionResult {
            batch,
            sampled_tokens,
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(drafts),
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
        });
    }

    #[test]
    fn discarded_sampled_steps_resume_with_matching_drafts_and_proposal_probabilities() {
        for flip in [false, true] {
            let (mut ex, mut rig) = sampled_fixture(1, K);
            let dir =
                std::env::temp_dir().join(format!("mach-late-pair-{}-{flip}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let mef = dir.join("model.mef");
            std::fs::write(&mef, b"sampled-late-recovery").unwrap();
            let hash = engine_core::mef_hash::mef_sha256(mef.to_str().unwrap()).unwrap();
            std::fs::write(
                mef.with_extension("input-spec.json"),
                json!({
                    "mef_sha256": hash,
                    "acceptance_mode": "stochastic",
                    "per_row_sampling_acceptance": true,
                    "bitmask_acceptance": true,
                })
                .to_string(),
            )
            .unwrap();
            let config = Config {
                max_batch_size: BS,
                max_seq_len: MAX_SEQ_LEN,
                overlap_enabled: true,
                spec: SpecDecodeConfig {
                    enabled: true,
                    k: K,
                    spec_mef_path: mef.to_str().unwrap().to_owned(),
                    ..SpecDecodeConfig::default()
                },
                ..Config::default()
            };
            let mut sched = Scheduler::new(
                config,
                &model_for(M31),
                Arc::new(rig.kv.cache().clone()),
                None,
            );
            sched.set_overlap_active(true);
            sched.set_step_overlap(engine_core::StepOverlap::Spec {
                context_steps: engine_core::ContextStepMode::Sync,
                mixed_batches: false,
                grammar_mask_gate: true,
            });
            sched.set_grammar_cache(Some(GrammarCache::new(
                Arc::new(TokenSeqBackend::new(VocabSize(200_064))),
                8,
            )));
            let mut grammar = token_seq_spec(&[50, 51, 52, 53, 54]);
            if flip {
                let GrammarPayload::Xgrammar { gate, .. } = &mut grammar;
                *gate = Gate {
                    suspend_until: Vec::new(),
                    trigger: vec![TokenId(50)],
                };
            }
            let stream = Arc::new(engine_core::async_token_stream::AsyncTokenStream::new(
                RequestId(1),
            ));
            for id in 1..=2 {
                sched.enqueue(Request {
                    id: RequestId(id),
                    prompt_tokens: smallvec![10, 11],
                    max_new_tokens: 64,
                    sampling: SamplerConfig {
                        temperature: 0.7,
                        ..SamplerConfig::default()
                    },
                    grammar: (id == 1).then(|| grammar.to_wire().unwrap().into()),
                    stream: (id == 1).then(|| Arc::clone(&stream)),
                    ..Request::default()
                });
            }
            sched.drain_pending_grammar_compiles();
            let prefill = sched.construct_batch().expect("prefill");
            commit(&mut sched, prefill, &[if flip { 40 } else { 50 }], 7);
            let n = sched.construct_batch().expect("predecessor");
            // Nothing is in flight, so its masks publish right after launch.
            assert_eq!(sched.publish_grammar_masks(), Some(true));
            // The predecessor's mask fill measured a wall-clock cost; pin it
            // so the gated cohort cannot race the 5 ms bound under load.
            sched.set_grammar_fill_cost_for_test(RequestId(1), Duration::ZERO);
            let n1 = sched.construct_batch().expect("late successor");
            let late = n1.grammar_mask_gate.as_ref().expect("gated masks").clone();
            if !flip {
                assert_eq!(late.take(Duration::ZERO), None);
            }
            let ids = [RequestId(1), RequestId(2)];
            let mut output_map = rig.rt.create_input_map(0);
            ex.save_probabilities(&mut rig.rt, &ids, &[], &mut output_map, true)
                .unwrap();
            commit(&mut sched, n, if flip { &[40, 50, 51] } else { &[51] }, 60);
            assert_eq!(sched.publish_grammar_masks(), Some(flip));

            rig.rt.set_map_lookup("output3", 7104);
            rig.rt.set_tensor_meta(
                7104,
                FakeTensorMeta {
                    dtype: Dtype::Float32,
                    num_elements: 2 * K * 200_064,
                    data: Vec::new(),
                },
            );
            ex.save_probabilities(&mut rig.rt, &ids, &[], &mut output_map, true)
                .unwrap();
            let saved = rig.rt.copy_tensor_range_calls().last().unwrap().clone();
            assert_eq!(saved.src_id, Some(7104));
            let n2 = sched.construct_batch().expect("plain row keeps stepping");
            assert!(n2.sequences.iter().all(|seq| seq.id != RequestId(1)));
            commit(&mut sched, n1, &[999], 80);
            commit(&mut sched, n2, &[], 100);
            let resumed = sched.construct_batch().expect("grammar row resumes");
            let row = resumed
                .sequences
                .iter()
                .position(|seq| seq.id == RequestId(1))
                .unwrap_or_else(|| {
                    panic!(
                        "grammar row did not resume: flip={flip}, error={:?}",
                        stream.error()
                    )
                });
            let inputs = crate::spec_runtime::spec_step_inputs(&resumed, K, K).unwrap();
            assert_eq!(inputs.draft_tokens[row].as_slice(), &[80; K]);

            let before = rig.rt.copy_tensor_range_calls().len();
            let _map = build_map(&mut ex, &inputs, &resumed, &mut rig);
            let restored = rig.rt.copy_tensor_range_calls();
            let q = restored[before..]
                .iter()
                .find(|copy| copy.src_id == saved.dst_id)
                .expect("the saved proposal distribution is restored");
            assert_eq!(q.src_offset, row * K * 200_064 * 4);
            assert!(q.byte_len >= K * 200_064 * 4);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}

fn export(n_devices: usize) -> DsparkExport {
    DsparkExport {
        n_devices,
        data_parallel_degree: 1,
        expert_parallel: false,
        target_kv_dtype: "float8_e4m3fn",
        spec_k: K,
        max_batch_size: BS,
        max_seq_len: MAX_SEQ_LEN,
        hidden_size: 6144,
        max_image_embedding_rows: 4096,
    }
}

/// A sidecar as `gen_mef` writes it for this graph: every slot's dtype, and the
/// static shapes the adapter sizes its buffers from.
fn manifest(n_devices: usize, scratch_rows: usize) -> serde_json::Value {
    manifest_with(n_devices, scratch_rows, "greedy", false)
}

fn manifest_with(
    n_devices: usize,
    scratch_rows: usize,
    acceptance: &str,
    per_row: bool,
) -> serde_json::Value {
    manifest_for(
        &DsparkSlots::new(n_devices),
        scratch_rows,
        acceptance,
        per_row,
    )
}

/// The sidecar of a TP export laid out as `slots`.
fn manifest_for(
    slots: &DsparkSlots,
    scratch_rows: usize,
    acceptance: &str,
    per_row: bool,
) -> serde_json::Value {
    let n_devices = slots.n_devices;
    let inputs: Vec<_> = slots
        .expected_inputs("float8_e4m3fn")
        .iter()
        .enumerate()
        .map(|(i, input)| {
            // gen_mef stamps the leaf record's static shape.
            let record = input.name.ends_with(".mixed_step_split");
            let shape = if (slots.indexer_score_scratch..slots.indexer_score_scratch + n_devices)
                .contains(&i)
            {
                // Four index heads, replicated past TP4.
                json!([(4 / n_devices).max(1), scratch_rows, 9])
            } else if (slots.signal_buffer..slots.signal_buffer + n_devices).contains(&i) {
                json!([1024])
            } else if record {
                json!(engine_core::mixed_step_split::MIXED_STEP_SPLIT_SHAPE)
            } else if Some(i) == slots.draft_scores {
                // The export's fixed K with dynamic rows, and one
                // coefficient past it.
                json!([null, K])
            } else if Some(i) == slots.draft_scores.map(|slot| slot + 1) {
                json!([K + 1])
            } else {
                json!([])
            };
            json!({"index": i, "dtype": format!("DType.{}", input.dtype), "shape": shape})
        })
        .collect();
    json!({
        "submodel": "dspark_minimax_m3_graph",
        "num_inputs": inputs.len(),
        "inputs": inputs,
        "acceptance_mode": acceptance,
        "per_row_sampling_acceptance": per_row,
        "per_row_verify": slots.draft_scores.is_some(),
        "kv_mixed_step_split": slots.kv_mixed_step_split,
    })
}

fn handles(ex: &mut MiniMaxM3DsparkSpecStepExecutor, n_devices: usize) {
    ex.set_handles(
        CompiledModelHandle::test_sentinel(1),
        ModelHandle::test_sentinel(2),
        200_064,
        200_061,
        6144,
        n_devices,
    );
}

fn adapter(n_devices: usize) -> MiniMaxM3DsparkSpecStepExecutor {
    let mut ex =
        MiniMaxM3DsparkSpecStepExecutor::new(export(n_devices), &manifest(n_devices, BS * 8))
            .expect("valid export");
    handles(&mut ex, n_devices);
    ex
}

/// The export and sidecar contract of EP8 at `dp` replicas.
fn ep8_export(dp: usize, max_batch_size: usize) -> (DsparkExport, serde_json::Value) {
    let mut config = export(8);
    config.data_parallel_degree = dp;
    config.expert_parallel = true;
    config.max_batch_size = max_batch_size;
    let contract =
        json!({"ep_size": 8, "data_parallel_degree": dp, "tensor_parallel_degree": 8 / dp});
    (config, contract)
}

/// An EP8 adapter at `dp` replicas over an export from before the leaf
/// record. The recorded EP8/DP2 layout serves every degree: DP changes shapes,
/// not the input list.
pub(super) fn ep8_adapter(dp: usize, max_batch_size: usize) -> MiniMaxM3DsparkSpecStepExecutor {
    ep8_adapter_of("ep8_dp2", dp, max_batch_size, false)
}

/// Uses one export width so the per-row layout can stage proposals at every rung.
pub(super) fn per_row_ep8_adapter(
    dp: usize,
    max_batch_size: usize,
) -> MiniMaxM3DsparkSpecStepExecutor {
    let slots = DsparkSlots::with_ep(8, true).with_per_row_verify();
    let (config, contract) = ep8_export(dp, max_batch_size);
    let mut manifest = manifest_for(
        &slots,
        max_batch_size.div_ceil(dp) * (K + 1),
        "stochastic",
        true,
    );
    manifest["m31_dspark_contract"] = contract;
    // The adapter sizes its EP counters from the declared element count.
    manifest["inputs"][slots.ep_atomic_counters.expect("an EP export counts")]["shape"] =
        json!([400]);
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(config, &manifest).unwrap();
    handles(&mut ex, 8);
    ex
}

/// An EP8 adapter over the recorded contract `layout`, with the leaf records
/// when `split_records`.
fn ep8_adapter_of(
    layout: &str,
    dp: usize,
    max_batch_size: usize,
    split_records: bool,
) -> MiniMaxM3DsparkSpecStepExecutor {
    let manifest = ep8_manifest_of(layout, dp, max_batch_size, split_records);
    let (config, _) = ep8_export(dp, max_batch_size);
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(config, &manifest).unwrap();
    handles(&mut ex, 8);
    ex
}

/// The sidecar of the recorded contract `layout` at EP8 and `dp` replicas,
/// which declares the leaf records.
fn ep8_manifest(layout: &str, dp: usize, max_batch_size: usize) -> serde_json::Value {
    ep8_manifest_of(layout, dp, max_batch_size, true)
}

/// [`ep8_manifest`], or without `split_records` the sidecar of an export from
/// before them: the recorded inputs minus the `.mixed_step_split` entries,
/// renumbered, and no key.
fn ep8_manifest_of(
    layout: &str,
    dp: usize,
    max_batch_size: usize,
    split_records: bool,
) -> serde_json::Value {
    let recorded: serde_json::Value = serde_json::from_str(include_str!(
        "../../engine-core/tests/testdata/m31_dspark_contract.json"
    ))
    .unwrap();
    let slots = DsparkSlots::with_ep(8, true).with_mixed_step_split(split_records);
    let mut inputs = recorded["layouts"][layout].clone();
    if !split_records {
        let kept: Vec<_> = inputs
            .as_array()
            .unwrap()
            .iter()
            .filter(|input| {
                !input["name"]
                    .as_str()
                    .unwrap()
                    .ends_with(".mixed_step_split")
            })
            .cloned()
            .collect();
        inputs = kept.into();
        for (slot, input) in inputs.as_array_mut().unwrap().iter_mut().enumerate() {
            input["index"] = slot.into();
        }
    }
    for d in 0..8 {
        inputs[d]["shape"] = json!([4 / (8 / dp), max_batch_size.div_ceil(dp) * (K + 1), 9]);
        inputs[slots.signal_buffer + d]["shape"] = json!([16]);
    }
    let (_, contract) = ep8_export(dp, max_batch_size);
    json!({"submodel": engine_core::minimax_m3_dspark_contract::SUBMODEL,
        "num_inputs": inputs.as_array().unwrap().len(), "inputs": inputs,
        "acceptance_mode": "greedy", "m31_dspark_contract": contract,
        "kv_mixed_step_split": split_records})
}

fn ep8_dp2_adapter() -> MiniMaxM3DsparkSpecStepExecutor {
    ep8_adapter(2, 4)
}

/// The registry entry `id`, or for [`EP8_DP2`] the EP8/DP8 entry over two
/// replicas.
fn m31_params(id: &str) -> engine_core::ModelParams {
    if id == EP8_DP2 {
        let mut model = params_for_id(EP8_DP8).expect("registered");
        model.data_parallel = 2;
        model
    } else {
        params_for_id(id).expect("registered")
    }
}

/// The M3.1 layout `id` with the recorded export's KV dtype and the
/// drafter's group appended.
fn model_for(id: &str) -> engine_core::ModelParams {
    let mut model = m31_params(id);
    // The recorded export's `--kv-cache-dtype`; the pinned groups keep bf16.
    model.apply_kv_cache_dtype_override(Dtype::Float8E4M3fn);
    model
        .kv_cache_configs
        .push(spec_draft_kv_group(EP8_DP8, engine_core::SpecAlgorithm::Dspark).expect("declared"));
    model
}

/// A rig over the M3.1 layout `id` on `n_devices`, on the already-configured
/// bridge `rt`.
fn rig_for(id: &str, n_devices: usize, rt: FakeBridge) -> Rig {
    let cfg = Config {
        device_ordinals: (0..n_devices).collect(),
        max_batch_size: BS.max(16),
        max_seq_len: CACHE_SEQ_LEN,
        ..Config::default()
    };
    Rig::of_on(&cfg, &model_for(id), POOL, rt)
}

/// The rig of an `n`-device fixture (TP, or EP8/DP2 at eight).
fn rig(n_devices: usize, rt: FakeBridge) -> Rig {
    rig_for(if n_devices == 8 { EP8_DP2 } else { M31 }, n_devices, rt)
}

/// A rig with the adapter attached: its padding switches on for a DP8 export.
fn attach(ex: &mut MiniMaxM3DsparkSpecStepExecutor, rig: &Rig) {
    assert!(RuntimeSpecStepExecutor::set_unified_kv(ex, rig.kv.clone()));
}

fn kv_src(rig: &Rig) -> UnifiedKv {
    rig.kv.clone()
}

/// Two rows (ids `ids`): `prefill` chunks of three and two tokens, or a
/// width-one verify row each, cached to `cache_lengths`. `split` places the
/// rows on DP replicas (`data_parallel_splits`); none keeps them on one pool.
fn batch_at(
    rig: &mut Rig,
    prefill: bool,
    cache_lengths: [u32; 2],
    split: Option<&[usize]>,
    ids: [u64; 2],
) -> ReadyBatch {
    let tokens: [&[i64]; 2] = if prefill {
        [&[11, 12, 13], &[21, 22]]
    } else {
        [&[11], &[21]]
    };
    let rows: Vec<Row> = (0..2)
        .map(|i| {
            let cache = cache_lengths[i] as usize;
            if prefill {
                Row::prefill(ids[i], cache, tokens[i].len())
            } else {
                Row::verify(ids[i], cache, 1)
            }
        })
        .collect();
    let mut batch = match split {
        None => rig.batch(&rows),
        Some(split) => {
            let per_replica: Vec<Vec<Row>> = (0..split.len() - 1)
                .map(|r| {
                    (split[r]..split[r + 1])
                        .map(|i| rows[i].on(r as u32))
                        .collect()
                })
                .collect();
            let refs: Vec<&[Row]> = per_replica.iter().map(Vec::as_slice).collect();
            rig.batch_dp(&refs)
        }
    };
    batch.tokens.clear();
    for (i, s) in batch.sequences.iter_mut().enumerate() {
        s.active_tokens = SmallVec::from_slice(tokens[i]);
        batch.tokens.extend(tokens[i].iter().copied());
        s.is_prefilling = prefill;
    }
    batch
}

fn batch(rig: &mut Rig, prefill: bool, cache_lengths: [u32; 2]) -> ReadyBatch {
    batch_at(rig, prefill, cache_lengths, None, [1, 2])
}

fn step(batch: &ReadyBatch, k: usize) -> SpecStepInputs {
    SpecStepInputs {
        batch_size: 2,
        k,
        next_k: k,
        draft_tokens: (0..2)
            .map(|_| (0..k).map(|x| i64::try_from(x).unwrap()).collect())
            .collect(),
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch),
        per_row: None,
    }
}

/// Checks the score pair even when a step has no ranking carrier.
#[test]
fn a_per_row_map_stages_the_score_pair_on_every_step() {
    let slots = DsparkSlots::new(2).with_per_row_verify();
    let manifest = manifest_for(&slots, BS * 8, "stochastic", true);
    let mut ex =
        MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest).expect("valid per-row export");
    handles(&mut ex, 2);
    let mut rig = rig(2, bridge());
    attach(&mut ex, &rig);
    let b = batch(&mut rig, false, [8, 8]);
    // A verify step's carrier: K-wide score rows, one coefficient past.
    let carried = SpecStepInputs {
        per_row: Some(Box::new(crate::spec_runtime::zeroed_scores(2, K))),
        ..step(&b, K)
    };
    let _map = build_map(&mut ex, &carried, &b, &mut rig);
    // A context step wraps the zeroed carrier in, at the exported K it
    // proposes.
    let mut context = step(&b, 0);
    context.next_k = K;
    context.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let wrapped = crate::spec_runtime::per_row_context_inputs(true, &context);
    let _map = build_map(&mut ex, wrapped.as_ref(), &b, &mut rig);
    // A step without a carrier stages zeros at the declared width.
    let _map = build_map(&mut ex, &step(&b, K), &b, &mut rig);
}

/// Checks that the marker encodes the verify budget and the scalar sizes the logits.
#[test]
fn a_per_row_map_pins_the_merged_rows_marker_at_the_steps_verify_width() {
    let slots = DsparkSlots::new(2).with_per_row_verify();
    let manifest = manifest_for(&slots, BS * 8, "stochastic", true);
    let mut ex =
        MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest).expect("valid per-row export");
    handles(&mut ex, 2);
    let mut rig = rig(2, bridge().with_scalar_recording());
    attach(&mut ex, &rig);
    let marker = ex
        .slots()
        .merged_rows
        .expect("the merged-rows marker binds");
    let n_logits = ex.slots().return_n_logits;
    let b = batch(&mut rig, false, [8, 8]);
    // A verify step: each of the two rows carries its token and K drafts,
    // so the marker's extent is the merged count 2 * (K + 1).
    let _map = build_map(&mut ex, &step(&b, K), &b, &mut rig);
    let merged = i64::try_from(2 * (K + 1)).expect("the merged extent fits i64");
    let (dtype, shape) = staged_of(&rig.rt, marker);
    assert_eq!(dtype, Dtype::Uint8, "the marker is a uint8 extent");
    assert_eq!(shape, vec![merged], "the verify step's merged extent");
    // A plain step stages one logit per draft it verifies plus the bonus:
    // k + 1 at its verify width, full or narrowed.
    let full = i64::try_from(K + 1).expect("the exported width fits i64");
    assert_eq!(
        i64::from_le_bytes(staged_scalar(&rig.rt, n_logits)),
        full,
        "the full-width verify step's logits slots"
    );
    let _map = build_map(&mut ex, &step(&b, 3), &b, &mut rig);
    assert_eq!(
        i64::from_le_bytes(staged_scalar(&rig.rt, n_logits)),
        4,
        "the plain narrowed step's logits slots"
    );
    // The wrapped context step stages K-wide drafts, so its logits slot
    // rides one past the staged width: K + 1, not 1.
    let mut context = step(&b, 0);
    context.next_k = K;
    context.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let wrapped = crate::spec_runtime::per_row_context_inputs(true, &context);
    let _map = build_map(&mut ex, wrapped.as_ref(), &b, &mut rig);
    let (dtype, shape) = staged_of(&rig.rt, marker);
    assert_eq!(dtype, Dtype::Uint8, "the marker is a uint8 extent");
    assert_eq!(
        shape,
        vec![merged],
        "the wrapped context step's merged extent"
    );
    assert_eq!(
        i64::from_le_bytes(staged_scalar(&rig.rt, n_logits)),
        full,
        "the wrapped context step's logits slots"
    );
    // A narrowed per-row step stages its drafts at the exported K the graph
    // binds, so its logits slot is K + 1, while its marker pins the rung.
    let mut narrowed = step(&b, 3);
    narrowed.next_k = K;
    narrowed.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let narrowed = SpecStepInputs {
        per_row: Some(Box::new(crate::spec_runtime::zeroed_scores(2, K))),
        ..narrowed
    };
    let _map = build_map(&mut ex, &narrowed, &b, &mut rig);
    let (dtype, shape) = staged_of(&rig.rt, marker);
    assert_eq!(dtype, Dtype::Uint8, "the marker is a uint8 extent");
    assert_eq!(
        shape,
        vec![i64::from(2 + 2 * 3)],
        "the narrowed per-row step's merged extent"
    );
    assert_eq!(
        i64::from_le_bytes(staged_scalar(&rig.rt, n_logits)),
        full,
        "the narrowed per-row step's logits slots"
    );
}

/// Counts padded rows because the graph derives its budget from the launched shape.
#[test]
fn a_padded_narrowed_step_pins_the_marker_at_the_padded_rows_and_rung() {
    let mut rig = rig_for(EP8_DP2, 8, bridge().with_scalar_recording());
    let mut ex = per_row_ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let marker = ex
        .slots()
        .merged_rows
        .expect("the per-row EP8 export binds the merged-rows marker");
    // Both rows on replica 0: the pad grows each replica to two rows.
    let b = batch_at(&mut rig, false, [40, 300], Some(&[0, 0, 2]), [1, 2]);
    let mut narrowed = step(&b, 3);
    narrowed.next_k = K;
    narrowed.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let narrowed = SpecStepInputs {
        per_row: Some(Box::new(crate::spec_runtime::zeroed_scores(2, K))),
        ..narrowed
    };
    let padded = ex.padded(&b, &narrowed).expect("the pad grows replica 0");
    assert_eq!(padded.batch.batch_size(), 4, "two rows per replica");
    let _map = build_map(&mut ex, &padded.inputs, &padded.batch, &mut rig);
    let (dtype, shape) = staged_of(&rig.rt, marker);
    assert_eq!(dtype, Dtype::Uint8, "the marker is a uint8 extent");
    assert_eq!(
        shape,
        vec![i64::from(4 + 4 * 3)],
        "the padded narrowed step's merged extent"
    );
}

/// Checks that narrower rungs reserve enough memory to stage the full proposal width.
#[test]
fn a_per_row_step_reserves_room_at_the_staged_drafts_width() {
    let slots = DsparkSlots::new(2).with_per_row_verify();
    let manifest = manifest_for(&slots, BS * 8, "stochastic", true);
    let mut ex =
        MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest).expect("valid per-row export");
    handles(&mut ex, 2);
    let mut rig = rig(2, bridge().with_execute_recording());
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let b = batch(&mut rig, false, [8, 8]);
    let unified = kv_src(&rig);
    let kv = KvSrc::new(&unified);
    let lut = kv.effective_lut_width();
    let mut narrowed = step(&b, 3);
    narrowed.next_k = K;
    narrowed.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let narrowed = SpecStepInputs {
        per_row: Some(Box::new(crate::spec_runtime::zeroed_scores(2, K))),
        ..narrowed
    };
    let mut context = step(&b, 0);
    context.next_k = K;
    context.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let wrapped = crate::spec_runtime::per_row_context_inputs(true, &context);
    for inputs in [&narrowed, wrapped.as_ref()] {
        let staged = ex.map_bytes(&b, inputs.drafts_width(), lut, false);
        let rung = ex.map_bytes(&b, inputs.k, lut, false);
        assert!(
            staged[0] > rung[0],
            "device 0 needs more at the staged width {} than at the rung {}",
            inputs.drafts_width(),
            inputs.k
        );
    }
    // A device short of the K-sized need but not the rung-sized one must
    // sync before staging: the reverted rung sizing would skip the sync.
    let staged = ex.map_bytes(&b, narrowed.drafts_width(), lut, false);
    let rung = ex.map_bytes(&b, narrowed.k, lut, false);
    let free = rung[0] + SAVE_HEADROOM_BYTES;
    assert!(
        staged[0] + SAVE_HEADROOM_BYTES > free,
        "the K-sized need is short at the rung-sized free"
    );
    rig.rt.set_device_memory(vec![(80 << 30, free); 2]);
    let before = rig.rt.synchronize_devices_calls();
    let _ = ex.run_eager(&mut rig.rt, kv, &b, &narrowed);
    assert_eq!(
        rig.rt.synchronize_devices_calls(),
        before + 2,
        "the narrowed step syncs to make room at the staged width"
    );
}

/// Checks KV coverage for all staged positions at a narrowed rung, and for
/// the zeroed proposals a context step stages.
#[test]
fn a_per_row_step_stages_the_kv_window_at_the_staged_width() {
    let slots = DsparkSlots::new(2).with_per_row_verify();
    let per_row_manifest = manifest_for(&slots, BS * 8, "stochastic", true);
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(export(2), &per_row_manifest)
        .expect("valid per-row export");
    handles(&mut ex, 2);
    let mut rig = rig(2, bridge().with_scalar_recording().with_execute_recording());
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let b = batch(&mut rig, false, [8, 8]);
    // The narrowed per-row step: k = 3 is the average verify width, every
    // row still stages all K proposals the drafter computes.
    let mut narrowed = step(&b, 3);
    narrowed.next_k = K;
    narrowed.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let narrowed = SpecStepInputs {
        per_row: Some(Box::new(crate::spec_runtime::zeroed_scores(2, K))),
        ..narrowed
    };
    let kv = kv_src(&rig);
    let _map = ex.run_eager(&mut rig.rt, KvSrc::new(&kv), &b, &narrowed);
    let staged = u32::try_from(1 + K).expect("the staged window fits u32");
    for group in 0..=DRAFT_KV_GROUP {
        for d in 0..2 {
            assert_eq!(
                u32::from_le_bytes(staged_scalar(&rig.rt, ex.slots().kv_slot(group, d, 3))),
                staged,
                "group {group} device {d}: the window covers the staged width"
            );
        }
    }
    // A plain narrowed step stages its drafts at its verify width, so its
    // window keeps following the ladder.
    let _map = ex.run_eager(&mut rig.rt, KvSrc::new(&kv), &b, &step(&b, 3));
    let ladder = u32::try_from(1 + 3).expect("the ladder window fits u32");
    for group in 0..=DRAFT_KV_GROUP {
        for d in 0..2 {
            assert_eq!(
                u32::from_le_bytes(staged_scalar(&rig.rt, ex.slots().kv_slot(group, d, 3))),
                ladder,
                "group {group} device {d}: the plain step's window"
            );
        }
    }
    // The context leg: a context step of two decode rows, the zeroed
    // carrier the per-row layout binds on every step.
    let mut context = step(&b, 0);
    context.next_k = K;
    let mut staging = ContextStaging::default();
    let submitted = SpecContextForward::submit(&mut ex, &context, &b, &mut rig.rt, &mut staging)
        .expect("a per-row context step submits");
    drop(submitted);
    for group in 0..=DRAFT_KV_GROUP {
        for d in 0..2 {
            assert_eq!(
                u32::from_le_bytes(staged_scalar(&rig.rt, ex.slots().kv_slot(group, d, 3))),
                staged,
                "group {group} device {d}: the context step's window covers the staged width"
            );
        }
    }
    // The plain leg: a plain layout binds no score pair, so the context
    // step keeps its own inputs and the 1-wide window it always staged.
    let mut plain = MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest(2, BS * 8))
        .expect("valid plain export");
    handles(&mut plain, 2);
    attach(&mut plain, &rig);
    plain.initialize_runtime(&mut rig.rt).unwrap();
    let mut staging = ContextStaging::default();
    let submitted = SpecContextForward::submit(&mut plain, &context, &b, &mut rig.rt, &mut staging)
        .expect("a plain context step submits");
    drop(submitted);
    for group in 0..=DRAFT_KV_GROUP {
        for d in 0..2 {
            assert_eq!(
                u32::from_le_bytes(staged_scalar(&rig.rt, plain.slots().kv_slot(group, d, 3))),
                1,
                "group {group} device {d}: the plain context step's window"
            );
        }
    }
}

/// Checks that acceptance uses the device-chosen row length on synchronous steps.
#[test]
fn a_per_row_readback_bounds_each_row_by_the_length_the_device_chose() {
    let slots = DsparkSlots::new(2).with_per_row_verify();
    let manifest = manifest_for(&slots, BS * 8, "stochastic", true);
    let mut ex =
        MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest).expect("valid per-row export");
    handles(&mut ex, 2);
    ex.set_adaptive_width(true);
    ex.set_confidence_outputs(engine_core::config::ConfidenceOutputs {
        verify_lengths: true,
        ..engine_core::config::ConfidenceOutputs::default()
    });
    let mut rig = rig(2, bridge().with_execute_recording());
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    // The whole-batch verdict: row 0 verified 4 of its 7 drafts, row 1
    // verified 1; row 1's next token differs, so its verdict is scripted.
    set_outputs_width(&rig.rt, 2, K, &[4, 1]);
    rig.rt.set_tensor_meta(
        7002,
        FakeTensorMeta {
            dtype: Dtype::Int64,
            num_elements: 2,
            data: [41_i64, 42].iter().flat_map(|v| v.to_ne_bytes()).collect(),
        },
    );
    // The per-row verify lengths, one int32 per row, past the drafts.
    rig.rt.set_map_lookup("output4", 7004);
    rig.rt.set_tensor_meta(
        7004,
        FakeTensorMeta {
            dtype: Dtype::Int32,
            num_elements: 2,
            data: [4_u32, 1].iter().flat_map(|v| v.to_ne_bytes()).collect(),
        },
    );
    let scores = row_scores(2, K);
    rig.rt.set_map_lookup("output3", 7005);
    rig.rt.set_tensor_meta(
        7005,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: scores.len(),
            data: scores.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        },
    );
    let b = batch(&mut rig, false, [40, 300]);
    // A narrowed per-row verify step: k = 3 is the average width, every
    // row still binds all 7 proposals, and the carrier's scores rank them.
    let mut narrowed = step(&b, 3);
    narrowed.next_k = K;
    narrowed.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let narrowed = SpecStepInputs {
        per_row: Some(Box::new(engine_spec_step::PerRowVerify {
            draft_scores: smallvec![smallvec![0.9; K], smallvec![0.1; K]],
            score_coeffs: smallvec![0.5; K + 1],
        })),
        ..narrowed
    };
    let outputs = ex
        .execute_step(&narrowed, &b, &mut rig.rt)
        .unwrap_or_else(|err| panic!("the per-row readback refused a legal verdict: {err}"));
    assert_eq!(outputs.num_accepted.as_slice(), [4, 1]);
    assert_eq!(
        outputs
            .verify_lengths
            .as_ref()
            .expect("the readback read the lengths")
            .as_slice(),
        [4, 1],
        "each row's device-chosen verify length"
    );
    let read = outputs
        .next_draft_scores
        .as_ref()
        .expect("the readback read the scores");
    assert_eq!(read[1].as_slice(), &scores[K..]);
    // The committed row carries its accepted drafts plus the bonus token.
    let committed = engine_spec_step::assemble_committed_tokens(&narrowed, &outputs)
        .unwrap_or_else(|err| panic!("the per-row verdict did not commit: {err}"));
    assert_eq!(committed[0].as_slice(), [0, 1, 2, 3, 41]);
    assert_eq!(committed[0].len(), 5, "num_accepted 4 plus the bonus");
    assert_eq!(committed[1].as_slice(), [0, 42]);
}

/// Checks that the grammar trim stays within each row's staged mask.
#[test]
fn a_narrowed_per_row_step_stages_the_bitmask_at_the_exported_width() {
    let slots = DsparkSlots::new(2).with_per_row_verify();
    let manifest = manifest_for(&slots, BS * 8, "stochastic", true);
    let mut ex =
        MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest).expect("valid per-row export");
    handles(&mut ex, 2);
    ex.set_adaptive_width(true);
    let mut rig = rig(2, bridge());
    attach(&mut ex, &rig);
    let mut b = batch(&mut rig, false, [40, 300]);
    // Every row binds all K + 1 positions whatever the rung, each
    // position its own word, so a mis-rowed mask reads at once.
    let word = |row: usize, position: usize| 1_u32 << (row * (K + 1) + position);
    b.spec_bitmasks = Some(
        (0..2)
            .map(|row| {
                (0..=K)
                    .map(|position| Some(vec![word(row, position)]))
                    .collect()
            })
            .collect(),
    );
    // A narrowed per-row verify step: k = 3 is the ladder's rung, every
    // row still binds all 7 proposals, so the drafts stage K wide.
    let mut narrowed = step(&b, 3);
    narrowed.next_k = K;
    narrowed.draft_tokens = (0..2)
        .map(|_| (0..K).map(|x| i64::try_from(x).unwrap()).collect())
        .collect();
    let narrowed = SpecStepInputs {
        per_row: Some(Box::new(engine_spec_step::PerRowVerify {
            draft_scores: smallvec![smallvec![0.9; K], smallvec![0.1; K]],
            score_coeffs: smallvec![0.5; K + 1],
        })),
        ..narrowed
    };
    assert_eq!(
        narrowed.drafts_width(),
        K,
        "the drafts stage at the export width whatever the rung"
    );
    let wire_start = rig.rt.wire_slot_calls().len();
    let map = build_map(&mut ex, &narrowed, &b, &mut rig);
    let packed = ex.vocab_size.div_ceil(32);
    let staged = [
        2,
        i64::try_from(K + 1).unwrap(),
        i64::try_from(packed).unwrap(),
    ];
    // The pinned bitmask's positions: one past the staged drafts width,
    // K + 1 = 8 whatever the rung, never the rung's own k + 1 = 4.
    let call = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .find(|call| call.slot_idx == ex.slots.pinned_bitmask)
        .expect("the narrowed step wires its bitmask");
    assert_eq!(
        call.shape, staged,
        "the pinned bitmask stages at the exported width, not the rung"
    );
    // The device scratch's positions: the graph trims it to num_steps + 1,
    // so it must hold the same K + 1 positions per row.
    let wires: BTreeMap<_, _> = rig.rt.wire_slot_calls()[wire_start..]
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    assert_eq!(
        shape_of_wired(&rig, &wires, ex.slots.device_bitmask_scratch),
        staged,
        "the device scratch stages at the exported width, not the rung"
    );
    // Each position's first word is its own row's, not the adjacent row's.
    // SAFETY: the map owns the bitmask slot for the rest of the test.
    let words =
        unsafe { std::slice::from_raw_parts(call.ptr_addr as *const u32, 2 * (K + 1) * packed) };
    for row in 0..2 {
        for position in 0..=K {
            let start = (row * (K + 1) + position) * packed;
            assert_eq!(
                words[start],
                word(row, position),
                "row {row} position {position}: the walk's mask staged its own word"
            );
            assert!(
                words[start + 1..start + packed].iter().all(|&w| w == 0),
                "row {row} position {position}: the mask's tail words"
            );
        }
    }
    drop(map);
}

/// The sentinel a slot last wired, if it wired one.
fn wired_id(rt: &FakeBridge, slot: usize) -> Option<u32> {
    rt.wire_slot_calls()
        .into_iter()
        .rev()
        .find(|w| w.slot_idx == slot)
        .and_then(|w| w.tensor_id)
}

/// Reads geometry from the wired view because the upload uses arena
/// storage: the stager builds the view whole or at an arena offset.
fn staged_of(rt: &FakeBridge, slot: usize) -> (Dtype, Vec<i64>) {
    let id = wired_id(rt, slot).unwrap_or_else(|| panic!("slot {slot} wired no tensor"));
    view_of(rt, id).unwrap_or_else(|| panic!("view {id} is no staged view"))
}

/// Reads the latest wire because the scalar is refreshed on every stage.
/// `N` is the scalar's little-endian width.
fn staged_scalar<const N: usize>(rt: &FakeBridge, slot: usize) -> [u8; N] {
    rt.wire_scalar_slot_values()
        .into_iter()
        .rev()
        .find(|(wired, _)| *wired == slot)
        .map_or_else(
            || panic!("slot {slot} wired no scalar"),
            |(_, bytes)| bytes[..N].try_into().unwrap(),
        )
}

fn build_map(
    ex: &mut MiniMaxM3DsparkSpecStepExecutor,
    inputs: &SpecStepInputs,
    batch: &ReadyBatch,
    rig: &mut Rig,
) -> DsparkInputMap {
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let kv = kv_src(rig);
    let plan = ex.plan(batch, inputs.k, 0, KvSrc::new(&kv), false);
    ex.staged_map(&mut rig.rt, KvSrc::new(&kv), batch, inputs, &plan, true)
        .0
}

/// Binds an EP8 handshake's buffers, as `Executor::initialize` does.
fn ep_inputs(rig: &mut Rig, ex: &mut MiniMaxM3DsparkSpecStepExecutor) {
    let ep = crate::ep_init::EpHandshake {
        atomic_counters: (0..16)
            .map(|i| {
                rig.rt
                    .alloc_gpu_tensor_on("counter", &[400], Dtype::Int32, i % 8)
            })
            .collect(),
        pointer_tables: (0..6).map(|_| vec![1u64; 8].into_boxed_slice()).collect(),
        expert_load: Vec::new(),
    };
    ex.configure_ep(&mut rig.rt, Some(&ep)).unwrap();
}

fn set_outputs(rt: &FakeBridge, rows: usize) {
    set_outputs_width(rt, rows, K, &vec![1_i64; rows]);
}

/// Row `i`'s per-position scores carry the row index, so a readback or a
/// restore can tell every row's slice apart.
fn row_scores(rows: usize, k: usize) -> Vec<f32> {
    (0..rows * k)
        .map(|i| f32::from(u16::try_from(i / k).expect("the row index fits u16")))
        .collect()
}

fn set_outputs_width(rt: &FakeBridge, rows: usize, k: usize, counts: &[i64]) {
    assert_eq!(counts.len(), rows, "one accepted count per row");
    for (name, id, dtype, data) in [
        (
            "output0",
            7001,
            Dtype::Int64,
            counts
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        ),
        (
            "output1",
            7002,
            Dtype::Int64,
            vec![41_i64; rows]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        ),
        (
            "output2",
            7003,
            Dtype::Int64,
            (0..i64::try_from(rows * k).expect("rows * k fits i64"))
                .flat_map(i64::to_ne_bytes)
                .collect(),
        ),
    ] {
        rt.set_map_lookup(name, id);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype,
                num_elements: data.len() / dtype.size_bytes(),
                data,
            },
        );
    }
}

/// Scripts device-chosen lengths so acceptance can exceed the average width.
fn set_outputs_counts_and_lengths(rt: &FakeBridge, rows: usize, counts: &[i64], lengths: &[u32]) {
    assert_eq!(lengths.len(), rows, "one verified length per row");
    set_outputs_width(rt, rows, K, counts);
    for (name, id, dtype, data) in [
        (
            "output3",
            7005,
            Dtype::Float32,
            row_scores(rows, K)
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        ),
        (
            "output4",
            7006,
            Dtype::Int32,
            lengths
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        ),
    ] {
        rt.set_map_lookup(name, id);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype,
                num_elements: data.len() / dtype.size_bytes(),
                data,
            },
        );
    }
}

fn bridge() -> FakeBridge {
    FakeBridge::new().with_completion_flags()
}

fn recording_bridge() -> FakeBridge {
    bridge().with_execute_recording().with_graph_recording()
}

/// The allocation a wired tensor resolves to: itself, or the stager arena a
/// view sits in.
fn root_alloc(rig: &Rig, id: u32) -> engine_core::test_util::AllocCall {
    let (root, _) = rig.rt.view_root_id(id);
    rig.rt
        .alloc_calls()
        .into_iter()
        .find(|a| a.id == root)
        .unwrap_or_else(|| panic!("tensor {id} resolves to no allocation"))
}

/// `(dtype, shape)` of a view the stager created.
fn view_of(rt: &FakeBridge, id: u32) -> Option<(Dtype, Vec<i64>)> {
    rt.create_view_calls()
        .into_iter()
        .find(|v| v.view_id == id)
        .map(|v| (v.dtype, v.new_shape))
        .or_else(|| {
            rt.create_view_at_calls()
                .into_iter()
                .find(|v| v.view_id == id)
                .map(|v| (v.dtype, v.new_shape))
        })
}

/// Whether a range copy issued since `since` covers tensor `id`'s bytes.
fn copied_since(rig: &Rig, since: usize, id: u32) -> bool {
    let (root, at) = rig.rt.view_root_id(id);
    let len = rig.rt.device_bytes_id(id).len();
    rig.rt.range_copy_calls()[since..].iter().any(|c| {
        c.root_id == Some(root) && c.root_offset <= at && at + len <= c.root_offset + c.byte_len
    })
}

/// The sentinel behind a leaf view or an allocation, as the fake records it.
fn shape_of_wired(rig: &Rig, wires: &BTreeMap<usize, Option<u32>>, slot: usize) -> Vec<i64> {
    let id = wires[&slot].expect("a tensor");
    if let Some(a) = rig.rt.alloc_calls().iter().find(|a| a.id == id) {
        return a.shape.clone();
    }
    if let Some((_, shape)) = view_of(&rig.rt, id) {
        return shape;
    }
    for g in 0..rig.kv.n_groups() {
        let b = rig.kv.cache().leaf_binding(rig.kv.group_leaf(g));
        for d in 0..rig.kv.n_devices() {
            if (rig.kv.kv_blocks(g, d).as_ptr() as usize >> 3) as u32 == id {
                return b.shape.clone();
            }
        }
    }
    panic!("slot {slot} wires an unknown tensor {id}");
}

#[test]
fn ep8_dp2_metadata_is_local_and_ep_buffers_are_shared() {
    let slots = DsparkSlots::with_ep(8, true);
    let mut ex = ep8_dp2_adapter();
    let mut rig = rig(8, bridge());
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let mut ids = 0u64;
    for split in [[0usize, 1, 2], [0, 2, 2]] {
        ids += 2;
        let b = batch_at(&mut rig, false, [40, 300], Some(&split), [ids - 1, ids]);
        assert!(ex.validate_batch(&b, K).is_ok());
        let wire_start = rig.rt.wire_slot_calls().len();
        let _map = build_map(&mut ex, &step(&b, K), &b, &mut rig);
        let wires: BTreeMap<_, _> = rig.rt.wire_slot_calls()[wire_start..]
            .iter()
            .map(|w| (w.slot_idx, w.tensor_id))
            .collect();
        for d in 0..8 {
            let r = d / 4;
            let row_count = i64::try_from(split[r + 1] - split[r]).unwrap();
            assert_eq!(
                shape_of_wired(&rig, &wires, slots.kv_slot(0, d, 1)),
                [row_count]
            );
            assert_eq!(
                shape_of_wired(&rig, &wires, slots.kv_slot(0, d, 2))[0],
                row_count
            );
            // All three groups read the device's one cache-length buffer.
            for group in 1..3 {
                assert_eq!(
                    wires[&slots.kv_slot(group, d, 1)],
                    wires[&slots.kv_slot(0, d, 1)]
                );
            }
        }
        assert_eq!(
            ex.constants.as_ref().unwrap().pointers,
            vec![vec![1u64; 8].into_boxed_slice(); 6]
        );
    }
}

/// The EP8/DP2 adapter over a counting export: the recorded graph with one
/// `[62, 32]` uint64 tally per device after the pointer tables.
fn counting_ep8_adapter() -> MiniMaxM3DsparkSpecStepExecutor {
    let recorded: serde_json::Value = serde_json::from_str(include_str!(
        "../../engine-core/tests/testdata/m31_dspark_contract.json"
    ))
    .unwrap();
    let slots = DsparkSlots::with_ep(8, true);
    // A counting export without the split records, so the tallies sit at
    // the slots `DsparkSlots::with_ep` names.
    let mut inputs: Vec<serde_json::Value> = recorded["layouts"]["ep8_dp2"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|input| {
            !input["name"]
                .as_str()
                .is_some_and(|name| name.ends_with(".mixed_step_split"))
        })
        .cloned()
        .collect();
    for d in 0..8 {
        inputs[d]["shape"] = json!([1, 2 * (K + 1), 9]);
        inputs[slots.signal_buffer + d]["shape"] = json!([16]);
    }
    let after_pointers = slots.ep_pointer_tensors.unwrap() + 6;
    let tallies = (0..8).map(|d| {
        json!({"kind": "buffer", "dtype": "DType.uint64", "shape": [62, 32],
            "device": format!("gpu:{d}")})
    });
    inputs.splice(after_pointers..after_pointers, tallies);
    for (i, input) in inputs.iter_mut().enumerate() {
        input["index"] = i.into();
    }
    let (config, mut contract) = ep8_export(2, 4);
    contract["eplb_expert_load"] = true.into();
    let manifest = json!({"submodel": engine_core::minimax_m3_dspark_contract::SUBMODEL,
        "num_inputs": inputs.len(), "inputs": inputs, "acceptance_mode": "greedy",
        "m31_dspark_contract": contract});
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(config, &manifest).unwrap();
    handles(&mut ex, 8);
    ex
}

/// An EP8 handshake whose tallies are `elems` uint64 each, or none.
fn counting_handshake(rig: &mut Rig, tallies: Option<i64>) -> crate::ep_init::EpHandshake {
    crate::ep_init::EpHandshake {
        atomic_counters: (0..16)
            .map(|i| {
                rig.rt
                    .alloc_gpu_tensor_on("counter", &[400], Dtype::Int32, i % 8)
            })
            .collect(),
        pointer_tables: (0..6).map(|_| vec![1u64; 8].into_boxed_slice()).collect(),
        expert_load: tallies.map_or_else(Vec::new, |elems| {
            (0..8)
                .map(|d| {
                    rig.rt
                        .alloc_zeroed_gpu_tensor_on("tally", &[elems], Dtype::Uint64, d)
                })
                .collect()
        }),
    }
}

#[test]
fn a_counting_export_wires_each_devices_tally_after_the_pointer_tables() {
    let slots = DsparkSlots::with_expert_load(8, true, None, false, true);
    let first = slots.eplb_expert_load.expect("a counting layout");
    let mut ex = counting_ep8_adapter();
    let mut rig = rig(8, bridge());
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();

    let missing = counting_handshake(&mut rig, None);
    let err = ex.configure_ep(&mut rig.rt, Some(&missing)).unwrap_err();
    assert!(err.contains("beside the MEF"), "{err}");
    let wrong = counting_handshake(&mut rig, Some(62 * 33));
    let err = ex.configure_ep(&mut rig.rt, Some(&wrong)).unwrap_err();
    assert!(err.contains("not the EPLB sidecar's size"), "{err}");

    let ep = counting_handshake(&mut rig, Some(62 * 32));
    ex.configure_ep(&mut rig.rt, Some(&ep)).unwrap();
    let b = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [1, 2]);
    let wire_start = rig.rt.wire_slot_calls().len();
    let _map = build_map(&mut ex, &step(&b, K), &b, &mut rig);
    let wires: BTreeMap<_, _> = rig.rt.wire_slot_calls()[wire_start..]
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    for d in 0..8 {
        let id = wires[&(first + d)].expect("a tally");
        assert_eq!(view_of(&rig.rt, id), Some((Dtype::Uint64, vec![62, 32])));
        let root = root_alloc(&rig, id);
        assert_eq!((root.name.as_str(), root.device_index), ("tally", d));
    }
}

/// At EP8/DP8 each device is its own TP1 replica: it holds every KV head and
/// sees only its replica's rows, and the feed takes nine bounds.
#[test]
fn ep8_dp8_stages_one_replica_per_device_and_feeds_nine_bounds() {
    let slots = DsparkSlots::with_ep(8, true);
    let mut rig = rig_for(EP8_DP8, 8, recording_bridge());
    let mut ex = ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    // Exact splits: this test is about the unpadded feed.
    ex.padding = ReplicaPadding::Off;
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    // Rows on replicas 0 and 5; the other six are empty.
    let split = [0usize, 1, 1, 1, 1, 1, 2, 2, 2];
    let b = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
    assert!(ex.validate_batch(&b, K).is_ok());
    let mut previous: Option<Box<dyn Any + Send>> = None;
    let mut map = BTreeMap::new();
    for _ in 0..2 {
        let from = rig.rt.wire_slot_calls().len();
        let state = ex
            .launch_overlap_with(
                &step(&b, K),
                &b,
                &mut rig.rt,
                &helpers,
                previous.as_deref(),
                &[1, 0],
            )
            .map(|(inflight, _)| inflight)
            .unwrap();
        let current = state.downcast_ref::<InFlight>().unwrap();
        if previous.is_none() {
            map = rig.rt.wire_slot_calls()[from..]
                .iter()
                .map(|w| (w.slot_idx, w.tensor_id))
                .collect();
        } else {
            assert_overlap_feed(&rig.rt, &ex.slots, current, &map, &split);
        }
        previous = Some(state);
    }
    for d in 0..8 {
        let rows = i64::try_from(split[d + 1] - split[d]).unwrap();
        assert_eq!(shape_of_wired(&rig, &map, slots.kv_slot(0, d, 1)), [rows]);
        assert_eq!(shape_of_wired(&rig, &map, slots.kv_slot(0, d, 2))[0], rows);
        // Each group holds all of its KV heads on the replica's device: four
        // target heads, the indexer's one, the drafter's four.
        for (group, heads) in [4, 1, 4].into_iter().enumerate() {
            assert_eq!(
                shape_of_wired(&rig, &map, slots.kv_slot(group, d, 0))[4],
                heads,
                "group {group}"
            );
        }
    }
    let kv = kv_src(&rig);
    let shape = ex
        .plan(&b, K, 0, KvSrc::new(&kv), false)
        .shape(&step(&b, K));
    assert_eq!(shape.rows, [1, 0, 0, 0, 0, 1, 0, 0]);
}

/// An unpadded EP8/DP8 rig with the adapter ready to stage maps.
fn ep8_dp8_rig() -> (Rig, MiniMaxM3DsparkSpecStepExecutor) {
    let mut rig = rig_for(EP8_DP8, 8, recording_bridge());
    let mut ex = ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    ex.padding = ReplicaPadding::Off;
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    (rig, ex)
}

/// The `data_parallel_splits` host slot `map` holds now.
fn staged_split(rt: &FakeBridge, slots: &DsparkSlots) -> [i64; 9] {
    let call = rt
        .wire_scalar_slot_calls()
        .into_iter()
        .find(|c| c.slot_idx == slots.data_parallel_splits)
        .expect("wired");
    assert_eq!(call.shape, [9]);
    // SAFETY: the caller keeps the map alive; the slot holds nine i64s.
    unsafe { *(call.ptr_addr as *const [i64; 9]) }
}

/// The graph derives its widest replica, which sizes the `lm_head` padding of
/// `--logits-delivery replica`, from `data_parallel_splits` on the host, so
/// a capture must pin the split it was taken with. Its key is the per-replica
/// row counts, and two batches that key alike stage the same split.
#[test]
fn a_capture_key_pins_the_staged_replica_split() {
    let (mut rig, ex) = ep8_dp8_rig();
    let split = [0usize, 1, 1, 1, 1, 1, 2, 2, 2];
    let a = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
    let b = batch_at(&mut rig, false, [77, 5], Some(&split), [3, 4]);
    let kv = kv_src(&rig);
    let plan_a = ex.plan(&a, K, 0, KvSrc::new(&kv), false);
    let plan_b = ex.plan(&b, K, 0, KvSrc::new(&kv), false);
    assert_eq!(plan_a.shape(&step(&a, K)), plan_b.shape(&step(&b, K)));

    let (mut map, _, _) = ex.staged_map(
        &mut rig.rt,
        KvSrc::new(&kv),
        &a,
        &step(&a, K),
        &plan_a,
        true,
    );
    let captured = staged_split(&rig.rt, &ex.slots);
    assert_eq!(captured, [0, 1, 1, 1, 1, 1, 2, 2, 2]);
    let _ = ex.stage(
        &mut rig.rt,
        KvSrc::new(&kv),
        &b,
        &step(&b, K),
        &plan_b,
        &mut map,
    );
    assert_eq!(staged_split(&rig.rt, &ex.slots), captured);
}

/// A captured map refuses a batch split differently rather than replaying
/// the padding its graph recorded for the old split.
#[test]
#[should_panic(expected = "M3 DSpark map replica split changed")]
fn a_captured_map_refuses_another_replica_split() {
    let (mut rig, ex) = ep8_dp8_rig();
    let a = batch_at(
        &mut rig,
        false,
        [40, 300],
        Some(&[0, 1, 1, 1, 1, 1, 2, 2, 2]),
        [1, 2],
    );
    let c = batch_at(
        &mut rig,
        false,
        [40, 300],
        Some(&[0, 0, 1, 1, 1, 1, 2, 2, 2]),
        [1, 2],
    );
    let kv = kv_src(&rig);
    let plan_a = ex.plan(&a, K, 0, KvSrc::new(&kv), false);
    let plan_c = ex.plan(&c, K, 0, KvSrc::new(&kv), false);
    let (mut map, _, _) = ex.staged_map(
        &mut rig.rt,
        KvSrc::new(&kv),
        &a,
        &step(&a, K),
        &plan_a,
        true,
    );
    let _ = ex.stage(
        &mut rig.rt,
        KvSrc::new(&kv),
        &c,
        &step(&c, K),
        &plan_c,
        &mut map,
    );
}

/// An EP8 adapter over a packed NVFP4 export: the sidecar a `float4_e2m1fn`
/// export would declare, built from the packed slot layout.
fn packed_ep8_adapter(dp: usize, max_batch_size: usize) -> MiniMaxM3DsparkSpecStepExecutor {
    let slots = DsparkSlots::with_kv_layout(8, true, false, true);
    let mut inputs: Vec<_> = slots
        .expected_inputs("uint8")
        .iter()
        .enumerate()
        .map(|(i, input)| json!({"index": i, "dtype": format!("DType.{}", input.dtype), "shape": []}))
        .collect();
    for d in 0..8 {
        inputs[d]["shape"] = json!([4 / (8 / dp), max_batch_size.div_ceil(dp) * (K + 1), 9]);
        inputs[slots.signal_buffer + d]["shape"] = json!([16]);
    }
    // The EP buffers are sized statically, as in every EP export's sidecar.
    let counters = slots.ep_atomic_counters.expect("an EP layout");
    let pointers = slots.ep_pointer_tensors.expect("an EP layout");
    for i in 0..engine_core::EP_NUM_GROUPS * 8 {
        inputs[counters + i]["shape"] = json!([1600]);
    }
    for i in 0..3 * engine_core::EP_NUM_GROUPS {
        inputs[pointers + i]["shape"] = json!([8]);
    }
    let (mut config, contract) = ep8_export(dp, max_batch_size);
    config.target_kv_dtype = "uint8";
    let manifest = json!({"submodel": engine_core::minimax_m3_dspark_contract::SUBMODEL,
        "num_inputs": slots.total, "inputs": inputs, "acceptance_mode": "greedy",
        "m31_dspark_contract": contract});
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(config, &manifest).unwrap();
    handles(&mut ex, 8);
    ex
}

/// The M3.1 layout `id` stored as packed NVFP4, with the drafter's group
/// appended after the scales groups the way `engine-cli` orders them.
fn packed_model_for(id: &str) -> engine_core::ModelParams {
    let mut model = m31_params(id);
    model
        .kv_cache_configs
        .push(spec_draft_kv_group(EP8_DP8, engine_core::SpecAlgorithm::Dspark).expect("declared"));
    model.apply_kv_cache_format("float4_e2m1fn").unwrap();
    model
}

/// A packed target gives each of its two groups a scales leaf: the record
/// wires the leaf beside the values, a packed page stride, and the scales
/// leaf's own page table, while the drafter keeps its bf16 record.
#[test]
fn a_packed_target_wires_each_scales_leaf_beside_its_values() {
    let slots = DsparkSlots::with_kv_layout(8, true, false, true);
    let model = packed_model_for(EP8_DP8);
    // Target, indexer, their two scales groups, then the drafter's.
    assert_eq!(model.kv_cache_configs.len(), slots.pool_leaves());
    let cfg = Config {
        device_ordinals: (0..8).collect(),
        max_batch_size: 16,
        max_seq_len: CACHE_SEQ_LEN,
        ..Config::default()
    };
    let mut rig = Rig::of_on(&cfg, &model, 96 << 30, bridge());
    let mut ex = packed_ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    ex.padding = ReplicaPadding::Off;
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let split = [0usize, 1, 1, 1, 1, 1, 2, 2, 2];
    let b = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
    assert!(ex.validate_batch(&b, K).is_ok());
    let from = rig.rt.wire_slot_calls().len();
    let _map = build_map(&mut ex, &step(&b, K), &b, &mut rig);
    let wires: BTreeMap<_, _> = rig.rt.wire_slot_calls()[from..]
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    let scalars = rig.rt.wire_scalar_slot_calls();
    for d in 0..8 {
        let rows = i64::try_from(split[d + 1] - split[d]).unwrap();
        // heads, packed head width, scale head width, per group.
        for (group, heads) in [(0, 4), (1, 1)] {
            let values = shape_of_wired(&rig, &wires, slots.kv_slot(group, d, 0));
            let scale_slot = |field| slots.kv_scale_slot(group, d, field).unwrap();
            let scales = shape_of_wired(&rig, &wires, scale_slot(0));
            assert_eq!((values[4], values[5]), (heads, 64), "group {group} values");
            assert_eq!((scales[4], scales[5]), (heads, 8), "group {group} scales");
            assert_ne!(wires[&slots.kv_slot(group, d, 0)], wires[&scale_slot(0)]);
            // The scales' page table is its own, shaped like the values'.
            let table = shape_of_wired(&rig, &wires, scale_slot(2));
            assert_eq!(table[0], rows);
            assert_eq!(
                table,
                shape_of_wired(&rig, &wires, slots.kv_slot(group, d, 2))
            );
            let stride = scalars
                .iter()
                .rev()
                .find(|c| c.slot_idx == scale_slot(1))
                .expect("the scales' page stride is wired");
            // SAFETY: `_map` is alive and the slot holds one i64.
            let stride = unsafe { *(stride.ptr_addr as *const i64) };
            assert_eq!(
                stride,
                rig.kv.group_page_stride(slots.scales_leaf(group).unwrap())
            );
            // The dispatch record still follows the scales.
            assert_eq!(
                shape_of_wired(&rig, &wires, slots.kv_slot(group, d, 6)),
                [2]
            );
        }
        // The drafter's group keeps its eight-input record and bf16 blocks.
        let draft = shape_of_wired(&rig, &wires, slots.kv_slot(DRAFT_KV_GROUP, d, 0));
        assert_eq!((draft[4], draft[5]), (4, 128));
        assert_eq!(slots.kv_scale_slot(DRAFT_KV_GROUP, d, 0), None);
    }
}

#[test]
fn every_declared_slot_is_wired_with_its_dtype_and_device() {
    for (n, prefill) in [(1, false), (2, false), (2, true)] {
        let mut rig = rig(n, bridge());
        let mut ex = adapter(n);
        attach(&mut ex, &rig);
        let b = batch(&mut rig, prefill, if prefill { [0, 0] } else { [40, 300] });
        let _map = build_map(
            &mut ex,
            &step(&b, if prefill { 0 } else { K }),
            &b,
            &mut rig,
        );
        let wires: BTreeMap<_, _> = rig
            .rt
            .wire_slot_calls()
            .iter()
            .map(|w| (w.slot_idx, w.tensor_id))
            .collect();
        let scalars: BTreeMap<_, _> = rig
            .rt
            .wire_scalar_slot_calls()
            .iter()
            .map(|w| (w.slot_idx, w.dtype))
            .collect();
        assert_eq!(
            rig.rt.wire_slot_calls().len(),
            wires.len(),
            "no slot wired twice"
        );
        assert_eq!(wires.len() + scalars.len(), ex.slots.total, "TP{n}");
        let allocs = rig.rt.alloc_calls();
        for (slot, want) in ex.slots.expected_inputs("float8_e4m3fn").iter().enumerate() {
            if want.placement == Placement::Cpu {
                assert_eq!(
                    scalars[&slot].max_dtype_name(),
                    Some(want.dtype),
                    "{}",
                    want.name
                );
            } else if let Some((dtype, _)) = wires[&slot].and_then(|id| view_of(&rig.rt, id)) {
                // A staged input: a view into its device's arena.
                let root = root_alloc(&rig, wires[&slot].unwrap());
                assert_eq!(
                    Placement::Gpu(root.device_index),
                    want.placement,
                    "{}",
                    want.name
                );
                assert_eq!(dtype.max_dtype_name(), Some(want.dtype), "{}", want.name);
            } else if let Some(alloc) = allocs.iter().find(|a| Some(a.id) == wires[&slot]) {
                assert_eq!(
                    Placement::Gpu(alloc.device_index),
                    want.placement,
                    "{}",
                    want.name
                );
                assert_eq!(
                    alloc.dtype.max_dtype_name(),
                    Some(want.dtype),
                    "{}",
                    want.name
                );
            } else {
                // A KV record: the leaf's own view, at the exported dtype.
                let group = (0..rig.kv.n_groups())
                    .find(|&g| {
                        (0..n).any(|d| {
                            Some((rig.kv.kv_blocks(g, d).as_ptr() as usize >> 3) as u32)
                                == wires[&slot]
                        })
                    })
                    .unwrap_or_else(|| panic!("{} is not a known tensor", want.name));
                let b = rig.kv.cache().leaf_binding(rig.kv.group_leaf(group));
                assert_eq!(b.dtype.max_dtype_name(), Some(want.dtype), "{}", want.name);
            }
        }
        // The score scratch is the spec export's: K + 1 rows per request.
        let scratch = allocs
            .iter()
            .find(|a| Some(a.id) == wires[&ex.slots.indexer_score_scratch])
            .unwrap();
        assert_eq!(scratch.shape, [i64::try_from(4 / n).unwrap(), 32, 9]);
    }
}

/// The u32 host scalar wired at `slot` since call `from`; the map that owns it
/// must still be alive.
fn host_u32(rt: &FakeBridge, from: usize, slot: usize) -> u32 {
    let call = rt
        .wire_scalar_slot_calls()
        .into_iter()
        .skip(from)
        .find(|c| c.slot_idx == slot)
        .expect("wired");
    assert_eq!(call.dtype, Dtype::Uint32);
    // SAFETY: the caller keeps the map alive; the slot is one u32.
    unsafe { *(call.ptr_addr as *const u32) }
}

/// The target's MSA groups get one host `max_cache_length`, the deployment's
/// ceiling, whatever the batch reaches, so a request's indexer top-k does not
/// depend on its batchmates. The drafter's group, dense SWA attention, keeps
/// the batch's reach.
#[test]
fn target_groups_feed_one_indexer_ceiling_whatever_the_batch_reaches() {
    let mut rig = rig(2, bridge());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let ceiling = u32::try_from(MAX_SEQ_LEN + K + 1).unwrap();
    let mut drafter = Vec::new();
    for (i, (prefill, lengths)) in [(false, [40, 40]), (false, [40, 900]), (true, [0, 512])]
        .into_iter()
        .enumerate()
    {
        let from = rig.rt.wire_scalar_slot_calls().len();
        let b = batch_at(
            &mut rig,
            prefill,
            lengths,
            None,
            [10 * i as u64 + 1, 10 * i as u64 + 2],
        );
        let k = if prefill { 0 } else { K };
        let _map = build_map(&mut ex, &step(&b, k), &b, &mut rig);
        for group in 0..2 {
            for d in 0..2 {
                assert_eq!(
                    host_u32(&rig.rt, from, ex.slots.kv_slot(group, d, 4)),
                    ceiling,
                    "group {group} device {d} at {lengths:?}"
                );
            }
        }
        drafter.push(host_u32(
            &rig.rt,
            from,
            ex.slots.kv_slot(DRAFT_KV_GROUP, 0, 4),
        ));
    }
    // Verify rows reach cache + K + 1, plus the drafter's 7-wide block.
    assert_eq!(drafter[0], 40 + 8 + 7);
    assert_eq!(drafter[1], 900 + 8 + 7);
}

/// M3's MSA groups take the device record `[batch, max_cache_valid_len]`, which
/// their kernels do not read, pinned to the ceiling; the drafter's group takes
/// the host split-K record, its draft copy rebuilt at the block's width.
#[test]
fn dispatch_records_follow_each_group_s_schema() {
    let mut rig = rig(2, bridge());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let b = batch(&mut rig, false, [40, 300]);
    let from = rig.rt.range_copy_calls().len();
    let _map = build_map(&mut ex, &step(&b, K), &b, &mut rig);
    let wires: BTreeMap<_, _> = rig
        .rt
        .wire_slot_calls()
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    let ceiling = i64::try_from(MAX_SEQ_LEN + K + 1).unwrap();
    let record: Vec<u8> = [2_i64, ceiling]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    for group in 0..2 {
        for d in 0..2 {
            for field in [6, 7] {
                let id = wires[&ex.slots.kv_slot(group, d, field)].expect("wired");
                assert!(copied_since(&rig, from, id), "uploaded");
                assert_eq!(
                    rig.rt.device_bytes_id(id),
                    record,
                    "group {group} device {d}"
                );
            }
        }
    }
    let scalars = rig.rt.wire_scalar_slot_calls();
    let host = |slot: usize| {
        let call = scalars.iter().rev().find(|c| c.slot_idx == slot).unwrap();
        assert_eq!(call.shape, [4]);
        // SAFETY: `_map` is alive and the slot holds four i64.
        unsafe { std::slice::from_raw_parts(call.ptr_addr as *const i64, 4).to_vec() }
    };
    let dispatch = host(ex.slots.kv_slot(DRAFT_KV_GROUP, 1, 6));
    let draft_dispatch = host(ex.slots.kv_slot(DRAFT_KV_GROUP, 1, 7));
    assert_eq!(dispatch[1], 8, "verify width K + 1");
    assert_eq!(draft_dispatch[1], 7, "the drafter's block");
    assert_eq!(dispatch[3], draft_dispatch[3]);
}

/// Every map, a capture's or an eager step's, stages its device copies from
/// fresh page-locked pads through the pad handle, so no copy blocks the host
/// behind the step in flight. A capture's map also backs the bitmask the
/// graph copies itself with page-locked memory; an eager map, dropped once
/// its forward is enqueued, keeps it on the heap.
#[test]
fn every_map_stages_device_copies_from_pinned_pads() {
    let mut rig = rig(2, bridge().with_host_pads());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let b = batch(&mut rig, false, [40, 300]);
    let inputs = step(&b, K);
    let kv = kv_src(&rig);
    let plan = ex.plan(&b, inputs.k, 0, KvSrc::new(&kv), false);
    let pinned = |rt: &FakeBridge, addr: usize| rt.host_pad_addrs().contains(&addr);

    let _retained = ex.staged_map(&mut rig.rt, KvSrc::new(&kv), &b, &inputs, &plan, true);
    let copies = rig.rt.range_copy_calls();
    assert!(!copies.is_empty());
    assert!(copies.iter().all(|c| c.from_pad));
    assert!(rig.rt.copy_to_tensor_calls().is_empty(), "no pageable copy");
    let mask = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .rev()
        .find(|c| c.slot_idx == ex.slots.pinned_bitmask)
        .unwrap();
    assert!(pinned(&rig.rt, mask.ptr_addr));

    // Its buffers zero on the stream: a map is built while a step is in
    // flight, and an upload of host zeros would wait for that step.
    let inputs_allocated: Vec<_> = rig
        .rt
        .alloc_calls()
        .into_iter()
        .filter(|a| a.name.starts_with("_m3_dspark_arena") || a.name == "_m3_dspark_input")
        .collect();
    assert!(!inputs_allocated.is_empty());
    assert!(inputs_allocated.iter().all(|a| a.zeroed_on_stream));

    let _eager = ex.staged_map(&mut rig.rt, KvSrc::new(&kv), &b, &inputs, &plan, false);
    assert!(
        rig.rt.range_copy_calls()[copies.len()..]
            .iter()
            .all(|c| c.from_pad)
    );
    let mask = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .rev()
        .find(|c| c.slot_idx == ex.slots.pinned_bitmask)
        .unwrap();
    assert!(
        !pinned(&rig.rt, mask.ptr_addr),
        "an eager map's bitmask is heap"
    );
}

/// A capture's map is restaged in place while its last step may still be
/// queued: each stage takes fresh pads and drops them at the send, yet every
/// copy lands its own stage's bytes and a forward queued between two stages
/// reads the first, because the driver holds each pad until its copy runs.
#[test]
fn a_retained_map_restaged_under_queued_copies_lands_each_stage() {
    let mut rig = rig(2, bridge().with_host_pads().with_deferred_copies());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let mut b = batch(&mut rig, false, [40, 300]);
    let inputs = step(&b, K);
    let kv = kv_src(&rig);
    let plan = ex.plan(&b, inputs.k, 0, KvSrc::new(&kv), false);
    let (mut map, _sent, _late) =
        ex.staged_map(&mut rig.rt, KvSrc::new(&kv), &b, &inputs, &plan, true);
    let tokens = rig
        .rt
        .wire_slot_calls()
        .into_iter()
        .rev()
        .find(|w| w.slot_idx == ex.slots.tokens)
        .and_then(|w| w.tensor_id)
        .unwrap();
    let token_bytes =
        |b: &ReadyBatch| -> Vec<u8> { b.tokens.iter().flat_map(|t| t.to_ne_bytes()).collect() };
    let view = engine_core::TensorHandle::test_sentinel(tokens);
    let mut reads = vec![(rig.rt.queue_read(&view), token_bytes(&b))];
    for _ in 0..2 {
        b.tokens[0] += 1;
        let inputs = step(&b, K);
        let _sent = ex.stage(&mut rig.rt, KvSrc::new(&kv), &b, &inputs, &plan, &mut map);
        reads.push((rig.rt.queue_read(&view), token_bytes(&b)));
    }
    assert!(rig.rt.queued_ops(0) > 0, "nothing ran yet");
    rig.rt.drain_all();
    for (ticket, want) in reads {
        assert_eq!(rig.rt.read_result(ticket), Some(want));
    }
}

#[test]
fn context_forward_applies_the_current_row_grammar_mask() {
    let mut rig = rig(2, bridge());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let mut b = batch(&mut rig, true, [40, 300]);
    b.sequences[0].token_mask = Some(vec![0b101]);
    let _map = build_map(&mut ex, &step(&b, 0), &b, &mut rig);
    let slots = rig.rt.wire_scalar_slot_calls();
    let mask = slots
        .iter()
        .rev()
        .find(|c| c.slot_idx == ex.slots.pinned_bitmask)
        .unwrap();
    assert_eq!(mask.shape[1], 1);
    // SAFETY: the map owns the host bitmask until this scope ends.
    let first_word = unsafe { *(mask.ptr_addr as *const u32) };
    assert_eq!(first_word, 0b101);
}

#[test]
fn batches_the_export_cannot_verify_are_refused_before_launch() {
    let mut rig = rig(2, bridge().with_execute_recording());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    let good = batch_at(&mut rig, false, [40, 300], None, [1, 2]);
    assert!(ex.validate_batch(&good, K).is_ok());
    assert!(ex.validate_batch(&good, 3).is_err(), "another K");
    let mut sampled = good.clone();
    sampled.sequences[0].sampling.temperature = 0.7;
    assert!(ex.validate_batch(&sampled, K).is_err());
    // Past the ceiling the score scratch covers.
    let far = batch_at(
        &mut rig,
        false,
        [40, u32::try_from(MAX_SEQ_LEN + 1).unwrap()],
        None,
        [3, 4],
    );
    assert!(ex.validate_batch(&far, K).is_err());
    let mut two_groups = good.clone();
    two_groups.kv_inputs.per_group_dispatch_metadata.pop();
    assert!(ex.validate_batch(&two_groups, K).is_err());
    assert!(
        ex.execute_step(&step(&sampled, K), &sampled, &mut rig.rt)
            .is_err()
    );
    assert!(
        rig.rt.execute_model_with_calls().is_empty(),
        "refused batches never launch"
    );
    assert!(!ex.warmup_spec_capture(&mut rig.rt, &good, K).engaged());
}

fn graph_outputs(rt: &FakeBridge) {
    for (name, id, values) in [
        ("output0", 7001, vec![0_i64, 7]),
        ("output1", 7002, vec![41, 42]),
        ("output2", 7003, (0..14).collect()),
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

#[test]
fn verify_and_prefill_steps_parse_the_graph_s_outputs() {
    let mut rig = rig(2, bridge().with_execute_recording());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    graph_outputs(&rig.rt);
    let b = batch_at(&mut rig, false, [40, 300], None, [1, 2]);
    let out = ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    assert_eq!(out.num_accepted.as_slice(), [0, 7]);
    assert_eq!(out.next_tokens.as_slice(), [41, 42]);
    assert_eq!(
        out.next_draft_tokens[1].as_slice(),
        [7, 8, 9, 10, 11, 12, 13]
    );
    let prefill = batch_at(&mut rig, true, [0, 0], None, [3, 4]);
    let out = ex
        .execute_step(
            &crate::spec_runtime::spec_step_inputs(&prefill, 0, K).unwrap(),
            &prefill,
            &mut rig.rt,
        )
        .unwrap();
    assert_eq!(out.next_tokens.as_slice(), [41, 42]);
    assert_eq!(rig.rt.execute_model_with_calls().len(), 2);
    assert!(
        ex.execute_step(
            &crate::spec_runtime::spec_step_inputs(&prefill, 0, 3).unwrap(),
            &prefill,
            &mut rig.rt
        )
        .is_err()
    );
}

fn stochastic_adapter(n: usize) -> MiniMaxM3DsparkSpecStepExecutor {
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(
        export(n),
        &manifest_with(n, BS * 8, "stochastic", true),
    )
    .expect("stochastic export");
    handles(&mut ex, n);
    ex
}

#[test]
fn sampled_partial_prefill_and_mixed_context_steps_reach_the_per_row_graph() {
    let mut rig = rig(2, bridge().with_execute_recording());
    let mut ex = stochastic_adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    for (name, id, values) in [
        ("output1", 7002, vec![41_i64, 42]),
        ("output2", 7003, (0..14).collect()),
    ] {
        rig.rt.set_map_lookup(name, id);
        rig.rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: values.len(),
                data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
    }
    for (i, partial_prefill) in [true, false].into_iter().enumerate() {
        let ids = [10 * i as u64 + 1, 10 * i as u64 + 2];
        let mut b = batch_at(&mut rig, partial_prefill, [40, 300], None, ids);
        b.spec_plan = engine_core::ready_batch::SpecStepPlan::Context;
        if !partial_prefill {
            b.sequences[1].is_prefilling = true;
        }
        b.sequences[0].sampling.temperature = 0.7;
        b.sequences[0].sampling.top_p = 0.95;
        b.sequences[1].sampling.temperature = 0.5;
        b.sequences[1].sampling.seed = 29;
        let out = ex
            .execute_step(
                &crate::spec_runtime::spec_step_inputs(&b, 0, K).unwrap(),
                &b,
                &mut rig.rt,
            )
            .unwrap();
        assert_eq!(out.next_tokens.as_slice(), [41, 42]);
        assert_eq!(out.next_draft_tokens.len(), 2);
    }
    assert_eq!(rig.rt.execute_model_with_calls().len(), 2);
}

/// A stochastic export takes sampled rows and hands each row's own seed,
/// temperature and top-p to the graph; a greedy export refuses them, and a
/// stochastic one without per-row sampling is not an export the adapter takes.
#[test]
fn sampled_rows_ride_a_per_row_stochastic_export_with_their_own_params() {
    let mut rig = rig(2, bridge());
    let mut ex = stochastic_adapter(2);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let mut b = batch(&mut rig, false, [40, 300]);
    b.sequences[0].sampling.temperature = 1.0;
    b.sequences[0].sampling.top_p = 0.95;
    assert!(ex.validate_batch(&b, K).is_ok());
    assert!(adapter(2).validate_batch(&b, K).is_err(), "greedy export");

    let s = step(&b, K);
    let from = rig.rt.range_copy_calls().len();
    let _map = build_map(&mut ex, &s, &b, &mut rig);
    let wires: BTreeMap<_, _> = rig
        .rt
        .wire_slot_calls()
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    let uploaded = |slot: usize| {
        let id = wires[&slot].expect("wired");
        assert!(copied_since(&rig, from, id), "uploaded");
        rig.rt.device_bytes_id(id)
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    assert_eq!(s.sampling.per_row_temperature.as_slice(), [1.0, 0.0]);
    assert_eq!(
        uploaded(ex.slots.temperature),
        f32s(&s.sampling.per_row_temperature)
    );
    assert_eq!(uploaded(ex.slots.top_p), f32s(&s.sampling.per_row_top_p));
    let seeds: Vec<u8> = s
        .sampling
        .per_row_seed
        .iter()
        .flat_map(|x| x.to_ne_bytes())
        .collect();
    assert_eq!(uploaded(ex.slots.seed), seeds);

    for (acceptance, per_row) in [("stochastic", false), ("sampled", true)] {
        let Err(err) = MiniMaxM3DsparkSpecStepExecutor::new(
            export(2),
            &manifest_with(2, BS * 8, acceptance, per_row),
        ) else {
            panic!("{acceptance} per_row={per_row} accepted");
        };
        assert!(err.contains("acceptance"), "{err}");
    }
}

/// A narrowed step on an adaptive boot restores each row's leading `w`
/// saved distributions into a `[rows, w, vocab]` input, not K-wide rows.
#[test]
fn a_narrowed_step_restores_each_rows_leading_distributions() {
    let (mut ex, mut rig) = sampled_fixture(1, K);
    ex.set_adaptive_width(true);
    let b = batch(&mut rig, false, [40, 300]);
    let mut output_map = rig.rt.create_input_map(0);
    rig.rt.set_map_lookup("output3", 7104);
    rig.rt.set_tensor_meta(
        7104,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 2 * K * 200_064,
            data: Vec::new(),
        },
    );
    let ids: Vec<_> = b.sequences.iter().map(|s| s.id).collect();
    ex.save_probabilities(&mut rig.rt, &ids, &[], &mut output_map, true)
        .unwrap();

    let w = 3;
    let mut narrow = step(&b, w);
    narrow.next_k = K;
    let before = rig.rt.copy_tensor_range_calls().len();
    let _map = build_map(&mut ex, &narrow, &b, &mut rig);
    let restored = rig.rt.copy_tensor_range_calls();
    let narrow_row = w * 200_064 * 4;
    let copies: Vec<(usize, usize)> = restored[before..]
        .iter()
        .filter(|copy| copy.byte_len == narrow_row)
        .map(|copy| (copy.dst_offset, copy.byte_len))
        .collect();
    assert_eq!(copies.len(), 2, "one leading-positions copy per row");
    assert!(
        copies.iter().all(|&(dst, _)| dst % narrow_row == 0),
        "each copy fills one narrow row: {copies:?}"
    );
}

/// A narrowed restore skips rows the input's `ZeroedRows` tracker
/// already holds zero.
#[test]
fn a_narrowed_restore_skips_rows_the_map_already_holds_zero() {
    let (mut ex, mut rig) = sampled_fixture(1, K);
    ex.set_adaptive_width(true);
    let b = batch(&mut rig, false, [40, 300]);
    let mut output_map = rig.rt.create_input_map(0);
    rig.rt.set_map_lookup("output3", 7104);
    rig.rt.set_tensor_meta(
        7104,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 2 * K * 200_064,
            data: Vec::new(),
        },
    );
    let w = 3;
    let mut narrow = step(&b, w);
    narrow.next_k = K;
    let zeros = |rig: &Rig| rig.rt.zero_tensor_range_calls().len();

    // The fresh map's allocation reads zero, so the first restore of a row
    // the store holds no copy for skips its zero-fill.
    let _map = build_map(&mut ex, &narrow, &b, &mut rig);
    assert_eq!(zeros(&rig), 0, "a zeroed allocation needs no zero-fill");

    // A row that held a copy is left non-zero, so a later restore
    // zero-fills it exactly once.
    let ids: Vec<_> = b.sequences.iter().map(|s| s.id).collect();
    ex.save_probabilities(&mut rig.rt, &ids, &[], &mut output_map, true)
        .unwrap();
    let _map = build_map(&mut ex, &narrow, &b, &mut rig);
    assert_eq!(
        zeros(&rig),
        0,
        "a restore of saved rows copies and zero-fills nothing"
    );
    let dropped = b.sequences[1].id;
    ex.probabilities
        .as_mut()
        .unwrap()
        .retain(|id| id != dropped);
    let _map = build_map(&mut ex, &narrow, &b, &mut rig);
    let first = zeros(&rig);
    assert!(
        first > 0,
        "a row that held a copy is zero-filled when its distribution is gone"
    );
    let _again = build_map(&mut ex, &narrow, &b, &mut rig);
    assert_eq!(
        zeros(&rig),
        first,
        "the second restore of the same map skips every row it left zero"
    );
}

/// A TP2 adapter on a longer-context export, with captures on.
fn long_adapter() -> MiniMaxM3DsparkSpecStepExecutor {
    let mut long = export(2);
    long.max_seq_len = 8192;
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(long, &manifest(2, BS * 8)).unwrap();
    handles(&mut ex, 2);
    ex
}

/// Width-one decode captures each shape once and then replays its own map
/// without allocating; a different replica split is a different shape.
#[test]
fn captured_decode_reuses_one_map_per_shape() {
    let mut rig = rig(2, recording_bridge());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    set_outputs(&rig.rt, 2);
    let b = batch_at(&mut rig, false, [40, 300], None, [1, 2]);
    ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    let allocations = rig.rt.alloc_calls().len();
    let mut longer = batch_at(&mut rig, false, [41, 301], None, [3, 4]);
    longer.sequences[0].active_tokens[0] = 12;
    longer.tokens[0] = 12;
    ex.execute_step(&step(&longer, K), &longer, &mut rig.rt)
        .unwrap();
    assert_eq!(
        rig.rt.alloc_calls().len(),
        allocations,
        "replay reallocated"
    );
    assert!(
        rig.rt.execute_model_with_calls().is_empty(),
        "decode ran eager"
    );
    let calls = rig.rt.graph_calls();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].0, "capture");
    assert_eq!(calls[1], ("replay", calls[0].1));
    assert_eq!(calls[2], ("replay", calls[0].1));
    assert_eq!(ex.spec_captured_count(), 1);
    // A prefill never captures.
    let prefill = batch_at(&mut rig, true, [0, 0], None, [5, 6]);
    ex.execute_step(
        &crate::spec_runtime::spec_step_inputs(&prefill, 0, K).unwrap(),
        &prefill,
        &mut rig.rt,
    )
    .unwrap();
    assert_eq!(rig.rt.execute_model_with_calls().len(), 1);
    assert_eq!(ex.spec_captured_count(), 1);
}

/// Trims with an overlap step in flight on the capture `key`.
fn trim_sparing(ex: &mut MiniMaxM3DsparkSpecStepExecutor, rt: &mut FakeBridge, key: u64) {
    let seq = ex.next_launch;
    ex.next_launch += 1;
    ex.captures.in_flight().launched(seq, key, None);
    ex.trim_captures(rt);
    ex.captures.in_flight().retired(seq);
}

#[test]
fn capture_cache_evicts_the_least_recently_used_unprotected_shape() {
    let mut rig = rig(2, recording_bridge());
    // A longer context than the fixture's, so the drafter's split-K partition
    // count moves.
    let mut ex = long_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.captures.set_count_cap(2);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    set_outputs(&rig.rt, 2);
    // Shapes differ by the drafter's split-K partitions.
    for (i, cached) in [40, 4000, 1200].into_iter().enumerate() {
        let b = batch_at(
            &mut rig,
            false,
            [cached, cached],
            None,
            [10 * i as u64 + 1, 10 * i as u64 + 2],
        );
        ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    }
    let captures: Vec<_> = rig
        .rt
        .graph_calls()
        .into_iter()
        .filter(|(op, _)| *op != "replay")
        .collect();
    assert_eq!(captures.len(), 4, "{captures:?}");
    assert_eq!(captures[2], ("release", captures[0].1));
    assert_eq!(ex.spec_captured_count(), 2);
    let protected = ex.captures[0].graph;
    trim_sparing(&mut ex, &mut rig.rt, protected);
    assert_eq!(ex.captures.len(), 1);
    assert_eq!(ex.captures[0].graph, protected);
}

/// A capture the device cannot fit runs the step eagerly instead of failing,
/// since a spec boot has no other forward. It keeps the retained shapes and
/// makes no retry: what the record took is on the graph free list, which no
/// release returns. Retained shapes still replay, and no shape as wide tries
/// a capture again.
#[test]
fn a_capture_that_does_not_fit_runs_eager_and_tries_nothing_as_wide() {
    let mut rig = rig(2, recording_bridge());
    let mut ex = long_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    set_outputs(&rig.rt, 2);
    let mut next = 0u64;
    let mut run = |ex: &mut MiniMaxM3DsparkSpecStepExecutor, rig: &mut Rig, cached| {
        next += 2;
        let b = batch_at(rig, false, [cached, cached], None, [next - 1, next]);
        ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    };
    run(&mut ex, &mut rig, 40);
    run(&mut ex, &mut rig, 4000);
    assert_eq!(ex.captures.len(), 2);

    rig.rt.fail_next_captures(1);
    run(&mut ex, &mut rig, 1200);
    let calls: Vec<_> = rig
        .rt
        .graph_calls()
        .into_iter()
        .skip(4)
        .map(|(op, _)| op)
        .collect();
    assert_eq!(calls, ["capture_failed"]);
    assert_eq!(ex.captures.len(), 2, "the retained shapes stay");
    assert_eq!(
        rig.rt.execute_model_with_calls().len(),
        1,
        "the step ran eager"
    );

    // A retained shape replays.
    run(&mut ex, &mut rig, 40);
    assert_eq!(rig.rt.execute_model_with_calls().len(), 1);
    // A new context length at the same rows makes no capture attempt.
    let attempts = |rig: &Rig| {
        rig.rt
            .graph_calls()
            .iter()
            .filter(|(op, _)| *op == "capture" || *op == "capture_failed")
            .count()
    };
    let before = attempts(&rig);
    for cached in [8, 400, 2400, 8000] {
        run(&mut ex, &mut rig, cached);
    }
    assert_eq!(attempts(&rig), before, "nothing as wide tries a capture");
    assert_eq!(ex.captures.len(), 2);
}

/// A capture the bridge refused for the eager room keeps the retained
/// shapes, since releasing them returns no eager room: the step runs eager,
/// and the shape runs eager from then on without another attempt.
#[test]
fn a_refused_capture_runs_eager_without_releasing_retained_shapes() {
    let mut rig = rig(2, recording_bridge());
    let mut ex = long_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    set_outputs(&rig.rt, 2);
    let mut next = 0u64;
    let mut run = |ex: &mut MiniMaxM3DsparkSpecStepExecutor, rig: &mut Rig, cached| {
        next += 2;
        let b = batch_at(rig, false, [cached, cached], None, [next - 1, next]);
        ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    };
    run(&mut ex, &mut rig, 40);
    assert_eq!(ex.captures.len(), 1);

    rig.rt.set_capture_headroom(&[1, 1]);
    run(&mut ex, &mut rig, 4000);
    assert!(rig.rt.capture_refused());
    rig.rt.set_capture_headroom(&[]);
    run(&mut ex, &mut rig, 4000);
    let calls: Vec<_> = rig.rt.graph_calls().into_iter().map(|(op, _)| op).collect();
    assert_eq!(calls, ["capture", "replay"], "nothing released or retried");
    assert_eq!(ex.captures.len(), 1, "the retained shape stays");
    assert_eq!(ex.captures.failed_count(), 1);
    assert_eq!(rig.rt.execute_model_with_calls().len(), 2, "both ran eager");
}

fn assert_overlap_feed(
    rt: &FakeBridge,
    slots: &DsparkSlots,
    current: &InFlight,
    map: &BTreeMap<usize, Option<u32>>,
    split: &[usize],
) {
    let wires = rt.wire_slot_calls();
    let feed = &wires[wires.len() - 14..];
    assert_eq!(
        feed.iter().map(|w| w.slot_idx).collect::<Vec<_>>(),
        (0..14).collect::<Vec<_>>()
    );
    assert_eq!(feed[0].tensor_id, map[&slots.tokens]);
    assert_eq!(feed[1].tensor_id, map[&slots.draft_tokens]);
    for d in 0..8 {
        assert_eq!(feed[2 + d].tensor_id, map[&slots.kv_slot(0, d, 1)]);
    }
    assert_eq!(feed[10].tensor_id, Some(7001));
    assert_eq!(feed[11].tensor_id, Some(7002));
    assert_eq!(feed[12].tensor_id, Some(7003));
    // The step's row map, staged into its own fresh arena.
    let mapping = feed[13].tensor_id.unwrap();
    assert_eq!(
        Some(rt.view_root_id(mapping).0),
        rt.alloc_calls()
            .iter()
            .rev()
            .find(|a| a.name == "_m3_dspark_mapping_arena0")
            .map(|a| a.id)
    );
    assert_eq!(current.mapping, [1, 0]);
    let scalar = rt.wire_scalar_slot_calls().pop().unwrap();
    assert_eq!(scalar.slot_idx, 14);
    assert_eq!(scalar.dtype, Dtype::Int64);
    assert_eq!(scalar.shape, [i64::try_from(split.len()).unwrap()]);
    // SAFETY: current retains the split buffer until retirement.
    let splits = unsafe { std::slice::from_raw_parts(scalar.ptr_addr as *const i64, split.len()) };
    assert_eq!(
        splits,
        split
            .iter()
            .map(|&v| i64::try_from(v).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(rt.create_input_map_calls().last().unwrap().num_slots, 15);
    assert_eq!(
        rt.execute_model_with_calls().last().unwrap().model_id,
        Some(9000)
    );
}

#[test]
fn overlap_launch_feeds_previous_outputs_and_reuses_protected_captures() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.captures.set_count_cap(2);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let mut previous: Option<Box<dyn Any + Send>> = None;
    let mut keys = Vec::new();
    let mut maps = BTreeMap::new();
    for (launch, split) in [[0usize, 1, 2], [0, 1, 2], [0, 1, 2], [0, 2, 2]]
        .into_iter()
        .enumerate()
    {
        // Each launch's requests are new: a request keeps its replica's pool.
        let ids = [2 * launch as u64 + 1, 2 * launch as u64 + 2];
        let b = batch_at(&mut rig, false, [40, 300], Some(&split), ids);
        let from = rig.rt.wire_slot_calls().len();
        let state = ex
            .launch_overlap_with(
                &step(&b, K),
                &b,
                &mut rig.rt,
                &helpers,
                previous.as_deref(),
                &[1, 0],
            )
            .map(|(inflight, replayed)| {
                assert!(
                    replayed,
                    "a capture-path or replaying launch reports the replay branch"
                );
                inflight
            })
            .unwrap();
        let current = state.downcast_ref::<InFlight>().unwrap();
        let wires = rig.rt.wire_slot_calls();
        // A fresh map wires every slot; a restage rewires only constants.
        maps.entry(current.key).or_insert_with(|| {
            let end = if previous.is_some() {
                wires.len() - 14
            } else {
                wires.len()
            };
            wires[from..end]
                .iter()
                .map(|w| (w.slot_idx, w.tensor_id))
                .collect::<BTreeMap<_, _>>()
        });
        assert!(
            launch < 3 || current.key != Some(keys[0]),
            "a new split captures"
        );
        if previous.is_some() {
            let width = split.windows(2).map(|w| w[1] - w[0]).max().unwrap();
            assert_overlap_feed(
                &rig.rt,
                &ex.slots,
                current,
                &maps[&current.key],
                &[0, width, 2 * width],
            );
        }
        keys.push(current.key.expect("a captured launch"));
        previous = Some(state);
    }
    // Consecutive steps of one shape share its capture.
    assert_eq!(keys[1], keys[0]);
    assert_eq!(keys[2], keys[0]);
    assert_eq!(
        rig.rt.graph_calls(),
        [
            ("capture", keys[0]),
            ("replay", keys[0]),
            ("replay", keys[0]),
            ("replay", keys[0]),
            ("capture", keys[3]),
            ("replay", keys[3]),
        ]
    );
    assert_eq!(rig.rt.execute_model_with_calls().len(), 3);
    assert_eq!(
        rig.rt.execution_order(),
        [
            "capture",
            "replay",
            "record",
            "execute",
            "await",
            "replay",
            "record",
            "synchronize",
            "execute",
            "await",
            "replay",
            "record",
            "synchronize",
            "execute",
            "await",
            "capture",
            "replay",
            "record",
        ]
    );
    assert_eq!(ex.spec_captured_count(), 2);
}

/// Checks that a fallible confidence copy clears the registered in-flight sequence.
#[test]
fn a_confidence_stage_error_retires_the_replayed_capture() {
    let mut ex = per_row_ep8_dp2_adapter();
    let mut rig = rig_for(EP8_DP2, 8, recording_bridge());
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    ex.set_adaptive_width(true);
    ex.set_confidence_outputs(engine_core::config::ConfidenceOutputs {
        verify_lengths: true,
        ..engine_core::config::ConfidenceOutputs::default()
    });
    set_outputs_counts_and_lengths(&rig.rt, 2, &[1, 1], &[1, 1]);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let b = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [1, 2]);
    let first = ex
        .launch_overlap_with(&step(&b, K), &b, &mut rig.rt, &helpers, None, &[1, 0])
        .map(|(inflight, _)| inflight)
        .unwrap();
    let (outputs, _) = ex.retire_overlap(&mut rig.rt, first).unwrap();
    assert_eq!(ex.spec_captured_count(), 1);
    // The retire decodes both staged outputs, so the scheduler reads the
    // step's per-row acceptance instead of a row of certain rejects.
    let scores = outputs
        .next_draft_scores
        .as_ref()
        .expect("the overlapped step carries its scores");
    assert_eq!(scores.len(), outputs.next_draft_tokens.len());
    assert_eq!(scores[0].as_slice(), [0.0; K]);
    assert_eq!(scores[1].as_slice(), [1.0; K]);
    // The replayed step's lengths output carries the wrong dtype, so the
    // confidence stage refuses after the replay already ran.
    rig.rt.set_tensor_meta(
        7006,
        engine_core::test_util::FakeTensorMeta {
            dtype: Dtype::Int64,
            num_elements: 2,
            data: vec![0; 2 * 8],
        },
    );
    let b = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [3, 4]);
    let err = ex
        .launch_overlap_with(&step(&b, K), &b, &mut rig.rt, &helpers, None, &[1, 0])
        .unwrap_err();
    assert!(matches!(err, SpecStepError::BackendUnavailable));
    assert!(
        ex.captures.in_flight().is_empty(),
        "the error path retired the sequence it registered"
    );
}

/// A step that rewrites the bitmask of the capture still in flight waits for
/// that step first: its replay copies the mask from the same pages. Steps
/// without a grammar mask share the capture without waiting.
#[test]
fn a_shared_capture_waits_before_rewriting_the_in_flight_bitmask() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let mut launch = |rig: &mut Rig, previous: Option<&(dyn Any + Send)>, masked, n: u64| {
        let mut b = batch_at(
            rig,
            false,
            [40, 300],
            Some(&[0, 1, 2]),
            [2 * n + 1, 2 * n + 2],
        );
        if masked {
            b.spec_bitmasks = Some(vec![vec![Some(vec![0b101]); K + 1]; 2]);
        }
        ex.launch_overlap_with(&step(&b, K), &b, &mut rig.rt, &helpers, previous, &[1, 0])
            .map(|(inflight, _)| inflight)
            .unwrap()
    };
    let first = launch(&mut rig, None, false, 0);
    let second = launch(&mut rig, Some(first.as_ref()), false, 1);
    let waits = |rt: &FakeBridge| {
        rt.execution_order()
            .iter()
            .filter(|op| **op == "synchronize")
            .count()
    };
    let before = waits(&rig.rt);
    let _third = launch(&mut rig, Some(second.as_ref()), true, 2);
    assert_eq!(waits(&rig.rt), before + 1, "the masked step waited");
    assert_eq!(ex.spec_captured_count(), 1);
}

/// With host tasks, the same step launches without waiting: its bitmask is
/// written by a task the stream reaches only after the step in flight, and
/// while a write is pending only its task opens the gate.
#[test]
fn a_shared_capture_defers_its_bitmask_behind_the_step_in_flight() {
    let mut rig = rig(
        8,
        recording_bridge().with_host_pads().with_gated_host_tasks(),
    );
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let bitmask = ex.slots.pinned_bitmask;
    let flag = ex.constants.as_ref().expect("initialized").flag as *mut core::ffi::c_void;
    let mut launch = |rig: &mut Rig, previous: Option<&(dyn Any + Send)>, masked, n: u64| {
        let mut b = batch_at(
            rig,
            false,
            [40, 300],
            Some(&[0, 1, 2]),
            [2 * n + 1, 2 * n + 2],
        );
        if masked {
            b.spec_bitmasks = Some(vec![vec![Some(vec![0b101]); K + 1]; 2]);
        }
        let from = rig.rt.execution_order().len();
        let state = ex
            .launch_overlap_with(&step(&b, K), &b, &mut rig.rt, &helpers, previous, &[1, 0])
            .map(|(inflight, _)| inflight)
            .unwrap();
        (state, rig.rt.execution_order()[from..].to_vec())
    };
    let first_word = |rt: &FakeBridge| {
        let call = rt
            .wire_scalar_slot_calls()
            .into_iter()
            .find(|c| c.slot_idx == bitmask)
            .expect("wired");
        // SAFETY: the retained capture owns the slot for the whole test.
        unsafe { *(call.ptr_addr as *const u32) }
    };
    assert_eq!(rig.rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
    let (first, ops) = launch(&mut rig, None, false, 0);
    assert!(!ops.contains(&"signal"), "{ops:?}");
    let (second, ops) = launch(&mut rig, Some(first.as_ref()), false, 1);
    assert!(!ops.contains(&"gated_task"), "the baseline stays: {ops:?}");

    let (third, ops) = launch(&mut rig, Some(second.as_ref()), true, 2);
    assert!(!ops.contains(&"synchronize"), "{ops:?}");
    assert!(!ops.contains(&"signal"), "{ops:?}");
    let task = ops
        .iter()
        .position(|op| *op == "gated_task")
        .expect("deferred");
    let replay = ops.iter().position(|op| *op == "replay").expect("replayed");
    assert!(task < replay, "{ops:?}");
    assert_eq!(first_word(&rig.rt), u32::MAX, "the second step copies it");
    assert_eq!(rig.rt.run_host_tasks(), 1);
    assert_eq!(first_word(&rig.rt), 0b101);

    // Restoring the baseline behind the masked step is deferred too.
    let (fourth, ops) = launch(&mut rig, Some(third.as_ref()), false, 3);
    assert!(
        ops.contains(&"gated_task") && !ops.contains(&"signal"),
        "{ops:?}"
    );
    assert_eq!(first_word(&rig.rt), 0b101);
    let signal = rig
        .rt
        .run_host_task_until_signal()
        .expect("baseline fill reached");
    assert_eq!(first_word(&rig.rt), u32::MAX);
    assert_eq!(rig.rt.completion_flag_value(flag), 0);

    let (fifth, ops) = launch(&mut rig, Some(fourth.as_ref()), false, 4);
    assert_eq!(
        rig.rt.completion_flag_value(flag),
        0,
        "finishing the Rust fill must not let the engine release its gate"
    );
    assert!(
        !ops.contains(&"signal") && !ops.contains(&"gated_task"),
        "{ops:?}"
    );
    let (_sixth, _) = launch(&mut rig, Some(fifth.as_ref()), true, 5);
    assert!(
        rig.rt.run_host_task_until_signal().is_none(),
        "the next callback cannot reset the gate until the previous wait passes"
    );
    signal();
    let signal = rig
        .rt
        .run_host_task_until_signal()
        .expect("next masked fill reached");
    assert_eq!(first_word(&rig.rt), 0b101);
    assert_eq!(rig.rt.completion_flag_value(flag), 0);
    signal();
    assert_eq!(rig.rt.completion_flag_value(flag), BITMASK_FLAG_VALUE);
    assert_eq!(ex.spec_captured_count(), 1);
}

/// A step launched before its predecessor committed takes its masks after launch:
/// its gate task is enqueued before the replay, on a new capture and on a
/// shared one alike, and the worker writes what the scheduler publishes.
#[test]
fn a_late_masked_step_writes_published_masks_behind_its_gate() {
    let mut rig = rig(
        8,
        recording_bridge()
            .with_host_pad_copies()
            .with_gated_host_tasks(),
    );
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    assert!(ex.grammar_mask_gate());
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let bitmask = ex.slots.pinned_bitmask;
    let mut launch = |rig: &mut Rig, previous: Option<&(dyn Any + Send)>, n: u64| {
        let mut b = batch_at(
            rig,
            false,
            [40, 300],
            Some(&[0, 1, 2]),
            [2 * n + 1, 2 * n + 2],
        );
        let late = Arc::new(GrammarMaskGate::default());
        b.grammar_mask_gate = Some(Arc::clone(&late));
        let from = rig.rt.execution_order().len();
        let state = ex
            .launch_overlap_with(&step(&b, K), &b, &mut rig.rt, &helpers, previous, &[1, 0])
            .map(|(inflight, _)| inflight)
            .unwrap();
        (state, late, rig.rt.execution_order()[from..].to_vec())
    };
    let first_word = |rt: &FakeBridge| {
        let call = rt
            .wire_scalar_slot_calls()
            .into_iter()
            .find(|c| c.slot_idx == bitmask)
            .expect("wired");
        // SAFETY: the retained capture owns the slot for the whole test.
        unsafe { *(call.ptr_addr as *const u32) }
    };
    // The first launch captures its shape; the second replays it.
    for n in 0..2 {
        let (state, late, ops) = launch(&mut rig, None, n);
        let task = ops.iter().position(|op| *op == "gated_task");
        let replay = ops.iter().rposition(|op| *op == "replay");
        assert!(task.is_some() && task < replay, "{ops:?}");
        if n > 0 {
            assert_eq!(ops.first(), Some(&"synchronize"), "{ops:?}");
        }
        let (before, word) = if n == 0 {
            (u32::MAX, 0b101)
        } else {
            (0b101, 0b110)
        };
        assert_eq!(first_word(&rig.rt), before, "the slot waits for the worker");
        assert!(late.publish(vec![vec![Some(vec![word]); K + 1]; 2]));
        assert_eq!(rig.rt.run_host_tasks(), 1);
        assert_eq!(first_word(&rig.rt), word);
        assert!(late.worker_wait().is_some());
        drop(state);
    }
    assert_eq!(ex.spec_captured_count(), 1);
}

#[test]
fn a_padded_late_masked_step_maps_published_rows_to_their_padded_slots() {
    check_padded_late_mask_rows(false);
}

#[test]
fn a_padded_late_masked_step_stages_a_plain_prompt_and_grammar_decode_rows() {
    check_padded_late_mask_rows(true);
}

fn check_padded_late_mask_rows(with_prompt: bool) {
    let mut rig = rig(
        8,
        recording_bridge()
            .with_host_pads()
            .with_host_pad_copies()
            .with_gated_host_tasks(),
    );
    let mut ex = ep8_adapter(2, 4);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 4);
    assert!(ex.grammar_mask_gate());
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let bitmask = ex.slots.pinned_bitmask;
    let (mut batch, inputs) = if with_prompt {
        mixed_verify_batch_of(
            &mut rig,
            &[
                &[Row::prefill(3, 16, 2).on(0)],
                &[Row::decode(1, 40).on(1), Row::decode(2, 300).on(1)],
            ],
        )
    } else {
        let batch = batch_at(&mut rig, false, [40, 300], Some(&[0, 0, 2]), [1, 2]);
        let inputs = step(&batch, K);
        (batch, inputs)
    };
    let mut masks = vec![
        vec![Some(vec![0b110]); K + 1],
        vec![Some(vec![0b101]); K + 1],
    ];
    if with_prompt {
        assert!(batch.sequences[0].is_prefilling);
        masks.insert(0, vec![None; K + 1]);
    }
    let late = Arc::new(GrammarMaskGate::default());
    batch.grammar_mask_gate = Some(Arc::clone(&late));
    let kept: Box<dyn std::any::Any + Send> = if with_prompt {
        // Mixed overlap launch is refused today; exercise its mask staging seam.
        let padded = ex.padded(&batch, &inputs).expect("DP2 padding");
        assert_eq!(padded.rows, [0, 2, 3]);
        let kv = kv_src(&rig);
        let plan = ex.plan(&padded.batch, K, 0, KvSrc::new(&kv), true);
        let (map, _, fill) = ex.staged_map(
            &mut rig.rt,
            KvSrc::new(&kv),
            &padded.batch,
            &padded.inputs,
            &plan,
            true,
        );
        ex.defer_late(&mut rig.rt, fill.expect("gated fill"), padded.rows, None);
        Box::new(map)
    } else {
        ex.launch_overlap_with(&inputs, &batch, &mut rig.rt, &helpers, None, &[1, 0])
            .map(|(inflight, _)| inflight)
            .unwrap()
    };
    assert!(late.publish(masks));
    assert_eq!(rig.rt.run_host_tasks(), 1);
    let call = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .find(|call| call.slot_idx == bitmask)
        .expect("padded capture wires its bitmask");
    assert_eq!(
        call.shape[0], 4,
        "the captured map has two rows per replica"
    );
    let packed = ex.sampleable_vocab.div_ceil(32);
    // SAFETY: kept owns the bitmask storage until the worker and assertions finish.
    let words =
        unsafe { std::slice::from_raw_parts(call.ptr_addr as *const u32, 4 * (K + 1) * packed) };
    let sampleable = crate::sampler::SampleableMask::new(ex.vocab_size, ex.sampleable_vocab);
    let mut expected = sampleable.filled_rows(4 * (K + 1));
    for (row, mask) in [(2, 0b110), (3, 0b101)] {
        for position in 0..=K {
            let start = (row * (K + 1) + position) * packed;
            expected[start] = mask;
            expected[start + 1..start + packed].fill(0);
            sampleable.clamp_row(&mut expected[start..start + packed]);
        }
    }
    assert_eq!(words, expected);
    drop(kept);
}

#[test]
fn a_late_masked_step_polls_proposal_frees_before_submitting_its_gate() {
    for per_replica in [false, true] {
        let (mut ex, mut rig) = sampled_fixture_with_layout(EP8_DP2, 8, K, BS, per_replica);
        rig.rt = std::mem::take(&mut rig.rt)
            .with_host_pad_copies()
            .with_gated_host_tasks();
        ep_inputs(&mut rig, &mut ex);
        let helper = ModelHandle::test_sentinel(9000);
        let helpers = overlap_helpers(&helper);
        let first = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [1, 2]);
        let previous = ex
            .launch_overlap_with(&step(&first, K), &first, &mut rig.rt, &helpers, None, &[])
            .map(|(inflight, _)| inflight)
            .unwrap();
        let waits = Arc::new(AtomicUsize::new(0));
        let checked = Arc::clone(&waits);
        rig.rt.set_device_wait_hook(move |ops| {
            assert!(
                !ops.contains(&"gated_task"),
                "a wait after the gate: {ops:?}"
            );
            checked.fetch_add(1, Ordering::Relaxed);
        });
        rig.rt.set_device_memory(vec![(POOL as usize, 0); 8]);
        let mut batch = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [3, 4]);
        let late = Arc::new(GrammarMaskGate::default());
        batch.grammar_mask_gate = Some(Arc::clone(&late));
        let launched = ex
            .launch_overlap_with(&step(&batch, K), &batch, &mut rig.rt, &helpers, None, &[])
            .map(|(inflight, _)| inflight)
            .unwrap();
        assert_eq!(waits.load(Ordering::Relaxed), 1);
        assert!(!late.abandoned());
        assert!(late.publish(vec![vec![None; K + 1]; 2]));
        assert_eq!(rig.rt.run_host_tasks(), 1);
        drop((previous, launched));
    }
}

/// A synchronous sampled step reclaims deferred frees for its proposal save
/// after its forward, whose transient buffers are among them: the context
/// step, the captured decode, and the eager decode a failed capture falls
/// back to.
#[test]
fn a_synchronous_sampled_step_reclaims_memory_after_its_forward() {
    fn synced_after(rt: &FakeBridge, forward: &str) -> bool {
        let last = rt
            .execution_order()
            .iter()
            .rposition(|op| *op == forward)
            .expect("the forward ran");
        rt.device_sync_positions().iter().any(|&at| at > last)
    }

    for (forward, fail_capture) in [("replay", false), ("execute", true)] {
        let (mut ex, mut rig) = sampled_fixture(1, K);
        rig.rt.set_device_memory(vec![(POOL as usize, 0)]);
        let prefill = batch_at(&mut rig, true, [0, 0], None, [1, 2]);
        ex.execute_step(
            &crate::spec_runtime::spec_step_inputs(&prefill, 0, K).unwrap(),
            &prefill,
            &mut rig.rt,
        )
        .unwrap();
        assert!(
            synced_after(&rig.rt, "execute"),
            "{:?} synced at {:?}",
            rig.rt.execution_order(),
            rig.rt.device_sync_positions()
        );
        rig.rt.fail_next_captures(usize::from(fail_capture));
        let b = batch_at(&mut rig, false, [40, 300], None, [1, 2]);
        ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
        assert!(
            synced_after(&rig.rt, forward),
            "{:?} synced at {:?}",
            rig.rt.execution_order(),
            rig.rt.device_sync_positions()
        );
    }
}

#[test]
fn a_late_masked_step_abandons_before_a_blocking_readback() {
    let mut rig = rig(1, recording_bridge().with_gated_host_tasks());
    let mut ex = adapter(1);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let first = batch_at(&mut rig, false, [40, 300], None, [1, 2]);
    let previous = ex
        .launch_overlap_with(&step(&first, K), &first, &mut rig.rt, &helpers, None, &[])
        .map(|(inflight, _)| inflight)
        .unwrap();
    let late = Arc::new(GrammarMaskGate::default());
    let observed_late = Arc::clone(&late);
    let waits = Arc::new(AtomicUsize::new(0));
    let checked = Arc::clone(&waits);
    rig.rt.set_device_wait_hook(move |ops| {
        assert!(ops.contains(&"gated_task"), "{ops:?}");
        assert!(
            observed_late.abandoned(),
            "a wait before releasing gated masks"
        );
        checked.fetch_add(1, Ordering::Relaxed);
    });
    let mut batch = batch_at(&mut rig, false, [40, 300], None, [3, 4]);
    batch.grammar_mask_gate = Some(Arc::clone(&late));
    let launched = ex
        .launch_overlap_with(&step(&batch, K), &batch, &mut rig.rt, &helpers, None, &[])
        .map(|(inflight, _)| inflight)
        .unwrap();
    assert_eq!(waits.load(Ordering::Relaxed), 3);
    assert!(!late.publish(vec![vec![None; K + 1]; 2]));
    assert_eq!(rig.rt.run_host_tasks(), 1);
    drop((previous, launched));
}

/// A padded step sizes every replica's drafter split-K from the furthest
/// reach, so replicas at different depths key one shape.
#[test]
fn padded_plans_share_the_drafter_split_k() {
    let mut rig = rig_for(EP8_DP8, 8, FakeBridge::new());
    let ex = ep8_adapter(8, 16);
    let b = batch_at(
        &mut rig,
        false,
        [40, 30_000],
        Some(&[0, 1, 1, 1, 1, 1, 2, 2, 2]),
        [1, 2],
    );
    let kv = kv_src(&rig);
    let exact = ex.plan(&b, K, 0, KvSrc::new(&kv), false);
    assert_ne!(
        exact.partitions[0], exact.partitions[5],
        "the fixture spans a bound"
    );
    let uniform = ex.plan(&b, K, 0, KvSrc::new(&kv), true);
    assert_eq!(uniform.partitions[0], uniform.partitions[5]);
    assert_eq!(uniform.partitions[5], exact.partitions[5]);
    assert_eq!(uniform.draft_reach[0], uniform.draft_reach[5]);
    // Empty replicas stay at one partition and no reach.
    assert_eq!((uniform.partitions[1], uniform.draft_reach[1]), (1, 0));
}

#[test]
fn padded_overlap_steps_share_one_capture_and_return_real_rows() {
    let slots = DsparkSlots::with_ep(8, true);
    let mut rig = rig_for(EP8_DP8, 8, recording_bridge());
    let mut ex = ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    let ReplicaPadding::On(scratch) = &ex.padding else {
        panic!("padding is not on for DP8");
    };
    assert_eq!(scratch.len(), 8);
    // The padding rows are inert by construction: nothing is claimed for them.
    for &id in scratch {
        assert!(!rig.kv.cache().holds(id), "{id:?} holds KV");
    }
    // Attaching again keeps the ids it holds.
    attach(&mut ex, &rig);
    assert!(matches!(&ex.padding, ReplicaPadding::On(ids) if ids.len() == 8));
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 8);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let mut previous: Option<Box<dyn Any + Send>> = None;
    let mut map = BTreeMap::new();
    // The rows sit on other replicas at every step; at one row per replica
    // every step is the same padded shape.
    for (launch, split) in [
        [0usize, 1, 1, 1, 1, 1, 2, 2, 2],
        [0, 0, 0, 0, 1, 2, 2, 2, 2],
        [0, 0, 1, 1, 1, 1, 1, 1, 2],
    ]
    .into_iter()
    .enumerate()
    {
        let ids = [2 * launch as u64 + 1, 2 * launch as u64 + 2];
        let b = batch_at(&mut rig, false, [40, 300], Some(&split), ids);
        let from = rig.rt.wire_slot_calls().len();
        let copies = rig.rt.range_copy_calls().len();
        let state = ex
            .launch_overlap_with(
                &step(&b, K),
                &b,
                &mut rig.rt,
                &helpers,
                previous.as_deref(),
                &[0, 1],
            )
            .map(|(inflight, _)| inflight)
            .unwrap();
        if launch == 0 {
            map = rig.rt.wire_slot_calls()[from..]
                .iter()
                .map(|w| (w.slot_idx, w.tensor_id))
                .collect();
        }
        let current = state.downcast_ref::<InFlight>().unwrap();
        let replicas: Vec<_> = (0..8).filter(|&r| split[r + 1] > split[r]).collect();
        assert_eq!(
            current.rows, replicas,
            "a real row sits at its replica's row"
        );
        assert_eq!(current.launched_rows, 8);
        // Every stage uploads each padding row's cache length as zero.
        for d in (0..8).filter(|d| !replicas.contains(d)) {
            let lengths = map[&slots.kv_slot(0, d, 1)].unwrap();
            assert!(
                copied_since(&rig, copies, lengths),
                "launch {launch} staged no length on {d}"
            );
            assert_eq!(
                rig.rt.device_bytes_id(lengths),
                0_u32.to_ne_bytes(),
                "device {d}"
            );
        }
        previous = Some(state);
    }
    assert_eq!(ex.spec_captured_count(), 1, "one padded shape");
    let calls = rig.rt.graph_calls();
    assert_eq!(calls.iter().filter(|c| c.0 == "capture").count(), 1);
    // The retired step reports its two real rows, not the padded eight. It was
    // fed, so it reads the drafts its predecessor's retire kept.
    ex.previous_drafts = Some(SpecStepOutputs {
        num_accepted: smallvec![0, 0],
        next_tokens: smallvec![0, 0],
        next_draft_tokens: smallvec![smallvec![0; K], smallvec![0; K]],
        next_draft_scores: None,
        verify_lengths: None,
        replayed_captured: false,
    });
    let (outputs, inputs) = ex.retire_overlap(&mut rig.rt, previous.unwrap()).unwrap();
    assert_eq!(outputs.num_accepted.len(), 2);
    assert_eq!(inputs.batch_size, 2);
}

/// A verify step behind a context step on the shared chain, on an EP8/DP8
/// export that pads every replica: the feed reads the context step's next
/// tokens and drafts and an accepted count of -1 per context row, and maps
/// each context row to its request's padded row. The step's retire verifies
/// the drafts the context step committed for the row it fed.
#[test]
fn ep8_dp8_a_verify_step_behind_a_context_step_feeds_its_padded_rows() {
    let mut rig = rig_for(EP8_DP8, 8, recording_bridge());
    let mut ex = ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 8);
    assert!(ex.feeds_verify_from_context_steps());
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let split = [0usize, 1, 1, 1, 1, 1, 2, 2, 2];
    let b = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
    // The context step ran requests 7, 2 and 9 unpadded; 2 joins as row 1.
    let tokens = TensorHandle::test_sentinel(7101);
    let drafts = TensorHandle::test_sentinel(7102);
    let context = ContextFeed::new(&mut rig.rt, &tokens, &drafts, None, 3);
    let state = ex
        .launch_overlap_behind_context(&step(&b, K), &b, &mut rig.rt, &helpers, context, &[2, 1, 2])
        .unwrap();
    let current = state.downcast_ref::<InFlight>().unwrap();
    assert_eq!(current.rows, [0, 5], "a real row sits at its replica's row");
    assert!(current.fed);
    let wires = rig.rt.wire_slot_calls();
    let feed = &wires[wires.len() - 14..];
    assert_eq!(feed[11].tensor_id, Some(7101));
    assert_eq!(feed[12].tensor_id, Some(7102));
    let read = |slot: usize| -> Vec<i64> {
        rig.rt
            .device_bytes_id(feed[slot].tensor_id.unwrap())
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_ne_bytes(*c))
            .collect()
    };
    assert_eq!(
        read(10),
        [-1, -1, -1],
        "no cache-length bump for a context row"
    );
    assert_eq!(
        read(13),
        [8, 5, 8],
        "request 2's padded row; the rest are skipped"
    );

    let committed: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..3)
        .map(|row| {
            (0..K)
                .map(|d| 100 * row + i64::try_from(d).unwrap())
                .collect()
        })
        .collect();
    ex.context_step_retired(Some(&SpecStepOutputs {
        num_accepted: smallvec![0, 0, 0],
        next_tokens: smallvec![50, 51, 52],
        next_draft_tokens: committed.clone(),
        next_draft_scores: None,
        verify_lengths: None,
        replayed_captured: false,
    }));
    let (_, inputs) = ex.retire_overlap(&mut rig.rt, state).unwrap();
    assert_eq!(inputs.draft_tokens[1].as_slice(), committed[1].as_slice());
    assert_eq!(
        inputs.draft_tokens[0].as_slice(),
        step(&b, K).draft_tokens[0].as_slice(),
        "request 1 was not in the context step"
    );
}

/// A failed context step leaves the verify step fed from it nothing to have
/// verified, so that step's retire fails rather than commit placeholders.
#[test]
fn a_failed_context_step_fails_the_verify_step_fed_from_it() {
    let mut rig = rig_for(EP8_DP8, 8, recording_bridge());
    let mut ex = ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 8);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let split = [0usize, 1, 1, 1, 1, 1, 2, 2, 2];
    let b = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
    let tokens = TensorHandle::test_sentinel(7101);
    let drafts = TensorHandle::test_sentinel(7102);
    let context = ContextFeed::new(&mut rig.rt, &tokens, &drafts, None, 2);
    let state = ex
        .launch_overlap_behind_context(&step(&b, K), &b, &mut rig.rt, &helpers, context, &[0, 1])
        .unwrap();
    ex.context_step_retired(None);
    assert!(ex.retire_overlap(&mut rig.rt, state).is_err());
}

/// Records the per-row graph geometry for the overlap fixtures.
fn per_row_ep8_manifest(dp: usize, max_batch_size: usize) -> serde_json::Value {
    let slots = DsparkSlots::with_ep(8, true).with_per_row_verify();
    let mut manifest = manifest_for(
        &slots,
        max_batch_size.div_ceil(dp) * (K + 1),
        "greedy",
        false,
    );
    // The EP handshake's counter buffers, which the adapter sizes
    // statically; one per group per device.
    let counters = u64::try_from(slots.ep_atomic_counters.expect("an EP export counts atoms"))
        .expect("a slot fits u64");
    for input in manifest["inputs"]
        .as_array_mut()
        .expect("the sidecar's inputs")
    {
        let index = input["index"].as_u64().expect("a numbered input");
        if (counters..counters + 16).contains(&index) {
            input["shape"] = json!([400]);
        }
    }
    manifest["m31_dspark_contract"] = json!({
        "ep_size": 8,
        "data_parallel_degree": dp,
        "tensor_parallel_degree": 8 / dp,
    });
    manifest
}

/// A per-row EP8/DP2 adapter over the greedy per-row manifest.
fn per_row_ep8_dp2_adapter() -> MiniMaxM3DsparkSpecStepExecutor {
    let (config, _) = ep8_export(2, 4);
    let manifest = per_row_ep8_manifest(2, 4);
    let mut ex =
        MiniMaxM3DsparkSpecStepExecutor::new(config, &manifest).expect("valid per-row export");
    handles(&mut ex, 8);
    ex
}

/// Checks the helper's destination ordering and flat score view in both feed paths.
fn assert_scores_overlap_feed(
    rig: &Rig,
    slots: &DsparkSlots,
    forward: &BTreeMap<usize, Option<u32>>,
    mapping: &[i64],
    splits: &[usize],
) {
    let wires = rig.rt.wire_slot_calls();
    let feed = &wires[wires.len() - 16..];
    assert_eq!(
        feed.iter().map(|w| w.slot_idx).collect::<Vec<_>>(),
        (0..16).collect::<Vec<_>>(),
        "the feed wires the helper's sixteen tensor inputs in order"
    );
    assert_eq!(
        feed[0].tensor_id, forward[&slots.tokens],
        "input0: the tokens destination"
    );
    assert_eq!(
        feed[1].tensor_id, forward[&slots.draft_tokens],
        "input1: the drafts destination"
    );
    // input2: the flat f32 view of the scores destination, so the
    // helper's vectorized store stays aligned whatever the width.
    let scores = feed[2]
        .tensor_id
        .expect("input2 wires the scores destination");
    assert_eq!(
        view_of(&rig.rt, scores),
        Some((
            Dtype::Float32,
            vec![i64::try_from(2 * K).expect("rows * width")]
        )),
        "input2 is the flat f32 scores destination"
    );
    assert_eq!(
        rig.rt
            .create_view_calls()
            .iter()
            .rev()
            .find(|view| view.view_id == scores)
            .and_then(|view| view.src_id),
        forward[&slots.draft_scores.expect("the per-row score pair")],
        "the flat view reads the staged score buffer"
    );
    for (d, wire) in feed[3..11].iter().enumerate() {
        assert_eq!(
            wire.tensor_id,
            forward[&slots.kv_slot(0, d, 1)],
            "input{}: device {d}'s cache lengths",
            3 + d
        );
    }
    // input15: the row map, staged into its own fresh arena.
    let row_map = feed[15].tensor_id.expect("input15 wires the row map");
    assert_eq!(
        Some(rig.rt.view_root_id(row_map).0),
        rig.rt
            .alloc_calls()
            .iter()
            .rev()
            .find(|a| a.name == "_m3_dspark_mapping_arena0")
            .map(|a| a.id),
        "input15: the row map"
    );
    assert_eq!(
        rig.rt
            .device_bytes_id(row_map)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_ne_bytes(*c))
            .collect::<Vec<_>>(),
        mapping,
        "input15 carries the fed rows' map"
    );
    // input16: the replica bounds, one past the row map.
    let scalar = rig.rt.wire_scalar_slot_calls().pop().unwrap();
    assert_eq!(scalar.slot_idx, 16, "input16: the replica bounds");
    assert_eq!(scalar.dtype, Dtype::Int64);
    assert_eq!(
        scalar.shape,
        [i64::try_from(splits.len()).expect("replicas fit i64")]
    );
    // SAFETY: the in-flight state retains the split buffer until retirement.
    let wired_splits =
        unsafe { std::slice::from_raw_parts(scalar.ptr_addr as *const i64, splits.len()) };
    assert_eq!(
        wired_splits,
        splits
            .iter()
            .map(|&v| i64::try_from(v).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        rig.rt.create_input_map_calls().last().unwrap().num_slots,
        17,
        "the helper declares seventeen inputs"
    );
}

/// Checks the per-row overlap feed's wires and dtypes against the selected
/// helper's ABI, for either a context or a verify predecessor.
#[test]
fn the_per_row_overlap_feed_matches_the_helper_graph_input_spec() {
    let helper = ModelHandle::test_sentinel(9000);
    let split = [0usize, 1, 2];
    let model = model_for(EP8_DP2);
    let mut config = Config {
        device_ordinals: (0..8).collect(),
        ..Config::default()
    };
    config.spec.enabled = true;
    config.spec.algorithm = engine_core::config::SpecAlgorithm::Dspark;
    let geometry = crate::overlap_executor::spec_feed_geometry(&config, &model, 8, true);
    assert_eq!(geometry.submodel, "m3_dp2_spec_realize_inplace_scores");
    assert_eq!(geometry.expected, 17);
    // Behind a context step: the boot's first asynchronous launch, the
    // one that died on the pin.
    {
        let mut rig = rig_for(EP8_DP2, 8, recording_bridge());
        let mut ex = per_row_ep8_dp2_adapter();
        attach(&mut ex, &rig);
        ex.enable_capture(true);
        ex.initialize_runtime(&mut rig.rt).unwrap();
        ep_inputs(&mut rig, &mut ex);
        set_outputs(&rig.rt, 2);
        let helpers = overlap_helpers(&helper);
        let b = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
        let tokens = TensorHandle::test_sentinel(7101);
        let drafts = TensorHandle::test_sentinel(7102);
        let scores = TensorHandle::test_sentinel(7104);
        let context = ContextFeed::new(&mut rig.rt, &tokens, &drafts, Some(&scores), 2);
        let from = rig.rt.wire_slot_calls().len();
        let state = ex
            .launch_overlap_behind_context(
                &step(&b, K),
                &b,
                &mut rig.rt,
                &helpers,
                context,
                &[1, 0],
            )
            .unwrap();
        let current = state.downcast_ref::<InFlight>().unwrap();
        assert_eq!(current.rows, [0, 1], "one row per replica pads nothing");
        assert!(current.fed);
        let wires = rig.rt.wire_slot_calls();
        let forward: BTreeMap<_, _> = wires[from..wires.len() - 16]
            .iter()
            .map(|w| (w.slot_idx, w.tensor_id))
            .collect();
        assert_scores_overlap_feed(&rig, &ex.slots, &forward, &[1, 0], &split);
        // The previous step's four outputs: the context step's staged
        // accepted counts, then its tokens, drafts and scores.
        let feed = &wires[wires.len() - 16..];
        let accepted = feed[11]
            .tensor_id
            .expect("the context step's accepted counts");
        assert_eq!(
            Some(rig.rt.view_root_id(accepted).0),
            rig.rt
                .alloc_calls()
                .iter()
                .rev()
                .find(|a| a.name == "_spec_ctx_accepted_arena0")
                .map(|a| a.id),
            "input11: the context step's accepted counts"
        );
        assert_eq!(
            rig.rt
                .device_bytes_id(accepted)
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_ne_bytes(*c))
                .collect::<Vec<_>>(),
            [-1, -1],
            "input11: no cache-length bump for a context row"
        );
        assert_eq!(
            feed[12].tensor_id,
            Some(7101),
            "input12: the context tokens"
        );
        assert_eq!(
            feed[13].tensor_id,
            Some(7102),
            "input13: the context drafts"
        );
        assert_eq!(
            feed[14].tensor_id,
            Some(7104),
            "input14: the context step's scores"
        );
        let scalar = rig.rt.wire_scalar_slot_calls().pop().unwrap();
        assert_eq!(scalar.slot_idx, 16);
        assert_eq!(scalar.dtype, Dtype::Int64, "input16: the replica bounds");
        // The dtypes: the destinations and the previous step's outputs, each
        // at the precision the helper's store reads.
        let mut want = vec![
            (Dtype::Int64, "the tokens destination"),
            (Dtype::Int64, "the drafts destination"),
            (Dtype::Float32, "the flat scores destination"),
        ];
        for _ in 0..8 {
            want.push((Dtype::Uint32, "a cache-lengths destination"));
        }
        want.extend([
            (Dtype::Int64, "the accepted counts"),
            (Dtype::Int64, "the previous tokens"),
            (Dtype::Int64, "the previous drafts"),
            (Dtype::Float32, "the previous step's scores"),
            (Dtype::Int64, "the row map"),
        ]);
        for (slot, (dtype, what)) in want.iter().enumerate() {
            let id = feed[slot]
                .tensor_id
                .unwrap_or_else(|| panic!("input{slot} wired nothing"));
            let got = if let Some((dtype, _)) = view_of(&rig.rt, id) {
                dtype
            } else if let Some(alloc) = rig.rt.alloc_calls().iter().find(|a| a.id == id) {
                alloc.dtype
            } else {
                // A scripted output of the ABI's own dtype: the tokens and
                // drafts the graph emits as int64, the scores as float32.
                match id {
                    7101 | 7102 => Dtype::Int64,
                    7104 => Dtype::Float32,
                    other => panic!("input{slot} wired the unknown tensor {other}"),
                }
            };
            assert_eq!(got, *dtype, "input{slot}: {what}");
        }
    }
    // Off this adapter's own verify step: the first launch scatters its
    // scores (the graph's fourth output), and the fed launch wires them.
    {
        let mut rig = rig_for(EP8_DP2, 8, recording_bridge());
        let mut ex = per_row_ep8_dp2_adapter();
        attach(&mut ex, &rig);
        ex.enable_capture(true);
        ex.initialize_runtime(&mut rig.rt).unwrap();
        ep_inputs(&mut rig, &mut ex);
        set_outputs(&rig.rt, 2);
        // The graph's fourth output: the scores the next step's feed
        // scatters, at the readback's f32.
        rig.rt.set_map_lookup("output3", 9004);
        rig.rt.set_tensor_meta(
            9004,
            FakeTensorMeta {
                dtype: Dtype::Float32,
                num_elements: 2 * K,
                data: vec![],
            },
        );
        let helpers = overlap_helpers(&helper);
        let first_batch = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
        let from = rig.rt.wire_slot_calls().len();
        let (first, _) = ex
            .launch_overlap_with(
                &step(&first_batch, K),
                &first_batch,
                &mut rig.rt,
                &helpers,
                None,
                &[],
            )
            .unwrap();
        let wires = rig.rt.wire_slot_calls();
        let forward: BTreeMap<_, _> = wires[from..]
            .iter()
            .map(|w| (w.slot_idx, w.tensor_id))
            .collect();
        assert!(
            first
                .downcast_ref::<InFlight>()
                .unwrap()
                .outputs
                .next_draft_scores
                .is_some(),
            "the per-row launch scattered its scores"
        );
        let second_batch = batch_at(&mut rig, false, [40, 300], Some(&split), [3, 4]);
        let (state, _) = ex
            .launch_overlap_with(
                &step(&second_batch, K),
                &second_batch,
                &mut rig.rt,
                &helpers,
                Some(first.as_ref()),
                &[1, 0],
            )
            .unwrap();
        let current = state.downcast_ref::<InFlight>().unwrap();
        assert!(current.fed);
        assert_scores_overlap_feed(&rig, &ex.slots, &forward, &[1, 0], &split);
        let wires = rig.rt.wire_slot_calls();
        let feed = &wires[wires.len() - 16..];
        assert_eq!(
            feed[11].tensor_id,
            Some(7001),
            "input11: the accepted counts"
        );
        assert_eq!(
            feed[12].tensor_id,
            Some(7002),
            "input12: the previous tokens"
        );
        assert_eq!(
            feed[13].tensor_id,
            Some(7003),
            "input13: the previous drafts"
        );
        assert_eq!(
            feed[14].tensor_id,
            Some(9004),
            "input14: the previous step's scores"
        );
    }
}

/// Without overlap, padded steps also key by width alone. A new map that would
/// not fit releases retained captures instead of aborting in the allocation.
#[test]
fn padded_sync_steps_capture_by_width_and_make_room_for_a_new_map() {
    let mut rig = rig_for(EP8_DP8, 8, recording_bridge());
    let mut ex = ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let mut next = 0u64;
    let mut run = |rig: &mut Rig, ex: &mut MiniMaxM3DsparkSpecStepExecutor, split: [usize; 9]| {
        next += 2;
        let b = batch_at(rig, false, [40, 300], Some(&split), [next - 1, next]);
        let width = split.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        set_outputs(&rig.rt, width * 8);
        let outputs = ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
        assert_eq!(outputs.num_accepted.len(), 2);
    };
    run(&mut rig, &mut ex, [0, 1, 1, 1, 1, 1, 2, 2, 2]);
    run(&mut rig, &mut ex, [0, 0, 0, 0, 1, 2, 2, 2, 2]);
    assert_eq!(ex.spec_captured_count(), 1, "one width, one shape");
    assert!(
        rig.rt.execute_model_with_calls().is_empty(),
        "decode ran eager"
    );
    let first = ex.captures[0].graph;
    rig.rt.set_device_memory(vec![(180 << 30, 0)]);
    run(&mut rig, &mut ex, [0, 0, 0, 2, 2, 2, 2, 2, 2]);
    assert!(rig.rt.graph_calls().contains(&("release", first)));
    assert_eq!(
        ex.spec_captured_count(),
        1,
        "the width-one shape was released"
    );
    assert_eq!(ex.captures[0].shape.rows, [2; 8]);
}

/// An eager map checks every device it allocates on: a short replica device
/// releases retained captures before the prefill stages.
#[test]
fn an_eager_map_makes_room_on_the_device_it_allocates() {
    let mut rig = rig_for(EP8_DP8, 8, recording_bridge());
    let mut ex = ep8_adapter(8, 16);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let split = [0usize, 1, 1, 1, 1, 1, 2, 2, 2];
    let b = batch_at(&mut rig, false, [40, 300], Some(&split), [1, 2]);
    set_outputs(&rig.rt, 8);
    ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    let first = ex.captures[0].graph;
    // Device 3 holds no row of this prefill but stages its lookup tables.
    let mut memory = vec![(180_usize << 30, 16_usize << 30); 8];
    memory[3].1 = 0;
    rig.rt.set_device_memory(memory);
    let prefill = batch_at(&mut rig, true, [0, 0], Some(&split), [3, 4]);
    set_outputs_width(&rig.rt, 2, K, &[1, 1]);
    ex.execute_step(
        &crate::spec_runtime::spec_step_inputs(&prefill, 0, K).unwrap(),
        &prefill,
        &mut rig.rt,
    )
    .unwrap();
    assert!(rig.rt.graph_calls().contains(&("release", first)));
    assert_eq!(ex.spec_captured_count(), 0);
}

/// DP2 uses the same inert padding as larger deployments.
#[test]
fn dp2_buckets_replica_rows_by_default() {
    let rig = rig(8, FakeBridge::new());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    if std::env::var_os("MACH_M3_DSPARK_PAD_REPLICAS").is_none() {
        assert!(matches!(ex.padding, ReplicaPadding::On(_)));
    }
}

fn sampled_fixture(n_devices: usize, k: usize) -> (MiniMaxM3DsparkSpecStepExecutor, Rig) {
    sampled_fixture_for(M31, n_devices, k, BS)
}

/// [`sampled_fixture`] over the M3.1 layout `id`, at its DP degree (EP8 above one),
/// exported for `max_batch_size` rows.
fn sampled_fixture_for(
    id: &str,
    n_devices: usize,
    k: usize,
    max_batch_size: usize,
) -> (MiniMaxM3DsparkSpecStepExecutor, Rig) {
    sampled_fixture_with_layout(id, n_devices, k, max_batch_size, false)
}

/// [`sampled_fixture_for`], keeping each replica's proposal distributions
/// on its own device when `per_replica`. A per-replica export needs EP.
fn sampled_fixture_with_layout(
    id: &str,
    n_devices: usize,
    k: usize,
    max_batch_size: usize,
    per_replica: bool,
) -> (MiniMaxM3DsparkSpecStepExecutor, Rig) {
    let dp = m31_params(id).data_parallel_degree();
    let ep = dp > 1;
    assert!(!ep || n_devices == 8, "EP spans eight devices");
    let mut manifest = manifest_with(n_devices, max_batch_size * (k + 1), "stochastic", true);
    let probs_layout = if per_replica {
        assert!(ep);
        ProbsLayout::PerReplica { replicas: dp }
    } else {
        ProbsLayout::Device0
    };
    let slots = DsparkSlots::with_probs_layout(n_devices, ep, Some(probs_layout), false);
    let inputs: Vec<_> = slots
        .expected_inputs("float8_e4m3fn")
        .iter()
        .enumerate()
        .map(|(i, input)| {
            let mut entry =
                json!({"index": i, "dtype": format!("DType.{}", input.dtype), "shape": []});
            if (slots.indexer_score_scratch..slots.indexer_score_scratch + n_devices).contains(&i) {
                entry["shape"] = json!([
                    (4 / (n_devices / dp)).max(1),
                    max_batch_size.div_ceil(dp) * (k + 1),
                    9
                ]);
            } else if (slots.signal_buffer..slots.signal_buffer + n_devices).contains(&i) {
                entry["shape"] = json!([1024]);
            } else if slots.ep_atomic_counters == Some(i) {
                entry["shape"] = json!([400]);
            }
            entry
        })
        .collect();
    manifest["num_inputs"] = inputs.len().into();
    manifest["inputs"] = inputs.into();
    manifest["runtime_shapes"] = json!({"draft_proposal": "sampled"});
    let mut layout = if ep {
        let (layout, mut contract) = ep8_export(dp, max_batch_size);
        if per_replica {
            contract["draft_probs_layout"] = json!("replica");
            contract["draft_probs_replicas"] = json!(dp);
        }
        manifest["m31_dspark_contract"] = contract;
        layout
    } else {
        DsparkExport {
            max_batch_size,
            ..export(n_devices)
        }
    };
    layout.spec_k = k;
    let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(layout, &manifest).unwrap();
    assert!(ex.samples_proposals());
    handles(&mut ex, n_devices);
    let mut rig = rig_for(id, n_devices, recording_bridge());
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    set_outputs_width(&rig.rt, 2, k, &[1, 1]);
    // Device 0's tensor holds every row; a replica's holds its own.
    let outputs = if per_replica { dp } else { 1 };
    for r in 0..outputs {
        let id = 7004 + u32::try_from(r).unwrap();
        rig.rt.set_map_lookup(&format!("output{}", 3 + r), id);
        rig.rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Float32,
                num_elements: (2 / outputs) * k * 200_064,
                data: Vec::new(),
            },
        );
    }
    (ex, rig)
}

#[test]
fn timed_row_counts_release_finished_proposal_distributions() {
    let (mut ex, mut rig) = sampled_fixture_for(M31, 1, K, 8);
    for rows in [4, 8] {
        let (warm, held) = crate::executor::claim_spec_capture_batch(&rig.kv, rows, 32).unwrap();
        let probe = crate::unified_warmup::null_probe(&rig.kv, &[rows], 32, K, true);
        let inputs = crate::spec_runtime::spec_step_inputs(&probe, K, K).unwrap();
        set_outputs_width(&rig.rt, rows, K, &vec![1_i64; rows]);
        rig.rt.set_tensor_meta(
            7004,
            FakeTensorMeta {
                dtype: Dtype::Float32,
                num_elements: rows * K * ex.vocab_size,
                data: Vec::new(),
            },
        );
        assert!(ex.warmup_spec_capture(&mut rig.rt, &warm, K).engaged());
        for _ in 0..4 {
            ex.replay_boot_probe(&inputs, &probe, &mut rig.rt).unwrap();
        }
        crate::unified_warmup::release(&rig.kv, &held);
        assert_eq!(ex.probabilities.as_ref().unwrap().held_rows(), rows);
    }
    assert!(
        rig.rt
            .alloc_calls()
            .iter()
            .all(|a| { a.name != "_spec_saved_probabilities" || a.shape.len() == 3 })
    );
}

/// A sampled-proposal export takes `draft_probs_full` after the drafts, saves
/// each row's distribution after a step and restores it into the next verify.
#[test]
fn sampled_proposals_carry_each_row_s_distribution_to_its_next_verify() {
    for n_devices in [1, 2, 4, 8] {
        for k in 1..=K {
            let (mut ex, mut rig) = sampled_fixture(n_devices, k);
            let prefill = batch_at(&mut rig, true, [0, 0], None, [1, 2]);
            ex.execute_step(
                &crate::spec_runtime::spec_step_inputs(&prefill, 0, k).unwrap(),
                &prefill,
                &mut rig.rt,
            )
            .unwrap();
            let saved = rig.rt.copy_tensor_range_calls();
            assert_eq!(saved.len(), 2);
            assert!(saved.iter().all(|c| c.src_id == Some(7004)));
            // The same requests now decode: they hold their distributions.
            let b = batch_at(&mut rig, false, [40, 300], None, [1, 2]);
            ex.execute_step(&step(&b, k), &b, &mut rig.rt).unwrap();
            let copies = rig.rt.copy_tensor_range_calls();
            // Two restores into the verify's input, then its output saved whole.
            assert_eq!(copies.len(), 5);
            assert_eq!(copies[2].src_id, saved[0].dst_id);
            assert_eq!(copies[3].src_id, saved[1].dst_id);
            assert_eq!(copies[3].dst_offset, k * 200_064 * 4);
            assert_eq!(copies[4].src_id, Some(7004));
            assert_eq!(copies[4].byte_len, 2 * k * 200_064 * 4);
            let helper = ModelHandle::test_sentinel(9000);
            let helpers = overlap_helpers(&helper);
            let first = ex
                .launch_overlap_with(&step(&b, k), &b, &mut rig.rt, &helpers, None, &[1, 0])
                .map(|(inflight, _)| inflight)
                .unwrap();
            let prior_copies = rig.rt.copy_tensor_range_calls();
            let second = ex
                .launch_overlap_with(
                    &step(&b, k),
                    &b,
                    &mut rig.rt,
                    &helpers,
                    Some(first.as_ref()),
                    &[1, 0],
                )
                .map(|(inflight, _)| inflight)
                .unwrap();
            let current = second.downcast_ref::<InFlight>().unwrap();
            let destinations = ex
                .captures
                .iter()
                .find(|c| Some(c.graph) == current.key)
                .unwrap()
                .payload
                .inputs
                .feed_destinations(&Sent::assume());
            let wires = rig.rt.wire_slot_calls();
            let feed_slots = n_devices + 6;
            let feed = &wires[wires.len() - feed_slots..];
            assert_eq!(
                feed.iter().map(|w| w.slot_idx).collect::<Vec<_>>(),
                (0..feed_slots).collect::<Vec<_>>()
            );
            assert_eq!(
                rig.rt.create_input_map_calls().last().unwrap().num_slots,
                feed_slots
            );
            for (wire, destination) in feed.iter().zip(destinations) {
                assert_eq!(
                    engine_core::TensorHandle::test_sentinel(wire.tensor_id.unwrap()).as_ptr(),
                    destination.as_ptr()
                );
            }
            for (slot, id) in [
                (n_devices + 2, 7001),
                (n_devices + 3, 7002),
                (n_devices + 4, 7003),
            ] {
                assert_eq!(feed[slot].tensor_id, Some(id));
            }
            // The unchanged batch restores from the previous step's buffer with
            // one copy, then saves its own output whole.
            let copies = rig.rt.copy_tensor_range_calls();
            assert_eq!(copies.len(), prior_copies.len() + 2);
            assert_eq!(
                copies[prior_copies.len()].src_id,
                prior_copies[prior_copies.len() - 1].dst_id
            );
            assert_eq!(copies[prior_copies.len()].byte_len, 2 * k * 200_064 * 4);
        }
    }
}

/// A per-replica export keeps each replica's rows on its own device: the
/// context step saves each row from its replica's output, and the next verify
/// restores it into its replica's input, on that replica's leader device.
#[test]
fn per_replica_proposals_stay_on_their_replicas_devices() {
    let (mut ex, mut rig) = sampled_fixture_with_layout(EP8_DP2, 8, K, BS, true);
    ep_inputs(&mut rig, &mut ex);
    let row = K * 200_064 * 4;
    let prefill = batch_at(&mut rig, true, [0, 0], Some(&[0, 1, 2]), [1, 2]);
    ex.execute_step(
        &crate::spec_runtime::spec_step_inputs(&prefill, 0, K).unwrap(),
        &prefill,
        &mut rig.rt,
    )
    .unwrap();
    let saved = rig.rt.copy_tensor_range_calls();
    assert_eq!(saved.len(), 2);
    assert_eq!(saved[0].src_id, Some(7004));
    assert_eq!(saved[1].src_id, Some(7005));
    assert!(saved.iter().all(|c| c.byte_len == row && c.src_offset == 0));
    let stored: Vec<_> = rig
        .rt
        .alloc_calls()
        .into_iter()
        .filter(|a| a.name == "_spec_saved_probabilities")
        .map(|a| a.device_index)
        .collect();
    assert_eq!(stored, vec![0, 4]);

    let decode = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [1, 2]);
    ex.execute_step(&step(&decode, K), &decode, &mut rig.rt)
        .unwrap();
    let inputs: Vec<_> = rig
        .rt
        .alloc_calls()
        .into_iter()
        .filter(|a| a.name == "_m3_dspark_shared_input" && a.shape[1..] == [K as i64, 200_064])
        .map(|a| a.device_index)
        .collect();
    assert_eq!(
        inputs,
        vec![0, 4],
        "one shared distribution input per replica leader"
    );
    let copies = rig.rt.copy_tensor_range_calls();
    // One restore per replica, then each replica's output saved whole.
    assert_eq!(copies.len(), 6);
    assert_eq!(copies[2].src_id, saved[0].dst_id);
    assert_eq!(copies[3].src_id, saved[1].dst_id);
    assert!(copies[2..4].iter().all(|c| c.dst_offset == 0));
    assert_eq!(copies[4].src_id, Some(7004));
    assert_eq!(copies[5].src_id, Some(7005));
}

/// A graph and an engine that disagree on the replica count do not boot.
#[test]
fn a_per_replica_export_for_another_replica_count_is_refused() {
    let mut manifest = manifest_with(8, BS * (K + 1), "stochastic", true);
    manifest["runtime_shapes"] = json!({"draft_proposal": "sampled"});
    manifest["m31_dspark_contract"] = json!({
        "ep_size": 8, "data_parallel_degree": 2, "tensor_parallel_degree": 4,
        "draft_probs_layout": "replica", "draft_probs_replicas": 4
    });
    let mut layout = export(8);
    layout.expert_parallel = true;
    layout.data_parallel_degree = 2;
    let err = MiniMaxM3DsparkSpecStepExecutor::new(layout, &manifest)
        .err()
        .unwrap();
    assert!(err.contains("4 replicas"), "{err}");
}

/// A two-row EP8/DP2 vision prefill, one row per replica, with three
/// embedding rows (one of them out of bounds) over the global batch.
fn vision_batch(rig: &mut Rig, ids: [u64; 2]) -> ReadyBatch {
    let mut b = batch_at(rig, true, [0, 0], Some(&[0, 1, 2]), ids);
    b.vision = Some(engine_core::ready_batch::VisionBatchInputs {
        embeddings: [0x80, 0x3f].repeat(3 * 6144),
        rows: 3,
        hidden: 6144,
        image_token_indices: smallvec![1, engine_core::MM_OOB_INDEX, 4],
        pulls: SmallVec::new(),
        device_embeddings: None,
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
    });
    b
}

/// Every device of both replicas takes the whole global vision batch, and a
/// later decode wires empty vision inputs.
#[test]
fn ep8_dp2_vision_uploads_global_rows_before_replica_split() {
    let mut rig = rig(8, bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let b = vision_batch(&mut rig, [1, 2]);
    let inputs = step(&b, 0);
    let kv = kv_src(&rig);
    let plan = ex.plan(&b, 0, 0, KvSrc::new(&kv), false);
    let (map, _sent, _late) =
        ex.staged_map(&mut rig.rt, KvSrc::new(&kv), &b, &inputs, &plan, false);
    let vision = b.vision.as_ref().unwrap();
    let indices: Vec<u8> = vision
        .image_token_indices
        .iter()
        .flat_map(|i| i.to_ne_bytes())
        .collect();
    let wires: BTreeMap<_, _> = rig
        .rt
        .wire_slot_calls()
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    for d in 0..8 {
        for (slot, shape, dtype, bytes) in [
            (
                ex.slots.image_embeddings + d,
                vec![3, 6144],
                Dtype::Bfloat16,
                &vision.embeddings,
            ),
            (
                ex.slots.image_token_indices + d,
                vec![3],
                Dtype::Int32,
                &indices,
            ),
        ] {
            let id = wires[&slot].unwrap();
            assert_eq!(root_alloc(&rig, id).device_index, d);
            assert_eq!(view_of(&rig.rt, id), Some((dtype, shape)));
            assert_eq!(&rig.rt.device_bytes_id(id), bytes);
        }
    }
    drop(map);
    let decode = batch_at(&mut rig, false, [3, 2], Some(&[0, 1, 2]), [3, 4]);
    let start = rig.rt.wire_slot_calls().len();
    let _decode_map = build_map(&mut ex, &step(&decode, K), &decode, &mut rig);
    for d in 0..8 {
        for (slot, shape) in [
            (ex.slots.image_embeddings + d, vec![0, 6144]),
            (ex.slots.image_token_indices + d, vec![0]),
        ] {
            let wires = rig.rt.wire_slot_calls();
            let wire = wires[start..].iter().find(|w| w.slot_idx == slot).unwrap();
            let allocs = rig.rt.alloc_calls();
            let alloc = allocs
                .iter()
                .find(|a| Some(a.id) == wire.tensor_id)
                .unwrap();
            assert_eq!(alloc.shape, shape);
            assert_eq!(alloc.device_index, d);
        }
    }
}

/// A vision prefill mixing rows encoded here, a row a pull landed on the GPU
/// and a pulled host row: every device stages the encoded and host rows into
/// one buffer and uploads them by range, never the landed row, which comes
/// from the landing at its own offset instead.
#[test]
fn ep8_dp2_vision_takes_each_row_from_where_it_lives() {
    let mut rig = rig(8, bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let row = 6144 * 2;
    let landing =
        rig.rt
            .alloc_gpu_tensor_on("landing", &[(8 * row / 2) as i64], Dtype::Bfloat16, 0);
    let landing_id = rig.rt.sentinel_id_of(&landing);
    crate::vision_landing::install_for_tests(landing);
    let pulled: std::sync::Arc<[u8]> = std::sync::Arc::from(vec![0x33u8; 2 * row]);
    let mut b = vision_batch(&mut rig, [1, 2]);
    let vision = b.vision.as_mut().unwrap();
    // Row 0 was encoded here; row 1 landed on the GPU at the landing's
    // third row; row 2 is the second row of a pulled host blob.
    vision.embeddings = [vec![0x11; row], vec![0; row], vec![0; row]].concat();
    vision.device_rows = vec![engine_core::device_rows::DeviceRowsCopy {
        dst_offset: row,
        src_offset: 2 * row,
        len: row,
        rows: engine_core::device_rows::DeviceRows::new(2 * row, row, std::sync::Arc::new(())),
    }];
    vision.host_rows = vec![engine_core::ready_batch::HostRowsCopy {
        dst_offset: 2 * row,
        src_offset: row,
        len: row,
        source: engine_core::EmbeddingSource::HostBytes(std::sync::Arc::clone(&pulled)),
    }];
    let inputs = step(&b, 0);
    let kv = kv_src(&rig);
    let plan = ex.plan(&b, 0, 0, KvSrc::new(&kv), false);
    let _map = ex.staged_map(&mut rig.rt, KvSrc::new(&kv), &b, &inputs, &plan, false);
    let wires: BTreeMap<_, _> = rig
        .rt
        .wire_slot_calls()
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    let copies = rig.rt.copy_tensor_range_calls();
    for d in 0..8 {
        let tensor = wires[&(ex.slots.image_embeddings + d)];
        let bytes = rig.rt.device_bytes_id(tensor.expect("wired"));
        // The encoded row and the host row are staged into one buffer around
        // the landed one, which is copied over it from the landing.
        assert_eq!(bytes[..row], vec![0x11; row], "device {d} encoded row");
        assert_eq!(
            bytes[2 * row..3 * row],
            vec![0x33; row],
            "device {d} host row"
        );
        let landed: Vec<_> = copies
            .iter()
            .filter(|c| c.dst_id == tensor && c.src_id == landing_id)
            .map(|c| (c.dst_offset, c.src_offset, c.byte_len))
            .collect();
        assert_eq!(landed, vec![(row, 2 * row, row)], "device {d}");
    }
}

/// Every malformed vision batch is refused before anything is uploaded.
#[test]
fn ep8_dp2_rejects_malformed_vision_before_upload() {
    for case in 0..7 {
        let mut rig = rig(8, bridge());
        let mut ex = ep8_dp2_adapter();
        attach(&mut ex, &rig);
        ex.initialize_runtime(&mut rig.rt).unwrap();
        let mut b = vision_batch(&mut rig, [1, 2]);
        let vision = b.vision.as_mut().unwrap();
        match case {
            0 => {
                vision.embeddings.pop();
            }
            1 => vision.hidden = 1,
            2 => {
                vision.image_token_indices.pop();
            }
            3 => {
                vision.rows = 4097;
                vision.image_token_indices.resize(4097, 0);
            }
            4 => vision.image_token_indices[0] = -1,
            5 => vision.image_token_indices[0] = 5,
            _ => {}
        }
        let k = if case == 6 { K } else { 0 };
        let inputs = step(&b, k);
        let kv = kv_src(&rig);
        let plan = ex.plan(&b, k, 0, KvSrc::new(&kv), false);
        let copies = rig.rt.range_copy_calls().len();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ex.staged_map(&mut rig.rt, KvSrc::new(&kv), &b, &inputs, &plan, false)
            }))
            .is_err(),
            "malformed vision case {case}"
        );
        assert_eq!(rig.rt.range_copy_calls().len(), copies);
    }
}

/// An EP8/DP2 vision context saves each row's sampled distribution, and the
/// decode that follows restores them, as a text context does.
#[test]
fn ep8_dp2_vision_context_retains_sampled_proposals_for_decode() {
    let (mut ex, mut rig) = sampled_fixture_for(EP8_DP2, 8, K, BS);
    ep_inputs(&mut rig, &mut ex);
    let prefill = vision_batch(&mut rig, [1, 2]);
    ex.execute_step(
        &crate::spec_runtime::spec_step_inputs(&prefill, 0, K).unwrap(),
        &prefill,
        &mut rig.rt,
    )
    .unwrap();
    assert!(ex.captures.is_empty());
    let saved = rig.rt.copy_tensor_range_calls();
    assert_eq!(saved.len(), 2);
    assert!(saved.iter().all(|copy| copy.src_id == Some(7004)));

    let decode = batch_at(&mut rig, false, [3, 2], Some(&[0, 1, 2]), [1, 2]);
    ex.execute_step(&step(&decode, K), &decode, &mut rig.rt)
        .unwrap();
    let copies = rig.rt.copy_tensor_range_calls();
    assert_eq!(copies.len(), 5);
    assert_eq!(copies[2].src_id, saved[0].dst_id);
    assert_eq!(copies[3].src_id, saved[1].dst_id);
    assert_eq!(copies[3].dst_offset, K * 200_064 * 4);
    assert_eq!(copies[4].src_id, Some(7004));
    assert_eq!(copies[4].byte_len, 2 * K * 200_064 * 4);
}

/// A mixed verify batch of each replica's rows; one replica's batch carries no
/// replica bounds.
fn mixed_verify_batch_of(rig: &mut Rig, per_replica: &[&[Row]]) -> (ReadyBatch, SpecStepInputs) {
    let mut batch = match per_replica {
        [rows] => rig.batch(rows),
        _ => rig.batch_dp(per_replica),
    };
    let inputs = crate::mixed_verify_conformance::verify_inputs(&mut batch, K, K);
    (batch, inputs)
}

/// A DP8 mixed verify batch: decode row `r + 1` on each replica `r`, cached to
/// `16 (r + 1)`, and on replica 5 a two-token prompt chunk of request 9 first.
fn dp8_mixed_verify_batch(rig: &mut Rig) -> (ReadyBatch, SpecStepInputs) {
    let replicas: Vec<Vec<Row>> = (0..8u32)
        .map(|r| {
            let decode = Row::decode(u64::from(r) + 1, 16 * (r as usize + 1)).on(r);
            if r == 5 {
                vec![Row::prefill(9, 16, 2).on(r), decode]
            } else {
                vec![decode]
            }
        })
        .collect();
    let refs: Vec<&[Row]> = replicas.iter().map(Vec::as_slice).collect();
    mixed_verify_batch_of(rig, &refs)
}

/// An eager mixed verify syncs the devices before it allocates its larger
/// transient buffers; an eager decode verify does not, and a context step
/// leaves that to the executor's launch gate.
#[test]
fn eager_context_and_mixed_verify_steps_synchronize_devices_first() {
    for (case, prefilling, k, syncs) in [
        ("mixed verify", true, K, 1),
        ("decode verify", false, K, 0),
        ("context step", true, 0, 0),
    ] {
        let mut rig = rig(8, bridge().with_execute_recording());
        let mut ex = ep8_dp2_adapter();
        attach(&mut ex, &rig);
        ex.initialize_runtime(&mut rig.rt).unwrap();
        ep_inputs(&mut rig, &mut ex);
        set_outputs(&rig.rt, 3);
        let mut batch = rig.batch_dp(&[
            &[Row::decode(1, 16), Row::decode(2, 16)],
            &[Row::decode(3, 16).on(1)],
        ]);
        batch.sequences[1].is_prefilling = prefilling;
        let inputs = crate::mixed_verify_conformance::verify_inputs(&mut batch, k, K);
        ex.execute_step(&inputs, &batch, &mut rig.rt).unwrap();
        assert_eq!(rig.rt.execute_model_with_calls().len(), 1, "{case}");
        assert_eq!(rig.rt.synchronize_devices_calls(), syncs, "{case}");
    }
}

/// A DP8 mixed verify runs eager after one device sync on its real rows only;
/// each replica's context sums its own rows at their live length.
#[test]
fn ep8_dp8_mixed_verify_runs_eager_unpadded_after_a_device_sync() {
    let (mut ex, mut rig) =
        launching_fixture_on(EP8_DP8, 16, recording_bridge().with_scalar_recording());
    assert!(matches!(ex.padding, ReplicaPadding::On(_)));
    let (batch, inputs) = dp8_mixed_verify_batch(&mut rig);
    set_outputs(&rig.rt, batch.batch_size());
    let wire_start = rig.rt.wire_slot_calls().len();
    let scalars = rig.rt.wire_scalar_slot_values().len();
    let (syncs, executes) = (
        rig.rt.synchronize_devices_calls(),
        rig.rt.execute_model_with_calls().len(),
    );
    ex.execute_step(&inputs, &batch, &mut rig.rt).unwrap();
    assert_eq!(rig.rt.synchronize_devices_calls(), syncs + 1);
    assert_eq!(
        rig.rt.execute_model_with_calls().len(),
        executes + 1,
        "eager"
    );
    assert_eq!(ex.spec_captured_count(), 0);
    let wires: BTreeMap<_, _> = rig.rt.wire_slot_calls()[wire_start..]
        .iter()
        .map(|w| (w.slot_idx, w.tensor_id))
        .collect();
    let contexts: BTreeMap<_, _> = rig.rt.wire_scalar_slot_values()[scalars..]
        .iter()
        .filter(|(slot, _)| {
            (ex.slots.batch_context_lengths..ex.slots.batch_context_lengths + 8).contains(slot)
        })
        .map(|(slot, bytes)| {
            let device = slot - ex.slots.batch_context_lengths;
            (device, i32::from_ne_bytes(bytes[..4].try_into().unwrap()))
        })
        .collect();
    let splits = &batch.data_parallel_splits;
    for d in 0..8 {
        let rows = splits[d]..splits[d + 1];
        assert_eq!(
            shape_of_wired(&rig, &wires, ex.slots.kv_slot(0, d, 1)),
            [rows.len() as i64],
            "device {d}"
        );
        let live: u32 = rows
            .map(|r| {
                batch.kv_inputs.class0().cache_lengths[r]
                    + batch.sequences[r].active_tokens.len() as u32
                    + 2 * K as u32
            })
            .sum();
        assert_eq!(contexts[&d], live as i32, "device {d}");
    }
}

/// A greedy adapter over the EP M3.1 layout `id` at its DP degree that launches
/// captured steps, on `rt`, with two rows of outputs served.
fn launching_fixture_on(
    id: &str,
    max_batch_size: usize,
    rt: FakeBridge,
) -> (MiniMaxM3DsparkSpecStepExecutor, Rig) {
    let dp = m31_params(id).data_parallel_degree();
    let mut ex = ep8_adapter(dp, max_batch_size);
    let mut rig = rig_for(id, 8, rt);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    (ex, rig)
}

/// A DP8 decode launch, a synchronous mixed verify, then the same decode
/// launched again.
struct Relaunch {
    ex: MiniMaxM3DsparkSpecStepExecutor,
    rig: Rig,
    decode: ReadyBatch,
    first_key: Option<u64>,
    /// Where the mixed step's and the relaunch's graph calls start.
    graphs: usize,
    second: Box<dyn Any + Send>,
}

fn relaunch_after_a_synchronous_mixed_step(padded: bool) -> Relaunch {
    let (mut ex, mut rig) = launching_fixture_on(EP8_DP8, 16, recording_bridge());
    if !padded {
        ex.padding = ReplicaPadding::Off;
    }
    let launched_rows = if padded { 16 } else { 2 };
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    // Both rows on replica 5: every replica pads to two rows.
    let split = [0usize, 0, 0, 0, 0, 0, 2, 2, 2];
    let decode = batch_at(&mut rig, false, [40, 300], Some(&split), [11, 12]);
    set_outputs(&rig.rt, launched_rows);
    let first = ex
        .launch_overlap_with(
            &step(&decode, K),
            &decode,
            &mut rig.rt,
            &helpers,
            None,
            &[2, 2],
        )
        .map(|(inflight, _)| inflight)
        .unwrap();
    let first_key = first.downcast_ref::<InFlight>().unwrap().key;
    ex.retire_overlap(&mut rig.rt, first).unwrap();
    let (batch, inputs) = dp8_mixed_verify_batch(&mut rig);
    set_outputs(&rig.rt, batch.batch_size());
    let graphs = rig.rt.graph_calls().len();
    ex.execute_step(&inputs, &batch, &mut rig.rt).unwrap();
    set_outputs(&rig.rt, launched_rows);
    let second = ex
        .launch_overlap_with(
            &step(&decode, K),
            &decode,
            &mut rig.rt,
            &helpers,
            None,
            &[2, 2],
        )
        .map(|(inflight, _)| inflight)
        .unwrap();
    Relaunch {
        ex,
        rig,
        decode,
        first_key,
        graphs,
        second,
    }
}

/// At DP8 the unfed launch after a synchronous mixed verify pads every replica
/// to the widest and takes the next parity.
#[test]
fn ep8_dp8_a_launch_after_a_synchronous_mixed_step_is_padded_and_unfed() {
    let Relaunch {
        mut ex,
        mut rig,
        decode,
        second,
        ..
    } = relaunch_after_a_synchronous_mixed_step(true);
    let launched = second.downcast_ref::<InFlight>().unwrap();
    assert!(!launched.fed);
    assert_eq!(launched.launched_rows, 16);
    assert_eq!(launched.rows, [10, 11], "replica 5's first two rows");
    assert_eq!(ex.launch_parity, 2, "parity follows the last launch");
    let (outputs, verified) = ex.retire_overlap(&mut rig.rt, second).unwrap();
    assert_eq!(outputs.num_accepted.len(), 2);
    assert_eq!(verified.draft_tokens, step(&decode, K).draft_tokens);
}

/// At DP8, padded or not, the mixed verify neither captures nor replays, and
/// the decode launch after it replays the capture its shape took before it.
#[test]
fn ep8_dp8_a_launch_after_a_synchronous_mixed_step_replays_the_earlier_capture() {
    for padded in [true, false] {
        let Relaunch {
            mut ex,
            mut rig,
            decode,
            first_key,
            graphs,
            second,
        } = relaunch_after_a_synchronous_mixed_step(padded);
        let key = first_key.expect("a captured launch");
        let launched = second.downcast_ref::<InFlight>().unwrap();
        assert_eq!(launched.key, Some(key), "padded: {padded}");
        assert!(!launched.fed, "padded: {padded}");
        let (launched_rows, rows) = if padded { (16, [10, 11]) } else { (2, [0, 1]) };
        assert_eq!(launched.launched_rows, launched_rows, "padded: {padded}");
        assert_eq!(launched.rows, rows, "padded: {padded}");
        assert_eq!(ex.launch_parity, 2, "padded: {padded}");
        assert_eq!(
            rig.rt.graph_calls()[graphs..],
            [("replay", key)],
            "padded: {padded}"
        );
        assert_eq!(ex.spec_captured_count(), 1, "padded: {padded}");
        let (outputs, verified) = ex.retire_overlap(&mut rig.rt, second).unwrap();
        assert_eq!(outputs.num_accepted.len(), 2, "padded: {padded}");
        assert_eq!(
            verified.draft_tokens,
            step(&decode, K).draft_tokens,
            "padded: {padded}"
        );
    }
}

/// An overlap launch whose capture of a new shape fails runs the shape eager
/// in the same launch, fed by the step in flight: a synchronous fallback
/// cannot run a batch whose rows are in flight. Nothing is released and the
/// capture is not retried, and the failed shape runs eager for the process:
/// its next launch makes no capture attempt.
#[test]
fn a_failed_overlap_capture_behind_a_step_in_flight_runs_eager_for_good() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let eager_forwards = |rig: &Rig| {
        rig.rt
            .execute_model_with_calls()
            .iter()
            .filter(|call| call.model_id != Some(9000))
            .count()
    };
    let failed = |rig: &Rig| {
        rig.rt
            .graph_calls()
            .iter()
            .filter(|(op, _)| *op == "capture_failed")
            .count()
    };
    let mut previous: Option<Box<dyn Any + Send>> = None;
    let mut keys = Vec::new();
    for (launch, split) in [[0usize, 1, 2], [0, 2, 2], [0, 2, 2]]
        .into_iter()
        .enumerate()
    {
        if launch == 1 {
            rig.rt.fail_next_captures(1);
        }
        // Each launch's requests are new: a request keeps its replica's pool.
        let ids = [2 * launch as u64 + 1, 2 * launch as u64 + 2];
        let b = batch_at(&mut rig, false, [40, 300], Some(&split), ids);
        let state = ex
            .launch_overlap_with(
                &step(&b, K),
                &b,
                &mut rig.rt,
                &helpers,
                previous.as_deref(),
                &[1, 0],
            )
            .map(|(inflight, _)| inflight)
            .expect("a launch behind a step in flight never refuses a failed capture");
        let current = state.downcast_ref::<InFlight>().unwrap();
        assert_eq!(current.fed, launch > 0);
        keys.push(current.key);
        previous = Some(state);
    }
    assert!(keys[0].is_some());
    assert_eq!(keys[1], None, "the new split runs eager");
    assert_eq!(keys[2], None, "the failed split stays eager");
    // One attempt and no retry; the failed split tries no more.
    assert_eq!(failed(&rig), 1);
    assert_eq!(ex.captures.failed_count(), 1);
    assert_eq!(eager_forwards(&rig), 2);
    assert_eq!(
        ex.spec_captured_count(),
        1,
        "the in-flight step's capture stays"
    );
}

/// An overlap launch with nothing in flight whose capture fails runs the
/// shape eager for the process, with no retry, and its next launch makes no
/// capture attempt.
#[test]
fn a_failed_overlap_capture_with_nothing_in_flight_runs_eager_for_good() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let failed = |rig: &Rig| {
        rig.rt
            .graph_calls()
            .iter()
            .filter(|(op, _)| *op == "capture_failed")
            .count()
    };
    rig.rt.fail_next_captures(1);
    let b = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [1, 2]);
    let first = ex
        .launch_overlap_with(&step(&b, K), &b, &mut rig.rt, &helpers, None, &[])
        .map(|(inflight, replayed)| {
            assert!(!replayed, "the failed capture runs eager, never replayed");
            inflight
        })
        .unwrap();
    assert_eq!(first.downcast_ref::<InFlight>().unwrap().key, None);
    assert_eq!(failed(&rig), 1, "one attempt, no retry");
    assert_eq!(ex.captures.failed_count(), 1);
    let b = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [3, 4]);
    let second = ex
        .launch_overlap_with(
            &step(&b, K),
            &b,
            &mut rig.rt,
            &helpers,
            Some(first.as_ref()),
            &[2, 2],
        )
        .map(|(inflight, _)| inflight)
        .unwrap();
    assert_eq!(second.downcast_ref::<InFlight>().unwrap().key, None);
    assert_eq!(failed(&rig), 1, "no new attempt");
    assert_eq!(ex.spec_captured_count(), 0);
    ex.retire_overlap(&mut rig.rt, first).unwrap();
    ex.retire_overlap(&mut rig.rt, second).unwrap();
    assert!(ex.captures.in_flight().is_empty());
}

/// An overlap launch whose capture the bridge refused for the eager room
/// runs eager in the same launch without releasing a retained shape.
#[test]
fn a_refused_overlap_capture_runs_eager_without_releasing() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let mut previous: Option<Box<dyn Any + Send>> = None;
    let mut keys = Vec::new();
    for (launch, split) in [[0usize, 1, 2], [0, 2, 2]].into_iter().enumerate() {
        if launch == 1 {
            rig.rt.set_capture_headroom(&[1; 8]);
        }
        let ids = [2 * launch as u64 + 1, 2 * launch as u64 + 2];
        let b = batch_at(&mut rig, false, [40, 300], Some(&split), ids);
        let state = ex
            .launch_overlap_with(
                &step(&b, K),
                &b,
                &mut rig.rt,
                &helpers,
                previous.as_deref(),
                &[1, 0],
            )
            .map(|(inflight, _)| inflight)
            .expect("a refused capture runs eager");
        keys.push(state.downcast_ref::<InFlight>().unwrap().key);
        previous = Some(state);
    }
    assert!(keys[0].is_some());
    assert_eq!(keys[1], None, "the refused shape runs eager");
    let calls: Vec<_> = rig.rt.graph_calls().into_iter().map(|(op, _)| op).collect();
    assert!(!calls.contains(&"release"), "{calls:?}");
    assert_eq!(ex.spec_captured_count(), 1);
    assert_eq!(ex.captures.failed_count(), 1);
}

/// The capture manager decides retention on the deployed EP8/DP2 export: a
/// verify step in flight keeps its capture through the count cap's trim and
/// through a context step's release under memory pressure, even after an
/// earlier step of the same shape retired. A capture that fails while a step
/// in flight holds a capture fails its shape for the process.
#[test]
fn the_capture_manager_spares_the_step_in_flight_and_fails_a_shape_for_good() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.captures.set_count_cap(2);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let mut next = 0u64;
    let mut launch = |ex: &mut MiniMaxM3DsparkSpecStepExecutor,
                      rig: &mut Rig,
                      top_p: f32,
                      prev: Option<&(dyn Any + Send)>| {
        next += 2;
        let mut b = batch_at(rig, false, [40, 300], Some(&[0, 1, 2]), [next - 1, next]);
        for row in &mut b.sequences {
            row.sampling.top_p = top_p;
        }
        ex.launch_overlap_with(&step(&b, K), &b, &mut rig.rt, &helpers, prev, &[1, 0])
            .map(|(inflight, _)| inflight)
            .unwrap()
    };
    let key = |state: &Box<dyn Any + Send>| state.downcast_ref::<InFlight>().unwrap().key;
    let calls = |rig: &Rig, op: &str| -> Vec<u64> {
        rig.rt
            .graph_calls()
            .into_iter()
            .filter(|(call, _)| *call == op)
            .map(|(_, key)| key)
            .collect()
    };
    // Three shapes of one row per replica: greedy requests in three top-p
    // buckets.
    let (wide, middle, narrow) = (1.0, 0.95, 0.6);

    let first = launch(&mut ex, &mut rig, wide, None);
    let second = launch(&mut ex, &mut rig, middle, Some(first.as_ref()));
    let (k1, k2) = (key(&first).unwrap(), key(&second).unwrap());
    ex.retire_overlap(&mut rig.rt, first).unwrap();
    // The cap is full: its trim evicts the older capture and spares the one
    // in flight. The capture then fails, with no release and no retry.
    rig.rt.fail_next_captures(1);
    let third = launch(&mut ex, &mut rig, narrow, Some(second.as_ref()));
    assert_eq!(key(&third), None, "the failed shape runs eager");
    assert_eq!(calls(&rig, "release"), [k1]);
    assert_eq!(calls(&rig, "capture_failed").len(), 1);
    assert_eq!(ex.captures.failed_count(), 1);
    ex.retire_overlap(&mut rig.rt, second).unwrap();
    // The failed shape stays eager, with no new attempt.
    let fourth = launch(&mut ex, &mut rig, narrow, Some(third.as_ref()));
    assert_eq!(key(&fourth), None, "the failed shape runs eager");
    assert_eq!(calls(&rig, "capture_failed").len(), 1);
    ex.retire_overlap(&mut rig.rt, third).unwrap();

    // Two steps of one shape share its capture. The earlier one retires
    // while the later one is in flight, which still holds the capture.
    let fifth = launch(&mut ex, &mut rig, middle, Some(fourth.as_ref()));
    ex.retire_overlap(&mut rig.rt, fourth).unwrap();
    let sixth = launch(&mut ex, &mut rig, middle, Some(fifth.as_ref()));
    assert_eq!((key(&fifth), key(&sixth)), (Some(k2), Some(k2)));
    ex.retire_overlap(&mut rig.rt, fifth).unwrap();

    // A context step launched behind it, short of room, releases every
    // capture but that one.
    rig.rt.set_device_memory(vec![(1 << 40, 0); 8]);
    next += 2;
    let prefill = batch_at(&mut rig, true, [0, 0], Some(&[0, 1, 2]), [next - 1, next]);
    let inputs = SpecStepInputs {
        batch_size: 2,
        k: 0,
        next_k: K,
        draft_tokens: (0..2).map(|_| SmallVec::new()).collect(),
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&prefill),
        per_row: None,
    };
    let mut staging = ContextStaging::default();
    let submitted =
        SpecContextForward::submit(&mut ex, &inputs, &prefill, &mut rig.rt, &mut staging)
            .expect("a context step submits");
    drop(submitted);
    assert_eq!(
        calls(&rig, "release"),
        [k1],
        "the step in flight keeps {k2:#x}"
    );
    assert_eq!(ex.spec_captured_count(), 1);
    ex.retire_overlap(&mut rig.rt, sixth).unwrap();
    assert!(ex.captures.in_flight().is_empty());
}

/// A synchronous step of other requests runs while a verify step is in
/// flight on the deployed EP8/DP2 export. Its trim spares the step in
/// flight's capture. When its own capture then fails, with no retry,
/// the shape runs eager for the process, so its next step after the step in
/// flight retires makes no attempt and evicts nothing.
#[test]
fn a_sync_capture_behind_a_step_in_flight_spares_it_and_fails_for_good() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_dp2_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.captures.set_count_cap(1);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let calls = |rig: &Rig, op: &str| -> Vec<u64> {
        rig.rt
            .graph_calls()
            .into_iter()
            .filter(|(call, _)| *call == op)
            .map(|(_, key)| key)
            .collect()
    };
    let launched = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [1, 2]);
    let first = ex
        .launch_overlap_with(
            &step(&launched, K),
            &launched,
            &mut rig.rt,
            &helpers,
            None,
            &[],
        )
        .map(|(inflight, _)| inflight)
        .unwrap();
    let k1 = first.downcast_ref::<InFlight>().unwrap().key.unwrap();
    // Other requests in a lower top-p bucket: a shape of their own.
    let mut other = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [3, 4]);
    for row in &mut other.sequences {
        row.sampling.top_p = 0.95;
    }
    rig.rt.fail_next_captures(1);
    ex.execute_step(&step(&other, K), &other, &mut rig.rt)
        .expect("a failed capture runs eager");
    assert_eq!(
        calls(&rig, "release"),
        [] as [u64; 0],
        "the step in flight keeps {k1:#x}"
    );
    assert_eq!(calls(&rig, "capture_failed").len(), 1);
    assert_eq!(ex.captures.failed_count(), 1);
    assert_eq!(ex.spec_captured_count(), 1);
    ex.retire_overlap(&mut rig.rt, first).unwrap();
    // The failed shape runs eager: no attempt, so nothing is evicted.
    ex.execute_step(&step(&other, K), &other, &mut rig.rt)
        .unwrap();
    assert_eq!(calls(&rig, "release"), [] as [u64; 0]);
    assert_eq!(calls(&rig, "capture").len(), 1);
    assert_eq!(calls(&rig, "capture_failed").len(), 1);
    assert_eq!(ex.spec_captured_count(), 1);
    assert!(ex.captures.in_flight().is_empty());
}

/// One `DSpark` layout under the shared mixed verify suite.
struct Layout {
    entry: &'static str,
    devices: usize,
    replicas: usize,
    max_batch_size: usize,
    /// Whether the sampled export keeps each replica's proposals on its leader.
    per_replica_proposals: bool,
}

const DP2: Layout = Layout {
    entry: EP8_DP2,
    devices: 8,
    replicas: 2,
    max_batch_size: BS,
    per_replica_proposals: false,
};

const DP8: Layout = Layout {
    entry: EP8_DP8,
    devices: 8,
    replicas: 8,
    max_batch_size: 16,
    per_replica_proposals: true,
};

/// [`DP2`] with each replica's proposals on its leader.
const DP2_PER_REPLICA: Layout = Layout {
    per_replica_proposals: true,
    ..DP2
};

/// [`DP8`] with every proposal on device 0.
const DP8_DEVICE0: Layout = Layout {
    per_replica_proposals: false,
    ..DP8
};

const TP2: Layout = Layout {
    entry: M31,
    devices: 2,
    replicas: 1,
    max_batch_size: BS,
    per_replica_proposals: false,
};

/// The TP entry at the other widths it admits: its four index heads sit
/// all on one device at TP1, one per device at TP4, and are replicated
/// across device pairs at TP8.
const TP1: Layout = Layout { devices: 1, ..TP2 };
const TP4: Layout = Layout { devices: 4, ..TP2 };
const TP8: Layout = Layout { devices: 8, ..TP2 };

impl Layout {
    /// Each replica's row range of `batch`.
    fn replica_rows(&self, batch: &ReadyBatch, replica: usize) -> std::ops::Range<usize> {
        if self.replicas == 1 {
            0..batch.batch_size()
        } else {
            batch.data_parallel_splits[replica]..batch.data_parallel_splits[replica + 1]
        }
    }

    /// The tensors a sampled store layout reads proposals from: one on device
    /// 0, or one per replica.
    fn proposal_stores(&self) -> usize {
        if self.per_replica_proposals {
            self.replicas
        } else {
            1
        }
    }
}

impl crate::mixed_verify_conformance::Fixture for Layout {
    type Adapter = MiniMaxM3DsparkSpecStepExecutor;

    fn entry(&self) -> &'static str {
        self.entry
    }

    fn model(&self) -> engine_core::ModelParams {
        m31_params(self.entry)
    }

    fn k(&self) -> usize {
        K
    }

    fn replicas(&self) -> u32 {
        u32::try_from(self.replicas).unwrap()
    }

    fn build(&self) -> (Self::Adapter, Rig) {
        let rt = recording_bridge().with_scalar_recording();
        if self.replicas == 1 {
            let mut rig = rig_for(self.entry, self.devices, rt);
            let mut ex = adapter(self.devices);
            attach(&mut ex, &rig);
            ex.enable_capture(true);
            ex.initialize_runtime(&mut rig.rt).unwrap();
            (ex, rig)
        } else {
            launching_fixture_on(self.entry, self.max_batch_size, rt)
        }
    }

    fn serve_outputs(&self, rt: &FakeBridge, rows: usize) {
        set_outputs(rt, rows);
    }

    fn syncs_before_a_mixed_step(&self) -> usize {
        1
    }

    fn context_syncs_when_short(&self) -> Option<usize> {
        None
    }

    fn adapter_accepts(&self, ex: &Self::Adapter, batch: &ReadyBatch, k: usize) -> Option<bool> {
        Some(ex.validate_batch(batch, k).is_ok())
    }

    fn serve_proposal_outputs(&self, rt: &FakeBridge, batch: &ReadyBatch) {
        for store in 0..self.proposal_stores() {
            let rows = if self.per_replica_proposals {
                self.replica_rows(batch, store).len()
            } else {
                batch.batch_size()
            };
            let id = 7004 + u32::try_from(store).unwrap();
            rt.set_map_lookup(&format!("output{}", 3 + store), id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Float32,
                    num_elements: rows * K * 200_064,
                    data: Vec::new(),
                },
            );
        }
    }

    fn build_with_proposals(&self) -> Option<(Self::Adapter, Rig)> {
        let (mut ex, mut rig) = sampled_fixture_with_layout(
            self.entry,
            self.devices,
            K,
            self.max_batch_size,
            self.per_replica_proposals,
        );
        if self.replicas > 1 {
            ep_inputs(&mut rig, &mut ex);
        }
        Some((ex, rig))
    }

    fn save_proposals(
        &self,
        ex: &mut Self::Adapter,
        rig: &mut Rig,
        batch: &ReadyBatch,
    ) -> Vec<u32> {
        let ids: Vec<_> = batch.sequences.iter().map(|s| s.id).collect();
        let saved: Vec<_> = (0..self.proposal_stores())
            .map(|store| {
                let rows = if self.per_replica_proposals {
                    self.replica_rows(batch, store).len()
                } else {
                    batch.batch_size()
                };
                rig.rt.alloc_gpu_tensor(
                    &format!("saved{store}"),
                    &[rows as i64, K as i64, 200_064],
                    Dtype::Float32,
                )
            })
            .collect();
        let before = rig.rt.copy_tensor_range_calls().len();
        ex.probabilities.as_mut().unwrap().save(
            &mut rig.rt,
            &ids,
            &batch.data_parallel_splits,
            &saved.iter().collect::<Vec<_>>(),
        );
        rig.rt.copy_tensor_range_calls()[before..]
            .iter()
            .map(|c| c.dst_id.expect("a saved row's tensor"))
            .collect()
    }

    fn proposal_inputs(&self, rig: &Rig, batch: &ReadyBatch) -> Vec<(u32, std::ops::Range<usize>)> {
        let per_device = self.devices / self.replicas;
        (0..self.proposal_stores())
            .map(|store| {
                let rows = if self.per_replica_proposals {
                    self.replica_rows(batch, store)
                } else {
                    0..batch.batch_size()
                };
                let input = rig
                    .rt
                    .alloc_calls()
                    .into_iter()
                    .find(|a| {
                        a.name == "_m3_dspark_input"
                            && a.device_index == store * per_device
                            && a.shape == [rows.len() as i64, K as i64, 200_064]
                    })
                    .unwrap_or_else(|| panic!("store {store}'s distribution input"))
                    .id;
                (input, rows)
            })
            .collect()
    }

    fn proposal_row_bytes(&self) -> usize {
        K * 200_064 * 4
    }

    fn devices_per_replica(&self) -> usize {
        self.devices / self.replicas
    }

    fn device_contexts(&self, ex: &Self::Adapter, rig: &Rig, from: usize) -> Option<Vec<i32>> {
        let wired = &rig.rt.wire_scalar_slot_values()[from..];
        Some(
            (0..self.devices)
                .map(|device| {
                    let slot = ex.slots.batch_context_lengths + device;
                    let (_, bytes) = wired
                        .iter()
                        .rfind(|(s, _)| *s == slot)
                        .expect("a context per device");
                    i32::from_ne_bytes(bytes[..4].try_into().unwrap())
                })
                .collect(),
        )
    }

    fn context_block(&self) -> usize {
        K
    }

    fn launch_mapping(&self) -> Option<&'static [i64]> {
        match self.replicas {
            2 => Some(&[2]),
            8 => Some(&[2, 2]),
            _ => Some(&[]),
        }
    }

    fn launched_rows(&self, ex: &Self::Adapter, real: usize) -> usize {
        // A padded captured step widens every replica to the widest one.
        if matches!(ex.padding, ReplicaPadding::On(_)) {
            real * self.replicas
        } else {
            real
        }
    }

    fn launches(&self, ex: &Self::Adapter) -> usize {
        ex.launch_parity
    }

    fn context_slots(
        &self,
        ex: &Self::Adapter,
    ) -> Option<crate::spec_context_conformance::ContextSlots> {
        Some(crate::spec_context_conformance::ContextSlots {
            bitmask: ex.slots.pinned_bitmask,
            flag: ex.slots.bitmask_wait_payload,
            shared_flag: ex.constants.as_ref().expect("initialized").flag,
            inputs: "_m3_dspark",
            pads_replicas: false,
        })
    }
}

#[test]
fn an_ep8_dp2_context_step_runs_as_its_synchronous_step() {
    crate::spec_context_conformance::a_context_step_runs_as_its_synchronous_step(&DP2);
}

#[test]
fn an_ep8_dp8_context_step_runs_as_its_synchronous_step() {
    crate::spec_context_conformance::a_context_step_runs_as_its_synchronous_step(&DP8);
}

#[test]
fn a_tp2_context_step_runs_as_its_synchronous_step() {
    crate::spec_context_conformance::a_context_step_runs_as_its_synchronous_step(&TP2);
}

mod conformance_ep8_dp2 {
    use super::DP2;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        DP2;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        restores_each_rows_own_proposal,
        plans_each_replicas_live_context,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_ep8_dp8 {
    use super::DP8;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        DP8;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        restores_each_rows_own_proposal,
        plans_each_replicas_live_context,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_tp2 {
    use super::TP2;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        TP2;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        restores_each_rows_own_proposal,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_tp1 {
    use super::TP1;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        TP1;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        restores_each_rows_own_proposal,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_tp4 {
    use super::TP4;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        TP4;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        restores_each_rows_own_proposal,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_tp8 {
    use super::TP8;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        TP8;
        takes_prompt_chunks_and_refuses_other_shapes,
        a_mixed_step_runs_eager,
        restores_each_rows_own_proposal,
        a_synchronous_mixed_step_keeps_the_launch_state,
    );
}

mod conformance_ep8_dp2_per_replica_proposals {
    use super::DP2_PER_REPLICA;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        DP2_PER_REPLICA;
        restores_each_rows_own_proposal,
    );
}

mod conformance_ep8_dp8_device0_proposals {
    use super::DP8_DEVICE0;

    crate::mixed_verify_conformance::mixed_verify_conformance!(
        DP8_DEVICE0;
        restores_each_rows_own_proposal,
    );
}

/// Exercises narrow verify with feeds between scheduled steps.
struct NarrowLayout;

impl crate::mixed_verify_conformance::Fixture for NarrowLayout {
    type Adapter = MiniMaxM3DsparkSpecStepExecutor;

    // The registry facts of the layout are the EP8/DP8 entry's.
    fn entry(&self) -> &'static str {
        EP8_DP8
    }

    fn model(&self) -> engine_core::ModelParams {
        m31_params(EP8_DP2)
    }

    fn k(&self) -> usize {
        K
    }

    /// The rung between the suite's middle width and K that the fixture's
    /// ladder also takes.
    fn extra_widths(&self) -> Vec<usize> {
        vec![5]
    }

    fn replicas(&self) -> u32 {
        2
    }

    fn build(&self) -> (Self::Adapter, Rig) {
        let (mut ex, rig) =
            launching_fixture_on(EP8_DP2, BS, recording_bridge().with_scalar_recording());
        ex.set_adaptive_width(true);
        (ex, rig)
    }

    fn serve_outputs(&self, rt: &FakeBridge, rows: usize) {
        set_outputs(rt, rows);
    }

    fn syncs_before_a_mixed_step(&self) -> usize {
        1
    }

    fn launch_mapping(&self) -> Option<&'static [i64]> {
        Some(&[0, 1])
    }

    fn launched_rows(&self, ex: &Self::Adapter, real: usize) -> usize {
        // A padded captured step widens every replica to the widest one.
        if matches!(ex.padding, ReplicaPadding::On(_)) {
            real * 2
        } else {
            real
        }
    }

    /// Exercises confidence retirement through both pinned and blocking copies.
    fn build_with_lengths(&self, pads: bool) -> Option<(Self::Adapter, Rig)> {
        let rt = if pads {
            recording_bridge().with_host_pad_copies()
        } else {
            recording_bridge().with_host_pads()
        }
        .with_scalar_recording();
        let mut ex = per_row_ep8_dp2_adapter();
        let mut rig = rig_for(EP8_DP2, 8, rt);
        attach(&mut ex, &rig);
        ex.enable_capture(true);
        ex.initialize_runtime(&mut rig.rt).unwrap();
        ep_inputs(&mut rig, &mut ex);
        ex.set_adaptive_width(true);
        ex.set_confidence_outputs(engine_core::config::ConfidenceOutputs {
            verify_lengths: true,
            ..engine_core::config::ConfidenceOutputs::default()
        });
        Some((ex, rig))
    }

    fn serve_counts_and_lengths(
        &self,
        rt: &FakeBridge,
        rows: usize,
        counts: &[i64],
        lengths: &[u32],
    ) {
        set_outputs_counts_and_lengths(rt, rows, counts, lengths);
    }
}

mod narrow_conformance_ep8_dp2 {
    use engine_core::SpecAlgorithm;

    use super::NarrowLayout;

    crate::narrow_verify_conformance::narrow_verify_conformance!(
        NarrowLayout, SpecAlgorithm::Dspark;
        a_fed_narrow_step_verifies_the_leading_proposals,
        a_fed_narrow_step_retires_its_lengths,
        each_width_captures_its_own_graph,
    );
}

#[test]
fn dp2_bucket_warmup_is_reused_across_replica_mixes() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_adapter(2, 8);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let batch = rig.batch_dp(&[
        &[Row::decode(1, 16), Row::decode(2, 16), Row::decode(3, 16)],
        &[Row::decode(4, 16).on(1)],
    ]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &batch, K).engaged());
    assert_eq!(ex.captures[0].shape.rows[..2], [3, 3]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &batch, K).engaged());
    assert_eq!(ex.spec_captured_count(), 1);
    set_outputs(&rig.rt, 6);
    let real_inputs = SpecStepInputs {
        batch_size: batch.batch_size(),
        k: K,
        next_k: K,
        draft_tokens: (0..batch.batch_size()).map(|_| smallvec![0; K]).collect(),
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch),
        per_row: None,
    };
    let outputs = ex.execute_step(&real_inputs, &batch, &mut rig.rt).unwrap();
    assert_eq!(outputs.next_tokens.len(), 4);
    assert_eq!(ex.spec_captured_count(), 1);
    let changed = rig.batch_dp(&[
        &[Row::decode(1, 16)],
        &[
            Row::decode(4, 16).on(1),
            Row::decode(5, 16).on(1),
            Row::decode(6, 16).on(1),
        ],
    ]);
    assert!(ex.warmup_spec_capture(&mut rig.rt, &changed, K).engaged());
    assert_eq!(ex.spec_captured_count(), 1);
    assert_eq!(
        rig.rt
            .graph_calls()
            .iter()
            .filter(|c| c.0 == "capture")
            .count(),
        1
    );
    assert!(!rig.kv.cache().holds(pad_scratch_id(0)));
    assert!(!rig.kv.cache().holds(pad_scratch_id(1)));
}

/// Checks that narrow and full-width rungs capture at separate shapes.
#[test]
fn warmup_captures_each_adaptive_rung_at_its_own_shape() {
    let mut rig = rig(2, recording_bridge());
    let mut ex = adapter(2);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let b = batch_at(&mut rig, false, [40, 300], None, [1, 2]);
    // Without adaptive widths a narrowed k is a categorical refusal.
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &b, 3),
        WarmupCapture::Refused
    );
    assert_eq!(ex.spec_captured_count(), 0);
    // Adaptive boot pins its captures outside the legacy count cap.
    ex.captures.set_count_cap(0);
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &b, K),
        WarmupCapture::Refused
    );
    ex.set_adaptive_width(true);
    // The rung mints its own shape, keyed at its k.
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &b, 3),
        WarmupCapture::Engaged
    );
    assert_eq!(ex.spec_captured_count(), 1);
    // The held rung engages again without a second mint.
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &b, 3),
        WarmupCapture::Engaged
    );
    assert_eq!(ex.spec_captured_count(), 1);
    // The exported K is the ladder's top rung, its own shape.
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &b, K),
        WarmupCapture::Engaged
    );
    assert_eq!(ex.spec_captured_count(), 2);
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &b, K),
        WarmupCapture::Engaged
    );
    assert_eq!(ex.spec_captured_count(), 2);
}

/// A warmup shape at or past the capture-row ceiling reports `Failed`
/// without a capture attempt.
#[test]
fn a_warmup_shape_past_the_capture_row_ceiling_fails_without_an_attempt() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = ep8_adapter(2, 8);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.set_adaptive_width(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let narrow = rig.batch_dp(&[
        &[Row::decode(1, 16), Row::decode(2, 16)],
        &[Row::decode(3, 16).on(1)],
    ]);
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &narrow, 3),
        WarmupCapture::Engaged
    );
    // The record fails: the ceiling now sits at this shape's rows.
    rig.rt.fail_next_captures(1);
    let wide = rig.batch_dp(&[
        &[Row::decode(4, 16), Row::decode(5, 16), Row::decode(6, 16)],
        &[Row::decode(7, 16).on(1), Row::decode(8, 16).on(1)],
    ]);
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &wide, 3),
        WarmupCapture::Failed
    );
    let attempts = |rig: &Rig| {
        rig.rt
            .graph_calls()
            .iter()
            .filter(|(op, _)| *op == "capture" || *op == "capture_failed")
            .count()
    };
    let before = attempts(&rig);
    // A shape as wide as the ceiling never tries again.
    let widest = rig.batch_dp(&[
        &[Row::decode(9, 16), Row::decode(10, 16), Row::decode(11, 16)],
        &[Row::decode(12, 16).on(1), Row::decode(13, 16).on(1)],
    ]);
    assert_eq!(
        ex.warmup_spec_capture(&mut rig.rt, &widest, 3),
        WarmupCapture::Failed
    );
    assert_eq!(
        attempts(&rig),
        before,
        "no capture attempt past the ceiling"
    );
}

/// An EP8/DP2 adapter over the recorded export with the leaf split records,
/// filling them whatever `MODULAR_MIXED_STEP_SPLIT` says.
fn split_adapter(mixed_step_split: MixedStepSplitInputs) -> MiniMaxM3DsparkSpecStepExecutor {
    let mut ex = ep8_adapter_of("ep8_dp2", 2, 4, true);
    ex.mixed_step_split = mixed_step_split;
    ex
}

/// The host record a live map holds at `slot`, read through the
/// wired pointer so a restage's in-place overwrite shows.
fn host_record(rt: &FakeBridge, slot: usize) -> [u32; MIXED_STEP_SPLIT_SIZE] {
    let call = rt
        .wire_scalar_slot_calls()
        .into_iter()
        .rev()
        .find(|c| c.slot_idx == slot)
        .expect("wired");
    assert_eq!(
        (call.dtype, call.shape.as_slice()),
        (Dtype::Uint32, &MIXED_STEP_SPLIT_SHAPE[..])
    );
    // SAFETY: the caller keeps the map alive; the slot is seven u32.
    unsafe { *(call.ptr_addr as *const [u32; MIXED_STEP_SPLIT_SIZE]) }
}

/// Every KV group's split record on `device`, read through the wired
/// pointers: the leaves of one replica's devices all hold the replica's record.
fn host_records(
    rt: &FakeBridge,
    ex: &MiniMaxM3DsparkSpecStepExecutor,
    device: usize,
) -> Vec<[u32; MIXED_STEP_SPLIT_SIZE]> {
    (0..ex.slots.kv_group_start.len())
        .map(|group| {
            let slot = ex
                .slots
                .mixed_step_split_slot(group, device)
                .expect("the export declares the records");
            host_record(rt, slot)
        })
        .collect()
}

/// Replica 0 batches a cached prompt chunk before two decode rows, as the
/// scheduler orders them; replica 1 holds one decode row.
fn split_batch(rig: &mut Rig, k: usize) -> (ReadyBatch, SpecStepInputs) {
    let mut batch = rig.batch_dp(&[
        &[
            Row::prefill(1, 40, 300),
            Row::decode(2, 16),
            Row::decode(3, 50),
        ],
        &[Row::decode(4, 16).on(1)],
    ]);
    let inputs = crate::mixed_verify_conformance::verify_inputs(&mut batch, k, K);
    (batch, inputs)
}

#[test]
fn the_split_records_are_read_from_the_exports_inputs() {
    let split = split_adapter(MixedStepSplitInputs::Split);
    assert!(split.slots.kv_mixed_step_split);
    // The record widens every group's record on every device.
    assert_eq!(split.slots.total, 270 + 3 * 8);
    let manifest = ep8_manifest("ep8_dp2", 2, 4);
    let recorded: Vec<usize> = manifest["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, input)| {
            input["name"]
                .as_str()
                .unwrap()
                .ends_with(".mixed_step_split")
        })
        .map(|(slot, _)| slot)
        .collect();
    let derived: Vec<usize> = (0..3)
        .flat_map(|g| (0..8).map(move |d| (g, d)))
        .map(|(g, d)| split.slots.mixed_step_split_slot(g, d).unwrap())
        .collect();
    assert_eq!(derived.len(), 24);
    assert_eq!(
        derived
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        recorded.iter().copied().collect()
    );
    let fresh = MiniMaxM3DsparkSpecStepExecutor::new(ep8_export(2, 4).0, &manifest).unwrap();
    assert!(fresh.mixed_step_split.declared());
    let plain = ep8_dp2_adapter();
    assert_eq!(plain.mixed_step_split, MixedStepSplitInputs::Absent);
    assert_eq!(
        (plain.slots.kv_mixed_step_split, plain.slots.total),
        (false, 270)
    );
    // A record slot that is not a record is another graph.
    let mut other = manifest.clone();
    other["inputs"][derived[0]]["dtype"] = "DType.int32".into();
    assert!(MiniMaxM3DsparkSpecStepExecutor::new(ep8_export(2, 4).0, &other).is_err());
    // Records the sidecar does not declare are another graph too.
    let mut undeclared = manifest;
    undeclared["kv_mixed_step_split"] = false.into();
    assert!(MiniMaxM3DsparkSpecStepExecutor::new(ep8_export(2, 4).0, &undeclared).is_err());
}

/// Each replica's record comes from its own rows: the prompt chunk with its
/// MAGIC drafts is the head view, the verify rows of `K + 1` tokens the tail;
/// a decode-only replica keeps zeros. A `K = 0` context step splits its
/// one-token rows the same way.
#[test]
fn a_mixed_step_stages_each_replicas_split_record() {
    for (k, chunk) in [(K, 300 + K), (0, 300)] {
        let mut rig = rig(8, bridge());
        let mut ex = split_adapter(MixedStepSplitInputs::Split);
        attach(&mut ex, &rig);
        ex.initialize_runtime(&mut rig.rt).unwrap();
        ep_inputs(&mut rig, &mut ex);
        let (batch, inputs) = split_batch(&mut rig, k);
        let from = rig.rt.wire_scalar_slot_calls().len();
        let _map = build_map(&mut ex, &inputs, &batch, &mut rig);
        let chunk = u32::try_from(chunk).unwrap();
        let head_reach = u32::try_from(40 + 300 + k + K).unwrap();
        let tail_reach = u32::try_from(50 + 1 + k + K).unwrap();
        let decode_width = u32::try_from(1 + k).unwrap();
        for d in 0..4 {
            assert_eq!(
                host_records(&rig.rt, &ex, d),
                [[
                    1,
                    chunk,
                    chunk,
                    head_reach,
                    decode_width,
                    tail_reach,
                    head_reach
                ]; 3],
                "K = {k}, device {d}"
            );
            assert_eq!(
                host_u32(&rig.rt, from, ex.slots.kv_slot(0, d, 3)),
                chunk,
                "the head holds the replica's widest row"
            );
        }
        for d in 4..8 {
            assert_eq!(
                host_records(&rig.rt, &ex, d),
                [[0; MIXED_STEP_SPLIT_SIZE]; 3],
                "device {d}"
            );
        }
    }
}

/// At EP8/DP8 every replica is one device: replica 5's record cuts its prompt
/// chunk from its decode row, and every other replica keeps zeros.
#[test]
fn an_ep8_dp8_mixed_step_stages_each_replicas_split_record() {
    let mut rig = rig_for(EP8_DP8, 8, bridge());
    let mut ex = ep8_adapter_of("ep8_dp8", 8, 16, true);
    ex.mixed_step_split = MixedStepSplitInputs::Split;
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let replicas: Vec<Vec<Row>> = (0..8u32)
        .map(|r| {
            let decode = Row::decode(u64::from(r) + 1, 16).on(r);
            if r == 5 {
                vec![Row::prefill(9, 40, 300).on(r), decode]
            } else {
                vec![decode]
            }
        })
        .collect();
    let refs: Vec<&[Row]> = replicas.iter().map(Vec::as_slice).collect();
    let mut batch = rig.batch_dp(&refs);
    let inputs = crate::mixed_verify_conformance::verify_inputs(&mut batch, K, K);
    let _map = build_map(&mut ex, &inputs, &batch, &mut rig);
    let chunk = u32::try_from(300 + K).unwrap();
    let head_reach = u32::try_from(40 + 300 + 2 * K).unwrap();
    let tail_reach = u32::try_from(16 + 1 + 2 * K).unwrap();
    let verify = u32::try_from(1 + K).unwrap();
    for d in 0..8 {
        let expected = if d == 5 {
            [1, chunk, chunk, head_reach, verify, tail_reach, head_reach]
        } else {
            [0; MIXED_STEP_SPLIT_SIZE]
        };
        assert_eq!(host_records(&rig.rt, &ex, d), [expected; 3], "device {d}");
    }
}

/// A TP export has one replica over all its devices: each device stages the
/// same record, at every TP degree.
#[test]
fn a_tp_mixed_step_stages_the_split_record_on_every_device() {
    let chunk = u32::try_from(300 + K).unwrap();
    let head_reach = u32::try_from(40 + 300 + 2 * K).unwrap();
    let tail_reach = u32::try_from(50 + 1 + 2 * K).unwrap();
    let verify = u32::try_from(1 + K).unwrap();
    for n in [1, 2, 4, 8] {
        let slots = DsparkSlots::new(n).with_mixed_step_split(true);
        let manifest = manifest_for(&slots, BS * 8, "greedy", false);
        let mut ex =
            MiniMaxM3DsparkSpecStepExecutor::new(export(n), &manifest).expect("valid export");
        handles(&mut ex, n);
        ex.mixed_step_split = MixedStepSplitInputs::Split;
        let mut rig = rig_for(M31, n, bridge());
        attach(&mut ex, &rig);
        ex.initialize_runtime(&mut rig.rt).unwrap();
        let mut batch = rig.batch(&[
            Row::prefill(1, 40, 300),
            Row::decode(2, 16),
            Row::decode(3, 50),
        ]);
        let inputs = crate::mixed_verify_conformance::verify_inputs(&mut batch, K, K);
        let _map = build_map(&mut ex, &inputs, &batch, &mut rig);
        for d in 0..n {
            assert_eq!(
                host_records(&rig.rt, &ex, d),
                [[1, chunk, chunk, head_reach, verify, tail_reach, head_reach]; 3],
                "TP{n} device {d}"
            );
        }
    }
}

#[test]
fn split_records_stay_zero_when_switched_off() {
    let mut rig = rig(8, bridge());
    let mut ex = split_adapter(MixedStepSplitInputs::Zeros);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let (batch, inputs) = split_batch(&mut rig, K);
    let _map = build_map(&mut ex, &inputs, &batch, &mut rig);
    for d in 0..8 {
        assert_eq!(
            host_records(&rig.rt, &ex, d),
            [[0; MIXED_STEP_SPLIT_SIZE]; 3],
            "device {d}"
        );
    }
}

/// Every declared slot is wired once, the leaves' records as host `uint32`
/// tensors.
#[test]
fn an_export_with_split_records_wires_every_slot() {
    let mut rig = rig(8, bridge());
    let mut ex = split_adapter(MixedStepSplitInputs::Split);
    attach(&mut ex, &rig);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let (batch, inputs) = split_batch(&mut rig, K);
    let wire_start = rig.rt.wire_slot_calls().len();
    let scalar_start = rig.rt.wire_scalar_slot_calls().len();
    let _map = build_map(&mut ex, &inputs, &batch, &mut rig);
    let mut slots: Vec<_> = rig.rt.wire_slot_calls()[wire_start..]
        .iter()
        .map(|w| w.slot_idx)
        .chain(
            rig.rt.wire_scalar_slot_calls()[scalar_start..]
                .iter()
                .map(|w| w.slot_idx),
        )
        .collect();
    slots.sort_unstable();
    assert_eq!(slots, (0..294).collect::<Vec<_>>());
}

/// A decode-only step stages zero records, so a captured shape replays with
/// the records it was captured with and keys as before.
#[test]
fn decode_steps_capture_and_replay_with_zero_records() {
    let mut rig = rig(8, recording_bridge());
    let mut ex = split_adapter(MixedStepSplitInputs::Split);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    set_outputs(&rig.rt, 2);
    for (lengths, ids) in [([40, 300], [1, 2]), ([41, 301], [3, 4])] {
        let b = batch_at(&mut rig, false, lengths, Some(&[0, 1, 2]), ids);
        ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    }
    assert!(
        rig.rt.execute_model_with_calls().is_empty(),
        "decode ran eager"
    );
    let calls = rig.rt.graph_calls();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].0, "capture");
    assert_eq!(calls[1..], [("replay", calls[0].1), ("replay", calls[0].1)]);
    assert_eq!(ex.spec_captured_count(), 1);
    for d in 0..8 {
        assert_eq!(
            host_records(&rig.rt, &ex, d),
            [[0; MIXED_STEP_SPLIT_SIZE]; 3],
            "device {d}"
        );
    }
}

#[test]
fn eager_warmup_uses_the_widest_capture_plan_without_capturing() {
    let cfg = Config {
        device_ordinals: (0..8).collect(),
        max_batch_size: 10,
        max_seq_len: CACHE_SEQ_LEN,
        ..Config::default()
    };
    let mut rt = recording_bridge();
    let cache =
        engine_kv::UnifiedKvCache::stand_in(&cfg, &model_for(EP8_DP2), POOL, FakeBridge::SM_COUNT)
            .unwrap();
    cache.allocate(&mut rt).unwrap();
    let mut rig = Rig::over(UnifiedKv::new(cache), rt);
    let mut ex = ep8_adapter(2, 10);
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    ep_inputs(&mut rig, &mut ex);
    let cache_len = ex.export.max_seq_len - (1 + 2 * K);
    let (batch, held) = crate::unified_warmup::claim_decode(&rig.kv, &[5, 3], cache_len).unwrap();
    let targets =
        crate::unified_test_rig::planned_targets(&ex, 10, FakeBridge::SM_COUNT, K, cache_len)
            .unwrap();
    let length = targets
        .iter()
        .filter(|(rows, _)| *rows == 10)
        .map(|(_, len)| *len)
        .max()
        .unwrap();
    let (capture_batch, capture_held) =
        crate::executor::claim_spec_capture_batch(&rig.kv, 10, length).unwrap();
    let inputs = SpecStepInputs {
        batch_size: batch.batch_size(),
        k: K,
        next_k: K,
        draft_tokens: smallvec![smallvec![0; K]; batch.batch_size()],
        sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch),
        per_row: None,
    };
    let padded = ex.padded(&batch, &inputs).unwrap();
    let kv = KvSrc::new(&rig.kv);
    let uniform = ex.stand_in_uniform_plan(kv, &padded.batch, K);
    assert!(uniform);
    assert!(!ex.stand_in_uniform_plan(kv, &batch, 0));
    let mut missing_splits = batch.clone();
    missing_splits.data_parallel_splits.clear();
    assert!(!ex.stand_in_uniform_plan(kv, &missing_splits, K));
    let eager_plan = ex.plan(&padded.batch, K, 0, kv, uniform);
    let capture_plan = ex.plan(&capture_batch, K, 0, KvSrc::new(&rig.kv), true);
    assert_eq!(eager_plan.partitions, capture_plan.partitions);
    assert_eq!(eager_plan.splits, capture_plan.splits);
    assert_eq!(eager_plan.target_width, capture_plan.target_width);
    set_outputs(&rig.rt, padded.batch.batch_size());
    assert!(ex.warmup_eager_decode(&mut rig.rt, &batch, K));
    assert_eq!(ex.spec_captured_count(), 0);
    assert!(rig.rt.graph_calls().is_empty());
    assert!(!rig.rt.execute_model_with_calls().is_empty());
    assert!(!ex.warmup_eager_decode(&mut rig.rt, &batch, K - 1));
    crate::unified_warmup::release(&rig.kv, &held);
    crate::unified_warmup::release(&rig.kv, &capture_held);
    assert_eq!(rig.kv.cache().stats().seated, 0);
}

/// Golden retention, recorded from main at `bfda973d719` before the capture
/// manager: at a count cap of 3, which shapes capture, replay and are
/// released by LRU; then the memory floor's eviction down to the protected
/// key; then boot warmup refusing a new shape at the cap but engaging a held
/// one.
#[test]
fn golden_capture_retention_and_warmup_cap_match_main() {
    let key = |n: u64| CAPTURE_KEY_TAG | n;
    let mut rig = rig(2, recording_bridge());
    let mut ex = long_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.captures.set_count_cap(3);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    set_outputs(&rig.rt, 2);
    for (i, cached) in [40, 300, 1200, 2500, 40, 5000, 300].into_iter().enumerate() {
        let ids = [10 * i as u64 + 1, 10 * i as u64 + 2];
        let b = batch_at(&mut rig, false, [cached, cached], None, ids);
        ex.execute_step(&step(&b, K), &b, &mut rig.rt).unwrap();
    }
    let mut expected = vec![
        ("capture", key(1)),
        ("replay", key(1)),
        ("replay", key(1)),
        ("capture", key(2)),
        ("replay", key(2)),
        ("capture", key(3)),
        ("replay", key(3)),
        ("replay", key(1)),
        ("release", key(2)),
        ("capture", key(4)),
        ("replay", key(4)),
        ("replay", key(1)),
    ];
    assert_eq!(rig.rt.graph_calls(), expected);
    let kept: Vec<_> = ex.captures.iter().map(|c| (c.graph, c.last_used)).collect();
    assert_eq!(kept, [(key(1), 7), (key(3), 4), (key(4), 6)]);

    rig.rt.set_capture_headroom(&[1000, 1000]);
    rig.rt.set_device_memory(vec![(4000, 2000); 2]);
    trim_sparing(&mut ex, &mut rig.rt, key(3));
    let kept: Vec<_> = ex.captures.iter().map(|c| c.graph).collect();
    assert_eq!(kept, [key(1), key(3)], "the cap evicts; the floor holds");
    rig.rt.set_device_memory(vec![(4000, 500); 2]);
    trim_sparing(&mut ex, &mut rig.rt, key(3));
    let kept: Vec<_> = ex.captures.iter().map(|c| c.graph).collect();
    assert_eq!(kept, [key(3)], "below the floor all but the protected go");
    expected.extend([("release", key(4)), ("release", key(1))]);
    assert_eq!(rig.rt.graph_calls(), expected);

    let mut rig = self::rig(2, recording_bridge());
    let mut ex = long_adapter();
    attach(&mut ex, &rig);
    ex.enable_capture(true);
    ex.captures.set_count_cap(2);
    ex.initialize_runtime(&mut rig.rt).unwrap();
    let mut engaged = Vec::new();
    for (i, cached) in [40, 1200, 4000, 40].into_iter().enumerate() {
        let ids = [10 * i as u64 + 1, 10 * i as u64 + 2];
        let b = batch_at(&mut rig, false, [cached, cached], None, ids);
        engaged.push((
            ex.warmup_spec_capture(&mut rig.rt, &b, K).engaged(),
            ex.spec_captured_count(),
        ));
    }
    assert_eq!(engaged, [(true, 1), (true, 2), (false, 2), (true, 2)]);
}

/// The registry drafter group's KV heads on one device of the rig's attention
/// replica: the operand the parent's split-K curve read, taken from the
/// registry's group and the cache's own tensor-parallel degree.
fn registry_draft_heads(rig: &Rig, entry: &str) -> usize {
    let tp = (rig.kv.cache().attention())
        .expect("a model's cache carries its attention geometry")
        .tp_degree;
    let entry = if entry == EP8_DP2 { EP8_DP8 } else { entry };
    spec_draft_kv_group(entry, engine_core::SpecAlgorithm::Dspark)
        .expect("declared")
        .kv_heads_per_device(tp)
}

/// The drafter's split-K count, which the capture key and slots 6 and 7
/// carry, now comes from the KV layer's dispatch record. On every deployed
/// M3.1 layout it equals the count the parent derived on its own, which was
/// `compute_num_partitions` over the drafter's KV heads per device, and so
/// does every plan field a key or slot reads.
#[test]
fn the_drafters_split_k_count_is_the_kv_layers_on_every_deployed_layout() {
    for (entry, devices, dp) in [(EP8_DP2, 8, 2), (EP8_DP8, 8, 8), (M31, 2, 1)] {
        let mut rig = rig_for(entry, devices, recording_bridge());
        let mut ex = if dp == 1 {
            adapter(devices)
        } else {
            ep8_adapter(dp, 16)
        };
        attach(&mut ex, &rig);
        let unified = kv_src(&rig);
        let kv = KvSrc::new(&unified);
        let draft_group = ex.slots.pool_leaf(DRAFT_KV_GROUP);
        let heads = registry_draft_heads(&rig, entry);
        let sm = kv.gpu_sm_count();
        let parent = |rows: usize, _: usize, reach: u32| {
            engine_kv::dispatch::compute_num_partitions(rows, reach as usize, heads, sm)
        };
        let mut distinct = std::collections::BTreeSet::new();
        for rows in 1..=16 {
            for reach in (0..=CACHE_SEQ_LEN as u32).step_by(97) {
                let width = 1 + K;
                let shared = kv_layer_partitions(kv, draft_group, rows, width, reach);
                assert_eq!(
                    shared,
                    parent(rows, width, reach),
                    "{entry}: {rows} rows reaching {reach}"
                );
                distinct.insert(shared);
            }
        }
        assert!(
            distinct.len() > 2,
            "{entry}: the sweep crosses split-K steps"
        );
        // Whole plans, padded and not, with and without the overlap lag.
        let split: Vec<usize> = match dp {
            1 => vec![],
            2 => vec![0, 1, 2],
            _ => vec![0, 1, 1, 1, 1, 1, 1, 1, 2],
        };
        for (i, cached) in [[40, 300], [600, 4000], [9000, 20_000]]
            .into_iter()
            .enumerate()
        {
            let ids = [100 + 2 * i as u64, 101 + 2 * i as u64];
            let b = batch_at(&mut rig, false, cached, (dp > 1).then_some(&split[..]), ids);
            for (extra, uniform) in [(0, false), (0, true), (8, false), (8, true)] {
                let ours = ex.plan(&b, K, extra, kv, uniform);
                let theirs = DsparkStepPlan::new(&b, K, K, extra, parent, uniform);
                assert_eq!(ours.splits, theirs.splits);
                assert_eq!(ours.target_width, theirs.target_width);
                assert_eq!(ours.draft_reach, theirs.draft_reach);
                assert_eq!(
                    ours.partitions, theirs.partitions,
                    "{entry} {cached:?} {extra}"
                );
                assert_eq!(ours.shape(&step(&b, K)), theirs.shape(&step(&b, K)));
            }
        }
    }
}

/// The boot plan's drafter split-K rungs come from the KV layer's curve for
/// the drafter group. On the deployed EP8 layouts they are the candidates the
/// parent built from `dp_spec::split_k_lengths` over the drafter's KV heads
/// per device, in the same order.
#[test]
fn the_boot_plan_reads_the_kv_layers_drafter_curve_on_every_deployed_layout() {
    for (entry, dp, per_row) in [(EP8_DP2, 2, false), (EP8_DP8, 8, false), (EP8_DP2, 2, true)] {
        let rig = rig_for(entry, 8, recording_bridge());
        let mut ex = if per_row {
            per_row_ep8_adapter(dp, 64)
        } else {
            ep8_adapter(dp, 64)
        };
        attach(&mut ex, &rig);
        ex.enable_capture(true);
        ex.export.max_seq_len = 131_072;
        let heads = registry_draft_heads(&rig, entry);
        let sm_count = rig.kv.cache().sm_count();
        for (max_batch, k, max_cache_len) in [
            (8, K, 512),
            (64, K, 65_536),
            (64, 3, 4096),
            (17, K, 131_072),
        ] {
            let ctx = CaptureCtx {
                max_batch,
                sm_count,
                k,
                max_cache_len,
            };
            let ours: Vec<_> = ex
                .candidates(&ctx)
                .into_iter()
                .map(|c| (c.exact, c.rows, c.bound))
                .collect();
            // The fixture's staged drafts, not the rung: a uniform export
            // stages the rung's `k`, the per-row sidecar its exported `K`.
            let staged = if per_row { K } else { k };
            let past_cache = 1 + staged + K;
            let max_len = max_cache_len.min(ex.export.max_seq_len - past_cache);
            let parent: Vec<_> =
                dp_spec::m3_capture_row_ladder(dp_spec::capture_replica_rows(max_batch, dp))
                    .into_iter()
                    .flat_map(|rows| {
                        dp_spec::split_k_lengths(rows, max_len, past_cache, heads, sm_count)
                            .into_iter()
                            .map(move |(count, length)| (count, (rows * dp).min(max_batch), length))
                    })
                    .collect();
            assert_eq!(ours, parent, "{entry} {max_batch} {k} {max_cache_len}");
            if max_cache_len > 512 {
                assert!(ours.iter().any(|&(count, _, _)| count > 1), "{entry}");
            }
        }
    }
}

#[test]
fn dropped_overlap_stays_protected_until_next_launch() {
    check_dropped_overlap_capture(true);
}

#[test]
fn dropped_overlap_stays_protected_until_trim() {
    check_dropped_overlap_capture(false);
}

fn check_dropped_overlap_capture(next_launch: bool) {
    let (mut adapter, mut rig) = launching_fixture_on(EP8_DP2, BS, recording_bridge());
    let batch = batch_at(&mut rig, false, [40, 300], Some(&[0, 1, 2]), [1, 2]);
    let inputs = step(&batch, K);
    adapter.captures.set_count_cap(1);
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let first = adapter
        .launch_overlap_with(&inputs, &batch, &mut rig.rt, &helpers, None, &[])
        .map(|(inflight, _)| inflight)
        .unwrap();
    let mut launches = vec![first];
    if next_launch {
        // Populate both parities so the next launch replays without trimming.
        launches.push(
            adapter
                .launch_overlap_with(&inputs, &batch, &mut rig.rt, &helpers, None, &[])
                .map(|(inflight, _)| inflight)
                .unwrap(),
        );
    }
    let captures: Vec<_> = launches
        .iter()
        .map(|launch| {
            let state = launch.downcast_ref::<InFlight>().unwrap();
            (
                state.key.expect("captured launch"),
                state.event.as_raw() as usize,
            )
        })
        .collect();
    drop(launches);

    assert!(!adapter.captures.in_flight().is_empty());
    for &(_, event) in &captures {
        assert!(!rig.rt.synchronized_event_ids().contains(&event));
    }
    adapter.captures.evict_to_policy(
        &mut rig.rt,
        |_| false,
        |_, _, _| panic!("dropped launch must remain protected before synchronization"),
    );
    for &(key, _) in &captures {
        assert!(adapter.captures.iter().any(|capture| capture.graph == key));
        assert!(!rig.rt.graph_calls().contains(&("release", key)));
    }

    if next_launch {
        let next = adapter
            .launch_overlap_with(&inputs, &batch, &mut rig.rt, &helpers, None, &[])
            .map(|(inflight, _)| inflight)
            .unwrap();
        for &(_, event) in &captures {
            assert!(rig.rt.synchronized_event_ids().contains(&event));
        }
        adapter.retire_overlap(&mut rig.rt, next).unwrap();
        assert!(adapter.captures.in_flight().is_empty());
    }
    adapter.trim_captures(&mut rig.rt);
    assert!(adapter.captures.in_flight().is_empty());
    assert!(adapter.captures.is_empty());
    for &(key, event) in &captures {
        assert!(rig.rt.synchronized_event_ids().contains(&event));
        assert!(rig.rt.graph_calls().contains(&("release", key)));
    }
}
